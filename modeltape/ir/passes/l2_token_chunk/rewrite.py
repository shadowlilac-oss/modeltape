"""Graph metadata extraction, span boundary trimming, chunk annotation, and L2 discard scheduling."""

from __future__ import annotations

from modeltape.dist.spec import StreamId
from modeltape.ir.graph import Node, Value, nbytes
from modeltape.ir.ops import VIEW_OPS, OpKind
from modeltape.ir.passes.l2_token_chunk.analysis import (
    _GEMM_OPS,
    L2_DISCARD_MAX_BYTES,
    L2_DISCARD_MIN_BYTES,
    L2ChunkRegion,
    _qcache_events_of,
)


def collect_alias_and_qslot_info(
    nodes: list[Node],
) -> tuple[dict[int, int], set[int], set[int], list[list[list[int]]]]:
    """Track aliases, dead outputs (matching mem_plan.py), and per-live-range qcache slot intervals."""
    alias_root: dict[int, int] = {}
    inplace_roots: set[int] = set()
    dead_output_ids: set[int] = set()
    for nd in nodes:
        if nd.op in VIEW_OPS and nd.inputs and nd.outputs:
            src_id = nd.inputs[0].id
            alias_root[nd.outputs[0].id] = alias_root.get(src_id, src_id)
        for out_idx, in_idx in nd.attrs.get("_inplace_aliases", ()):
            src_id = nd.inputs[in_idx].id
            r_in = alias_root.get(src_id, src_id)
            alias_root[nd.outputs[out_idx].id] = r_in
            inplace_roots.add(r_in)
        for oi in nd.attrs.get("_dead_outputs", ()):
            if 0 <= int(oi) < len(nd.outputs):
                dead_output_ids.add(nd.outputs[int(oi)].id)

    # Track per-live-range [prod_idx, last_cons_idx] intervals for interval-colored qcache slots
    # so reused slot IDs across distinct layers/blocks never merge into one giant fake span!
    active_slot_iv: dict[tuple[str, int], list[int]] = {}
    node_qslot_ivs: list[list[list[int]]] = [[] for _ in range(len(nodes))]
    for idx, nd in enumerate(nodes):
        for sl, is_prod in _qcache_events_of(nd):
            if is_prod or sl not in active_slot_iv:
                iv = [idx, idx]
                active_slot_iv[sl] = iv
            else:
                iv = active_slot_iv[sl]
                iv[1] = idx
            node_qslot_ivs[idx].append(iv)

    return alias_root, inplace_roots, dead_output_ids, node_qslot_ivs


def trim_span_boundaries(
    nodes: list[Node],
    s_idx: int,
    e_idx: int,
    node_qslot_ivs: list[list[list[int]]],
    alias_root: dict[int, int],
    protected_ids: set[int],
) -> tuple[int, int]:
    """Shrink `[s_idx, e_idx]` until no qcache interval or in-place alias crosses its boundary."""
    while s_idx <= e_idx:
        bad = False
        for k in range(s_idx, e_idx + 1):
            ndk = nodes[k]
            for lo, hi in node_qslot_ivs[k]:
                if lo < s_idx or hi > e_idx:
                    if k == s_idx:
                        s_idx += 1
                    else:
                        e_idx = k - 1
                    bad = True
                    break
            if bad:
                break
            for _, in_idx in ndk.attrs.get("_inplace_aliases", ()):
                src_id = ndk.inputs[in_idx].id
                src_root = alias_root.get(src_id, src_id)
                if src_root in protected_ids:
                    continue
                p_pos = next((p for p, x in enumerate(nodes) if any(o.id == src_root for o in x.outputs)), -1)
                if p_pos >= 0 and p_pos < s_idx:
                    e_idx = k - 1
                    bad = True
                    break
            if bad:
                break
        if not bad:
            break
    return s_idx, e_idx


def classify_span_values(
    sub_nodes: list[Node],
    T: int,
    alias_root: dict[int, int],
    dead_output_ids: set[int],
    protected_ids: set[int],
    param_ids: set[int],
    param_grad_ids: set[int],
    cons: dict[int, list[Node]],
) -> tuple[dict[int, Value], dict[int, Value], dict[int, Value]]:
    """Partition token-dimension values touched by `sub_nodes` into internal, reused, and boundary sets."""
    sub_ids = {nd.id for nd in sub_nodes}
    internal_vals: dict[int, Value] = {}
    reuse_vals: dict[int, Value] = {}
    boundary_vals: dict[int, Value] = {}
    for nd in sub_nodes:
        for ov in nd.outputs:
            if ov.id in dead_output_ids or ov.id in alias_root:
                continue
            if len(ov.shape) < 2 or int(ov.shape[0]) != T:
                continue
            alias_family = {ov.id} | {vid for vid, r in alias_root.items() if r == ov.id}
            is_prot = any(vid in protected_ids for vid in alias_family)
            all_in = not is_prot
            has_in_cons = False
            for vid in alias_family:
                for c in cons.get(vid, ()):
                    if c.id in sub_ids:
                        has_in_cons = True
                    else:
                        all_in = False
            if has_in_cons and all_in:
                internal_vals[ov.id] = ov
            elif has_in_cons:
                reuse_vals[ov.id] = ov
            else:
                boundary_vals[ov.id] = ov
    for nd in sub_nodes:
        for iv in nd.inputs:
            if iv.id in dead_output_ids or iv.id in param_ids or iv.id in param_grad_ids:
                continue
            r = alias_root.get(iv.id, iv.id)
            if r in internal_vals or r in reuse_vals or r in boundary_vals:
                continue
            if len(iv.shape) >= 2 and int(iv.shape[0]) == T:
                boundary_vals[r] = iv
    return internal_vals, reuse_vals, boundary_vals


def annotate_region_and_unify_tm(
    sub_nodes: list[Node],
    reg_id: int,
    T: int,
    T_chunk: int,
) -> None:
    """Attach chunk-region attrs and unify `tm` across forward qcache/QuantSink producers & consumers."""
    rem_t = T % T_chunk
    for nd in sub_nodes:
        nd.attrs["_l2_chunk_region"] = reg_id
        nd.attrs["_l2_chunk_t"] = T_chunk
        if rem_t > 0:
            nd.attrs["_l2_chunk_rem_t"] = rem_t

    from modeltape.ops.gemm.l2_plan import _choose_tile_m

    # Unify `tm` across every forward qcache / QuantSink producer+consumer slot inside this chunked region
    # so QuantSink SFA layout matches every consumer GEMM/GEMM_HORIZ across both `T_chunk` and `rem_t`!
    fslots_cons: dict[int, list[Node]] = {}
    fslots_prod: dict[int, list[Node]] = {}
    for nd in sub_nodes:
        fc = nd.attrs.get("_fwd_x_qcache")
        if fc is not None:
            fslots_cons.setdefault(int(fc[1]), []).append(nd)
        nq = nd.attrs.get("_fused_norm_gemm_q")
        if nq is not None:
            fslots_prod.setdefault(int(nq[0]), []).append(nd)
        ewq = nd.attrs.get("_fused_ew_fwd_q")
        if ewq is not None:
            fslots_prod.setdefault(int(ewq[0]), []).append(nd)

    check_ms = [T_chunk] + ([rem_t] if rem_t > 0 else [])
    for sid, cons_nodes in fslots_cons.items():
        tms: list[int] = []
        for mc in check_ms:
            for nd in cons_nodes:
                if nd.op == OpKind.GEMM and len(nd.inputs) >= 2:
                    tms.append(_choose_tile_m(mc, int(nd.inputs[1].shape[0])))
                elif nd.op == OpKind.GEMM_HORIZ:
                    tms.append(_choose_tile_m(mc, sum(int(w.shape[0]) for w in nd.inputs[1:])))
        if not tms:
            continue
        shared_tm = min(tms)
        for nd in cons_nodes:
            nd.attrs["_force_tm"] = shared_tm
        for pnd in fslots_prod.get(sid, ()):
            if "_fused_norm_gemm_q" in pnd.attrs:
                s0, m0, _, sm, sk, nb = pnd.attrs["_fused_norm_gemm_q"]
                pnd.attrs["_fused_norm_gemm_q"] = (s0, m0, shared_tm, sm, sk, nb)
            if "_fused_ew_fwd_q" in pnd.attrs:
                s0, m0, _, sm, sk, nb, dwx = pnd.attrs["_fused_ew_fwd_q"]
                pnd.attrs["_fused_ew_fwd_q"] = (s0, m0, shared_tm, sm, sk, nb, dwx)


def plan_global_l2_discards(
    nodes: list[Node],
    regions: list[L2ChunkRegion],
    alias_root: dict[int, int],
    inplace_roots: set[int],
    dead_output_ids: set[int],
    protected_ids: set[int],
) -> dict[int, tuple[int, ...]]:
    """Build global CCTL.E.RML2 discard schedule for large (>= 1 MB) dead arena transients outside chunked regions."""
    chunked_indices: set[int] = set()
    for r in regions:
        chunked_indices.update(range(r.start_idx, r.end_idx + 1))

    # Map every root non-protected materialized value to its global [birth, last_use] span
    root_val_obj: dict[int, Value] = {}
    root_birth_step: dict[int, int] = {}
    root_last_step: dict[int, int] = {}
    for step, nd in enumerate(nodes):
        for iv in nd.inputs:
            if iv.id in dead_output_ids:
                continue
            r = alias_root.get(iv.id, iv.id)
            if r not in protected_ids:
                root_last_step[r] = step
        for ov in nd.outputs:
            if ov.id in dead_output_ids or ov.id in protected_ids:
                continue
            if nd.op == OpKind.CONSTANT:
                continue
            if ov.id not in alias_root:
                root_val_obj[ov.id] = ov
                root_birth_step[ov.id] = step
                root_last_step[ov.id] = max(root_last_step.get(ov.id, step), step)
            else:
                r = alias_root[ov.id]
                if r not in protected_ids:
                    root_last_step[r] = step

    global_discards: dict[int, list[int]] = {}
    chunk_internal_all = {vid for r in regions for vid in r.internal_val_ids}
    for vid, v in root_val_obj.items():
        if vid in chunk_internal_all or vid in inplace_roots:
            continue
        lu = root_last_step.get(vid)
        bt = root_birth_step.get(vid, -999)
        if lu is None or lu in chunked_indices or (lu - bt) > 2:
            continue
        # Only discard on COMPUTE stream when buffer actually fits in 24 MB L2 (1..12 MB) and doesn't break GEMM PDL
        lu_nd = nodes[lu]
        if lu_nd.stream != StreamId.COMPUTE or lu_nd.op in _GEMM_OPS:
            continue
        if any(o.id == vid for o in lu_nd.outputs):
            continue
        vb = nbytes(v.shape, v.dtype)
        if L2_DISCARD_MIN_BYTES <= vb <= L2_DISCARD_MAX_BYTES:
            global_discards.setdefault(lu_nd.id, []).append(vid)

    return {nid: tuple(vids) for nid, vids in global_discards.items()}
