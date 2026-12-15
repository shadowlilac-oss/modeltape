"""Compiler pass: shared GEMM operand quantization caching & gated-act <-> GEMM/quant epilogue fusion.

100% SSA-graph-driven, architecture-agnostic, and CUDA-Graph-safe:
  1. Shared forward `X` quantization: hoists & caches quantized `X` across sibling GEMMs consuming the same
     activation Value with matching precision/tile signature (e.g. Q/K/V, gate/up, MLA, MoE routers).
  2. Shared backward `dW` `X` quantization: hoists & caches transposed quantized `X` across sibling BWD_GEMMs
     computing `dW` against the same saved activation Value.
  3. Fused forward `FUSED_GATED_ACT -> GEMM`: emits quantized output directly from gated-act registers into a
     cache slot consumed by the downstream GEMM (eliminates re-reading `[T, F]` BF16).
  4. Fused backward `BWD_FUSED_GATED_ACT -> (BWD_GEMM_g, BWD_GEMM_u)`: emits dual `dX`/`dW` quantized operands
     straight from registers without ever materializing or re-reading BF16 `dg` / `du` in DRAM.
"""

from __future__ import annotations

from modeltape.ir.graph import IRGraph, Node, numel
from modeltape.ir.ops import OpKind

_BASE_MODE_MAP: dict[str, int] = {"nvfp4": 0, "nvfp4_sparse": 1, "mxfp8": 2, "mxfp8_sparse": 3}
_ADAPTIVE_FWD_PRECS = frozenset({"nvfp4_adaptive", "nvfp4_adaptive_rr", "nvfp4_adaptive_mixed"})
_DUAL_BWD_PRECS = frozenset({
    "nvfp4", "nvfp4_sparse", "mxfp8", "mxfp8_sparse",
    "nvfp4_mixed", "nvfp4_adaptive", "nvfp4_adaptive_rr", "nvfp4_adaptive_mixed",
    "nvfp4_pair_glu", "nvfp4_pca", "nvfp4_lowrank",
})


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _choose_tm(M: int, N: int) -> int:
    return 256 if (_cdiv(M, 256) * _cdiv(N, 128) >= 96) else 128


def _resolve_gemm_prec(node: Node, M: int, N: int, K: int) -> str:
    prec = str(node.attrs.get("precision", "auto")).lower()
    sparse = bool(node.attrs.get("sparse", False))
    if prec == "auto":
        if min(M, N, K) < 128:
            return "bf16"
        return "nvfp4_sparse" if sparse else "nvfp4"
    if prec == "nvfp4" and sparse:
        return "nvfp4_sparse"
    if prec == "mxfp8" and sparse:
        return "mxfp8_sparse"
    return prec


def _fwd_x_quant_sig(node: Node) -> tuple | None:
    """Return canonical quant signature for forward GEMM/GEMM_HORIZ operand A (X), or None if not cacheable."""
    if node.op == OpKind.GEMM_HORIZ and len(node.inputs) >= 3:
        x = node.inputs[0]
        M, K = numel(x.shape[:-1]), x.shape[-1]
        n_tot = sum(w.shape[0] for w in node.inputs[1:])
        return ("bs", int(node.attrs.get("_horiz_mode", 0)), _choose_tm(M, n_tot), M, K)
    if node.op != OpKind.GEMM or len(node.inputs) < 2:
        return None
    if str(node.attrs.get("epilogue", "") or "").strip():
        return None
    x, w = node.inputs[0], node.inputs[1]
    M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
    prec = _resolve_gemm_prec(node, M, N, K)
    if prec in ("bf16", "nvfp4_pca", "nvfp4_lowrank"):
        return None
    if min(M, N, K) < 64:
        return None
    tm = _choose_tm(M, N)
    if prec in _ADAPTIVE_FWD_PRECS:
        frac = float(node.attrs.get("pass2_frac", 0.25))
        is_rr = (prec == "nvfp4_adaptive_rr")
        if is_rr:
            # Russian Roulette pass-2 scales use node-dependent seed; only share deterministic adaptive
            return None
        return ("adaptive", tm, round(frac, 6), M, K)
    if prec == "nvfp4_mixed":
        return ("bs", 0, tm, M, K)
    if prec == "nvfp4_pair_glu":
        return ("bs", 1, tm, M, K)
    if prec in _BASE_MODE_MAP:
        return ("bs", _BASE_MODE_MAP[prec], tm, M, K)
    return None


def _bwd_modes_for_node(node: Node) -> tuple[int, int] | None:
    """Return (dx_mode, dw_mode) for BWD_GEMM if it uses standard block-scaled dX & dW."""
    if node.op != OpKind.BWD_GEMM:
        return None
    n_dy = int(node.attrs.get("n_out_grads", 1))
    x, w = node.inputs[n_dy], node.inputs[n_dy + 1]
    M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
    if min(M, N, K) < 128:
        return None
    p_dx = _resolve_gemm_prec(node, M, K, N)
    p_dw = _resolve_gemm_prec(node, N, K, M)
    if p_dx != p_dw or p_dx not in _DUAL_BWD_PRECS:
        return None
    if p_dx == "nvfp4_adaptive" and bool(node.attrs.get("adaptive_bwd", False)):
        return None
    if p_dx in _BASE_MODE_MAP:
        m = _BASE_MODE_MAP[p_dx]
        return (m, m)
    # All advanced mixed/adaptive modes use (dX=1 nvfp4_sp, dW=3 mxfp8_sp)
    return (1, 3)


def _color_intervals(intervals: list[tuple[int, int, object]]) -> list[tuple[int, object]]:
    """Greedy interval coloring: returns (slot_id, payload) with minimum concurrent cache slots."""
    ordered = sorted(intervals, key=lambda x: (x[0], x[1]))
    slot_ends: list[int] = []
    out: list[tuple[int, object]] = []
    for start, end, payload in ordered:
        chosen = -1
        for sid, s_end in enumerate(slot_ends):
            if s_end < start:
                chosen = sid
                slot_ends[sid] = end
                break
        if chosen < 0:
            chosen = len(slot_ends)
            slot_ends.append(end)
        out.append((chosen, payload))
    return out


def _plan_norm_fwd_quant(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    node_pos: dict[int, int],
    graph_out_ids: set[int],
    next_fwd_slot: int,
) -> int:
    """Fuse RMSNORM / RES_RMSNORM -> direct GEMM operand A quantization into shared qcache slots."""
    new_intervals: list[tuple[int, int, tuple[Node, list[Node], tuple, bool]]] = []
    for idx, nd in enumerate(nodes):
        if nd.is_backward or nd.op not in (OpKind.RMSNORM, OpKind.RES_RMSNORM):
            continue
        if str(nd.attrs.get("out_quant", "bf16") or "bf16").lower() != "bf16":
            continue
        normed = nd.outputs[0]
        if len(normed.shape) < 2 or normed.dtype != "bf16":
            continue
        M, K = numel(normed.shape[:-1]), normed.shape[-1]
        if M < 64 or K > 4096 or (K % 16) != 0:
            continue
        all_cons = cons.get(normed.id, [])
        fwd_gemms = [
            c for c in all_cons
            if c.op in (OpKind.GEMM, OpKind.GEMM_HORIZ) and not c.is_backward and c.inputs[0].id == normed.id and c.stream == nd.stream
        ]
        if not fwd_gemms:
            continue
        sigs = [_fwd_x_quant_sig(c) for c in fwd_gemms]
        sig0 = sigs[0]
        if sig0 is None or sig0[0] != "bs" or sig0[1] not in (0, 2) or any(s != sig0 for s in sigs):
            continue
        need_bf16 = (len(all_cons) > len(fwd_gemms)) or (normed.id in graph_out_ids)
        # If Rule 1 already assigned a shared slot to these siblings, reuse that exact slot directly!
        existing_slot = fwd_gemms[0].attrs.get("_fwd_x_qcache")
        if existing_slot is not None and all(c.attrs.get("_fwd_x_qcache", (None, -1))[1] == existing_slot[1] for c in fwd_gemms):
            _, mode, tm, sm, sk = sig0
            slot_id = existing_slot[1]
            nd.attrs["_fused_norm_gemm_q"] = (slot_id, mode, tm, sm, sk, need_bf16)
            if not need_bf16:
                nd.attrs["_dead_outputs"] = [0]
            for c in fwd_gemms:
                c.attrs["_fwd_x_qcache"] = ("get", slot_id)
        elif all("_fwd_x_qcache" not in c.attrs for c in fwd_gemms):
            end_idx = max(node_pos[c.id] for c in fwd_gemms)
            new_intervals.append((idx, end_idx, (nd, fwd_gemms, sig0, need_bf16)))

    max_used = next_fwd_slot - 1
    for rel_slot, (norm_nd, fwd_gemms, sig0, need_bf16) in _color_intervals(new_intervals):
        slot_id = next_fwd_slot + rel_slot
        max_used = max(max_used, slot_id)
        _, mode, tm, sm, sk = sig0
        norm_nd.attrs["_fused_norm_gemm_q"] = (slot_id, mode, tm, sm, sk, need_bf16)
        if not need_bf16:
            norm_nd.attrs["_dead_outputs"] = [0]
        for c in fwd_gemms:
            c.attrs["_fwd_x_qcache"] = ("get", slot_id)
    return max_used + 1


def _plan_qk_rope_attn_pack(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    graph_out_ids: set[int],
) -> None:
    """Fuse QK_NORM_ROPE / 2-out ROPE directly into dense d64/d128 ATTN NVFP4 pack."""
    from modeltape.ops.attention.config import meta_kw, nvfp4_dense_bucket, resolve_attn_mode

    for nd in nodes:
        if nd.is_backward or nd.op not in (OpKind.QK_NORM_ROPE, OpKind.ROPE):
            continue
        if len(nd.outputs) != 2:
            continue
        q_out, k_out = nd.outputs[0], nd.outputs[1]
        if q_out.dtype != "bf16" or k_out.dtype != "bf16":
            continue
        if len(q_out.shape) != 3 or len(k_out.shape) != 3:
            continue
        T, Hq, Dh = q_out.shape
        T2, Hkv, Dh2 = k_out.shape
        if T != T2 or Dh != Dh2 or Dh not in (64, 128) or Hq <= 0 or Hkv <= 0:
            continue
        if int(nd.attrs.get("rotary_dim", Dh)) != Dh or bool(nd.attrs.get("interleaved", False)):
            continue

        q_cons = cons.get(q_out.id, [])
        k_cons = cons.get(k_out.id, [])
        attn_matches: list[tuple[Node, int]] = []
        for c in q_cons:
            if c.is_backward or c.op != OpKind.ATTN or c.stream != nd.stream or c.recompute_group != nd.recompute_group:
                continue
            pos, kws = meta_kw(c, c.inputs)
            if len(pos) < 3 or pos[0].id != q_out.id or pos[1].id != k_out.id or "indices" in kws:
                continue
            D_v = pos[2].shape[-1]
            mode = resolve_attn_mode(c, T, Dh, D_v, False)
            if mode not in ("nvfp4", "nvfp4_qat"):
                continue
            bkt = nvfp4_dense_bucket(Dh, D_v, mode)
            if bkt not in ("d64", "d128"):
                continue
            d_pad = 64 if bkt == "d64" else 128
            if Dh != d_pad:
                continue
            attn_matches.append((c, d_pad))

        if len(attn_matches) != 1:
            continue
        attn_nd, d_pad = attn_matches[0]
        if attn_nd.attrs.get("_skip_qk_pack"):
            continue
        attn_out_id = attn_nd.outputs[0].id

        def _only_attn_and_bwd(val_id: int, v_cons: list[Node]) -> bool:
            if val_id in graph_out_ids:
                return False
            for c in v_cons:
                if c.id == attn_nd.id:
                    continue
                if c.op == OpKind.BWD_ATTN and c.stream == attn_nd.stream:
                    n_dy = int(c.attrs.get("n_out_grads", 1))
                    n_in = int(c.attrs.get("n_fwd_ins", 0))
                    if len(c.inputs) > n_dy + n_in and c.inputs[n_dy + n_in].id == attn_out_id:
                        continue
                return False
            return True

        need_q_bf16 = not _only_attn_and_bwd(q_out.id, q_cons)
        need_k_bf16 = not _only_attn_and_bwd(k_out.id, k_cons)
        dead: list[int] = []
        if not need_q_bf16:
            dead.append(0)
        if not need_k_bf16:
            dead.append(1)
        if dead:
            nd.attrs["_dead_outputs"] = dead
        nd.attrs["_fused_attn_qk_pack"] = (attn_out_id, d_pad, need_q_bf16, need_k_bf16)
        attn_nd.attrs["_skip_qk_pack"] = True


def plan_quant_sharing(graph: IRGraph) -> IRGraph:
    """Annotate SSA graph with zero-copy shared quant cache slots and gated-act <-> quant fusions."""
    nodes = graph.nodes
    if not nodes:
        return graph

    cons = graph.value_consumers()
    param_grad_ids = {v.id for v in graph.param_grads.values()}
    graph_out_ids = {v.id for v in graph.outputs}

    # 1. Shared Forward `X` quantization across sibling GEMMs (Q/K/V, gate/up, etc.)
    fwd_groups: dict[tuple, list[tuple[int, Node]]] = {}
    for idx, nd in enumerate(nodes):
        if nd.is_backward or nd.op not in (OpKind.GEMM, OpKind.GEMM_HORIZ):
            continue
        sig = _fwd_x_quant_sig(nd)
        if sig is None:
            continue
        key = (nd.inputs[0].id, nd.stream, nd.recompute_group, sig)
        fwd_groups.setdefault(key, []).append((idx, nd))

    fwd_intervals: list[tuple[int, int, tuple[tuple, list[tuple[int, Node]]]]] = []
    for key, members in fwd_groups.items():
        if len(members) >= 2:
            fwd_intervals.append((members[0][0], members[-1][0], (key, members)))

    for slot_id, (_, members) in _color_intervals(fwd_intervals):
        for k, (_, nd) in enumerate(members):
            nd.attrs["_fwd_x_qcache"] = ("put" if k == 0 else "get", slot_id)

    # 2. Shared Backward `dW` `X` quantization across sibling BWD_GEMMs
    bwd_x_groups: dict[tuple, list[tuple[int, Node]]] = {}
    for idx, nd in enumerate(nodes):
        if nd.op != OpKind.BWD_GEMM:
            continue
        diff_indices = [int(k) for k in nd.attrs.get("diff_indices", ())]
        if 1 not in diff_indices:
            continue
        modes = _bwd_modes_for_node(nd)
        if modes is None:
            continue
        _, dw_mode = modes
        n_dy = int(nd.attrs.get("n_out_grads", 1))
        x_val = nd.inputs[n_dy]
        M, K = numel(x_val.shape[:-1]), x_val.shape[-1]
        key = (x_val.id, nd.stream, dw_mode, M, K)
        bwd_x_groups.setdefault(key, []).append((idx, nd))

    bwd_x_intervals: list[tuple[int, int, tuple[tuple, list[tuple[int, Node]]]]] = []
    for key, members in bwd_x_groups.items():
        if len(members) >= 2:
            bwd_x_intervals.append((members[0][0], members[-1][0], (key, members)))

    for slot_id, (_, members) in _color_intervals(bwd_x_intervals):
        for k, (_, nd) in enumerate(members):
            nd.attrs["_dw_x_qcache"] = ("put" if k == 0 else "get", slot_id)

    # 3. Fused Forward `FUSED_GATED_ACT -> GEMM(h, w_d)` direct quantization (and dual fwd+bwd when h is private!)
    fwd_ga_intervals: list[tuple[int, int, tuple[Node, Node, Node | None, tuple, bool]]] = []
    node_pos = {nd.id: idx for idx, nd in enumerate(nodes)}
    for idx, nd in enumerate(nodes):
        if nd.op != OpKind.FUSED_GATED_ACT or nd.is_backward:
            continue
        if str(nd.attrs.get("ckpt_dtype", "bf16") or "bf16").lower() != "bf16":
            continue
        if str(nd.attrs.get("out_quant", "bf16") or "bf16").lower() != "bf16":
            continue
        h_val = nd.outputs[0]
        if len(h_val.shape) < 2 or h_val.dtype != "bf16":
            continue
        all_h_cons = cons.get(h_val.id, [])
        fwd_gemm_cons = [c for c in all_h_cons if c.op == OpKind.GEMM and not c.is_backward]
        if len(fwd_gemm_cons) != 1:
            continue
        gemm_nd = fwd_gemm_cons[0]
        if gemm_nd.inputs[0].id != h_val.id or gemm_nd.stream != nd.stream:
            continue
        if "_fwd_x_qcache" in gemm_nd.attrs:
            continue
        sig = _fwd_x_quant_sig(gemm_nd)
        if sig is None:
            continue
        K = sig[-1]
        if (K % 16) != 0:
            continue

        # Check if the ONLY other consumer of `h` is the matching BWD_GEMM (for dW) with matching dense mode!
        bwd_pair: Node | None = None
        if (
            sig[0] == "bs"
            and sig[1] in (0, 2)
            and len(all_h_cons) == 2
            and h_val.id not in graph_out_ids
            and (sig[-2] % 16 == 0)
        ):
            other = all_h_cons[0] if all_h_cons[1].id == gemm_nd.id else all_h_cons[1]
            if (
                other.op == OpKind.BWD_GEMM
                and other.stream == nd.stream
                and "_dw_x_qcache" not in other.attrs
                and set(int(k) for k in other.attrs.get("diff_indices", ())) == {0, 1}
            ):
                n_dy_o = int(other.attrs.get("n_out_grads", 1))
                b_modes = _bwd_modes_for_node(other)
                if (
                    len(other.inputs) > n_dy_o
                    and other.inputs[n_dy_o].id == h_val.id
                    and b_modes is not None
                    and b_modes[1] == sig[1]
                ):
                    bwd_pair = other

        need_bf16 = (bwd_pair is None) and ((len(all_h_cons) > 1) or (h_val.id in graph_out_ids))
        fwd_ga_intervals.append((idx, node_pos[gemm_nd.id], (nd, gemm_nd, bwd_pair, sig, need_bf16)))

    next_fwd_slot = 1 + max((s for s, _ in _color_intervals(fwd_intervals)), default=-1)
    max_ga_slot = next_fwd_slot - 1
    for rel_slot, (ga_nd, gemm_nd, bwd_pair, sig, need_bf16) in _color_intervals(fwd_ga_intervals):
        slot_id = next_fwd_slot + rel_slot
        max_ga_slot = max(max_ga_slot, slot_id)
        if bwd_pair is not None:
            _, mode, tm, M, K = sig
            ga_nd.attrs["_fused_fwd_dual_gemm_q"] = (slot_id, mode, tm, M, K)
            ga_nd.attrs["_dead_outputs"] = [0]
            bwd_pair.attrs["_dw_x_aux_id"] = ga_nd.outputs[0].id
        elif sig[0] == "adaptive":
            _, tm, frac, M, K = sig
            ga_nd.attrs["_fused_fwd_gemm_q"] = (slot_id, 4, tm, frac, M, K, need_bf16)
            if not need_bf16:
                ga_nd.attrs["_dead_outputs"] = [0]
        else:
            _, mode, tm, M, K = sig
            ga_nd.attrs["_fused_fwd_gemm_q"] = (slot_id, mode, tm, 0.0, M, K, need_bf16)
            if not need_bf16:
                ga_nd.attrs["_dead_outputs"] = [0]
        gemm_nd.attrs["_fwd_x_qcache"] = ("get", slot_id)

    # 3b. Fused Forward `RMSNORM / RES_RMSNORM -> GEMM` direct quantization (eliminates BF16 re-read!)
    _plan_norm_fwd_quant(nodes, cons, node_pos, graph_out_ids, max_ga_slot + 1)

    # 3c. Fused Forward `QK_NORM_ROPE / ROPE -> ATTN` direct NVFP4 pack (eliminates BF16 Q_r/K_r DRAM round-trip!)
    _plan_qk_rope_attn_pack(nodes, cons, graph_out_ids)

    # 4. Fused Backward `BWD_FUSED_GATED_ACT -> (BWD_GEMM_g, BWD_GEMM_u)` dual-dy quantization!
    #    Eliminates writing AND re-reading BF16 `dg` and `du` completely across all 5 precision pairs.
    bwd_ga_intervals: list[tuple[int, int, tuple[Node, Node, Node, int, int, int, int]]] = []
    for idx, nd in enumerate(nodes):
        if nd.op != OpKind.BWD_FUSED_GATED_ACT:
            continue
        if str(nd.attrs.get("ckpt_dtype", "bf16") or "bf16").lower() != "bf16":
            continue
        diff_indices = [int(k) for k in nd.attrs.get("diff_indices", ())]
        if diff_indices != [0, 1] or len(nd.outputs) != 2:
            continue
        dg_val, du_val = nd.outputs[0], nd.outputs[1]
        if dg_val.dtype != "bf16" or du_val.dtype != "bf16" or len(dg_val.shape) < 2:
            continue
        if dg_val.id in param_grad_ids or du_val.id in param_grad_ids or dg_val.id in graph_out_ids or du_val.id in graph_out_ids:
            continue
        cg = cons.get(dg_val.id, [])
        cu = cons.get(du_val.id, [])
        if len(cg) != 1 or len(cu) != 1:
            continue
        bg, bu = cg[0], cu[0]
        if bg.id == bu.id or bg.op != OpKind.BWD_GEMM or bu.op != OpKind.BWD_GEMM:
            continue
        if bg.stream != nd.stream or bu.stream != nd.stream:
            continue
        if bg.inputs[0].id != dg_val.id or bu.inputs[0].id != du_val.id:
            continue
        if set(int(k) for k in bg.attrs.get("diff_indices", ())) != {0, 1}:
            continue
        if set(int(k) for k in bu.attrs.get("diff_indices", ())) != {0, 1}:
            continue
        mg = _bwd_modes_for_node(bg)
        mu = _bwd_modes_for_node(bu)
        if mg is None or mg != mu:
            continue
        n_dy_g = int(bg.attrs.get("n_out_grads", 1))
        n_dy_u = int(bu.attrs.get("n_out_grads", 1))
        xg, wg = bg.inputs[n_dy_g], bg.inputs[n_dy_g + 1]
        xu, wu = bu.inputs[n_dy_u], bu.inputs[n_dy_u + 1]
        M, K_g, N = numel(xg.shape[:-1]), xg.shape[-1], wg.shape[0]
        M2, K_u, N2 = numel(xu.shape[:-1]), xu.shape[-1], wu.shape[0]
        if M != M2 or N != N2 or min(M, N, K_g, K_u) < 128:
            continue
        tm_dx_g, tm_dw_g = _choose_tm(M, K_g), _choose_tm(N, K_g)
        tm_dx_u, tm_dw_u = _choose_tm(M, K_u), _choose_tm(N, K_u)
        if tm_dx_g != tm_dx_u or tm_dw_g != tm_dw_u:
            continue
        end_idx = max(node_pos[bg.id], node_pos[bu.id])
        bwd_ga_intervals.append((idx, end_idx, (nd, bg, bu, mg[0], mg[1], tm_dx_g, tm_dw_g)))

    for pair_slot, (ga_nd, bg, bu, dx_m, dw_m, tm_dx, tm_dw) in _color_intervals(bwd_ga_intervals):
        slot_g = pair_slot * 2
        slot_u = pair_slot * 2 + 1
        ga_nd.attrs["_fused_bwd_dy_quant"] = (slot_g, slot_u, dx_m, dw_m, tm_dx, tm_dw, bg.id, bu.id)
        bg.attrs["_dy_dual_qcache"] = slot_g
        bu.attrs["_dy_dual_qcache"] = slot_u

    return graph
