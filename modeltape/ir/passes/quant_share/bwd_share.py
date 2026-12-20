"""Backward dual-dy quantization sharing for gated-act, residual RMSNorm, RoPE, and universal elementwise ops."""

from __future__ import annotations

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ir.passes.quant_share.common import (
    _bind_dy_qcache_slot,
    _bwd_modes_for_node,
    _choose_tm,
    _color_intervals,
    _unwrap_single_view_consumer,
)


def _match_bwd_gemm_dy_consumer(
    dy_val,
    cons_nd: Node,
    stream,
) -> tuple[Node, int | None, int, int, int, int, int] | None:
    """Match a BWD_GEMM or BWD_GEMM_HORIZ consuming `dy_val` as an eligible dual-dy operand.

    Returns (consumer_nd, sib_idx_or_None, dx_mode, dw_mode, tm_dx, tm_dw, seed_id).
    """
    if cons_nd.stream != stream:
        return None
    if cons_nd.op == OpKind.BWD_GEMM:
        if "_dy_dual_qcache" in cons_nd.attrs:
            return None
        if int(cons_nd.attrs.get("n_out_grads", 1)) != 1 or cons_nd.inputs[0].id != dy_val.id:
            return None
        if set(int(k) for k in cons_nd.attrs.get("diff_indices", ())) != {0, 1}:
            return None
        modes = _bwd_modes_for_node(cons_nd)
        if modes is None or modes[0] == 6 or modes[1] == 6:
            return None
        x, w = cons_nd.inputs[1], cons_nd.inputs[2]
        M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
        if min(M, N, K) < 128:
            return None
        return (cons_nd, None, modes[0], modes[1], _choose_tm(M, K), _choose_tm(N, K), int(cons_nd.id))
    if cons_nd.op == OpKind.BWD_GEMM_HORIZ:
        G = int(cons_nd.attrs.get("_horiz_g", 0))
        dx_m = int(cons_nd.attrs.get("_horiz_dx_mode", -1))
        dw_m = int(cons_nd.attrs.get("_horiz_dw_mode", -1))
        if G < 2 or dx_m not in (0, 2, 5) or dw_m not in (0, 2, 5):
            return None
        dy_slice = cons_nd.inputs[1 : 1 + G]
        sib_idx = next((i for i, v in enumerate(dy_slice) if v.id == dy_val.id), -1)
        if sib_idx < 0:
            return None
        slots_map = cons_nd.attrs.get("_dy_dual_qcache_slots") or {}
        if sib_idx in slots_map:
            return None
        x = cons_nd.inputs[0]
        n_list = [int(w.shape[0]) for w in cons_nd.inputs[1 + G : 1 + 2 * G]]
        M, K, N_g, n_tot = numel(x.shape[:-1]), x.shape[-1], n_list[sib_idx], sum(n_list)
        if min(M, N_g, K) < 128:
            return None
        orig_ids = cons_nd.attrs.get("_orig_node_ids")
        seed_id = int(orig_ids[sib_idx]) if (orig_ids and sib_idx < len(orig_ids)) else (int(cons_nd.id) * 4 + sib_idx)
        return (cons_nd, sib_idx, dx_m, dw_m, _choose_tm(M, K), _choose_tm(n_tot, K), seed_id)
    return None


def _plan_gated_act_bwd_quant(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    node_pos: dict[int, int],
    param_grad_ids: set[int],
    graph_out_ids: set[int],
) -> int:
    """Rule 4: Fused backward `BWD_FUSED_GATED_ACT -> (BWD_GEMM_g, BWD_GEMM_u) or BWD_GEMM_HORIZ` dual-dy quant."""
    bwd_ga_intervals: list[tuple[int, int, tuple]] = []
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
        if (
            dg_val.id in param_grad_ids
            or du_val.id in param_grad_ids
            or dg_val.id in graph_out_ids
            or du_val.id in graph_out_ids
        ):
            continue
        cg = cons.get(dg_val.id, [])
        cu = cons.get(du_val.id, [])
        if len(cg) != 1 or len(cu) != 1:
            continue
        bg, bu = cg[0], cu[0]
        if bg.stream != nd.stream or bu.stream != nd.stream:
            continue

        # Case A: Both dg & du feed the SAME fused BWD_GEMM_HORIZ (e.g. gate_proj + up_proj backward!)
        if bg.id == bu.id and bg.op == OpKind.BWD_GEMM_HORIZ:
            bhz = bg
            G = int(bhz.attrs.get("_horiz_g", 0))
            dx_m = int(bhz.attrs.get("_horiz_dx_mode", -1))
            dw_m = int(bhz.attrs.get("_horiz_dw_mode", -1))
            if G < 2 or dx_m not in (0, 2, 5) or dw_m not in (0, 2, 5):
                continue
            dy_slice = bhz.inputs[1 : 1 + G]
            idx_g = next((i for i, v in enumerate(dy_slice) if v.id == dg_val.id), -1)
            idx_u = next((i for i, v in enumerate(dy_slice) if v.id == du_val.id), -1)
            if idx_g < 0 or idx_u < 0 or idx_g == idx_u:
                continue
            x_val = bhz.inputs[0]
            n_list = [int(w.shape[0]) for w in bhz.inputs[1 + G : 1 + 2 * G]]
            M, K = numel(x_val.shape[:-1]), x_val.shape[-1]
            Ng, Nu, n_tot = n_list[idx_g], n_list[idx_u], sum(n_list)
            if Ng != Nu or min(M, Ng, K) < 128:
                continue
            tm_dx, tm_dw = _choose_tm(M, K), _choose_tm(n_tot, K)
            bwd_ga_intervals.append((idx, node_pos[bhz.id], ("horiz", nd, bhz, idx_g, idx_u, dx_m, dw_m, tm_dx, tm_dw)))
            continue

        # Case B: Separate BWD_GEMM_g and BWD_GEMM_u
        if bg.id == bu.id or bg.op != OpKind.BWD_GEMM or bu.op != OpKind.BWD_GEMM:
            continue
        if bg.inputs[0].id != dg_val.id or bu.inputs[0].id != du_val.id:
            continue
        if set(int(k) for k in bg.attrs.get("diff_indices", ())) != {0, 1}:
            continue
        if set(int(k) for k in bu.attrs.get("diff_indices", ())) != {0, 1}:
            continue
        mg = _bwd_modes_for_node(bg)
        mu = _bwd_modes_for_node(bu)
        if mg is None or mg != mu or mg[0] == 6 or mg[1] == 6:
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
        bwd_ga_intervals.append((idx, end_idx, ("pair", nd, bg, bu, mg[0], mg[1], tm_dx_g, tm_dw_g)))

    next_dy_slot = 0
    for pair_slot, payload in _color_intervals(bwd_ga_intervals):
        slot_g = pair_slot * 2
        slot_u = pair_slot * 2 + 1
        next_dy_slot = max(next_dy_slot, slot_u + 1)
        if payload[0] == "horiz":
            _, ga_nd, bhz, idx_g, idx_u, dx_m, dw_m, tm_dx, tm_dw = payload
            orig_ids = bhz.attrs.get("_orig_node_ids")
            id_g = int(orig_ids[idx_g]) if (orig_ids and idx_g < len(orig_ids)) else (bhz.id * 4 + idx_g)
            id_u = int(orig_ids[idx_u]) if (orig_ids and idx_u < len(orig_ids)) else (bhz.id * 4 + idx_u)
            ga_nd.attrs["_fused_bwd_dy_quant"] = (slot_g, slot_u, dx_m, dw_m, tm_dx, tm_dw, id_g, id_u)
            _bind_dy_qcache_slot(bhz, idx_g, slot_g)
            _bind_dy_qcache_slot(bhz, idx_u, slot_u)
        else:
            _, ga_nd, bg, bu, dx_m, dw_m, tm_dx, tm_dw = payload
            ga_nd.attrs["_fused_bwd_dy_quant"] = (slot_g, slot_u, dx_m, dw_m, tm_dx, tm_dw, bg.id, bu.id)
            _bind_dy_qcache_slot(bg, None, slot_g)
            _bind_dy_qcache_slot(bu, None, slot_u)
    return next_dy_slot


def _plan_res_rmsnorm_bwd_quant(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    node_pos: dict[int, int],
    protected_ids: set[int],
    next_dy_slot: int,
) -> int:
    """Fuse BWD_RES_RMSNORM -> single residual BF16 write + dual-dy qcache for downstream BWD_GEMM."""
    intervals: list[tuple[int, int, tuple]] = []
    for idx, nd in enumerate(nodes):
        if nd.op != OpKind.BWD_RES_RMSNORM or len(nd.outputs) != 3:
            continue
        if [int(k) for k in nd.attrs.get("diff_indices", ())] != [0, 1, 2]:
            continue
        da_val, db_val = nd.outputs[0], nd.outputs[1]
        if da_val.dtype != "bf16" or db_val.dtype != "bf16" or len(da_val.shape) < 2:
            continue
        M, D = numel(da_val.shape[:-1]), da_val.shape[-1]
        if M < 128 or D < 128 or (D % 16) != 0:
            continue
        # Prefer fusing output 1 (branch gradient, e.g. down_proj / o_proj), else output 0
        matched = None
        for q_idx in (1, 0):
            ov = nd.outputs[q_idx]
            unw = _unwrap_single_view_consumer(ov, cons, protected_ids)
            if unw is None:
                continue
            leaf_v, c_nd = unw
            if len(leaf_v.shape) < 2 or int(leaf_v.shape[-1]) != D:
                continue
            spec = _match_bwd_gemm_dy_consumer(leaf_v, c_nd, nd.stream)
            if spec is not None:
                matched = (q_idx, spec)
                break
        if matched is None:
            continue
        q_idx, (c_nd, sib_idx, dx_m, dw_m, tm_dx, tm_dw, seed_id) = matched
        intervals.append((idx, node_pos[c_nd.id], (nd, q_idx, c_nd, sib_idx, dx_m, dw_m, tm_dx, tm_dw, seed_id)))

    max_used = next_dy_slot - 1
    for rel_slot, (nd, q_idx, c_nd, sib_idx, dx_m, dw_m, tm_dx, tm_dw, seed_id) in _color_intervals(intervals):
        slot_id = next_dy_slot + rel_slot
        max_used = max(max_used, slot_id)
        nd.attrs["_fused_bwd_res_rmsnorm_dy"] = (slot_id, q_idx, dx_m, dw_m, tm_dx, tm_dw, seed_id)
        dead = list(nd.attrs.get("_dead_outputs", ()))
        if q_idx not in dead:
            dead.append(q_idx)
        nd.attrs["_dead_outputs"] = dead
        _bind_dy_qcache_slot(c_nd, sib_idx, slot_id)
    return max_used + 1


def _plan_rope_bwd_quant(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    node_pos: dict[int, int],
    protected_ids: set[int],
    next_dy_slot: int,
) -> int:
    """Fuse 2-output BWD_ROPE (d64/d128 NeoX) -> dual-dy qcache for downstream Q/K BWD_GEMM / BWD_GEMM_HORIZ."""
    intervals: list[tuple[int, int, tuple]] = []
    for idx, nd in enumerate(nodes):
        if nd.op != OpKind.BWD_ROPE or len(nd.outputs) != 2:
            continue
        if int(nd.attrs.get("n_out_grads", 1)) != 2:
            continue
        if [int(k) for k in nd.attrs.get("diff_indices", ())] != [0, 1]:
            continue
        dq_val, dk_val = nd.outputs[0], nd.outputs[1]
        if dq_val.dtype != "bf16" or dk_val.dtype != "bf16":
            continue
        if len(dq_val.shape) != 3 or len(dk_val.shape) != 3:
            continue
        T, Hq, Dh = dq_val.shape
        T2, Hkv, Dh2 = dk_val.shape
        if T != T2 or Dh != Dh2 or Dh not in (64, 128) or T < 128:
            continue
        rdim = int(nd.attrs.get("rotary_dim", Dh))
        if rdim < 0 or rdim > Dh or (rdim % 2) != 0:
            continue
        uq = _unwrap_single_view_consumer(dq_val, cons, protected_ids)
        uk = _unwrap_single_view_consumer(dk_val, cons, protected_ids)
        if uq is None or uk is None:
            continue
        if len(uq[0].shape) < 2 or len(uk[0].shape) < 2:
            continue
        if int(uq[0].shape[-1]) != Hq * Dh or int(uk[0].shape[-1]) != Hkv * Dh:
            continue
        sq = _match_bwd_gemm_dy_consumer(uq[0], uq[1], nd.stream)
        sk = _match_bwd_gemm_dy_consumer(uk[0], uk[1], nd.stream)
        if sq is None or sk is None:
            continue
        end_idx = max(node_pos[sq[0].id], node_pos[sk[0].id])
        intervals.append((idx, end_idx, (nd, sq, sk, Dh)))

    max_used = next_dy_slot - 1
    for pair_slot, (nd, sq, sk, Dh) in _color_intervals(intervals):
        slot_q = next_dy_slot + pair_slot * 2
        slot_k = slot_q + 1
        max_used = max(max_used, slot_k)
        cq, sib_q, dx_mq, dw_mq, tm_dxq, tm_dwq, seed_q = sq
        ck, sib_k, dx_mk, dw_mk, tm_dxk, tm_dwk, seed_k = sk
        nd.attrs["_fused_bwd_rope_dy"] = (
            (slot_q, dx_mq, dw_mq, tm_dxq, tm_dwq, seed_q),
            (slot_k, dx_mk, dw_mk, tm_dxk, tm_dwk, seed_k),
            Dh,
        )
        nd.attrs["_dead_outputs"] = [0, 1]
        _bind_dy_qcache_slot(cq, sib_q, slot_q)
        _bind_dy_qcache_slot(ck, sib_k, slot_k)
    return max_used + 1


def _plan_elemwise_bwd_quant(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    node_pos: dict[int, int],
    protected_ids: set[int],
    next_dy_slot: int,
) -> int:
    """Universal codegen backward dual-dy QuantSink for ANY FUSED_ELEMWISE_BWD / BWD_LAYERNORM / BWD_RMSNORM."""
    intervals: list[tuple[int, int, tuple]] = []
    for idx, nd in enumerate(nodes):
        if nd.op not in (OpKind.FUSED_ELEMWISE_BWD, OpKind.BWD_LAYERNORM, OpKind.BWD_RMSNORM):
            continue
        if nd.attrs.get("has_dropout") or "_fused_bwd_res_rmsnorm_dy" in nd.attrs:
            continue
        dy_val = nd.inputs[0]
        if len(dy_val.shape) < 2 or dy_val.dtype != "bf16":
            continue
        M_raw, K_raw = numel(dy_val.shape[:-1]), int(dy_val.shape[-1])
        diff_indices = [int(k) for k in nd.attrs.get("diff_indices", ())]
        if len(diff_indices) != len(nd.outputs):
            continue

        # Pure pointwise FUSED_ELEMWISE_BWD with no row-reduction and no 1D broadcast tensors
        # is layout-invariant under leading-dim-preserving flattens like (T, H, Dh) -> (T, H*Dh).
        can_reinterp = False
        if nd.op == OpKind.FUSED_ELEMWISE_BWD:
            sub_ops = nd.attrs.get("sub_ops", ())
            has_rn = any(s.op in (OpKind.RMSNORM, OpKind.LAYERNORM) for s in sub_ops)
            if (
                not has_rn
                and all((v.shape == dy_val.shape or numel(v.shape) == 1) for v in nd.inputs)
                and all((v.shape == dy_val.shape or numel(v.shape) == 1) for v in nd.outputs)
            ):
                can_reinterp = True

        if not can_reinterp and (M_raw < 128 or K_raw < 128 or (K_raw % 16) != 0):
            continue

        matched_sinks: list[tuple] = []
        end_idx = idx
        eff_mk: tuple[int, int] | None = None
        for oi, (k_in, ov) in enumerate(zip(diff_indices, nd.outputs)):
            if ov.dtype != "bf16" or ov.shape != dy_val.shape:
                continue
            unw = _unwrap_single_view_consumer(ov, cons, protected_ids)
            if unw is None:
                continue
            leaf_v, c_nd = unw
            if len(leaf_v.shape) < 2:
                continue
            M_leaf, K_leaf = numel(leaf_v.shape[:-1]), int(leaf_v.shape[-1])
            if M_leaf < 128 or K_leaf < 128 or (K_leaf % 16) != 0:
                continue
            if K_leaf != K_raw:
                if not can_reinterp or int(leaf_v.shape[0]) != int(ov.shape[0]):
                    continue
            if eff_mk is not None and eff_mk != (M_leaf, K_leaf):
                continue
            spec = _match_bwd_gemm_dy_consumer(leaf_v, c_nd, nd.stream)
            if spec is None:
                continue
            _, _, dx_m, dw_m, _, _, _ = spec
            # Zero-amax block-scaled modes only: 5 (NVFP4-E8) and 2 (MXFP8)
            if dx_m not in (2, 5) or dw_m not in (2, 5):
                continue
            if eff_mk is None:
                eff_mk = (M_leaf, K_leaf)
            matched_sinks.append((oi, k_in, spec))
            end_idx = max(end_idx, node_pos[c_nd.id])

        if not matched_sinks or eff_mk is None:
            continue
        intervals.append((idx, end_idx, (nd, matched_sinks, eff_mk, (M_raw, K_raw))))

    if not intervals:
        return next_dy_slot

    slot_stride = max(len(ms) for _, _, (_, ms, _, _) in intervals)
    max_used = next_dy_slot - 1
    for color_id, (nd, matched_sinks, eff_mk, raw_mk) in _color_intervals(intervals):
        base_slot = next_dy_slot + color_id * slot_stride
        sink_specs: list[tuple] = []
        dead_ois: list[int] = list(nd.attrs.get("_dead_outputs", ()))
        for qi, (oi, k_in, (c_nd, sib_idx, dx_m, dw_m, tm_dx, tm_dw, seed_id)) in enumerate(matched_sinks):
            slot_id = base_slot + qi
            max_used = max(max_used, slot_id)
            sink_specs.append((oi, k_in, slot_id, dx_m, dw_m, tm_dx, tm_dw, seed_id))
            if oi not in dead_ois:
                dead_ois.append(oi)
            _bind_dy_qcache_slot(c_nd, sib_idx, slot_id)
        nd.attrs["_fused_ew_bwd_dy"] = tuple(sink_specs)
        if eff_mk != raw_mk:
            nd.attrs["_fused_ew_bwd_dy_shape"] = eff_mk
        nd.attrs["_dead_outputs"] = dead_ois
    return max_used + 1
