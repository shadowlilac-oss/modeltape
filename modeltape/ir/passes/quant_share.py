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
    """Return canonical quant signature for forward GEMM operand A (X), or None if not cacheable."""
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
        if nd.is_backward or nd.op != OpKind.GEMM:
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

    # 3. Fused Forward `FUSED_GATED_ACT -> GEMM(h, w_d)` direct quantization (adaptive, nvfp4, mxfp8)
    fwd_ga_intervals: list[tuple[int, int, tuple[Node, Node, tuple, bool]]] = []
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
        need_bf16 = (len(all_h_cons) > 1) or (h_val.id in graph_out_ids)
        fwd_ga_intervals.append((idx, node_pos[gemm_nd.id], (nd, gemm_nd, sig, need_bf16)))

    next_fwd_slot = 1 + max((s for s, _ in _color_intervals(fwd_intervals)), default=-1)
    for rel_slot, (ga_nd, gemm_nd, sig, need_bf16) in _color_intervals(fwd_ga_intervals):
        slot_id = next_fwd_slot + rel_slot
        if sig[0] == "adaptive":
            _, tm, frac, M, K = sig
            ga_nd.attrs["_fused_fwd_gemm_q"] = (slot_id, 4, tm, frac, M, K, need_bf16)
        else:
            _, mode, tm, M, K = sig
            ga_nd.attrs["_fused_fwd_gemm_q"] = (slot_id, mode, tm, 0.0, M, K, need_bf16)
        gemm_nd.attrs["_fwd_x_qcache"] = ("get", slot_id)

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
