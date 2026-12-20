"""Shared precision resolvers, interval coloring, and graph-rewriting helpers for quant sharing."""

from __future__ import annotations

from modeltape.ir.graph import IRGraph, Node, Value, numel
from modeltape.ir.ops import VIEW_OPS, OpKind

_BASE_MODE_MAP: dict[str, int] = {
    "nvfp4": 0,
    "nvfp4_sparse": 1,
    "mxfp8": 2,
    "mxfp8_sparse": 3,
    "nvfp4_e8": 5,
    "fp8": 6,
}
_ADAPTIVE_FWD_PRECS = frozenset({"nvfp4_adaptive", "nvfp4_adaptive_rr", "nvfp4_adaptive_mixed"})
_DUAL_BWD_PRECS = frozenset({
    "nvfp4", "nvfp4_sparse", "mxfp8", "mxfp8_sparse", "nvfp4_e8", "fp8",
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
    ftm = node.attrs.get("_force_tm")
    if node.op == OpKind.GEMM_HORIZ and len(node.inputs) >= 3:
        x = node.inputs[0]
        M, K = numel(x.shape[:-1]), x.shape[-1]
        n_tot = sum(w.shape[0] for w in node.inputs[1:])
        tm = int(ftm) if ftm is not None else _choose_tm(M, n_tot)
        return ("bs", int(node.attrs.get("_horiz_mode", 0)), tm, M, K)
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
    tm = int(ftm) if ftm is not None else _choose_tm(M, N)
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


def _unwrap_view_chain(
    val,
    cons: dict[int, list[Node]],
    protected_ids: set[int],
    allowed_ops: frozenset[OpKind],
) -> tuple[object, Node] | None:
    """Follow 0+ single-consumer view ops in `allowed_ops` from `val` to its unique consumer."""
    cur = val
    for _ in range(8):
        if cur.id in protected_ids:
            return None
        cs = cons.get(cur.id, ())
        if len(cs) != 1:
            return None
        c = cs[0]
        if c.op in allowed_ops and len(c.outputs) == 1:
            cur = c.outputs[0]
            continue
        return cur, c
    return None


def _unwrap_view_only(val, cons: dict[int, list[Node]], protected_ids: set[int]) -> tuple[object, Node] | None:
    """Follow 0+ single-consumer identity-layout VIEW ops from `val` to its unique consumer."""
    return _unwrap_view_chain(val, cons, protected_ids, frozenset({OpKind.VIEW}))


def _unwrap_single_view_consumer(
    val,
    cons: dict[int, list[Node]],
    protected_ids: set[int],
) -> tuple[object, Node] | None:
    """Follow 0+ single-consumer VIEW_OPS from `val` to its unique downstream compute consumer."""
    return _unwrap_view_chain(val, cons, protected_ids, VIEW_OPS)


def _replace_val_in_graph(graph: IRGraph, old_id: int, new_val: Value, skip_id: int) -> None:
    """Canonical SSA value substitution across node inputs, graph outputs, and grad maps."""
    for nd in graph.nodes:
        if nd.id == skip_id:
            continue
        if any(v.id == old_id for v in nd.inputs):
            nd.inputs = tuple(new_val if v.id == old_id else v for v in nd.inputs)
    graph.outputs = [new_val if v.id == old_id else v for v in graph.outputs]
    for k, v in list(graph.param_grads.items()):
        if v.id == old_id:
            graph.param_grads[k] = new_val
    for k, v in list(graph.input_grads.items()):
        if v.id == old_id:
            graph.input_grads[k] = new_val


def _find_matching_bwd_dw_consumers(
    out_val: Value,
    fwd_gemms: list[Node],
    all_cons: list[Node],
    mode0: int,
    stream,
    M: int,
    graph_out_ids: set[int],
) -> list[Node]:
    """Return all remaining consumers if EVERY non-forward consumer is a matching dense BWD_GEMM* dW consumer."""
    if (M % 16) != 0 or out_val.id in graph_out_ids:
        return []
    fwd_ids = {c.id for c in fwd_gemms}
    rem = [c for c in all_cons if c.id not in fwd_ids]
    if not rem:
        return []
    bwd_gemms: list[Node] = []
    for c in rem:
        if c.stream != stream:
            return []
        if c.op == OpKind.BWD_GEMM_HORIZ:
            if int(c.attrs.get("_horiz_dw_mode", -1)) == mode0 and c.inputs[0].id == out_val.id:
                bwd_gemms.append(c)
            else:
                return []
        elif c.op == OpKind.BWD_GEMM:
            n_dy = int(c.attrs.get("n_out_grads", 1))
            diff_set = {int(k) for k in c.attrs.get("diff_indices", ())}
            bm = _bwd_modes_for_node(c)
            if (
                1 in diff_set
                and len(c.inputs) > n_dy
                and c.inputs[n_dy].id == out_val.id
                and bm is not None
                and bm[1] == mode0
            ):
                bwd_gemms.append(c)
            else:
                return []
        else:
            return []
    return bwd_gemms


def _bind_dy_qcache_slot(c_nd: Node, sib_idx: int | None, slot_id: int) -> None:
    """Attach a backward dual-dy qcache slot to a BWD_GEMM or BWD_GEMM_HORIZ sibling."""
    if sib_idx is None:
        c_nd.attrs["_dy_dual_qcache"] = slot_id
    else:
        slots_map = dict(c_nd.attrs.get("_dy_dual_qcache_slots") or {})
        slots_map[sib_idx] = slot_id
        c_nd.attrs["_dy_dual_qcache_slots"] = slots_map
