"""Compiler pass: fuse single-consumer pointwise / FUSED_ELEMWISE DAGs into block-scaled GEMM epilogues.

Architecture-invariant pass (runs after `plan_quant_sharing`, before `plan_l2_token_chunking`):
  - Matches ANY forward (or recomputed) block-scaled `GEMM` whose output `y` is consumed solely by
    a pointwise op or pointwise `FUSED_ELEMWISE` DAG (e.g., `+ bias`, Gemma logit softcap
    `cap * tanh((y + b) / cap)`, weighted multi-skip `0.7*x0 + 0.3*x1 + y + b`, activations, clamps).
  - Never disrupts built-in `GEMM -> RES_RMSNORM` / `GEMM + res` (`_fused_res_add_in_idx`) or
    0-BF16 direct quant sinks (`_fused_ew_fwd_q`), because both are planned first and skipped here.
  - Compiles via `modeltape.codegen.gemm_epilogue` straight into `mt_gemm_blockscaled_impl` with
    0 B register spills and preserved `UTMASTG.2D` TMA stores for unary / scalar / `row1d` epilogues.
"""

from __future__ import annotations

from modeltape.codegen.gemm_epilogue import GemmEpilogueSpec
from modeltape.ir.graph import IRGraph, Node, Value, numel
from modeltape.ir.ops import ELEMWISE_POINTWISE_OPS, OpKind
from modeltape.ir.passes.fuse_elemwise import SubOp
from modeltape.ir.passes.quant_share import _BASE_MODE_MAP, _resolve_gemm_prec

_SUPPORTED_EPI_OPS: frozenset[OpKind] = ELEMWISE_POINTWISE_OPS - frozenset({OpKind.DROPOUT})
_SUPPORTED_GEMM_PRECS: frozenset[str] = frozenset(_BASE_MODE_MAP) | frozenset({"nvfp4_mixed", "nvfp4_pair_glu"})


def _classify_epi_input(ev: Value, y_shape: tuple[int, ...], N: int) -> str | None:
    if ev.dtype not in ("bf16", "f32"):
        return None
    if ev.shape in ((), (1,)):
        return "scalar"
    if len(ev.shape) == 1 and int(ev.shape[0]) == N:
        return "row1d"
    if ev.shape == y_shape:
        return "full"
    return None


def _extract_epilogue_spec(
    c_nd: Node,
    y: Value,
    N: int,
    prod_pos: dict[int, int],
    gemm_idx: int,
) -> tuple[GemmEpilogueSpec, tuple[Value, ...]] | None:
    """Build (GemmEpilogueSpec, extra_input_values) if `c_nd` can legally fuse into `GEMM`."""
    if c_nd.op == OpKind.FUSED_ELEMWISE:
        if c_nd.attrs.get("has_dropout"):
            return None
        sub_ops: list[SubOp] = list(c_nd.attrs.get("sub_ops", ()))
        if not sub_ops or any(s.op not in _SUPPORTED_EPI_OPS for s in sub_ops):
            return None
        y_slots = [i for i, iv in enumerate(c_nd.inputs) if iv.id == y.id]
        if len(y_slots) != 1:
            return None
        gemm_slot = y_slots[0]
        out_slot = int(c_nd.attrs["out_slot"])
        raw_extras = [(i, iv) for i, iv in enumerate(c_nd.inputs) if i != gemm_slot]
    elif c_nd.op in _SUPPORTED_EPI_OPS:
        slot_of: dict[int, int] = {y.id: 0}
        raw_extras = []
        for iv in c_nd.inputs:
            if iv.id not in slot_of:
                s = len(slot_of)
                slot_of[iv.id] = s
                raw_extras.append((s, iv))
        in_slots = tuple(slot_of[iv.id] for iv in c_nd.inputs)
        out_slot = len(slot_of)
        sub_ops = [SubOp(op=c_nd.op, in_slots=in_slots, out_slot=out_slot, attrs=dict(c_nd.attrs))]
        gemm_slot = 0
    else:
        return None

    if len(raw_extras) > 4:
        return None

    extra_slots: list[int] = []
    extra_kinds: list[str] = []
    extra_dtypes: list[str] = []
    extra_vals: list[Value] = []
    for s, ev in raw_extras:
        if ev.id in prod_pos and prod_pos[ev.id] >= gemm_idx:
            return None
        kd = _classify_epi_input(ev, y.shape, N)
        if kd is None:
            return None
        extra_slots.append(s)
        extra_kinds.append(kd)
        extra_dtypes.append(ev.dtype)
        extra_vals.append(ev)

    spec = GemmEpilogueSpec(
        sub_ops=tuple(sub_ops),
        gemm_slot=gemm_slot,
        out_slot=out_slot,
        extra_slots=tuple(extra_slots),
        extra_kinds=tuple(extra_kinds),
        extra_dtypes=tuple(extra_dtypes),
    )
    return spec, tuple(extra_vals)


def fuse_gemm_epilogue(graph: IRGraph) -> IRGraph:
    """Fold eligible single-consumer pointwise ops / FUSED_ELEMWISE DAGs into block-scaled GEMMs."""
    nodes = graph.nodes
    if not nodes:
        return graph

    cons = graph.value_consumers()
    node_pos = {nd.id: idx for idx, nd in enumerate(nodes)}
    prod_pos = {o.id: idx for idx, nd in enumerate(nodes) for o in nd.outputs}
    waited_ids = {wid for nd in nodes for wid in nd.wait_nodes}
    protected_ids = (
        {v.id for v in graph.outputs}
        | {v.id for v in graph.param_grads.values()}
        | {v.id for v in graph.input_grads.values()}
    )
    dead_ids: set[int] = set()

    for idx, nd in enumerate(nodes):
        if nd.id in dead_ids or nd.op != OpKind.GEMM or len(nd.inputs) != 2 or len(nd.outputs) != 1:
            continue
        is_recomp = bool(nd.attrs.get("_recomputed", False))
        if nd.is_backward and not is_recomp:
            continue
        if str(nd.attrs.get("epilogue", "") or "").strip():
            continue
        if (
            "_fused_res_add_in_idx" in nd.attrs
            or "_fused_gemm_epilogue" in nd.attrs
            or nd.attrs.get("_inplace_aliases")
        ):
            continue

        y = nd.outputs[0]
        if y.dtype != "bf16" or len(y.shape) < 2 or y.id in protected_ids:
            continue
        x, w = nd.inputs[0], nd.inputs[1]
        M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
        if min(M, N, K) < 64:
            continue
        prec = _resolve_gemm_prec(nd, M, N, K)
        if prec not in _SUPPORTED_GEMM_PRECS:
            continue

        c_list = cons.get(y.id, [])
        if len(c_list) != 1:
            continue
        c_nd = c_list[0]
        if c_nd.id in dead_ids or c_nd.stream != nd.stream:
            continue
        if c_nd.wait_nodes or c_nd.id in waited_ids:
            continue
        if c_nd.is_backward != nd.is_backward:
            continue
        if (
            "_fused_ew_fwd_q" in c_nd.attrs
            or "_fused_norm_gemm_q" in c_nd.attrs
            or "_fused_norm_dual_gemm_q" in c_nd.attrs
            or c_nd.attrs.get("_inplace_aliases")
        ):
            continue
        if len(c_nd.outputs) != 1:
            continue
        z = c_nd.outputs[0]
        if z.dtype != "bf16" or z.shape != y.shape:
            continue

        c_pos = node_pos[c_nd.id]
        if c_pos <= idx or any(n.attrs.get("_inplace_aliases") for n in nodes[idx:c_pos]):
            continue

        extracted = _extract_epilogue_spec(c_nd, y, N, prod_pos, idx)
        if extracted is None:
            continue
        spec, extra_vals = extracted

        nd.inputs = nd.inputs + extra_vals
        nd.outputs = (z,)
        nd.attrs["_fused_gemm_epilogue"] = spec
        dead_ids.add(c_nd.id)

    if dead_ids:
        graph.nodes = [nd for nd in nodes if nd.id not in dead_ids]
    return graph
