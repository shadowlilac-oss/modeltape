"""Compile-time reverse-mode autodiff over the SSA IRGraph (supports @recompute, shared looped weights, collectives)."""

from __future__ import annotations

from typing import Any

from modeltape.ir.graph import IRGraph, Node, Value
from modeltape.ir.ops import ELEMWISE_POINTWISE_OPS, OpKind


def _is_float_dtype(dt: str) -> bool:
    return dt in ("bf16", "f16", "f32", "fp8", "fp6", "fp4")


def _emit_grad_accum(graph: IRGraph, acc: Value | None, delta: Value, stage: int) -> Value:
    if acc is None:
        return delta
    return graph.emit(
        OpKind.GRAD_ACCUM,
        (acc, delta),
        [(f"acc_{delta.name}", delta.shape, delta.dtype)],
        stage=stage,
        is_backward=True,
    ).outputs[0]


def build_backward(graph: IRGraph) -> IRGraph:
    """Append exact reverse-mode backward nodes to `graph` (with @recompute replay & shared-param accumulation)."""
    fwd_nodes = list(graph.nodes)
    if not graph.outputs:
        return graph

    # Seed upstream cotangent = 1.0 on scalar loss output
    loss_val = graph.outputs[0]
    seed = graph.emit(
        OpKind.CONSTANT,
        (),
        [("d_loss", loss_val.shape, loss_val.dtype)],
        attrs={"value": 1.0},
        stage=fwd_nodes[-1].stage if fwd_nodes else 0,
        is_backward=True,
    ).outputs[0]

    grads: dict[int, Value] = {loss_val.id: seed}

    # Group contiguous @recompute scopes so we can re-emit their forward slice right before backward!
    recomp_slices: dict[str, list[Node]] = {}
    for nd in fwd_nodes:
        if nd.recompute_group is not None:
            recomp_slices.setdefault(nd.recompute_group, []).append(nd)
    recomputed_val_map: dict[int, Value] = {}
    recomputed_groups_done: set[str] = set()

    def resolve_val(v: Value) -> Value:
        return recomputed_val_map.get(v.id, v)

    def maybe_recompute(group: str | None) -> None:
        if group is None or group in recomputed_groups_done:
            return
        recomputed_groups_done.add(group)
        # Re-emit forward nodes in this @recompute group using boundary inputs
        for orig in recomp_slices[group]:
            remapped_in = tuple(resolve_val(v) for v in orig.inputs)
            out_specs = [(f"rc_{o.name}", o.shape, o.dtype) for o in orig.outputs]
            cloned = graph.emit(
                orig.op,
                remapped_in,
                out_specs,
                attrs={**orig.attrs, "_recomputed": True},
                stream=orig.stream,
                recompute_group=None,
                stage=orig.stage,
                is_backward=True,
            )
            for old_o, new_o in zip(orig.outputs, cloned.outputs):
                recomputed_val_map[old_o.id] = new_o

    def add_grad(v: Value, dv: Value, stage: int) -> None:
        if not _is_float_dtype(v.dtype):
            return
        grads[v.id] = _emit_grad_accum(graph, grads.get(v.id), dv, stage)

    # Walk forward nodes in reverse topological order
    for nd in reversed(fwd_nodes):
        # Check if any output of `nd` has an incoming gradient
        out_grads = [grads.get(o.id) for o in nd.outputs]
        if not any(g is not None for g in out_grads):
            continue

        if nd.recompute_group is not None:
            maybe_recompute(nd.recompute_group)

        op = nd.op
        ins = tuple(resolve_val(v) for v in nd.inputs)
        outs = tuple(resolve_val(o) for o in nd.outputs)
        st = nd.stage

        # Fill missing multi-output grads with zero constant if one sibling is live
        def req_g(idx: int) -> Value:
            g = out_grads[idx]
            if g is not None:
                return g
            o = nd.outputs[idx]
            return graph.emit(
                OpKind.CONSTANT, (), [(f"zero_{o.name}", o.shape, o.dtype)],
                attrs={"value": 0.0}, stage=st, is_backward=True,
            ).outputs[0]

        # --- Zero-copy views ---
        if op == OpKind.VIEW:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.VIEW, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs={"shape": ins[0].shape}, stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        elif op == OpKind.TRANSPOSE:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.TRANSPOSE, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs=dict(nd.attrs), stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        elif op == OpKind.SPLIT:
            dys = tuple(req_g(k) for k in range(len(nd.outputs)))
            dx = graph.emit(
                OpKind.CONCAT, dys, [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs={"dim": nd.attrs.get("dim", -1)}, stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        elif op == OpKind.CONCAT:
            dy = req_g(0)
            dim = int(nd.attrs.get("dim", -1))
            sizes = [v.shape[dim] for v in ins]
            dxs = graph.emit(
                OpKind.SPLIT, (dy,), [(f"d_{v.name}", v.shape, v.dtype) for v in ins],
                attrs={"sizes": sizes, "dim": dim}, stage=st, is_backward=True,
            ).outputs
            for iv, dx in zip(nd.inputs, dxs):
                add_grad(iv, dx, st)

        elif op == OpKind.SLICE:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.BWD_SLICE, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs={**nd.attrs, "orig_shape": ins[0].shape}, stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        # --- Collectives (exact mathematical duals on COMM stream!) ---
        elif op == OpKind.ALL_REDUCE:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.ALL_REDUCE, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs=dict(nd.attrs), stream=nd.stream, stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        elif op == OpKind.ALL_GATHER:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.REDUCE_SCATTER, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs=dict(nd.attrs), stream=nd.stream, stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        elif op == OpKind.REDUCE_SCATTER:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.ALL_GATHER, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs=dict(nd.attrs), stream=nd.stream, stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        elif op == OpKind.ALL_TO_ALL:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.ALL_TO_ALL, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs=dict(nd.attrs), stream=nd.stream, stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        elif op == OpKind.SEND:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.RECV, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs=dict(nd.attrs), stream=nd.stream, stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        elif op == OpKind.RECV:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.SEND, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs=dict(nd.attrs), stream=nd.stream, stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        # --- Fused generated elementwise / row-reduce subgraph ---
        elif op == OpKind.FUSED_ELEMWISE:
            dy = req_g(0)
            diff_indices = [k for k, v in enumerate(ins) if _is_float_dtype(v.dtype) and v.shape != (1,)]
            out_specs = [(f"d_{ins[k].name}", ins[k].shape, ins[k].dtype) for k in diff_indices]
            bwd = graph.emit(
                OpKind.FUSED_ELEMWISE_BWD,
                (dy,) + ins,
                out_specs,
                attrs={**nd.attrs, "diff_indices": diff_indices},
                stage=st,
                is_backward=True,
            )
            for k, dv in zip(diff_indices, bwd.outputs):
                add_grad(nd.inputs[k], dv, st)

        # --- Simple binary / unary pointwise ops ---
        elif op == OpKind.ADD:
            dy = req_g(0)
            if ins[0].shape == dy.shape:
                add_grad(nd.inputs[0], dy, st)
            if ins[1].shape == dy.shape:
                add_grad(nd.inputs[1], dy, st)

        elif op == OpKind.SUB:
            dy = req_g(0)
            add_grad(nd.inputs[0], dy, st)
            neg_dy = graph.emit(
                OpKind.NEG, (dy,), [(f"neg_{dy.name}", dy.shape, dy.dtype)], stage=st, is_backward=True
            ).outputs[0]
            add_grad(nd.inputs[1], neg_dy, st)

        elif op == OpKind.SCALE:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.SCALE, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs=dict(nd.attrs), stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        elif op == OpKind.NEG:
            dy = req_g(0)
            dx = graph.emit(
                OpKind.NEG, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                stage=st, is_backward=True,
            ).outputs[0]
            add_grad(nd.inputs[0], dx, st)

        elif op in ELEMWISE_POINTWISE_OPS:
            dy = req_g(0)
            diff_indices = [k for k, v in enumerate(ins) if _is_float_dtype(v.dtype) and v.shape != (1,)]
            out_specs = [(f"d_{ins[k].name}", ins[k].shape, ins[k].dtype) for k in diff_indices]
            bwd = graph.emit(
                OpKind.BWD_ELEMENTWISE,
                (dy,) + ins,
                out_specs,
                attrs={"fwd_op": op.name, "diff_indices": diff_indices, **nd.attrs},
                stage=st,
                is_backward=True,
            )
            for k, dv in zip(diff_indices, bwd.outputs):
                add_grad(nd.inputs[k], dv, st)

        # --- Macro & Pre-Fused SM121A Ops ---
        else:
            _emit_macro_backward(graph, nd, ins, outs, out_grads, req_g, add_grad, st)

    # Record final parameter & input gradients
    for pname, pval in graph.param_values.items():
        if pval.id in grads:
            g = grads[pval.id]
            g.is_grad = True
            g.grad_of_param = pname
            graph.param_grads[pname] = g

    for iv in graph.inputs:
        if iv.id in grads:
            graph.input_grads[iv.name] = grads[iv.id]

    return graph


_MACRO_BWD_MAP: dict[OpKind, OpKind] = {
    OpKind.EMBED: OpKind.BWD_EMBED,
    OpKind.GEMM: OpKind.BWD_GEMM,
    OpKind.ATTN: OpKind.BWD_ATTN,
    OpKind.SPARSE_INDEX: OpKind.BWD_SPARSE_INDEX,
    OpKind.GDN: OpKind.BWD_GDN,
    OpKind.KDA: OpKind.BWD_KDA,
    OpKind.SSD: OpKind.BWD_SSD,
    OpKind.MOE: OpKind.BWD_MOE,
    OpKind.CONV1D: OpKind.BWD_CONV1D,
    OpKind.ENGRAM: OpKind.BWD_ENGRAM,
    OpKind.MHC: OpKind.BWD_MHC,
    OpKind.ATTN_RES: OpKind.BWD_ATTN_RES,
    OpKind.PLE: OpKind.BWD_PLE,
    OpKind.CE: OpKind.BWD_CE,
    OpKind.HIRE_CE: OpKind.BWD_HIRE_CE,
    OpKind.RES_RMSNORM: OpKind.BWD_RES_RMSNORM,
    OpKind.QK_NORM_ROPE: OpKind.BWD_QK_NORM_ROPE,
    OpKind.CAUSAL_CONV1D_SILU: OpKind.BWD_CAUSAL_CONV1D_SILU,
    OpKind.RMSNORM_GATED: OpKind.BWD_RMSNORM_GATED,
    OpKind.FUSED_GATED_ACT: OpKind.BWD_FUSED_GATED_ACT,
    OpKind.RMSNORM: OpKind.BWD_RMSNORM,
    OpKind.LAYERNORM: OpKind.BWD_LAYERNORM,
    OpKind.ROPE: OpKind.BWD_ROPE,
    OpKind.SOFTMAX: OpKind.BWD_SOFTMAX,
}


def _emit_macro_backward(
    graph: IRGraph,
    nd: Node,
    ins: tuple[Value, ...],
    outs: tuple[Value, ...],
    out_grads: list[Value | None],
    req_g: Any,
    add_grad: Any,
    stage: int,
) -> None:
    bwd_op = _MACRO_BWD_MAP.get(nd.op)
    if bwd_op is None:
        return

    # Integer inputs (tokens, targets, pos, cu_seqlens, indices) do not receive gradients
    diff_indices = [k for k, v in enumerate(ins) if _is_float_dtype(v.dtype)]
    if not diff_indices:
        return

    dys = tuple(req_g(k) for k in range(len(nd.outputs)))
    bwd_inputs = dys + ins + outs
    out_specs = [(f"d_{ins[k].name}", ins[k].shape, ins[k].dtype) for k in diff_indices]
    bwd = graph.emit(
        bwd_op,
        bwd_inputs,
        out_specs,
        attrs={**nd.attrs, "diff_indices": diff_indices, "n_out_grads": len(dys), "n_fwd_ins": len(ins)},
        stream=nd.stream,
        stage=stage,
        is_backward=True,
    )
    for k, dv in zip(diff_indices, bwd.outputs):
        add_grad(nd.inputs[k], dv, stage)
