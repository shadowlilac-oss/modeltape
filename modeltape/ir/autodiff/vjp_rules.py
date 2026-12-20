"""Per-op-family reverse-mode VJP rule emitters for the ModelTape SSA IRGraph."""

from __future__ import annotations

from typing import Any, Callable

from modeltape.ir.graph import Node, Value, numel
from modeltape.ir.ops import COMPARISON_OPS, ELEMWISE_POINTWISE_OPS, OpKind

_COLLECTIVE_DUALS: dict[OpKind, OpKind] = {
    OpKind.ALL_REDUCE: OpKind.ALL_REDUCE,
    OpKind.ALL_GATHER: OpKind.REDUCE_SCATTER,
    OpKind.REDUCE_SCATTER: OpKind.ALL_GATHER,
    OpKind.ALL_TO_ALL: OpKind.ALL_TO_ALL,
    OpKind.SEND: OpKind.RECV,
    OpKind.RECV: OpKind.SEND,
}

_MACRO_BWD_MAP: dict[OpKind, OpKind] = {
    OpKind.EMBED: OpKind.BWD_EMBED,
    OpKind.GEMM: OpKind.BWD_GEMM,
    OpKind.ATTN: OpKind.BWD_ATTN,
    OpKind.SPARSE_INDEX: OpKind.BWD_SPARSE_INDEX,
    OpKind.SPARSE_INDEX_KL: OpKind.BWD_SPARSE_INDEX_KL,
    OpKind.GDN: OpKind.BWD_GDN,
    OpKind.KDA: OpKind.BWD_KDA,
    OpKind.SSD: OpKind.BWD_SSD,
    OpKind.MOE: OpKind.BWD_MOE,
    OpKind.MOE_AUX_LOSS: OpKind.BWD_MOE_AUX_LOSS,
    OpKind.CONV1D: OpKind.BWD_CONV1D,
    OpKind.ENGRAM: OpKind.BWD_ENGRAM,
    OpKind.MHC: OpKind.BWD_MHC,
    OpKind.ATTN_RES: OpKind.BWD_ATTN_RES,
    OpKind.DCA_MIX: OpKind.BWD_DCA_MIX,
    OpKind.PLE: OpKind.BWD_PLE,
    OpKind.CE: OpKind.BWD_CE,
    OpKind.HIRE_CE: OpKind.BWD_HIRE_CE,
    OpKind.RES_RMSNORM: OpKind.BWD_RES_RMSNORM,
    OpKind.QK_NORM_ROPE: OpKind.BWD_QK_NORM_ROPE,
    OpKind.CAUSAL_CONV1D_SILU: OpKind.BWD_CAUSAL_CONV1D_SILU,
    OpKind.RMSNORM_GATED: OpKind.BWD_RMSNORM_GATED,
    OpKind.FUSED_GATED_ACT: OpKind.BWD_FUSED_GATED_ACT,
    OpKind.PAIR_GLU: OpKind.BWD_PAIR_GLU,
    OpKind.RMSNORM: OpKind.BWD_RMSNORM,
    OpKind.LAYERNORM: OpKind.BWD_LAYERNORM,
    OpKind.ROPE: OpKind.BWD_ROPE,
    OpKind.SOFTMAX: OpKind.BWD_SOFTMAX,
    OpKind.LOGSUMEXP: OpKind.BWD_LOGSUMEXP,
    OpKind.REDUCE_SUM: OpKind.BWD_REDUCE_SUM,
    OpKind.REDUCE_MEAN: OpKind.BWD_REDUCE_MEAN,
    OpKind.REDUCE_MAX: OpKind.BWD_REDUCE_MAX,
    OpKind.REDUCE_MIN: OpKind.BWD_REDUCE_MIN,
}


def vjp_view_op(
    ctx: Any,
    nd: Node,
    ins: tuple[Value, ...],
    req_g: Callable[[int], Value],
) -> bool:
    """Emit VJP for zero-copy view/layout ops (VIEW, TRANSPOSE, SPLIT, CONCAT, SLICE)."""
    op = nd.op
    st = nd.stage
    graph = ctx.graph

    if op == OpKind.VIEW:
        dy = req_g(0)
        dx = graph.emit(
            OpKind.VIEW, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
            attrs={"shape": ins[0].shape}, stage=st, is_backward=True,
        ).outputs[0]
        ctx.add_grad(nd.inputs[0], dx, st)
        return True

    if op == OpKind.TRANSPOSE:
        dy = req_g(0)
        dx = graph.emit(
            OpKind.TRANSPOSE, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
            attrs=dict(nd.attrs), stage=st, is_backward=True,
        ).outputs[0]
        ctx.add_grad(nd.inputs[0], dx, st)
        return True

    if op == OpKind.SPLIT:
        dys = tuple(req_g(k) for k in range(len(nd.outputs)))
        dx = graph.emit(
            OpKind.CONCAT, dys, [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
            attrs={"dim": nd.attrs.get("dim", -1)}, stage=st, is_backward=True,
        ).outputs[0]
        ctx.add_grad(nd.inputs[0], dx, st)
        return True

    if op == OpKind.CONCAT:
        dy = req_g(0)
        dim = int(nd.attrs.get("dim", -1))
        sizes = [v.shape[dim] for v in ins]
        dxs = graph.emit(
            OpKind.SPLIT, (dy,), [(f"d_{v.name}", v.shape, v.dtype) for v in ins],
            attrs={"sizes": sizes, "dim": dim}, stage=st, is_backward=True,
        ).outputs
        for iv, dx in zip(nd.inputs, dxs):
            ctx.add_grad(iv, dx, st)
        return True

    if op == OpKind.SLICE:
        dy = req_g(0)
        dx = graph.emit(
            OpKind.BWD_SLICE, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
            attrs={**nd.attrs, "orig_shape": ins[0].shape}, stage=st, is_backward=True,
        ).outputs[0]
        ctx.add_grad(nd.inputs[0], dx, st)
        return True

    return False


def vjp_collective_op(
    ctx: Any,
    nd: Node,
    ins: tuple[Value, ...],
    req_g: Callable[[int], Value],
) -> bool:
    """Emit exact mathematical duals for distributed collective ops on the COMM stream."""
    dual_op = _COLLECTIVE_DUALS.get(nd.op)
    if dual_op is None:
        return False
    dy = req_g(0)
    dx = ctx.graph.emit(
        dual_op,
        (dy,),
        [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
        attrs=dict(nd.attrs),
        stream=nd.stream,
        stage=nd.stage,
        is_backward=True,
    ).outputs[0]
    ctx.add_grad(nd.inputs[0], dx, nd.stage)
    return True


def vjp_fused_elemwise(
    ctx: Any,
    nd: Node,
    ins: tuple[Value, ...],
    req_g: Callable[[int], Value],
) -> None:
    """Emit backward node for a fused generated elementwise / row-reduce subgraph."""
    from modeltape.codegen.elemwise.expr_ir import bwd_needed_fwd_info

    dy = req_g(0)
    st = nd.stage
    diff_indices = [k for k, v in enumerate(ins) if ctx.needs_grad(v) and v.shape not in ((), (1,))]
    if not diff_indices:
        return
    sub_ops = nd.attrs["sub_ops"]
    out_slot = int(nd.attrs["out_slot"])
    kept_ext, needed_sub, out_recon = bwd_needed_fwd_info(sub_ops, out_slot, len(ins))

    extra_attrs: dict[str, Any] = {}
    if out_recon is not None and len(nd.outputs) == 1:
        bwd_ins: tuple[Value, ...] = (dy, nd.outputs[0])
        extra_attrs = {
            "_bwd_fwd_in_slots": (),
            "_bwd_out_recon": out_recon,
            "_bwd_all_in_shapes": tuple(v.shape for v in ins),
            "_bwd_all_in_dtypes": tuple(v.dtype for v in ins),
        }
    elif len(kept_ext) < len(ins):
        bwd_ins = (dy,) + tuple(ins[i] for i in kept_ext)
        extra_attrs = {
            "_bwd_fwd_in_slots": kept_ext,
            "_bwd_needed_sub_idx": needed_sub,
            "_bwd_all_in_shapes": tuple(v.shape for v in ins),
            "_bwd_all_in_dtypes": tuple(v.dtype for v in ins),
        }
    else:
        bwd_ins = (dy,) + ins

    out_specs = [(f"d_{ins[k].name}", ins[k].shape, ins[k].dtype) for k in diff_indices]
    bwd = ctx.graph.emit(
        OpKind.FUSED_ELEMWISE_BWD,
        bwd_ins,
        out_specs,
        attrs={**nd.attrs, **extra_attrs, "diff_indices": diff_indices},
        stage=st,
        is_backward=True,
    )
    for k, dv in zip(diff_indices, bwd.outputs):
        ctx.add_grad(nd.inputs[k], dv, st)


def vjp_pointwise_op(
    ctx: Any,
    nd: Node,
    ins: tuple[Value, ...],
    req_g: Callable[[int], Value],
) -> bool:
    """Emit VJP for binary/unary pointwise ops (ADD, SUB, SCALE, NEG, CAST, and general pointwise)."""
    op = nd.op
    st = nd.stage
    graph = ctx.graph

    if op == OpKind.ADD:
        dy = req_g(0)
        if ctx.needs_grad(nd.inputs[0]):
            ctx.add_grad(nd.inputs[0], ctx.unbroadcast(dy, ins[0].shape, ins[0].dtype, st), st)
        if ctx.needs_grad(nd.inputs[1]):
            ctx.add_grad(nd.inputs[1], ctx.unbroadcast(dy, ins[1].shape, ins[1].dtype, st), st)
        return True

    if op == OpKind.SUB:
        dy = req_g(0)
        if ctx.needs_grad(nd.inputs[0]):
            ctx.add_grad(nd.inputs[0], ctx.unbroadcast(dy, ins[0].shape, ins[0].dtype, st), st)
        if ctx.needs_grad(nd.inputs[1]):
            neg_dy = graph.emit(
                OpKind.NEG, (dy,), [(f"neg_{dy.name}", dy.shape, dy.dtype)], stage=st, is_backward=True
            ).outputs[0]
            ctx.add_grad(nd.inputs[1], ctx.unbroadcast(neg_dy, ins[1].shape, ins[1].dtype, st), st)
        return True

    if op == OpKind.SCALE:
        dy = req_g(0)
        dx = graph.emit(
            OpKind.SCALE, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
            attrs=dict(nd.attrs), stage=st, is_backward=True,
        ).outputs[0]
        ctx.add_grad(nd.inputs[0], dx, st)
        return True

    if op == OpKind.NEG:
        dy = req_g(0)
        dx = graph.emit(
            OpKind.NEG, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
            stage=st, is_backward=True,
        ).outputs[0]
        ctx.add_grad(nd.inputs[0], dx, st)
        return True

    if op == OpKind.CAST:
        dy = req_g(0)
        if ctx.needs_grad(nd.inputs[0]):
            dx = graph.emit(
                OpKind.CAST, (dy,), [(f"d_{ins[0].name}", ins[0].shape, ins[0].dtype)],
                attrs={"dtype": ins[0].dtype}, stage=st, is_backward=True,
            ).outputs[0]
            ctx.add_grad(nd.inputs[0], dx, st)
        return True

    if op in COMPARISON_OPS:
        return True

    if op in ELEMWISE_POINTWISE_OPS:
        dy = req_g(0)
        if op == OpKind.WHERE:
            diff_indices = [k for k in (1, 2) if ctx.needs_grad(ins[k])]
        else:
            diff_indices = [k for k, v in enumerate(ins) if ctx.needs_grad(v)]
        if not diff_indices:
            return True
        out_specs = [
            (
                f"d_{ins[k].name}",
                ins[k].shape if ins[k].shape == dy.shape else dy.shape,
                ins[k].dtype if ins[k].shape == dy.shape else dy.dtype,
            )
            for k in diff_indices
        ]
        bwd = graph.emit(
            OpKind.BWD_ELEMENTWISE,
            (dy,) + ins,
            out_specs,
            attrs={"fwd_op": op.name, "diff_indices": diff_indices, **nd.attrs},
            stage=st,
            is_backward=True,
        )
        for k, dv in zip(diff_indices, bwd.outputs):
            ctx.add_grad(nd.inputs[k], ctx.unbroadcast(dv, ins[k].shape, ins[k].dtype, st), st)
        return True

    return False


def vjp_macro_op(
    ctx: Any,
    nd: Node,
    ins: tuple[Value, ...],
    outs: tuple[Value, ...],
    out_grads: list[Value | None],
    req_g: Callable[[int], Value],
) -> None:
    """Emit VJP for macro & pre-fused SM121A operators."""
    bwd_op = _MACRO_BWD_MAP.get(nd.op)
    if bwd_op is None:
        return

    # Integer inputs, non-grad buffers (requires_grad=False), and detached teacher inputs do not receive gradients
    if nd.op == OpKind.SPARSE_INDEX_KL:
        n_idx_ins = 3 if bool(nd.attrs.get("has_w_i", True)) else 2
        diff_indices = [k for k in range(min(n_idx_ins, len(ins))) if ctx.needs_grad(ins[k])]
    else:
        diff_indices = [k for k, v in enumerate(ins) if ctx.needs_grad(v)]
    if not diff_indices:
        return

    # ATTN p_teacher (outs[1]) & MOE i32 topk_idx (outs[1]) are strictly detached -> never materialize dummy zero grads
    if nd.op in (OpKind.ATTN, OpKind.MOE):
        if out_grads[0] is None:
            return
        dys = (req_g(0),)
    else:
        dys = tuple(req_g(k) for k in range(len(nd.outputs)))

    ckpt_dt = str(nd.attrs.get("ckpt_dtype", "bf16") or "bf16").lower()
    use_compact_ckpt = (
        nd.op in (OpKind.FUSED_GATED_ACT, OpKind.PAIR_GLU)
        and ckpt_dt in ("mxfp6", "mxfp8")
        and len(ins) >= 2
        and (numel(ins[0].shape) % 16 == 0)
    )
    if use_compact_ckpt:
        bwd_inputs = dys
        ckpt_attrs = {"n_fwd_ins": 0, "ckpt_fwd_out_id": outs[0].id}
    elif nd.op in (OpKind.GEMM, OpKind.EMBED, OpKind.FUSED_GATED_ACT):
        bwd_inputs = dys + ins
        ckpt_attrs = {"n_fwd_ins": len(ins)}
    elif nd.op in (OpKind.RMSNORM, OpKind.LAYERNORM):
        bwd_inputs = dys + ins
        ckpt_attrs = {"n_fwd_ins": len(ins), "rmsnorm_fwd_out_id": outs[0].id}
    elif nd.op == OpKind.RES_RMSNORM:
        bwd_inputs = dys + (ins[2],) + (outs[1],)
        ckpt_attrs = {"n_fwd_ins": 1, "rmsnorm_fwd_out_id": outs[0].id}
    elif nd.op == OpKind.DCA_MIX:
        bwd_inputs = dys + ins
        ckpt_attrs = {"n_fwd_ins": len(ins), "dca_fwd_out_id": outs[0].id}
    elif nd.op == OpKind.ROPE:
        bwd_inputs = dys + (ins[-1],)
        ckpt_attrs = {"n_fwd_ins": 1}
    elif nd.op == OpKind.QK_NORM_ROPE:
        bwd_inputs = dys + ins
        ckpt_attrs = {"n_fwd_ins": len(ins), "qk_fwd_out_ids": [o.id for o in outs]}
    else:
        bwd_inputs = dys + ins + outs
        ckpt_attrs = {"n_fwd_ins": len(ins)}
    out_specs = [(f"d_{ins[k].name}", ins[k].shape, ins[k].dtype) for k in diff_indices]
    bwd = ctx.graph.emit(
        bwd_op,
        bwd_inputs,
        out_specs,
        attrs={**nd.attrs, "diff_indices": diff_indices, "n_out_grads": len(dys), **ckpt_attrs},
        stream=nd.stream,
        stage=nd.stage,
        is_backward=True,
    )
    for k, dv in zip(diff_indices, bwd.outputs):
        ctx.add_grad(nd.inputs[k], dv, nd.stage)


def emit_node_vjp(
    ctx: Any,
    nd: Node,
    ins: tuple[Value, ...],
    outs: tuple[Value, ...],
    out_grads: list[Value | None],
    req_g: Callable[[int], Value],
) -> None:
    """Dispatch a forward IR Node to its op-family reverse-mode VJP rule."""
    if vjp_view_op(ctx, nd, ins, req_g):
        return
    if vjp_collective_op(ctx, nd, ins, req_g):
        return
    if nd.op == OpKind.FUSED_ELEMWISE:
        vjp_fused_elemwise(ctx, nd, ins, req_g)
        return
    if vjp_pointwise_op(ctx, nd, ins, req_g):
        return
    vjp_macro_op(ctx, nd, ins, outs, out_grads, req_g)
