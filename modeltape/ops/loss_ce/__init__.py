"""Cross-Entropy SM121A op launchers package exporting `prepare_ce` and `launch_ce`."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, extract_bwd_parts
from modeltape.ops.loss_ce.exact import (
    CE_EXACT_SRC,
    CE_GEMM_SRC,
    extract_ce_aux_inputs,
    launch_dense_bwd,
    launch_dense_fwd,
    maybe_shift_targets,
    prepare_dense_bwd,
    prepare_dense_fwd,
)
from modeltape.ops.loss_ce.hire import (
    hire_plan,
    launch_hire_bwd,
    launch_hire_fwd,
    prepare_hire_bwd,
    prepare_hire_fwd,
)
from modeltape.ops.loss_ce.lowbit import (
    ce_lowbit_precision,
    launch_lowbit_bwd,
    launch_lowbit_fwd,
    prepare_lowbit_bwd,
    prepare_lowbit_fwd,
)
from modeltape.runtime.tensor import GpuTensor


def prepare_ce(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op in (OpKind.CE, OpKind.HIRE_CE):
        x, w = node.inputs[0], node.inputs[1]
        T, D = x.shape
        V = w.shape[0]
        out_id = node.outputs[0].id
        ls = float(node.attrs.get("label_smoothing", 0.0) or 0.0)
        shift = max(0, int(node.attrs.get("shift", 0) or 0))
        plan = hire_plan(T, D, V, op, node.attrs)

        # Pre-compile CE modules during prepare so 0-spill gate fires upfront & CUDA-Graph capture is JIT-free!
        ctx.get_csrc_fn(CE_GEMM_SRC, "mt_ce_gemm_nt_bf16")
        if shift > 0:
            ctx.get_csrc_fn(CE_EXACT_SRC, "mt_ce_shift_targets")
            ctx.alloc_aux(out_id, "shifted_targets", (T,), "i32")

        if plan is not None:
            prepare_hire_fwd(ctx, plan, T, D, V, out_id, stream=ctx.streams.get(node.stream))
        elif ce_lowbit_precision(node) is not None:
            prepare_lowbit_fwd(ctx, node, T, D, V, out_id, ls)
        else:
            prepare_dense_fwd(ctx, node, T, D, V, out_id, ls)

    elif op in (OpKind.BWD_CE, OpKind.BWD_HIRE_CE):
        n_dy = int(node.attrs["n_out_grads"])
        x = node.inputs[n_dy + 0]
        w = node.inputs[n_dy + 1]
        T, D = x.shape
        V = w.shape[0]
        plan = hire_plan(T, D, V, op, node.attrs)
        ctx.get_csrc_fn(CE_GEMM_SRC, "mt_ce_gemm_nn_bf16")
        if plan is not None:
            prepare_hire_bwd(
                ctx, plan, T, D, stream=ctx.streams.get(node.stream),
                node_id=node.id, sparse_zero=bool(node.attrs.get("_sparse_zero_dw", False)),
            )
        elif ce_lowbit_precision(node) is not None:
            prepare_lowbit_bwd(ctx, node, T, D, V)
        else:
            prepare_dense_bwd(ctx, node, T, D, V)


def launch_ce(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    if op in (OpKind.CE, OpKind.HIRE_CE):
        x, w, targets = ins[0], ins[1], ins[2]
        cu_seqlens, pos = extract_ce_aux_inputs(node, ins)
        loss_out = outs[0]
        T, D = x.shape
        V = w.shape[0]
        ignore_index = int(node.attrs.get("ignore_index", -100))
        eff_targets = maybe_shift_targets(
            ctx, node, targets, cu_seqlens, pos, node.outputs[0].id, T, ignore_index, stream
        )
        plan = hire_plan(T, D, V, op, node.attrs)
        if plan is not None:
            launch_hire_fwd(ctx, node, plan, x, w, eff_targets, loss_out, stream)
        elif ce_lowbit_precision(node) is not None:
            launch_lowbit_fwd(ctx, node, x, w, eff_targets, loss_out, stream)
        else:
            launch_dense_fwd(ctx, node, x, w, eff_targets, loss_out, stream)
        return

    if op in (OpKind.BWD_CE, OpKind.BWD_HIRE_CE):
        dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
        x, w, targets = fwd_ins[0], fwd_ins[1], fwd_ins[2]
        dx = grad_map.get(0)
        dw = grad_map.get(1)
        T, D = x.shape
        V = w.shape[0]
        shift = max(0, int(node.attrs.get("shift", 0) or 0))
        eff_targets = ctx.get_aux(fwd_out_ids[0], "shifted_targets") if shift > 0 else targets
        plan = hire_plan(T, D, V, op, node.attrs)
        if plan is not None:
            launch_hire_bwd(ctx, node, plan, dys[0], x, w, dx, dw, fwd_out_ids[0], stream)
        elif ce_lowbit_precision(node) is not None:
            launch_lowbit_bwd(ctx, node, dys[0], x, w, eff_targets, dx, dw, fwd_out_ids[0], stream)
        else:
            launch_dense_bwd(ctx, node, dys[0], x, w, eff_targets, dx, dw, fwd_out_ids[0], stream)
        return

    raise NotImplementedError(f"launch_ce cannot handle {op}")


__all__ = ["prepare_ce", "launch_ce"]
