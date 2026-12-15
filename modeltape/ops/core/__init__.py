"""Core SM121A op launchers package exporting `prepare_core` and `launch_core`."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext
from modeltape.ops.core.elem import (
    ACT_MODES,
    BINOP_MODES,
    CMP_MINMAX_MODES,
    launch_binop,
    launch_bwd_elementwise,
    launch_extra_elem,
    launch_scale_neg_unary,
    launch_view_const_cast_accum,
)
from modeltape.ops.core.embed_slice import (
    launch_embed,
    launch_slice,
    launch_split_concat,
    launch_transpose,
    prepare_embed,
)
from modeltape.ops.core.reduce import (
    launch_reduce_bwd,
    launch_reduce_fwd,
    launch_softmax_lse,
    prepare_reduce,
)
from modeltape.runtime.tensor import GpuTensor

_BASIC_OPS = frozenset({OpKind.VIEW, OpKind.STOP_GRAD, OpKind.CONSTANT, OpKind.CAST, OpKind.GRAD_ACCUM})
_EXTRA_ELEM_OPS = frozenset(CMP_MINMAX_MODES.keys()) | frozenset({OpKind.WHERE, OpKind.DROPOUT})


def prepare_core(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op == OpKind.BWD_EMBED:
        prepare_embed(ctx, node)
    elif op in (OpKind.REDUCE_SUM, OpKind.REDUCE_MEAN, OpKind.REDUCE_MAX, OpKind.REDUCE_MIN):
        prepare_reduce(ctx, node)
    elif op == OpKind.DROPOUT or (op == OpKind.BWD_ELEMENTWISE and node.attrs.get("fwd_op") == "DROPOUT"):
        ctx.get_rng_state()


def launch_core(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    if op in _BASIC_OPS:
        launch_view_const_cast_accum(ctx, node, ins, outs, stream)
    elif op in (OpKind.EMBED, OpKind.BWD_EMBED):
        launch_embed(ctx, node, ins, outs, stream)
    elif op in BINOP_MODES:
        launch_binop(ctx, node, ins, outs, stream)
    elif op in (OpKind.SCALE, OpKind.NEG, OpKind.POW) or op in ACT_MODES:
        launch_scale_neg_unary(ctx, node, ins, outs, stream)
    elif op in _EXTRA_ELEM_OPS:
        launch_extra_elem(ctx, node, ins, outs, stream)
    elif op in (OpKind.SOFTMAX, OpKind.BWD_SOFTMAX, OpKind.LOGSUMEXP, OpKind.BWD_LOGSUMEXP):
        launch_softmax_lse(ctx, node, ins, outs, stream)
    elif op in (OpKind.REDUCE_SUM, OpKind.REDUCE_MEAN, OpKind.REDUCE_MAX, OpKind.REDUCE_MIN):
        launch_reduce_fwd(ctx, node, ins, outs, stream)
    elif op in (OpKind.BWD_REDUCE_SUM, OpKind.BWD_REDUCE_MEAN, OpKind.BWD_REDUCE_MAX, OpKind.BWD_REDUCE_MIN):
        launch_reduce_bwd(ctx, node, ins, outs, stream)
    elif op == OpKind.BWD_ELEMENTWISE:
        launch_bwd_elementwise(ctx, node, ins, outs, stream)
    elif op in (OpKind.SPLIT, OpKind.CONCAT):
        launch_split_concat(ctx, node, ins, outs, stream)
    elif op in (OpKind.SLICE, OpKind.BWD_SLICE):
        launch_slice(ctx, node, ins, outs, stream)
    elif op == OpKind.TRANSPOSE:
        launch_transpose(ctx, node, ins, outs, stream)
    else:
        raise NotImplementedError(f"launch_core cannot handle {op}")


__all__ = ["prepare_core", "launch_core"]
