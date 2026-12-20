"""Central flat dispatch table mapping every OpKind to its modular SM121A prepare & launch hooks."""

from __future__ import annotations

import ctypes
from collections.abc import Callable

from modeltape.ir.graph import Node
from modeltape.ir.ops import COLLECTIVE_OPS, OpKind
from modeltape.ops._ctx import ExecContext
from modeltape.ops.attention import launch_attention, prepare_attention
from modeltape.ops.core import launch_core, prepare_core
from modeltape.ops.elementwise import launch_elementwise, prepare_elementwise
from modeltape.ops.gemm import launch_gemm, prepare_gemm
from modeltape.ops.linear_attn import launch_linear_attn, prepare_linear_attn
from modeltape.ops.loss_ce import launch_ce, prepare_ce
from modeltape.ops.memory import launch_memory, prepare_memory
from modeltape.ops.moe import launch_moe, prepare_moe
from modeltape.runtime.tensor import GpuTensor

PrepareFn = Callable[[ExecContext, Node], None]
LaunchFn = Callable[[ExecContext, Node, list[GpuTensor], list[GpuTensor], ctypes.c_void_p], None]


def _launch_collective(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    x, y = ins[0], outs[0]
    tr = ctx.transport
    if op == OpKind.ALL_REDUCE:
        tr.all_reduce(x.ptr, y.ptr, x.numel, x.dtype, stream)
    elif op == OpKind.ALL_GATHER:
        tr.all_gather(x.ptr, y.ptr, x.numel, x.dtype, stream)
    elif op == OpKind.REDUCE_SCATTER:
        tr.reduce_scatter(x.ptr, y.ptr, y.numel, x.dtype, stream)
    elif op == OpKind.ALL_TO_ALL:
        tr.all_to_all(x.ptr, y.ptr, x.numel, x.dtype, stream)
    elif op == OpKind.SEND:
        tr.send(x.ptr, x.numel, x.dtype, int(node.attrs.get("dst", 0)), stream)
    elif op == OpKind.RECV:
        tr.recv(y.ptr, y.numel, y.dtype, int(node.attrs.get("src", 0)), stream)


_CORE_OPS = {
    OpKind.VIEW, OpKind.STOP_GRAD, OpKind.CONSTANT, OpKind.CAST, OpKind.GRAD_ACCUM,
    OpKind.EMBED, OpKind.BWD_EMBED,
    OpKind.ADD, OpKind.SUB, OpKind.MUL, OpKind.DIV, OpKind.SCALE, OpKind.NEG, OpKind.POW,
    OpKind.SILU, OpKind.GELU, OpKind.RELU, OpKind.SIGMOID, OpKind.TANH,
    OpKind.EXP, OpKind.LOG, OpKind.SQRT, OpKind.RSQRT,
    OpKind.CLAMP, OpKind.ABS, OpKind.SIN, OpKind.COS, OpKind.SOFTPLUS,
    OpKind.MINIMUM, OpKind.MAXIMUM,
    OpKind.LT, OpKind.LE, OpKind.GT, OpKind.GE, OpKind.EQ, OpKind.NE,
    OpKind.WHERE, OpKind.DROPOUT,
    OpKind.SOFTMAX, OpKind.BWD_SOFTMAX, OpKind.LOGSUMEXP, OpKind.BWD_LOGSUMEXP,
    OpKind.REDUCE_SUM, OpKind.REDUCE_MEAN, OpKind.REDUCE_MAX, OpKind.REDUCE_MIN,
    OpKind.BWD_REDUCE_SUM, OpKind.BWD_REDUCE_MEAN, OpKind.BWD_REDUCE_MAX, OpKind.BWD_REDUCE_MIN,
    OpKind.BWD_ELEMENTWISE, OpKind.SPLIT, OpKind.CONCAT, OpKind.SLICE, OpKind.BWD_SLICE, OpKind.TRANSPOSE,
}
_ELEM_OPS = {
    OpKind.FUSED_ELEMWISE, OpKind.FUSED_ELEMWISE_BWD,
    OpKind.RMSNORM, OpKind.BWD_RMSNORM,
    OpKind.LAYERNORM, OpKind.BWD_LAYERNORM,
    OpKind.RES_RMSNORM, OpKind.BWD_RES_RMSNORM,
    OpKind.ROPE, OpKind.BWD_ROPE,
    OpKind.QK_NORM_ROPE, OpKind.BWD_QK_NORM_ROPE,
    OpKind.FUSED_GATED_ACT, OpKind.BWD_FUSED_GATED_ACT,
    OpKind.PAIR_GLU, OpKind.BWD_PAIR_GLU,
}
_GEMM_OPS = {OpKind.GEMM, OpKind.GEMM_HORIZ, OpKind.BWD_GEMM, OpKind.BWD_GEMM_HORIZ}
_ATTN_OPS = {
    OpKind.ATTN, OpKind.BWD_ATTN, OpKind.SPARSE_INDEX,
    OpKind.SPARSE_INDEX_KL, OpKind.BWD_SPARSE_INDEX_KL,
}
_LA_OPS = {
    OpKind.CONV1D, OpKind.BWD_CONV1D,
    OpKind.CAUSAL_CONV1D_SILU, OpKind.BWD_CAUSAL_CONV1D_SILU,
    OpKind.RMSNORM_GATED, OpKind.BWD_RMSNORM_GATED,
    OpKind.GDN, OpKind.BWD_GDN,
    OpKind.KDA, OpKind.BWD_KDA,
    OpKind.SSD, OpKind.BWD_SSD,
}
_MOE_OPS = {OpKind.MOE, OpKind.BWD_MOE, OpKind.MOE_AUX_LOSS, OpKind.BWD_MOE_AUX_LOSS}
_CE_OPS = {OpKind.CE, OpKind.BWD_CE, OpKind.HIRE_CE, OpKind.BWD_HIRE_CE}
_MEM_OPS = {
    OpKind.MHC, OpKind.BWD_MHC,
    OpKind.ATTN_RES, OpKind.BWD_ATTN_RES,
    OpKind.DCA_MIX, OpKind.BWD_DCA_MIX,
    OpKind.PLE, OpKind.BWD_PLE,
    OpKind.ENGRAM, OpKind.BWD_ENGRAM,
}


def prepare_node(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op in _CORE_OPS:
        prepare_core(ctx, node)
    elif op in _ELEM_OPS:
        prepare_elementwise(ctx, node)
    elif op in _GEMM_OPS:
        prepare_gemm(ctx, node)
    elif op in _ATTN_OPS:
        prepare_attention(ctx, node)
    elif op in _LA_OPS:
        prepare_linear_attn(ctx, node)
    elif op in _MOE_OPS:
        prepare_moe(ctx, node)
    elif op in _CE_OPS:
        prepare_ce(ctx, node)
    elif op in _MEM_OPS:
        prepare_memory(ctx, node)


def launch_node(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    if op in _CORE_OPS:
        launch_core(ctx, node, ins, outs, stream)
    elif op in _ELEM_OPS:
        launch_elementwise(ctx, node, ins, outs, stream)
    elif op in _GEMM_OPS:
        launch_gemm(ctx, node, ins, outs, stream)
    elif op in _ATTN_OPS:
        launch_attention(ctx, node, ins, outs, stream)
    elif op in _LA_OPS:
        launch_linear_attn(ctx, node, ins, outs, stream)
    elif op in _MOE_OPS:
        launch_moe(ctx, node, ins, outs, stream)
    elif op in _CE_OPS:
        launch_ce(ctx, node, ins, outs, stream)
    elif op in _MEM_OPS:
        launch_memory(ctx, node, ins, outs, stream)
    elif op in COLLECTIVE_OPS:
        _launch_collective(ctx, node, ins, outs, stream)
    else:
        raise NotImplementedError(f"No SM121A launcher registered for {op}")
