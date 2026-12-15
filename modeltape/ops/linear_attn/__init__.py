"""Zero-PyTorch SM121A launchers for CausalConv1d+SiLU, RMSNormGated, and GDN / KDA / SSD linear attention.

All intermediate chunk, WY, checkpoint, and 2-level parallel segment scratch buffers are statically
pre-allocated in `prepare_linear_attn` so execution is 100% CUDA-Graph safe (even for ragged `cu_seqlens`).
"""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext
from modeltape.ops.linear_attn.launch_conv_norm import (
    launch_causal_conv1d_bwd,
    launch_causal_conv1d_fwd,
    launch_rmsnorm_gated_bwd,
    launch_rmsnorm_gated_fwd,
)
from modeltape.ops.linear_attn.launch_recurrence_bwd import launch_recurrence_bwd
from modeltape.ops.linear_attn.launch_recurrence_fwd import launch_recurrence_fwd
from modeltape.ops.linear_attn.prepare import prepare_linear_attn
from modeltape.runtime.tensor import GpuTensor

__all__ = ["prepare_linear_attn", "launch_linear_attn"]


def launch_linear_attn(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    if op in (OpKind.CONV1D, OpKind.CAUSAL_CONV1D_SILU):
        launch_causal_conv1d_fwd(ctx, node, ins, outs, stream)
        return
    if op in (OpKind.BWD_CONV1D, OpKind.BWD_CAUSAL_CONV1D_SILU):
        launch_causal_conv1d_bwd(ctx, node, ins, outs, stream)
        return
    if op == OpKind.RMSNORM_GATED:
        launch_rmsnorm_gated_fwd(ctx, node, ins, outs, stream)
        return
    if op == OpKind.BWD_RMSNORM_GATED:
        launch_rmsnorm_gated_bwd(ctx, node, ins, outs, stream)
        return
    if op in (OpKind.GDN, OpKind.KDA, OpKind.SSD):
        launch_recurrence_fwd(ctx, node, ins, outs, stream)
        return
    if op in (OpKind.BWD_GDN, OpKind.BWD_KDA, OpKind.BWD_SSD):
        launch_recurrence_bwd(ctx, node, ins, outs, stream)
        return
    raise NotImplementedError(f"launch_linear_attn cannot handle {op}")
