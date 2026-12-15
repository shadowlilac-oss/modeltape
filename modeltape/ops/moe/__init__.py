"""SM121A (Blackwell GB10) Grouped Persistent NVFP4 & 4:8-Sparse Tensor Core MoE package."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext
from modeltape.ops.moe.aux_loss import launch_moe_aux_loss_bwd, launch_moe_aux_loss_fwd
from modeltape.ops.moe.bwd import launch_moe_bwd
from modeltape.ops.moe.fwd import launch_moe_fwd
from modeltape.ops.moe.prepare import prepare_moe
from modeltape.ops.moe.weights import (
    MoeWeightsFP4,
    alloc_moe_weight_bundle,
    prequantize_moe_weights,
    quantize_moe_weights_into,
)
from modeltape.runtime.tensor import GpuTensor


def launch_moe(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if node.op == OpKind.MOE:
        launch_moe_fwd(ctx, node, ins, outs, stream)
        return
    if node.op == OpKind.BWD_MOE:
        launch_moe_bwd(ctx, node, ins, outs, stream)
        return
    if node.op == OpKind.MOE_AUX_LOSS:
        launch_moe_aux_loss_fwd(ctx, node, ins, outs, stream)
        return
    if node.op == OpKind.BWD_MOE_AUX_LOSS:
        launch_moe_aux_loss_bwd(ctx, node, ins, outs, stream)
        return
    raise NotImplementedError(f"launch_moe cannot handle {node.op}")


__all__ = [
    "MoeWeightsFP4",
    "alloc_moe_weight_bundle",
    "launch_moe",
    "prepare_moe",
    "prequantize_moe_weights",
    "quantize_moe_weights_into",
]
