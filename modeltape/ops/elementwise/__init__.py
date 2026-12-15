"""Elementwise SM121A op launchers package exporting `prepare_elementwise` and `launch_elementwise`."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext
from modeltape.ops.elementwise.fused import (
    launch_fused_elemwise_bwd,
    launch_fused_elemwise_fwd,
    launch_gated_act_bwd,
    launch_gated_act_fwd,
    prepare_fused,
    prepare_fused_gated_gemm_quant,
)
from modeltape.ops.elementwise.norms import (
    launch_layernorm_bwd,
    launch_layernorm_fwd,
    launch_res_rmsnorm_bwd,
    launch_res_rmsnorm_fwd,
    launch_rmsnorm_bwd,
    launch_rmsnorm_fwd,
    prepare_norms,
)
from modeltape.ops.elementwise.quant_fused import (
    QFMT_MAP,
    blk16_data_bytes,
    launch_dequant_blk16_to_bf16,
    launch_gated_act_quant_bwd_raw,
    launch_gated_act_quant_fwd_raw,
    launch_pair_glu_bwd,
    launch_pair_glu_fwd,
    launch_res_rmsnorm_quant_fwd,
    prepare_quant_gated_act,
)
from modeltape.ops.elementwise.rope import (
    launch_qk_norm_rope_bwd,
    launch_qk_norm_rope_fwd,
    launch_rope_bwd,
    launch_rope_fwd,
    prepare_rope,
)
from modeltape.runtime.tensor import GpuTensor

_FUSED_PREP = frozenset({OpKind.FUSED_ELEMWISE, OpKind.FUSED_ELEMWISE_BWD})
_NORM_PREP = frozenset({
    OpKind.RMSNORM, OpKind.RES_RMSNORM, OpKind.BWD_RMSNORM, OpKind.BWD_RES_RMSNORM,
    OpKind.LAYERNORM, OpKind.BWD_LAYERNORM,
})
_ROPE_PREP = frozenset({OpKind.ROPE, OpKind.BWD_ROPE, OpKind.QK_NORM_ROPE, OpKind.BWD_QK_NORM_ROPE})
_QGLU_PREP = frozenset({OpKind.FUSED_GATED_ACT, OpKind.PAIR_GLU})

_LAUNCH_DISPATCH = {
    OpKind.FUSED_ELEMWISE: launch_fused_elemwise_fwd,
    OpKind.FUSED_ELEMWISE_BWD: launch_fused_elemwise_bwd,
    OpKind.RMSNORM: launch_rmsnorm_fwd,
    OpKind.BWD_RMSNORM: launch_rmsnorm_bwd,
    OpKind.LAYERNORM: launch_layernorm_fwd,
    OpKind.BWD_LAYERNORM: launch_layernorm_bwd,
    OpKind.RES_RMSNORM: launch_res_rmsnorm_fwd,
    OpKind.BWD_RES_RMSNORM: launch_res_rmsnorm_bwd,
    OpKind.ROPE: launch_rope_fwd,
    OpKind.BWD_ROPE: launch_rope_bwd,
    OpKind.QK_NORM_ROPE: launch_qk_norm_rope_fwd,
    OpKind.BWD_QK_NORM_ROPE: launch_qk_norm_rope_bwd,
    OpKind.FUSED_GATED_ACT: launch_gated_act_fwd,
    OpKind.BWD_FUSED_GATED_ACT: launch_gated_act_bwd,
    OpKind.PAIR_GLU: launch_pair_glu_fwd,
    OpKind.BWD_PAIR_GLU: launch_pair_glu_bwd,
}


def prepare_elementwise(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op in _FUSED_PREP:
        prepare_fused(ctx, node)
    elif op in _NORM_PREP:
        prepare_norms(ctx, node)
    elif op in _ROPE_PREP:
        prepare_rope(ctx, node)
    elif op in _QGLU_PREP:
        prepare_quant_gated_act(ctx, node)
        prepare_fused_gated_gemm_quant(ctx, node)
    elif op == OpKind.BWD_FUSED_GATED_ACT:
        prepare_fused_gated_gemm_quant(ctx, node)


def launch_elementwise(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    handler = _LAUNCH_DISPATCH.get(node.op)
    if handler is None:
        raise NotImplementedError(f"launch_elementwise cannot handle {node.op}")
    handler(ctx, node, ins, outs, stream)


__all__ = [
    "QFMT_MAP",
    "blk16_data_bytes",
    "launch_dequant_blk16_to_bf16",
    "launch_elementwise",
    "launch_gated_act_quant_bwd_raw",
    "launch_gated_act_quant_fwd_raw",
    "launch_res_rmsnorm_quant_fwd",
    "prepare_elementwise",
]
