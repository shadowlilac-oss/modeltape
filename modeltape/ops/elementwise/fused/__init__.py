"""SM121A launchers for auto-generated FUSED_ELEMWISE, QuantSink, and FUSED_GATED_ACT."""

from __future__ import annotations

from modeltape.ops.elementwise.fused.codegen_ops import (
    launch_fused_elemwise_bwd,
    launch_fused_elemwise_fwd,
    prepare_fused,
)
from modeltape.ops.elementwise.fused.gated_act import (
    launch_gated_act_bwd,
    launch_gated_act_fwd,
    prepare_fused_gated_gemm_quant,
)
from modeltape.ops.elementwise.fused.quant_sink import (
    launch_ew_bwd_quant_sink,
    launch_ew_fwd_quant_sink,
    prepare_ew_quant_sink,
)

__all__ = [
    "launch_ew_bwd_quant_sink",
    "launch_ew_fwd_quant_sink",
    "launch_fused_elemwise_bwd",
    "launch_fused_elemwise_fwd",
    "launch_gated_act_bwd",
    "launch_gated_act_fwd",
    "prepare_ew_quant_sink",
    "prepare_fused",
    "prepare_fused_gated_gemm_quant",
]
