"""Universal SM121A codegen QuantSink emitters for arbitrary FUSED_ELEMWISE (fwd & bwd) & LAYERNORM.

Eliminates intermediate BF16 DRAM round-trips for ANY arbitrary fused elementwise/norm subgraph
feeding a block-scaled GEMM (forward) or BWD_GEMM / BWD_GEMM_HORIZ (backward) using:
  - Mode 5 (NVFP4-E8, PTX 9.1 block-16 UE8M0) & Mode 2 (MXFP8, block-32 UE8M0): ZERO global amax pass!
  - Reuses shared SM121A `dual_emit_dx_row` / `dual_emit_dw_col` from `csrc/gemm/quant_dual_helpers.cuh`.
  - 34.8 KB SMEM (`128 * 136 * 2`) -> 2 CTAs/SM, arbitrary width D (no D <= 4096 cap), strict 0B spills!
  - Strict PDL discipline: every `pdl=True` kernel calls `ptx_pdl_wait()` before reading global memory.
"""

from __future__ import annotations

from modeltape.codegen.elemwise.emit_quant_sink.bwd import generate_fused_elemwise_bwd_quant
from modeltape.codegen.elemwise.emit_quant_sink.common import (
    _QUANT_EW_HEADER,
    GeneratedQuantSinkKernel,
    _hash_sig,
    _synth_norm_sub_ops,
)
from modeltape.codegen.elemwise.emit_quant_sink.fwd import generate_fused_elemwise_fwd_quant

__all__ = [
    "GeneratedQuantSinkKernel",
    "_QUANT_EW_HEADER",
    "_hash_sig",
    "_synth_norm_sub_ops",
    "generate_fused_elemwise_bwd_quant",
    "generate_fused_elemwise_fwd_quant",
]
