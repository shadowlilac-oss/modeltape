"""Compiler pass: shared GEMM operand quantization caching & gated-act <-> GEMM/quant epilogue fusion.

100% SSA-graph-driven, architecture-agnostic, and CUDA-Graph-safe:
  1. Shared forward `X` quantization: hoists & caches quantized `X` across sibling GEMMs consuming the same
     activation Value with matching precision/tile signature (e.g. Q/K/V, gate/up, MLA, MoE routers).
  2. Shared backward `dW` `X` quantization: hoists & caches transposed quantized `X` across sibling BWD_GEMMs
     computing `dW` against the same saved activation Value.
  3. Fused forward `FUSED_GATED_ACT -> GEMM`: emits quantized output directly from gated-act registers into a
     cache slot consumed by the downstream GEMM (eliminates re-reading `[T, F]` BF16).
  4. Fused backward `BWD_FUSED_GATED_ACT -> (BWD_GEMM_g, BWD_GEMM_u)`: emits dual `dX`/`dW` quantized operands
     straight from registers without ever materializing or re-reading BF16 `dg` / `du` in DRAM.
"""

from __future__ import annotations

from modeltape.ir.passes.quant_share.attention_pack import (
    _plan_attn_o_proj_quant,
    _plan_qk_rope_attn_pack,
)
from modeltape.ir.passes.quant_share.bwd_share import (
    _match_bwd_gemm_dy_consumer,
    _plan_elemwise_bwd_quant,
    _plan_gated_act_bwd_quant,
    _plan_res_rmsnorm_bwd_quant,
    _plan_rope_bwd_quant,
)
from modeltape.ir.passes.quant_share.common import (
    _ADAPTIVE_FWD_PRECS,
    _BASE_MODE_MAP,
    _DUAL_BWD_PRECS,
    _bwd_modes_for_node,
    _cdiv,
    _choose_tm,
    _color_intervals,
    _fwd_x_quant_sig,
    _replace_val_in_graph,
    _resolve_gemm_prec,
    _unwrap_single_view_consumer,
    _unwrap_view_only,
)
from modeltape.ir.passes.quant_share.fwd_sink import (
    _plan_elemwise_fwd_quant,
    _plan_norm_fwd_quant,
    _select_best_bs_fwd_group,
)
from modeltape.ir.passes.quant_share.gemm_share import (
    _plan_gated_act_fwd_quant,
    _plan_gemm_horiz_gated,
    _plan_gemm_res_add_fusion,
    _plan_shared_bwd_dw_x,
    _plan_shared_fwd_x,
)
from modeltape.ir.passes.quant_share.planner import plan_quant_sharing

__all__ = [
    "_ADAPTIVE_FWD_PRECS",
    "_BASE_MODE_MAP",
    "_DUAL_BWD_PRECS",
    "_bwd_modes_for_node",
    "_cdiv",
    "_choose_tm",
    "_color_intervals",
    "_fwd_x_quant_sig",
    "_match_bwd_gemm_dy_consumer",
    "_plan_attn_o_proj_quant",
    "_plan_elemwise_bwd_quant",
    "_plan_elemwise_fwd_quant",
    "_plan_gated_act_bwd_quant",
    "_plan_gated_act_fwd_quant",
    "_plan_gemm_horiz_gated",
    "_plan_gemm_res_add_fusion",
    "_plan_norm_fwd_quant",
    "_plan_qk_rope_attn_pack",
    "_plan_res_rmsnorm_bwd_quant",
    "_plan_rope_bwd_quant",
    "_plan_shared_bwd_dw_x",
    "_plan_shared_fwd_x",
    "_replace_val_in_graph",
    "_resolve_gemm_prec",
    "_select_best_bs_fwd_group",
    "_unwrap_single_view_consumer",
    "_unwrap_view_only",
    "plan_quant_sharing",
]
