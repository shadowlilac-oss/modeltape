"""SM121A (Blackwell GB10) Tensor Core GEMM launchers (BF16 HMMA, NVFP4 OMMA.SF, MXFP8 QMMA.SF)."""

from __future__ import annotations

from modeltape.ops.gemm.l2_plan import (
    SM121_NUM_SMS,
    _bs_smem_bytes,
    _choose_tile_m,
    _compute_l2_swizzle,
    _hmma_smem_bytes,
    _plan_l2_and_splitk,
    _plan_l2_single_pass,
)
from modeltape.ops.gemm.launch.bf16 import launch_gemm_bf16_hmma
from modeltape.ops.gemm.launch.blockscaled import (
    _get_epi_gemm_fn,
    _get_epi_splitk_fn,
    _launch_online_blockscaled,
    launch_gemm_raw_blockscaled,
)
from modeltape.ops.gemm.launch.dispatch import (
    _ADVANCED_PRECS,
    _BASE_MODE_MAP,
    _dispatch_one_gemm,
    _resolve_bwd_dual_modes,
    _resolve_precision,
    launch_gemm,
    prepare_gemm,
)

__all__ = [
    "SM121_NUM_SMS",
    "_ADVANCED_PRECS",
    "_BASE_MODE_MAP",
    "_bs_smem_bytes",
    "_choose_tile_m",
    "_compute_l2_swizzle",
    "_dispatch_one_gemm",
    "_get_epi_gemm_fn",
    "_get_epi_splitk_fn",
    "_hmma_smem_bytes",
    "_launch_online_blockscaled",
    "_plan_l2_and_splitk",
    "_plan_l2_single_pass",
    "_resolve_bwd_dual_modes",
    "_resolve_precision",
    "launch_gemm",
    "launch_gemm_bf16_hmma",
    "launch_gemm_raw_blockscaled",
    "prepare_gemm",
]
