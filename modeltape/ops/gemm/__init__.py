"""SM121A (Blackwell GB10) Tensor Core GEMM package (zero-PyTorch pure ctypes CUDA Driver)."""

from __future__ import annotations

from modeltape.ops.gemm.advanced import (
    EPI_MODE_MAP,
    dequant_gemm_epi_to_bf16,
    launch_gemm_fused_epilogue,
    launch_gemm_nvfp4_adaptive,
    launch_gemm_nvfp4_lowrank,
    launch_gemm_nvfp4_pca,
)
from modeltape.ops.gemm.launch import (
    SM121_NUM_SMS,
    launch_gemm,
    launch_gemm_bf16_hmma,
    launch_gemm_raw_blockscaled,
    prepare_gemm,
)
from modeltape.ops.gemm.quant import (
    CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_SWIZZLE_32B,
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_SWIZZLE_NONE,
    CUtensorMap,
    encode_tma_2d_u8,
)

__all__ = [
    "CU_TENSOR_MAP_DATA_TYPE_UINT8",
    "CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE",
    "CU_TENSOR_MAP_INTERLEAVE_NONE",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_128B",
    "CU_TENSOR_MAP_SWIZZLE_32B",
    "CU_TENSOR_MAP_SWIZZLE_64B",
    "CU_TENSOR_MAP_SWIZZLE_128B",
    "CU_TENSOR_MAP_SWIZZLE_NONE",
    "CUtensorMap",
    "EPI_MODE_MAP",
    "SM121_NUM_SMS",
    "dequant_gemm_epi_to_bf16",
    "encode_tma_2d_u8",
    "launch_gemm",
    "launch_gemm_bf16_hmma",
    "launch_gemm_fused_epilogue",
    "launch_gemm_nvfp4_adaptive",
    "launch_gemm_nvfp4_lowrank",
    "launch_gemm_nvfp4_pca",
    "launch_gemm_raw_blockscaled",
    "prepare_gemm",
]
