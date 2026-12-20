"""SM121A (Blackwell GB10) TMA descriptor encoding, workspace management & online quantization."""

from __future__ import annotations

from modeltape.ops.gemm.quant.online import (
    _quantize_fp8_operands,
    _quantize_mxfp8_operands,
    _quantize_nvfp4_e8_operands,
    _quantize_nvfp4_operands,
    quantize_dual_dy_bwd,
    quantize_online_operands,
)
from modeltape.ops.gemm.quant.tma import (
    CU_TENSOR_MAP_DATA_TYPE_BFLOAT16,
    CU_TENSOR_MAP_DATA_TYPE_UINT8,
    CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    CU_TENSOR_MAP_INTERLEAVE_NONE,
    CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
    CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
    CU_TENSOR_MAP_SWIZZLE_32B,
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    CU_TENSOR_MAP_SWIZZLE_NONE,
    CUtensorMap,
    _DUMMY_TMAP,
    encode_tma_2d_bf16,
    encode_tma_2d_u8,
    encode_tma_3d_bf16,
    encode_tma_3d_u8,
)
from modeltape.ops.gemm.quant.workspace import (
    _DUAL_DY_FN_MAP,
    _get_workspace,
    alloc_dual_dy_buffers,
    gemm_mode_geometry,
    prepare_gemm_qcache_workspaces,
)

__all__ = [
    "CU_TENSOR_MAP_DATA_TYPE_BFLOAT16",
    "CU_TENSOR_MAP_DATA_TYPE_UINT8",
    "CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE",
    "CU_TENSOR_MAP_INTERLEAVE_NONE",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_128B",
    "CU_TENSOR_MAP_L2_PROMOTION_L2_256B",
    "CU_TENSOR_MAP_SWIZZLE_32B",
    "CU_TENSOR_MAP_SWIZZLE_64B",
    "CU_TENSOR_MAP_SWIZZLE_128B",
    "CU_TENSOR_MAP_SWIZZLE_NONE",
    "CUtensorMap",
    "_DUMMY_TMAP",
    "_DUAL_DY_FN_MAP",
    "_get_workspace",
    "_quantize_fp8_operands",
    "_quantize_mxfp8_operands",
    "_quantize_nvfp4_e8_operands",
    "_quantize_nvfp4_operands",
    "alloc_dual_dy_buffers",
    "encode_tma_2d_bf16",
    "encode_tma_2d_u8",
    "encode_tma_3d_bf16",
    "encode_tma_3d_u8",
    "gemm_mode_geometry",
    "prepare_gemm_qcache_workspaces",
    "quantize_dual_dy_bwd",
    "quantize_online_operands",
]
