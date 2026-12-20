"""MXFP8 (QMMA.SF.16832) and BF16 (HMMA.16816.F32) dense Flex-Attention launchers."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.gemm.quant import (
    CU_TENSOR_MAP_SWIZZLE_32B,
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    encode_tma_3d_bf16,
    encode_tma_3d_u8,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    CU_ATTN_BF16_BWD_DKV,
    CU_ATTN_BF16_BWD_DQ,
    CU_ATTN_BF16_FWD,
    CU_ATTN_BF16_UNALIGNED,
    CU_ATTN_MXFP8_BWD_DKV,
    CU_ATTN_MXFP8_BWD_DQ,
    CU_ATTN_MXFP8_FWD,
    bf16_bucket,
    mxfp8_bucket,
)
from .pack import launch_pack_do_delta_dsink_mxfp8, launch_pack_kv_mxfp8_2d
from .prepare_attn import get_attn_workspace

_NULL_F32 = GpuTensor(ptr=0, shape=(), dtype="f32", owns_memory=False, name="null_delta")

_MXFP8_SWZ = {
    32: CU_TENSOR_MAP_SWIZZLE_32B,
    64: CU_TENSOR_MAP_SWIZZLE_64B,
    128: CU_TENSOR_MAP_SWIZZLE_128B,
}


def _mxfp8_red_plan_b(warp_m: int, warp_d: int, n_wn: int, avail_b: int) -> int:
    if warp_d == 1:
        return 0
    unit2_b = warp_m * 32 * 16
    slot1_b = warp_m * warp_d * 32 * 16
    f2_b = warp_m * warp_d * 32 * 8
    if warp_d == 2:
        for cand in (n_wn, n_wn // 2 if n_wn % 2 == 0 else 0, n_wn // 4 if n_wn % 4 == 0 else 0, 1):
            if cand > 0 and cand * unit2_b <= avail_b:
                return cand * unit2_b
        return f2_b
    for cand in (n_wn, n_wn // 2 if n_wn % 2 == 0 else 0, n_wn // 4 if n_wn % 4 == 0 else 0, 1):
        if cand > 0 and 2 * cand * slot1_b <= avail_b:
            return 2 * cand * slot1_b
    for cand in (n_wn, n_wn // 2 if n_wn % 2 == 0 else 0, 1):
        if cand > 0 and cand * slot1_b <= avail_b:
            return cand * slot1_b
    return f2_b


def _mxfp8_fwd_smem(
    dk_p: int, dv_p: int, bq: int, bk: int, n_k: int, n_v: int, n_cwarps: int, warp_d: int,
    q_mode: int = 2, mincta: int = 1,
) -> int:
    sfk_r, sfv_r = cdiv(dk_p // 32, 4), cdiv(dv_p // 32, 4)
    sfk_u = (n_k * (bk // 32) * sfk_r + 3) & ~3
    sfv_u = (n_v * (bk // 32) * sfv_r + 3) & ~3
    qam_u = 2 * (((bq // 32) * sfk_r * 4 + 3) & ~3)
    q_b = 0 if q_mode == 1 else bq * dk_p
    base_b = q_b + n_k * bk * dk_p + n_v * bk * dv_p + (sfk_u + sfv_u + qam_u) * 4
    lim = 50176 if mincta == 2 else 101376
    avail_red = lim - ((base_b + 127) & ~127) - 256
    red_b = _mxfp8_red_plan_b(n_cwarps // warp_d, warp_d, bk // 8, avail_red)
    return ((base_b + red_b + 127) & ~127) + 256


def _mxfp8_dq_smem(
    dk_p: int, dv_p: int, bq: int, bk: int, n_k: int, n_v: int, n_cwarps: int, warp_d: int,
    qdo_mode: int = 2, mincta: int = 1,
) -> int:
    sfk_r, sfv_r = cdiv(dk_p // 32, 4), cdiv(dv_p // 32, 4)
    sfk_u = (n_k * (bk // 32) * sfk_r + 3) & ~3
    sfv_u = (n_v * (bk // 32) * sfv_r + 3) & ~3
    qdo_b = 0 if qdo_mode == 1 else (bq * dv_p if qdo_mode == 3 else bq * (dv_p + dk_p))
    base_b = qdo_b + n_k * bk * dk_p + n_v * bk * dv_p + (sfk_u + sfv_u) * 4
    lim = 50176 if mincta == 2 else 101376
    avail_red = lim - ((base_b + 127) & ~127) - 256
    red_b = _mxfp8_red_plan_b(n_cwarps // warp_d, warp_d, bk // 8, avail_red)
    return ((base_b + red_b + 127) & ~127) + 256


def _mxfp8_dkv_smem(
    dk_p: int, dv_p: int, bk: int, bq: int, n_q: int, n_do: int, n_cwarps: int, warp_d: int,
    kv_mode: int = 0, mincta: int = 1,
) -> int:
    sfk_r, sfv_r = cdiv(dk_p // 32, 4), cdiv(dv_p // 32, 4)
    sfq_u = (n_q * (bq // 32) * sfk_r + 3) & ~3
    sfdo_u = (n_do * (bq // 32) * sfv_r + 3) & ~3
    ld_b = (n_q * bq * 8 + 15) & ~15
    kv_b = 0 if kv_mode == 1 else (bk * dv_p if kv_mode == 2 else bk * (dk_p + dv_p))
    base_b = kv_b + n_q * bq * dk_p + n_do * bq * dv_p + (sfq_u + sfdo_u) * 4 + ld_b
    lim = 50176 if mincta == 2 else 101376
    avail_red = lim - ((base_b + 127) & ~127) - 256
    red_b = _mxfp8_red_plan_b(n_cwarps // warp_d, warp_d, bq // 8, avail_red)
    return ((base_b + red_b + 127) & ~127) + 256


# SM121A 3D-TMA Warp-Specialized CLC MXFP8 configs (13 decoupled buckets, DK_PAD<=576, DV_PAD<=512):
# (dk_p, dv_p) -> (BQ, BK, STRIP_K, STRIP_V, NTHR, SMEM)
_MXFP8_FWD_TMA_CFG = {
    (64,   64): ( 64, 128,  64,  64, 256, _mxfp8_fwd_smem( 64,  64,  64, 128, 2, 2, 4, 1, 2, 2)),
    (96,   64): (128, 128,  32,  64, 384, _mxfp8_fwd_smem( 96,  64, 128, 128, 3, 3, 8, 1, 2, 1)),
    (96,   96): (128, 128,  32,  32, 384, _mxfp8_fwd_smem( 96,  96, 128, 128, 3, 3, 8, 1, 2, 1)),
    (128,  64): (128, 128, 128,  64, 384, _mxfp8_fwd_smem(128,  64, 128, 128, 3, 3, 8, 1, 2, 1)),
    (128, 128): (128, 128, 128, 128, 384, _mxfp8_fwd_smem(128, 128, 128, 128, 2, 2, 8, 1, 2, 1)),
    (192, 128): (128, 128,  64, 128, 384, _mxfp8_fwd_smem(192, 128, 128, 128, 1, 2, 8, 1, 2, 1)),
    (256, 128): (128, 128, 128, 128, 384, _mxfp8_fwd_smem(256, 128, 128, 128, 2, 2, 8, 1, 1, 1)),
    (256, 256): (128,  64, 128, 128, 384, _mxfp8_fwd_smem(256, 256, 128,  64, 3, 3, 8, 1, 1, 1)),
    (320, 256): ( 64,  64,  64, 128, 384, _mxfp8_fwd_smem(320, 256,  64,  64, 2, 2, 8, 2, 1, 1)),
    (512, 256): ( 64,  64, 128, 128, 384, _mxfp8_fwd_smem(512, 256,  64,  64, 2, 1, 8, 2, 1, 1)),
    (512, 512): ( 64,  32, 128, 128, 384, _mxfp8_fwd_smem(512, 512,  64,  32, 2, 2, 8, 2, 1, 1)),
    (576, 256): ( 64,  64,  64, 128, 384, _mxfp8_fwd_smem(576, 256,  64,  64, 2, 1, 8, 2, 1, 1)),
    (576, 512): ( 64,  32,  64, 128, 384, _mxfp8_fwd_smem(576, 512,  64,  32, 3, 2, 8, 2, 1, 1)),
}

_MXFP8_DQ_TMA_CFG = {
    (64,   64): ( 64,  64,  64,  64, 256, _mxfp8_dq_smem( 64,  64,  64,  64, 3, 3, 4, 1, 2, 2)),
    (96,   64): (128,  64,  32,  64, 384, _mxfp8_dq_smem( 96,  64, 128,  64, 3, 3, 8, 1, 2, 1)),
    (96,   96): (128,  64,  32,  32, 384, _mxfp8_dq_smem( 96,  96, 128,  64, 3, 3, 8, 1, 2, 1)),
    (128,  64): (128,  64, 128,  64, 384, _mxfp8_dq_smem(128,  64, 128,  64, 3, 3, 8, 1, 2, 1)),
    (128, 128): (128,  64, 128, 128, 384, _mxfp8_dq_smem(128, 128, 128,  64, 2, 2, 8, 1, 2, 1)),
    (192, 128): (128,  64,  64, 128, 384, _mxfp8_dq_smem(192, 128, 128,  64, 2, 2, 8, 1, 4, 1)),
    (256, 128): (128,  32, 128, 128, 384, _mxfp8_dq_smem(256, 128, 128,  32, 3, 3, 8, 1, 0, 1)),
    (256, 256): (128,  32, 128, 128, 384, _mxfp8_dq_smem(256, 256, 128,  32, 2, 2, 8, 1, 0, 1)),
    (320, 256): ( 64,  64,  64, 128, 384, _mxfp8_dq_smem(320, 256,  64,  64, 2, 2, 8, 2, 1, 1)),
    (512, 256): ( 64,  32, 128, 128, 384, _mxfp8_dq_smem(512, 256,  64,  32, 2, 2, 8, 2, 0, 1)),
    (512, 512): ( 32,  32, 128, 128, 384, _mxfp8_dq_smem(512, 512,  32,  32, 2, 2, 8, 4, 1, 1)),
    (576, 256): ( 32,  32,  64, 128, 384, _mxfp8_dq_smem(576, 256,  32,  32, 3, 2, 8, 4, 3, 1)),
    (576, 512): ( 32,  32,  64, 128, 384, _mxfp8_dq_smem(576, 512,  32,  32, 2, 2, 8, 4, 1, 1)),
}

# (dk_p, dv_p) -> (BK, BQ, STRIP_K, STRIP_V, NTHR, SMEM)
_MXFP8_DKV_TMA_CFG = {
    (64,   64): (128, 64,  64,  64, 384, _mxfp8_dkv_smem( 64,  64, 128, 64, 3, 3, 8, 1, 3, 1)),
    (96,   64): (128, 64,  32,  64, 384, _mxfp8_dkv_smem( 96,  64, 128, 64, 3, 3, 8, 1, 3, 1)),
    (96,   96): (128, 64,  32,  32, 384, _mxfp8_dkv_smem( 96,  96, 128, 64, 3, 3, 8, 1, 3, 1)),
    (128,  64): (128, 64, 128,  64, 384, _mxfp8_dkv_smem(128,  64, 128, 64, 3, 3, 8, 1, 3, 1)),
    (128, 128): (128, 64, 128, 128, 384, _mxfp8_dkv_smem(128, 128, 128, 64, 3, 3, 8, 1, 0, 1)),
    (192, 128): (128, 32,  64, 128, 384, _mxfp8_dkv_smem(192, 128, 128, 32, 3, 3, 8, 1, 0, 1)),
    (256, 128): ( 64, 64, 128, 128, 384, _mxfp8_dkv_smem(256, 128,  64, 64, 2, 2, 8, 2, 0, 1)),
    (256, 256): ( 64, 32, 128, 128, 384, _mxfp8_dkv_smem(256, 256,  64, 32, 3, 3, 8, 2, 2, 1)),
    (320, 256): ( 64, 32,  64, 128, 384, _mxfp8_dkv_smem(320, 256,  64, 32, 2, 2, 8, 2, 0, 1)),
    (512, 256): ( 32, 32, 128, 128, 384, _mxfp8_dkv_smem(512, 256,  32, 32, 3, 3, 8, 4, 1, 1)),
    (512, 512): ( 32, 32, 128, 128, 384, _mxfp8_dkv_smem(512, 512,  32, 32, 2, 1, 8, 4, 0, 1)),
    (576, 256): ( 32, 32,  64, 128, 384, _mxfp8_dkv_smem(576, 256,  32, 32, 2, 2, 8, 4, 0, 1)),
    (576, 512): ( 16, 32,  64, 128, 256, _mxfp8_dkv_smem(576, 512,  16, 32, 2, 2, 4, 4, 0, 1)),
}

def _bf16_red_b(warp_m: int, warp_d: int, n_wn: int, avail_b: int) -> int:
    if warp_d == 1:
        return 0
    slot1_b = warp_m * warp_d * 32 * 16
    asym_b = warp_m * 32 * 16
    f2_b = warp_m * warp_d * 32 * 8
    if 2 * n_wn * slot1_b <= avail_b:
        return 2 * n_wn * slot1_b
    if n_wn >= 2 and (n_wn % 2 == 0) and 2 * (n_wn // 2) * slot1_b <= avail_b:
        return 2 * (n_wn // 2) * slot1_b
    if n_wn >= 4 and (n_wn % 4 == 0) and 2 * (n_wn // 4) * slot1_b <= avail_b:
        return 2 * (n_wn // 4) * slot1_b
    if 2 * slot1_b <= avail_b:
        return 2 * slot1_b
    if warp_d == 2 and asym_b <= avail_b:
        return asym_b
    return f2_b


def _bf16_fwd_smem(
    dk_p: int, dv_p: int, bq: int, bk: int, n_k: int, n_v: int,
    n_cwarps: int, warp_d: int, q_mode: int, mincta: int,
) -> int:
    q_b = 0 if q_mode == 1 else bq * dk_p * 2
    data_b = q_b + n_k * bk * dk_p * 2 + n_v * bk * dv_p * 2
    lim = 50176 if mincta == 2 else 101376
    red_b = _bf16_red_b(n_cwarps // warp_d, warp_d, bk // 8, lim - data_b - 512)
    return ((data_b + red_b + 127) & ~127) + 512


def _bf16_dq_smem(
    dk_p: int, dv_p: int, bq: int, bk: int, n_k: int, n_v: int,
    n_cwarps: int, warp_d: int, qdo_mode: int, mincta: int,
) -> int:
    qdo_b = bq * (dk_p + dv_p) * 2 if qdo_mode == 0 else (bq * dv_p * 2 if qdo_mode == 2 else 0)
    data_b = qdo_b + n_k * bk * dk_p * 2 + n_v * bk * dv_p * 2
    lim = 50176 if mincta == 2 else 101376
    meta_b = ((((32 + (n_k + n_v) * 16 + 15) & ~15) + 128 + bq * 4 + n_cwarps * 4) + 127) & ~127
    red_b = _bf16_red_b(n_cwarps // warp_d, warp_d, bk // 8, lim - data_b - meta_b)
    return ((data_b + red_b + 127) & ~127) + meta_b


def _bf16_dkv_smem(
    dk_p: int, dv_p: int, bk: int, bq: int, n_q: int, n_do: int,
    n_cwarps: int, warp_d: int, kv_mode: int, mincta: int,
) -> int:
    kv_b = bk * (dk_p + dv_p) * 2 if kv_mode == 0 else (bk * dv_p * 2 if kv_mode == 2 else 0)
    ld_b = (n_q * bq * 8 + 127) & ~127
    data_b = kv_b + n_q * bq * dk_p * 2 + n_do * bq * dv_p * 2 + ld_b
    lim = 50176 if mincta == 2 else 101376
    red_b = _bf16_red_b(n_cwarps // warp_d, warp_d, bq // 8, lim - data_b - 512)
    return ((data_b + red_b + 127) & ~127) + 512


# SM121A 3D-TMA Warp-Specialized CLC BF16 configs (13 decoupled buckets, DK_PAD<=576, DV_PAD<=512):
# (dk_p, dv_p) -> (BQ, BK, STRIP, SWIZZLE, NTHR, SMEM)
_BF16_FWD_TMA_CFG = {
    (64,   64): (128, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem( 64,  64, 128, 64, 3, 3, 8, 1, 2, 1)),
    (96,   64): (128, 64, 32, CU_TENSOR_MAP_SWIZZLE_64B,  384, _bf16_fwd_smem( 96,  64, 128, 64, 3, 3, 8, 1, 2, 1)),
    (96,   96): (128, 64, 32, CU_TENSOR_MAP_SWIZZLE_64B,  384, _bf16_fwd_smem( 96,  96, 128, 64, 3, 3, 8, 1, 2, 1)),
    (128,  64): (128, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem(128,  64, 128, 64, 3, 2, 8, 1, 2, 1)),
    (128, 128): (128, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem(128, 128, 128, 64, 2, 2, 8, 1, 2, 1)),
    (192, 128): (128, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem(192, 128, 128, 64, 2, 2, 8, 1, 1, 1)),
    (256, 128): (128, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem(256, 128, 128, 32, 3, 3, 8, 1, 1, 1)),
    (256, 256): (128, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem(256, 256, 128, 32, 2, 2, 8, 1, 1, 1)),
    (320, 256): ( 64, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem(320, 256,  64, 32, 2, 2, 8, 2, 1, 1)),
    (512, 256): ( 64, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem(512, 256,  64, 16, 3, 3, 8, 2, 1, 1)),
    (512, 512): ( 64, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem(512, 512,  64, 16, 1, 1, 8, 2, 0, 1)),
    (576, 256): ( 64, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem(576, 256,  64, 16, 3, 3, 8, 2, 1, 1)),
    (576, 512): ( 64, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_fwd_smem(576, 512,  64, 16, 2, 3, 8, 2, 1, 1)),
}

_BF16_DQ_TMA_CFG = {
    (64,   64): ( 64, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, 256, _bf16_dq_smem( 64,  64,  64, 64, 3, 3, 4, 1, 1, 2)),
    (96,   64): (128, 64, 32, CU_TENSOR_MAP_SWIZZLE_64B,  384, _bf16_dq_smem( 96,  64, 128, 64, 3, 3, 8, 1, 1, 1)),
    (96,   96): (128, 64, 32, CU_TENSOR_MAP_SWIZZLE_64B,  384, _bf16_dq_smem( 96,  96, 128, 64, 3, 3, 8, 1, 1, 1)),
    (128,  64): (128, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dq_smem(128,  64, 128, 64, 3, 3, 8, 1, 2, 1)),
    (128, 128): (128, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dq_smem(128, 128, 128, 64, 2, 2, 8, 1, 2, 1)),
    (192, 128): (128, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dq_smem(192, 128, 128, 32, 3, 3, 8, 1, 2, 1)),
    (256, 128): ( 64, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dq_smem(256, 128,  64, 32, 2, 2, 8, 2, 1, 1)),
    (256, 256): ( 64, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dq_smem(256, 256,  64, 32, 2, 2, 8, 2, 1, 1)),
    (320, 256): ( 32, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dq_smem(320, 256,  32, 32, 2, 2, 8, 4, 1, 1)),
    (512, 256): ( 32, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dq_smem(512, 256,  32, 16, 2, 2, 8, 4, 1, 1)),
    (512, 512): ( 32, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dq_smem(512, 512,  32, 16, 2, 2, 8, 4, 1, 1)),
    (576, 256): ( 32, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dq_smem(576, 256,  32, 16, 2, 2, 8, 4, 2, 1)),
    (576, 512): ( 32, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dq_smem(576, 512,  32, 16, 2, 2, 8, 4, 1, 1)),
}

# (dk_p, dv_p) -> (BK, BQ, STRIP, SWIZZLE, NTHR, SMEM)
_BF16_DKV_TMA_CFG = {
    (64,   64): ( 64, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, 256, _bf16_dkv_smem( 64,  64,  64, 64, 3, 2, 4, 1, 1, 2)),
    (96,   64): (128, 64, 32, CU_TENSOR_MAP_SWIZZLE_64B,  384, _bf16_dkv_smem( 96,  64, 128, 64, 3, 3, 8, 1, 1, 1)),
    (96,   96): (128, 64, 32, CU_TENSOR_MAP_SWIZZLE_64B,  384, _bf16_dkv_smem( 96,  96, 128, 64, 3, 3, 8, 1, 1, 1)),
    (128,  64): (128, 64, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dkv_smem(128,  64, 128, 64, 2, 2, 8, 1, 0, 1)),
    (128, 128): (128, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dkv_smem(128, 128, 128, 32, 2, 2, 8, 1, 0, 1)),
    (192, 128): ( 64, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dkv_smem(192, 128,  64, 32, 2, 2, 8, 2, 1, 1)),
    (256, 128): ( 64, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dkv_smem(256, 128,  64, 32, 2, 2, 8, 2, 1, 1)),
    (256, 256): ( 64, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dkv_smem(256, 256,  64, 16, 3, 3, 8, 2, 2, 1)),
    (320, 256): ( 32, 32, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dkv_smem(320, 256,  32, 32, 2, 2, 8, 4, 1, 1)),
    (512, 256): ( 32, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dkv_smem(512, 256,  32, 16, 2, 2, 8, 4, 2, 1)),
    (512, 512): ( 16, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 256, _bf16_dkv_smem(512, 512,  16, 16, 2, 1, 4, 4, 0, 1)),
    (576, 256): ( 32, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 384, _bf16_dkv_smem(576, 256,  32, 16, 2, 2, 8, 4, 2, 1)),
    (576, 512): ( 16, 16, 64, CU_TENSOR_MAP_SWIZZLE_128B, 256, _bf16_dkv_smem(576, 512,  16, 16, 2, 1, 4, 4, 0, 1)),
}


def _bf16_dkv_split_g(
    T: int, H_q: int, H_k: int, bk_kv: int, bq_kv: int, mincta: int,
    causal: int, window_size: int, dk_ptr: int, dv_ptr: int,
) -> int:
    G = H_q // H_k
    if G < 2 or ((dk_ptr | dv_ptr) & 15) != 0:
        return 1
    n_base = cdiv(T, bk_kv) * H_k
    slots = 48 * mincta
    waves = (8 if G >= 8 else 4) if (causal and window_size == 0) else 2
    target = slots * waves
    if n_base >= target:
        return 1
    n_qt = cdiv(T, bq_kv)
    sg = 1
    for cand in (2, 4, 8):
        if cand <= G and n_base * sg < target and n_qt * (G // cand) >= 8:
            sg = cand
    return sg


def _mxfp8_dkv_split_g(
    T: int, H_q: int, H_k: int, bk_kv: int, bq_kv: int, mincta: int,
    causal: int, window_size: int, dk_ptr: int, dv_ptr: int,
) -> int:
    G = H_q // H_k
    if G < 2 or ((dk_ptr | dv_ptr) & 15) != 0:
        return 1
    n_base = cdiv(T, bk_kv) * H_k
    slots = 48 * mincta
    waves = (4 if G >= 8 else 2) if (causal and window_size == 0) else 2
    target = slots * waves
    if n_base >= target:
        return 1
    n_qt = cdiv(T, bq_kv)
    sg = 1
    for cand in (2, 4, 8):
        if cand <= G and n_base * sg < target and n_qt * (G // cand) >= 8:
            sg = cand
    return sg


def _bf16_unaligned_bucket(D_k: int, D_v: int) -> tuple[str, int, int]:
    if D_k <= 128 and D_v <= 128:
        return ("128", 128, 128)
    if D_k <= 256 and D_v <= 256:
        return ("256", 256, 256)
    if D_k <= 512 and D_v <= 512:
        return ("512", 512, 512)
    return ("576_512", 576, 512)


def launch_mxfp8_fwd(
    ctx: ExecContext, node: Node,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, sink: GpuTensor | None,
    out: GpuTensor, lse: GpuTensor, out_id: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    dk_p, dv_p = mxfp8_bucket(D_k, D_v)
    sfk_str = cdiv(dk_p // 32, 4) * 4
    sfv_str = cdiv(dv_p // 32, 4) * 4
    q_fp8, sfq = ctx.get_aux(out_id, "q_fp8"), ctx.get_aux(out_id, "sfq")
    k_fp8, sfk = ctx.get_aux(out_id, "k_fp8"), ctx.get_aux(out_id, "sfk")
    v_fp8, sfv = ctx.get_aux(out_id, "v_fp8"), ctx.get_aux(out_id, "sfv")
    skip_qk = bool(node.attrs.get("_skip_qk_pack", False))
    if skip_qk:
        launch_pack_kv_mxfp8_2d(
            ctx, None, None, None, v, v_fp8, sfv,
            T, H_k, D_k, dk_p, sfk_str, D_v, dv_p, sfv_str, stream, v_only=True,
        )
    else:
        launch_pack_kv_mxfp8_2d(
            ctx, k, k_fp8, sfk, v, v_fp8, sfv,
            T, H_k, D_k, dk_p, sfk_str, D_v, dv_p, sfv_str, stream,
        )

    bq, bk, strip_k, strip_v, nthr, smem = _MXFP8_FWD_TMA_CFG[(dk_p, dv_p)]
    tk = encode_tma_3d_u8(drv, k_fp8.ptr, T, H_k, dk_p, strip_k, bk, _MXFP8_SWZ[strip_k])
    tv = encode_tma_3d_u8(drv, v_fp8.ptr, T, H_k, dv_p, strip_v, bk, _MXFP8_SWZ[strip_v])
    fn = ctx.get_csrc_fn(CU_ATTN_MXFP8_FWD, f"mt_attn_mxfp8_fwd_{dk_p}_{dv_p}")
    drv.launch(
        fn, (cdiv(T, bq) * H_q, 1, 1), (nthr, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(q_fp8.ptr), c_ptr(sfq.ptr),
            tk, tv,
            c_ptr(sfk.ptr), c_ptr(sfv.ptr),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(out.ptr), c_ptr(lse.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=smem, pdl=True,
    )
    ctx.l2_demote_multi((k_fp8, v_fp8, sfk, sfv), stream, pdl=True)


def launch_mxfp8_bwd(
    ctx: ExecContext, node: Node,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, dy: GpuTensor,
    o_fwd: GpuTensor, sink: GpuTensor | None,
    lse: GpuTensor, dsink_f32: GpuTensor | None,
    dq_out: GpuTensor, dk_out: GpuTensor, dv_out: GpuTensor, fwd_oid: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    dk_p, dv_p = mxfp8_bucket(D_k, D_v)
    n_t32 = cdiv(T, 32)
    sfv_str = cdiv(dv_p // 32, 4) * 4
    t_pad = cdiv(T, 128) * 128
    q_fp8, sfq = ctx.get_aux(fwd_oid, "q_fp8"), ctx.get_aux(fwd_oid, "sfq")
    k_fp8, sfk = ctx.get_aux(fwd_oid, "k_fp8"), ctx.get_aux(fwd_oid, "sfk")
    v_fp8, sfv = ctx.get_aux(fwd_oid, "v_fp8"), ctx.get_aux(fwd_oid, "sfv")
    do_fp8 = get_attn_workspace(ctx, stream, "do_fp8", (T, H_q, dv_p), "u8")
    sfdo = get_attn_workspace(ctx, stream, "sfdo", (H_q, n_t32, sfv_str), "u8")
    ld_ht = get_attn_workspace(ctx, stream, "ld_ht", (H_q, t_pad, 2), "f32")

    bk_kv, bq_kv, strip_kkv, strip_vkv, nthr_kv, smem_dkv = _MXFP8_DKV_TMA_CFG[(dk_p, dv_p)]
    mincta_kv = 1
    split_g = 1 if (bk_kv < 32 or (D_k & 7) != 0 or (D_v & 7) != 0) else _mxfp8_dkv_split_g(
        T, H_q, H_k, bk_kv, bq_kv, mincta_kv, causal, window_size, dk_out.ptr, dv_out.ptr,
    )
    if split_g > 1:
        # Zero dK/dV before pack_do -> bwd_dq -> bwd_dkv so all 3 stay back-to-back PDL-chained.
        drv.memset_async(dk_out.ptr, 0, T * H_k * D_k * 2, stream)
        drv.memset_async(dv_out.ptr, 0, T * H_k * D_v * 2, stream)

    launch_pack_do_delta_dsink_mxfp8(
        ctx, dy, o_fwd, lse, sink, do_fp8, sfdo, _NULL_F32, ld_ht, dsink_f32,
        T, t_pad, H_q, D_v, dv_p, sfv_str, stream,
    )

    use_aux = (bk_kv >= 32) and (T * (H_q + H_k) * (dk_p + dv_p) <= 192 * 1024 * 1024)
    if use_aux:
        aux_stream, ev_fork, ev_join = ctx.get_aux_stream()
        drv.event_record(ev_fork, stream)
        drv.stream_wait_event(aux_stream, ev_fork)
    else:
        aux_stream, ev_join = stream, None

    bq, bk, strip_k, strip_v, nthr_q, smem_dq = _MXFP8_DQ_TMA_CFG[(dk_p, dv_p)]
    swz_k, swz_v = _MXFP8_SWZ[strip_k], _MXFP8_SWZ[strip_v]
    tq_dq  = encode_tma_3d_u8(drv, q_fp8.ptr,  T, H_q, dk_p, strip_k, bq, swz_k)
    tdo_dq = encode_tma_3d_u8(drv, do_fp8.ptr, T, H_q, dv_p, strip_v, bq, swz_v)
    tk_dq  = encode_tma_3d_u8(drv, k_fp8.ptr,  T, H_k, dk_p, strip_k, bk, swz_k)
    tv_dq  = encode_tma_3d_u8(drv, v_fp8.ptr,  T, H_k, dv_p, strip_v, bk, swz_v)
    fn_dq = ctx.get_csrc_fn(CU_ATTN_MXFP8_BWD_DQ, f"mt_attn_mxfp8_bwd_dq_{dk_p}_{dv_p}")
    drv.launch(
        fn_dq, (cdiv(T, bq) * H_q, 1, 1), (nthr_q, 1, 1),
        [
            tq_dq, tdo_dq, tk_dq, tv_dq,
            c_ptr(sfq.ptr), c_ptr(sfdo.ptr), c_ptr(sfk.ptr), c_ptr(sfv.ptr),
            c_ptr(ld_ht.ptr), c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=smem_dq, pdl=True,
    )

    swz_kkv, swz_vkv = _MXFP8_SWZ[strip_kkv], _MXFP8_SWZ[strip_vkv]
    tq_kv  = encode_tma_3d_u8(drv, q_fp8.ptr,  T, H_q, dk_p, strip_kkv, bq_kv, swz_kkv)
    tdo_kv = encode_tma_3d_u8(drv, do_fp8.ptr, T, H_q, dv_p, strip_vkv, bq_kv, swz_vkv)
    tk_kv  = encode_tma_3d_u8(drv, k_fp8.ptr,  T, H_k, dk_p, strip_kkv, bk_kv, swz_kkv)
    tv_kv  = encode_tma_3d_u8(drv, v_fp8.ptr,  T, H_k, dv_p, strip_vkv, bk_kv, swz_vkv)
    fn_dkv = ctx.get_csrc_fn(CU_ATTN_MXFP8_BWD_DKV, f"mt_attn_mxfp8_bwd_dkv_{dk_p}_{dv_p}")
    drv.launch(
        fn_dkv, (cdiv(T, bk_kv) * H_k * split_g, 1, 1), (nthr_kv, 1, 1),
        [
            tq_kv, tdo_kv, tk_kv, tv_kv,
            c_ptr(sfq.ptr), c_ptr(sfdo.ptr), c_ptr(sfk.ptr), c_ptr(sfv.ptr),
            c_ptr(ld_ht.ptr), c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(dk_out.ptr), c_ptr(dv_out.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap), c_i32(split_g),
        ],
        aux_stream, smem_bytes=smem_dkv, pdl=(not use_aux),
    )
    if use_aux:
        assert ev_join is not None
        drv.event_record(ev_join, aux_stream)
        drv.stream_wait_event(stream, ev_join)
    ctx.l2_discard_multi((do_fp8, sfdo, ld_ht), stream, pdl=True)


def launch_bf16_fwd(
    ctx: ExecContext,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, sink: GpuTensor | None,
    out: GpuTensor, lse: GpuTensor,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    dk_p, dv_p = bf16_bucket(D_k, D_v)
    can_tma = (
        (D_k & 7) == 0 and (D_v & 7) == 0 and D_k > 0 and D_v > 0 and T > 0
        and ((q.ptr | k.ptr | v.ptr) & 15) == 0
    )
    if can_tma:
        bq, bk, strip, swz, nthr, smem = _BF16_FWD_TMA_CFG[(dk_p, dv_p)]
        tq = encode_tma_3d_bf16(drv, q.ptr, T, H_q, D_k, strip, bq, swz)
        tk = encode_tma_3d_bf16(drv, k.ptr, T, H_k, D_k, strip, bk, swz)
        tv = encode_tma_3d_bf16(drv, v.ptr, T, H_k, D_v, strip, bk, swz)
        fn = ctx.get_csrc_fn(CU_ATTN_BF16_FWD, f"mt_attn_bf16_fwd_{dk_p}_{dv_p}")
        drv.launch(
            fn, (cdiv(T, bq) * H_q, 1, 1), (nthr, 1, 1),
            [
                tq, tk, tv,
                c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(out.ptr), c_ptr(lse.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, smem_bytes=smem, pdl=True,
        )
        return

    tag, dpk_u, dpv_u = _bf16_unaligned_bucket(D_k, D_v)
    bq_u, bk_u, sred_u = (16, 16, 2048) if dpk_u >= 512 else (64, 32, 0)
    smem = (bq_u * dpk_u + bk_u * (dpk_u + dpv_u)) * 2 + sred_u
    fn = ctx.get_csrc_fn(CU_ATTN_BF16_UNALIGNED, f"mt_attn_bf16_fwd_unaligned_{tag}")
    drv.launch(
        fn, (cdiv(T, bq_u) * H_q, 1, 1), (128, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(out.ptr), c_ptr(lse.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=smem,
    )


def launch_bf16_bwd(
    ctx: ExecContext,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, dy: GpuTensor,
    o_fwd: GpuTensor, sink: GpuTensor | None,
    lse: GpuTensor, dsink_f32: GpuTensor | None, delta: GpuTensor | None,
    dq_out: GpuTensor, dk_out: GpuTensor, dv_out: GpuTensor,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    dk_p, dv_p = bf16_bucket(D_k, D_v)
    can_tma = (
        (D_k & 7) == 0 and (D_v & 7) == 0 and D_k > 0 and D_v > 0 and T > 0
        and ((q.ptr | k.ptr | v.ptr | dy.ptr | o_fwd.ptr) & 15) == 0
    )
    if can_tma:
        t_pad = cdiv(T, 128) * 128
        ld_ht = get_attn_workspace(ctx, stream, "ld_ht", (H_q, t_pad, 2), "f32")
        bk_kv, bq_kv, strip_kv, swz_kv, nthr_kv, smem_dkv = _BF16_DKV_TMA_CFG[(dk_p, dv_p)]
        mincta_kv = 2 if (dk_p == 64 and dv_p == 64) else 1
        split_g = _bf16_dkv_split_g(
            T, H_q, H_k, bk_kv, bq_kv, mincta_kv, causal, window_size, dk_out.ptr, dv_out.ptr,
        )
        if split_g > 1:
            # Zero dK/dV before bwd_dq so bwd_dq -> bwd_dkv stays back-to-back PDL-chained.
            drv.memset_async(dk_out.ptr, 0, T * H_k * D_k * 2, stream)
            drv.memset_async(dv_out.ptr, 0, T * H_k * D_v * 2, stream)

        bq, bk, strip, swz, nthr_q, smem_dq = _BF16_DQ_TMA_CFG[(dk_p, dv_p)]
        tq_dq  = encode_tma_3d_bf16(drv, q.ptr,  T, H_q, D_k, strip, bq, swz)
        tdo_dq = encode_tma_3d_bf16(drv, dy.ptr, T, H_q, D_v, strip, bq, swz)
        tk_dq  = encode_tma_3d_bf16(drv, k.ptr,  T, H_k, D_k, strip, bk, swz)
        tv_dq  = encode_tma_3d_bf16(drv, v.ptr,  T, H_k, D_v, strip, bk, swz)
        fn_dq = ctx.get_csrc_fn(CU_ATTN_BF16_BWD_DQ, f"mt_attn_bf16_bwd_dq_{dk_p}_{dv_p}")
        drv.launch(
            fn_dq, (cdiv(T, bq) * H_q, 1, 1), (nthr_q, 1, 1),
            [
                tq_dq, tdo_dq, tk_dq, tv_dq,
                c_ptr(o_fwd.ptr), c_ptr(lse.ptr),
                c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(ld_ht.ptr),
                c_ptr(dsink_f32.ptr if dsink_f32 is not None else 0),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
                c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, smem_bytes=smem_dq, pdl=True,
        )

        tq_kv  = encode_tma_3d_bf16(drv, q.ptr,  T, H_q, D_k, strip_kv, bq_kv, swz_kv)
        tdo_kv = encode_tma_3d_bf16(drv, dy.ptr, T, H_q, D_v, strip_kv, bq_kv, swz_kv)
        tk_kv  = encode_tma_3d_bf16(drv, k.ptr,  T, H_k, D_k, strip_kv, bk_kv, swz_kv)
        tv_kv  = encode_tma_3d_bf16(drv, v.ptr,  T, H_k, D_v, strip_kv, bk_kv, swz_kv)
        fn_dkv = ctx.get_csrc_fn(CU_ATTN_BF16_BWD_DKV, f"mt_attn_bf16_bwd_dkv_{dk_p}_{dv_p}")
        drv.launch(
            fn_dkv, (cdiv(T, bk_kv) * H_k * split_g, 1, 1), (nthr_kv, 1, 1),
            [
                tq_kv, tdo_kv, tk_kv, tv_kv,
                c_ptr(ld_ht.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(dk_out.ptr), c_ptr(dv_out.ptr),
                c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap), c_i32(split_g),
            ],
            stream, smem_bytes=smem_dkv, pdl=True,
        )
        ctx.l2_discard_multi((ld_ht,), stream, pdl=True)
        return

    assert delta is not None
    tag, dpk_u, dpv_u = _bf16_unaligned_bucket(D_k, D_v)
    bq_dq, bk_dq, sred_dq = (16, 16, 2048) if dpk_u >= 512 else (64, 32, 0)
    smem_dq = ((bq_dq + bk_dq) * (dpk_u + dpv_u)) * 2 + sred_dq
    fn_dq = ctx.get_csrc_fn(CU_ATTN_BF16_UNALIGNED, f"mt_attn_bf16_bwd_dq_unaligned_{tag}")
    drv.launch(
        fn_dq, (cdiv(T, bq_dq) * H_q, 1, 1), (128, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr), c_ptr(dy.ptr),
            c_ptr(lse.ptr), c_ptr(delta.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=smem_dq,
    )
    bk_dkv, bq_dkv, sred_dkv = (
        (64, 32, 0) if dpk_u == 128 else ((32, 32, 2048) if dpk_u == 256 else (16, 16, 2048))
    )
    smem_dkv = ((bk_dkv + bq_dkv) * (dpk_u + dpv_u)) * 2 + sred_dkv
    fn_dkv = ctx.get_csrc_fn(CU_ATTN_BF16_UNALIGNED, f"mt_attn_bf16_bwd_dkv_unaligned_{tag}")
    drv.launch(
        fn_dkv, (cdiv(T, bk_dkv) * H_k, 1, 1), (128, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr), c_ptr(dy.ptr),
            c_ptr(lse.ptr), c_ptr(delta.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(dk_out.ptr), c_ptr(dv_out.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=smem_dkv,
    )
    ctx.l2_discard_multi((delta,), stream, pdl=True)
