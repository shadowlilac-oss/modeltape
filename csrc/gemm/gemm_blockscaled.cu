 // SM121A (Blackwell GB10) Persistent Warp-Specialized Block-Scaled Tensor Core GEMM Engine
 //   MODE 0: Dense NVFP4      (OMMA.SF.16864 UE4M3)     TILE_K=128, A=64B, B=64B,  SF=8B, E=0
 //   MODE 1: Sparse 4:8 NVFP4 (OMMA.SF.SP.168128 UE4M3) TILE_K=256, A=64B, B=128B, SF=8B, E=16B
 //   MODE 2: Dense MXFP8      (QMMA.SF.16832 UE8M0)     TILE_K=64,  A=64B, B=64B,  SF=4B, E=0
 //   MODE 3: Sparse 2:4 MXFP8 (QMMA.SF.SP.16864 UE8M0)  TILE_K=128, A=64B, B=128B, SF=4B, E=16B
 //   MODE 5: Dense NVFP4-E8   (OMMA.SF.16864.E8.4X)     TILE_K=128, A=64B, B=64B,  SF=8B, E=0 (PTX 9.1 UE8M0)
 //   MODE 6: Dense FP8 E4M3   (QMMA.16832)              TILE_K=64,  A=64B, B=64B,  SF=0B, E=0 (per-tensor scale)
 // Zero spills, <= 99 KB SMEM, 2D TMA + 1D Bulk OOB + 2-slot Hardware CLC Work Stealing.
#include "gemm/gemm_blockscaled_template.cuh"

#define DEFINE_BS_GEMM(NAME, MODE, TM, TMA_EPI) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a, \
    const __grid_constant__ PtxTensorMap tmap_b, \
    const __grid_constant__ PtxTensorMap tmap_c, \
    const uint8_t* __restrict__ gSFA, \
    const uint8_t* __restrict__ gSFB, \
    const uint32_t* __restrict__ gE, \
    __nv_bfloat16* __restrict__ gC, \
    const float* __restrict__ sA_pair, \
    const float* __restrict__ sB_pair, \
    float outer_scale_const, \
    int M, int N, int num_k_tiles, \
    int k_start, int k_end, \
    int num_m_tiles, int num_n_tiles, int total_tiles, \
    int swz_grp, int sweep_m, int pol_flags, int accum_c, \
    const __nv_bfloat16* __restrict__ gRes \
) { \
    mt_gemm_blockscaled_impl<MODE, TM, TMA_EPI>( \
        &tmap_a, &tmap_b, &tmap_c, gSFA, gSFB, gE, gC, sA_pair, sB_pair, outer_scale_const, \
        M, N, num_k_tiles, k_start, k_end, num_m_tiles, num_n_tiles, total_tiles, \
        swz_grp, sweep_m, pol_flags, accum_c, gRes); \
}

DEFINE_BS_GEMM(mt_gemm_nvfp4_d_256_tma,  0, 256, true)
DEFINE_BS_GEMM(mt_gemm_nvfp4_d_256_stg,  0, 256, false)
DEFINE_BS_GEMM(mt_gemm_nvfp4_d_128_stg,  0, 128, false)
DEFINE_BS_GEMM(mt_gemm_nvfp4_sp_256_tma, 1, 256, true)
DEFINE_BS_GEMM(mt_gemm_nvfp4_sp_256_stg, 1, 256, false)
DEFINE_BS_GEMM(mt_gemm_nvfp4_sp_128_stg, 1, 128, false)
DEFINE_BS_GEMM(mt_gemm_mxfp8_d_256_tma,  2, 256, true)
DEFINE_BS_GEMM(mt_gemm_mxfp8_d_256_stg,  2, 256, false)
DEFINE_BS_GEMM(mt_gemm_mxfp8_d_128_stg,  2, 128, false)
DEFINE_BS_GEMM(mt_gemm_mxfp8_sp_256_tma, 3, 256, true)
DEFINE_BS_GEMM(mt_gemm_mxfp8_sp_256_stg, 3, 256, false)
DEFINE_BS_GEMM(mt_gemm_mxfp8_sp_128_stg, 3, 128, false)
DEFINE_BS_GEMM(mt_gemm_nvfp4_e8_256_tma, 5, 256, true)
DEFINE_BS_GEMM(mt_gemm_nvfp4_e8_256_stg, 5, 256, false)
DEFINE_BS_GEMM(mt_gemm_nvfp4_e8_128_stg, 5, 128, false)
DEFINE_BS_GEMM(mt_gemm_fp8_d_256_tma,    6, 256, true)
DEFINE_BS_GEMM(mt_gemm_fp8_d_256_stg,    6, 256, false)
DEFINE_BS_GEMM(mt_gemm_fp8_d_128_stg,    6, 128, false)

#define DEFINE_BS_GEMM_SK(NAME, MODE, TM) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a, \
    const __grid_constant__ PtxTensorMap tmap_b, \
    const __grid_constant__ PtxTensorMap tmap_c, \
    const uint8_t* __restrict__ gSFA, \
    const uint8_t* __restrict__ gSFB, \
    const uint32_t* __restrict__ gE, \
    __nv_bfloat16* __restrict__ gC, \
    const float* __restrict__ sA_pair, \
    const float* __restrict__ sB_pair, \
    float outer_scale_const, \
    int M, int N, int num_k_tiles, \
    int split_k, int unused_kend, \
    int num_m_tiles, int num_n_tiles, int total_tiles, \
    int swz_grp, int sweep_m, int pol_flags, int accum_c \
) { \
    mt_gemm_blockscaled_impl<MODE, TM, false, true>( \
        &tmap_a, &tmap_b, &tmap_c, gSFA, gSFB, gE, gC, sA_pair, sB_pair, outer_scale_const, \
        M, N, num_k_tiles, split_k, unused_kend, num_m_tiles, num_n_tiles, total_tiles, \
        swz_grp, sweep_m, pol_flags, accum_c); \
}

DEFINE_BS_GEMM_SK(mt_gemm_nvfp4_d_256_sk, 0, 256)
DEFINE_BS_GEMM_SK(mt_gemm_nvfp4_d_128_sk, 0, 128)
DEFINE_BS_GEMM_SK(mt_gemm_mxfp8_d_256_sk, 2, 256)
DEFINE_BS_GEMM_SK(mt_gemm_mxfp8_d_128_sk, 2, 128)
DEFINE_BS_GEMM_SK(mt_gemm_nvfp4_e8_256_sk, 5, 256)
DEFINE_BS_GEMM_SK(mt_gemm_nvfp4_e8_128_sk, 5, 128)
DEFINE_BS_GEMM_SK(mt_gemm_fp8_d_256_sk,    6, 256)
DEFINE_BS_GEMM_SK(mt_gemm_fp8_d_128_sk,    6, 128)

 // Vectorized FP32 Split-K partial reduction -> BF16 (optional in-place accum_c=1 or fused + gRes).
extern "C" __global__ void mt_splitk_reduce_f32_to_bf16(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out,
    int64_t MN, int split_k, int accum_c,
    const __nv_bfloat16* __restrict__ gRes
) {
    const __nv_bfloat16* gAdd = (gRes != nullptr) ? gRes : (accum_c ? out : nullptr);
    int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (idx4 + 3 < MN && ((MN & 3) == 0)) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int k = 0; k < split_k; ++k) {
            float4 v = *reinterpret_cast<const float4*>(partials + static_cast<int64_t>(k) * MN + idx4);
            s0 += v.x;
            s1 += v.y;
            s2 += v.z;
            s3 += v.w;
        }
        uint2 dst_v;
        if (gAdd != nullptr) {
            uint2 prev = *reinterpret_cast<const uint2*>(gAdd + idx4);
            float p0, p1, p2, p3;
            bf16x2_to_f32x2(prev.x, p0, p1);
            bf16x2_to_f32x2(prev.y, p2, p3);
            dst_v.x = f32x2_to_bf16x2(s0 + p0, s1 + p1);
            dst_v.y = f32x2_to_bf16x2(s2 + p2, s3 + p3);
        } else {
            dst_v.x = f32x2_to_bf16x2(s0, s1);
            dst_v.y = f32x2_to_bf16x2(s2, s3);
        }
        *reinterpret_cast<uint2*>(out + idx4) = dst_v;
    } else {
        for (int64_t i = idx4; i < idx4 + 4 && i < MN; ++i) {
            float s = (gAdd != nullptr) ? __bfloat162float(gAdd[i]) : 0.0f;
            for (int k = 0; k < split_k; ++k) s += partials[static_cast<int64_t>(k) * MN + i];
            out[i] = __float2bfloat16(s);
        }
    }
}
