// SM121A (Blackwell GB10) Compiler-Fused RMSNorm / Residual+RMSNorm -> Direct GEMM Operand Quantizer.
// Computes RMSNorm (and optional residual add) in 1 register-cached 256-bit pass (D <= 4096, D % 16 == 0)
// and emits GEMM-ready tiled NVFP4 (mode 0) or MXFP8 (mode 2) operand A directly from registers.
// Eliminates re-reading BF16 `normed` before Q/K/V and gate/up GEMMs. Strict 0B register spills.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "gemm/gemm_common.cuh"
#include "common/reduce.cuh"

// 1. 0.004ms Strided 32-Row Amax Estimator for RMSNorm / Res+RMSNorm Output (CUDA-Graph safe).
// Grid: (1,), Block: (256,)
extern "C" __global__ void mt_fast_amax_rmsnorm_fwd(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_pair,
    int64_t rows, int D, float eps, float w_offset
) {
    int tid = threadIdx.x;
    int n_blk = D >> 4;
    float inv_D = 1.0f / static_cast<float>(D);
    int n_samp = (rows < 32) ? static_cast<int>(rows) : 32;
    int64_t step = (rows + n_samp - 1) / n_samp;
    float mx = 0.0f;

    for (int s = 0; s < n_samp; ++s) {
        int64_t r = static_cast<int64_t>(s) * step;
        if (r >= rows) break;
        const __nv_bfloat16* ar = a + r * D;
        const __nv_bfloat16* br = (b != nullptr) ? (b + r * D) : nullptr;
        float hv[16];
        float sq = 0.0f;
        if (tid < n_blk) {
            ptx_load_bf16x16(ar + tid * 16, hv);
            if (br != nullptr) {
                float bv[16];
                ptx_load_bf16x16(br + tid * 16, bv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) hv[i] += bv[i];
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) sq = __fmaf_rn(hv[i], hv[i], sq);
        }
        sq = block_reduce_sum_1bar(sq);
        float rstd = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
        if (tid < n_blk) {
            float wv[16];
            ptx_unpack_bf16x16(ld_global_256_nc_safe(w + tid * 16), wv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float y = hv[i] * rstd * (wv[i] + w_offset);
                mx = fmaxf(mx, fabsf(y));
            }
        }
        __syncthreads();
    }

    float v = block_reduce_max_256(mx);
    if (tid == 0) {
        float safety = (rows > 32) ? 1.5f : 1.05f;
        float sc = fmaxf((v * safety) / 384.0f, 1e-12f);
        out_pair[0] = sc;
        out_pair[1] = 1.0f / sc;
    }
}

// 2. Single-Pass Register-Cached RMSNorm / Res+RMSNorm -> Optional BF16 + GEMM-Tiled NVFP4 / MXFP8.
// Grid: (rows_pad,), Block: (256,)  (supports D <= 4096, D % 16 == 0)
template <bool HAS_RES, int MODE>
__device__ __forceinline__ void mt_rmsnorm_fwd_gemm_q_impl(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ normed_bf16,
    __nv_bfloat16* __restrict__ sum_out,
    float* __restrict__ inv_rms_out,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    const float* __restrict__ scale_pair,
    int R, int K, int R_pad, int K_pad, int tile_rows,
    float eps, float w_offset
) {
    int row = static_cast<int>(blockIdx.x);
    if (row >= R_pad) return;
    int tid = threadIdx.x;
    int n_blk = K >> 4;
    int k_blks_pad = K_pad >> 4;
    bool row_val = (row < R);

    float yv[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) yv[i] = 0.0f;

    if (row_val) {
        int64_t roff = static_cast<int64_t>(row) * K;
        float hv[16];
        float sq = 0.0f;
        if (tid < n_blk) {
            ptx_load_bf16x16(a + roff + tid * 16, hv);
            if constexpr (HAS_RES) {
                float bv[16];
                ptx_load_bf16x16(b + roff + tid * 16, bv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) hv[i] += bv[i];
                if (sum_out != nullptr) ptx_store_bf16x16(sum_out + roff + tid * 16, hv);
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) sq = __fmaf_rn(hv[i], hv[i], sq);
        }
        sq = block_reduce_sum_1bar(sq);
        float rstd = fast_rsqrt_f32(__fmaf_rn(sq, 1.0f / static_cast<float>(K), eps));
        if (tid == 0 && inv_rms_out != nullptr) inv_rms_out[row] = rstd;

        if (tid < n_blk) {
            float wv[16];
            ptx_unpack_bf16x16(ld_global_256_nc_safe(w + tid * 16), wv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) yv[i] = hv[i] * rstd * (wv[i] + w_offset);
            if (normed_bf16 != nullptr) ptx_store_bf16x16(normed_bf16 + roff + tid * 16, yv);
        }
    }

    bool blk_ok = (tid < k_blks_pad);
    int b16 = blk_ok ? tid : 0;
    int row_tile = row / tile_rows;
    int row_in_t = row - row_tile * tile_rows;
    float inv_outer = scale_pair ? scale_pair[1] : 1.0f;

    if constexpr (MODE == 0) {
        uint32_t p0, p1;
        uint8_t sf_b;
        ptx_quant_16_e2m1_dense<false>(yv, inv_outer, 0u, 0u, 0u, p0, p1, sf_b);
        if (blk_ok) {
            *reinterpret_cast<uint2*>(out_q + static_cast<int64_t>(row) * (K_pad >> 1) + b16 * 8) = make_uint2(p0, p1);
        }
        uint32_t s0 = blk_ok ? static_cast<uint32_t>(sf_b) : 0u;
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 1);
        uint32_t s01 = s0 | (s1 << 8);
        uint32_t s23 = __shfl_xor_sync(0xffffffffu, s01, 2);
        if (blk_ok && (b16 & 3) == 0) {
            int64_t tile_idx = static_cast<int64_t>(row_tile) * (K_pad >> 7) + (b16 >> 3);
            *reinterpret_cast<uint32_t*>(out_sf + (tile_idx * tile_rows + row_in_t) * 8 + ((b16 >> 2) & 1) * 4) =
                s01 | (s23 << 16);
        }
    } else {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(yv[i]));
        amax = pair_reduce_max(amax);
        float inv_sf;
        uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
        if (blk_ok) {
            u32x4 pk = {
                gemm_pack_e4m3x4<false>(yv[0],  yv[1],  yv[2],  yv[3],  inv_sf, 0u, 0u, 0u, 0u),
                gemm_pack_e4m3x4<false>(yv[4],  yv[5],  yv[6],  yv[7],  inv_sf, 0u, 0u, 0u, 0u),
                gemm_pack_e4m3x4<false>(yv[8],  yv[9],  yv[10], yv[11], inv_sf, 0u, 0u, 0u, 0u),
                gemm_pack_e4m3x4<false>(yv[12], yv[13], yv[14], yv[15], inv_sf, 0u, 0u, 0u, 0u),
            };
            st_global_128_ef(out_q + static_cast<int64_t>(row) * K_pad + b16 * 16, pk);
        }
        uint32_t s0 = blk_ok ? static_cast<uint32_t>(sf_b) : 0u;
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
        if (blk_ok && (b16 & 3) == 0) {
            int64_t tile_idx = static_cast<int64_t>(row_tile) * (K_pad >> 6) + (b16 >> 2);
            *reinterpret_cast<uint32_t*>(out_sf + (tile_idx * tile_rows + row_in_t) * 4) = s0 | (s1 << 8);
        }
    }
}

#define DEFINE_NORM_GEMM_Q(NAME, HAS_RES_C, MODE_C) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* w, \
    __nv_bfloat16* normed_bf16, __nv_bfloat16* sum_out, float* inv_rms_out, \
    uint8_t* out_q, uint8_t* out_sf, const float* sp, \
    int R, int K, int R_pad, int K_pad, int tile_rows, float eps, float w_offset \
) { \
    mt_rmsnorm_fwd_gemm_q_impl<HAS_RES_C, MODE_C>( \
        a, b, w, normed_bf16, sum_out, inv_rms_out, out_q, out_sf, sp, \
        R, K, R_pad, K_pad, tile_rows, eps, w_offset); \
}

DEFINE_NORM_GEMM_Q(mt_rmsnorm_fwd_q_nvfp4_d,     false, 0)
DEFINE_NORM_GEMM_Q(mt_res_rmsnorm_fwd_q_nvfp4_d, true,  0)
DEFINE_NORM_GEMM_Q(mt_rmsnorm_fwd_q_mxfp8_d,     false, 2)
DEFINE_NORM_GEMM_Q(mt_res_rmsnorm_fwd_q_mxfp8_d, true,  2)
