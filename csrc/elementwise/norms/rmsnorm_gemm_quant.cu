// SM121A (Blackwell GB10) Compiler-Fused RMSNorm / Residual+RMSNorm -> Direct GEMM Operand Quantizer.
// Features:
//   1. Multi-CTA parallel 32-row amax estimator (`ptx_amax_grid_finalize`) emitting scaled + unscaled pairs.
//   2. Row-only fused norm+quant (when BF16 normed is still required or bwd doesn't consume normed).
//   3. Dual Row (fwd GEMM A, Ruiz-scaled) + Col (bwd dW GEMM B, unscaled) fused norm+quant with ZERO BF16 normed write:
//      - Path 1 (1-pass 128-row L2-resident slab, 35.3 KB static SMEM -> 2 CTAs/SM for ANY D, when cdiv(M,128) >= 48)
//      - Path 2 (2-stage PDL full-SM 2D grid, 0-SMEM rstd + 35.3 KB 2-CTA/SM dual2d, when cdiv(M,128) < 48)
// Strict 0B register spills.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_barrier.cuh"
#include "elementwise/norms/norms_common.cuh"
#include "gemm/gemm_common.cuh"
#include "gemm/quant_dual_helpers.cuh"

// 1. 0.008ms Multi-CTA Parallel Strided 32-Row Amax Estimator (+ optional Ruiz inv_d / x_cmax EMA & unscaled pair).
// Grid: (min(32, rows),), Block: (256,)  -- 0 SMEM (full 128 KB L1), 1 row/CTA!
extern "C" __global__ void mt_fast_amax_rmsnorm_fwd(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ out_pair,
    float* __restrict__ out_pair_unscaled,
    int64_t rows, int D, float eps, float w_offset,
    const float* __restrict__ inv_d,
    float* __restrict__ x_cmax
) {
    int tid = threadIdx.x;
    int bid = static_cast<int>(blockIdx.x);
    int gdim = static_cast<int>(gridDim.x);
    int n_blk = D >> 4;
    float inv_D = 1.0f / static_cast<float>(D);
    int n_samp = (rows < 32) ? static_cast<int>(rows) : 32;
    int64_t step = (rows + n_samp - 1) / max(1, n_samp);
    float mx_sc = 0.0f;
    float mx_un = 0.0f;

    for (int s = bid; s < n_samp; s += gdim) {
        int64_t r = static_cast<int64_t>(s) * step;
        if (r >= rows) break;
        const __nv_bfloat16* ar = a + r * D;
        const __nv_bfloat16* br = (b != nullptr) ? (b + r * D) : nullptr;
        float sq = 0.0f;
        for (int blk = tid; blk < n_blk; blk += 256) {
            float hv[16];
            ptx_load_bf16x16(ar + blk * 16, hv);
            if (br != nullptr) {
                float bv[16];
                ptx_load_bf16x16(br + blk * 16, bv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) hv[i] += bv[i];
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) sq = __fmaf_rn(hv[i], hv[i], sq);
        }
        sq = block_reduce_sum_1bar(sq);
        float rstd = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
        for (int blk = tid; blk < n_blk; blk += 256) {
            float hv[16], wv[16];
            ptx_load_bf16x16(ar + blk * 16, hv);
            if (br != nullptr) {
                float bv[16];
                ptx_load_bf16x16(br + blk * 16, bv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) hv[i] += bv[i];
            }
            ptx_unpack_bf16x16(ld_global_256_nc_safe(w + blk * 16), wv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int col = blk * 16 + i;
                float ay = fabsf(hv[i] * rstd * (wv[i] + w_offset));
                if (x_cmax != nullptr && s == 0) {
                    float prev = x_cmax[col];
                    x_cmax[col] = (prev > 0.0f) ? __fmaf_rn(0.9f, prev, 0.1f * ay) : ay;
                }
                mx_un = fmaxf(mx_un, ay);
                float sc = (inv_d != nullptr) ? inv_d[col] : 1.0f;
                mx_sc = fmaxf(mx_sc, ay * sc);
            }
        }
        if (s + gdim < n_samp) __syncthreads();
    }

    float safety_div = ((rows > 32) ? 1.5f : 1.05f) / 384.0f;
    if (inv_d == nullptr) {
        ptx_amax_grid_finalize(mx_un, out_pair, safety_div, out_pair_unscaled);
    } else {
        if (out_pair != nullptr) ptx_amax_grid_finalize(mx_sc, out_pair, safety_div);
        if (out_pair_unscaled != nullptr) {
            __syncthreads();
            ptx_amax_grid_finalize(mx_un, out_pair_unscaled, safety_div);
        }
    }
}

// 2. Single-Pass Register-Cached (D <= 4096) + L2-Streaming (D > 4096) RMSNorm / Res+RMSNorm
//    -> Optional BF16 + GEMM-Tiled NVFP4 / MXFP8 (Row-only). Grid: (rows_pad,), Block: (256,), D % 16 == 0.
template <int MODE>
__device__ __forceinline__ void rmsnorm_emit_row_q_blk16(
    const float (&yv)[16],
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    float inv_outer,
    int row, int K_pad, int tile_rows, int row_tile, int row_in_t,
    int b16, bool blk_ok
) {
    if constexpr (MODE == 0 || MODE == 5) {
        uint32_t p0, p1;
        uint8_t sf_b;
        if constexpr (MODE == 5) {
            ptx_quant_16_e2m1_ue8m0<false>(yv, 0u, 0u, 0u, p0, p1, sf_b);
        } else {
            ptx_quant_16_e2m1_dense<false>(yv, inv_outer, 0u, 0u, 0u, p0, p1, sf_b);
        }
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
    float eps, float w_offset,
    const float* __restrict__ inv_d
) {
    int row = static_cast<int>(blockIdx.x);
    if (row >= R_pad) return;
    int tid = threadIdx.x;
    int n_blk = K >> 4;
    int k_blks_pad = K_pad >> 4;
    bool row_val = (row < R);
    int row_tile = row / tile_rows;
    int row_in_t = row - row_tile * tile_rows;
    float inv_outer = scale_pair ? scale_pair[1] : 1.0f;

    if (k_blks_pad <= 256) {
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
                if constexpr (MODE == 0) {
                    if (inv_d != nullptr) rmsnorm_apply_inv_d_16(yv, inv_d + tid * 16);
                }
            }
        }
        bool blk_ok = (tid < k_blks_pad);
        rmsnorm_emit_row_q_blk16<MODE>(
            yv, out_q, out_sf, inv_outer, row, K_pad, tile_rows, row_tile, row_in_t,
            blk_ok ? tid : 0, blk_ok
        );
        return;
    }

    // General wide-D path (D > 4096): L2-hot 2-pass streaming with warp-convergent block-16 quant.
    int64_t roff = static_cast<int64_t>(row) * K;
    float rstd = 0.0f;
    if (row_val) {
        float sq = 0.0f;
        for (int blk = tid; blk < n_blk; blk += 256) {
            float hv[16];
            ptx_unpack_bf16x16(ld_global_256_el(a + roff + blk * 16), hv);
            if constexpr (HAS_RES) {
                float bv[16];
                ptx_unpack_bf16x16(ld_global_256_el(b + roff + blk * 16), bv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) hv[i] += bv[i];
                if (sum_out != nullptr) {
                    u32x8 sp;
                    sp.x0 = f32x2_to_bf16x2(hv[0],  hv[1]);
                    sp.x1 = f32x2_to_bf16x2(hv[2],  hv[3]);
                    sp.x2 = f32x2_to_bf16x2(hv[4],  hv[5]);
                    sp.x3 = f32x2_to_bf16x2(hv[6],  hv[7]);
                    sp.x4 = f32x2_to_bf16x2(hv[8],  hv[9]);
                    sp.x5 = f32x2_to_bf16x2(hv[10], hv[11]);
                    sp.x6 = f32x2_to_bf16x2(hv[12], hv[13]);
                    sp.x7 = f32x2_to_bf16x2(hv[14], hv[15]);
                    st_global_256_el(sum_out + roff + blk * 16, sp);
                }
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) sq = __fmaf_rn(hv[i], hv[i], sq);
        }
        sq = block_reduce_sum_1bar(sq);
        rstd = fast_rsqrt_f32(__fmaf_rn(sq, 1.0f / static_cast<float>(K), eps));
        if (tid == 0 && inv_rms_out != nullptr) inv_rms_out[row] = rstd;
    }

    for (int base = 0; base < k_blks_pad; base += 256) {
        int b16 = base + tid;
        bool blk_ok = (b16 < k_blks_pad);
        float yv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) yv[i] = 0.0f;
        if (row_val && b16 < n_blk) {
            float hv[16], wv[16];
            if constexpr (HAS_RES) {
                if (sum_out != nullptr) {
                    ptx_load_bf16x16(sum_out + roff + b16 * 16, hv);
                } else {
                    float bv[16];
                    ptx_load_bf16x16(a + roff + b16 * 16, hv);
                    ptx_load_bf16x16(b + roff + b16 * 16, bv);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) hv[i] += bv[i];
                }
            } else {
                ptx_load_bf16x16(a + roff + b16 * 16, hv);
            }
            ptx_unpack_bf16x16(ld_global_256_nc_safe(w + b16 * 16), wv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) yv[i] = hv[i] * rstd * (wv[i] + w_offset);
            if (normed_bf16 != nullptr) ptx_store_bf16x16(normed_bf16 + roff + b16 * 16, yv);
            if constexpr (MODE == 0) {
                if (inv_d != nullptr) rmsnorm_apply_inv_d_16(yv, inv_d + b16 * 16);
            }
        }
        rmsnorm_emit_row_q_blk16<MODE>(
            yv, out_q, out_sf, inv_outer, row, K_pad, tile_rows, row_tile, row_in_t,
            blk_ok ? b16 : 0, blk_ok
        );
    }
}

__device__ __forceinline__ void rmsnorm_fwd_tile_step16(
    const __nv_bfloat16* __restrict__ src_h_p,
    uint16_t* __restrict__ sTile_p,
    const u32x8& w_pk,
    float rstd, float w_off, bool valid
) {
    u32x8 out_v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (valid) {
        u32x8 hp = ld_global_256_ef(src_h_p);
        out_v = mt_norm_packed(hp, w_pk, rstd, w_off);
    }
    *reinterpret_cast<uint4*>(sTile_p)     = make_uint4(out_v.x0, out_v.x1, out_v.x2, out_v.x3);
    *reinterpret_cast<uint4*>(sTile_p + 8) = make_uint4(out_v.x4, out_v.x5, out_v.x6, out_v.x7);
}

// 3. Path 1: 1-Pass 128-Row L2-Resident Slab -> Dual Row (fwd A) + Col (bwd dW B) Quantizer, ZERO BF16 normed!
//    Static SMEM = 35,328 B (34.5 KB <= 50 KB -> 2 CTAs/SM for ANY D!).
template <bool HAS_RES, int MODE>
__device__ __forceinline__ void mt_rmsnorm_fwd_dual_impl(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ sum_out,
    float* __restrict__ inv_rms_out,
    uint8_t* __restrict__ fwd_q, uint8_t* __restrict__ fwd_sf, const float* __restrict__ fwd_sp,
    uint8_t* __restrict__ bwd_q, uint8_t* __restrict__ bwd_sf, const float* __restrict__ bwd_sp,
    const float* __restrict__ inv_d,
    int M, int K,
    int M_pad_fwd, int K_pad_fwd, int tm_fwd,
    int K_pad_bwd, int M_pad_bwd,
    float eps, float w_offset
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136]; // 34,816 B
    __shared__ float s_ir[128];                          //    512 B -> 35,328 B (2 CTAs/SM!)

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_blk = static_cast<int>(blockIdx.x);
    int r0 = r_blk * 128;

    // Phase 1: 8 warps compute sum_out (if HAS_RES, L2::evict_last) & rstd for 128 rows
    for (int it = 0; it < 16; ++it) {
        int rl = wid + it * 8;
        int r = r0 + rl;
        if (r >= M) {
            if (lane == 0) s_ir[rl] = 0.0f;
            continue;
        }
        int64_t roff = static_cast<int64_t>(r) * K;
        float rstd = rmsnorm_fwd_warp_rstd<HAS_RES>(
            a + roff, HAS_RES ? (b + roff) : nullptr, HAS_RES ? (sum_out + roff) : nullptr, K, eps, lane
        );
        if (lane == 0) {
            s_ir[rl] = rstd;
            if (inv_rms_out != nullptr) inv_rms_out[r] = rstd;
        }
    }
    __syncthreads();

    // Phase 2: Stream 128-col tiles from L2-hot src_h (sum_out if HAS_RES else a) -> sTile -> dual row + col!
    const __nv_bfloat16* src_h = HAS_RES ? sum_out : a;
    int max_cols_pad = (K_pad_fwd > K_pad_bwd) ? K_pad_fwd : K_pad_bwd;
    int n_cblk = (max_cols_pad + 127) >> 7;
    int col_grp = tid & 7;
    int row_sub = tid >> 3;

    for (int c_blk = 0; c_blk < n_cblk; ++c_blk) {
        int c_off = c_blk * 128 + col_grp * 16;
        bool col_in = (c_off < K);
        u32x8 w_pk = col_in ? ld_global_256_nc(w + c_off) : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            int rl = row_sub + it * 32;
            int r = r0 + rl;
            rmsnorm_fwd_tile_step16(
                src_h + static_cast<int64_t>(r) * K + c_off,
                sTile + rl * 136 + col_grp * 16,
                w_pk, s_ir[rl], w_offset, (r < M && col_in)
            );
        }
        __syncthreads();

        dual_emit_dx_row<MODE, false>(
            sTile, fwd_q, fwd_sf, nullptr, fwd_sp,
            M_pad_fwd, K_pad_fwd, tm_fwd, r_blk, c_blk, 0u, 0u, (MODE == 0) ? inv_d : nullptr
        );
        __syncthreads();
        dual_emit_dw_col<MODE, false>(
            sTile, bwd_q, bwd_sf, nullptr, bwd_sp,
            K_pad_bwd, M_pad_bwd, 128, r_blk, c_blk, 0u, 0u
        );
        __syncthreads();
    }
}

// 4. Path 2A: 0-SMEM Full-SM Row-Rstd (+ optional sum_out) Kernel with PDL PREEXIT (1 warp/row, 128 KB L1!).
template <bool HAS_RES>
__device__ __forceinline__ void mt_rmsnorm_fwd_rstd_impl(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ sum_out,
    float* __restrict__ inv_rms_out,
    int M, int K, float eps
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = static_cast<int>(blockIdx.x) * 8 + wid;
    ptx_pdl_wait();
    if (r < M) {
        int64_t roff = static_cast<int64_t>(r) * K;
        float rstd = rmsnorm_fwd_warp_rstd<HAS_RES>(
            a + roff, HAS_RES ? (b + roff) : nullptr, HAS_RES ? (sum_out + roff) : nullptr, K, eps, lane
        );
        if (lane == 0) inv_rms_out[r] = rstd;
    }
    ptx_pdl_launch_dependents();
}

// 5. Path 2B: Full-SM 2D-Tiled Dual Row+Col Kernel (Grid: (n_cblk, n_rblk), 35.3 KB static SMEM -> 2 CTAs/SM!).
template <int MODE>
__device__ __forceinline__ void mt_rmsnorm_fwd_dual2d_impl(
    const __nv_bfloat16* __restrict__ src_h,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms_in,
    uint8_t* __restrict__ fwd_q, uint8_t* __restrict__ fwd_sf, const float* __restrict__ fwd_sp,
    uint8_t* __restrict__ bwd_q, uint8_t* __restrict__ bwd_sf, const float* __restrict__ bwd_sp,
    const float* __restrict__ inv_d,
    int M, int K,
    int M_pad_fwd, int K_pad_fwd, int tm_fwd,
    int K_pad_bwd, int M_pad_bwd,
    float w_offset
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136]; // 34,816 B
    __shared__ float s_ir[128];                          //    512 B -> 35,328 B (2 CTAs/SM!)

    int tid = threadIdx.x;
    int c_blk = static_cast<int>(blockIdx.x);
    int r_blk = static_cast<int>(blockIdx.y);
    int r0 = r_blk * 128;
    int col_grp = tid & 7;
    int row_sub = tid >> 3;
    int c_off = c_blk * 128 + col_grp * 16;
    bool col_in = (c_off < K);

    u32x8 w_pk = col_in ? ld_global_256_nc(w + c_off) : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};

    ptx_pdl_wait();
    if (tid < 128) {
        int r = r0 + tid;
        s_ir[tid] = (r < M) ? inv_rms_in[r] : 0.0f;
    }
    __syncthreads();

    #pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        int rl = row_sub + it * 32;
        int r = r0 + rl;
        rmsnorm_fwd_tile_step16(
            src_h + static_cast<int64_t>(r) * K + c_off,
            sTile + rl * 136 + col_grp * 16,
            w_pk, s_ir[rl], w_offset, (r < M && col_in)
        );
    }
    __syncthreads();

    dual_emit_dx_row<MODE, false>(
        sTile, fwd_q, fwd_sf, nullptr, fwd_sp,
        M_pad_fwd, K_pad_fwd, tm_fwd, r_blk, c_blk, 0u, 0u, (MODE == 0) ? inv_d : nullptr
    );
    __syncthreads();
    dual_emit_dw_col<MODE, false>(
        sTile, bwd_q, bwd_sf, nullptr, bwd_sp,
        K_pad_bwd, M_pad_bwd, 128, r_blk, c_blk, 0u, 0u
    );
}

#define DEFINE_NORM_GEMM_Q(NAME, HAS_RES_C, MODE_C) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* w, \
    __nv_bfloat16* normed_bf16, __nv_bfloat16* sum_out, float* inv_rms_out, \
    uint8_t* out_q, uint8_t* out_sf, const float* sp, \
    int R, int K, int R_pad, int K_pad, int tile_rows, float eps, float w_offset, \
    const float* inv_d \
) { \
    mt_rmsnorm_fwd_gemm_q_impl<HAS_RES_C, MODE_C>( \
        a, b, w, normed_bf16, sum_out, inv_rms_out, out_q, out_sf, sp, \
        R, K, R_pad, K_pad, tile_rows, eps, w_offset, inv_d); \
}

DEFINE_NORM_GEMM_Q(mt_rmsnorm_fwd_q_nvfp4_d,     false, 0)
DEFINE_NORM_GEMM_Q(mt_res_rmsnorm_fwd_q_nvfp4_d, true,  0)
DEFINE_NORM_GEMM_Q(mt_rmsnorm_fwd_q_mxfp8_d,     false, 2)
DEFINE_NORM_GEMM_Q(mt_res_rmsnorm_fwd_q_mxfp8_d, true,  2)
DEFINE_NORM_GEMM_Q(mt_rmsnorm_fwd_q_nvfp4_e8,     false, 5)
DEFINE_NORM_GEMM_Q(mt_res_rmsnorm_fwd_q_nvfp4_e8, true,  5)

#define DEFINE_NORM_DUAL_Q(NAME, HAS_RES_C, MODE_C) \
extern "C" __global__ __launch_bounds__(256, 2) void NAME( \
    const __nv_bfloat16* a, const __nv_bfloat16* b, const __nv_bfloat16* w, \
    __nv_bfloat16* sum_out, float* inv_rms_out, \
    uint8_t* fwd_q, uint8_t* fwd_sf, const float* fwd_sp, \
    uint8_t* bwd_q, uint8_t* bwd_sf, const float* bwd_sp, const float* inv_d, \
    int M, int K, int M_pad_fwd, int K_pad_fwd, int tm_fwd, int K_pad_bwd, int M_pad_bwd, \
    float eps, float w_offset \
) { \
    mt_rmsnorm_fwd_dual_impl<HAS_RES_C, MODE_C>( \
        a, b, w, sum_out, inv_rms_out, fwd_q, fwd_sf, fwd_sp, bwd_q, bwd_sf, bwd_sp, inv_d, \
        M, K, M_pad_fwd, K_pad_fwd, tm_fwd, K_pad_bwd, M_pad_bwd, eps, w_offset); \
}

DEFINE_NORM_DUAL_Q(mt_rmsnorm_fwd_dual_nvfp4_d,     false, 0)
DEFINE_NORM_DUAL_Q(mt_res_rmsnorm_fwd_dual_nvfp4_d, true,  0)
DEFINE_NORM_DUAL_Q(mt_rmsnorm_fwd_dual_mxfp8_d,     false, 2)
DEFINE_NORM_DUAL_Q(mt_res_rmsnorm_fwd_dual_mxfp8_d, true,  2)
DEFINE_NORM_DUAL_Q(mt_rmsnorm_fwd_dual_nvfp4_e8,     false, 5)
DEFINE_NORM_DUAL_Q(mt_res_rmsnorm_fwd_dual_nvfp4_e8, true,  5)

extern "C" __global__ void mt_rmsnorm_fwd_rstd(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* sum_out, float* inv_rms_out,
    int M, int K, float eps
) {
    mt_rmsnorm_fwd_rstd_impl<false>(a, b, sum_out, inv_rms_out, M, K, eps);
}

extern "C" __global__ void mt_res_rmsnorm_fwd_rstd(
    const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* sum_out, float* inv_rms_out,
    int M, int K, float eps
) {
    mt_rmsnorm_fwd_rstd_impl<true>(a, b, sum_out, inv_rms_out, M, K, eps);
}

#define DEFINE_NORM_DUAL2D_Q(NAME, MODE_C) \
extern "C" __global__ __launch_bounds__(256, 2) void NAME( \
    const __nv_bfloat16* src_h, const __nv_bfloat16* w, const float* inv_rms_in, \
    uint8_t* fwd_q, uint8_t* fwd_sf, const float* fwd_sp, \
    uint8_t* bwd_q, uint8_t* bwd_sf, const float* bwd_sp, const float* inv_d, \
    int M, int K, int M_pad_fwd, int K_pad_fwd, int tm_fwd, int K_pad_bwd, int M_pad_bwd, \
    float w_offset \
) { \
    mt_rmsnorm_fwd_dual2d_impl<MODE_C>( \
        src_h, w, inv_rms_in, fwd_q, fwd_sf, fwd_sp, bwd_q, bwd_sf, bwd_sp, inv_d, \
        M, K, M_pad_fwd, K_pad_fwd, tm_fwd, K_pad_bwd, M_pad_bwd, w_offset); \
}

DEFINE_NORM_DUAL2D_Q(mt_rmsnorm_fwd_dual2d_nvfp4_d, 0)
DEFINE_NORM_DUAL2D_Q(mt_rmsnorm_fwd_dual2d_mxfp8_d, 2)
DEFINE_NORM_DUAL2D_Q(mt_rmsnorm_fwd_dual2d_nvfp4_e8, 5)
