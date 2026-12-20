 // SM121A (Blackwell GB10) Online Adaptive 1.25-Pass NVFP4 Quantizer & Pass-2 Tile Selector.
 // Splits each 8-element group into Top-2 pairs (A_top2, SFA_top2, E_top2) and Bottom-2 complement
 // pairs (A_bot2, SFA_bot2) WITHOUT storing E_bot2 (computed in 3 SASS ops via SWAR complement).
 // Accumulates per-(m_tile, k_tile) residual energy and builds deterministic Top-p or unbiased
 // power-of-2 Russian-Roulette Pass-2 tile scales (100% CUDA-Graph safe, 0 spills).
#include "gemm/gemm_common.cuh"

 // Single-pass 256-bit LDG Row-wise BF16 -> Dual Top-2 / Bot-2 NVFP4 + Per-Tile Energy.
 // Grid: (cdiv(R_pad * (K_pad / 16), 256),), Block: (256,)
template <bool USE_SR>
__device__ __forceinline__ void mt_quant_nvfp4_adaptive_row_impl(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp4_top,
    uint8_t* __restrict__ out_sf_top,
    uint32_t* __restrict__ out_e_top,
    uint8_t* __restrict__ out_fp4_bot,
    uint8_t* __restrict__ out_sf_bot,
    float* __restrict__ tile_e_bot,
    float* __restrict__ tile_e_tot,
    const float* __restrict__ scale_pair,
    int R, int K, int R_pad, int K_pad, int tile_rows,
    uint32_t sr_seed, const int32_t* __restrict__ rng_state
) {
    int blks16_per_row = K_pad >> 4;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t total = static_cast<int64_t>(R_pad) * blks16_per_row;
    if (tid >= total) return;

    int row = static_cast<int>(tid / blks16_per_row);
    int b16 = static_cast<int>(tid - static_cast<int64_t>(row) * blks16_per_row);
    bool row_val = (row < R);
    const __nv_bfloat16* rptr = src + static_cast<int64_t>(row) * K;
    float inv_outer = scale_pair ? scale_pair[1] : 1.0f;
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;

    float f[16];
    gemm_load_16_bf16_pred(rptr, b16 * 16, K, row_val, f);

    float top[8], bot[8];
    float et0, eb0, et1, eb1;
    uint32_t nib0 = ptx_split_48_pairs_l2(&f[0], &top[0], &bot[0], et0, eb0);
    uint32_t nib1 = ptx_split_48_pairs_l2(&f[8], &top[4], &bot[4], et1, eb1);
    uint32_t e8 = nib0 | (nib1 << 4);

     // Block-32 amax across adjacent thread pair (b16 ^ 1) for both Top-2 and Bot-2
    float am_top = 0.0f, am_bot = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        am_top = fmaxf(am_top, fabsf(top[i]));
        am_bot = fmaxf(am_bot, fabsf(bot[i]));
    }
    am_top = pair_reduce_max(am_top);
    am_bot = pair_reduce_max(am_bot);

    float inv_sft, inv_sfb;
    uint8_t sf_t = USE_SR
        ? encode_ue4m3_ceil(am_top * inv_outer * (1.0f / 6.0f), inv_sft)
        : encode_ue4m3(am_top * inv_outer * (1.0f / 6.0f), inv_sft);
    uint8_t sf_b = USE_SR
        ? encode_ue4m3_ceil(am_bot * inv_outer * (1.0f / 6.0f), inv_sfb)
        : encode_ue4m3(am_bot * inv_outer * (1.0f / 6.0f), inv_sfb);
    float sc_t = inv_outer * inv_sft;
    float sc_b = inv_outer * inv_sfb;

    float qt[8], qb[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        qt[i] = top[i] * sc_t;
        qb[i] = bot[i] * sc_b;
    }
    if constexpr (USE_SR) {
        uint32_t w = step_t * 0x9e3779b9u;
        uint32_t r0 = ptx_hash_rng_u32(sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16));
        uint32_t r1 = ptx_hash_rng_u32(sr_seed ^ 0x5bf03635u, static_cast<uint32_t>(row), static_cast<uint32_t>(b16));
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            qt[i] = ptx_sr_e2m1_f32(qt[i], ptx_hash_rng_u32(r0, static_cast<uint32_t>(i), static_cast<uint32_t>(b16)) + w);
            qb[i] = ptx_sr_e2m1_f32(qb[i], ptx_hash_rng_u32(r1, static_cast<uint32_t>(i), static_cast<uint32_t>(b16)) + w);
        }
    }

    uint32_t pt = ptx_cvt_f32x8_to_e2m1x8(qt[0], qt[1], qt[2], qt[3], qt[4], qt[5], qt[6], qt[7]);
    uint32_t pb = ptx_cvt_f32x8_to_e2m1x8(qb[0], qb[1], qb[2], qb[3], qb[4], qb[5], qb[6], qb[7]);
    int64_t fp4_off = static_cast<int64_t>(row) * (K_pad >> 2) + b16 * 4;
    *reinterpret_cast<uint32_t*>(out_fp4_top + fp4_off) = pt;
    *reinterpret_cast<uint32_t*>(out_fp4_bot + fp4_off) = pb;

    int row_tile = row / tile_rows;
    int row_in_t = row - row_tile * tile_rows;
    int num_kt = K_pad >> 8;
    int k_tile = b16 >> 4;
    int64_t tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;

     // Pack 4 consecutive e8 bytes into one u32 for E_top2 (zero E_bot2 written!)
    uint32_t e1 = __shfl_xor_sync(0xffffffffu, e8, 1);
    uint32_t e01 = e8 | (e1 << 8);
    uint32_t e23 = __shfl_xor_sync(0xffffffffu, e01, 2);
    if ((b16 & 3) == 0) {
        int qtr_k = (b16 >> 2) & 3;
        out_e_top[(tile_idx * tile_rows + row_in_t) * 4 + qtr_k] = e01 | (e23 << 16);
    }

     // Pack 4 consecutive UE4M3 block-32 scales into one u32 for both SFA_top2 and SFA_bot2
    uint32_t st0 = static_cast<uint32_t>(sf_t);
    uint32_t st1 = __shfl_xor_sync(0xffffffffu, st0, 2);
    uint32_t st01 = st0 | (st1 << 8);
    uint32_t st23 = __shfl_xor_sync(0xffffffffu, st01, 4);

    uint32_t sb0 = static_cast<uint32_t>(sf_b);
    uint32_t sb1 = __shfl_xor_sync(0xffffffffu, sb0, 2);
    uint32_t sb01 = sb0 | (sb1 << 8);
    uint32_t sb23 = __shfl_xor_sync(0xffffffffu, sb01, 4);

    if ((b16 & 7) == 0) {
        int half_k = (b16 >> 3) & 1;
        int64_t sf_off = (tile_idx * tile_rows + row_in_t) * 8 + half_k * 4;
        *reinterpret_cast<uint32_t*>(out_sf_top + sf_off) = st01 | (st23 << 16);
        *reinterpret_cast<uint32_t*>(out_sf_bot + sf_off) = sb01 | (sb23 << 16);
    }

     // Sub-warp 16-lane reduction over one k_tile (16 threads = 256 logical K elems) -> 1 REDG per row/kt!
    float eb = eb0 + eb1;
    float et = (et0 + et1) + eb;
    #pragma unroll
    for (int off = 8; off >= 1; off >>= 1) {
        eb += __shfl_xor_sync(0xffffffffu, eb, off);
        et += __shfl_xor_sync(0xffffffffu, et, off);
    }
    if ((b16 & 15) == 0 && row_val) {
        red_global_add_f32(tile_e_bot + tile_idx, eb);
        red_global_add_f32(tile_e_tot + tile_idx, et);
    }
}

extern "C" __global__ void mt_quant_nvfp4_adaptive_row(
    const __nv_bfloat16* src,
    uint8_t* fp4_top, uint8_t* sf_top, uint32_t* e_top,
    uint8_t* fp4_bot, uint8_t* sf_bot,
    float* tile_e_bot, float* tile_e_tot,
    const float* sp,
    int R, int K, int R_pad, int K_pad, int tile_rows,
    uint32_t seed, int use_sr, const int32_t* rng_state
) {
    if (use_sr) {
        mt_quant_nvfp4_adaptive_row_impl<true>(
            src, fp4_top, sf_top, e_top, fp4_bot, sf_bot, tile_e_bot, tile_e_tot,
            sp, R, K, R_pad, K_pad, tile_rows, seed, rng_state
        );
    } else {
        mt_quant_nvfp4_adaptive_row_impl<false>(
            src, fp4_top, sf_top, e_top, fp4_bot, sf_bot, tile_e_bot, tile_e_tot,
            sp, R, K, R_pad, K_pad, tile_rows, seed, rng_state
        );
    }
}

 // Single-CTA Pass-2 Tile Scale Builder:
 //   is_rr == 0: Deterministic Top-`pass2_frac` highest residual-ratio tiles get 1.0f, others 0.0f.
 //   is_rr == 1: Unbiased importance-sampled power-of-2 Russian Roulette (scale in {0, 1, 2, 4, 8, 16}),
 //               with exact E[scale * A_bot2] == A_bot2!
 // Grid: (1,), Block: (256,)
extern "C" __global__ void mt_adaptive_build_pass2_scales(
    const float* __restrict__ tile_e_bot,
    const float* __restrict__ tile_e_tot,
    float* __restrict__ pass2_scale,
    int num_tiles,
    float pass2_frac,
    int is_rr,
    uint32_t rr_seed
) {
    int tid = threadIdx.x;
    if (num_tiles <= 0) return;

    if (pass2_frac <= 0.0f) {
        for (int i = tid; i < num_tiles; i += 256) pass2_scale[i] = 0.0f;
        return;
    }
    if (pass2_frac >= 0.9999f) {
        for (int i = tid; i < num_tiles; i += 256) pass2_scale[i] = 1.0f;
        return;
    }

    if (is_rr) {
         // Compute mean sqrt(e_bot) across all tiles
        float sum_nb = 0.0f;
        for (int i = tid; i < num_tiles; i += 256) {
            sum_nb += sqrtf(fmaxf(tile_e_bot[i], 0.0f)) + 1e-6f;
        }
        sum_nb = block_reduce_sum_256(sum_nb);
        __shared__ float s_mean_nb;
        if (tid == 0) s_mean_nb = sum_nb / static_cast<float>(num_tiles);
        __syncthreads();
        float inv_mean = 1.0f / fmaxf(s_mean_nb, 1e-8f);

        for (int i = tid; i < num_tiles; i += 256) {
            float nb = sqrtf(fmaxf(tile_e_bot[i], 0.0f)) + 1e-6f;
            float p_raw = pass2_frac * (nb * inv_mean);
             // Snap probability to exact power of 2 in {1/16, 1/8, 1/4, 1/2, 1.0} for exact VIADD.U8x4 shift
            float p_pow2 = 1.0f;
            float inv_p = 1.0f;
            if (p_raw < 0.09375f) {
                p_pow2 = 0.0625f;
                inv_p = 16.0f;
            }
            else if (p_raw < 0.1875f) {
                p_pow2 = 0.125f;
                inv_p = 8.0f;
            }
            else if (p_raw < 0.375f) {
                p_pow2 = 0.25f;
                inv_p = 4.0f;
            }
            else if (p_raw < 0.75f) {
                p_pow2 = 0.5f;
                inv_p = 2.0f;
            }
            uint32_t h = ptx_hash_rng_u32(rr_seed, static_cast<uint32_t>(i), 0x9e3779b9u);
            float u = static_cast<float>(h & 0x00ffffffu) * (1.0f / 16777216.0f);
            pass2_scale[i] = (u < p_pow2) ? inv_p : 0.0f;
        }
        return;
    }

     // Deterministic Top-K via 256-bin histogram over ratio r in [0, 1] (zero sort, exact quantile!)
    __shared__ uint32_t s_hist[256];
    __shared__ int s_thr_bin;
    __shared__ int s_rem_tie;
    s_hist[tid] = 0u;
    __syncthreads();

    for (int i = tid; i < num_tiles; i += 256) {
        float eb = fmaxf(tile_e_bot[i], 0.0f);
        float et = fmaxf(tile_e_tot[i], 1e-12f);
        float r = fminf(1.0f, eb / et);
        int bin = min(255, max(0, static_cast<int>(r * 255.0f)));
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    if (tid == 0) {
        int target_k = max(1, static_cast<int>(pass2_frac * static_cast<float>(num_tiles) + 0.5f));
        int acc = 0;
        int tb = 0;
        for (int b = 255; b >= 0; --b) {
            int next_acc = acc + static_cast<int>(s_hist[b]);
            if (next_acc >= target_k) {
                tb = b;
                s_rem_tie = target_k - acc;
                break;
            }
            acc = next_acc;
        }
        s_thr_bin = tb;
    }
    __syncthreads();

    int thr_bin = s_thr_bin;
    for (int i = tid; i < num_tiles; i += 256) {
        float eb = fmaxf(tile_e_bot[i], 0.0f);
        float et = fmaxf(tile_e_tot[i], 1e-12f);
        float r = fminf(1.0f, eb / et);
        int bin = min(255, max(0, static_cast<int>(r * 255.0f)));
        if (bin > thr_bin) {
            pass2_scale[i] = 1.0f;
        } else if (bin == thr_bin) {
            int slot = atomicSub(&s_rem_tie, 1);
            pass2_scale[i] = (slot > 0) ? 1.0f : 0.0f;
        } else {
            pass2_scale[i] = 0.0f;
        }
    }
}
