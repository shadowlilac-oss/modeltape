#pragma once
// SM121A (Blackwell GB10) Narrow NVFP4 Attention Vectorized 256-Bit Epilogue,
// L2-Budgeted Causal-LPT Tile Decode, and Softmax Fast-Path Helpers.
// - Zero-SMEM 4x4 quad-transpose + PTX 8.8 STG.E.NA.EFL2.256 BF16 row stores
// - Warp-convergent shuffles with uniform aligned-16 fast path & odd-D fallback
// - Physics-driven 16 MB L2-budgeted causal LPT tile scheduler (zero tail stragglers)

#include "attention/nvfp4/nvfp4_common.cuh"

// 4x4 quad transpose across 4 lanes (lt = lane & 3) using 3 immediate SHFL.BFLY + 2-stage SELP.
// Input:  lane lt holds (v0, v1, v2, v3) where v_k is destined for lane k.
// Output: lane lt holds (x0, x1, x2, x3) where x_j is v_{lt} from lane j (j = 0..3).
__device__ __forceinline__ void nvfp4_quad_transpose_4x4_u32(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, int lt,
    uint32_t& x0, uint32_t& x1, uint32_t& x2, uint32_t& x3
) {
    int b0 = lt & 1;
    int b1 = (lt >> 1) & 1;
    uint32_t p0 = b0 ? v1 : v0;
    uint32_t p1 = b0 ? v0 : v1;
    uint32_t p2 = b0 ? v3 : v2;
    uint32_t p3 = b0 ? v2 : v3;
    uint32_t s0 = b1 ? p2 : p0;
    uint32_t s1 = b1 ? p3 : p1;
    uint32_t s2 = b1 ? p0 : p2;
    uint32_t s3 = b1 ? p1 : p3;
    uint32_t r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
    uint32_t r2 = __shfl_xor_sync(0xffffffffu, s2, 2);
    uint32_t r3 = __shfl_xor_sync(0xffffffffu, s3, 3);
    uint32_t q0 = b0 ? r1 : s0;
    uint32_t q1 = b0 ? s0 : r1;
    uint32_t q2 = b0 ? r3 : r2;
    uint32_t q3 = b0 ? r2 : r3;
    x0 = b1 ? q2 : q0;
    x1 = b1 ? q3 : q1;
    x2 = b1 ? q0 : q2;
    x3 = b1 ? q1 : q3;
}

// Warp-convergent zero-SMEM 256-bit STG.E.NA.EFL2.256 (or 128-bit REDG.BF16x8) BF16 row store for MMA D-fragments.
// `use_vec` MUST be warp-uniform:
//   - store mode: ((D_lim & 15) == 0) && ((d_off & 15) == 0) && ((ptr & 31) == 0)
//   - red   mode: ((D_lim & 7) == 0)  && ((d_off & 7) == 0)  && ((ptr & 15) == 0)
template <int N_DN, bool APPLY_SCALE, bool ALLOW_RED = false>
__device__ __forceinline__ void nvfp4_store_bf16_row_256(
    __nv_bfloat16* __restrict__ dst,
    const float (&r0)[N_DN],
    const float (&r1)[N_DN],
    float sc, int d_off, int D_lim, int lt, bool row_valid, bool use_vec, bool use_red = false
) {
    if (use_vec) {
        uint64_t pol_el = ALLOW_RED ? ptx_createpolicy_l2_evict_last() : 0ull;
        constexpr int N_GRP = N_DN / 8;
        #pragma unroll
        for (int grp = 0; grp < N_GRP; ++grp) {
            uint32_t a0, a1, a2, a3;
            uint32_t c0, c1, c2, c3;
            int base = grp * 8;
            if constexpr (APPLY_SCALE) {
                a0 = f32x2_to_bf16x2(r0[base + 0] * sc, r1[base + 0] * sc);
                c0 = f32x2_to_bf16x2(r0[base + 1] * sc, r1[base + 1] * sc);
                a1 = f32x2_to_bf16x2(r0[base + 2] * sc, r1[base + 2] * sc);
                c1 = f32x2_to_bf16x2(r0[base + 3] * sc, r1[base + 3] * sc);
                a2 = f32x2_to_bf16x2(r0[base + 4] * sc, r1[base + 4] * sc);
                c2 = f32x2_to_bf16x2(r0[base + 5] * sc, r1[base + 5] * sc);
                a3 = f32x2_to_bf16x2(r0[base + 6] * sc, r1[base + 6] * sc);
                c3 = f32x2_to_bf16x2(r0[base + 7] * sc, r1[base + 7] * sc);
            } else {
                a0 = f32x2_to_bf16x2(r0[base + 0], r1[base + 0]);
                c0 = f32x2_to_bf16x2(r0[base + 1], r1[base + 1]);
                a1 = f32x2_to_bf16x2(r0[base + 2], r1[base + 2]);
                c1 = f32x2_to_bf16x2(r0[base + 3], r1[base + 3]);
                a2 = f32x2_to_bf16x2(r0[base + 4], r1[base + 4]);
                c2 = f32x2_to_bf16x2(r0[base + 5], r1[base + 5]);
                a3 = f32x2_to_bf16x2(r0[base + 6], r1[base + 6]);
                c3 = f32x2_to_bf16x2(r0[base + 7], r1[base + 7]);
            }
            u32x8 qv;
            nvfp4_quad_transpose_4x4_u32(a0, a1, a2, a3, lt, qv.x0, qv.x1, qv.x2, qv.x3);
            nvfp4_quad_transpose_4x4_u32(c0, c1, c2, c3, lt, qv.x4, qv.x5, qv.x6, qv.x7);
            int col = d_off + (grp * 4 + lt) * 16;
            if constexpr (ALLOW_RED) {
                if (use_red) {
                    if (row_valid && col + 8 <= D_lim) {
                        red_global_add_bf16x8_hint(dst + col, qv.x0, qv.x1, qv.x2, qv.x3, pol_el);
                    }
                    if (row_valid && col + 16 <= D_lim) {
                        red_global_add_bf16x8_hint(dst + col + 8, qv.x4, qv.x5, qv.x6, qv.x7, pol_el);
                    }
                } else if (row_valid && col + 16 <= D_lim) {
                    st_global_256_na_efl2(dst + col, qv);
                }
            } else {
                if (row_valid && col + 16 <= D_lim) {
                    st_global_256_na_efl2(dst + col, qv);
                }
            }
        }
        if constexpr ((N_DN % 8) == 4) {
            constexpr int base = N_GRP * 8;
            uint32_t a0, c0, a1, c1;
            if constexpr (APPLY_SCALE) {
                a0 = f32x2_to_bf16x2(r0[base + 0] * sc, r1[base + 0] * sc);
                c0 = f32x2_to_bf16x2(r0[base + 1] * sc, r1[base + 1] * sc);
                a1 = f32x2_to_bf16x2(r0[base + 2] * sc, r1[base + 2] * sc);
                c1 = f32x2_to_bf16x2(r0[base + 3] * sc, r1[base + 3] * sc);
            } else {
                a0 = f32x2_to_bf16x2(r0[base + 0], r1[base + 0]);
                c0 = f32x2_to_bf16x2(r0[base + 1], r1[base + 1]);
                a1 = f32x2_to_bf16x2(r0[base + 2], r1[base + 2]);
                c1 = f32x2_to_bf16x2(r0[base + 3], r1[base + 3]);
            }
            u32x8 qv;
            nvfp4_quad_transpose_4x4_u32(a0, a1, 0u, 0u, lt, qv.x0, qv.x1, qv.x2, qv.x3);
            nvfp4_quad_transpose_4x4_u32(c0, c1, 0u, 0u, lt, qv.x4, qv.x5, qv.x6, qv.x7);
            int col = d_off + (N_GRP * 4 + lt) * 16;
            if constexpr (ALLOW_RED) {
                if (use_red) {
                    if (row_valid && lt < 2 && col + 8 <= D_lim) {
                        red_global_add_bf16x8_hint(dst + col, qv.x0, qv.x1, qv.x2, qv.x3, pol_el);
                    }
                    if (row_valid && lt < 2 && col + 16 <= D_lim) {
                        red_global_add_bf16x8_hint(dst + col + 8, qv.x4, qv.x5, qv.x6, qv.x7, pol_el);
                    }
                } else if (row_valid && lt < 2 && col + 16 <= D_lim) {
                    st_global_256_na_efl2(dst + col, qv);
                }
            } else {
                if (row_valid && lt < 2 && col + 16 <= D_lim) {
                    st_global_256_na_efl2(dst + col, qv);
                }
            }
        }
    } else if (row_valid) {
        attn_store_bf16_row<N_DN, true, APPLY_SCALE>(dst, r0, r1, sc, d_off, D_lim, lt);
    }
}

template <int N_DN, bool USE_QAT_RES>
__device__ __forceinline__ void nvfp4_fwd_store_epilogue_256(
    const float (&o_acc)[4][N_DN],
    float m_hi, float m_lo, float l_hi, float l_lo, float lp4_hi, float lp4_lo,
    __nv_bfloat16* __restrict__ O_out, float* __restrict__ LSE_log2,
    int r_hi, int r_lo, int T, int hq, int H_q, int dv_off, int D_v, int wd, int lt
) {
    l_hi = attn_quad_sum_f32(l_hi);
    l_lo = attn_quad_sum_f32(l_lo);
    float denom_hi = USE_QAT_RES ? attn_quad_sum_f32(lp4_hi) : l_hi;
    float denom_lo = USE_QAT_RES ? attn_quad_sum_f32(lp4_lo) : l_lo;
    float inv_hi = (denom_hi > 1e-20f) ? (ATTN_PRESCALE_INV * attn_rcp_f32(denom_hi)) : 0.0f;
    float inv_lo = (denom_lo > 1e-20f) ? (ATTN_PRESCALE_INV * attn_rcp_f32(denom_lo)) : 0.0f;
    if (LSE_log2 != nullptr && wd == 0 && lt == 0) {
        if (r_hi < T) {
            float v_hi = (l_hi > 1e-20f) ? (m_hi + attn_lg2_f32(l_hi)) : 1e30f;
            st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(r_hi) * H_q + hq, v_hi);
        }
        if (r_lo < T) {
            float v_lo = (l_lo > 1e-20f) ? (m_lo + attn_lg2_f32(l_lo)) : 1e30f;
            st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(r_lo) * H_q + hq, v_lo);
        }
    }
    bool use_256 = ((D_v & 15) == 0) && ((dv_off & 15) == 0)
                && ((reinterpret_cast<uintptr_t>(O_out) & 31u) == 0u);
    bool v_hi = (r_hi < T);
    bool v_lo = (r_lo < T);
    __nv_bfloat16* dst_hi = v_hi ? (O_out + (static_cast<int64_t>(r_hi) * H_q + hq) * D_v) : O_out;
    __nv_bfloat16* dst_lo = v_lo ? (O_out + (static_cast<int64_t>(r_lo) * H_q + hq) * D_v) : O_out;
    nvfp4_store_bf16_row_256<N_DN, true>(dst_hi, o_acc[0], o_acc[1], inv_hi, dv_off, D_v, lt, v_hi, use_256);
    nvfp4_store_bf16_row_256<N_DN, true>(dst_lo, o_acc[2], o_acc[3], inv_lo, dv_off, D_v, lt, v_lo, use_256);
}

template <int N_DN>
__device__ __forceinline__ void nvfp4_bwd_store_bf16_pair_256(
    __nv_bfloat16* __restrict__ out, const float (&acc)[4][N_DN], float out_sc,
    int r_hi, int r_lo, int T, int H, int h, int d_off, int D_lim, int lt
) {
    bool use_256 = ((D_lim & 15) == 0) && ((d_off & 15) == 0)
                && ((reinterpret_cast<uintptr_t>(out) & 31u) == 0u);
    bool v_hi = (r_hi < T);
    bool v_lo = (r_lo < T);
    __nv_bfloat16* dst_hi = v_hi ? (out + (static_cast<int64_t>(r_hi) * H + h) * D_lim) : out;
    __nv_bfloat16* dst_lo = v_lo ? (out + (static_cast<int64_t>(r_lo) * H + h) * D_lim) : out;
    nvfp4_store_bf16_row_256<N_DN, true>(dst_hi, acc[0], acc[1], out_sc, d_off, D_lim, lt, v_hi, use_256);
    nvfp4_store_bf16_row_256<N_DN, true>(dst_lo, acc[2], acc[3], out_sc, d_off, D_lim, lt, v_lo, use_256);
}

template <int N_DN>
__device__ __forceinline__ void nvfp4_bwd_store_or_red_bf16_pair_256(
    __nv_bfloat16* __restrict__ out, const float (&acc)[4][N_DN], float out_sc,
    int r_hi, int r_lo, int T, int H, int h, int d_off, int D_lim, int lt, bool use_red
) {
    bool use_vec = use_red
        ? (((D_lim & 7) == 0) && ((d_off & 7) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u))
        : (((D_lim & 15) == 0) && ((d_off & 15) == 0) && ((reinterpret_cast<uintptr_t>(out) & 31u) == 0u));
    bool v_hi = (r_hi < T);
    bool v_lo = (r_lo < T);
    __nv_bfloat16* dst_hi = v_hi ? (out + (static_cast<int64_t>(r_hi) * H + h) * D_lim) : out;
    __nv_bfloat16* dst_lo = v_lo ? (out + (static_cast<int64_t>(r_lo) * H + h) * D_lim) : out;
    nvfp4_store_bf16_row_256<N_DN, true, true>(dst_hi, acc[0], acc[1], out_sc, d_off, D_lim, lt, v_hi, use_vec, use_red);
    nvfp4_store_bf16_row_256<N_DN, true, true>(dst_lo, acc[2], acc[3], out_sc, d_off, D_lim, lt, v_lo, use_vec, use_red);
}

// Forward score block scaling with folded multiplier (saves 32 FMULs/kc on softcap & partial tiles)
// with zero loop duplication so L1 I-cache footprint stays minimal.
__device__ __forceinline__ void nvfp4_fwd_score_blocks_fast(
    float (&s_acc)[4][8], float (&blk_mh)[4], float (&blk_ml)[4], float& mul_s,
    bool is_full, int k_base, int r_hi, int r_lo, int T,
    int causal, int window_size, float sm_scale, float softcap,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end, int lt
) {
    bool has_sc = (softcap > 0.0f);
    if (is_full && !has_sc) {
        float sm_scale_log2 = sm_scale * LOG2E_F;
        mul_s = sm_scale_log2;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            int w1 = w0 + 1;
            float mh = fmaxf(fmaxf(s_acc[0][w0], s_acc[1][w0]), fmaxf(s_acc[0][w1], s_acc[1][w1]));
            float ml = fmaxf(fmaxf(s_acc[2][w0], s_acc[3][w0]), fmaxf(s_acc[2][w1], s_acc[3][w1]));
            blk_mh[blk] = attn_quad_max_f32(mh) * sm_scale_log2;
            blk_ml[blk] = attn_quad_max_f32(ml) * sm_scale_log2;
        }
    } else {
        int ds_hi = 0;
        int de_hi = T;
        int ds_lo = 0;
        int de_lo = T;
        if (!is_full) {
            ds_hi = (doc_start != nullptr && r_hi < T) ? doc_start[r_hi] : 0;
            de_hi = (doc_end   != nullptr && r_hi < T) ? doc_end[r_hi]   : T;
            ds_lo = (doc_start != nullptr && r_lo < T) ? doc_start[r_lo] : 0;
            de_lo = (doc_end   != nullptr && r_lo < T) ? doc_end[r_lo]   : T;
        }
        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float post_mul = has_sc ? (softcap * LOG2E_F) : (sm_scale * LOG2E_F);
        mul_s = post_mul;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            float mh_b = -1e25f;
            float ml_b = -1e25f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int wn = w0 + j;
                float s0 = s_acc[0][wn];
                float s1 = s_acc[1][wn];
                float s2 = s_acc[2][wn];
                float s3 = s_acc[3][wn];
                if (has_sc) {
                    s0 = fast_tanh_f32(s0 * sc_inv);
                    s1 = fast_tanh_f32(s1 * sc_inv);
                    s2 = fast_tanh_f32(s2 * sc_inv);
                    s3 = fast_tanh_f32(s3 * sc_inv);
                }
                if (!is_full) {
                    int kc0 = k_base + wn * 8 + (lt << 1);
                    int kc1 = kc0 + 1;
                    s0 = attn_apply_mask_fwd(s0, r_hi, kc0, ds_hi, de_hi, T, causal, window_size, -1e25f);
                    s1 = attn_apply_mask_fwd(s1, r_hi, kc1, ds_hi, de_hi, T, causal, window_size, -1e25f);
                    s2 = attn_apply_mask_fwd(s2, r_lo, kc0, ds_lo, de_lo, T, causal, window_size, -1e25f);
                    s3 = attn_apply_mask_fwd(s3, r_lo, kc1, ds_lo, de_lo, T, causal, window_size, -1e25f);
                }
                s_acc[0][wn] = s0;
                s_acc[1][wn] = s1;
                s_acc[2][wn] = s2;
                s_acc[3][wn] = s3;
                mh_b = fmaxf(mh_b, fmaxf(s0, s1));
                ml_b = fmaxf(ml_b, fmaxf(s2, s3));
            }
            blk_mh[blk] = attn_quad_max_f32(mh_b) * post_mul;
            blk_ml[blk] = attn_quad_max_f32(ml_b) * post_mul;
        }
    }
}

// Online softmax accumulator rescale with first-active-chunk zero-skip guard.
template <int N_DN, bool USE_QAT_RES>
__device__ __forceinline__ void nvfp4_fwd_rescale_o_fast(
    float bmax_hi, float bmax_lo,
    float& m_hi, float& m_lo, float& l_hi, float& l_lo,
    float& lp4_hi, float& lp4_lo, float (&o_acc)[4][N_DN]
) {
    float m_new_hi = fmaxf(m_hi, bmax_hi);
    float m_new_lo = fmaxf(m_lo, bmax_lo);
    if (__any_sync(0xffffffffu, (m_new_hi > m_hi) || (m_new_lo > m_lo))) {
        if (__any_sync(0xffffffffu, (m_hi > -1e20f) || (m_lo > -1e20f))) {
            float a_hi = (m_hi > -1e20f) ? fast_ex2_f32(m_hi - m_new_hi) : 0.0f;
            float a_lo = (m_lo > -1e20f) ? fast_ex2_f32(m_lo - m_new_lo) : 0.0f;
            l_hi *= a_hi;
            l_lo *= a_lo;
            if constexpr (USE_QAT_RES) {
                lp4_hi *= a_hi;
                lp4_lo *= a_lo;
            }
            #pragma unroll
            for (int dn = 0; dn < N_DN; ++dn) {
                o_acc[0][dn] *= a_hi;
                o_acc[1][dn] *= a_hi;
                o_acc[2][dn] *= a_lo;
                o_acc[3][dn] *= a_lo;
            }
        }
    }
    m_hi = m_new_hi;
    m_lo = m_new_lo;
}
