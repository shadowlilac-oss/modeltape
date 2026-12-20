#pragma once
// SM121A (Blackwell GB10) Narrow NVFP4 Attention Backward Primitives (d64 / d96 / d128 & Asymmetric MLA).
// - Early-skip score -> P(bf16x2) before MUFU.EX2 + cached sech^2(bf16x2) eliminating 32 MUFU.LG2 + 32 MUFU.RCP
// - Quad-distributed UE4M3 block scale encoding (4x fewer MUFU.RCPs: 1 per 4 blocks per row)
// - Folded sm_scale_pre into scale quantization (saves 32 FMULs/kc) & zero F2F.F32.F16 unpacks

#include "attention/nvfp4/nvfp4_bwd_common.cuh"
#include "attention/nvfp4/nvfp4_epilogue.cuh"

// Pair-distributed 2-block UE4M3 scale encoder:
// Even lanes encode block 0, odd lanes encode block 1 (2x fewer MUFU.RCPs, only 2 SHFL.BFLYs),
// keeping only 2 blocks live at a time for minimal register pressure.
__device__ __forceinline__ void nvfp4_pair_encode_ue4m3_2blk(
    float am0, float am1, float scale_mul, int lt,
    uint32_t& sf_u16_out, float& sc0, float& sc1
) {
    bool odd = (lt & 1) != 0;
    float my_am = odd ? am1 : am0;
    float my_inv = 0.0f;
    uint32_t my_sf = static_cast<uint32_t>(encode_ue4m3(my_am * (scale_mul * (1.0f / 6.0f)), my_inv));
    float my_sc = my_inv * scale_mul;
    uint32_t peer_sf = __shfl_xor_sync(0xffffffffu, my_sf, 1);
    float peer_sc = __shfl_xor_sync(0xffffffffu, my_sc, 1);
    sf_u16_out = odd ? (peer_sf | (my_sf << 8)) : (my_sf | (peer_sf << 8));
    sc0 = odd ? peer_sc : my_sc;
    sc1 = odd ? my_sc : peer_sc;
}

// Backward dQ: scores -> P(bf16x2) with early skip BEFORE MUFU.EX2 and compact E4M3 sech^2 cache.
// When SC_IN_SMEM is true, softcap sech^2 is stored to per-warp SMEM (0 extra live regs when softcap == 0).
template <bool SC_IN_SMEM>
__device__ __forceinline__ bool nvfp4_dq_scores_to_pbf16(
    float (&s_acc)[4][8],
    uint32_t (&p_bf16)[2][8],
    uint32_t (&c_e4m3)[8],
    uint32_t sc_warp_s,
    float L_hi, float L_lo,
    bool is_full, int k_base, int r_hi, int r_lo, int T,
    int causal, int window_size, float sm_scale, float softcap,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end, int lt
) {
    float tmax_hi = -1e30f;
    float tmax_lo = -1e30f;
    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_sc = (softcap > 0.0f);
    if (is_full && !has_sc) {
        float neg_Lh = -L_hi;
        float neg_Ll = -L_lo;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float d0 = __fmaf_rn(s_acc[0][wn], sm_scale_log2, neg_Lh);
            float d1 = __fmaf_rn(s_acc[1][wn], sm_scale_log2, neg_Lh);
            float d2 = __fmaf_rn(s_acc[2][wn], sm_scale_log2, neg_Ll);
            float d3 = __fmaf_rn(s_acc[3][wn], sm_scale_log2, neg_Ll);
            s_acc[0][wn] = d0;
            s_acc[1][wn] = d1;
            s_acc[2][wn] = d2;
            s_acc[3][wn] = d3;
            tmax_hi = fmaxf(tmax_hi, fmaxf(d0, d1));
            tmax_lo = fmaxf(tmax_lo, fmaxf(d2, d3));
        }
    } else {
        int ds_hi = (!is_full && doc_start != nullptr && r_hi < T) ? doc_start[r_hi] : 0;
        int de_hi = (!is_full && doc_end   != nullptr && r_hi < T) ? doc_end[r_hi]   : T;
        int ds_lo = (!is_full && doc_start != nullptr && r_lo < T) ? doc_start[r_lo] : 0;
        int de_lo = (!is_full && doc_end   != nullptr && r_lo < T) ? doc_end[r_lo]   : T;
        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float cap_l2 = softcap * LOG2E_F;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float s0, s1, s2, s3;
            if (has_sc) {
                float th0 = fast_tanh_f32(s_acc[0][wn] * sc_inv);
                float th1 = fast_tanh_f32(s_acc[1][wn] * sc_inv);
                float th2 = fast_tanh_f32(s_acc[2][wn] * sc_inv);
                float th3 = fast_tanh_f32(s_acc[3][wn] * sc_inv);
                uint32_t c_pk = ptx_cvt_f32x4_to_e4m3x4(
                    1.0f - th0 * th0, 1.0f - th1 * th1, 1.0f - th2 * th2, 1.0f - th3 * th3
                );
                if constexpr (SC_IN_SMEM) {
                    ptx_sts_u32(sc_warp_s + static_cast<uint32_t>(wn * 128), c_pk);
                } else {
                    c_e4m3[wn] = c_pk;
                }
                s0 = cap_l2 * th0;
                s1 = cap_l2 * th1;
                s2 = cap_l2 * th2;
                s3 = cap_l2 * th3;
            } else {
                s0 = s_acc[0][wn] * sm_scale_log2;
                s1 = s_acc[1][wn] * sm_scale_log2;
                s2 = s_acc[2][wn] * sm_scale_log2;
                s3 = s_acc[3][wn] * sm_scale_log2;
            }
            if (!is_full) {
                int kc0 = k_base + wn * 8 + (lt << 1);
                s0 = nvfp4_apply_mask_q(s0, r_hi, kc0,     ds_hi, de_hi, causal, window_size);
                s1 = nvfp4_apply_mask_q(s1, r_hi, kc0 + 1, ds_hi, de_hi, causal, window_size);
                s2 = nvfp4_apply_mask_q(s2, r_lo, kc0,     ds_lo, de_lo, causal, window_size);
                s3 = nvfp4_apply_mask_q(s3, r_lo, kc0 + 1, ds_lo, de_lo, causal, window_size);
            }
            float d0 = s0 - L_hi;
            float d1 = s1 - L_hi;
            float d2 = s2 - L_lo;
            float d3 = s3 - L_lo;
            s_acc[0][wn] = d0;
            s_acc[1][wn] = d1;
            s_acc[2][wn] = d2;
            s_acc[3][wn] = d3;
            tmax_hi = fmaxf(tmax_hi, fmaxf(d0, d1));
            tmax_lo = fmaxf(tmax_lo, fmaxf(d2, d3));
        }
    }
    if (__all_sync(0xffffffffu, (tmax_hi < -13.0f) && (tmax_lo < -13.0f))) {
        return false;
    }
    #pragma unroll
    for (int wn = 0; wn < 8; ++wn) {
        p_bf16[0][wn] = f32x2_to_bf16x2(fast_ex2_f32(s_acc[0][wn]), fast_ex2_f32(s_acc[1][wn]));
        p_bf16[1][wn] = f32x2_to_bf16x2(fast_ex2_f32(s_acc[2][wn]), fast_ex2_f32(s_acc[3][wn]));
    }
    return true;
}

// Backward dQ: dP + P(bf16x2) -> dS(NVFP4) with 2-block pair UE4M3 encoding (4 RCPs vs 8),
// in-place s_acc overwrite (1 block at a time -> 4 peak temp regs), zero F2F unpacks, zero MUFU.LG2.
template <bool SC_IN_SMEM>
__device__ __forceinline__ void nvfp4_dq_quant_ds_fast(
    float (&s_acc)[4][8],
    const uint32_t (&p_bf16)[2][8],
    const uint32_t (&c_e4m3)[8],
    uint32_t sc_warp_s,
    float D_hi, float D_lo, float sm_scale, float softcap,
    float& d_sc_hi, float& d_sc_lo,
    uint32_t& da0, uint32_t& da1, uint32_t& da2, uint32_t& da3, uint32_t& sfds_reg,
    int lt, int t0
) {
    float sm_scale_pre = sm_scale * 128.0f;
    bool has_sc = (softcap > 0.0f);
    uint32_t sf_acc = 0u;

    auto prep_blk = [&](int r0, int r1, int p_idx, int w0, float D_row, float& d_sc_row) -> float {
        int w1 = w0 + 1;
        float p0, p1, p2, p3;
        bf16x2_to_f32x2(p_bf16[p_idx][w0], p0, p1);
        bf16x2_to_f32x2(p_bf16[p_idx][w1], p2, p3);
        float dp0 = s_acc[r0][w0], dp1 = s_acc[r1][w0], dp2 = s_acc[r0][w1], dp3 = s_acc[r1][w1];
        d_sc_row = __fmaf_rn(p0, dp0, __fmaf_rn(p1, dp1, __fmaf_rn(p2, dp2, __fmaf_rn(p3, dp3, d_sc_row))));
        if (has_sc) {
            uint32_t k0 = SC_IN_SMEM ? ptx_lds_u32(sc_warp_s + static_cast<uint32_t>(w0 * 128)) : c_e4m3[w0];
            uint32_t k1 = SC_IN_SMEM ? ptx_lds_u32(sc_warp_s + static_cast<uint32_t>(w1 * 128)) : c_e4m3[w1];
            float c0, c1, c2, c3;
            uint16_t h0 = static_cast<uint16_t>(p_idx == 0 ? (k0 & 0xffffu) : (k0 >> 16));
            uint16_t h1 = static_cast<uint16_t>(p_idx == 0 ? (k1 & 0xffffu) : (k1 >> 16));
            dequant_e4m3x2_to_f32x2(h0, 1.0f, c0, c1);
            dequant_e4m3x2_to_f32x2(h1, 1.0f, c2, c3);
            p0 *= c0;
            p1 *= c1;
            p2 *= c2;
            p3 *= c3;
        }
        float d0 = p0 * (dp0 - D_row);
        float d1 = p1 * (dp1 - D_row);
        float d2 = p2 * (dp2 - D_row);
        float d3 = p3 * (dp3 - D_row);
        s_acc[r0][w0] = d0;
        s_acc[r1][w0] = d1;
        s_acc[r0][w1] = d2;
        s_acc[r1][w1] = d3;
        return attn_quad_max_f32(attn_amax4_f32(d0, d1, d2, d3));
    };

    auto quant_row_half = [&](
        int r0, int r1, int p_idx, int pair_idx, float D_row, float& d_sc_row,
        bool write_sf, uint32_t& da_out
    ) {
        int b0 = pair_idx * 4;
        float am0 = prep_blk(r0, r1, p_idx, b0, D_row, d_sc_row);
        float am1 = prep_blk(r0, r1, p_idx, b0 + 2, D_row, d_sc_row);
        uint32_t sf16;
        float sc0, sc1;
        nvfp4_pair_encode_ue4m3_2blk(am0, am1, sm_scale_pre, lt, sf16, sc0, sc1);
        if (write_sf) sf_acc |= (sf16 << (pair_idx * 16));
        uint16_t pk0 = ptx_cvt_f32x4_to_e2m1x4_u16(
            s_acc[r0][b0 + 0] * sc0, s_acc[r1][b0 + 0] * sc0, s_acc[r0][b0 + 1] * sc0, s_acc[r1][b0 + 1] * sc0
        );
        uint16_t pk1 = ptx_cvt_f32x4_to_e2m1x4_u16(
            s_acc[r0][b0 + 2] * sc1, s_acc[r1][b0 + 2] * sc1, s_acc[r0][b0 + 3] * sc1, s_acc[r1][b0 + 3] * sc1
        );
        da_out = transpose_4x4_bytes_quad(static_cast<uint32_t>(pk0) | (static_cast<uint32_t>(pk1) << 16), lt);
    };

    quant_row_half(0, 1, 0, 0, D_hi, d_sc_hi, t0 == 0, da0);
    quant_row_half(0, 1, 0, 1, D_hi, d_sc_hi, t0 == 0, da2);
    quant_row_half(2, 3, 1, 0, D_lo, d_sc_lo, t0 != 0, da1);
    quant_row_half(2, 3, 1, 1, D_lo, d_sc_lo, t0 != 0, da3);
    sfds_reg = sf_acc;
}

// ============================================================================
// Narrow Backward dKV Primitives (compile-time TID_A, bf16x2 P, 2-blk pair UE4M3)
// ============================================================================

template <int TID_A>
__device__ __forceinline__ void nvfp4_omma_wp_pair_tida(
    float (&acc)[4][8], int wp,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t sfa, uint32_t sfb
) {
    int w0 = wp * 2;
    int w1 = w0 + 1;
    if ((wp & 1) == 0) {
        ptx_omma_sf_16864<0, TID_A, 0, 0>(
            acc[0][w0], acc[1][w0], acc[2][w0], acc[3][w0], a0, a1, a2, a3, b0, b1, sfa, sfb
        );
        ptx_omma_sf_16864<0, TID_A, 0, 1>(
            acc[0][w1], acc[1][w1], acc[2][w1], acc[3][w1], a0, a1, a2, a3, b2, b3, sfa, sfb
        );
    } else {
        ptx_omma_sf_16864<0, TID_A, 0, 2>(
            acc[0][w0], acc[1][w0], acc[2][w0], acc[3][w0], a0, a1, a2, a3, b0, b1, sfa, sfb
        );
        ptx_omma_sf_16864<0, TID_A, 0, 3>(
            acc[0][w1], acc[1][w1], acc[2][w1], acc[3][w1], a0, a1, a2, a3, b2, b3, sfa, sfb
        );
    }
}

template <int ROW_STRIDE_B, int TID_A>
__device__ __forceinline__ void nvfp4_omma_wp4_db_tida(
    float (&acc)[4][8],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t sfa,
    uint32_t b_addr, uint32_t sfb0, uint32_t sfb1
) {
    uint32_t bb[4][2];
    ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_addr);
    #pragma unroll
    for (int wp = 0; wp < 4; ++wp) {
        int cur = wp & 1;
        int nxt = cur ^ 1;
        if (wp + 1 < 4) {
            ptx_ldmatrix_x4_saddr(
                bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt],
                b_addr + static_cast<uint32_t>((wp + 1) * 16 * ROW_STRIDE_B)
            );
        }
        uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
        nvfp4_omma_wp_pair_tida<TID_A>(
            acc, wp, a0, a1, a2, a3, bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur], sfa, sfb
        );
    }
}

template <int ROW_STRIDE_B, int TID_A>
__device__ __forceinline__ void nvfp4_omma_wp4_x2_db_tida(
    float (&acc)[4][8],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t sfa,
    uint32_t b_addr, uint32_t sfb0, uint32_t sfb1
) {
    uint32_t bb[2][2];
    ptx_ldmatrix_x2_saddr(bb[0][0], bb[1][0], b_addr);
    #pragma unroll
    for (int wp = 0; wp < 4; ++wp) {
        int cur = wp & 1;
        int nxt = cur ^ 1;
        if (wp + 1 < 4) {
            ptx_ldmatrix_x2_saddr(
                bb[0][nxt], bb[1][nxt],
                b_addr + static_cast<uint32_t>((wp + 1) * 16 * ROW_STRIDE_B)
            );
        }
        uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
        nvfp4_omma_wp_pair_tida<TID_A>(
            acc, wp, a0, a1, a2, a3, bb[0][cur], 0u, bb[1][cur], 0u, sfa, sfb
        );
    }
}

// K@Q^T or V@dO^T MMA with compile-time TID_A (zero SHFL.BFLY for sfa, zero C++20 warnings).
template <int D_CUR, int N_D_CUR, bool CACHE_A>
__device__ __forceinline__ void nvfp4_dkv_kv_q_mma(
    float (&st_acc)[4][8],
    uint32_t sbase, uint32_t a_off, uint32_t sfa_off,
    const uint32_t (&a_reg)[4][N_D_CUR], uint32_t sfa_reg_kv,
    uint32_t b_off, uint32_t sfb_off, uint32_t stg_u, uint32_t b_stg_sz, uint32_t sfb_stg_sz,
    int qc, int k_row_off, int b_lrow, int b_lcol, int lane, int g, int lt, int t0
) {
    constexpr int ROW_BC = D_CUR / 2;
    constexpr int SF_STRC = (D_CUR == 64) ? 4 : 8;
    uint32_t b_qc0 = sbase + b_off + stg_u * b_stg_sz + static_cast<uint32_t>(
        qc * 64 * ((D_CUR == 96) ? 32 : ROW_BC) + swz_nvfp4_row<ROW_BC>(b_lrow, b_lcol)
    );
    uint32_t sfb_qc = sbase + sfb_off + stg_u * sfb_stg_sz
                    + static_cast<uint32_t>((qc * 64 + lt * 8 + g) * SF_STRC);
    uint32_t sfa_u = CACHE_A
        ? sfa_reg_kv
        : ptx_lds_u32(sbase + sfa_off + static_cast<uint32_t>(
              (k_row_off + g + 8 * t0) * SF_STRC + ((N_D_CUR == 2) ? ((lane & 2) << 1) : 0)
          ));

    // dk = 0 (TID_A = 0)
    {
        uint32_t a0r, a1r, a2r, a3r;
        if constexpr (CACHE_A) {
            a0r = a_reg[0][0];
            a1r = a_reg[1][0];
            a2r = a_reg[2][0];
            a3r = a_reg[3][0];
        } else {
            uint32_t av0 = sbase + a_off + static_cast<uint32_t>(
                swz_nvfp4_row<ROW_BC>(k_row_off + (lane & 15), ((lane >> 4) & 1) << 4)
            );
            ptx_ldmatrix_x4_saddr(a0r, a1r, a2r, a3r, av0);
        }
        uint32_t sfb0 = ptx_lds_u32(sfb_qc);
        uint32_t sfb1 = ptx_lds_u32(sfb_qc + static_cast<uint32_t>(32 * SF_STRC));
        if constexpr (D_CUR == 96) {
            nvfp4_omma_wp4_db_tida<32, 0>(st_acc, a0r, a1r, a2r, a3r, sfa_u, b_qc0, sfb0, sfb1);
        } else {
            nvfp4_omma_wp4_db_tida<ROW_BC, 0>(st_acc, a0r, a1r, a2r, a3r, sfa_u, b_qc0, sfb0, sfb1);
        }
    }

    // dk = 1 (TID_A = 1)
    if constexpr (N_D_CUR == 2) {
        uint32_t a0r, a1r, a2r, a3r;
        if constexpr (CACHE_A) {
            a0r = a_reg[0][1];
            a1r = a_reg[1][1];
            a2r = a_reg[2][1];
            a3r = a_reg[3][1];
        } else if constexpr (D_CUR == 96) {
            uint32_t av1 = sbase + a_off + static_cast<uint32_t>(128 * 32 + (k_row_off + (lane & 15)) * 16);
            ptx_ldmatrix_x2_saddr(a0r, a1r, av1);
            a2r = 0u;
            a3r = 0u;
        } else {
            uint32_t av1 = (sbase + a_off + static_cast<uint32_t>(
                swz_nvfp4_row<ROW_BC>(k_row_off + (lane & 15), ((lane >> 4) & 1) << 4)
            )) ^ 32u;
            ptx_ldmatrix_x4_saddr(a0r, a1r, a2r, a3r, av1);
        }
        uint32_t sfb0 = ptx_lds_u32(sfb_qc + 4u);
        uint32_t sfb1 = ptx_lds_u32(sfb_qc + static_cast<uint32_t>(32 * SF_STRC + 4));
        if constexpr (D_CUR == 96) {
            uint32_t b_qc1 = sbase + b_off + stg_u * b_stg_sz
                           + static_cast<uint32_t>(128 * 32 + (qc * 64 + (lane & 15)) * 16);
            nvfp4_omma_wp4_x2_db_tida<16, 1>(st_acc, a0r, a1r, a2r, a3r, sfa_u, b_qc1, sfb0, sfb1);
        } else {
            nvfp4_omma_wp4_db_tida<ROW_BC, 1>(st_acc, a0r, a1r, a2r, a3r, sfa_u, b_qc0 ^ 32u, sfb0, sfb1);
        }
    }
}

// Backward dKV: scores -> log-prob with early skip before quant_pt (0 extra live regs).
__device__ __forceinline__ bool nvfp4_dkv_scores_to_logp_fast(
    float (&st_acc)[4][8],
    uint32_t sld_base, int q_row_base,
    bool is_full, int q0, int rk_hi, int rk_lo, int ds_h, int de_h, int ds_l, int de_l,
    int T, int causal, int window_size, float sm_scale, float softcap
) {
    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_sc = (softcap > 0.0f);
    float tmax_p = -1e30f;
    if (is_full && !has_sc) {
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int qo0 = q_row_base + wn * 8;
            float l0 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(qo0 * 8)));
            float l1 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((qo0 + 1) * 8)));
            float d0 = __fmaf_rn(st_acc[0][wn], sm_scale_log2, -l0);
            float d1 = __fmaf_rn(st_acc[1][wn], sm_scale_log2, -l1);
            float d2 = __fmaf_rn(st_acc[2][wn], sm_scale_log2, -l0);
            float d3 = __fmaf_rn(st_acc[3][wn], sm_scale_log2, -l1);
            tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
            st_acc[0][wn] = d0;
            st_acc[1][wn] = d1;
            st_acc[2][wn] = d2;
            st_acc[3][wn] = d3;
        }
    } else {
        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float cap_l2 = softcap * LOG2E_F;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int qo0 = q_row_base + wn * 8;
            float l0 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(qo0 * 8)));
            float l1 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((qo0 + 1) * 8)));
            float s0, s1, s2, s3;
            if (has_sc) {
                s0 = cap_l2 * fast_tanh_f32(st_acc[0][wn] * sc_inv);
                s1 = cap_l2 * fast_tanh_f32(st_acc[1][wn] * sc_inv);
                s2 = cap_l2 * fast_tanh_f32(st_acc[2][wn] * sc_inv);
                s3 = cap_l2 * fast_tanh_f32(st_acc[3][wn] * sc_inv);
            } else {
                s0 = st_acc[0][wn] * sm_scale_log2;
                s1 = st_acc[1][wn] * sm_scale_log2;
                s2 = st_acc[2][wn] * sm_scale_log2;
                s3 = st_acc[3][wn] * sm_scale_log2;
            }
            if (!is_full) {
                s0 = nvfp4_apply_mask_dkv(s0, q0 + qo0,     rk_hi, ds_h, de_h, T, causal, window_size);
                s1 = nvfp4_apply_mask_dkv(s1, q0 + qo0 + 1, rk_hi, ds_h, de_h, T, causal, window_size);
                s2 = nvfp4_apply_mask_dkv(s2, q0 + qo0,     rk_lo, ds_l, de_l, T, causal, window_size);
                s3 = nvfp4_apply_mask_dkv(s3, q0 + qo0 + 1, rk_lo, ds_l, de_l, T, causal, window_size);
            }
            float d0 = s0 - l0;
            float d1 = s1 - l1;
            float d2 = s2 - l0;
            float d3 = s3 - l1;
            tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
            st_acc[0][wn] = d0;
            st_acc[1][wn] = d1;
            st_acc[2][wn] = d2;
            st_acc[3][wn] = d3;
        }
    }
    return !__all_sync(0xffffffffu, tmax_p < -13.0f);
}

// Backward dKV: quantize P^T (NVFP4) and pack P*(sech^2) as BF16x2 (interleaved hi/lo for MUFU ILP & shared L LDS).
__device__ __forceinline__ void nvfp4_dkv_quant_pt_fast(
    const float (&st_acc)[4][8], float log2_ratio,
    uint32_t sld_base, int q_row_base, float softcap,
    uint32_t (&p_bf16)[2][8],
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfp_reg,
    int lt, int t0
) {
    bool has_sc = (softcap > 0.0f);
    float inv_cl2 = has_sc ? attn_rcp_f32(softcap * LOG2E_F) : 0.0f;
    uint32_t sf_acc = 0u;
    pa0 = 0u;
    pa1 = 0u;
    pa2 = 0u;
    pa3 = 0u;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int w0 = blk * 2;
        int w1 = w0 + 1;
        float dh0 = st_acc[0][w0];
        float dh1 = st_acc[1][w0];
        float dh2 = st_acc[0][w1];
        float dh3 = st_acc[1][w1];
        float dl0 = st_acc[2][w0];
        float dl1 = st_acc[3][w0];
        float dl2 = st_acc[2][w1];
        float dl3 = st_acc[3][w1];
        float neg_oh, p2h, neg_ol, p2l;
        uint32_t sbh, sbl;
        float bmh = attn_quad_max_f32(fmaxf(fmaxf(dh0, dh1), fmaxf(dh2, dh3))) + log2_ratio;
        float bml = attn_quad_max_f32(fmaxf(fmaxf(dl0, dl1), fmaxf(dl2, dl3))) + log2_ratio;
        pow2_scale_p_fast(bmh, -log2_ratio, neg_oh, sbh, p2h);
        pow2_scale_p_fast(bml, -log2_ratio, neg_ol, sbl, p2l);
        sf_acc |= (((t0 == 0) ? sbh : sbl) << (blk * 8));
        float qh0 = fast_ex2_f32(dh0 + neg_oh);
        float qh1 = fast_ex2_f32(dh1 + neg_oh);
        float qh2 = fast_ex2_f32(dh2 + neg_oh);
        float qh3 = fast_ex2_f32(dh3 + neg_oh);
        float ql0 = fast_ex2_f32(dl0 + neg_ol);
        float ql1 = fast_ex2_f32(dl1 + neg_ol);
        float ql2 = fast_ex2_f32(dl2 + neg_ol);
        float ql3 = fast_ex2_f32(dl3 + neg_ol);
        uint16_t pkh = ptx_cvt_f32x4_to_e2m1x4_u16(qh0, qh1, qh2, qh3);
        uint16_t pkl = ptx_cvt_f32x4_to_e2m1x4_u16(ql0, ql1, ql2, ql3);
        if (blk == 0) {
            pa0 = pkh;
            pa1 = pkl;
        } else if (blk == 1) {
            pa0 |= (static_cast<uint32_t>(pkh) << 16);
            pa1 |= (static_cast<uint32_t>(pkl) << 16);
        } else if (blk == 2) {
            pa2 = pkh;
            pa3 = pkl;
        } else {
            pa2 |= (static_cast<uint32_t>(pkh) << 16);
            pa3 |= (static_cast<uint32_t>(pkl) << 16);
        }
        float ph0 = qh0 * p2h;
        float ph1 = qh1 * p2h;
        float ph2 = qh2 * p2h;
        float ph3 = qh3 * p2h;
        float pl0 = ql0 * p2l;
        float pl1 = ql1 * p2l;
        float pl2 = ql2 * p2l;
        float pl3 = ql3 * p2l;
        if (has_sc) {
            int q0a = q_row_base + w0 * 8;
            int q0b = q0a + 8;
            float l0 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q0a * 8)));
            float l1 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q0a + 1) * 8)));
            float l2 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q0b * 8)));
            float l3 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q0b + 1) * 8)));
            float th0 = fminf(fmaxf((dh0 + l0) * inv_cl2, -1.0f), 1.0f);
            float th1 = fminf(fmaxf((dh1 + l1) * inv_cl2, -1.0f), 1.0f);
            float th2 = fminf(fmaxf((dh2 + l2) * inv_cl2, -1.0f), 1.0f);
            float th3 = fminf(fmaxf((dh3 + l3) * inv_cl2, -1.0f), 1.0f);
            ph0 *= (1.0f - th0 * th0);
            ph1 *= (1.0f - th1 * th1);
            ph2 *= (1.0f - th2 * th2);
            ph3 *= (1.0f - th3 * th3);
            float tl0 = fminf(fmaxf((dl0 + l0) * inv_cl2, -1.0f), 1.0f);
            float tl1 = fminf(fmaxf((dl1 + l1) * inv_cl2, -1.0f), 1.0f);
            float tl2 = fminf(fmaxf((dl2 + l2) * inv_cl2, -1.0f), 1.0f);
            float tl3 = fminf(fmaxf((dl3 + l3) * inv_cl2, -1.0f), 1.0f);
            pl0 *= (1.0f - tl0 * tl0);
            pl1 *= (1.0f - tl1 * tl1);
            pl2 *= (1.0f - tl2 * tl2);
            pl3 *= (1.0f - tl3 * tl3);
        }
        p_bf16[0][w0] = f32x2_to_bf16x2(ph0, ph1);
        p_bf16[0][w1] = f32x2_to_bf16x2(ph2, ph3);
        p_bf16[1][w0] = f32x2_to_bf16x2(pl0, pl1);
        p_bf16[1][w1] = f32x2_to_bf16x2(pl2, pl3);
    }
    pa0 = transpose_4x4_bytes_quad(pa0, lt);
    pa1 = transpose_4x4_bytes_quad(pa1, lt);
    pa2 = transpose_4x4_bytes_quad(pa2, lt);
    pa3 = transpose_4x4_bytes_quad(pa3, lt);
    sfp_reg = sf_acc;
}

// Backward dKV: quantize dS^T (NVFP4) with single-load D shared across hi/lo,
// zero F2F.F32.F16 unpacks, folded sm_scale_pre, and zero-sf-SHFL paired UE4M3 (4 RCPs, 4 SHFLs).
__device__ __forceinline__ void nvfp4_dkv_quant_dst_fast(
    const float (&st_acc)[4][8], float sm_scale,
    uint32_t sld_base, int q_row_base,
    const uint32_t (&p_bf16)[2][8],
    uint32_t& da0, uint32_t& da1, uint32_t& da2, uint32_t& da3, uint32_t& sfds_reg,
    int lt, int t0
) {
    float sm_scale_pre = sm_scale * 128.0f;
    float sm_scale_pre_div6 = sm_scale_pre * (1.0f / 6.0f);
    uint32_t sf_acc = 0u;
    da0 = 0u;
    da1 = 0u;
    da2 = 0u;
    da3 = 0u;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int w0 = blk * 2;
        int w1 = w0 + 1;
        int q00 = q_row_base + w0 * 8;
        int q10 = q00 + 8;
        float D00 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q00 * 8 + 4)));
        float D01 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q00 + 1) * 8 + 4)));
        float D10 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q10 * 8 + 4)));
        float D11 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q10 + 1) * 8 + 4)));

        float ph0, ph1, ph2, ph3;
        ptx_bf16x2_to_f32x2(p_bf16[0][w0], ph0, ph1);
        ptx_bf16x2_to_f32x2(p_bf16[0][w1], ph2, ph3);
        float dh0 = ph0 * (st_acc[0][w0] - D00);
        float dh1 = ph1 * (st_acc[1][w0] - D01);
        float dh2 = ph2 * (st_acc[0][w1] - D10);
        float dh3 = ph3 * (st_acc[1][w1] - D11);
        float am_h = attn_quad_max_f32(attn_amax4_f32(dh0, dh1, dh2, dh3));

        float pl0, pl1, pl2, pl3;
        ptx_bf16x2_to_f32x2(p_bf16[1][w0], pl0, pl1);
        ptx_bf16x2_to_f32x2(p_bf16[1][w1], pl2, pl3);
        float dl0 = pl0 * (st_acc[2][w0] - D00);
        float dl1 = pl1 * (st_acc[3][w0] - D01);
        float dl2 = pl2 * (st_acc[2][w1] - D10);
        float dl3 = pl3 * (st_acc[3][w1] - D11);
        float am_l = attn_quad_max_f32(attn_amax4_f32(dl0, dl1, dl2, dl3));

        float my_am = (t0 == 0) ? am_h : am_l;
        float my_inv = 0.0f;
        uint32_t my_sf = static_cast<uint32_t>(encode_ue4m3(my_am * sm_scale_pre_div6, my_inv));
        sf_acc |= (my_sf << (blk * 8));
        float my_sc = my_inv * sm_scale_pre;
        float peer_sc = __shfl_xor_sync(0xffffffffu, my_sc, 1);
        float sc_h = (t0 == 0) ? my_sc : peer_sc;
        float sc_l = (t0 == 0) ? peer_sc : my_sc;

        uint16_t pkh = ptx_cvt_f32x4_to_e2m1x4_u16(dh0 * sc_h, dh1 * sc_h, dh2 * sc_h, dh3 * sc_h);
        uint16_t pkl = ptx_cvt_f32x4_to_e2m1x4_u16(dl0 * sc_l, dl1 * sc_l, dl2 * sc_l, dl3 * sc_l);
        if (blk == 0) {
            da0 = pkh;
            da1 = pkl;
        } else if (blk == 1) {
            da0 |= (static_cast<uint32_t>(pkh) << 16);
            da1 |= (static_cast<uint32_t>(pkl) << 16);
        } else if (blk == 2) {
            da2 = pkh;
            da3 = pkl;
        } else {
            da2 |= (static_cast<uint32_t>(pkh) << 16);
            da3 |= (static_cast<uint32_t>(pkl) << 16);
        }
    }
    da0 = transpose_4x4_bytes_quad(da0, lt);
    da1 = transpose_4x4_bytes_quad(da1, lt);
    da2 = transpose_4x4_bytes_quad(da2, lt);
    da3 = transpose_4x4_bytes_quad(da3, lt);
    sfds_reg = sf_acc;
}
