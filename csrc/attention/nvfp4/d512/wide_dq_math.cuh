#pragma once
// SM121A (Blackwell GB10) Wide & Absorbed-MLA NVFP4 Backward dQ Math & GEMM Primitives.
// - Half-split warp-pair score/dS helpers (wd=0 owns r_hi, wd=1 owns r_lo)
// - Low-reg double-buffered dO@V^T with unroll-1 outer loc loop

#include "attention/nvfp4/d512/wide_primitives.cuh"

template <int DV_PAD, bool LOW_REG = false>
__device__ __forceinline__ void nvfp4_wide_gemm_do_v_db(
    float (&s_acc)[4][8],
    uint32_t s_do_base, uint32_t s_sfdo_base,
    uint32_t s_v_base, uint32_t s_sfv_base,
    int wm, int wd, int lane
) {
    constexpr int HALF_STRIDE_B = 16 * DV_PAD;
    constexpr int SF_ROW_B = DV_PAD >> 4;
    constexpr int N_ST64 = DV_PAD >> 7;
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int q_chunk = wm >> 1;
    int q_rc = (wm & 1) * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;

    if constexpr (DV_PAD == 512) {
        uint32_t sfa_s = s_sfdo_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * 32 + wd * 16);
        uint32_t sfb_s = s_sfv_base + static_cast<uint32_t>((lt * 8 + g) * 32 + wd * 16);
        uint32_t a_s0 = s_do_base + static_cast<uint32_t>(
            q_chunk * 8192 + (wd * 2) * 2048 + swz_strip64(q_rc + (lane & 15), ((lane >> 4) & 1) << 4, 32)
        );
        uint32_t b_s0 = s_v_base + static_cast<uint32_t>((wd * 2) * 2048 + swz_strip64(b_lrow, b_lcol, 32));
        if constexpr (LOW_REG) {
            #pragma unroll 1
            for (int loc = 0; loc < 4; ++loc) {
                uint32_t a_addr = (a_s0 + static_cast<uint32_t>((loc >> 1) * 2048))
                                ^ static_cast<uint32_t>((loc & 1) * 32);
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_addr);
                uint32_t sfa  = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 4));
                uint32_t sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 4));
                uint32_t sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(1024 + loc * 4));
                uint32_t b_loc = (b_s0 + static_cast<uint32_t>((loc >> 1) * 2048))
                               ^ static_cast<uint32_t>((loc & 1) * 32);
                nvfp4_omma_wp4_chunk32_sb<8192, 64>(s_acc, a0, a1, a2, a3, sfa, b_loc, sfb0, sfb1);
            }
        } else {
            #pragma unroll 1
            for (int grp = 0; grp < 2; ++grp) {
                uint32_t a_grp = a_s0 + static_cast<uint32_t>(grp * 2048);
                uint32_t b_grp = b_s0 + static_cast<uint32_t>(grp * 2048);
                uint32_t bb[4][2];
                ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_grp);
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                uint32_t sfa = 0u, sfb0 = 0u, sfb1 = 0u;
                #pragma unroll
                for (int step = 0; step < 8; ++step) {
                    int cur = step & 1;
                    int nxt = cur ^ 1;
                    int sub = step >> 2;
                    int wp = step & 3;
                    if (wp == 0) {
                        uint32_t sf_off = static_cast<uint32_t>((grp * 2 + sub) * 4);
                        ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_grp ^ static_cast<uint32_t>(sub * 32));
                        sfa  = ptx_lds_u32(sfa_s + sf_off);
                        sfb0 = ptx_lds_u32(sfb_s + sf_off);
                        sfb1 = ptx_lds_u32(sfb_s + 1024u + sf_off);
                    }
                    if (step + 1 < 8) {
                        int nsub = (step + 1) >> 2;
                        int nwp = (step + 1) & 3;
                        uint32_t b_addr = (b_grp ^ static_cast<uint32_t>(nsub * 32))
                                        + static_cast<uint32_t>((nwp >> 1) * 8192 + (nwp & 1) * 1024);
                        ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], b_addr);
                    }
                    uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
                    nvfp4_omma_wp_pair(
                        s_acc, wp, a0, a1, a2, a3, bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur], sfa, sfb
                    );
                }
            }
        }
    } else {
        uint32_t a_s0 = s_do_base + static_cast<uint32_t>(
            q_chunk * HALF_STRIDE_B + swz_strip64(q_rc + (lane & 15), wd * 32 + (((lane >> 4) & 1) << 4), 32)
        );
        uint32_t b_s0 = s_v_base + static_cast<uint32_t>(swz_strip64(b_lrow, wd * 32 + b_lcol, 32));
        uint32_t sfa_s = s_sfdo_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * SF_ROW_B + wd * 4);
        uint32_t sfb_s = s_sfv_base + static_cast<uint32_t>((lt * 8 + g) * SF_ROW_B + wd * 4);
        if constexpr (LOW_REG) {
            #pragma unroll
            for (int loc = 0; loc < N_ST64; ++loc) {
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_s0 + static_cast<uint32_t>(loc * 2048));
                uint32_t sfa  = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 8));
                uint32_t sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 8));
                uint32_t sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(32 * SF_ROW_B + loc * 8));
                nvfp4_omma_wp4_chunk32_sb<HALF_STRIDE_B, 64>(
                    s_acc, a0, a1, a2, a3, sfa, b_s0 + static_cast<uint32_t>(loc * 2048), sfb0, sfb1
                );
            }
        } else {
            constexpr int TOTAL_STEPS = N_ST64 * 4;
            uint32_t bb[4][2];
            ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_s0);
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            uint32_t sfa = 0u, sfb0 = 0u, sfb1 = 0u;
            #pragma unroll
            for (int step = 0; step < TOTAL_STEPS; ++step) {
                int cur = step & 1;
                int nxt = cur ^ 1;
                int loc = step >> 2;
                int wp = step & 3;
                if (wp == 0) {
                    ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_s0 + static_cast<uint32_t>(loc * 2048));
                    sfa  = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 8));
                    sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 8));
                    sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(32 * SF_ROW_B + loc * 8));
                }
                if (step + 1 < TOTAL_STEPS) {
                    int nloc = (step + 1) >> 2;
                    int nwp = (step + 1) & 3;
                    uint32_t b_addr = b_s0 + static_cast<uint32_t>(
                        nloc * 2048 + (nwp >> 1) * HALF_STRIDE_B + (nwp & 1) * 1024
                    );
                    ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], b_addr);
                }
                uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
                nvfp4_omma_wp_pair(
                    s_acc, wp, a0, a1, a2, a3, bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur], sfa, sfb
                );
            }
        }
    }
}

template <int SRED_PASSES>
__device__ __forceinline__ void nvfp4_wide_s_reduce_scatter_inplace(
    float (&s_acc)[4][8], uint32_t sbase, uint32_t off_sred, int wm, int wd, int lane
) {
    constexpr int K_PER_PASS = 4 / SRED_PASSES;
    constexpr int WARP_STRIDE = K_PER_PASS * 512;
    uint32_t w_base = sbase + off_sred + static_cast<uint32_t>((wm * 2 + wd) * WARP_STRIDE + lane * 16);
    uint32_t r_base = sbase + off_sred + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * WARP_STRIDE + lane * 16);
    #pragma unroll
    for (int pass = 0; pass < SRED_PASSES; ++pass) {
        int kb = pass * K_PER_PASS;
        #pragma unroll
        for (int j = 0; j < K_PER_PASS; ++j) {
            int w0 = (kb + j) * 2;
            int w1 = w0 + 1;
            float v0 = (wd == 0) ? s_acc[2][w0] : s_acc[0][w0];
            float v1 = (wd == 0) ? s_acc[3][w0] : s_acc[1][w0];
            float v2 = (wd == 0) ? s_acc[2][w1] : s_acc[0][w1];
            float v3 = (wd == 0) ? s_acc[3][w1] : s_acc[1][w1];
            ptx_sts_v4_u32(
                w_base + static_cast<uint32_t>(j * 512),
                __float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), __float_as_uint(v3)
            );
        }
        ptx_bar_sync(1 + wm, 64);
        #pragma unroll
        for (int j = 0; j < K_PER_PASS; ++j) {
            int w0 = (kb + j) * 2;
            int w1 = w0 + 1;
            float p0, p1, p2, p3;
            ptx_lds_v4_f32(r_base + static_cast<uint32_t>(j * 512), p0, p1, p2, p3);
            s_acc[0][w0] = ((wd == 0) ? s_acc[0][w0] : s_acc[2][w0]) + p0;
            s_acc[1][w0] = ((wd == 0) ? s_acc[1][w0] : s_acc[3][w0]) + p1;
            s_acc[0][w1] = ((wd == 0) ? s_acc[0][w1] : s_acc[2][w1]) + p2;
            s_acc[1][w1] = ((wd == 0) ? s_acc[1][w1] : s_acc[3][w1]) + p3;
        }
        if (pass + 1 < SRED_PASSES) ptx_bar_sync(1 + wm, 64);
    }
}

__device__ __forceinline__ bool nvfp4_wide_dq_scores_half_check(
    float (&s_acc)[4][8],
    bool is_full, int k_base, int cur_q0, int T, int causal, int window_size,
    int cur_ds, int cur_de, const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    float sm_scale, float softcap,
    uint32_t sbase, uint32_t off_ld, uint32_t off_act, int wm, int wd, int lane
) {
    int g = lane >> 2;
    int lt = lane & 3;
    int local_r = wm * 16 + wd * 8 + g;
    float L_mine = __uint_as_float(ptx_lds_u32(sbase + off_ld + static_cast<uint32_t>(local_r * 4)));
    float tmax = -1e30f;
    float neg_L = -L_mine;
    bool has_sc = (softcap > 0.0f);
    float sm_scale_log2 = sm_scale * LOG2E_F;
    if (is_full && !has_sc) {
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float d0 = __fmaf_rn(s_acc[0][wn], sm_scale_log2, neg_L);
            float d1 = __fmaf_rn(s_acc[1][wn], sm_scale_log2, neg_L);
            s_acc[0][wn] = d0;
            s_acc[1][wn] = d1;
            tmax = fmaxf(tmax, fmaxf(d0, d1));
        }
    } else {
        int k_lo_m = 0;
        uint32_t k_span_m = 0u;
        if (!is_full) {
            int sdoc = (cur_de >= 0) ? 1 : 0;
            nvfp4_hoist_q_bounds(
                cur_q0 + local_r, T, causal, window_size, sdoc, cur_ds, cur_de, doc_start, doc_end, k_lo_m, k_span_m
            );
        }
        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float cap_l2 = softcap * LOG2E_F;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float s0 = s_acc[0][wn];
            float s1 = s_acc[1][wn];
            if (has_sc) {
                s0 = cap_l2 * fast_tanh_f32(s0 * sc_inv);
                s1 = cap_l2 * fast_tanh_f32(s1 * sc_inv);
            } else {
                s0 *= sm_scale_log2;
                s1 *= sm_scale_log2;
            }
            if (!is_full) {
                int kc0 = k_base + wn * 8 + (lt << 1);
                int kc1 = kc0 + 1;
                s0 = (static_cast<uint32_t>(kc0 - k_lo_m) < k_span_m) ? s0 : -1e30f;
                s1 = (static_cast<uint32_t>(kc1 - k_lo_m) < k_span_m) ? s1 : -1e30f;
            }
            float d0 = s0 + neg_L;
            float d1 = s1 + neg_L;
            s_acc[0][wn] = d0;
            s_acc[1][wn] = d1;
            tmax = fmaxf(tmax, fmaxf(d0, d1));
        }
    }
    bool my_active = !__all_sync(0xffffffffu, tmax < -11.5f);
    if (lane == 0) {
        ptx_sts_u32(sbase + off_act + static_cast<uint32_t>((wm * 2 + wd) * 4), my_active ? 1u : 0u);
    }
    ptx_bar_sync(1 + wm, 64);
    bool peer_active = (ptx_lds_u32(sbase + off_act + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * 4)) != 0u);
    return my_active || peer_active;
}

__device__ __forceinline__ void nvfp4_wide_dq_ex2_half_smem(
    const float (&s_acc)[4][8],
    uint32_t sbase, uint32_t off_ds_exch, int wm, int wd, int lane
) {
    uint32_t pw = sbase + off_ds_exch + static_cast<uint32_t>((wm * 2 + wd) * 1024 + lane * 16);
    uint32_t l0 = f32x2_to_bf16x2(fast_ex2_f32(s_acc[0][0]), fast_ex2_f32(s_acc[1][0]));
    uint32_t l1 = f32x2_to_bf16x2(fast_ex2_f32(s_acc[0][1]), fast_ex2_f32(s_acc[1][1]));
    uint32_t l2 = f32x2_to_bf16x2(fast_ex2_f32(s_acc[0][2]), fast_ex2_f32(s_acc[1][2]));
    uint32_t l3 = f32x2_to_bf16x2(fast_ex2_f32(s_acc[0][3]), fast_ex2_f32(s_acc[1][3]));
    ptx_sts_v4_u32(pw, l0, l1, l2, l3);
    uint32_t h0 = f32x2_to_bf16x2(fast_ex2_f32(s_acc[0][4]), fast_ex2_f32(s_acc[1][4]));
    uint32_t h1 = f32x2_to_bf16x2(fast_ex2_f32(s_acc[0][5]), fast_ex2_f32(s_acc[1][5]));
    uint32_t h2 = f32x2_to_bf16x2(fast_ex2_f32(s_acc[0][6]), fast_ex2_f32(s_acc[1][6]));
    uint32_t h3 = f32x2_to_bf16x2(fast_ex2_f32(s_acc[0][7]), fast_ex2_f32(s_acc[1][7]));
    ptx_sts_v4_u32(pw + 512u, h0, h1, h2, h3);
}

__device__ __forceinline__ void nvfp4_wide_dq_quant_ds_exchange(
    const float (&dp_acc)[4][8], float sm_scale, float softcap,
    uint32_t sbase, uint32_t off_ld, uint32_t off_ds_exch, int wm, int wd, int lane,
    uint32_t& da0, uint32_t& da1, uint32_t& da2, uint32_t& da3, uint32_t& sfds_reg
) {
    int g = lane >> 2;
    int lt = lane & 3;
    uint32_t row_off = static_cast<uint32_t>((wm * 16 + wd * 8 + g) * 4);
    bool has_sc = (softcap > 0.0f);
    float D_mine = __uint_as_float(ptx_lds_u32(sbase + off_ld + 256u + row_off));
    float L_mine = has_sc ? __uint_as_float(ptx_lds_u32(sbase + off_ld + row_off)) : 0.0f;
    float inv_cl2 = has_sc ? attn_rcp_f32(softcap * LOG2E_F) : 0.0f;
    float sm_scale_pre = sm_scale * ATTN_PRESCALE_F;
    float sm_scale_pre_div6 = sm_scale_pre * (1.0f / 6.0f);
    uint32_t dw = sbase + off_ds_exch + static_cast<uint32_t>((wm * 2 + wd) * 1024 + lane * 16);
    uint32_t dr = sbase + off_ds_exch + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * 1024 + lane * 16);

    uint32_t p_cur[4];
    uint32_t da0_m = 0u;
    uint32_t da2_m = 0u;
    uint32_t sfds_m = 0u;
    float d_sc_kt = 0.0f;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        if (blk == 0) ptx_lds_v4_u32(dw, p_cur[0], p_cur[1], p_cur[2], p_cur[3]);
        if (blk == 2) ptx_lds_v4_u32(dw + 512u, p_cur[0], p_cur[1], p_cur[2], p_cur[3]);
        int w0 = blk * 2;
        int w1 = w0 + 1;
        float p0, p1, p2, p3;
        ptx_bf16x2_to_f32x2(p_cur[(blk & 1) * 2],     p0, p1);
        ptx_bf16x2_to_f32x2(p_cur[(blk & 1) * 2 + 1], p2, p3);
        float s00 = dp_acc[0][w0];
        float s10 = dp_acc[1][w0];
        float s01 = dp_acc[0][w1];
        float s11 = dp_acc[1][w1];
        d_sc_kt = __fmaf_rn(p0, s00, __fmaf_rn(p1, s10, __fmaf_rn(p2, s01, __fmaf_rn(p3, s11, d_sc_kt))));
        if (has_sc) {
            auto apply_sc = [&](float& pv) {
                float th = fminf(fmaxf((attn_lg2_f32(pv) + L_mine) * inv_cl2, -1.0f), 1.0f);
                pv *= (1.0f - th * th);
            };
            apply_sc(p0);
            apply_sc(p1);
            apply_sc(p2);
            apply_sc(p3);
        }
        float d0 = p0 * (s00 - D_mine);
        float d1 = p1 * (s10 - D_mine);
        float d2 = p2 * (s01 - D_mine);
        float d3 = p3 * (s11 - D_mine);
        float am = attn_quad_max_f32(attn_amax4_f32(d0, d1, d2, d3));
        float inv_sf = 0.0f;
        uint32_t sf_b = static_cast<uint32_t>(encode_ue4m3(am * sm_scale_pre_div6, inv_sf));
        sfds_m |= (sf_b << (blk * 8));
        float sc = inv_sf * sm_scale_pre;
        uint16_t pk = ptx_cvt_f32x4_to_e2m1x4_u16(d0 * sc, d1 * sc, d2 * sc, d3 * sc);
        if (blk == 0) da0_m = pk;
        else if (blk == 1) da0_m |= (static_cast<uint32_t>(pk) << 16);
        else if (blk == 2) da2_m = pk;
        else da2_m |= (static_cast<uint32_t>(pk) << 16);
    }
    d_sc_kt = attn_quad_sum_f32(d_sc_kt);
    if (lt == 0) {
        uint32_t dsc_addr = sbase + off_ld + 512u + row_off;
        float prev = __uint_as_float(ptx_lds_u32(dsc_addr));
        ptx_sts_u32(dsc_addr, __float_as_uint(prev + d_sc_kt));
    }
    da0_m = transpose_4x4_bytes_quad(da0_m, lt);
    da2_m = transpose_4x4_bytes_quad(da2_m, lt);

    ptx_sts_v4_u32(dw, da0_m, da2_m, sfds_m, 0u);
    ptx_bar_sync(1 + wm, 64);

    uint32_t peer_da0, peer_da2, peer_sfds, unused_w;
    ptx_lds_v4_u32(dr, peer_da0, peer_da2, peer_sfds, unused_w);
    da0 = (wd == 0) ? da0_m : peer_da0;
    da1 = (wd == 0) ? peer_da0 : da0_m;
    da2 = (wd == 0) ? da2_m : peer_da2;
    da3 = (wd == 0) ? peer_da2 : da2_m;
    sfds_reg = (((lane & 1) == 0) ^ (wd != 0)) ? sfds_m : peer_sfds;
}
