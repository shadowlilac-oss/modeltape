// SM121A (Blackwell GB10) 4:8 Sparse Tensor Core Flex-Attention Backward dK/dV (OMMA.SF.SP.168128).
// Supports d64 (2-CTA/SM), native d96 (N_STG=3, KV_MODE=2), and d128 with:
// - 2-slot pipelined Hardware CLC, L2-budgeted causal-LPT / hk-outer scheduling, Split-Step MQA/small-grid
// - Uniform warp producer (UR), PTX 9.4 read-release proxy fence, 1D TMA LD_ht, do_exp_tile==0 skip
// - 8-reg p_bf16 (ZERO F2F.F32.F16, ZERO 8KB SMEM), 3-case top-2 tournament, 2x F2FP u16, 256-bit STG/REDG, 0 B spills
#include "attention/nvfp4_sp/nvfp4_sp_common.cuh"

// SP4 Bwd dKV scores -> log-prob with separated cold softcap / mask paths (zero P2R, zero live regs on full tiles).
__device__ __forceinline__ bool nvfp4_sp_bwd_dkv_scores_to_logp(
    float (&st_acc)[4][8], uint32_t sld_base, int q_row_base, int q_col_base, int lt,
    bool is_full, int rk_hi, int T, int causal, int window_size,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    float sm_scale, float softcap
) {
    float sm_scale_log2 = sm_scale * LOG2E_F;
    float tmax_p = -1e30f;
    if (is_full && !(softcap > 0.0f)) {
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
        if (softcap > 0.0f) {
            float sc_inv = sm_scale * attn_rcp_f32(softcap);
            float cap_l2 = softcap * LOG2E_F;
            auto cap_slice = [&](auto w0_c) {
                constexpr int W0 = decltype(w0_c)::value;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int wn = W0 + j;
                    st_acc[0][wn] = cap_l2 * fast_tanh_f32(st_acc[0][wn] * sc_inv);
                    st_acc[1][wn] = cap_l2 * fast_tanh_f32(st_acc[1][wn] * sc_inv);
                    st_acc[2][wn] = cap_l2 * fast_tanh_f32(st_acc[2][wn] * sc_inv);
                    st_acc[3][wn] = cap_l2 * fast_tanh_f32(st_acc[3][wn] * sc_inv);
                }
            };
            #pragma unroll 1
            for (int q = 0; q < 2; ++q) {
                if (q == 0) cap_slice(SpIntC<0>{});
                else cap_slice(SpIntC<4>{});
            }
        } else {
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) {
                st_acc[0][wn] *= sm_scale_log2;
                st_acc[1][wn] *= sm_scale_log2;
                st_acc[2][wn] *= sm_scale_log2;
                st_acc[3][wn] *= sm_scale_log2;
            }
        }
        if (!is_full) {
            int q_lo_hi, q_lo_lo;
            uint32_t q_span_hi, q_span_lo;
            nvfp4_sp_row_q_range(rk_hi,     T, causal, window_size, doc_start, doc_end, q_lo_hi, q_span_hi);
            nvfp4_sp_row_q_range(rk_hi + 8, T, causal, window_size, doc_start, doc_end, q_lo_lo, q_span_lo);
            nvfp4_sp_mask_scores_raw<8>(st_acc, q_col_base, lt, q_lo_hi, q_span_hi, q_lo_lo, q_span_lo);
        }
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int qo0 = q_row_base + wn * 8;
            float l0 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(qo0 * 8)));
            float l1 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((qo0 + 1) * 8)));
            float d0 = st_acc[0][wn] - l0;
            float d1 = st_acc[1][wn] - l1;
            float d2 = st_acc[2][wn] - l0;
            float d3 = st_acc[3][wn] - l1;
            tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
            st_acc[0][wn] = d0;
            st_acc[1][wn] = d1;
            st_acc[2][wn] = d2;
            st_acc[3][wn] = d3;
        }
    }
    return !__all_sync(0xffffffffu, tmax_p < -13.0f);
}

// SP4 Bwd dKV helper: top-2 selection + NVFP4 P^T quant + scaled bf16x2 P^T row pack (zero F2F.F32.F16).
__device__ __forceinline__ void nvfp4_sp_bwd_dkv_quant_pt_row(
    const float (&st_acc)[4][8], int r0,
    float log2_ratio, float sm_scale, float softcap,
    uint32_t sld_base, int q_row_base,
    uint32_t& pa_out, uint32_t& sb_out, uint32_t& ep_byte_out, uint32_t (&pf_out)[4]
) {
    float k0_, k1_, k2_, k3_, k4_, k5_, k6_, k7_, ma, mb;
    uint32_t n0, n1;
    select_top2_of_4_pairs_f32_fast(
        st_acc[r0][0], st_acc[r0 + 1][0], st_acc[r0][2], st_acc[r0 + 1][2],
        st_acc[r0][4], st_acc[r0 + 1][4], st_acc[r0][6], st_acc[r0 + 1][6],
        k0_, k1_, k2_, k3_, n0, ma
    );
    select_top2_of_4_pairs_f32_fast(
        st_acc[r0][1], st_acc[r0 + 1][1], st_acc[r0][3], st_acc[r0 + 1][3],
        st_acc[r0][5], st_acc[r0 + 1][5], st_acc[r0][7], st_acc[r0 + 1][7],
        k4_, k5_, k6_, k7_, n1, mb
    );
    ep_byte_out = n0 | (n1 << 4);
    float neg_o, p2;
    pow2_scale_p_fast(attn_bfly_max_1_f32(fmaxf(ma, mb)) + log2_ratio, -log2_ratio, neg_o, sb_out, p2);
    float p0 = fast_ex2_f32(k0_ + neg_o);
    float p1 = fast_ex2_f32(k1_ + neg_o);
    float p2v = fast_ex2_f32(k2_ + neg_o);
    float p3 = fast_ex2_f32(k3_ + neg_o);
    float p4 = fast_ex2_f32(k4_ + neg_o);
    float p5 = fast_ex2_f32(k5_ + neg_o);
    float p6 = fast_ex2_f32(k6_ + neg_o);
    float p7 = fast_ex2_f32(k7_ + neg_o);
    pa_out = nvfp4_sp_cvt_f32x8_e2m1x8(p0, p1, p2v, p3, p4, p5, p6, p7);
    float sc = p2 * (sm_scale * 128.0f);
    if (softcap > 0.0f) {
        float inv_cl2 = attn_rcp_f32(softcap * LOG2E_F);
        auto ld_l = [&](int qi) -> float {
            return __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(qi * 8)));
        };
        auto sc_d = [&](float dv, float lv) -> float {
            float th = fminf(fmaxf((dv + lv) * inv_cl2, -1.0f), 1.0f);
            return 1.0f - th * th;
        };
        int qa0 = q_row_base + static_cast<int>(n0 & 3u) * 16;
        int qa1 = q_row_base + static_cast<int>((n0 >> 2) & 3u) * 16;
        p0  *= sc_d(k0_, ld_l(qa0));
        p1  *= sc_d(k1_, ld_l(qa0 + 1));
        p2v *= sc_d(k2_, ld_l(qa1));
        p3  *= sc_d(k3_, ld_l(qa1 + 1));
        int qb0 = q_row_base + 8 + static_cast<int>(n1 & 3u) * 16;
        int qb1 = q_row_base + 8 + static_cast<int>((n1 >> 2) & 3u) * 16;
        p4  *= sc_d(k4_, ld_l(qb0));
        p5  *= sc_d(k5_, ld_l(qb0 + 1));
        p6  *= sc_d(k6_, ld_l(qb1));
        p7  *= sc_d(k7_, ld_l(qb1 + 1));
    }
    pf_out[0] = f32x2_to_bf16x2(p0 * sc, p1 * sc);
    pf_out[1] = f32x2_to_bf16x2(p2v * sc, p3 * sc);
    pf_out[2] = f32x2_to_bf16x2(p4 * sc, p5 * sc);
    pf_out[3] = f32x2_to_bf16x2(p6 * sc, p7 * sc);
}

// SP4 Bwd dKV helper: gather 2-of-4 dP^T-D by nibble, scale by P^T(bf16x2), quantize dS^T -> NVFP4.
__device__ __forceinline__ void nvfp4_sp_bwd_dkv_quant_dst_row(
    const float (&st_acc)[4][8], int r0, uint32_t ep_byte, const uint32_t (&pf)[4],
    uint32_t& da_out, uint32_t& sd_out
) {
    float g0, g1, g2, g3, g4, g5, g6, g7, pa, pb;
    gather_2_of_4_pairs_by_nib_f32(
        st_acc[r0][0], st_acc[r0 + 1][0], st_acc[r0][2], st_acc[r0 + 1][2],
        st_acc[r0][4], st_acc[r0 + 1][4], st_acc[r0][6], st_acc[r0 + 1][6],
        ep_byte & 0xFu, g0, g1, g2, g3
    );
    ptx_bf16x2_to_f32x2(pf[0], pa, pb);
    g0 *= pa;
    g1 *= pb;
    ptx_bf16x2_to_f32x2(pf[1], pa, pb);
    g2 *= pa;
    g3 *= pb;
    gather_2_of_4_pairs_by_nib_f32(
        st_acc[r0][1], st_acc[r0 + 1][1], st_acc[r0][3], st_acc[r0 + 1][3],
        st_acc[r0][5], st_acc[r0 + 1][5], st_acc[r0][7], st_acc[r0 + 1][7],
        (ep_byte >> 4) & 0xFu, g4, g5, g6, g7
    );
    ptx_bf16x2_to_f32x2(pf[2], pa, pb);
    g4 *= pa;
    g5 *= pb;
    ptx_bf16x2_to_f32x2(pf[3], pa, pb);
    g6 *= pa;
    g7 *= pb;
    float inv_d;
    ue4m3_scale_from_amax(attn_bfly_max_1_f32(attn_amax8_f32(g0, g1, g2, g3, g4, g5, g6, g7)), sd_out, inv_d);
    da_out = nvfp4_sp_cvt_f32x8_e2m1x8(
        g0 * inv_d, g1 * inv_d, g2 * inv_d, g3 * inv_d, g4 * inv_d, g5 * inv_d, g6 * inv_d, g7 * inv_d
    );
}

template <
    int D_PAD, int BK, int BQ, int N_STG, int ROW_B, int SF_STR,
    int SK_B, int SSFK_B, int KV_TX_B, int SQ_STG, int SDO_STG, int SQT_STG, int SDOT_STG,
    int SFQ_STG, int SFDO_STG, int SFQT_STG, int SFDOT_STG, int SLD_STG, int Q_TX_B,
    int OFF_SK_LD, int OFF_SV_LD, int OFF_SFK_L, int OFF_SFV_L,
    int OFF_SQ, int OFF_SDO, int OFF_SQT, int OFF_SDOT,
    int OFF_SFQ, int OFF_SFDO, int OFF_SFQT, int OFF_SFDOT, int OFF_SLD,
    int OFF_MBAR, uint32_t OFF_CLC
>
__device__ __forceinline__ void nvfp4_sp_bwd_dkv_producer(
    uint32_t sbase, int32_t* sStg, int* clc_tid_ptr,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp4, const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ Q_fp4, const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp4, const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ QT_fp4, const uint8_t* __restrict__ SFQT,
    const uint8_t* __restrict__ dOT_fp4, const uint8_t* __restrict__ SFdOT,
    const float2*  __restrict__ LD_ht,
    const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int T, int T_pad, int H_k, int G, int n_qt, int n_kt, int n_kt128,
    int causal, int window_size, int n_splits
) {
    int p_st = 0;
    int p_epar = 0;
    int p_total = 0;
    int kv_seq = 0;
    int kv_dpar = 0;
    int w = static_cast<int>(blockIdx.x);
    int seq = 0;
    uint32_t clc_par0 = 0u;
    uint32_t clc_par1 = 0u;
    uint32_t done_par0 = 0u;
    uint32_t done_par1 = 0u;
    if (ptx_elect_sync()) {
        attn_clc_producer_start(sbase + OFF_CLC, clc_tid_ptr, w);
    }
    ptx_bar_warp_sync();
    ptx_pdl_wait();
    while (w >= 0) {
        int tile_w = (n_splits > 1) ? (w / n_splits) : w;
        int sp = (n_splits > 1) ? (w - tile_w * n_splits) : 0;
        int kt, hk, qt_start, n_qt_act, total_steps, single_doc, ds0, de0;
        nvfp4_sp_decode_dkv_tile<BK, BQ, Q_TX_B>(
            tile_w, n_qt, n_kt, H_k, G, T, causal, window_size, doc_start, doc_end,
            kt, hk, qt_start, n_qt_act, total_steps, single_doc, ds0, de0
        );
        int step_begin = (n_splits > 1) ? ((total_steps * sp) / n_splits) : 0;
        int step_end = (n_splits > 1) ? ((total_steps * (sp + 1)) / n_splits) : total_steps;
        if (step_begin < step_end) {
            if (kv_seq > 0) {
                if (ptx_elect_sync()) {
                    ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, static_cast<uint32_t>(kv_dpar));
                }
                ptx_bar_warp_sync();
                kv_dpar ^= 1;
            }
            if (ptx_elect_sync()) {
                uint32_t mb0 = sbase + OFF_MBAR;
                uint64_t pol_ef = ptx_createpolicy_l2_evict_first();
                ptx_mbar_arrive_expect_tx_release_cta(mb0, KV_TX_B);
                if constexpr (BK == 128) {
                    int64_t kvid = static_cast<int64_t>(hk) * n_kt128 + kt;
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK_LD, K_fp4 + kvid * SK_B,   SK_B,   mb0, pol_ef);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV_LD, V_fp4 + kvid * SK_B,   SK_B,   mb0, pol_ef);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFK_L, SFK   + kvid * SSFK_B, SSFK_B, mb0, pol_ef);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFV_L, SFV   + kvid * SSFK_B, SSFK_B, mb0, pol_ef);
                } else {
                    int64_t kvid = static_cast<int64_t>(hk) * n_kt128 + (kt >> 1);
                    int64_t roff = kvid * 128 + (kt & 1) * 64;
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK_LD, K_fp4 + roff * ROW_B,  SK_B,   mb0, pol_ef);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV_LD, V_fp4 + roff * ROW_B,  SK_B,   mb0, pol_ef);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFK_L, SFK   + roff * SF_STR, SSFK_B, mb0, pol_ef);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFV_L, SFV   + roff * SF_STR, SSFK_B, mb0, pol_ef);
                }
            }
            ptx_bar_warp_sync();
            ++kv_seq;
            int k0_p = kt * BK;
            int qt_idx = (step_begin > 0) ? (step_begin / G) : 0;
            int gi = (step_begin > 0) ? (step_begin - qt_idx * G) : 0;
            int qt = qt_start + qt_idx;
            for (int step = step_begin; step < step_end; ++step) {
                if (p_total >= N_STG) {
                    if (ptx_elect_sync()) {
                        ptx_mbar_wait_parity_acquire_cta(
                            sbase + OFF_MBAR + static_cast<uint32_t>(2 + N_STG + p_st) * 8u,
                            static_cast<uint32_t>(p_epar)
                        );
                    }
                    ptx_bar_warp_sync();
                }
                int hq = hk * G + gi;
                int q0_p = qt * BQ;
                int q1_p = q0_p + BQ;
                int full_p = (single_doc != 0) && (q0_p >= ds0) && (q1_p <= de0)
                          && (q1_p <= T) && (k0_p + BK <= T)
                          && (!causal || q0_p >= (k0_p + BK - 1))
                          && (window_size <= 0 || ((q1_p - 1) - window_size + 1) <= k0_p);
                int64_t qid = static_cast<int64_t>(hq) * n_qt + qt;
                int32_t e_val = static_cast<int32_t>(do_exp_tile[qid]);
                if (ptx_elect_sync()) {
                    sStg[p_st] = qt;
                    sStg[N_STG + p_st] = full_p;
                    sStg[2 * N_STG + p_st] = e_val;
                    uint32_t mb_f = sbase + OFF_MBAR + static_cast<uint32_t>(2 + p_st) * 8u;
                    if (e_val > 0) {
                        uint64_t pol = ptx_createpolicy_l2_evict_last();
                        ptx_mbar_arrive_expect_tx_release_cta(mb_f, Q_TX_B);
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + OFF_SQ + p_st * SQ_STG, Q_fp4 + qid * SQ_STG, SQ_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + OFF_SDO + p_st * SDO_STG, dO_fp4 + qid * SDO_STG, SDO_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + OFF_SQT + p_st * SQT_STG, QT_fp4 + qid * SQT_STG, SQT_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + OFF_SDOT + p_st * SDOT_STG, dOT_fp4 + qid * SDOT_STG, SDOT_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + OFF_SFQ + p_st * SFQ_STG, SFQ + qid * SFQ_STG, SFQ_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + OFF_SFDO + p_st * SFDO_STG, SFdO + qid * SFDO_STG, SFDO_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + OFF_SFQT + p_st * SFQT_STG, SFQT + qid * SFQT_STG, SFQT_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + OFF_SFDOT + p_st * SFDOT_STG, SFdOT + qid * SFDOT_STG, SFDOT_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + OFF_SLD + p_st * SLD_STG,
                            LD_ht + static_cast<int64_t>(hq) * T_pad + q0_p, SLD_STG, mb_f, pol
                        );
                    } else {
                        ptx_mbar_arrive_expect_tx_release_cta(mb_f, 0u);
                    }
                }
                ptx_bar_warp_sync();
                if (++gi == G) {
                    gi = 0;
                    ++qt;
                }
                if (++p_st == N_STG) {
                    p_st = 0;
                    if (p_total >= N_STG) p_epar ^= 1;
                }
                ++p_total;
            }
        }
        w = attn_clc_producer_next(
            sbase + OFF_CLC, clc_tid_ptr, seq, clc_par0, clc_par1, done_par0, done_par1
        );
    }
    ptx_pdl_launch_dependents();
}

template <int D_PAD, int BK, int N_COMP_W, int N_STG, int KV_MODE, int PROD_REGS, int COMP_REGS>
__device__ __forceinline__ void attn_nvfp4_sp_bwd_dkv_opt_impl(
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp4, const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ Q_fp4, const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp4, const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ QT_fp4, const uint8_t* __restrict__ SFQT,
    const uint8_t* __restrict__ dOT_fp4, const uint8_t* __restrict__ SFdOT,
    const float2*  __restrict__ LD_ht,
    const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dK_out, __nv_bfloat16* __restrict__ dV_out,
    int T, int T_pad, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap, int n_splits
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 128;
    constexpr int ROW_B = D_PAD / 2;
    constexpr int SF_STR = (D_PAD == 64) ? 4 : 8;
    constexpr int N_DK = (D_PAD + 63) / 64;
    constexpr int N_DN = D_PAD / 8;
    constexpr int N_G32 = (D_PAD + 31) / 32;
    constexpr int SQ_STG = BQ * ROW_B;
    constexpr int SDO_STG = BQ * ROW_B;
    constexpr int SQT_STG = D_PAD * 64;
    constexpr int SDOT_STG = D_PAD * 64;
    constexpr int SFQ_STG = BQ * SF_STR;
    constexpr int SFDO_STG = BQ * SF_STR;
    constexpr int SFQT_STG = D_PAD * 4;
    constexpr int SFDOT_STG = D_PAD * 4;
    constexpr int SLD_STG = BQ * 8;
    constexpr int Q_TX_B = SQ_STG + SDO_STG + SQT_STG + SDOT_STG
                         + SFQ_STG + SFDO_STG + SFQT_STG + SFDOT_STG + SLD_STG;
    constexpr int SK_B = BK * ROW_B;
    constexpr int SSFK_B = BK * SF_STR;
    constexpr int KV_TX_B = 2 * (SK_B + SSFK_B);

    constexpr int OFF_SK_LD = 0;
    constexpr int OFF_SV_LD = SK_B;
    constexpr int OFF_SFK_L = 2 * SK_B;
    constexpr int OFF_SFV_L = 2 * SK_B + SSFK_B;
    constexpr int OFF_SQ    = (OFF_SFV_L + SSFK_B + 127) & ~127;
    constexpr int OFF_SDO   = OFF_SQ    + N_STG * SQ_STG;
    constexpr int OFF_SQT   = OFF_SDO   + N_STG * SDO_STG;
    constexpr int OFF_SDOT  = OFF_SQT   + N_STG * SQT_STG;
    constexpr int OFF_SFQ   = OFF_SDOT  + N_STG * SDOT_STG;
    constexpr int OFF_SFDO  = OFF_SFQ   + N_STG * SFQ_STG;
    constexpr int OFF_SFQT  = OFF_SFDO  + N_STG * SFDO_STG;
    constexpr int OFF_SFDOT = OFF_SFQT  + N_STG * SFQT_STG;
    constexpr int OFF_SLD   = OFF_SFDOT + N_STG * SFDOT_STG;
    constexpr int OFF_MBAR  = OFF_SLD   + N_STG * SLD_STG;
    constexpr uint32_t OFF_STG_META = static_cast<uint32_t>(OFF_MBAR + (2 + 2 * N_STG) * 8);
    constexpr uint32_t OFF_CLC      = static_cast<uint32_t>((OFF_STG_META + 3u * N_STG * 4u + 15u) & ~15u);
    static_assert(OFF_CLC + ATTN_CLC_SMEM_BYTES <= (BK == 64 ? 49152 : 101376), "SP dKV SMEM exceeded");
    static_assert(
        AttnRegPoolGuard<(N_COMP_W + 4) * 32, (BK == 64 ? 2 : 1), N_COMP_W, PROD_REGS, COMP_REGS>::ok,
        "SP dKV reg pool exceeded"
    );

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int32_t* sStg = reinterpret_cast<int32_t*>(smem_raw + OFF_STG_META);
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_qt = (T + BQ - 1) >> 7;
    int n_kt = (T + BK - 1) / BK;
    int n_kt128 = (T + 127) >> 7;
    int G = H_q / H_k;

    nvfp4_init_stage_mbars<N_STG>(sbase, OFF_MBAR, OFF_CLC, static_cast<uint32_t>(N_COMP_W), tid);

    if (wid >= N_COMP_W) {
        ptx_setmaxnreg_dec<PROD_REGS>();
        if (wid == N_COMP_W) {
            nvfp4_sp_bwd_dkv_producer<
                D_PAD, BK, BQ, N_STG, ROW_B, SF_STR,
                SK_B, SSFK_B, KV_TX_B, SQ_STG, SDO_STG, SQT_STG, SDOT_STG,
                SFQ_STG, SFDO_STG, SFQT_STG, SFDOT_STG, SLD_STG, Q_TX_B,
                OFF_SK_LD, OFF_SV_LD, OFF_SFK_L, OFF_SFV_L,
                OFF_SQ, OFF_SDO, OFF_SQT, OFF_SDOT,
                OFF_SFQ, OFF_SFDO, OFF_SFQT, OFF_SFDOT, OFF_SLD,
                OFF_MBAR, OFF_CLC
            >(
                sbase, sStg, clc_tid_ptr,
                K_fp4, SFK, V_fp4, SFV, Q_fp4, SFQ, dO_fp4, SFdO, QT_fp4, SFQT, dOT_fp4, SFdOT,
                LD_ht, do_exp_tile, doc_start, doc_end,
                T, T_pad, H_k, G, n_qt, n_kt, n_kt128, causal, window_size, n_splits
            );
        }
        return;
    }

    ptx_setmaxnreg_inc<COMP_REGS>();
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int k_row_off = wid * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    uint32_t sp_off0 = static_cast<uint32_t>(swz_fp8<64>(lane & 7, ((lane >> 3) & 3) << 4));

    auto kv_addr0 = [&](int off_base) -> uint32_t {
        return sbase + static_cast<uint32_t>(off_base) + static_cast<uint32_t>(
            swz_nvfp4_row<ROW_B>(k_row_off + (lane & 15), ((lane >> 4) & 1) << 4)
        );
    };
    auto kv_addr1 = [&](int off_base, uint32_t a0) -> uint32_t {
        if constexpr (D_PAD == 96) {
            return sbase + static_cast<uint32_t>(off_base)
                 + static_cast<uint32_t>(128 * 32 + (k_row_off + (lane & 15)) * 16);
        } else {
            return a0 ^ 32u;
        }
    };
    auto ld_meta = [&](int idx) -> int {
        return static_cast<int>(ptx_lds_u32(sbase + OFF_STG_META + static_cast<uint32_t>(idx * 4)));
    };

    int buf = 0;
    int c_par = 0;
    int kv_par = 0;
    int c_seq = 0;
    int w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    ptx_pdl_wait();

    while (w >= 0) {
        int tile_w = (n_splits > 1) ? (w / n_splits) : w;
        int sp = (n_splits > 1) ? (w - tile_w * n_splits) : 0;
        int kt_cur, hk_cur, qt_s_, n_qa_, total_steps, sd_, ds_, de_;
        nvfp4_sp_decode_dkv_tile<BK, BQ, Q_TX_B>(
            tile_w, n_qt, n_kt, H_k, G, T, causal, window_size, doc_start, doc_end,
            kt_cur, hk_cur, qt_s_, n_qa_, total_steps, sd_, ds_, de_
        );
        int step_begin = (n_splits > 1) ? ((total_steps * sp) / n_splits) : 0;
        int step_end = (n_splits > 1) ? ((total_steps * (sp + 1)) / n_splits) : total_steps;

        float dk_acc[4][N_DN];
        float dv_acc[4][N_DN];
        attn_zero_acc4(dk_acc);
        attn_zero_acc4(dv_acc);
        int e_max = 0;

        if (step_begin < step_end) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(kv_par));
            kv_par ^= 1;

            uint32_t sfkv_off = static_cast<uint32_t>(
                (k_row_off + g + 8 * t0) * SF_STR + ((N_DK == 2) ? ((lane & 2) << 1) : 0)
            );
            uint32_t sfk_my = ptx_lds_u32(sbase + OFF_SFK_L + sfkv_off);
            uint32_t sfv_my = ptx_lds_u32(sbase + OFF_SFV_L + sfkv_off);

            uint32_t k_reg[KV_MODE >= 1 ? 4 : 1][N_DK];
            uint32_t v_reg[KV_MODE >= 2 ? 4 : 1][N_DK];
            if constexpr (KV_MODE >= 1) {
                uint32_t ka0 = kv_addr0(OFF_SK_LD);
                uint32_t ka1 = kv_addr1(OFF_SK_LD, ka0);
                ptx_ldmatrix_x4_saddr(k_reg[0][0], k_reg[1][0], k_reg[2][0], k_reg[3][0], ka0);
                if constexpr (D_PAD == 128) {
                    ptx_ldmatrix_x4_saddr(k_reg[0][1], k_reg[1][1], k_reg[2][1], k_reg[3][1], ka1);
                } else if constexpr (D_PAD == 96) {
                    ptx_ldmatrix_x2_saddr(k_reg[0][1], k_reg[1][1], ka1);
                    k_reg[2][1] = 0u;
                    k_reg[3][1] = 0u;
                }
            }
            if constexpr (KV_MODE >= 2) {
                uint32_t va0 = kv_addr0(OFF_SV_LD);
                uint32_t va1 = kv_addr1(OFF_SV_LD, va0);
                ptx_ldmatrix_x4_saddr(v_reg[0][0], v_reg[1][0], v_reg[2][0], v_reg[3][0], va0);
                if constexpr (D_PAD == 128) {
                    ptx_ldmatrix_x4_saddr(v_reg[0][1], v_reg[1][1], v_reg[2][1], v_reg[3][1], va1);
                } else if constexpr (D_PAD == 96) {
                    ptx_ldmatrix_x2_saddr(v_reg[0][1], v_reg[1][1], va1);
                    v_reg[2][1] = 0u;
                    v_reg[3][1] = 0u;
                }
                attn_release_smem(sbase + OFF_MBAR + 8u);
            }

            for (int step = step_begin; step < step_end; ++step) {
                ptx_mbar_wait_parity_acquire_cta(
                    sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par)
                );
                int e_tile = ld_meta(2 * N_STG + buf);

                if (e_tile > 0) {
                    float log2_ratio = nvfp4_bwd_dkv_rescale_pair<N_DN, N_DN>(e_tile, e_max, dk_acc, dv_acc);
                    uint32_t stg_u = static_cast<uint32_t>(buf);
                    uint32_t sld_base = sbase + OFF_SLD + stg_u * SLD_STG;
                    bool is_full = (ld_meta(N_STG + buf) != 0);
                    int q0 = is_full ? 0 : (ld_meta(buf) * BQ);

                    uint32_t pa_h0 = 0u, pa_h1 = 0u, pa_l0 = 0u, pa_l1 = 0u;
                    uint32_t da_h0 = 0u, da_h1 = 0u, da_l0 = 0u, da_l1 = 0u;
                    uint32_t sfp_lo = 0u;
                    uint32_t sfds_lo = 0u;
                    uint32_t ep_raw = 0x44444444u;
                    bool any_active = false;

                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        if (!is_full) {
                            int rk_h = kt_cur * BK + k_row_off + g;
                            int ql_h, ql_l;
                            uint32_t qs_h, qs_l;
                            nvfp4_sp_row_q_range(rk_h,     T, causal, window_size, doc_start, doc_end, ql_h, qs_h);
                            nvfp4_sp_row_q_range(rk_h + 8, T, causal, window_size, doc_start, doc_end, ql_l, qs_l);
                            int q_h0 = q0 + half * 64;
                            int q_h1 = q_h0 + 64;
                            bool v_hi = (qs_h > 0u) && (ql_h < q_h1) && (ql_h + static_cast<int>(qs_h) > q_h0);
                            bool v_lo = (qs_l > 0u) && (ql_l < q_h1) && (ql_l + static_cast<int>(qs_l) > q_h0);
                            if (!__any_sync(0xffffffffu, v_hi || v_lo)) {
                                continue;
                            }
                        }
                        float st_acc[4][8];
                        attn_zero_acc4(st_acc);
                        {
                            uint32_t ka0 = (KV_MODE >= 1) ? 0u : kv_addr0(OFF_SK_LD);
                            uint32_t ka1 = (KV_MODE >= 1) ? 0u : kv_addr1(OFF_SK_LD, ka0);
                            uint32_t q_qc0 = sbase + OFF_SQ + stg_u * SQ_STG + static_cast<uint32_t>(
                                half * 64 * ((D_PAD == 96) ? 32 : ROW_B) + swz_nvfp4_row<ROW_B>(b_lrow, b_lcol)
                            );
                            uint32_t q_qc1 = (D_PAD == 96)
                                ? (sbase + OFF_SQ + stg_u * SQ_STG
                                    + static_cast<uint32_t>(128 * 32 + (half * 64 + lane) * 16))
                                : (q_qc0 ^ 32u);
                            uint32_t sfq_qc = sbase + OFF_SFQ + stg_u * SFQ_STG
                                            + static_cast<uint32_t>((half * 64 + lt * 8 + g) * SF_STR);
                            nvfp4_sp_omma_wp4_half<D_PAD, ROW_B, SF_STR, N_DK, (KV_MODE >= 1), true>(
                                st_acc, k_reg, nullptr, ka0, ka1, sfk_my, q_qc0, q_qc1, sfq_qc, lane
                            );
                        }

                        int q_row_base = half * 64 + (lt << 1);
                        bool half_active = nvfp4_sp_bwd_dkv_scores_to_logp(
                            st_acc, sld_base, q_row_base, q0 + half * 64, lt, is_full,
                            kt_cur * BK + k_row_off + g, T, causal, window_size, doc_start, doc_end,
                            sm_scale, softcap
                        );

                        if (half_active) {
                            any_active = true;
                            uint32_t ep_pair = 0u;
                            uint32_t sbh, sbl;
                            uint32_t pf_h[4];
                            uint32_t pf_l[4];
                            {
                                uint32_t pah_v, ep_h;
                                nvfp4_sp_bwd_dkv_quant_pt_row(
                                    st_acc, 0, log2_ratio, sm_scale, softcap, sld_base, q_row_base,
                                    pah_v, sbh, ep_h, pf_h
                                );
                                if (half == 0) pa_h0 = pah_v;
                                else pa_h1 = pah_v;
                                ep_pair = ep_h;
                            }
                            {
                                uint32_t pal_v, ep_l;
                                nvfp4_sp_bwd_dkv_quant_pt_row(
                                    st_acc, 2, log2_ratio, sm_scale, softcap, sld_base, q_row_base,
                                    pal_v, sbl, ep_l, pf_l
                                );
                                if (half == 0) pa_l0 = pal_v;
                                else pa_l1 = pal_v;
                                ep_pair |= (ep_l << 8);
                            }
                            if (half == 0) ep_raw = (ep_raw & 0xFFFF0000u) | ep_pair;
                            else           ep_raw = (ep_raw & 0x0000FFFFu) | (ep_pair << 16);
                            sfp_lo |= (((t0 == 0) ? sbh : sbl) << (half * 16));

                            attn_zero_acc4(st_acc);
                            {
                                uint32_t va0 = (KV_MODE >= 2) ? 0u : kv_addr0(OFF_SV_LD);
                                uint32_t va1 = (KV_MODE >= 2) ? 0u : kv_addr1(OFF_SV_LD, va0);
                                uint32_t do_qc0 = sbase + OFF_SDO + stg_u * SDO_STG + static_cast<uint32_t>(
                                    half * 64 * ((D_PAD == 96) ? 32 : ROW_B) + swz_nvfp4_row<ROW_B>(b_lrow, b_lcol)
                                );
                                uint32_t do_qc1 = (D_PAD == 96)
                                    ? (sbase + OFF_SDO + stg_u * SDO_STG
                                        + static_cast<uint32_t>(128 * 32 + (half * 64 + lane) * 16))
                                    : (do_qc0 ^ 32u);
                                uint32_t sfdo_qc = sbase + OFF_SFDO + stg_u * SFDO_STG
                                                 + static_cast<uint32_t>((half * 64 + lt * 8 + g) * SF_STR);
                                nvfp4_sp_omma_wp4_half<D_PAD, ROW_B, SF_STR, N_DK, (KV_MODE >= 2), true>(
                                    st_acc, v_reg, nullptr, va0, va1, sfv_my, do_qc0, do_qc1, sfdo_qc, lane
                                );
                            }

                            #pragma unroll
                            for (int wn = 0; wn < 8; ++wn) {
                                int qo0 = q_row_base + wn * 8;
                                float D0 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(qo0 * 8 + 4)));
                                float D1 = __uint_as_float(
                                    ptx_lds_u32(sld_base + static_cast<uint32_t>((qo0 + 1) * 8 + 4))
                                );
                                st_acc[0][wn] -= D0;
                                st_acc[1][wn] -= D1;
                                st_acc[2][wn] -= D0;
                                st_acc[3][wn] -= D1;
                            }
                            uint32_t sdh, sdl;
                            {
                                uint32_t dah_v;
                                nvfp4_sp_bwd_dkv_quant_dst_row(
                                    st_acc, 0, (ep_raw >> (half * 16)) & 0xFFu, pf_h, dah_v, sdh
                                );
                                if (half == 0) da_h0 = dah_v;
                                else da_h1 = dah_v;
                            }
                            {
                                uint32_t dal_v;
                                nvfp4_sp_bwd_dkv_quant_dst_row(
                                    st_acc, 2, (ep_raw >> (half * 16 + 8)) & 0xFFu, pf_l, dal_v, sdl
                                );
                                if (half == 0) da_l0 = dal_v;
                                else da_l1 = dal_v;
                            }
                            sfds_lo |= (((t0 == 0) ? sdh : sdl) << (half * 16));
                        }
                    }

                    if (any_active) {
                        uint32_t sfp_reg = sfp_lo | (__shfl_xor_sync(0xffffffffu, sfp_lo, 2) << 8);
                        uint32_t sfds_reg = sfds_lo | (__shfl_xor_sync(0xffffffffu, sfds_lo, 2) << 8);
                        uint32_t ep_reg = transpose_4x4_bytes_quad(ep_raw, lt);
                        uint32_t sdot_sp  = sbase + OFF_SDOT  + stg_u * SDOT_STG  + sp_off0;
                        uint32_t sfdot_sp = sbase + OFF_SFDOT + stg_u * SFDOT_STG
                                          + static_cast<uint32_t>((lt * 8 + g) * 4);
                        nvfp4_sp_omma_168128_loop<N_DN, N_G32, true>(
                            dv_acc, pa_h0, pa_l0, pa_h1, pa_l1, ep_reg, sfp_reg, sdot_sp, sfdot_sp
                        );
                        uint32_t sqt_sp  = sbase + OFF_SQT  + stg_u * SQT_STG  + sp_off0;
                        uint32_t sfqt_sp = sbase + OFF_SFQT + stg_u * SFQT_STG
                                         + static_cast<uint32_t>((lt * 8 + g) * 4);
                        nvfp4_sp_omma_168128_loop<N_DN, N_G32, true>(
                            dk_acc, da_h0, da_l0, da_h1, da_l1, ep_reg, sfds_reg, sqt_sp, sfqt_sp
                        );
                    }
                }
                attn_release_smem(sbase + OFF_MBAR + static_cast<uint32_t>(2 + N_STG + buf) * 8u);
                if (++buf == N_STG) {
                    buf = 0;
                    c_par ^= 1;
                }
            }
            if constexpr (KV_MODE < 2) {
                attn_release_smem(sbase + OFF_MBAR + 8u);
            }
        }

        bool use_red = (n_splits > 1);
        if (e_max > 0 || !use_red) {
            int rk_hi = kt_cur * BK + k_row_off + g;
            int rk_lo = rk_hi + 8;
            float out_sc = ATTN_PRESCALE_INV
                         * ((e_max > 0) ? __uint_as_float(static_cast<uint32_t>(e_max) << 23) : 0.0f);
            nvfp4_bwd_store_or_red_bf16_pair_256<N_DN>(
                dK_out, dk_acc, out_sc, rk_hi, rk_lo, T, H_k, hk_cur, 0, D_k, lt, use_red
            );
            nvfp4_bwd_store_or_red_bf16_pair_256<N_DN>(
                dV_out, dv_acc, out_sc, rk_hi, rk_lo, T, H_k, hk_cur, 0, D_v, lt, use_red
            );
        }
        w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    }
}

#define DEFINE_ATTN_SP_BWD_DKV(NAME, DP, BK, NCW, NSTG, KVM, MIN_CTA, PREGS, CREGS) \
extern "C" __global__ __launch_bounds__((NCW + 4) * 32, MIN_CTA) void NAME( \
    const uint8_t* k4, const uint8_t* sfk, const uint8_t* v4, const uint8_t* sfv, \
    const uint8_t* q4, const uint8_t* sfq, const uint8_t* do4, const uint8_t* sfdo, \
    const uint8_t* qt4, const uint8_t* sfqt, const uint8_t* dot4, const uint8_t* sfdot, \
    const float2* ld_ht, const uint8_t* do_exp, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dk, __nv_bfloat16* dv, \
    int T, int T_pad, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap, int n_splits \
) { \
    attn_nvfp4_sp_bwd_dkv_opt_impl<DP, BK, NCW, NSTG, KVM, PREGS, CREGS>( \
        k4, sfk, v4, sfv, q4, sfq, do4, sfdo, qt4, sfqt, dot4, sfdot, ld_ht, do_exp, ds, de, dk, dv, \
        T, T_pad, Hq, Hk, Dk, Dv, causal, win, scale, cap, n_splits \
    ); \
}

DEFINE_ATTN_SP_BWD_DKV(mt_attn_nvfp4_sp_bwd_dkv_d64,   64,  64, 4, 2, 2, 2, 32, 224)
DEFINE_ATTN_SP_BWD_DKV(mt_attn_nvfp4_sp_bwd_dkv_d96,   96, 128, 8, 3, 2, 1, 32, 232)
DEFINE_ATTN_SP_BWD_DKV(mt_attn_nvfp4_sp_bwd_dkv_d128, 128, 128, 8, 2, 2, 1, 40, 232)
