#pragma once
// SM121A (Blackwell GB10) Wide & Absorbed-MLA NVFP4 Flex-Attention Forward (DK_PAD <= 576, DV_PAD <= 512).
// Shared template implementation instantiated by d512/{fwd.cu, fwd_qat.cu, fwd_oquant.cu}.

#include "attention/nvfp4/d512/wide_primitives.cuh"
#include "attention/nvfp4/nvfp4_oquant.cuh"

template <int DK_PAD, int DV_PAD, bool USE_QAT_RES, int O_QMODE>
__device__ __forceinline__ void attn_nvfp4_fwd_wide_impl(
    const uint8_t* __restrict__ Q_fp4, const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ VT_fp4, const uint8_t* __restrict__ SFVT,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out, float* __restrict__ LSE_log2,
    int T, int H_q, int H_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap,
    uint8_t* __restrict__ O_q = nullptr,
    uint8_t* __restrict__ O_sf = nullptr,
    const float* __restrict__ O_sp = nullptr,
    const float* __restrict__ O_inv_d = nullptr,
    int K_pad_o = 0, int tm_o = 128
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 64;
    constexpr int BK = 64;
    constexpr int N_STG = 2;
    constexpr int N_COMP_W = 8;
    constexpr int N_DN = DV_PAD >> 4;
    constexpr int N_DP = N_DN >> 1;
    constexpr int N_LOC_K = (DK_PAD + 127) / 128;

    constexpr int SQ_B = BQ * (DK_PAD >> 1);
    constexpr int SSFQ_B = BQ * (DK_PAD >> 4);
    constexpr int Q_TX_B = SQ_B + SSFQ_B;
    constexpr int SK_STG = BK * (DK_PAD >> 1);
    constexpr int SVT_STG = DV_PAD * 32;
    constexpr int SFK_STG = BK * (DK_PAD >> 4);
    constexpr int SFVT_STG = DV_PAD * 4;
    constexpr int KV_TX_B = SK_STG + SVT_STG + SFK_STG + SFVT_STG;

    constexpr int OFF_SK    = 0;
    constexpr int OFF_SVT   = OFF_SK    + N_STG * SK_STG;
    constexpr int OFF_SSFK  = OFF_SVT   + N_STG * SVT_STG;
    constexpr int OFF_SSFVT = OFF_SSFK  + N_STG * SFK_STG;
    constexpr int OFF_SRED  = OFF_SSFVT + N_STG * SFVT_STG;
    constexpr int SRED_B    = 16384;
    constexpr int OFF_PEXCH = OFF_SRED  + SRED_B;
    constexpr int PEXCH_B   = USE_QAT_RES ? 6176 : 4096;
    constexpr int OFF_Q_SQ  = 0;
    constexpr int OFF_Q_SFQ = SQ_B;
    constexpr int OFF_MBAR  = OFF_PEXCH + PEXCH_B;
    constexpr uint32_t OFF_PROD = static_cast<uint32_t>(OFF_MBAR + 16 + N_STG * 16);
    constexpr uint32_t OFF_CLC  = static_cast<uint32_t>((OFF_PROD + 32u + 15u) & ~15u);
    constexpr uint32_t OFF_CST  = OFF_CLC + ATTN_CLC_SMEM_BYTES;
    constexpr bool USE_SC = (O_QMODE != 0) || (DV_PAD == 512 && (USE_QAT_RES || DK_PAD == 576));
    constexpr uint32_t CST_B    = USE_SC ? 256u : 0u;
    static_assert((OFF_SRED & 127) == 0, "Wide Fwd OFF_SRED must be 128B aligned");
    static_assert(OFF_Q_SFQ + SSFQ_B <= OFF_SRED, "Wide Fwd Q-load exceeds KV staging");
    static_assert(OFF_CST + CST_B <= 101376u, "Wide Fwd SMEM exceeded");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int tid = threadIdx.x;
    int wid = tid >> 5;

    nvfp4_init_stage_mbars<N_STG>(sbase, OFF_MBAR, OFF_CLC, N_COMP_W, tid);

    if (wid >= N_COMP_W) {
        ptx_setmaxnreg_dec<24>();
        if (wid == N_COMP_W) {
            uint32_t* sP = reinterpret_cast<uint32_t*>(smem_raw + OFF_PROD);
            if (ptx_elect_sync()) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) sP[i] = 0u;
                attn_clc_producer_start(sbase + OFF_CLC, clc_tid_ptr, static_cast<int>(blockIdx.x));
            }
            ptx_bar_warp_sync();
            ptx_pdl_wait();
            int w = static_cast<int>(blockIdx.x);
            while (w >= 0) {
                int n_qt = (T + BQ - 1) >> 6;
                int G = H_q / H_k;
                int qt;
                int hq;
                int hk;
                int ks;
                int ke;
                int sd_;
                int ds_;
                int de_;
                nvfp4_decode_q_tile<BQ, BK>(
                    w, n_qt, n_qt, G, T, causal, window_size, doc_start, doc_end,
                    qt, hq, hk, ks, ke, sd_, ds_, de_
                );
                if (ks < ke) {
                    if (ptx_elect_sync()) {
                        uint32_t inf = sP[2];
                        uint32_t ep = sP[3];
                        nvfp4_prod_drain_stages<N_STG>(sbase, OFF_MBAR, inf, ep);
                        sP[2] = inf;
                        sP[3] = ep;
                        uint64_t pol = ptx_createpolicy_l2_evict_first();
                        int64_t qid = static_cast<int64_t>(hq) * n_qt + qt;
                        uint32_t mb0 = sbase + OFF_MBAR;
                        ptx_mbar_arrive_expect_tx_release_cta(mb0, Q_TX_B);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_Q_SQ,  Q_fp4 + qid * SQ_B,   SQ_B,   mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_Q_SFQ, SFQ   + qid * SSFQ_B, SSFQ_B, mb0, pol);
                        sP[7] = static_cast<uint32_t>(hk * n_qt);
                        uint32_t qd = sP[1];
                        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, qd);
                        sP[1] = qd ^ 1u;
                    }
                    ptx_bar_warp_sync();
                    for (int kt = ks; kt < ke; ++kt) {
                        if (ptx_elect_sync()) {
                            uint32_t p_st = sP[0];
                            uint32_t inf = sP[2];
                            uint32_t ep = sP[3];
                            uint32_t bit = 1u << p_st;
                            if (inf & bit) {
                                ptx_mbar_wait_parity_acquire_cta(
                                    sbase + OFF_MBAR + (4u + p_st) * 8u, (ep >> p_st) & 1u
                                );
                                ep ^= bit;
                            }
                            sP[0] = p_st ^ 1u;
                            sP[2] = inf | bit;
                            sP[3] = ep;
                            int64_t kvid = static_cast<int64_t>(sP[7] + static_cast<uint32_t>(kt));
                            uint64_t pol = ptx_createpolicy_l2_evict_last();
                            uint32_t mb_f = sbase + OFF_MBAR + (2u + p_st) * 8u;
                            ptx_mbar_arrive_expect_tx_release_cta(mb_f, KV_TX_B);
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SK + p_st * SK_STG, K_fp4 + kvid * SK_STG, SK_STG, mb_f, pol
                            );
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SVT + p_st * SVT_STG, VT_fp4 + kvid * SVT_STG, SVT_STG, mb_f, pol
                            );
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SSFK + p_st * SFK_STG, SFK + kvid * SFK_STG, SFK_STG, mb_f, pol
                            );
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SSFVT + p_st * SFVT_STG, SFVT + kvid * SFVT_STG, SFVT_STG, mb_f, pol
                            );
                        }
                        ptx_bar_warp_sync();
                    }
                }
                w = nvfp4_prod_clc_next_sp(sbase, OFF_CLC, clc_tid_ptr, sP, 4, 5, 6);
            }
            ptx_pdl_launch_dependents();
        }
        return;
    }

    ptx_setmaxnreg_inc<240>();
    int lane = tid & 31;
    int n_qt = (T + BQ - 1) >> 6;
    int n_kt = n_qt;
    int G = H_q / H_k;
    int wm = wid >> 1;
    int wd = wid & 1;
    int g = lane >> 2;
    int lt = lane & 3;
    int q_row_off = wm * 16;
    int dv_off = wd * (DV_PAD >> 1);
    auto vt_swz0 = [&]() -> uint32_t {
        int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
        int b_lcol = ((lane >> 3) & 1) << 4;
        return static_cast<uint32_t>(swz_fp8<32>(dv_off + b_lrow, b_lcol));
    };
    auto sfv_off = [&]() -> uint32_t {
        return static_cast<uint32_t>((dv_off + lt * 8 + g) * 4);
    };

    auto sc_ld = [&](uint32_t idx) -> uint32_t {
        return ptx_lds_u32(sbase + OFF_CST + static_cast<uint32_t>(wid * 32) + idx * 4u);
    };
    auto sc_st = [&](uint32_t idx, uint32_t val) {
        ptx_sts_u32(sbase + OFF_CST + static_cast<uint32_t>(wid * 32) + idx * 4u, val);
    };
    int buf = 0;
    int c_par = 0;
    int q_par = 0;
    int c_seq = 0;
    if constexpr (USE_SC) {
        if (lane == 0) {
            sc_st(1u, 0u);
            sc_st(2u, 0u);
            sc_st(3u, 0u);
        }
        ptx_bar_warp_sync();
    }
    int w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    if constexpr (USE_SC) {
        if (lane == 0) sc_st(1u, static_cast<uint32_t>(c_seq));
        ptx_bar_warp_sync();
    }
    ptx_pdl_wait();

    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_sc = (softcap > 0.0f);
    float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float cap_l2 = softcap * LOG2E_F;

    while (w >= 0) {
        int qt;
        int hq;
        int hk;
        int kt_start;
        int kt_end;
        int single_doc;
        int cta_ds;
        int cta_de;
        nvfp4_decode_q_tile<BQ, BK>(
            w, n_qt, n_kt, G, T, causal, window_size, doc_start, doc_end,
            qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de
        );
        int q0 = qt * BQ;
        int r_mine = q0 + q_row_off + wd * 8 + g;
        int k_lo_mine = 0;
        uint32_t k_span_mine = 0u;
        nvfp4_hoist_q_bounds(
            r_mine, T, causal, window_size, single_doc, cta_ds, cta_de, doc_start, doc_end,
            k_lo_mine, k_span_mine
        );

        float m_mine = -1e20f;
        float l_mine = 0.0f;
        float lp4_mine = 0.0f;
        if (sink != nullptr) {
            float sv = __bfloat162float(sink[hq]) * LOG2E_F;
            m_mine = sv;
            l_mine = 0.25f;
            lp4_mine = 0.25f;
        }
        if constexpr (USE_SC) {
            if (lane == 0) {
                sc_st(0u, (static_cast<uint32_t>(hq) << 16) | (static_cast<uint32_t>(qt) & 0xFFFFu));
                sc_st(4u, static_cast<uint32_t>(kt_end));
                sc_st(5u, static_cast<uint32_t>(cta_ds));
                sc_st(6u, static_cast<uint32_t>(cta_de));
                sc_st(7u, static_cast<uint32_t>(single_doc));
            }
            ptx_bar_warp_sync();
        }
        float o_acc[4][N_DN];
        attn_zero_acc4(o_acc);

        if (kt_start < kt_end) {
            if constexpr (USE_SC) {
                uint32_t qp = sc_ld(2u);
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, qp);
                if (lane == 0) sc_st(2u, qp ^ 1u);
            } else {
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(q_par));
                q_par ^= 1;
            }
            uint32_t q_reg[4][N_LOC_K];
            uint32_t sfq_reg[N_LOC_K];
            nvfp4_wide_load_a_reg_fast<DK_PAD>(q_reg, sfq_reg, sbase + OFF_Q_SQ, sbase + OFF_Q_SFQ, wm, wd, lane);
            attn_release_smem(sbase + OFF_MBAR + 8u);

            int l_buf = USE_SC ? static_cast<int>(sc_ld(3u) & 0xFFu) : buf;
            int l_cpar = USE_SC ? static_cast<int>(sc_ld(3u) >> 8) : c_par;
            for (int kt = kt_start; kt < (USE_SC ? static_cast<int>(sc_ld(4u)) : kt_end); ++kt) {
                ptx_mbar_wait_parity_acquire_cta(
                    sbase + OFF_MBAR + static_cast<uint32_t>(2 + l_buf) * 8u, static_cast<uint32_t>(l_cpar)
                );
                int k0 = kt * BK;
                int k1 = k0 + BK;
                int cur_sdoc = USE_SC ? static_cast<int>(sc_ld(7u)) : single_doc;
                int cur_ds   = USE_SC ? static_cast<int>(sc_ld(5u)) : cta_ds;
                int cur_de   = USE_SC ? static_cast<int>(sc_ld(6u)) : cta_de;
                int cur_q0   = USE_SC ? (r_mine & ~(BQ - 1)) : q0;
                bool is_full = (cur_sdoc != 0) && (k0 >= cur_ds) && (k1 <= cur_de) && (k1 <= T)
                            && (!causal || (k1 - 1) <= cur_q0)
                            && (window_size <= 0 || k0 >= (cur_q0 + BQ - 1) - window_size + 1);
                uint32_t stg_u = static_cast<uint32_t>(l_buf);

                float s_mine[2][8];
                {
                    float s_acc[4][8];
                    attn_zero_acc4(s_acc);
                    nvfp4_wide_gemm_areg_b_db<DK_PAD>(
                        s_acc, q_reg, sfq_reg,
                        sbase + OFF_SK + stg_u * SK_STG, sbase + OFF_SSFK + stg_u * SFK_STG,
                        wd, lane
                    );
                    nvfp4_wide_s_reduce_scatter_half(s_acc, s_mine, sbase, OFF_SRED, wm, wd, lane);
                }

                float blk_m[4];
                float mul_s = 1.0f;
                nvfp4_wide_fwd_score_half(
                    s_mine, blk_m, mul_s, is_full, k0, k_lo_mine, k_span_mine,
                    sm_scale_log2, sc_inv, cap_l2, has_sc, lt
                );
                float bmax_m = fmaxf(fmaxf(blk_m[0], blk_m[1]), fmaxf(blk_m[2], blk_m[3]));
                float m_new = fmaxf(m_mine, bmax_m);
                float rsc_m = 1.0f;
                if (m_new > m_mine) {
                    rsc_m = (m_mine > -1e20f) ? fast_ex2_f32(m_mine - m_new) : 0.0f;
                    l_mine *= rsc_m;
                    if constexpr (USE_QAT_RES) lp4_mine *= rsc_m;
                    m_mine = m_new;
                }
                bool skip_m = __all_sync(0xffffffffu, (bmax_m - m_mine) < -11.5f);
                uint32_t pa0_m = 0u, pa2_m = 0u, sfp_m = 0u, ra0_m = 0u, ra2_m = 0u;
                bool do_res_m = false;
                if (!skip_m) {
                    nvfp4_wide_fwd_quant_half<USE_QAT_RES>(
                        s_mine, blk_m, mul_s, m_mine, bmax_m, l_mine, lp4_mine,
                        pa0_m, pa2_m, sfp_m, do_res_m, ra0_m, ra2_m, lt
                    );
                }

                uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u, sfp_reg = 0u;
                uint32_t ra0 = 0u, ra1 = 0u, ra2 = 0u, ra3 = 0u, sfp_res = 0u;
                bool do_res_pair = false;
                if (nvfp4_wide_fwd_exchange_and_rescale<N_DN, USE_QAT_RES>(
                    o_acc, pa0_m, pa2_m, sfp_m, rsc_m, skip_m, do_res_m, ra0_m, ra2_m,
                    sbase, OFF_PEXCH, wm, wd, lane,
                    pa0, pa1, pa2, pa3, sfp_reg, do_res_pair, ra0, ra1, ra2, ra3, sfp_res
                )) {
                    uint32_t vt_stg = sbase + OFF_SVT   + stg_u * SVT_STG  + vt_swz0();
                    uint32_t sfvt_s = sbase + OFF_SSFVT + stg_u * SFVT_STG + sfv_off();
                    if constexpr (USE_QAT_RES && (DK_PAD == 576) && (DV_PAD == 512)) {
                        nvfp4_omma_dp_loop<N_DP, N_DN, 16 * 32, 32 * 4, false, true, false>(
                            o_acc, pa0, pa1, pa2, pa3, sfp_reg, vt_stg, sfvt_s,
                            do_res_pair, ra0, ra1, ra2, ra3, sfp_res
                        );
                    } else {
                        nvfp4_omma_dp_loop_db_sf<N_DP, N_DN, 16 * 32, 32 * 4, USE_QAT_RES>(
                            o_acc, pa0, pa1, pa2, pa3, sfp_reg, vt_stg, sfvt_s,
                            do_res_pair, ra0, ra1, ra2, ra3, sfp_res
                        );
                    }
                }
                attn_release_smem(sbase + OFF_MBAR + static_cast<uint32_t>(4 + l_buf) * 8u);
                if (++l_buf == N_STG) {
                    l_buf = 0;
                    l_cpar ^= 1;
                }
            }
            if constexpr (USE_SC) {
                if (lane == 0) sc_st(3u, static_cast<uint32_t>(l_buf) | (static_cast<uint32_t>(l_cpar) << 8));
            } else {
                buf = l_buf;
                c_par = l_cpar;
            }
        }

        int ep_hq = hq;
        int ep_q0 = q0;
        if constexpr (USE_SC) {
            uint32_t pk_ep = sc_ld(0u);
            ep_hq = static_cast<int>(pk_ep >> 16);
            ep_q0 = static_cast<int>(pk_ep & 0xFFFFu) * BQ;
        }
        int ep_r_hi = ep_q0 + q_row_off + g;
        int ep_r_mine = ep_r_hi + wd * 8;
        l_mine = attn_quad_sum_f32(l_mine);
        float denom_m = USE_QAT_RES ? attn_quad_sum_f32(lp4_mine) : l_mine;
        float inv_m = (denom_m > 1e-20f) ? (ATTN_PRESCALE_INV * attn_rcp_f32(denom_m)) : 0.0f;
        if (LSE_log2 != nullptr && lt == 0 && ep_r_mine < T) {
            float v_lse = (l_mine > 1e-20f) ? (m_mine + attn_lg2_f32(l_mine)) : 1e30f;
            st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(ep_r_mine) * H_q + ep_hq, v_lse);
        }
        if (lt == 0) {
            ptx_sts_u32(sbase + OFF_SRED + static_cast<uint32_t>(wid * 2048 + 1024 + g * 4), __float_as_uint(inv_m));
        }
        ptx_bar_sync(1 + wm, 64);
        float inv_p = __uint_as_float(
            ptx_lds_u32(sbase + OFF_SRED + static_cast<uint32_t>((wid ^ 1) * 2048 + 1024 + g * 4))
        );
        float inv_hi = (wd == 0) ? inv_m : inv_p;
        float inv_lo = (wd == 0) ? inv_p : inv_m;
        if constexpr (O_QMODE == 0) {
            nvfp4_stsm_store_bf16_pair_256<N_DN, true>(
                O_out, o_acc, inv_hi, inv_lo,
                sbase + OFF_SRED + static_cast<uint32_t>(wid * 2048),
                ep_q0 + q_row_off, T, H_q, ep_hq, dv_off, D_v, lane
            );
        } else {
            attn_emit_o_and_quant_row<DV_PAD, N_DN, 2, O_QMODE>(
                o_acc[0], o_acc[1], inv_hi, ep_r_hi, T, ep_hq, H_q, dv_off, D_v, wd,
                O_out, O_q, O_sf, O_sp, O_inv_d, K_pad_o, tm_o, lt
            );
            attn_emit_o_and_quant_row<DV_PAD, N_DN, 2, O_QMODE>(
                o_acc[2], o_acc[3], inv_lo, ep_r_hi + 8, T, ep_hq, H_q, dv_off, D_v, wd,
                O_out, O_q, O_sf, O_sp, O_inv_d, K_pad_o, tm_o, lt
            );
        }
        if constexpr (USE_SC) {
            int l_seq = static_cast<int>(sc_ld(1u));
            w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, l_seq);
            if (lane == 0) sc_st(1u, static_cast<uint32_t>(l_seq));
            ptx_bar_warp_sync();
        } else {
            w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
        }
    }
}

#define DEFINE_ATTN_WIDE_FWD(NAME, DKP, DVP, QAT, OQM) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const uint8_t* q, const uint8_t* sfq, const uint8_t* k, const uint8_t* sfk, \
    const uint8_t* vt, const uint8_t* sfvt, const __nv_bfloat16* sink, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse, \
    int T, int Hq, int Hk, int Dv, int causal, int win, float scale, float cap, \
    uint8_t* o_q, uint8_t* o_sf, const float* o_sp, const float* o_inv_d, int K_pad_o, int tm_o \
) { \
    attn_nvfp4_fwd_wide_impl<DKP, DVP, QAT, OQM>( \
        q, sfq, k, sfk, vt, sfvt, sink, ds, de, o, lse, T, Hq, Hk, Dv, causal, win, scale, cap, \
        o_q, o_sf, o_sp, o_inv_d, K_pad_o, tm_o \
    ); \
}
