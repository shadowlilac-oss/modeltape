// SM121A (Blackwell GB10) Wide D_k<=256 & Asym (256, 128) NVFP4 Flex-Attention Backward dQ.
// BQ=128, BK=64, WARP_M=8, WARP_D=1, N_STG=2 (100,560 B for DV=256 / 84,176 B for DV=128 <= 99 KB).
// - Decoupled DV_PAD=128: 2x less V/dO TMA, 2x less dO@V^T MMA (N_LOC_V=2), +16 KB L1 cache
// - Producer pre-issues kt=ks KV before q_done wait + producer-exit PREEXIT (0 consumer bar.sync)
// - Continuous double-buffered S & dP A+B LDSM + LDS.128 SF preload + double-buffered SF dQ DP loop
// - <=16 MB L2 causal-LPT scheduler, hoisted 1-cmp mask + warp diagonal skip, early-skip p_bf16 + folded scale
// - Reuses OFF_SPTL for warp-private 1 KB STSM.16.x4 + STG.E.NA.EFL2.256 epilogue (0 extra SMEM)
#include "attention/nvfp4/nvfp4_bwd_common.cuh"
#include "attention/nvfp4/nvfp4_midwide.cuh"

template <int DV_PAD>
__device__ __forceinline__ void attn_nvfp4_bwd_dq_d256_opt_impl(
    const uint8_t* __restrict__ Q_fp4,  const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp4, const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ K_fp4,  const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp4,  const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ KT_fp4, const uint8_t* __restrict__ SFKT,
    float2*        __restrict__ LD_ht,
    const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    int T, int T_pad, int H_q, int H_k, int D_k,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 128;
    constexpr int BK = 64;
    constexpr int N_STG = 2;
    constexpr int N_COMP_W = 8;
    constexpr int N_LOC_V = DV_PAD / 64;
    constexpr int SQ64_B = 64 * 128;
    constexpr int SDO64_B = 64 * (DV_PAD / 2);
    constexpr int SSFQ64_B = 64 * 16;
    constexpr int SK_STG = BK * 128;
    constexpr int SV_STG = BK * (DV_PAD / 2);
    constexpr int SKT_STG = 256 * 32;
    constexpr int SFK_STG = BK * 16;
    constexpr int SFV_STG = BK * 16;
    constexpr int SFKT_STG = 256 * 4;
    constexpr int KV_TX_B = SK_STG + SV_STG + SKT_STG + SFK_STG + SFV_STG + SFKT_STG;

    constexpr int OFF_Q_SQ   = 0;
    constexpr int OFF_Q_SDO  = OFF_Q_SQ   + 2 * SQ64_B;
    constexpr int OFF_Q_SFQ  = OFF_Q_SDO  + 2 * SDO64_B;
    constexpr int OFF_Q_SFDO = OFF_Q_SFQ  + 2 * SSFQ64_B;

    constexpr int OFF_SK    = OFF_Q_SFDO  + 2 * SSFQ64_B;
    constexpr int OFF_SV    = OFF_SK      + N_STG * SK_STG;
    constexpr int OFF_SKT   = OFF_SV      + N_STG * SV_STG;
    constexpr int OFF_SSFK  = OFF_SKT     + N_STG * SKT_STG;
    constexpr int OFF_SSFV  = OFF_SSFK    + N_STG * SFK_STG;
    constexpr int OFF_SSFKT = OFF_SSFV    + N_STG * SFV_STG;
    constexpr int OFF_SPTL  = OFF_SSFKT   + N_STG * SFKT_STG;
    constexpr int OFF_MBAR  = OFF_SPTL    + 8 * 8 * 32 * 4;
    constexpr uint32_t OFF_PROD = static_cast<uint32_t>(OFF_MBAR + 16 + N_STG * 16);
    constexpr uint32_t OFF_CLC  = static_cast<uint32_t>((OFF_PROD + 32u + 15u) & ~15u);
    static_assert(OFF_CLC + ATTN_CLC_SMEM_BYTES <= 101376, "D256 dQ SMEM exceeded");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_qt = (T + BQ - 1) >> 7;
    int n_kt = (T + BK - 1) >> 6;
    int G = H_q / H_k;

    if (tid == 0) {
        reinterpret_cast<uint32_t*>(smem_raw + OFF_PROD)[7] = static_cast<uint32_t>(
            nvfp4_calc_l2_shk<BQ, BK, KV_TX_B, true>(n_qt, n_kt, H_k, G, causal, window_size)
        );
    }
    nvfp4_init_stage_mbars<N_STG>(sbase, OFF_MBAR, OFF_CLC, N_COMP_W, tid);

    if (wid >= N_COMP_W) {
        ptx_setmaxnreg_dec<24>();
        if (wid == N_COMP_W) {
            uint32_t* sP = reinterpret_cast<uint32_t*>(smem_raw + OFF_PROD);
            // sP[0]=p_st, sP[1]=q_dpar|(q_in_use<<1), sP[2]=inf_mask, sP[3]=ep_mask, sP[4..6]=CLC, sP[7]=S_hk
            if (ptx_elect_sync()) {
                #pragma unroll
                for (int i = 0; i < 7; ++i) sP[i] = 0u;
                attn_clc_producer_start(sbase + OFF_CLC, clc_tid_ptr, static_cast<int>(blockIdx.x));
            }
            ptx_bar_warp_sync();
            ptx_pdl_wait();
            auto issue_kv_stage = [&](int64_t kvid) {
                uint32_t p_st = sP[0];
                uint32_t inf = sP[2];
                uint32_t ep = sP[3];
                uint32_t bit = 1u << p_st;
                if (inf & bit) {
                    ptx_mbar_wait_parity_acquire_cta(
                        sbase + OFF_MBAR + (2u + N_STG + p_st) * 8u, (ep >> p_st) & 1u
                    );
                    ep ^= bit;
                }
                sP[0] = p_st ^ 1u;
                sP[2] = inf | bit;
                sP[3] = ep;
                uint64_t pol = ptx_createpolicy_l2_evict_last();
                uint32_t mb_f = sbase + OFF_MBAR + (2u + p_st) * 8u;
                ptx_mbar_arrive_expect_tx_release_cta(mb_f, KV_TX_B);
                ptx_cp_async_bulk_g2s_oob_hint(
                    sbase + OFF_SK + p_st * SK_STG, K_fp4 + kvid * SK_STG, SK_STG, mb_f, pol
                );
                ptx_cp_async_bulk_g2s_oob_hint(
                    sbase + OFF_SV + p_st * SV_STG, V_fp4 + kvid * SK_STG, SV_STG, mb_f, pol
                );
                ptx_cp_async_bulk_g2s_oob_hint(
                    sbase + OFF_SKT + p_st * SKT_STG, KT_fp4 + kvid * SKT_STG, SKT_STG, mb_f, pol
                );
                ptx_cp_async_bulk_g2s_oob_hint(
                    sbase + OFF_SSFK + p_st * SFK_STG, SFK + kvid * SFK_STG, SFK_STG, mb_f, pol
                );
                ptx_cp_async_bulk_g2s_oob_hint(
                    sbase + OFF_SSFV + p_st * SFV_STG, SFV + kvid * SFV_STG, SFV_STG, mb_f, pol
                );
                ptx_cp_async_bulk_g2s_oob_hint(
                    sbase + OFF_SSFKT + p_st * SFKT_STG, SFKT + kvid * SFKT_STG, SFKT_STG, mb_f, pol
                );
            };
            int w = static_cast<int>(blockIdx.x);
            while (w >= 0) {
                int qt, hq, hk, ks, ke, sd_, ds_, de_;
                int s_hk = static_cast<int>(ptx_lds_u32(sbase + OFF_PROD + 28u));
                nvfp4_decode_q_tile_l2_shk<BQ, BK>(
                    w, s_hk, n_qt, n_kt, H_k, G, T, causal, window_size, doc_start, doc_end,
                    qt, hq, hk, ks, ke, sd_, ds_, de_
                );
                if (ks < ke) {
                    int64_t kv_hb = static_cast<int64_t>(hk) * n_kt;
                    if (ptx_elect_sync()) {
                        // Pre-issue first KV stage into free alternate slot BEFORE waiting on q_done!
                        issue_kv_stage(kv_hb + ks);
                        uint32_t qst = sP[1];
                        if (qst & 2u) {
                            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, qst & 1u);
                            qst ^= 1u;
                        }
                        sP[1] = qst | 2u;
                        uint64_t pol = ptx_createpolicy_l2_evict_first();
                        int qt0 = qt * 2;
                        bool has_hi = (qt0 + 1 < n_kt);
                        int64_t qid0 = static_cast<int64_t>(hq) * n_kt + qt0;
                        uint32_t mb0 = sbase + OFF_MBAR;
                        uint32_t q_b  = has_hi ? (2u * SQ64_B)   : static_cast<uint32_t>(SQ64_B);
                        uint32_t do_b = has_hi ? (2u * SDO64_B)  : static_cast<uint32_t>(SDO64_B);
                        uint32_t sf_b = has_hi ? (2u * SSFQ64_B) : static_cast<uint32_t>(SSFQ64_B);
                        ptx_mbar_arrive_expect_tx_release_cta(mb0, q_b + do_b + 2u * sf_b);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_Q_SQ, Q_fp4 + qid0 * SQ64_B, q_b, mb0, pol);
                        if constexpr (DV_PAD == 128) {
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_Q_SDO, dO_fp4 + qid0 * SQ64_B, SDO64_B, mb0, pol);
                            if (has_hi) {
                                ptx_cp_async_bulk_g2s_oob_hint(
                                    sbase + OFF_Q_SDO + SDO64_B, dO_fp4 + (qid0 + 1) * SQ64_B, SDO64_B, mb0, pol
                                );
                            }
                        } else {
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_Q_SDO, dO_fp4 + qid0 * SQ64_B, do_b, mb0, pol);
                        }
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_Q_SFQ,  SFQ  + qid0 * SSFQ64_B, sf_b, mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_Q_SFDO, SFdO + qid0 * SSFQ64_B, sf_b, mb0, pol);
                    }
                    ptx_bar_warp_sync();

                    for (int kt = ks + 1; kt < ke; ++kt) {
                        if (ptx_elect_sync()) {
                            issue_kv_stage(kv_hb + kt);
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
    int sub = wid >> 2;
    int wm_sub = wid & 3;
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int q_row_off = wid * 16;
    int q_row_sub = wm_sub * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    auto q_swz_f = [&]() -> uint32_t {
        return static_cast<uint32_t>(swz_strip64(q_row_sub + (lane & 15), (((lane >> 4) & 1) << 4), 64));
    };
    auto sfq_s_f = [&]() -> uint32_t {
        return sbase + OFF_Q_SFQ + static_cast<uint32_t>(sub * SSFQ64_B + (q_row_sub + g + 8 * t0) * 16);
    };
    auto swz_b_f = [&]() -> uint32_t { return static_cast<uint32_t>(swz_strip64(b_lrow, b_lcol, BK)); };
    auto swz32b_f = [&]() -> uint32_t { return static_cast<uint32_t>(swz_fp8<32>(b_lrow, b_lcol)); };
    auto sf16_b_f = [&]() -> uint32_t { return static_cast<uint32_t>((lt * 8 + g) * 16); };
    auto sf4_b_f = [&]() -> uint32_t { return static_cast<uint32_t>((lt * 8 + g) * 4); };
    uint32_t sptl_base = sbase + OFF_SPTL + static_cast<uint32_t>((wid * 8 * 32 + lane) * 4);

    int buf = 0;
    int c_par = 0;
    int q_par = 0;
    int c_seq = 0;
    int w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    ptx_pdl_wait();

    while (w >= 0) {
        int qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de;
        int s_hk = static_cast<int>(ptx_lds_u32(sbase + OFF_PROD + 28u));
        nvfp4_decode_q_tile_l2_shk<BQ, BK>(
            w, s_hk, n_qt, n_kt, H_k, G, T, causal, window_size, doc_start, doc_end,
            qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de
        );
        int q0 = qt * BQ;
        int r_hi = q0 + q_row_off + g;
        int r_lo = r_hi + 8;

        float2 ld_hi = (r_hi < T) ? LD_ht[static_cast<int64_t>(hq) * T_pad + r_hi] : make_float2(1e30f, 0.0f);
        float2 ld_lo = (r_lo < T) ? LD_ht[static_cast<int64_t>(hq) * T_pad + r_lo] : make_float2(1e30f, 0.0f);
        float L_hi = ld_hi.x;
        float D_hi = ld_hi.y;
        float L_lo = ld_lo.x;
        float D_lo = ld_lo.y;
        float d_sc_hi = 0.0f;
        float d_sc_lo = 0.0f;
        float dq_acc[4][32];
        attn_zero_acc4(dq_acc);

        if (kt_start < kt_end) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(q_par));
            q_par ^= 1;

            for (int kt = kt_start; kt < kt_end; ++kt) {
                ptx_mbar_wait_parity_acquire_cta(
                    sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par)
                );
                int k0 = kt * BK;
                int k1 = k0 + BK;
                bool is_full = (single_doc != 0) && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                            && (!causal || (k1 - 1) <= q0)
                            && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);
                if (nvfp4_kc_warp_live_ondemand(
                    is_full, k0, r_hi, r_lo, T, causal, window_size, single_doc, cta_ds, cta_de, doc_start, doc_end
                )) {
                    uint32_t stg_u = static_cast<uint32_t>(buf);
                    float s_acc[4][8];
                    attn_zero_acc4(s_acc);
                    nvfp4_omma_ab_loc_db<4>(
                        s_acc,
                        sbase + OFF_Q_SQ + static_cast<uint32_t>(sub * SQ64_B) + q_swz_f(),
                        sfq_s_f(),
                        sbase + OFF_SK + stg_u * SK_STG + swz_b_f(),
                        sbase + OFF_SSFK + stg_u * SFK_STG + sf16_b_f()
                    );

                    int k_lo_hi = 0, k_lo_lo = 0;
                    uint32_t k_span_hi = 0u, k_span_lo = 0u;
                    if (!is_full) {
                        nvfp4_hoist_q_bounds(r_hi, T, causal, window_size, single_doc, cta_ds, cta_de, doc_start, doc_end, k_lo_hi, k_span_hi);
                        nvfp4_hoist_q_bounds(r_lo, T, causal, window_size, single_doc, cta_ds, cta_de, doc_start, doc_end, k_lo_lo, k_span_lo);
                    }
                    bool has_sc = (softcap > 0.0f);
                    float cap_l2 = softcap * LOG2E_F;
                    float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
                    uint32_t p_bf16_h[8];
                    bool active = nvfp4_dq_scores_to_pbf16_hybrid(
                        s_acc, p_bf16_h, sptl_base, L_hi, L_lo,
                        is_full, k0, k_lo_hi, k_span_hi, k_lo_lo, k_span_lo,
                        sm_scale * LOG2E_F, sc_inv, cap_l2, has_sc, lt
                    );

                    if (active) {
                        attn_zero_acc4(s_acc);
                        nvfp4_omma_ab_loc_db<N_LOC_V>(
                            s_acc,
                            sbase + OFF_Q_SDO + static_cast<uint32_t>(sub * SDO64_B) + q_swz_f(),
                            sfq_s_f() + static_cast<uint32_t>(OFF_Q_SFDO - OFF_Q_SFQ),
                            sbase + OFF_SV + stg_u * SV_STG + swz_b_f(),
                            sbase + OFF_SSFV + stg_u * SFV_STG + sf16_b_f()
                        );

                        uint32_t da0 = 0u, da1 = 0u, da2 = 0u, da3 = 0u, sfds_reg = 0u;
                        float sm_scale_pre = sm_scale * 128.0f;
                        float inv_cl2 = has_sc ? attn_rcp_f32(cap_l2) : 0.0f;
                        nvfp4_dq_quant_ds_hybrid(
                            s_acc, p_bf16_h, sptl_base,
                            L_hi, L_lo, D_hi, D_lo, sm_scale_pre, sm_scale_pre * (1.0f / 6.0f), inv_cl2, has_sc,
                            d_sc_hi, d_sc_lo, da0, da1, da2, da3, sfds_reg, lt, t0
                        );

                        uint32_t kt_stg = sbase + OFF_SKT   + stg_u * SKT_STG  + swz32b_f();
                        uint32_t sfkt_s = sbase + OFF_SSFKT + stg_u * SFKT_STG + sf4_b_f();
                        nvfp4_omma_dp_loop_db_sf<16, 32, 16 * 32, 32 * 4, false>(
                            dq_acc, da0, da1, da2, da3, sfds_reg, kt_stg, sfkt_s
                        );
                    }
                }
                attn_release_smem(sbase + OFF_MBAR + static_cast<uint32_t>(2 + N_STG + buf) * 8u);
                if (++buf == N_STG) {
                    buf = 0;
                    c_par ^= 1;
                }
            }
            attn_release_smem(sbase + OFF_MBAR + 8u);
        }

        d_sc_hi = attn_quad_sum_f32(d_sc_hi);
        d_sc_lo = attn_quad_sum_f32(d_sc_lo);
        if (lt == 0) {
            if (r_hi < T) LD_ht[static_cast<int64_t>(hq) * T_pad + r_hi].y = d_sc_hi;
            if (r_lo < T) LD_ht[static_cast<int64_t>(hq) * T_pad + r_lo].y = d_sc_lo;
        }
        int qt_sub = qt * 2 + sub;
        uint8_t eb = (qt_sub < n_kt) ? do_exp_tile[static_cast<int64_t>(hq) * n_kt + qt_sub] : 0u;
        float out_sc = ATTN_PRESCALE_INV * ((eb != 0u) ? __uint_as_float(static_cast<uint32_t>(eb) << 23) : 0.0f);
        uint32_t s_ep_warp = sbase + OFF_SPTL + static_cast<uint32_t>(wid * 1024);
        nvfp4_stsm_store_bf16_pair_256<32, true>(
            dQ_out, dq_acc, out_sc, out_sc, s_ep_warp, q0 + q_row_off, T, H_q, hq, 0, D_k, lane
        );
        w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    }
}

#define DEFINE_ATTN_D256_BWD_DQ(NAME, DVP) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const uint8_t* q, const uint8_t* sfq, const uint8_t* d_o, const uint8_t* sfdo, \
    const uint8_t* k, const uint8_t* sfk, const uint8_t* v, const uint8_t* sfv, \
    const uint8_t* kt, const uint8_t* sfkt, float2* ld_ht, const uint8_t* do_exp, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dq, \
    int T, int T_pad, int Hq, int Hk, int Dk, int causal, int win, float scale, float cap \
) { \
    attn_nvfp4_bwd_dq_d256_opt_impl<DVP>( \
        q, sfq, d_o, sfdo, k, sfk, v, sfv, kt, sfkt, ld_ht, do_exp, ds, de, dq, \
        T, T_pad, Hq, Hk, Dk, causal, win, scale, cap \
    ); \
}

DEFINE_ATTN_D256_BWD_DQ(mt_attn_nvfp4_bwd_dq_d256,      256)
DEFINE_ATTN_D256_BWD_DQ(mt_attn_nvfp4_bwd_dq_d256_v128, 128)
