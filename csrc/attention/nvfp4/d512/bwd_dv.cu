// SM121A (Blackwell GB10) Wide & Absorbed-MLA NVFP4 Backward dV (DK_PAD <= 576, DV_PAD <= 512).
// Half-Split Warp-Pair Reduce-Scatter + Double-Buffered LDSM/SF + Contiguous-512 LDS.128 SF
// + 2-Barrier/Step Fused P^T Exchange + STSM.16/256b/REDG Split-G Epilogue.
#include "attention/nvfp4/d512/wide_dkv_math.cuh"

template <int DK_PAD, int DV_PAD>
struct WideDvCfg {
    static constexpr int BK = 64;
    static constexpr int BQ = 64;
    static constexpr int N_STG = 2;
    static constexpr int N_COMP_W = 8;
    static constexpr int N_DV = DV_PAD >> 4;
    static constexpr int N_DP_V = N_DV >> 1;
    static constexpr int N_LOC_K = (DK_PAD + 127) / 128;

    static constexpr int SK_B      = BK * (DK_PAD >> 1);
    static constexpr int SSFK_B    = BK * (DK_PAD >> 4);
    static constexpr int K_TX_B    = SK_B + SSFK_B;
    static constexpr int SQ_STG    = BQ * (DK_PAD >> 1);
    static constexpr int SDOT_STG  = DV_PAD * 32;
    static constexpr int SFQ_STG   = BQ * (DK_PAD >> 4);
    static constexpr int SFDOT_STG = DV_PAD * 4;
    static constexpr int SLD_STG   = BQ * 8;
    static constexpr int QDO_TX_B  = SQ_STG + SDOT_STG + SFQ_STG + SFDOT_STG + SLD_STG;

    static constexpr int OFF_SQ     = 0;
    static constexpr int OFF_SDOT   = OFF_SQ     + N_STG * SQ_STG;
    static constexpr int OFF_SSFQ   = OFF_SDOT   + N_STG * SDOT_STG;
    static constexpr int OFF_SSFDOT = OFF_SSFQ   + N_STG * SFQ_STG;
    static constexpr int OFF_SLD    = OFF_SSFDOT + N_STG * SFDOT_STG;
    static constexpr int OFF_SRED   = OFF_SLD    + N_STG * SLD_STG;
    static constexpr int OFF_PEXCH  = OFF_SRED   + 16384;
    static constexpr int OFF_MBAR   = OFF_PEXCH  + 4096;
    static constexpr uint32_t OFF_STG_META = static_cast<uint32_t>(OFF_MBAR + 48);
    static constexpr uint32_t OFF_PROD     = OFF_STG_META + 48u;
    static constexpr uint32_t OFF_CLC      = static_cast<uint32_t>((OFF_PROD + 40u + 15u) & ~15u);
    static constexpr bool USE_SC = (DK_PAD >= 512 && DV_PAD == 512);
    static constexpr uint32_t OFF_CST      = OFF_CLC + ATTN_CLC_SMEM_BYTES;
    static_assert(K_TX_B <= OFF_SLD, "Wide dV K-load exceeds staging");
    static_assert((OFF_SRED & 127) == 0, "Wide dV OFF_SRED must be 128B aligned");
    static_assert(OFF_CST + (USE_SC ? 256u : 0u) <= 101376u, "Wide dV SMEM exceeded");
};

template <int DK_PAD, int DV_PAD>
static __device__ __forceinline__ void wide_dv_producer_loop(
    uint8_t* smem_raw, uint32_t sbase,
    const uint8_t* __restrict__ K_fp4,   const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ Q_fp4,   const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dOT_fp4, const uint8_t* __restrict__ SFdOT,
    const float2*  __restrict__ LD_ht,
    const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int T, int T_pad, int H_k, int causal, int window_size, int n_splits
) {
    using C = WideDvCfg<DK_PAD, DV_PAD>;
    auto p_ld = [&](uint32_t i) -> uint32_t {
        return ptx_lds_u32(sbase + C::OFF_PROD + i * 4u);
    };
    auto p_st = [&](uint32_t i, uint32_t v) {
        ptx_sts_u32(sbase + C::OFF_PROD + i * 4u, v);
    };
    auto stg_ld = [&](uint32_t i) -> int {
        return static_cast<int>(ptx_lds_u32(sbase + C::OFF_STG_META + i * 4u));
    };
    auto stg_st = [&](uint32_t i, int v) {
        ptx_sts_u32(sbase + C::OFF_STG_META + i * 4u, static_cast<uint32_t>(v));
    };
    if (ptx_elect_sync()) {
        #pragma unroll
        for (uint32_t i = 0u; i < 10u; ++i) p_st(i, 0u);
        attn_clc_producer_start(
            sbase + C::OFF_CLC, reinterpret_cast<int*>(smem_raw + C::OFF_CLC + 80u), static_cast<int>(blockIdx.x)
        );
    }
    ptx_bar_warp_sync();
    int w = static_cast<int>(blockIdx.x);
    while (w >= 0) {
        if (ptx_elect_sync()) {
            int n_qt = (T + C::BQ - 1) >> 6;
            uint32_t hg_g = static_cast<uint32_t>(stg_ld(8u));
            int kt, hk, qt_hi, g_beg, g_end, n_steps, single_doc, ds0, de0;
            nvfp4_wide_dkv_decode_split(
                w, n_splits, hg_g, n_qt, H_k, T, causal, window_size, doc_start, doc_end,
                kt, hk, qt_hi, g_beg, g_end, n_steps, single_doc, ds0, de0
            );
            p_st(6u, static_cast<uint32_t>(n_steps));
            if (n_steps > 0) {
                stg_st(6u, ds0);
                stg_st(7u, de0);
                stg_st(9u, static_cast<int>((static_cast<uint32_t>(g_end) << 16) | static_cast<uint32_t>(g_beg)));
                p_st(7u, (static_cast<uint32_t>(kt) << 16)
                       | (static_cast<uint32_t>(hk) << 1)
                       | static_cast<uint32_t>(single_doc & 1));
                p_st(9u, (static_cast<uint32_t>(qt_hi) << 16) | static_cast<uint32_t>(g_beg));
            }
        }
        ptx_bar_warp_sync();
        int n_steps = static_cast<int>(p_ld(6u));
        if (n_steps > 0) {
            if (ptx_elect_sync()) {
                uint32_t inf = p_ld(2u);
                uint32_t ep = p_ld(3u);
                nvfp4_prod_drain_stages<C::N_STG>(sbase, C::OFF_MBAR, inf, ep);
                p_st(2u, inf);
                p_st(3u, ep);
                uint32_t pmeta = p_ld(7u);
                int kt_l = static_cast<int>(pmeta >> 16);
                int hk_l = static_cast<int>((pmeta >> 1) & 0x7fffu);
                int n_qt_l = (T + C::BQ - 1) >> 6;
                uint64_t pol = ptx_createpolicy_l2_evict_first();
                int64_t kvid = static_cast<int64_t>(hk_l) * n_qt_l + kt_l;
                uint32_t mb0 = sbase + C::OFF_MBAR;
                ptx_mbar_arrive_expect_tx_release_cta(mb0, C::K_TX_B);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_SQ,           K_fp4 + kvid * C::SK_B,   C::SK_B,   mb0, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_SQ + C::SK_B, SFK   + kvid * C::SSFK_B, C::SSFK_B, mb0, pol);
                uint32_t kd = p_ld(1u);
                ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR + 8u, kd);
                p_st(1u, kd ^ 1u);
            }
            ptx_bar_warp_sync();
            if (p_ld(8u) == 0u) {
                ptx_pdl_wait();
                if (ptx_elect_sync()) p_st(8u, 1u);
                ptx_bar_warp_sync();
            }
            for (int step = 0; step < n_steps; ++step) {
                if (ptx_elect_sync()) {
                    int n_qt_l = (T + C::BQ - 1) >> 6;
                    int G_l = static_cast<int>(static_cast<uint32_t>(stg_ld(8u)) >> 16);
                    uint32_t qg = p_ld(9u);
                    int qt_cur = static_cast<int>(qg >> 16);
                    int gi_cur = static_cast<int>(qg & 0xFFFFu);
                    uint32_t ge_gb = static_cast<uint32_t>(stg_ld(9u));
                    int g_beg_l = static_cast<int>(ge_gb & 0xFFFFu);
                    int g_end_l = static_cast<int>(ge_gb >> 16);
                    int ngi = gi_cur + 1;
                    int nqt = qt_cur;
                    if (ngi == g_end_l) {
                        ngi = g_beg_l;
                        --nqt;
                    }
                    p_st(9u, (static_cast<uint32_t>(nqt) << 16) | static_cast<uint32_t>(ngi));
                    uint32_t p_st_cur = p_ld(0u);
                    uint32_t inf = p_ld(2u);
                    uint32_t ep = p_ld(3u);
                    uint32_t pmeta = p_ld(7u);
                    uint32_t bit = 1u << p_st_cur;
                    if (inf & bit) {
                        ptx_mbar_wait_parity_acquire_cta(
                            sbase + C::OFF_MBAR + (4u + p_st_cur) * 8u, (ep >> p_st_cur) & 1u
                        );
                        ep ^= bit;
                    }
                    p_st(0u, p_st_cur ^ 1u);
                    p_st(2u, inf | bit);
                    p_st(3u, ep);
                    int hq = static_cast<int>((pmeta >> 1) & 0x7fffu) * G_l + gi_cur;
                    int64_t qid = static_cast<int64_t>(hq) * n_qt_l + qt_cur;
                    uint32_t eb = static_cast<uint32_t>(do_exp_tile[qid]);
                    stg_st(4u + p_st_cur, static_cast<int>(eb));
                    uint32_t mb_f = sbase + C::OFF_MBAR + (2u + p_st_cur) * 8u;
                    if (eb != 0u) {
                        int k0_p = static_cast<int>(pmeta >> 16) * C::BK;
                        int q0_p = qt_cur * C::BQ;
                        int q1_p = q0_p + C::BQ;
                        int full_p = ((pmeta & 1u) != 0u) && (q0_p >= stg_ld(6u)) && (q1_p <= stg_ld(7u))
                                  && (q1_p <= T) && (k0_p + C::BK <= T)
                                  && (!causal || q0_p >= (k0_p + C::BK - 1))
                                  && (window_size <= 0 || ((q1_p - 1) - window_size + 1) <= k0_p);
                        stg_st(p_st_cur, qt_cur);
                        stg_st(2u + p_st_cur, full_p);
                        uint64_t pol = ptx_createpolicy_l2_evict_last();
                        ptx_mbar_arrive_expect_tx_release_cta(mb_f, C::QDO_TX_B);
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + C::OFF_SQ + p_st_cur * C::SQ_STG, Q_fp4 + qid * C::SQ_STG, C::SQ_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + C::OFF_SDOT + p_st_cur * C::SDOT_STG, dOT_fp4 + qid * C::SDOT_STG, C::SDOT_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + C::OFF_SSFQ + p_st_cur * C::SFQ_STG, SFQ + qid * C::SFQ_STG, C::SFQ_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + C::OFF_SSFDOT + p_st_cur * C::SFDOT_STG, SFdOT + qid * C::SFDOT_STG, C::SFDOT_STG, mb_f, pol
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + C::OFF_SLD + p_st_cur * C::SLD_STG,
                            LD_ht + static_cast<int64_t>(hq) * T_pad + q0_p, C::SLD_STG, mb_f, pol
                        );
                    } else {
                        ptx_mbar_arrive_expect_tx_release_cta(mb_f, 0u);
                    }
                }
                ptx_bar_warp_sync();
            }
        }
        {
            int seq_l = static_cast<int>(p_ld(4u));
            uint32_t pk = p_ld(5u);
            uint32_t cp0 = pk & 1u, cp1 = (pk >> 1) & 1u, dp0 = (pk >> 2) & 1u, dp1 = (pk >> 3) & 1u;
            w = attn_clc_producer_next(
                sbase + C::OFF_CLC, reinterpret_cast<int*>(smem_raw + C::OFF_CLC + 80u),
                seq_l, cp0, cp1, dp0, dp1
            );
            if (ptx_elect_sync()) {
                p_st(4u, static_cast<uint32_t>(seq_l));
                p_st(5u, cp0 | (cp1 << 1) | (dp0 << 2) | (dp1 << 3));
            }
            ptx_bar_warp_sync();
        }
    }
    if (p_ld(8u) == 0u) ptx_pdl_wait();
    if (ptx_elect_sync()) {
        uint32_t inf = p_ld(2u);
        uint32_t ep = p_ld(3u);
        nvfp4_prod_drain_stages<C::N_STG>(sbase, C::OFF_MBAR, inf, ep);
        p_st(2u, inf);
        p_st(3u, ep);
    }
    ptx_bar_warp_sync();
    ptx_pdl_launch_dependents();
}

template <int DK_PAD, int DV_PAD>
static __device__ __forceinline__ void wide_dv_consumer_loop(
    uint8_t* smem_raw, uint32_t sbase, int wid, int lane,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dV_out,
    int T, int H_k, int D_v, int causal, int window_size, float sm_scale, float softcap, int n_splits
) {
    using C = WideDvCfg<DK_PAD, DV_PAD>;
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + C::OFF_CLC + 80u);
    int n_qt = (T + C::BQ - 1) >> 6;
    int wm = wid >> 1;
    int wd = wid & 1;
    int g = lane >> 2;
    int lt = lane & 3;
    int dv_off = wd * (DV_PAD >> 1);
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    uint32_t dot_swz_reg = C::USE_SC ? 0u : static_cast<uint32_t>(swz_fp8<32>(dv_off + b_lrow, b_lcol));
    uint32_t sfdot_b_reg = C::USE_SC ? 0u : static_cast<uint32_t>((dv_off + lt * 8 + g) * 4);
    auto dot_swz_f = [&]() -> uint32_t {
        if constexpr (!C::USE_SC) return dot_swz_reg;
        int r = (lane & 7) + ((lane >> 4) & 1) * 8;
        int c = ((lane >> 3) & 1) << 4;
        return static_cast<uint32_t>(swz_fp8<32>(wd * (DV_PAD >> 1) + r, c));
    };
    auto sfdot_b_f = [&]() -> uint32_t {
        if constexpr (!C::USE_SC) return sfdot_b_reg;
        return static_cast<uint32_t>((wd * (DV_PAD >> 1) + lt * 8 + g) * 4);
    };
    auto sc_ld = [&](uint32_t idx) -> uint32_t {
        return ptx_lds_u32(sbase + C::OFF_CST + static_cast<uint32_t>(wid * 32) + idx * 4u);
    };
    auto sc_st = [&](uint32_t idx, uint32_t val) {
        ptx_sts_u32(sbase + C::OFF_CST + static_cast<uint32_t>(wid * 32) + idx * 4u, val);
    };
    auto ld_meta = [&](int idx) -> int {
        return static_cast<int>(ptx_lds_u32(sbase + C::OFF_STG_META + static_cast<uint32_t>(idx * 4)));
    };

    int buf = 0;
    int c_par = 0;
    int k_par = 0;
    int c_seq = 0;
    if constexpr (C::USE_SC) {
        if (lane == 0) {
            sc_st(1u, 0u);
            sc_st(2u, (sbase + C::OFF_SRED + static_cast<uint32_t>(wid * 2048)) & ~1u);
            sc_st(3u, 0u);
        }
        ptx_bar_warp_sync();
    }
    int w = attn_clc_consumer_next(sbase + C::OFF_CLC, clc_tid_ptr, c_seq);
    if constexpr (C::USE_SC) {
        if (lane == 0) sc_st(1u, static_cast<uint32_t>(c_seq));
        ptx_bar_warp_sync();
    }

    while (w >= 0) {
        uint32_t hg_g = static_cast<uint32_t>(ld_meta(8));
        int kt_cur, hk_cur, qt_hi_, gb_, ge_, n_steps, sd_, ds_, de_;
        nvfp4_wide_dkv_decode_split(
            w, n_splits, hg_g, n_qt, H_k, T, causal, window_size, doc_start, doc_end,
            kt_cur, hk_cur, qt_hi_, gb_, ge_, n_steps, sd_, ds_, de_
        );
        if constexpr (C::USE_SC) {
            if (lane == 0) {
                sc_st(0u, (static_cast<uint32_t>(hk_cur) << 16) | (static_cast<uint32_t>(kt_cur) & 0xFFFFu));
                sc_st(4u, static_cast<uint32_t>(n_steps));
            }
            ptx_bar_warp_sync();
        }

        float dv_acc[4][C::N_DV];
        attn_zero_acc4(dv_acc);
        int e_max = 0;

        if (n_steps > 0) {
            if constexpr (C::USE_SC) {
                uint32_t kp = sc_ld(2u);
                ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR, kp & 1u);
                if (lane == 0) sc_st(2u, kp ^ 1u);
                ptx_bar_warp_sync();
            } else {
                ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR, static_cast<uint32_t>(k_par));
                k_par ^= 1;
            }
            uint32_t k_reg[4][C::N_LOC_K];
            uint32_t sfk_reg[C::N_LOC_K];
            nvfp4_wide_load_a_reg_fast<DK_PAD>(
                k_reg, sfk_reg, sbase + C::OFF_SQ, sbase + C::OFF_SQ + C::SK_B, wm, wd, lane
            );
            attn_release_smem(sbase + C::OFF_MBAR + 8u);

            uint32_t l_bc = C::USE_SC ? sc_ld(3u) : ((static_cast<uint32_t>(c_par) << 1) | static_cast<uint32_t>(buf));
            for (int step = 0; step < (C::USE_SC ? static_cast<int>(sc_ld(4u)) : n_steps); ++step) {
                uint32_t stg_u = l_bc & 1u;
                uint32_t cp_u = (l_bc >> 1) & 1u;
                ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR + (2u + stg_u) * 8u, cp_u);
                uint32_t sld_base = sbase + C::OFF_SLD + stg_u * C::SLD_STG;
                int e_tile = ld_meta(4 + static_cast<int>(stg_u));

                if (e_tile > 0) {
                    bool is_full = (ld_meta(2 + static_cast<int>(stg_u)) != 0);
                    int qt_step = ld_meta(static_cast<int>(stg_u));
                    float log2_ratio = nvfp4_bwd_dkv_rescale_one<C::N_DV>(e_tile, e_max, dv_acc);
                    float st_acc[4][8];
                    attn_zero_acc4(st_acc);
                    nvfp4_wide_gemm_areg_b_db<DK_PAD>(
                        st_acc, k_reg, sfk_reg,
                        sbase + C::OFF_SQ + stg_u * C::SQ_STG, sbase + C::OFF_SSFQ + stg_u * C::SFQ_STG,
                        wd, lane
                    );
                    nvfp4_wide_dkv_s_reduce_scatter<1>(st_acc, sbase, C::OFF_SRED, wm, wd, lane);

                    int cur_kt = C::USE_SC ? static_cast<int>(sc_ld(0u) & 0xFFFFu) : kt_cur;
                    int rk_mine = cur_kt * C::BK + wm * 16 + wd * 8 + g;
                    uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u, sfp_reg = 0u;
                    bool pair_active = nvfp4_wide_dv_score_quant_exchange(
                        st_acc, log2_ratio, sld_base,
                        is_full, qt_step * C::BQ, rk_mine, T, causal, window_size,
                        sbase + C::OFF_STG_META + 24u, sbase + C::OFF_PROD + 28u, doc_start, doc_end,
                        sm_scale, softcap, sbase, C::OFF_PEXCH, wm, wd, lane,
                        pa0, pa1, pa2, pa3, sfp_reg
                    );
                    if (pair_active) {
                        uint32_t dot_stg = sbase + C::OFF_SDOT   + stg_u * C::SDOT_STG  + dot_swz_f();
                        uint32_t sfdot_s = sbase + C::OFF_SSFDOT + stg_u * C::SFDOT_STG + sfdot_b_f();
                        nvfp4_omma_dp_loop_db_sf<C::N_DP_V, C::N_DV, 16 * 32, 32 * 4, false>(
                            dv_acc, pa0, pa1, pa2, pa3, sfp_reg, dot_stg, sfdot_s
                        );
                    }
                }
                attn_release_smem(sbase + C::OFF_MBAR + (4u + stg_u) * 8u);
                l_bc = (l_bc + 1u) & 3u;
            }
            if constexpr (C::USE_SC) {
                if (lane == 0) sc_st(3u, l_bc);
                ptx_bar_warp_sync();
            } else {
                buf = static_cast<int>(l_bc & 1u);
                c_par = static_cast<int>((l_bc >> 1) & 1u);
            }
        }

        bool use_red = (n_splits > 1);
        if (!use_red || e_max > 0) {
            int ep_kt = kt_cur;
            int ep_hk = hk_cur;
            if constexpr (C::USE_SC) {
                uint32_t pk_ep = sc_ld(0u);
                ep_hk = static_cast<int>(pk_ep >> 16);
                ep_kt = static_cast<int>(pk_ep & 0xFFFFu);
            }
            float out_sc = ATTN_PRESCALE_INV * ((e_max > 0) ? __uint_as_float(static_cast<uint32_t>(e_max) << 23) : 0.0f);
            uint32_t s_ep_warp = C::USE_SC ? (sc_ld(2u) & ~1u) : (sbase + C::OFF_SRED + static_cast<uint32_t>(wid * 2048));
            nvfp4_wide_stsm_store_or_red_bf16_pair_256<C::N_DV, true>(
                dV_out, dv_acc, out_sc, out_sc, s_ep_warp,
                ep_kt * C::BK + wm * 16, T, H_k, ep_hk, wd * (DV_PAD >> 1), D_v, lane, use_red
            );
        }
        if constexpr (C::USE_SC) {
            int l_seq = static_cast<int>(sc_ld(1u));
            w = attn_clc_consumer_next(sbase + C::OFF_CLC, clc_tid_ptr, l_seq);
            if (lane == 0) sc_st(1u, static_cast<uint32_t>(l_seq));
            ptx_bar_warp_sync();
        } else {
            w = attn_clc_consumer_next(sbase + C::OFF_CLC, clc_tid_ptr, c_seq);
        }
    }
}

template <int DK_PAD, int DV_PAD>
static __device__ __forceinline__ void attn_nvfp4_bwd_dv_wide_impl(
    const uint8_t* __restrict__ K_fp4,   const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ Q_fp4,   const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dOT_fp4, const uint8_t* __restrict__ SFdOT,
    const float2*  __restrict__ LD_ht,
    const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dV_out,
    int T, int T_pad, int H_q, int H_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap, int n_splits
) {
    ptx_pragma_mma_throughput();
    using C = WideDvCfg<DK_PAD, DV_PAD>;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int tid = threadIdx.x;
    int wid = tid >> 5;

    if (tid == 0) {
        int n_t64 = (T + C::BQ - 1) >> 6;
        int G0 = H_q / H_k;
        int H_grp0 = nvfp4_calc_wide_l2_hgrp<C::BK, C::BQ, C::QDO_TX_B>(n_t64, n_t64, H_k, G0, causal, window_size);
        ptx_sts_u32(sbase + C::OFF_STG_META + 32u, (static_cast<uint32_t>(G0) << 16) | static_cast<uint32_t>(H_grp0));
    }
    nvfp4_init_stage_mbars<C::N_STG>(sbase, C::OFF_MBAR, C::OFF_CLC, C::N_COMP_W, tid);

    if (wid >= C::N_COMP_W) {
        ptx_setmaxnreg_dec<24>();
        if (wid == C::N_COMP_W) {
            wide_dv_producer_loop<DK_PAD, DV_PAD>(
                smem_raw, sbase, K_fp4, SFK, Q_fp4, SFQ, dOT_fp4, SFdOT,
                LD_ht, do_exp_tile, doc_start, doc_end, T, T_pad, H_k, causal, window_size, n_splits
            );
        }
        return;
    }

    ptx_setmaxnreg_inc<240>();
    wide_dv_consumer_loop<DK_PAD, DV_PAD>(
        smem_raw, sbase, wid, tid & 31, doc_start, doc_end, dV_out,
        T, H_k, D_v, causal, window_size, sm_scale, softcap, n_splits
    );
}

#define DEFINE_ATTN_WIDE_BWD_DV(NAME, DKP, DVP) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const uint8_t* k, const uint8_t* sfk, const uint8_t* q, const uint8_t* sfq, \
    const uint8_t* dot, const uint8_t* sfdot, const float2* ld_ht, const uint8_t* do_exp, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dv, \
    int T, int T_pad, int Hq, int Hk, int Dv, int causal, int win, float scale, float cap, int n_splits \
) { \
    attn_nvfp4_bwd_dv_wide_impl<DKP, DVP>( \
        k, sfk, q, sfq, dot, sfdot, ld_ht, do_exp, ds, de, dv, \
        T, T_pad, Hq, Hk, Dv, causal, win, scale, cap, n_splits \
    ); \
}

DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d320_v128, 320, 128)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d384_v128, 384, 128)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d448_v128, 448, 128)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d512_v128, 512, 128)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d576_v128, 576, 128)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d320_v256, 320, 256)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d384_v256, 384, 256)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d448_v256, 448, 256)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d512_v256, 512, 256)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d576_v256, 576, 256)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d512,      512, 512)
DEFINE_ATTN_WIDE_BWD_DV(mt_attn_nvfp4_bwd_dv_d576_v512, 576, 512)
