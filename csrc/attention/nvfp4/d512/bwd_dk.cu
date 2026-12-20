// SM121A (Blackwell GB10) Wide & Absorbed-MLA NVFP4 Backward dK (DK_PAD <= 576, DV_PAD <= 512).
// Half-Split Warp-Pair Reduce-Scatter + Double-Buffered LDSM/SF + Contiguous-512 LDS.128 SF
// + Quad-Distributed Single MUFU.RCP Scale Encode + SHARE_Q_QT(576x512) + STSM.16/256b/REDG Split-G Epilogue.
#include "attention/nvfp4/d512/wide_dkv_math.cuh"

template <int DK_PAD, int DV_PAD>
struct WideDkCfg {
    static constexpr int BK = 64;
    static constexpr int BQ = 64;
    static constexpr int N_COMP_W = 8;
    static constexpr int N_DK = DK_PAD >> 4;
    static constexpr int N_DP_K = N_DK >> 1;
    static constexpr int N_LOC_K = (DK_PAD + 127) / 128;

    static constexpr int K_DATA_B = BK * (DK_PAD >> 1);
    static constexpr int K_SF_B   = BK * (DK_PAD >> 4);
    static constexpr int K_SLOT_B = K_DATA_B + K_SF_B;
    static constexpr int V_DATA_B = BK * (DV_PAD >> 1);
    static constexpr int V_SF_B   = BK * (DV_PAD >> 4);
    static constexpr int V_SLOT_B = V_DATA_B + V_SF_B;
    static constexpr int KV_TX_B  = K_SLOT_B + V_SLOT_B;
    static constexpr int SLD_STG  = BQ * 8;
    static constexpr int Q_STEP_B = 2 * K_SLOT_B + V_SLOT_B + SLD_STG;

    static constexpr bool K_IN_SMEM = (DK_PAD == 576);
    static constexpr bool SHARE_Q_QT = (DK_PAD == 576 && DV_PAD == 512);
    static constexpr bool P_BF16 = true;
    static constexpr int SRED_PASSES = (DK_PAD == 576 && DV_PAD == 256) ? 2 : 1;
    static constexpr int SRED_B = 16384 / SRED_PASSES;
    static constexpr int K_KEEP = K_IN_SMEM ? 1 : N_LOC_K;
    static constexpr int KST_B = (K_IN_SMEM && !SHARE_Q_QT) ? K_SLOT_B : 0;

    static constexpr int OFF_RING0 = 0;
    static constexpr int OFF_RING1 = OFF_RING0 + K_SLOT_B;
    static constexpr int OFF_RING2 = OFF_RING1 + V_SLOT_B;
    static constexpr int OFF_V     = OFF_RING2 + K_SLOT_B;
    static constexpr int OFF_SFV   = OFF_V     + V_DATA_B;
    static constexpr int OFF_SLD   = OFF_SFV   + V_SF_B;
    static constexpr int OFF_SRED  = OFF_SLD   + 2 * SLD_STG;
    static constexpr int OFF_EXCH  = OFF_SRED  + SRED_B;
    static constexpr int OFF_ACT   = OFF_EXCH  + 4096;
    static constexpr int OFF_MBAR  = OFF_ACT   + 32;
    static constexpr uint32_t OFF_STG_META = static_cast<uint32_t>(OFF_MBAR + 64);
    static constexpr uint32_t OFF_PROD     = OFF_STG_META + 48u;
    static constexpr uint32_t OFF_CLC      = static_cast<uint32_t>((OFF_PROD + 48u + 15u) & ~15u);
    static constexpr bool USE_SC = (DK_PAD >= 384);
    static constexpr uint32_t OFF_CST      = OFF_CLC + ATTN_CLC_SMEM_BYTES;
    static constexpr uint32_t OFF_KST_RAW  = OFF_CST + (USE_SC ? 256u : 0u);
    static constexpr uint32_t OFF_KST      = (KST_B > 0) ? ((OFF_KST_RAW + 127u) & ~127u) : OFF_KST_RAW;
    static constexpr uint32_t OFF_K_RES    = SHARE_Q_QT ? static_cast<uint32_t>(OFF_RING2) : OFF_KST;
    static constexpr uint32_t OFF_K_DST    = K_IN_SMEM ? OFF_K_RES : static_cast<uint32_t>(OFF_RING0);
    static constexpr uint32_t OFF_QT_SLOT  = SHARE_Q_QT ? static_cast<uint32_t>(OFF_RING0) : static_cast<uint32_t>(OFF_RING2);
    static_assert((OFF_V & 127) == 0 && (OFF_SRED & 127) == 0, "Wide dK align");
    static_assert(KST_B == 0 || (OFF_KST & 127u) == 0u, "Wide dK OFF_KST align");
    static_assert(OFF_KST + static_cast<uint32_t>(KST_B) <= 101376u, "Wide dK SMEM exceeded");
};

template <int DK_PAD, int DV_PAD>
static __device__ __forceinline__ void wide_dk_producer_loop(
    uint8_t* smem_raw, uint32_t sbase,
    const uint8_t* __restrict__ K_fp4,  const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp4,  const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ Q_fp4,  const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp4, const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ QT_fp4, const uint8_t* __restrict__ SFQT,
    const float2*  __restrict__ LD_ht,
    const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int T, int T_pad, int H_k, int causal, int window_size, int n_splits
) {
    using C = WideDkCfg<DK_PAD, DV_PAD>;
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
        for (uint32_t i = 0u; i < 11u; ++i) p_st(i, 0u);
        attn_clc_producer_start(
            sbase + C::OFF_CLC, reinterpret_cast<int*>(smem_raw + C::OFF_CLC + 80u), static_cast<int>(blockIdx.x)
        );
    }
    ptx_bar_warp_sync();
    auto issue_slot = [&](
        uint32_t s, uint32_t wait_s, uint32_t dst_off, uint32_t data_b, uint32_t sf_b,
        const uint8_t* data_p, const uint8_t* sf_p
    ) {
        if (ptx_elect_sync()) {
            uint32_t inf = p_ld(2u);
            uint32_t ep = p_ld(3u);
            uint32_t wbit = 1u << wait_s;
            if (inf & wbit) {
                ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR + (5u + wait_s) * 8u, (ep >> wait_s) & 1u);
                inf &= ~wbit;
                ep ^= wbit;
            }
            p_st(2u, inf | (1u << s));
            p_st(3u, ep);
            uint32_t mb_f = sbase + C::OFF_MBAR + (2u + s) * 8u;
            if (p_ld(10u) != 0u) {
                int64_t qid = static_cast<int64_t>(p_ld(9u));
                uint64_t pol = ptx_createpolicy_l2_evict_last();
                uint32_t dst = sbase + dst_off;
                ptx_mbar_arrive_expect_tx_release_cta(mb_f, data_b + sf_b);
                ptx_cp_async_bulk_g2s_oob_hint(dst,          data_p + qid * data_b, data_b, mb_f, pol);
                ptx_cp_async_bulk_g2s_oob_hint(dst + data_b, sf_p   + qid * sf_b,   sf_b,   mb_f, pol);
            } else {
                ptx_mbar_arrive_expect_tx_release_cta(mb_f, 0u);
            }
        }
        ptx_bar_warp_sync();
    };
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
                p_st(8u, (static_cast<uint32_t>(qt_hi) << 16) | static_cast<uint32_t>(g_beg));
            }
        }
        ptx_bar_warp_sync();
        int n_steps = static_cast<int>(p_ld(6u));
        if (n_steps > 0) {
            if (ptx_elect_sync()) {
                uint32_t inf = p_ld(2u);
                uint32_t ep = p_ld(3u);
                nvfp4_prod_drain_stages<3>(sbase, C::OFF_MBAR, inf, ep);
                p_st(2u, inf);
                p_st(3u, ep);
                uint32_t pmeta = p_ld(7u);
                int kt_l = static_cast<int>(pmeta >> 16);
                int hk_l = static_cast<int>((pmeta >> 1) & 0x7fffu);
                int n_qt_l = (T + C::BQ - 1) >> 6;
                uint64_t pol = ptx_createpolicy_l2_evict_last();
                int64_t kvid = static_cast<int64_t>(hk_l) * n_qt_l + kt_l;
                uint32_t mb0 = sbase + C::OFF_MBAR;
                ptx_mbar_arrive_expect_tx_release_cta(mb0, C::KV_TX_B);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_K_DST,               K_fp4 + kvid * C::K_DATA_B, C::K_DATA_B, mb0, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_K_DST + C::K_DATA_B, SFK   + kvid * C::K_SF_B,   C::K_SF_B,   mb0, pol);
                pol = ptx_createpolicy_l2_evict_first();
                ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_V,                   V_fp4 + kvid * C::V_DATA_B, C::V_DATA_B, mb0, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_SFV,                 SFV   + kvid * C::V_SF_B,   C::V_SF_B,   mb0, pol);
                if constexpr (!C::K_IN_SMEM) {
                    uint32_t kd = p_ld(1u);
                    ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR + 8u, kd);
                    p_st(1u, kd ^ 1u);
                }
            }
            ptx_bar_warp_sync();
            if (p_ld(0u) == 0u) {
                ptx_pdl_wait();
                if (ptx_elect_sync()) p_st(0u, 1u);
                ptx_bar_warp_sync();
            }
            for (int step = 0; step < n_steps; ++step) {
                if (ptx_elect_sync()) {
                    int n_qt_l = (T + C::BQ - 1) >> 6;
                    int G_l = static_cast<int>(static_cast<uint32_t>(stg_ld(8u)) >> 16);
                    uint32_t qg = p_ld(8u);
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
                    p_st(8u, (static_cast<uint32_t>(nqt) << 16) | static_cast<uint32_t>(ngi));
                    uint32_t pmeta = p_ld(7u);
                    int hq = static_cast<int>((pmeta >> 1) & 0x7fffu) * G_l + gi_cur;
                    int64_t qid = static_cast<int64_t>(hq) * n_qt_l + qt_cur;
                    uint32_t eb = static_cast<uint32_t>(do_exp_tile[qid]);
                    p_st(9u, static_cast<uint32_t>(qid));
                    p_st(10u, eb);
                    uint32_t inf = p_ld(2u);
                    uint32_t ep = p_ld(3u);
                    constexpr uint32_t W0_S = C::SHARE_Q_QT ? 2u : 0u;
                    constexpr uint32_t W0_BIT = 1u << W0_S;
                    if (inf & W0_BIT) {
                        ptx_mbar_wait_parity_acquire_cta(
                            sbase + C::OFF_MBAR + (5u + W0_S) * 8u, (ep >> W0_S) & 1u
                        );
                        inf &= ~W0_BIT;
                        ep ^= W0_BIT;
                    }
                    p_st(2u, inf | 1u);
                    p_st(3u, ep);
                    uint32_t ld_sl = static_cast<uint32_t>(step & 1);
                    stg_st(4u + ld_sl, static_cast<int>(eb));
                    uint32_t mb_f0 = sbase + C::OFF_MBAR + 16u;
                    if (eb != 0u) {
                        int k0_p = static_cast<int>(pmeta >> 16) * C::BK;
                        int q0_p = qt_cur * C::BQ;
                        int q1_p = q0_p + C::BQ;
                        int full_p = ((pmeta & 1u) != 0u) && (q0_p >= stg_ld(6u)) && (q1_p <= stg_ld(7u))
                                  && (q1_p <= T) && (k0_p + C::BK <= T)
                                  && (!causal || q0_p >= (k0_p + C::BK - 1))
                                  && (window_size <= 0 || ((q1_p - 1) - window_size + 1) <= k0_p);
                        stg_st(ld_sl, qt_cur);
                        stg_st(2u + ld_sl, full_p);
                        uint64_t pol = ptx_createpolicy_l2_evict_last();
                        ptx_mbar_arrive_expect_tx_release_cta(mb_f0, C::K_SLOT_B + C::SLD_STG);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_RING0,               Q_fp4 + qid * C::K_DATA_B, C::K_DATA_B, mb_f0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_RING0 + C::K_DATA_B, SFQ   + qid * C::K_SF_B,   C::K_SF_B,   mb_f0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sbase + C::OFF_SLD + ld_sl * C::SLD_STG,
                            LD_ht + static_cast<int64_t>(hq) * T_pad + q0_p, C::SLD_STG, mb_f0, pol
                        );
                    } else {
                        ptx_mbar_arrive_expect_tx_release_cta(mb_f0, 0u);
                    }
                }
                ptx_bar_warp_sync();
                issue_slot(1u, 1u,                      C::OFF_RING1,   C::V_DATA_B, C::V_SF_B, dO_fp4, SFdO);
                issue_slot(2u, C::SHARE_Q_QT ? 0u : 2u, C::OFF_QT_SLOT, C::K_DATA_B, C::K_SF_B, QT_fp4, SFQT);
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
    if (p_ld(0u) == 0u) ptx_pdl_wait();
    ptx_pdl_launch_dependents();
}

template <int DK_PAD, int DV_PAD>
static __device__ __forceinline__ void wide_dk_consumer_loop(
    uint8_t* smem_raw, uint32_t sbase, int wid, int lane,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dK_out,
    int T, int H_k, int D_k, int causal, int window_size, float sm_scale, float softcap, int n_splits
) {
    using C = WideDkCfg<DK_PAD, DV_PAD>;
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + C::OFF_CLC + 80u);
    int n_qt = (T + C::BQ - 1) >> 6;
    int wm = wid >> 1;
    int wd = wid & 1;
    int g = lane >> 2;
    int lt = lane & 3;
    int dk_off_reg = wd * (DK_PAD >> 1);
    int b_lrow_reg = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol_reg = ((lane >> 3) & 1) << 4;
    uint32_t qt_swz_reg = C::USE_SC ? 0u : static_cast<uint32_t>(swz_fp8<32>(dk_off_reg + b_lrow_reg, b_lcol_reg));
    uint32_t sfqt_b_reg = C::USE_SC ? 0u : static_cast<uint32_t>((dk_off_reg + lt * 8 + g) * 4);
    auto qt_swz_f = [&]() -> uint32_t {
        if constexpr (!C::USE_SC) return qt_swz_reg;
        int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
        int b_lcol = ((lane >> 3) & 1) << 4;
        return static_cast<uint32_t>(swz_fp8<32>(wd * (DK_PAD >> 1) + b_lrow, b_lcol));
    };
    auto sfqt_b_f = [&]() -> uint32_t {
        if constexpr (!C::USE_SC) return sfqt_b_reg;
        return static_cast<uint32_t>((wd * (DK_PAD >> 1) + lt * 8 + g) * 4);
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

    uint32_t c_par = 0u;
    uint32_t kv_par = 0u;
    int c_seq = 0;
    if constexpr (C::USE_SC) {
        if (lane == 0) {
            sc_st(1u, 0u);
            sc_st(2u, (sbase + C::OFF_SRED + static_cast<uint32_t>(wid * (2048 / C::SRED_PASSES))) & ~1u);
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

        float dk_acc[4][C::N_DK];
        attn_zero_acc4(dk_acc);
        int e_max = 0;

        if (n_steps > 0) {
            if constexpr (C::USE_SC) {
                uint32_t kp = sc_ld(2u);
                ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR, kp & 1u);
                if (lane == 0) sc_st(2u, kp ^ 1u);
                ptx_bar_warp_sync();
            } else {
                ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR, kv_par);
                kv_par ^= 1u;
            }
            uint32_t k_reg[4][C::K_KEEP];
            uint32_t sfk_reg[C::K_KEEP];
            if constexpr (!C::K_IN_SMEM) {
                nvfp4_wide_load_a_reg_fast<DK_PAD>(
                    k_reg, sfk_reg, sbase + C::OFF_RING0, sbase + C::OFF_RING0 + C::K_DATA_B, wm, wd, lane
                );
                attn_release_smem(sbase + C::OFF_MBAR + 8u);
            }

            uint32_t l_cpar = C::USE_SC ? sc_ld(3u) : c_par;
            for (int step = 0; step < (C::USE_SC ? static_cast<int>(sc_ld(4u)) : n_steps); ++step) {
                uint32_t ld_sl = static_cast<uint32_t>(step & 1);
                uint32_t sld_base = sbase + C::OFF_SLD + ld_sl * C::SLD_STG;

                ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR + 16u, l_cpar);
                int e_tile = ld_meta(4 + static_cast<int>(ld_sl));

                float st_acc[4][8];
                float log2_ratio = 0.0f;
                if (e_tile > 0) {
                    log2_ratio = nvfp4_bwd_dkv_rescale_one<C::N_DK>(e_tile, e_max, dk_acc);
                    attn_zero_acc4(st_acc);
                    if constexpr (C::K_IN_SMEM) {
                        nvfp4_wide_dkv_gemm_asmem_b_db<DK_PAD, true>(
                            st_acc, sbase + C::OFF_K_RES, sbase + C::OFF_K_RES + C::K_DATA_B,
                            sbase + C::OFF_RING0, sbase + C::OFF_RING0 + C::K_DATA_B, wm, wd, lane
                        );
                    } else {
                        nvfp4_wide_gemm_areg_b_db<DK_PAD>(
                            st_acc, k_reg, sfk_reg, sbase + C::OFF_RING0, sbase + C::OFF_RING0 + C::K_DATA_B, wd, lane
                        );
                    }
                }
                attn_release_smem(sbase + C::OFF_MBAR + 40u);

                bool pair_active = false;
                float p_f32[2][C::P_BF16 ? 1 : 8];
                uint32_t p_bf16[C::P_BF16 ? 8 : 1];
                if (e_tile > 0) {
                    nvfp4_wide_dkv_s_reduce_scatter<C::SRED_PASSES>(st_acc, sbase, C::OFF_SRED, wm, wd, lane);
                    bool is_full = (ld_meta(2 + static_cast<int>(ld_sl)) != 0);
                    int qt_step = ld_meta(static_cast<int>(ld_sl));
                    int cur_kt = C::USE_SC ? static_cast<int>(sc_ld(0u) & 0xFFFFu) : kt_cur;
                    int rk_mine = cur_kt * C::BK + wm * 16 + wd * 8 + g;
                    bool my_active = false;
                    pair_active = nvfp4_wide_dk_scores_half_check(
                        st_acc, log2_ratio, sld_base,
                        is_full, qt_step * C::BQ, rk_mine, T, causal, window_size,
                        sbase + C::OFF_STG_META + 24u, sbase + C::OFF_PROD + 28u, doc_start, doc_end,
                        sm_scale, softcap, sbase, C::OFF_ACT, wm, wd, lane, my_active
                    );
                    if (pair_active) {
                        nvfp4_wide_dk_ex2_half<C::P_BF16>(
                            st_acc, p_f32, p_bf16, log2_ratio, sld_base, softcap, lt, my_active
                        );
                    }
                }

                ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR + 24u, l_cpar);
                if (pair_active) {
                    attn_zero_acc4(st_acc);
                    nvfp4_wide_dkv_gemm_asmem_b_db<DV_PAD, (DK_PAD == 576) || (DK_PAD == 512 && DV_PAD == 256)>(
                        st_acc, sbase + C::OFF_V, sbase + C::OFF_SFV,
                        sbase + C::OFF_RING1, sbase + C::OFF_RING1 + C::V_DATA_B, wm, wd, lane
                    );
                }
                attn_release_smem(sbase + C::OFF_MBAR + 48u);

                uint32_t da0 = 0u, da1 = 0u, da2 = 0u, da3 = 0u, sfds_reg = 0u;
                if (pair_active) {
                    nvfp4_wide_dkv_s_reduce_scatter<C::SRED_PASSES>(st_acc, sbase, C::OFF_SRED, wm, wd, lane);
                    nvfp4_wide_dk_quant_dst_exchange<C::P_BF16>(
                        st_acc, p_f32, p_bf16, sm_scale, sld_base,
                        sbase, C::OFF_EXCH, C::OFF_ACT, wm, wd, lane,
                        da0, da1, da2, da3, sfds_reg
                    );
                }

                ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR + 32u, l_cpar);
                if (pair_active) {
                    uint32_t qt_stg = sbase + C::OFF_QT_SLOT + qt_swz_f();
                    uint32_t sfqt_s = sbase + C::OFF_QT_SLOT + C::K_DATA_B + sfqt_b_f();
                    nvfp4_omma_dp_loop_db_sf<C::N_DP_K, C::N_DK, 16 * 32, 32 * 4, false>(
                        dk_acc, da0, da1, da2, da3, sfds_reg, qt_stg, sfqt_s
                    );
                }
                attn_release_smem(sbase + C::OFF_MBAR + 56u);
                l_cpar ^= 1u;
            }
            if constexpr (C::USE_SC) {
                if (lane == 0) sc_st(3u, l_cpar);
                ptx_bar_warp_sync();
            } else {
                c_par = l_cpar;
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
            uint32_t s_ep_warp = C::USE_SC
                ? (sc_ld(2u) & ~1u)
                : (sbase + C::OFF_SRED + static_cast<uint32_t>(wid * (2048 / C::SRED_PASSES)));
            nvfp4_wide_stsm_store_or_red_bf16_pair_256<C::N_DK, true>(
                dK_out, dk_acc, out_sc, out_sc, s_ep_warp,
                ep_kt * C::BK + wm * 16, T, H_k, ep_hk, wd * (DK_PAD >> 1), D_k, lane, use_red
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
static __device__ __forceinline__ void attn_nvfp4_bwd_dk_wide_impl(
    const uint8_t* __restrict__ K_fp4,  const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp4,  const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ Q_fp4,  const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp4, const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ QT_fp4, const uint8_t* __restrict__ SFQT,
    const float2*  __restrict__ LD_ht,
    const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dK_out,
    int T, int T_pad, int H_q, int H_k, int D_k,
    int causal, int window_size, float sm_scale, float softcap, int n_splits
) {
    ptx_pragma_mma_throughput();
    using C = WideDkCfg<DK_PAD, DV_PAD>;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int tid = threadIdx.x;
    int wid = tid >> 5;

    if (tid == 0) {
        int n_t64 = (T + C::BQ - 1) >> 6;
        int G0 = H_q / H_k;
        int H_grp0 = nvfp4_calc_wide_l2_hgrp<C::BK, C::BQ, C::Q_STEP_B>(n_t64, n_t64, H_k, G0, causal, window_size);
        ptx_sts_u32(sbase + C::OFF_STG_META + 32u, (static_cast<uint32_t>(G0) << 16) | static_cast<uint32_t>(H_grp0));
    }
    nvfp4_init_stage_mbars<3>(sbase, C::OFF_MBAR, C::OFF_CLC, C::N_COMP_W, tid);

    if (wid >= C::N_COMP_W) {
        ptx_setmaxnreg_dec<24>();
        if (wid == C::N_COMP_W) {
            wide_dk_producer_loop<DK_PAD, DV_PAD>(
                smem_raw, sbase, K_fp4, SFK, V_fp4, SFV, Q_fp4, SFQ, dO_fp4, SFdO, QT_fp4, SFQT,
                LD_ht, do_exp_tile, doc_start, doc_end, T, T_pad, H_k, causal, window_size, n_splits
            );
        }
        return;
    }

    ptx_setmaxnreg_inc<240>();
    wide_dk_consumer_loop<DK_PAD, DV_PAD>(
        smem_raw, sbase, wid, tid & 31, doc_start, doc_end, dK_out,
        T, H_k, D_k, causal, window_size, sm_scale, softcap, n_splits
    );
}

#define DEFINE_ATTN_WIDE_BWD_DK(NAME, DKP, DVP) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const uint8_t* k, const uint8_t* sfk, const uint8_t* v, const uint8_t* sfv, \
    const uint8_t* q, const uint8_t* sfq, const uint8_t* d_o, const uint8_t* sfdo, \
    const uint8_t* qt, const uint8_t* sfqt, const float2* ld_ht, const uint8_t* do_exp, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dk, \
    int T, int T_pad, int Hq, int Hk, int Dk, int causal, int win, float scale, float cap, int n_splits \
) { \
    attn_nvfp4_bwd_dk_wide_impl<DKP, DVP>( \
        k, sfk, v, sfv, q, sfq, d_o, sfdo, qt, sfqt, ld_ht, do_exp, ds, de, dk, \
        T, T_pad, Hq, Hk, Dk, causal, win, scale, cap, n_splits \
    ); \
}

DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d320_v128, 320, 128)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d384_v128, 384, 128)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d448_v128, 448, 128)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d512_v128, 512, 128)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d576_v128, 576, 128)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d320_v256, 320, 256)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d384_v256, 384, 256)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d448_v256, 448, 256)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d512_v256, 512, 256)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d576_v256, 576, 256)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d512,      512, 512)
DEFINE_ATTN_WIDE_BWD_DK(mt_attn_nvfp4_bwd_dk_d576_v512, 576, 512)
