// SM121A (Blackwell GB10) Wide D_k<=256 & Asym (256, 128) NVFP4 Flex-Attention Forward.
// BQ=128, BK=64, WARP_M=8, WARP_D=1, N_STG=5 AoS ring (DV=256: Q shares 18,432 B ring slot -> 92,672 B;
// DV=128: dedicated 18,432 B OFF_Q + 5x 13,824 B KV slots -> 88,064 B).
// - Zero pipeline drain & zero Q-load stall between CLC tiles, <=16 MB L2 causal-LPT scheduler
// - DV=128: Q in regs + continuous 16-step db QK^T + 2x LDS.128 SFK + db-SF PV (0 B spills)
// - DV=256: Q in regs + zero-sC hot loop (fast) + full 5-stage zero-drain AoS ring (0 B spills)
// - On-demand 1-cmp mask + warp diagonal skip, -11.5f exact cutoff, 256-bit STG.E.NA.EFL2.256 epilogue
#include "attention/nvfp4/nvfp4_oquant.cuh"
#include "attention/nvfp4/nvfp4_midwide.cuh"

template <bool USE_QAT_RES, bool PING_PONG, int O_QMODE, int DV_PAD>
__device__ __forceinline__ void attn_nvfp4_fwd_d256_opt_impl(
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
    constexpr int BQ = 128;
    constexpr int BK = 64;
    constexpr int N_STG = 5;
    constexpr int N_DN = DV_PAD / 8;
    constexpr int N_DP = DV_PAD / 16;
    constexpr int N_COMP_W = 8;
    constexpr int SQ64_B = 64 * 128;
    constexpr int SSFQ64_B = 64 * 16;
    constexpr int SK_STG = BK * 128;
    constexpr int SVT_STG = DV_PAD * 32;
    constexpr int SFK_STG = BK * 16;
    constexpr int SFVT_STG = DV_PAD * 4;
    constexpr int KV_TX_B = SK_STG + SVT_STG + SFK_STG + SFVT_STG;
    constexpr bool OVERLAP_Q = (DV_PAD == 256);
    constexpr bool USE_SC = (O_QMODE != 0) || (DV_PAD == 256 && USE_QAT_RES);

    constexpr int OFF_Q_SQ  = 0;
    constexpr int OFF_Q_SFQ = 2 * SQ64_B;
    constexpr int OFF_SK    = OVERLAP_Q ? 0 : (OFF_Q_SFQ + 2 * SSFQ64_B);
    constexpr int OFF_SVT   = OFF_SK    + N_STG * SK_STG;
    constexpr int OFF_SSFK  = OFF_SVT   + N_STG * SVT_STG;
    constexpr int OFF_SSFVT = OFF_SSFK  + N_STG * SFK_STG;
    constexpr int OFF_MBAR  = OFF_SSFVT + N_STG * SFVT_STG;
    constexpr uint32_t OFF_PROD = static_cast<uint32_t>(OFF_MBAR + 16 + N_STG * 16);
    constexpr uint32_t OFF_CLC  = static_cast<uint32_t>((OFF_PROD + 32u + 15u) & ~15u);
    constexpr uint32_t OFF_CST  = OFF_CLC + ATTN_CLC_SMEM_BYTES;
    constexpr uint32_t CST_B    = 256u;
    static_assert(OFF_Q_SFQ + 2 * SSFQ64_B <= OFF_MBAR, "D256 Fwd Q-load exceeds KV staging");
    static_assert(OFF_CST + CST_B <= 101376u, "D256 Fwd SMEM exceeded");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_qt = (T + BQ - 1) >> 7;
    int n_kt = (T + BK - 1) >> 6;
    int G = static_cast<int>(static_cast<uint32_t>(H_q) / static_cast<uint32_t>(H_k));

    if constexpr (DV_PAD == 128) {
        if (tid == 0) {
            reinterpret_cast<uint32_t*>(smem_raw + OFF_PROD)[7] = static_cast<uint32_t>(
                nvfp4_calc_l2_shk<BQ, BK, KV_TX_B>(n_qt, n_kt, H_k, G, causal, window_size)
            );
        }
    }
    if constexpr (USE_SC) {
        if (tid < 64) {
            reinterpret_cast<uint32_t*>(smem_raw + OFF_CST)[tid] = 0u;
        }
    }
    nvfp4_init_stage_mbars<N_STG>(sbase, OFF_MBAR, OFF_CLC, N_COMP_W, tid);

    if (wid >= N_COMP_W) {
        ptx_setmaxnreg_dec<24>();
        if (wid == N_COMP_W) {
            uint32_t* sP = reinterpret_cast<uint32_t*>(smem_raw + OFF_PROD);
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
                uint32_t nxt = p_st + 1u;
                if (nxt == N_STG) nxt = 0u;
                sP[0] = nxt;
                sP[2] = inf | bit;
                sP[3] = ep;
                uint64_t pol = ptx_createpolicy_l2_evict_last();
                uint32_t mb_f = sbase + OFF_MBAR + (2u + p_st) * 8u;
                ptx_mbar_arrive_expect_tx_release_cta(mb_f, KV_TX_B);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK    + p_st * SK_STG,   K_fp4  + kvid * SK_STG,   SK_STG,   mb_f, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SVT   + p_st * SVT_STG,  VT_fp4 + kvid * SVT_STG,  SVT_STG,  mb_f, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFK  + p_st * SFK_STG,  SFK    + kvid * SFK_STG,  SFK_STG,  mb_f, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFVT + p_st * SFVT_STG, SFVT   + kvid * SFVT_STG, SFVT_STG, mb_f, pol);
            };
            int w = static_cast<int>(blockIdx.x);
            while (w >= 0) {
                int qt, hq, hk, ks, ke, sd_, ds_, de_;
                if constexpr (DV_PAD == 128) {
                    int s_hk = static_cast<int>(ptx_lds_u32(sbase + OFF_PROD + 28u));
                    nvfp4_decode_q_tile_l2_shk<BQ, BK>(
                        w, s_hk, n_qt, n_kt, H_k, G, T, causal, window_size, doc_start, doc_end,
                        qt, hq, hk, ks, ke, sd_, ds_, de_
                    );
                } else {
                    nvfp4_decode_q_tile<BQ, BK>(
                        w, n_qt, n_kt, G, T, causal, window_size, doc_start, doc_end,
                        qt, hq, hk, ks, ke, sd_, ds_, de_
                    );
                }
                if (ks < ke) {
                    int64_t kv_hb = static_cast<int64_t>(hk) * n_kt;
                    if (ptx_elect_sync()) {
                        if constexpr (OVERLAP_Q) {
                            uint32_t inf = sP[2];
                            uint32_t ep = sP[3];
                            nvfp4_prod_drain_stages<N_STG>(sbase, OFF_MBAR, inf, ep);
                            sP[2] = inf;
                            sP[3] = ep;
                        } else {
                            uint32_t qst = sP[1];
                            if (qst & 2u) {
                                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, qst & 1u);
                                qst ^= 1u;
                            }
                            sP[1] = qst | 2u;
                        }
                        uint64_t pol = ptx_createpolicy_l2_evict_first();
                        int qt0 = qt * 2;
                        bool has_hi = (qt0 + 1 < n_kt);
                        int64_t qid0 = static_cast<int64_t>(hq) * n_kt + qt0;
                        uint32_t mb0 = sbase + OFF_MBAR;
                        uint32_t q_b  = has_hi ? (2u * SQ64_B)   : static_cast<uint32_t>(SQ64_B);
                        uint32_t sf_b = has_hi ? (2u * SSFQ64_B) : static_cast<uint32_t>(SSFQ64_B);
                        ptx_mbar_arrive_expect_tx_release_cta(mb0, q_b + sf_b);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_Q_SQ,  Q_fp4 + qid0 * SQ64_B,   q_b,  mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_Q_SFQ, SFQ   + qid0 * SSFQ64_B, sf_b, mb0, pol);
                        if constexpr (OVERLAP_Q) {
                            uint32_t qd = sP[1];
                            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, qd);
                            sP[1] = qd ^ 1u;
                        }
                    }
                    ptx_bar_warp_sync();
                    for (int kt = ks; kt < ke; ++kt) {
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
    auto sC = [&]() -> volatile uint32_t* {
        return reinterpret_cast<volatile uint32_t*>(smem_raw + OFF_CST) + wid * 8;
    };

    int buf = 0;
    int c_par = 0;
    int q_par = 0;
    int c_seq = 0;
    int w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    if constexpr (USE_SC) {
        if (lane == 0) sC()[1] = static_cast<uint32_t>(c_seq);
        ptx_bar_warp_sync();
    }
    ptx_pdl_wait();

    int lt = lane & 3;
    int g = lane >> 2;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    auto row_in_tile_f = [&]() -> int { return (wid << 4) + g; };
    auto q_off_f = [&]() -> uint32_t {
        int t = threadIdx.x;
        int w_l = t >> 5;
        int l_l = t & 31;
        return static_cast<uint32_t>(
            (w_l >> 2) * SQ64_B + swz_strip64((w_l & 3) * 16 + (l_l & 15), (((l_l >> 4) & 1) << 4), 64)
        );
    };
    auto sfq_off_f = [&]() -> uint32_t {
        int t = threadIdx.x;
        int w_l = t >> 5;
        int l_l = t & 31;
        return static_cast<uint32_t>(
            (w_l >> 2) * SSFQ64_B + ((w_l & 3) * 16 + (l_l >> 2) + 8 * (l_l & 1)) * 16
        );
    };
    auto k_swz0 = [&]() -> uint32_t { return static_cast<uint32_t>(swz_strip64(b_lrow, b_lcol, BK)); };
    auto vt_swz0 = [&]() -> uint32_t { return static_cast<uint32_t>(swz_fp8<32>(b_lrow, b_lcol)); };
    auto sfk_off = [&]() -> uint32_t { return static_cast<uint32_t>((lt * 8 + g) * 16); };
    auto sfv_off = [&]() -> uint32_t { return static_cast<uint32_t>((lt * 8 + g) * 4); };

    while (w >= 0) {
        int qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de;
        if constexpr (DV_PAD == 128) {
            int s_hk = static_cast<int>(reinterpret_cast<const volatile uint32_t*>(smem_raw + OFF_PROD)[7]);
            nvfp4_decode_q_tile_l2_shk<BQ, BK>(
                w, s_hk, n_qt, n_kt, H_k, G, T, causal, window_size, doc_start, doc_end,
                qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de
            );
        } else {
            nvfp4_decode_q_tile<BQ, BK>(
                w, n_qt, n_kt, G, T, causal, window_size, doc_start, doc_end,
                qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de
            );
        }
        int q0 = qt * BQ;
        int r_hi = q0 + row_in_tile_f();

        float m_hi = -1e20f;
        float m_lo = -1e20f;
        float l_hi = 0.0f;
        float l_lo = 0.0f;
        float lp4_hi = 0.0f;
        float lp4_lo = 0.0f;
        if (sink != nullptr) {
            float sv = __bfloat162float(sink[hq]) * LOG2E_F;
            m_hi = sv;
            m_lo = sv;
            l_hi = 0.25f;
            l_lo = 0.25f;
            lp4_hi = 0.25f;
            lp4_lo = 0.25f;
        }
        if constexpr (USE_SC) {
            if (lane == 0) {
                sC()[0] = (static_cast<uint32_t>(hq) << 16) | (static_cast<uint32_t>(qt) & 0xFFFFu);
                sC()[4] = static_cast<uint32_t>(kt_end);
                sC()[5] = static_cast<uint32_t>(cta_ds);
                sC()[6] = static_cast<uint32_t>(cta_de);
                sC()[7] = static_cast<uint32_t>(single_doc);
            }
            ptx_bar_warp_sync();
        }
        float o_acc[4][N_DN];
        attn_zero_acc4(o_acc);

        if (kt_start < kt_end) {
            if constexpr (USE_SC) {
                uint32_t qp = sC()[2];
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, qp);
                if (lane == 0) sC()[2] = qp ^ 1u;
            } else {
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(q_par));
                q_par ^= 1;
            }
            uint32_t q_reg[4][4];
            uint32_t sfq_reg[4];
            {
                uint32_t q_s0 = sbase + OFF_Q_SQ + q_off_f();
                uint32_t sfq_s = sbase + OFF_Q_SFQ + sfq_off_f();
                ptx_ldmatrix_x4_saddr(q_reg[0][0], q_reg[1][0], q_reg[2][0], q_reg[3][0], q_s0);
                ptx_ldmatrix_x4_saddr(q_reg[0][1], q_reg[1][1], q_reg[2][1], q_reg[3][1], q_s0 ^ 32u);
                ptx_ldmatrix_x4_saddr(q_reg[0][2], q_reg[1][2], q_reg[2][2], q_reg[3][2], q_s0 + 4096u);
                ptx_ldmatrix_x4_saddr(q_reg[0][3], q_reg[1][3], q_reg[2][3], q_reg[3][3], (q_s0 + 4096u) ^ 32u);
                ptx_lds_v4_u32(sfq_s, sfq_reg[0], sfq_reg[1], sfq_reg[2], sfq_reg[3]);
                attn_release_smem(sbase + OFF_MBAR + 8u);
            }

            int l_buf = USE_SC ? static_cast<int>(sC()[3] & 0xFFu) : buf;
            int l_cpar = USE_SC ? static_cast<int>(sC()[3] >> 8) : c_par;
            int cur_ke = (USE_SC && O_QMODE == 0) ? static_cast<int>(sC()[4]) : kt_end;
            for (int kt = kt_start; kt < ((O_QMODE != 0) ? static_cast<int>(sC()[4]) : cur_ke); ++kt) {
                ptx_mbar_wait_parity_acquire_cta(
                    sbase + OFF_MBAR + static_cast<uint32_t>(2 + l_buf) * 8u, static_cast<uint32_t>(l_cpar)
                );
                int k0 = kt * BK;
                int k1 = k0 + BK;
                int cur_q0 = r_hi & ~(BQ - 1);
                int cur_sdoc = (doc_start != nullptr) ? (USE_SC ? static_cast<int>(sC()[7]) : single_doc) : 1;
                int cur_ds   = (doc_start != nullptr) ? (USE_SC ? static_cast<int>(sC()[5]) : cta_ds) : 0;
                int cur_de   = (doc_start != nullptr) ? (USE_SC ? static_cast<int>(sC()[6]) : cta_de) : T;
                bool is_full = (cur_sdoc != 0) && (k0 >= cur_ds) && (k1 <= cur_de) && (k1 <= T)
                            && (!causal || (k1 - 1) <= cur_q0)
                            && (window_size <= 0 || k0 >= (cur_q0 + BQ - 1) - window_size + 1);
                bool kc_live = (DV_PAD == 128)
                    ? nvfp4_kc_warp_live_ondemand(
                        is_full, k0, r_hi, r_hi + 8, T, causal, window_size, cur_sdoc, cur_ds, cur_de, doc_start, doc_end
                    )
                    : true;

                if (kc_live) {
                    float s_acc[4][8];
                    attn_zero_acc4(s_acc);
                    {
                        uint32_t stg_u = static_cast<uint32_t>(l_buf);
                        uint32_t k_stg = sbase + OFF_SK   + stg_u * SK_STG  + k_swz0();
                        uint32_t sfk_s = sbase + OFF_SSFK + stg_u * SFK_STG + sfk_off();
                        if constexpr (DV_PAD == 128) {
                            nvfp4_omma_d256_qk_db<true>(s_acc, q_reg, sfq_reg, k_stg, sfk_s);
                        } else {
                            #pragma unroll
                            for (int loc = 0; loc < 4; ++loc) {
                                uint32_t sfb0 = ptx_lds_u32(sfk_s + static_cast<uint32_t>(loc * 4));
                                uint32_t sfb1 = ptx_lds_u32(sfk_s + static_cast<uint32_t>(512 + loc * 4));
                                uint32_t k_loc = (k_stg + static_cast<uint32_t>((loc >> 1) * 4096))
                                               ^ static_cast<uint32_t>((loc & 1) * 32);
                                nvfp4_omma_wp4_sb<64, false>(
                                    s_acc, q_reg[0][loc], q_reg[1][loc], q_reg[2][loc], q_reg[3][loc],
                                    sfq_reg[loc], k_loc, sfb0, sfb1
                                );
                            }
                        }
                    }

                    float blk_mh[4];
                    float blk_ml[4];
                    float mul_s = 1.0f;
                    if constexpr (DV_PAD == 128) {
                        int k_lo_hi = 0, k_lo_lo = 0;
                        uint32_t k_span_hi = 0u, k_span_lo = 0u;
                        if (!is_full) {
                            nvfp4_hoist_q_bounds(r_hi,     T, causal, window_size, cur_sdoc, cur_ds, cur_de, doc_start, doc_end, k_lo_hi, k_span_hi);
                            nvfp4_hoist_q_bounds(r_hi + 8, T, causal, window_size, cur_sdoc, cur_ds, cur_de, doc_start, doc_end, k_lo_lo, k_span_lo);
                        }
                        bool has_sc = (softcap > 0.0f);
                        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
                        nvfp4_fwd_score_blocks_hoisted(
                            s_acc, blk_mh, blk_ml, mul_s, is_full, k0,
                            k_lo_hi, k_span_hi, k_lo_lo, k_span_lo,
                            sm_scale * LOG2E_F, sc_inv, softcap * LOG2E_F, has_sc, lt
                        );
                    } else if constexpr (!USE_QAT_RES) {
                        nvfp4_fwd_score_blocks_fast(
                            s_acc, blk_mh, blk_ml, mul_s, is_full, k0, r_hi, r_hi + 8, T,
                            causal, window_size, sm_scale, softcap, doc_start, doc_end, lt
                        );
                    } else {
                        nvfp4_fwd_score_blocks(
                            s_acc, blk_mh, blk_ml, mul_s, is_full, k0, r_hi, r_hi + 8, T,
                            causal, window_size, sm_scale, softcap, doc_start, doc_end, lt
                        );
                    }
                    float bmax_hi = fmaxf(fmaxf(blk_mh[0], blk_mh[1]), fmaxf(blk_mh[2], blk_mh[3]));
                    float bmax_lo = fmaxf(fmaxf(blk_ml[0], blk_ml[1]), fmaxf(blk_ml[2], blk_ml[3]));
                    nvfp4_fwd_rescale_o_fast<N_DN, USE_QAT_RES>(
                        bmax_hi, bmax_lo, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo, o_acc
                    );
                    bool active = !__all_sync(
                        0xffffffffu, ((bmax_hi - m_hi) < -11.5f) && ((bmax_lo - m_lo) < -11.5f)
                    );
                    if (active) {
                        uint32_t pa0, pa1, pa2, pa3, sfp_reg;
                        uint32_t ra0 = 0u, ra1 = 0u, ra2 = 0u, ra3 = 0u, sfp_res = 0u;
                        bool do_res = false;
                        nvfp4_fwd_quant_p<USE_QAT_RES, true>(
                            s_acc, blk_mh, blk_ml, mul_s, m_hi, m_lo, bmax_hi, bmax_lo,
                            l_hi, l_lo, lp4_hi, lp4_lo,
                            pa0, pa1, pa2, pa3, sfp_reg, do_res, ra0, ra1, ra2, ra3, sfp_res, lt, lt & 1
                        );
                        uint32_t stg_u = static_cast<uint32_t>(l_buf);
                        uint32_t vt_stg = sbase + OFF_SVT   + stg_u * SVT_STG  + vt_swz0();
                        uint32_t sfvt_s = sbase + OFF_SSFVT + stg_u * SFVT_STG + sfv_off();
                        if constexpr (DV_PAD == 128) {
                            nvfp4_omma_dp_loop_db_sf<N_DP, N_DN, 16 * 32, 32 * 4, USE_QAT_RES>(
                                o_acc, pa0, pa1, pa2, pa3, sfp_reg, vt_stg, sfvt_s,
                                do_res, ra0, ra1, ra2, ra3, sfp_res
                            );
                        } else {
                            nvfp4_omma_dp_loop<N_DP, N_DN, 16 * 32, 32 * 4, !USE_QAT_RES, USE_QAT_RES, false>(
                                o_acc, pa0, pa1, pa2, pa3, sfp_reg, vt_stg, sfvt_s,
                                do_res, ra0, ra1, ra2, ra3, sfp_res
                            );
                        }
                    }
                }
                attn_release_smem(sbase + OFF_MBAR + static_cast<uint32_t>(2 + N_STG + l_buf) * 8u);
                if (++l_buf == N_STG) {
                    l_buf = 0;
                    l_cpar ^= 1;
                }
            }
            if constexpr (USE_SC) {
                if (lane == 0) sC()[3] = static_cast<uint32_t>(l_buf) | (static_cast<uint32_t>(l_cpar) << 8);
            } else {
                buf = l_buf;
                c_par = l_cpar;
            }
        }

        int ep_hq = hq;
        int ep_r_hi = r_hi;
        if constexpr (USE_SC) {
            uint32_t pk_ep = sC()[0];
            ep_hq = static_cast<int>(pk_ep >> 16);
            ep_r_hi = static_cast<int>(pk_ep & 0xFFFFu) * BQ + row_in_tile_f();
        }
        if constexpr (O_QMODE == 0 && (DV_PAD == 128 || !USE_QAT_RES)) {
            nvfp4_fwd_store_epilogue_256<N_DN, USE_QAT_RES>(
                o_acc, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo,
                O_out, LSE_log2, ep_r_hi, ep_r_hi + 8, T, ep_hq, H_q, 0, D_v, 0, lt
            );
        } else {
            nvfp4_fwd_store_epilogue_oquant<DV_PAD, N_DN, 1, USE_QAT_RES, O_QMODE>(
                o_acc, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo,
                O_out, LSE_log2, ep_r_hi, ep_r_hi + 8, T, ep_hq, H_q, 0, D_v, 0, lt,
                O_q, O_sf, O_sp, O_inv_d, K_pad_o, tm_o
            );
        }
        if constexpr (USE_SC) {
            int l_seq = static_cast<int>(sC()[1]);
            w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, l_seq);
            if (lane == 0) sC()[1] = static_cast<uint32_t>(l_seq);
            ptx_bar_warp_sync();
        } else {
            w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
        }
    }
}

#define DEFINE_ATTN_D256_FWD(NAME, QAT, PP, OQM, DVP) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const uint8_t* q, const uint8_t* sfq, const uint8_t* k, const uint8_t* sfk, \
    const uint8_t* vt, const uint8_t* sfvt, const __nv_bfloat16* sink, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse, \
    int T, int Hq, int Hk, int Dv, int causal, int win, float scale, float cap, \
    uint8_t* o_q, uint8_t* o_sf, const float* o_sp, const float* o_inv_d, int K_pad_o, int tm_o \
) { \
    attn_nvfp4_fwd_d256_opt_impl<QAT, PP, OQM, DVP>( \
        q, sfq, k, sfk, vt, sfvt, sink, ds, de, o, lse, T, Hq, Hk, Dv, causal, win, scale, cap, \
        o_q, o_sf, o_sp, o_inv_d, K_pad_o, tm_o \
    ); \
}

DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_fast,                false, false, 0, 256)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_fast_qnvfp4,         false, false, 1, 256)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_fast_qmxfp8,         false, false, 2, 256)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_fast_qnvfp4_e8,      false, false, 5, 256)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_qat,                 true,  false, 0, 256)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_qat_qnvfp4,          true,  false, 1, 256)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_qat_qmxfp8,          true,  false, 2, 256)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_qat_qnvfp4_e8,       true,  false, 5, 256)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_v128_fast,           false, false, 0, 128)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_v128_fast_qnvfp4,    false, false, 1, 128)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_v128_fast_qmxfp8,    false, false, 2, 128)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_v128_fast_qnvfp4_e8, false, false, 5, 128)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_v128_qat,            true,  false, 0, 128)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_v128_qat_qnvfp4,     true,  false, 1, 128)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_v128_qat_qmxfp8,     true,  false, 2, 128)
DEFINE_ATTN_D256_FWD(mt_attn_nvfp4_fwd_d256_v128_qat_qnvfp4_e8,  true,  false, 5, 128)
