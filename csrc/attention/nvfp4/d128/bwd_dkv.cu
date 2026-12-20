// SM121A (Blackwell GB10) Tensor Core Flex-Attention Backward dK/dV (NVFP4 Dense, d64 / d96 / d128 & Narrow MLA).
// - 2-slot pipelined Hardware CLC, hybrid causal-LPT / hk-outer L2 scheduling, occupancy-driven Split-Step + REDG
// - Uniform warp producer (UR), PTX 9.4 read-release proxy fence, 1D TMA LD_ht, zero-e_val TMA skip
// - Compile-time TID_A OMMA.SF, BF16x2 P, 2-block pair UE4M3, 256-bit STG / 128-bit REDG epilogue, 0 B spills

#include "attention/nvfp4/nvfp4_narrow_bwd.cuh"

template <int DK_PAD, int DV_PAD, int BK, int N_COMP_W, int KV_MODE, int PROD_REGS, int COMP_REGS>
__device__ __forceinline__ void attn_nvfp4_bwd_dkv_opt_impl(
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
    constexpr int N_STG = 2;
    constexpr int ROW_BK = DK_PAD / 2;
    constexpr int ROW_BV = DV_PAD / 2;
    constexpr int SF_STRK = (DK_PAD == 64) ? 4 : 8;
    constexpr int SF_STRV = (DV_PAD == 64) ? 4 : 8;
    constexpr int N_DK = (DK_PAD + 63) / 64;
    constexpr int N_DV = (DV_PAD + 63) / 64;
    constexpr int N_DN_K = DK_PAD / 8;
    constexpr int N_DN_V = DV_PAD / 8;
    constexpr int N_DP_K = DK_PAD / 16;
    constexpr int N_DP_V = DV_PAD / 16;
    constexpr int SQ_STG = BQ * ROW_BK;
    constexpr int SDO_STG = BQ * ROW_BV;
    constexpr int SQT_STG = DK_PAD * 64;
    constexpr int SDOT_STG = DV_PAD * 64;
    constexpr int SFQ_STG = BQ * SF_STRK;
    constexpr int SFDO_STG = BQ * SF_STRV;
    constexpr int SFQT_STG = DK_PAD * 8;
    constexpr int SFDOT_STG = DV_PAD * 8;
    constexpr int SLD_STG = BQ * 8;
    constexpr int Q_TX_B = SQ_STG + SDO_STG + SQT_STG + SDOT_STG
                         + SFQ_STG + SFDO_STG + SFQT_STG + SFDOT_STG + SLD_STG;
    constexpr int SK_B = BK * ROW_BK;
    constexpr int SV_B = BK * ROW_BV;
    constexpr int SSFK_B = BK * SF_STRK;
    constexpr int SSFV_B = BK * SF_STRV;
    constexpr int KV_TX_B = SK_B + SV_B + SSFK_B + SSFV_B;

    constexpr int OFF_SK_LD = 0;
    constexpr int OFF_SV_LD = SK_B;
    constexpr int OFF_SFK_L = SK_B + SV_B;
    constexpr int OFF_SFV_L = OFF_SFK_L + SSFK_B;
    constexpr int OFF_SQ = (OFF_SFV_L + SSFV_B + 127) & ~127;
    constexpr int OFF_SDO = OFF_SQ + N_STG * SQ_STG;
    constexpr int OFF_SQT = OFF_SDO + N_STG * SDO_STG;
    constexpr int OFF_SDOT = OFF_SQT + N_STG * SQT_STG;
    constexpr int OFF_SFQ = OFF_SDOT + N_STG * SDOT_STG;
    constexpr int OFF_SFDO = OFF_SFQ + N_STG * SFQ_STG;
    constexpr int OFF_SFQT = OFF_SFDO + N_STG * SFDO_STG;
    constexpr int OFF_SFDOT = OFF_SFQT + N_STG * SFQT_STG;
    constexpr int OFF_SLD = OFF_SFDOT + N_STG * SFDOT_STG;
    constexpr int OFF_MBAR = OFF_SLD + N_STG * SLD_STG;
    constexpr uint32_t OFF_STG_META = static_cast<uint32_t>(OFF_MBAR + 48);
    constexpr uint32_t OFF_CLC = static_cast<uint32_t>((OFF_STG_META + 32u + 15u) & ~15u);
    static_assert(OFF_CLC + ATTN_CLC_SMEM_BYTES <= (BK == 64 ? 49152 : 101376), "NVFP4 dKV SMEM exceeded");
    static_assert(
        4 * PROD_REGS + N_COMP_W * COMP_REGS <= (N_COMP_W + 4) * ((N_COMP_W == 4) ? 128 : 168),
        "NVFP4 dKV CTA reg pool exceeded"
    );

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int32_t* sStg = reinterpret_cast<int32_t*>(smem_raw + OFF_STG_META);
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    nvfp4_init_stage_mbars<N_STG>(sbase, static_cast<uint32_t>(OFF_MBAR), OFF_CLC, static_cast<uint32_t>(N_COMP_W), tid);

    if (wid >= N_COMP_W) {
        ptx_setmaxnreg_dec<PROD_REGS>();
        if (wid == N_COMP_W) {
            int n_qt = (T + BQ - 1) >> 7;
            int n_kt = (T + BK - 1) / BK;
            int n_kt128 = (T + 127) >> 7;
            int G = H_q / H_k;
            bool kt_outer = (causal != 0) && (H_k <= 16 || G > 1);
            uint64_t pol = ptx_createpolicy_l2_evict_last();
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
                nvfp4_decode_dkv_tile<BK, BQ>(
                    tile_w, kt_outer, n_qt, n_kt, H_k, G, T, causal, window_size, doc_start, doc_end,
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
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK_LD, K_fp4 + kvid * SK_B, SK_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV_LD, V_fp4 + kvid * SV_B, SV_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFK_L, SFK + kvid * SSFK_B, SSFK_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFV_L, SFV + kvid * SSFV_B, SSFV_B, mb0, pol_ef);
                        } else {
                            int64_t kvid = static_cast<int64_t>(hk) * n_kt128 + (kt >> 1);
                            int64_t roff = kvid * 128 + (kt & 1) * 64;
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK_LD, K_fp4 + roff * ROW_BK, SK_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV_LD, V_fp4 + roff * ROW_BV, SV_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFK_L, SFK + roff * SF_STRK, SSFK_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFV_L, SFV + roff * SF_STRV, SSFV_B, mb0, pol_ef);
                        }
                    }
                    ptx_bar_warp_sync();
                    ++kv_seq;
                    int k0_p = kt * BK;
                    int qt_end = qt_start + n_qt_act;
                    int gi = (step_begin > 0) ? (step_begin / n_qt_act) : 0;
                    int qt = qt_start + (step_begin - gi * n_qt_act);
                    for (int step = step_begin; step < step_end; ++step) {
                        if (p_total >= N_STG) {
                            if (ptx_elect_sync()) {
                                ptx_mbar_wait_parity_acquire_cta(
                                    sbase + OFF_MBAR + static_cast<uint32_t>(4 + p_st) * 8u,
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
                            sStg[2 + p_st] = full_p;
                            sStg[4 + p_st] = e_val;
                            uint32_t mb_f = sbase + OFF_MBAR + static_cast<uint32_t>(2 + p_st) * 8u;
                            if (e_val > 0) {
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
                        if (++qt == qt_end) {
                            qt = qt_start;
                            ++gi;
                        }
                        if (++p_st == N_STG) {
                            p_st = 0;
                            if (p_total >= N_STG) p_epar ^= 1;
                        }
                        ++p_total;
                    }
                }
                w = attn_clc_producer_next(sbase + OFF_CLC, clc_tid_ptr, seq, clc_par0, clc_par1, done_par0, done_par1);
            }
            ptx_pdl_launch_dependents();
        }
        return;
    }

    ptx_setmaxnreg_inc<COMP_REGS>();
    int n_qt = (T + BQ - 1) >> 7;
    int n_kt = (T + BK - 1) / BK;
    int G = H_q / H_k;
    bool kt_outer = (causal != 0) && (H_k <= 16 || G > 1);
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int k_row_off = wid * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;

    auto ld_meta = [&](int idx) -> int {
        return static_cast<int>(ptx_lds_u32(sbase + OFF_STG_META + static_cast<uint32_t>(idx * 4)));
    };
    auto sf_saddr_for = [&](int sf_str, int n_d) -> uint32_t {
        return static_cast<uint32_t>((k_row_off + g + 8 * t0) * sf_str + ((n_d == 2) ? ((lane & 2) << 1) : 0));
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
        nvfp4_decode_dkv_tile<BK, BQ>(
            tile_w, kt_outer, n_qt, n_kt, H_k, G, T, causal, window_size, doc_start, doc_end,
            kt_cur, hk_cur, qt_s_, n_qa_, total_steps, sd_, ds_, de_
        );
        int step_begin = (n_splits > 1) ? ((total_steps * sp) / n_splits) : 0;
        int step_end = (n_splits > 1) ? ((total_steps * (sp + 1)) / n_splits) : total_steps;
        int my_steps = step_end - step_begin;

        float dk_acc[4][N_DN_K];
        float dv_acc[4][N_DN_V];
        attn_zero_acc4<N_DN_K>(dk_acc);
        attn_zero_acc4<N_DN_V>(dv_acc);
        int e_max = 0;

        if (my_steps > 0) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(kv_par));
            kv_par ^= 1;

            constexpr bool CACHE_K = (KV_MODE >= 1);
            constexpr bool CACHE_V = (KV_MODE == 2);
            uint32_t sfk_reg_kv = CACHE_K ? ptx_lds_u32(sbase + OFF_SFK_L + sf_saddr_for(SF_STRK, N_DK)) : 0u;
            uint32_t sfv_reg_kv = CACHE_V ? ptx_lds_u32(sbase + OFF_SFV_L + sf_saddr_for(SF_STRV, N_DV)) : 0u;
            uint32_t k_reg[4][N_DK];
            uint32_t v_reg[4][N_DV];
            if constexpr (CACHE_K) {
                uint32_t k0s = sbase + OFF_SK_LD + static_cast<uint32_t>(
                    swz_nvfp4_row<ROW_BK>(k_row_off + (lane & 15), ((lane >> 4) & 1) << 4)
                );
                ptx_ldmatrix_x4_saddr(k_reg[0][0], k_reg[1][0], k_reg[2][0], k_reg[3][0], k0s);
                if constexpr (DK_PAD == 128) {
                    ptx_ldmatrix_x4_saddr(k_reg[0][1], k_reg[1][1], k_reg[2][1], k_reg[3][1], k0s ^ 32u);
                } else if constexpr (DK_PAD == 96) {
                    uint32_t k1s = sbase + OFF_SK_LD + static_cast<uint32_t>(128 * 32 + (k_row_off + (lane & 15)) * 16);
                    ptx_ldmatrix_x2_saddr(k_reg[0][1], k_reg[1][1], k1s);
                    k_reg[2][1] = 0u;
                    k_reg[3][1] = 0u;
                }
            }
            if constexpr (CACHE_V) {
                uint32_t v0s = sbase + OFF_SV_LD + static_cast<uint32_t>(
                    swz_nvfp4_row<ROW_BV>(k_row_off + (lane & 15), ((lane >> 4) & 1) << 4)
                );
                ptx_ldmatrix_x4_saddr(v_reg[0][0], v_reg[1][0], v_reg[2][0], v_reg[3][0], v0s);
                if constexpr (DV_PAD == 128) {
                    ptx_ldmatrix_x4_saddr(v_reg[0][1], v_reg[1][1], v_reg[2][1], v_reg[3][1], v0s ^ 32u);
                } else if constexpr (DV_PAD == 96) {
                    uint32_t v1s = sbase + OFF_SV_LD + static_cast<uint32_t>(128 * 32 + (k_row_off + (lane & 15)) * 16);
                    ptx_ldmatrix_x2_saddr(v_reg[0][1], v_reg[1][1], v1s);
                    v_reg[2][1] = 0u;
                    v_reg[3][1] = 0u;
                }
                attn_release_smem(sbase + OFF_MBAR + 8u);
            }

            int rk_hi_t = kt_cur * BK + k_row_off + g;
            int rk_lo_t = rk_hi_t + 8;
            int ds_h = (sd_ != 0) ? ds_ : ((doc_start != nullptr && rk_hi_t < T) ? doc_start[rk_hi_t] : 0);
            int de_h = (sd_ != 0) ? de_ : ((doc_end   != nullptr && rk_hi_t < T) ? doc_end[rk_hi_t]   : T);
            int ds_l = (sd_ != 0) ? ds_ : ((doc_start != nullptr && rk_lo_t < T) ? doc_start[rk_lo_t] : 0);
            int de_l = (sd_ != 0) ? de_ : ((doc_end   != nullptr && rk_lo_t < T) ? doc_end[rk_lo_t]   : T);

            for (int step = 0; step < my_steps; ++step) {
                ptx_mbar_wait_parity_acquire_cta(
                    sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u,
                    static_cast<uint32_t>(c_par)
                );
                int e_tile = ld_meta(4 + buf);

                if (e_tile > 0) {
                    float log2_ratio = nvfp4_bwd_dkv_rescale_pair<N_DN_K, N_DN_V>(e_tile, e_max, dk_acc, dv_acc);
                    uint32_t stg_u = static_cast<uint32_t>(buf);
                    uint32_t sld_base = sbase + OFF_SLD + stg_u * SLD_STG;

                    #pragma unroll 1
                    for (int qc = 0; qc < 2; ++qc) {
                        float st_acc[4][8];
                        attn_zero_acc4<8>(st_acc);
                        nvfp4_dkv_kv_q_mma<DK_PAD, N_DK, CACHE_K>(
                            st_acc, sbase, OFF_SK_LD, OFF_SFK_L, k_reg, sfk_reg_kv,
                            OFF_SQ, OFF_SFQ, stg_u, SQ_STG, SFQ_STG,
                            qc, k_row_off, b_lrow, b_lcol, lane, g, lt, t0
                        );

                        int q_row_base = qc * 64 + (lt << 1);
                        bool is_full = (ld_meta(2 + buf) != 0);
                        int q0 = ld_meta(buf) * BQ;
                        bool active = nvfp4_dkv_scores_to_logp_fast(
                            st_acc, sld_base, q_row_base,
                            is_full, q0, rk_hi_t, rk_lo_t, ds_h, de_h, ds_l, de_l,
                            T, causal, window_size, sm_scale, softcap
                        );
                        if (active) {
                            uint32_t p_bf16[2][8];
                            uint32_t pa0, pa1, pa2, pa3, sfp_reg;
                            nvfp4_dkv_quant_pt_fast(
                                st_acc, log2_ratio, sld_base, q_row_base, softcap, p_bf16,
                                pa0, pa1, pa2, pa3, sfp_reg, lt, t0
                            );

                            uint32_t sdot_kc = (sbase + OFF_SDOT + stg_u * SDOT_STG
                                             + static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol)))
                                             ^ static_cast<uint32_t>(qc * 32);
                            uint32_t sfdot_kc = sbase + OFF_SFDOT + stg_u * SFDOT_STG
                                              + static_cast<uint32_t>((lt * 8 + g) * 8 + qc * 4);
                            nvfp4_omma_dp_loop<N_DP_V, N_DN_V, 16 * 64, 32 * 8, true, false, false>(
                                dv_acc, pa0, pa1, pa2, pa3, sfp_reg, sdot_kc, sfdot_kc
                            );

                            attn_zero_acc4<8>(st_acc);
                            nvfp4_dkv_kv_q_mma<DV_PAD, N_DV, CACHE_V>(
                                st_acc, sbase, OFF_SV_LD, OFF_SFV_L, v_reg, sfv_reg_kv,
                                OFF_SDO, OFF_SFDO, stg_u, SDO_STG, SFDO_STG,
                                qc, k_row_off, b_lrow, b_lcol, lane, g, lt, t0
                            );

                            nvfp4_dkv_quant_dst_fast(
                                st_acc, sm_scale, sld_base, q_row_base, p_bf16,
                                pa0, pa1, pa2, pa3, sfp_reg, lt, t0
                            );

                            uint32_t sqt_kc = (sbase + OFF_SQT + stg_u * SQT_STG
                                            + static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol)))
                                            ^ static_cast<uint32_t>(qc * 32);
                            uint32_t sfqt_kc = sbase + OFF_SFQT + stg_u * SFQT_STG
                                             + static_cast<uint32_t>((lt * 8 + g) * 8 + qc * 4);
                            nvfp4_omma_dp_loop<N_DP_K, N_DN_K, 16 * 64, 32 * 8, true, false, false>(
                                dk_acc, pa0, pa1, pa2, pa3, sfp_reg, sqt_kc, sfqt_kc
                            );
                        }
                    }
                }
                attn_release_smem(sbase + OFF_MBAR + static_cast<uint32_t>(4 + buf) * 8u);
                if (++buf == N_STG) {
                    buf = 0;
                    c_par ^= 1;
                }
            }
            if constexpr (!CACHE_V) {
                attn_release_smem(sbase + OFF_MBAR + 8u);
            }
        }

        bool use_red = (n_splits > 1);
        if (!use_red || e_max > 0) {
            int rk_hi = kt_cur * BK + k_row_off + g;
            int rk_lo = rk_hi + 8;
            float out_sc = ATTN_PRESCALE_INV * ((e_max > 0) ? __uint_as_float(static_cast<uint32_t>(e_max) << 23) : 0.0f);
            nvfp4_bwd_store_or_red_bf16_pair_256<N_DN_K>(dK_out, dk_acc, out_sc, rk_hi, rk_lo, T, H_k, hk_cur, 0, D_k, lt, use_red);
            nvfp4_bwd_store_or_red_bf16_pair_256<N_DN_V>(dV_out, dv_acc, out_sc, rk_hi, rk_lo, T, H_k, hk_cur, 0, D_v, lt, use_red);
        }
        w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    }
}

#define DEFINE_ATTN_BWD_DKV_EX(NAME, DKP, DVP, BK, NCW, KVM, MIN_CTA, PREGS, CREGS) \
extern "C" __global__ __launch_bounds__((NCW + 4) * 32, MIN_CTA) void NAME( \
    const uint8_t* k4, const uint8_t* sfk, const uint8_t* v4, const uint8_t* sfv, \
    const uint8_t* q4, const uint8_t* sfq, const uint8_t* do4, const uint8_t* sfdo, \
    const uint8_t* qt4, const uint8_t* sfqt, const uint8_t* dot4, const uint8_t* sfdot, \
    const float2* ld_ht, const uint8_t* do_exp, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dk, __nv_bfloat16* dv, \
    int T, int T_pad, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap, int n_splits \
) { \
    attn_nvfp4_bwd_dkv_opt_impl<DKP, DVP, BK, NCW, KVM, PREGS, CREGS>( \
        k4, sfk, v4, sfv, q4, sfq, do4, sfdo, qt4, sfqt, dot4, sfdot, ld_ht, do_exp, ds, de, dk, dv, \
        T, T_pad, Hq, Hk, Dk, Dv, causal, win, scale, cap, n_splits \
    ); \
}

#define DEFINE_ATTN_BWD_DKV(NAME, DP, BK, NCW, KVM, MIN_CTA, PREGS, CREGS) \
    DEFINE_ATTN_BWD_DKV_EX(NAME, DP, DP, BK, NCW, KVM, MIN_CTA, PREGS, CREGS)

DEFINE_ATTN_BWD_DKV(mt_attn_nvfp4_bwd_dkv_d64,           64,  64, 4, 2, 2, 32, 224)
DEFINE_ATTN_BWD_DKV(mt_attn_nvfp4_bwd_dkv_d96,           96, 128, 8, 2, 1, 40, 232)
DEFINE_ATTN_BWD_DKV(mt_attn_nvfp4_bwd_dkv_d128,         128, 128, 8, 0, 1, 40, 232)
DEFINE_ATTN_BWD_DKV_EX(mt_attn_nvfp4_bwd_dkv_d96_v64,    96,  64, 128, 8, 2, 1, 40, 232)
DEFINE_ATTN_BWD_DKV_EX(mt_attn_nvfp4_bwd_dkv_d128_v64,  128,  64, 128, 8, 2, 1, 40, 232)
DEFINE_ATTN_BWD_DKV_EX(mt_attn_nvfp4_bwd_dkv_d128_v96,  128,  96, 128, 8, 2, 1, 40, 232)
