// SM121A (Blackwell GB10) Tensor Core Flex-Attention Backward dQ (NVFP4 Dense, d64 / d96 / d128).
// - 2-slot pipelined Hardware CLC, hk-outer L2 reuse, PDL, uniform warp producer (UR)
// - PTX 9.4 read-release proxy fence, fused-FFMA softmax, pure hardware F2FP (NO-SR)
// - Per-tile UE8M0 dO exponent + LD_ht zero-sum d_sc overwrite + 0 B spills

#include "attention/nvfp4/nvfp4_narrow_bwd.cuh"

template <int DK_PAD, int DV_PAD, int BQ, int N_COMP_W, int N_STG, int PROD_REGS, int COMP_REGS, bool PING_PONG>
__device__ __forceinline__ void attn_nvfp4_bwd_dq_opt_impl(
    const uint8_t* __restrict__ Q_fp4, const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp4, const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp4, const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ KT_fp4, const uint8_t* __restrict__ SFKT,
    float2*        __restrict__ LD_ht,
    const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    int T, int T_pad, int H_q, int H_k, int D_k,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BK = 128;
    constexpr int ROW_BK = DK_PAD / 2;
    constexpr int ROW_BV = DV_PAD / 2;
    constexpr int SF_STRK = (DK_PAD == 64) ? 4 : 8;
    constexpr int SF_STRV = (DV_PAD == 64) ? 4 : 8;
    constexpr int N_DK = (DK_PAD + 63) / 64;
    constexpr int N_DV = (DV_PAD + 63) / 64;
    constexpr int N_DN_K = DK_PAD / 8;
    constexpr int N_DP_K = DK_PAD / 16;
    constexpr int SQ_B = BQ * ROW_BK;
    constexpr int SDO_B = BQ * ROW_BV;
    constexpr int SSFQ_B = BQ * SF_STRK;
    constexpr int SSFDO_B = BQ * SF_STRV;
    constexpr int Q_TX_B = SQ_B + SDO_B + SSFQ_B + SSFDO_B;
    constexpr int SK_STG = BK * ROW_BK;
    constexpr int SV_STG = BK * ROW_BV;
    constexpr int SKT_STG = DK_PAD * 64;
    constexpr int SFK_STG = BK * SF_STRK;
    constexpr int SFV_STG = BK * SF_STRV;
    constexpr int SFKT_STG = DK_PAD * 8;
    constexpr int KV_TX_B = SK_STG + SV_STG + SKT_STG + SFK_STG + SFV_STG + SFKT_STG;
    constexpr int OFF_SQ = 0;
    constexpr int OFF_SDO = SQ_B;
    constexpr int OFF_SSFQ = SQ_B + SDO_B;
    constexpr int OFF_SSFDO = OFF_SSFQ + SSFQ_B;
    constexpr int OFF_SK = (OFF_SSFDO + SSFDO_B + 127) & ~127;
    constexpr int OFF_SV = OFF_SK + N_STG * SK_STG;
    constexpr int OFF_SKT = OFF_SV + N_STG * SV_STG;
    constexpr int OFF_SSFK = OFF_SKT + N_STG * SKT_STG;
    constexpr int OFF_SSFV = OFF_SSFK + N_STG * SFK_STG;
    constexpr int OFF_SSFKT = OFF_SSFV + N_STG * SFV_STG;
    constexpr int OFF_MBAR = OFF_SSFKT + N_STG * SFKT_STG;
    constexpr uint32_t OFF_CLC = static_cast<uint32_t>((OFF_MBAR + 16 + N_STG * 16 + 15) & ~15);
    constexpr bool SC_IN_SMEM = (BQ == 128);
    constexpr uint32_t OFF_SC = OFF_CLC + ATTN_CLC_SMEM_BYTES;
    constexpr uint32_t SC_BYTES = SC_IN_SMEM ? static_cast<uint32_t>(N_COMP_W * 8 * 32 * 4) : 0u;
    static_assert(OFF_SC + SC_BYTES <= (BQ == 64 ? 49152 : 101376), "NVFP4 dQ SMEM exceeded");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    nvfp4_init_stage_mbars<N_STG>(sbase, static_cast<uint32_t>(OFF_MBAR), OFF_CLC, static_cast<uint32_t>(N_COMP_W), tid);

    if (wid >= N_COMP_W) {
        ptx_setmaxnreg_dec<PROD_REGS>();
        if (wid == N_COMP_W) {
            int n_qt = (T + BQ - 1) / BQ;
            int n_kt = (T + BK - 1) >> 7;
            int n_qt128 = (T + 127) >> 7;
            int G = H_q / H_k;
            int p_st = 0;
            int p_epar = 0;
            int p_total = 0;
            int q_seq = 0;
            int q_dpar = 0;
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
                int qt, hq, hk, ks, ke, sd_, ds_, de_;
                nvfp4_decode_q_tile<BQ, BK>(
                    w, n_qt, n_kt, G, T, causal, window_size, doc_start, doc_end,
                    qt, hq, hk, ks, ke, sd_, ds_, de_
                );
                if (ks < ke) {
                    if (q_seq > 0) {
                        if (ptx_elect_sync()) {
                            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, static_cast<uint32_t>(q_dpar));
                        }
                        ptx_bar_warp_sync();
                        q_dpar ^= 1;
                    }
                    if (ptx_elect_sync()) {
                        uint32_t mb0 = sbase + OFF_MBAR;
                        uint64_t pol_ef = ptx_createpolicy_l2_evict_first();
                        ptx_mbar_arrive_expect_tx_release_cta(mb0, Q_TX_B);
                        if constexpr (BQ == 128) {
                            int64_t qid = static_cast<int64_t>(hq) * n_qt128 + qt;
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ, Q_fp4 + qid * SQ_B, SQ_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SDO, dO_fp4 + qid * SDO_B, SDO_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ, SFQ + qid * SSFQ_B, SSFQ_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFDO, SFdO + qid * SSFDO_B, SSFDO_B, mb0, pol_ef);
                        } else {
                            int64_t qid = static_cast<int64_t>(hq) * n_qt128 + (qt >> 1);
                            int64_t roff = qid * 128 + (qt & 1) * 64;
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ, Q_fp4 + roff * ROW_BK, SQ_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SDO, dO_fp4 + roff * ROW_BV, SDO_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ, SFQ + roff * SF_STRK, SSFQ_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFDO, SFdO + roff * SF_STRV, SSFDO_B, mb0, pol_ef);
                        }
                    }
                    ptx_bar_warp_sync();
                    ++q_seq;
                    int64_t kv_hb = static_cast<int64_t>(hk) * n_kt;
                    for (int kt = ks; kt < ke; ++kt) {
                        if (p_total >= N_STG) {
                            if (ptx_elect_sync()) {
                                ptx_mbar_wait_parity_acquire_cta(
                                    sbase + OFF_MBAR + static_cast<uint32_t>(2 + N_STG + p_st) * 8u,
                                    static_cast<uint32_t>(p_epar)
                                );
                            }
                            ptx_bar_warp_sync();
                        }
                        if (ptx_elect_sync()) {
                            int64_t kvid = kv_hb + kt;
                            uint64_t pol = ptx_createpolicy_l2_evict_last();
                            uint32_t mb_f = sbase + OFF_MBAR + static_cast<uint32_t>(2 + p_st) * 8u;
                            ptx_mbar_arrive_expect_tx_release_cta(mb_f, KV_TX_B);
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SK + p_st * SK_STG, K_fp4 + kvid * SK_STG, SK_STG, mb_f, pol
                            );
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SV + p_st * SV_STG, V_fp4 + kvid * SV_STG, SV_STG, mb_f, pol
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
                        }
                        ptx_bar_warp_sync();
                        if (++p_st == N_STG) {
                            p_st = 0;
                            if (p_total >= N_STG) p_epar ^= 1;
                        }
                        ++p_total;
                    }
                }
                w = attn_clc_producer_next(sbase + OFF_CLC, clc_tid_ptr, seq, clc_par0, clc_par1, done_par0, done_par1);
            }
        }
        return;
    }

    ptx_setmaxnreg_inc<COMP_REGS>();
    int n_qt = (T + BQ - 1) / BQ;
    int n_kt = (T + BK - 1) >> 7;
    int n_qt128 = (T + 127) >> 7;
    int G = H_q / H_k;
    int wg = wid >> 2;
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int q_row_off = wid * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    uint32_t k_base_dk0 = sbase + OFF_SK + static_cast<uint32_t>(swz_nvfp4_row<ROW_BK>(b_lrow, b_lcol));
    uint32_t v_base_dv0 = sbase + OFF_SV + static_cast<uint32_t>(swz_nvfp4_row<ROW_BV>(b_lrow, b_lcol));
    uint32_t kt_base_s = sbase + OFF_SKT + static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
    uint32_t sfk_base_s = sbase + OFF_SSFK + static_cast<uint32_t>((lt * 8 + g) * SF_STRK);
    uint32_t sfv_base_s = sbase + OFF_SSFV + static_cast<uint32_t>((lt * 8 + g) * SF_STRV);
    uint32_t sfkt_base_s = sbase + OFF_SSFKT + static_cast<uint32_t>((lt * 8 + g) * 8);

    int buf = 0;
    int c_par = 0;
    int q_par = 0;
    int c_seq = 0;
    int w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    ptx_pdl_wait();

    while (w >= 0) {
        int qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de;
        nvfp4_decode_q_tile<BQ, BK>(
            w, n_qt, n_kt, G, T, causal, window_size, doc_start, doc_end,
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
        float dq_acc[4][N_DN_K];
        attn_zero_acc4<N_DN_K>(dq_acc);

        if (kt_start < kt_end) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(q_par));
            q_par ^= 1;
            uint32_t q_s0_dk0 = sbase + OFF_SQ + static_cast<uint32_t>(
                swz_nvfp4_row<ROW_BK>(q_row_off + (lane & 15), ((lane >> 4) & 1) << 4)
            );
            uint32_t sfq_s = sbase + OFF_SSFQ + static_cast<uint32_t>((q_row_off + g + 8 * t0) * SF_STRK);
            uint32_t do_s0_dv0 = sbase + OFF_SDO + static_cast<uint32_t>(
                swz_nvfp4_row<ROW_BV>(q_row_off + (lane & 15), ((lane >> 4) & 1) << 4)
            );
            uint32_t sfdo_s = sbase + OFF_SSFDO + static_cast<uint32_t>((q_row_off + g + 8 * t0) * SF_STRV);
            uint32_t q_reg[4][N_DK];
            uint32_t do_reg[4][N_DV];
            uint32_t sfq_reg[N_DK];
            uint32_t sfdo_reg[N_DV];
            ptx_ldmatrix_x4_saddr(q_reg[0][0], q_reg[1][0], q_reg[2][0], q_reg[3][0], q_s0_dk0);
            ptx_ldmatrix_x4_saddr(do_reg[0][0], do_reg[1][0], do_reg[2][0], do_reg[3][0], do_s0_dv0);
            sfq_reg[0] = ptx_lds_u32(sfq_s);
            sfdo_reg[0] = ptx_lds_u32(sfdo_s);
            if constexpr (DK_PAD == 128) {
                ptx_ldmatrix_x4_saddr(q_reg[0][1], q_reg[1][1], q_reg[2][1], q_reg[3][1], q_s0_dk0 ^ 32u);
                sfq_reg[1] = ptx_lds_u32(sfq_s + 4u);
            } else if constexpr (DK_PAD == 96) {
                uint32_t q_s0_dk1 = sbase + OFF_SQ + static_cast<uint32_t>(128 * 32 + (q_row_off + (lane & 15)) * 16);
                ptx_ldmatrix_x2_saddr(q_reg[0][1], q_reg[1][1], q_s0_dk1);
                q_reg[2][1] = 0u;
                q_reg[3][1] = 0u;
                sfq_reg[1] = ptx_lds_u32(sfq_s + 4u);
            }
            if constexpr (DV_PAD == 128) {
                ptx_ldmatrix_x4_saddr(do_reg[0][1], do_reg[1][1], do_reg[2][1], do_reg[3][1], do_s0_dv0 ^ 32u);
                sfdo_reg[1] = ptx_lds_u32(sfdo_s + 4u);
            } else if constexpr (DV_PAD == 96) {
                uint32_t do_s0_dv1 = sbase + OFF_SDO + static_cast<uint32_t>(128 * 32 + (q_row_off + (lane & 15)) * 16);
                ptx_ldmatrix_x2_saddr(do_reg[0][1], do_reg[1][1], do_s0_dv1);
                do_reg[2][1] = 0u;
                do_reg[3][1] = 0u;
                sfdo_reg[1] = ptx_lds_u32(sfdo_s + 4u);
            }
            attn_release_smem(sbase + OFF_MBAR + 8u);

            if constexpr (PING_PONG) {
                if (wg == 1) ptx_bar_sync(1, 256);
            }

            for (int kt = kt_start; kt < kt_end; ++kt) {
                ptx_mbar_wait_parity_acquire_cta(
                    sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u,
                    static_cast<uint32_t>(c_par)
                );
                int k0 = kt * BK;
                int k1 = k0 + BK;
                bool is_full = (single_doc != 0) && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                            && (!causal || (k1 - 1) <= q0)
                            && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);
                uint32_t k_stg_dk0 = k_base_dk0 + static_cast<uint32_t>(buf * SK_STG);
                uint32_t sfk_stg_s = sfk_base_s + static_cast<uint32_t>(buf * SFK_STG);
                uint32_t v_stg_dv0 = v_base_dv0 + static_cast<uint32_t>(buf * SV_STG);
                uint32_t sfv_stg_s = sfv_base_s + static_cast<uint32_t>(buf * SFV_STG);

                #pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    float s_acc[4][8];
                    attn_zero_acc4<8>(s_acc);
                    uint32_t k_kc_dk0 = k_stg_dk0 + static_cast<uint32_t>(kc * 64 * ((DK_PAD == 96) ? 32 : ROW_BK));
                    uint32_t sfk_kc_s = sfk_stg_s + static_cast<uint32_t>(kc * 64 * SF_STRK);
                    #pragma unroll
                    for (int dk = 0; dk < N_DK; ++dk) {
                        uint32_t sfk0 = ptx_lds_u32(sfk_kc_s + static_cast<uint32_t>(dk * 4));
                        uint32_t sfk1 = ptx_lds_u32(sfk_kc_s + static_cast<uint32_t>(32 * SF_STRK + dk * 4));
                        if constexpr (DK_PAD == 96) {
                            if (dk == 0) {
                                nvfp4_omma_wp4_db<32>(
                                    s_acc, q_reg[0][dk], q_reg[1][dk], q_reg[2][dk], q_reg[3][dk],
                                    sfq_reg[dk], k_kc_dk0, sfk0, sfk1
                                );
                            } else {
                                uint32_t k_kc_dk1 = sbase + OFF_SK + static_cast<uint32_t>(
                                    buf * SK_STG + 128 * 32 + (kc * 64 + (lane & 15)) * 16
                                );
                                nvfp4_omma_wp4_x2_db<16>(
                                    s_acc, q_reg[0][dk], q_reg[1][dk], q_reg[2][dk], q_reg[3][dk],
                                    sfq_reg[dk], k_kc_dk1, sfk0, sfk1
                                );
                            }
                        } else {
                            uint32_t k_dk_s = (dk == 0) ? k_kc_dk0 : (k_kc_dk0 ^ 32u);
                            nvfp4_omma_wp4_db<ROW_BK>(
                                s_acc, q_reg[0][dk], q_reg[1][dk], q_reg[2][dk], q_reg[3][dk],
                                sfq_reg[dk], k_dk_s, sfk0, sfk1
                            );
                        }
                    }

                    if constexpr (PING_PONG) {
                        if (wg == 0) ptx_bar_arrive(1, 256);
                        else ptx_bar_arrive(2, 256);
                    }

                    uint32_t p_bf16[2][8];
                    uint32_t c_e4m3[8];
                    uint32_t sc_warp_s = sbase + OFF_SC + static_cast<uint32_t>((wid * 256 + lane) * 4);
                    bool active = nvfp4_dq_scores_to_pbf16<SC_IN_SMEM>(
                        s_acc, p_bf16, c_e4m3, sc_warp_s, L_hi, L_lo,
                        is_full, k0 + kc * 64, r_hi, r_lo, T, causal, window_size,
                        sm_scale, softcap, doc_start, doc_end, lt
                    );

                    if constexpr (PING_PONG) {
                        if (wg == 0) ptx_bar_sync(2, 256);
                        else ptx_bar_sync(1, 256);
                    }

                    if (active) {
                        attn_zero_acc4<8>(s_acc);
                        uint32_t v_kc_dv0 = v_stg_dv0 + static_cast<uint32_t>(kc * 64 * ((DV_PAD == 96) ? 32 : ROW_BV));
                        uint32_t sfv_kc_s = sfv_stg_s + static_cast<uint32_t>(kc * 64 * SF_STRV);
                        #pragma unroll
                        for (int dv = 0; dv < N_DV; ++dv) {
                            uint32_t sfv0 = ptx_lds_u32(sfv_kc_s + static_cast<uint32_t>(dv * 4));
                            uint32_t sfv1 = ptx_lds_u32(sfv_kc_s + static_cast<uint32_t>(32 * SF_STRV + dv * 4));
                            if constexpr (DV_PAD == 96) {
                                if (dv == 0) {
                                    nvfp4_omma_wp4_db<32>(
                                        s_acc, do_reg[0][dv], do_reg[1][dv], do_reg[2][dv], do_reg[3][dv],
                                        sfdo_reg[dv], v_kc_dv0, sfv0, sfv1
                                    );
                                } else {
                                    uint32_t v_kc_dv1 = sbase + OFF_SV + static_cast<uint32_t>(
                                        buf * SV_STG + 128 * 32 + (kc * 64 + (lane & 15)) * 16
                                    );
                                    nvfp4_omma_wp4_x2_db<16>(
                                        s_acc, do_reg[0][dv], do_reg[1][dv], do_reg[2][dv], do_reg[3][dv],
                                        sfdo_reg[dv], v_kc_dv1, sfv0, sfv1
                                    );
                                }
                            } else {
                                uint32_t v_dv_s = (dv == 0) ? v_kc_dv0 : (v_kc_dv0 ^ 32u);
                                nvfp4_omma_wp4_db<ROW_BV>(
                                    s_acc, do_reg[0][dv], do_reg[1][dv], do_reg[2][dv], do_reg[3][dv],
                                    sfdo_reg[dv], v_dv_s, sfv0, sfv1
                                );
                            }
                        }
                    }

                    if constexpr (PING_PONG) {
                        if (wg == 0) ptx_bar_arrive(1, 256);
                        else ptx_bar_arrive(2, 256);
                    }

                    uint32_t da0 = 0u, da1 = 0u, da2 = 0u, da3 = 0u, sfds_reg = 0u;
                    if (active) {
                        nvfp4_dq_quant_ds_fast<SC_IN_SMEM>(
                            s_acc, p_bf16, c_e4m3, sc_warp_s, D_hi, D_lo, sm_scale, softcap,
                            d_sc_hi, d_sc_lo, da0, da1, da2, da3, sfds_reg, lt, t0
                        );
                    }

                    if constexpr (PING_PONG) {
                        if (wg == 0) ptx_bar_sync(2, 256);
                        else ptx_bar_sync(1, 256);
                    }

                    if (active) {
                        uint32_t sfkt_stg = sfkt_base_s + static_cast<uint32_t>(buf * SFKT_STG + kc * 4);
                        uint32_t kt_kc_s = (kt_base_s + static_cast<uint32_t>(buf * SKT_STG))
                                         ^ static_cast<uint32_t>(kc * 32);
                        nvfp4_omma_dp_loop<N_DP_K, N_DN_K, 16 * 64, 32 * 8, true, false, true>(
                            dq_acc, da0, da1, da2, da3, sfds_reg, kt_kc_s, sfkt_stg
                        );
                    }
                }
                attn_release_smem(sbase + OFF_MBAR + static_cast<uint32_t>(2 + N_STG + buf) * 8u);
                if (++buf == N_STG) {
                    buf = 0;
                    c_par ^= 1;
                }
            }
            if constexpr (PING_PONG) {
                if (wg == 0) ptx_bar_sync(1, 256);
            }
        }

        d_sc_hi = attn_quad_sum_f32(d_sc_hi);
        d_sc_lo = attn_quad_sum_f32(d_sc_lo);
        if (lt == 0) {
            if (r_hi < T) LD_ht[static_cast<int64_t>(hq) * T_pad + r_hi].y = d_sc_hi;
            if (r_lo < T) LD_ht[static_cast<int64_t>(hq) * T_pad + r_lo].y = d_sc_lo;
        }
        int qt128 = (BQ == 128) ? qt : (qt >> 1);
        uint8_t eb = do_exp_tile[static_cast<int64_t>(hq) * n_qt128 + qt128];
        float out_sc = ATTN_PRESCALE_INV * ((eb != 0u) ? __uint_as_float(static_cast<uint32_t>(eb) << 23) : 0.0f);
        nvfp4_bwd_store_bf16_pair_256<N_DN_K>(dQ_out, dq_acc, out_sc, r_hi, r_lo, T, H_q, hq, 0, D_k, lt);
        w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    }
    ptx_bar_sync(3, N_COMP_W * 32);
    if (wid == 0 && lane == 0) ptx_pdl_launch_dependents();
}

#define DEFINE_ATTN_BWD_DQ_EX(NAME, DKP, DVP, BQ, NCW, NSTG, MIN_CTA, PREGS, CREGS, PP) \
extern "C" __global__ __launch_bounds__((NCW + 4) * 32, MIN_CTA) void NAME( \
    const uint8_t* q4, const uint8_t* sfq, const uint8_t* do4, const uint8_t* sfdo, \
    const uint8_t* k4, const uint8_t* sfk, const uint8_t* v4, const uint8_t* sfv, \
    const uint8_t* kt4, const uint8_t* sfkt, float2* ld_ht, const uint8_t* do_exp, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dq, \
    int T, int T_pad, int Hq, int Hk, int Dk, int causal, int win, float scale, float cap \
) { \
    attn_nvfp4_bwd_dq_opt_impl<DKP, DVP, BQ, NCW, NSTG, PREGS, CREGS, PP>( \
        q4, sfq, do4, sfdo, k4, sfk, v4, sfv, kt4, sfkt, ld_ht, do_exp, ds, de, dq, \
        T, T_pad, Hq, Hk, Dk, causal, win, scale, cap \
    ); \
}

#define DEFINE_ATTN_BWD_DQ(NAME, DP, BQ, NCW, NSTG, MIN_CTA, PREGS, CREGS, PP) \
    DEFINE_ATTN_BWD_DQ_EX(NAME, DP, DP, BQ, NCW, NSTG, MIN_CTA, PREGS, CREGS, PP)

DEFINE_ATTN_BWD_DQ(mt_attn_nvfp4_bwd_dq_d64,           64,  64, 4, 3, 2, 24, 232, false)
DEFINE_ATTN_BWD_DQ(mt_attn_nvfp4_bwd_dq_d96,           96, 128, 8, 3, 1, 40, 232, false)
DEFINE_ATTN_BWD_DQ(mt_attn_nvfp4_bwd_dq_d128,         128, 128, 8, 2, 1, 24, 240, false)
DEFINE_ATTN_BWD_DQ_EX(mt_attn_nvfp4_bwd_dq_d96_v64,    96,  64, 128, 8, 3, 1, 40, 232, false)
DEFINE_ATTN_BWD_DQ_EX(mt_attn_nvfp4_bwd_dq_d128_v64,  128,  64, 128, 8, 3, 1, 40, 232, false)
DEFINE_ATTN_BWD_DQ_EX(mt_attn_nvfp4_bwd_dq_d128_v96,  128,  96, 128, 8, 2, 1, 40, 232, false)
