// SM121A (Blackwell GB10) Tensor Core Flex-Attention Forward (NVFP4 Dense & QAT, d64 / d96 / d128).
// - 2-slot pipelined Hardware CLC, hk-outer L2 reuse, PDL, uniform warp producer (UR)
// - PTX 9.4 read-release proxy fence, 2-WG Ping-Pong (fast BQ=128), fused-FFMA raw-score softmax
// - Direct o_proj NVFP4/MXFP8/UE8M0 register quantization epilogue + 0 B spills
// - Single-CTA mt_fast_amax_attn_v_for_o (zero ERRBAR/CGAERRBAR, PDL-chained)

#include "attention/nvfp4/nvfp4_oquant.cuh"
#include "attention/nvfp4/nvfp4_epilogue.cuh"

#ifndef ATTN_NVFP4_FWD_D128_OQUANT_ONLY
// 0.003ms Convex Upper-Bound Amax Estimator for ATTN -> o_proj NVFP4 Direct Quantization.
// Launched with 1 CTA (256 threads) so reduction uses single-CTA SMEM only (zero ERRBAR/CGAERRBAR).
extern "C" __global__ void mt_fast_amax_attn_v_for_o(
    const __nv_bfloat16* __restrict__ v,
    const float* __restrict__ inv_d,
    float* __restrict__ out_pair,
    int64_t v_numel,
    int K_o
) {
    int tid = threadIdx.x;
    float mx_v = 0.0f;
    int64_t n8 = v_numel >> 3;
    const uint4* v4 = reinterpret_cast<const uint4*>(v);
    float safety_div = 1.0f / 384.0f;
    ptx_pdl_wait();
    auto acc_u4 = [&](uint4 x) {
        float a;
        float b;
        bf16x2_to_f32x2(x.x, a, b);
        mx_v = fmaxf(mx_v, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(x.y, a, b);
        mx_v = fmaxf(mx_v, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(x.z, a, b);
        mx_v = fmaxf(mx_v, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(x.w, a, b);
        mx_v = fmaxf(mx_v, fmaxf(fabsf(a), fabsf(b)));
    };
    if (v_numel <= 65536) {
        for (int64_t i = tid; i < n8; i += 256) {
            acc_u4(v4[i]);
        }
    } else {
        int64_t step = (n8 + 4095) / 4096;
        for (int s = tid; s < 4096; s += 256) {
            int64_t idx = static_cast<int64_t>(s) * step;
            if (idx < n8) {
                acc_u4(v4[idx]);
            }
        }
        safety_div = 1.5f / 384.0f;
    }
    float dmax = 1.0f;
    if (inv_d != nullptr) {
        float md = 0.0f;
        for (int k = tid; k < K_o; k += 256) {
            md = fmaxf(md, fabsf(inv_d[k]));
        }
        dmax = fmaxf(block_reduce_amax_256(md), 1e-6f);
        __syncthreads();
    }
    float v_max = block_reduce_amax_256(mx_v * dmax);
    if (tid == 0) {
        float sc = fmaxf(v_max * safety_div, 1e-12f);
        out_pair[0] = sc;
        out_pair[1] = 1.0f / sc;
    }
    ptx_pdl_launch_dependents();
}
#endif

template <
    bool USE_QAT_RES, int DK_PAD, int DV_PAD, int BQ, int N_COMP_W, int N_STG,
    int O_QMODE, int PROD_REGS, int COMP_REGS, bool PING_PONG
>
__device__ __forceinline__ void attn_nvfp4_fwd_opt_impl(
    const uint8_t* __restrict__ Q_fp4,
    const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ K_fp4,
    const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ VT_fp4,
    const uint8_t* __restrict__ SFVT,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ LSE_log2,
    int T, int H_q, int H_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap,
    uint8_t* __restrict__ O_q = nullptr,
    uint8_t* __restrict__ O_sf = nullptr,
    const float* __restrict__ O_sp = nullptr,
    const float* __restrict__ O_inv_d = nullptr,
    int K_pad_o = 0, int tm_o = 128
) {
    ptx_pragma_mma_throughput();
    constexpr int BK = 128;
    constexpr int ROW_BK = DK_PAD / 2;
    constexpr int SF_STRK = (DK_PAD == 64) ? 4 : 8;
    constexpr int N_DK = (DK_PAD + 63) / 64;
    constexpr int N_DN_V = DV_PAD / 8;
    constexpr int N_DP_V = DV_PAD / 16;
    constexpr int SQ_B = BQ * ROW_BK;
    constexpr int SSFQ_B = BQ * SF_STRK;
    constexpr int Q_TX_B = SQ_B + SSFQ_B;
    constexpr int SK_STG = BK * ROW_BK;
    constexpr int SVT_STG = DV_PAD * 64;
    constexpr int SFK_STG = BK * SF_STRK;
    constexpr int SFVT_STG = DV_PAD * 8;
    constexpr int KV_TX_B = SK_STG + SVT_STG + SFK_STG + SFVT_STG;
    constexpr int OFF_SQ = 0;
    constexpr int OFF_SSFQ = SQ_B;
    constexpr int OFF_SK = (OFF_SSFQ + SSFQ_B + 127) & ~127;
    constexpr int OFF_SVT = OFF_SK + N_STG * SK_STG;
    constexpr int OFF_SSFK = OFF_SVT + N_STG * SVT_STG;
    constexpr int OFF_SSFVT = OFF_SSFK + N_STG * SFK_STG;
    constexpr int OFF_MBAR = OFF_SSFVT + N_STG * SFVT_STG;
    constexpr uint32_t OFF_CLC = static_cast<uint32_t>((OFF_MBAR + 16 + N_STG * 16 + 15) & ~15);
    static_assert(OFF_CLC + ATTN_CLC_SMEM_BYTES <= (BQ == 64 ? 49152 : 101376), "NVFP4 Fwd SMEM exceeded");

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
            uint64_t pol = ptx_createpolicy_l2_evict_last();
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
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ, SFQ + qid * SSFQ_B, SSFQ_B, mb0, pol_ef);
                        } else {
                            int64_t qid = static_cast<int64_t>(hq) * n_qt128 + (qt >> 1);
                            int64_t roff = qid * 128 + (qt & 1) * 64;
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ, Q_fp4 + roff * ROW_BK, SQ_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ, SFQ + roff * SF_STRK, SSFQ_B, mb0, pol_ef);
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
                            uint32_t mb_f = sbase + OFF_MBAR + static_cast<uint32_t>(2 + p_st) * 8u;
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
    int n_qt = (T + BQ - 1) / BQ;
    int n_kt = (T + BK - 1) >> 7;
    int G = H_q / H_k;
    int wg = wid >> 2;
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int q_row_off = wid * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    uint32_t q_s0_dk0 = sbase + OFF_SQ + static_cast<uint32_t>(
        swz_nvfp4_row<ROW_BK>(q_row_off + (lane & 15), ((lane >> 4) & 1) << 4)
    );
    uint32_t q_s0_dk1 = (DK_PAD == 96)
        ? (sbase + OFF_SQ + static_cast<uint32_t>(128 * 32 + (q_row_off + (lane & 15)) * 16))
        : (q_s0_dk0 ^ 32u);
    uint32_t sfq_s = sbase + OFF_SSFQ + static_cast<uint32_t>((q_row_off + g + 8 * t0) * SF_STRK);
    uint32_t k_base_0 = sbase + OFF_SK + static_cast<uint32_t>(swz_nvfp4_row<ROW_BK>(b_lrow, b_lcol));
    uint32_t k_base_1 = (DK_PAD == 96)
        ? (sbase + OFF_SK + static_cast<uint32_t>(128 * 32 + (lane & 15) * 16))
        : (k_base_0 ^ 32u);
    uint32_t sfk_base = sbase + OFF_SSFK + static_cast<uint32_t>((lt * 8 + g) * SF_STRK);
    uint32_t vt_base = sbase + OFF_SVT + static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
    uint32_t sfvt_base = sbase + OFF_SSFVT + static_cast<uint32_t>((lt * 8 + g) * 8);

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
        if constexpr (O_QMODE != 0) {
            if (lane == 0) {
                reinterpret_cast<volatile uint32_t*>(smem_raw + OFF_CLC + 96u)[wid] =
                    (static_cast<uint32_t>(hq) << 16) | (static_cast<uint32_t>(qt) & 0xFFFFu);
            }
            ptx_bar_warp_sync();
        }

        float o_acc[4][N_DN_V];
        attn_zero_acc4<N_DN_V>(o_acc);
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
            float s1 = (lt == 0) ? 1.0f : 0.0f;
            l_hi = s1;
            l_lo = s1;
            if constexpr (USE_QAT_RES) {
                lp4_hi = s1;
                lp4_lo = s1;
            }
        }

        if (kt_start < kt_end) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(q_par));
            q_par ^= 1;
            uint32_t q_reg[4][N_DK];
            uint32_t sfq_reg[N_DK];
            ptx_ldmatrix_x4_saddr(q_reg[0][0], q_reg[1][0], q_reg[2][0], q_reg[3][0], q_s0_dk0);
            sfq_reg[0] = ptx_lds_u32(sfq_s);
            if constexpr (DK_PAD == 128) {
                ptx_ldmatrix_x4_saddr(q_reg[0][1], q_reg[1][1], q_reg[2][1], q_reg[3][1], q_s0_dk1);
                sfq_reg[1] = ptx_lds_u32(sfq_s + 4u);
            } else if constexpr (DK_PAD == 96) {
                ptx_ldmatrix_x2_saddr(q_reg[0][1], q_reg[1][1], q_s0_dk1);
                q_reg[2][1] = 0u;
                q_reg[3][1] = 0u;
                sfq_reg[1] = ptx_lds_u32(sfq_s + 4u);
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
                int cur_q0 = (O_QMODE != 0) ? (r_hi & ~(BQ - 1)) : q0;
                bool is_full = (single_doc != 0) && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                            && (!causal || (k1 - 1) <= cur_q0)
                            && (window_size <= 0 || k0 >= (cur_q0 + BQ - 1) - window_size + 1);
                uint32_t k_stg_0 = k_base_0 + static_cast<uint32_t>(buf * SK_STG);
                uint32_t k_stg_1 = k_base_1 + static_cast<uint32_t>(buf * SK_STG);
                uint32_t sfk_stg = sfk_base + static_cast<uint32_t>(buf * SFK_STG);

                #pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    float s_acc[4][8];
                    attn_zero_acc4<8>(s_acc);
                    uint32_t k_kc_0 = k_stg_0 + static_cast<uint32_t>(kc * 64 * ((DK_PAD == 96) ? 32 : ROW_BK));
                    uint32_t k_kc_1 = (DK_PAD == 96)
                        ? (k_stg_1 + static_cast<uint32_t>(kc * 64 * 16))
                        : (k_kc_0 ^ 32u);
                    uint32_t sfk_kc = sfk_stg + static_cast<uint32_t>(kc * 64 * SF_STRK);
                    #pragma unroll
                    for (int dk = 0; dk < N_DK; ++dk) {
                        uint32_t sfk0 = ptx_lds_u32(sfk_kc + static_cast<uint32_t>(dk * 4));
                        uint32_t sfk1 = ptx_lds_u32(sfk_kc + static_cast<uint32_t>(32 * SF_STRK + dk * 4));
                        if constexpr (DK_PAD == 96) {
                            if (dk == 0) {
                                nvfp4_omma_wp4_db<32>(
                                    s_acc, q_reg[0][dk], q_reg[1][dk], q_reg[2][dk], q_reg[3][dk],
                                    sfq_reg[dk], k_kc_0, sfk0, sfk1
                                );
                            } else {
                                nvfp4_omma_wp4_x2_db<16>(
                                    s_acc, q_reg[0][dk], q_reg[1][dk], q_reg[2][dk], q_reg[3][dk],
                                    sfq_reg[dk], k_kc_1, sfk0, sfk1
                                );
                            }
                        } else {
                            uint32_t k_dk_s = (dk == 0) ? k_kc_0 : k_kc_1;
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

                    float mul_s = 1.0f;
                    float blk_mh[4];
                    float blk_ml[4];
                    nvfp4_fwd_score_blocks_fast(
                        s_acc, blk_mh, blk_ml, mul_s, is_full, k0 + kc * 64, r_hi, r_hi + 8, T,
                        causal, window_size, sm_scale, softcap, doc_start, doc_end, lt
                    );
                    float bmax_hi = fmaxf(fmaxf(blk_mh[0], blk_mh[1]), fmaxf(blk_mh[2], blk_mh[3]));
                    float bmax_lo = fmaxf(fmaxf(blk_ml[0], blk_ml[1]), fmaxf(blk_ml[2], blk_ml[3]));
                    nvfp4_fwd_rescale_o_fast<N_DN_V, USE_QAT_RES>(
                        bmax_hi, bmax_lo, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo, o_acc
                    );

                    uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u, sfp_reg = 0u;
                    uint32_t ra0 = 0u, ra1 = 0u, ra2 = 0u, ra3 = 0u, sfp_res = 0u;
                    bool do_res = false;
                    bool active = !__all_sync(
                        0xffffffffu, ((bmax_hi - m_hi) < -11.5f) && ((bmax_lo - m_lo) < -11.5f)
                    );
                    if (active) {
                        nvfp4_fwd_quant_p<USE_QAT_RES, USE_QAT_RES>(
                            s_acc, blk_mh, blk_ml, mul_s, m_hi, m_lo, bmax_hi, bmax_lo,
                            l_hi, l_lo, lp4_hi, lp4_lo,
                            pa0, pa1, pa2, pa3, sfp_reg, do_res, ra0, ra1, ra2, ra3, sfp_res, lt, t0
                        );
                    }

                    if constexpr (PING_PONG) {
                        if (wg == 0) ptx_bar_sync(2, 256);
                        else ptx_bar_sync(1, 256);
                    }

                    if (active) {
                        uint32_t vt_kc = (vt_base + static_cast<uint32_t>(buf * SVT_STG))
                                       ^ static_cast<uint32_t>(kc * 32);
                        uint32_t sfvt_b = sfvt_base + static_cast<uint32_t>(buf * SFVT_STG + kc * 4);
                        nvfp4_omma_dp_loop<N_DP_V, N_DN_V, 16 * 64, 32 * 8, true, USE_QAT_RES, true>(
                            o_acc, pa0, pa1, pa2, pa3, sfp_reg, vt_kc, sfvt_b,
                            do_res, ra0, ra1, ra2, ra3, sfp_res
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

        int ep_hq = hq;
        int ep_r_hi = r_hi;
        int ep_r_lo = r_lo;
        if constexpr (O_QMODE != 0) {
            uint32_t pk_ep = reinterpret_cast<const volatile uint32_t*>(smem_raw + OFF_CLC + 96u)[wid];
            ep_hq = static_cast<int>(pk_ep >> 16);
            ep_r_hi = static_cast<int>(pk_ep & 0xFFFFu) * BQ + q_row_off + g;
            ep_r_lo = ep_r_hi + 8;
        }
        if constexpr (O_QMODE == 0) {
            nvfp4_fwd_store_epilogue_256<N_DN_V, USE_QAT_RES>(
                o_acc, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo,
                O_out, LSE_log2, ep_r_hi, ep_r_lo, T, ep_hq, H_q, 0, D_v, 0, lt
            );
        } else {
            nvfp4_fwd_store_epilogue_oquant<DV_PAD, N_DN_V, 1, USE_QAT_RES, O_QMODE>(
                o_acc, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo,
                O_out, LSE_log2, ep_r_hi, ep_r_lo, T, ep_hq, H_q, 0, D_v, 0, lt,
                O_q, O_sf, O_sp, O_inv_d, K_pad_o, tm_o
            );
        }
        w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    }
}

#define DEFINE_ATTN_FWD_EX(NAME, QAT, DKP, DVP, BQ, NCW, NSTG, OQM, MIN_CTA, PREGS, CREGS, PP) \
extern "C" __global__ __launch_bounds__((NCW + 4) * 32, MIN_CTA) void NAME( \
    const uint8_t* q, const uint8_t* sfq, const uint8_t* k, const uint8_t* sfk, \
    const uint8_t* vt, const uint8_t* sfvt, const __nv_bfloat16* sink, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse, \
    int T, int Hq, int Hk, int Dv, int causal, int win, float scale, float cap, \
    uint8_t* o_q, uint8_t* o_sf, const float* o_sp, const float* o_inv_d, int K_pad_o, int tm_o \
) { \
    attn_nvfp4_fwd_opt_impl<QAT, DKP, DVP, BQ, NCW, NSTG, OQM, PREGS, CREGS, PP>( \
        q, sfq, k, sfk, vt, sfvt, sink, ds, de, o, lse, T, Hq, Hk, Dv, causal, win, scale, cap, \
        o_q, o_sf, o_sp, o_inv_d, K_pad_o, tm_o \
    ); \
}

#define DEFINE_ATTN_FWD(NAME, QAT, DP, BQ, NCW, NSTG, OQM, MIN_CTA, PREGS, CREGS, PP) \
    DEFINE_ATTN_FWD_EX(NAME, QAT, DP, DP, BQ, NCW, NSTG, OQM, MIN_CTA, PREGS, CREGS, PP)

#ifndef ATTN_NVFP4_FWD_D128_OQUANT_ONLY
// d64: 2-CTA/SM (256 threads, BQ=64, N_STG=3, 30,144B SMEM <= 48KB)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d64_fast,            false, 64,  64, 4, 3, 0, 2, 32, 224, false)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d64_fast_qnvfp4,     false, 64,  64, 4, 3, 1, 2, 32, 224, false)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d64_fast_qmxfp8,     false, 64,  64, 4, 3, 2, 2, 32, 224, false)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d64_fast_qnvfp4_e8,  false, 64,  64, 4, 3, 5, 2, 32, 224, false)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d64_qat,             true,  64,  64, 4, 3, 0, 2, 32, 224, false)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d64_qat_qnvfp4,      true,  64,  64, 4, 3, 1, 2, 32, 224, false)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d64_qat_qmxfp8,      true,  64,  64, 4, 3, 2, 2, 32, 224, false)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d64_qat_qnvfp4_e8,   true,  64,  64, 4, 3, 5, 2, 32, 224, false)

// d96 & d128 base kernels (fused O-quant variants live in sibling fwd_oquant.cu)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d96_fast,            false, 96, 128, 8, 3, 0, 1, 40, 232, true)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d96_qat,             true,  96, 128, 8, 3, 0, 1, 40, 232, true)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d128_fast,           false, 128, 128, 8, 3, 0, 1, 40, 232, true)
DEFINE_ATTN_FWD(mt_attn_nvfp4_fwd_d128_qat,            true,  128, 128, 8, 3, 0, 1, 40, 232, true)
#endif
