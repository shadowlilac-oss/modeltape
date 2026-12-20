// SM121A (Blackwell GB10) 4:8 Sparse Tensor Core Flex-Attention Forward (OMMA.SF.SP.168128).
// Supports d64 (2-CTA/SM), native d96, and d128 with:
// - 2-slot pipelined Hardware CLC, hk-outer L2 reuse, PDL, uniform warp producer (UR)
// - PTX 9.4 read-release proxy fence, fused-FFMA raw-score 3-case top-2 tournament (zero rank math)
// - No Ping-Pong (empirically -15% faster on 2x-rate sparse TC), deferred quad_sum, 0 B spills
#include "attention/nvfp4_sp/nvfp4_sp_common.cuh"
#include "attention/nvfp4/nvfp4_oquant.cuh"

template <
    int D_PAD, int BQ, int N_COMP_W, int N_STG, int O_QMODE,
    int PROD_REGS, int COMP_REGS, bool PING_PONG, bool USE_LP4
>
__device__ __forceinline__ void attn_nvfp4_sp_fwd_opt_impl(
    const uint8_t* __restrict__ Q_fp4, const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ VT_fp4, const uint8_t* __restrict__ SFVT,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out, float* __restrict__ LSE_out,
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
    constexpr int ROW_B = D_PAD / 2;
    constexpr int SF_STR = (D_PAD == 64) ? 4 : 8;
    constexpr int N_DK = (D_PAD + 63) / 64;
    constexpr int N_DN = D_PAD / 8;
    constexpr int N_G32 = (D_PAD + 31) / 32;
    constexpr int SQ_B = BQ * ROW_B;
    constexpr int SSFQ_B = BQ * SF_STR;
    constexpr int Q_TX_B = SQ_B + SSFQ_B;
    constexpr int SK_STG = BK * ROW_B;
    constexpr int SVT_STG = D_PAD * 64;
    constexpr int SFK_STG = BK * SF_STR;
    constexpr int SFVT_STG = D_PAD * 4;
    constexpr int KV_TX_B = SK_STG + SVT_STG + SFK_STG + SFVT_STG;
    constexpr int OFF_SQ = 0;
    constexpr int OFF_SSFQ = SQ_B;
    constexpr int OFF_SK = (OFF_SSFQ + SSFQ_B + 127) & ~127;
    constexpr int OFF_SVT = OFF_SK + N_STG * SK_STG;
    constexpr int OFF_SSFK = OFF_SVT + N_STG * SVT_STG;
    constexpr int OFF_SSFVT = OFF_SSFK + N_STG * SFK_STG;
    constexpr int OFF_MBAR = OFF_SSFVT + N_STG * SFVT_STG;
    constexpr uint32_t OFF_CLC = static_cast<uint32_t>((OFF_MBAR + 16 + N_STG * 16 + 15) & ~15);
    static_assert(OFF_CLC + ATTN_CLC_SMEM_BYTES <= (BQ == 64 ? 49152 : 101376), "SP Fwd SMEM exceeded");
    static_assert(
        AttnRegPoolGuard<(N_COMP_W + 4) * 32, (BQ == 64 ? 2 : 1), N_COMP_W, PROD_REGS, COMP_REGS>::ok,
        "SP Fwd reg pool exceeded"
    );

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_qt = (T + BQ - 1) / BQ;
    int n_kt = (T + BK - 1) >> 7;
    int n_qt128 = (T + 127) >> 7;
    int G = H_q / H_k;

    nvfp4_init_stage_mbars<N_STG>(sbase, OFF_MBAR, OFF_CLC, static_cast<uint32_t>(N_COMP_W), tid);

    if (wid >= N_COMP_W) {
        ptx_setmaxnreg_dec<PROD_REGS>();
        if (wid == N_COMP_W) {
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
                int qt;
                int hq;
                int hk;
                int ks;
                int ke;
                int sd_;
                int ds_;
                int de_;
                nvfp4_sp_decode_q_tile<BQ, BK, KV_TX_B>(
                    w, n_qt, n_kt, H_k, G, T, causal, window_size, doc_start, doc_end,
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
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ,   Q_fp4 + qid * SQ_B,   SQ_B,   mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ, SFQ   + qid * SSFQ_B, SSFQ_B, mb0, pol_ef);
                        } else {
                            int64_t qid = static_cast<int64_t>(hq) * n_qt128 + (qt >> 1);
                            int64_t roff = qid * 128 + (qt & 1) * 64;
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ,   Q_fp4 + roff * ROW_B,  SQ_B,   mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ, SFQ   + roff * SF_STR, SSFQ_B, mb0, pol_ef);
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
                w = attn_clc_producer_next(
                    sbase + OFF_CLC, clc_tid_ptr, seq, clc_par0, clc_par1, done_par0, done_par1
                );
            }
            ptx_pdl_launch_dependents();
        }
        return;
    }

    ptx_setmaxnreg_inc<COMP_REGS>();
    int wg = wid >> 2;
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int q_row_off = wid * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    int sp_lrow = lane & 7;
    int sp_lcol = ((lane >> 3) & 3) << 4;
    uint32_t q_s0_dk0 = sbase + OFF_SQ + static_cast<uint32_t>(
        swz_nvfp4_row<ROW_B>(q_row_off + (lane & 15), ((lane >> 4) & 1) << 4)
    );
    uint32_t q_s0_dk1 = (D_PAD == 96)
        ? (sbase + OFF_SQ + static_cast<uint32_t>(128 * 32 + (q_row_off + (lane & 15)) * 16))
        : (q_s0_dk0 ^ 32u);
    uint32_t sfq_s     = sbase + OFF_SSFQ  + static_cast<uint32_t>((q_row_off + g + 8 * t0) * SF_STR);
    uint32_t k_base_0  = sbase + OFF_SK    + static_cast<uint32_t>(swz_nvfp4_row<ROW_B>(b_lrow, b_lcol));
    uint32_t k_base_1  = (D_PAD == 96)
        ? (sbase + OFF_SK + static_cast<uint32_t>(128 * 32 + lane * 16))
        : (k_base_0 ^ 32u);
    uint32_t sfk_base  = sbase + OFF_SSFK  + static_cast<uint32_t>((lt * 8 + g) * SF_STR);
    uint32_t vt_sp_s   = sbase + OFF_SVT   + static_cast<uint32_t>(swz_fp8<64>(sp_lrow, sp_lcol));
    uint32_t sfvt_base = sbase + OFF_SSFVT + static_cast<uint32_t>((lt * 8 + g) * 4);

    bool has_softcap = (softcap > 0.0f);
    float sm_scale_log2 = sm_scale * LOG2E_F;
    float sc_inv = has_softcap ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float mul_s = has_softcap ? (softcap * LOG2E_F) : sm_scale_log2;

    int buf = 0;
    int c_par = 0;
    int q_par = 0;
    int c_seq = 0;
    int w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    ptx_pdl_wait();

    while (w >= 0) {
        int qt;
        int hq;
        int hk;
        int kt_start;
        int kt_end;
        int single_doc;
        int cta_ds;
        int cta_de;
        nvfp4_sp_decode_q_tile<BQ, BK, KV_TX_B>(
            w, n_qt, n_kt, H_k, G, T, causal, window_size, doc_start, doc_end,
            qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de
        );
        int q0 = qt * BQ;
        int r_hi = q0 + q_row_off + g;
        int r_lo = r_hi + 8;
        int k_lo_hi;
        int k_lo_lo;
        uint32_t k_span_hi;
        uint32_t k_span_lo;
        nvfp4_sp_row_k_range(r_hi, T, causal, window_size, doc_start, doc_end, k_lo_hi, k_span_hi);
        nvfp4_sp_row_k_range(r_lo, T, causal, window_size, doc_start, doc_end, k_lo_lo, k_span_lo);

        float o_acc[4][N_DN];
        attn_zero_acc4(o_acc);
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
            if constexpr (USE_LP4) {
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
            if constexpr (D_PAD == 128) {
                ptx_ldmatrix_x4_saddr(q_reg[0][1], q_reg[1][1], q_reg[2][1], q_reg[3][1], q_s0_dk1);
                sfq_reg[1] = ptx_lds_u32(sfq_s + 4u);
            } else if constexpr (D_PAD == 96) {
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
                    sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par)
                );
                int k0 = kt * BK;
                int k1 = k0 + BK;
                bool is_full = (single_doc != 0) && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                            && (!causal || (k1 - 1) <= q0)
                            && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);
                uint32_t k_stg_0 = k_base_0 + static_cast<uint32_t>(buf * SK_STG);
                uint32_t k_stg_1 = k_base_1 + static_cast<uint32_t>(buf * SK_STG);
                uint32_t sfk_stg = sfk_base + static_cast<uint32_t>(buf * SFK_STG);

                float s_acc[4][16];
                attn_zero_acc4(s_acc);
                nvfp4_sp_omma_wp8_qk<D_PAD, ROW_B, SF_STR, N_DK>(s_acc, q_reg, sfq_reg, k_stg_0, k_stg_1, sfk_stg);

                if constexpr (PING_PONG) {
                    if (wg == 0) ptx_bar_arrive(1, 256);
                    else ptx_bar_arrive(2, 256);
                }

                if (!is_full) {
                    nvfp4_sp_mask_scores_raw<16>(s_acc, k0, lt, k_lo_hi, k_span_hi, k_lo_lo, k_span_lo);
                }

                float k_hi[4][4];
                float k_lo[4][4];
                uint32_t nib_hi[4];
                uint32_t nib_lo[4];
                float bm_h16[2];
                float bm_l16[2];
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int bw = half * 8;
                    int ga = half * 2;
                    int gb = ga + 1;
                    float mha;
                    float mhb;
                    float mla;
                    float mlb;
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[0][bw + 0], s_acc[1][bw + 0], s_acc[0][bw + 2], s_acc[1][bw + 2],
                        s_acc[0][bw + 4], s_acc[1][bw + 4], s_acc[0][bw + 6], s_acc[1][bw + 6],
                        k_hi[0][ga], k_hi[1][ga], k_hi[2][ga], k_hi[3][ga], nib_hi[ga], mha
                    );
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[2][bw + 0], s_acc[3][bw + 0], s_acc[2][bw + 2], s_acc[3][bw + 2],
                        s_acc[2][bw + 4], s_acc[3][bw + 4], s_acc[2][bw + 6], s_acc[3][bw + 6],
                        k_lo[0][ga], k_lo[1][ga], k_lo[2][ga], k_lo[3][ga], nib_lo[ga], mla
                    );
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[0][bw + 1], s_acc[1][bw + 1], s_acc[0][bw + 3], s_acc[1][bw + 3],
                        s_acc[0][bw + 5], s_acc[1][bw + 5], s_acc[0][bw + 7], s_acc[1][bw + 7],
                        k_hi[0][gb], k_hi[1][gb], k_hi[2][gb], k_hi[3][gb], nib_hi[gb], mhb
                    );
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[2][bw + 1], s_acc[3][bw + 1], s_acc[2][bw + 3], s_acc[3][bw + 3],
                        s_acc[2][bw + 5], s_acc[3][bw + 5], s_acc[2][bw + 7], s_acc[3][bw + 7],
                        k_lo[0][gb], k_lo[1][gb], k_lo[2][gb], k_lo[3][gb], nib_lo[gb], mlb
                    );
                    bm_h16[half] = fmaxf(mha, mhb);
                    bm_l16[half] = fmaxf(mla, mlb);
                }
                if (has_softcap) {
                    #pragma unroll 1
                    for (int h = 0; h < 2; ++h) {
                        if (h == 0) {
                            bm_h16[0] = fmaxf(nvfp4_sp_cap4_kept<0>(k_hi, sc_inv, is_full), nvfp4_sp_cap4_kept<1>(k_hi, sc_inv, is_full));
                            bm_l16[0] = fmaxf(nvfp4_sp_cap4_kept<0>(k_lo, sc_inv, is_full), nvfp4_sp_cap4_kept<1>(k_lo, sc_inv, is_full));
                        } else {
                            bm_h16[1] = fmaxf(nvfp4_sp_cap4_kept<2>(k_hi, sc_inv, is_full), nvfp4_sp_cap4_kept<3>(k_hi, sc_inv, is_full));
                            bm_l16[1] = fmaxf(nvfp4_sp_cap4_kept<2>(k_lo, sc_inv, is_full), nvfp4_sp_cap4_kept<3>(k_lo, sc_inv, is_full));
                        }
                    }
                }
                float bmh0 = attn_bfly_max_1_f32(bm_h16[0]) * mul_s;
                float bmh1 = attn_bfly_max_1_f32(bm_h16[1]) * mul_s;
                float bml0 = attn_bfly_max_1_f32(bm_l16[0]) * mul_s;
                float bml1 = attn_bfly_max_1_f32(bm_l16[1]) * mul_s;
                float tmh = fmaxf(bmh0, bmh1);
                float tml = fmaxf(bml0, bml1);
                float tmax_hi = fmaxf(tmh, __shfl_xor_sync(0xffffffffu, tmh, 2));
                float tmax_lo = fmaxf(tml, __shfl_xor_sync(0xffffffffu, tml, 2));
                nvfp4_fwd_rescale_o_fast<N_DN, USE_LP4>(
                    tmax_hi, tmax_lo, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo, o_acc
                );

                bool active = !__all_sync(
                    0xffffffffu, ((tmax_hi - m_hi) < -11.5f) && ((tmax_lo - m_lo) < -11.5f)
                );
                if (active) {
                    float noh0, p2h0, nol0, p2l0, noh1, p2h1, nol1, p2l1;
                    uint32_t sbh0, sbl0, sbh1, sbl1;
                    pow2_scale_p_fast(bmh0 - m_hi, m_hi, noh0, sbh0, p2h0);
                    pow2_scale_p_fast(bml0 - m_lo, m_lo, nol0, sbl0, p2l0);
                    pow2_scale_p_fast(bmh1 - m_hi, m_hi, noh1, sbh1, p2h1);
                    pow2_scale_p_fast(bml1 - m_lo, m_lo, nol1, sbl1, p2l1);

                    uint32_t pa0 = nvfp4_sp_fwd_quant8<USE_LP4>(k_hi, 0, mul_s, noh0, p2h0, l_hi, lp4_hi);
                    uint32_t pa1 = nvfp4_sp_fwd_quant8<USE_LP4>(k_lo, 0, mul_s, nol0, p2l0, l_lo, lp4_lo);
                    uint32_t pa2 = nvfp4_sp_fwd_quant8<USE_LP4>(k_hi, 2, mul_s, noh1, p2h1, l_hi, lp4_hi);
                    uint32_t pa3 = nvfp4_sp_fwd_quant8<USE_LP4>(k_lo, 2, mul_s, nol1, p2l1, l_lo, lp4_lo);

                    uint32_t sb01 = ((t0 == 0) ? sbh0 : sbl0) | (((t0 == 0) ? sbh1 : sbl1) << 16);
                    uint32_t sfp_reg = sb01 | (__shfl_xor_sync(0xffffffffu, sb01, 2) << 8);
                    uint32_t bh0 = nib_hi[0] | (nib_hi[1] << 4);
                    uint32_t bl0 = nib_lo[0] | (nib_lo[1] << 4);
                    uint32_t bh1 = nib_hi[2] | (nib_hi[3] << 4);
                    uint32_t bl1 = nib_lo[2] | (nib_lo[3] << 4);
                    uint32_t ep_reg = transpose_4x4_bytes_quad(bh0 | (bl0 << 8) | (bh1 << 16) | (bl1 << 24), lt);

                    uint32_t sfvt_stg = sfvt_base + static_cast<uint32_t>(buf * SFVT_STG);
                    uint32_t vt_sp_stg = vt_sp_s + static_cast<uint32_t>(buf * SVT_STG);
                    nvfp4_sp_omma_168128_loop<N_DN, N_G32, true>(
                        o_acc, pa0, pa1, pa2, pa3, ep_reg, sfp_reg, vt_sp_stg, sfvt_stg
                    );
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

        if constexpr (O_QMODE == 0) {
            nvfp4_fwd_store_epilogue_256<N_DN, USE_LP4>(
                o_acc, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo,
                O_out, LSE_out, r_hi, r_lo, T, hq, H_q, 0, D_v, 0, lt
            );
        } else {
            nvfp4_fwd_store_epilogue_oquant<D_PAD, N_DN, 1, USE_LP4, O_QMODE>(
                o_acc, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo,
                O_out, LSE_out, r_hi, r_lo, T, hq, H_q, 0, D_v, 0, lt,
                O_q, O_sf, O_sp, O_inv_d, K_pad_o, tm_o
            );
        }
        w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    }
}

#define DEFINE_ATTN_SP_FWD(NAME, DP, BQ, NCW, NSTG, OQM, MIN_CTA, PREGS, CREGS) \
extern "C" __global__ __launch_bounds__((NCW + 4) * 32, MIN_CTA) void NAME( \
    const uint8_t* q4, const uint8_t* sfq, const uint8_t* k4, const uint8_t* sfk, \
    const uint8_t* vt4, const uint8_t* sfvt, const __nv_bfloat16* sink, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse, \
    int T, int Hq, int Hk, int Dv, int causal, int win, float scale, float cap, \
    uint8_t* o_q, uint8_t* o_sf, const float* o_sp, const float* o_inv_d, int K_pad_o, int tm_o \
) { \
    attn_nvfp4_sp_fwd_opt_impl<DP, BQ, NCW, NSTG, OQM, PREGS, CREGS, false, false>( \
        q4, sfq, k4, sfk, vt4, sfvt, sink, ds, de, o, lse, T, Hq, Hk, Dv, causal, win, scale, cap, \
        o_q, o_sf, o_sp, o_inv_d, K_pad_o, tm_o \
    ); \
}

DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d64,           64,  64, 4, 5, 0, 2, 32, 224)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d64_qnvfp4,    64,  64, 4, 5, 1, 2, 32, 224)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d64_qmxfp8,    64,  64, 4, 5, 2, 2, 32, 224)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d64_qnvfp4_e8, 64,  64, 4, 5, 5, 2, 32, 224)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d96,           96, 128, 8, 5, 0, 1, 40, 232)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d96_qnvfp4,    96, 128, 8, 5, 1, 1, 40, 232)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d96_qmxfp8,    96, 128, 8, 5, 2, 1, 40, 232)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d96_qnvfp4_e8, 96, 128, 8, 5, 5, 1, 40, 232)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d128,         128, 128, 8, 5, 0, 1, 40, 232)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d128_qnvfp4,  128, 128, 8, 5, 1, 1, 40, 232)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d128_qmxfp8,  128, 128, 8, 5, 2, 1, 40, 232)
DEFINE_ATTN_SP_FWD(mt_attn_nvfp4_sp_fwd_d128_qnvfp4_e8, 128, 128, 8, 5, 5, 1, 40, 232)
