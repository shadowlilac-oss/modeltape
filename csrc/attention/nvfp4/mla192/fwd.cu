// SM121A (Blackwell GB10) MLA 192/128 Forward (BQ=128, BK=128, WARP_M=8, WARP_D=1, ZERO sRed!).
// - 3-stage TMA (99,536 B <= 99 KB), 2-slot CLC, <=16 MB L2 causal-LPT scheduler, PDL
// - Continuous 16-step cross-dk/dk8 db LDSM + 2x LDS.64 SFK, db-SF PV, hoisted 1-cmp mask + warp skip
// - Uniform warp producer (24/240 regs), -11.5f cutoff, VIADD.U8 QAT, 256-bit STG.E.NA.EFL2.256 epilogue

#include "attention/nvfp4/nvfp4_oquant.cuh"
#include "attention/nvfp4/nvfp4_midwide.cuh"

template <bool USE_QAT_RES, bool PING_PONG, int O_QMODE>
__device__ __forceinline__ void attn_nvfp4_fwd_mla192_opt_impl(
    const uint8_t* __restrict__ Q_fp4, const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ Q_fp8, const uint8_t* __restrict__ SFQ8,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ K_fp8, const uint8_t* __restrict__ SFK8,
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
    constexpr int BK = 128;
    constexpr int N_STG = 3;
    constexpr int N_COMP_W = 8;
    constexpr int SQ_B = BQ * 64;
    constexpr int SQ8_B = BQ * 64;
    constexpr int SSFQ_B = BQ * 8;
    constexpr int SSFQ8_B = BQ * 4;
    constexpr int Q_TX_B = SQ_B + SQ8_B + SSFQ_B + SSFQ8_B; // 17,920 B (128B aligned)
    constexpr int SK_STG = BK * 64;
    constexpr int SK8_STG = BK * 64;
    constexpr int SVT_STG = 128 * 64;
    constexpr int SFK_STG = BK * 8;
    constexpr int SFK8_STG = BK * 4;
    constexpr int SFVT_STG = 128 * 8;
    constexpr int KV_TX_B = SK_STG + SK8_STG + SVT_STG + SFK_STG + SFK8_STG + SFVT_STG; // 27,136 B

    constexpr int OFF_SQ = 0;
    constexpr int OFF_SQ8 = OFF_SQ + SQ_B;
    constexpr int OFF_SSFQ = OFF_SQ8 + SQ8_B;
    constexpr int OFF_SSFQ8 = OFF_SSFQ + SSFQ_B;
    constexpr int OFF_SK = OFF_SSFQ8 + SSFQ8_B; // 17,920
    constexpr int OFF_SK8 = OFF_SK + N_STG * SK_STG;
    constexpr int OFF_SVT = OFF_SK8 + N_STG * SK8_STG;
    constexpr int OFF_SSFK = OFF_SVT + N_STG * SVT_STG;
    constexpr int OFF_SSFK8 = OFF_SSFK + N_STG * SFK_STG;
    constexpr int OFF_SSFVT = OFF_SSFK8 + N_STG * SFK8_STG;
    constexpr int OFF_MBAR = OFF_SSFVT + N_STG * SFVT_STG; // 99,328
    constexpr uint32_t OFF_PROD = static_cast<uint32_t>((OFF_MBAR + 16 + N_STG * 16 + 15) & ~15); // 99,392
    constexpr uint32_t OFF_CLC = OFF_PROD + 32u; // 99,424 -> +128 = 99,552 B
    static_assert(OFF_CLC + ATTN_CLC_SMEM_BYTES <= 101376, "MLA192 Fwd SMEM exceeded");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid == 0) {
        int n_t0 = (T + BQ - 1) >> 7;
        uint32_t g0 = static_cast<uint32_t>(H_q) / static_cast<uint32_t>(H_k);
        uint32_t s_hk0 = static_cast<uint32_t>(
            nvfp4_calc_l2_shk<BQ, BK, KV_TX_B, true>(n_t0, n_t0, H_k, static_cast<int>(g0), causal, window_size)
        );
        reinterpret_cast<uint32_t*>(smem_raw + OFF_PROD)[7] = (g0 << 16) | (s_hk0 & 0xFFFFu);
    }
    nvfp4_init_stage_mbars<N_STG>(sbase, static_cast<uint32_t>(OFF_MBAR), OFF_CLC, N_COMP_W, tid);

    if (wid >= N_COMP_W) {
        ptx_setmaxnreg_dec<24>();
        if (wid == N_COMP_W) {
            if (ptx_elect_sync()) {
                #pragma unroll
                for (int i = 0; i < 7; ++i) {
                    ptx_sts_u32(sbase + OFF_PROD + static_cast<uint32_t>(i * 4), 0u);
                }
                attn_clc_producer_start(
                    sbase + OFF_CLC, reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u), static_cast<int>(blockIdx.x)
                );
            }
            ptx_bar_warp_sync();
            ptx_pdl_wait();
            int w = static_cast<int>(blockIdx.x);
            while (w >= 0) {
                int qt, hq, hk, ks, ke, sd_, ds_, de_;
                {
                    int n_t = (T + BQ - 1) >> 7;
                    uint32_t sg = ptx_lds_u32(sbase + OFF_PROD + 28u);
                    nvfp4_decode_q_tile_l2_shk<BQ, BK>(
                        w, static_cast<int>(sg & 0xFFFFu), n_t, n_t, H_k, static_cast<int>(sg >> 16),
                        T, causal, window_size, doc_start, doc_end,
                        qt, hq, hk, ks, ke, sd_, ds_, de_
                    );
                }
                if (ks < ke) {
                    int n_t = (T + BQ - 1) >> 7;
                    if (ptx_elect_sync()) {
                        uint32_t qst = ptx_lds_u32(sbase + OFF_PROD + 4u);
                        if (qst & 2u) {
                            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, qst & 1u);
                            qst ^= 1u;
                        }
                        ptx_sts_u32(sbase + OFF_PROD + 4u, qst | 2u);
                        int64_t qid = static_cast<int64_t>(hq) * n_t + qt;
                        uint32_t mb0 = sbase + OFF_MBAR;
                        uint64_t pol_ef = ptx_createpolicy_l2_evict_first();
                        ptx_mbar_arrive_expect_tx_release_cta(mb0, Q_TX_B);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ, Q_fp4 + qid * SQ_B, SQ_B, mb0, pol_ef);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ8, Q_fp8 + qid * SQ8_B, SQ8_B, mb0, pol_ef);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ, SFQ + qid * SSFQ_B, SSFQ_B, mb0, pol_ef);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ8, SFQ8 + qid * SSFQ8_B, SSFQ8_B, mb0, pol_ef);
                    }
                    ptx_bar_warp_sync();
                    int64_t kv_hb = static_cast<int64_t>(hk) * n_t;
                    for (int kt = ks; kt < ke; ++kt) {
                        if (ptx_elect_sync()) {
                            uint32_t st = ptx_lds_u32(sbase + OFF_PROD);
                            uint32_t p_st = st & 3u;
                            uint32_t inf = (st >> 2) & 7u;
                            uint32_t ep = (st >> 5) & 7u;
                            uint32_t bit = 1u << p_st;
                            if (inf & bit) {
                                ptx_mbar_wait_parity_acquire_cta(
                                    sbase + OFF_MBAR + (2u + N_STG + p_st) * 8u, (ep >> p_st) & 1u
                                );
                                ep ^= bit;
                            }
                            uint32_t nxt = p_st + 1u;
                            if (nxt == N_STG) nxt = 0u;
                            ptx_sts_u32(sbase + OFF_PROD, nxt | ((inf | bit) << 2) | (ep << 5));
                            int64_t kvid = kv_hb + kt;
                            uint64_t pol = ptx_createpolicy_l2_evict_last();
                            uint32_t mb_f = sbase + OFF_MBAR + (2u + p_st) * 8u;
                            ptx_mbar_arrive_expect_tx_release_cta(mb_f, KV_TX_B);
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SK + p_st * SK_STG, K_fp4 + kvid * SK_STG, SK_STG, mb_f, pol
                            );
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SK8 + p_st * SK8_STG, K_fp8 + kvid * SK8_STG, SK8_STG, mb_f, pol
                            );
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SVT + p_st * SVT_STG, VT_fp4 + kvid * SVT_STG, SVT_STG, mb_f, pol
                            );
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SSFK + p_st * SFK_STG, SFK + kvid * SFK_STG, SFK_STG, mb_f, pol
                            );
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SSFK8 + p_st * SFK8_STG, SFK8 + kvid * SFK8_STG, SFK8_STG, mb_f, pol
                            );
                            ptx_cp_async_bulk_g2s_oob_hint(
                                sbase + OFF_SSFVT + p_st * SFVT_STG, SFVT + kvid * SFVT_STG, SFVT_STG, mb_f, pol
                            );
                        }
                        ptx_bar_warp_sync();
                    }
                }
                w = nvfp4_prod_clc_next_sp(
                    sbase, OFF_CLC, reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u),
                    reinterpret_cast<uint32_t*>(smem_raw + OFF_PROD), 4, 5, 6
                );
            }
            ptx_pdl_launch_dependents();
        }
        return;
    }

    ptx_setmaxnreg_inc<240>();
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int n_t = (T + BQ - 1) >> 7;
    int wg = wid >> 2;
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int q_row_off = wid * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    uint32_t b_swz = static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
    uint32_t sf8_off = static_cast<uint32_t>((lt * 8 + g) * 8);
    uint32_t sf4_off = static_cast<uint32_t>((lt * 8 + g) * 4);

    int buf = 0;
    int c_par = 0;
    int q_par = 0;
    int c_seq = 0;
    int w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    ptx_pdl_wait();

    while (w >= 0) {
        int qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de;
        uint32_t sg = reinterpret_cast<const volatile uint32_t*>(smem_raw + OFF_PROD)[7];
        nvfp4_decode_q_tile_l2_shk<BQ, BK>(
            w, static_cast<int>(sg & 0xFFFFu), n_t, n_t, H_k, static_cast<int>(sg >> 16),
            T, causal, window_size, doc_start, doc_end,
            qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de
        );
        int q0 = qt * BQ;
        int r_hi = q0 + q_row_off + g;
        int r_lo = r_hi + 8;
        int k_lo_hi, k_lo_lo;
        uint32_t k_span_hi, k_span_lo;
        nvfp4_hoist_q_bounds(r_hi, T, causal, window_size, single_doc, cta_ds, cta_de, doc_start, doc_end, k_lo_hi, k_span_hi);
        nvfp4_hoist_q_bounds(r_lo, T, causal, window_size, single_doc, cta_ds, cta_de, doc_start, doc_end, k_lo_lo, k_span_lo);
        bool has_sc = (softcap > 0.0f);
        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float cap_l2 = softcap * LOG2E_F;
        float sm_scale_l2 = sm_scale * LOG2E_F;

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
        float o_acc[4][16];
        attn_zero_acc4<16>(o_acc);

        if (kt_start < kt_end) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(q_par));
            q_par ^= 1;
            uint32_t q_reg[4][2];
            uint32_t q8_reg[4][2];
            uint32_t sfq_reg[2];
            uint32_t sfq8_reg;
            {
                uint32_t q_swz = static_cast<uint32_t>(swz_fp8<64>(q_row_off + (lane & 15), ((lane >> 4) & 1) << 4));
                uint32_t q_s0 = sbase + OFF_SQ + q_swz;
                uint32_t q8_s0 = sbase + OFF_SQ8 + q_swz;
                uint32_t sfq_s = sbase + OFF_SSFQ + static_cast<uint32_t>((q_row_off + g + 8 * t0) * 8);
                uint32_t sfq8_s = sbase + OFF_SSFQ8 + static_cast<uint32_t>((q_row_off + g + 8 * t0) * 4);
                ptx_ldmatrix_x4_saddr(q_reg[0][0], q_reg[1][0], q_reg[2][0], q_reg[3][0], q_s0);
                ptx_ldmatrix_x4_saddr(q_reg[0][1], q_reg[1][1], q_reg[2][1], q_reg[3][1], q_s0 ^ 32u);
                ptx_ldmatrix_x4_saddr(q8_reg[0][0], q8_reg[1][0], q8_reg[2][0], q8_reg[3][0], q8_s0);
                ptx_ldmatrix_x4_saddr(q8_reg[0][1], q8_reg[1][1], q8_reg[2][1], q8_reg[3][1], q8_s0 ^ 32u);
                sfq_reg[0] = ptx_lds_u32(sfq_s);
                sfq_reg[1] = ptx_lds_u32(sfq_s + 4u);
                sfq8_reg = ptx_lds_u32(sfq8_s);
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
                uint32_t stg_u = static_cast<uint32_t>(buf);
                uint32_t k_stg = sbase + OFF_SK + stg_u * SK_STG + b_swz;
                uint32_t k8_stg = sbase + OFF_SK8 + stg_u * SK8_STG + b_swz;
                uint32_t vt_stg = sbase + OFF_SVT + stg_u * SVT_STG + b_swz;
                uint32_t sfk_s = sbase + OFF_SSFK + stg_u * SFK_STG + sf8_off;
                uint32_t sfk8_s = sbase + OFF_SSFK8 + stg_u * SFK8_STG + sf4_off;
                uint32_t sfvt_s = sbase + OFF_SSFVT + stg_u * SFVT_STG + sf8_off;

                #pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    int k_base = k0 + kc * 64;
                    bool kc_live = nvfp4_kc_warp_live(is_full, k_base, k_lo_hi, k_span_hi, k_lo_lo, k_span_lo);
                    float s_acc[4][8];
                    if (kc_live) {
                        attn_zero_acc4<8>(s_acc);
                        uint32_t kc_b = static_cast<uint32_t>(kc * 64 * 64);
                        nvfp4_mla192_qk_db(
                            s_acc, q_reg, q8_reg, sfq_reg, sfq8_reg,
                            k_stg + kc_b, sfk_s + static_cast<uint32_t>(kc * 64 * 8),
                            k8_stg + kc_b, sfk8_s + static_cast<uint32_t>(kc * 64 * 4)
                        );
                    }

                    if constexpr (PING_PONG) {
                        if (wg == 0) ptx_bar_arrive(1, 256);
                        else ptx_bar_arrive(2, 256);
                    }

                    uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u, sfp_reg = 0u;
                    uint32_t ra0 = 0u, ra1 = 0u, ra2 = 0u, ra3 = 0u, sfp_res = 0u;
                    bool do_res = false;
                    bool active = false;
                    if (kc_live) {
                        float mul_s = 1.0f;
                        float blk_mh[4];
                        float blk_ml[4];
                        nvfp4_fwd_score_blocks_hoisted(
                            s_acc, blk_mh, blk_ml, mul_s, is_full, k_base,
                            k_lo_hi, k_span_hi, k_lo_lo, k_span_lo,
                            sm_scale_l2, sc_inv, cap_l2, has_sc, lt
                        );
                        float bmax_hi = fmaxf(fmaxf(blk_mh[0], blk_mh[1]), fmaxf(blk_mh[2], blk_mh[3]));
                        float bmax_lo = fmaxf(fmaxf(blk_ml[0], blk_ml[1]), fmaxf(blk_ml[2], blk_ml[3]));
                        nvfp4_fwd_rescale_o_fast<16, USE_QAT_RES>(
                            bmax_hi, bmax_lo, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo, o_acc
                        );
                        active = !__all_sync(
                            0xffffffffu, ((bmax_hi - m_hi) < -11.5f) && ((bmax_lo - m_lo) < -11.5f)
                        );
                        if (active) {
                            nvfp4_fwd_quant_p<USE_QAT_RES, true>(
                                s_acc, blk_mh, blk_ml, mul_s, m_hi, m_lo, bmax_hi, bmax_lo,
                                l_hi, l_lo, lp4_hi, lp4_lo,
                                pa0, pa1, pa2, pa3, sfp_reg, do_res, ra0, ra1, ra2, ra3, sfp_res, lt, t0
                            );
                        }
                    }

                    if constexpr (PING_PONG) {
                        if (wg == 0) ptx_bar_sync(2, 256);
                        else ptx_bar_sync(1, 256);
                    }

                    if (active) {
                        uint32_t vt_kc = vt_stg ^ static_cast<uint32_t>(kc * 32);
                        uint32_t sfvt_kc = sfvt_s + static_cast<uint32_t>(kc * 4);
                        nvfp4_omma_dp_loop_db_sf<8, 16, 16 * 64, 32 * 8, USE_QAT_RES>(
                            o_acc, pa0, pa1, pa2, pa3, sfp_reg, vt_kc, sfvt_kc,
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

        if constexpr (O_QMODE == 0) {
            nvfp4_fwd_store_epilogue_256<16, USE_QAT_RES>(
                o_acc, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo,
                O_out, LSE_log2, r_hi, r_lo, T, hq, H_q, 0, D_v, 0, lt
            );
        } else {
            nvfp4_fwd_store_epilogue_oquant<128, 16, 1, USE_QAT_RES, O_QMODE>(
                o_acc, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo,
                O_out, LSE_log2, r_hi, r_lo, T, hq, H_q, 0, D_v, 0, lt,
                O_q, O_sf, O_sp, O_inv_d, K_pad_o, tm_o
            );
        }
        w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    }
}

#define DEFINE_ATTN_MLA192_FWD(NAME, QAT, PP, OQM) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const uint8_t* q, const uint8_t* sfq, const uint8_t* q8, const uint8_t* sfq8, \
    const uint8_t* k, const uint8_t* sfk, const uint8_t* k8, const uint8_t* sfk8, \
    const uint8_t* vt, const uint8_t* sfvt, const __nv_bfloat16* sink, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse, \
    int T, int Hq, int Hk, int Dv, int causal, int win, float scale, float cap, \
    uint8_t* o_q, uint8_t* o_sf, const float* o_sp, const float* o_inv_d, int K_pad_o, int tm_o \
) { \
    attn_nvfp4_fwd_mla192_opt_impl<QAT, PP, OQM>( \
        q, sfq, q8, sfq8, k, sfk, k8, sfk8, vt, sfvt, sink, ds, de, o, lse, \
        T, Hq, Hk, Dv, causal, win, scale, cap, o_q, o_sf, o_sp, o_inv_d, K_pad_o, tm_o \
    ); \
}

DEFINE_ATTN_MLA192_FWD(mt_attn_nvfp4_fwd_mla192_fast,           false, false, 0)
DEFINE_ATTN_MLA192_FWD(mt_attn_nvfp4_fwd_mla192_fast_qnvfp4,    false, false, 1)
DEFINE_ATTN_MLA192_FWD(mt_attn_nvfp4_fwd_mla192_fast_qmxfp8,    false, false, 2)
DEFINE_ATTN_MLA192_FWD(mt_attn_nvfp4_fwd_mla192_fast_qnvfp4_e8, false, false, 5)
DEFINE_ATTN_MLA192_FWD(mt_attn_nvfp4_fwd_mla192_qat,            true,  false, 0)
DEFINE_ATTN_MLA192_FWD(mt_attn_nvfp4_fwd_mla192_qat_qnvfp4,     true,  false, 1)
DEFINE_ATTN_MLA192_FWD(mt_attn_nvfp4_fwd_mla192_qat_qmxfp8,     true,  false, 2)
DEFINE_ATTN_MLA192_FWD(mt_attn_nvfp4_fwd_mla192_qat_qnvfp4_e8,  true,  false, 5)
