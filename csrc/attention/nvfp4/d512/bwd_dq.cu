// SM121A (Blackwell GB10) Wide & Absorbed-MLA NVFP4 Backward dQ (DK_PAD <= 576, DV_PAD <= 512).
// BQ=64, BK=64, WARP_M=4, WARP_D=2, Half-Split Warp-Pair Reduce-Scatter + STSM/256b Epilogue.
#include "attention/nvfp4/d512/wide_dq_math.cuh"
#include "attention/nvfp4/nvfp4_bwd_common.cuh"

template <int DK_PAD, int DV_PAD>
__device__ __forceinline__ void attn_nvfp4_bwd_dq_wide_impl(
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
    constexpr int BQ = 64;
    constexpr int BK = 64;
    constexpr int N_COMP_W = 8;
    constexpr int N_DK = DK_PAD >> 4;
    constexpr int N_DP_K = N_DK >> 1;
    constexpr int N_LOC_K = (DK_PAD + 127) / 128;

    constexpr int K_DATA_B = BQ * (DK_PAD >> 1);
    constexpr int K_SF_B   = BQ * (DK_PAD >> 4);
    constexpr int K_SLOT_B = K_DATA_B + K_SF_B;
    constexpr int V_DATA_B = BQ * (DV_PAD >> 1);
    constexpr int V_SF_B   = BQ * (DV_PAD >> 4);
    constexpr int V_SLOT_B = V_DATA_B + V_SF_B;
    constexpr int Q_TX_B   = K_SLOT_B + V_SLOT_B;

    constexpr bool Q_IN_SMEM = (DK_PAD == 576);
    constexpr bool SHARE_K_KT = (DK_PAD == 576 && DV_PAD == 512);
    constexpr int SRED_PASSES = (DK_PAD == 576 && DV_PAD >= 256) ? 2 : 1;
    constexpr int SRED_B = 16384 / SRED_PASSES;
    constexpr uint32_t SRED_WARP_STRIDE = static_cast<uint32_t>(SRED_B / N_COMP_W);
    constexpr int Q_KEEP = Q_IN_SMEM ? 1 : N_LOC_K;
    constexpr int QST_B = (Q_IN_SMEM && !SHARE_K_KT) ? K_SLOT_B : 0;

    constexpr int OFF_RING0   = 0;
    constexpr int OFF_RING1   = OFF_RING0   + K_SLOT_B;
    constexpr int OFF_RING2   = OFF_RING1   + V_SLOT_B;
    constexpr int OFF_DO      = OFF_RING2   + K_SLOT_B;
    constexpr int OFF_SRED    = OFF_DO      + V_SLOT_B;
    constexpr int OFF_DS_EXCH = OFF_SRED    + SRED_B;
    constexpr int OFF_LD      = OFF_DS_EXCH + 8192;
    constexpr int OFF_ACT     = OFF_LD      + 768;
    constexpr int OFF_MBAR    = OFF_ACT     + 32;
    constexpr uint32_t OFF_PROD = static_cast<uint32_t>(OFF_MBAR + 64);
    constexpr uint32_t OFF_CLC  = static_cast<uint32_t>((OFF_PROD + 32u + 15u) & ~15u);
    constexpr uint32_t OFF_CST  = OFF_CLC + ATTN_CLC_SMEM_BYTES;
    constexpr bool USE_SC = (DK_PAD >= 384);
    constexpr uint32_t CST_B = USE_SC ? 256u : 0u;
    constexpr uint32_t OFF_QST_RAW = OFF_CST + CST_B;
    constexpr uint32_t OFF_QST = (QST_B > 0) ? ((OFF_QST_RAW + 127u) & ~127u) : OFF_QST_RAW;
    constexpr uint32_t OFF_Q_RES = SHARE_K_KT ? static_cast<uint32_t>(OFF_RING2) : OFF_QST;
    constexpr uint32_t OFF_KT_SLOT = SHARE_K_KT ? static_cast<uint32_t>(OFF_RING0) : static_cast<uint32_t>(OFF_RING2);
    static_assert((OFF_RING1 & 127) == 0 && (OFF_RING2 & 127) == 0 && (OFF_DO & 127) == 0, "Ring align");
    static_assert((OFF_SRED & 127) == 0 && (QST_B == 0 || (OFF_QST & 127u) == 0u), "Scratch align");
    static_assert(OFF_QST + static_cast<uint32_t>(QST_B) <= 101376u, "Wide dQ SMEM exceeded");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int tid = threadIdx.x;
    int wid = tid >> 5;

    nvfp4_init_stage_mbars<3>(sbase, OFF_MBAR, OFF_CLC, N_COMP_W, tid);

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
            auto issue_slot = [&](
                uint32_t s, uint32_t wait_s, uint32_t dst_off, uint32_t data_b, uint32_t sf_b,
                const uint8_t* data_p, const uint8_t* sf_p, int kt
            ) {
                if (ptx_elect_sync()) {
                    uint32_t inf = sP[2];
                    uint32_t ep = sP[3];
                    uint32_t wbit = 1u << wait_s;
                    if (inf & wbit) {
                        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + (5u + wait_s) * 8u, (ep >> wait_s) & 1u);
                        inf &= ~wbit;
                        ep ^= wbit;
                    }
                    sP[2] = inf | (1u << s);
                    sP[3] = ep;
                    int64_t kvid = static_cast<int64_t>(sP[7] + static_cast<uint32_t>(kt));
                    uint64_t pol = ptx_createpolicy_l2_evict_last();
                    uint32_t mb_f = sbase + OFF_MBAR + (2u + s) * 8u;
                    uint32_t dst  = sbase + dst_off;
                    ptx_mbar_arrive_expect_tx_release_cta(mb_f, data_b + sf_b);
                    ptx_cp_async_bulk_g2s_oob_hint(dst,          data_p + kvid * data_b, data_b, mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(dst + data_b, sf_p   + kvid * sf_b,   sf_b,   mb_f, pol);
                }
                ptx_bar_warp_sync();
            };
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
                int64_t qid = static_cast<int64_t>(hq) * n_qt + qt;
                if (ks < ke && do_exp_tile[qid] != 0u) {
                    if (ptx_elect_sync()) {
                        uint32_t inf = sP[2];
                        uint32_t ep = sP[3];
                        if constexpr (SHARE_K_KT) {
                            nvfp4_prod_drain_stages<3>(sbase, OFF_MBAR, inf, ep);
                        } else {
                            #pragma unroll
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                uint32_t bit = 1u << s;
                                if (inf & bit) {
                                    ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + (5u + s) * 8u, (ep >> s) & 1u);
                                    ep ^= bit;
                                }
                            }
                            inf &= ~3u;
                        }
                        sP[2] = inf;
                        sP[3] = ep;
                        sP[7] = static_cast<uint32_t>(hk * n_qt);
                        uint64_t pol = ptx_createpolicy_l2_evict_first();
                        uint32_t mb0 = sbase + OFF_MBAR;
                        constexpr uint32_t Q_DST = Q_IN_SMEM ? OFF_Q_RES : static_cast<uint32_t>(OFF_RING0);
                        ptx_mbar_arrive_expect_tx_release_cta(mb0, Q_TX_B);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + Q_DST,            Q_fp4  + qid * K_DATA_B, K_DATA_B, mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + Q_DST + K_DATA_B, SFQ    + qid * K_SF_B,   K_SF_B,   mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_DO,           dO_fp4 + qid * V_DATA_B, V_DATA_B, mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_DO + V_DATA_B, SFdO  + qid * V_SF_B,   V_SF_B,   mb0, pol);
                        uint32_t qd = sP[1];
                        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, qd);
                        sP[1] = qd ^ 1u;
                    }
                    ptx_bar_warp_sync();
                    for (int kt = ks; kt < ke; ++kt) {
                        issue_slot(0u, SHARE_K_KT ? 2u : 0u, OFF_RING0,   K_DATA_B, K_SF_B, K_fp4,  SFK,  kt);
                        issue_slot(1u, 1u,                   OFF_RING1,   V_DATA_B, V_SF_B, V_fp4,  SFV,  kt);
                        issue_slot(2u, SHARE_K_KT ? 0u : 2u, OFF_KT_SLOT, K_DATA_B, K_SF_B, KT_fp4, SFKT, kt);
                    }
                }
                w = nvfp4_prod_clc_next_sp(sbase, OFF_CLC, clc_tid_ptr, sP, 4, 5, 6);
            }
        }
        return;
    }

    ptx_setmaxnreg_inc<240>();
    int lane = tid & 31;
    int wm = wid >> 1;
    int wd = wid & 1;
    int g = lane >> 2;
    int lt = lane & 3;
    auto swz32b_f = [&]() -> uint32_t {
        int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
        int b_lcol = ((lane >> 3) & 1) << 4;
        return static_cast<uint32_t>(swz_fp8<32>(wd * (DK_PAD >> 1) + b_lrow, b_lcol));
    };
    auto sf4_b_f = [&]() -> uint32_t {
        return static_cast<uint32_t>((wd * (DK_PAD >> 1) + lt * 8 + g) * 4);
    };
    auto sc_ld = [&](uint32_t idx) -> uint32_t {
        return ptx_lds_u32(sbase + OFF_CST + static_cast<uint32_t>(wid * 32) + idx * 4u);
    };
    auto sc_st = [&](uint32_t idx, uint32_t val) {
        ptx_sts_u32(sbase + OFF_CST + static_cast<uint32_t>(wid * 32) + idx * 4u, val);
    };

    uint32_t c_par = 0u;
    uint32_t q_par = 0u;
    int c_seq = 0;
    if constexpr (USE_SC) {
        if (lane == 0) {
            sc_st(1u, 0u);
            sc_st(2u, (sbase + OFF_SRED + static_cast<uint32_t>(wid) * SRED_WARP_STRIDE) & ~1u);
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

    while (w >= 0) {
        int n_qt = (T + BQ - 1) >> 6;
        int G = H_q / H_k;
        int qt;
        int hq;
        int hk;
        int kt_start;
        int kt_end;
        int single_doc;
        int cta_ds;
        int cta_de;
        nvfp4_decode_q_tile<BQ, BK>(
            w, n_qt, n_qt, G, T, causal, window_size, doc_start, doc_end,
            qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de
        );
        if (single_doc == 0) cta_de = -1;
        uint8_t eb = do_exp_tile[static_cast<int64_t>(hq) * n_qt + qt];
        if constexpr (USE_SC) {
            if (lane == 0) {
                sc_st(0u, (static_cast<uint32_t>(hq) << 16) | (static_cast<uint32_t>(qt) & 0xFFFFu));
                sc_st(4u, static_cast<uint32_t>(kt_end));
                sc_st(5u, static_cast<uint32_t>(cta_ds));
                sc_st(6u, static_cast<uint32_t>(cta_de));
                sc_st(7u, static_cast<uint32_t>(eb));
            }
        }
        int q0 = qt * BQ;
        if (lt == 0) {
            int local_r = wm * 16 + wd * 8 + g;
            int r_m = q0 + local_r;
            float2 ld_m = (r_m < T)
                ? LD_ht[static_cast<int64_t>(hq) * T_pad + r_m]
                : make_float2(1e30f, 0.0f);
            uint32_t roff = static_cast<uint32_t>(local_r * 4);
            ptx_sts_u32(sbase + OFF_LD + roff,        __float_as_uint(ld_m.x));
            ptx_sts_u32(sbase + OFF_LD + 256u + roff, __float_as_uint(ld_m.y));
            ptx_sts_u32(sbase + OFF_LD + 512u + roff, 0u);
        }
        ptx_bar_warp_sync();

        float dq_acc[4][N_DK];
        attn_zero_acc4(dq_acc);

        if (kt_start < kt_end && eb != 0u) {
            if constexpr (USE_SC) {
                uint32_t qp_pk = sc_ld(2u);
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, qp_pk & 1u);
                if (lane == 0) sc_st(2u, qp_pk ^ 1u);
            } else {
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, q_par);
                q_par ^= 1u;
            }
            uint32_t q_reg[4][Q_KEEP];
            uint32_t sfq_reg[Q_KEEP];
            if constexpr (!Q_IN_SMEM) {
                nvfp4_wide_load_a_reg_fast<DK_PAD>(
                    q_reg, sfq_reg, sbase + OFF_RING0, sbase + OFF_RING0 + K_DATA_B, wm, wd, lane
                );
            }
            attn_release_smem(sbase + OFF_MBAR + 8u);

            uint32_t l_cpar = USE_SC ? sc_ld(3u) : c_par;
            for (int kt = kt_start; kt < (USE_SC ? static_cast<int>(sc_ld(4u)) : kt_end); ++kt) {
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 16u, l_cpar);
                float s_acc[4][8];
                attn_zero_acc4(s_acc);
                if constexpr (Q_IN_SMEM) {
                    nvfp4_wide_gemm_asmem_b_sb<DK_PAD>(
                        s_acc, sbase + OFF_Q_RES, sbase + OFF_Q_RES + K_DATA_B,
                        sbase + OFF_RING0, sbase + OFF_RING0 + K_DATA_B, wm, wd, lane
                    );
                } else {
                    nvfp4_wide_gemm_areg_b_db<DK_PAD>(
                        s_acc, q_reg, sfq_reg, sbase + OFF_RING0, sbase + OFF_RING0 + K_DATA_B, wd, lane
                    );
                }
                attn_release_smem(sbase + OFF_MBAR + 40u);
                nvfp4_wide_s_reduce_scatter_inplace<SRED_PASSES>(s_acc, sbase, OFF_SRED, wm, wd, lane);

                int k0 = kt * BK;
                int k1 = k0 + BK;
                int cur_ds = USE_SC ? static_cast<int>(sc_ld(5u)) : cta_ds;
                int cur_de = USE_SC ? static_cast<int>(sc_ld(6u)) : cta_de;
                int cur_q0 = USE_SC ? (static_cast<int>(sc_ld(0u) & 0xFFFFu) * BQ) : q0;
                bool is_full = (k0 >= cur_ds) && (k1 <= cur_de) && (k1 <= T)
                            && (!causal || (k1 - 1) <= cur_q0)
                            && (window_size <= 0 || k0 >= (cur_q0 + BQ - 1) - window_size + 1);
                bool active = nvfp4_wide_dq_scores_half_check(
                    s_acc, is_full, k0, cur_q0, T, causal, window_size,
                    cur_ds, cur_de, doc_start, doc_end, sm_scale, softcap,
                    sbase, OFF_LD, OFF_ACT, wm, wd, lane
                );

                if (active) {
                    nvfp4_wide_dq_ex2_half_smem(s_acc, sbase, OFF_DS_EXCH, wm, wd, lane);
                }

                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 24u, l_cpar);
                if (active) {
                    attn_zero_acc4(s_acc);
                    nvfp4_wide_gemm_do_v_db<DV_PAD, (DK_PAD == 576)>(
                        s_acc, sbase + OFF_DO, sbase + OFF_DO + V_DATA_B,
                        sbase + OFF_RING1, sbase + OFF_RING1 + V_DATA_B,
                        wm, wd, lane
                    );
                    attn_release_smem(sbase + OFF_MBAR + 48u);
                    nvfp4_wide_s_reduce_scatter_inplace<SRED_PASSES>(s_acc, sbase, OFF_SRED, wm, wd, lane);
                } else {
                    attn_release_smem(sbase + OFF_MBAR + 48u);
                }

                uint32_t da0 = 0u, da1 = 0u, da2 = 0u, da3 = 0u, sfds_reg = 0u;
                if (active) {
                    nvfp4_wide_dq_quant_ds_exchange(
                        s_acc, sm_scale, softcap,
                        sbase, OFF_LD, OFF_DS_EXCH, wm, wd, lane,
                        da0, da1, da2, da3, sfds_reg
                    );
                }

                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 32u, l_cpar);
                if (active) {
                    uint32_t kt_stg = sbase + OFF_KT_SLOT + swz32b_f();
                    uint32_t sfkt_s = sbase + OFF_KT_SLOT + K_DATA_B + sf4_b_f();
                    if constexpr (DK_PAD == 576) {
                        nvfp4_omma_dp_loop_lowreg<N_DP_K, N_DK, 16 * 32, 32 * 4>(
                            dq_acc, da0, da1, da2, da3, sfds_reg, kt_stg, sfkt_s
                        );
                    } else {
                        nvfp4_omma_dp_loop_db_sf<N_DP_K, N_DK, 16 * 32, 32 * 4, false>(
                            dq_acc, da0, da1, da2, da3, sfds_reg, kt_stg, sfkt_s
                        );
                    }
                }
                attn_release_smem(sbase + OFF_MBAR + 56u);
                l_cpar ^= 1u;
            }
            if constexpr (USE_SC) {
                if (lane == 0) sc_st(3u, l_cpar);
            } else {
                c_par = l_cpar;
            }
        }

        int ep_hq;
        int ep_q0;
        uint8_t ep_eb;
        if constexpr (USE_SC) {
            uint32_t pk_ep = sc_ld(0u);
            ep_hq = static_cast<int>(pk_ep >> 16);
            ep_q0 = static_cast<int>(pk_ep & 0xFFFFu) * BQ;
            ep_eb = static_cast<uint8_t>(sc_ld(7u));
        } else {
            ep_hq = hq;
            ep_q0 = q0;
            ep_eb = eb;
        }
        int local_r = wm * 16 + wd * 8 + g;
        int ep_r_mine = ep_q0 + local_r;
        if (lt == 0 && ep_r_mine < T) {
            float d_sc_out = __uint_as_float(ptx_lds_u32(sbase + OFF_LD + 512u + static_cast<uint32_t>(local_r * 4)));
            LD_ht[static_cast<int64_t>(ep_hq) * T_pad + ep_r_mine].y = d_sc_out;
        }
        float out_sc = ATTN_PRESCALE_INV * ((ep_eb != 0u) ? __uint_as_float(static_cast<uint32_t>(ep_eb) << 23) : 0.0f);
        uint32_t s_ep_warp = USE_SC ? (sc_ld(2u) & ~1u) : (sbase + OFF_SRED + static_cast<uint32_t>(wid) * SRED_WARP_STRIDE);
        nvfp4_stsm_store_bf16_pair_256<N_DK, true>(
            dQ_out, dq_acc, out_sc, out_sc,
            s_ep_warp,
            ep_q0 + wm * 16, T, H_q, ep_hq, wd * (DK_PAD >> 1), D_k, lane
        );
        if constexpr (USE_SC) {
            int l_seq = static_cast<int>(sc_ld(1u));
            w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, l_seq);
            if (lane == 0) sc_st(1u, static_cast<uint32_t>(l_seq));
            ptx_bar_warp_sync();
        } else {
            w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
        }
    }
    ptx_bar_sync(5, N_COMP_W * 32);
    if (tid == 0) ptx_pdl_launch_dependents();
}

#define DEFINE_ATTN_WIDE_BWD_DQ(NAME, DKP, DVP) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const uint8_t* q, const uint8_t* sfq, const uint8_t* d_o, const uint8_t* sfdo, \
    const uint8_t* k, const uint8_t* sfk, const uint8_t* v, const uint8_t* sfv, \
    const uint8_t* kt, const uint8_t* sfkt, float2* ld_ht, const uint8_t* do_exp, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dq, \
    int T, int T_pad, int Hq, int Hk, int Dk, int causal, int win, float scale, float cap \
) { \
    attn_nvfp4_bwd_dq_wide_impl<DKP, DVP>( \
        q, sfq, d_o, sfdo, k, sfk, v, sfv, kt, sfkt, ld_ht, do_exp, ds, de, dq, \
        T, T_pad, Hq, Hk, Dk, causal, win, scale, cap \
    ); \
}

DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d320_v128, 320, 128)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d384_v128, 384, 128)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d448_v128, 448, 128)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d512_v128, 512, 128)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d576_v128, 576, 128)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d320_v256, 320, 256)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d384_v256, 384, 256)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d448_v256, 448, 256)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d512_v256, 512, 256)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d576_v256, 576, 256)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d512,      512, 512)
DEFINE_ATTN_WIDE_BWD_DQ(mt_attn_nvfp4_bwd_dq_d576_v512, 576, 512)
