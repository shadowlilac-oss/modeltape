// SM121A (Blackwell GB10) 4:8 Sparse Tensor Core Flex-Attention Backward dQ (OMMA.SF.SP.168128).
// Supports d64 (2-CTA/SM), native d96 (N_STG=3), and d128 (N_STG=3 in 100,032 B!) with:
// - 2-slot pipelined Hardware CLC, hk-outer L2 reuse, PDL, uniform warp producer (UR)
// - PTX 9.4 read-release proxy fence, 3-case top-2 tournament, log2_sc_pre folded, NO-SR F2FP
// - Per-tile UE8M0 dO exponent + LD_ht zero-sum d_sc overwrite + 0 B spills
#include "attention/nvfp4_sp/nvfp4_sp_common.cuh"

// SP4 Bwd dQ cold softcap P*(1-tanh^2) path on already-pruned 16 logits (2x fewer MUFU.TANH,
// 2-step non-unrolled loop prevents ptxas from if-converting onto non-softcap tiles).
template <int I0>
__device__ __forceinline__ void nvfp4_sp_bwd_dq_softcap_slice4(
    const float (&kh)[8], const float (&kl)[8],
    float off_hi, float off_lo, float sc_inv, float cap_l2, bool is_full,
    float (&ph)[8], float (&pl)[8]
) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float th_h = fast_tanh_f32(kh[I0 + j] * sc_inv);
        float th_l = fast_tanh_f32(kl[I0 + j] * sc_inv);
        float sh = (!is_full && kh[I0 + j] <= -1e24f) ? -1e24f : th_h;
        float sl = (!is_full && kl[I0 + j] <= -1e24f) ? -1e24f : th_l;
        ph[I0 + j] = fast_ex2_f32(__fmaf_rn(sh, cap_l2, off_hi)) * (1.0f - th_h * th_h);
        pl[I0 + j] = fast_ex2_f32(__fmaf_rn(sl, cap_l2, off_lo)) * (1.0f - th_l * th_l);
    }
}

__device__ __forceinline__ bool nvfp4_sp_bwd_dq_softcap_p(
    const float (&kh)[8], const float (&kl)[8], float mh_raw, float ml_raw,
    float L_hi, float L_lo, float off_hi, float off_lo,
    float sc_inv, float cap_l2, bool is_full, float (&ph)[8], float (&pl)[8]
) {
    float mh_s = (!is_full && mh_raw <= -1e24f) ? -1e24f : (fast_tanh_f32(mh_raw * sc_inv) * cap_l2);
    float ml_s = (!is_full && ml_raw <= -1e24f) ? -1e24f : (fast_tanh_f32(ml_raw * sc_inv) * cap_l2);
    if (__all_sync(0xffffffffu, ((mh_s - L_hi) < -13.0f) && ((ml_s - L_lo) < -13.0f))) {
        return false;
    }
    #pragma unroll 1
    for (int q = 0; q < 2; ++q) {
        if (q == 0) {
            nvfp4_sp_bwd_dq_softcap_slice4<0>(kh, kl, off_hi, off_lo, sc_inv, cap_l2, is_full, ph, pl);
        } else {
            nvfp4_sp_bwd_dq_softcap_slice4<4>(kh, kl, off_hi, off_lo, sc_inv, cap_l2, is_full, ph, pl);
        }
    }
    return true;
}

// SP4 Bwd dQ helper: gather 2-of-4 dP by nibble, accumulate zero-sum d_sc, and quantize dS -> NVFP4.
// Uses t0-split UE4M3 encoding (1 MUFU.RCP per half instead of 2; sf_my_out directly serves lane t0).
__device__ __forceinline__ void nvfp4_sp_bwd_dq_quant_ds_half(
    const float (&s_acc)[4][8], const float (&ph)[8], const float (&pl)[8],
    uint32_t nib_h0, uint32_t nib_h1, uint32_t nib_l0, uint32_t nib_l1,
    float D_hi, float D_lo, float& d_sc_hi, float& d_sc_lo, int t0,
    uint32_t& da_h_out, uint32_t& da_l_out, uint32_t& sfb_my_out
) {
    float gh[8];
    float gl[8];
    gather_2_of_4_pairs_by_nib_f32(
        s_acc[0][0], s_acc[1][0], s_acc[0][2], s_acc[1][2],
        s_acc[0][4], s_acc[1][4], s_acc[0][6], s_acc[1][6],
        nib_h0, gh[0], gh[1], gh[2], gh[3]
    );
    gather_2_of_4_pairs_by_nib_f32(
        s_acc[0][1], s_acc[1][1], s_acc[0][3], s_acc[1][3],
        s_acc[0][5], s_acc[1][5], s_acc[0][7], s_acc[1][7],
        nib_h1, gh[4], gh[5], gh[6], gh[7]
    );
    gather_2_of_4_pairs_by_nib_f32(
        s_acc[2][0], s_acc[3][0], s_acc[2][2], s_acc[3][2],
        s_acc[2][4], s_acc[3][4], s_acc[2][6], s_acc[3][6],
        nib_l0, gl[0], gl[1], gl[2], gl[3]
    );
    gather_2_of_4_pairs_by_nib_f32(
        s_acc[2][1], s_acc[3][1], s_acc[2][3], s_acc[3][3],
        s_acc[2][5], s_acc[3][5], s_acc[2][7], s_acc[3][7],
        nib_l1, gl[4], gl[5], gl[6], gl[7]
    );

    float dh[8];
    float dl[8];
    #pragma unroll
    for (int i = 7; i >= 0; --i) {
        d_sc_hi = __fmaf_rn(ph[i], gh[i], d_sc_hi);
        d_sc_lo = __fmaf_rn(pl[i], gl[i], d_sc_lo);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        dh[i] = ph[i] * (gh[i] - D_hi);
        dl[i] = pl[i] * (gl[i] - D_lo);
    }
    float am_h = attn_bfly_max_1_f32(attn_amax8_f32(dh[0], dh[1], dh[2], dh[3], dh[4], dh[5], dh[6], dh[7]));
    float am_l = attn_bfly_max_1_f32(attn_amax8_f32(dl[0], dl[1], dl[2], dl[3], dl[4], dl[5], dl[6], dl[7]));
    float my_inv;
    ue4m3_scale_from_amax((t0 == 0) ? am_h : am_l, sfb_my_out, my_inv);
    float peer_inv = __shfl_xor_sync(0xffffffffu, my_inv, 1);
    float inv_h = (t0 == 0) ? my_inv : peer_inv;
    float inv_l = (t0 == 0) ? peer_inv : my_inv;
    da_h_out = nvfp4_sp_cvt_f32x8_e2m1x8(
        dh[0] * inv_h, dh[1] * inv_h, dh[2] * inv_h, dh[3] * inv_h,
        dh[4] * inv_h, dh[5] * inv_h, dh[6] * inv_h, dh[7] * inv_h
    );
    da_l_out = nvfp4_sp_cvt_f32x8_e2m1x8(
        dl[0] * inv_l, dl[1] * inv_l, dl[2] * inv_l, dl[3] * inv_l,
        dl[4] * inv_l, dl[5] * inv_l, dl[6] * inv_l, dl[7] * inv_l
    );
}

template <int D_PAD, int BQ, int N_COMP_W, int N_STG, int PROD_REGS, int COMP_REGS>
__device__ __forceinline__ void attn_nvfp4_sp_bwd_dq_opt_impl(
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
    constexpr int ROW_B = D_PAD / 2;
    constexpr int SF_STR = (D_PAD == 64) ? 4 : 8;
    constexpr int N_DK = (D_PAD + 63) / 64;
    constexpr int N_DN = D_PAD / 8;
    constexpr int N_G32 = (D_PAD + 31) / 32;
    constexpr int SQ_B = BQ * ROW_B;
    constexpr int SSFQ_B = BQ * SF_STR;
    constexpr int Q_TX_B = 2 * (SQ_B + SSFQ_B);
    constexpr int SK_STG = BK * ROW_B;
    constexpr int SV_STG = BK * ROW_B;
    constexpr int SKT_STG = D_PAD * 64;
    constexpr int SFK_STG = BK * SF_STR;
    constexpr int SFV_STG = BK * SF_STR;
    constexpr int SFKT_STG = D_PAD * 4;
    constexpr int KV_TX_B = SK_STG + SV_STG + SKT_STG + SFK_STG + SFV_STG + SFKT_STG;
    constexpr int OFF_SQ = 0;
    constexpr int OFF_SDO = SQ_B;
    constexpr int OFF_SSFQ = 2 * SQ_B;
    constexpr int OFF_SSFDO = 2 * SQ_B + SSFQ_B;
    constexpr int OFF_SK = (2 * (SQ_B + SSFQ_B) + 127) & ~127;
    constexpr int OFF_SV = OFF_SK + N_STG * SK_STG;
    constexpr int OFF_SKT = OFF_SV + N_STG * SV_STG;
    constexpr int OFF_SSFK = OFF_SKT + N_STG * SKT_STG;
    constexpr int OFF_SSFV = OFF_SSFK + N_STG * SFK_STG;
    constexpr int OFF_SSFKT = OFF_SSFV + N_STG * SFV_STG;
    constexpr int OFF_MBAR = OFF_SSFKT + N_STG * SFKT_STG;
    constexpr uint32_t OFF_CLC = static_cast<uint32_t>((OFF_MBAR + 16 + N_STG * 16 + 15) & ~15);
    static_assert(OFF_CLC + ATTN_CLC_SMEM_BYTES <= (BQ == 64 ? 49152 : 101376), "SP dQ SMEM exceeded");
    static_assert(
        AttnRegPoolGuard<(N_COMP_W + 4) * 32, (BQ == 64 ? 2 : 1), N_COMP_W, PROD_REGS, COMP_REGS>::ok,
        "SP dQ reg pool exceeded"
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
                int qt128_p = (BQ == 128) ? qt : (qt >> 1);
                if (ks < ke && do_exp_tile[static_cast<int64_t>(hq) * n_qt128 + qt128_p] != 0u) {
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
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ,    Q_fp4  + qid * SQ_B,   SQ_B,   mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SDO,   dO_fp4 + qid * SQ_B,   SQ_B,   mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ,  SFQ    + qid * SSFQ_B, SSFQ_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFDO, SFdO   + qid * SSFQ_B, SSFQ_B, mb0, pol_ef);
                        } else {
                            int64_t qid = static_cast<int64_t>(hq) * n_qt128 + (qt >> 1);
                            int64_t roff = qid * 128 + (qt & 1) * 64;
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ,    Q_fp4  + roff * ROW_B,  SQ_B,   mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SDO,   dO_fp4 + roff * ROW_B,  SQ_B,   mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ,  SFQ    + roff * SF_STR, SSFQ_B, mb0, pol_ef);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFDO, SFdO   + roff * SF_STR, SSFQ_B, mb0, pol_ef);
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
                w = attn_clc_producer_next(
                    sbase + OFF_CLC, clc_tid_ptr, seq, clc_par0, clc_par1, done_par0, done_par1
                );
            }
        }
        return;
    }

    ptx_setmaxnreg_inc<COMP_REGS>();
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
    uint32_t sfq_s       = sbase + OFF_SSFQ  + static_cast<uint32_t>((q_row_off + g + 8 * t0) * SF_STR);
    uint32_t k_base_dk0  = sbase + OFF_SK    + static_cast<uint32_t>(swz_nvfp4_row<ROW_B>(b_lrow, b_lcol));
    uint32_t k_base_dk1  = (D_PAD == 96)
        ? (sbase + OFF_SK + static_cast<uint32_t>(128 * 32 + lane * 16))
        : (k_base_dk0 ^ 32u);
    uint32_t kt_sp_s     = sbase + OFF_SKT   + static_cast<uint32_t>(swz_fp8<64>(sp_lrow, sp_lcol));
    uint32_t sfk_base_s  = sbase + OFF_SSFK  + static_cast<uint32_t>((lt * 8 + g) * SF_STR);
    uint32_t sfkt_base_s = sbase + OFF_SSFKT + static_cast<uint32_t>((lt * 8 + g) * 4);

    bool has_softcap    = (softcap > 0.0f);
    float sm_scale_log2 = sm_scale * LOG2E_F;
    float sc_inv        = has_softcap ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float cap_l2        = softcap * LOG2E_F;
    float sm_scale_pre  = sm_scale * 128.0f;
    float log2_sc_pre   = attn_lg2_f32(sm_scale_pre);
    float inv_sc_pre    = attn_rcp_f32(sm_scale_pre);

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
        int qt128 = (BQ == 128) ? qt : (qt >> 1);
        uint8_t eb = do_exp_tile[static_cast<int64_t>(hq) * n_qt128 + qt128];
        float2 ld_hi = (r_hi < T) ? LD_ht[static_cast<int64_t>(hq) * T_pad + r_hi] : make_float2(1e30f, 0.0f);
        float2 ld_lo = (r_lo < T) ? LD_ht[static_cast<int64_t>(hq) * T_pad + r_lo] : make_float2(1e30f, 0.0f);
        float L_hi = ld_hi.x;
        float D_hi = ld_hi.y;
        float L_lo = ld_lo.x;
        float D_lo = ld_lo.y;
        float off_hi = log2_sc_pre - L_hi;
        float off_lo = log2_sc_pre - L_lo;
        float d_sc_hi = 0.0f;
        float d_sc_lo = 0.0f;
        float dq_acc[4][N_DN];
        attn_zero_acc4(dq_acc);

        if (kt_start < kt_end && eb != 0u) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(q_par));
            q_par ^= 1;
            uint32_t q_reg[4][N_DK];
            uint32_t do_reg[4][N_DK];
            uint32_t sfq_reg[N_DK];
            uint32_t sfdo_reg[N_DK];
            ptx_ldmatrix_x4_saddr(q_reg[0][0],  q_reg[1][0],  q_reg[2][0],  q_reg[3][0],  q_s0_dk0);
            ptx_ldmatrix_x4_saddr(
                do_reg[0][0], do_reg[1][0], do_reg[2][0], do_reg[3][0],
                q_s0_dk0 + static_cast<uint32_t>(OFF_SDO - OFF_SQ)
            );
            sfq_reg[0]  = ptx_lds_u32(sfq_s);
            sfdo_reg[0] = ptx_lds_u32(sfq_s + static_cast<uint32_t>(OFF_SSFDO - OFF_SSFQ));
            if constexpr (D_PAD == 128) {
                ptx_ldmatrix_x4_saddr(q_reg[0][1], q_reg[1][1], q_reg[2][1], q_reg[3][1], q_s0_dk1);
                ptx_ldmatrix_x4_saddr(
                    do_reg[0][1], do_reg[1][1], do_reg[2][1], do_reg[3][1],
                    q_s0_dk1 + static_cast<uint32_t>(OFF_SDO - OFF_SQ)
                );
                sfq_reg[1]  = ptx_lds_u32(sfq_s + 4u);
                sfdo_reg[1] = ptx_lds_u32(sfq_s + static_cast<uint32_t>(OFF_SSFDO - OFF_SSFQ) + 4u);
            } else if constexpr (D_PAD == 96) {
                ptx_ldmatrix_x2_saddr(q_reg[0][1], q_reg[1][1], q_s0_dk1);
                ptx_ldmatrix_x2_saddr(do_reg[0][1], do_reg[1][1], q_s0_dk1 + static_cast<uint32_t>(OFF_SDO - OFF_SQ));
                q_reg[2][1] = 0u;
                q_reg[3][1] = 0u;
                do_reg[2][1] = 0u;
                do_reg[3][1] = 0u;
                sfq_reg[1]  = ptx_lds_u32(sfq_s + 4u);
                sfdo_reg[1] = ptx_lds_u32(sfq_s + static_cast<uint32_t>(OFF_SSFDO - OFF_SSFQ) + 4u);
            }
            attn_release_smem(sbase + OFF_MBAR + 8u);

            for (int kt = kt_start; kt < kt_end; ++kt) {
                ptx_mbar_wait_parity_acquire_cta(
                    sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par)
                );
                int k0 = kt * BK;
                int k1 = k0 + BK;
                bool is_full = (single_doc != 0) && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                            && (!causal || (k1 - 1) <= q0)
                            && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);
                uint32_t k_stg_dk0 = k_base_dk0 + static_cast<uint32_t>(buf * SK_STG);
                uint32_t k_stg_dk1 = k_base_dk1 + static_cast<uint32_t>(buf * SK_STG);
                uint32_t sfk_stg_s = sfk_base_s + static_cast<uint32_t>(buf * SFK_STG);

                uint32_t da_h[2] = {0u, 0u};
                uint32_t da_l[2] = {0u, 0u};
                uint32_t sfb_my[2] = {0u, 0u};
                uint32_t bh_a[2] = {0x44u, 0x44u};
                uint32_t bl_a[2] = {0x44u, 0x44u};
                bool any_active = false;

                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int k_h0 = k0 + half * 64;
                    if (!is_full) {
                        int k_h1 = k_h0 + 64;
                        bool v_hi = (k_span_hi > 0u) && (k_lo_hi < k_h1)
                                 && (k_lo_hi + static_cast<int>(k_span_hi) > k_h0);
                        bool v_lo = (k_span_lo > 0u) && (k_lo_lo < k_h1)
                                 && (k_lo_lo + static_cast<int>(k_span_lo) > k_h0);
                        if (!__any_sync(0xffffffffu, v_hi || v_lo)) {
                            continue;
                        }
                    }
                    float s_acc[4][8];
                    attn_zero_acc4(s_acc);
                    uint32_t k_kc_dk0 = k_stg_dk0 + static_cast<uint32_t>(half * 64 * ((D_PAD == 96) ? 32 : ROW_B));
                    uint32_t k_kc_dk1 = (D_PAD == 96)
                        ? (k_stg_dk1 + static_cast<uint32_t>(half * 64 * 16))
                        : (k_kc_dk0 ^ 32u);
                    uint32_t sfk_kc_s = sfk_stg_s + static_cast<uint32_t>(half * 64 * SF_STR);
                    nvfp4_sp_omma_wp4_half<D_PAD, ROW_B, SF_STR, N_DK, true, false>(
                        s_acc, q_reg, sfq_reg, 0u, 0u, 0u, k_kc_dk0, k_kc_dk1, sfk_kc_s, lane
                    );

                    if (!is_full) {
                        nvfp4_sp_mask_scores_raw<8>(s_acc, k_h0, lt, k_lo_hi, k_span_hi, k_lo_lo, k_span_lo);
                    }

                    float kh[8];
                    float kl[8];
                    uint32_t nib_h0, nib_h1, nib_l0, nib_l1;
                    float mha, mhb, mla, mlb;
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[0][0], s_acc[1][0], s_acc[0][2], s_acc[1][2],
                        s_acc[0][4], s_acc[1][4], s_acc[0][6], s_acc[1][6],
                        kh[0], kh[1], kh[2], kh[3], nib_h0, mha
                    );
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[2][0], s_acc[3][0], s_acc[2][2], s_acc[3][2],
                        s_acc[2][4], s_acc[3][4], s_acc[2][6], s_acc[3][6],
                        kl[0], kl[1], kl[2], kl[3], nib_l0, mla
                    );
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[0][1], s_acc[1][1], s_acc[0][3], s_acc[1][3],
                        s_acc[0][5], s_acc[1][5], s_acc[0][7], s_acc[1][7],
                        kh[4], kh[5], kh[6], kh[7], nib_h1, mhb
                    );
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[2][1], s_acc[3][1], s_acc[2][3], s_acc[3][3],
                        s_acc[2][5], s_acc[3][5], s_acc[2][7], s_acc[3][7],
                        kl[4], kl[5], kl[6], kl[7], nib_l1, mlb
                    );

                    float ph[8];
                    float pl[8];
                    bool half_active;
                    if (!has_softcap) {
                        half_active = !__all_sync(
                            0xffffffffu,
                            (__fmaf_rn(fmaxf(mha, mhb), sm_scale_log2, -L_hi) < -13.0f)
                            && (__fmaf_rn(fmaxf(mla, mlb), sm_scale_log2, -L_lo) < -13.0f)
                        );
                        if (half_active) {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                ph[i] = fast_ex2_f32(__fmaf_rn(kh[i], sm_scale_log2, off_hi));
                                pl[i] = fast_ex2_f32(__fmaf_rn(kl[i], sm_scale_log2, off_lo));
                            }
                        }
                    } else {
                        half_active = nvfp4_sp_bwd_dq_softcap_p(
                            kh, kl, fmaxf(mha, mhb), fmaxf(mla, mlb),
                            L_hi, L_lo, off_hi, off_lo, sc_inv, cap_l2, is_full, ph, pl
                        );
                    }
                    if (half_active) {
                        any_active = true;
                        bh_a[half] = nib_h0 | (nib_h1 << 4);
                        bl_a[half] = nib_l0 | (nib_l1 << 4);

                        attn_zero_acc4(s_acc);
                        uint32_t v_kc_dk0 = k_kc_dk0 + static_cast<uint32_t>(OFF_SV - OFF_SK);
                        uint32_t v_kc_dk1 = k_kc_dk1 + static_cast<uint32_t>(OFF_SV - OFF_SK);
                        uint32_t sfv_kc_s = sfk_kc_s + static_cast<uint32_t>(OFF_SSFV - OFF_SSFK);
                        nvfp4_sp_omma_wp4_half<D_PAD, ROW_B, SF_STR, N_DK, true, false>(
                            s_acc, do_reg, sfdo_reg, 0u, 0u, 0u, v_kc_dk0, v_kc_dk1, sfv_kc_s, lane
                        );

                        nvfp4_sp_bwd_dq_quant_ds_half(
                            s_acc, ph, pl, nib_h0, nib_h1, nib_l0, nib_l1,
                            D_hi, D_lo, d_sc_hi, d_sc_lo, t0,
                            da_h[half], da_l[half], sfb_my[half]
                        );
                    }
                }

                if (any_active) {
                    uint32_t sf01 = sfb_my[0] | (sfb_my[1] << 16);
                    uint32_t sfds_reg = sf01 | (__shfl_xor_sync(0xffffffffu, sf01, 2) << 8);
                    uint32_t ep_reg = transpose_4x4_bytes_quad(
                        bh_a[0] | (bl_a[0] << 8) | (bh_a[1] << 16) | (bl_a[1] << 24), lt
                    );
                    uint32_t sfkt_stg = sfkt_base_s + static_cast<uint32_t>(buf * SFKT_STG);
                    uint32_t kt_sp_stg = kt_sp_s + static_cast<uint32_t>(buf * SKT_STG);
                    nvfp4_sp_omma_168128_loop<N_DN, N_G32, true>(
                        dq_acc, da_h[0], da_l[0], da_h[1], da_l[1], ep_reg, sfds_reg, kt_sp_stg, sfkt_stg
                    );
                }
                attn_release_smem(sbase + OFF_MBAR + static_cast<uint32_t>(2 + N_STG + buf) * 8u);
                if (++buf == N_STG) {
                    buf = 0;
                    c_par ^= 1;
                }
            }
        }

        d_sc_hi = attn_quad_sum_f32(d_sc_hi) * inv_sc_pre;
        d_sc_lo = attn_quad_sum_f32(d_sc_lo) * inv_sc_pre;
        if (!has_softcap && lt == 0) {
            if (r_hi < T) LD_ht[static_cast<int64_t>(hq) * T_pad + r_hi].y = d_sc_hi;
            if (r_lo < T) LD_ht[static_cast<int64_t>(hq) * T_pad + r_lo].y = d_sc_lo;
        }
        float out_sc = ATTN_PRESCALE_INV * ((eb != 0u) ? __uint_as_float(static_cast<uint32_t>(eb) << 23) : 0.0f);
        nvfp4_bwd_store_bf16_pair_256<N_DN>(dQ_out, dq_acc, out_sc, r_hi, r_lo, T, H_q, hq, 0, D_k, lt);
        w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    }
    ptx_bar_sync(1, N_COMP_W * 32);
    if (tid == 0) ptx_pdl_launch_dependents();
}

#define DEFINE_ATTN_SP_BWD_DQ(NAME, DP, BQ, NCW, NSTG, MIN_CTA, PREGS, CREGS) \
extern "C" __global__ __launch_bounds__((NCW + 4) * 32, MIN_CTA) void NAME( \
    const uint8_t* q4, const uint8_t* sfq, const uint8_t* do4, const uint8_t* sfdo, \
    const uint8_t* k4, const uint8_t* sfk, const uint8_t* v4, const uint8_t* sfv, \
    const uint8_t* kt4, const uint8_t* sfkt, float2* ld_ht, const uint8_t* do_exp, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dq, \
    int T, int T_pad, int Hq, int Hk, int Dk, int causal, int win, float scale, float cap \
) { \
    attn_nvfp4_sp_bwd_dq_opt_impl<DP, BQ, NCW, NSTG, PREGS, CREGS>( \
        q4, sfq, do4, sfdo, k4, sfk, v4, sfv, kt4, sfkt, ld_ht, do_exp, ds, de, dq, \
        T, T_pad, Hq, Hk, Dk, causal, win, scale, cap \
    ); \
}

DEFINE_ATTN_SP_BWD_DQ(mt_attn_nvfp4_sp_bwd_dq_d64,   64,  64, 4, 3, 2, 32, 224)
DEFINE_ATTN_SP_BWD_DQ(mt_attn_nvfp4_sp_bwd_dq_d96,   96, 128, 8, 3, 1, 40, 232)
DEFINE_ATTN_SP_BWD_DQ(mt_attn_nvfp4_sp_bwd_dq_d128, 128, 128, 8, 3, 1, 32, 232)
