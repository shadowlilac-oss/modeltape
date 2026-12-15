// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

template <int D_FP4, int TAIL_FP8, int D_V_PAD, int BK>
__device__ __forceinline__ void attn_nvfp4_bwd_dkv_wide_impl(
    const uint8_t* __restrict__ K_fp4,   const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ K_fp8,   const uint8_t* __restrict__ SFK8,
    const uint8_t* __restrict__ V_fp4,   const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ Q_fp4,   const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ Q_fp8,   const uint8_t* __restrict__ SFQ8,
    const uint8_t* __restrict__ dO_fp4,  const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ QT_fp4,  const uint8_t* __restrict__ SFQT,
    const uint8_t* __restrict__ dOT_fp4, const uint8_t* __restrict__ SFdOT,
    const float*   __restrict__ LSE_log2,const float*   __restrict__ Delta,
    const int32_t* __restrict__ doc_start,const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dK_out,  __nv_bfloat16* __restrict__ dV_out,
    int T, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap,
    const float* __restrict__ do_scale_pair
) {
    constexpr int BQ = 64, N_STG = 2, RED_WN = 2;
    constexpr int NUM_WM   = BK / 64;           // 2 (MLA BK=128) or 1 (D256 BK=64)
    constexpr bool RES_KV  = (NUM_WM > 1);
    constexpr int D_QK_PAD = D_FP4 + TAIL_FP8;
    constexpr int K_ROW_B  = D_FP4 / 2;
    constexpr int V_ROW_B  = D_V_PAD / 2;
    constexpr int SFK_B    = D_FP4 / 16;
    constexpr int SFV_B    = D_V_PAD / 16;
    constexpr int N_FP4_W  = (D_FP4 / 64) / 2;
    constexpr int N_DV_W   = (D_V_PAD / 64) / 2;
    constexpr int DK_WARP  = D_QK_PAD / 2;      // 96 (MLA) or 128 (D=256)
    constexpr int DV_WARP  = D_V_PAD / 2;       // 64 (MLA) or 128 (D=256)
    constexpr int DK_NT    = DK_WARP / 8;       // 12 (MLA) or 16 (D=256)
    constexpr int DV_NT    = DV_WARP / 8;       // 8 (MLA) or 16 (D=256)

    constexpr int SQ_STG    = BQ * K_ROW_B;
    constexpr int SDO_STG   = BQ * V_ROW_B;
    constexpr int SQT_STG   = D_QK_PAD * 32;
    constexpr int SDOT_STG  = D_V_PAD * 32;
    constexpr int SFQ_STG   = BQ * SFK_B;
    constexpr int SFDO_STG  = BQ * SFV_B;
    constexpr int SFQT_STG  = D_QK_PAD * 4;
    constexpr int SFDOT_STG = D_V_PAD * 4;
    constexpr int SQ8_STG   = (TAIL_FP8 > 0) ? (BQ * TAIL_FP8) : 0;
    constexpr int SF8_STG   = (TAIL_FP8 > 0) ? (BQ * 4) : 0;
    constexpr int SL_STG    = BQ * 4;
    constexpr int SD_STG    = BQ * 4;
    constexpr int Q_TX_B    = SQ_STG + SDO_STG + SQT_STG + SDOT_STG + SFQ_STG + SFDO_STG + SFQT_STG + SFDOT_STG + SQ8_STG + SF8_STG;

    constexpr int SK_R_B    = BK * K_ROW_B;
    constexpr int SV_R_B    = BK * V_ROW_B;
    constexpr int SFK_R_B   = BK * SFK_B;
    constexpr int SFV_R_B   = BK * SFV_B;
    constexpr int SK8_R_B   = (TAIL_FP8 > 0) ? (BK * TAIL_FP8) : 0;
    constexpr int SFK8_R_B  = (TAIL_FP8 > 0) ? (BK * 4) : 0;
    constexpr int KV_TX_B   = SK_R_B + SV_R_B + SFK_R_B + SFV_R_B + SK8_R_B + SFK8_R_B;

    constexpr int OFF_SQ     = 0;
    constexpr int OFF_SDO    = OFF_SQ     + N_STG * SQ_STG;
    constexpr int OFF_SQT    = OFF_SDO    + N_STG * SDO_STG;
    constexpr int OFF_SDOT   = OFF_SQT    + N_STG * SQT_STG;
    constexpr int OFF_SFQ    = OFF_SDOT   + N_STG * SDOT_STG;
    constexpr int OFF_SFDO   = OFF_SFQ    + N_STG * SFQ_STG;
    constexpr int OFF_SFQT   = OFF_SFDO   + N_STG * SFDO_STG;
    constexpr int OFF_SFDOT  = OFF_SFQT   + N_STG * SFQT_STG;
    constexpr int OFF_SQ8    = OFF_SFDOT  + N_STG * SFDOT_STG;
    constexpr int OFF_SFQ8   = OFF_SQ8    + N_STG * SQ8_STG;
    constexpr int OFF_SL     = OFF_SFQ8   + N_STG * SF8_STG;
    constexpr int OFF_SD     = OFF_SL     + N_STG * SL_STG;
    constexpr int OFF_SRED   = OFF_SD     + N_STG * SD_STG;
    constexpr int OFF_SPT    = OFF_SRED   + 4 * 2 * RED_WN * 32 * 16; // 8,192 B
    constexpr int OFF_SK_R   = OFF_SPT    + 16 * 128 * 4;             // 8,192 B (wd==0 writes, both wd read!)
    constexpr int OFF_SV_R   = OFF_SK_R   + (RES_KV ? SK_R_B   : 0);
    constexpr int OFF_SFK_R  = OFF_SV_R   + SV_R_B;                   // resident V for BOTH MLA & D256 (frees 10 regs!)
    constexpr int OFF_SFV_R  = OFF_SFK_R  + (RES_KV ? SFK_R_B  : 0);
    constexpr int OFF_SK8_R  = OFF_SFV_R  + SFV_R_B;
    constexpr int OFF_SFK8_R = OFF_SK8_R  + (RES_KV ? SK8_R_B  : 0);
    constexpr int OFF_MBAR   = OFF_SFK8_R + (RES_KV ? SFK8_R_B : 0);

    // 2-stage TMA SMEM: 99,968 B (D256 BK=64 with resident V) <= 99 KB (101,376 B)!
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int32_t* sMeta = reinterpret_cast<int32_t*>(smem_raw + OFF_MBAR + 64);

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    if (tid == 0) {
        int n_qt_ = (T + BQ - 1) >> 6;
        int n_kt_ = (T + BK - 1) / BK;
        int G_    = H_q / H_k;
        int bid_  = blockIdx.x, kt_ = bid_ / H_k, hk_ = bid_ - kt_ * H_k;
        int k0_   = kt_ * BK;
        int q_min_cta = causal ? k0_ : 0, q_max_cta = T;
        if (window_size > 0) { int wh = k0_ + BK - 1 + window_size; if (wh < q_max_cta) q_max_cta = wh; }
        if (doc_start != nullptr) {
            int ds0 = doc_start[k0_ < T ? k0_ : (T - 1)];
            int de1 = doc_end[(k0_ + BK - 1 < T) ? (k0_ + BK - 1) : (T - 1)];
            if (ds0 > q_min_cta) q_min_cta = ds0;
            if (de1 < q_max_cta) q_max_cta = de1;
        }
        int qt_s = q_min_cta >> 6, qt_e = (q_max_cta + BQ - 1) >> 6;
        if (qt_s < 0) qt_s = 0;
        if (qt_e > n_qt_) qt_e = n_qt_;
        int n_qt_act_ = (qt_e > qt_s) ? (qt_e - qt_s) : 0;
        sMeta[0] = kt_; sMeta[1] = hk_; sMeta[2] = qt_s; sMeta[3] = n_qt_act_;
        sMeta[4] = G_ * n_qt_act_; sMeta[5] = n_qt_; sMeta[6] = n_kt_; sMeta[7] = G_;

        ptx_mbar_init(sbase + OFF_MBAR + 0u, 1u);
        ptx_mbar_init(sbase + OFF_MBAR + 8u, 8u);
        #pragma unroll
        for (int s = 0; s < N_STG; ++s) {
            ptx_mbar_init(sbase + OFF_MBAR + static_cast<uint32_t>(2 + s) * 8u, 1u);
            ptx_mbar_init(sbase + OFF_MBAR + static_cast<uint32_t>(4 + s) * 8u, 8u);
        }
    }
    ptx_fence_mbarrier_init_cluster();
    __syncthreads();

    // ==================== WARP 8..11: 2-STAGE TMA PRODUCER WG ====================
    if (wid >= 8) {
        ptx_setmaxnreg_dec<40>();
        if (wid == 8) {
            int total_steps = sMeta[4];
            if (total_steps > 0) {
                int kt = sMeta[0], hk = sMeta[1], qt_start = sMeta[2], n_qt_act = sMeta[3];
                int n_qt = sMeta[5], n_kt = sMeta[6], G = sMeta[7];
                uint64_t pol = ptx_createpolicy_l2_evict_last();
                if (lane == 0) {
                    int64_t kvid = (int64_t)hk * n_kt + kt;
                    uint32_t mb0 = sbase + OFF_MBAR;
                    ptx_mbar_arrive_expect_tx_release_cta(mb0, KV_TX_B);
                    if constexpr (RES_KV) {
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK_R,   K_fp4 + kvid * SK_R_B,  SK_R_B,  mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV_R,   V_fp4 + kvid * SV_R_B,  SV_R_B,  mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFK_R,  SFK   + kvid * SFK_R_B, SFK_R_B, mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFV_R,  SFV   + kvid * SFV_R_B, SFV_R_B, mb0, pol);
                        if constexpr (TAIL_FP8 > 0) {
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK8_R,  K_fp8 + kvid * SK8_R_B,  SK8_R_B,  mb0, pol);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFK8_R, SFK8  + kvid * SFK8_R_B, SFK8_R_B, mb0, pol);
                        }
                    } else {
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ,    K_fp4 + kvid * SK_R_B,  SK_R_B,  mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFQ,   SFK   + kvid * SFK_R_B, SFK_R_B, mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV_R,  V_fp4 + kvid * SV_R_B,  SV_R_B,  mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFV_R, SFV   + kvid * SFV_R_B, SFV_R_B, mb0, pol);
                        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, 0u);
                    }
                }
                __syncwarp();

                int p_st = 0, p_epar = 0;
                for (int step = 0; step < total_steps; ++step) {
                    if (step >= N_STG && lane == 0) ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(4 + p_st) * 8u, static_cast<uint32_t>(p_epar));
                    __syncwarp();
                    int gi = step / n_qt_act, qt = qt_start + (step - gi * n_qt_act), hq = hk * G + gi;

                    float* sL_p = reinterpret_cast<float*>(smem_raw + OFF_SL + p_st * SL_STG);
                    float* sD_p = reinterpret_cast<float*>(smem_raw + OFF_SD + p_st * SD_STG);
                    #pragma unroll 1
                    for (int u = 0; u < 2; ++u) {
                        int qr = lane + u * 32;
                        int q_tok = qt * BQ + qr;
                        if (q_tok < T) {
                            sL_p[qr] = LSE_log2[(int64_t)q_tok * H_q + hq];
                            sD_p[qr] = Delta[(int64_t)q_tok * H_q + hq];
                        } else {
                            sL_p[qr] = 1e30f; sD_p[qr] = 0.0f;
                        }
                    }
                    __syncwarp();
                    if (lane == 0) {
                        uint32_t mb_f = sbase + OFF_MBAR + static_cast<uint32_t>(2 + p_st) * 8u;
                        int64_t qid = (int64_t)hq * n_qt + qt;
                        ptx_mbar_arrive_expect_tx_release_cta(mb_f, Q_TX_B);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ    + p_st * SQ_STG,    Q_fp4   + qid * SQ_STG,    SQ_STG,    mb_f, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SDO   + p_st * SDO_STG,   dO_fp4  + qid * SDO_STG,   SDO_STG,   mb_f, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQT   + p_st * SQT_STG,   QT_fp4  + qid * SQT_STG,   SQT_STG,   mb_f, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SDOT  + p_st * SDOT_STG,  dOT_fp4 + qid * SDOT_STG,  SDOT_STG,  mb_f, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFQ   + p_st * SFQ_STG,   SFQ     + qid * SFQ_STG,   SFQ_STG,   mb_f, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFDO  + p_st * SFDO_STG,  SFdO    + qid * SFDO_STG,  SFDO_STG,  mb_f, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFQT  + p_st * SFQT_STG,  SFQT    + qid * SFQT_STG,  SFQT_STG,  mb_f, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFDOT + p_st * SFDOT_STG, SFdOT   + qid * SFDOT_STG, SFDOT_STG, mb_f, pol);
                        if constexpr (TAIL_FP8 > 0) {
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ8  + p_st * SQ8_STG, Q_fp8 + qid * SQ8_STG, SQ8_STG, mb_f, pol);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFQ8 + p_st * SF8_STG, SFQ8  + qid * SF8_STG, SF8_STG, mb_f, pol);
                        }
                    }
                    if (++p_st == N_STG) { p_st = 0; if (step >= N_STG) p_epar ^= 1; }
                }
            }
        }
        return;
    }

    // ==================== WARP 0..7: COOPERATIVE (wm=4, wd=2) COMPUTE ====================
    ptx_setmaxnreg_inc<232>();
    int bid = blockIdx.x;
    int kt = sMeta[0], hk = sMeta[1], qt_start = sMeta[2], n_qt_act = sMeta[3], total_steps = sMeta[4];
    int k0 = kt * BK;
    int wm = wid >> 1, wd = wid & 1;
    int g = lane >> 2, lt = lane & 3, t0 = lane & 1;
    int spt_lane = wm * 32 + lane;

    bool cta_single_doc = (doc_start == nullptr) || (doc_start[k0 < T ? k0 : (T - 1)] == doc_start[(k0 + BK - 1 < T) ? (k0 + BK - 1) : (T - 1)]);
    int cta_ds = (doc_start != nullptr) ? doc_start[k0 < T ? k0 : (T - 1)] : 0;
    int cta_de = (doc_end   != nullptr) ? doc_end[k0 < T ? k0 : (T - 1)]   : T;

    float dk_acc[NUM_WM][4][DK_NT], dv_acc[NUM_WM][4][DV_NT];
    #pragma unroll
    for (int mi = 0; mi < NUM_WM; ++mi) {
        #pragma unroll
        for (int dn = 0; dn < DK_NT; ++dn) { dk_acc[mi][0][dn]=0; dk_acc[mi][1][dn]=0; dk_acc[mi][2][dn]=0; dk_acc[mi][3][dn]=0; }
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) { dv_acc[mi][0][dn]=0; dv_acc[mi][1][dn]=0; dv_acc[mi][2][dn]=0; dv_acc[mi][3][dn]=0; }
    }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float sm_scale_pre  = sm_scale * 128.0f;
    bool has_softcap    = (softcap > 0.0f);
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    int klc    = ((lane >> 4) & 1) << 4;
    int dk_off = wd * DK_WARP, dv_off = wd * DV_WARP;
    uint32_t rng_w = (uint32_t)bid * 2654435761u ^ (uint32_t)tid * 2246822519u;

    auto reduce_s8_wd = [&](float (&arr)[4][8]) {
        float* sRed_p = reinterpret_cast<float*>(smem_raw + OFF_SRED);
        #pragma unroll
        for (int base = 0; base < 8; base += RED_WN) {
            #pragma unroll
            for (int k = 0; k < RED_WN; ++k) {
                *reinterpret_cast<float4*>(sRed_p + (((wm * 2 + wd) * RED_WN + k) * 32 + lane) * 4) =
                    make_float4(arr[0][base + k], arr[1][base + k], arr[2][base + k], arr[3][base + k]);
            }
            attn_bar_sync(wm + 1, 64);
            #pragma unroll
            for (int k = 0; k < RED_WN; ++k) {
                float4 p0 = *reinterpret_cast<const float4*>(sRed_p + (((wm * 2 + (wd ^ 1)) * RED_WN + k) * 32 + lane) * 4);
                arr[0][base + k] += p0.x; arr[1][base + k] += p0.y;
                arr[2][base + k] += p0.z; arr[3][base + k] += p0.w;
            }
            attn_bar_sync(wm + 1, 64);
        }
    };

    auto apply_mask_dkv = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= T) || (q_pos >= T) || (q_pos >= de) || (q_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };

    if (total_steps > 0) {
        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, 0u);
        uint32_t k_reg[4][RES_KV ? 1 : N_FP4_W];
        uint32_t sfk_reg[RES_KV ? 1 : N_FP4_W];
        if constexpr (!RES_KV) {
            int klr0 = wm * 16 + (lane & 15), sf_kr0 = wm * 16 + g + 8 * t0;
            #pragma unroll
            for (int loc = 0; loc < N_FP4_W; ++loc) {
                int dk = loc * 2 + wd;
                ptx_ldmatrix_x4_saddr(k_reg[0][loc], k_reg[1][loc], k_reg[2][loc], k_reg[3][loc], sbase + OFF_SQ + static_cast<uint32_t>(swz_strip64(klr0, dk * 32 + klc, BK)));
                sfk_reg[loc] = ptx_lds_u32(sbase + OFF_SFQ + static_cast<uint32_t>(sf_kr0 * SFK_B + dk * 4));
            }
            __syncwarp();
            if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + 8u);
        }

        int buf = 0, c_par = 0;
        int qt = qt_start, qt_end = qt_start + n_qt_act;
        for (int step = 0; step < total_steps; ++step) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par));

            int q0 = qt * BQ, q1 = q0 + BQ;
            bool is_full = cta_single_doc && (q0 >= cta_ds) && (q1 <= cta_de) && (q1 <= T) && (k0 + BK <= T)
                        && (!causal || q0 >= (k0 + BK - 1))
                        && (window_size <= 0 || ((q1 - 1) - window_size + 1) <= k0);
            uint32_t rng_st = rng_w ^ ((uint32_t)step * 0x9E3779B9u);

            #pragma unroll
            for (int mi = 0; mi < NUM_WM; ++mi) {
                int k_row_off = (mi * 4 + wm) * 16;
                int rk_hi = k0 + k_row_off + g, rk_lo = rk_hi + 8;
                int klr   = k_row_off + (lane & 15);
                int sf_kr = k_row_off + g + 8 * t0;

                float st_acc[4][8];
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) { st_acc[0][wn]=0; st_acc[1][wn]=0; st_acc[2][wn]=0; st_acc[3][wn]=0; }
                uint32_t b_buf[4][2];
                {
                    uint32_t sq_st  = sbase + OFF_SQ  + static_cast<uint32_t>(buf * SQ_STG);
                    uint32_t sfq_st = sbase + OFF_SFQ + static_cast<uint32_t>(buf * SFQ_STG);
                    #pragma unroll
                    for (int loc = 0; loc < N_FP4_W; ++loc) {
                        int dk = loc * 2 + wd;
                        uint32_t k0r, k1r, k2r, k3r, sfk_u;
                        if constexpr (RES_KV) {
                            ptx_ldmatrix_x4_saddr(k0r, k1r, k2r, k3r, sbase + OFF_SK_R + static_cast<uint32_t>(swz_strip64(klr, dk * 32 + klc, BK)));
                            sfk_u = ptx_lds_u32(sbase + OFF_SFK_R + static_cast<uint32_t>(sf_kr * SFK_B + dk * 4));
                        } else {
                            k0r=k_reg[0][loc]; k1r=k_reg[1][loc]; k2r=k_reg[2][loc]; k3r=k_reg[3][loc]; sfk_u=sfk_reg[loc];
                        }
                        uint32_t sfq0 = ptx_lds_u32(sfq_st + static_cast<uint32_t>((lt * 8 + g) * SFK_B + dk * 4));
                        uint32_t sfq1 = ptx_lds_u32(sfq_st + static_cast<uint32_t>((32 + lt * 8 + g) * SFK_B + dk * 4));
                        int col_dk = dk * 32 + b_lcol;
                        ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sq_st + static_cast<uint32_t>(swz_strip64(b_lrow, col_dk, BQ)));
                        #pragma unroll
                        for (int wp = 0; wp < 4; ++wp) {
                            int cur = wp & 1, nxt = cur ^ 1;
                            if (wp + 1 < 4) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sq_st + static_cast<uint32_t>(swz_strip64((wp + 1) * 16 + b_lrow, col_dk, BQ)));
                            if (wp == 0) { omma_sf_16864_bt<0,0,0,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk_u, sfq0); omma_sf_16864_bt<0,0,0,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk_u, sfq0); }
                            else if (wp == 1) { omma_sf_16864_bt<0,0,0,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk_u, sfq0); omma_sf_16864_bt<0,0,0,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk_u, sfq0); }
                            else if (wp == 2) { omma_sf_16864_bt<0,0,0,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk_u, sfq1); omma_sf_16864_bt<0,0,0,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk_u, sfq1); }
                            else { omma_sf_16864_bt<0,0,0,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk_u, sfq1); omma_sf_16864_bt<0,0,0,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk_u, sfq1); }
                        }
                    }
                }
                if constexpr (TAIL_FP8 > 0) {
                    uint32_t k8_0, k8_1, k8_2, k8_3;
                    ldmatrix_x4(k8_0, k8_1, k8_2, k8_3, smem_raw + OFF_SK8_R + swz_fp8<64>(klr, wd * 32 + klc));
                    uint32_t sfk8_u = *reinterpret_cast<const uint32_t*>(smem_raw + OFF_SFK8_R + sf_kr * 4);
                    uint32_t sfq8_0 = *reinterpret_cast<const uint32_t*>(smem_raw + OFF_SFQ8 + buf * SF8_STG + (lt * 8 + g) * 4);
                    uint32_t sfq8_1 = *reinterpret_cast<const uint32_t*>(smem_raw + OFF_SFQ8 + buf * SF8_STG + (32 + lt * 8 + g) * 4);
                    int col8 = wd * 32 + b_lcol;
                    ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], smem_raw + OFF_SQ8 + buf * SQ8_STG + swz_fp8<64>(b_lrow, col8));
                    #pragma unroll
                    for (int wp = 0; wp < 4; ++wp) {
                        int cur = wp & 1, nxt = cur ^ 1;
                        if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], smem_raw + OFF_SQ8 + buf * SQ8_STG + swz_fp8<64>((wp + 1) * 16 + b_lrow, col8));
                        if (wd == 0) {
                            if (wp == 0) { qmma_sf_16832_bt<0,0,0,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], k8_0,k8_1,k8_2,k8_3, b_buf[0][cur],b_buf[1][cur], sfk8_u, sfq8_0); qmma_sf_16832_bt<0,0,0,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], k8_0,k8_1,k8_2,k8_3, b_buf[2][cur],b_buf[3][cur], sfk8_u, sfq8_0); }
                            else if (wp == 1) { qmma_sf_16832_bt<0,0,0,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], k8_0,k8_1,k8_2,k8_3, b_buf[0][cur],b_buf[1][cur], sfk8_u, sfq8_0); qmma_sf_16832_bt<0,0,0,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], k8_0,k8_1,k8_2,k8_3, b_buf[2][cur],b_buf[3][cur], sfk8_u, sfq8_0); }
                            else if (wp == 2) { qmma_sf_16832_bt<0,0,0,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], k8_0,k8_1,k8_2,k8_3, b_buf[0][cur],b_buf[1][cur], sfk8_u, sfq8_1); qmma_sf_16832_bt<0,0,0,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], k8_0,k8_1,k8_2,k8_3, b_buf[2][cur],b_buf[3][cur], sfk8_u, sfq8_1); }
                            else { qmma_sf_16832_bt<0,0,0,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], k8_0,k8_1,k8_2,k8_3, b_buf[0][cur],b_buf[1][cur], sfk8_u, sfq8_1); qmma_sf_16832_bt<0,0,0,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], k8_0,k8_1,k8_2,k8_3, b_buf[2][cur],b_buf[3][cur], sfk8_u, sfq8_1); }
                        } else {
                            if (wp == 0) { qmma_sf_16832_bt<1,0,1,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], k8_0,k8_1,k8_2,k8_3, b_buf[0][cur],b_buf[1][cur], sfk8_u, sfq8_0); qmma_sf_16832_bt<1,0,1,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], k8_0,k8_1,k8_2,k8_3, b_buf[2][cur],b_buf[3][cur], sfk8_u, sfq8_0); }
                            else if (wp == 1) { qmma_sf_16832_bt<1,0,1,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], k8_0,k8_1,k8_2,k8_3, b_buf[0][cur],b_buf[1][cur], sfk8_u, sfq8_0); qmma_sf_16832_bt<1,0,1,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], k8_0,k8_1,k8_2,k8_3, b_buf[2][cur],b_buf[3][cur], sfk8_u, sfq8_0); }
                            else if (wp == 2) { qmma_sf_16832_bt<1,0,1,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], k8_0,k8_1,k8_2,k8_3, b_buf[0][cur],b_buf[1][cur], sfk8_u, sfq8_1); qmma_sf_16832_bt<1,0,1,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], k8_0,k8_1,k8_2,k8_3, b_buf[2][cur],b_buf[3][cur], sfk8_u, sfq8_1); }
                            else { qmma_sf_16832_bt<1,0,1,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], k8_0,k8_1,k8_2,k8_3, b_buf[0][cur],b_buf[1][cur], sfk8_u, sfq8_1); qmma_sf_16832_bt<1,0,1,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], k8_0,k8_1,k8_2,k8_3, b_buf[2][cur],b_buf[3][cur], sfk8_u, sfq8_1); }
                        }
                    }
                }
                reduce_s8_wd(st_acc);

                const float* sL_b = reinterpret_cast<const float*>(smem_raw + OFF_SL + buf * SL_STG);
                float tmax_p = -1e30f;
                int ds_h = 0, de_h = T, ds_l = 0, de_l = T;
                if (!is_full && doc_start != nullptr) {
                    ds_h = (rk_hi < T) ? doc_start[rk_hi] : 0; de_h = (rk_hi < T) ? doc_end[rk_hi] : T;
                    ds_l = (rk_lo < T) ? doc_start[rk_lo] : 0; de_l = (rk_lo < T) ? doc_end[rk_lo] : T;
                }
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) {
                    int qo0 = wn * 8 + (lt << 1), qo1 = qo0 + 1;
                    float l0 = sL_b[qo0], l1 = sL_b[qo1];
                    float s0, s1, s2, s3;
                    if (has_softcap) {
                        float sc_inv = sm_scale * attn_rcp_f32(softcap);
                        float cap_l2 = softcap * LOG2E_F;
                        s0 = cap_l2 * fast_tanh_f32(st_acc[0][wn] * sc_inv);
                        s1 = cap_l2 * fast_tanh_f32(st_acc[1][wn] * sc_inv);
                        s2 = cap_l2 * fast_tanh_f32(st_acc[2][wn] * sc_inv);
                        s3 = cap_l2 * fast_tanh_f32(st_acc[3][wn] * sc_inv);
                    } else {
                        s0=st_acc[0][wn]*sm_scale_log2; s1=st_acc[1][wn]*sm_scale_log2; s2=st_acc[2][wn]*sm_scale_log2; s3=st_acc[3][wn]*sm_scale_log2;
                    }
                    if (!is_full) {
                        s0 = apply_mask_dkv(s0, q0 + qo0, rk_hi, ds_h, de_h); s1 = apply_mask_dkv(s1, q0 + qo1, rk_hi, ds_h, de_h);
                        s2 = apply_mask_dkv(s2, q0 + qo0, rk_lo, ds_l, de_l); s3 = apply_mask_dkv(s3, q0 + qo1, rk_lo, ds_l, de_l);
                    }
                    float d0=s0-l0, d1=s1-l1, d2=s2-l0, d3=s3-l1;
                    tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                    st_acc[0][wn]=d0; st_acc[1][wn]=d1; st_acc[2][wn]=d2; st_acc[3][wn]=d3;
                }
                if (!__all_sync(0xffffffffu, attn_quad_max_f32(tmax_p) < -13.0f)) {
                    uint32_t sfp_hi = 0u, sfp_lo = 0u;
                    uint32_t* sPT = reinterpret_cast<uint32_t*>(smem_raw + OFF_SPT);
                    float inv_cl2 = has_softcap ? attn_rcp_f32(softcap * LOG2E_F) : 0.0f;
                    #pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        int w0 = blk * 2, w1 = w0 + 1;
                        int q00 = w0 * 8 + (lt << 1), q10 = w1 * 8 + (lt << 1);
                        {
                            float dh0=st_acc[0][w0], dh1=st_acc[1][w0], dh2=st_acc[0][w1], dh3=st_acc[1][w1];
                            float eh, p2h; uint32_t sbh; int act_h;
                            pow2_scale_for_p_block_ue4m3(attn_quad_max_f32(fmaxf(fmaxf(dh0, dh1), fmaxf(dh2, dh3))), eh, sbh, p2h, act_h);
                            sfp_hi |= (sbh << (blk * 8));
                            float oh = act_h ? eh : 1e20f;
                            float ph0=fast_ex2_f32(dh0-oh), ph1=fast_ex2_f32(dh1-oh), ph2=fast_ex2_f32(dh2-oh), ph3=fast_ex2_f32(dh3-oh);
                            st_acc[0][w0]=ph0; st_acc[1][w0]=ph1; st_acc[0][w1]=ph2; st_acc[1][w1]=ph3;
                            if (wd == 0) {
                                float c0=1.0f, c1=1.0f, c2=1.0f, c3=1.0f;
                                if (has_softcap) {
                                    auto sc_d = [&](float dv, float lv) -> float { float th = fminf(fmaxf((dv + lv) * inv_cl2, -1.0f), 1.0f); return 1.0f - th * th; };
                                    c0=sc_d(dh0,sL_b[q00]); c1=sc_d(dh1,sL_b[q00+1]); c2=sc_d(dh2,sL_b[q10]); c3=sc_d(dh3,sL_b[q10+1]);
                                }
                                sPT[w0 * 128 + spt_lane] = pack_f32x2_to_f16x2_u32(ph0*p2h*c0, ph1*p2h*c1);
                                sPT[w1 * 128 + spt_lane] = pack_f32x2_to_f16x2_u32(ph2*p2h*c2, ph3*p2h*c3);
                            }
                        }
                        {
                            float dl0=st_acc[2][w0], dl1=st_acc[3][w0], dl2=st_acc[2][w1], dl3=st_acc[3][w1];
                            float el, p2l; uint32_t sbl; int act_l;
                            pow2_scale_for_p_block_ue4m3(attn_quad_max_f32(fmaxf(fmaxf(dl0, dl1), fmaxf(dl2, dl3))), el, sbl, p2l, act_l);
                            sfp_lo |= (sbl << (blk * 8));
                            float ol = act_l ? el : 1e20f;
                            float pl0=fast_ex2_f32(dl0-ol), pl1=fast_ex2_f32(dl1-ol), pl2=fast_ex2_f32(dl2-ol), pl3=fast_ex2_f32(dl3-ol);
                            st_acc[2][w0]=pl0; st_acc[3][w0]=pl1; st_acc[2][w1]=pl2; st_acc[3][w1]=pl3;
                            if (wd == 0) {
                                float c0=1.0f, c1=1.0f, c2=1.0f, c3=1.0f;
                                if (has_softcap) {
                                    auto sc_d = [&](float dv, float lv) -> float { float th = fminf(fmaxf((dv + lv) * inv_cl2, -1.0f), 1.0f); return 1.0f - th * th; };
                                    c0=sc_d(dl0,sL_b[q00]); c1=sc_d(dl1,sL_b[q00+1]); c2=sc_d(dl2,sL_b[q10]); c3=sc_d(dl3,sL_b[q10+1]);
                                }
                                sPT[(8 + w0) * 128 + spt_lane] = pack_f32x2_to_f16x2_u32(pl0*p2l*c0, pl1*p2l*c1);
                                sPT[(8 + w1) * 128 + spt_lane] = pack_f32x2_to_f16x2_u32(pl2*p2l*c2, pl3*p2l*c3);
                            }
                        }
                    }
                    uint32_t pa0 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(st_acc[0][0],st_acc[1][0],st_acc[0][1],st_acc[1][1],st_acc[0][2],st_acc[1][2],st_acc[0][3],st_acc[1][3]), lt);
                    uint32_t pa1 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(st_acc[2][0],st_acc[3][0],st_acc[2][1],st_acc[3][1],st_acc[2][2],st_acc[3][2],st_acc[2][3],st_acc[3][3]), lt);
                    uint32_t pa2 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(st_acc[0][4],st_acc[1][4],st_acc[0][5],st_acc[1][5],st_acc[0][6],st_acc[1][6],st_acc[0][7],st_acc[1][7]), lt);
                    uint32_t pa3 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(st_acc[2][4],st_acc[3][4],st_acc[2][5],st_acc[3][5],st_acc[2][6],st_acc[3][6],st_acc[2][7],st_acc[3][7]), lt);
                    uint32_t sfp_reg = (t0 == 0) ? sfp_hi : sfp_lo;

                    // dV += P^T @ dOT immediately (32-bit saddr + 2-way b_buf!)
                    {
                        uint32_t sdot_st  = sbase + OFF_SDOT  + static_cast<uint32_t>(buf * SDOT_STG);
                        uint32_t sfdot_st = sbase + OFF_SFDOT + static_cast<uint32_t>(buf * SFDOT_STG);
                        ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sdot_st + static_cast<uint32_t>(swz_fp8<32>(dv_off + b_lrow, b_lcol)));
                        uint32_t sfu = 0u;
                        #pragma unroll
                        for (int dp = 0; dp < DV_NT / 2; ++dp) {
                            int cur = dp & 1, nxt = cur ^ 1;
                            if (dp + 1 < DV_NT / 2) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sdot_st + static_cast<uint32_t>(swz_fp8<32>(dv_off + (dp + 1) * 16 + b_lrow, b_lcol)));
                            int d0 = dp * 2, d1 = d0 + 1;
                            if ((dp & 1) == 0) {
                                sfu = ptx_lds_u32(sfdot_st + static_cast<uint32_t>((dv_off + (dp >> 1) * 32 + lt * 8 + g) * 4));
                                omma_sf_16864_bt<0,0,0,0>(dv_acc[mi][0][d0],dv_acc[mi][1][d0],dv_acc[mi][2][d0],dv_acc[mi][3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfu);
                                omma_sf_16864_bt<0,0,0,1>(dv_acc[mi][0][d1],dv_acc[mi][1][d1],dv_acc[mi][2][d1],dv_acc[mi][3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfu);
                            } else {
                                omma_sf_16864_bt<0,0,0,2>(dv_acc[mi][0][d0],dv_acc[mi][1][d0],dv_acc[mi][2][d0],dv_acc[mi][3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfu);
                                omma_sf_16864_bt<0,0,0,3>(dv_acc[mi][0][d1],dv_acc[mi][1][d1],dv_acc[mi][2][d1],dv_acc[mi][3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfu);
                            }
                        }
                    }

                    // dP^T = V @ dO^T reusing st_acc (reduce_s8_wd ALSO synchronizes sPT between wd=0 and wd=1!)
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) { st_acc[0][wn]=0; st_acc[1][wn]=0; st_acc[2][wn]=0; st_acc[3][wn]=0; }
                    {
                        uint32_t sdo_st  = sbase + OFF_SDO  + static_cast<uint32_t>(buf * SDO_STG);
                        uint32_t sfdo_st = sbase + OFF_SFDO + static_cast<uint32_t>(buf * SFDO_STG);
                        #pragma unroll
                        for (int loc = 0; loc < N_DV_W; ++loc) {
                            int dv = loc * 2 + wd;
                            uint32_t v0r, v1r, v2r, v3r, sfv_u;
                            ptx_ldmatrix_x4_saddr(v0r, v1r, v2r, v3r, sbase + OFF_SV_R + static_cast<uint32_t>(swz_strip64(klr, dv * 32 + klc, BK)));
                            sfv_u = ptx_lds_u32(sbase + OFF_SFV_R + static_cast<uint32_t>(sf_kr * SFV_B + dv * 4));
                            uint32_t sfdo0 = ptx_lds_u32(sfdo_st + static_cast<uint32_t>((lt * 8 + g) * SFV_B + dv * 4));
                            uint32_t sfdo1 = ptx_lds_u32(sfdo_st + static_cast<uint32_t>((32 + lt * 8 + g) * SFV_B + dv * 4));
                            int col_dv = dv * 32 + b_lcol;
                            ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sdo_st + static_cast<uint32_t>(swz_strip64(b_lrow, col_dv, BQ)));
                            #pragma unroll
                            for (int wp = 0; wp < 4; ++wp) {
                                int cur = wp & 1, nxt = cur ^ 1;
                                if (wp + 1 < 4) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sdo_st + static_cast<uint32_t>(swz_strip64((wp + 1) * 16 + b_lrow, col_dv, BQ)));
                                if (wp == 0) { omma_sf_16864_bt<0,0,0,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], v0r,v1r,v2r,v3r, b_buf[0][cur],b_buf[1][cur], sfv_u, sfdo0); omma_sf_16864_bt<0,0,0,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], v0r,v1r,v2r,v3r, b_buf[2][cur],b_buf[3][cur], sfv_u, sfdo0); }
                                else if (wp == 1) { omma_sf_16864_bt<0,0,0,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], v0r,v1r,v2r,v3r, b_buf[0][cur],b_buf[1][cur], sfv_u, sfdo0); omma_sf_16864_bt<0,0,0,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], v0r,v1r,v2r,v3r, b_buf[2][cur],b_buf[3][cur], sfv_u, sfdo0); }
                                else if (wp == 2) { omma_sf_16864_bt<0,0,0,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], v0r,v1r,v2r,v3r, b_buf[0][cur],b_buf[1][cur], sfv_u, sfdo1); omma_sf_16864_bt<0,0,0,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], v0r,v1r,v2r,v3r, b_buf[2][cur],b_buf[3][cur], sfv_u, sfdo1); }
                                else { omma_sf_16864_bt<0,0,0,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], v0r,v1r,v2r,v3r, b_buf[0][cur],b_buf[1][cur], sfv_u, sfdo1); omma_sf_16864_bt<0,0,0,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], v0r,v1r,v2r,v3r, b_buf[2][cur],b_buf[3][cur], sfv_u, sfdo1); }
                            }
                        }
                    }
                    reduce_s8_wd(st_acc);

                    const float* sD_b = reinterpret_cast<const float*>(smem_raw + OFF_SD + buf * SD_STG);
                    uint32_t sfds_hi = 0u, sfds_lo = 0u;
                    #pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        int w0 = blk * 2, w1 = w0 + 1;
                        int q00 = w0 * 8 + (lt << 1), q10 = w1 * 8 + (lt << 1);
                        float D00 = sD_b[q00], D01 = sD_b[q00 + 1], D10 = sD_b[q10], D11 = sD_b[q10 + 1];
                        {
                            float ph0, ph1, ph2, ph3;
                            unpack_f16x2_to_f32x2(sPT[w0 * 128 + spt_lane], ph0, ph1);
                            unpack_f16x2_to_f32x2(sPT[w1 * 128 + spt_lane], ph2, ph3);
                            float dh0=ph0*(st_acc[0][w0]-D00)*sm_scale_pre, dh1=ph1*(st_acc[1][w0]-D01)*sm_scale_pre;
                            float dh2=ph2*(st_acc[0][w1]-D10)*sm_scale_pre, dh3=ph3*(st_acc[1][w1]-D11)*sm_scale_pre;
                            uint32_t sbh; float inv_h;
                            ue4m3_scale_from_amax(attn_quad_max_f32(attn_amax4_f32(dh0, dh1, dh2, dh3)), sbh, inv_h);
                            sfds_hi |= (sbh << (blk * 8));
                            st_acc[0][w0]=dh0*inv_h; st_acc[1][w0]=dh1*inv_h; st_acc[0][w1]=dh2*inv_h; st_acc[1][w1]=dh3*inv_h;
                        }
                        {
                            float pl0, pl1, pl2, pl3;
                            unpack_f16x2_to_f32x2(sPT[(8 + w0) * 128 + spt_lane], pl0, pl1);
                            unpack_f16x2_to_f32x2(sPT[(8 + w1) * 128 + spt_lane], pl2, pl3);
                            float dl0=pl0*(st_acc[2][w0]-D00)*sm_scale_pre, dl1=pl1*(st_acc[3][w0]-D01)*sm_scale_pre;
                            float dl2=pl2*(st_acc[2][w1]-D10)*sm_scale_pre, dl3=pl3*(st_acc[3][w1]-D11)*sm_scale_pre;
                            uint32_t sbl; float inv_l;
                            ue4m3_scale_from_amax(attn_quad_max_f32(attn_amax4_f32(dl0, dl1, dl2, dl3)), sbl, inv_l);
                            sfds_lo |= (sbl << (blk * 8));
                            st_acc[2][w0]=dl0*inv_l; st_acc[3][w0]=dl1*inv_l; st_acc[2][w1]=dl2*inv_l; st_acc[3][w1]=dl3*inv_l;
                        }
                    }
                    uint32_t seed_m = rng_st ^ ((uint32_t)mi * 0x517CC1B7u);
                    uint32_t da0 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(st_acc[0][0],st_acc[1][0],st_acc[0][1],st_acc[1][1],st_acc[0][2],st_acc[1][2],st_acc[0][3],st_acc[1][3], seed_m), lt);
                    uint32_t da1 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(st_acc[2][0],st_acc[3][0],st_acc[2][1],st_acc[3][1],st_acc[2][2],st_acc[3][2],st_acc[2][3],st_acc[3][3], seed_m ^ 0x517CC1B7u), lt);
                    uint32_t da2 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(st_acc[0][4],st_acc[1][4],st_acc[0][5],st_acc[1][5],st_acc[0][6],st_acc[1][6],st_acc[0][7],st_acc[1][7], seed_m ^ 0x85EBCA6Bu), lt);
                    uint32_t da3 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(st_acc[2][4],st_acc[3][4],st_acc[2][5],st_acc[3][5],st_acc[2][6],st_acc[3][6],st_acc[2][7],st_acc[3][7], seed_m ^ 0xC2B2AE35u), lt);
                    uint32_t sfds_reg = (t0 == 0) ? sfds_hi : sfds_lo;

                    // dK += dS^T @ QT (32-bit saddr + 2-way b_buf!)
                    {
                        uint32_t sqt_st  = sbase + OFF_SQT  + static_cast<uint32_t>(buf * SQT_STG);
                        uint32_t sfqt_st = sbase + OFF_SFQT + static_cast<uint32_t>(buf * SFQT_STG);
                        ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sqt_st + static_cast<uint32_t>(swz_fp8<32>(dk_off + b_lrow, b_lcol)));
                        uint32_t sfu = 0u;
                        #pragma unroll
                        for (int dp = 0; dp < DK_NT / 2; ++dp) {
                            int cur = dp & 1, nxt = cur ^ 1;
                            if (dp + 1 < DK_NT / 2) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sqt_st + static_cast<uint32_t>(swz_fp8<32>(dk_off + (dp + 1) * 16 + b_lrow, b_lcol)));
                            int d0 = dp * 2, d1 = d0 + 1;
                            if ((dp & 1) == 0) {
                                sfu = ptx_lds_u32(sfqt_st + static_cast<uint32_t>((dk_off + (dp >> 1) * 32 + lt * 8 + g) * 4));
                                omma_sf_16864_bt<0,0,0,0>(dk_acc[mi][0][d0],dk_acc[mi][1][d0],dk_acc[mi][2][d0],dk_acc[mi][3][d0], da0,da1,da2,da3, b_buf[0][cur],b_buf[1][cur], sfds_reg, sfu);
                                omma_sf_16864_bt<0,0,0,1>(dk_acc[mi][0][d1],dk_acc[mi][1][d1],dk_acc[mi][2][d1],dk_acc[mi][3][d1], da0,da1,da2,da3, b_buf[2][cur],b_buf[3][cur], sfds_reg, sfu);
                            } else {
                                omma_sf_16864_bt<0,0,0,2>(dk_acc[mi][0][d0],dk_acc[mi][1][d0],dk_acc[mi][2][d0],dk_acc[mi][3][d0], da0,da1,da2,da3, b_buf[0][cur],b_buf[1][cur], sfds_reg, sfu);
                                omma_sf_16864_bt<0,0,0,3>(dk_acc[mi][0][d1],dk_acc[mi][1][d1],dk_acc[mi][2][d1],dk_acc[mi][3][d1], da0,da1,da2,da3, b_buf[2][cur],b_buf[3][cur], sfds_reg, sfu);
                            }
                        }
                    }
                }
            }

            __syncwarp();
            if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + static_cast<uint32_t>(4 + buf) * 8u);
            if (++buf == N_STG) { buf = 0; c_par ^= 1; }
            if (++qt == qt_end) qt = qt_start;
        }
    }

    float out_sc = (do_scale_pair != nullptr) ? (ATTN_PRESCALE_INV * do_scale_pair[1]) : ATTN_PRESCALE_INV;
    #pragma unroll
    for (int mi = 0; mi < NUM_WM; ++mi) {
        int k_row_off = (mi * 4 + wm) * 16;
        int rk_hi = k0 + k_row_off + g, rk_lo = rk_hi + 8;
        if (rk_hi < T) {
            __nv_bfloat16* dk_d = dK_out + ((int64_t)rk_hi * H_k + hk) * D_k;
            __nv_bfloat16* dv_d = dV_out + ((int64_t)rk_hi * H_k + hk) * D_v;
            #pragma unroll
            for (int dn = 0; dn < DK_NT; ++dn) {
                int col = dk_off + dn * 8 + lt * 2;
                if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dk_d + col) = f32x2_to_bf16x2(dk_acc[mi][0][dn] * out_sc, dk_acc[mi][1][dn] * out_sc);
                else if (col < D_k)     dk_d[col] = __float2bfloat16(dk_acc[mi][0][dn] * out_sc);
            }
            #pragma unroll
            for (int dn = 0; dn < DV_NT; ++dn) {
                int col = dv_off + dn * 8 + lt * 2;
                if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[mi][0][dn] * out_sc, dv_acc[mi][1][dn] * out_sc);
                else if (col < D_v)     dv_d[col] = __float2bfloat16(dv_acc[mi][0][dn] * out_sc);
            }
        }
        if (rk_lo < T) {
            __nv_bfloat16* dk_d = dK_out + ((int64_t)rk_lo * H_k + hk) * D_k;
            __nv_bfloat16* dv_d = dV_out + ((int64_t)rk_lo * H_k + hk) * D_v;
            #pragma unroll
            for (int dn = 0; dn < DK_NT; ++dn) {
                int col = dk_off + dn * 8 + lt * 2;
                if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dk_d + col) = f32x2_to_bf16x2(dk_acc[mi][2][dn] * out_sc, dk_acc[mi][3][dn] * out_sc);
                else if (col < D_k)     dk_d[col] = __float2bfloat16(dk_acc[mi][2][dn] * out_sc);
            }
            #pragma unroll
            for (int dn = 0; dn < DV_NT; ++dn) {
                int col = dv_off + dn * 8 + lt * 2;
                if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[mi][2][dn] * out_sc, dv_acc[mi][3][dn] * out_sc);
                else if (col < D_v)     dv_d[col] = __float2bfloat16(dv_acc[mi][2][dn] * out_sc);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_bwd_dkv_d256(
    const uint8_t* k, const uint8_t* sfk, const uint8_t* k8, const uint8_t* sfk8,
    const uint8_t* v, const uint8_t* sfv, const uint8_t* q, const uint8_t* sfq,
    const uint8_t* q8, const uint8_t* sfq8, const uint8_t* d_o, const uint8_t* sfdo,
    const uint8_t* qt, const uint8_t* sfqt, const uint8_t* dot, const uint8_t* sfdot,
    const float* lse, const float* delta, const int32_t* ds, const int32_t* de,
    __nv_bfloat16* dk, __nv_bfloat16* dv,
    int T, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap,
    const float* do_scale_pair
) { attn_nvfp4_bwd_dkv_wide_impl<256, 0, 256, 64>(k,sfk,k8,sfk8,v,sfv,q,sfq,q8,sfq8,d_o,sfdo,qt,sfqt,dot,sfdot,lse,delta,ds,de,dk,dv,T,Hq,Hk,Dk,Dv,causal,win,scale,cap,do_scale_pair); }
