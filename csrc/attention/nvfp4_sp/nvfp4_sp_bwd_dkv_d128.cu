// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// Workaround for ptxas 13.5 SM121A bug on 8-input .reg .b8[4] mov.b32 packing inside loops:
// compose 4 independent 1-op ptx_cvt_f32x2_to_e2m1x2 calls (0 extra spills, exact E2M1x8).
__device__ __forceinline__ uint32_t attn_sp_cvt_f32x8_e2m1x8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7
) {
    uint32_t b0 = ptx_cvt_f32x2_to_e2m1x2(f0, f1);
    uint32_t b1 = ptx_cvt_f32x2_to_e2m1x2(f2, f3);
    uint32_t b2 = ptx_cvt_f32x2_to_e2m1x2(f4, f5);
    uint32_t b3 = ptx_cvt_f32x2_to_e2m1x2(f6, f7);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void attn_nvfp4_sp_bwd_dkv_d128_impl(
    const uint8_t* __restrict__ K_fp4,
    const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp4,
    const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ Q_fp4,
    const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp4,
    const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ QT_fp4,
    const uint8_t* __restrict__ SFQT,
    const uint8_t* __restrict__ dOT_fp4,
    const uint8_t* __restrict__ SFdOT,
    const float*   __restrict__ LSE_log2,
    const float*   __restrict__ Delta,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dK_out,
    __nv_bfloat16* __restrict__ dV_out,
    int T, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap,
    const float* __restrict__ do_scale_pair
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 128, BK = 128, D_PAD = 128, N_STG = 2;
    constexpr int SFQT_B = 4;
    constexpr int SQ_STG    = BQ * 64;
    constexpr int SDO_STG   = BQ * 64;
    constexpr int SQT_STG   = D_PAD * 64;
    constexpr int SDOT_STG  = D_PAD * 64;
    constexpr int SFQ_STG   = BQ * 8;
    constexpr int SFDO_STG  = BQ * 8;
    constexpr int SFQT_STG  = D_PAD * SFQT_B;
    constexpr int SFDOT_STG = D_PAD * SFQT_B;
    constexpr int SL_STG    = BQ * 4;
    constexpr int SD_STG    = BQ * 4;
    constexpr int Q_TX_B      = SQ_STG + SDO_STG + SQT_STG + SDOT_STG + SFQ_STG + SFDO_STG + SFQT_STG + SFDOT_STG;
    constexpr int KV_RES_TX_B = 2 * (BK * 64 + BK * 8);

    constexpr int OFF_SQ    = 0;
    constexpr int OFF_SDO   = OFF_SQ    + N_STG * SQ_STG;
    constexpr int OFF_SQT   = OFF_SDO   + N_STG * SDO_STG;
    constexpr int OFF_SDOT  = OFF_SQT   + N_STG * SQT_STG;
    constexpr int OFF_SFQ   = OFF_SDOT  + N_STG * SDOT_STG;
    constexpr int OFF_SFDO  = OFF_SFQ   + N_STG * SFQ_STG;
    constexpr int OFF_SFQT  = OFF_SFDO  + N_STG * SFDO_STG;
    constexpr int OFF_SFDOT = OFF_SFQT  + N_STG * SFQT_STG;
    constexpr int OFF_SL    = OFF_SFDOT + N_STG * SFDOT_STG;
    constexpr int OFF_SD    = OFF_SL    + N_STG * SL_STG;
    constexpr int OFF_SK_R  = OFF_SD    + N_STG * SD_STG;
    constexpr int OFF_SV_R  = OFF_SK_R  + BK * 64;
    constexpr int OFF_SPT8  = OFF_SV_R  + BK * 64; // 8,192 B: holds SFK(1KB)+SFV(1KB) at init, then reused for sPT8 (dense) / sPF (sparse)!
    constexpr int OFF_MBAR  = OFF_SPT8  + 8192;

    // 2-stage TMA + resident K/V + sPT8/sPF SMEM: 100,480 B (Dense) / 98,432 B (SP4) <= 99 KB (101,376 B)!
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int32_t* sMeta = reinterpret_cast<int32_t*>(smem_raw + OFF_MBAR + 64);

    int tid  = threadIdx.x; // 0..383
    int wid  = tid >> 5;
    int lane = tid & 31;

    if (tid == 0) {
        int n_qt_ = (T + BQ - 1) >> 7;
        int n_kt_ = (T + BK - 1) >> 7;
        int G_    = H_q / H_k;
        int bid_  = blockIdx.x;
        int kt_   = bid_ / H_k;
        int hk_   = bid_ - kt_ * H_k;
        int k0_   = kt_ * BK;
        int ds0_  = (doc_start != nullptr) ? doc_start[k0_ < T ? k0_ : (T - 1)] : 0;
        int kl_i  = (k0_ + BK - 1 < T) ? (k0_ + BK - 1) : (T - 1);
        int ds1_  = (doc_start != nullptr) ? doc_start[kl_i] : 0;
        int de0_  = (doc_end   != nullptr) ? doc_end[k0_ < T ? k0_ : (T - 1)] : T;
        int de1_  = (doc_end   != nullptr) ? doc_end[kl_i] : T;
        int q_min_cta = causal ? k0_ : 0, q_max_cta = T;
        if (window_size > 0) { int wm_hi = k0_ + BK - 1 + window_size; if (wm_hi < q_max_cta) q_max_cta = wm_hi; }
        if (doc_start != nullptr) {
            if (ds0_ > q_min_cta) q_min_cta = ds0_;
            if (de1_ < q_max_cta) q_max_cta = de1_;
        }
        int qt_s = q_min_cta >> 7, qt_e = (q_max_cta + BQ - 1) >> 7;
        if (qt_s < 0) qt_s = 0;
        if (qt_e > n_qt_) qt_e = n_qt_;
        int n_qt_act_ = (qt_e > qt_s) ? (qt_e - qt_s) : 0;
        sMeta[0] = kt_; sMeta[1] = hk_; sMeta[2] = qt_s; sMeta[3] = n_qt_act_;
        sMeta[4] = G_ * n_qt_act_; sMeta[5] = n_qt_; sMeta[6] = n_kt_; sMeta[7] = G_;
        sMeta[8] = (ds0_ == ds1_) ? 1 : 0; sMeta[9] = ds0_; sMeta[10] = de0_;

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
                    int64_t kv_tile_id = (int64_t)hk * n_kt + kt;
                    uint32_t mb0 = sbase + OFF_MBAR;
                    ptx_mbar_arrive_expect_tx_release_cta(mb0, KV_RES_TX_B);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK_R,        K_fp4 + kv_tile_id * (BK * 64), BK * 64, mb0, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV_R,        V_fp4 + kv_tile_id * (BK * 64), BK * 64, mb0, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SPT8,        SFK   + kv_tile_id * (BK * 8),  BK * 8,  mb0, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SPT8 + 1024, SFV   + kv_tile_id * (BK * 8),  BK * 8,  mb0, pol);
                }
                __syncwarp();

                int p_st = 0, p_epar = 0;
                for (int step = 0; step < total_steps; ++step) {
                    if (step >= N_STG && lane == 0) ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(4 + p_st) * 8u, static_cast<uint32_t>(p_epar));
                    __syncwarp();
                    int gi = step / n_qt_act;
                    int qt = qt_start + (step - gi * n_qt_act);
                    int hq = hk * G + gi;
                    if (lane == 0) {
                        int k0_p = kt * BK;
                        int q0_p = qt * BQ, q1_p = q0_p + BQ;
                        int full_p = (sMeta[8] != 0) && (q0_p >= sMeta[9]) && (q1_p <= sMeta[10]) && (q1_p <= T) && (k0_p + BK <= T)
                                  && (!causal || q0_p >= (k0_p + BK - 1))
                                  && (window_size <= 0 || ((q1_p - 1) - window_size + 1) <= k0_p);
                        sMeta[11 + p_st] = qt;
                        sMeta[13 + p_st] = full_p;
                    }

                    float* sL_p = reinterpret_cast<float*>(smem_raw + OFF_SL + p_st * SL_STG);
                    float* sD_p = reinterpret_cast<float*>(smem_raw + OFF_SD + p_st * SD_STG);
                    #pragma unroll 1
                    for (int u = 0; u < 4; ++u) {
                        int qr = lane + u * 32;
                        int q_tok = qt * BQ + qr;
                        if (q_tok < T) {
                            sL_p[qr] = LSE_log2[(int64_t)q_tok * H_q + hq];
                            sD_p[qr] = Delta[(int64_t)q_tok * H_q + hq];
                        } else {
                            sL_p[qr] = 1e30f;
                            sD_p[qr] = 0.0f;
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
                    }
                    if (++p_st == N_STG) { p_st = 0; if (step >= N_STG) p_epar ^= 1; }
                }
            }
        }
        return;
    }

    // ==================== WARP 0..7: 2-WG PING-PONG COMPUTE (232 regs/thr!) ====================
    ptx_setmaxnreg_inc<232>();
    auto meta = [&](int idx) -> int {
        return static_cast<int>(ptx_lds_u32(sbase + OFF_MBAR + 64u + static_cast<uint32_t>(idx * 4)));
    };

    float dk_acc[4][16], dv_acc[4][16];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        dk_acc[0][dn]=0; dk_acc[1][dn]=0; dk_acc[2][dn]=0; dk_acc[3][dn]=0;
        dv_acc[0][dn]=0; dv_acc[1][dn]=0; dv_acc[2][dn]=0; dv_acc[3][dn]=0;
    }

    auto apply_mask_dkv = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= T) || (q_pos >= T) || (q_pos >= de) || (q_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };

    if (meta(4) > 0) {
        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, 0u);
        uint32_t sfkv_off = static_cast<uint32_t>(((tid >> 5) * 16 + ((tid & 31) >> 2) + 8 * (tid & 1)) * 8 + ((tid & 2) << 1));
        uint32_t sfk_my = ptx_lds_u32(sbase + OFF_SPT8 + sfkv_off);
        uint32_t sfv_my = ptx_lds_u32(sbase + OFF_SPT8 + 1024u + sfkv_off);
        ptx_bar_sync(3, 256); // all 256 compute threads done reading SFK/SFV -> OFF_SPT8 now 100% free!

        int step = 0;
        for (;;) {
            int buf = step & 1;
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>((step >> 1) & 1));
            uint32_t stg = ptx_smem_epoch_u32(static_cast<uint32_t>(buf));

                // ---- 4:8-SPARSE Bwd-dKV (973 TF OMMA.SF.SP.168128 + sPF in OFF_SPT8 + 0 spills!) ----
                int g  = (tid & 31) >> 2;
                int lt = tid & 3;
                int t0 = tid & 1;
                int k0 = meta(0) * BK;
                int q0 = meta(11 + buf) * BQ;
                bool is_full = (meta(13 + buf) != 0);
                int k_row_off = (tid >> 5) * 16;
                uint32_t kv_swz = static_cast<uint32_t>(swz_fp8<64>(k_row_off + (lane & 15), ((lane >> 4) & 1) << 4));
                uint32_t q_off0 = static_cast<uint32_t>(swz_fp8<64>((lane & 7) + ((lane >> 4) & 1) * 8, ((lane >> 3) & 1) << 4));
                uint32_t sf_q_off0 = static_cast<uint32_t>((lt * 8 + g) * 8);
                uint32_t spt_base  = sbase + OFF_SPT8 + static_cast<uint32_t>(tid * 4);
                uint32_t sL_saddr  = sbase + OFF_SL + stg * SL_STG;
                uint32_t sD_saddr  = sbase + OFF_SD + stg * SD_STG;
                uint32_t pa_h0 = 0u, pa_h1 = 0u, pa_l0 = 0u, pa_l1 = 0u;
                uint32_t da_h0 = 0u, da_h1 = 0u, da_l0 = 0u, da_l1 = 0u;
                uint32_t sfp_reg = 0u, sfds_reg = 0u, ep_raw = 0x44444444u;
                bool any_active = false;

                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float st_acc[4][8];
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) { st_acc[0][wn]=0; st_acc[1][wn]=0; st_acc[2][wn]=0; st_acc[3][wn]=0; }
                    {
                        uint32_t q_cp   = sbase + OFF_SQ  + stg * SQ_STG  + static_cast<uint32_t>(half * 64 * 64) + q_off0;
                        uint32_t sfq_cp = sbase + OFF_SFQ + stg * SFQ_STG + static_cast<uint32_t>(half * 64 * 8)  + sf_q_off0;
                        uint32_t k_s0   = sbase + OFF_SK_R + kv_swz;
                        #pragma unroll
                        for (int dk = 0; dk < 2; ++dk) {
                            uint32_t k0r, k1r, k2r, k3r;
                            ptx_ldmatrix_x4_saddr(k0r, k1r, k2r, k3r, (dk == 0) ? k_s0 : (k_s0 ^ 32u));
                            uint32_t sfk_alt = __shfl_xor_sync(0xffffffffu, sfk_my, 2);
                            uint32_t sfk_u   = (((tid >> 1) & 1) == dk) ? sfk_my : sfk_alt;
                            uint32_t sfq0  = ptx_lds_u32(sfq_cp + static_cast<uint32_t>(dk * 4));
                            uint32_t sfq1  = ptx_lds_u32(sfq_cp + static_cast<uint32_t>(32 * 8 + dk * 4));
                            uint32_t q_dk  = (dk == 0) ? q_cp : (q_cp ^ 32u);
                            #pragma unroll
                            for (int wp = 0; wp < 4; ++wp) {
                                uint32_t b0, b1, b2, b3;
                                ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, q_dk + static_cast<uint32_t>(wp * 16 * 64));
                                if (wp == 0) {
                                    omma_sf_16864_bt<0,0,0,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], k0r,k1r,k2r,k3r, b0,b1, sfk_u, sfq0);
                                    omma_sf_16864_bt<0,0,0,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], k0r,k1r,k2r,k3r, b2,b3, sfk_u, sfq0);
                                } else if (wp == 1) {
                                    omma_sf_16864_bt<0,0,0,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], k0r,k1r,k2r,k3r, b0,b1, sfk_u, sfq0);
                                    omma_sf_16864_bt<0,0,0,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], k0r,k1r,k2r,k3r, b2,b3, sfk_u, sfq0);
                                } else if (wp == 2) {
                                    omma_sf_16864_bt<0,0,0,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], k0r,k1r,k2r,k3r, b0,b1, sfk_u, sfq1);
                                    omma_sf_16864_bt<0,0,0,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], k0r,k1r,k2r,k3r, b2,b3, sfk_u, sfq1);
                                } else {
                                    omma_sf_16864_bt<0,0,0,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], k0r,k1r,k2r,k3r, b0,b1, sfk_u, sfq1);
                                    omma_sf_16864_bt<0,0,0,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], k0r,k1r,k2r,k3r, b2,b3, sfk_u, sfq1);
                                }
                            }
                        }
                    }

                    int rk_hi = k0 + k_row_off + g, rk_lo = rk_hi + 8;
                    int ds_h = 0, de_h = T, ds_l = 0, de_l = T;
                    if (!is_full && doc_start != nullptr) {
                        ds_h = (rk_hi < T) ? doc_start[rk_hi] : 0; de_h = (rk_hi < T) ? doc_end[rk_hi] : T;
                        ds_l = (rk_lo < T) ? doc_start[rk_lo] : 0; de_l = (rk_lo < T) ? doc_end[rk_lo] : T;
                    }
                    bool has_softcap = (softcap > 0.0f);
                    float sm_scale_log2 = sm_scale * LOG2E_F;
                    float tmax_h = -1e30f;
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) {
                        int qo0 = half * 64 + wn * 8 + (lt << 1);
                        float l0 = __uint_as_float(ptx_lds_u32(sL_saddr + static_cast<uint32_t>(qo0 * 4)));
                        float l1 = __uint_as_float(ptx_lds_u32(sL_saddr + static_cast<uint32_t>((qo0 + 1) * 4)));
                        float s0, s1, s2, s3;
                        if (has_softcap) {
                            float sc_inv = sm_scale * attn_rcp_f32(softcap);
                            float cap_l2 = softcap * LOG2E_F;
                            s0 = cap_l2 * fast_tanh_f32(st_acc[0][wn] * sc_inv);
                            s1 = cap_l2 * fast_tanh_f32(st_acc[1][wn] * sc_inv);
                            s2 = cap_l2 * fast_tanh_f32(st_acc[2][wn] * sc_inv);
                            s3 = cap_l2 * fast_tanh_f32(st_acc[3][wn] * sc_inv);
                        } else {
                            s0 = st_acc[0][wn] * sm_scale_log2; s1 = st_acc[1][wn] * sm_scale_log2;
                            s2 = st_acc[2][wn] * sm_scale_log2; s3 = st_acc[3][wn] * sm_scale_log2;
                        }
                        if (!is_full) {
                            s0 = apply_mask_dkv(s0, q0 + qo0,     rk_hi, ds_h, de_h);
                            s1 = apply_mask_dkv(s1, q0 + qo0 + 1, rk_hi, ds_h, de_h);
                            s2 = apply_mask_dkv(s2, q0 + qo0,     rk_lo, ds_l, de_l);
                            s3 = apply_mask_dkv(s3, q0 + qo0 + 1, rk_lo, ds_l, de_l);
                        }
                        float d0 = s0 - l0, d1 = s1 - l1, d2 = s2 - l0, d3 = s3 - l1;
                        tmax_h = fmaxf(tmax_h, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                        st_acc[0][wn] = d0; st_acc[1][wn] = d1;
                        st_acc[2][wn] = d2; st_acc[3][wn] = d3;
                        asm volatile("" ::: "memory");
                    }

                    if (!__all_sync(0xffffffffu, attn_quad_max_f32(tmax_h) < -13.0f)) {
                        any_active = true;
                        float inv_cl2 = has_softcap ? attn_rcp_f32(softcap * LOG2E_F) : 0.0f;
                        int qb = half * 64 + (lt << 1);
                        auto ldL = [&](int idx) -> float { return __uint_as_float(ptx_lds_u32(sL_saddr + static_cast<uint32_t>(idx * 4))); };
                        auto sc_d = [&](float dv, float lv) -> float { float th = fminf(fmaxf((dv + lv) * inv_cl2, -1.0f), 1.0f); return 1.0f - th * th; };

                        uint32_t ep_pair = 0u;
                        uint32_t sbh, sbl;
                        float p2h, p2l;
                        {
                            float k0_,k1_,k2_,k3_,k4_,k5_,k6_,k7_, mha, mhb;
                            uint32_t n0, n1;
                            select_top2_of_4_pairs_f32_fast(st_acc[0][0],st_acc[1][0],st_acc[0][2],st_acc[1][2],st_acc[0][4],st_acc[1][4],st_acc[0][6],st_acc[1][6], k0_,k1_,k2_,k3_, n0, mha);
                            select_top2_of_4_pairs_f32_fast(st_acc[0][1],st_acc[1][1],st_acc[0][3],st_acc[1][3],st_acc[0][5],st_acc[1][5],st_acc[0][7],st_acc[1][7], k4_,k5_,k6_,k7_, n1, mhb);
                            ep_pair = n0 | (n1 << 4);
                            float eh; int act_h;
                            pow2_scale_for_p_block_ue4m3(attn_bfly_max_1_f32(fmaxf(mha, mhb)), eh, sbh, p2h, act_h);
                            float oh = act_h ? eh : 1e20f;
                            float p0=fast_ex2_f32(k0_-oh), p1=fast_ex2_f32(k1_-oh), p2=fast_ex2_f32(k2_-oh), p3=fast_ex2_f32(k3_-oh);
                            float p4=fast_ex2_f32(k4_-oh), p5=fast_ex2_f32(k5_-oh), p6=fast_ex2_f32(k6_-oh), p7=fast_ex2_f32(k7_-oh);
                            uint32_t pah_v = attn_sp_cvt_f32x8_e2m1x8(p0,p1,p2,p3,p4,p5,p6,p7);
                            if (half == 0) pa_h0 = pah_v; else pa_h1 = pah_v;
                            float q0=p0, q1=p1, q2=p2, q3=p3, q4=p4, q5=p5, q6=p6, q7=p7;
                            if (has_softcap) {
                                float l0,l1,l2,l3;
                                gather_2_of_4_pairs_by_nib_f32(ldL(qb),ldL(qb+1),ldL(qb+16),ldL(qb+17),ldL(qb+32),ldL(qb+33),ldL(qb+48),ldL(qb+49), n0, l0,l1,l2,l3);
                                q0*=sc_d(k0_,l0); q1*=sc_d(k1_,l1); q2*=sc_d(k2_,l2); q3*=sc_d(k3_,l3);
                                gather_2_of_4_pairs_by_nib_f32(ldL(qb+8),ldL(qb+9),ldL(qb+24),ldL(qb+25),ldL(qb+40),ldL(qb+41),ldL(qb+56),ldL(qb+57), n1, l0,l1,l2,l3);
                                q4*=sc_d(k4_,l0); q5*=sc_d(k5_,l1); q6*=sc_d(k6_,l2); q7*=sc_d(k7_,l3);
                            }
                            ptx_sts_u32(spt_base + 0u,    pack_f32x2_to_f16x2_u32(q0,q1));
                            ptx_sts_u32(spt_base + 1024u, pack_f32x2_to_f16x2_u32(q2,q3));
                            ptx_sts_u32(spt_base + 2048u, pack_f32x2_to_f16x2_u32(q4,q5));
                            ptx_sts_u32(spt_base + 3072u, pack_f32x2_to_f16x2_u32(q6,q7));
                        }
                        asm volatile("" ::: "memory");
                        {
                            float k0_,k1_,k2_,k3_,k4_,k5_,k6_,k7_, mla, mlb;
                            uint32_t n0, n1;
                            select_top2_of_4_pairs_f32_fast(st_acc[2][0],st_acc[3][0],st_acc[2][2],st_acc[3][2],st_acc[2][4],st_acc[3][4],st_acc[2][6],st_acc[3][6], k0_,k1_,k2_,k3_, n0, mla);
                            select_top2_of_4_pairs_f32_fast(st_acc[2][1],st_acc[3][1],st_acc[2][3],st_acc[3][3],st_acc[2][5],st_acc[3][5],st_acc[2][7],st_acc[3][7], k4_,k5_,k6_,k7_, n1, mlb);
                            ep_pair |= ((n0 | (n1 << 4)) << 8);
                            float el; int act_l;
                            pow2_scale_for_p_block_ue4m3(attn_bfly_max_1_f32(fmaxf(mla, mlb)), el, sbl, p2l, act_l);
                            float ol = act_l ? el : 1e20f;
                            float p0=fast_ex2_f32(k0_-ol), p1=fast_ex2_f32(k1_-ol), p2=fast_ex2_f32(k2_-ol), p3=fast_ex2_f32(k3_-ol);
                            float p4=fast_ex2_f32(k4_-ol), p5=fast_ex2_f32(k5_-ol), p6=fast_ex2_f32(k6_-ol), p7=fast_ex2_f32(k7_-ol);
                            uint32_t pal_v = attn_sp_cvt_f32x8_e2m1x8(p0,p1,p2,p3,p4,p5,p6,p7);
                            if (half == 0) pa_l0 = pal_v; else pa_l1 = pal_v;
                            float q0=p0, q1=p1, q2=p2, q3=p3, q4=p4, q5=p5, q6=p6, q7=p7;
                            if (has_softcap) {
                                float l0,l1,l2,l3;
                                gather_2_of_4_pairs_by_nib_f32(ldL(qb),ldL(qb+1),ldL(qb+16),ldL(qb+17),ldL(qb+32),ldL(qb+33),ldL(qb+48),ldL(qb+49), n0, l0,l1,l2,l3);
                                q0*=sc_d(k0_,l0); q1*=sc_d(k1_,l1); q2*=sc_d(k2_,l2); q3*=sc_d(k3_,l3);
                                gather_2_of_4_pairs_by_nib_f32(ldL(qb+8),ldL(qb+9),ldL(qb+24),ldL(qb+25),ldL(qb+40),ldL(qb+41),ldL(qb+56),ldL(qb+57), n1, l0,l1,l2,l3);
                                q4*=sc_d(k4_,l0); q5*=sc_d(k5_,l1); q6*=sc_d(k6_,l2); q7*=sc_d(k7_,l3);
                            }
                            ptx_sts_u32(spt_base + 4096u, pack_f32x2_to_f16x2_u32(q0,q1));
                            ptx_sts_u32(spt_base + 5120u, pack_f32x2_to_f16x2_u32(q2,q3));
                            ptx_sts_u32(spt_base + 6144u, pack_f32x2_to_f16x2_u32(q4,q5));
                            ptx_sts_u32(spt_base + 7168u, pack_f32x2_to_f16x2_u32(q6,q7));
                        }
                        if (half == 0) ep_raw = (ep_raw & 0xFFFF0000u) | ep_pair;
                        else           ep_raw = (ep_raw & 0x0000FFFFu) | (ep_pair << 16);
                        uint32_t spb_sel = (t0 == 0) ? sbh : sbl;
                        sfp_reg |= ((spb_sel | (__shfl_xor_sync(0xffffffffu, spb_sel, 2) << 8)) << (half * 16));

                        // dP^T = V @ dO^T reusing st_acc
                        #pragma unroll
                        for (int wn = 0; wn < 8; ++wn) { st_acc[0][wn]=0; st_acc[1][wn]=0; st_acc[2][wn]=0; st_acc[3][wn]=0; }
                        {
                            uint32_t do_cp   = sbase + OFF_SDO  + stg * SDO_STG  + static_cast<uint32_t>(half * 64 * 64) + q_off0;
                            uint32_t sfdo_cp = sbase + OFF_SFDO + stg * SFDO_STG + static_cast<uint32_t>(half * 64 * 8)  + sf_q_off0;
                            uint32_t v_s0    = sbase + OFF_SV_R + kv_swz;
                            #pragma unroll
                            for (int dk = 0; dk < 2; ++dk) {
                                uint32_t v0r, v1r, v2r, v3r;
                                ptx_ldmatrix_x4_saddr(v0r, v1r, v2r, v3r, (dk == 0) ? v_s0 : (v_s0 ^ 32u));
                                uint32_t sfv_alt = __shfl_xor_sync(0xffffffffu, sfv_my, 2);
                                uint32_t sfv_u   = (((tid >> 1) & 1) == dk) ? sfv_my : sfv_alt;
                                uint32_t sfdo0 = ptx_lds_u32(sfdo_cp + static_cast<uint32_t>(dk * 4));
                                uint32_t sfdo1 = ptx_lds_u32(sfdo_cp + static_cast<uint32_t>(32 * 8 + dk * 4));
                                uint32_t do_dk = (dk == 0) ? do_cp : (do_cp ^ 32u);
                                #pragma unroll
                                for (int wp = 0; wp < 4; ++wp) {
                                    uint32_t b0, b1, b2, b3;
                                    ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, do_dk + static_cast<uint32_t>(wp * 16 * 64));
                                    if (wp == 0) {
                                        omma_sf_16864_bt<0,0,0,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], v0r,v1r,v2r,v3r, b0,b1, sfv_u, sfdo0);
                                        omma_sf_16864_bt<0,0,0,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], v0r,v1r,v2r,v3r, b2,b3, sfv_u, sfdo0);
                                    } else if (wp == 1) {
                                        omma_sf_16864_bt<0,0,0,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], v0r,v1r,v2r,v3r, b0,b1, sfv_u, sfdo0);
                                        omma_sf_16864_bt<0,0,0,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], v0r,v1r,v2r,v3r, b2,b3, sfv_u, sfdo0);
                                    } else if (wp == 2) {
                                        omma_sf_16864_bt<0,0,0,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], v0r,v1r,v2r,v3r, b0,b1, sfv_u, sfdo1);
                                        omma_sf_16864_bt<0,0,0,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], v0r,v1r,v2r,v3r, b2,b3, sfv_u, sfdo1);
                                    } else {
                                        omma_sf_16864_bt<0,0,0,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], v0r,v1r,v2r,v3r, b0,b1, sfv_u, sfdo1);
                                        omma_sf_16864_bt<0,0,0,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], v0r,v1r,v2r,v3r, b2,b3, sfv_u, sfdo1);
                                    }
                                }
                            }
                        }

                        #pragma unroll
                        for (int wn = 0; wn < 8; ++wn) {
                            int qo0 = half * 64 + wn * 8 + (lt << 1);
                            float D0 = __uint_as_float(ptx_lds_u32(sD_saddr + static_cast<uint32_t>(qo0 * 4)));
                            float D1 = __uint_as_float(ptx_lds_u32(sD_saddr + static_cast<uint32_t>((qo0 + 1) * 4)));
                            st_acc[0][wn] -= D0; st_acc[1][wn] -= D1;
                            st_acc[2][wn] -= D0; st_acc[3][wn] -= D1;
                        }
                        uint32_t sh = ((uint32_t)blockIdx.x * 2654435761u ^ (uint32_t)tid * 2246822519u) ^ ((uint32_t)step * 0x9E3779B9u) ^ ((uint32_t)half * 0x517CC1B7u);
                        float sm_scale_pre = sm_scale * 128.0f;
                        uint32_t sdh, sdl;
                        {
                            float g0,g1,g2,g3,g4,g5,g6,g7, pa,pb;
                            gather_2_of_4_pairs_by_nib_f32(st_acc[0][0],st_acc[1][0],st_acc[0][2],st_acc[1][2],st_acc[0][4],st_acc[1][4],st_acc[0][6],st_acc[1][6], ep_pair & 0xFu, g0,g1,g2,g3);
                            gather_2_of_4_pairs_by_nib_f32(st_acc[0][1],st_acc[1][1],st_acc[0][3],st_acc[1][3],st_acc[0][5],st_acc[1][5],st_acc[0][7],st_acc[1][7], (ep_pair >> 4) & 0xFu, g4,g5,g6,g7);
                            float sch = sm_scale_pre * p2h;
                            unpack_f16x2_to_f32x2(ptx_lds_u32(spt_base + 0u),    pa, pb); g0*=pa*sch; g1*=pb*sch;
                            unpack_f16x2_to_f32x2(ptx_lds_u32(spt_base + 1024u), pa, pb); g2*=pa*sch; g3*=pb*sch;
                            unpack_f16x2_to_f32x2(ptx_lds_u32(spt_base + 2048u), pa, pb); g4*=pa*sch; g5*=pb*sch;
                            unpack_f16x2_to_f32x2(ptx_lds_u32(spt_base + 3072u), pa, pb); g6*=pa*sch; g7*=pb*sch;
                            float inv_dh;
                            ue4m3_scale_from_amax(attn_bfly_max_1_f32(attn_amax8_f32(g0,g1,g2,g3,g4,g5,g6,g7)), sdh, inv_dh);
                            uint32_t dah_v = cvt_f32x8_to_e2m1x8_sr_u32(g0*inv_dh,g1*inv_dh,g2*inv_dh,g3*inv_dh,g4*inv_dh,g5*inv_dh,g6*inv_dh,g7*inv_dh, sh);
                            if (half == 0) da_h0 = dah_v; else da_h1 = dah_v;
                        }
                        asm volatile("" ::: "memory");
                        {
                            float g0,g1,g2,g3,g4,g5,g6,g7, pa,pb;
                            gather_2_of_4_pairs_by_nib_f32(st_acc[2][0],st_acc[3][0],st_acc[2][2],st_acc[3][2],st_acc[2][4],st_acc[3][4],st_acc[2][6],st_acc[3][6], (ep_pair >> 8) & 0xFu, g0,g1,g2,g3);
                            gather_2_of_4_pairs_by_nib_f32(st_acc[2][1],st_acc[3][1],st_acc[2][3],st_acc[3][3],st_acc[2][5],st_acc[3][5],st_acc[2][7],st_acc[3][7], (ep_pair >> 12) & 0xFu, g4,g5,g6,g7);
                            float scl = sm_scale_pre * p2l;
                            unpack_f16x2_to_f32x2(ptx_lds_u32(spt_base + 4096u), pa, pb); g0*=pa*scl; g1*=pb*scl;
                            unpack_f16x2_to_f32x2(ptx_lds_u32(spt_base + 5120u), pa, pb); g2*=pa*scl; g3*=pb*scl;
                            unpack_f16x2_to_f32x2(ptx_lds_u32(spt_base + 6144u), pa, pb); g4*=pa*scl; g5*=pb*scl;
                            unpack_f16x2_to_f32x2(ptx_lds_u32(spt_base + 7168u), pa, pb); g6*=pa*scl; g7*=pb*scl;
                            float inv_dl;
                            ue4m3_scale_from_amax(attn_bfly_max_1_f32(attn_amax8_f32(g0,g1,g2,g3,g4,g5,g6,g7)), sdl, inv_dl);
                            uint32_t dal_v = cvt_f32x8_to_e2m1x8_sr_u32(g0*inv_dl,g1*inv_dl,g2*inv_dl,g3*inv_dl,g4*inv_dl,g5*inv_dl,g6*inv_dl,g7*inv_dl, sh ^ 0x85EBCA6Bu);
                            if (half == 0) da_l0 = dal_v; else da_l1 = dal_v;
                        }
                        uint32_t sd_sel = (t0 == 0) ? sdh : sdl;
                        sfds_reg |= ((sd_sel | (__shfl_xor_sync(0xffffffffu, sd_sel, 2) << 8)) << (half * 16));
                    }
                }

                if (any_active) {
                    uint32_t sp_off0 = static_cast<uint32_t>(swz_fp8<64>(lane & 7, ((lane >> 3) & 3) << 4));
                    uint32_t ep_reg = transpose_4x4_bytes_quad(ep_raw, lt);
                    uint32_t sdot_sp  = sbase + OFF_SDOT  + stg * SDOT_STG  + sp_off0;
                    uint32_t sfdot_sp = sbase + OFF_SFDOT + stg * SFDOT_STG + static_cast<uint32_t>((lt * 8 + g) * 4);
                    uint32_t sfu = 0u;
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        uint32_t b0, b1, b2, b3;
                        ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, sdot_sp + static_cast<uint32_t>(dn * 8 * 64));
                        if ((dn & 3) == 0) {
                            sfu = ptx_lds_u32(sfdot_sp + static_cast<uint32_t>((dn >> 2) * 32 * 4));
                            omma_sf_sp_168128_bt<0,0,0,0>(dv_acc[0][dn],dv_acc[1][dn],dv_acc[2][dn],dv_acc[3][dn], pa_h0,pa_l0,pa_h1,pa_l1, b0,b1,b2,b3, ep_reg, sfp_reg, sfu);
                        } else if ((dn & 3) == 1) omma_sf_sp_168128_bt<0,0,0,1>(dv_acc[0][dn],dv_acc[1][dn],dv_acc[2][dn],dv_acc[3][dn], pa_h0,pa_l0,pa_h1,pa_l1, b0,b1,b2,b3, ep_reg, sfp_reg, sfu);
                        else if ((dn & 3) == 2)   omma_sf_sp_168128_bt<0,0,0,2>(dv_acc[0][dn],dv_acc[1][dn],dv_acc[2][dn],dv_acc[3][dn], pa_h0,pa_l0,pa_h1,pa_l1, b0,b1,b2,b3, ep_reg, sfp_reg, sfu);
                        else                       omma_sf_sp_168128_bt<0,0,0,3>(dv_acc[0][dn],dv_acc[1][dn],dv_acc[2][dn],dv_acc[3][dn], pa_h0,pa_l0,pa_h1,pa_l1, b0,b1,b2,b3, ep_reg, sfp_reg, sfu);
                    }
                    uint32_t sqt_sp  = sbase + OFF_SQT  + stg * SQT_STG  + sp_off0;
                    uint32_t sfqt_sp = sbase + OFF_SFQT + stg * SFQT_STG + static_cast<uint32_t>((lt * 8 + g) * 4);
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        uint32_t b0, b1, b2, b3;
                        ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, sqt_sp + static_cast<uint32_t>(dn * 8 * 64));
                        if ((dn & 3) == 0) {
                            sfu = ptx_lds_u32(sfqt_sp + static_cast<uint32_t>((dn >> 2) * 32 * 4));
                            omma_sf_sp_168128_bt<0,0,0,0>(dk_acc[0][dn],dk_acc[1][dn],dk_acc[2][dn],dk_acc[3][dn], da_h0,da_l0,da_h1,da_l1, b0,b1,b2,b3, ep_reg, sfds_reg, sfu);
                        } else if ((dn & 3) == 1) omma_sf_sp_168128_bt<0,0,0,1>(dk_acc[0][dn],dk_acc[1][dn],dk_acc[2][dn],dk_acc[3][dn], da_h0,da_l0,da_h1,da_l1, b0,b1,b2,b3, ep_reg, sfds_reg, sfu);
                        else if ((dn & 3) == 2)   omma_sf_sp_168128_bt<0,0,0,2>(dk_acc[0][dn],dk_acc[1][dn],dk_acc[2][dn],dk_acc[3][dn], da_h0,da_l0,da_h1,da_l1, b0,b1,b2,b3, ep_reg, sfds_reg, sfu);
                        else                       omma_sf_sp_168128_bt<0,0,0,3>(dk_acc[0][dn],dk_acc[1][dn],dk_acc[2][dn],dk_acc[3][dn], da_h0,da_l0,da_h1,da_l1, b0,b1,b2,b3, ep_reg, sfds_reg, sfu);
                    }
                }

            __syncwarp();
            if ((tid & 31) == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + static_cast<uint32_t>(4 + buf) * 8u);
            ++step;
            if (step >= meta(4)) break;
        }
    }

    int hk = meta(1);
    int g_ep = (tid & 31) >> 2;
    int lt_ep = tid & 3;
    int rk_hi = meta(0) * BK + (tid >> 5) * 16 + g_ep;
    int rk_lo = rk_hi + 8;

    float out_sc = (do_scale_pair != nullptr) ? (ATTN_PRESCALE_INV * do_scale_pair[1]) : ATTN_PRESCALE_INV;
    if (rk_hi < T) {
        __nv_bfloat16* dk_d = dK_out + ((int64_t)rk_hi * H_k + hk) * D_k;
        __nv_bfloat16* dv_d = dV_out + ((int64_t)rk_hi * H_k + hk) * D_v;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt_ep * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dk_d + col) = f32x2_to_bf16x2(dk_acc[0][dn] * out_sc, dk_acc[1][dn] * out_sc);
            else if (col < D_k)     dk_d[col] = __float2bfloat16(dk_acc[0][dn] * out_sc);
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[0][dn] * out_sc, dv_acc[1][dn] * out_sc);
            else if (col < D_v)     dv_d[col] = __float2bfloat16(dv_acc[0][dn] * out_sc);
        }
    }
    if (rk_lo < T) {
        __nv_bfloat16* dk_d = dK_out + ((int64_t)rk_lo * H_k + hk) * D_k;
        __nv_bfloat16* dv_d = dV_out + ((int64_t)rk_lo * H_k + hk) * D_v;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt_ep * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dk_d + col) = f32x2_to_bf16x2(dk_acc[2][dn] * out_sc, dk_acc[3][dn] * out_sc);
            else if (col < D_k)     dk_d[col] = __float2bfloat16(dk_acc[2][dn] * out_sc);
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[2][dn] * out_sc, dv_acc[3][dn] * out_sc);
            else if (col < D_v)     dv_d[col] = __float2bfloat16(dv_acc[2][dn] * out_sc);
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_sp_bwd_dkv_d128(
    const uint8_t* k, const uint8_t* sfk, const uint8_t* v, const uint8_t* sfv,
    const uint8_t* q, const uint8_t* sfq, const uint8_t* d_o, const uint8_t* sfdo,
    const uint8_t* qt, const uint8_t* sfqt, const uint8_t* dot, const uint8_t* sfdot,
    const float* lse, const float* delta, const int32_t* ds, const int32_t* de,
    __nv_bfloat16* dk, __nv_bfloat16* dv,
    int T, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap,
    const float* do_scale_pair
) { attn_nvfp4_sp_bwd_dkv_d128_impl(k,sfk,v,sfv,q,sfq,d_o,sfdo,qt,sfqt,dot,sfdot,lse,delta,ds,de,dk,dv,T,Hq,Hk,Dk,Dv,causal,win,scale,cap,do_scale_pair); }
