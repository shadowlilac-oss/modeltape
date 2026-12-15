// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

template <int D_PAD = 128>
__device__ __forceinline__ void attn_nvfp4_bwd_dkv_d128_impl(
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
    constexpr int BQ = 128, BK = 128, N_STG = 2;
    constexpr int ROW_B     = D_PAD / 2;
    constexpr int SF_B      = D_PAD / 16;
    constexpr int N_DK      = D_PAD / 64;
    constexpr int N_DN      = D_PAD / 8;
    constexpr int N_DP      = D_PAD / 16;
    constexpr int SFQT_B    = 8;
    constexpr int SQ_STG    = BQ * ROW_B;
    constexpr int SDO_STG   = BQ * ROW_B;
    constexpr int SQT_STG   = D_PAD * 64;
    constexpr int SDOT_STG  = D_PAD * 64;
    constexpr int SFQ_STG   = BQ * SF_B;
    constexpr int SFDO_STG  = BQ * SF_B;
    constexpr int SFQT_STG  = D_PAD * SFQT_B;
    constexpr int SFDOT_STG = D_PAD * SFQT_B;
    constexpr int SL_STG    = BQ * 4;
    constexpr int SD_STG    = BQ * 4;
    constexpr int Q_TX_B      = SQ_STG + SDO_STG + SQT_STG + SDOT_STG + SFQ_STG + SFDO_STG + SFQT_STG + SFDOT_STG;
    constexpr int KV_RES_TX_B = 2 * (BK * ROW_B + BK * SF_B);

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
    constexpr int OFF_SV_R  = OFF_SK_R  + BK * ROW_B;
    constexpr int OFF_SPT8  = OFF_SV_R  + BK * ROW_B; // 8,192 B: holds SFK+SFV at init, then reused for sPT8!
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
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK_R,               K_fp4 + kv_tile_id * (BK * ROW_B), BK * ROW_B, mb0, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV_R,               V_fp4 + kv_tile_id * (BK * ROW_B), BK * ROW_B, mb0, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SPT8,               SFK   + kv_tile_id * (BK * SF_B),  BK * SF_B,  mb0, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SPT8 + (BK * SF_B), SFV   + kv_tile_id * (BK * SF_B),  BK * SF_B,  mb0, pol);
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
    auto ld_sL = [&](uint32_t stg_, int idx) -> float {
        return __uint_as_float(ptx_lds_u32(sbase + OFF_SL + stg_ * SL_STG + static_cast<uint32_t>(idx * 4)));
    };
    auto ld_sD = [&](uint32_t stg_, int idx) -> float {
        return __uint_as_float(ptx_lds_u32(sbase + OFF_SD + stg_ * SD_STG + static_cast<uint32_t>(idx * 4)));
    };
    auto spt_addr = [&](int slot) -> uint32_t {
        return sbase + OFF_SPT8 + static_cast<uint32_t>(tid * 4 + slot * 1024);
    };

    float dk_acc[4][N_DN], dv_acc[4][N_DN];
    #pragma unroll
    for (int dn = 0; dn < N_DN; ++dn) {
        dk_acc[0][dn]=0; dk_acc[1][dn]=0; dk_acc[2][dn]=0; dk_acc[3][dn]=0;
        dv_acc[0][dn]=0; dv_acc[1][dn]=0; dv_acc[2][dn]=0; dv_acc[3][dn]=0;
    }

    auto apply_mask_dkv = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= T) || (q_pos >= T) || (q_pos >= de) || (q_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };
    auto pack_f32x4_e5m2_u32 = [](float a, float b, float c, float d) -> uint32_t {
        uint16_t lo = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E5M2));
        uint16_t hi = static_cast<uint16_t>(__nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E5M2));
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    };
    auto unpack_e5m2_u32_f32x4 = [](uint32_t pk, float& a, float& b, float& c, float& d) {
        __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pk & 0xFFFFu), __NV_E5M2);
        __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(pk >> 16), __NV_E5M2);
        float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&h0));
        float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&h1));
        a = f0.x; b = f0.y; c = f1.x; d = f1.y;
    };

    if (meta(4) > 0) {
        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, 0u);
        uint32_t sfkv_off = static_cast<uint32_t>(
            ((tid >> 5) * 16 + ((tid & 31) >> 2) + 8 * (tid & 1)) * SF_B
            + ((N_DK == 2) ? ((tid & 2) << 1) : 0)
        );
        uint32_t sfk_my = ptx_lds_u32(sbase + OFF_SPT8 + sfkv_off);
        uint32_t sfv_my = ptx_lds_u32(sbase + OFF_SPT8 + static_cast<uint32_t>(BK * SF_B) + sfkv_off);
        ptx_bar_sync(3, 256); // all 256 compute threads done reading SFK/SFV -> OFF_SPT8 now 100% free!

        int step = 0;
        for (;;) {
            int buf = step & 1;
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>((step >> 1) & 1));
            uint32_t stg = ptx_smem_epoch_u32(static_cast<uint32_t>(buf));


                #pragma unroll 1
                for (int qc = 0; qc < 2; ++qc) {
                    float st_acc[4][8];
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) { st_acc[0][wn]=0; st_acc[1][wn]=0; st_acc[2][wn]=0; st_acc[3][wn]=0; }
                    {
                        int lane_ = tid & 31;
                        uint32_t k_s0   = sbase + OFF_SK_R + static_cast<uint32_t>(swz_fp8<ROW_B>((tid >> 5) * 16 + (lane_ & 15), ((lane_ >> 4) & 1) << 4));
                        uint32_t q_cp   = sbase + OFF_SQ  + stg * SQ_STG  + static_cast<uint32_t>(qc * 64 * ROW_B + swz_fp8<ROW_B>((lane_ & 7) + ((lane_ >> 4) & 1) * 8, ((lane_ >> 3) & 1) << 4));
                        uint32_t sfq_cp = sbase + OFF_SFQ + stg * SFQ_STG + static_cast<uint32_t>(qc * 64 * SF_B  + ((lane_ & 3) * 8 + (lane_ >> 2)) * SF_B);
                        #pragma unroll
                        for (int dk = 0; dk < N_DK; ++dk) {
                            uint32_t k0r, k1r, k2r, k3r;
                            ptx_ldmatrix_x4_saddr(k0r, k1r, k2r, k3r, (dk == 0) ? k_s0 : (k_s0 ^ 32u));
                            uint32_t sfk_u = sfk_my;
                            if constexpr (N_DK == 2) {
                                uint32_t sfk_alt = __shfl_xor_sync(0xffffffffu, sfk_my, 2);
                                sfk_u = (((tid >> 1) & 1) == dk) ? sfk_my : sfk_alt;
                            }
                            uint32_t q_dk    = (dk == 0) ? q_cp : (q_cp ^ 32u);
                            uint32_t sfq_u   = 0u;
                            #pragma unroll
                            for (int wp = 0; wp < 4; ++wp) {
                                uint32_t b0, b1, b2, b3;
                                ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, q_dk + static_cast<uint32_t>(wp * 16 * ROW_B));
                                if (wp == 0) {
                                    sfq_u = ptx_lds_u32(sfq_cp + static_cast<uint32_t>(dk * 4));
                                    omma_sf_16864_bt<0,0,0,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], k0r,k1r,k2r,k3r, b0,b1, sfk_u, sfq_u);
                                    omma_sf_16864_bt<0,0,0,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], k0r,k1r,k2r,k3r, b2,b3, sfk_u, sfq_u);
                                } else if (wp == 1) {
                                    omma_sf_16864_bt<0,0,0,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], k0r,k1r,k2r,k3r, b0,b1, sfk_u, sfq_u);
                                    omma_sf_16864_bt<0,0,0,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], k0r,k1r,k2r,k3r, b2,b3, sfk_u, sfq_u);
                                } else if (wp == 2) {
                                    sfq_u = ptx_lds_u32(sfq_cp + static_cast<uint32_t>(32 * SF_B + dk * 4));
                                    omma_sf_16864_bt<0,0,0,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], k0r,k1r,k2r,k3r, b0,b1, sfk_u, sfq_u);
                                    omma_sf_16864_bt<0,0,0,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], k0r,k1r,k2r,k3r, b2,b3, sfk_u, sfq_u);
                                } else {
                                    omma_sf_16864_bt<0,0,0,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], k0r,k1r,k2r,k3r, b0,b1, sfk_u, sfq_u);
                                    omma_sf_16864_bt<0,0,0,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], k0r,k1r,k2r,k3r, b2,b3, sfk_u, sfq_u);
                                }
                                asm volatile("" ::: "memory");
                            }
                            asm volatile("" ::: "memory");
                        }
                    }

                    float tmax_p = -1e30f;
                    {
                        bool is_full = (meta(13 + buf) != 0);
                        int q_row_base = qc * 64 + ((tid & 3) << 1);
                        if (is_full && !(softcap > 0.0f)) {
                            float sm_scale_log2 = sm_scale * LOG2E_F;
                            #pragma unroll
                            for (int wn = 0; wn < 8; ++wn) {
                                int qo0 = q_row_base + wn * 8;
                                float l0 = ld_sL(stg, qo0);
                                float l1 = ld_sL(stg, qo0 + 1);
                                float d0 = st_acc[0][wn] * sm_scale_log2 - l0;
                                float d1 = st_acc[1][wn] * sm_scale_log2 - l1;
                                float d2 = st_acc[2][wn] * sm_scale_log2 - l0;
                                float d3 = st_acc[3][wn] * sm_scale_log2 - l1;
                                tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                                st_acc[0][wn]=d0; st_acc[1][wn]=d1; st_acc[2][wn]=d2; st_acc[3][wn]=d3;
                            }
                        } else {
                            int q0 = meta(11 + buf) * BQ;
                            int rk_hi = meta(0) * BK + (tid >> 5) * 16 + ((tid & 31) >> 2), rk_lo = rk_hi + 8;
                            int ds_h = 0, de_h = T, ds_l = 0, de_l = T;
                            if (!is_full && doc_start != nullptr) {
                                ds_h = (rk_hi < T) ? doc_start[rk_hi] : 0; de_h = (rk_hi < T) ? doc_end[rk_hi] : T;
                                ds_l = (rk_lo < T) ? doc_start[rk_lo] : 0; de_l = (rk_lo < T) ? doc_end[rk_lo] : T;
                            }
                            bool has_sc = (softcap > 0.0f);
                            float sm_scale_log2 = sm_scale * LOG2E_F;
                            #pragma unroll
                            for (int wn = 0; wn < 8; ++wn) {
                                int qo0 = q_row_base + wn * 8;
                                float l0 = ld_sL(stg, qo0);
                                float l1 = ld_sL(stg, qo0 + 1);
                                float s0, s1, s2, s3;
                                if (has_sc) {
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
                                tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                                st_acc[0][wn]=d0; st_acc[1][wn]=d1; st_acc[2][wn]=d2; st_acc[3][wn]=d3;
                                asm volatile("" ::: "memory");
                            }
                        }
                    }
                    bool active = !__all_sync(0xffffffffu, attn_quad_max_f32(tmax_p) < -13.0f);

                    uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u, sfp_reg = 0u;
                    if (active) {
                        bool has_sc = (softcap > 0.0f);
                        float inv_cl2 = has_sc ? attn_rcp_f32(softcap * LOG2E_F) : 0.0f;
                        int q_row_base = qc * 64 + ((tid & 3) << 1);
                        int lt_ = tid & 3;
                        auto quant_p_half = [&](int row_base, int half_i, int spt_base_slot) -> uint32_t {
                            float p[8];
                            #pragma unroll
                            for (int b = 0; b < 2; ++b) {
                                int blk = half_i * 2 + b;
                                int w0 = blk * 2, w1 = w0 + 1;
                                float d0 = st_acc[row_base][w0], d1 = st_acc[row_base + 1][w0];
                                float d2 = st_acc[row_base][w1], d3 = st_acc[row_base + 1][w1];
                                float e, p2; uint32_t sb; int act;
                                pow2_scale_for_p_block_ue4m3(attn_quad_max_f32(fmaxf(fmaxf(d0, d1), fmaxf(d2, d3))), e, sb, p2, act);
                                if ((tid & 1) == (row_base >> 1)) sfp_reg |= (sb << (blk * 8));
                                float o = act ? e : 1e20f;
                                float q0_ = fast_ex2_f32(d0 - o), q1_ = fast_ex2_f32(d1 - o);
                                float q2_ = fast_ex2_f32(d2 - o), q3_ = fast_ex2_f32(d3 - o);
                                p[b * 4 + 0] = q0_; p[b * 4 + 1] = q1_; p[b * 4 + 2] = q2_; p[b * 4 + 3] = q3_;
                                float c0=1.0f, c1=1.0f, c2=1.0f, c3=1.0f;
                                if (has_sc) {
                                    int q00 = q_row_base + w0 * 8, q10 = q_row_base + w1 * 8;
                                    auto sc_d = [&](float dv, int qi) -> float {
                                        float th = fminf(fmaxf((dv + ld_sL(stg, qi)) * inv_cl2, -1.0f), 1.0f);
                                        return 1.0f - th * th;
                                    };
                                    c0 = sc_d(d0, q00); c1 = sc_d(d1, q00 + 1); c2 = sc_d(d2, q10); c3 = sc_d(d3, q10 + 1);
                                }
                                ptx_sts_u32(spt_addr(spt_base_slot + blk), pack_f32x4_e5m2_u32(q0_ * p2 * c0, q1_ * p2 * c1, q2_ * p2 * c2, q3_ * p2 * c3));
                            }
                            return transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]), lt_);
                        };
                        pa0 = quant_p_half(0, 0, 0);
                        asm volatile("" ::: "memory");
                        pa1 = quant_p_half(2, 0, 4);
                        asm volatile("" ::: "memory");
                        pa2 = quant_p_half(0, 1, 0);
                        asm volatile("" ::: "memory");
                        pa3 = quant_p_half(2, 1, 4);
                    }

                    if (active) {
                        // dV += P^T @ dOT (1-way b_buf -> frees 4 regs!)
                        {
                            int lane_ = tid & 31;
                            uint32_t dot_qc  = (sbase + OFF_SDOT  + stg * SDOT_STG  + static_cast<uint32_t>(swz_fp8<64>((lane_ & 7) + ((lane_ >> 4) & 1) * 8, ((lane_ >> 3) & 1) << 4))) ^ static_cast<uint32_t>(qc * 32);
                            uint32_t sfdot_b =  sbase + OFF_SFDOT + stg * SFDOT_STG + static_cast<uint32_t>(((lane_ & 3) * 8 + (lane_ >> 2)) * 8 + qc * 4);
                            uint32_t sfu = 0u;
                            #pragma unroll
                            for (int dp = 0; dp < N_DP; ++dp) {
                                uint32_t b0, b1, b2, b3;
                                ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, dot_qc + static_cast<uint32_t>(dp * 16 * 64));
                                int d0 = dp * 2, d1 = d0 + 1;
                                if ((dp & 1) == 0) {
                                    sfu = ptx_lds_u32(sfdot_b + static_cast<uint32_t>((dp >> 1) * 32 * 8));
                                    omma_sf_16864_bt<0,0,0,0>(dv_acc[0][d0],dv_acc[1][d0],dv_acc[2][d0],dv_acc[3][d0], pa0,pa1,pa2,pa3, b0,b1, sfp_reg, sfu);
                                    omma_sf_16864_bt<0,0,0,1>(dv_acc[0][d1],dv_acc[1][d1],dv_acc[2][d1],dv_acc[3][d1], pa0,pa1,pa2,pa3, b2,b3, sfp_reg, sfu);
                                } else {
                                    omma_sf_16864_bt<0,0,0,2>(dv_acc[0][d0],dv_acc[1][d0],dv_acc[2][d0],dv_acc[3][d0], pa0,pa1,pa2,pa3, b0,b1, sfp_reg, sfu);
                                    omma_sf_16864_bt<0,0,0,3>(dv_acc[0][d1],dv_acc[1][d1],dv_acc[2][d1],dv_acc[3][d1], pa0,pa1,pa2,pa3, b2,b3, sfp_reg, sfu);
                                }
                            }
                        }

                        // dP^T = V @ dO^T reusing st_acc
                        #pragma unroll
                        for (int wn = 0; wn < 8; ++wn) { st_acc[0][wn]=0; st_acc[1][wn]=0; st_acc[2][wn]=0; st_acc[3][wn]=0; }
                        {
                            int lane_ = tid & 31;
                            uint32_t v_s0    = sbase + OFF_SV_R + static_cast<uint32_t>(swz_fp8<ROW_B>((tid >> 5) * 16 + (lane_ & 15), ((lane_ >> 4) & 1) << 4));
                            uint32_t do_cp   = sbase + OFF_SDO  + stg * SDO_STG  + static_cast<uint32_t>(qc * 64 * ROW_B + swz_fp8<ROW_B>((lane_ & 7) + ((lane_ >> 4) & 1) * 8, ((lane_ >> 3) & 1) << 4));
                            uint32_t sfdo_cp = sbase + OFF_SFDO + stg * SFDO_STG + static_cast<uint32_t>(qc * 64 * SF_B  + ((lane_ & 3) * 8 + (lane_ >> 2)) * SF_B);
                            #pragma unroll
                            for (int dk = 0; dk < N_DK; ++dk) {
                                uint32_t v0r, v1r, v2r, v3r;
                                ptx_ldmatrix_x4_saddr(v0r, v1r, v2r, v3r, (dk == 0) ? v_s0 : (v_s0 ^ 32u));
                                uint32_t sfv_u = sfv_my;
                                if constexpr (N_DK == 2) {
                                    uint32_t sfv_alt = __shfl_xor_sync(0xffffffffu, sfv_my, 2);
                                    sfv_u = (((tid >> 1) & 1) == dk) ? sfv_my : sfv_alt;
                                }
                                uint32_t do_dk   = (dk == 0) ? do_cp : (do_cp ^ 32u);
                                uint32_t sfdo_u = 0u;
                                #pragma unroll
                                for (int wp = 0; wp < 4; ++wp) {
                                    uint32_t b0, b1, b2, b3;
                                    ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, do_dk + static_cast<uint32_t>(wp * 16 * ROW_B));
                                    if (wp == 0) {
                                        sfdo_u = ptx_lds_u32(sfdo_cp + static_cast<uint32_t>(dk * 4));
                                        omma_sf_16864_bt<0,0,0,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], v0r,v1r,v2r,v3r, b0,b1, sfv_u, sfdo_u);
                                        omma_sf_16864_bt<0,0,0,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], v0r,v1r,v2r,v3r, b2,b3, sfv_u, sfdo_u);
                                    } else if (wp == 1) {
                                        omma_sf_16864_bt<0,0,0,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], v0r,v1r,v2r,v3r, b0,b1, sfv_u, sfdo_u);
                                        omma_sf_16864_bt<0,0,0,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], v0r,v1r,v2r,v3r, b2,b3, sfv_u, sfdo_u);
                                    } else if (wp == 2) {
                                        sfdo_u = ptx_lds_u32(sfdo_cp + static_cast<uint32_t>(32 * SF_B + dk * 4));
                                        omma_sf_16864_bt<0,0,0,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], v0r,v1r,v2r,v3r, b0,b1, sfv_u, sfdo_u);
                                        omma_sf_16864_bt<0,0,0,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], v0r,v1r,v2r,v3r, b2,b3, sfv_u, sfdo_u);
                                    } else {
                                        omma_sf_16864_bt<0,0,0,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], v0r,v1r,v2r,v3r, b0,b1, sfv_u, sfdo_u);
                                        omma_sf_16864_bt<0,0,0,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], v0r,v1r,v2r,v3r, b2,b3, sfv_u, sfdo_u);
                                    }
                                }
                            }
                        }
                    }

                    uint32_t da0 = 0u, da1 = 0u, da2 = 0u, da3 = 0u, sfds_reg = 0u;
                    if (active) {
                        float sm_scale_pre = sm_scale * 128.0f;
                        int q_row_base = qc * 64 + ((tid & 3) << 1);
                        int lt_ = tid & 3;
                        uint32_t seed_k = ((uint32_t)blockIdx.x * 2654435761u ^ (uint32_t)tid * 2246822519u) ^ ((uint32_t)step * 0x9E3779B9u) ^ ((uint32_t)qc * 0x517CC1B7u);
                        auto quant_ds_half = [&](int row_base, int half_i, int spt_base_slot, uint32_t sd) -> uint32_t {
                            float d[8];
                            #pragma unroll
                            for (int b = 0; b < 2; ++b) {
                                int blk = half_i * 2 + b;
                                int w0 = blk * 2, w1 = w0 + 1;
                                int q00 = q_row_base + w0 * 8, q10 = q_row_base + w1 * 8;
                                float p0, p1, p2, p3;
                                unpack_e5m2_u32_f32x4(ptx_lds_u32(spt_addr(spt_base_slot + blk)), p0, p1, p2, p3);
                                float dh0 = p0 * (st_acc[row_base][w0]     - ld_sD(stg, q00))     * sm_scale_pre;
                                float dh1 = p1 * (st_acc[row_base + 1][w0] - ld_sD(stg, q00 + 1)) * sm_scale_pre;
                                float dh2 = p2 * (st_acc[row_base][w1]     - ld_sD(stg, q10))     * sm_scale_pre;
                                float dh3 = p3 * (st_acc[row_base + 1][w1] - ld_sD(stg, q10 + 1)) * sm_scale_pre;
                                uint32_t sb; float inv_s;
                                ue4m3_scale_from_amax(attn_quad_max_f32(attn_amax4_f32(dh0, dh1, dh2, dh3)), sb, inv_s);
                                if ((tid & 1) == (row_base >> 1)) sfds_reg |= (sb << (blk * 8));
                                d[b * 4 + 0] = dh0 * inv_s; d[b * 4 + 1] = dh1 * inv_s;
                                d[b * 4 + 2] = dh2 * inv_s; d[b * 4 + 3] = dh3 * inv_s;
                            }
                            return transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7], sd), lt_);
                        };
                        da0 = quant_ds_half(0, 0, 0, seed_k);
                        asm volatile("" ::: "memory");
                        da1 = quant_ds_half(2, 0, 4, seed_k ^ 0x517CC1B7u);
                        asm volatile("" ::: "memory");
                        da2 = quant_ds_half(0, 1, 0, seed_k ^ 0x85EBCA6Bu);
                        asm volatile("" ::: "memory");
                        da3 = quant_ds_half(2, 1, 4, seed_k ^ 0xC2B2AE35u);
                    }

                    if (active) {
                        int lane_ = tid & 31;
                        uint32_t qt_qc  = (sbase + OFF_SQT  + stg * SQT_STG  + static_cast<uint32_t>(swz_fp8<64>((lane_ & 7) + ((lane_ >> 4) & 1) * 8, ((lane_ >> 3) & 1) << 4))) ^ static_cast<uint32_t>(qc * 32);
                        uint32_t sfqt_b =  sbase + OFF_SFQT + stg * SFQT_STG + static_cast<uint32_t>(((lane_ & 3) * 8 + (lane_ >> 2)) * 8 + qc * 4);
                        uint32_t sfu = 0u;
                        #pragma unroll
                        for (int dp = 0; dp < N_DP; ++dp) {
                            uint32_t b0, b1, b2, b3;
                            ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, qt_qc + static_cast<uint32_t>(dp * 16 * 64));
                            int d0 = dp * 2, d1 = d0 + 1;
                            if ((dp & 1) == 0) {
                                sfu = ptx_lds_u32(sfqt_b + static_cast<uint32_t>((dp >> 1) * 32 * 8));
                                omma_sf_16864_bt<0,0,0,0>(dk_acc[0][d0],dk_acc[1][d0],dk_acc[2][d0],dk_acc[3][d0], da0,da1,da2,da3, b0,b1, sfds_reg, sfu);
                                omma_sf_16864_bt<0,0,0,1>(dk_acc[0][d1],dk_acc[1][d1],dk_acc[2][d1],dk_acc[3][d1], da0,da1,da2,da3, b2,b3, sfds_reg, sfu);
                            } else {
                                omma_sf_16864_bt<0,0,0,2>(dk_acc[0][d0],dk_acc[1][d0],dk_acc[2][d0],dk_acc[3][d0], da0,da1,da2,da3, b0,b1, sfds_reg, sfu);
                                omma_sf_16864_bt<0,0,0,3>(dk_acc[0][d1],dk_acc[1][d1],dk_acc[2][d1],dk_acc[3][d1], da0,da1,da2,da3, b2,b3, sfds_reg, sfu);
                            }
                        }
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
        for (int dn = 0; dn < N_DN; ++dn) {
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
        for (int dn = 0; dn < N_DN; ++dn) {
            int col = dn * 8 + lt_ep * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dk_d + col) = f32x2_to_bf16x2(dk_acc[2][dn] * out_sc, dk_acc[3][dn] * out_sc);
            else if (col < D_k)     dk_d[col] = __float2bfloat16(dk_acc[2][dn] * out_sc);
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[2][dn] * out_sc, dv_acc[3][dn] * out_sc);
            else if (col < D_v)     dv_d[col] = __float2bfloat16(dv_acc[2][dn] * out_sc);
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_bwd_dkv_d64(
    const uint8_t* k, const uint8_t* sfk, const uint8_t* v, const uint8_t* sfv,
    const uint8_t* q, const uint8_t* sfq, const uint8_t* d_o, const uint8_t* sfdo,
    const uint8_t* qt, const uint8_t* sfqt, const uint8_t* dot, const uint8_t* sfdot,
    const float* lse, const float* delta, const int32_t* ds, const int32_t* de,
    __nv_bfloat16* dk, __nv_bfloat16* dv,
    int T, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap,
    const float* do_scale_pair
) { attn_nvfp4_bwd_dkv_d128_impl<64>(k,sfk,v,sfv,q,sfq,d_o,sfdo,qt,sfqt,dot,sfdot,lse,delta,ds,de,dk,dv,T,Hq,Hk,Dk,Dv,causal,win,scale,cap,do_scale_pair); }

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_bwd_dkv_d128(
    const uint8_t* k, const uint8_t* sfk, const uint8_t* v, const uint8_t* sfv,
    const uint8_t* q, const uint8_t* sfq, const uint8_t* d_o, const uint8_t* sfdo,
    const uint8_t* qt, const uint8_t* sfqt, const uint8_t* dot, const uint8_t* sfdot,
    const float* lse, const float* delta, const int32_t* ds, const int32_t* de,
    __nv_bfloat16* dk, __nv_bfloat16* dv,
    int T, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap,
    const float* do_scale_pair
) { attn_nvfp4_bwd_dkv_d128_impl<128>(k,sfk,v,sfv,q,sfq,d_o,sfdo,qt,sfqt,dot,sfdot,lse,delta,ds,de,dk,dv,T,Hq,Hk,Dk,Dv,causal,win,scale,cap,do_scale_pair); }
