// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

__device__ __forceinline__ void attn_nvfp4_sp_bwd_dq_d128_impl(
    const uint8_t* __restrict__ Q_fp4,
    const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp4,
    const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ K_fp4,
    const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp4,
    const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ KT_fp4,
    const uint8_t* __restrict__ SFKT,
    const float*   __restrict__ LSE_log2,
    const float*   __restrict__ Delta,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    int T, int H_q, int H_k, int D_k,
    int causal, int window_size, float sm_scale, float softcap,
    const float* __restrict__ do_scale_pair
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 128, BK = 128, D_PAD = 128, N_STG = 3;
    constexpr int SFKT_B = 4;
    constexpr int SK_STG   = BK * 64;
    constexpr int SV_STG   = BK * 64;
    constexpr int SKT_STG  = D_PAD * 64;
    constexpr int SFK_STG  = BK * 8;
    constexpr int SFV_STG  = BK * 8;
    constexpr int SFKT_STG = D_PAD * SFKT_B;
    constexpr int KV_TX_B  = SK_STG + SV_STG + SKT_STG + SFK_STG + SFV_STG + SFKT_STG;
    constexpr int Q_TX_B   = 2 * (BQ * 64 + BQ * 8);

    constexpr int OFF_SK    = 0;
    constexpr int OFF_SV    = OFF_SK    + N_STG * SK_STG;
    constexpr int OFF_SKT   = OFF_SV    + N_STG * SV_STG;
    constexpr int OFF_SSFK  = OFF_SKT   + N_STG * SKT_STG;
    constexpr int OFF_SSFV  = OFF_SSFK  + N_STG * SFK_STG;
    constexpr int OFF_SSFKT = OFF_SSFV  + N_STG * SFV_STG;
    constexpr int OFF_MBAR  = OFF_SSFKT + N_STG * SFKT_STG;

    // 3-stage TMA dynamic SMEM: 83,072 B (Dense) / 81,536 B (SP4) <= 99 KB!
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int32_t* sMeta = reinterpret_cast<int32_t*>(smem_raw + OFF_MBAR + 64);

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    if (tid == 0) {
        int n_qt_ = (T + BQ - 1) >> 7;
        int n_kt_ = (T + BK - 1) >> 7;
        int bid_  = blockIdx.x;
        int qt_rev_ = bid_ / H_q;
        int hq_     = bid_ - qt_rev_ * H_q;
        int qt_     = causal ? (n_qt_ - 1 - qt_rev_) : qt_rev_;
        int hk_     = hq_ / (H_q / H_k);
        int q0_     = qt_ * BQ;
        int k_min_cta = 0, k_max_cta = T;
        if (causal) { int ql = q0_ + BQ; if (ql < k_max_cta) k_max_cta = ql; }
        if (window_size > 0) { int wm_b = q0_ - window_size + 1; if (wm_b > k_min_cta) k_min_cta = wm_b; }
        if (doc_start != nullptr) {
            int ds0 = doc_start[q0_ < T ? q0_ : (T - 1)];
            int ql_idx = (q0_ + BQ - 1 < T) ? (q0_ + BQ - 1) : (T - 1);
            int de1 = doc_end[ql_idx];
            if (ds0 > k_min_cta) k_min_cta = ds0;
            if (de1 < k_max_cta) k_max_cta = de1;
        }
        int kt_s = k_min_cta >> 7;
        int kt_e = (k_max_cta + BK - 1) >> 7;
        if (kt_s < 0) kt_s = 0;
        if (kt_e > n_kt_) kt_e = n_kt_;
        sMeta[0] = qt_; sMeta[1] = hq_; sMeta[2] = hk_;
        sMeta[3] = kt_s; sMeta[4] = kt_e; sMeta[5] = n_qt_; sMeta[6] = n_kt_;

        ptx_mbar_init(sbase + OFF_MBAR + 0u, 1u);
        ptx_mbar_init(sbase + OFF_MBAR + 8u, 8u);
        #pragma unroll
        for (int s = 0; s < N_STG; ++s) {
            ptx_mbar_init(sbase + OFF_MBAR + static_cast<uint32_t>(2 + s) * 8u, 1u);
            ptx_mbar_init(sbase + OFF_MBAR + static_cast<uint32_t>(5 + s) * 8u, 8u);
        }
    }
    ptx_fence_mbarrier_init_cluster();
    __syncthreads();

    // ==================== WARP 8..11: 3-STAGE TMA PRODUCER WG ====================
    if (wid >= 8) {
        ptx_setmaxnreg_dec<40>();
        if (wid == 8 && lane == 0) {
            int kt_start = sMeta[3], kt_end = sMeta[4];
            if (kt_start < kt_end) {
                int qt = sMeta[0], hq = sMeta[1], hk = sMeta[2], n_qt = sMeta[5], n_kt = sMeta[6];
                uint64_t pol = ptx_createpolicy_l2_evict_last();
                int64_t q_tile_id = (int64_t)hq * n_qt + qt;
                uint32_t mb0 = sbase + OFF_MBAR;
                ptx_mbar_arrive_expect_tx_release_cta(mb0, Q_TX_B);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK,   Q_fp4  + q_tile_id * (BQ * 64), BQ * 64, mb0, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV,   dO_fp4 + q_tile_id * (BQ * 64), BQ * 64, mb0, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFK, SFQ    + q_tile_id * (BQ * 8),  BQ * 8,  mb0, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFV, SFdO   + q_tile_id * (BQ * 8),  BQ * 8,  mb0, pol);
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, 0u);

                int64_t kv_head_base = (int64_t)hk * n_kt;
                int p_st = 0, p_epar = 0;
                int n_iters = kt_end - kt_start;
                for (int it = 0; it < n_iters; ++it) {
                    if (it >= N_STG) ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(5 + p_st) * 8u, static_cast<uint32_t>(p_epar));
                    int64_t kvid = kv_head_base + (kt_start + it);
                    uint32_t mb_f = sbase + OFF_MBAR + static_cast<uint32_t>(2 + p_st) * 8u;
                    ptx_mbar_arrive_expect_tx_release_cta(mb_f, KV_TX_B);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK    + p_st * SK_STG,   K_fp4  + kvid * SK_STG,   SK_STG,   mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV    + p_st * SV_STG,   V_fp4  + kvid * SV_STG,   SV_STG,   mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SKT   + p_st * SKT_STG,  KT_fp4 + kvid * SKT_STG,  SKT_STG,  mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFK  + p_st * SFK_STG,  SFK    + kvid * SFK_STG,  SFK_STG,  mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFV  + p_st * SFV_STG,  SFV    + kvid * SFV_STG,  SFV_STG,  mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFKT + p_st * SFKT_STG, SFKT   + kvid * SFKT_STG, SFKT_STG, mb_f, pol);
                    if (++p_st == N_STG) { p_st = 0; if (it >= N_STG) p_epar ^= 1; }
                }
            }
        }
        return;
    }

    // ==================== WARP 0..7: 2-WG PING-PONG COMPUTE ====================
    ptx_setmaxnreg_inc<232>();
    int bid = blockIdx.x;
    int qt = sMeta[0], hq = sMeta[1], kt_start = sMeta[3], kt_end = sMeta[4];
    int q0 = qt * BQ;
    int wg = wid >> 2;
    int g  = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;

    int q_row_off = wid * 16;
    int r_hi = q0 + q_row_off + g;
    int r_lo = r_hi + 8;

    float L_hi = (r_hi < T) ? LSE_log2[(int64_t)r_hi * H_q + hq] : 0.0f;
    float L_lo = (r_lo < T) ? LSE_log2[(int64_t)r_lo * H_q + hq] : 0.0f;
    float D_hi = (r_hi < T) ? Delta[(int64_t)r_hi * H_q + hq]    : 0.0f;
    float D_lo = (r_lo < T) ? Delta[(int64_t)r_lo * H_q + hq]    : 0.0f;

    bool cta_single_doc = (doc_start == nullptr) || (doc_start[q0 < T ? q0 : (T - 1)] == doc_start[(q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1)]);
    int cta_ds = (doc_start != nullptr) ? doc_start[q0 < T ? q0 : (T - 1)] : 0;
    int cta_de = (doc_end   != nullptr) ? doc_end[q0 < T ? q0 : (T - 1)]   : T;

    float dq_acc[4][16];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) { dq_acc[0][dn]=0; dq_acc[1][dn]=0; dq_acc[2][dn]=0; dq_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float sm_scale_pre  = sm_scale * 128.0f;
    bool has_softcap    = (softcap > 0.0f);

    int b_lrow  = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol  = ((lane >> 3) & 1) << 4;
    int sp_lrow = lane & 7;
    int sp_lcol = ((lane >> 3) & 3) << 4;
    uint32_t rng_w = (uint32_t)bid * 2654435761u ^ (uint32_t)tid * 2246822519u;

    auto apply_mask = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= de) || (k_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };

    if (kt_start < kt_end) {
        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, 0u);
        uint32_t q_reg[4][2], do_reg[4][2];
        uint32_t sfq_reg[2], sfdo_reg[2];
        {
            int qlr  = q_row_off + (lane & 15);
            int qlc  = ((lane >> 4) & 1) << 4;
            uint32_t q_s0  = sbase + OFF_SK + static_cast<uint32_t>(swz_fp8<64>(qlr, qlc));
            uint32_t do_s0 = sbase + OFF_SV + static_cast<uint32_t>(swz_fp8<64>(qlr, qlc));
            uint32_t sf_q_s  = sbase + OFF_SSFK + static_cast<uint32_t>((q_row_off + g + 8 * t0) * 8);
            uint32_t sf_do_s = sbase + OFF_SSFV + static_cast<uint32_t>((q_row_off + g + 8 * t0) * 8);
            ptx_ldmatrix_x4_saddr(q_reg[0][0],  q_reg[1][0],  q_reg[2][0],  q_reg[3][0],  q_s0);
            ptx_ldmatrix_x4_saddr(q_reg[0][1],  q_reg[1][1],  q_reg[2][1],  q_reg[3][1],  q_s0 ^ 32u);
            ptx_ldmatrix_x4_saddr(do_reg[0][0], do_reg[1][0], do_reg[2][0], do_reg[3][0], do_s0);
            ptx_ldmatrix_x4_saddr(do_reg[0][1], do_reg[1][1], do_reg[2][1], do_reg[3][1], do_s0 ^ 32u);
            sfq_reg[0]  = ptx_lds_u32(sf_q_s);
            sfq_reg[1]  = ptx_lds_u32(sf_q_s + 4u);
            sfdo_reg[0] = ptx_lds_u32(sf_do_s);
            sfdo_reg[1] = ptx_lds_u32(sf_do_s + 4u);
        }
        __syncwarp();
        if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + 8u);

        uint32_t k_base_s    = sbase + OFF_SK    + static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
        uint32_t v_base_s    = sbase + OFF_SV    + static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
        uint32_t kt_base_s   = sbase + OFF_SKT   + static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
        uint32_t kt_sp_s     = sbase + OFF_SKT   + static_cast<uint32_t>(swz_fp8<64>(sp_lrow, sp_lcol));
        uint32_t sfk_base_s  = sbase + OFF_SSFK  + static_cast<uint32_t>((lt * 8 + g) * 8);
        uint32_t sfv_base_s  = sbase + OFF_SSFV  + static_cast<uint32_t>((lt * 8 + g) * 8);
        uint32_t sfkt_base_s = sbase + OFF_SSFKT + static_cast<uint32_t>((lt * 8 + g) * SFKT_B);

        int buf = 0, c_par = 0;
        for (int kt = kt_start; kt < kt_end; ++kt) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par));

            int k0 = kt * BK, k1 = k0 + BK;
            bool is_full = cta_single_doc && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                        && (!causal || (k1 - 1) <= q0)
                        && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);
            uint32_t rng_kt = rng_w ^ ((uint32_t)kt * 0x9E3779B9u);

            uint32_t k_stg_s    = k_base_s    + static_cast<uint32_t>(buf * SK_STG);
            uint32_t v_stg_s    = v_base_s    + static_cast<uint32_t>(buf * SV_STG);
            uint32_t sfk_stg_s  = sfk_base_s  + static_cast<uint32_t>(buf * SFK_STG);
            uint32_t sfv_stg_s  = sfv_base_s  + static_cast<uint32_t>(buf * SFV_STG);
            uint32_t sfkt_stg_s = sfkt_base_s + static_cast<uint32_t>(buf * SFKT_STG);

                // ---- 4:8-SPARSE Bwd-dQ (973 TF OMMA.SF.SP.168128 + 50% fewer EX2/SR!) ----
                uint32_t da_h[2] = {0u, 0u}, da_l[2] = {0u, 0u};
                uint32_t sfb_h[2] = {0u, 0u}, sfb_l[2] = {0u, 0u};
                uint32_t bh_a[2] = {0x44u, 0x44u}, bl_a[2] = {0x44u, 0x44u};
                bool any_active = false;
                uint32_t b_buf[4][2];

                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    float s_acc[4][8];
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
                    int k_row_base = half * 64;
                    #pragma unroll
                    for (int dk = 0; dk < 2; ++dk) {
                        uint32_t q0r = q_reg[0][dk], q1r = q_reg[1][dk], q2r = q_reg[2][dk], q3r = q_reg[3][dk];
                        uint32_t sfq_u = sfq_reg[dk];
                        uint32_t sfk0 = *reinterpret_cast<const uint32_t*>(smem_raw + OFF_SSFK + buf * SFK_STG + (k_row_base + lt * 8 + g) * 8 + dk * 4);
                        uint32_t sfk1 = *reinterpret_cast<const uint32_t*>(smem_raw + OFF_SSFK + buf * SFK_STG + (k_row_base + 32 + lt * 8 + g) * 8 + dk * 4);
                        int col_dk = dk * 32 + b_lcol;
                        ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], smem_raw + OFF_SK + buf * SK_STG + swz_fp8<64>(k_row_base + b_lrow, col_dk));
                        #pragma unroll
                        for (int wp = 0; wp < 4; ++wp) {
                            int cur = wp & 1, nxt = cur ^ 1;
                            if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], smem_raw + OFF_SK + buf * SK_STG + swz_fp8<64>(k_row_base + (wp + 1) * 16 + b_lrow, col_dk));
                            if (wp == 0) {
                                omma_sf_16864_bt<0,0,0,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q0r,q1r,q2r,q3r, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk0);
                                omma_sf_16864_bt<0,0,0,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q0r,q1r,q2r,q3r, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk0);
                            } else if (wp == 1) {
                                omma_sf_16864_bt<0,0,0,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q0r,q1r,q2r,q3r, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk0);
                                omma_sf_16864_bt<0,0,0,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q0r,q1r,q2r,q3r, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk0);
                            } else if (wp == 2) {
                                omma_sf_16864_bt<0,0,0,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q0r,q1r,q2r,q3r, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk1);
                                omma_sf_16864_bt<0,0,0,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q0r,q1r,q2r,q3r, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk1);
                            } else {
                                omma_sf_16864_bt<0,0,0,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q0r,q1r,q2r,q3r, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk1);
                                omma_sf_16864_bt<0,0,0,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q0r,q1r,q2r,q3r, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk1);
                            }
                        }
                    }

                    int ds_hi = 0, de_hi = T, ds_lo = 0, de_lo = T;
                    if (!is_full) {
                        ds_hi = (doc_start != nullptr && r_hi < T) ? doc_start[r_hi] : 0;
                        de_hi = (doc_end   != nullptr && r_hi < T) ? doc_end[r_hi]   : T;
                        ds_lo = (doc_start != nullptr && r_lo < T) ? doc_start[r_lo] : 0;
                        de_lo = (doc_end   != nullptr && r_lo < T) ? doc_end[r_lo]   : T;
                    }
                    float sc_inv = has_softcap ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
                    float cap_l2 = softcap * LOG2E_F;
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) {
                        float s0, s1, s2, s3;
                        if (has_softcap) {
                            s0 = cap_l2 * fast_tanh_f32(s_acc[0][wn] * sc_inv);
                            s1 = cap_l2 * fast_tanh_f32(s_acc[1][wn] * sc_inv);
                            s2 = cap_l2 * fast_tanh_f32(s_acc[2][wn] * sc_inv);
                            s3 = cap_l2 * fast_tanh_f32(s_acc[3][wn] * sc_inv);
                        } else {
                            s0 = s_acc[0][wn] * sm_scale_log2; s1 = s_acc[1][wn] * sm_scale_log2;
                            s2 = s_acc[2][wn] * sm_scale_log2; s3 = s_acc[3][wn] * sm_scale_log2;
                        }
                        if (!is_full) {
                            int kc0 = k0 + half * 64 + wn * 8 + (lt << 1);
                            int kc1 = kc0 + 1;
                            s0 = apply_mask(s0, r_hi, kc0, ds_hi, de_hi);
                            s1 = apply_mask(s1, r_hi, kc1, ds_hi, de_hi);
                            s2 = apply_mask(s2, r_lo, kc0, ds_lo, de_lo);
                            s3 = apply_mask(s3, r_lo, kc1, ds_lo, de_lo);
                        }
                        s_acc[0][wn] = s0 - L_hi; s_acc[1][wn] = s1 - L_hi;
                        s_acc[2][wn] = s2 - L_lo; s_acc[3][wn] = s3 - L_lo;
                    }

                    float kh0,kh1,kh2,kh3,kh4,kh5,kh6,kh7, kl0,kl1,kl2,kl3,kl4,kl5,kl6,kl7;
                    uint32_t nib_h0, nib_h1, nib_l0, nib_l1;
                    float mha, mhb, mla, mlb;
                    select_top2_of_4_pairs_f32_fast(s_acc[0][0],s_acc[1][0],s_acc[0][2],s_acc[1][2],s_acc[0][4],s_acc[1][4],s_acc[0][6],s_acc[1][6], kh0,kh1,kh2,kh3, nib_h0, mha);
                    select_top2_of_4_pairs_f32_fast(s_acc[2][0],s_acc[3][0],s_acc[2][2],s_acc[3][2],s_acc[2][4],s_acc[3][4],s_acc[2][6],s_acc[3][6], kl0,kl1,kl2,kl3, nib_l0, mla);
                    select_top2_of_4_pairs_f32_fast(s_acc[0][1],s_acc[1][1],s_acc[0][3],s_acc[1][3],s_acc[0][5],s_acc[1][5],s_acc[0][7],s_acc[1][7], kh4,kh5,kh6,kh7, nib_h1, mhb);
                    select_top2_of_4_pairs_f32_fast(s_acc[2][1],s_acc[3][1],s_acc[2][3],s_acc[3][3],s_acc[2][5],s_acc[3][5],s_acc[2][7],s_acc[3][7], kl4,kl5,kl6,kl7, nib_l1, mlb);

                    float tmax_half = attn_quad_max_f32(fmaxf(fmaxf(mha, mhb), fmaxf(mla, mlb)));
                    if (!__all_sync(0xffffffffu, tmax_half < -13.0f)) {
                        any_active = true;
                        bh_a[half] = nib_h0 | (nib_h1 << 4);
                        bl_a[half] = nib_l0 | (nib_l1 << 4);
                        float ph0=fast_ex2_f32(kh0), ph1=fast_ex2_f32(kh1), ph2=fast_ex2_f32(kh2), ph3=fast_ex2_f32(kh3);
                        float ph4=fast_ex2_f32(kh4), ph5=fast_ex2_f32(kh5), ph6=fast_ex2_f32(kh6), ph7=fast_ex2_f32(kh7);
                        float pl0=fast_ex2_f32(kl0), pl1=fast_ex2_f32(kl1), pl2=fast_ex2_f32(kl2), pl3=fast_ex2_f32(kl3);
                        float pl4=fast_ex2_f32(kl4), pl5=fast_ex2_f32(kl5), pl6=fast_ex2_f32(kl6), pl7=fast_ex2_f32(kl7);
                        if (has_softcap) {
                            float inv_cl2 = attn_rcp_f32(cap_l2);
                            auto mul_cd = [&](float& p, float d_l, float L_v) {
                                float th = (d_l + L_v) * inv_cl2;
                                p *= fmaxf(0.0f, 1.0f - th * th);
                            };
                            mul_cd(ph0, kh0, L_hi); mul_cd(ph1, kh1, L_hi); mul_cd(ph2, kh2, L_hi); mul_cd(ph3, kh3, L_hi);
                            mul_cd(ph4, kh4, L_hi); mul_cd(ph5, kh5, L_hi); mul_cd(ph6, kh6, L_hi); mul_cd(ph7, kh7, L_hi);
                            mul_cd(pl0, kl0, L_lo); mul_cd(pl1, kl1, L_lo); mul_cd(pl2, kl2, L_lo); mul_cd(pl3, kl3, L_lo);
                            mul_cd(pl4, kl4, L_lo); mul_cd(pl5, kl5, L_lo); mul_cd(pl6, kl6, L_lo); mul_cd(pl7, kl7, L_lo);
                        }

                        // dP = dO @ V^T reusing s_acc
                        #pragma unroll
                        for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
                        #pragma unroll
                        for (int dk = 0; dk < 2; ++dk) {
                            uint32_t o0r = do_reg[0][dk], o1r = do_reg[1][dk], o2r = do_reg[2][dk], o3r = do_reg[3][dk];
                            uint32_t sfdo_u = sfdo_reg[dk];
                            uint32_t sfv0 = *reinterpret_cast<const uint32_t*>(smem_raw + OFF_SSFV + buf * SFV_STG + (k_row_base + lt * 8 + g) * 8 + dk * 4);
                            uint32_t sfv1 = *reinterpret_cast<const uint32_t*>(smem_raw + OFF_SSFV + buf * SFV_STG + (k_row_base + 32 + lt * 8 + g) * 8 + dk * 4);
                            int col_dk = dk * 32 + b_lcol;
                            ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], smem_raw + OFF_SV + buf * SV_STG + swz_fp8<64>(k_row_base + b_lrow, col_dk));
                            #pragma unroll
                            for (int wp = 0; wp < 4; ++wp) {
                                int cur = wp & 1, nxt = cur ^ 1;
                                if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], smem_raw + OFF_SV + buf * SV_STG + swz_fp8<64>(k_row_base + (wp + 1) * 16 + b_lrow, col_dk));
                                if (wp == 0) {
                                    omma_sf_16864_bt<0,0,0,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], o0r,o1r,o2r,o3r, b_buf[0][cur],b_buf[1][cur], sfdo_u, sfv0);
                                    omma_sf_16864_bt<0,0,0,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], o0r,o1r,o2r,o3r, b_buf[2][cur],b_buf[3][cur], sfdo_u, sfv0);
                                } else if (wp == 1) {
                                    omma_sf_16864_bt<0,0,0,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], o0r,o1r,o2r,o3r, b_buf[0][cur],b_buf[1][cur], sfdo_u, sfv0);
                                    omma_sf_16864_bt<0,0,0,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], o0r,o1r,o2r,o3r, b_buf[2][cur],b_buf[3][cur], sfdo_u, sfv0);
                                } else if (wp == 2) {
                                    omma_sf_16864_bt<0,0,0,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], o0r,o1r,o2r,o3r, b_buf[0][cur],b_buf[1][cur], sfdo_u, sfv1);
                                    omma_sf_16864_bt<0,0,0,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], o0r,o1r,o2r,o3r, b_buf[2][cur],b_buf[3][cur], sfdo_u, sfv1);
                                } else {
                                    omma_sf_16864_bt<0,0,0,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], o0r,o1r,o2r,o3r, b_buf[0][cur],b_buf[1][cur], sfdo_u, sfv1);
                                    omma_sf_16864_bt<0,0,0,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], o0r,o1r,o2r,o3r, b_buf[2][cur],b_buf[3][cur], sfdo_u, sfv1);
                                }
                            }
                        }

                        #pragma unroll
                        for (int wn = 0; wn < 8; ++wn) {
                            s_acc[0][wn] -= D_hi; s_acc[1][wn] -= D_hi;
                            s_acc[2][wn] -= D_lo; s_acc[3][wn] -= D_lo;
                        }
                        float gh0,gh1,gh2,gh3,gh4,gh5,gh6,gh7, gl0,gl1,gl2,gl3,gl4,gl5,gl6,gl7;
                        gather_2_of_4_pairs_by_nib_f32(s_acc[0][0],s_acc[1][0],s_acc[0][2],s_acc[1][2],s_acc[0][4],s_acc[1][4],s_acc[0][6],s_acc[1][6], nib_h0, gh0,gh1,gh2,gh3);
                        gather_2_of_4_pairs_by_nib_f32(s_acc[0][1],s_acc[1][1],s_acc[0][3],s_acc[1][3],s_acc[0][5],s_acc[1][5],s_acc[0][7],s_acc[1][7], nib_h1, gh4,gh5,gh6,gh7);
                        gather_2_of_4_pairs_by_nib_f32(s_acc[2][0],s_acc[3][0],s_acc[2][2],s_acc[3][2],s_acc[2][4],s_acc[3][4],s_acc[2][6],s_acc[3][6], nib_l0, gl0,gl1,gl2,gl3);
                        gather_2_of_4_pairs_by_nib_f32(s_acc[2][1],s_acc[3][1],s_acc[2][3],s_acc[3][3],s_acc[2][5],s_acc[3][5],s_acc[2][7],s_acc[3][7], nib_l1, gl4,gl5,gl6,gl7);

                        float dh0=ph0*gh0*sm_scale_pre, dh1=ph1*gh1*sm_scale_pre, dh2=ph2*gh2*sm_scale_pre, dh3=ph3*gh3*sm_scale_pre;
                        float dh4=ph4*gh4*sm_scale_pre, dh5=ph5*gh5*sm_scale_pre, dh6=ph6*gh6*sm_scale_pre, dh7=ph7*gh7*sm_scale_pre;
                        float dl0=pl0*gl0*sm_scale_pre, dl1=pl1*gl1*sm_scale_pre, dl2=pl2*gl2*sm_scale_pre, dl3=pl3*gl3*sm_scale_pre;
                        float dl4=pl4*gl4*sm_scale_pre, dl5=pl5*gl5*sm_scale_pre, dl6=pl6*gl6*sm_scale_pre, dl7=pl7*gl7*sm_scale_pre;
                        float inv_h, inv_l;
                        ue4m3_scale_from_amax(attn_bfly_max_1_f32(attn_amax8_f32(dh0,dh1,dh2,dh3,dh4,dh5,dh6,dh7)), sfb_h[half], inv_h);
                        ue4m3_scale_from_amax(attn_bfly_max_1_f32(attn_amax8_f32(dl0,dl1,dl2,dl3,dl4,dl5,dl6,dl7)), sfb_l[half], inv_l);
                        uint32_t sh = rng_kt ^ ((uint32_t)half * 0x517CC1B7u);
                        da_h[half] = cvt_f32x8_to_e2m1x8_sr_u32(dh0*inv_h,dh1*inv_h,dh2*inv_h,dh3*inv_h,dh4*inv_h,dh5*inv_h,dh6*inv_h,dh7*inv_h, sh);
                        da_l[half] = cvt_f32x8_to_e2m1x8_sr_u32(dl0*inv_l,dl1*inv_l,dl2*inv_l,dl3*inv_l,dl4*inv_l,dl5*inv_l,dl6*inv_l,dl7*inv_l, sh ^ 0x85EBCA6Bu);
                    }
                }

                if (any_active) {
                    uint32_t sh0_hi = __shfl_xor_sync(0xffffffffu, sfb_h[0], 2);
                    uint32_t sh1_hi = __shfl_xor_sync(0xffffffffu, sfb_h[1], 2);
                    uint32_t sl0_hi = __shfl_xor_sync(0xffffffffu, sfb_l[0], 2);
                    uint32_t sl1_hi = __shfl_xor_sync(0xffffffffu, sfb_l[1], 2);
                    uint32_t sf_h = sfb_h[0] | (sh0_hi << 8) | (sfb_h[1] << 16) | (sh1_hi << 24);
                    uint32_t sf_l = sfb_l[0] | (sl0_hi << 8) | (sfb_l[1] << 16) | (sl1_hi << 24);
                    uint32_t sfds_reg = (t0 == 0) ? sf_h : sf_l;
                    uint32_t ep_reg = transpose_4x4_bytes_quad(bh_a[0] | (bl_a[0] << 8) | (bh_a[1] << 16) | (bl_a[1] << 24), lt);
                    uint32_t sfkt[4];
                    #pragma unroll
                    for (int g32 = 0; g32 < 4; ++g32)
                        sfkt[g32] = ptx_lds_u32(sfkt_stg_s + static_cast<uint32_t>(g32 * 32 * 4));
                    uint32_t kt_sp_stg_s = kt_sp_s + static_cast<uint32_t>(buf * SKT_STG);
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], kt_sp_stg_s);
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        int cur = dn & 1, nxt = cur ^ 1;
                        if (dn + 1 < 16) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], kt_sp_stg_s + static_cast<uint32_t>((dn + 1) * 8 * 64));
                        uint32_t sfk_u = sfkt[dn >> 2];
                        if ((dn & 3) == 0)      omma_sf_sp_168128_bt<0,0,0,0>(dq_acc[0][dn],dq_acc[1][dn],dq_acc[2][dn],dq_acc[3][dn], da_h[0],da_l[0],da_h[1],da_l[1], b_buf[0][cur],b_buf[1][cur],b_buf[2][cur],b_buf[3][cur], ep_reg, sfds_reg, sfk_u);
                        else if ((dn & 3) == 1) omma_sf_sp_168128_bt<0,0,0,1>(dq_acc[0][dn],dq_acc[1][dn],dq_acc[2][dn],dq_acc[3][dn], da_h[0],da_l[0],da_h[1],da_l[1], b_buf[0][cur],b_buf[1][cur],b_buf[2][cur],b_buf[3][cur], ep_reg, sfds_reg, sfk_u);
                        else if ((dn & 3) == 2) omma_sf_sp_168128_bt<0,0,0,2>(dq_acc[0][dn],dq_acc[1][dn],dq_acc[2][dn],dq_acc[3][dn], da_h[0],da_l[0],da_h[1],da_l[1], b_buf[0][cur],b_buf[1][cur],b_buf[2][cur],b_buf[3][cur], ep_reg, sfds_reg, sfk_u);
                        else                    omma_sf_sp_168128_bt<0,0,0,3>(dq_acc[0][dn],dq_acc[1][dn],dq_acc[2][dn],dq_acc[3][dn], da_h[0],da_l[0],da_h[1],da_l[1], b_buf[0][cur],b_buf[1][cur],b_buf[2][cur],b_buf[3][cur], ep_reg, sfds_reg, sfk_u);
                    }
                }

            __syncwarp();
            if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + static_cast<uint32_t>(5 + buf) * 8u);
            if (++buf == N_STG) { buf = 0; c_par ^= 1; }
        }
    }

    float out_sc = (do_scale_pair != nullptr) ? (ATTN_PRESCALE_INV * do_scale_pair[1]) : ATTN_PRESCALE_INV;
    if (r_hi < T) {
        __nv_bfloat16* dst = dQ_out + ((int64_t)r_hi * H_q + hq) * D_k;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[0][dn] * out_sc, dq_acc[1][dn] * out_sc);
            else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[0][dn] * out_sc);
        }
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = dQ_out + ((int64_t)r_lo * H_q + hq) * D_k;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[2][dn] * out_sc, dq_acc[3][dn] * out_sc);
            else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[2][dn] * out_sc);
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_sp_bwd_dq_d128(
    const uint8_t* q, const uint8_t* sfq, const uint8_t* d_o, const uint8_t* sfdo,
    const uint8_t* k, const uint8_t* sfk, const uint8_t* v, const uint8_t* sfv,
    const uint8_t* kt, const uint8_t* sfkt, const float* lse, const float* delta,
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dq,
    int T, int Hq, int Hk, int Dk, int causal, int win, float scale, float cap,
    const float* do_scale_pair
) { attn_nvfp4_sp_bwd_dq_d128_impl(q,sfq,d_o,sfdo,k,sfk,v,sfv,kt,sfkt,lse,delta,ds,de,dq,T,Hq,Hk,Dk,causal,win,scale,cap,do_scale_pair); }
