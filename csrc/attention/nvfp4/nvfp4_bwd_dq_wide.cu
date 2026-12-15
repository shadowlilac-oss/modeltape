// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

template <int D_FP4, int TAIL_FP8, int D_V_PAD, int BK>
__device__ __forceinline__ void attn_nvfp4_bwd_dq_wide_impl(
    const uint8_t* __restrict__ Q_fp4,   const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ Q_fp8,   const uint8_t* __restrict__ SFQ8,
    const uint8_t* __restrict__ dO_fp4,  const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ K_fp4,   const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ K_fp8,   const uint8_t* __restrict__ SFK8,
    const uint8_t* __restrict__ V_fp4,   const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ KT_fp4,  const uint8_t* __restrict__ SFKT,
    const float*   __restrict__ LSE_log2,const float*   __restrict__ Delta,
    const int32_t* __restrict__ doc_start,const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    int T, int H_q, int H_k, int D_k,
    int causal, int window_size, float sm_scale, float softcap,
    const float* __restrict__ do_scale_pair
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 64, N_STG = 2;
    constexpr int D_QK_PAD = D_FP4 + TAIL_FP8;
    constexpr int K_ROW_B  = D_FP4 / 2;
    constexpr int V_ROW_B  = D_V_PAD / 2;
    constexpr int KT_ROW_B = BK / 2;            // 32 (BK=64) or 64 (BK=128)
    constexpr int SFK_B    = D_FP4 / 16;
    constexpr int SFV_B    = D_V_PAD / 16;
    constexpr int SFKT_B   = BK / 16;           // 4 or 8
    constexpr int N_FP4_W  = (D_FP4 / 64) / 2;
    constexpr int N_DV_W   = (D_V_PAD / 64) / 2;
    constexpr int DQ_WARP  = D_QK_PAD / 2;      // 96 (MLA) or 128 (D=256)
    constexpr int DQ_NT    = DQ_WARP / 8;       // 12 (MLA) or 16 (D=256)
    constexpr int N_KC     = BK / 64;           // 1 or 2
    constexpr int RED_WN   = (TAIL_FP8 > 0) ? 4 : 8;

    constexpr int SK_STG   = BK * K_ROW_B;
    constexpr int SV_STG   = BK * V_ROW_B;
    constexpr int SKT_STG  = D_QK_PAD * KT_ROW_B;
    constexpr int SFK_STG  = BK * SFK_B;
    constexpr int SFV_STG  = BK * SFV_B;
    constexpr int SFKT_STG = D_QK_PAD * SFKT_B;
    constexpr int SK8_STG  = (TAIL_FP8 > 0) ? (BK * TAIL_FP8) : 0;
    constexpr int SF8_STG  = (TAIL_FP8 > 0) ? (BK * 4) : 0;
    constexpr int KV_TX_B  = SK_STG + SV_STG + SKT_STG + SFK_STG + SFV_STG + SFKT_STG + SK8_STG + SF8_STG;
    constexpr int Q_TX_B   = BQ * K_ROW_B + BQ * V_ROW_B + BQ * SFK_B + BQ * SFV_B + ((TAIL_FP8 > 0) ? (BQ * TAIL_FP8 + BQ * 4) : 0);

    constexpr int OFF_SK    = 0;
    constexpr int OFF_SV    = OFF_SK    + N_STG * SK_STG;
    constexpr int OFF_SKT   = OFF_SV    + N_STG * SV_STG;
    constexpr int OFF_SSFK  = OFF_SKT   + N_STG * SKT_STG;
    constexpr int OFF_SSFV  = OFF_SSFK  + N_STG * SFK_STG;
    constexpr int OFF_SSFKT = OFF_SSFV  + N_STG * SFV_STG;
    constexpr int OFF_SK8   = OFF_SSFKT + N_STG * SFKT_STG;
    constexpr int OFF_SSFK8 = OFF_SK8   + N_STG * SK8_STG;
    constexpr int OFF_SRED  = OFF_SSFK8 + N_STG * SF8_STG;
    constexpr int OFF_MBAR  = OFF_SRED  + 4 * 2 * RED_WN * 32 * 16;

    // 2-stage TMA SMEM: 98,432 B (MLA192) / 88,192 B (D256) <= 99 KB!
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int32_t* sMeta = reinterpret_cast<int32_t*>(smem_raw + OFF_MBAR + 64);

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    if (tid == 0) {
        int n_qt_ = (T + BQ - 1) >> 6;
        int n_kt_ = (T + BK - 1) / BK;
        int bid_ = blockIdx.x, qt_rev_ = bid_ / H_q, hq_ = bid_ - qt_rev_ * H_q;
        int qt_ = causal ? (n_qt_ - 1 - qt_rev_) : qt_rev_;
        int hk_ = hq_ / (H_q / H_k);
        int q0_ = qt_ * BQ;
        int k_min_cta = 0, k_max_cta = T;
        if (causal) { int ql = q0_ + BQ; if (ql < k_max_cta) k_max_cta = ql; }
        if (window_size > 0) { int wm_b = q0_ - window_size + 1; if (wm_b > k_min_cta) k_min_cta = wm_b; }
        if (doc_start != nullptr) {
            int ds0 = doc_start[q0_ < T ? q0_ : (T - 1)];
            int de1 = doc_end[(q0_ + BQ - 1 < T) ? (q0_ + BQ - 1) : (T - 1)];
            if (ds0 > k_min_cta) k_min_cta = ds0;
            if (de1 < k_max_cta) k_max_cta = de1;
        }
        int kt_s = k_min_cta / BK, kt_e = (k_max_cta + BK - 1) / BK;
        if (kt_s < 0) kt_s = 0;
        if (kt_e > n_kt_) kt_e = n_kt_;
        sMeta[0] = qt_; sMeta[1] = hq_; sMeta[2] = hk_;
        sMeta[3] = kt_s; sMeta[4] = kt_e; sMeta[5] = n_qt_; sMeta[6] = n_kt_;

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
        if (wid == 8 && lane == 0) {
            int kt_start = sMeta[3], kt_end = sMeta[4];
            if (kt_start < kt_end) {
                int qt = sMeta[0], hq = sMeta[1], hk = sMeta[2], n_qt = sMeta[5], n_kt = sMeta[6];
                uint64_t pol = ptx_createpolicy_l2_evict_last();
                int64_t qid = (int64_t)hq * n_qt + qt;
                uint32_t mb0 = sbase + OFF_MBAR;
                ptx_mbar_arrive_expect_tx_release_cta(mb0, Q_TX_B);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK,   Q_fp4  + qid * (BQ * K_ROW_B), BQ * K_ROW_B, mb0, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV,   dO_fp4 + qid * (BQ * V_ROW_B), BQ * V_ROW_B, mb0, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFK, SFQ    + qid * (BQ * SFK_B),   BQ * SFK_B,   mb0, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFV, SFdO   + qid * (BQ * SFV_B),   BQ * SFV_B,   mb0, pol);
                if constexpr (TAIL_FP8 > 0) {
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK8,   Q_fp8 + qid * (BQ * TAIL_FP8), BQ * TAIL_FP8, mb0, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFK8, SFQ8  + qid * (BQ * 4),        BQ * 4,        mb0, pol);
                }
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, 0u);

                int64_t kv_head_base = (int64_t)hk * n_kt;
                int p_st = 0, p_epar = 0;
                int n_iters = kt_end - kt_start;
                for (int it = 0; it < n_iters; ++it) {
                    if (it >= N_STG) ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(4 + p_st) * 8u, static_cast<uint32_t>(p_epar));
                    int64_t kvid = kv_head_base + (kt_start + it);
                    uint32_t mb_f = sbase + OFF_MBAR + static_cast<uint32_t>(2 + p_st) * 8u;
                    ptx_mbar_arrive_expect_tx_release_cta(mb_f, KV_TX_B);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK    + p_st * SK_STG,   K_fp4  + kvid * SK_STG,   SK_STG,   mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV    + p_st * SV_STG,   V_fp4  + kvid * SV_STG,   SV_STG,   mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SKT   + p_st * SKT_STG,  KT_fp4 + kvid * SKT_STG,  SKT_STG,  mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFK  + p_st * SFK_STG,  SFK    + kvid * SFK_STG,  SFK_STG,  mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFV  + p_st * SFV_STG,  SFV    + kvid * SFV_STG,  SFV_STG,  mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFKT + p_st * SFKT_STG, SFKT   + kvid * SFKT_STG, SFKT_STG, mb_f, pol);
                    if constexpr (TAIL_FP8 > 0) {
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK8   + p_st * SK8_STG, K_fp8 + kvid * SK8_STG, SK8_STG, mb_f, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFK8 + p_st * SF8_STG, SFK8  + kvid * SF8_STG, SF8_STG, mb_f, pol);
                    }
                    if (++p_st == N_STG) { p_st = 0; if (it >= N_STG) p_epar ^= 1; }
                }
            }
        }
        return;
    }

    // ==================== WARP 0..7: COOPERATIVE (wm=4, wd=2) COMPUTE ====================
    ptx_setmaxnreg_inc<232>();
    int bid = blockIdx.x;
    int qt = sMeta[0], hq = sMeta[1], kt_start = sMeta[3], kt_end = sMeta[4];
    int q0 = qt * BQ;
    int wm = wid >> 1, wd = wid & 1;
    int g = lane >> 2, lt = lane & 3, t0 = lane & 1;
    int q_row_off = wm * 16;
    int r_hi = q0 + q_row_off + g, r_lo = r_hi + 8;

    float L_hi = (r_hi < T) ? LSE_log2[(int64_t)r_hi * H_q + hq] : 0.0f;
    float L_lo = (r_lo < T) ? LSE_log2[(int64_t)r_lo * H_q + hq] : 0.0f;
    float D_hi = (r_hi < T) ? Delta[(int64_t)r_hi * H_q + hq]    : 0.0f;
    float D_lo = (r_lo < T) ? Delta[(int64_t)r_lo * H_q + hq]    : 0.0f;

    bool cta_single_doc = (doc_start == nullptr) || (doc_start[q0 < T ? q0 : (T - 1)] == doc_start[(q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1)]);
    int cta_ds = (doc_start != nullptr) ? doc_start[q0 < T ? q0 : (T - 1)] : 0;
    int cta_de = (doc_end   != nullptr) ? doc_end[q0 < T ? q0 : (T - 1)]   : T;

    float dq_acc[4][DQ_NT];
    #pragma unroll
    for (int dn = 0; dn < DQ_NT; ++dn) { dq_acc[0][dn]=0; dq_acc[1][dn]=0; dq_acc[2][dn]=0; dq_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float sm_scale_pre  = sm_scale * 128.0f;
    bool has_softcap    = (softcap > 0.0f);
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    int dq_off = wd * DQ_WARP;
    uint32_t rng_w = (uint32_t)bid * 2654435761u ^ (uint32_t)tid * 2246822519u;

    auto reduce_s8_wd = [&](float (&arr)[4][8]) {
        float* sRed = reinterpret_cast<float*>(smem_raw + OFF_SRED);
        #pragma unroll
        for (int base = 0; base < 8; base += RED_WN) {
            #pragma unroll
            for (int k = 0; k < RED_WN; ++k) {
                *reinterpret_cast<float4*>(sRed + (((wm * 2 + wd) * RED_WN + k) * 32 + lane) * 4) =
                    make_float4(arr[0][base + k], arr[1][base + k], arr[2][base + k], arr[3][base + k]);
            }
            attn_bar_sync(wm + 1, 64);
            #pragma unroll
            for (int k = 0; k < RED_WN; ++k) {
                float4 p0 = *reinterpret_cast<const float4*>(sRed + (((wm * 2 + (wd ^ 1)) * RED_WN + k) * 32 + lane) * 4);
                arr[0][base + k] += p0.x; arr[1][base + k] += p0.y;
                arr[2][base + k] += p0.z; arr[3][base + k] += p0.w;
            }
            attn_bar_sync(wm + 1, 64);
        }
    };

    auto apply_mask = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= de) || (k_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };

    if (kt_start < kt_end) {
        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, 0u);
        uint32_t q_reg[4][N_FP4_W], do_reg[4][N_DV_W];
        uint32_t sfq_reg[N_FP4_W], sfdo_reg[N_DV_W];
        uint32_t q8_reg[4] = {0u,0u,0u,0u}, sfq8_reg = 0u;
        {
            int qlr = q_row_off + (lane & 15), qlc = ((lane >> 4) & 1) << 4;
            int sf_qr = q_row_off + g + 8 * t0;
            #pragma unroll
            for (int loc = 0; loc < N_FP4_W; ++loc) {
                int dk = loc * 2 + wd;
                ptx_ldmatrix_x4_saddr(q_reg[0][loc], q_reg[1][loc], q_reg[2][loc], q_reg[3][loc], sbase + OFF_SK + static_cast<uint32_t>(swz_strip64(qlr, dk * 32 + qlc, BQ)));
                sfq_reg[loc] = ptx_lds_u32(sbase + OFF_SSFK + static_cast<uint32_t>(sf_qr * SFK_B + dk * 4));
            }
            #pragma unroll
            for (int loc = 0; loc < N_DV_W; ++loc) {
                int dv = loc * 2 + wd;
                ptx_ldmatrix_x4_saddr(do_reg[0][loc], do_reg[1][loc], do_reg[2][loc], do_reg[3][loc], sbase + OFF_SV + static_cast<uint32_t>(swz_strip64(qlr, dv * 32 + qlc, BQ)));
                sfdo_reg[loc] = ptx_lds_u32(sbase + OFF_SSFV + static_cast<uint32_t>(sf_qr * SFV_B + dv * 4));
            }
            if constexpr (TAIL_FP8 > 0) {
                ptx_ldmatrix_x4_saddr(q8_reg[0], q8_reg[1], q8_reg[2], q8_reg[3], sbase + OFF_SK8 + static_cast<uint32_t>(swz_fp8<64>(qlr, wd * 32 + qlc)));
                sfq8_reg = ptx_lds_u32(sbase + OFF_SSFK8 + static_cast<uint32_t>(sf_qr * 4));
            }
        }
        __syncwarp();
        if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + 8u);

        uint32_t kv_swz_0    = static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
        uint32_t k8_base_s   = sbase + OFF_SK8   + static_cast<uint32_t>(swz_fp8<64>(b_lrow, wd * 32 + b_lcol));
        uint32_t kt_base_s   = sbase + OFF_SKT   + static_cast<uint32_t>(swz_fp8<KT_ROW_B>(dq_off + b_lrow, b_lcol));
        uint32_t sfk_base_s  = sbase + OFF_SSFK  + static_cast<uint32_t>((lt * 8 + g) * SFK_B);
        uint32_t sfv_base_s  = sbase + OFF_SSFV  + static_cast<uint32_t>((lt * 8 + g) * SFV_B);
        uint32_t sf8_base_s  = sbase + OFF_SSFK8 + static_cast<uint32_t>((lt * 8 + g) * 4);
        uint32_t sfkt_base_s = sbase + OFF_SSFKT + static_cast<uint32_t>((dq_off + lt * 8 + g) * SFKT_B);

        int buf = 0, c_par = 0;
        for (int kt = kt_start; kt < kt_end; ++kt) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par));

            int k0 = kt * BK, k1 = k0 + BK;
            bool is_full = cta_single_doc && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                        && (!causal || (k1 - 1) <= q0)
                        && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);
            uint32_t rng_kt = rng_w ^ ((uint32_t)kt * 0x9E3779B9u);

            uint32_t sk_stg_s   = sbase + OFF_SK + static_cast<uint32_t>(buf * SK_STG) + kv_swz_0;
            uint32_t sv_stg_s   = sbase + OFF_SV + static_cast<uint32_t>(buf * SV_STG) + kv_swz_0;
            uint32_t k8_stg_s   = k8_base_s   + static_cast<uint32_t>(buf * SK8_STG);
            uint32_t kt_stg_s   = kt_base_s   + static_cast<uint32_t>(buf * SKT_STG);
            uint32_t sfk_stg_s  = sfk_base_s  + static_cast<uint32_t>(buf * SFK_STG);
            uint32_t sfv_stg_s  = sfv_base_s  + static_cast<uint32_t>(buf * SFV_STG);
            uint32_t sf8_stg_s  = sf8_base_s  + static_cast<uint32_t>(buf * SF8_STG);
            uint32_t sfkt_stg_s = sfkt_base_s + static_cast<uint32_t>(buf * SFKT_STG);

            #pragma unroll
            for (int kc = 0; kc < N_KC; ++kc) {
                float s_acc[4][8];
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
                uint32_t kc_off_64 = static_cast<uint32_t>(kc * 64 * 64);
                uint32_t sfk_kc_s  = sfk_stg_s + static_cast<uint32_t>(kc * 64 * SFK_B);
                uint32_t b_buf[4][2];
                #pragma unroll
                for (int loc = 0; loc < N_FP4_W; ++loc) {
                    int dk = loc * 2 + wd;
                    uint32_t q0r=q_reg[0][loc], q1r=q_reg[1][loc], q2r=q_reg[2][loc], q3r=q_reg[3][loc], sfq_u=sfq_reg[loc];
                    uint32_t sfk0 = ptx_lds_u32(sfk_kc_s + static_cast<uint32_t>(dk * 4));
                    uint32_t sfk1 = ptx_lds_u32(sfk_kc_s + static_cast<uint32_t>(32 * SFK_B + dk * 4));
                    uint32_t k_dk_s = (sk_stg_s + static_cast<uint32_t>((dk >> 1) * (BK * 64)) + kc_off_64) ^ static_cast<uint32_t>((dk & 1) * 32);
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], k_dk_s);
                    #pragma unroll
                    for (int wp = 0; wp < 4; ++wp) {
                        int cur = wp & 1, nxt = cur ^ 1;
                        if (wp + 1 < 4) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], k_dk_s + static_cast<uint32_t>((wp + 1) * 16 * 64));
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
                if constexpr (TAIL_FP8 > 0) {
                    uint32_t sfk8_0 = ptx_lds_u32(sf8_stg_s + static_cast<uint32_t>(kc * 64 * 4));
                    uint32_t sfk8_1 = ptx_lds_u32(sf8_stg_s + static_cast<uint32_t>((kc * 64 + 32) * 4));
                    uint32_t k8_kc_s = k8_stg_s + kc_off_64;
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], k8_kc_s);
                    #pragma unroll
                    for (int wp = 0; wp < 4; ++wp) {
                        int cur = wp & 1, nxt = cur ^ 1;
                        if (wp + 1 < 4) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], k8_kc_s + static_cast<uint32_t>((wp + 1) * 16 * 64));
                        if (wd == 0) {
                            if (wp == 0) { qmma_sf_16832_bt<0,0,0,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_0); qmma_sf_16832_bt<0,0,0,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_0); }
                            else if (wp == 1) { qmma_sf_16832_bt<0,0,0,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_0); qmma_sf_16832_bt<0,0,0,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_0); }
                            else if (wp == 2) { qmma_sf_16832_bt<0,0,0,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_1); qmma_sf_16832_bt<0,0,0,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_1); }
                            else { qmma_sf_16832_bt<0,0,0,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_1); qmma_sf_16832_bt<0,0,0,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_1); }
                        } else {
                            if (wp == 0) { qmma_sf_16832_bt<1,0,1,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_0); qmma_sf_16832_bt<1,0,1,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_0); }
                            else if (wp == 1) { qmma_sf_16832_bt<1,0,1,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_0); qmma_sf_16832_bt<1,0,1,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_0); }
                            else if (wp == 2) { qmma_sf_16832_bt<1,0,1,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_1); qmma_sf_16832_bt<1,0,1,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_1); }
                            else { qmma_sf_16832_bt<1,0,1,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_1); qmma_sf_16832_bt<1,0,1,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_1); }
                        }
                    }
                }
                reduce_s8_wd(s_acc);

                uint32_t p_f16[2][8];
                float tmax_hi = -1e30f, tmax_lo = -1e30f;
                if (is_full && !has_softcap) {
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) {
                        float s0=s_acc[0][wn]*sm_scale_log2, s1=s_acc[1][wn]*sm_scale_log2;
                        float s2=s_acc[2][wn]*sm_scale_log2, s3=s_acc[3][wn]*sm_scale_log2;
                        tmax_hi = fmaxf(tmax_hi, fmaxf(s0, s1)); tmax_lo = fmaxf(tmax_lo, fmaxf(s2, s3));
                        p_f16[0][wn] = pack_f32x2_to_f16x2_u32(fast_ex2_f32(s0 - L_hi), fast_ex2_f32(s1 - L_hi));
                        p_f16[1][wn] = pack_f32x2_to_f16x2_u32(fast_ex2_f32(s2 - L_lo), fast_ex2_f32(s3 - L_lo));
                    }
                } else {
                    int ds_h = 0, de_h = T, ds_l = 0, de_l = T;
                    if (!is_full && doc_start != nullptr) {
                        ds_h = (r_hi < T) ? doc_start[r_hi] : 0; de_h = (r_hi < T) ? doc_end[r_hi] : T;
                        ds_l = (r_lo < T) ? doc_start[r_lo] : 0; de_l = (r_lo < T) ? doc_end[r_lo] : T;
                    }
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) {
                        float s0, s1, s2, s3, cd0=1.0f, cd1=1.0f, cd2=1.0f, cd3=1.0f;
                        if (has_softcap) {
                            float sc_inv = sm_scale * attn_rcp_f32(softcap);
                            float cap_l2 = softcap * LOG2E_F;
                            float th0=fast_tanh_f32(s_acc[0][wn]*sc_inv), th1=fast_tanh_f32(s_acc[1][wn]*sc_inv);
                            float th2=fast_tanh_f32(s_acc[2][wn]*sc_inv), th3=fast_tanh_f32(s_acc[3][wn]*sc_inv);
                            s0=cap_l2*th0; s1=cap_l2*th1; s2=cap_l2*th2; s3=cap_l2*th3;
                            cd0=1.0f-th0*th0; cd1=1.0f-th1*th1; cd2=1.0f-th2*th2; cd3=1.0f-th3*th3;
                        } else {
                            s0=s_acc[0][wn]*sm_scale_log2; s1=s_acc[1][wn]*sm_scale_log2; s2=s_acc[2][wn]*sm_scale_log2; s3=s_acc[3][wn]*sm_scale_log2;
                        }
                        if (!is_full) {
                            int kc0 = k0 + kc * 64 + wn * 8 + (lt << 1);
                            s0 = apply_mask(s0, r_hi, kc0, ds_h, de_h); s1 = apply_mask(s1, r_hi, kc0+1, ds_h, de_h);
                            s2 = apply_mask(s2, r_lo, kc0, ds_l, de_l); s3 = apply_mask(s3, r_lo, kc0+1, ds_l, de_l);
                        }
                        tmax_hi = fmaxf(tmax_hi, fmaxf(s0, s1)); tmax_lo = fmaxf(tmax_lo, fmaxf(s2, s3));
                        p_f16[0][wn] = pack_f32x2_to_f16x2_u32(fast_ex2_f32(s0 - L_hi) * cd0, fast_ex2_f32(s1 - L_hi) * cd1);
                        p_f16[1][wn] = pack_f32x2_to_f16x2_u32(fast_ex2_f32(s2 - L_lo) * cd2, fast_ex2_f32(s3 - L_lo) * cd3);
                    }
                }
                tmax_hi = attn_quad_max_f32(tmax_hi); tmax_lo = attn_quad_max_f32(tmax_lo);
                if (!__all_sync(0xffffffffu, ((tmax_hi - L_hi) < -13.0f) && ((tmax_lo - L_lo) < -13.0f))) {
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
                    uint32_t sfv_kc_s = sfv_stg_s + static_cast<uint32_t>(kc * 64 * SFV_B);
                    #pragma unroll
                    for (int loc = 0; loc < N_DV_W; ++loc) {
                        int dv = loc * 2 + wd;
                        uint32_t o0r=do_reg[0][loc], o1r=do_reg[1][loc], o2r=do_reg[2][loc], o3r=do_reg[3][loc], sfdo_u=sfdo_reg[loc];
                        uint32_t sfv0 = ptx_lds_u32(sfv_kc_s + static_cast<uint32_t>(dv * 4));
                        uint32_t sfv1 = ptx_lds_u32(sfv_kc_s + static_cast<uint32_t>(32 * SFV_B + dv * 4));
                        uint32_t v_dv_s = (sv_stg_s + static_cast<uint32_t>((dv >> 1) * (BK * 64)) + kc_off_64) ^ static_cast<uint32_t>((dv & 1) * 32);
                        ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], v_dv_s);
                        #pragma unroll
                        for (int wp = 0; wp < 4; ++wp) {
                            int cur = wp & 1, nxt = cur ^ 1;
                            if (wp + 1 < 4) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], v_dv_s + static_cast<uint32_t>((wp + 1) * 16 * 64));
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
                    reduce_s8_wd(s_acc);

                    uint32_t sf_hi_p = 0u, sf_lo_p = 0u;
                    #pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        int w0 = blk * 2, w1 = w0 + 1;
                        {
                            float ph0, ph1, ph2, ph3;
                            unpack_f16x2_to_f32x2(p_f16[0][w0], ph0, ph1); unpack_f16x2_to_f32x2(p_f16[0][w1], ph2, ph3);
                            float dh0 = ph0*(s_acc[0][w0]-D_hi)*sm_scale_pre, dh1 = ph1*(s_acc[1][w0]-D_hi)*sm_scale_pre;
                            float dh2 = ph2*(s_acc[0][w1]-D_hi)*sm_scale_pre, dh3 = ph3*(s_acc[1][w1]-D_hi)*sm_scale_pre;
                            uint32_t sbh; float inv_h;
                            ue4m3_scale_from_amax(attn_quad_max_f32(attn_amax4_f32(dh0, dh1, dh2, dh3)), sbh, inv_h);
                            sf_hi_p |= (sbh << (blk * 8));
                            s_acc[0][w0]=dh0*inv_h; s_acc[1][w0]=dh1*inv_h; s_acc[0][w1]=dh2*inv_h; s_acc[1][w1]=dh3*inv_h;
                        }
                        {
                            float pl0, pl1, pl2, pl3;
                            unpack_f16x2_to_f32x2(p_f16[1][w0], pl0, pl1); unpack_f16x2_to_f32x2(p_f16[1][w1], pl2, pl3);
                            float dl0 = pl0*(s_acc[2][w0]-D_lo)*sm_scale_pre, dl1 = pl1*(s_acc[3][w0]-D_lo)*sm_scale_pre;
                            float dl2 = pl2*(s_acc[2][w1]-D_lo)*sm_scale_pre, dl3 = pl3*(s_acc[3][w1]-D_lo)*sm_scale_pre;
                            uint32_t sbl; float inv_l;
                            ue4m3_scale_from_amax(attn_quad_max_f32(attn_amax4_f32(dl0, dl1, dl2, dl3)), sbl, inv_l);
                            sf_lo_p |= (sbl << (blk * 8));
                            s_acc[2][w0]=dl0*inv_l; s_acc[3][w0]=dl1*inv_l; s_acc[2][w1]=dl2*inv_l; s_acc[3][w1]=dl3*inv_l;
                        }
                    }
                    uint32_t seed_k = rng_kt ^ ((uint32_t)kc * 0x517CC1B7u);
                    uint32_t da0 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(s_acc[0][0],s_acc[1][0],s_acc[0][1],s_acc[1][1],s_acc[0][2],s_acc[1][2],s_acc[0][3],s_acc[1][3], seed_k), lt);
                    uint32_t da1 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(s_acc[2][0],s_acc[3][0],s_acc[2][1],s_acc[3][1],s_acc[2][2],s_acc[3][2],s_acc[2][3],s_acc[3][3], seed_k ^ 0x517CC1B7u), lt);
                    uint32_t da2 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(s_acc[0][4],s_acc[1][4],s_acc[0][5],s_acc[1][5],s_acc[0][6],s_acc[1][6],s_acc[0][7],s_acc[1][7], seed_k ^ 0x85EBCA6Bu), lt);
                    uint32_t da3 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(s_acc[2][4],s_acc[3][4],s_acc[2][5],s_acc[3][5],s_acc[2][6],s_acc[3][6],s_acc[2][7],s_acc[3][7], seed_k ^ 0xC2B2AE35u), lt);
                    uint32_t sfds_reg = (t0 == 0) ? sf_hi_p : sf_lo_p;

                    uint32_t kt_kc_s = (kc == 0) ? kt_stg_s : (kt_stg_s ^ 32u);
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], kt_kc_s);
                    uint32_t sfk_u = 0u;
                    #pragma unroll
                    for (int dp = 0; dp < DQ_NT / 2; ++dp) {
                        int cur = dp & 1, nxt = cur ^ 1;
                        if (dp + 1 < DQ_NT / 2) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], kt_kc_s + static_cast<uint32_t>((dp + 1) * 16 * KT_ROW_B));
                        int d0 = dp * 2, d1 = d0 + 1;
                        if ((dp & 1) == 0) {
                            sfk_u = ptx_lds_u32(sfkt_stg_s + static_cast<uint32_t>((dp >> 1) * 32 * SFKT_B + kc * 4));
                            omma_sf_16864_bt<0,0,0,0>(dq_acc[0][d0],dq_acc[1][d0],dq_acc[2][d0],dq_acc[3][d0], da0,da1,da2,da3, b_buf[0][cur],b_buf[1][cur], sfds_reg, sfk_u);
                            omma_sf_16864_bt<0,0,0,1>(dq_acc[0][d1],dq_acc[1][d1],dq_acc[2][d1],dq_acc[3][d1], da0,da1,da2,da3, b_buf[2][cur],b_buf[3][cur], sfds_reg, sfk_u);
                        } else {
                            omma_sf_16864_bt<0,0,0,2>(dq_acc[0][d0],dq_acc[1][d0],dq_acc[2][d0],dq_acc[3][d0], da0,da1,da2,da3, b_buf[0][cur],b_buf[1][cur], sfds_reg, sfk_u);
                            omma_sf_16864_bt<0,0,0,3>(dq_acc[0][d1],dq_acc[1][d1],dq_acc[2][d1],dq_acc[3][d1], da0,da1,da2,da3, b_buf[2][cur],b_buf[3][cur], sfds_reg, sfk_u);
                        }
                    }
                }
            }

            __syncwarp();
            if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + static_cast<uint32_t>(4 + buf) * 8u);
            if (++buf == N_STG) { buf = 0; c_par ^= 1; }
        }
    }

    float out_sc = (do_scale_pair != nullptr) ? (ATTN_PRESCALE_INV * do_scale_pair[1]) : ATTN_PRESCALE_INV;
    if (r_hi < T) {
        __nv_bfloat16* dst = dQ_out + ((int64_t)r_hi * H_q + hq) * D_k;
        #pragma unroll
        for (int dn = 0; dn < DQ_NT; ++dn) {
            int col = dq_off + dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[0][dn] * out_sc, dq_acc[1][dn] * out_sc);
            else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[0][dn] * out_sc);
        }
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = dQ_out + ((int64_t)r_lo * H_q + hq) * D_k;
        #pragma unroll
        for (int dn = 0; dn < DQ_NT; ++dn) {
            int col = dq_off + dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[2][dn] * out_sc, dq_acc[3][dn] * out_sc);
            else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[2][dn] * out_sc);
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_bwd_dq_mla192(
    const uint8_t* q, const uint8_t* sfq, const uint8_t* q8, const uint8_t* sfq8,
    const uint8_t* d_o, const uint8_t* sfdo, const uint8_t* k, const uint8_t* sfk,
    const uint8_t* k8, const uint8_t* sfk8, const uint8_t* v, const uint8_t* sfv,
    const uint8_t* kt, const uint8_t* sfkt, const float* lse, const float* delta,
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dq,
    int T, int Hq, int Hk, int Dk, int causal, int win, float scale, float cap,
    const float* do_scale_pair
) { attn_nvfp4_bwd_dq_wide_impl<128, 64, 128, 128>(q,sfq,q8,sfq8,d_o,sfdo,k,sfk,k8,sfk8,v,sfv,kt,sfkt,lse,delta,ds,de,dq,T,Hq,Hk,Dk,causal,win,scale,cap,do_scale_pair); }

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_bwd_dq_d256(
    const uint8_t* q, const uint8_t* sfq, const uint8_t* q8, const uint8_t* sfq8,
    const uint8_t* d_o, const uint8_t* sfdo, const uint8_t* k, const uint8_t* sfk,
    const uint8_t* k8, const uint8_t* sfk8, const uint8_t* v, const uint8_t* sfv,
    const uint8_t* kt, const uint8_t* sfkt, const float* lse, const float* delta,
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dq,
    int T, int Hq, int Hk, int Dk, int causal, int win, float scale, float cap,
    const float* do_scale_pair
) { attn_nvfp4_bwd_dq_wide_impl<256, 0, 256, 64>(q,sfq,q8,sfq8,d_o,sfdo,k,sfk,k8,sfk8,v,sfv,kt,sfkt,lse,delta,ds,de,dq,T,Hq,Hk,Dk,causal,win,scale,cap,do_scale_pair); }
