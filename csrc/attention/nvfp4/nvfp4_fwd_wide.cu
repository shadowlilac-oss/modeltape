// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

template <int D_FP4, int TAIL_FP8, int D_V_PAD>
__device__ __forceinline__ void attn_nvfp4_fwd_wide_impl(
    const uint8_t* __restrict__ Q_fp4,       // [H_q * n_qt * 64, D_FP4/2]
    const uint8_t* __restrict__ SFQ,         // [H_q * n_qt * 64, D_FP4/16]
    const uint8_t* __restrict__ Q_fp8,       // optional [H_q * n_qt * 64, TAIL_FP8]
    const uint8_t* __restrict__ SFQ8,        // optional [H_q * n_qt * 64, 4]
    const uint8_t* __restrict__ K_fp4,       // [H_k * n_kt * 128, D_FP4/2]
    const uint8_t* __restrict__ SFK,         // [H_k * n_kt * 128, D_FP4/16]
    const uint8_t* __restrict__ K_fp8,       // optional [H_k * n_kt * 128, TAIL_FP8]
    const uint8_t* __restrict__ SFK8,        // optional [H_k * n_kt * 128, 4]
    const uint8_t* __restrict__ VT_fp4,      // [H_k * n_kt * D_V_PAD, 64]
    const uint8_t* __restrict__ SFVT,        // [H_k * n_kt * D_V_PAD, 8]
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ LSE_log2,
    int T, int H_q, int H_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 64, BK = 128, N_STG = 2;
    constexpr int K_ROW_B = D_FP4 / 2;         // 64 (MLA) or 128 (D=256)
    constexpr int SFK_B   = D_FP4 / 16;        // 8 (MLA) or 16 (D=256)
    constexpr int N_FP4_W = (D_FP4 / 64) / 2;  // 1 (MLA) or 2 (D=256) per D-warp
    constexpr int DV_WARP = D_V_PAD / 2;       // 64 (MLA) or 128 (D=256)
    constexpr int DV_NT   = DV_WARP / 8;       // 8 (MLA) or 16 (D=256)
    constexpr int SK_STG  = BK * K_ROW_B;
    constexpr int SVT_STG = D_V_PAD * 64;
    constexpr int SFK_STG = BK * SFK_B;
    constexpr int SFV_STG = D_V_PAD * 8;
    constexpr int SK8_STG = (TAIL_FP8 > 0) ? (BK * TAIL_FP8) : 0;
    constexpr int SF8_STG = (TAIL_FP8 > 0) ? (BK * 4) : 0;
    constexpr int KV_TX_B = SK_STG + SVT_STG + SFK_STG + SFV_STG + SK8_STG + SF8_STG;
    constexpr int Q_TX_B  = BQ * K_ROW_B + BQ * SFK_B + ((TAIL_FP8 > 0) ? (BQ * TAIL_FP8 + BQ * 4) : 0);
    constexpr int RED_WN  = (TAIL_FP8 > 0) ? 8 : 4;

    constexpr int OFF_SK    = 0;
    constexpr int OFF_SVT   = OFF_SK    + N_STG * SK_STG;
    constexpr int OFF_SSFK  = OFF_SVT   + N_STG * SVT_STG;
    constexpr int OFF_SSFVT = OFF_SSFK  + N_STG * SFK_STG;
    constexpr int OFF_SK8   = OFF_SSFVT + N_STG * SFV_STG;
    constexpr int OFF_SSFK8 = OFF_SK8   + N_STG * SK8_STG;
    constexpr int OFF_SRED  = OFF_SSFK8 + N_STG * SF8_STG;
    constexpr int OFF_MBAR  = OFF_SRED  + 4 * 2 * RED_WN * 32 * 16;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    uint64_t* mbars = reinterpret_cast<uint64_t*>(smem_raw + OFF_MBAR); // [0]=q_full, [1]=q_done, [2..3]=full, [4..5]=empty

    int tid  = threadIdx.x; // 0..383
    int wid  = tid >> 5;
    int lane = tid & 31;

    int n_qt = (T + BQ - 1) >> 6;
    int n_kt = (T + BK - 1) >> 7;

    int bid    = blockIdx.x;
    int qt_rev = bid / H_q;
    int hq     = bid - qt_rev * H_q;
    int qt     = causal ? (n_qt - 1 - qt_rev) : qt_rev;
    int hk     = hq / (H_q / H_k);
    int q0     = qt * BQ;

    int k_min_cta = 0, k_max_cta = T;
    if (causal) { int ql = q0 + BQ; if (ql < k_max_cta) k_max_cta = ql; }
    if (window_size > 0) { int wm_b = q0 - window_size + 1; if (wm_b > k_min_cta) k_min_cta = wm_b; }
    if (doc_start != nullptr) {
        int ds0 = doc_start[q0 < T ? q0 : (T - 1)];
        int ql_idx = (q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1);
        int de1 = doc_end[ql_idx];
        if (ds0 > k_min_cta) k_min_cta = ds0;
        if (de1 < k_max_cta) k_max_cta = de1;
    }
    int kt_start = k_min_cta >> 7;
    int kt_end   = (k_max_cta + BK - 1) >> 7;
    if (kt_start < 0) kt_start = 0;
    if (kt_end > n_kt) kt_end = n_kt;

    if (tid == 0) {
        attn_mbar_init(&mbars[0], 1);
        attn_mbar_init(&mbars[1], 8);
        #pragma unroll
        for (int s = 0; s < N_STG; ++s) {
            attn_mbar_init(&mbars[2 + s], 1);
            attn_mbar_init(&mbars[4 + s], 8);
        }
    }
    attn_mbar_fence();
    __syncthreads();

    // ==================== WARP 8..11: TMA 1D BULK PRODUCER WG ====================
    if (wid >= 8) {
        attn_setmaxnreg_dec<40>();
        if (wid == 8 && lane == 0 && kt_start < kt_end) {
            uint64_t pol = attn_l2_evict_last();
            int64_t q_tile_id = (int64_t)hq * n_qt + qt;
            attn_mbar_expect_tx(&mbars[0], Q_TX_B);
            attn_cp_bulk_g2s(smem_raw + OFF_SK,   Q_fp4 + q_tile_id * (BQ * K_ROW_B), BQ * K_ROW_B, &mbars[0], pol);
            attn_cp_bulk_g2s(smem_raw + OFF_SSFK, SFQ   + q_tile_id * (BQ * SFK_B),   BQ * SFK_B,   &mbars[0], pol);
            if constexpr (TAIL_FP8 > 0) {
                attn_cp_bulk_g2s(smem_raw + OFF_SK8,   Q_fp8 + q_tile_id * (BQ * TAIL_FP8), BQ * TAIL_FP8, &mbars[0], pol);
                attn_cp_bulk_g2s(smem_raw + OFF_SSFK8, SFQ8  + q_tile_id * (BQ * 4),        BQ * 4,        &mbars[0], pol);
            }
            attn_mbar_wait(&mbars[1], 0);

            int64_t kv_head_base = (int64_t)hk * n_kt;
            int p_st = 0, p_epar = 0;
            int n_iters = kt_end - kt_start;
            for (int it = 0; it < n_iters; ++it) {
                if (it >= N_STG) attn_mbar_wait(&mbars[4 + p_st], p_epar);
                int64_t kvid = kv_head_base + (kt_start + it);
                attn_mbar_expect_tx(&mbars[2 + p_st], KV_TX_B);
                attn_cp_bulk_g2s(smem_raw + OFF_SK    + p_st * SK_STG,  K_fp4  + kvid * SK_STG,  SK_STG,  &mbars[2 + p_st], pol);
                attn_cp_bulk_g2s(smem_raw + OFF_SVT   + p_st * SVT_STG, VT_fp4 + kvid * SVT_STG, SVT_STG, &mbars[2 + p_st], pol);
                attn_cp_bulk_g2s(smem_raw + OFF_SSFK  + p_st * SFK_STG, SFK    + kvid * SFK_STG, SFK_STG, &mbars[2 + p_st], pol);
                attn_cp_bulk_g2s(smem_raw + OFF_SSFVT + p_st * SFV_STG, SFVT   + kvid * SFV_STG, SFV_STG, &mbars[2 + p_st], pol);
                if constexpr (TAIL_FP8 > 0) {
                    attn_cp_bulk_g2s(smem_raw + OFF_SK8   + p_st * SK8_STG, K_fp8 + kvid * SK8_STG, SK8_STG, &mbars[2 + p_st], pol);
                    attn_cp_bulk_g2s(smem_raw + OFF_SSFK8 + p_st * SF8_STG, SFK8  + kvid * SF8_STG, SF8_STG, &mbars[2 + p_st], pol);
                }
                if (++p_st == N_STG) { p_st = 0; if (it >= N_STG) p_epar ^= 1; }
            }
        }
        return;
    }

    // ==================== WARP 0..7: COOPERATIVE (wm=4, wd=2) COMPUTE ====================
    attn_setmaxnreg_inc<232>();
    int wm   = wid >> 1;    // 0..3 (16 Q rows each -> BQ=64)
    int wd   = wid & 1;     // 0..1 (D split)
    int g    = lane >> 2;
    int lt   = lane & 3;
    int t0   = lane & 1;

    int q_row_off = wm * 16;
    int r_hi = q0 + q_row_off + g;
    int r_lo = r_hi + 8;

    int ds_hi = (doc_start != nullptr && r_hi < T) ? doc_start[r_hi] : 0;
    int de_hi = (doc_end   != nullptr && r_hi < T) ? doc_end[r_hi]   : T;
    int ds_lo = (doc_start != nullptr && r_lo < T) ? doc_start[r_lo] : 0;
    int de_lo = (doc_end   != nullptr && r_lo < T) ? doc_end[r_lo]   : T;

    bool cta_single_doc = (doc_start == nullptr) || (doc_start[q0 < T ? q0 : (T - 1)] == doc_start[(q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1)]);
    int cta_ds = (doc_start != nullptr) ? doc_start[q0 < T ? q0 : (T - 1)] : 0;
    int cta_de = (doc_end   != nullptr) ? doc_end[q0 < T ? q0 : (T - 1)]   : T;

    float m_hi = -1e30f, m_lo = -1e30f, l_hi = 0.0f, l_lo = 0.0f;
    if (sink != nullptr) {
        float sv = __bfloat162float(sink[hq]) * LOG2E_F;
        m_hi = sv; m_lo = sv; l_hi = 1.0f; l_lo = 1.0f;
    }

    float o_acc[4][DV_NT];
    #pragma unroll
    for (int dn = 0; dn < DV_NT; ++dn) { o_acc[0][dn]=0; o_acc[1][dn]=0; o_acc[2][dn]=0; o_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap   = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
    bool has_softcap    = (softcap > 0.0f);

    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    int dv_off = wd * DV_WARP;

    auto apply_mask = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= de) || (k_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };

    if (kt_start < kt_end) {
        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, 0u);
        uint32_t q_reg[4][N_FP4_W];
        uint32_t sfq_reg[N_FP4_W];
        uint32_t q8_reg[4] = {0u, 0u, 0u, 0u};
        uint32_t sfq8_reg  = 0u;
        {
            int qlr = q_row_off + (lane & 15);
            int qlc = ((lane >> 4) & 1) << 4;
            int sf_r = q_row_off + g + 8 * t0;
            #pragma unroll
            for (int loc = 0; loc < N_FP4_W; ++loc) {
                int dk = loc * 2 + wd;
                ptx_ldmatrix_x4_saddr(q_reg[0][loc], q_reg[1][loc], q_reg[2][loc], q_reg[3][loc],
                                      sbase + OFF_SK + static_cast<uint32_t>(swz_strip64(qlr, dk * 32 + qlc, BQ)));
                sfq_reg[loc] = ptx_lds_u32(sbase + OFF_SSFK + static_cast<uint32_t>(sf_r * SFK_B + dk * 4));
            }
            if constexpr (TAIL_FP8 > 0) {
                ptx_ldmatrix_x4_saddr(q8_reg[0], q8_reg[1], q8_reg[2], q8_reg[3],
                                      sbase + OFF_SK8 + static_cast<uint32_t>(swz_fp8<64>(qlr, wd * 32 + qlc)));
                sfq8_reg = ptx_lds_u32(sbase + OFF_SSFK8 + static_cast<uint32_t>(sf_r * 4));
            }
        }
        __syncwarp();
        if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + 8u);

        uint32_t k_swz_0    = static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
        uint32_t k8_base_s  = sbase + OFF_SK8   + static_cast<uint32_t>(swz_fp8<64>(b_lrow, wd * 32 + b_lcol));
        uint32_t vt_base_s  = sbase + OFF_SVT   + static_cast<uint32_t>(swz_fp8<64>(dv_off + b_lrow, b_lcol));
        uint32_t sfk_base_s = sbase + OFF_SSFK  + static_cast<uint32_t>((lt * 8 + g) * SFK_B);
        uint32_t sf8_base_s = sbase + OFF_SSFK8 + static_cast<uint32_t>((lt * 8 + g) * 4);
        uint32_t sfv_base_s = sbase + OFF_SSFVT + static_cast<uint32_t>((dv_off + lt * 8 + g) * 8);

        int buf = 0, c_par = 0;
        for (int kt = kt_start; kt < kt_end; ++kt) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par));

            int k0 = kt * BK, k1 = k0 + BK;
            bool is_full = cta_single_doc && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                        && (!causal || (k1 - 1) <= q0)
                        && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);

            uint32_t sk_stg_s  = sbase + OFF_SK + static_cast<uint32_t>(buf * SK_STG) + k_swz_0;
            uint32_t vt_stg_s  = vt_base_s  + static_cast<uint32_t>(buf * SVT_STG);
            uint32_t sfk_stg_s = sfk_base_s + static_cast<uint32_t>(buf * SFK_STG);
            uint32_t sfv_stg_s = sfv_base_s + static_cast<uint32_t>(buf * SFV_STG);
            uint32_t k8_stg_s  = k8_base_s  + static_cast<uint32_t>(buf * SK8_STG);
            uint32_t sf8_stg_s = sf8_base_s + static_cast<uint32_t>(buf * SF8_STG);

            #pragma unroll
            for (int kc = 0; kc < 2; ++kc) {
                float s_acc[4][8];
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }

                uint32_t kc_off_64 = static_cast<uint32_t>(kc * 64 * 64);
                uint32_t sfk_kc_s  = sfk_stg_s + static_cast<uint32_t>(kc * 64 * SFK_B);
                uint32_t b_buf[4][2];
                #pragma unroll
                for (int loc = 0; loc < N_FP4_W; ++loc) {
                    int dk = loc * 2 + wd;
                    uint32_t q0r = q_reg[0][loc], q1r = q_reg[1][loc], q2r = q_reg[2][loc], q3r = q_reg[3][loc];
                    uint32_t sfq_u = sfq_reg[loc];
                    uint32_t sfk0 = ptx_lds_u32(sfk_kc_s + static_cast<uint32_t>(dk * 4));
                    uint32_t sfk1 = ptx_lds_u32(sfk_kc_s + static_cast<uint32_t>(32 * SFK_B + dk * 4));
                    uint32_t k_dk_s = (sk_stg_s + static_cast<uint32_t>((dk >> 1) * (BK * 64)) + kc_off_64) ^ static_cast<uint32_t>((dk & 1) * 32);
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], k_dk_s);
                    #pragma unroll
                    for (int wp = 0; wp < 4; ++wp) {
                        int cur = wp & 1, nxt = cur ^ 1;
                        if (wp + 1 < 4) {
                            ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt],
                                                  k_dk_s + static_cast<uint32_t>((wp + 1) * 16 * 64));
                        }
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
                        if (wp + 1 < 4) {
                            ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt],
                                                  k8_kc_s + static_cast<uint32_t>((wp + 1) * 16 * 64));
                        }
                        if (wd == 0) {
                            if (wp == 0) {
                                qmma_sf_16832_bt<0,0,0,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_0);
                                qmma_sf_16832_bt<0,0,0,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_0);
                            } else if (wp == 1) {
                                qmma_sf_16832_bt<0,0,0,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_0);
                                qmma_sf_16832_bt<0,0,0,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_0);
                            } else if (wp == 2) {
                                qmma_sf_16832_bt<0,0,0,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_1);
                                qmma_sf_16832_bt<0,0,0,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_1);
                            } else {
                                qmma_sf_16832_bt<0,0,0,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_1);
                                qmma_sf_16832_bt<0,0,0,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_1);
                            }
                        } else {
                            if (wp == 0) {
                                qmma_sf_16832_bt<1,0,1,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_0);
                                qmma_sf_16832_bt<1,0,1,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_0);
                            } else if (wp == 1) {
                                qmma_sf_16832_bt<1,0,1,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_0);
                                qmma_sf_16832_bt<1,0,1,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_0);
                            } else if (wp == 2) {
                                qmma_sf_16832_bt<1,0,1,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_1);
                                qmma_sf_16832_bt<1,0,1,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_1);
                            } else {
                                qmma_sf_16832_bt<1,0,1,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[0][cur],b_buf[1][cur], sfq8_reg, sfk8_1);
                                qmma_sf_16832_bt<1,0,1,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q8_reg[0],q8_reg[1],q8_reg[2],q8_reg[3], b_buf[2][cur],b_buf[3][cur], sfq8_reg, sfk8_1);
                            }
                        }
                    }
                }

                // Batched cooperative 2-warp D-reduction via sRed (1 batch for MLA192 -> 2 barriers vs 8!)
                float* sRed = reinterpret_cast<float*>(smem_raw + OFF_SRED);
                #pragma unroll
                for (int blk_r = 0; blk_r < 8 / RED_WN; ++blk_r) {
                    int wbase = blk_r * RED_WN;
                    #pragma unroll
                    for (int j = 0; j < RED_WN; ++j) {
                        int w = wbase + j;
                        *reinterpret_cast<float4*>(sRed + (((wm * 2 + wd) * RED_WN + j) * 32 + lane) * 4) =
                            make_float4(s_acc[0][w], s_acc[1][w], s_acc[2][w], s_acc[3][w]);
                    }
                    attn_bar_sync(wm + 1, 64);
                    #pragma unroll
                    for (int j = 0; j < RED_WN; ++j) {
                        int w = wbase + j;
                        float4 p = *reinterpret_cast<const float4*>(sRed + (((wm * 2 + (wd ^ 1)) * RED_WN + j) * 32 + lane) * 4);
                        s_acc[0][w] += p.x; s_acc[1][w] += p.y; s_acc[2][w] += p.z; s_acc[3][w] += p.w;
                    }
                    attn_bar_sync(wm + 1, 64);
                }

                if (is_full && !has_softcap) {
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) {
                        s_acc[0][wn] *= sm_scale_log2; s_acc[1][wn] *= sm_scale_log2;
                        s_acc[2][wn] *= sm_scale_log2; s_acc[3][wn] *= sm_scale_log2;
                    }
                } else {
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) {
                        if (has_softcap) {
                            s_acc[0][wn] = softcap_log2 * fast_tanh_f32((s_acc[0][wn] * sm_scale) * inv_softcap);
                            s_acc[1][wn] = softcap_log2 * fast_tanh_f32((s_acc[1][wn] * sm_scale) * inv_softcap);
                            s_acc[2][wn] = softcap_log2 * fast_tanh_f32((s_acc[2][wn] * sm_scale) * inv_softcap);
                            s_acc[3][wn] = softcap_log2 * fast_tanh_f32((s_acc[3][wn] * sm_scale) * inv_softcap);
                        } else {
                            s_acc[0][wn] *= sm_scale_log2; s_acc[1][wn] *= sm_scale_log2;
                            s_acc[2][wn] *= sm_scale_log2; s_acc[3][wn] *= sm_scale_log2;
                        }
                        if (!is_full) {
                            int kc0 = k0 + kc * 64 + wn * 8 + (lt << 1);
                            int kc1 = kc0 + 1;
                            s_acc[0][wn] = apply_mask(s_acc[0][wn], r_hi, kc0, ds_hi, de_hi);
                            s_acc[1][wn] = apply_mask(s_acc[1][wn], r_hi, kc1, ds_hi, de_hi);
                            s_acc[2][wn] = apply_mask(s_acc[2][wn], r_lo, kc0, ds_lo, de_lo);
                            s_acc[3][wn] = apply_mask(s_acc[3][wn], r_lo, kc1, ds_lo, de_lo);
                        }
                    }
                }

                float bmax_hi[4], bmax_lo[4];
                float tmax_hi = -1e30f, tmax_lo = -1e30f;
                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    int w0 = blk * 2, w1 = w0 + 1;
                    float mh = attn_quad_max_f32(fmaxf(fmaxf(s_acc[0][w0], s_acc[1][w0]), fmaxf(s_acc[0][w1], s_acc[1][w1])));
                    float ml = attn_quad_max_f32(fmaxf(fmaxf(s_acc[2][w0], s_acc[3][w0]), fmaxf(s_acc[2][w1], s_acc[3][w1])));
                    bmax_hi[blk] = mh; bmax_lo[blk] = ml;
                    tmax_hi = fmaxf(tmax_hi, mh); tmax_lo = fmaxf(tmax_lo, ml);
                }

                float m_new_hi = fmaxf(m_hi, tmax_hi);
                float m_new_lo = fmaxf(m_lo, tmax_lo);
                bool dead = ((tmax_hi - m_new_hi) < -11.5f) && ((tmax_lo - m_new_lo) < -11.5f);
                if (!__all_sync(0xffffffffu, dead)) {
                    if (m_new_hi > m_hi) {
                        float ah = fast_ex2_f32(m_hi - m_new_hi); l_hi *= ah;
                        #pragma unroll
                        for (int dn = 0; dn < DV_NT; ++dn) { o_acc[0][dn] *= ah; o_acc[1][dn] *= ah; }
                        m_hi = m_new_hi;
                    }
                    if (m_new_lo > m_lo) {
                        float al = fast_ex2_f32(m_lo - m_new_lo); l_lo *= al;
                        #pragma unroll
                        for (int dn = 0; dn < DV_NT; ++dn) { o_acc[2][dn] *= al; o_acc[3][dn] *= al; }
                        m_lo = m_new_lo;
                    }
                    uint32_t sf_hi_p = 0u, sf_lo_p = 0u;
                    #pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        int w0 = blk * 2, w1 = w0 + 1;
                        float eh, p2h, el, p2l; uint32_t sbh, sbl; int act_h, act_l;
                        pow2_scale_for_p_block_ue4m3(bmax_hi[blk] - m_hi, eh, sbh, p2h, act_h);
                        pow2_scale_for_p_block_ue4m3(bmax_lo[blk] - m_lo, el, sbl, p2l, act_l);
                        sf_hi_p |= (sbh << (blk * 8));
                        sf_lo_p |= (sbl << (blk * 8));
                        float sh_off = act_h ? (m_hi + eh) : 1e20f;
                        float p0 = fast_ex2_f32(s_acc[0][w0] - sh_off), p1 = fast_ex2_f32(s_acc[1][w0] - sh_off);
                        float p2 = fast_ex2_f32(s_acc[0][w1] - sh_off), p3 = fast_ex2_f32(s_acc[1][w1] - sh_off);
                        s_acc[0][w0]=p0; s_acc[1][w0]=p1; s_acc[0][w1]=p2; s_acc[1][w1]=p3;
                        l_hi += attn_quad_sum_f32(p2h * ((p0 + p1) + (p2 + p3)));
                        float sl_off = act_l ? (m_lo + el) : 1e20f;
                        p0 = fast_ex2_f32(s_acc[2][w0] - sl_off); p1 = fast_ex2_f32(s_acc[3][w0] - sl_off);
                        p2 = fast_ex2_f32(s_acc[2][w1] - sl_off); p3 = fast_ex2_f32(s_acc[3][w1] - sl_off);
                        s_acc[2][w0]=p0; s_acc[3][w0]=p1; s_acc[2][w1]=p2; s_acc[3][w1]=p3;
                        l_lo += attn_quad_sum_f32(p2l * ((p0 + p1) + (p2 + p3)));
                    }
                    uint32_t pa0 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(s_acc[0][0],s_acc[1][0],s_acc[0][1],s_acc[1][1],s_acc[0][2],s_acc[1][2],s_acc[0][3],s_acc[1][3]), lt);
                    uint32_t pa1 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(s_acc[2][0],s_acc[3][0],s_acc[2][1],s_acc[3][1],s_acc[2][2],s_acc[3][2],s_acc[2][3],s_acc[3][3]), lt);
                    uint32_t pa2 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(s_acc[0][4],s_acc[1][4],s_acc[0][5],s_acc[1][5],s_acc[0][6],s_acc[1][6],s_acc[0][7],s_acc[1][7]), lt);
                    uint32_t pa3 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(s_acc[2][4],s_acc[3][4],s_acc[2][5],s_acc[3][5],s_acc[2][6],s_acc[3][6],s_acc[2][7],s_acc[3][7]), lt);
                    uint32_t sfp_reg = (t0 == 0) ? sf_hi_p : sf_lo_p;

                    constexpr int N_G32 = DV_NT / 4;
                    uint32_t sfvt[N_G32];
                    #pragma unroll
                    for (int g32 = 0; g32 < N_G32; ++g32)
                        sfvt[g32] = ptx_lds_u32(sfv_stg_s + static_cast<uint32_t>(g32 * 32 * 8 + kc * 4));
                    uint32_t vt_kc_s = (kc == 0) ? vt_stg_s : (vt_stg_s ^ 32u);
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], vt_kc_s);
                    #pragma unroll
                    for (int dp = 0; dp < DV_NT / 2; ++dp) {
                        int cur = dp & 1, nxt = cur ^ 1;
                        if (dp + 1 < DV_NT / 2) {
                            ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt],
                                                  vt_kc_s + static_cast<uint32_t>((dp + 1) * 16 * 64));
                        }
                        int d0 = dp * 2, d1 = d0 + 1;
                        uint32_t sfv_u = sfvt[dp >> 1];
                        if ((dp & 1) == 0) {
                            omma_sf_16864_bt<0,0,0,0>(o_acc[0][d0],o_acc[1][d0],o_acc[2][d0],o_acc[3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfv_u);
                            omma_sf_16864_bt<0,0,0,1>(o_acc[0][d1],o_acc[1][d1],o_acc[2][d1],o_acc[3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfv_u);
                        } else {
                            omma_sf_16864_bt<0,0,0,2>(o_acc[0][d0],o_acc[1][d0],o_acc[2][d0],o_acc[3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfv_u);
                            omma_sf_16864_bt<0,0,0,3>(o_acc[0][d1],o_acc[1][d1],o_acc[2][d1],o_acc[3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfv_u);
                        }
                    }
                }
            }

            __syncwarp();
            if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + static_cast<uint32_t>(4 + buf) * 8u);
            if (++buf == N_STG) { buf = 0; c_par ^= 1; }
        }
    }

    float inv_l_hi = (l_hi > 1e-20f) ? (attn_rcp_f32(l_hi) * ATTN_PRESCALE_INV) : 0.0f;
    float inv_l_lo = (l_lo > 1e-20f) ? (attn_rcp_f32(l_lo) * ATTN_PRESCALE_INV) : 0.0f;
    float lse_hi   = (l_hi > 1e-20f) ? (m_hi + attn_lg2_f32(l_hi)) : -1e30f;
    float lse_lo   = (l_lo > 1e-20f) ? (m_lo + attn_lg2_f32(l_lo)) : -1e30f;

    if (r_hi < T) {
        __nv_bfloat16* dst = O_out + ((int64_t)r_hi * H_q + hq) * D_v;
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            int col = dv_off + dn * 8 + lt * 2;
            if (col + 1 < D_v) {
                *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[0][dn] * inv_l_hi, o_acc[1][dn] * inv_l_hi);
            } else if (col < D_v) {
                dst[col] = __float2bfloat16(o_acc[0][dn] * inv_l_hi);
            }
        }
        if (wd == 0 && lt == 0) LSE_log2[(int64_t)r_hi * H_q + hq] = lse_hi;
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = O_out + ((int64_t)r_lo * H_q + hq) * D_v;
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            int col = dv_off + dn * 8 + lt * 2;
            if (col + 1 < D_v) {
                *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[2][dn] * inv_l_lo, o_acc[3][dn] * inv_l_lo);
            } else if (col < D_v) {
                dst[col] = __float2bfloat16(o_acc[2][dn] * inv_l_lo);
            }
        }
        if (wd == 0 && lt == 0) LSE_log2[(int64_t)r_lo * H_q + hq] = lse_lo;
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_fwd_mla192(
    const uint8_t* q, const uint8_t* sfq, const uint8_t* q8, const uint8_t* sfq8,
    const uint8_t* k, const uint8_t* sfk, const uint8_t* k8, const uint8_t* sfk8,
    const uint8_t* vt, const uint8_t* sfvt, const __nv_bfloat16* sink,
    const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse,
    int T, int Hq, int Hk, int Dv, int causal, int win, float scale, float cap
) { attn_nvfp4_fwd_wide_impl<128, 64, 128>(q,sfq,q8,sfq8,k,sfk,k8,sfk8,vt,sfvt,sink,ds,de,o,lse,T,Hq,Hk,Dv,causal,win,scale,cap); }

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_fwd_d256(
    const uint8_t* q, const uint8_t* sfq, const uint8_t* q8, const uint8_t* sfq8,
    const uint8_t* k, const uint8_t* sfk, const uint8_t* k8, const uint8_t* sfk8,
    const uint8_t* vt, const uint8_t* sfvt, const __nv_bfloat16* sink,
    const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse,
    int T, int Hq, int Hk, int Dv, int causal, int win, float scale, float cap
) { attn_nvfp4_fwd_wide_impl<256, 0, 256>(q,sfq,q8,sfq8,k,sfk,k8,sfk8,vt,sfvt,sink,ds,de,o,lse,T,Hq,Hk,Dv,causal,win,scale,cap); }
