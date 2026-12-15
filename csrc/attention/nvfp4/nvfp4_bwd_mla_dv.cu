// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// 5B-2b: Asymmetric MLA 192/128 Ultra-Fast Backward dV (BQ=64, BK=128, wm=8, wd=1, ZERO sRed, 3-stage TMA, 40.6 KB SMEM!)
extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_bwd_dv_mla192(
    const uint8_t* __restrict__ K_fp4,   const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ K_fp8,   const uint8_t* __restrict__ SFK8,
    const uint8_t* __restrict__ Q_fp4,   const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ Q_fp8,   const uint8_t* __restrict__ SFQ8,
    const uint8_t* __restrict__ dOT_fp4, const uint8_t* __restrict__ SFdOT,
    const float*   __restrict__ LSE_log2,
    const int32_t* __restrict__ doc_start,const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dV_out,
    int T, int H_q, int H_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap,
    const float* __restrict__ do_scale_pair
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 64, BK = 128, N_STG = 3;
    constexpr int SQ_STG    = BQ * 64;
    constexpr int SQ8_STG   = BQ * 64;
    constexpr int SDOT_STG  = 128 * 32;
    constexpr int SFQ_STG   = BQ * 8;
    constexpr int SF8_STG   = BQ * 4;
    constexpr int SFDOT_STG = 128 * 4;
    constexpr int SL_STG    = BQ * 4;
    constexpr int Q_TX_B    = SQ_STG + SQ8_STG + SDOT_STG + SFQ_STG + SF8_STG + SFDOT_STG;
    constexpr int K_TX_B    = BK * 64 + BK * 64 + BK * 8 + BK * 4;

    constexpr int OFF_SQ    = 0;
    constexpr int OFF_SQ8   = OFF_SQ    + N_STG * SQ_STG;
    constexpr int OFF_SDOT  = OFF_SQ8   + N_STG * SQ8_STG;
    constexpr int OFF_SFQ   = OFF_SDOT  + N_STG * SDOT_STG;
    constexpr int OFF_SFQ8  = OFF_SFQ   + N_STG * SFQ_STG;
    constexpr int OFF_SFDOT = OFF_SFQ8  + N_STG * SF8_STG;
    constexpr int OFF_SL    = OFF_SFDOT + N_STG * SFDOT_STG;
    constexpr int OFF_MBAR  = OFF_SL    + N_STG * SL_STG; // 41,472 + 128 = 41,600 B!

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint64_t* mbars = reinterpret_cast<uint64_t*>(smem_raw + OFF_MBAR); // [0]=k_full, [1]=k_done, [2..4]=full, [5..7]=empty

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int n_qt = (T + BQ - 1) >> 6, n_kt = (T + BK - 1) >> 7;
    int G = H_q / H_k;
    int bid = blockIdx.x, kt = bid / H_k, hk = bid - kt * H_k;
    int k0 = kt * BK;

    int q_min_cta = causal ? k0 : 0, q_max_cta = T;
    if (window_size > 0) { int wh = k0 + BK - 1 + window_size; if (wh < q_max_cta) q_max_cta = wh; }
    if (doc_start != nullptr) {
        int ds0 = doc_start[k0 < T ? k0 : (T - 1)];
        int de1 = doc_end[(k0 + BK - 1 < T) ? (k0 + BK - 1) : (T - 1)];
        if (ds0 > q_min_cta) q_min_cta = ds0;
        if (de1 < q_max_cta) q_max_cta = de1;
    }
    int qt_start = q_min_cta >> 6, qt_end = (q_max_cta + BQ - 1) >> 6;
    if (qt_start < 0) qt_start = 0;
    if (qt_end > n_qt) qt_end = n_qt;
    int n_qt_act = (qt_end > qt_start) ? (qt_end - qt_start) : 0;
    int total_steps = G * n_qt_act;

    if (tid == 0) {
        attn_mbar_init(&mbars[0], 1);
        attn_mbar_init(&mbars[1], 8);
        #pragma unroll
        for (int s = 0; s < N_STG; ++s) {
            attn_mbar_init(&mbars[2 + s], 1);
            attn_mbar_init(&mbars[5 + s], 8);
        }
    }
    attn_mbar_fence();
    __syncthreads();

    if (wid >= 8) {
        attn_setmaxnreg_dec<40>();
        if (wid == 8 && total_steps > 0) {
            uint64_t pol = attn_l2_evict_last();
            if (lane == 0) {
                int64_t kvid = (int64_t)hk * n_kt + kt;
                attn_mbar_expect_tx(&mbars[0], K_TX_B);
                attn_cp_bulk_g2s(smem_raw + OFF_SQ,   K_fp4 + kvid * (BK * 64), BK * 64, &mbars[0], pol);
                attn_cp_bulk_g2s(smem_raw + OFF_SQ8,  K_fp8 + kvid * (BK * 64), BK * 64, &mbars[0], pol);
                attn_cp_bulk_g2s(smem_raw + OFF_SFQ,  SFK   + kvid * (BK * 8),  BK * 8,  &mbars[0], pol);
                attn_cp_bulk_g2s(smem_raw + OFF_SFQ8, SFK8  + kvid * (BK * 4),  BK * 4,  &mbars[0], pol);
                attn_mbar_wait(&mbars[1], 0);
            }
            __syncwarp();
            int p_st = 0, p_epar = 0;
            for (int step = 0; step < total_steps; ++step) {
                if (step >= N_STG && lane == 0) attn_mbar_wait(&mbars[5 + p_st], p_epar);
                __syncwarp();
                int gi = step / n_qt_act, qt = qt_start + (step - gi * n_qt_act), hq = hk * G + gi;
                float* sL_p = reinterpret_cast<float*>(smem_raw + OFF_SL + p_st * SL_STG);
                #pragma unroll 1
                for (int u = 0; u < 2; ++u) {
                    int qr = lane + u * 32, q_tok = qt * BQ + qr;
                    sL_p[qr] = (q_tok < T) ? LSE_log2[(int64_t)q_tok * H_q + hq] : 1e30f;
                }
                __syncwarp();
                if (lane == 0) {
                    int64_t qid = (int64_t)hq * n_qt + qt;
                    attn_mbar_expect_tx(&mbars[2 + p_st], Q_TX_B);
                    attn_cp_bulk_g2s(smem_raw + OFF_SQ    + p_st * SQ_STG,    Q_fp4   + qid * SQ_STG,    SQ_STG,    &mbars[2 + p_st], pol);
                    attn_cp_bulk_g2s(smem_raw + OFF_SQ8   + p_st * SQ8_STG,   Q_fp8   + qid * SQ8_STG,   SQ8_STG,   &mbars[2 + p_st], pol);
                    attn_cp_bulk_g2s(smem_raw + OFF_SDOT  + p_st * SDOT_STG,  dOT_fp4 + qid * SDOT_STG,  SDOT_STG,  &mbars[2 + p_st], pol);
                    attn_cp_bulk_g2s(smem_raw + OFF_SFQ   + p_st * SFQ_STG,   SFQ     + qid * SFQ_STG,   SFQ_STG,   &mbars[2 + p_st], pol);
                    attn_cp_bulk_g2s(smem_raw + OFF_SFQ8  + p_st * SF8_STG,   SFQ8    + qid * SF8_STG,   SF8_STG,   &mbars[2 + p_st], pol);
                    attn_cp_bulk_g2s(smem_raw + OFF_SFDOT + p_st * SFDOT_STG, SFdOT   + qid * SFDOT_STG, SFDOT_STG, &mbars[2 + p_st], pol);
                }
                if (++p_st == N_STG) { p_st = 0; if (step >= N_STG) p_epar ^= 1; }
            }
        }
        return;
    }

    attn_setmaxnreg_inc<232>();
    int wg = wid >> 2;
    int g = lane >> 2, lt = lane & 3, t0 = lane & 1;
    int k_row_off = wid * 16;
    int rk_hi = k0 + k_row_off + g, rk_lo = rk_hi + 8;

    bool cta_single_doc = (doc_start == nullptr) || (doc_start[k0 < T ? k0 : (T - 1)] == doc_start[(k0 + BK - 1 < T) ? (k0 + BK - 1) : (T - 1)]);
    int cta_ds = (doc_start != nullptr) ? doc_start[k0 < T ? k0 : (T - 1)] : 0;
    int cta_de = (doc_end   != nullptr) ? doc_end[k0 < T ? k0 : (T - 1)]   : T;

    float dv_acc[4][16];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) { dv_acc[0][dn]=0; dv_acc[1][dn]=0; dv_acc[2][dn]=0; dv_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_softcap    = (softcap > 0.0f);
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;

    auto apply_mask_dkv = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= T) || (q_pos >= T) || (q_pos >= de) || (q_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };

    if (total_steps > 0) {
        uint32_t sbase = ptx_smem_u32(smem_raw);
        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, 0u);
        uint32_t k_reg[4][2], k8_reg[4][2];
        uint32_t sfk_reg[2], sfk8_reg;
        {
            int klr = k_row_off + (lane & 15), klc = ((lane >> 4) & 1) << 4;
            int sf_kr = k_row_off + g + 8 * t0;
            uint32_t k_s0  = sbase + OFF_SQ  + static_cast<uint32_t>(swz_fp8<64>(klr, klc));
            uint32_t k8_s0 = sbase + OFF_SQ8 + static_cast<uint32_t>(swz_fp8<64>(klr, klc));
            ptx_ldmatrix_x4_saddr(k_reg[0][0],  k_reg[1][0],  k_reg[2][0],  k_reg[3][0],  k_s0);
            ptx_ldmatrix_x4_saddr(k_reg[0][1],  k_reg[1][1],  k_reg[2][1],  k_reg[3][1],  k_s0 ^ 32u);
            ptx_ldmatrix_x4_saddr(k8_reg[0][0], k8_reg[1][0], k8_reg[2][0], k8_reg[3][0], k8_s0);
            ptx_ldmatrix_x4_saddr(k8_reg[0][1], k8_reg[1][1], k8_reg[2][1], k8_reg[3][1], k8_s0 ^ 32u);
            uint32_t sfk_s = sbase + OFF_SFQ + static_cast<uint32_t>(sf_kr * 8);
            sfk_reg[0] = ptx_lds_u32(sfk_s);
            sfk_reg[1] = ptx_lds_u32(sfk_s + 4u);
            sfk8_reg   = ptx_lds_u32(sbase + OFF_SFQ8 + static_cast<uint32_t>(sf_kr * 4));
        }
        __syncwarp();
        if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + 8u);

        uint32_t sq_base_s    = sbase + OFF_SQ    + static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
        uint32_t sq8_base_s   = sbase + OFF_SQ8   + static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
        uint32_t sdot_base_s  = sbase + OFF_SDOT  + static_cast<uint32_t>(swz_fp8<32>(b_lrow, b_lcol));
        uint32_t sfq_base_s   = sbase + OFF_SFQ   + static_cast<uint32_t>((lt * 8 + g) * 8);
        uint32_t sfq8_base_s  = sbase + OFF_SFQ8  + static_cast<uint32_t>((lt * 8 + g) * 4);
        uint32_t sfdot_base_s = sbase + OFF_SFDOT + static_cast<uint32_t>((lt * 8 + g) * 4);

        int buf = 0, c_par = 0;
        int qt = qt_start;
        for (int step = 0; step < total_steps; ++step) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par));
            int q0 = qt * BQ, q1 = q0 + BQ;
            bool is_full = cta_single_doc && (q0 >= cta_ds) && (q1 <= cta_de) && (q1 <= T) && (k0 + BK <= T)
                        && (!causal || q0 >= (k0 + BK - 1))
                        && (window_size <= 0 || ((q1 - 1) - window_size + 1) <= k0);

            uint32_t sq_stg_s    = sq_base_s    + static_cast<uint32_t>(buf * SQ_STG);
            uint32_t sq8_stg_s   = sq8_base_s   + static_cast<uint32_t>(buf * SQ8_STG);
            uint32_t sdot_stg_s  = sdot_base_s  + static_cast<uint32_t>(buf * SDOT_STG);
            uint32_t sfq_stg_s   = sfq_base_s   + static_cast<uint32_t>(buf * SFQ_STG);
            uint32_t sfq8_stg_s  = sfq8_base_s  + static_cast<uint32_t>(buf * SF8_STG);
            uint32_t sfdot_stg_s = sfdot_base_s + static_cast<uint32_t>(buf * SFDOT_STG);

            float st_acc[4][8];
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) { st_acc[0][wn]=0; st_acc[1][wn]=0; st_acc[2][wn]=0; st_acc[3][wn]=0; }
            uint32_t b_buf[4][2];
            #pragma unroll
            for (int dk = 0; dk < 2; ++dk) {
                uint32_t k0r=k_reg[0][dk], k1r=k_reg[1][dk], k2r=k_reg[2][dk], k3r=k_reg[3][dk], sfk_u=sfk_reg[dk];
                uint32_t sfq0 = ptx_lds_u32(sfq_stg_s + static_cast<uint32_t>(dk * 4));
                uint32_t sfq1 = ptx_lds_u32(sfq_stg_s + static_cast<uint32_t>(32 * 8 + dk * 4));
                uint32_t q_dk_s = (dk == 0) ? sq_stg_s : (sq_stg_s ^ 32u);
                ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], q_dk_s);
                #pragma unroll
                for (int wp = 0; wp < 4; ++wp) {
                    int cur = wp & 1, nxt = cur ^ 1;
                    if (wp + 1 < 4) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], q_dk_s + static_cast<uint32_t>((wp + 1) * 16 * 64));
                    if (wp == 0) { omma_sf_16864_bt<0,0,0,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk_u, sfq0); omma_sf_16864_bt<0,0,0,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk_u, sfq0); }
                    else if (wp == 1) { omma_sf_16864_bt<0,0,0,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk_u, sfq0); omma_sf_16864_bt<0,0,0,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk_u, sfq0); }
                    else if (wp == 2) { omma_sf_16864_bt<0,0,0,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk_u, sfq1); omma_sf_16864_bt<0,0,0,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk_u, sfq1); }
                    else { omma_sf_16864_bt<0,0,0,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk_u, sfq1); omma_sf_16864_bt<0,0,0,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk_u, sfq1); }
                }
            }
            {
                uint32_t sfq8_0 = ptx_lds_u32(sfq8_stg_s);
                uint32_t sfq8_1 = ptx_lds_u32(sfq8_stg_s + 32u * 4u);
                #pragma unroll
                for (int dk8 = 0; dk8 < 2; ++dk8) {
                    uint32_t q8_dk_s = (dk8 == 0) ? sq8_stg_s : (sq8_stg_s ^ 32u);
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], q8_dk_s);
                    #pragma unroll
                    for (int wp = 0; wp < 4; ++wp) {
                        int cur = wp & 1, nxt = cur ^ 1;
                        if (wp + 1 < 4) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], q8_dk_s + static_cast<uint32_t>((wp + 1) * 16 * 64));
                        uint32_t k0r=k8_reg[0][dk8], k1r=k8_reg[1][dk8], k2r=k8_reg[2][dk8], k3r=k8_reg[3][dk8];
                        if (dk8 == 0) {
                            if (wp == 0) { qmma_sf_16832_bt<0,0,0,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk8_reg, sfq8_0); qmma_sf_16832_bt<0,0,0,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk8_reg, sfq8_0); }
                            else if (wp == 1) { qmma_sf_16832_bt<0,0,0,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk8_reg, sfq8_0); qmma_sf_16832_bt<0,0,0,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk8_reg, sfq8_0); }
                            else if (wp == 2) { qmma_sf_16832_bt<0,0,0,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk8_reg, sfq8_1); qmma_sf_16832_bt<0,0,0,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk8_reg, sfq8_1); }
                            else { qmma_sf_16832_bt<0,0,0,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk8_reg, sfq8_1); qmma_sf_16832_bt<0,0,0,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk8_reg, sfq8_1); }
                        } else {
                            if (wp == 0) { qmma_sf_16832_bt<1,0,1,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk8_reg, sfq8_0); qmma_sf_16832_bt<1,0,1,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk8_reg, sfq8_0); }
                            else if (wp == 1) { qmma_sf_16832_bt<1,0,1,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk8_reg, sfq8_0); qmma_sf_16832_bt<1,0,1,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk8_reg, sfq8_0); }
                            else if (wp == 2) { qmma_sf_16832_bt<1,0,1,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk8_reg, sfq8_1); qmma_sf_16832_bt<1,0,1,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk8_reg, sfq8_1); }
                            else { qmma_sf_16832_bt<1,0,1,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], k0r,k1r,k2r,k3r, b_buf[0][cur],b_buf[1][cur], sfk8_reg, sfq8_1); qmma_sf_16832_bt<1,0,1,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], k0r,k1r,k2r,k3r, b_buf[2][cur],b_buf[3][cur], sfk8_reg, sfq8_1); }
                        }
                    }
                }
            }

            const float* sL_b = reinterpret_cast<const float*>(smem_raw + OFF_SL + buf * SL_STG);
            float tmax_p = -1e30f;
            if (is_full && !has_softcap) {
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) {
                    int qo0 = wn * 8 + (lt << 1);
                    float l0 = sL_b[qo0], l1 = sL_b[qo0 + 1];
                    float d0 = st_acc[0][wn]*sm_scale_log2 - l0, d1 = st_acc[1][wn]*sm_scale_log2 - l1;
                    float d2 = st_acc[2][wn]*sm_scale_log2 - l0, d3 = st_acc[3][wn]*sm_scale_log2 - l1;
                    tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                    st_acc[0][wn]=d0; st_acc[1][wn]=d1; st_acc[2][wn]=d2; st_acc[3][wn]=d3;
                }
            } else {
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
            }
            bool active = !__all_sync(0xffffffffu, attn_quad_max_f32(tmax_p) < -13.0f);
            uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u, sfp_reg = 0u;
            if (active) {
                uint32_t sfp_hi = 0u, sfp_lo = 0u;
                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    int w0 = blk * 2, w1 = w0 + 1;
                    {
                        float eh, p2h; uint32_t sbh; int act_h;
                        pow2_scale_for_p_block_ue4m3(attn_quad_max_f32(fmaxf(fmaxf(st_acc[0][w0], st_acc[1][w0]), fmaxf(st_acc[0][w1], st_acc[1][w1]))), eh, sbh, p2h, act_h);
                        sfp_hi |= (sbh << (blk * 8));
                        float oh = act_h ? eh : 1e20f;
                        st_acc[0][w0]=fast_ex2_f32(st_acc[0][w0]-oh); st_acc[1][w0]=fast_ex2_f32(st_acc[1][w0]-oh);
                        st_acc[0][w1]=fast_ex2_f32(st_acc[0][w1]-oh); st_acc[1][w1]=fast_ex2_f32(st_acc[1][w1]-oh);
                    }
                    {
                        float el, p2l; uint32_t sbl; int act_l;
                        pow2_scale_for_p_block_ue4m3(attn_quad_max_f32(fmaxf(fmaxf(st_acc[2][w0], st_acc[3][w0]), fmaxf(st_acc[2][w1], st_acc[3][w1]))), el, sbl, p2l, act_l);
                        sfp_lo |= (sbl << (blk * 8));
                        float ol = act_l ? el : 1e20f;
                        st_acc[2][w0]=fast_ex2_f32(st_acc[2][w0]-ol); st_acc[3][w0]=fast_ex2_f32(st_acc[3][w0]-ol);
                        st_acc[2][w1]=fast_ex2_f32(st_acc[2][w1]-ol); st_acc[3][w1]=fast_ex2_f32(st_acc[3][w1]-ol);
                    }
                }
                pa0 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(st_acc[0][0],st_acc[1][0],st_acc[0][1],st_acc[1][1],st_acc[0][2],st_acc[1][2],st_acc[0][3],st_acc[1][3]), lt);
                pa1 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(st_acc[2][0],st_acc[3][0],st_acc[2][1],st_acc[3][1],st_acc[2][2],st_acc[3][2],st_acc[2][3],st_acc[3][3]), lt);
                pa2 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(st_acc[0][4],st_acc[1][4],st_acc[0][5],st_acc[1][5],st_acc[0][6],st_acc[1][6],st_acc[0][7],st_acc[1][7]), lt);
                pa3 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32(st_acc[2][4],st_acc[3][4],st_acc[2][5],st_acc[3][5],st_acc[2][6],st_acc[3][6],st_acc[2][7],st_acc[3][7]), lt);
                sfp_reg = (t0 == 0) ? sfp_hi : sfp_lo;
            }

            if (active) {
                uint32_t sfdot_r[4];
                #pragma unroll
                for (int g32 = 0; g32 < 4; ++g32)
                    sfdot_r[g32] = ptx_lds_u32(sfdot_stg_s + static_cast<uint32_t>(g32 * 32 * 4));
                ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sdot_stg_s);
                #pragma unroll
                for (int dp = 0; dp < 8; ++dp) {
                    int cur = dp & 1, nxt = cur ^ 1;
                    if (dp + 1 < 8) ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sdot_stg_s + static_cast<uint32_t>((dp + 1) * 16 * 32));
                    int d0 = dp * 2, d1 = d0 + 1;
                    uint32_t sfu = sfdot_r[dp >> 1];
                    if ((dp & 1) == 0) {
                        omma_sf_16864_bt<0,0,0,0>(dv_acc[0][d0],dv_acc[1][d0],dv_acc[2][d0],dv_acc[3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfu);
                        omma_sf_16864_bt<0,0,0,1>(dv_acc[0][d1],dv_acc[1][d1],dv_acc[2][d1],dv_acc[3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfu);
                    } else {
                        omma_sf_16864_bt<0,0,0,2>(dv_acc[0][d0],dv_acc[1][d0],dv_acc[2][d0],dv_acc[3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfu);
                        omma_sf_16864_bt<0,0,0,3>(dv_acc[0][d1],dv_acc[1][d1],dv_acc[2][d1],dv_acc[3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfu);
                    }
                }
            }

            __syncwarp();
            if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + static_cast<uint32_t>(5 + buf) * 8u);
            if (++buf == N_STG) { buf = 0; c_par ^= 1; }
            if (++qt == qt_end) qt = qt_start;
        }
    }

    float out_sc = (do_scale_pair != nullptr) ? (ATTN_PRESCALE_INV * do_scale_pair[1]) : ATTN_PRESCALE_INV;
    if (rk_hi < T) {
        __nv_bfloat16* dv_d = dV_out + ((int64_t)rk_hi * H_k + hk) * D_v;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_v)  *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[0][dn] * out_sc, dv_acc[1][dn] * out_sc);
            else if (col < D_v) dv_d[col] = __float2bfloat16(dv_acc[0][dn] * out_sc);
        }
    }
    if (rk_lo < T) {
        __nv_bfloat16* dv_d = dV_out + ((int64_t)rk_lo * H_k + hk) * D_v;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_v)  *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[2][dn] * out_sc, dv_acc[3][dn] * out_sc);
            else if (col < D_v) dv_d[col] = __float2bfloat16(dv_acc[2][dn] * out_sc);
        }
    }
}
