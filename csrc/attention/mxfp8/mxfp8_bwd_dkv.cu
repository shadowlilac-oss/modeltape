// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// MXFP8 Zero-Atomic GQA-Native Backward dKV (D<=128, BK=64, BQ=64, 4 warps, dynamic SMEM = 68 KB)
extern "C" __global__ __launch_bounds__(128, 1) void mt_attn_mxfp8_bwd_dkv_d128(
    const uint8_t* __restrict__ K_fp8,   const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp8,   const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ Q_fp8,   const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp8,  const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ QT_fp8,  const uint8_t* __restrict__ SFQT,
    const uint8_t* __restrict__ dOT_fp8, const uint8_t* __restrict__ SFdOT,
    const float*   __restrict__ LSE_log2, const float* __restrict__ Delta,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dK_out,  __nv_bfloat16* __restrict__ dV_out,
    int T, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 64, BK = 64, D_PAD = 128;

    constexpr int OFF_SQ     = 0;
    constexpr int OFF_SDO    = OFF_SQ     + 2 * BQ * 128;
    constexpr int OFF_SQT    = OFF_SDO    + 2 * BQ * 128;
    constexpr int OFF_SDOT   = OFF_SQT    + 2 * D_PAD * 64;
    constexpr int OFF_SFQ    = OFF_SDOT   + 2 * D_PAD * 64;
    constexpr int OFF_SFDO   = OFF_SFQ    + 2 * BQ * 4;
    constexpr int OFF_SFQT   = OFF_SFDO   + 2 * BQ * 4;
    constexpr int OFF_SFDOT  = OFF_SFQT   + 2 * D_PAD * 2;
    constexpr int OFF_SL     = OFF_SFDOT  + 2 * D_PAD * 2;
    constexpr int OFF_SD     = OFF_SL     + 2 * BQ * 4;
    constexpr int OFF_SK_R   = OFF_SD     + 2 * BQ * 4;
    constexpr int OFF_SV_R   = OFF_SK_R   + BK * 128;
    constexpr int OFF_SFK_R  = OFF_SV_R   + BK * 128;
    constexpr int OFF_SFV_R  = OFF_SFK_R  + BK * 4;
    constexpr int OFF_SPT    = OFF_SFV_R  + BK * 4; // [16][128] u32 = 8192 B (total 93.7 KB <= 99 KB!)

    extern __shared__ __align__(128) uint8_t smem_raw[];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, lt = lane & 3, t0 = lane & 1;

    int n_qt = (T + BQ - 1) >> 6, n_kt = (T + BK - 1) >> 6;
    int G = H_q / H_k;
    int bid = blockIdx.x, kt = bid / H_k, hk = bid - kt * H_k;

    int k0 = kt * BK, k_row_off = wid * 16;
    int rk_hi = k0 + k_row_off + g, rk_lo = rk_hi + 8;

    // Load K, V into resident SMEM!
    int64_t kvid = (int64_t)hk * n_kt + kt;
    #pragma unroll
    for (int i = tid; i < 512; i += 128) {
        int r = i >> 3, cb = (i & 7) << 4;
        int sw = swz_strip64(r, cb, BK);
        attn_cp_async_cg_16(smem_raw + OFF_SK_R + sw, K_fp8 + kvid * (BK * 128) + r * 128 + cb);
        attn_cp_async_cg_16(smem_raw + OFF_SV_R + sw, V_fp8 + kvid * (BK * 128) + r * 128 + cb);
    }
    if (tid < 16) {
        attn_cp_async_cg_16(smem_raw + OFF_SFK_R + tid * 16, SFK + kvid * (BK * 4) + tid * 16);
        attn_cp_async_cg_16(smem_raw + OFF_SFV_R + tid * 16, SFV + kvid * (BK * 4) + tid * 16);
    }
    attn_cp_async_commit();
    attn_cp_async_wait_all();
    __syncthreads();

    int klr = k_row_off + (lane & 15), klc = ((lane >> 4) & 1) << 4;
    int sf_kr = k_row_off + g + 8 * t0;
    uint32_t sfk_u = *reinterpret_cast<const uint32_t*>(smem_raw + OFF_SFK_R + sf_kr * 4);
    uint32_t sfv_u = *reinterpret_cast<const uint32_t*>(smem_raw + OFF_SFV_R + sf_kr * 4);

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

    bool cta_single_doc = (doc_start == nullptr) || (doc_start[k0 < T ? k0 : (T - 1)] == doc_start[(k0 + BK - 1 < T) ? (k0 + BK - 1) : (T - 1)]);
    int cta_ds = (doc_start != nullptr) ? doc_start[k0 < T ? k0 : (T - 1)] : 0;
    int cta_de = (doc_end   != nullptr) ? doc_end[k0 < T ? k0 : (T - 1)]   : T;

    float dk_acc[4][16], dv_acc[4][16];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) {
        dk_acc[0][dn]=0; dk_acc[1][dn]=0; dk_acc[2][dn]=0; dk_acc[3][dn]=0;
        dv_acc[0][dn]=0; dv_acc[1][dn]=0; dv_acc[2][dn]=0; dv_acc[3][dn]=0;
    }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    bool has_softcap = (softcap > 0.0f);
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;

    auto issue_q = [&](int stg, int step) {
        int gi = step / n_qt_act, qt = qt_start + (step - gi * n_qt_act), hq = hk * G + gi;
        int64_t qid = (int64_t)hq * n_qt + qt;
        #pragma unroll
        for (int i = tid; i < 512; i += 128) {
            int rq = i >> 3, cbq = (i & 7) << 4;
            int swq = swz_strip64(rq, cbq, BQ);
            attn_cp_async_cg_16(smem_raw + OFF_SQ  + stg * (BQ * 128) + swq, Q_fp8  + qid * (BQ * 128) + rq * 128 + cbq);
            attn_cp_async_cg_16(smem_raw + OFF_SDO + stg * (BQ * 128) + swq, dO_fp8 + qid * (BQ * 128) + rq * 128 + cbq);
            int rt = i >> 2, cbt = (i & 3) << 4;
            int swt = swz_fp8<64>(rt, cbt);
            attn_cp_async_cg_16(smem_raw + OFF_SQT  + stg * (D_PAD * 64) + swt, QT_fp8  + qid * (D_PAD * 64) + rt * 64 + cbt);
            attn_cp_async_cg_16(smem_raw + OFF_SDOT + stg * (D_PAD * 64) + swt, dOT_fp8 + qid * (D_PAD * 64) + rt * 64 + cbt);
        }
        if (tid < 16) {
            attn_cp_async_cg_16(smem_raw + OFF_SFQ   + stg * (BQ * 4) + tid * 16,    SFQ   + qid * (BQ * 4) + tid * 16);
            attn_cp_async_cg_16(smem_raw + OFF_SFDO  + stg * (BQ * 4) + tid * 16,    SFdO  + qid * (BQ * 4) + tid * 16);
            attn_cp_async_cg_16(smem_raw + OFF_SFQT  + stg * (D_PAD * 2) + tid * 16, SFQT  + qid * (D_PAD * 2) + tid * 16);
            attn_cp_async_cg_16(smem_raw + OFF_SFDOT + stg * (D_PAD * 2) + tid * 16, SFdOT + qid * (D_PAD * 2) + tid * 16);
        }
        if (tid < BQ) {
            int q_tok = qt * BQ + tid;
            float* sL_p = reinterpret_cast<float*>(smem_raw + OFF_SL) + stg * BQ;
            float* sD_p = reinterpret_cast<float*>(smem_raw + OFF_SD) + stg * BQ;
            if (q_tok < T) {
                sL_p[tid] = LSE_log2[(int64_t)q_tok * H_q + hq];
                sD_p[tid] = Delta[(int64_t)q_tok * H_q + hq];
            } else {
                sL_p[tid] = 1e30f; sD_p[tid] = 0.0f;
            }
        }
        attn_cp_async_commit();
    };

    auto apply_mask_dkv = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= T) || (q_pos >= T) || (q_pos >= de) || (q_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };

    if (total_steps > 0) {
        int buf = 0;
        issue_q(0, 0);
        attn_cp_async_wait_all();
        __syncthreads();

        for (int step = 0; step < total_steps; ++step) {
            int next_step = step + 1;
            if (next_step < total_steps) issue_q(buf ^ 1, next_step);

            int gi = step / n_qt_act, qt = qt_start + (step - gi * n_qt_act);
            int q0 = qt * BQ, q1 = q0 + BQ;
            bool is_full = cta_single_doc && (q0 >= cta_ds) && (q1 <= cta_de) && (q1 <= T) && (k0 + BK <= T)
                        && (!causal || q0 >= (k0 + BK - 1))
                        && (window_size <= 0 || ((q1 - 1) - window_size + 1) <= k0);

            float st_acc[4][8];
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) { st_acc[0][wn]=0; st_acc[1][wn]=0; st_acc[2][wn]=0; st_acc[3][wn]=0; }
            {
                const uint8_t* sq_b  = smem_raw + OFF_SQ  + buf * (BQ * 128);
                const uint8_t* sfq_b = smem_raw + OFF_SFQ + buf * (BQ * 4);
                uint32_t sfq0 = *reinterpret_cast<const uint32_t*>(sfq_b + (lt * 8 + g) * 4);
                uint32_t sfq1 = *reinterpret_cast<const uint32_t*>(sfq_b + (32 + lt * 8 + g) * 4);

                #define QMMA_ST_PASS(DK_C) do { \
                    uint32_t a0, a1, a2, a3; \
                    ldmatrix_x4(a0, a1, a2, a3, smem_raw + OFF_SK_R + swz_strip64(klr, (DK_C) * 32 + klc, BK)); \
                    int col_dk = (DK_C) * 32 + b_lcol; \
                    for (int wp = 0; wp < 4; ++wp) { \
                        uint32_t b0, b1, b2, b3; \
                        ldmatrix_x4(b0, b1, b2, b3, sq_b + swz_strip64(wp * 16 + b_lrow, col_dk, BQ)); \
                        if (wp == 0) { qmma_sf_16832_bt<DK_C,0,DK_C,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], a0,a1,a2,a3, b0,b1, sfk_u, sfq0); qmma_sf_16832_bt<DK_C,0,DK_C,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], a0,a1,a2,a3, b2,b3, sfk_u, sfq0); } \
                        else if (wp == 1) { qmma_sf_16832_bt<DK_C,0,DK_C,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], a0,a1,a2,a3, b0,b1, sfk_u, sfq0); qmma_sf_16832_bt<DK_C,0,DK_C,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], a0,a1,a2,a3, b2,b3, sfk_u, sfq0); } \
                        else if (wp == 2) { qmma_sf_16832_bt<DK_C,0,DK_C,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], a0,a1,a2,a3, b0,b1, sfk_u, sfq1); qmma_sf_16832_bt<DK_C,0,DK_C,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], a0,a1,a2,a3, b2,b3, sfk_u, sfq1); } \
                        else { qmma_sf_16832_bt<DK_C,0,DK_C,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], a0,a1,a2,a3, b0,b1, sfk_u, sfq1); qmma_sf_16832_bt<DK_C,0,DK_C,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], a0,a1,a2,a3, b2,b3, sfk_u, sfq1); } \
                    } \
                } while (0)
                QMMA_ST_PASS(0); QMMA_ST_PASS(1); QMMA_ST_PASS(2); QMMA_ST_PASS(3);
                #undef QMMA_ST_PASS
            }

            const float* sL_b = reinterpret_cast<const float*>(smem_raw + OFF_SL) + buf * BQ;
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
                    float th0=fast_tanh_f32((st_acc[0][wn]*sm_scale)*inv_softcap), th1=fast_tanh_f32((st_acc[1][wn]*sm_scale)*inv_softcap);
                    float th2=fast_tanh_f32((st_acc[2][wn]*sm_scale)*inv_softcap), th3=fast_tanh_f32((st_acc[3][wn]*sm_scale)*inv_softcap);
                    s0=softcap_log2*th0; s1=softcap_log2*th1; s2=softcap_log2*th2; s3=softcap_log2*th3;
                } else {
                    s0=st_acc[0][wn]*sm_scale_log2; s1=st_acc[1][wn]*sm_scale_log2; s2=st_acc[2][wn]*sm_scale_log2; s3=st_acc[3][wn]*sm_scale_log2;
                }
                if (!is_full) {
                    s0 = apply_mask_dkv(s0, q0+qo0, rk_hi, ds_h, de_h); s1 = apply_mask_dkv(s1, q0+qo1, rk_hi, ds_h, de_h);
                    s2 = apply_mask_dkv(s2, q0+qo0, rk_lo, ds_l, de_l); s3 = apply_mask_dkv(s3, q0+qo1, rk_lo, ds_l, de_l);
                }
                float d0=s0-l0, d1=s1-l1, d2=s2-l0, d3=s3-l1;
                tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                st_acc[0][wn]=d0; st_acc[1][wn]=d1; st_acc[2][wn]=d2; st_acc[3][wn]=d3;
            }
            if (!__all_sync(0xffffffffu, attn_quad_max_f32(tmax_p) < -18.0f)) {
                uint32_t* sPT = reinterpret_cast<uint32_t*>(smem_raw + OFF_SPT);
                float inv_cl2 = has_softcap ? attn_rcp_f32(softcap_log2) : 0.0f;
                // dV += P^T @ dOT (in 2x32-key chunks) + cache P^T*cd in thread-private sPT!
                #pragma unroll
                for (int qc = 0; qc < 2; ++qc) {
                    int wb = qc * 4;
                    uint32_t pa0, pa1, pa2, pa3, sbh, sbl;
                    {
                        float bmh = attn_quad_max_f32(fmaxf(fmaxf(fmaxf(st_acc[0][wb],st_acc[1][wb]), fmaxf(st_acc[0][wb+1],st_acc[1][wb+1])), fmaxf(fmaxf(st_acc[0][wb+2],st_acc[1][wb+2]), fmaxf(st_acc[0][wb+3],st_acc[1][wb+3]))));
                        float eh, p2h; int ah;
                        pow2_scale_for_p_block_mxfp8(bmh, eh, sbh, p2h, ah);
                        float oh = ah ? eh : 1e20f;
                        float ph[8];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float dh0 = st_acc[0][wb+j], dh1 = st_acc[1][wb+j];
                            ph[2*j] = fast_ex2_f32(dh0 - oh); ph[2*j+1] = fast_ex2_f32(dh1 - oh);
                            float c0=1.0f, c1=1.0f;
                            if (has_softcap) {
                                int qo0 = (wb + j) * 8 + (lt << 1);
                                auto sc_d = [&](float dv, float lv) -> float { float th = fminf(fmaxf((dv + lv) * inv_cl2, -1.0f), 1.0f); return 1.0f - th * th; };
                                c0 = sc_d(dh0, sL_b[qo0]); c1 = sc_d(dh1, sL_b[qo0+1]);
                            }
                            sPT[(wb + j) * 128 + tid] = pack_f32x2_to_f16x2_u32(ph[2*j]*p2h*c0, ph[2*j+1]*p2h*c1);
                        }
                        pa0 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(ph[0],ph[1],ph[2],ph[3]), lane);
                        pa2 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(ph[4],ph[5],ph[6],ph[7]), lane);
                    }
                    {
                        float bml = attn_quad_max_f32(fmaxf(fmaxf(fmaxf(st_acc[2][wb],st_acc[3][wb]), fmaxf(st_acc[2][wb+1],st_acc[3][wb+1])), fmaxf(fmaxf(st_acc[2][wb+2],st_acc[3][wb+2]), fmaxf(st_acc[2][wb+3],st_acc[3][wb+3]))));
                        float el, p2l; int al;
                        pow2_scale_for_p_block_mxfp8(bml, el, sbl, p2l, al);
                        float ol = al ? el : 1e20f;
                        float pl[8];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            float dl0 = st_acc[2][wb+j], dl1 = st_acc[3][wb+j];
                            pl[2*j] = fast_ex2_f32(dl0 - ol); pl[2*j+1] = fast_ex2_f32(dl1 - ol);
                            float c2=1.0f, c3=1.0f;
                            if (has_softcap) {
                                int qo0 = (wb + j) * 8 + (lt << 1);
                                auto sc_d = [&](float dv, float lv) -> float { float th = fminf(fmaxf((dv + lv) * inv_cl2, -1.0f), 1.0f); return 1.0f - th * th; };
                                c2 = sc_d(dl0, sL_b[qo0]); c3 = sc_d(dl1, sL_b[qo0+1]);
                            }
                            sPT[(8 + wb + j) * 128 + tid] = pack_f32x2_to_f16x2_u32(pl[2*j]*p2l*c2, pl[2*j+1]*p2l*c3);
                        }
                        pa1 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(pl[0],pl[1],pl[2],pl[3]), lane);
                        pa3 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(pl[4],pl[5],pl[6],pl[7]), lane);
                    }
                    uint32_t sfp_reg = (t0 == 0) ? sbh : sbl;
                    int qt_col = qc * 32 + b_lcol;
                    const uint8_t* sdot_b  = smem_raw + OFF_SDOT  + buf * (D_PAD * 64);
                    const uint8_t* sfdot_b = smem_raw + OFF_SFDOT + buf * (D_PAD * 2);
                    #pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, sdot_b + swz_fp8<64>(dp * 16 + b_lrow, qt_col));
                        int d0 = dp * 2, d1 = d0 + 1;
                        uint32_t sfu = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sfdot_b + ((dp >> 1) * 32 + lt * 8 + g) * 2));
                        if (qc == 0) {
                            if ((dp & 1) == 0) { qmma_sf_16832_bt<0,0,0,0>(dv_acc[0][d0],dv_acc[1][d0],dv_acc[2][d0],dv_acc[3][d0], pa0,pa1,pa2,pa3, b0,b1, sfp_reg, sfu); qmma_sf_16832_bt<0,0,0,1>(dv_acc[0][d1],dv_acc[1][d1],dv_acc[2][d1],dv_acc[3][d1], pa0,pa1,pa2,pa3, b2,b3, sfp_reg, sfu); }
                            else               { qmma_sf_16832_bt<0,0,0,2>(dv_acc[0][d0],dv_acc[1][d0],dv_acc[2][d0],dv_acc[3][d0], pa0,pa1,pa2,pa3, b0,b1, sfp_reg, sfu); qmma_sf_16832_bt<0,0,0,3>(dv_acc[0][d1],dv_acc[1][d1],dv_acc[2][d1],dv_acc[3][d1], pa0,pa1,pa2,pa3, b2,b3, sfp_reg, sfu); }
                        } else {
                            if ((dp & 1) == 0) { qmma_sf_16832_bt<0,0,1,0>(dv_acc[0][d0],dv_acc[1][d0],dv_acc[2][d0],dv_acc[3][d0], pa0,pa1,pa2,pa3, b0,b1, sfp_reg, sfu); qmma_sf_16832_bt<0,0,1,1>(dv_acc[0][d1],dv_acc[1][d1],dv_acc[2][d1],dv_acc[3][d1], pa0,pa1,pa2,pa3, b2,b3, sfp_reg, sfu); }
                            else               { qmma_sf_16832_bt<0,0,1,2>(dv_acc[0][d0],dv_acc[1][d0],dv_acc[2][d0],dv_acc[3][d0], pa0,pa1,pa2,pa3, b0,b1, sfp_reg, sfu); qmma_sf_16832_bt<0,0,1,3>(dv_acc[0][d1],dv_acc[1][d1],dv_acc[2][d1],dv_acc[3][d1], pa0,pa1,pa2,pa3, b2,b3, sfp_reg, sfu); }
                        }
                    }
                }

                // dP^T = V @ dO^T reusing st_acc
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) { st_acc[0][wn]=0; st_acc[1][wn]=0; st_acc[2][wn]=0; st_acc[3][wn]=0; }
                {
                    const uint8_t* sdo_b  = smem_raw + OFF_SDO  + buf * (BQ * 128);
                    const uint8_t* sfdo_b = smem_raw + OFF_SFDO + buf * (BQ * 4);
                    uint32_t sfdo0 = *reinterpret_cast<const uint32_t*>(sfdo_b + (lt * 8 + g) * 4);
                    uint32_t sfdo1 = *reinterpret_cast<const uint32_t*>(sfdo_b + (32 + lt * 8 + g) * 4);
                    #define QMMA_DPT_PASS(DK_C) do { \
                        uint32_t a0, a1, a2, a3; \
                        ldmatrix_x4(a0, a1, a2, a3, smem_raw + OFF_SV_R + swz_strip64(klr, (DK_C) * 32 + klc, BK)); \
                        int col_dk = (DK_C) * 32 + b_lcol; \
                        for (int wp = 0; wp < 4; ++wp) { \
                            uint32_t b0, b1, b2, b3; \
                            ldmatrix_x4(b0, b1, b2, b3, sdo_b + swz_strip64(wp * 16 + b_lrow, col_dk, BQ)); \
                            if (wp == 0) { qmma_sf_16832_bt<DK_C,0,DK_C,0>(st_acc[0][0],st_acc[1][0],st_acc[2][0],st_acc[3][0], a0,a1,a2,a3, b0,b1, sfv_u, sfdo0); qmma_sf_16832_bt<DK_C,0,DK_C,1>(st_acc[0][1],st_acc[1][1],st_acc[2][1],st_acc[3][1], a0,a1,a2,a3, b2,b3, sfv_u, sfdo0); } \
                            else if (wp == 1) { qmma_sf_16832_bt<DK_C,0,DK_C,2>(st_acc[0][2],st_acc[1][2],st_acc[2][2],st_acc[3][2], a0,a1,a2,a3, b0,b1, sfv_u, sfdo0); qmma_sf_16832_bt<DK_C,0,DK_C,3>(st_acc[0][3],st_acc[1][3],st_acc[2][3],st_acc[3][3], a0,a1,a2,a3, b2,b3, sfv_u, sfdo0); } \
                            else if (wp == 2) { qmma_sf_16832_bt<DK_C,0,DK_C,0>(st_acc[0][4],st_acc[1][4],st_acc[2][4],st_acc[3][4], a0,a1,a2,a3, b0,b1, sfv_u, sfdo1); qmma_sf_16832_bt<DK_C,0,DK_C,1>(st_acc[0][5],st_acc[1][5],st_acc[2][5],st_acc[3][5], a0,a1,a2,a3, b2,b3, sfv_u, sfdo1); } \
                            else { qmma_sf_16832_bt<DK_C,0,DK_C,2>(st_acc[0][6],st_acc[1][6],st_acc[2][6],st_acc[3][6], a0,a1,a2,a3, b0,b1, sfv_u, sfdo1); qmma_sf_16832_bt<DK_C,0,DK_C,3>(st_acc[0][7],st_acc[1][7],st_acc[2][7],st_acc[3][7], a0,a1,a2,a3, b2,b3, sfv_u, sfdo1); } \
                        } \
                    } while (0)
                    QMMA_DPT_PASS(0); QMMA_DPT_PASS(1); QMMA_DPT_PASS(2); QMMA_DPT_PASS(3);
                    #undef QMMA_DPT_PASS
                }

                const float* sD_b = reinterpret_cast<const float*>(smem_raw + OFF_SD) + buf * BQ;
                #pragma unroll
                for (int qc = 0; qc < 2; ++qc) {
                    int wb = qc * 4;
                    uint32_t da0, da1, da2, da3, sbh, sbl;
                    {
                        float dh[8];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int qo0 = (wb + j) * 8 + (lt << 1);
                            float ph0, ph1;
                            unpack_f16x2_to_f32x2(sPT[(wb + j) * 128 + tid], ph0, ph1);
                            dh[2*j]   = ph0 * (st_acc[0][wb+j] - sD_b[qo0])     * sm_scale;
                            dh[2*j+1] = ph1 * (st_acc[1][wb+j] - sD_b[qo0 + 1]) * sm_scale;
                        }
                        float inv_h;
                        ue8m0_scale_from_amax_fp8(attn_quad_max_f32(attn_amax8_f32(dh[0],dh[1],dh[2],dh[3],dh[4],dh[5],dh[6],dh[7])), sbh, inv_h);
                        da0 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(dh[0]*inv_h,dh[1]*inv_h,dh[2]*inv_h,dh[3]*inv_h), lane);
                        da2 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(dh[4]*inv_h,dh[5]*inv_h,dh[6]*inv_h,dh[7]*inv_h), lane);
                    }
                    {
                        float dl[8];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int qo0 = (wb + j) * 8 + (lt << 1);
                            float pl0, pl1;
                            unpack_f16x2_to_f32x2(sPT[(8 + wb + j) * 128 + tid], pl0, pl1);
                            dl[2*j]   = pl0 * (st_acc[2][wb+j] - sD_b[qo0])     * sm_scale;
                            dl[2*j+1] = pl1 * (st_acc[3][wb+j] - sD_b[qo0 + 1]) * sm_scale;
                        }
                        float inv_l;
                        ue8m0_scale_from_amax_fp8(attn_quad_max_f32(attn_amax8_f32(dl[0],dl[1],dl[2],dl[3],dl[4],dl[5],dl[6],dl[7])), sbl, inv_l);
                        da1 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(dl[0]*inv_l,dl[1]*inv_l,dl[2]*inv_l,dl[3]*inv_l), lane);
                        da3 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(dl[4]*inv_l,dl[5]*inv_l,dl[6]*inv_l,dl[7]*inv_l), lane);
                    }
                    uint32_t sfds_reg = (t0 == 0) ? sbh : sbl;
                    int qt_col = qc * 32 + b_lcol;
                    const uint8_t* sqt_b  = smem_raw + OFF_SQT  + buf * (D_PAD * 64);
                    const uint8_t* sfqt_b = smem_raw + OFF_SFQT + buf * (D_PAD * 2);
                    #pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        uint32_t b0, b1, b2, b3;
                        ldmatrix_x4(b0, b1, b2, b3, sqt_b + swz_fp8<64>(dp * 16 + b_lrow, qt_col));
                        int d0 = dp * 2, d1 = d0 + 1;
                        uint32_t sfu = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sfqt_b + ((dp >> 1) * 32 + lt * 8 + g) * 2));
                        if (qc == 0) {
                            if ((dp & 1) == 0) { qmma_sf_16832_bt<0,0,0,0>(dk_acc[0][d0],dk_acc[1][d0],dk_acc[2][d0],dk_acc[3][d0], da0,da1,da2,da3, b0,b1, sfds_reg, sfu); qmma_sf_16832_bt<0,0,0,1>(dk_acc[0][d1],dk_acc[1][d1],dk_acc[2][d1],dk_acc[3][d1], da0,da1,da2,da3, b2,b3, sfds_reg, sfu); }
                            else               { qmma_sf_16832_bt<0,0,0,2>(dk_acc[0][d0],dk_acc[1][d0],dk_acc[2][d0],dk_acc[3][d0], da0,da1,da2,da3, b0,b1, sfds_reg, sfu); qmma_sf_16832_bt<0,0,0,3>(dk_acc[0][d1],dk_acc[1][d1],dk_acc[2][d1],dk_acc[3][d1], da0,da1,da2,da3, b2,b3, sfds_reg, sfu); }
                        } else {
                            if ((dp & 1) == 0) { qmma_sf_16832_bt<0,0,1,0>(dk_acc[0][d0],dk_acc[1][d0],dk_acc[2][d0],dk_acc[3][d0], da0,da1,da2,da3, b0,b1, sfds_reg, sfu); qmma_sf_16832_bt<0,0,1,1>(dk_acc[0][d1],dk_acc[1][d1],dk_acc[2][d1],dk_acc[3][d1], da0,da1,da2,da3, b2,b3, sfds_reg, sfu); }
                            else               { qmma_sf_16832_bt<0,0,1,2>(dk_acc[0][d0],dk_acc[1][d0],dk_acc[2][d0],dk_acc[3][d0], da0,da1,da2,da3, b0,b1, sfds_reg, sfu); qmma_sf_16832_bt<0,0,1,3>(dk_acc[0][d1],dk_acc[1][d1],dk_acc[2][d1],dk_acc[3][d1], da0,da1,da2,da3, b2,b3, sfds_reg, sfu); }
                        }
                    }
                }
            }

            if (next_step < total_steps) {
                attn_cp_async_wait_all();
                __syncthreads();
                buf ^= 1;
            }
        }
    }

    if (rk_hi < T) {
        __nv_bfloat16* dk_d = dK_out + ((int64_t)rk_hi * H_k + hk) * D_k;
        __nv_bfloat16* dv_d = dV_out + ((int64_t)rk_hi * H_k + hk) * D_v;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dk_d + col) = f32x2_to_bf16x2(dk_acc[0][dn], dk_acc[1][dn]);
            else if (col < D_k)     dk_d[col] = __float2bfloat16(dk_acc[0][dn]);
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[0][dn], dv_acc[1][dn]);
            else if (col < D_v)     dv_d[col] = __float2bfloat16(dv_acc[0][dn]);
        }
    }
    if (rk_lo < T) {
        __nv_bfloat16* dk_d = dK_out + ((int64_t)rk_lo * H_k + hk) * D_k;
        __nv_bfloat16* dv_d = dV_out + ((int64_t)rk_lo * H_k + hk) * D_v;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dk_d + col) = f32x2_to_bf16x2(dk_acc[2][dn], dk_acc[3][dn]);
            else if (col < D_k)     dk_d[col] = __float2bfloat16(dk_acc[2][dn]);
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[2][dn], dv_acc[3][dn]);
            else if (col < D_v)     dv_d[col] = __float2bfloat16(dv_acc[2][dn]);
        }
    }
}
