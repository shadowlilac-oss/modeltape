// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// MXFP8 Zero-Atomic Backward dQ (D<=128, BQ=64, BK=64, 4 warps, dynamic SMEM = 50 KB)
extern "C" __global__ __launch_bounds__(128, 1) void mt_attn_mxfp8_bwd_dq_d128(
    const uint8_t* __restrict__ Q_fp8,  const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp8, const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ K_fp8,  const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp8,  const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ KT_fp8, const uint8_t* __restrict__ SFKT,
    const float*   __restrict__ LSE_log2, const float* __restrict__ Delta,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    int T, int H_q, int H_k, int D_k,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 64, BK = 64, D_PAD = 128;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint8_t* sK    = smem_raw;                    // 2 * 8192 = 16 KB
    uint8_t* sV    = sK    + 2 * BK * 128;        // 16 KB
    uint8_t* sKT   = sV    + 2 * BK * 128;        // 16 KB
    uint8_t* sSFK  = sKT   + 2 * D_PAD * 64;      // 512 B
    uint8_t* sSFV  = sSFK  + 2 * BK * 4;          // 512 B
    uint8_t* sSFKT = sSFV  + 2 * BK * 4;          // 512 B (total ~50 KB!)

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, lt = lane & 3, t0 = lane & 1;

    int n_qt = (T + BQ - 1) >> 6, n_kt = (T + BK - 1) >> 6;
    int bid = blockIdx.x, qt_rev = bid / H_q, hq = bid - qt_rev * H_q;
    int qt = causal ? (n_qt - 1 - qt_rev) : qt_rev;
    int hk = hq / (H_q / H_k);

    int q0 = qt * BQ, q_row_off = wid * 16;
    int r_hi = q0 + q_row_off + g, r_lo = r_hi + 8;

    // Load Q & dO into sK[0]/sV[0] temp -> RF
    int64_t qid = (int64_t)hq * n_qt + qt;
    #pragma unroll
    for (int i = tid; i < 512; i += 128) {
        int r = i >> 3, cb = (i & 7) << 4;
        int sw = swz_strip64(r, cb, BQ);
        attn_cp_async_cg_16(sK + sw, Q_fp8  + qid * (BQ * 128) + r * 128 + cb);
        attn_cp_async_cg_16(sV + sw, dO_fp8 + qid * (BQ * 128) + r * 128 + cb);
    }
    if (tid < 16) {
        attn_cp_async_cg_16(sSFK + tid * 16, SFQ  + qid * (BQ * 4) + tid * 16);
        attn_cp_async_cg_16(sSFV + tid * 16, SFdO + qid * (BQ * 4) + tid * 16);
    }
    attn_cp_async_commit();
    attn_cp_async_wait_all();
    __syncthreads();

    uint32_t q_reg[4][4], do_reg[4][4];
    uint32_t sfq_u, sfdo_u;
    {
        int qlr = q_row_off + (lane & 15), qlc = ((lane >> 4) & 1) << 4;
        #pragma unroll
        for (int dk = 0; dk < 4; ++dk) {
            ldmatrix_x4(q_reg[0][dk],  q_reg[1][dk],  q_reg[2][dk],  q_reg[3][dk],  sK + swz_strip64(qlr, dk * 32 + qlc, BQ));
            ldmatrix_x4(do_reg[0][dk], do_reg[1][dk], do_reg[2][dk], do_reg[3][dk], sV + swz_strip64(qlr, dk * 32 + qlc, BQ));
        }
        int sf_r = q_row_off + g + 8 * t0;
        sfq_u  = *reinterpret_cast<const uint32_t*>(sSFK + sf_r * 4);
        sfdo_u = *reinterpret_cast<const uint32_t*>(sSFV + sf_r * 4);
    }
    __syncthreads();

    float L_hi = (r_hi < T) ? LSE_log2[(int64_t)r_hi * H_q + hq] : 0.0f;
    float L_lo = (r_lo < T) ? LSE_log2[(int64_t)r_lo * H_q + hq] : 0.0f;
    float D_hi = (r_hi < T) ? Delta[(int64_t)r_hi * H_q + hq]    : 0.0f;
    float D_lo = (r_lo < T) ? Delta[(int64_t)r_lo * H_q + hq]    : 0.0f;
    int ds_hi = (doc_start != nullptr && r_hi < T) ? doc_start[r_hi] : 0;
    int de_hi = (doc_end   != nullptr && r_hi < T) ? doc_end[r_hi]   : T;
    int ds_lo = (doc_start != nullptr && r_lo < T) ? doc_start[r_lo] : 0;
    int de_lo = (doc_end   != nullptr && r_lo < T) ? doc_end[r_lo]   : T;

    int k_min_cta = 0, k_max_cta = T;
    if (causal) { int ql = q0 + BQ; if (ql < k_max_cta) k_max_cta = ql; }
    if (window_size > 0) { int wm_b = q0 - window_size + 1; if (wm_b > k_min_cta) k_min_cta = wm_b; }
    if (doc_start != nullptr) {
        int ds0 = doc_start[q0 < T ? q0 : (T - 1)];
        int de1 = doc_end[(q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1)];
        if (ds0 > k_min_cta) k_min_cta = ds0;
        if (de1 < k_max_cta) k_max_cta = de1;
    }
    int kt_start = k_min_cta >> 6, kt_end = (k_max_cta + BK - 1) >> 6;
    if (kt_start < 0) kt_start = 0;
    if (kt_end > n_kt) kt_end = n_kt;
    bool cta_single_doc = (doc_start == nullptr) || (doc_start[q0 < T ? q0 : (T - 1)] == doc_start[(q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1)]);
    int cta_ds = (doc_start != nullptr) ? doc_start[q0 < T ? q0 : (T - 1)] : 0;
    int cta_de = (doc_end   != nullptr) ? doc_end[q0 < T ? q0 : (T - 1)]   : T;

    float dq_acc[4][16];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) { dq_acc[0][dn]=0; dq_acc[1][dn]=0; dq_acc[2][dn]=0; dq_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    bool has_softcap = (softcap > 0.0f);
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    int64_t kv_head_base = (int64_t)hk * n_kt;

    auto issue_kv = [&](int stg, int kt) {
        int64_t kvid = kv_head_base + kt;
        uint8_t* sk_d = sK + stg * (BK * 128);
        uint8_t* sv_d = sV + stg * (BK * 128);
        uint8_t* skt_d = sKT + stg * (D_PAD * 64);
        #pragma unroll
        for (int i = tid; i < 512; i += 128) {
            int rk = i >> 3, cbk = (i & 7) << 4;
            int swk = swz_strip64(rk, cbk, BK);
            attn_cp_async_cg_16(sk_d + swk, K_fp8 + kvid * (BK * 128) + rk * 128 + cbk);
            attn_cp_async_cg_16(sv_d + swk, V_fp8 + kvid * (BK * 128) + rk * 128 + cbk);
            int rt = i >> 2, cbt = (i & 3) << 4;
            attn_cp_async_cg_16(skt_d + swz_fp8<64>(rt, cbt), KT_fp8 + kvid * (D_PAD * 64) + rt * 64 + cbt);
        }
        if (tid < 16) {
            attn_cp_async_cg_16(sSFK  + stg * (BK * 4) + tid * 16,   SFK  + kvid * (BK * 4) + tid * 16);
            attn_cp_async_cg_16(sSFV  + stg * (BK * 4) + tid * 16,   SFV  + kvid * (BK * 4) + tid * 16);
            attn_cp_async_cg_16(sSFKT + stg * (D_PAD * 2) + tid * 16, SFKT + kvid * (D_PAD * 2) + tid * 16);
        }
        attn_cp_async_commit();
    };

    auto apply_mask = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= de) || (k_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };

    if (kt_start < kt_end) {
        int buf = 0;
        issue_kv(0, kt_start);
        attn_cp_async_wait_all();
        __syncthreads();

        for (int kt = kt_start; kt < kt_end; ++kt) {
            int next_kt = kt + 1;
            if (next_kt < kt_end) issue_kv(buf ^ 1, next_kt);

            int k0 = kt * BK, k1 = k0 + BK;
            bool is_full = cta_single_doc && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                        && (!causal || (k1 - 1) <= q0)
                        && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);

            uint8_t* sk_b   = sK    + buf * (BK * 128);
            uint8_t* sv_b   = sV    + buf * (BK * 128);
            uint8_t* skt_b  = sKT   + buf * (D_PAD * 64);
            uint8_t* sfk_b  = sSFK  + buf * (BK * 4);
            uint8_t* sfv_b  = sSFV  + buf * (BK * 4);
            uint8_t* sfkt_b = sSFKT + buf * (D_PAD * 2);

            float s_acc[4][8];
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
            uint32_t sfk0 = *reinterpret_cast<const uint32_t*>(sfk_b + (lt * 8 + g) * 4);
            uint32_t sfk1 = *reinterpret_cast<const uint32_t*>(sfk_b + (32 + lt * 8 + g) * 4);
            uint32_t b_buf[4][2];

            #define QMMA_S_PASS(DK_C) do { \
                int col_dk = (DK_C) * 32 + b_lcol; \
                ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sk_b + swz_strip64(b_lrow, col_dk, BK)); \
                for (int wp = 0; wp < 4; ++wp) { \
                    int cur = wp & 1, nxt = cur ^ 1; \
                    if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sk_b + swz_strip64((wp + 1) * 16 + b_lrow, col_dk, BK)); \
                    uint32_t a0=q_reg[0][DK_C], a1=q_reg[1][DK_C], a2=q_reg[2][DK_C], a3=q_reg[3][DK_C]; \
                    if (wp == 0) { qmma_sf_16832_bt<DK_C,0,DK_C,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], a0,a1,a2,a3, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk0); qmma_sf_16832_bt<DK_C,0,DK_C,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], a0,a1,a2,a3, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk0); } \
                    else if (wp == 1) { qmma_sf_16832_bt<DK_C,0,DK_C,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], a0,a1,a2,a3, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk0); qmma_sf_16832_bt<DK_C,0,DK_C,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], a0,a1,a2,a3, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk0); } \
                    else if (wp == 2) { qmma_sf_16832_bt<DK_C,0,DK_C,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], a0,a1,a2,a3, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk1); qmma_sf_16832_bt<DK_C,0,DK_C,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], a0,a1,a2,a3, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk1); } \
                    else { qmma_sf_16832_bt<DK_C,0,DK_C,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], a0,a1,a2,a3, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk1); qmma_sf_16832_bt<DK_C,0,DK_C,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], a0,a1,a2,a3, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk1); } \
                } \
            } while (0)
            QMMA_S_PASS(0); QMMA_S_PASS(1); QMMA_S_PASS(2); QMMA_S_PASS(3);
            #undef QMMA_S_PASS

            uint32_t p_f16[2][8];
            float tmax_hi = -1e30f, tmax_lo = -1e30f;
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) {
                float s0, s1, s2, s3, cd0=1.0f, cd1=1.0f, cd2=1.0f, cd3=1.0f;
                if (has_softcap) {
                    float th0=fast_tanh_f32((s_acc[0][wn]*sm_scale)*inv_softcap), th1=fast_tanh_f32((s_acc[1][wn]*sm_scale)*inv_softcap);
                    float th2=fast_tanh_f32((s_acc[2][wn]*sm_scale)*inv_softcap), th3=fast_tanh_f32((s_acc[3][wn]*sm_scale)*inv_softcap);
                    s0=softcap_log2*th0; s1=softcap_log2*th1; s2=softcap_log2*th2; s3=softcap_log2*th3;
                    cd0=1.0f-th0*th0; cd1=1.0f-th1*th1; cd2=1.0f-th2*th2; cd3=1.0f-th3*th3;
                } else {
                    s0=s_acc[0][wn]*sm_scale_log2; s1=s_acc[1][wn]*sm_scale_log2; s2=s_acc[2][wn]*sm_scale_log2; s3=s_acc[3][wn]*sm_scale_log2;
                }
                if (!is_full) {
                    int kc0 = k0 + wn * 8 + (lt << 1);
                    s0 = apply_mask(s0, r_hi, kc0, ds_hi, de_hi); s1 = apply_mask(s1, r_hi, kc0+1, ds_hi, de_hi);
                    s2 = apply_mask(s2, r_lo, kc0, ds_lo, de_lo); s3 = apply_mask(s3, r_lo, kc0+1, ds_lo, de_lo);
                }
                tmax_hi = fmaxf(tmax_hi, fmaxf(s0, s1)); tmax_lo = fmaxf(tmax_lo, fmaxf(s2, s3));
                p_f16[0][wn] = pack_f32x2_to_f16x2_u32(fast_ex2_f32(s0 - L_hi) * cd0, fast_ex2_f32(s1 - L_hi) * cd1);
                p_f16[1][wn] = pack_f32x2_to_f16x2_u32(fast_ex2_f32(s2 - L_lo) * cd2, fast_ex2_f32(s3 - L_lo) * cd3);
            }
            tmax_hi = attn_quad_max_f32(tmax_hi);
            tmax_lo = attn_quad_max_f32(tmax_lo);
            if (!__all_sync(0xffffffffu, ((tmax_hi - L_hi) < -18.0f) && ((tmax_lo - L_lo) < -18.0f))) {
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
                uint32_t sfv0 = *reinterpret_cast<const uint32_t*>(sfv_b + (lt * 8 + g) * 4);
                uint32_t sfv1 = *reinterpret_cast<const uint32_t*>(sfv_b + (32 + lt * 8 + g) * 4);
                #define QMMA_DP_PASS(DK_C) do { \
                    int col_dk = (DK_C) * 32 + b_lcol; \
                    ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sv_b + swz_strip64(b_lrow, col_dk, BK)); \
                    for (int wp = 0; wp < 4; ++wp) { \
                        int cur = wp & 1, nxt = cur ^ 1; \
                        if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sv_b + swz_strip64((wp + 1) * 16 + b_lrow, col_dk, BK)); \
                        uint32_t a0=do_reg[0][DK_C], a1=do_reg[1][DK_C], a2=do_reg[2][DK_C], a3=do_reg[3][DK_C]; \
                        if (wp == 0) { qmma_sf_16832_bt<DK_C,0,DK_C,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], a0,a1,a2,a3, b_buf[0][cur],b_buf[1][cur], sfdo_u, sfv0); qmma_sf_16832_bt<DK_C,0,DK_C,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], a0,a1,a2,a3, b_buf[2][cur],b_buf[3][cur], sfdo_u, sfv0); } \
                        else if (wp == 1) { qmma_sf_16832_bt<DK_C,0,DK_C,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], a0,a1,a2,a3, b_buf[0][cur],b_buf[1][cur], sfdo_u, sfv0); qmma_sf_16832_bt<DK_C,0,DK_C,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], a0,a1,a2,a3, b_buf[2][cur],b_buf[3][cur], sfdo_u, sfv0); } \
                        else if (wp == 2) { qmma_sf_16832_bt<DK_C,0,DK_C,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], a0,a1,a2,a3, b_buf[0][cur],b_buf[1][cur], sfdo_u, sfv1); qmma_sf_16832_bt<DK_C,0,DK_C,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], a0,a1,a2,a3, b_buf[2][cur],b_buf[3][cur], sfdo_u, sfv1); } \
                        else { qmma_sf_16832_bt<DK_C,0,DK_C,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], a0,a1,a2,a3, b_buf[0][cur],b_buf[1][cur], sfdo_u, sfv1); qmma_sf_16832_bt<DK_C,0,DK_C,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], a0,a1,a2,a3, b_buf[2][cur],b_buf[3][cur], sfdo_u, sfv1); } \
                    } \
                } while (0)
                QMMA_DP_PASS(0); QMMA_DP_PASS(1); QMMA_DP_PASS(2); QMMA_DP_PASS(3);
                #undef QMMA_DP_PASS

                uint32_t sfkt[4];
                #pragma unroll
                for (int g32 = 0; g32 < 4; ++g32)
                    sfkt[g32] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(sfkt_b + (g32 * 32 + lt * 8 + g) * 2));

                #pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    int wb = kc * 4;
                    float dh[8], dl[8];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float ph0, ph1, pl0, pl1;
                        unpack_f16x2_to_f32x2(p_f16[0][wb+j], ph0, ph1);
                        unpack_f16x2_to_f32x2(p_f16[1][wb+j], pl0, pl1);
                        dh[2*j]   = ph0 * (s_acc[0][wb+j] - D_hi) * sm_scale;
                        dh[2*j+1] = ph1 * (s_acc[1][wb+j] - D_hi) * sm_scale;
                        dl[2*j]   = pl0 * (s_acc[2][wb+j] - D_lo) * sm_scale;
                        dl[2*j+1] = pl1 * (s_acc[3][wb+j] - D_lo) * sm_scale;
                    }
                    uint32_t sbh, sbl; float inv_h, inv_l;
                    ue8m0_scale_from_amax_fp8(attn_quad_max_f32(attn_amax8_f32(dh[0],dh[1],dh[2],dh[3],dh[4],dh[5],dh[6],dh[7])), sbh, inv_h);
                    ue8m0_scale_from_amax_fp8(attn_quad_max_f32(attn_amax8_f32(dl[0],dl[1],dl[2],dl[3],dl[4],dl[5],dl[6],dl[7])), sbl, inv_l);
                    uint32_t sfds_reg = (t0 == 0) ? sbh : sbl;

                    uint32_t da0 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(dh[0]*inv_h,dh[1]*inv_h,dh[2]*inv_h,dh[3]*inv_h), lane);
                    uint32_t da1 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(dl[0]*inv_l,dl[1]*inv_l,dl[2]*inv_l,dl[3]*inv_l), lane);
                    uint32_t da2 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(dh[4]*inv_h,dh[5]*inv_h,dh[6]*inv_h,dh[7]*inv_h), lane);
                    uint32_t da3 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(dl[4]*inv_l,dl[5]*inv_l,dl[6]*inv_l,dl[7]*inv_l), lane);

                    int kt_col = kc * 32 + b_lcol;
                    ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], skt_b + swz_fp8<64>(b_lrow, kt_col));
                    #pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        int cur = dp & 1, nxt = cur ^ 1;
                        if (dp + 1 < 8) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], skt_b + swz_fp8<64>((dp + 1) * 16 + b_lrow, kt_col));
                        int d0 = dp * 2, d1 = d0 + 1;
                        uint32_t sfu = sfkt[dp >> 1];
                        if (kc == 0) {
                            if ((dp & 1) == 0) { qmma_sf_16832_bt<0,0,0,0>(dq_acc[0][d0],dq_acc[1][d0],dq_acc[2][d0],dq_acc[3][d0], da0,da1,da2,da3, b_buf[0][cur],b_buf[1][cur], sfds_reg, sfu); qmma_sf_16832_bt<0,0,0,1>(dq_acc[0][d1],dq_acc[1][d1],dq_acc[2][d1],dq_acc[3][d1], da0,da1,da2,da3, b_buf[2][cur],b_buf[3][cur], sfds_reg, sfu); }
                            else               { qmma_sf_16832_bt<0,0,0,2>(dq_acc[0][d0],dq_acc[1][d0],dq_acc[2][d0],dq_acc[3][d0], da0,da1,da2,da3, b_buf[0][cur],b_buf[1][cur], sfds_reg, sfu); qmma_sf_16832_bt<0,0,0,3>(dq_acc[0][d1],dq_acc[1][d1],dq_acc[2][d1],dq_acc[3][d1], da0,da1,da2,da3, b_buf[2][cur],b_buf[3][cur], sfds_reg, sfu); }
                        } else {
                            if ((dp & 1) == 0) { qmma_sf_16832_bt<0,0,1,0>(dq_acc[0][d0],dq_acc[1][d0],dq_acc[2][d0],dq_acc[3][d0], da0,da1,da2,da3, b_buf[0][cur],b_buf[1][cur], sfds_reg, sfu); qmma_sf_16832_bt<0,0,1,1>(dq_acc[0][d1],dq_acc[1][d1],dq_acc[2][d1],dq_acc[3][d1], da0,da1,da2,da3, b_buf[2][cur],b_buf[3][cur], sfds_reg, sfu); }
                            else               { qmma_sf_16832_bt<0,0,1,2>(dq_acc[0][d0],dq_acc[1][d0],dq_acc[2][d0],dq_acc[3][d0], da0,da1,da2,da3, b_buf[0][cur],b_buf[1][cur], sfds_reg, sfu); qmma_sf_16832_bt<0,0,1,3>(dq_acc[0][d1],dq_acc[1][d1],dq_acc[2][d1],dq_acc[3][d1], da0,da1,da2,da3, b_buf[2][cur],b_buf[3][cur], sfds_reg, sfu); }
                        }
                    }
                }
            }

            if (next_kt < kt_end) {
                attn_cp_async_wait_all();
                __syncthreads();
                buf ^= 1;
            }
        }
    }

    if (r_hi < T) {
        __nv_bfloat16* dst = dQ_out + ((int64_t)r_hi * H_q + hq) * D_k;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[0][dn], dq_acc[1][dn]);
            else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[0][dn]);
        }
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = dQ_out + ((int64_t)r_lo * H_q + hq) * D_k;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[2][dn], dq_acc[3][dn]);
            else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[2][dn]);
        }
    }
}
