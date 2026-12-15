// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

extern "C" __global__ __launch_bounds__(128, 2) void mt_attn_mxfp8_fwd_d128(
    const uint8_t* __restrict__ Q_fp8,       // [H_q * n_qt * 64, 128]
    const uint8_t* __restrict__ SFQ,         // [H_q * n_qt * 64, 4]
    const uint8_t* __restrict__ K_fp8,       // [H_k * n_kt * 64, 128]
    const uint8_t* __restrict__ SFK,         // [H_k * n_kt * 64, 4]
    const uint8_t* __restrict__ VT_fp8,      // [H_k * n_kt * 128, 64]
    const uint8_t* __restrict__ SFVT,        // [H_k * n_kt * 128, 2]
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ LSE_log2,
    int T, int H_q, int H_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 64, BK = 64, D_PAD = 128;

    // 33 KB <= 48 KB static SMEM!
    __shared__ __align__(128) uint8_t sK[2][BK * 128];
    __shared__ __align__(128) uint8_t sVT[2][D_PAD * 64];
    __shared__ __align__(128) uint8_t sSFK[2][BK * 4];
    __shared__ __align__(128) uint8_t sSFVT[2][D_PAD * 2];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, lt = lane & 3, t0 = lane & 1;

    int n_qt = (T + BQ - 1) >> 6, n_kt = (T + BK - 1) >> 6;
    int bid = blockIdx.x, qt_rev = bid / H_q, hq = bid - qt_rev * H_q;
    int qt = causal ? (n_qt - 1 - qt_rev) : qt_rev;
    int hk = hq / (H_q / H_k);

    int q0 = qt * BQ, q_row_off = wid * 16;
    int r_hi = q0 + q_row_off + g, r_lo = r_hi + 8;

    // Load Q into sK[0] temp -> RF!
    int64_t qid = (int64_t)hq * n_qt + qt;
    const uint8_t* q_src = Q_fp8 + qid * (BQ * 128);
    const uint8_t* sfq_src = SFQ + qid * (BQ * 4);
    #pragma unroll
    for (int i = tid; i < 512; i += 128) {
        int r = i >> 3, cb = (i & 7) << 4;
        attn_cp_async_cg_16(&sK[0][swz_strip64(r, cb, BQ)], q_src + r * 128 + cb);
    }
    if (tid < 16) attn_cp_async_cg_16(&sSFK[0][tid * 16], sfq_src + tid * 16);
    attn_cp_async_commit();
    attn_cp_async_wait_all();
    __syncthreads();

    uint32_t q_reg[4][4];
    uint32_t sfq_u;
    {
        int qlr = q_row_off + (lane & 15), qlc = ((lane >> 4) & 1) << 4;
        #pragma unroll
        for (int dk = 0; dk < 4; ++dk)
            ldmatrix_x4(q_reg[0][dk], q_reg[1][dk], q_reg[2][dk], q_reg[3][dk], &sK[0][swz_strip64(qlr, dk * 32 + qlc, BQ)]);
        sfq_u = *reinterpret_cast<const uint32_t*>(&sSFK[0][(q_row_off + g + 8 * t0) * 4]);
    }
    __syncthreads();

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

    float m_hi = -1e30f, m_lo = -1e30f, l_hi = 0.0f, l_lo = 0.0f;
    if (sink != nullptr) {
        float sv = __bfloat162float(sink[hq]) * LOG2E_F;
        m_hi = sv; m_lo = sv; l_hi = 1.0f; l_lo = 1.0f;
    }
    float o_acc[4][16];
    #pragma unroll
    for (int dn = 0; dn < 16; ++dn) { o_acc[0][dn]=0; o_acc[1][dn]=0; o_acc[2][dn]=0; o_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    bool has_softcap = (softcap > 0.0f);
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    int64_t kv_head_base = (int64_t)hk * n_kt;

    auto issue_kv = [&](int stg, int kt) {
        int64_t kvid = kv_head_base + kt;
        const uint8_t* ks = K_fp8 + kvid * (BK * 128);
        const uint8_t* vts = VT_fp8 + kvid * (D_PAD * 64);
        #pragma unroll
        for (int i = tid; i < 512; i += 128) {
            int rk = i >> 3, cbk = (i & 7) << 4;
            attn_cp_async_cg_16(&sK[stg][swz_strip64(rk, cbk, BK)], ks + rk * 128 + cbk);
            int rv = i >> 2, cbv = (i & 3) << 4;
            attn_cp_async_cg_16(&sVT[stg][swz_fp8<64>(rv, cbv)], vts + rv * 64 + cbv);
        }
        if (tid < 16) {
            attn_cp_async_cg_16(&sSFK[stg][tid * 16], SFK + kvid * (BK * 4) + tid * 16);
            attn_cp_async_cg_16(&sSFVT[stg][tid * 16], SFVT + kvid * (D_PAD * 2) + tid * 16);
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

            float s_acc[4][8];
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }

            uint32_t sfk0 = *reinterpret_cast<const uint32_t*>(&sSFK[buf][(lt * 8 + g) * 4]);
            uint32_t sfk1 = *reinterpret_cast<const uint32_t*>(&sSFK[buf][(32 + lt * 8 + g) * 4]);
            uint32_t b_buf[4][2];

            #define QMMA_DK_PASS(DK_C) do { \
                int col_dk = (DK_C) * 32 + b_lcol; \
                ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], &sK[buf][swz_strip64(b_lrow, col_dk, BK)]); \
                for (int wp = 0; wp < 4; ++wp) { \
                    int cur = wp & 1, nxt = cur ^ 1; \
                    if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], &sK[buf][swz_strip64((wp + 1) * 16 + b_lrow, col_dk, BK)]); \
                    uint32_t q0r=q_reg[0][DK_C], q1r=q_reg[1][DK_C], q2r=q_reg[2][DK_C], q3r=q_reg[3][DK_C]; \
                    if (wp == 0) { qmma_sf_16832_bt<DK_C,0,DK_C,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q0r,q1r,q2r,q3r, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk0); qmma_sf_16832_bt<DK_C,0,DK_C,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q0r,q1r,q2r,q3r, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk0); } \
                    else if (wp == 1) { qmma_sf_16832_bt<DK_C,0,DK_C,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q0r,q1r,q2r,q3r, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk0); qmma_sf_16832_bt<DK_C,0,DK_C,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q0r,q1r,q2r,q3r, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk0); } \
                    else if (wp == 2) { qmma_sf_16832_bt<DK_C,0,DK_C,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q0r,q1r,q2r,q3r, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk1); qmma_sf_16832_bt<DK_C,0,DK_C,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q0r,q1r,q2r,q3r, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk1); } \
                    else { qmma_sf_16832_bt<DK_C,0,DK_C,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q0r,q1r,q2r,q3r, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk1); qmma_sf_16832_bt<DK_C,0,DK_C,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q0r,q1r,q2r,q3r, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk1); } \
                } \
            } while (0)
            QMMA_DK_PASS(0); QMMA_DK_PASS(1); QMMA_DK_PASS(2); QMMA_DK_PASS(3);
            #undef QMMA_DK_PASS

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
                    int kc0 = k0 + wn * 8 + (lt << 1);
                    s_acc[0][wn] = apply_mask(s_acc[0][wn], r_hi, kc0, ds_hi, de_hi);
                    s_acc[1][wn] = apply_mask(s_acc[1][wn], r_hi, kc0+1, ds_hi, de_hi);
                    s_acc[2][wn] = apply_mask(s_acc[2][wn], r_lo, kc0, ds_lo, de_lo);
                    s_acc[3][wn] = apply_mask(s_acc[3][wn], r_lo, kc0+1, ds_lo, de_lo);
                }
            }

            float bm_h0 = attn_quad_max_f32(fmaxf(fmaxf(fmaxf(s_acc[0][0],s_acc[1][0]), fmaxf(s_acc[0][1],s_acc[1][1])), fmaxf(fmaxf(s_acc[0][2],s_acc[1][2]), fmaxf(s_acc[0][3],s_acc[1][3]))));
            float bm_h1 = attn_quad_max_f32(fmaxf(fmaxf(fmaxf(s_acc[0][4],s_acc[1][4]), fmaxf(s_acc[0][5],s_acc[1][5])), fmaxf(fmaxf(s_acc[0][6],s_acc[1][6]), fmaxf(s_acc[0][7],s_acc[1][7]))));
            float bm_l0 = attn_quad_max_f32(fmaxf(fmaxf(fmaxf(s_acc[2][0],s_acc[3][0]), fmaxf(s_acc[2][1],s_acc[3][1])), fmaxf(fmaxf(s_acc[2][2],s_acc[3][2]), fmaxf(s_acc[2][3],s_acc[3][3]))));
            float bm_l1 = attn_quad_max_f32(fmaxf(fmaxf(fmaxf(s_acc[2][4],s_acc[3][4]), fmaxf(s_acc[2][5],s_acc[3][5])), fmaxf(fmaxf(s_acc[2][6],s_acc[3][6]), fmaxf(s_acc[2][7],s_acc[3][7]))));
            float tmax_hi = fmaxf(bm_h0, bm_h1), tmax_lo = fmaxf(bm_l0, bm_l1);
            float m_new_hi = fmaxf(m_hi, tmax_hi), m_new_lo = fmaxf(m_lo, tmax_lo);
            bool dead = ((tmax_hi - m_new_hi) < -18.0f) && ((tmax_lo - m_new_lo) < -18.0f);
            if (!__all_sync(0xffffffffu, dead)) {
                if (m_new_hi > m_hi) {
                    float ah = fast_ex2_f32(m_hi - m_new_hi); l_hi *= ah;
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) { o_acc[0][dn] *= ah; o_acc[1][dn] *= ah; }
                    m_hi = m_new_hi;
                }
                if (m_new_lo > m_lo) {
                    float al = fast_ex2_f32(m_lo - m_new_lo); l_lo *= al;
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) { o_acc[2][dn] *= al; o_acc[3][dn] *= al; }
                    m_lo = m_new_lo;
                }

                float eh0, p2h0, eh1, p2h1, el0, p2l0, el1, p2l1;
                uint32_t sbh0, sbh1, sbl0, sbl1; int ah0, ah1, al0, al1;
                pow2_scale_for_p_block_mxfp8(bm_h0 - m_hi, eh0, sbh0, p2h0, ah0);
                pow2_scale_for_p_block_mxfp8(bm_h1 - m_hi, eh1, sbh1, p2h1, ah1);
                pow2_scale_for_p_block_mxfp8(bm_l0 - m_lo, el0, sbl0, p2l0, al0);
                pow2_scale_for_p_block_mxfp8(bm_l1 - m_lo, el1, sbl1, p2l1, al1);
                uint32_t sfp_reg = (t0 == 0) ? (sbh0 | (sbh1 << 8)) : (sbl0 | (sbl1 << 8));

                uint32_t sfvt[4];
                #pragma unroll
                for (int g32 = 0; g32 < 4; ++g32)
                    sfvt[g32] = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sSFVT[buf][(g32 * 32 + lt * 8 + g) * 2]));

                // kc = 0 (keys 0..31) & kc = 1 (keys 32..63)
                #pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    int wb = kc * 4;
                    float oh = (kc == 0) ? (ah0 ? (m_hi + eh0) : 1e20f) : (ah1 ? (m_hi + eh1) : 1e20f);
                    float ol = (kc == 0) ? (al0 ? (m_lo + el0) : 1e20f) : (al1 ? (m_lo + el1) : 1e20f);
                    float p2h = (kc == 0) ? p2h0 : p2h1;
                    float p2l = (kc == 0) ? p2l0 : p2l1;
                    float ph[8], pl[8];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ph[2*j]   = fast_ex2_f32(s_acc[0][wb+j] - oh);
                        ph[2*j+1] = fast_ex2_f32(s_acc[1][wb+j] - oh);
                        pl[2*j]   = fast_ex2_f32(s_acc[2][wb+j] - ol);
                        pl[2*j+1] = fast_ex2_f32(s_acc[3][wb+j] - ol);
                    }
                    l_hi += attn_quad_sum_f32(p2h * ((ph[0]+ph[1]+ph[2]+ph[3]) + (ph[4]+ph[5]+ph[6]+ph[7])));
                    l_lo += attn_quad_sum_f32(p2l * ((pl[0]+pl[1]+pl[2]+pl[3]) + (pl[4]+pl[5]+pl[6]+pl[7])));

                    uint32_t pa0 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(ph[0],ph[1],ph[2],ph[3]), lane);
                    uint32_t pa1 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(pl[0],pl[1],pl[2],pl[3]), lane);
                    uint32_t pa2 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(ph[4],ph[5],ph[6],ph[7]), lane);
                    uint32_t pa3 = transpose_2x2_u16_quad(cvt_f32x4_to_e4m3x4_u32(pl[4],pl[5],pl[6],pl[7]), lane);

                    int vt_col = kc * 32 + b_lcol;
                    ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], &sVT[buf][swz_fp8<64>(b_lrow, vt_col)]);
                    #pragma unroll
                    for (int dp = 0; dp < 8; ++dp) {
                        int cur = dp & 1, nxt = cur ^ 1;
                        if (dp + 1 < 8) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], &sVT[buf][swz_fp8<64>((dp + 1) * 16 + b_lrow, vt_col)]);
                        int d0 = dp * 2, d1 = d0 + 1;
                        uint32_t sfu = sfvt[dp >> 1];
                        if (kc == 0) {
                            if ((dp & 1) == 0) { qmma_sf_16832_bt<0,0,0,0>(o_acc[0][d0],o_acc[1][d0],o_acc[2][d0],o_acc[3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfu); qmma_sf_16832_bt<0,0,0,1>(o_acc[0][d1],o_acc[1][d1],o_acc[2][d1],o_acc[3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfu); }
                            else               { qmma_sf_16832_bt<0,0,0,2>(o_acc[0][d0],o_acc[1][d0],o_acc[2][d0],o_acc[3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfu); qmma_sf_16832_bt<0,0,0,3>(o_acc[0][d1],o_acc[1][d1],o_acc[2][d1],o_acc[3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfu); }
                        } else {
                            if ((dp & 1) == 0) { qmma_sf_16832_bt<1,0,1,0>(o_acc[0][d0],o_acc[1][d0],o_acc[2][d0],o_acc[3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfu); qmma_sf_16832_bt<1,0,1,1>(o_acc[0][d1],o_acc[1][d1],o_acc[2][d1],o_acc[3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfu); }
                            else               { qmma_sf_16832_bt<1,0,1,2>(o_acc[0][d0],o_acc[1][d0],o_acc[2][d0],o_acc[3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfu); qmma_sf_16832_bt<1,0,1,3>(o_acc[0][d1],o_acc[1][d1],o_acc[2][d1],o_acc[3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfu); }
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

    float inv_l_hi = (l_hi > 1e-20f) ? attn_rcp_f32(l_hi) : 0.0f;
    float inv_l_lo = (l_lo > 1e-20f) ? attn_rcp_f32(l_lo) : 0.0f;
    float lse_hi   = (l_hi > 1e-20f) ? (m_hi + attn_lg2_f32(l_hi)) : -1e30f;
    float lse_lo   = (l_lo > 1e-20f) ? (m_lo + attn_lg2_f32(l_lo)) : -1e30f;
    if (r_hi < T) {
        __nv_bfloat16* dst = O_out + ((int64_t)r_hi * H_q + hq) * D_v;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[0][dn] * inv_l_hi, o_acc[1][dn] * inv_l_hi);
            else if (col < D_v)     dst[col] = __float2bfloat16(o_acc[0][dn] * inv_l_hi);
        }
        if (lt == 0) LSE_log2[(int64_t)r_hi * H_q + hq] = lse_hi;
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = O_out + ((int64_t)r_lo * H_q + hq) * D_v;
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[2][dn] * inv_l_lo, o_acc[3][dn] * inv_l_lo);
            else if (col < D_v)     dst[col] = __float2bfloat16(o_acc[2][dn] * inv_l_lo);
        }
        if (lt == 0) LSE_log2[(int64_t)r_lo * H_q + hq] = lse_lo;
    }
}
