// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// 7A: BF16 HMMA.16816.F32 FlashAttention-2 Forward (4 warps = 128 threads, BQ=64)
template <int DK_PAD, int DV_PAD, int BK>
__device__ __forceinline__ void attn_bf16_fwd_impl(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ LSE_log2,
    int T, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 64;
    constexpr int DV_NT = DV_PAD / 8;
    constexpr int N_SUB = BK / 32; // 1 or 2

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sK = sQ + BQ * DK_PAD;
    __nv_bfloat16* sV = sK + 2 * BK * DK_PAD;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, lt = lane & 3;

    int n_qt = (T + BQ - 1) / BQ;
    int n_kt = (T + BK - 1) / BK;
    int bid = blockIdx.x, qt_rev = bid / H_q, hq = bid - qt_rev * H_q;
    int qt = causal ? (n_qt - 1 - qt_rev) : qt_rev;
    int hk = hq / (H_q / H_k);

    int q0 = qt * BQ, q_row_off = wid * 16;
    int r_hi = q0 + q_row_off + g, r_lo = r_hi + 8;

    // Load Q into resident swizzled sQ
    bf16_load_tile_swz<BQ, DK_PAD>(sQ, Q, q0, T, H_q, hq, D_k, tid, 128);
    attn_cp_async_commit();
    attn_cp_async_wait_all();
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
    int kt_start = k_min_cta / BK, kt_end = (k_max_cta + BK - 1) / BK;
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
    float o_acc[4][DV_NT];
    #pragma unroll
    for (int dn = 0; dn < DV_NT; ++dn) { o_acc[0][dn]=0; o_acc[1][dn]=0; o_acc[2][dn]=0; o_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    bool has_softcap = (softcap > 0.0f);

    int a_lr = q_row_off + (lane & 15);
    int a_lc = ((lane >> 4) & 1) * 8;
    int b_lr = lane & 7;
    int b_lc = ((lane >> 3) & 1) * 8;
    int vt_lr = lane & 15;

    auto apply_mask = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= de) || (k_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };

    if (kt_start < kt_end) {
        int buf = 0;
        bf16_load_tile_swz<BK, DK_PAD>(sK, K, kt_start * BK, T, H_k, hk, D_k, tid, 128);
        bf16_load_tile_swz<BK, DV_PAD>(sV, V, kt_start * BK, T, H_k, hk, D_v, tid, 128);
        attn_cp_async_commit();
        attn_cp_async_wait_all();
        __syncthreads();

        for (int kt = kt_start; kt < kt_end; ++kt) {
            int next_kt = kt + 1;
            if (next_kt < kt_end) {
                bf16_load_tile_swz<BK, DK_PAD>(sK + (buf ^ 1) * (BK * DK_PAD), K, next_kt * BK, T, H_k, hk, D_k, tid, 128);
                bf16_load_tile_swz<BK, DV_PAD>(sV + (buf ^ 1) * (BK * DV_PAD), V, next_kt * BK, T, H_k, hk, D_v, tid, 128);
                attn_cp_async_commit();
            }

            int k0 = kt * BK, k1 = k0 + BK;
            bool is_full = cta_single_doc && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                        && (!causal || (k1 - 1) <= q0)
                        && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);

            __nv_bfloat16* sk_b = sK + buf * (BK * DK_PAD);
            __nv_bfloat16* sv_b = sV + buf * (BK * DV_PAD);

            #pragma unroll
            for (int sub = 0; sub < N_SUB; ++sub) {
                int k_sub = sub * 32;
                float s_acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
                for (int dk = 0; dk < DK_PAD; dk += 16) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, sQ + swz_bf16_strip64(a_lr, dk + a_lc, BQ));
                    #pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        uint32_t b0, b1;
                        ldmatrix_x2(b0, b1, sk_b + swz_bf16_strip64(k_sub + wn * 8 + b_lr, dk + b_lc, BK));
                        mma_m16n8k16_bf16(s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn], a0, a1, a2, a3, b0, b1);
                    }
                }

                float tmax_hi = -1e30f, tmax_lo = -1e30f;
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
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
                        int kc0 = k0 + k_sub + wn * 8 + (lt << 1);
                        s_acc[0][wn] = apply_mask(s_acc[0][wn], r_hi, kc0, ds_hi, de_hi);
                        s_acc[1][wn] = apply_mask(s_acc[1][wn], r_hi, kc0+1, ds_hi, de_hi);
                        s_acc[2][wn] = apply_mask(s_acc[2][wn], r_lo, kc0, ds_lo, de_lo);
                        s_acc[3][wn] = apply_mask(s_acc[3][wn], r_lo, kc0+1, ds_lo, de_lo);
                    }
                    tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
                    tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
                }
                tmax_hi = attn_quad_max_f32(tmax_hi);
                tmax_lo = attn_quad_max_f32(tmax_lo);
                float m_new_hi = fmaxf(m_hi, tmax_hi);
                float m_new_lo = fmaxf(m_lo, tmax_lo);
                if (!__all_sync(0xffffffffu, ((tmax_hi - m_new_hi) < -24.0f) && ((tmax_lo - m_new_lo) < -24.0f))) {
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
                    float sh = 0.0f, sl = 0.0f;
                    uint32_t pa[4][2];
                    #pragma unroll
                    for (int k16 = 0; k16 < 2; ++k16) {
                        int w0 = k16 * 2, w1 = w0 + 1;
                        float p0 = fast_ex2_f32(s_acc[0][w0] - m_hi), p1 = fast_ex2_f32(s_acc[1][w0] - m_hi);
                        float p2 = fast_ex2_f32(s_acc[2][w0] - m_lo), p3 = fast_ex2_f32(s_acc[3][w0] - m_lo);
                        float p4 = fast_ex2_f32(s_acc[0][w1] - m_hi), p5 = fast_ex2_f32(s_acc[1][w1] - m_hi);
                        float p6 = fast_ex2_f32(s_acc[2][w1] - m_lo), p7 = fast_ex2_f32(s_acc[3][w1] - m_lo);
                        sh += (p0 + p1) + (p4 + p5);
                        sl += (p2 + p3) + (p6 + p7);
                        pa[0][k16] = f32x2_to_bf16x2(p0, p1);
                        pa[1][k16] = f32x2_to_bf16x2(p2, p3);
                        pa[2][k16] = f32x2_to_bf16x2(p4, p5);
                        pa[3][k16] = f32x2_to_bf16x2(p6, p7);
                    }
                    l_hi += attn_quad_sum_f32(sh);
                    l_lo += attn_quad_sum_f32(sl);

                    #pragma unroll
                    for (int k16 = 0; k16 < 2; ++k16) {
                        int v_row = k_sub + k16 * 16 + vt_lr;
                        #pragma unroll
                        for (int dn = 0; dn < DV_NT; ++dn) {
                            uint32_t b0, b1;
                            ldmatrix_x2_trans(b0, b1, sv_b + swz_bf16_strip64(v_row, dn * 8, BK));
                            mma_m16n8k16_bf16(o_acc[0][dn], o_acc[1][dn], o_acc[2][dn], o_acc[3][dn],
                                              pa[0][k16], pa[1][k16], pa[2][k16], pa[3][k16], b0, b1);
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
        for (int dn = 0; dn < DV_NT; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[0][dn] * inv_l_hi, o_acc[1][dn] * inv_l_hi);
            else if (col < D_v)     dst[col] = __float2bfloat16(o_acc[0][dn] * inv_l_hi);
        }
        if (lt == 0) LSE_log2[(int64_t)r_hi * H_q + hq] = lse_hi;
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = O_out + ((int64_t)r_lo * H_q + hq) * D_v;
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[2][dn] * inv_l_lo, o_acc[3][dn] * inv_l_lo);
            else if (col < D_v)     dst[col] = __float2bfloat16(o_acc[2][dn] * inv_l_lo);
        }
        if (lt == 0) LSE_log2[(int64_t)r_lo * H_q + hq] = lse_lo;
    }
}

#define DEF_BF16_FWD(NAME, DKP, DVP, BK) \
extern "C" __global__ __launch_bounds__(128, 1) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, \
    const __nv_bfloat16* sink, const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* o, float* lse, int T, int Hq, int Hk, int Dk, int Dv, \
    int causal, int win, float scale, float cap \
) { attn_bf16_fwd_impl<DKP, DVP, BK>(q,k,v,sink,ds,de,o,lse,T,Hq,Hk,Dk,Dv,causal,win,scale,cap); }

DEF_BF16_FWD(mt_attn_bf16_fwd_64_64,   64,  64,  64)
DEF_BF16_FWD(mt_attn_bf16_fwd_128_128, 128, 128, 64)
DEF_BF16_FWD(mt_attn_bf16_fwd_192_128, 192, 128, 32)
DEF_BF16_FWD(mt_attn_bf16_fwd_256_256, 256, 256, 32)
