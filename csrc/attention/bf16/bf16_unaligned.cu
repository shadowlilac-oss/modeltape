// SM121A (Blackwell GB10) Unaligned-Dim BF16 Flex-Attention Fallbacks (Fwd, Bwd dQ, Bwd dKV).
// Handles rare non-8-aligned D_k / D_v or non-16B-aligned pointers up to (DK_PAD=576, DV_PAD=512).
// Kept out of TMA hot-path compilation units so TMA files stay compact and well under audit caps.

#include "attention/bf16/bf16_common.cuh"

template <int DK_PAD, int DV_PAD, int BQ, int BK, int WARP_M = 4, int WARP_D = 1>
__device__ __forceinline__ void bf16_fwd_unaligned_impl(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K, const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ sink, const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out, float* __restrict__ LSE_log2,
    int T, int H_q, int H_k, int D_k, int D_v, int causal, int window_size, float sm_scale, float softcap
) {
    constexpr int NTHR = WARP_M * WARP_D * 32;
    constexpr int DK_WARP = DK_PAD / WARP_D;
    constexpr int DV_WARP = DV_PAD / WARP_D;
    constexpr int DK_K16 = DK_WARP / 16;
    constexpr int DV_NT = DV_WARP / 8;
    constexpr int BK_NT = BK / 8;
    constexpr int BK_K16 = BK / 16;
    int bid = blockIdx.x;
    int n_qt = (T + BQ - 1) / BQ;
    int G = H_q / H_k;
    int per_hk = n_qt * G;
    int hk = bid / per_hk;
    int rem = bid - hk * per_hk;
    int qt = rem / G;
    int hq = hk * G + (rem - qt * G);
    int q0 = qt * BQ;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (WARP_D == 1) ? wid : (wid / WARP_D);
    int wd = (WARP_D == 1) ? 0   : (wid - wm * WARP_D);
    int dk_off = wd * DK_WARP;
    int dv_off = wd * DV_WARP;
    int g = lane >> 2;
    int lt = lane & 3;
    int r_hi = q0 + wm * 16 + g;
    int r_lo = r_hi + 8;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sK = sQ + BQ * DK_PAD;
    __nv_bfloat16* sV = sK + BK * DK_PAD;
    float* sRed = reinterpret_cast<float*>(sV + BK * DV_PAD);

    bf16_load_tile_swz<BQ, DK_PAD>(sQ, Q, q0, T, H_q, hq, D_k, tid, NTHR);
    attn_cp_async_commit();
    attn_cp_async_wait_all();
    __syncthreads();

    uint32_t q_reg[DK_K16][4];
    int ldm_r = wm * 16 + (lane & 15);
    int ldm_c = ((lane >> 4) & 1) * 8;
    #pragma unroll
    for (int k16 = 0; k16 < DK_K16; ++k16) {
        ptx_ldmatrix_x4_saddr(
            q_reg[k16][0], q_reg[k16][1], q_reg[k16][2], q_reg[k16][3],
            ptx_smem_u32(sQ + swz_bf16_strip64(ldm_r, dk_off + k16 * 16 + ldm_c, BQ))
        );
    }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float sc_cap = (softcap > 0.0f) ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    float m_hi = -1e20f;
    float m_lo = -1e20f;
    float l_hi = 0.0f;
    float l_lo = 0.0f;
    if (sink != nullptr) {
        float sv = __bfloat162float(sink[hq]) * LOG2E_F;
        m_hi = sv;
        m_lo = sv;
        l_hi = 1.0f;
        l_lo = 1.0f;
    }
    float o_acc[4][DV_NT];
    attn_zero_acc4(o_acc);

    int kt_start = 0;
    int kt_end = 0;
    int n_kt = (T + BK - 1) / BK;
    attn_compute_k_range<BQ, BK>(q0, T, n_kt, causal, window_size, doc_start, doc_end, kt_start, kt_end);
    int ds_hi = (doc_start != nullptr && r_hi < T) ? __ldg(&doc_start[r_hi]) : 0;
    int de_hi = (doc_end   != nullptr && r_hi < T) ? __ldg(&doc_end[r_hi])   : T;
    int ds_lo = (doc_start != nullptr && r_lo < T) ? __ldg(&doc_start[r_lo]) : 0;
    int de_lo = (doc_end   != nullptr && r_lo < T) ? __ldg(&doc_end[r_lo])   : T;

    for (int kt = kt_start; kt < kt_end; ++kt) {
        int k0 = kt * BK;
        __syncthreads();
        bf16_load_tile_swz<BK, DK_PAD>(sK, K, k0, T, H_k, hk, D_k, tid, NTHR);
        bf16_load_tile_swz<BK, DV_PAD>(sV, V, k0, T, H_k, hk, D_v, tid, NTHR);
        attn_cp_async_commit();
        attn_cp_async_wait_all();
        __syncthreads();

        float s_acc[4][BK_NT];
        attn_zero_acc4(s_acc);
        #pragma unroll
        for (int k16 = 0; k16 < DK_K16; ++k16) {
            #pragma unroll
            for (int wn = 0; wn < BK_NT; ++wn) {
                uint32_t b0;
                uint32_t b1;
                ptx_ldmatrix_x2_saddr(
                    b0, b1,
                    ptx_smem_u32(sK + swz_bf16_strip64(wn * 8 + (lane & 7), dk_off + k16 * 16 + ((lane >> 3) & 1) * 8, BK))
                );
                mma_m16n8k16_bf16(
                    s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn],
                    q_reg[k16][0], q_reg[k16][1], q_reg[k16][2], q_reg[k16][3], b0, b1
                );
            }
        }
        if constexpr (WARP_D > 1) {
            bf16_reduce_wd<WARP_D, BK_NT, true>(s_acc, sRed, wm, wd, lane);
        }
        float tmax_hi = -1e30f;
        float tmax_lo = -1e30f;
        #pragma unroll
        for (int wn = 0; wn < BK_NT; ++wn) {
            int kc0 = k0 + wn * 8 + (lt << 1);
            if (softcap > 0.0f) {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    s_acc[e][wn] = softcap_log2 * fast_tanh_f32(s_acc[e][wn] * sc_cap);
                }
            } else {
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    s_acc[e][wn] *= sm_scale_log2;
                }
            }
            s_acc[0][wn] = attn_apply_mask_fwd(s_acc[0][wn], r_hi, kc0,     ds_hi, de_hi, T, causal, window_size, -1e30f);
            s_acc[1][wn] = attn_apply_mask_fwd(s_acc[1][wn], r_hi, kc0 + 1, ds_hi, de_hi, T, causal, window_size, -1e30f);
            s_acc[2][wn] = attn_apply_mask_fwd(s_acc[2][wn], r_lo, kc0,     ds_lo, de_lo, T, causal, window_size, -1e30f);
            s_acc[3][wn] = attn_apply_mask_fwd(s_acc[3][wn], r_lo, kc0 + 1, ds_lo, de_lo, T, causal, window_size, -1e30f);
            tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
            tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
        }
        tmax_hi = attn_quad_max_f32(tmax_hi);
        tmax_lo = attn_quad_max_f32(tmax_lo);
        float m_new_hi = fmaxf(m_hi, tmax_hi);
        float m_new_lo = fmaxf(m_lo, tmax_lo);
        bool active = __any_sync(
            0xffffffffu,
            ((tmax_hi > -1e20f) && ((tmax_hi - m_new_hi) >= -24.0f))
                || ((tmax_lo > -1e20f) && ((tmax_lo - m_new_lo) >= -24.0f))
        );
        if (active) {
            if (m_new_hi > m_hi) {
                float ah = (m_hi > -1e20f) ? fast_ex2_f32(m_hi - m_new_hi) : 0.0f;
                l_hi *= ah;
                for (int dn = 0; dn < DV_NT; ++dn) {
                    o_acc[0][dn] *= ah;
                    o_acc[1][dn] *= ah;
                }
                m_hi = m_new_hi;
            }
            if (m_new_lo > m_lo) {
                float al = (m_lo > -1e20f) ? fast_ex2_f32(m_lo - m_new_lo) : 0.0f;
                l_lo *= al;
                for (int dn = 0; dn < DV_NT; ++dn) {
                    o_acc[2][dn] *= al;
                    o_acc[3][dn] *= al;
                }
                m_lo = m_new_lo;
            }
            float sh = 0.0f;
            float sl = 0.0f;
            #pragma unroll
            for (int k16 = 0; k16 < BK_K16; ++k16) {
                int w0 = k16 * 2;
                int w1 = w0 + 1;
                float p0 = fast_ex2_f32(s_acc[0][w0] - m_hi);
                float p1 = fast_ex2_f32(s_acc[1][w0] - m_hi);
                float p2 = fast_ex2_f32(s_acc[2][w0] - m_lo);
                float p3 = fast_ex2_f32(s_acc[3][w0] - m_lo);
                float p4 = fast_ex2_f32(s_acc[0][w1] - m_hi);
                float p5 = fast_ex2_f32(s_acc[1][w1] - m_hi);
                float p6 = fast_ex2_f32(s_acc[2][w1] - m_lo);
                float p7 = fast_ex2_f32(s_acc[3][w1] - m_lo);
                sh += (p0 + p1) + (p4 + p5);
                sl += (p2 + p3) + (p6 + p7);
                uint32_t a0 = f32x2_to_bf16x2(p0, p1);
                uint32_t a1 = f32x2_to_bf16x2(p2, p3);
                uint32_t a2 = f32x2_to_bf16x2(p4, p5);
                uint32_t a3 = f32x2_to_bf16x2(p6, p7);
                #pragma unroll
                for (int dn = 0; dn < DV_NT; ++dn) {
                    uint32_t b0;
                    uint32_t b1;
                    ptx_ldmatrix_x2_trans_saddr(
                        b0, b1,
                        ptx_smem_u32(sV + swz_bf16_strip64(k16 * 16 + (lane & 15), dv_off + dn * 8, BK))
                    );
                    mma_m16n8k16_bf16(o_acc[0][dn], o_acc[1][dn], o_acc[2][dn], o_acc[3][dn], a0, a1, a2, a3, b0, b1);
                }
            }
            l_hi += attn_quad_sum_f32(sh);
            l_lo += attn_quad_sum_f32(sl);
        }
    }
    float inv_l_hi = (l_hi > 1e-20f) ? attn_rcp_f32(l_hi) : 0.0f;
    float inv_l_lo = (l_lo > 1e-20f) ? attn_rcp_f32(l_lo) : 0.0f;
    bf16_store_pair<DV_NT, true>(O_out, o_acc, inv_l_hi, inv_l_lo, r_hi, r_lo, T, H_q, hq, dv_off, D_v, lt);
    if (wd == 0 && lt == 0) {
        if (r_hi < T) {
            float v_hi = (l_hi > 1e-20f) ? (m_hi + attn_lg2_f32(l_hi)) : 1e30f;
            st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(r_hi) * H_q + hq, v_hi);
        }
        if (r_lo < T) {
            float v_lo = (l_lo > 1e-20f) ? (m_lo + attn_lg2_f32(l_lo)) : 1e30f;
            st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(r_lo) * H_q + hq, v_lo);
        }
    }
}

template <int DK_PAD, int DV_PAD, int BQ = 64, int BK = 32, int WARP_M = 4, int WARP_D = 1>
__device__ __forceinline__ void bf16_bwd_dq_unaligned_impl(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE_log2, const float* __restrict__ Delta,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    int T, int H_q, int H_k, int D_k, int D_v, int causal, int window_size, float sm_scale, float softcap
) {
    constexpr int NTHR = WARP_M * WARP_D * 32;
    constexpr int DK_WARP = DK_PAD / WARP_D;
    constexpr int DV_WARP = DV_PAD / WARP_D;
    constexpr int DK_K16 = DK_WARP / 16;
    constexpr int DV_K16 = DV_WARP / 16;
    constexpr int DK_NT = DK_WARP / 8;
    constexpr int BK_NT = BK / 8;
    constexpr int BK_K16 = BK / 16;
    int bid = blockIdx.x;
    int n_qt = (T + BQ - 1) / BQ;
    int G = H_q / H_k;
    int per_hk = n_qt * G;
    int hk = bid / per_hk;
    int rem = bid - hk * per_hk;
    int qt = rem / G;
    int hq = hk * G + (rem - qt * G);
    int q0 = qt * BQ;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wm = (WARP_D == 1) ? wid : (wid / WARP_D);
    int wd = (WARP_D == 1) ? 0   : (wid - wm * WARP_D);
    int dk_off = wd * DK_WARP;
    int dv_off = wd * DV_WARP;
    int g = lane >> 2;
    int lt = lane & 3;
    int r_hi = q0 + wm * 16 + g;
    int r_lo = r_hi + 8;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ  = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sdO = sQ + BQ * DK_PAD;
    __nv_bfloat16* sK  = sdO + BQ * DV_PAD;
    __nv_bfloat16* sV  = sK + BK * DK_PAD;
    float* sRed = reinterpret_cast<float*>(sV + BK * DV_PAD);

    bf16_load_tile_swz<BQ, DK_PAD>(sQ,  Q,  q0, T, H_q, hq, D_k, tid, NTHR);
    bf16_load_tile_swz<BQ, DV_PAD>(sdO, dO, q0, T, H_q, hq, D_v, tid, NTHR);
    attn_cp_async_commit();
    attn_cp_async_wait_all();
    __syncthreads();

    float lse_hi = (r_hi < T) ? LSE_log2[static_cast<int64_t>(r_hi) * H_q + hq] : 1e30f;
    float lse_lo = (r_lo < T) ? LSE_log2[static_cast<int64_t>(r_lo) * H_q + hq] : 1e30f;
    float dlt_hi = (r_hi < T) ? Delta   [static_cast<int64_t>(r_hi) * H_q + hq] : 0.0f;
    float dlt_lo = (r_lo < T) ? Delta   [static_cast<int64_t>(r_lo) * H_q + hq] : 0.0f;
    float sm_scale_log2 = sm_scale * LOG2E_F;
    float sc_cap = (softcap > 0.0f) ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    float dq_acc[4][DK_NT];
    attn_zero_acc4(dq_acc);

    int kt_start = 0;
    int kt_end = 0;
    int n_kt = (T + BK - 1) / BK;
    attn_compute_k_range<BQ, BK>(q0, T, n_kt, causal, window_size, doc_start, doc_end, kt_start, kt_end);
    int ldm_r = wm * 16 + (lane & 15);
    int ldm_c = ((lane >> 4) & 1) * 8;
    for (int kt = kt_start; kt < kt_end; ++kt) {
        int k0 = kt * BK;
        __syncthreads();
        bf16_load_tile_swz<BK, DK_PAD>(sK, K, k0, T, H_k, hk, D_k, tid, NTHR);
        bf16_load_tile_swz<BK, DV_PAD>(sV, V, k0, T, H_k, hk, D_v, tid, NTHR);
        attn_cp_async_commit();
        attn_cp_async_wait_all();
        __syncthreads();

        float s_acc[4][BK_NT];
        float dp_acc[4][BK_NT];
        attn_zero_acc4(s_acc);
        attn_zero_acc4(dp_acc);
        for (int k16 = 0; k16 < DK_K16; ++k16) {
            uint32_t a0;
            uint32_t a1;
            uint32_t a2;
            uint32_t a3;
            ptx_ldmatrix_x4_saddr(
                a0, a1, a2, a3, ptx_smem_u32(sQ + swz_bf16_strip64(ldm_r, dk_off + k16 * 16 + ldm_c, BQ))
            );
            for (int wn = 0; wn < BK_NT; ++wn) {
                uint32_t b0;
                uint32_t b1;
                ptx_ldmatrix_x2_saddr(
                    b0, b1,
                    ptx_smem_u32(sK + swz_bf16_strip64(wn * 8 + (lane & 7), dk_off + k16 * 16 + ((lane >> 3) & 1) * 8, BK))
                );
                mma_m16n8k16_bf16(s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn], a0, a1, a2, a3, b0, b1);
            }
        }
        if constexpr (WARP_D > 1) {
            bf16_reduce_wd<WARP_D, BK_NT, true>(s_acc, sRed, wm, wd, lane);
        }
        for (int k16 = 0; k16 < DV_K16; ++k16) {
            uint32_t a0;
            uint32_t a1;
            uint32_t a2;
            uint32_t a3;
            ptx_ldmatrix_x4_saddr(
                a0, a1, a2, a3, ptx_smem_u32(sdO + swz_bf16_strip64(ldm_r, dv_off + k16 * 16 + ldm_c, BQ))
            );
            for (int wn = 0; wn < BK_NT; ++wn) {
                uint32_t b0;
                uint32_t b1;
                ptx_ldmatrix_x2_saddr(
                    b0, b1,
                    ptx_smem_u32(sV + swz_bf16_strip64(wn * 8 + (lane & 7), dv_off + k16 * 16 + ((lane >> 3) & 1) * 8, BK))
                );
                mma_m16n8k16_bf16(dp_acc[0][wn], dp_acc[1][wn], dp_acc[2][wn], dp_acc[3][wn], a0, a1, a2, a3, b0, b1);
            }
        }
        if constexpr (WARP_D > 1) {
            bf16_reduce_wd<WARP_D, BK_NT, true>(dp_acc, sRed, wm, wd, lane);
        }
        for (int k16 = 0; k16 < BK_K16; ++k16) {
            uint32_t a[4];
            for (int h = 0; h < 2; ++h) {
                int wn = k16 * 2 + h;
                int kc0 = k0 + wn * 8 + (lt << 1);
                float dsv[4];
                for (int e = 0; e < 4; ++e) {
                    int qr = (e < 2) ? r_hi : r_lo;
                    int kc = kc0 + (e & 1);
                    float lse_r = (e < 2) ? lse_hi : lse_lo;
                    float dlt_r = (e < 2) ? dlt_hi : dlt_lo;
                    float s_log2;
                    float cd = 1.0f;
                    if (softcap > 0.0f) {
                        float tv = fast_tanh_f32(s_acc[e][wn] * sc_cap);
                        s_log2 = softcap_log2 * tv;
                        cd = fmaf(-tv, tv, 1.0f);
                    } else {
                        s_log2 = s_acc[e][wn] * sm_scale_log2;
                    }
                    bool m = bf16_is_masked_q(qr, kc, doc_start, doc_end, T, causal, window_size);
                    float p = m ? 0.0f : fast_ex2_f32(s_log2 - lse_r);
                    dsv[e] = p * (dp_acc[e][wn] - dlt_r) * cd;
                }
                a[h * 2 + 0] = f32x2_to_bf16x2(dsv[0], dsv[1]);
                a[h * 2 + 1] = f32x2_to_bf16x2(dsv[2], dsv[3]);
            }
            for (int dn = 0; dn < DK_NT; ++dn) {
                uint32_t b0;
                uint32_t b1;
                ptx_ldmatrix_x2_trans_saddr(
                    b0, b1, ptx_smem_u32(sK + swz_bf16_strip64(k16 * 16 + (lane & 15), dk_off + dn * 8, BK))
                );
                mma_m16n8k16_bf16(
                    dq_acc[0][dn], dq_acc[1][dn], dq_acc[2][dn], dq_acc[3][dn], a[0], a[1], a[2], a[3], b0, b1
                );
            }
        }
    }
    bf16_store_pair<DK_NT, true>(dQ_out, dq_acc, sm_scale, sm_scale, r_hi, r_lo, T, H_q, hq, dk_off, D_k, lt);
}

template <int DK_PAD, int DV_PAD, int BK = 64, int BQ = 32, int WARP_M = 4, int WARP_D = 1>
__device__ __forceinline__ void bf16_bwd_dkv_unaligned_impl(
    const __nv_bfloat16* __restrict__ Q, const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V, const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE_log2, const float* __restrict__ Delta,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dK_out, __nv_bfloat16* __restrict__ dV_out,
    int T, int H_q, int H_k, int D_k, int D_v, int causal, int window_size, float sm_scale, float softcap
) {
    constexpr int NTHR = WARP_M * WARP_D * 32;
    constexpr int DK_WARP = DK_PAD / WARP_D;
    constexpr int DV_WARP = DV_PAD / WARP_D;
    constexpr int DK_K16 = DK_WARP / 16;
    constexpr int DV_K16 = DV_WARP / 16;
    constexpr int DK_NT = DK_WARP / 8;
    constexpr int DV_NT = DV_WARP / 8;
    constexpr int BQ_NT = BQ / 8;
    constexpr int BQ_K16 = BQ / 16;
    int bid = blockIdx.x;
    int n_kt = (T + BK - 1) / BK;
    int hk = bid / n_kt;
    int kt = bid - hk * n_kt;
    int k0 = kt * BK;
    int G = H_q / H_k;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int g = lane >> 2;
    int lt = lane & 3;
    int wm = (WARP_D == 1) ? wid : (wid / WARP_D);
    int wd = (WARP_D == 1) ? 0   : (wid - wm * WARP_D);
    int dk_off = wd * DK_WARP;
    int dv_off = wd * DV_WARP;
    int rk_hi = k0 + wm * 16 + g;
    int rk_lo = rk_hi + 8;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sK  = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sV  = sK + BK * DK_PAD;
    __nv_bfloat16* sQ  = sV + BK * DV_PAD;
    __nv_bfloat16* sdO = sQ + BQ * DK_PAD;
    float* sRed = reinterpret_cast<float*>(sdO + BQ * DV_PAD);

    bf16_load_tile_swz<BK, DK_PAD>(sK, K, k0, T, H_k, hk, D_k, tid, NTHR);
    bf16_load_tile_swz<BK, DV_PAD>(sV, V, k0, T, H_k, hk, D_v, tid, NTHR);
    attn_cp_async_commit();
    attn_cp_async_wait_all();
    __syncthreads();

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float sc_cap = (softcap > 0.0f) ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    float dk_acc[4][DK_NT];
    float dv_acc[4][DV_NT];
    attn_zero_acc4(dk_acc);
    attn_zero_acc4(dv_acc);

    int qt_start = 0;
    int qt_end = 0;
    int n_qt = (T + BQ - 1) / BQ;
    attn_compute_q_range<BK, BQ>(k0, T, n_qt, causal, window_size, doc_start, doc_end, qt_start, qt_end);
    int ldm_r = wm * 16 + (lane & 15);
    int ldm_c = ((lane >> 4) & 1) * 8;
    for (int gi = 0; gi < G; ++gi) {
        int hq = hk * G + gi;
        for (int qt = qt_start; qt < qt_end; ++qt) {
            int q0 = qt * BQ;
            __syncthreads();
            bf16_load_tile_swz<BQ, DK_PAD>(sQ,  Q,  q0, T, H_q, hq, D_k, tid, NTHR);
            bf16_load_tile_swz<BQ, DV_PAD>(sdO, dO, q0, T, H_q, hq, D_v, tid, NTHR);
            attn_cp_async_commit();
            attn_cp_async_wait_all();
            __syncthreads();

            float st_acc[4][BQ_NT];
            float dpt_acc[4][BQ_NT];
            attn_zero_acc4(st_acc);
            attn_zero_acc4(dpt_acc);
            for (int k16 = 0; k16 < DK_K16; ++k16) {
                uint32_t a0;
                uint32_t a1;
                uint32_t a2;
                uint32_t a3;
                ptx_ldmatrix_x4_saddr(
                    a0, a1, a2, a3, ptx_smem_u32(sK + swz_bf16_strip64(ldm_r, dk_off + k16 * 16 + ldm_c, BK))
                );
                for (int wn = 0; wn < BQ_NT; ++wn) {
                    uint32_t b0;
                    uint32_t b1;
                    ptx_ldmatrix_x2_saddr(
                        b0, b1,
                        ptx_smem_u32(sQ + swz_bf16_strip64(wn * 8 + (lane & 7), dk_off + k16 * 16 + ((lane >> 3) & 1) * 8, BQ))
                    );
                    mma_m16n8k16_bf16(st_acc[0][wn], st_acc[1][wn], st_acc[2][wn], st_acc[3][wn], a0, a1, a2, a3, b0, b1);
                }
            }
            if constexpr (WARP_D > 1) {
                bf16_reduce_wd<WARP_D, BQ_NT, true>(st_acc, sRed, wm, wd, lane);
            }
            for (int k16 = 0; k16 < DV_K16; ++k16) {
                uint32_t a0;
                uint32_t a1;
                uint32_t a2;
                uint32_t a3;
                ptx_ldmatrix_x4_saddr(
                    a0, a1, a2, a3, ptx_smem_u32(sV + swz_bf16_strip64(ldm_r, dv_off + k16 * 16 + ldm_c, BK))
                );
                for (int wn = 0; wn < BQ_NT; ++wn) {
                    uint32_t b0;
                    uint32_t b1;
                    ptx_ldmatrix_x2_saddr(
                        b0, b1,
                        ptx_smem_u32(sdO + swz_bf16_strip64(wn * 8 + (lane & 7), dv_off + k16 * 16 + ((lane >> 3) & 1) * 8, BQ))
                    );
                    mma_m16n8k16_bf16(dpt_acc[0][wn], dpt_acc[1][wn], dpt_acc[2][wn], dpt_acc[3][wn], a0, a1, a2, a3, b0, b1);
                }
            }
            if constexpr (WARP_D > 1) {
                bf16_reduce_wd<WARP_D, BQ_NT, true>(dpt_acc, sRed, wm, wd, lane);
            }
            for (int k16 = 0; k16 < BQ_K16; ++k16) {
                uint32_t pa[4];
                uint32_t da[4];
                for (int h = 0; h < 2; ++h) {
                    int wn = k16 * 2 + h;
                    int qc0 = q0 + wn * 8 + (lt << 1);
                    int qc1 = qc0 + 1;
                    float l0 = (qc0 < T) ? LSE_log2[static_cast<int64_t>(qc0) * H_q + hq] : 1e30f;
                    float l1 = (qc1 < T) ? LSE_log2[static_cast<int64_t>(qc1) * H_q + hq] : 1e30f;
                    float d0 = (qc0 < T) ? Delta   [static_cast<int64_t>(qc0) * H_q + hq] : 0.0f;
                    float d1 = (qc1 < T) ? Delta   [static_cast<int64_t>(qc1) * H_q + hq] : 0.0f;
                    float pv[4];
                    float dsv[4];
                    for (int e = 0; e < 4; ++e) {
                        int kr = (e < 2) ? rk_hi : rk_lo;
                        int qc = (e & 1) ? qc1 : qc0;
                        float lq = (e & 1) ? l1 : l0;
                        float dq = (e & 1) ? d1 : d0;
                        float s_log2;
                        float cd = 1.0f;
                        if (softcap > 0.0f) {
                            float tv = fast_tanh_f32(st_acc[e][wn] * sc_cap);
                            s_log2 = softcap_log2 * tv;
                            cd = fmaf(-tv, tv, 1.0f);
                        } else {
                            s_log2 = st_acc[e][wn] * sm_scale_log2;
                        }
                        bool m = bf16_is_masked_dkv(qc, kr, doc_start, doc_end, T, causal, window_size);
                        float p = m ? 0.0f : fast_ex2_f32(s_log2 - lq);
                        pv[e] = p;
                        dsv[e] = p * (dpt_acc[e][wn] - dq) * cd;
                    }
                    pa[h * 2 + 0] = f32x2_to_bf16x2(pv[0], pv[1]);
                    pa[h * 2 + 1] = f32x2_to_bf16x2(pv[2], pv[3]);
                    da[h * 2 + 0] = f32x2_to_bf16x2(dsv[0], dsv[1]);
                    da[h * 2 + 1] = f32x2_to_bf16x2(dsv[2], dsv[3]);
                }
                for (int dn = 0; dn < DV_NT; ++dn) {
                    uint32_t b0;
                    uint32_t b1;
                    ptx_ldmatrix_x2_trans_saddr(
                        b0, b1, ptx_smem_u32(sdO + swz_bf16_strip64(k16 * 16 + (lane & 15), dv_off + dn * 8, BQ))
                    );
                    mma_m16n8k16_bf16(
                        dv_acc[0][dn], dv_acc[1][dn], dv_acc[2][dn], dv_acc[3][dn], pa[0], pa[1], pa[2], pa[3], b0, b1
                    );
                }
                for (int dn = 0; dn < DK_NT; ++dn) {
                    uint32_t b0;
                    uint32_t b1;
                    ptx_ldmatrix_x2_trans_saddr(
                        b0, b1, ptx_smem_u32(sQ + swz_bf16_strip64(k16 * 16 + (lane & 15), dk_off + dn * 8, BQ))
                    );
                    mma_m16n8k16_bf16(
                        dk_acc[0][dn], dk_acc[1][dn], dk_acc[2][dn], dk_acc[3][dn], da[0], da[1], da[2], da[3], b0, b1
                    );
                }
            }
        }
    }
    bf16_store_pair<DK_NT, true>(dK_out, dk_acc, sm_scale, sm_scale, rk_hi, rk_lo, T, H_k, hk, dk_off, D_k, lt);
    bf16_store_pair<DV_NT, false>(dV_out, dv_acc, 1.0f, 1.0f, rk_hi, rk_lo, T, H_k, hk, dv_off, D_v, lt);
}

#define DEF_BF16_FWD_UNALIGNED(NAME, DKP, DVP, BQ, BK, WM, WD) \
extern "C" __global__ __launch_bounds__(128, 1) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, \
    const __nv_bfloat16* sink, const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse, \
    int T, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap \
) { \
    bf16_fwd_unaligned_impl<DKP, DVP, BQ, BK, WM, WD>(q, k, v, sink, ds, de, o, lse, T, Hq, Hk, Dk, Dv, causal, win, scale, cap); \
}

#define DEF_BF16_DQ_UNALIGNED(NAME, DKP, DVP, BQ, BK, WM, WD) \
extern "C" __global__ __launch_bounds__(128, 1) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* d_o, \
    const float* lse, const float* dlt, const int32_t* ds, const int32_t* de, __nv_bfloat16* dq, \
    int T, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap \
) { \
    bf16_bwd_dq_unaligned_impl<DKP, DVP, BQ, BK, WM, WD>(q, k, v, d_o, lse, dlt, ds, de, dq, T, Hq, Hk, Dk, Dv, causal, win, scale, cap); \
}

#define DEF_BF16_DKV_UNALIGNED(NAME, DKP, DVP, BK, BQ, WM, WD) \
extern "C" __global__ __launch_bounds__(128, 1) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* d_o, \
    const float* lse, const float* dlt, const int32_t* ds, const int32_t* de, __nv_bfloat16* dk, __nv_bfloat16* dv, \
    int T, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap \
) { \
    bf16_bwd_dkv_unaligned_impl<DKP, DVP, BK, BQ, WM, WD>(q, k, v, d_o, lse, dlt, ds, de, dk, dv, T, Hq, Hk, Dk, Dv, causal, win, scale, cap); \
}

DEF_BF16_FWD_UNALIGNED(mt_attn_bf16_fwd_unaligned_128,     128, 128, 64, 32, 4, 1)
DEF_BF16_FWD_UNALIGNED(mt_attn_bf16_fwd_unaligned_256,     256, 256, 64, 32, 4, 1)
DEF_BF16_FWD_UNALIGNED(mt_attn_bf16_fwd_unaligned_512,     512, 512, 16, 16, 1, 4)
DEF_BF16_FWD_UNALIGNED(mt_attn_bf16_fwd_unaligned_576_512, 576, 512, 16, 16, 1, 4)

DEF_BF16_DQ_UNALIGNED(mt_attn_bf16_bwd_dq_unaligned_128,     128, 128, 64, 32, 4, 1)
DEF_BF16_DQ_UNALIGNED(mt_attn_bf16_bwd_dq_unaligned_256,     256, 256, 64, 32, 4, 1)
DEF_BF16_DQ_UNALIGNED(mt_attn_bf16_bwd_dq_unaligned_512,     512, 512, 16, 16, 1, 4)
DEF_BF16_DQ_UNALIGNED(mt_attn_bf16_bwd_dq_unaligned_576_512, 576, 512, 16, 16, 1, 4)

DEF_BF16_DKV_UNALIGNED(mt_attn_bf16_bwd_dkv_unaligned_128,     128, 128, 64, 32, 4, 1)
DEF_BF16_DKV_UNALIGNED(mt_attn_bf16_bwd_dkv_unaligned_256,     256, 256, 32, 32, 2, 2)
DEF_BF16_DKV_UNALIGNED(mt_attn_bf16_bwd_dkv_unaligned_512,     512, 512, 16, 16, 1, 4)
DEF_BF16_DKV_UNALIGNED(mt_attn_bf16_bwd_dkv_unaligned_576_512, 576, 512, 16, 16, 1, 4)
