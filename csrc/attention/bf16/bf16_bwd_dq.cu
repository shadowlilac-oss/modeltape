// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// 7B: BF16 HMMA.16816.F32 Zero-Atomic Backward dQ (4 warps = 128 threads, BQ=64, BK=32)
template <int DK_PAD, int DV_PAD, int STAGES>
__device__ __forceinline__ void attn_bf16_bwd_dq_impl(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE_log2,
    const float* __restrict__ Delta,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    int T, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 64, BK = 32;
    constexpr int DK_NT = DK_PAD / 8;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ  = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sdO = sQ  + BQ * DK_PAD;
    __nv_bfloat16* sK  = sdO + BQ * DV_PAD;
    __nv_bfloat16* sV  = sK  + STAGES * BK * DK_PAD;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, lt = lane & 3;
    int n_qt = (T + BQ - 1) / BQ, n_kt = (T + BK - 1) / BK;
    int bid = blockIdx.x, qt_rev = bid / H_q, hq = bid - qt_rev * H_q;
    int qt = causal ? (n_qt - 1 - qt_rev) : qt_rev;
    int hk = hq / (H_q / H_k);

    int q0 = qt * BQ, q_row_off = wid * 16;
    int r_hi = q0 + q_row_off + g, r_lo = r_hi + 8;

    bf16_load_tile_swz<BQ, DK_PAD>(sQ,  Q,  q0, T, H_q, hq, D_k, tid, 128);
    bf16_load_tile_swz<BQ, DV_PAD>(sdO, dO, q0, T, H_q, hq, D_v, tid, 128);
    attn_cp_async_commit();
    attn_cp_async_wait_all();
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
    int kt_start = k_min_cta / BK, kt_end = (k_max_cta + BK - 1) / BK;
    if (kt_start < 0) kt_start = 0;
    if (kt_end > n_kt) kt_end = n_kt;
    bool cta_single_doc = (doc_start == nullptr) || (doc_start[q0 < T ? q0 : (T - 1)] == doc_start[(q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1)]);
    int cta_ds = (doc_start != nullptr) ? doc_start[q0 < T ? q0 : (T - 1)] : 0;
    int cta_de = (doc_end   != nullptr) ? doc_end[q0 < T ? q0 : (T - 1)]   : T;

    float dq_acc[4][DK_NT];
    #pragma unroll
    for (int dn = 0; dn < DK_NT; ++dn) { dq_acc[0][dn]=0; dq_acc[1][dn]=0; dq_acc[2][dn]=0; dq_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    bool has_softcap = (softcap > 0.0f);
    int a_lr = q_row_off + (lane & 15), a_lc = ((lane >> 4) & 1) * 8;
    int b_lr = lane & 7, b_lc = ((lane >> 3) & 1) * 8;
    int kt_lr = lane & 15;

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
            if constexpr (STAGES == 2) {
                if (next_kt < kt_end) {
                    bf16_load_tile_swz<BK, DK_PAD>(sK + (buf ^ 1) * (BK * DK_PAD), K, next_kt * BK, T, H_k, hk, D_k, tid, 128);
                    bf16_load_tile_swz<BK, DV_PAD>(sV + (buf ^ 1) * (BK * DV_PAD), V, next_kt * BK, T, H_k, hk, D_v, tid, 128);
                    attn_cp_async_commit();
                }
            }

            int k0 = kt * BK, k1 = k0 + BK;
            bool is_full = cta_single_doc && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                        && (!causal || (k1 - 1) <= q0)
                        && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);

            __nv_bfloat16* sk_b = sK + buf * (BK * DK_PAD);
            __nv_bfloat16* sv_b = sV + buf * (BK * DV_PAD);

            float s_acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            for (int dk = 0; dk < DK_PAD; dk += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, sQ + swz_bf16_strip64(a_lr, dk + a_lc, BQ));
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, sk_b + swz_bf16_strip64(wn * 8 + b_lr, dk + b_lc, BK));
                    mma_m16n8k16_bf16(s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn], a0, a1, a2, a3, b0, b1);
                }
            }

            float p_eff[4][4];
            float tmax_hi = -1e30f, tmax_lo = -1e30f;
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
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
                p_eff[0][wn] = fast_ex2_f32(s0 - L_hi) * cd0; p_eff[1][wn] = fast_ex2_f32(s1 - L_hi) * cd1;
                p_eff[2][wn] = fast_ex2_f32(s2 - L_lo) * cd2; p_eff[3][wn] = fast_ex2_f32(s3 - L_lo) * cd3;
            }
            tmax_hi = attn_quad_max_f32(tmax_hi);
            tmax_lo = attn_quad_max_f32(tmax_lo);
            if (!__all_sync(0xffffffffu, ((tmax_hi - L_hi) < -24.0f) && ((tmax_lo - L_lo) < -24.0f))) {
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
                for (int dv = 0; dv < DV_PAD; dv += 16) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, sdO + swz_bf16_strip64(a_lr, dv + a_lc, BQ));
                    #pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        uint32_t b0, b1;
                        ldmatrix_x2(b0, b1, sv_b + swz_bf16_strip64(wn * 8 + b_lr, dv + b_lc, BK));
                        mma_m16n8k16_bf16(s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn], a0, a1, a2, a3, b0, b1);
                    }
                }

                uint32_t da[4][2];
                #pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    int w0 = k16 * 2, w1 = w0 + 1;
                    da[0][k16] = f32x2_to_bf16x2(p_eff[0][w0]*(s_acc[0][w0]-D_hi)*sm_scale, p_eff[1][w0]*(s_acc[1][w0]-D_hi)*sm_scale);
                    da[1][k16] = f32x2_to_bf16x2(p_eff[2][w0]*(s_acc[2][w0]-D_lo)*sm_scale, p_eff[3][w0]*(s_acc[3][w0]-D_lo)*sm_scale);
                    da[2][k16] = f32x2_to_bf16x2(p_eff[0][w1]*(s_acc[0][w1]-D_hi)*sm_scale, p_eff[1][w1]*(s_acc[1][w1]-D_hi)*sm_scale);
                    da[3][k16] = f32x2_to_bf16x2(p_eff[2][w1]*(s_acc[2][w1]-D_lo)*sm_scale, p_eff[3][w1]*(s_acc[3][w1]-D_lo)*sm_scale);
                }

                #pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    int k_row = k16 * 16 + kt_lr;
                    #pragma unroll
                    for (int dn = 0; dn < DK_NT; ++dn) {
                        uint32_t b0, b1;
                        ldmatrix_x2_trans(b0, b1, sk_b + swz_bf16_strip64(k_row, dn * 8, BK));
                        mma_m16n8k16_bf16(dq_acc[0][dn], dq_acc[1][dn], dq_acc[2][dn], dq_acc[3][dn],
                                          da[0][k16], da[1][k16], da[2][k16], da[3][k16], b0, b1);
                    }
                }
            }

            if (next_kt < kt_end) {
                if constexpr (STAGES == 2) {
                    attn_cp_async_wait_all();
                    __syncthreads();
                    buf ^= 1;
                } else {
                    __syncthreads();
                    bf16_load_tile_swz<BK, DK_PAD>(sK, K, next_kt * BK, T, H_k, hk, D_k, tid, 128);
                    bf16_load_tile_swz<BK, DV_PAD>(sV, V, next_kt * BK, T, H_k, hk, D_v, tid, 128);
                    attn_cp_async_commit();
                    attn_cp_async_wait_all();
                    __syncthreads();
                }
            }
        }
    }

    if (r_hi < T) {
        __nv_bfloat16* dst = dQ_out + ((int64_t)r_hi * H_q + hq) * D_k;
        #pragma unroll
        for (int dn = 0; dn < DK_NT; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[0][dn], dq_acc[1][dn]);
            else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[0][dn]);
        }
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = dQ_out + ((int64_t)r_lo * H_q + hq) * D_k;
        #pragma unroll
        for (int dn = 0; dn < DK_NT; ++dn) {
            int col = dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[2][dn], dq_acc[3][dn]);
            else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[2][dn]);
        }
    }
}

#define DEF_BF16_BWD_DQ(NAME, DKP, DVP, STG) \
extern "C" __global__ __launch_bounds__(128, 1) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* d_o, \
    const float* lse, const float* delta, const int32_t* ds, const int32_t* de, __nv_bfloat16* dq, \
    int T, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap \
) { attn_bf16_bwd_dq_impl<DKP, DVP, STG>(q,k,v,d_o,lse,delta,ds,de,dq,T,Hq,Hk,Dk,Dv,causal,win,scale,cap); }

DEF_BF16_BWD_DQ(mt_attn_bf16_bwd_dq_64_64,   64,  64,  2)
DEF_BF16_BWD_DQ(mt_attn_bf16_bwd_dq_128_128, 128, 128, 2)
DEF_BF16_BWD_DQ(mt_attn_bf16_bwd_dq_192_128, 192, 128, 2)
DEF_BF16_BWD_DQ(mt_attn_bf16_bwd_dq_256_256, 256, 256, 1)
