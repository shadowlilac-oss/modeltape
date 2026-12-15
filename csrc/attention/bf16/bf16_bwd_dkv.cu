// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// 7C: BF16 HMMA.16816.F32 Zero-Atomic GQA-Native Backward dKV (BK=64 or 32, BQ=32)
// WARP_D=1 (4 warps = 128 thr) for D<=128; WARP_D=2 for 192/128 (BK=64, 8 warps) & 256/256 (BK=32, 4 warps)!
template <int DK_PAD, int DV_PAD, int BK, int WARP_D, int STAGES>
__device__ __forceinline__ void attn_bf16_bwd_dkv_impl(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ LSE_log2,
    const float* __restrict__ Delta,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dK_out,
    __nv_bfloat16* __restrict__ dV_out,
    int T, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 32;
    constexpr int WARP_M   = BK / 16;
    constexpr int NTHREADS = WARP_M * WARP_D * 32;
    constexpr int DK_WARP  = DK_PAD / WARP_D;
    constexpr int DV_WARP  = DV_PAD / WARP_D;
    constexpr int DK_NT    = DK_WARP / 8;
    constexpr int DV_NT    = DV_WARP / 8;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sK  = reinterpret_cast<__nv_bfloat16*>(smem_raw);
    __nv_bfloat16* sV  = sK  + BK * DK_PAD;
    __nv_bfloat16* sQ  = sV  + BK * DV_PAD;
    __nv_bfloat16* sdO = sQ  + STAGES * BQ * DK_PAD;
    float* sL          = reinterpret_cast<float*>(sdO + STAGES * BQ * DV_PAD);
    float* sD          = sL + STAGES * BQ;
    float* sRed        = sD + STAGES * BQ; // [WARP_M][2][2][32][4] when WARP_D==2

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wm = (WARP_D == 1) ? wid : (wid >> 1);
    int wd = (WARP_D == 1) ? 0   : (wid & 1);
    int g = lane >> 2, lt = lane & 3;

    int n_qt = (T + BQ - 1) / BQ, n_kt = (T + BK - 1) / BK;
    int G = H_q / H_k;
    int bid = blockIdx.x, kt = bid / H_k, hk = bid - kt * H_k;

    int k0 = kt * BK, k_row_off = wm * 16;
    int rk_hi = k0 + k_row_off + g, rk_lo = rk_hi + 8;

    bf16_load_tile_swz<BK, DK_PAD>(sK, K, k0, T, H_k, hk, D_k, tid, NTHREADS);
    bf16_load_tile_swz<BK, DV_PAD>(sV, V, k0, T, H_k, hk, D_v, tid, NTHREADS);
    attn_cp_async_commit();
    attn_cp_async_wait_all();
    __syncthreads();

    int ds_hi = (doc_start != nullptr && rk_hi < T) ? doc_start[rk_hi] : 0;
    int de_hi = (doc_end   != nullptr && rk_hi < T) ? doc_end[rk_hi]   : T;
    int ds_lo = (doc_start != nullptr && rk_lo < T) ? doc_start[rk_lo] : 0;
    int de_lo = (doc_end   != nullptr && rk_lo < T) ? doc_end[rk_lo]   : T;

    int q_min_cta = causal ? k0 : 0, q_max_cta = T;
    if (window_size > 0) { int wh = k0 + BK - 1 + window_size; if (wh < q_max_cta) q_max_cta = wh; }
    if (doc_start != nullptr) {
        int ds0 = doc_start[k0 < T ? k0 : (T - 1)];
        int de1 = doc_end[(k0 + BK - 1 < T) ? (k0 + BK - 1) : (T - 1)];
        if (ds0 > q_min_cta) q_min_cta = ds0;
        if (de1 < q_max_cta) q_max_cta = de1;
    }
    int qt_start = q_min_cta / BQ, qt_end = (q_max_cta + BQ - 1) / BQ;
    if (qt_start < 0) qt_start = 0;
    if (qt_end > n_qt) qt_end = n_qt;
    int n_qt_act = (qt_end > qt_start) ? (qt_end - qt_start) : 0;
    int total_steps = G * n_qt_act;

    bool cta_single_doc = (doc_start == nullptr) || (doc_start[k0 < T ? k0 : (T - 1)] == doc_start[(k0 + BK - 1 < T) ? (k0 + BK - 1) : (T - 1)]);
    int cta_ds = (doc_start != nullptr) ? doc_start[k0 < T ? k0 : (T - 1)] : 0;
    int cta_de = (doc_end   != nullptr) ? doc_end[k0 < T ? k0 : (T - 1)]   : T;

    float dk_acc[4][DK_NT], dv_acc[4][DV_NT];
    #pragma unroll
    for (int dn = 0; dn < DK_NT; ++dn) { dk_acc[0][dn]=0; dk_acc[1][dn]=0; dk_acc[2][dn]=0; dk_acc[3][dn]=0; }
    #pragma unroll
    for (int dn = 0; dn < DV_NT; ++dn) { dv_acc[0][dn]=0; dv_acc[1][dn]=0; dv_acc[2][dn]=0; dv_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    bool has_softcap = (softcap > 0.0f);
    int a_lr = k_row_off + (lane & 15), a_lc = ((lane >> 4) & 1) * 8;
    int b_lr = lane & 7, b_lc = ((lane >> 3) & 1) * 8;
    int qt_lr = lane & 15;
    int dk_off = wd * DK_WARP, dv_off = wd * DV_WARP;

    auto issue_q = [&](int stg, int step) {
        int gi = step / n_qt_act, qt = qt_start + (step - gi * n_qt_act), hq = hk * G + gi;
        bf16_load_tile_swz<BQ, DK_PAD>(sQ  + stg * (BQ * DK_PAD), Q,  qt * BQ, T, H_q, hq, D_k, tid, NTHREADS);
        bf16_load_tile_swz<BQ, DV_PAD>(sdO + stg * (BQ * DV_PAD), dO, qt * BQ, T, H_q, hq, D_v, tid, NTHREADS);
        if (tid < BQ) {
            int q_tok = qt * BQ + tid;
            if (q_tok < T) {
                sL[stg * BQ + tid] = LSE_log2[(int64_t)q_tok * H_q + hq];
                sD[stg * BQ + tid] = Delta[(int64_t)q_tok * H_q + hq];
            } else {
                sL[stg * BQ + tid] = 1e30f; sD[stg * BQ + tid] = 0.0f;
            }
        }
        attn_cp_async_commit();
    };

    auto reduce_s4_wd = [&](float (&arr)[4][4]) {
        if constexpr (WARP_D == 2) {
            #pragma unroll
            for (int pair = 0; pair < 2; ++pair) {
                int w0 = pair * 2, w1 = w0 + 1;
                *reinterpret_cast<float4*>(sRed + (((wm * 2 + wd) * 2 + 0) * 32 + lane) * 4) = make_float4(arr[0][w0], arr[1][w0], arr[2][w0], arr[3][w0]);
                *reinterpret_cast<float4*>(sRed + (((wm * 2 + wd) * 2 + 1) * 32 + lane) * 4) = make_float4(arr[0][w1], arr[1][w1], arr[2][w1], arr[3][w1]);
                attn_bar_sync(wm + 1, 64);
                float4 p0 = *reinterpret_cast<const float4*>(sRed + (((wm * 2 + (wd ^ 1)) * 2 + 0) * 32 + lane) * 4);
                float4 p1 = *reinterpret_cast<const float4*>(sRed + (((wm * 2 + (wd ^ 1)) * 2 + 1) * 32 + lane) * 4);
                arr[0][w0] += p0.x; arr[1][w0] += p0.y; arr[2][w0] += p0.z; arr[3][w0] += p0.w;
                arr[0][w1] += p1.x; arr[1][w1] += p1.y; arr[2][w1] += p1.z; arr[3][w1] += p1.w;
                attn_bar_sync(wm + 1, 64);
            }
        }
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
            if constexpr (STAGES == 2) {
                if (next_step < total_steps) issue_q(buf ^ 1, next_step);
            }

            int gi = step / n_qt_act, qt = qt_start + (step - gi * n_qt_act);
            int q0 = qt * BQ, q1 = q0 + BQ;
            bool is_full = cta_single_doc && (q0 >= cta_ds) && (q1 <= cta_de) && (q1 <= T) && (k0 + BK <= T)
                        && (!causal || q0 >= (k0 + BK - 1))
                        && (window_size <= 0 || ((q1 - 1) - window_size + 1) <= k0);

            __nv_bfloat16* sq_b  = sQ  + buf * (BQ * DK_PAD);
            __nv_bfloat16* sdo_b = sdO + buf * (BQ * DV_PAD);
            const float* sL_b = sL + buf * BQ;
            const float* sD_b = sD + buf * BQ;

            float st_acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            for (int dk = dk_off; dk < dk_off + DK_WARP; dk += 16) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, sK + swz_bf16_strip64(a_lr, dk + a_lc, BK));
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, sq_b + swz_bf16_strip64(wn * 8 + b_lr, dk + b_lc, BQ));
                    mma_m16n8k16_bf16(st_acc[0][wn], st_acc[1][wn], st_acc[2][wn], st_acc[3][wn], a0, a1, a2, a3, b0, b1);
                }
            }
            reduce_s4_wd(st_acc);

            float p_val[4][4], p_eff[4][4];
            float tmax_p = -1e30f;
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                int qo0 = wn * 8 + (lt << 1), qo1 = qo0 + 1;
                float l0 = sL_b[qo0], l1 = sL_b[qo1];
                float s0, s1, s2, s3, cd0=1.0f, cd1=1.0f, cd2=1.0f, cd3=1.0f;
                if (has_softcap) {
                    float th0=fast_tanh_f32((st_acc[0][wn]*sm_scale)*inv_softcap), th1=fast_tanh_f32((st_acc[1][wn]*sm_scale)*inv_softcap);
                    float th2=fast_tanh_f32((st_acc[2][wn]*sm_scale)*inv_softcap), th3=fast_tanh_f32((st_acc[3][wn]*sm_scale)*inv_softcap);
                    s0=softcap_log2*th0; s1=softcap_log2*th1; s2=softcap_log2*th2; s3=softcap_log2*th3;
                    cd0=1.0f-th0*th0; cd1=1.0f-th1*th1; cd2=1.0f-th2*th2; cd3=1.0f-th3*th3;
                } else {
                    s0=st_acc[0][wn]*sm_scale_log2; s1=st_acc[1][wn]*sm_scale_log2; s2=st_acc[2][wn]*sm_scale_log2; s3=st_acc[3][wn]*sm_scale_log2;
                }
                if (!is_full) {
                    s0 = apply_mask_dkv(s0, q0+qo0, rk_hi, ds_hi, de_hi); s1 = apply_mask_dkv(s1, q0+qo1, rk_hi, ds_hi, de_hi);
                    s2 = apply_mask_dkv(s2, q0+qo0, rk_lo, ds_lo, de_lo); s3 = apply_mask_dkv(s3, q0+qo1, rk_lo, ds_lo, de_lo);
                }
                float d0=s0-l0, d1=s1-l1, d2=s2-l0, d3=s3-l1;
                tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                p_val[0][wn] = fast_ex2_f32(d0); p_val[1][wn] = fast_ex2_f32(d1);
                p_val[2][wn] = fast_ex2_f32(d2); p_val[3][wn] = fast_ex2_f32(d3);
                p_eff[0][wn] = p_val[0][wn]*cd0; p_eff[1][wn] = p_val[1][wn]*cd1;
                p_eff[2][wn] = p_val[2][wn]*cd2; p_eff[3][wn] = p_val[3][wn]*cd3;
            }
            if (!__all_sync(0xffffffffu, attn_quad_max_f32(tmax_p) < -24.0f)) {
                // dV += P^T @ dO
                #pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    int w0 = k16 * 2, w1 = w0 + 1;
                    uint32_t pa0 = f32x2_to_bf16x2(p_val[0][w0], p_val[1][w0]);
                    uint32_t pa1 = f32x2_to_bf16x2(p_val[2][w0], p_val[3][w0]);
                    uint32_t pa2 = f32x2_to_bf16x2(p_val[0][w1], p_val[1][w1]);
                    uint32_t pa3 = f32x2_to_bf16x2(p_val[2][w1], p_val[3][w1]);
                    int do_row = k16 * 16 + qt_lr;
                    #pragma unroll
                    for (int dn = 0; dn < DV_NT; ++dn) {
                        uint32_t b0, b1;
                        ldmatrix_x2_trans(b0, b1, sdo_b + swz_bf16_strip64(do_row, dv_off + dn * 8, BQ));
                        mma_m16n8k16_bf16(dv_acc[0][dn], dv_acc[1][dn], dv_acc[2][dn], dv_acc[3][dn], pa0, pa1, pa2, pa3, b0, b1);
                    }
                }

                // dP^T = V @ dO^T reusing st_acc
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) { st_acc[0][wn]=0; st_acc[1][wn]=0; st_acc[2][wn]=0; st_acc[3][wn]=0; }
                for (int dv = dv_off; dv < dv_off + DV_WARP; dv += 16) {
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, sV + swz_bf16_strip64(a_lr, dv + a_lc, BK));
                    #pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        uint32_t b0, b1;
                        ldmatrix_x2(b0, b1, sdo_b + swz_bf16_strip64(wn * 8 + b_lr, dv + b_lc, BQ));
                        mma_m16n8k16_bf16(st_acc[0][wn], st_acc[1][wn], st_acc[2][wn], st_acc[3][wn], a0, a1, a2, a3, b0, b1);
                    }
                }
                reduce_s4_wd(st_acc);

                // dK += dS^T @ Q
                #pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    int w0 = k16 * 2, w1 = w0 + 1;
                    int qo00 = w0 * 8 + (lt << 1), qo10 = w1 * 8 + (lt << 1);
                    float D00 = sD_b[qo00], D01 = sD_b[qo00+1], D10 = sD_b[qo10], D11 = sD_b[qo10+1];
                    uint32_t da0 = f32x2_to_bf16x2(p_eff[0][w0]*(st_acc[0][w0]-D00)*sm_scale, p_eff[1][w0]*(st_acc[1][w0]-D01)*sm_scale);
                    uint32_t da1 = f32x2_to_bf16x2(p_eff[2][w0]*(st_acc[2][w0]-D00)*sm_scale, p_eff[3][w0]*(st_acc[3][w0]-D01)*sm_scale);
                    uint32_t da2 = f32x2_to_bf16x2(p_eff[0][w1]*(st_acc[0][w1]-D10)*sm_scale, p_eff[1][w1]*(st_acc[1][w1]-D11)*sm_scale);
                    uint32_t da3 = f32x2_to_bf16x2(p_eff[2][w1]*(st_acc[2][w1]-D10)*sm_scale, p_eff[3][w1]*(st_acc[3][w1]-D11)*sm_scale);
                    int q_row = k16 * 16 + qt_lr;
                    #pragma unroll
                    for (int dn = 0; dn < DK_NT; ++dn) {
                        uint32_t b0, b1;
                        ldmatrix_x2_trans(b0, b1, sq_b + swz_bf16_strip64(q_row, dk_off + dn * 8, BQ));
                        mma_m16n8k16_bf16(dk_acc[0][dn], dk_acc[1][dn], dk_acc[2][dn], dk_acc[3][dn], da0, da1, da2, da3, b0, b1);
                    }
                }
            }

            if (next_step < total_steps) {
                if constexpr (STAGES == 2) {
                    attn_cp_async_wait_all();
                    __syncthreads();
                    buf ^= 1;
                } else {
                    __syncthreads();
                    issue_q(0, next_step);
                    attn_cp_async_wait_all();
                    __syncthreads();
                }
            }
        }
    }

    if (rk_hi < T) {
        __nv_bfloat16* dk_d = dK_out + ((int64_t)rk_hi * H_k + hk) * D_k;
        __nv_bfloat16* dv_d = dV_out + ((int64_t)rk_hi * H_k + hk) * D_v;
        #pragma unroll
        for (int dn = 0; dn < DK_NT; ++dn) {
            int col = dk_off + dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dk_d + col) = f32x2_to_bf16x2(dk_acc[0][dn], dk_acc[1][dn]);
            else if (col < D_k)     dk_d[col] = __float2bfloat16(dk_acc[0][dn]);
        }
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            int col = dv_off + dn * 8 + lt * 2;
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[0][dn], dv_acc[1][dn]);
            else if (col < D_v)     dv_d[col] = __float2bfloat16(dv_acc[0][dn]);
        }
    }
    if (rk_lo < T) {
        __nv_bfloat16* dk_d = dK_out + ((int64_t)rk_lo * H_k + hk) * D_k;
        __nv_bfloat16* dv_d = dV_out + ((int64_t)rk_lo * H_k + hk) * D_v;
        #pragma unroll
        for (int dn = 0; dn < DK_NT; ++dn) {
            int col = dk_off + dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dk_d + col) = f32x2_to_bf16x2(dk_acc[2][dn], dk_acc[3][dn]);
            else if (col < D_k)     dk_d[col] = __float2bfloat16(dk_acc[2][dn]);
        }
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            int col = dv_off + dn * 8 + lt * 2;
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dv_d + col) = f32x2_to_bf16x2(dv_acc[2][dn], dv_acc[3][dn]);
            else if (col < D_v)     dv_d[col] = __float2bfloat16(dv_acc[2][dn]);
        }
    }
}

#define DEF_BF16_BWD_DKV(NAME, DKP, DVP, BK, WD, STG, NTHR) \
extern "C" __global__ __launch_bounds__(NTHR, 1) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* d_o, \
    const float* lse, const float* delta, const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* dk, __nv_bfloat16* dv, \
    int T, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap \
) { attn_bf16_bwd_dkv_impl<DKP, DVP, BK, WD, STG>(q,k,v,d_o,lse,delta,ds,de,dk,dv,T,Hq,Hk,Dk,Dv,causal,win,scale,cap); }

DEF_BF16_BWD_DKV(mt_attn_bf16_bwd_dkv_64_64,   64,  64,  64, 1, 2, 128)
DEF_BF16_BWD_DKV(mt_attn_bf16_bwd_dkv_128_128, 128, 128, 64, 2, 2, 256)
DEF_BF16_BWD_DKV(mt_attn_bf16_bwd_dkv_192_128, 192, 128, 64, 2, 2, 256)
DEF_BF16_BWD_DKV(mt_attn_bf16_bwd_dkv_256_256, 256, 256, 32, 2, 1, 128)
