 // SM121A (Blackwell GB10) AttnRes (Kimi K3 Block Attention Residuals).
 // 256-bit LDG/STG.256 + Single-Pass Reg-Cached (M=1) + Zero-Mat RMSNorm Jacobian + TMA UBLKRED Backward (0 spills).
 // x: [T, D], bank: [T, M, D], w_q: [D] -> out: [T, D]
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

static constexpr int ATTNRES_MAX_K = 65;

extern "C" __global__ void mt_attn_res_fwd(
    const __nv_bfloat16* __restrict__ x, // [T, D]
    const __nv_bfloat16* __restrict__ bank, // [T, M, D]
    const __nv_bfloat16* __restrict__ w_q, // [D]
    __nv_bfloat16* __restrict__ out, // [T, D]
    float* __restrict__ stats_out, // [T, M+1, 3]: (prob, rstd, score) (nullable)
    int T, int M, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int total_k = M + 1;
    int n_blk = ((D & 15) == 0) ? (D >> 4) : 0;
    float inv_D = ptx_rcp_f32(static_cast<float>(D));
    float inv_sqrt_d = fast_rsqrt_f32(static_cast<float>(D));

    if (t < 8 && tid < n_blk) ptx_prefetch_l2_persist(w_q + tid * 16);

    const __nv_bfloat16* xt = x + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* bt = bank + static_cast<int64_t>(t) * M * D;
    __nv_bfloat16* ot = out + static_cast<int64_t>(t) * D;

    __shared__ float s_wdot[8];
    __shared__ float s_wsq[8];
    __shared__ float s_rstd[ATTNRES_MAX_K];
    __shared__ float s_scores[ATTNRES_MAX_K];
    __shared__ float s_probs[ATTNRES_MAX_K];

     // Fast single-pass register-cached path when M == 1 && D <= 8192 && D % 16 == 0.
    if (M == 1 && n_blk <= bdim * 2 && (D & 15) == 0) {
        u32x8 xp0 = {0, 0, 0, 0, 0, 0, 0, 0}, bp0 = {0, 0, 0, 0, 0, 0, 0, 0};
        u32x8 xp1 = {0, 0, 0, 0, 0, 0, 0, 0}, bp1 = {0, 0, 0, 0, 0, 0, 0, 0};
        float sq0 = 0.0f, dt0 = 0.0f, sq1 = 0.0f, dt1 = 0.0f;
        if (tid < n_blk) {
            int d0 = tid * 16;
            u32x8 wp = ld_global_256_safe(w_q + d0);
            xp0 = ld_global_256_safe(xt + d0);
            bp0 = ld_global_256_safe(bt + d0);
            float wv[16], xv[16], bv[16];
            ptx_unpack_bf16x16(wp, wv);
            ptx_unpack_bf16x16(xp0, xv);
            ptx_unpack_bf16x16(bp0, bv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                sq0 = __fmaf_rn(xv[i], xv[i], sq0);
                dt0 = __fmaf_rn(xv[i], wv[i], dt0);
                sq1 = __fmaf_rn(bv[i], bv[i], sq1);
                dt1 = __fmaf_rn(bv[i], wv[i], dt1);
            }
        }
        int blk1 = tid + bdim;
        if (blk1 < n_blk) {
            int d1 = blk1 * 16;
            u32x8 wp = ld_global_256_safe(w_q + d1);
            xp1 = ld_global_256_safe(xt + d1);
            bp1 = ld_global_256_safe(bt + d1);
            float wv[16], xv[16], bv[16];
            ptx_unpack_bf16x16(wp, wv);
            ptx_unpack_bf16x16(xp1, xv);
            ptx_unpack_bf16x16(bp1, bv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                sq0 = __fmaf_rn(xv[i], xv[i], sq0);
                dt0 = __fmaf_rn(xv[i], wv[i], dt0);
                sq1 = __fmaf_rn(bv[i], bv[i], sq1);
                dt1 = __fmaf_rn(bv[i], wv[i], dt1);
            }
        }
        sq0 = block_reduce_sum_256(sq0);
        dt0 = block_reduce_sum_256(dt0);
        sq1 = block_reduce_sum_256(sq1);
        dt1 = block_reduce_sum_256(dt1);
        if (tid == 0) {
            float r0 = fast_rsqrt_f32(sq0 * inv_D + eps);
            float r1 = fast_rsqrt_f32(sq1 * inv_D + eps);
            float s0 = dt0 * r0 * inv_sqrt_d;
            float s1 = dt1 * r1 * inv_sqrt_d;
            float mx = fmaxf(s0, s1);
            float e0 = fast_ex2_f32((s0 - mx) * LOG2E_F);
            float e1 = fast_ex2_f32((s1 - mx) * LOG2E_F);
            float inv_e = ptx_rcp_f32(e0 + e1);
            float p0 = e0 * inv_e;
            float p1 = e1 * inv_e;
            s_probs[0] = p0;
            s_probs[1] = p1;
            if (stats_out != nullptr) {
                float* stp = stats_out + static_cast<int64_t>(t) * 6;
                stp[0] = p0;
                stp[1] = r0;
                stp[2] = s0;
                stp[3] = p1;
                stp[4] = r1;
                stp[5] = s1;
            }
        }
        __syncthreads();
        float p0 = s_probs[0], p1 = s_probs[1];
        if (tid < n_blk) {
            float xv[16], bv[16], ov[16];
            ptx_unpack_bf16x16(xp0, xv);
            ptx_unpack_bf16x16(bp0, bv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) ov[i] = __fmaf_rn(p1, bv[i], p0 * xv[i]);
            ptx_store_bf16x16(ot + tid * 16, ov);
        }
        if (blk1 < n_blk) {
            float xv[16], bv[16], ov[16];
            ptx_unpack_bf16x16(xp1, xv);
            ptx_unpack_bf16x16(bp1, bv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) ov[i] = __fmaf_rn(p1, bv[i], p0 * xv[i]);
            ptx_store_bf16x16(ot + blk1 * 16, ov);
        }
        return;
    }

     // Fast register-cached w_q path for multi-block AttnRes when D <= 8192 && D % 16 == 0 (reads w_q ONCE).
    if (n_blk <= bdim * 2 && (D & 15) == 0) {
        u32x8 wp0 = {0, 0, 0, 0, 0, 0, 0, 0}, wp1 = {0, 0, 0, 0, 0, 0, 0, 0};
        if (tid < n_blk) wp0 = ld_global_256_safe(w_q + tid * 16);
        int blk1 = tid + bdim;
        if (blk1 < n_blk) wp1 = ld_global_256_safe(w_q + blk1 * 16);
        for (int m = 0; m < total_k; ++m) {
            const __nv_bfloat16* km = (m == 0) ? xt : (bt + static_cast<int64_t>(m - 1) * D);
            float sq = 0.0f, dot = 0.0f;
            if (tid < n_blk) {
                float wv[16], kv[16];
                ptx_unpack_bf16x16(wp0, wv);
                ptx_load_bf16x16(km + tid * 16, kv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    sq  = __fmaf_rn(kv[i], kv[i], sq);
                    dot = __fmaf_rn(kv[i], wv[i], dot);
                }
            }
            if (blk1 < n_blk) {
                float wv[16], kv[16];
                ptx_unpack_bf16x16(wp1, wv);
                ptx_load_bf16x16(km + blk1 * 16, kv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    sq  = __fmaf_rn(kv[i], kv[i], sq);
                    dot = __fmaf_rn(kv[i], wv[i], dot);
                }
            }
            float ws = warp_reduce_sum(sq);
            float wd = warp_reduce_sum(dot);
            if (lane == 0) {
                s_wsq[wid] = ws;
                s_wdot[wid] = wd;
            }
            __syncthreads();
            if (tid == 0) {
                float ts = s_wsq[0] + s_wsq[1] + s_wsq[2] + s_wsq[3] + s_wsq[4] + s_wsq[5] + s_wsq[6] + s_wsq[7];
                float td = s_wdot[0] + s_wdot[1] + s_wdot[2] + s_wdot[3] + s_wdot[4] + s_wdot[5] + s_wdot[6] + s_wdot[7];
                float rstd = fast_rsqrt_f32(ts * inv_D + eps);
                s_rstd[m] = rstd;
                s_scores[m] = td * rstd * inv_sqrt_d;
            }
            __syncthreads();
        }
    } else {
         // General multi-block path (arbitrary M <= 64, arbitrary D or odd tail).
        for (int m = 0; m < total_k; ++m) {
            const __nv_bfloat16* km = (m == 0) ? xt : (bt + static_cast<int64_t>(m - 1) * D);
            float sq = 0.0f, dot = 0.0f;
            for (int blk = tid; blk < n_blk; blk += bdim) {
                int d0 = blk * 16;
                float wv[16], kv[16];
                ptx_load_bf16x16(w_q + d0, wv);
                ptx_load_bf16x16(km + d0, kv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    sq  = __fmaf_rn(kv[i], kv[i], sq);
                    dot = __fmaf_rn(kv[i], wv[i], dot);
                }
            }
            for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
                float kv = __bfloat162float(km[d]);
                sq  = __fmaf_rn(kv, kv, sq);
                dot = __fmaf_rn(kv, __bfloat162float(w_q[d]), dot);
            }
            float ws = warp_reduce_sum(sq);
            float wd = warp_reduce_sum(dot);
            if (lane == 0) {
                s_wsq[wid] = ws;
                s_wdot[wid] = wd;
            }
            __syncthreads();
            if (tid == 0) {
                int nw = bdim >> 5;
                float ts = 0.0f, td = 0.0f;
                for (int w = 0; w < nw; ++w) {
                    ts += s_wsq[w];
                    td += s_wdot[w];
                }
                float rstd = fast_rsqrt_f32(ts * inv_D + eps);
                s_rstd[m] = rstd;
                s_scores[m] = td * rstd * inv_sqrt_d;
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        float mx = -1e38f;
        for (int m = 0; m < total_k; ++m) mx = fmaxf(mx, s_scores[m]);
        float sm = 0.0f;
        for (int m = 0; m < total_k; ++m) {
            float e = fast_ex2_f32((s_scores[m] - mx) * LOG2E_F);
            s_probs[m] = e;
            sm += e;
        }
        float inv = ptx_rcp_f32(fmaxf(sm, 1e-20f));
        for (int m = 0; m < total_k; ++m) {
            float pm = s_probs[m] * inv;
            s_probs[m] = pm;
            if (stats_out != nullptr) {
                float* stp = stats_out + (static_cast<int64_t>(t) * total_k + m) * 3;
                stp[0] = pm;
                stp[1] = s_rstd[m];
                stp[2] = s_scores[m];
            }
        }
    }
    __syncthreads();

    for (int blk = tid; blk < n_blk; blk += bdim) {
        int d0 = blk * 16;
        float acc[16];
        {
            float p0 = s_probs[0];
            float xv[16];
            ptx_load_bf16x16(xt + d0, xv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = p0 * xv[i];
        }
        for (int m = 0; m < M; ++m) {
            float pm = s_probs[m + 1];
            float kv[16];
            ptx_load_bf16x16(bt + static_cast<int64_t>(m) * D + d0, kv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = __fmaf_rn(pm, kv[i], acc[i]);
        }
        ptx_store_bf16x16(ot + d0, acc);
    }
    for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
        float acc = s_probs[0] * __bfloat162float(xt[d]);
        for (int m = 0; m < M; ++m) {
            acc = __fmaf_rn(s_probs[m + 1], __bfloat162float(bt[static_cast<int64_t>(m) * D + d]), acc);
        }
        ot[d] = __float2bfloat16(acc);
    }
}

 // Persistent 256-bit AttnRes Backward with Zero-Materialization RMSNorm Jacobian + TMA UBLKRED.
extern "C" __global__ void mt_attn_res_bwd(
    const __nv_bfloat16* __restrict__ dy, // [T, D]
    const __nv_bfloat16* __restrict__ x, // [T, D]
    const __nv_bfloat16* __restrict__ bank, // [T, M, D]
    const __nv_bfloat16* __restrict__ w_q, // [D]
    const float* __restrict__ stats_in, // [T, M+1, 3] (nullable -> recomputes cleanly)
    __nv_bfloat16* __restrict__ dx, // [T, D]
    __nv_bfloat16* __restrict__ dbank, // [T, M, D]
    float* __restrict__ dw_q_f32, // [padded >= D, mult of 4] (zeroed)
    int T, int M, int D, float eps, int use_smem_dw
) {
    extern __shared__ float s_dw_q[]; // [D_pad] when use_smem_dw != 0
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int total_k = M + 1;
    int n_blk = ((D & 15) == 0) ? (D >> 4) : 0;
    int D_pad = (D + 3) & ~3;
    float inv_D = ptx_rcp_f32(static_cast<float>(D));
    float inv_sqrt_d = fast_rsqrt_f32(static_cast<float>(D));

    __shared__ float s_w0[8];
    __shared__ float s_w1[8];
    __shared__ float s_w2[8];
    __shared__ float s_rstd[ATTNRES_MAX_K];
    __shared__ float s_scores[ATTNRES_MAX_K];
    __shared__ float s_probs[ATTNRES_MAX_K];
    __shared__ float s_dp[ATTNRES_MAX_K];
    __shared__ float s_dscore[ATTNRES_MAX_K];

    if (use_smem_dw) {
        for (int i = tid; i < D_pad; i += bdim) s_dw_q[i] = 0.0f;
        __syncthreads();
    }

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        const __nv_bfloat16* dyt = dy    + static_cast<int64_t>(t) * D;
        const __nv_bfloat16* xt  = x     + static_cast<int64_t>(t) * D;
        const __nv_bfloat16* bt  = bank  + static_cast<int64_t>(t) * M * D;
        __nv_bfloat16* dxt       = dx    + static_cast<int64_t>(t) * D;
        __nv_bfloat16* dbt       = dbank + static_cast<int64_t>(t) * M * D;

        if (stats_in != nullptr) {
            if (tid < total_k) {
                const float* stp = stats_in + (static_cast<int64_t>(t) * total_k + tid) * 3;
                s_probs[tid]  = stp[0];
                s_rstd[tid]   = stp[1];
                s_scores[tid] = stp[2];
            }
            __syncthreads();
            for (int m = 0; m < total_k; ++m) {
                const __nv_bfloat16* km = (m == 0) ? xt : (bt + static_cast<int64_t>(m - 1) * D);
                float dyk = 0.0f;
                for (int blk = tid; blk < n_blk; blk += bdim) {
                    int d0 = blk * 16;
                    float yv[16], kv[16];
                    ptx_load_bf16x16(dyt + d0, yv);
                    ptx_load_bf16x16(km + d0, kv);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) dyk = __fmaf_rn(yv[i], kv[i], dyk);
                }
                for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
                    dyk = __fmaf_rn(__bfloat162float(dyt[d]), __bfloat162float(km[d]), dyk);
                }
                float w = warp_reduce_sum(dyk);
                if (lane == 0) s_w0[wid] = w;
                __syncthreads();
                if (tid == 0) {
                    float tot = 0.0f;
                    int nw = bdim >> 5;
                    for (int ww = 0; ww < nw; ++ww) tot += s_w0[ww];
                    s_dp[m] = tot;
                }
                __syncthreads();
            }
        } else {
            for (int m = 0; m < total_k; ++m) {
                const __nv_bfloat16* km = (m == 0) ? xt : (bt + static_cast<int64_t>(m - 1) * D);
                float sq = 0.0f, dq = 0.0f, dyk = 0.0f;
                for (int blk = tid; blk < n_blk; blk += bdim) {
                    int d0 = blk * 16;
                    float wv[16], kv[16], yv[16];
                    ptx_load_bf16x16(w_q + d0, wv);
                    ptx_load_bf16x16(km + d0, kv);
                    ptx_load_bf16x16(dyt + d0, yv);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        sq  = __fmaf_rn(kv[i], kv[i], sq);
                        dq  = __fmaf_rn(kv[i], wv[i], dq);
                        dyk = __fmaf_rn(kv[i], yv[i], dyk);
                    }
                }
                for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
                    float kv = __bfloat162float(km[d]);
                    sq  = __fmaf_rn(kv, kv, sq);
                    dq  = __fmaf_rn(kv, __bfloat162float(w_q[d]), dq);
                    dyk = __fmaf_rn(kv, __bfloat162float(dyt[d]), dyk);
                }
                float w0 = warp_reduce_sum(sq);
                float w1 = warp_reduce_sum(dq);
                float w2 = warp_reduce_sum(dyk);
                if (lane == 0) {
                    s_w0[wid] = w0;
                    s_w1[wid] = w1;
                    s_w2[wid] = w2;
                }
                __syncthreads();
                if (tid == 0) {
                    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f;
                    int nw = bdim >> 5;
                    for (int ww = 0; ww < nw; ++ww) {
                        t0 += s_w0[ww];
                        t1 += s_w1[ww];
                        t2 += s_w2[ww];
                    }
                    float rstd = fast_rsqrt_f32(t0 * inv_D + eps);
                    s_rstd[m] = rstd;
                    s_scores[m] = t1 * rstd * inv_sqrt_d;
                    s_dp[m] = t2;
                }
                __syncthreads();
            }
            if (tid == 0) {
                float mx = -1e38f;
                for (int m = 0; m < total_k; ++m) mx = fmaxf(mx, s_scores[m]);
                float sm = 0.0f;
                for (int m = 0; m < total_k; ++m) {
                    float e = fast_ex2_f32((s_scores[m] - mx) * LOG2E_F);
                    s_probs[m] = e;
                    sm += e;
                }
                float inv = ptx_rcp_f32(fmaxf(sm, 1e-20f));
                for (int m = 0; m < total_k; ++m) s_probs[m] *= inv;
            }
            __syncthreads();
        }

        if (tid == 0) {
            float p_dp = 0.0f;
            for (int m = 0; m < total_k; ++m) p_dp += s_probs[m] * s_dp[m];
            for (int m = 0; m < total_k; ++m) s_dscore[m] = s_probs[m] * (s_dp[m] - p_dp);
        }
        __syncthreads();

         // Single vectorized pass: exact dx, dbank, and race-free CTA-SMEM dw_q accumulation.
        for (int blk = tid; blk < n_blk; blk += bdim) {
            int d0 = blk * 16;
            float yv[16], wv[16];
            ptx_load_bf16x16(dyt + d0, yv);
            ptx_load_bf16x16(w_q + d0, wv);
            float dw_loc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};

            for (int m = 0; m < total_k; ++m) {
                const __nv_bfloat16* km = (m == 0) ? xt  : (bt  + static_cast<int64_t>(m - 1) * D);
                __nv_bfloat16* dkm      = (m == 0) ? dxt : (dbt + static_cast<int64_t>(m - 1) * D);
                float kv[16], dk[16];
                ptx_load_bf16x16(km + d0, kv);

                float pm   = s_probs[m];
                float dsc  = s_dscore[m];
                float rstd = s_rstd[m];
                float c_w  = dsc * inv_sqrt_d * rstd;
                float c_k  = dsc * (rstd * rstd * s_scores[m] * inv_D);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    dk[i] = __fmaf_rn(pm, yv[i], __fmaf_rn(c_w, wv[i], -c_k * kv[i]));
                    dw_loc[i] = __fmaf_rn(c_w, kv[i], dw_loc[i]);
                }
                ptx_store_bf16x16(dkm + d0, dk);
            }
            if (use_smem_dw) {
                float* sp = s_dw_q + d0;
                #pragma unroll
                for (int i = 0; i < 16; ++i) sp[i] += dw_loc[i];
            } else {
                float* gp = dw_q_f32 + d0;
                red_global_add_f32x4(gp + 0,  dw_loc[0],  dw_loc[1],  dw_loc[2],  dw_loc[3]);
                red_global_add_f32x4(gp + 4,  dw_loc[4],  dw_loc[5],  dw_loc[6],  dw_loc[7]);
                red_global_add_f32x4(gp + 8,  dw_loc[8],  dw_loc[9],  dw_loc[10], dw_loc[11]);
                red_global_add_f32x4(gp + 12, dw_loc[12], dw_loc[13], dw_loc[14], dw_loc[15]);
            }
        }

        for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
            float yv = __bfloat162float(dyt[d]);
            float wv = __bfloat162float(w_q[d]);
            float dw_acc = 0.0f;
            for (int m = 0; m < total_k; ++m) {
                const __nv_bfloat16* km = (m == 0) ? xt  : (bt  + static_cast<int64_t>(m - 1) * D);
                __nv_bfloat16* dkm      = (m == 0) ? dxt : (dbt + static_cast<int64_t>(m - 1) * D);
                float kv = __bfloat162float(km[d]);
                float pm = s_probs[m], dsc = s_dscore[m], rstd = s_rstd[m];
                float c_w = dsc * inv_sqrt_d * rstd;
                float c_k = dsc * (rstd * rstd * s_scores[m] * inv_D);
                dkm[d] = __float2bfloat16(pm * yv + c_w * wv - c_k * kv);
                dw_acc = __fmaf_rn(c_w, kv, dw_acc);
            }
            if (use_smem_dw) s_dw_q[d] += dw_acc;
            else             atomicAdd(&dw_q_f32[d], dw_acc);
        }
        __syncthreads();
    }

    if (use_smem_dw) {
        tma_reduce_add_f32_cta(dw_q_f32, s_dw_q, static_cast<uint32_t>(D_pad * sizeof(float)));
    }
}
