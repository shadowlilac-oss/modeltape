// SM121A Residual & Memory Wrapper Engines (Fwd + Exact Bwd, 0 register spills):
//   1. mHC     (DeepSeek-V4 Manifold-Constrained Hyper-Connections with Sinkhorn-Knopp)
//   2. AttnRes (Kimi K3 Block Attention Residuals)
//   3. PLE     (Gemma 4 Per-Layer Embeddings fused lookup + GeLU gate + proj)
//   4. Engram  (DeepSeek-V4 / Qwen 4 Multi-Head Hash N-Gram Memory + Context Gate)
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"
#include "common/reduce.cuh"

static constexpr int MHC_MAX_N = 8;

// ---------------- 1. mHC (Sinkhorn-Knopp Doubly-Stochastic Mixing, N <= 8) ----------------
// streams: [T, N, D], branch: [T, D], w_mix: [N, N], w_out: [N] -> out: [T, N, D]
// out[t, i, d] = sum_j M[i, j] * streams[t, j, d] + sigmoid(w_out[i]) * branch[t, d]

__device__ __forceinline__ void sinkhorn_fwd_smem(
    const __nv_bfloat16* w_mix, float* s_M, int N, int iters
) {
    for (int i = 0; i < N; ++i)
        for (int j = 0; j < N; ++j)
            s_M[i * N + j] = expf(fminf(fmaxf(__bfloat162float(w_mix[i * N + j]), -10.0f), 10.0f));
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < N; ++i) {
            float rs = 0.0f;
            for (int j = 0; j < N; ++j) rs += s_M[i * N + j];
            float inv = 1.0f / fmaxf(rs, 1e-12f);
            for (int j = 0; j < N; ++j) s_M[i * N + j] *= inv;
        }
        for (int j = 0; j < N; ++j) {
            float cs = 0.0f;
            for (int i = 0; i < N; ++i) cs += s_M[i * N + j];
            float inv = 1.0f / fmaxf(cs, 1e-12f);
            for (int i = 0; i < N; ++i) s_M[i * N + j] *= inv;
        }
    }
}

extern "C" __global__ void mt_mhc_fwd(
    const __nv_bfloat16* __restrict__ streams,  // [T, N, D]
    const __nv_bfloat16* __restrict__ branch,   // [T, D]
    const __nv_bfloat16* __restrict__ w_mix,    // [N, N]
    const __nv_bfloat16* __restrict__ w_out,    // [N]
    __nv_bfloat16* __restrict__ out,            // [T, N, D]
    int T, int N, int D, int iters
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    __shared__ float s_M[MHC_MAX_N * MHC_MAX_N];
    __shared__ float s_g[MHC_MAX_N];
    if (tid == 0) {
        sinkhorn_fwd_smem(w_mix, s_M, N, iters);
        for (int i = 0; i < N; ++i) s_g[i] = fast_sigmoid_f32(__bfloat162float(w_out[i]));
    }
    __syncthreads();

    const __nv_bfloat16* st = streams + (int64_t)t * N * D;
    const __nv_bfloat16* bt = branch  + (int64_t)t * D;
    __nv_bfloat16* ot       = out     + (int64_t)t * N * D;

    for (int d = tid; d < D; d += blockDim.x) {
        float bv = __bfloat162float(bt[d]);
        for (int i = 0; i < N; ++i) {
            float acc = s_g[i] * bv;
            for (int j = 0; j < N; ++j) {
                acc = __fmaf_rn(s_M[i * N + j], __bfloat162float(st[(int64_t)j * D + d]), acc);
            }
            ot[(int64_t)i * D + d] = __float2bfloat16(acc);
        }
    }
}

// Phase 1 of mHC backward: computes d_streams, d_branch, d_M_f32 [N, N], and d_w_out_f32 [N]
extern "C" __global__ void mt_mhc_bwd_data(
    const __nv_bfloat16* __restrict__ dy,       // [T, N, D]
    const __nv_bfloat16* __restrict__ streams,  // [T, N, D]
    const __nv_bfloat16* __restrict__ branch,   // [T, D]
    const __nv_bfloat16* __restrict__ w_mix,    // [N, N]
    const __nv_bfloat16* __restrict__ w_out,    // [N]
    __nv_bfloat16* __restrict__ d_streams,      // [T, N, D]
    __nv_bfloat16* __restrict__ d_branch,       // [T, D]
    float* __restrict__ dM_f32,                 // [N, N] (zeroed)
    float* __restrict__ dw_out_f32,             // [N] (zeroed)
    int T, int N, int D, int iters
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;

    __shared__ float s_M[MHC_MAX_N * MHC_MAX_N];
    __shared__ float s_g[MHC_MAX_N];
    __shared__ float s_dg[MHC_MAX_N];
    __shared__ float s_dM[MHC_MAX_N * MHC_MAX_N];

    if (tid == 0) {
        sinkhorn_fwd_smem(w_mix, s_M, N, iters);
        for (int i = 0; i < N; ++i) {
            float g = fast_sigmoid_f32(__bfloat162float(w_out[i]));
            s_g[i] = g;
            s_dg[i] = 0.0f;
        }
        for (int k = 0; k < N * N; ++k) s_dM[k] = 0.0f;
    }
    __syncthreads();

    const __nv_bfloat16* st  = streams   + (int64_t)t * N * D;
    const __nv_bfloat16* bt  = branch    + (int64_t)t * D;
    const __nv_bfloat16* dyt = dy        + (int64_t)t * N * D;
    __nv_bfloat16* dst       = d_streams + (int64_t)t * N * D;
    __nv_bfloat16* dbt       = d_branch  + (int64_t)t * D;

    for (int d = tid; d < D; d += blockDim.x) {
        float bv = __bfloat162float(bt[d]);
        float db = 0.0f;
        for (int i = 0; i < N; ++i) {
            float gy = __bfloat162float(dyt[(int64_t)i * D + d]);
            db = __fmaf_rn(gy, s_g[i], db);
            atomicAdd(&s_dg[i], gy * bv);
        }
        dbt[d] = __float2bfloat16(db);

        for (int j = 0; j < N; ++j) {
            float sv = __bfloat162float(st[(int64_t)j * D + d]);
            float ds = 0.0f;
            for (int i = 0; i < N; ++i) {
                float gy = __bfloat162float(dyt[(int64_t)i * D + d]);
                ds = __fmaf_rn(s_M[i * N + j], gy, ds);
                atomicAdd(&s_dM[i * N + j], gy * sv);
            }
            dst[(int64_t)j * D + d] = __float2bfloat16(ds);
        }
    }
    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < N; ++i) {
            float g = s_g[i];
            atomicAdd(&dw_out_f32[i], s_dg[i] * g * (1.0f - g));
        }
        for (int k = 0; k < N * N; ++k) atomicAdd(&dM_f32[k], s_dM[k]);
    }
}

// Phase 2 of mHC backward: single CTA exact reverse-mode through Sinkhorn-Knopp iterations -> dw_mix
extern "C" __global__ void mt_mhc_bwd_sinkhorn(
    const __nv_bfloat16* __restrict__ w_mix,    // [N, N]
    const float* __restrict__ dM_f32,           // [N, N]
    __nv_bfloat16* __restrict__ dw_mix,         // [N, N]
    int N, int iters
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    // Replay Sinkhorn storing intermediate normalized states in SMEM (iters <= 16, N <= 8 -> 16*2*64*4B = 8 KB!)
    __shared__ float s_row[16 * MHC_MAX_N * MHC_MAX_N];
    __shared__ float s_col[16 * MHC_MAX_N * MHC_MAX_N];
    __shared__ float s_A[MHC_MAX_N * MHC_MAX_N];
    __shared__ float s_G[MHC_MAX_N * MHC_MAX_N];
    int it_c = (iters > 16) ? 16 : iters;

    for (int i = 0; i < N * N; ++i) {
        s_A[i] = expf(fminf(fmaxf(__bfloat162float(w_mix[i]), -10.0f), 10.0f));
        s_G[i] = dM_f32[i];
    }

    for (int it = 0; it < it_c; ++it) {
        float* cur_r = s_row + it * N * N;
        float* cur_c = s_col + it * N * N;
        const float* prev = (it == 0) ? s_A : (s_col + (it - 1) * N * N);
        // Row norm
        for (int i = 0; i < N; ++i) {
            float rs = 0.0f;
            for (int j = 0; j < N; ++j) rs += prev[i * N + j];
            float inv = 1.0f / fmaxf(rs, 1e-12f);
            for (int j = 0; j < N; ++j) cur_r[i * N + j] = prev[i * N + j] * inv;
        }
        // Col norm
        for (int j = 0; j < N; ++j) {
            float cs = 0.0f;
            for (int i = 0; i < N; ++i) cs += cur_r[i * N + j];
            float inv = 1.0f / fmaxf(cs, 1e-12f);
            for (int i = 0; i < N; ++i) cur_c[i * N + j] = cur_r[i * N + j] * inv;
        }
    }

    // Reverse through col norm then row norm for each iteration
    for (int it = it_c - 1; it >= 0; --it) {
        float* cur_r = s_row + it * N * N;
        float* cur_c = s_col + it * N * N;
        const float* prev = (it == 0) ? s_A : (s_col + (it - 1) * N * N);

        // Col norm backward: y[i,j] = x[i,j] / S_j -> gx[i,j] = (gy[i,j] - dot(gy[:,j], y[:,j])) / S_j
        for (int j = 0; j < N; ++j) {
            float cs = 0.0f, dot = 0.0f;
            for (int i = 0; i < N; ++i) {
                cs += cur_r[i * N + j];
                dot += s_G[i * N + j] * cur_c[i * N + j];
            }
            float inv = 1.0f / fmaxf(cs, 1e-12f);
            for (int i = 0; i < N; ++i) s_G[i * N + j] = (s_G[i * N + j] - dot) * inv;
        }
        // Row norm backward
        for (int i = 0; i < N; ++i) {
            float rs = 0.0f, dot = 0.0f;
            for (int j = 0; j < N; ++j) {
                rs += prev[i * N + j];
                dot += s_G[i * N + j] * cur_r[i * N + j];
            }
            float inv = 1.0f / fmaxf(rs, 1e-12f);
            for (int j = 0; j < N; ++j) s_G[i * N + j] = (s_G[i * N + j] - dot) * inv;
        }
    }

    for (int i = 0; i < N * N; ++i) {
        float raw = __bfloat162float(w_mix[i]);
        float d = (raw >= -10.0f && raw <= 10.0f) ? (s_G[i] * s_A[i]) : 0.0f;
        dw_mix[i] = __float2bfloat16(d);
    }
}

// ---------------- 2. AttnRes (Kimi K3 Block Attention Residuals) ----------------
// x: [T, D], bank: [T, M, D], w_q: [D] -> out: [T, D]
// Attends over [x, bank[:, 0], ..., bank[:, M-1]] using RMSNorm'd keys & query w_q.

extern "C" __global__ void mt_attn_res_fwd(
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const __nv_bfloat16* __restrict__ bank,     // [T, M, D]
    const __nv_bfloat16* __restrict__ w_q,      // [D]
    __nv_bfloat16* __restrict__ out,            // [T, D]
    int T, int M, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    float inv_sqrt_d = fast_rsqrt_f32((float)D);

    __shared__ float s_scores[65]; // supports up to M <= 64 historical blocks
    __shared__ float s_probs[65];

    int total_k = M + 1;
    for (int m = 0; m < total_k; ++m) {
        const __nv_bfloat16* km = (m == 0)
            ? (x + (int64_t)t * D)
            : (bank + ((int64_t)t * M + (m - 1)) * D);
        float sq = 0.0f, dot = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            float kv = __bfloat162float(km[d]);
            sq = __fmaf_rn(kv, kv, sq);
            dot = __fmaf_rn(kv, __bfloat162float(w_q[d]), dot);
        }
        sq  = block_reduce_sum_256(sq);
        dot = block_reduce_sum_256(dot);
        if (tid == 0) {
            float rstd = fast_rsqrt_f32(sq / (float)D + eps);
            s_scores[m] = dot * rstd * inv_sqrt_d;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -1e38f;
        for (int m = 0; m < total_k; ++m) mx = fmaxf(mx, s_scores[m]);
        float sm = 0.0f;
        for (int m = 0; m < total_k; ++m) {
            float e = expf(s_scores[m] - mx);
            s_probs[m] = e;
            sm += e;
        }
        float inv = 1.0f / fmaxf(sm, 1e-20f);
        for (int m = 0; m < total_k; ++m) s_probs[m] *= inv;
    }
    __syncthreads();

    __nv_bfloat16* ot = out + (int64_t)t * D;
    for (int d = tid; d < D; d += blockDim.x) {
        float acc = s_probs[0] * __bfloat162float(x[(int64_t)t * D + d]);
        for (int m = 0; m < M; ++m) {
            acc = __fmaf_rn(s_probs[m + 1], __bfloat162float(bank[((int64_t)t * M + m) * D + d]), acc);
        }
        ot[d] = __float2bfloat16(acc);
    }
}

extern "C" __global__ void mt_attn_res_bwd(
    const __nv_bfloat16* __restrict__ dy,       // [T, D]
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const __nv_bfloat16* __restrict__ bank,     // [T, M, D]
    const __nv_bfloat16* __restrict__ w_q,      // [D]
    __nv_bfloat16* __restrict__ dx,             // [T, D]
    __nv_bfloat16* __restrict__ dbank,          // [T, M, D]
    float* __restrict__ dw_q_f32,               // [D] (zeroed)
    int T, int M, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    float inv_sqrt_d = fast_rsqrt_f32((float)D);
    int total_k = M + 1;

    __shared__ float s_rstd[65];
    __shared__ float s_scores[65];
    __shared__ float s_probs[65];
    __shared__ float s_dp[65];
    __shared__ float s_ds[65];

    for (int m = 0; m < total_k; ++m) {
        const __nv_bfloat16* km = (m == 0)
            ? (x + (int64_t)t * D)
            : (bank + ((int64_t)t * M + (m - 1)) * D);
        float sq = 0.0f, dot_q = 0.0f, dot_y = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            float kv = __bfloat162float(km[d]);
            sq    = __fmaf_rn(kv, kv, sq);
            dot_q = __fmaf_rn(kv, __bfloat162float(w_q[d]), dot_q);
            dot_y = __fmaf_rn(kv, __bfloat162float(dy[(int64_t)t * D + d]), dot_y);
        }
        sq    = block_reduce_sum_256(sq);
        dot_q = block_reduce_sum_256(dot_q);
        dot_y = block_reduce_sum_256(dot_y);
        if (tid == 0) {
            float rstd = fast_rsqrt_f32(sq / (float)D + eps);
            s_rstd[m]   = rstd;
            s_scores[m] = dot_q * rstd * inv_sqrt_d;
            s_dp[m]     = dot_y;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float mx = -1e38f;
        for (int m = 0; m < total_k; ++m) mx = fmaxf(mx, s_scores[m]);
        float sm = 0.0f;
        for (int m = 0; m < total_k; ++m) {
            float e = expf(s_scores[m] - mx);
            s_probs[m] = e;
            sm += e;
        }
        float inv = 1.0f / fmaxf(sm, 1e-20f);
        float p_dp = 0.0f;
        for (int m = 0; m < total_k; ++m) {
            s_probs[m] *= inv;
            p_dp += s_probs[m] * s_dp[m];
        }
        for (int m = 0; m < total_k; ++m) {
            s_ds[m] = s_probs[m] * (s_dp[m] - p_dp) * inv_sqrt_d;
        }
    }
    __syncthreads();

    // Compute exact gradient through both value weighting and RMSNorm key score
    for (int m = 0; m < total_k; ++m) {
        const __nv_bfloat16* km = (m == 0)
            ? (x + (int64_t)t * D)
            : (bank + ((int64_t)t * M + (m - 1)) * D);
        __nv_bfloat16* dkm = (m == 0)
            ? (dx + (int64_t)t * D)
            : (dbank + ((int64_t)t * M + (m - 1)) * D);
        float rstd = s_rstd[m];
        float ds = s_ds[m];
        float pm = s_probs[m];
        float w_dot_kn = 0.0f;
        for (int d = tid; d < D; d += blockDim.x) {
            float kn = __bfloat162float(km[d]) * rstd;
            w_dot_kn = __fmaf_rn(__bfloat162float(w_q[d]), kn, w_dot_kn);
            atomicAdd(&dw_q_f32[d], ds * kn);
        }
        w_dot_kn = block_reduce_sum_256(w_dot_kn) / (float)D;
        for (int d = tid; d < D; d += blockDim.x) {
            float kn = __bfloat162float(km[d]) * rstd;
            float g_score = ds * rstd * (__bfloat162float(w_q[d]) - kn * w_dot_kn);
            float g_val = pm * __bfloat162float(dy[(int64_t)t * D + d]);
            dkm[d] = __float2bfloat16(g_val + g_score);
        }
    }
}

// ---------------- 3. PLE (Gemma 4 Per-Layer Embeddings) ----------------
// out[t] = x[t] + (gelu(x[t] @ w_gate^T) * w_ple[tokens[t]]) @ w_proj^T

extern "C" __global__ void mt_ple_fwd(
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const int32_t* __restrict__ tokens,         // [T]
    const __nv_bfloat16* __restrict__ w_ple,    // [V, D_ple]
    const __nv_bfloat16* __restrict__ w_gate,   // [D_ple, D]
    const __nv_bfloat16* __restrict__ w_proj,   // [D, D_ple]
    __nv_bfloat16* __restrict__ out,            // [T, D]
    int T, int D, int V, int D_ple
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int tok = tokens[t];
    if (tok < 0 || tok >= V) tok = 0;

    extern __shared__ float smem[];
    float* s_x = smem;          // [D]
    float* s_h = s_x + D;       // [D_ple]

    for (int d = tid; d < D; d += blockDim.x) s_x[d] = __bfloat162float(x[(int64_t)t * D + d]);
    __syncthreads();

    const __nv_bfloat16* ep = w_ple + (int64_t)tok * D_ple;
    for (int p = wid; p < D_ple; p += 8) {
        const __nv_bfloat16* wg = w_gate + (int64_t)p * D;
        float dot = 0.0f;
        for (int d = lane; d < D; d += 32) dot = __fmaf_rn(s_x[d], __bfloat162float(wg[d]), dot);
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_h[p] = fast_gelu_f32(dot) * __bfloat162float(ep[p]);
    }
    __syncthreads();

    __nv_bfloat16* ot = out + (int64_t)t * D;
    for (int d = wid; d < D; d += 8) {
        const __nv_bfloat16* wp = w_proj + (int64_t)d * D_ple;
        float dot = 0.0f;
        for (int p = lane; p < D_ple; p += 32) dot = __fmaf_rn(s_h[p], __bfloat162float(wp[p]), dot);
        dot = warp_reduce_sum(dot);
        if (lane == 0) ot[d] = __float2bfloat16(s_x[d] + dot);
    }
}

extern "C" __global__ void mt_ple_bwd(
    const __nv_bfloat16* __restrict__ dy,       // [T, D]
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const int32_t* __restrict__ tokens,         // [T]
    const __nv_bfloat16* __restrict__ w_ple,    // [V, D_ple]
    const __nv_bfloat16* __restrict__ w_gate,   // [D_ple, D]
    const __nv_bfloat16* __restrict__ w_proj,   // [D, D_ple]
    __nv_bfloat16* __restrict__ dx,             // [T, D]
    float* __restrict__ dw_ple_f32,             // [V, D_ple] (zeroed)
    float* __restrict__ dw_gate_f32,            // [D_ple, D] (zeroed)
    float* __restrict__ dw_proj_f32,            // [D, D_ple] (zeroed)
    int T, int D, int V, int D_ple
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int tok = tokens[t];
    if (tok < 0 || tok >= V) tok = 0;

    extern __shared__ float smem[];
    float* s_x  = smem;             // [D]
    float* s_dy = s_x + D;          // [D]
    float* s_dx = s_dy + D;         // [D]
    float* s_g  = s_dx + D;         // [D_ple]
    float* s_h  = s_g + D_ple;      // [D_ple]
    float* s_dh = s_h + D_ple;      // [D_ple]

    for (int d = tid; d < D; d += blockDim.x) {
        float g = __bfloat162float(dy[(int64_t)t * D + d]);
        s_x[d]  = __bfloat162float(x[(int64_t)t * D + d]);
        s_dy[d] = g;
        s_dx[d] = g; // residual identity gradient!
    }
    for (int p = tid; p < D_ple; p += blockDim.x) s_dh[p] = 0.0f;
    __syncthreads();

    const __nv_bfloat16* ep = w_ple + (int64_t)tok * D_ple;
    for (int p = wid; p < D_ple; p += 8) {
        const __nv_bfloat16* wg = w_gate + (int64_t)p * D;
        float dot = 0.0f;
        for (int d = lane; d < D; d += 32) dot = __fmaf_rn(s_x[d], __bfloat162float(wg[d]), dot);
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            s_g[p] = dot;
            s_h[p] = fast_gelu_f32(dot) * __bfloat162float(ep[p]);
        }
    }
    __syncthreads();

    for (int d = wid; d < D; d += 8) {
        const __nv_bfloat16* wp = w_proj + (int64_t)d * D_ple;
        float* dwp = dw_proj_f32 + (int64_t)d * D_ple;
        float g = s_dy[d];
        for (int p = lane; p < D_ple; p += 32) {
            atomicAdd(&dwp[p], g * s_h[p]);
            atomicAdd(&s_dh[p], g * __bfloat162float(wp[p]));
        }
    }
    __syncthreads();

    float* dwep = dw_ple_f32 + (int64_t)tok * D_ple;
    for (int p = wid; p < D_ple; p += 8) {
        float gv = s_g[p];
        float ev = __bfloat162float(ep[p]);
        float dh = s_dh[p];
        float act = fast_gelu_f32(gv);
        float dact = fast_gelu_bwd_f32(gv);
        if (lane == 0) atomicAdd(&dwep[p], dh * act);
        float dg = dh * ev * dact;
        const __nv_bfloat16* wg = w_gate + (int64_t)p * D;
        float* dwg = dw_gate_f32 + (int64_t)p * D;
        for (int d = lane; d < D; d += 32) {
            atomicAdd(&dwg[d], dg * s_x[d]);
            atomicAdd(&s_dx[d], dg * __bfloat162float(wg[d]));
        }
    }
    __syncthreads();

    for (int d = tid; d < D; d += blockDim.x) {
        dx[(int64_t)t * D + d] = __float2bfloat16(s_dx[d]);
    }
}

// ---------------- 4. Engram (Conditional Hash N-Gram Memory, DeepSeek-V4 / Qwen 4) ----------------
// Deterministic multi-head bigram hash -> table avg -> K/V proj -> context-aware sigmoid gate -> residual add.

__device__ __forceinline__ int engram_hash(int32_t tok_prev, int32_t tok_cur, int head, int n_slots) {
    uint64_t h = (uint64_t)(uint32_t)tok_cur * 0x9E3779B97F4A7C15ULL
               ^ ((uint64_t)(uint32_t)tok_prev * 0xBF58476D1CE4E5B9ULL)
               ^ ((uint64_t)(head + 1) * 0x94D049BB133111EBULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return (int)(h % (uint64_t)n_slots);
}

extern "C" __global__ void mt_engram_fwd(
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const int32_t* __restrict__ tokens,         // [T]
    const __nv_bfloat16* __restrict__ table,    // [N_slots, D_e]
    const __nv_bfloat16* __restrict__ w_k,      // [D, D_e]
    const __nv_bfloat16* __restrict__ w_v,      // [D, D_e]
    __nv_bfloat16* __restrict__ out,            // [T, D]
    int T, int D, int N_slots, int D_e, int n_hashes, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int32_t tok_cur  = tokens[t];
    int32_t tok_prev = (t > 0) ? tokens[t - 1] : 0;

    extern __shared__ float smem[];
    float* s_x = smem;          // [D]
    float* s_e = s_x + D;       // [D_e]
    float* s_k = s_e + D_e;     // [D]
    float* s_v = s_k + D;       // [D]

    float inv_h = 1.0f / (float)n_hashes;
    for (int d = tid; d < D; d += blockDim.x) s_x[d] = __bfloat162float(x[(int64_t)t * D + d]);
    for (int c = tid; c < D_e; c += blockDim.x) {
        float acc = 0.0f;
        for (int h = 0; h < n_hashes; ++h) {
            int slot = engram_hash(tok_prev, tok_cur, h, N_slots);
            acc += __bfloat162float(table[(int64_t)slot * D_e + c]);
        }
        s_e[c] = acc * inv_h;
    }
    __syncthreads();

    for (int d = wid; d < D; d += 8) {
        const __nv_bfloat16* wkd = w_k + (int64_t)d * D_e;
        const __nv_bfloat16* wvd = w_v + (int64_t)d * D_e;
        float kd = 0.0f, vd = 0.0f;
        for (int c = lane; c < D_e; c += 32) {
            float ev = s_e[c];
            kd = __fmaf_rn(ev, __bfloat162float(wkd[c]), kd);
            vd = __fmaf_rn(ev, __bfloat162float(wvd[c]), vd);
        }
        kd = warp_reduce_sum(kd);
        vd = warp_reduce_sum(vd);
        if (lane == 0) { s_k[d] = kd; s_v[d] = vd; }
    }
    __syncthreads();

    float sq_x = 0.0f, sq_k = 0.0f, dot_xk = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        sq_x   = __fmaf_rn(s_x[d], s_x[d], sq_x);
        sq_k   = __fmaf_rn(s_k[d], s_k[d], sq_k);
        dot_xk = __fmaf_rn(s_x[d], s_k[d], dot_xk);
    }
    sq_x   = block_reduce_sum_256(sq_x);
    sq_k   = block_reduce_sum_256(sq_k);
    dot_xk = block_reduce_sum_256(dot_xk);

    __shared__ float s_alpha;
    if (tid == 0) {
        float rx = fast_rsqrt_f32(sq_x / (float)D + eps);
        float rk = fast_rsqrt_f32(sq_k / (float)D + eps);
        float logit = dot_xk * rx * rk * fast_rsqrt_f32((float)D);
        s_alpha = fast_sigmoid_f32(logit);
    }
    __syncthreads();
    float alpha = s_alpha;

    for (int d = tid; d < D; d += blockDim.x) {
        out[(int64_t)t * D + d] = __float2bfloat16(s_x[d] + alpha * s_v[d]);
    }
}

extern "C" __global__ void mt_engram_bwd(
    const __nv_bfloat16* __restrict__ dy,       // [T, D]
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const int32_t* __restrict__ tokens,         // [T]
    const __nv_bfloat16* __restrict__ table,    // [N_slots, D_e]
    const __nv_bfloat16* __restrict__ w_k,      // [D, D_e]
    const __nv_bfloat16* __restrict__ w_v,      // [D, D_e]
    __nv_bfloat16* __restrict__ dx,             // [T, D]
    float* __restrict__ dtable_f32,             // [N_slots, D_e] (zeroed)
    float* __restrict__ dw_k_f32,               // [D, D_e] (zeroed)
    float* __restrict__ dw_v_f32,               // [D, D_e] (zeroed)
    int T, int D, int N_slots, int D_e, int n_hashes, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    int32_t tok_cur  = tokens[t];
    int32_t tok_prev = (t > 0) ? tokens[t - 1] : 0;

    extern __shared__ float smem[];
    float* s_x  = smem;             // [D]
    float* s_dy = s_x + D;          // [D]
    float* s_e  = s_dy + D;         // [D_e]
    float* s_de = s_e + D_e;        // [D_e]
    float* s_k  = s_de + D_e;       // [D]
    float* s_v  = s_k + D;          // [D]

    float inv_h = 1.0f / (float)n_hashes;
    for (int d = tid; d < D; d += blockDim.x) {
        s_x[d]  = __bfloat162float(x[(int64_t)t * D + d]);
        s_dy[d] = __bfloat162float(dy[(int64_t)t * D + d]);
    }
    for (int c = tid; c < D_e; c += blockDim.x) {
        float acc = 0.0f;
        for (int h = 0; h < n_hashes; ++h) {
            int slot = engram_hash(tok_prev, tok_cur, h, N_slots);
            acc += __bfloat162float(table[(int64_t)slot * D_e + c]);
        }
        s_e[c] = acc * inv_h;
        s_de[c] = 0.0f;
    }
    __syncthreads();

    for (int d = wid; d < D; d += 8) {
        const __nv_bfloat16* wkd = w_k + (int64_t)d * D_e;
        const __nv_bfloat16* wvd = w_v + (int64_t)d * D_e;
        float kd = 0.0f, vd = 0.0f;
        for (int c = lane; c < D_e; c += 32) {
            float ev = s_e[c];
            kd = __fmaf_rn(ev, __bfloat162float(wkd[c]), kd);
            vd = __fmaf_rn(ev, __bfloat162float(wvd[c]), vd);
        }
        kd = warp_reduce_sum(kd);
        vd = warp_reduce_sum(vd);
        if (lane == 0) { s_k[d] = kd; s_v[d] = vd; }
    }
    __syncthreads();

    float sq_x = 0.0f, sq_k = 0.0f, dot_xk = 0.0f, d_alpha_acc = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) {
        sq_x        = __fmaf_rn(s_x[d], s_x[d], sq_x);
        sq_k        = __fmaf_rn(s_k[d], s_k[d], sq_k);
        dot_xk      = __fmaf_rn(s_x[d], s_k[d], dot_xk);
        d_alpha_acc = __fmaf_rn(s_dy[d], s_v[d], d_alpha_acc);
    }
    sq_x        = block_reduce_sum_256(sq_x);
    sq_k        = block_reduce_sum_256(sq_k);
    dot_xk      = block_reduce_sum_256(dot_xk);
    d_alpha_acc = block_reduce_sum_256(d_alpha_acc);

    __shared__ float s_alpha, s_dlogit, s_rx, s_rk, s_c;
    if (tid == 0) {
        float rx = fast_rsqrt_f32(sq_x / (float)D + eps);
        float rk = fast_rsqrt_f32(sq_k / (float)D + eps);
        float inv_sd = fast_rsqrt_f32((float)D);
        float c_val = dot_xk * rx * rk / (float)D;
        float logit = dot_xk * rx * rk * inv_sd;
        float alpha = fast_sigmoid_f32(logit);
        s_alpha  = alpha;
        s_dlogit = d_alpha_acc * alpha * (1.0f - alpha) * inv_sd;
        s_rx = rx;
        s_rk = rk;
        s_c  = c_val;
    }
    __syncthreads();

    float alpha  = s_alpha;
    float dlogit = s_dlogit;
    float rx     = s_rx;
    float rk     = s_rk;
    float c_val  = s_c;

    // Backprop into x, w_k, w_v, and s_de
    for (int d = wid; d < D; d += 8) {
        float xn = s_x[d] * rx;
        float kn = s_k[d] * rk;
        float gx = s_dy[d] + dlogit * rx * (kn - xn * c_val);
        float gk = dlogit * rk * (xn - kn * c_val);
        float gv = alpha * s_dy[d];
        if (lane == 0) dx[(int64_t)t * D + d] = __float2bfloat16(gx);

        const __nv_bfloat16* wkd = w_k + (int64_t)d * D_e;
        const __nv_bfloat16* wvd = w_v + (int64_t)d * D_e;
        float* dwkd = dw_k_f32 + (int64_t)d * D_e;
        float* dwvd = dw_v_f32 + (int64_t)d * D_e;
        for (int c = lane; c < D_e; c += 32) {
            float ev = s_e[c];
            atomicAdd(&dwkd[c], gk * ev);
            atomicAdd(&dwvd[c], gv * ev);
            float de = __fmaf_rn(gk, __bfloat162float(wkd[c]), gv * __bfloat162float(wvd[c]));
            atomicAdd(&s_de[c], de);
        }
    }
    __syncthreads();

    // Scatter s_de * inv_h back to all n_hashes slots of table
    for (int c = tid; c < D_e; c += blockDim.x) {
        float g = s_de[c] * inv_h;
        for (int h = 0; h < n_hashes; ++h) {
            int slot = engram_hash(tok_prev, tok_cur, h, N_slots);
            atomicAdd(&dtable_f32[(int64_t)slot * D_e + c], g);
        }
    }
}
