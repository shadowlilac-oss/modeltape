// SM121A Ragged CausalConv1d (+ optional fused SiLU) and RMSNormGated (Fwd + Bwd).
// Shares csrc/common/ PTX 9.5 headers; 0 register spills across arbitrary C and K_conv.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_mem.cuh"
#include "common/ptx_math.cuh"
#include "common/reduce.cuh"

__device__ __forceinline__ int find_doc_start(int t, const int32_t* cu_seqlens, int n_docs) {
    if (cu_seqlens == nullptr || n_docs <= 0) return 0;
    int lo = 0, hi = n_docs - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid + 1] <= t) lo = mid + 1;
        else hi = mid;
    }
    return cu_seqlens[lo];
}

__device__ __forceinline__ int find_doc_end(int t, const int32_t* cu_seqlens, int n_docs, int T) {
    if (cu_seqlens == nullptr || n_docs <= 0) return T;
    int lo = 0, hi = n_docs - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid + 1] <= t) lo = mid + 1;
        else hi = mid;
    }
    return cu_seqlens[lo + 1];
}

// ---------------- 1. Ragged Causal Depthwise Conv1d (+ Optional SiLU) ----------------

extern "C" __global__ void mt_causal_conv1d_fwd(
    const __nv_bfloat16* __restrict__ x,        // [T, C]
    const __nv_bfloat16* __restrict__ w,        // [C, K]
    const __nv_bfloat16* __restrict__ b,        // optional [C]
    const int32_t* __restrict__ cu_seqlens,     // optional [n_docs + 1]
    __nv_bfloat16* __restrict__ y,              // [T, C]
    int T, int C, int K, int apply_silu, int n_docs
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= C || t >= T) return;

    int doc_start = find_doc_start(t, cu_seqlens, n_docs);
    float acc = (b != nullptr) ? __bfloat162float(b[c]) : 0.0f;
    const __nv_bfloat16* wc = w + (int64_t)c * K;
    for (int k = 0; k < K; ++k) {
        int src_t = t - (K - 1 - k);
        if (src_t >= doc_start) {
            float xv = __bfloat162float(x[(int64_t)src_t * C + c]);
            float wv = __bfloat162float(wc[k]);
            acc = __fmaf_rn(xv, wv, acc);
        }
    }
    if (apply_silu) acc = fast_silu_f32(acc);
    y[(int64_t)t * C + c] = __float2bfloat16(acc);
}

extern "C" __global__ void mt_causal_conv1d_bwd(
    const __nv_bfloat16* __restrict__ dy,       // [T, C]
    const __nv_bfloat16* __restrict__ x,        // [T, C]
    const __nv_bfloat16* __restrict__ w,        // [C, K]
    const __nv_bfloat16* __restrict__ b,        // optional [C]
    const int32_t* __restrict__ cu_seqlens,     // optional [n_docs + 1]
    __nv_bfloat16* __restrict__ dx,             // [T, C]
    float* __restrict__ dw_f32,                 // [C, K] (zeroed before launch)
    float* __restrict__ db_f32,                 // optional [C] (zeroed before launch)
    int T, int C, int K, int apply_silu, int n_docs
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= C || t >= T) return;

    int doc_start = find_doc_start(t, cu_seqlens, n_docs);
    int doc_end = find_doc_end(t, cu_seqlens, n_docs, T);
    const __nv_bfloat16* wc = w + (int64_t)c * K;

    // 1. Recompute pre-activation z[t, c] -> dz[t, c], accumulate dw & db
    float z = (b != nullptr) ? __bfloat162float(b[c]) : 0.0f;
    for (int k = 0; k < K; ++k) {
        int src_t = t - (K - 1 - k);
        if (src_t >= doc_start) {
            z = __fmaf_rn(__bfloat162float(x[(int64_t)src_t * C + c]), __bfloat162float(wc[k]), z);
        }
    }
    float g = __bfloat162float(dy[(int64_t)t * C + c]);
    float dz = g;
    if (apply_silu) {
        float sig = fast_sigmoid_f32(z);
        dz = g * (sig * (1.0f + z * (1.0f - sig)));
    }
    if (db_f32 != nullptr) atomicAdd(db_f32 + c, dz);
    for (int k = 0; k < K; ++k) {
        int src_t = t - (K - 1 - k);
        if (src_t >= doc_start) {
            float xv = __bfloat162float(x[(int64_t)src_t * C + c]);
            atomicAdd(&dw_f32[(int64_t)c * K + k], dz * xv);
        }
    }

    // 2. Compute exact dx[t, c] by gathering future outputs t_out = t + (K - 1 - k) within doc
    float dx_acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        int t_out = t + (K - 1 - k);
        if (t_out < doc_end) {
            float g_out = __bfloat162float(dy[(int64_t)t_out * C + c]);
            float dz_out = g_out;
            if (apply_silu) {
                float z_out = (b != nullptr) ? __bfloat162float(b[c]) : 0.0f;
                for (int kk = 0; kk < K; ++kk) {
                    int s_t = t_out - (K - 1 - kk);
                    if (s_t >= doc_start) {
                        z_out = __fmaf_rn(__bfloat162float(x[(int64_t)s_t * C + c]), __bfloat162float(wc[kk]), z_out);
                    }
                }
                float sig = fast_sigmoid_f32(z_out);
                dz_out = g_out * (sig * (1.0f + z_out * (1.0f - sig)));
            }
            dx_acc = __fmaf_rn(dz_out, __bfloat162float(wc[k]), dx_acc);
        }
    }
    dx[(int64_t)t * C + c] = __float2bfloat16(dx_acc);
}

// ---------------- 2. Fused RMSNormGated: y = rmsnorm(x, w, eps) * silu(z) ----------------

extern "C" __global__ void mt_rmsnorm_gated_fwd(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int64_t rows, int D, float eps
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    __shared__ float s_rstd;
    const __nv_bfloat16* xr = x + r * D;
    const __nv_bfloat16* zr = z + r * D;
    __nv_bfloat16* yr = y + r * D;

    float sq = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float v = __bfloat162float(xr[c]);
        sq = __fmaf_rn(v, v, sq);
    }
    sq = block_reduce_sum_256(sq);
    if (tid == 0) s_rstd = fast_rsqrt_f32(sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;

    for (int c = tid; c < D; c += blockDim.x) {
        float xn = __bfloat162float(xr[c]) * rstd * __bfloat162float(w[c]);
        float gv = fast_silu_f32(__bfloat162float(zr[c]));
        yr[c] = __float2bfloat16(xn * gv);
    }
}

extern "C" __global__ void mt_rmsnorm_gated_bwd(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ dx,
    __nv_bfloat16* __restrict__ dz,
    float* __restrict__ dw_f32,
    int64_t rows, int D, float eps
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    __shared__ float s_rstd, s_dot;
    const __nv_bfloat16* xr  = x  + r * D;
    const __nv_bfloat16* zr  = z  + r * D;
    const __nv_bfloat16* dyr = dy + r * D;
    __nv_bfloat16* dxr = dx + r * D;
    __nv_bfloat16* dzr = dz + r * D;

    float sq = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float v = __bfloat162float(xr[c]);
        sq = __fmaf_rn(v, v, sq);
    }
    sq = block_reduce_sum_256(sq);
    if (tid == 0) s_rstd = fast_rsqrt_f32(sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;

    float dot = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float xn = __bfloat162float(xr[c]) * rstd;
        float wv = __bfloat162float(w[c]);
        float zv = __bfloat162float(zr[c]);
        float gy = __bfloat162float(dyr[c]);
        float sig = fast_sigmoid_f32(zv);
        float sg = zv * sig;
        float dsg = sig * (1.0f + zv * (1.0f - sig));
        float g_rn = gy * sg;
        dzr[c] = __float2bfloat16(gy * (xn * wv) * dsg);
        dot = __fmaf_rn(g_rn * wv, xn, dot);
        atomicAdd(dw_f32 + c, g_rn * xn);
    }
    dot = block_reduce_sum_256(dot);
    if (tid == 0) s_dot = dot / (float)D;
    __syncthreads();
    float mdot = s_dot;

    for (int c = tid; c < D; c += blockDim.x) {
        float xn = __bfloat162float(xr[c]) * rstd;
        float wv = __bfloat162float(w[c]);
        float sg = fast_silu_f32(__bfloat162float(zr[c]));
        float g_rn = __bfloat162float(dyr[c]) * sg;
        dxr[c] = __float2bfloat16(rstd * (g_rn * wv - xn * mdot));
    }
}
