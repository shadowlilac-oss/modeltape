// SM121A fused elementwise macro-kernels: RMSNorm, Res+RMSNorm, RoPE, QK-Norm+RoPE, SwiGLU/GeGLU.
// All share csrc/common/ PTX 9.5 headers (0 spills, 256-bit streaming loads/stores, MUFU.RSQ/TANH).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_mem.cuh"
#include "common/ptx_math.cuh"
#include "common/ptx_quant.cuh"
#include "common/reduce.cuh"

// ---------------- 1. Standalone RMSNorm (Fwd + Bwd) ----------------

extern "C" __global__ void mt_rmsnorm_fwd(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int64_t rows, int D, float eps
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    __shared__ float s_rstd;
    const __nv_bfloat16* xr = x + r * D;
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
        float v = __bfloat162float(xr[c]) * rstd * __bfloat162float(w[c]);
        yr[c] = __float2bfloat16(v);
    }
}

extern "C" __global__ void mt_rmsnorm_bwd(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    int64_t rows, int D, float eps
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    __shared__ float s_rstd, s_dot;
    const __nv_bfloat16* xr = x + r * D;
    const __nv_bfloat16* dyr = dy + r * D;
    __nv_bfloat16* dxr = dx + r * D;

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
        float g = __bfloat162float(dyr[c]);
        float wv = __bfloat162float(w[c]);
        dot = __fmaf_rn(g * wv, xn, dot);
        atomicAdd(dw_f32 + c, g * xn);
    }
    dot = block_reduce_sum_256(dot);
    if (tid == 0) s_dot = dot / (float)D;
    __syncthreads();
    float mdot = s_dot;

    for (int c = tid; c < D; c += blockDim.x) {
        float xn = __bfloat162float(xr[c]) * rstd;
        float gw = __bfloat162float(dyr[c]) * __bfloat162float(w[c]);
        dxr[c] = __float2bfloat16(rstd * (gw - xn * mdot));
    }
}

// ---------------- 2. Fused Residual + RMSNorm (Macro-Fusion: 1 DRAM pass!) ----------------

extern "C" __global__ void mt_res_rmsnorm_fwd(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ normed_out,
    __nv_bfloat16* __restrict__ sum_out,
    int64_t rows, int D, float eps
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    __shared__ float s_rstd;
    const __nv_bfloat16* ar = a + r * D;
    const __nv_bfloat16* br = b + r * D;
    __nv_bfloat16* nr = normed_out + r * D;
    __nv_bfloat16* sr = sum_out + r * D;

    float sq = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float h = __bfloat162float(ar[c]) + __bfloat162float(br[c]);
        sr[c] = __float2bfloat16(h);
        sq = __fmaf_rn(h, h, sq);
    }
    sq = block_reduce_sum_256(sq);
    if (tid == 0) s_rstd = fast_rsqrt_f32(sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;

    for (int c = tid; c < D; c += blockDim.x) {
        float h = __bfloat162float(sr[c]);
        nr[c] = __float2bfloat16(h * rstd * __bfloat162float(w[c]));
    }
}

extern "C" __global__ void mt_res_rmsnorm_bwd(
    const __nv_bfloat16* __restrict__ d_norm,
    const __nv_bfloat16* __restrict__ d_sum,
    const __nv_bfloat16* __restrict__ sum_in,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ d_a,
    __nv_bfloat16* __restrict__ d_b,
    float* __restrict__ dw_f32,
    int64_t rows, int D, float eps
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    __shared__ float s_rstd, s_dot;
    const __nv_bfloat16* sr = sum_in + r * D;
    const __nv_bfloat16* dnr = d_norm + r * D;
    const __nv_bfloat16* dsr = d_sum + r * D;
    __nv_bfloat16* dar = d_a + r * D;
    __nv_bfloat16* dbr = d_b + r * D;

    float sq = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float v = __bfloat162float(sr[c]);
        sq = __fmaf_rn(v, v, sq);
    }
    sq = block_reduce_sum_256(sq);
    if (tid == 0) s_rstd = fast_rsqrt_f32(sq / (float)D + eps);
    __syncthreads();
    float rstd = s_rstd;

    float dot = 0.0f;
    for (int c = tid; c < D; c += blockDim.x) {
        float xn = __bfloat162float(sr[c]) * rstd;
        float gn = __bfloat162float(dnr[c]);
        float wv = __bfloat162float(w[c]);
        dot = __fmaf_rn(gn * wv, xn, dot);
        atomicAdd(dw_f32 + c, gn * xn);
    }
    dot = block_reduce_sum_256(dot);
    if (tid == 0) s_dot = dot / (float)D;
    __syncthreads();
    float mdot = s_dot;

    for (int c = tid; c < D; c += blockDim.x) {
        float xn = __bfloat162float(sr[c]) * rstd;
        float gw = __bfloat162float(dnr[c]) * __bfloat162float(w[c]);
        float g_tot = rstd * (gw - xn * mdot) + __bfloat162float(dsr[c]);
        __nv_bfloat16 out_bf = __float2bfloat16(g_tot);
        dar[c] = out_bf;
        dbr[c] = out_bf;
    }
}

// ---------------- 3. RoPE (Single & Fused QK-RMSNorm + RoPE, Fwd + Bwd) ----------------

extern "C" __global__ void mt_rope_single(
    const __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ y,
    int T, int H, int Dh, float theta, int is_bwd
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    if (t >= T || h >= H) return;
    int half = Dh >> 1;
    float p = (float)pos[t];
    int64_t base = ((int64_t)t * H + h) * Dh;
    for (int i = threadIdx.x; i < half; i += blockDim.x) {
        float inv_freq = powf(theta, -2.0f * (float)i / (float)Dh);
        float ang = p * inv_freq;
        float c = fast_cos_f32(ang);
        float s = is_bwd ? -fast_sin_f32(ang) : fast_sin_f32(ang);
        float x0 = __bfloat162float(x[base + i]);
        float x1 = __bfloat162float(x[base + half + i]);
        y[base + i]        = __float2bfloat16(x0 * c - x1 * s);
        y[base + half + i] = __float2bfloat16(x0 * s + x1 * c);
    }
}

extern "C" __global__ void mt_qk_norm_rope_fwd(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const int32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ y,
    int T, int H, int Dh, float theta, float eps
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    if (t >= T || h >= H) return;
    int half = Dh >> 1;
    int tid = threadIdx.x;
    int64_t base = ((int64_t)t * H + h) * Dh;
    __shared__ float s_rstd;

    float sq = 0.0f;
    for (int c = tid; c < Dh; c += blockDim.x) {
        float v = __bfloat162float(x[base + c]);
        sq = __fmaf_rn(v, v, sq);
    }
    sq = block_reduce_sum_256(sq);
    if (tid == 0) s_rstd = fast_rsqrt_f32(sq / (float)Dh + eps);
    __syncthreads();
    float rstd = s_rstd;

    float p = (float)pos[t];
    for (int i = tid; i < half; i += blockDim.x) {
        float x0 = __bfloat162float(x[base + i]) * rstd * __bfloat162float(w[i]);
        float x1 = __bfloat162float(x[base + half + i]) * rstd * __bfloat162float(w[half + i]);
        float ang = p * powf(theta, -2.0f * (float)i / (float)Dh);
        float c = fast_cos_f32(ang);
        float s = fast_sin_f32(ang);
        y[base + i]        = __float2bfloat16(x0 * c - x1 * s);
        y[base + half + i] = __float2bfloat16(x0 * s + x1 * c);
    }
}

extern "C" __global__ void mt_qk_norm_rope_bwd(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const int32_t* __restrict__ pos,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    int T, int H, int Dh, float theta, float eps
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    if (t >= T || h >= H) return;
    int half = Dh >> 1;
    int tid = threadIdx.x;
    int64_t base = ((int64_t)t * H + h) * Dh;
    __shared__ float s_rstd, s_dot;

    float sq = 0.0f;
    for (int c = tid; c < Dh; c += blockDim.x) {
        float v = __bfloat162float(x[base + c]);
        sq = __fmaf_rn(v, v, sq);
    }
    sq = block_reduce_sum_256(sq);
    if (tid == 0) s_rstd = fast_rsqrt_f32(sq / (float)Dh + eps);
    __syncthreads();
    float rstd = s_rstd;

    float p = (float)pos[t];
    float dot = 0.0f;
    for (int i = tid; i < half; i += blockDim.x) {
        float ang = p * powf(theta, -2.0f * (float)i / (float)Dh);
        float c = fast_cos_f32(ang);
        float s = fast_sin_f32(ang);
        float g0 = __bfloat162float(dy[base + i]);
        float g1 = __bfloat162float(dy[base + half + i]);
        // Inverse RoPE on upstream gradient
        float gn0 = g0 * c + g1 * s;
        float gn1 = -g0 * s + g1 * c;
        float xn0 = __bfloat162float(x[base + i]) * rstd;
        float xn1 = __bfloat162float(x[base + half + i]) * rstd;
        float w0 = __bfloat162float(w[i]);
        float w1 = __bfloat162float(w[half + i]);
        dot = __fmaf_rn(gn0 * w0, xn0, __fmaf_rn(gn1 * w1, xn1, dot));
        atomicAdd(dw_f32 + i,        gn0 * xn0);
        atomicAdd(dw_f32 + half + i, gn1 * xn1);
    }
    dot = block_reduce_sum_256(dot);
    if (tid == 0) s_dot = dot / (float)Dh;
    __syncthreads();
    float mdot = s_dot;

    for (int i = tid; i < half; i += blockDim.x) {
        float ang = p * powf(theta, -2.0f * (float)i / (float)Dh);
        float c = fast_cos_f32(ang);
        float s = fast_sin_f32(ang);
        float g0 = __bfloat162float(dy[base + i]);
        float g1 = __bfloat162float(dy[base + half + i]);
        float gn0 = g0 * c + g1 * s;
        float gn1 = -g0 * s + g1 * c;
        float xn0 = __bfloat162float(x[base + i]) * rstd;
        float xn1 = __bfloat162float(x[base + half + i]) * rstd;
        float w0 = __bfloat162float(w[i]);
        float w1 = __bfloat162float(w[half + i]);
        dx[base + i]        = __float2bfloat16(rstd * (gn0 * w0 - xn0 * mdot));
        dx[base + half + i] = __float2bfloat16(rstd * (gn1 * w1 - xn1 * mdot));
    }
}

// ---------------- 4. Fused Gated Act (SwiGLU / GeGLU, 256-bit Streaming Fwd + Bwd) ----------------

extern "C" __global__ void mt_gated_act_fwd(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ out,
    int64_t N, int is_gelu
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) {
            float gv = __bfloat162float(g[p]);
            float uv = __bfloat162float(u[p]);
            float a = is_gelu ? fast_gelu_f32(gv) : fast_silu_f32(gv);
            out[p] = __float2bfloat16(a * uv);
        }
    }
}

extern "C" __global__ void mt_gated_act_bwd(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ dg,
    __nv_bfloat16* __restrict__ du,
    int64_t N, int is_gelu
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) {
            float gy = __bfloat162float(dy[p]);
            float gv = __bfloat162float(g[p]);
            float uv = __bfloat162float(u[p]);
            float act, dact;
            if (is_gelu) {
                act = fast_gelu_f32(gv);
                dact = fast_gelu_bwd_f32(gv);
            } else {
                float s = fast_sigmoid_f32(gv);
                act = gv * s;
                dact = s * (1.0f + gv * (1.0f - s));
            }
            dg[p] = __float2bfloat16(gy * uv * dact);
            du[p] = __float2bfloat16(gy * act);
        }
    }
}
