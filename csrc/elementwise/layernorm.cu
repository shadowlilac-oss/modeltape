// SM121A (Blackwell GB10) 256-Bit Streaming 1-Pass Register-Cached LayerNorm (Forward & Backward).
// Single-barrier pair reduction for (mean, var) and (sum_gw, sum_gwx), adaptive CTA size (32/128/256).
// Supports optional weight (w) and optional bias (b), BF16 & FP32, strictly 0 register spills.
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

__device__ __forceinline__ u32x8 ln_ld256_safe(const __nv_bfloat16* p) {
    if (((uintptr_t)p & 31u) == 0u) return ld_global_256_ef(p);
    u32x8 v;
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    v.x0 = (uint32_t)q[0]  | ((uint32_t)q[1]  << 16); v.x1 = (uint32_t)q[2]  | ((uint32_t)q[3]  << 16);
    v.x2 = (uint32_t)q[4]  | ((uint32_t)q[5]  << 16); v.x3 = (uint32_t)q[6]  | ((uint32_t)q[7]  << 16);
    v.x4 = (uint32_t)q[8]  | ((uint32_t)q[9]  << 16); v.x5 = (uint32_t)q[10] | ((uint32_t)q[11] << 16);
    v.x6 = (uint32_t)q[12] | ((uint32_t)q[13] << 16); v.x7 = (uint32_t)q[14] | ((uint32_t)q[15] << 16);
    return v;
}

__device__ __forceinline__ void ln_st256_safe(__nv_bfloat16* p, const u32x8& v) {
    if (((uintptr_t)p & 31u) == 0u) { st_global_256_ef(p, v); return; }
    uint16_t* q = reinterpret_cast<uint16_t*>(p);
    q[0]  = (uint16_t)(v.x0 & 0xffffu); q[1]  = (uint16_t)(v.x0 >> 16);
    q[2]  = (uint16_t)(v.x1 & 0xffffu); q[3]  = (uint16_t)(v.x1 >> 16);
    q[4]  = (uint16_t)(v.x2 & 0xffffu); q[5]  = (uint16_t)(v.x2 >> 16);
    q[6]  = (uint16_t)(v.x3 & 0xffffu); q[7]  = (uint16_t)(v.x3 >> 16);
    q[8]  = (uint16_t)(v.x4 & 0xffffu); q[9]  = (uint16_t)(v.x4 >> 16);
    q[10] = (uint16_t)(v.x5 & 0xffffu); q[11] = (uint16_t)(v.x5 >> 16);
    q[12] = (uint16_t)(v.x6 & 0xffffu); q[13] = (uint16_t)(v.x6 >> 16);
    q[14] = (uint16_t)(v.x7 & 0xffffu); q[15] = (uint16_t)(v.x7 >> 16);
}

// Reduce two sums simultaneously with ONE __syncthreads() (works for blockDim.x = 32, 128, or 256).
__device__ __forceinline__ void ln_reduce_pair_1bar(float& a, float& b) {
    a = warp_reduce_sum(a);
    b = warp_reduce_sum(b);
    if (blockDim.x <= 32) return;
    __shared__ float sa[8], sb[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    if (lane == 0) { sa[wid] = a; sb[wid] = b; }
    __syncthreads();
    float ta = 0.0f, tb = 0.0f;
    for (int w = 0; w < nw; ++w) { ta += sa[w]; tb += sb[w]; }
    a = ta; b = tb;
}

extern "C" __global__ void mt_layernorm_fwd_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t rows, int D, float eps
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const __nv_bfloat16* xr = x + r * D;
    __nv_bfloat16* yr = y + r * D;
    float inv_D = 1.0f / static_cast<float>(D);
    int n_blk = D >> 4;

    if ((D & 15) == 0 && n_blk <= bdim) {
        u32x8 x_pk = {0, 0, 0, 0, 0, 0, 0, 0};
        float s1 = 0.0f, s2 = 0.0f;
        if (tid < n_blk) {
            x_pk = ln_ld256_safe(xr + tid * 16);
            float a, c;
            #define _LN_ACC(F) bf16x2_to_f32x2(x_pk.F, a, c); s1 += a + c; s2 = __fmaf_rn(a, a, __fmaf_rn(c, c, s2));
            _LN_ACC(x0) _LN_ACC(x1) _LN_ACC(x2) _LN_ACC(x3)
            _LN_ACC(x4) _LN_ACC(x5) _LN_ACC(x6) _LN_ACC(x7)
            #undef _LN_ACC
        }
        ln_reduce_pair_1bar(s1, s2);
        float mu = s1 * inv_D;
        float rstd = fast_rsqrt_f32(fmaxf(s2 * inv_D - mu * mu, 0.0f) + eps);
        if (tid == 0) {
            if (mean_out != nullptr) mean_out[r] = mu;
            if (rstd_out != nullptr) rstd_out[r] = rstd;
        }
        if (tid < n_blk) {
            u32x8 w_pk = (w != nullptr) ? ln_ld256_safe(w + tid * 16) : u32x8{0, 0, 0, 0, 0, 0, 0, 0};
            u32x8 b_pk = (b != nullptr) ? ln_ld256_safe(b + tid * 16) : u32x8{0, 0, 0, 0, 0, 0, 0, 0};
            u32x8 y_pk;
            float x0, x1, w0 = 1.0f, w1 = 1.0f, b0 = 0.0f, b1 = 0.0f;
            #define _LN_OUT(F) \
                bf16x2_to_f32x2(x_pk.F, x0, x1); \
                if (w != nullptr) { bf16x2_to_f32x2(w_pk.F, w0, w1); } \
                if (b != nullptr) { bf16x2_to_f32x2(b_pk.F, b0, b1); } \
                y_pk.F = f32x2_to_bf16x2(__fmaf_rn((x0 - mu) * rstd, w0, b0), __fmaf_rn((x1 - mu) * rstd, w1, b1));
            _LN_OUT(x0) _LN_OUT(x1) _LN_OUT(x2) _LN_OUT(x3)
            _LN_OUT(x4) _LN_OUT(x5) _LN_OUT(x6) _LN_OUT(x7)
            #undef _LN_OUT
            ln_st256_safe(yr + tid * 16, y_pk);
        }
        return;
    }

    float s1 = 0.0f, s2 = 0.0f;
    for (int c = tid; c < D; c += bdim) {
        float v = __bfloat162float(xr[c]);
        s1 += v; s2 = __fmaf_rn(v, v, s2);
    }
    ln_reduce_pair_1bar(s1, s2);
    float mu = s1 * inv_D;
    float rstd = fast_rsqrt_f32(fmaxf(s2 * inv_D - mu * mu, 0.0f) + eps);
    if (tid == 0) {
        if (mean_out != nullptr) mean_out[r] = mu;
        if (rstd_out != nullptr) rstd_out[r] = rstd;
    }
    for (int c = tid; c < D; c += bdim) {
        float xhat = (__bfloat162float(xr[c]) - mu) * rstd;
        float wv = (w != nullptr) ? __bfloat162float(w[c]) : 1.0f;
        float bv = (b != nullptr) ? __bfloat162float(b[c]) : 0.0f;
        yr[c] = __float2bfloat16(__fmaf_rn(xhat, wv, bv));
    }
}

extern "C" __global__ void mt_layernorm_fwd_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    float* __restrict__ mean_out,
    float* __restrict__ rstd_out,
    int64_t rows, int D, float eps
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const float* xr = x + r * D;
    float* yr = y + r * D;
    float inv_D = 1.0f / static_cast<float>(D);

    int n_blk8 = D >> 3;
    if ((D & 7) == 0 && n_blk8 <= bdim && ((((uintptr_t)xr) & 31u) == 0u) && ((((uintptr_t)yr) & 31u) == 0u)) {
        u32x8 x_pk = (tid < n_blk8) ? ld_global_256_ef(xr + tid * 8) : u32x8{0, 0, 0, 0, 0, 0, 0, 0};
        float xf[8];
        float s1 = 0.0f, s2 = 0.0f;
        if (tid < n_blk8) {
            xf[0] = __uint_as_float(x_pk.x0); xf[1] = __uint_as_float(x_pk.x1);
            xf[2] = __uint_as_float(x_pk.x2); xf[3] = __uint_as_float(x_pk.x3);
            xf[4] = __uint_as_float(x_pk.x4); xf[5] = __uint_as_float(x_pk.x5);
            xf[6] = __uint_as_float(x_pk.x6); xf[7] = __uint_as_float(x_pk.x7);
            #pragma unroll
            for (int k = 0; k < 8; ++k) { s1 += xf[k]; s2 = __fmaf_rn(xf[k], xf[k], s2); }
        }
        ln_reduce_pair_1bar(s1, s2);
        float mu = s1 * inv_D;
        float rstd = fast_rsqrt_f32(fmaxf(s2 * inv_D - mu * mu, 0.0f) + eps);
        if (tid == 0) {
            if (mean_out != nullptr) mean_out[r] = mu;
            if (rstd_out != nullptr) rstd_out[r] = rstd;
        }
        if (tid < n_blk8) {
            int c0 = tid * 8;
            u32x8 y_pk;
            float yf[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float wv = (w != nullptr) ? w[c0 + k] : 1.0f;
                float bv = (b != nullptr) ? b[c0 + k] : 0.0f;
                yf[k] = __fmaf_rn((xf[k] - mu) * rstd, wv, bv);
            }
            y_pk.x0 = __float_as_uint(yf[0]); y_pk.x1 = __float_as_uint(yf[1]);
            y_pk.x2 = __float_as_uint(yf[2]); y_pk.x3 = __float_as_uint(yf[3]);
            y_pk.x4 = __float_as_uint(yf[4]); y_pk.x5 = __float_as_uint(yf[5]);
            y_pk.x6 = __float_as_uint(yf[6]); y_pk.x7 = __float_as_uint(yf[7]);
            st_global_256_ef(yr + c0, y_pk);
        }
        return;
    }

    float s1 = 0.0f;
    for (int c = tid; c < D; c += bdim) s1 += xr[c];
    float mu = block_reduce_sum_1bar(s1) * inv_D;
    if (bdim > 32) __syncthreads();
    float s2 = 0.0f;
    for (int c = tid; c < D; c += bdim) { float d = xr[c] - mu; s2 = __fmaf_rn(d, d, s2); }
    float rstd = fast_rsqrt_f32(block_reduce_sum_1bar(s2) * inv_D + eps);
    if (tid == 0) {
        if (mean_out != nullptr) mean_out[r] = mu;
        if (rstd_out != nullptr) rstd_out[r] = rstd;
    }
    for (int c = tid; c < D; c += bdim) {
        float xhat = (xr[c] - mu) * rstd;
        float wv = (w != nullptr) ? w[c] : 1.0f;
        float bv = (b != nullptr) ? b[c] : 0.0f;
        yr[c] = __fmaf_rn(xhat, wv, bv);
    }
}

extern "C" __global__ void mt_layernorm_bwd_bf16(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw_f32,
    float* __restrict__ db_f32,
    int64_t rows, int D, float eps
) {
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    float inv_D = 1.0f / static_cast<float>(D);
    int n_blk = D >> 4;

    if ((D & 15) == 0 && n_blk <= bdim) {
        u32x8 w_pk = (w != nullptr && tid < n_blk) ? ln_ld256_safe(w + tid * 16) : u32x8{0, 0, 0, 0, 0, 0, 0, 0};
        float dw[16] = {0}, db[16] = {0};

        for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
            const __nv_bfloat16* xr = x + r * D;
            const __nv_bfloat16* gr = dy + r * D;
            u32x8 x_pk = {0, 0, 0, 0, 0, 0, 0, 0};
            u32x8 g_pk = {0, 0, 0, 0, 0, 0, 0, 0};
            if (tid < n_blk) {
                x_pk = ln_ld256_safe(xr + tid * 16);
                g_pk = ln_ld256_safe(gr + tid * 16);
            }
            float mu, rstd;
            if (mean_in != nullptr && rstd_in != nullptr) {
                mu = mean_in[r]; rstd = rstd_in[r];
            } else {
                float s1 = 0.0f, s2 = 0.0f;
                if (tid < n_blk) {
                    float a, c;
                    #define _LNB_ST(F) bf16x2_to_f32x2(x_pk.F, a, c); s1 += a + c; s2 = __fmaf_rn(a, a, __fmaf_rn(c, c, s2));
                    _LNB_ST(x0) _LNB_ST(x1) _LNB_ST(x2) _LNB_ST(x3) _LNB_ST(x4) _LNB_ST(x5) _LNB_ST(x6) _LNB_ST(x7)
                    #undef _LNB_ST
                }
                ln_reduce_pair_1bar(s1, s2);
                if (bdim > 32) __syncthreads();
                mu = s1 * inv_D;
                rstd = fast_rsqrt_f32(fmaxf(s2 * inv_D - mu * mu, 0.0f) + eps);
            }
            float sum_gw = 0.0f, sum_gwx = 0.0f;
            if (tid < n_blk) {
                float x0, x1, g0, g1, w0 = 1.0f, w1 = 1.0f;
                #define _LNB_RED(F, I0, I1) \
                    bf16x2_to_f32x2(x_pk.F, x0, x1); bf16x2_to_f32x2(g_pk.F, g0, g1); \
                    if (w != nullptr) { bf16x2_to_f32x2(w_pk.F, w0, w1); } \
                    { float xh0 = (x0 - mu) * rstd, xh1 = (x1 - mu) * rstd; \
                      dw[I0] = __fmaf_rn(g0, xh0, dw[I0]); dw[I1] = __fmaf_rn(g1, xh1, dw[I1]); \
                      db[I0] += g0; db[I1] += g1; \
                      float gw0 = g0 * w0, gw1 = g1 * w1; \
                      sum_gw += gw0 + gw1; sum_gwx = __fmaf_rn(gw0, xh0, __fmaf_rn(gw1, xh1, sum_gwx)); }
                _LNB_RED(x0, 0, 1) _LNB_RED(x1, 2, 3) _LNB_RED(x2, 4, 5) _LNB_RED(x3, 6, 7)
                _LNB_RED(x4, 8, 9) _LNB_RED(x5, 10, 11) _LNB_RED(x6, 12, 13) _LNB_RED(x7, 14, 15)
                #undef _LNB_RED
            }
            ln_reduce_pair_1bar(sum_gw, sum_gwx);
            float c1 = sum_gw * inv_D, c2 = sum_gwx * inv_D;
            if (dx != nullptr && tid < n_blk) {
                u32x8 dx_pk;
                float x0, x1, g0, g1, w0 = 1.0f, w1 = 1.0f;
                #define _LNB_DX(F) \
                    bf16x2_to_f32x2(x_pk.F, x0, x1); bf16x2_to_f32x2(g_pk.F, g0, g1); \
                    if (w != nullptr) { bf16x2_to_f32x2(w_pk.F, w0, w1); } \
                    dx_pk.F = f32x2_to_bf16x2((g0 * w0 - c1 - ((x0 - mu) * rstd) * c2) * rstd, \
                                              (g1 * w1 - c1 - ((x1 - mu) * rstd) * c2) * rstd);
                _LNB_DX(x0) _LNB_DX(x1) _LNB_DX(x2) _LNB_DX(x3) _LNB_DX(x4) _LNB_DX(x5) _LNB_DX(x6) _LNB_DX(x7)
                #undef _LNB_DX
                ln_st256_safe(dx + r * D + tid * 16, dx_pk);
            }
            if (bdim > 32) __syncthreads();
        }
        if (tid < n_blk) {
            if (dw_f32 != nullptr) {
                float* gp = dw_f32 + tid * 16;
                red_global_add_f32x4(gp + 0,  dw[0],  dw[1],  dw[2],  dw[3]);
                red_global_add_f32x4(gp + 4,  dw[4],  dw[5],  dw[6],  dw[7]);
                red_global_add_f32x4(gp + 8,  dw[8],  dw[9],  dw[10], dw[11]);
                red_global_add_f32x4(gp + 12, dw[12], dw[13], dw[14], dw[15]);
            }
            if (db_f32 != nullptr) {
                float* bp = db_f32 + tid * 16;
                red_global_add_f32x4(bp + 0,  db[0],  db[1],  db[2],  db[3]);
                red_global_add_f32x4(bp + 4,  db[4],  db[5],  db[6],  db[7]);
                red_global_add_f32x4(bp + 8,  db[8],  db[9],  db[10], db[11]);
                red_global_add_f32x4(bp + 12, db[12], db[13], db[14], db[15]);
            }
        }
        return;
    }

    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const __nv_bfloat16* xr = x + r * D;
        const __nv_bfloat16* gr = dy + r * D;
        float mu, rstd;
        if (mean_in != nullptr && rstd_in != nullptr) {
            mu = mean_in[r]; rstd = rstd_in[r];
        } else {
            float s1 = 0.0f, s2 = 0.0f;
            for (int c = tid; c < D; c += bdim) { float v = __bfloat162float(xr[c]); s1 += v; s2 = __fmaf_rn(v, v, s2); }
            ln_reduce_pair_1bar(s1, s2);
            if (bdim > 32) __syncthreads();
            mu = s1 * inv_D; rstd = fast_rsqrt_f32(fmaxf(s2 * inv_D - mu * mu, 0.0f) + eps);
        }
        float sum_gw = 0.0f, sum_gwx = 0.0f;
        for (int c = tid; c < D; c += bdim) {
            float g = __bfloat162float(gr[c]), xh = (__bfloat162float(xr[c]) - mu) * rstd;
            float wv = (w != nullptr) ? __bfloat162float(w[c]) : 1.0f;
            if (dw_f32 != nullptr) red_global_add_f32(dw_f32 + c, g * xh);
            if (db_f32 != nullptr) red_global_add_f32(db_f32 + c, g);
            float gw = g * wv; sum_gw += gw; sum_gwx = __fmaf_rn(gw, xh, sum_gwx);
        }
        ln_reduce_pair_1bar(sum_gw, sum_gwx);
        float c1 = sum_gw * inv_D, c2 = sum_gwx * inv_D;
        if (dx != nullptr) {
            for (int c = tid; c < D; c += bdim) {
                float g = __bfloat162float(gr[c]), xh = (__bfloat162float(xr[c]) - mu) * rstd;
                float wv = (w != nullptr) ? __bfloat162float(w[c]) : 1.0f;
                dx[r * D + c] = __float2bfloat16((g * wv - c1 - xh * c2) * rstd);
            }
        }
        if (bdim > 32) __syncthreads();
    }
}

extern "C" __global__ void mt_layernorm_bwd_f32(
    const float* __restrict__ dy,
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ mean_in,
    const float* __restrict__ rstd_in,
    float* __restrict__ dx,
    float* __restrict__ dw_f32,
    float* __restrict__ db_f32,
    int64_t rows, int D, float eps
) {
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    float inv_D = 1.0f / static_cast<float>(D);
    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const float* xr = x + r * D;
        const float* gr = dy + r * D;
        float mu, rstd;
        if (mean_in != nullptr && rstd_in != nullptr) {
            mu = mean_in[r]; rstd = rstd_in[r];
        } else {
            float s1 = 0.0f;
            for (int c = tid; c < D; c += bdim) s1 += xr[c];
            mu = block_reduce_sum_1bar(s1) * inv_D;
            if (bdim > 32) __syncthreads();
            float s2 = 0.0f;
            for (int c = tid; c < D; c += bdim) { float d = xr[c] - mu; s2 = __fmaf_rn(d, d, s2); }
            rstd = fast_rsqrt_f32(block_reduce_sum_1bar(s2) * inv_D + eps);
            if (bdim > 32) __syncthreads();
        }
        float sum_gw = 0.0f, sum_gwx = 0.0f;
        for (int c = tid; c < D; c += bdim) {
            float g = gr[c], xh = (xr[c] - mu) * rstd;
            float wv = (w != nullptr) ? w[c] : 1.0f;
            if (dw_f32 != nullptr) red_global_add_f32(dw_f32 + c, g * xh);
            if (db_f32 != nullptr) red_global_add_f32(db_f32 + c, g);
            float gw = g * wv; sum_gw += gw; sum_gwx = __fmaf_rn(gw, xh, sum_gwx);
        }
        ln_reduce_pair_1bar(sum_gw, sum_gwx);
        float c1 = sum_gw * inv_D, c2 = sum_gwx * inv_D;
        if (dx != nullptr) {
            for (int c = tid; c < D; c += bdim) {
                float g = gr[c], xh = (xr[c] - mu) * rstd;
                float wv = (w != nullptr) ? w[c] : 1.0f;
                dx[r * D + c] = (g * wv - c1 - xh * c2) * rstd;
            }
        }
        if (bdim > 32) __syncthreads();
    }
}
