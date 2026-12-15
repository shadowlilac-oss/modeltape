// Core zero-PyTorch SM121A tensor primitives (embed, grad_accum, fill, cast, split/concat/slice, basic elemwise).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_mem.cuh"
#include "common/ptx_math.cuh"
#include "common/ptx_quant.cuh"

extern "C" __global__ void mt_fill_f32(float* __restrict__ out, float val, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = val;
}

extern "C" __global__ void mt_fill_bf16(__nv_bfloat16* __restrict__ out, float val, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = __float2bfloat16(val);
}

extern "C" __global__ void mt_cast_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = __float2bfloat16(in[i]);
}

extern "C" __global__ void mt_cast_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) out[i] = __bfloat162float(in[i]);
}

extern "C" __global__ void mt_grad_accum_bf16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int64_t N
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) out[p] = __float2bfloat16(__bfloat162float(a[p]) + __bfloat162float(b[p]));
    }
}

extern "C" __global__ void mt_grad_accum_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    int64_t N
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) out[p] = a[p] + b[p];
    }
}

// 256-bit streaming Embedding Lookup (when D % 16 == 0, else clean scalar tail)
extern "C" __global__ void mt_embed_fwd(
    const int32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int64_t T, int D, int V
) {
    int64_t t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = tokens[t];
    if (tok < 0 || tok >= V) tok = 0;
    const __nv_bfloat16* src = w + (int64_t)tok * D;
    __nv_bfloat16* dst = out + t * D;
    int tid = threadIdx.x;
    if ((D & 15) == 0) {
        for (int c = tid * 16; c < D; c += blockDim.x * 16) {
            u32x8 pk = ld_global_256_ef(src + c);
            st_global_256_ef(dst + c, pk);
        }
    } else {
        for (int c = tid; c < D; c += blockDim.x) dst[c] = src[c];
    }
}

extern "C" __global__ void mt_embed_bwd(
    const int32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ dy,
    float* __restrict__ dw_f32,
    int64_t T, int D, int V
) {
    int64_t t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = tokens[t];
    if (tok < 0 || tok >= V) return;
    const __nv_bfloat16* g = dy + t * D;
    float* dst = dw_f32 + (int64_t)tok * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        atomicAdd(dst + c, __bfloat162float(g[c]));
    }
}

// Standalone basic BF16 elementwise ops (when not absorbed by FUSED_ELEMWISE)
extern "C" __global__ void mt_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* o, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) o[p] = __float2bfloat16(__bfloat162float(a[p]) + __bfloat162float(b[p]));
    }
}

extern "C" __global__ void mt_sub_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* o, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) o[p] = __float2bfloat16(__bfloat162float(a[p]) - __bfloat162float(b[p]));
    }
}

extern "C" __global__ void mt_mul_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* o, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) o[p] = __float2bfloat16(__bfloat162float(a[p]) * __bfloat162float(b[p]));
    }
}

extern "C" __global__ void mt_scale_bf16(const __nv_bfloat16* a, float sc, __nv_bfloat16* o, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) o[p] = __float2bfloat16(__bfloat162float(a[p]) * sc);
    }
}

extern "C" __global__ void mt_neg_bf16(const __nv_bfloat16* a, __nv_bfloat16* o, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) o[p] = __float2bfloat16(-__bfloat162float(a[p]));
    }
}

extern "C" __global__ void mt_unary_act_fwd(const __nv_bfloat16* a, __nv_bfloat16* o, int64_t N, int mode) {
    // mode: 0=silu, 1=gelu, 2=relu, 3=sigmoid, 4=tanh
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) {
            float x = __bfloat162float(a[p]);
            float y = x;
            if (mode == 0) y = fast_silu_f32(x);
            else if (mode == 1) y = fast_gelu_f32(x);
            else if (mode == 2) y = fmaxf(x, 0.0f);
            else if (mode == 3) y = fast_sigmoid_f32(x);
            else if (mode == 4) y = fast_tanh_f32(x);
            o[p] = __float2bfloat16(y);
        }
    }
}

extern "C" __global__ void mt_unary_act_bwd(
    const __nv_bfloat16* dy, const __nv_bfloat16* a, __nv_bfloat16* dx, int64_t N, int mode
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) {
            float g = __bfloat162float(dy[p]);
            float x = __bfloat162float(a[p]);
            float d = g;
            if (mode == 0) {
                float s = fast_sigmoid_f32(x);
                d = g * (s * (1.0f + x * (1.0f - s)));
            } else if (mode == 1) {
                d = g * fast_gelu_bwd_f32(x);
            } else if (mode == 2) {
                d = (x > 0.0f) ? g : 0.0f;
            } else if (mode == 3) {
                float s = fast_sigmoid_f32(x);
                d = g * s * (1.0f - s);
            } else if (mode == 4) {
                float t = fast_tanh_f32(x);
                d = g * (1.0f - t * t);
            }
            dx[p] = __float2bfloat16(d);
        }
    }
}

extern "C" __global__ void mt_mul_bwd_bf16(
    const __nv_bfloat16* dy, const __nv_bfloat16* a, const __nv_bfloat16* b,
    __nv_bfloat16* da, __nv_bfloat16* db, int64_t N
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t p = i + k;
        if (p < N) {
            float g = __bfloat162float(dy[p]);
            da[p] = __float2bfloat16(g * __bfloat162float(b[p]));
            db[p] = __float2bfloat16(g * __bfloat162float(a[p]));
        }
    }
}

extern "C" __global__ void mt_add_f32(const float* a, const float* b, float* o, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) o[i] = a[i] + b[i];
}

extern "C" __global__ void mt_sub_f32(const float* a, const float* b, float* o, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) o[i] = a[i] - b[i];
}

extern "C" __global__ void mt_mul_f32(const float* a, const float* b, float* o, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) o[i] = a[i] * b[i];
}

extern "C" __global__ void mt_scale_f32(const float* a, float sc, float* o, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) o[i] = a[i] * sc;
}

extern "C" __global__ void mt_neg_f32(const float* a, float* o, int64_t N) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) o[i] = -a[i];
}

// Last-dim slice / split / concat helpers (works for arbitrary row sizes)
extern "C" __global__ void mt_slice_lastdim_fwd(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int64_t rows, int src_D, int dst_D, int col_off
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* sp = src + r * src_D + col_off;
    __nv_bfloat16* dp = dst + r * dst_D;
    for (int c = threadIdx.x; c < dst_D; c += blockDim.x) dp[c] = sp[c];
}

extern "C" __global__ void mt_slice_lastdim_scatter(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int64_t rows, int src_D, int dst_D, int col_off
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* sp = src + r * src_D;
    __nv_bfloat16* dp = dst + r * dst_D + col_off;
    for (int c = threadIdx.x; c < src_D; c += blockDim.x) dp[c] = sp[c];
}
