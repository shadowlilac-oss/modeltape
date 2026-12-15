// Core zero-PyTorch SM121A unary & elementwise backward ops: scale, neg, unary activations, mul/div bwd.
// Strictly 0 register spills, 256-bit streaming LDG/STG, zero duplicated PTX (reuses csrc/common/).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"

// ============================================================================
// 256-bit Streaming Scale & Neg Ops
// ============================================================================

extern "C" __global__ void mt_scale_bf16(const __nv_bfloat16* a, float sc, __nv_bfloat16* o, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vo;
        vo.x0 = ptx_bf16x2_scale_f32(va.x0, sc); vo.x1 = ptx_bf16x2_scale_f32(va.x1, sc);
        vo.x2 = ptx_bf16x2_scale_f32(va.x2, sc); vo.x3 = ptx_bf16x2_scale_f32(va.x3, sc);
        vo.x4 = ptx_bf16x2_scale_f32(va.x4, sc); vo.x5 = ptx_bf16x2_scale_f32(va.x5, sc);
        vo.x6 = ptx_bf16x2_scale_f32(va.x6, sc); vo.x7 = ptx_bf16x2_scale_f32(va.x7, sc);
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) o[i + k] = __float2bfloat16(__bfloat162float(a[i + k]) * sc);
    }
}

extern "C" __global__ void mt_scale_f32(const float* a, float sc, float* o, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    if (i + 8 <= N && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vo = {
            __float_as_uint(__uint_as_float(va.x0) * sc), __float_as_uint(__uint_as_float(va.x1) * sc),
            __float_as_uint(__uint_as_float(va.x2) * sc), __float_as_uint(__uint_as_float(va.x3) * sc),
            __float_as_uint(__uint_as_float(va.x4) * sc), __float_as_uint(__uint_as_float(va.x5) * sc),
            __float_as_uint(__uint_as_float(va.x6) * sc), __float_as_uint(__uint_as_float(va.x7) * sc)
        };
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) o[i + k] = a[i + k] * sc;
    }
}

extern "C" __global__ void mt_neg_bf16(const __nv_bfloat16* a, __nv_bfloat16* o, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(a + i);
        const uint32_t m = 0x80008000u;
        u32x8 vo = {va.x0 ^ m, va.x1 ^ m, va.x2 ^ m, va.x3 ^ m, va.x4 ^ m, va.x5 ^ m, va.x6 ^ m, va.x7 ^ m};
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) o[i + k] = __float2bfloat16(-__bfloat162float(a[i + k]));
    }
}

extern "C" __global__ void mt_neg_f32(const float* a, float* o, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    if (i + 8 <= N && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(a + i);
        const uint32_t m = 0x80000000u;
        u32x8 vo = {va.x0 ^ m, va.x1 ^ m, va.x2 ^ m, va.x3 ^ m, va.x4 ^ m, va.x5 ^ m, va.x6 ^ m, va.x7 ^ m};
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) o[i + k] = -a[i + k];
    }
}

// ============================================================================
// Standalone Unary Activations (Forward + Backward, BF16 & FP32)
// ============================================================================

__device__ __forceinline__ float eval_unary_fwd(float x, int mode, float p1, float p2) {
    if (mode == 0) return fast_silu_f32(x);
    if (mode == 1) return fast_gelu_f32(x);
    if (mode == 2) return fmaxf(x, 0.0f);
    if (mode == 3) return fast_sigmoid_f32(x);
    if (mode == 4) return fast_tanh_f32(x);
    if (mode == 5) return expf(x);
    if (mode == 6) return logf(fmaxf(x, 1e-30f));
    if (mode == 7) return sqrtf(fmaxf(x, 0.0f));
    if (mode == 8) return rsqrtf(fmaxf(x, 1e-30f));
    if (mode == 9) return (p1 == 2.0f) ? (x * x) : ((p1 == 0.5f) ? sqrtf(fmaxf(x, 0.0f)) : powf(x, p1));
    if (mode == 10) return fminf(fmaxf(x, p1), p2);
    if (mode == 11) return fabsf(x);
    if (mode == 12) return sinf(x);
    if (mode == 13) return cosf(x);
    if (mode == 14) return (x > 20.0f) ? x : log1pf(expf(x));
    return x;
}

__device__ __forceinline__ float eval_unary_bwd(float g, float x, int mode, float p1, float p2) {
    if (mode == 0) {
        float s = fast_sigmoid_f32(x);
        return g * (s * (1.0f + x * (1.0f - s)));
    }
    if (mode == 1) return g * fast_gelu_bwd_f32(x);
    if (mode == 2) return (x > 0.0f) ? g : 0.0f;
    if (mode == 3) {
        float s = fast_sigmoid_f32(x);
        return g * s * (1.0f - s);
    }
    if (mode == 4) {
        float t = fast_tanh_f32(x);
        return g * (1.0f - t * t);
    }
    if (mode == 5) return g * expf(x);
    if (mode == 6) return g / fmaxf(x, 1e-30f);
    if (mode == 7) return g * 0.5f * rsqrtf(fmaxf(x, 1e-30f));
    if (mode == 8) {
        float rs = rsqrtf(fmaxf(x, 1e-30f));
        return -0.5f * g * rs * rs * rs;
    }
    if (mode == 9) {
        float d = (p1 == 2.0f) ? (2.0f * x) : ((p1 == 1.0f) ? 1.0f : (p1 * powf(x, p1 - 1.0f)));
        return g * d;
    }
    if (mode == 10) return (x >= p1 && x <= p2) ? g : 0.0f;
    if (mode == 11) return (x > 0.0f) ? g : ((x < 0.0f) ? -g : 0.0f);
    if (mode == 12) return g * cosf(x);
    if (mode == 13) return -g * sinf(x);
    if (mode == 14) return g * fast_sigmoid_f32(x);
    return g;
}

extern "C" __global__ void mt_unary_act_fwd(
    const __nv_bfloat16* a, __nv_bfloat16* o, int64_t N, int mode, float p1, float p2
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vo;
        float x0, x1;
        #define _UN_F(F) bf16x2_to_f32x2(va.F, x0, x1); vo.F = f32x2_to_bf16x2(eval_unary_fwd(x0, mode, p1, p2), eval_unary_fwd(x1, mode, p1, p2));
        _UN_F(x0) _UN_F(x1) _UN_F(x2) _UN_F(x3) _UN_F(x4) _UN_F(x5) _UN_F(x6) _UN_F(x7)
        #undef _UN_F
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            o[i + k] = __float2bfloat16(eval_unary_fwd(__bfloat162float(a[i + k]), mode, p1, p2));
        }
    }
}

extern "C" __global__ void mt_unary_act_bwd(
    const __nv_bfloat16* dy, const __nv_bfloat16* a, __nv_bfloat16* dx, int64_t N, int mode, float p1, float p2
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(dy + i)) & 31u) == 0u) && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(dx + i)) & 31u) == 0u)) {
        u32x8 vg = ld_global_256_ef(dy + i);
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vo;
        float g0, g1, x0, x1;
        #define _UN_B(F) bf16x2_to_f32x2(vg.F, g0, g1); bf16x2_to_f32x2(va.F, x0, x1); vo.F = f32x2_to_bf16x2(eval_unary_bwd(g0, x0, mode, p1, p2), eval_unary_bwd(g1, x1, mode, p1, p2));
        _UN_B(x0) _UN_B(x1) _UN_B(x2) _UN_B(x3) _UN_B(x4) _UN_B(x5) _UN_B(x6) _UN_B(x7)
        #undef _UN_B
        st_global_256_ef(dx + i, vo);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            dx[i + k] = __float2bfloat16(eval_unary_bwd(__bfloat162float(dy[i + k]), __bfloat162float(a[i + k]), mode, p1, p2));
        }
    }
}

extern "C" __global__ void mt_unary_act_fwd_f32(
    const float* __restrict__ a, float* __restrict__ o, int64_t N, int mode, float p1, float p2
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    if (i + 8 <= N && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vo = {
            __float_as_uint(eval_unary_fwd(__uint_as_float(va.x0), mode, p1, p2)),
            __float_as_uint(eval_unary_fwd(__uint_as_float(va.x1), mode, p1, p2)),
            __float_as_uint(eval_unary_fwd(__uint_as_float(va.x2), mode, p1, p2)),
            __float_as_uint(eval_unary_fwd(__uint_as_float(va.x3), mode, p1, p2)),
            __float_as_uint(eval_unary_fwd(__uint_as_float(va.x4), mode, p1, p2)),
            __float_as_uint(eval_unary_fwd(__uint_as_float(va.x5), mode, p1, p2)),
            __float_as_uint(eval_unary_fwd(__uint_as_float(va.x6), mode, p1, p2)),
            __float_as_uint(eval_unary_fwd(__uint_as_float(va.x7), mode, p1, p2)),
        };
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) o[i + k] = eval_unary_fwd(a[i + k], mode, p1, p2);
    }
}

extern "C" __global__ void mt_unary_act_bwd_f32(
    const float* __restrict__ dy, const float* __restrict__ a, float* __restrict__ dx, int64_t N, int mode, float p1, float p2
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    if (i + 8 <= N && ((((uintptr_t)(dy + i)) & 31u) == 0u) && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(dx + i)) & 31u) == 0u)) {
        u32x8 vg = ld_global_256_ef(dy + i);
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vo = {
            __float_as_uint(eval_unary_bwd(__uint_as_float(vg.x0), __uint_as_float(va.x0), mode, p1, p2)),
            __float_as_uint(eval_unary_bwd(__uint_as_float(vg.x1), __uint_as_float(va.x1), mode, p1, p2)),
            __float_as_uint(eval_unary_bwd(__uint_as_float(vg.x2), __uint_as_float(va.x2), mode, p1, p2)),
            __float_as_uint(eval_unary_bwd(__uint_as_float(vg.x3), __uint_as_float(va.x3), mode, p1, p2)),
            __float_as_uint(eval_unary_bwd(__uint_as_float(vg.x4), __uint_as_float(va.x4), mode, p1, p2)),
            __float_as_uint(eval_unary_bwd(__uint_as_float(vg.x5), __uint_as_float(va.x5), mode, p1, p2)),
            __float_as_uint(eval_unary_bwd(__uint_as_float(vg.x6), __uint_as_float(va.x6), mode, p1, p2)),
            __float_as_uint(eval_unary_bwd(__uint_as_float(vg.x7), __uint_as_float(va.x7), mode, p1, p2)),
        };
        st_global_256_ef(dx + i, vo);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) dx[i + k] = eval_unary_bwd(dy[i + k], a[i + k], mode, p1, p2);
    }
}

// ============================================================================
// Same-Shape & Broadcast Mul / Div Backward
// ============================================================================

__device__ __forceinline__ int64_t unary_bcast_idx(int64_t i, int64_t div, int64_t mod, int64_t N) {
    if (mod == 1) return 0;
    if (div == 1) return (mod == N) ? i : (i % mod);
    return (i / div) % mod;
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

extern "C" __global__ void mt_mul_bwd_bcast_f32(
    const float* __restrict__ dy, const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ da, float* __restrict__ db,
    int64_t N, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = dy[i];
    if (da != nullptr) da[i] = g * b[unary_bcast_idx(i, b_div, b_mod, N)];
    if (db != nullptr) db[i] = g * a[unary_bcast_idx(i, a_div, a_mod, N)];
}

extern "C" __global__ void mt_mul_bwd_bcast_bf16(
    const __nv_bfloat16* __restrict__ dy, const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ da, __nv_bfloat16* __restrict__ db,
    int64_t N, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = __bfloat162float(dy[i]);
    if (da != nullptr) da[i] = __float2bfloat16(g * __bfloat162float(b[unary_bcast_idx(i, b_div, b_mod, N)]));
    if (db != nullptr) db[i] = __float2bfloat16(g * __bfloat162float(a[unary_bcast_idx(i, a_div, a_mod, N)]));
}

extern "C" __global__ void mt_div_bwd_bcast_f32(
    const float* __restrict__ dy, const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ da, float* __restrict__ db,
    int64_t N, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = dy[i];
    float bv = b[unary_bcast_idx(i, b_div, b_mod, N)];
    float inv_b = 1.0f / bv;
    if (da != nullptr) da[i] = g * inv_b;
    if (db != nullptr) db[i] = -g * a[unary_bcast_idx(i, a_div, a_mod, N)] * inv_b * inv_b;
}

extern "C" __global__ void mt_div_bwd_bcast_bf16(
    const __nv_bfloat16* __restrict__ dy, const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ da, __nv_bfloat16* __restrict__ db,
    int64_t N, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float g = __bfloat162float(dy[i]);
    float bv = __bfloat162float(b[unary_bcast_idx(i, b_div, b_mod, N)]);
    float inv_b = 1.0f / bv;
    if (da != nullptr) da[i] = __float2bfloat16(g * inv_b);
    if (db != nullptr) db[i] = __float2bfloat16(-g * __bfloat162float(a[unary_bcast_idx(i, a_div, a_mod, N)]) * inv_b * inv_b);
}
