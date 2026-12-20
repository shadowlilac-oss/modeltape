 // SM121A (Blackwell GB10) 256-Bit Vectorized Weight Format Casts (F32 / F16 <-> BF16).
 // Zero spills, pure csrc/common/{ptx_mem,ptx_quant}.cuh primitives.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"

extern "C" __global__ void mt_wq_cast_f32_to_bf16(
    const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t N
) {
    int64_t base = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (base >= N) return;
    if (base + 16 <= N) {
        u32x8 a = ld_global_256_safe(src + base);
        u32x8 b = ld_global_256_safe(src + base + 8);
        u32x8 out;
        out.x0 = f32x2_to_bf16x2(__uint_as_float(a.x0), __uint_as_float(a.x1));
        out.x1 = f32x2_to_bf16x2(__uint_as_float(a.x2), __uint_as_float(a.x3));
        out.x2 = f32x2_to_bf16x2(__uint_as_float(a.x4), __uint_as_float(a.x5));
        out.x3 = f32x2_to_bf16x2(__uint_as_float(a.x6), __uint_as_float(a.x7));
        out.x4 = f32x2_to_bf16x2(__uint_as_float(b.x0), __uint_as_float(b.x1));
        out.x5 = f32x2_to_bf16x2(__uint_as_float(b.x2), __uint_as_float(b.x3));
        out.x6 = f32x2_to_bf16x2(__uint_as_float(b.x4), __uint_as_float(b.x5));
        out.x7 = f32x2_to_bf16x2(__uint_as_float(b.x6), __uint_as_float(b.x7));
        st_global_256_safe(dst + base, out);
    } else {
        for (int64_t i = base; i < N; ++i) dst[i] = __float2bfloat16(src[i]);
    }
}

extern "C" __global__ void mt_wq_cast_bf16_to_f32(
    const __nv_bfloat16* __restrict__ src, float* __restrict__ dst, int64_t N
) {
    int64_t base = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (base >= N) return;
    if (base + 16 <= N) {
        u32x8 in = ld_global_256_safe(src + base);
        u32x8 o0, o1;
        float f0, f1;
        bf16x2_to_f32x2(in.x0, f0, f1);
        o0.x0 = __float_as_uint(f0);
        o0.x1 = __float_as_uint(f1);
        bf16x2_to_f32x2(in.x1, f0, f1);
        o0.x2 = __float_as_uint(f0);
        o0.x3 = __float_as_uint(f1);
        bf16x2_to_f32x2(in.x2, f0, f1);
        o0.x4 = __float_as_uint(f0);
        o0.x5 = __float_as_uint(f1);
        bf16x2_to_f32x2(in.x3, f0, f1);
        o0.x6 = __float_as_uint(f0);
        o0.x7 = __float_as_uint(f1);
        bf16x2_to_f32x2(in.x4, f0, f1);
        o1.x0 = __float_as_uint(f0);
        o1.x1 = __float_as_uint(f1);
        bf16x2_to_f32x2(in.x5, f0, f1);
        o1.x2 = __float_as_uint(f0);
        o1.x3 = __float_as_uint(f1);
        bf16x2_to_f32x2(in.x6, f0, f1);
        o1.x4 = __float_as_uint(f0);
        o1.x5 = __float_as_uint(f1);
        bf16x2_to_f32x2(in.x7, f0, f1);
        o1.x6 = __float_as_uint(f0);
        o1.x7 = __float_as_uint(f1);
        st_global_256_safe(dst + base, o0);
        st_global_256_safe(dst + base + 8, o1);
    } else {
        for (int64_t i = base; i < N; ++i) dst[i] = __bfloat162float(src[i]);
    }
}

extern "C" __global__ void mt_wq_cast_f16_to_bf16(
    const __half* __restrict__ src, __nv_bfloat16* __restrict__ dst, int64_t N
) {
    int64_t base = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (base >= N) return;
    if (base + 16 <= N) {
        u32x8 in = ld_global_256_safe(src + base);
        u32x8 out;
        float a, b;
        ptx_f16x2_to_f32x2(in.x0, a, b);
        out.x0 = f32x2_to_bf16x2(a, b);
        ptx_f16x2_to_f32x2(in.x1, a, b);
        out.x1 = f32x2_to_bf16x2(a, b);
        ptx_f16x2_to_f32x2(in.x2, a, b);
        out.x2 = f32x2_to_bf16x2(a, b);
        ptx_f16x2_to_f32x2(in.x3, a, b);
        out.x3 = f32x2_to_bf16x2(a, b);
        ptx_f16x2_to_f32x2(in.x4, a, b);
        out.x4 = f32x2_to_bf16x2(a, b);
        ptx_f16x2_to_f32x2(in.x5, a, b);
        out.x5 = f32x2_to_bf16x2(a, b);
        ptx_f16x2_to_f32x2(in.x6, a, b);
        out.x6 = f32x2_to_bf16x2(a, b);
        ptx_f16x2_to_f32x2(in.x7, a, b);
        out.x7 = f32x2_to_bf16x2(a, b);
        st_global_256_safe(dst + base, out);
    } else {
        for (int64_t i = base; i < N; ++i) dst[i] = __float2bfloat16(__half2float(src[i]));
    }
}

extern "C" __global__ void mt_wq_cast_bf16_to_f16(
    const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, int64_t N
) {
    int64_t base = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (base >= N) return;
    if (base + 16 <= N) {
        u32x8 in = ld_global_256_safe(src + base);
        u32x8 out;
        float a, b;
        bf16x2_to_f32x2(in.x0, a, b);
        out.x0 = ptx_f32x2_to_f16x2(a, b);
        bf16x2_to_f32x2(in.x1, a, b);
        out.x1 = ptx_f32x2_to_f16x2(a, b);
        bf16x2_to_f32x2(in.x2, a, b);
        out.x2 = ptx_f32x2_to_f16x2(a, b);
        bf16x2_to_f32x2(in.x3, a, b);
        out.x3 = ptx_f32x2_to_f16x2(a, b);
        bf16x2_to_f32x2(in.x4, a, b);
        out.x4 = ptx_f32x2_to_f16x2(a, b);
        bf16x2_to_f32x2(in.x5, a, b);
        out.x5 = ptx_f32x2_to_f16x2(a, b);
        bf16x2_to_f32x2(in.x6, a, b);
        out.x6 = ptx_f32x2_to_f16x2(a, b);
        bf16x2_to_f32x2(in.x7, a, b);
        out.x7 = ptx_f32x2_to_f16x2(a, b);
        st_global_256_safe(dst + base, out);
    } else {
        for (int64_t i = base; i < N; ++i) dst[i] = __float2half_rn(__bfloat162float(src[i]));
    }
}

extern "C" __global__ void mt_wq_cast_f16_to_f32(
    const __half* __restrict__ src, float* __restrict__ dst, int64_t N
) {
    int64_t base = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (base >= N) return;
    if (base + 16 <= N) {
        u32x8 in = ld_global_256_safe(src + base);
        u32x8 o0, o1;
        float a, b;
        ptx_f16x2_to_f32x2(in.x0, a, b);
        o0.x0 = __float_as_uint(a);
        o0.x1 = __float_as_uint(b);
        ptx_f16x2_to_f32x2(in.x1, a, b);
        o0.x2 = __float_as_uint(a);
        o0.x3 = __float_as_uint(b);
        ptx_f16x2_to_f32x2(in.x2, a, b);
        o0.x4 = __float_as_uint(a);
        o0.x5 = __float_as_uint(b);
        ptx_f16x2_to_f32x2(in.x3, a, b);
        o0.x6 = __float_as_uint(a);
        o0.x7 = __float_as_uint(b);
        ptx_f16x2_to_f32x2(in.x4, a, b);
        o1.x0 = __float_as_uint(a);
        o1.x1 = __float_as_uint(b);
        ptx_f16x2_to_f32x2(in.x5, a, b);
        o1.x2 = __float_as_uint(a);
        o1.x3 = __float_as_uint(b);
        ptx_f16x2_to_f32x2(in.x6, a, b);
        o1.x4 = __float_as_uint(a);
        o1.x5 = __float_as_uint(b);
        ptx_f16x2_to_f32x2(in.x7, a, b);
        o1.x6 = __float_as_uint(a);
        o1.x7 = __float_as_uint(b);
        st_global_256_safe(dst + base, o0);
        st_global_256_safe(dst + base + 8, o1);
    } else {
        for (int64_t i = base; i < N; ++i) dst[i] = __half2float(src[i]);
    }
}
