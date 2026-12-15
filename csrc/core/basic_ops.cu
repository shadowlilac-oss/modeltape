// Core zero-PyTorch SM121A tensor primitives: fill, cast, grad_accum, and same-shape/broadcast binary ops.
// Strictly 0 register spills, 256-bit streaming LDG/STG, zero duplicated PTX (reuses csrc/common/).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"

// ============================================================================
// Fill & Cast (256-bit streaming + clean arbitrary-N tail)
// ============================================================================

extern "C" __global__ void mt_fill_f32(float* __restrict__ out, float val, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    if (i + 8 <= N && ((((uintptr_t)(out + i)) & 31u) == 0u)) {
        uint32_t u = __float_as_uint(val);
        u32x8 pk = {u, u, u, u, u, u, u, u};
        st_global_256_ef(out + i, pk);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) out[i + k] = val;
    }
}

extern "C" __global__ void mt_fill_bf16(__nv_bfloat16* __restrict__ out, float val, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(out + i)) & 31u) == 0u)) {
        uint32_t u = f32x2_to_bf16x2(val, val);
        u32x8 pk = {u, u, u, u, u, u, u, u};
        st_global_256_ef(out + i, pk);
    } else {
        __nv_bfloat16 bv = __float2bfloat16(val);
        for (int k = 0; k < 16 && (i + k) < N; ++k) out[i + k] = bv;
    }
}

extern "C" __global__ void mt_cast_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    if (i + 8 <= N && ((((uintptr_t)(in + i)) & 31u) == 0u) && ((((uintptr_t)(out + i)) & 15u) == 0u)) {
        u32x8 src = ld_global_256_ef(in + i);
        u32x4 dst;
        dst.x0 = f32x2_to_bf16x2(__uint_as_float(src.x0), __uint_as_float(src.x1));
        dst.x1 = f32x2_to_bf16x2(__uint_as_float(src.x2), __uint_as_float(src.x3));
        dst.x2 = f32x2_to_bf16x2(__uint_as_float(src.x4), __uint_as_float(src.x5));
        dst.x3 = f32x2_to_bf16x2(__uint_as_float(src.x6), __uint_as_float(src.x7));
        st_global_128_ef(out + i, dst);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) out[i + k] = __float2bfloat16(in[i + k]);
    }
}

extern "C" __global__ void mt_cast_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t N) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    if (i + 8 <= N && ((((uintptr_t)(in + i)) & 15u) == 0u) && ((((uintptr_t)(out + i)) & 31u) == 0u)) {
        u32x4 src = ld_global_128_ef(in + i);
        float f0, f1, f2, f3, f4, f5, f6, f7;
        bf16x2_to_f32x2(src.x0, f0, f1);
        bf16x2_to_f32x2(src.x1, f2, f3);
        bf16x2_to_f32x2(src.x2, f4, f5);
        bf16x2_to_f32x2(src.x3, f6, f7);
        u32x8 dst = {
            __float_as_uint(f0), __float_as_uint(f1), __float_as_uint(f2), __float_as_uint(f3),
            __float_as_uint(f4), __float_as_uint(f5), __float_as_uint(f6), __float_as_uint(f7)
        };
        st_global_256_ef(out + i, dst);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) out[i + k] = __bfloat162float(in[i + k]);
    }
}

// ============================================================================
// 256-bit Streaming Grad Accum & Same-Shape Binary Ops
// ============================================================================

template <int OP>
__device__ __forceinline__ float apply_binop_f32(float a, float b) {
    if constexpr (OP == 0) return a + b;
    if constexpr (OP == 1) return a - b;
    if constexpr (OP == 2) return a * b;
    return a / b;
}

template <int OP>
__device__ __forceinline__ uint32_t binop_bf16x2_pack(uint32_t pa, uint32_t pb) {
    float a0, a1, b0, b1;
    bf16x2_to_f32x2(pa, a0, a1);
    bf16x2_to_f32x2(pb, b0, b1);
    return f32x2_to_bf16x2(apply_binop_f32<OP>(a0, b0), apply_binop_f32<OP>(a1, b1));
}

template <int OP>
__device__ __forceinline__ void binop_bf16_vec16(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ o,
    int64_t N
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(b + i)) & 31u) == 0u) && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vb = ld_global_256_ef(b + i);
        u32x8 vo;
        vo.x0 = binop_bf16x2_pack<OP>(va.x0, vb.x0); vo.x1 = binop_bf16x2_pack<OP>(va.x1, vb.x1);
        vo.x2 = binop_bf16x2_pack<OP>(va.x2, vb.x2); vo.x3 = binop_bf16x2_pack<OP>(va.x3, vb.x3);
        vo.x4 = binop_bf16x2_pack<OP>(va.x4, vb.x4); vo.x5 = binop_bf16x2_pack<OP>(va.x5, vb.x5);
        vo.x6 = binop_bf16x2_pack<OP>(va.x6, vb.x6); vo.x7 = binop_bf16x2_pack<OP>(va.x7, vb.x7);
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            o[i + k] = __float2bfloat16(apply_binop_f32<OP>(__bfloat162float(a[i + k]), __bfloat162float(b[i + k])));
        }
    }
}

template <int OP>
__device__ __forceinline__ void binop_f32_vec8(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ o,
    int64_t N
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    if (i + 8 <= N && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(b + i)) & 31u) == 0u) && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vb = ld_global_256_ef(b + i);
        u32x8 vo;
        vo.x0 = __float_as_uint(apply_binop_f32<OP>(__uint_as_float(va.x0), __uint_as_float(vb.x0)));
        vo.x1 = __float_as_uint(apply_binop_f32<OP>(__uint_as_float(va.x1), __uint_as_float(vb.x1)));
        vo.x2 = __float_as_uint(apply_binop_f32<OP>(__uint_as_float(va.x2), __uint_as_float(vb.x2)));
        vo.x3 = __float_as_uint(apply_binop_f32<OP>(__uint_as_float(va.x3), __uint_as_float(vb.x3)));
        vo.x4 = __float_as_uint(apply_binop_f32<OP>(__uint_as_float(va.x4), __uint_as_float(vb.x4)));
        vo.x5 = __float_as_uint(apply_binop_f32<OP>(__uint_as_float(va.x5), __uint_as_float(vb.x5)));
        vo.x6 = __float_as_uint(apply_binop_f32<OP>(__uint_as_float(va.x6), __uint_as_float(vb.x6)));
        vo.x7 = __float_as_uint(apply_binop_f32<OP>(__uint_as_float(va.x7), __uint_as_float(vb.x7)));
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) o[i + k] = apply_binop_f32<OP>(a[i + k], b[i + k]);
    }
}

extern "C" __global__ void mt_grad_accum_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* out, int64_t N) {
    binop_bf16_vec16<0>(a, b, out, N);
}

extern "C" __global__ void mt_grad_accum_f32(const float* a, const float* b, float* out, int64_t N) {
    binop_f32_vec8<0>(a, b, out, N);
}

extern "C" __global__ void mt_add_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* o, int64_t N) {
    binop_bf16_vec16<0>(a, b, o, N);
}

extern "C" __global__ void mt_sub_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* o, int64_t N) {
    binop_bf16_vec16<1>(a, b, o, N);
}

extern "C" __global__ void mt_mul_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* o, int64_t N) {
    binop_bf16_vec16<2>(a, b, o, N);
}

extern "C" __global__ void mt_div_bf16(const __nv_bfloat16* a, const __nv_bfloat16* b, __nv_bfloat16* o, int64_t N) {
    binop_bf16_vec16<3>(a, b, o, N);
}

extern "C" __global__ void mt_add_f32(const float* a, const float* b, float* o, int64_t N) {
    binop_f32_vec8<0>(a, b, o, N);
}

extern "C" __global__ void mt_sub_f32(const float* a, const float* b, float* o, int64_t N) {
    binop_f32_vec8<1>(a, b, o, N);
}

extern "C" __global__ void mt_mul_f32(const float* a, const float* b, float* o, int64_t N) {
    binop_f32_vec8<2>(a, b, o, N);
}

extern "C" __global__ void mt_div_f32(const float* a, const float* b, float* o, int64_t N) {
    binop_f32_vec8<3>(a, b, o, N);
}

// ============================================================================
// Broadcast-Aware Binary Ops Forward (mode: 0=add, 1=sub, 2=mul, 3=div)
// ============================================================================

__device__ __forceinline__ int64_t bcast_idx(int64_t i, int64_t div, int64_t mod, int64_t N) {
    if (mod == 1) return 0;
    if (div == 1) return (mod == N) ? i : (i % mod);
    return (i / div) % mod;
}

extern "C" __global__ void mt_binop_bcast_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ o,
    int64_t N, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod, int mode
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float av = a[bcast_idx(i, a_div, a_mod, N)];
    float bv = b[bcast_idx(i, b_div, b_mod, N)];
    float r = av + bv;
    if (mode == 1) r = av - bv;
    else if (mode == 2) r = av * bv;
    else if (mode == 3) r = av / bv;
    o[i] = r;
}

extern "C" __global__ void mt_binop_bcast_bf16(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ o,
    int64_t N, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod, int mode
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    float av = __bfloat162float(a[bcast_idx(i, a_div, a_mod, N)]);
    float bv = __bfloat162float(b[bcast_idx(i, b_div, b_mod, N)]);
    float r = av + bv;
    if (mode == 1) r = av - bv;
    else if (mode == 2) r = av * bv;
    else if (mode == 3) r = av / bv;
    o[i] = __float2bfloat16(r);
}
