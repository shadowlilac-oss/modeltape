// Core zero-PyTorch SM121A tensor primitives: fill, normal init, and cast.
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

// Counter-based Philox-4x32-7 + Box-Muller fast GPU parameter initializer (256-bit streaming STG, 0 spills)
__device__ __forceinline__ void philox4x32_7(
    uint32_t& c0, uint32_t& c1, uint32_t& c2, uint32_t& c3, uint32_t k0, uint32_t k1
) {
    #pragma unroll
    for (int r = 0; r < 7; ++r) {
        uint32_t hi0 = __umulhi(0xD2511F53u, c0);
        uint32_t lo0 = 0xD2511F53u * c0;
        uint32_t hi1 = __umulhi(0xCD9E8D57u, c2);
        uint32_t lo1 = 0xCD9E8D57u * c2;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
}

__device__ __forceinline__ void box_muller_pair(
    uint32_t u0, uint32_t u1, float std, float& z0, float& z1
) {
    float r = fmaxf(static_cast<float>(u0 >> 8) * (1.0f / 16777216.0f), 1.0f / 16777216.0f);
    float theta = static_cast<float>(u1 >> 8) * (6.283185307179586f / 16777216.0f);
    float rad = std * sqrtf(-2.0f * __logf(r));
    float s, c;
    __sincosf(theta, &s, &c);
    z0 = rad * c;
    z1 = rad * s;
}

extern "C" __global__ __launch_bounds__(256, 4) void mt_init_normal_bf16(
    __nv_bfloat16* __restrict__ out, int64_t N, float std, uint32_t seed_lo, uint32_t seed_hi
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t n16 = (N + 15) >> 4;
    for (int64_t v = tid; v < n16; v += stride) {
        int64_t i = v << 4;
        uint32_t vlo = static_cast<uint32_t>(v);
        uint32_t vhi = static_cast<uint32_t>(v >> 32);
        uint32_t p[8];
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            uint32_t c0 = vlo, c1 = vhi, c2 = static_cast<uint32_t>(b), c3 = 0xA5A55A5Au;
            philox4x32_7(c0, c1, c2, c3, seed_lo, seed_hi);
            float z0, z1, z2, z3;
            box_muller_pair(c0, c1, std, z0, z1);
            box_muller_pair(c2, c3, std, z2, z3);
            p[2 * b]     = f32x2_to_bf16x2(z0, z1);
            p[2 * b + 1] = f32x2_to_bf16x2(z2, z3);
        }
        if (i + 16 <= N && ((((uintptr_t)(out + i)) & 31u) == 0u)) {
            u32x8 pk = {p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]};
            st_global_256_na_ef(out + i, pk);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f0, f1;
                bf16x2_to_f32x2(p[k], f0, f1);
                if (i + 2 * k < N)     out[i + 2 * k]     = __float2bfloat16(f0);
                if (i + 2 * k + 1 < N) out[i + 2 * k + 1] = __float2bfloat16(f1);
            }
        }
    }
}

extern "C" __global__ __launch_bounds__(256, 4) void mt_init_normal_f32(
    float* __restrict__ out, int64_t N, float std, uint32_t seed_lo, uint32_t seed_hi
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t n8 = (N + 7) >> 3;
    for (int64_t v = tid; v < n8; v += stride) {
        int64_t i = v << 3;
        uint32_t vlo = static_cast<uint32_t>(v);
        uint32_t vhi = static_cast<uint32_t>(v >> 32);
        float z[8];
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            uint32_t c0 = vlo, c1 = vhi, c2 = static_cast<uint32_t>(b), c3 = 0x5A5AA5A5u;
            philox4x32_7(c0, c1, c2, c3, seed_lo, seed_hi);
            box_muller_pair(c0, c1, std, z[4 * b],     z[4 * b + 1]);
            box_muller_pair(c2, c3, std, z[4 * b + 2], z[4 * b + 3]);
        }
        if (i + 8 <= N && ((((uintptr_t)(out + i)) & 31u) == 0u)) {
            u32x8 pk = {
                __float_as_uint(z[0]), __float_as_uint(z[1]), __float_as_uint(z[2]), __float_as_uint(z[3]),
                __float_as_uint(z[4]), __float_as_uint(z[5]), __float_as_uint(z[6]), __float_as_uint(z[7])
            };
            st_global_256_na_ef(out + i, pk);
        } else {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (i + k < N) out[i + k] = z[k];
            }
        }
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
