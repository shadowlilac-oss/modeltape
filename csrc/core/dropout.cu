// Core SM121A stateless 4-round Philox-2x32 PRNG and 256-bit streaming dropout (fwd + bwd).
// Strictly 0 register spills, full 256-bit aligned fast paths, CUDA-Graph & @recompute safe.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"

// ============================================================================
// Stateless 4-Round Philox-2x32 PRNG + 256-Bit Streaming Dropout
// ============================================================================

__device__ __forceinline__ float mt_philox_u01(uint32_t seed, uint32_t salt, uint64_t idx) {
    uint32_t c0 = static_cast<uint32_t>(idx);
    uint32_t c1 = salt ^ static_cast<uint32_t>(idx >> 32);
    uint32_t k0 = seed ^ 0x9E3779B9u;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t hi = __umulhi(0xD2511F53u, c0);
        uint32_t lo = 0xD2511F53u * c0;
        c0 = hi ^ k0 ^ c1;
        c1 = lo;
        k0 += 0x9E3779B9u;
    }
    return static_cast<float>(c0 >> 8) * (1.0f / 16777216.0f);
}

__device__ __forceinline__ float mt_drop_eval(
    float v, uint32_t seed, uint32_t is_train, uint32_t salt, uint64_t idx, float p, float inv_keep
) {
    if (!is_train) return v;
    return (mt_philox_u01(seed, salt, idx) >= p) ? (v * inv_keep) : 0.0f;
}

__device__ __forceinline__ void dropout_bf16_impl(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    const uint32_t* __restrict__ rng_state, uint32_t salt, float p, float inv_keep, int64_t N
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    uint32_t seed = rng_state[0];
    uint32_t is_train = rng_state[1];
    if (i + 16 <= N && ((((uintptr_t)(src + i)) & 31u) == 0u) && ((((uintptr_t)(dst + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(src + i);
        if (!is_train) {
            st_global_256_ef(dst + i, va);
            return;
        }
        u32x8 vo;
        float x0, x1;
        uint64_t base = static_cast<uint64_t>(i);
        #define _DR_P(F, K0, K1) \
            bf16x2_to_f32x2(va.F, x0, x1); \
            vo.F = f32x2_to_bf16x2(mt_drop_eval(x0, seed, 1u, salt, base + (K0), p, inv_keep), \
                                   mt_drop_eval(x1, seed, 1u, salt, base + (K1), p, inv_keep));
        _DR_P(x0, 0, 1)  _DR_P(x1, 2, 3)  _DR_P(x2, 4, 5)  _DR_P(x3, 6, 7)
        _DR_P(x4, 8, 9)  _DR_P(x5, 10, 11) _DR_P(x6, 12, 13) _DR_P(x7, 14, 15)
        #undef _DR_P
        st_global_256_ef(dst + i, vo);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            float v = __bfloat162float(src[i + k]);
            dst[i + k] = __float2bfloat16(
                mt_drop_eval(v, seed, is_train, salt, static_cast<uint64_t>(i + k), p, inv_keep)
            );
        }
    }
}

__device__ __forceinline__ void dropout_f32_impl(
    const float* __restrict__ src, float* __restrict__ dst,
    const uint32_t* __restrict__ rng_state, uint32_t salt, float p, float inv_keep, int64_t N
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    uint32_t seed = rng_state[0];
    uint32_t is_train = rng_state[1];
    if (i + 8 <= N && ((((uintptr_t)(src + i)) & 31u) == 0u) && ((((uintptr_t)(dst + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(src + i);
        if (!is_train) {
            st_global_256_ef(dst + i, va);
            return;
        }
        uint64_t b = static_cast<uint64_t>(i);
        u32x8 vo = {
            __float_as_uint(mt_drop_eval(__uint_as_float(va.x0), seed, 1u, salt, b + 0u, p, inv_keep)),
            __float_as_uint(mt_drop_eval(__uint_as_float(va.x1), seed, 1u, salt, b + 1u, p, inv_keep)),
            __float_as_uint(mt_drop_eval(__uint_as_float(va.x2), seed, 1u, salt, b + 2u, p, inv_keep)),
            __float_as_uint(mt_drop_eval(__uint_as_float(va.x3), seed, 1u, salt, b + 3u, p, inv_keep)),
            __float_as_uint(mt_drop_eval(__uint_as_float(va.x4), seed, 1u, salt, b + 4u, p, inv_keep)),
            __float_as_uint(mt_drop_eval(__uint_as_float(va.x5), seed, 1u, salt, b + 5u, p, inv_keep)),
            __float_as_uint(mt_drop_eval(__uint_as_float(va.x6), seed, 1u, salt, b + 6u, p, inv_keep)),
            __float_as_uint(mt_drop_eval(__uint_as_float(va.x7), seed, 1u, salt, b + 7u, p, inv_keep)),
        };
        st_global_256_ef(dst + i, vo);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) {
            dst[i + k] = mt_drop_eval(src[i + k], seed, is_train, salt, static_cast<uint64_t>(i + k), p, inv_keep);
        }
    }
}

extern "C" __global__ void mt_dropout_fwd_bf16(
    const __nv_bfloat16* x, __nv_bfloat16* y, const uint32_t* rng_state, uint32_t salt, float p, float inv_keep, int64_t N
) {
    dropout_bf16_impl(x, y, rng_state, salt, p, inv_keep, N);
}

extern "C" __global__ void mt_dropout_fwd_f32(
    const float* x, float* y, const uint32_t* rng_state, uint32_t salt, float p, float inv_keep, int64_t N
) {
    dropout_f32_impl(x, y, rng_state, salt, p, inv_keep, N);
}

extern "C" __global__ void mt_dropout_bwd_bf16(
    const __nv_bfloat16* dy, __nv_bfloat16* dx, const uint32_t* rng_state, uint32_t salt, float p, float inv_keep, int64_t N
) {
    dropout_bf16_impl(dy, dx, rng_state, salt, p, inv_keep, N);
}

extern "C" __global__ void mt_dropout_bwd_f32(
    const float* dy, float* dx, const uint32_t* rng_state, uint32_t salt, float p, float inv_keep, int64_t N
) {
    dropout_f32_impl(dy, dx, rng_state, salt, p, inv_keep, N);
}
