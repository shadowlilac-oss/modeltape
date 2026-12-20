#pragma once
 // Shared types, alignment-safe 256-bit scale helpers, and chunk-index binary search
 // for SM121A training plumbing kernels (`csrc/train/`).
 // All low-level PTX memory, quantization, and reduction primitives come from `csrc/common/*.cuh`.

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

#define MT_DTYPE_BF16 0
#define MT_DTYPE_F32  1
#define MT_CHUNK_ITERS 8

struct __align__(8) MtTrainTensorDesc {
    uint64_t ptr_a; // p.grad pointer
    uint64_t ptr_b; // accumulator buffer pointer (unused for norm/clip)
    int64_t  numel; // element count N
    int32_t  dtype_a; // 0 = bf16, 1 = f32
    int32_t  dtype_b; // 0 = bf16, 1 = f32
};

__device__ __forceinline__ int tu_find_tensor_idx(
    const int64_t* __restrict__ prefix_chunks,
    int num_tensors,
    int64_t c
) {
    int lo = 0;
    int hi = num_tensors;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        if (prefix_chunks[mid] <= c) lo = mid;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ uint32_t tu_scale_bf16x2(uint32_t pk, float sc) {
    float a, b;
    bf16x2_to_f32x2(pk, a, b);
    return f32x2_to_bf16x2(a * sc, b * sc);
}

__device__ __forceinline__ void tu_scale_bf16_vec16_aligned(__nv_bfloat16* __restrict__ p, float sc) {
    u32x8 v = ld_global_256_ef(p);
    u32x8 vo;
    vo.x0 = tu_scale_bf16x2(v.x0, sc);
    vo.x1 = tu_scale_bf16x2(v.x1, sc);
    vo.x2 = tu_scale_bf16x2(v.x2, sc);
    vo.x3 = tu_scale_bf16x2(v.x3, sc);
    vo.x4 = tu_scale_bf16x2(v.x4, sc);
    vo.x5 = tu_scale_bf16x2(v.x5, sc);
    vo.x6 = tu_scale_bf16x2(v.x6, sc);
    vo.x7 = tu_scale_bf16x2(v.x7, sc);
    st_global_256_ef(p, vo);
}

__device__ __forceinline__ void tu_scale_f32_vec8_aligned(float* __restrict__ p, float sc) {
    u32x8 v = ld_global_256_ef(p);
    u32x8 vo = {
        __float_as_uint(__uint_as_float(v.x0) * sc), __float_as_uint(__uint_as_float(v.x1) * sc),
        __float_as_uint(__uint_as_float(v.x2) * sc), __float_as_uint(__uint_as_float(v.x3) * sc),
        __float_as_uint(__uint_as_float(v.x4) * sc), __float_as_uint(__uint_as_float(v.x5) * sc),
        __float_as_uint(__uint_as_float(v.x6) * sc), __float_as_uint(__uint_as_float(v.x7) * sc)
    };
    st_global_256_ef(p, vo);
}

__device__ __forceinline__ void tu_scale_bf16_inplace_step(
    __nv_bfloat16* __restrict__ g,
    int64_t i,
    int64_t N,
    float sc
) {
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(g + i)) & 31u) == 0u)) {
        tu_scale_bf16_vec16_aligned(g + i, sc);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            g[i + k] = __float2bfloat16(__bfloat162float(g[i + k]) * sc);
        }
    }
}

__device__ __forceinline__ void tu_scale_f32_inplace_step(
    float* __restrict__ g,
    int64_t i,
    int64_t N,
    float sc
) {
    if (i >= N) return;
    if (i + 8 <= N && ((((uintptr_t)(g + i)) & 31u) == 0u)) {
        tu_scale_f32_vec8_aligned(g + i, sc);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) {
            g[i + k] *= sc;
        }
    }
}
