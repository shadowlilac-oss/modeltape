// Core zero-PyTorch SM121A multi-CTA Split-R reductions (inner1 / strided sum & mean fwd + bwd).
// Strictly 0 register spills, 256-bit streaming LDG, SHFL.BFLY block_reduce_sum_256 (reuses csrc/common/).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

// ============================================================================
// Inner-1 Reductions (Layout [outer, R, 1] with Multi-CTA Split-R)
// ============================================================================

__device__ __forceinline__ float sum_bf16x16_u32x8(const u32x8& pk) {
    float a0, a1, s = 0.0f;
    bf16x2_to_f32x2(pk.x0, a0, a1); s += a0 + a1;
    bf16x2_to_f32x2(pk.x1, a0, a1); s += a0 + a1;
    bf16x2_to_f32x2(pk.x2, a0, a1); s += a0 + a1;
    bf16x2_to_f32x2(pk.x3, a0, a1); s += a0 + a1;
    bf16x2_to_f32x2(pk.x4, a0, a1); s += a0 + a1;
    bf16x2_to_f32x2(pk.x5, a0, a1); s += a0 + a1;
    bf16x2_to_f32x2(pk.x6, a0, a1); s += a0 + a1;
    bf16x2_to_f32x2(pk.x7, a0, a1); s += a0 + a1;
    return s;
}

extern "C" __global__ void mt_reduce_inner1_f32(
    const float* __restrict__ x, float* __restrict__ out, int64_t outer, int64_t R, float scale
) {
    int64_t o = blockIdx.x;
    if (o >= outer) return;
    int64_t split_r = gridDim.y;
    int64_t sr = blockIdx.y;
    int64_t chunk = (((R + split_r - 1) / split_r) + 7) & ~7LL;
    int64_t r0 = sr * chunk;
    int64_t r1 = r0 + chunk;
    if (r1 > R) r1 = R;
    const float* row = x + o * R;
    float acc = 0.0f;
    if (r0 < r1) {
        if ((((uintptr_t)(row + r0)) & 31u) == 0u) {
            int64_t r1_v = r0 + ((r1 - r0) & ~7LL);
            for (int64_t r = r0 + threadIdx.x * 8; r < r1_v; r += blockDim.x * 8) {
                u32x8 pk = ld_global_256_ef(row + r);
                acc += __uint_as_float(pk.x0) + __uint_as_float(pk.x1) + __uint_as_float(pk.x2) + __uint_as_float(pk.x3)
                     + __uint_as_float(pk.x4) + __uint_as_float(pk.x5) + __uint_as_float(pk.x6) + __uint_as_float(pk.x7);
            }
            for (int64_t r = r1_v + threadIdx.x; r < r1; r += blockDim.x) acc += row[r];
        } else {
            for (int64_t r = r0 + threadIdx.x; r < r1; r += blockDim.x) acc += row[r];
        }
    }
    acc = block_reduce_sum_256(acc);
    if (threadIdx.x == 0) {
        if (split_r == 1) out[o] = acc * scale;
        else atomicAdd(out + o, acc * scale);
    }
}

extern "C" __global__ void mt_reduce_inner1_bf16_to_f32(
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out_f32, int64_t outer, int64_t R, float scale
) {
    int64_t o = blockIdx.x;
    if (o >= outer) return;
    int64_t split_r = gridDim.y;
    int64_t sr = blockIdx.y;
    int64_t chunk = (((R + split_r - 1) / split_r) + 15) & ~15LL;
    int64_t r0 = sr * chunk;
    int64_t r1 = r0 + chunk;
    if (r1 > R) r1 = R;
    const __nv_bfloat16* row = x + o * R;
    float acc = 0.0f;
    if (r0 < r1) {
        if ((((uintptr_t)(row + r0)) & 31u) == 0u) {
            int64_t r1_v = r0 + ((r1 - r0) & ~15LL);
            for (int64_t r = r0 + threadIdx.x * 16; r < r1_v; r += blockDim.x * 16) {
                acc += sum_bf16x16_u32x8(ld_global_256_ef(row + r));
            }
            for (int64_t r = r1_v + threadIdx.x; r < r1; r += blockDim.x) acc += __bfloat162float(row[r]);
        } else {
            for (int64_t r = r0 + threadIdx.x; r < r1; r += blockDim.x) acc += __bfloat162float(row[r]);
        }
    }
    acc = block_reduce_sum_256(acc);
    if (threadIdx.x == 0) {
        if (split_r == 1) out_f32[o] = acc * scale;
        else atomicAdd(out_f32 + o, acc * scale);
    }
}

extern "C" __global__ void mt_reduce_inner1_bf16(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int64_t outer, int64_t R, float scale
) {
    int64_t o = blockIdx.x;
    if (o >= outer) return;
    const __nv_bfloat16* row = x + o * R;
    float acc = 0.0f;
    if ((((uintptr_t)row) & 31u) == 0u) {
        int64_t r_v = R & ~15LL;
        for (int64_t r = threadIdx.x * 16; r < r_v; r += blockDim.x * 16) {
            acc += sum_bf16x16_u32x8(ld_global_256_ef(row + r));
        }
        for (int64_t r = r_v + threadIdx.x; r < R; r += blockDim.x) acc += __bfloat162float(row[r]);
    } else {
        for (int64_t r = threadIdx.x; r < R; r += blockDim.x) acc += __bfloat162float(row[r]);
    }
    acc = block_reduce_sum_256(acc);
    if (threadIdx.x == 0) out[o] = __float2bfloat16(acc * scale);
}

// ============================================================================
// Strided Reductions & Reduction Backward (Layout [outer, R, inner])
// ============================================================================

extern "C" __global__ void mt_reduce_strided_f32(
    const float* __restrict__ x, float* __restrict__ out, int64_t outer, int64_t R, int64_t inner, float scale
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * inner) return;
    int64_t split_r = gridDim.y;
    int64_t sr = blockIdx.y;
    int64_t chunk = (R + split_r - 1) / split_r;
    int64_t r0 = sr * chunk;
    int64_t r1 = r0 + chunk;
    if (r1 > R) r1 = R;
    int64_t o = idx / inner;
    int64_t j = idx - o * inner;
    const float* base = x + o * R * inner + j;
    float acc = 0.0f;
    for (int64_t r = r0; r < r1; ++r) acc += base[r * inner];
    if (split_r == 1) out[idx] = acc * scale;
    else atomicAdd(out + idx, acc * scale);
}

extern "C" __global__ void mt_reduce_strided_bf16_to_f32(
    const __nv_bfloat16* __restrict__ x, float* __restrict__ out_f32, int64_t outer, int64_t R, int64_t inner, float scale
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * inner) return;
    int64_t split_r = gridDim.y;
    int64_t sr = blockIdx.y;
    int64_t chunk = (R + split_r - 1) / split_r;
    int64_t r0 = sr * chunk;
    int64_t r1 = r0 + chunk;
    if (r1 > R) r1 = R;
    int64_t o = idx / inner;
    int64_t j = idx - o * inner;
    const __nv_bfloat16* base = x + o * R * inner + j;
    float acc = 0.0f;
    for (int64_t r = r0; r < r1; ++r) acc += __bfloat162float(base[r * inner]);
    if (split_r == 1) out_f32[idx] = acc * scale;
    else atomicAdd(out_f32 + idx, acc * scale);
}

extern "C" __global__ void mt_reduce_strided_bf16(
    const __nv_bfloat16* __restrict__ x, __nv_bfloat16* __restrict__ out, int64_t outer, int64_t R, int64_t inner, float scale
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * inner) return;
    int64_t o = idx / inner;
    int64_t j = idx - o * inner;
    const __nv_bfloat16* base = x + o * R * inner + j;
    float acc = 0.0f;
    for (int64_t r = 0; r < R; ++r) acc += __bfloat162float(base[r * inner]);
    out[idx] = __float2bfloat16(acc * scale);
}

extern "C" __global__ void mt_reduce_bwd_f32(
    const float* __restrict__ dy, float* __restrict__ dx, int64_t outer, int64_t R, int64_t inner, float scale
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = outer * R * inner;
    if (idx >= total) return;
    if (inner == 1) {
        int64_t o = (outer == 1) ? 0 : (idx / R);
        dx[idx] = dy[o] * scale;
    } else {
        int64_t j = idx % inner;
        int64_t o = (outer == 1) ? 0 : ((idx / inner) / R);
        dx[idx] = dy[o * inner + j] * scale;
    }
}

extern "C" __global__ void mt_reduce_bwd_bf16(
    const __nv_bfloat16* __restrict__ dy, __nv_bfloat16* __restrict__ dx, int64_t outer, int64_t R, int64_t inner, float scale
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = outer * R * inner;
    if (idx >= total) return;
    if (inner == 1) {
        int64_t o = (outer == 1) ? 0 : (idx / R);
        dx[idx] = __float2bfloat16(__bfloat162float(dy[o]) * scale);
    } else {
        int64_t j = idx % inner;
        int64_t o = (outer == 1) ? 0 : ((idx / inner) / R);
        dx[idx] = __float2bfloat16(__bfloat162float(dy[o * inner + j]) * scale);
    }
}
