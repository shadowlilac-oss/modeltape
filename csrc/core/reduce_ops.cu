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

// ============================================================================
// Last-Dim Softmax & Numerically Stable LogSumExp (Forward + Backward)
// ============================================================================

template <typename T>
__device__ __forceinline__ float red_load_f32(const T* p);
template <> __device__ __forceinline__ float red_load_f32<float>(const float* p) { return *p; }
template <> __device__ __forceinline__ float red_load_f32<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }

template <typename T>
__device__ __forceinline__ void red_store_f32(T* p, float v);
template <> __device__ __forceinline__ void red_store_f32<float>(float* p, float v) { *p = v; }
template <> __device__ __forceinline__ void red_store_f32<__nv_bfloat16>(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }

template <typename T>
__device__ __forceinline__ void softmax_fwd_impl(const T* __restrict__ x, T* __restrict__ y, int64_t outer, int64_t R) {
    if (R <= 1024) {
        int64_t o = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
        if (o >= outer) return;
        int lane = threadIdx.x & 31;
        const T* xr = x + o * R;
        T* yr = y + o * R;
        float mx = -1e38f;
        for (int64_t r = lane; r < R; r += 32) mx = fmaxf(mx, red_load_f32(xr + r));
        mx = warp_reduce_max(mx);
        float sm = 0.0f;
        for (int64_t r = lane; r < R; r += 32) sm += expf(red_load_f32(xr + r) - mx);
        float inv_sm = 1.0f / fmaxf(warp_reduce_sum(sm), 1e-20f);
        for (int64_t r = lane; r < R; r += 32) red_store_f32(yr + r, expf(red_load_f32(xr + r) - mx) * inv_sm);
        return;
    }
    int64_t o = blockIdx.x;
    if (o >= outer) return;
    const T* xr = x + o * R;
    T* yr = y + o * R;
    float mx = -1e38f;
    for (int64_t r = threadIdx.x; r < R; r += 256) mx = fmaxf(mx, red_load_f32(xr + r));
    mx = block_reduce_max_256(mx);
    float sm = 0.0f;
    for (int64_t r = threadIdx.x; r < R; r += 256) sm += expf(red_load_f32(xr + r) - mx);
    float inv_sm = 1.0f / fmaxf(block_reduce_sum_256(sm), 1e-20f);
    for (int64_t r = threadIdx.x; r < R; r += 256) red_store_f32(yr + r, expf(red_load_f32(xr + r) - mx) * inv_sm);
}

template <typename T>
__device__ __forceinline__ void softmax_bwd_impl(
    const T* __restrict__ dy, const T* __restrict__ y, T* __restrict__ dx, int64_t outer, int64_t R
) {
    if (R <= 1024) {
        int64_t o = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
        if (o >= outer) return;
        int lane = threadIdx.x & 31;
        const T* dyr = dy + o * R;
        const T* yr = y + o * R;
        T* dxr = dx + o * R;
        float dot = 0.0f;
        for (int64_t r = lane; r < R; r += 32) dot += red_load_f32(dyr + r) * red_load_f32(yr + r);
        dot = warp_reduce_sum(dot);
        for (int64_t r = lane; r < R; r += 32) {
            float yv = red_load_f32(yr + r);
            red_store_f32(dxr + r, yv * (red_load_f32(dyr + r) - dot));
        }
        return;
    }
    int64_t o = blockIdx.x;
    if (o >= outer) return;
    const T* dyr = dy + o * R;
    const T* yr = y + o * R;
    T* dxr = dx + o * R;
    float dot = 0.0f;
    for (int64_t r = threadIdx.x; r < R; r += 256) dot += red_load_f32(dyr + r) * red_load_f32(yr + r);
    dot = block_reduce_sum_256(dot);
    for (int64_t r = threadIdx.x; r < R; r += 256) {
        float yv = red_load_f32(yr + r);
        red_store_f32(dxr + r, yv * (red_load_f32(dyr + r) - dot));
    }
}

template <typename T>
__device__ __forceinline__ void logsumexp_fwd_impl(
    const T* __restrict__ x, float* __restrict__ out, int64_t outer, int64_t R
) {
    if (R <= 1024) {
        int64_t o = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
        if (o >= outer) return;
        int lane = threadIdx.x & 31;
        const T* xr = x + o * R;
        float mx = -1e38f;
        for (int64_t r = lane; r < R; r += 32) mx = fmaxf(mx, red_load_f32(xr + r));
        mx = warp_reduce_max(mx);
        float sm = 0.0f;
        for (int64_t r = lane; r < R; r += 32) sm += expf(red_load_f32(xr + r) - mx);
        sm = warp_reduce_sum(sm);
        if (lane == 0) out[o] = mx + logf(fmaxf(sm, 1e-20f));
        return;
    }
    int64_t o = blockIdx.x;
    if (o >= outer) return;
    const T* xr = x + o * R;
    float mx = -1e38f;
    for (int64_t r = threadIdx.x; r < R; r += 256) mx = fmaxf(mx, red_load_f32(xr + r));
    mx = block_reduce_max_256(mx);
    float sm = 0.0f;
    for (int64_t r = threadIdx.x; r < R; r += 256) sm += expf(red_load_f32(xr + r) - mx);
    sm = block_reduce_sum_256(sm);
    if (threadIdx.x == 0) out[o] = mx + logf(fmaxf(sm, 1e-20f));
}

template <typename T>
__device__ __forceinline__ void logsumexp_bwd_impl(
    const float* __restrict__ dy, const T* __restrict__ x, const float* __restrict__ lse,
    T* __restrict__ dx, int64_t outer, int64_t R
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = outer * R;
    if (idx >= total) return;
    int64_t o = idx / R;
    float g = dy[o] * expf(red_load_f32(x + idx) - lse[o]);
    red_store_f32(dx + idx, g);
}

extern "C" __global__ void mt_softmax_fwd_bf16(const __nv_bfloat16* x, __nv_bfloat16* y, int64_t outer, int64_t R) {
    softmax_fwd_impl(x, y, outer, R);
}
extern "C" __global__ void mt_softmax_fwd_f32(const float* x, float* y, int64_t outer, int64_t R) {
    softmax_fwd_impl(x, y, outer, R);
}
extern "C" __global__ void mt_softmax_bwd_bf16(const __nv_bfloat16* dy, const __nv_bfloat16* y, __nv_bfloat16* dx, int64_t outer, int64_t R) {
    softmax_bwd_impl(dy, y, dx, outer, R);
}
extern "C" __global__ void mt_softmax_bwd_f32(const float* dy, const float* y, float* dx, int64_t outer, int64_t R) {
    softmax_bwd_impl(dy, y, dx, outer, R);
}
extern "C" __global__ void mt_logsumexp_fwd_bf16(const __nv_bfloat16* x, float* out, int64_t outer, int64_t R) {
    logsumexp_fwd_impl(x, out, outer, R);
}
extern "C" __global__ void mt_logsumexp_fwd_f32(const float* x, float* out, int64_t outer, int64_t R) {
    logsumexp_fwd_impl(x, out, outer, R);
}
extern "C" __global__ void mt_logsumexp_bwd_bf16(const float* dy, const __nv_bfloat16* x, const float* lse, __nv_bfloat16* dx, int64_t outer, int64_t R) {
    logsumexp_bwd_impl(dy, x, lse, dx, outer, R);
}
extern "C" __global__ void mt_logsumexp_bwd_f32(const float* dy, const float* x, const float* lse, float* dx, int64_t outer, int64_t R) {
    logsumexp_bwd_impl(dy, x, lse, dx, outer, R);
}
