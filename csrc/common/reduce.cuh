#pragma once
// Shared SM121A sub-warp, warp & block reductions using SHFL.BFLY.

#include <stdint.h>

// ----------------------------------------------------------------------------
// Sub-Warp (Pair & Quad) Butterfly Reductions
// ----------------------------------------------------------------------------

__device__ __forceinline__ float pair_reduce_sum(float v) {
    return v + __shfl_xor_sync(0xffffffffu, v, 1);
}

__device__ __forceinline__ float pair_reduce_max(float v) {
    return fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
}

__device__ __forceinline__ float quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ float quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float quad_reduce_min(float v) {
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fminf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

// ----------------------------------------------------------------------------
// Full-Warp (32-Thread) Butterfly Reductions
// ----------------------------------------------------------------------------

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_reduce_min(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t warp_reduce_or_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        v |= __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// ----------------------------------------------------------------------------
// 128-Thread (4-Warp) Block Reductions
// ----------------------------------------------------------------------------

__device__ __forceinline__ float block_reduce_sum_128(float v) {
    __shared__ float s_w[4];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    return s_w[0] + s_w[1] + s_w[2] + s_w[3];
}

__device__ __forceinline__ float block_reduce_max_128(float v) {
    __shared__ float s_w[4];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_reduce_max(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    return fmaxf(fmaxf(s_w[0], s_w[1]), fmaxf(s_w[2], s_w[3]));
}

__device__ __forceinline__ float block_reduce_min_128(float v) {
    __shared__ float s_w[4];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_reduce_min(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    return fminf(fminf(s_w[0], s_w[1]), fminf(s_w[2], s_w[3]));
}

// ----------------------------------------------------------------------------
// 256-Thread (8-Warp) Block Reductions
// ----------------------------------------------------------------------------

__device__ __forceinline__ float block_reduce_sum_256(float v) {
    __shared__ float s_w[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_reduce_sum(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    float out = (lane < 8) ? s_w[lane] : 0.0f;
    if (wid == 0) {
        out = warp_reduce_sum(out);
        if (lane == 0) s_w[0] = out;
    }
    __syncthreads();
    return s_w[0];
}

__device__ __forceinline__ float block_reduce_max_256(float v) {
    __shared__ float s_w[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_reduce_max(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    float out = (lane < 8) ? s_w[lane] : -1e38f;
    if (wid == 0) {
        out = warp_reduce_max(out);
        if (lane == 0) s_w[0] = out;
    }
    __syncthreads();
    return s_w[0];
}

__device__ __forceinline__ float block_reduce_min_256(float v) {
    __shared__ float s_w[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_reduce_min(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    float out = (lane < 8) ? s_w[lane] : 1e38f;
    if (wid == 0) {
        out = warp_reduce_min(out);
        if (lane == 0) s_w[0] = out;
    }
    __syncthreads();
    return s_w[0];
}

__device__ __forceinline__ uint32_t block_reduce_or_u32_256(uint32_t v) {
    __shared__ uint32_t s_w[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    v = warp_reduce_or_u32(v);
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    uint32_t out = (lane < 8) ? s_w[lane] : 0u;
    if (wid == 0) {
        out = warp_reduce_or_u32(out);
        if (lane == 0) s_w[0] = out;
    }
    __syncthreads();
    return s_w[0];
}

// ----------------------------------------------------------------------------
// 1-Barrier Dynamic Block Reductions (blockDim.x <= 512, saves 1 __syncthreads)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float block_reduce_sum_1bar(float v) {
    v = warp_reduce_sum(v);
    if (blockDim.x <= 32) return v;
    __shared__ float s_w[16];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    float tot = 0.0f;
    for (int w = 0; w < nw; ++w) tot += s_w[w];
    return tot;
}

__device__ __forceinline__ float block_reduce_max_1bar(float v) {
    v = warp_reduce_max(v);
    if (blockDim.x <= 32) return v;
    __shared__ float s_w[16];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    float mx = s_w[0];
    for (int w = 1; w < nw; ++w) mx = fmaxf(mx, s_w[w]);
    return mx;
}
