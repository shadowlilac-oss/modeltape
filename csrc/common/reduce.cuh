#pragma once
// Shared SM121A warp & block reductions using SHFL.BFLY.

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
