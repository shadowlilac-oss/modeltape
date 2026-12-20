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

__device__ __forceinline__ uint32_t ptx_redux_max_u32(uint32_t v) {
    uint32_t out;
    asm volatile("redux.sync.max.u32 %0, %1, 0xffffffff;\n" : "=r"(out) : "r"(v));
    return out;
}

__device__ __forceinline__ uint32_t warp_reduce_or_u32(uint32_t v) {
    uint32_t out;
    asm volatile("redux.sync.or.b32 %0, %1, 0xffffffff;\n" : "=r"(out) : "r"(v));
    return out;
}

// 1-cycle hardware warp amax reduction on SM121A using IEEE-754 unsigned bit-order isomorphism.
__device__ __forceinline__ float warp_reduce_amax_f32(float v) {
    uint32_t u = __float_as_uint(v) & 0x7fffffffu;
    return __uint_as_float(ptx_redux_max_u32(u));
}

__device__ __forceinline__ float block_reduce_amax_256(float v) {
    __shared__ uint32_t s_w[8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uint32_t u = ptx_redux_max_u32(__float_as_uint(v) & 0x7fffffffu);
    if (lane == 0) s_w[wid] = u;
    __syncthreads();
    if (wid == 0) {
        uint32_t w = (lane < 8) ? s_w[lane] : 0u;
        w = ptx_redux_max_u32(w);
        if (lane == 0) s_w[0] = w;
    }
    __syncthreads();
    return __uint_as_float(s_w[0]);
}

// Parameterized CTA amax reduction over any blockDim.x <= 1024 (256-thread fast path, 0-spill).
__device__ __forceinline__ float block_reduce_amax(float v) {
    uint32_t u = ptx_redux_max_u32(__float_as_uint(v) & 0x7fffffffu);
    if (blockDim.x <= 32u) return __uint_as_float(u);
    __shared__ uint32_t s_w[32];
    uint32_t wid  = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t nw   = (blockDim.x + 31u) >> 5;
    if (lane == 0u) s_w[wid] = u;
    __syncthreads();
    if (wid == 0u) {
        uint32_t w = (lane < nw) ? s_w[lane] : 0u;
        w = ptx_redux_max_u32(w);
        if (lane == 0u) s_w[0] = w;
    }
    __syncthreads();
    return __uint_as_float(s_w[0]);
}

// Lock-free 1-kernel multi-CTA amax reduction using out_pair[2..3] as self-resetting scratch.
// Safe for gridDim.x >= 1 and any blockDim.x <= 1024; 100% CUDA-Graph compatible (requires out_pair[2..3] zero-init once).
__device__ __forceinline__ void ptx_amax_grid_finalize(
    float mx_cta, float* __restrict__ out_pair, float safety_div_384,
    float* __restrict__ out_pair2 = nullptr
) {
    float v = block_reduce_amax(mx_cta);
    if (threadIdx.x != 0) return;
    if (gridDim.x == 1) {
        float sc = fmaxf(v * safety_div_384, 1e-12f);
        float isc = 1.0f / sc;
        if (out_pair != nullptr) {
            out_pair[0] = sc;
            out_pair[1] = isc;
        }
        if (out_pair2 != nullptr) {
            out_pair2[0] = sc;
            out_pair2[1] = isc;
        }
        return;
    }
    float* primary = (out_pair != nullptr) ? out_pair : out_pair2;
    if (primary == nullptr) return;
    uint32_t* u32 = reinterpret_cast<uint32_t*>(primary);
    uint32_t bits = __float_as_uint(v) & 0x7fffffffu;
    uint32_t prev_cnt;
    asm volatile(
        "{\n"
        "  .reg .u32 _old;\n"
        "  atom.relaxed.gpu.global.max.u32 _old, [%1], %2;\n"
        "  atom.acq_rel.gpu.global.add.u32 %0, [%3], 1;\n"
        "}\n"
        : "=r"(prev_cnt)
        : "l"(&u32[2]), "r"(bits), "l"(&u32[3])
        : "memory"
    );
    if (prev_cnt == static_cast<uint32_t>(gridDim.x - 1)) {
        uint32_t vmax_bits;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];\n"
                     : "=r"(vmax_bits) : "l"(&u32[2]) : "memory");
        float vmax = __uint_as_float(vmax_bits);
        float sc = fmaxf(vmax * safety_div_384, 1e-12f);
        float isc = 1.0f / sc;
        if (out_pair != nullptr) {
            out_pair[0] = sc;
            out_pair[1] = isc;
        }
        if (out_pair2 != nullptr) {
            out_pair2[0] = sc;
            out_pair2[1] = isc;
        }
        asm volatile(
            "st.release.gpu.global.u32 [%0], 0;\n"
            "st.release.gpu.global.u32 [%1], 0;\n"
            :: "l"(&u32[2]), "l"(&u32[3]) : "memory"
        );
    }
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
// 1-Barrier Dynamic Block Reductions (blockDim.x <= 1024, saves 1 __syncthreads)
// ----------------------------------------------------------------------------

__device__ __forceinline__ float block_reduce_sum_1bar(float v) {
    v = warp_reduce_sum(v);
    if (blockDim.x <= 32) return v;
    __shared__ float s_w[32];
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
    __shared__ float s_w[32];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    if (lane == 0) s_w[wid] = v;
    __syncthreads();
    float mx = s_w[0];
    for (int w = 1; w < nw; ++w) mx = fmaxf(mx, s_w[w]);
    return mx;
}
