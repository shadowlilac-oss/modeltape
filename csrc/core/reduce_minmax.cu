// Core SM121A REDUCE_MAX / REDUCE_MIN forward & backward (8-warp/CTA when R <= 1024 + exact first-win argidx).
// Strictly 0 register spills, CUDA-Graph & @recompute safe.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/reduce.cuh"

template <typename T>
__device__ __forceinline__ float ex_load(const T* p);
template <> __device__ __forceinline__ float ex_load<float>(const float* p) {
    return *p;
}
template <> __device__ __forceinline__ float ex_load<__nv_bfloat16>(const __nv_bfloat16* p) {
    return __bfloat162float(*p);
}

template <typename T>
__device__ __forceinline__ void ex_store(T* p, float v);
template <> __device__ __forceinline__ void ex_store<float>(float* p, float v) {
    *p = v;
}
template <> __device__ __forceinline__ void ex_store<__nv_bfloat16>(__nv_bfloat16* p, float v) {
    *p = __float2bfloat16(v);
}

// ============================================================================
// REDUCE_MAX / REDUCE_MIN (8-warp/CTA when R <= 1024 + Exact First-Win Argidx)
// ============================================================================

template <typename T>
__device__ __forceinline__ void reduce_minmax_fwd_impl(
    const T* __restrict__ x, T* __restrict__ out, int32_t* __restrict__ argidx,
    int64_t outer, int64_t R, int64_t inner, int is_max
) {
    if (inner == 1 && R <= 1024) {
        int64_t o = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
        if (o >= outer) return;
        int lane = threadIdx.x & 31;
        const T* xr = x + o * R;
        float best_v = is_max ? -1e38f : 1e38f;
        int32_t best_r = 0x7fffffff;
        for (int64_t r = lane; r < R; r += 32) {
            float v = ex_load(xr + r);
            bool better = is_max ? (v > best_v || (v == best_v && r < best_r))
                                 : (v < best_v || (v == best_v && r < best_r));
            if (better) {
                best_v = v;
                best_r = static_cast<int32_t>(r);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t or_ = __shfl_xor_sync(0xffffffffu, best_r, off);
            bool better = is_max ? (ov > best_v || (ov == best_v && or_ < best_r))
                                 : (ov < best_v || (ov == best_v && or_ < best_r));
            if (better) {
                best_v = ov;
                best_r = or_;
            }
        }
        if (lane == 0) {
            ex_store(out + o, best_v);
            if (argidx != nullptr) argidx[o] = best_r;
        }
        return;
    }
    if (inner == 1) {
        int64_t o = blockIdx.x;
        if (o >= outer) return;
        const T* xr = x + o * R;
        float best_v = is_max ? -1e38f : 1e38f;
        int32_t best_r = 0x7fffffff;
        for (int64_t r = threadIdx.x; r < R; r += 256) {
            float v = ex_load(xr + r);
            bool better = is_max ? (v > best_v || (v == best_v && r < best_r))
                                 : (v < best_v || (v == best_v && r < best_r));
            if (better) {
                best_v = v;
                best_r = static_cast<int32_t>(r);
            }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int32_t or_ = __shfl_xor_sync(0xffffffffu, best_r, off);
            bool better = is_max ? (ov > best_v || (ov == best_v && or_ < best_r))
                                 : (ov < best_v || (ov == best_v && or_ < best_r));
            if (better) {
                best_v = ov;
                best_r = or_;
            }
        }
        __shared__ float s_v[8];
        __shared__ int32_t s_r[8];
        if ((threadIdx.x & 31) == 0) {
            s_v[threadIdx.x >> 5] = best_v;
            s_r[threadIdx.x >> 5] = best_r;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float fv = s_v[0];
            int32_t fr = s_r[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) {
                float ov = s_v[w];
                int32_t or_ = s_r[w];
                bool better = is_max ? (ov > fv || (ov == fv && or_ < fr))
                                     : (ov < fv || (ov == fv && or_ < fr));
                if (better) {
                    fv = ov;
                    fr = or_;
                }
            }
            ex_store(out + o, fv);
            if (argidx != nullptr) argidx[o] = fr;
        }
        return;
    }

    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * inner) return;
    int64_t o = idx / inner;
    int64_t j = idx - o * inner;
    const T* base = x + o * R * inner + j;
    float best_v = ex_load(base);
    int32_t best_r = 0;
    for (int64_t r = 1; r < R; ++r) {
        float v = ex_load(base + r * inner);
        if (is_max ? (v > best_v) : (v < best_v)) {
            best_v = v;
            best_r = static_cast<int32_t>(r);
        }
    }
    ex_store(out + idx, best_v);
    if (argidx != nullptr) argidx[idx] = best_r;
}

template <typename T>
__device__ __forceinline__ void reduce_minmax_bwd_impl(
    const T* __restrict__ dy, const int32_t* __restrict__ argidx, T* __restrict__ dx,
    int64_t outer, int64_t R, int64_t inner
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= outer * inner) return;
    int64_t o = idx / inner;
    int64_t j = idx - o * inner;
    int32_t r = argidx[idx];
    if (r >= 0 && r < R) dx[(o * R + r) * inner + j] = dy[idx];
}

extern "C" __global__ void mt_reduce_minmax_fwd_bf16(
    const __nv_bfloat16* x, __nv_bfloat16* out, int32_t* argidx, int64_t outer, int64_t R, int64_t inner, int is_max
) {
    reduce_minmax_fwd_impl(x, out, argidx, outer, R, inner, is_max);
}

extern "C" __global__ void mt_reduce_minmax_fwd_f32(
    const float* x, float* out, int32_t* argidx, int64_t outer, int64_t R, int64_t inner, int is_max
) {
    reduce_minmax_fwd_impl(x, out, argidx, outer, R, inner, is_max);
}

extern "C" __global__ void mt_reduce_minmax_bwd_bf16(
    const __nv_bfloat16* dy, const int32_t* argidx, __nv_bfloat16* dx, int64_t outer, int64_t R, int64_t inner
) {
    reduce_minmax_bwd_impl(dy, argidx, dx, outer, R, inner);
}

extern "C" __global__ void mt_reduce_minmax_bwd_f32(
    const float* dy, const int32_t* argidx, float* dx, int64_t outer, int64_t R, int64_t inner
) {
    reduce_minmax_bwd_impl(dy, argidx, dx, outer, R, inner);
}
