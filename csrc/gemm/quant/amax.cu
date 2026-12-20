 // SM121A (Blackwell GB10) Zero-Sync On-GPU Strided BF16 Amax Estimators (CUDA-Graph safe).
#include "gemm/gemm_common.cuh"

template <int MAX_Q, int STRIDED_SAFETY_NUM, int STRIDED_SAFETY_DEN>
__device__ __forceinline__ void mt_fast_amax_bf16_impl(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out_pair, // [0] = outer_scale, [1] = inv_outer_scale, [2..3] = lock-free scratch
    int64_t numel
) {
    int tid = threadIdx.x;
    int bid = static_cast<int>(blockIdx.x);
    int gdim = static_cast<int>(gridDim.x);
    float mx = 0.0f;
    float safety_div = 1.0f / static_cast<float>(MAX_Q);
    if (numel <= 65536) {
        int64_t n8 = numel >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        int64_t stride = static_cast<int64_t>(gdim) * 256;
        for (int64_t i = static_cast<int64_t>(bid) * 256 + tid; i < n8; i += stride) {
            uint4 v = x4[i];
            float a, b;
            bf16x2_to_f32x2(v.x, a, b);
            mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            bf16x2_to_f32x2(v.y, a, b);
            mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            bf16x2_to_f32x2(v.z, a, b);
            mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            bf16x2_to_f32x2(v.w, a, b);
            mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
        }
        if (bid == 0) {
            for (int64_t i = (n8 << 3) + tid; i < numel; i += 256) {
                mx = fmaxf(mx, fabsf(__bfloat162float(x[i])));
            }
        }
    } else {
         // Sample 4096 x 8 = 32,768 BF16 elements across all SMs in parallel (~0.008 ms!)
        int64_t n8 = numel >> 3;
        int64_t step = (n8 + 4095) / 4096;
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        int stride = gdim * 256;
        for (int s = bid * 256 + tid; s < 4096; s += stride) {
            int64_t idx = static_cast<int64_t>(s) * step;
            if (idx < n8) {
                uint4 v = x4[idx];
                float a, b;
                bf16x2_to_f32x2(v.x, a, b);
                mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
                bf16x2_to_f32x2(v.y, a, b);
                mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
                bf16x2_to_f32x2(v.z, a, b);
                mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
                bf16x2_to_f32x2(v.w, a, b);
                mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            }
        }
        safety_div = (static_cast<float>(STRIDED_SAFETY_NUM) / static_cast<float>(STRIDED_SAFETY_DEN))
                   / static_cast<float>(MAX_Q);
    }

    ptx_amax_grid_finalize(mx, out_pair, safety_div);
}

extern "C" __global__ void mt_fast_amax_bf16(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out_pair,
    int64_t numel
) {
    mt_fast_amax_bf16_impl<384, 3, 2>(x, out_pair, numel);
}

extern "C" __global__ void mt_fast_amax_bf16_fp8(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out_pair,
    int64_t numel
) {
    mt_fast_amax_bf16_impl<448, 5, 4>(x, out_pair, numel);
}
