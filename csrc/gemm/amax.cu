// SM121A (Blackwell GB10) Zero-Sync On-GPU Strided BF16 Amax Estimator (CUDA-Graph safe).
#include "gemm_common.cuh"

extern "C" __global__ void mt_fast_amax_bf16(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out_pair, // [0] = outer_scale, [1] = inv_outer_scale
    int64_t numel
) {
    int tid = threadIdx.x;
    float mx = 0.0f;
    if (numel <= 65536) {
        int64_t n8 = numel >> 3;
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (int64_t i = tid; i < n8; i += 256) {
            uint4 v = x4[i];
            float a, b;
            bf16x2_to_f32x2(v.x, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            bf16x2_to_f32x2(v.y, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            bf16x2_to_f32x2(v.z, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            bf16x2_to_f32x2(v.w, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
        }
        for (int64_t i = (n8 << 3) + tid; i < numel; i += 256) {
            mx = fmaxf(mx, fabsf(__bfloat162float(x[i])));
        }
    } else {
        // Sample 4096 x 8 = 32,768 BF16 elements evenly across tensor (~0.003 ms)
        int64_t n8 = numel >> 3;
        int64_t step = (n8 + 4095) / 4096;
        const uint4* x4 = reinterpret_cast<const uint4*>(x);
        for (int s = tid; s < 4096; s += 256) {
            int64_t idx = static_cast<int64_t>(s) * step;
            if (idx < n8) {
                uint4 v = x4[idx];
                float a, b;
                bf16x2_to_f32x2(v.x, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
                bf16x2_to_f32x2(v.y, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
                bf16x2_to_f32x2(v.z, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
                bf16x2_to_f32x2(v.w, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            }
        }
        mx *= 1.5f;
    }

    float v = block_reduce_max_256(mx);
    if (tid == 0) {
        float sc = fmaxf(v / 384.0f, 1e-12f);
        out_pair[0] = sc;
        out_pair[1] = 1.0f / sc;
    }
}
