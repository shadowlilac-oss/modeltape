 // SM121A (Blackwell GB10) 256-bit Streaming Gradient Accumulation Kernels:
 //   - Single-tensor BF16/F32 <-> F32/BF16 accumulation & fused K-th micro-step finalize
 //   - Single-launch persistent multi-tensor batched accumulation across all model parameters
 // Strictly 0 register spills, zero duplicated PTX, zero magic shape hardcoding.

#include "train_common.cuh"

 // ============================================================================
 // Device 256-bit Streaming Accumulate / Finalize Helpers (aligned + tail)
 // ============================================================================

__device__ __forceinline__ void tu_accum_bf16_to_f32_step(
    const __nv_bfloat16* __restrict__ g,
    float* __restrict__ acc,
    int64_t i,
    int64_t N,
    float alpha,
    float beta
) {
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(g + i)) & 31u) == 0u) && ((((uintptr_t)(acc + i)) & 31u) == 0u)) {
        u32x8 vg = ld_global_256_ef(g + i);
        float f0, f1, f2, f3, f4, f5, f6, f7;
        bf16x2_to_f32x2(vg.x0, f0, f1);
        bf16x2_to_f32x2(vg.x1, f2, f3);
        bf16x2_to_f32x2(vg.x2, f4, f5);
        bf16x2_to_f32x2(vg.x3, f6, f7);
        u32x8 vo0;
        if (beta == 0.0f) {
            vo0 = {
                __float_as_uint(alpha * f0), __float_as_uint(alpha * f1),
                __float_as_uint(alpha * f2), __float_as_uint(alpha * f3),
                __float_as_uint(alpha * f4), __float_as_uint(alpha * f5),
                __float_as_uint(alpha * f6), __float_as_uint(alpha * f7)
            };
        } else {
            u32x8 va0 = ld_global_256_ef(acc + i);
            vo0 = {
                __float_as_uint(fmaf(alpha, f0, beta * __uint_as_float(va0.x0))),
                __float_as_uint(fmaf(alpha, f1, beta * __uint_as_float(va0.x1))),
                __float_as_uint(fmaf(alpha, f2, beta * __uint_as_float(va0.x2))),
                __float_as_uint(fmaf(alpha, f3, beta * __uint_as_float(va0.x3))),
                __float_as_uint(fmaf(alpha, f4, beta * __uint_as_float(va0.x4))),
                __float_as_uint(fmaf(alpha, f5, beta * __uint_as_float(va0.x5))),
                __float_as_uint(fmaf(alpha, f6, beta * __uint_as_float(va0.x6))),
                __float_as_uint(fmaf(alpha, f7, beta * __uint_as_float(va0.x7)))
            };
        }
        st_global_256_ef(acc + i, vo0);

        bf16x2_to_f32x2(vg.x4, f0, f1);
        bf16x2_to_f32x2(vg.x5, f2, f3);
        bf16x2_to_f32x2(vg.x6, f4, f5);
        bf16x2_to_f32x2(vg.x7, f6, f7);
        u32x8 vo1;
        if (beta == 0.0f) {
            vo1 = {
                __float_as_uint(alpha * f0), __float_as_uint(alpha * f1),
                __float_as_uint(alpha * f2), __float_as_uint(alpha * f3),
                __float_as_uint(alpha * f4), __float_as_uint(alpha * f5),
                __float_as_uint(alpha * f6), __float_as_uint(alpha * f7)
            };
        } else {
            u32x8 va1 = ld_global_256_ef(acc + i + 8);
            vo1 = {
                __float_as_uint(fmaf(alpha, f0, beta * __uint_as_float(va1.x0))),
                __float_as_uint(fmaf(alpha, f1, beta * __uint_as_float(va1.x1))),
                __float_as_uint(fmaf(alpha, f2, beta * __uint_as_float(va1.x2))),
                __float_as_uint(fmaf(alpha, f3, beta * __uint_as_float(va1.x3))),
                __float_as_uint(fmaf(alpha, f4, beta * __uint_as_float(va1.x4))),
                __float_as_uint(fmaf(alpha, f5, beta * __uint_as_float(va1.x5))),
                __float_as_uint(fmaf(alpha, f6, beta * __uint_as_float(va1.x6))),
                __float_as_uint(fmaf(alpha, f7, beta * __uint_as_float(va1.x7)))
            };
        }
        st_global_256_ef(acc + i + 8, vo1);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            float gv = __bfloat162float(g[i + k]);
            acc[i + k] = (beta == 0.0f) ? (alpha * gv) : fmaf(alpha, gv, beta * acc[i + k]);
        }
    }
}

__device__ __forceinline__ void tu_finalize_f32_to_bf16_step(
    const float* __restrict__ acc,
    __nv_bfloat16* __restrict__ g,
    int64_t i,
    int64_t N,
    float alpha,
    float out_scale,
    int add_g
) {
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(acc + i)) & 31u) == 0u) && ((((uintptr_t)(g + i)) & 31u) == 0u)) {
        u32x8 va0 = ld_global_256_ef(acc + i);
        u32x8 va1 = ld_global_256_ef(acc + i + 8);
        u32x8 vo;
        if (add_g) {
            u32x8 vg = ld_global_256_ef(g + i);
            float g0, g1;
            bf16x2_to_f32x2(vg.x0, g0, g1);
            vo.x0 = f32x2_to_bf16x2(fmaf(alpha, g0, __uint_as_float(va0.x0)) * out_scale,
                                    fmaf(alpha, g1, __uint_as_float(va0.x1)) * out_scale);
            bf16x2_to_f32x2(vg.x1, g0, g1);
            vo.x1 = f32x2_to_bf16x2(fmaf(alpha, g0, __uint_as_float(va0.x2)) * out_scale,
                                    fmaf(alpha, g1, __uint_as_float(va0.x3)) * out_scale);
            bf16x2_to_f32x2(vg.x2, g0, g1);
            vo.x2 = f32x2_to_bf16x2(fmaf(alpha, g0, __uint_as_float(va0.x4)) * out_scale,
                                    fmaf(alpha, g1, __uint_as_float(va0.x5)) * out_scale);
            bf16x2_to_f32x2(vg.x3, g0, g1);
            vo.x3 = f32x2_to_bf16x2(fmaf(alpha, g0, __uint_as_float(va0.x6)) * out_scale,
                                    fmaf(alpha, g1, __uint_as_float(va0.x7)) * out_scale);
            bf16x2_to_f32x2(vg.x4, g0, g1);
            vo.x4 = f32x2_to_bf16x2(fmaf(alpha, g0, __uint_as_float(va1.x0)) * out_scale,
                                    fmaf(alpha, g1, __uint_as_float(va1.x1)) * out_scale);
            bf16x2_to_f32x2(vg.x5, g0, g1);
            vo.x5 = f32x2_to_bf16x2(fmaf(alpha, g0, __uint_as_float(va1.x2)) * out_scale,
                                    fmaf(alpha, g1, __uint_as_float(va1.x3)) * out_scale);
            bf16x2_to_f32x2(vg.x6, g0, g1);
            vo.x6 = f32x2_to_bf16x2(fmaf(alpha, g0, __uint_as_float(va1.x4)) * out_scale,
                                    fmaf(alpha, g1, __uint_as_float(va1.x5)) * out_scale);
            bf16x2_to_f32x2(vg.x7, g0, g1);
            vo.x7 = f32x2_to_bf16x2(fmaf(alpha, g0, __uint_as_float(va1.x6)) * out_scale,
                                    fmaf(alpha, g1, __uint_as_float(va1.x7)) * out_scale);
        } else {
            vo.x0 = f32x2_to_bf16x2(__uint_as_float(va0.x0) * out_scale, __uint_as_float(va0.x1) * out_scale);
            vo.x1 = f32x2_to_bf16x2(__uint_as_float(va0.x2) * out_scale, __uint_as_float(va0.x3) * out_scale);
            vo.x2 = f32x2_to_bf16x2(__uint_as_float(va0.x4) * out_scale, __uint_as_float(va0.x5) * out_scale);
            vo.x3 = f32x2_to_bf16x2(__uint_as_float(va0.x6) * out_scale, __uint_as_float(va0.x7) * out_scale);
            vo.x4 = f32x2_to_bf16x2(__uint_as_float(va1.x0) * out_scale, __uint_as_float(va1.x1) * out_scale);
            vo.x5 = f32x2_to_bf16x2(__uint_as_float(va1.x2) * out_scale, __uint_as_float(va1.x3) * out_scale);
            vo.x6 = f32x2_to_bf16x2(__uint_as_float(va1.x4) * out_scale, __uint_as_float(va1.x5) * out_scale);
            vo.x7 = f32x2_to_bf16x2(__uint_as_float(va1.x6) * out_scale, __uint_as_float(va1.x7) * out_scale);
        }
        st_global_256_ef(g + i, vo);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            float v = add_g ? fmaf(alpha, __bfloat162float(g[i + k]), acc[i + k]) : acc[i + k];
            g[i + k] = __float2bfloat16(v * out_scale);
        }
    }
}

__device__ __forceinline__ void tu_accum_bf16_to_bf16_step(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t i,
    int64_t N,
    float alpha,
    float beta,
    float out_scale
) {
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(src + i)) & 31u) == 0u) && ((((uintptr_t)(dst + i)) & 31u) == 0u)) {
        u32x8 vs = ld_global_256_ef(src + i);
        u32x8 vo;
        if (beta == 0.0f) {
            float sc = alpha * out_scale;
            vo.x0 = tu_scale_bf16x2(vs.x0, sc);
            vo.x1 = tu_scale_bf16x2(vs.x1, sc);
            vo.x2 = tu_scale_bf16x2(vs.x2, sc);
            vo.x3 = tu_scale_bf16x2(vs.x3, sc);
            vo.x4 = tu_scale_bf16x2(vs.x4, sc);
            vo.x5 = tu_scale_bf16x2(vs.x5, sc);
            vo.x6 = tu_scale_bf16x2(vs.x6, sc);
            vo.x7 = tu_scale_bf16x2(vs.x7, sc);
        } else {
            u32x8 vd = ld_global_256_ef(dst + i);
            float a0, a1, b0, b1;
            #define TU_COMB_BF16(FLD) do { \
                bf16x2_to_f32x2(vs.FLD, a0, a1); \
                bf16x2_to_f32x2(vd.FLD, b0, b1); \
                vo.FLD = f32x2_to_bf16x2(fmaf(alpha, a0, beta * b0) * out_scale, \
                                         fmaf(alpha, a1, beta * b1) * out_scale); \
            } while (0)
            TU_COMB_BF16(x0);
            TU_COMB_BF16(x1);
            TU_COMB_BF16(x2);
            TU_COMB_BF16(x3);
            TU_COMB_BF16(x4);
            TU_COMB_BF16(x5);
            TU_COMB_BF16(x6);
            TU_COMB_BF16(x7);
            #undef TU_COMB_BF16
        }
        st_global_256_ef(dst + i, vo);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            float sv = __bfloat162float(src[i + k]);
            float v = (beta == 0.0f) ? (alpha * sv) : fmaf(alpha, sv, beta * __bfloat162float(dst[i + k]));
            dst[i + k] = __float2bfloat16(v * out_scale);
        }
    }
}

__device__ __forceinline__ void tu_accum_f32_to_f32_step(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int64_t i,
    int64_t N,
    float alpha,
    float beta,
    float out_scale
) {
    if (i >= N) return;
    if (i + 8 <= N && ((((uintptr_t)(src + i)) & 31u) == 0u) && ((((uintptr_t)(dst + i)) & 31u) == 0u)) {
        u32x8 vs = ld_global_256_ef(src + i);
        u32x8 vo;
        if (beta == 0.0f) {
            float sc = alpha * out_scale;
            vo = {
                __float_as_uint(__uint_as_float(vs.x0) * sc), __float_as_uint(__uint_as_float(vs.x1) * sc),
                __float_as_uint(__uint_as_float(vs.x2) * sc), __float_as_uint(__uint_as_float(vs.x3) * sc),
                __float_as_uint(__uint_as_float(vs.x4) * sc), __float_as_uint(__uint_as_float(vs.x5) * sc),
                __float_as_uint(__uint_as_float(vs.x6) * sc), __float_as_uint(__uint_as_float(vs.x7) * sc)
            };
        } else {
            u32x8 vd = ld_global_256_ef(dst + i);
            vo = {
                __float_as_uint(fmaf(alpha, __uint_as_float(vs.x0), beta * __uint_as_float(vd.x0)) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(vs.x1), beta * __uint_as_float(vd.x1)) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(vs.x2), beta * __uint_as_float(vd.x2)) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(vs.x3), beta * __uint_as_float(vd.x3)) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(vs.x4), beta * __uint_as_float(vd.x4)) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(vs.x5), beta * __uint_as_float(vd.x5)) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(vs.x6), beta * __uint_as_float(vd.x6)) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(vs.x7), beta * __uint_as_float(vd.x7)) * out_scale)
            };
        }
        st_global_256_ef(dst + i, vo);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) {
            float sv = src[i + k];
            float v = (beta == 0.0f) ? (alpha * sv) : fmaf(alpha, sv, beta * dst[i + k]);
            dst[i + k] = v * out_scale;
        }
    }
}

__device__ __forceinline__ void tu_accum_f32_to_bf16_step(
    float* __restrict__ a,
    __nv_bfloat16* __restrict__ b,
    int64_t i,
    int64_t N,
    float alpha,
    float beta,
    float out_scale,
    int mode
) {
    if (i >= N) return;
    if (i + 16 <= N && ((((uintptr_t)(a + i)) & 31u) == 0u) && ((((uintptr_t)(b + i)) & 31u) == 0u)) {
        if (mode == 0) {
            u32x8 va0 = ld_global_256_ef(a + i);
            u32x8 va1 = ld_global_256_ef(a + i + 8);
            u32x8 vo;
            if (beta == 0.0f) {
                vo.x0 = f32x2_to_bf16x2(alpha * __uint_as_float(va0.x0), alpha * __uint_as_float(va0.x1));
                vo.x1 = f32x2_to_bf16x2(alpha * __uint_as_float(va0.x2), alpha * __uint_as_float(va0.x3));
                vo.x2 = f32x2_to_bf16x2(alpha * __uint_as_float(va0.x4), alpha * __uint_as_float(va0.x5));
                vo.x3 = f32x2_to_bf16x2(alpha * __uint_as_float(va0.x6), alpha * __uint_as_float(va0.x7));
                vo.x4 = f32x2_to_bf16x2(alpha * __uint_as_float(va1.x0), alpha * __uint_as_float(va1.x1));
                vo.x5 = f32x2_to_bf16x2(alpha * __uint_as_float(va1.x2), alpha * __uint_as_float(va1.x3));
                vo.x6 = f32x2_to_bf16x2(alpha * __uint_as_float(va1.x4), alpha * __uint_as_float(va1.x5));
                vo.x7 = f32x2_to_bf16x2(alpha * __uint_as_float(va1.x6), alpha * __uint_as_float(va1.x7));
            } else {
                u32x8 vb = ld_global_256_ef(b + i);
                float b0, b1;
                bf16x2_to_f32x2(vb.x0, b0, b1);
                vo.x0 = f32x2_to_bf16x2(fmaf(alpha, __uint_as_float(va0.x0), beta * b0), fmaf(alpha, __uint_as_float(va0.x1), beta * b1));
                bf16x2_to_f32x2(vb.x1, b0, b1);
                vo.x1 = f32x2_to_bf16x2(fmaf(alpha, __uint_as_float(va0.x2), beta * b0), fmaf(alpha, __uint_as_float(va0.x3), beta * b1));
                bf16x2_to_f32x2(vb.x2, b0, b1);
                vo.x2 = f32x2_to_bf16x2(fmaf(alpha, __uint_as_float(va0.x4), beta * b0), fmaf(alpha, __uint_as_float(va0.x5), beta * b1));
                bf16x2_to_f32x2(vb.x3, b0, b1);
                vo.x3 = f32x2_to_bf16x2(fmaf(alpha, __uint_as_float(va0.x6), beta * b0), fmaf(alpha, __uint_as_float(va0.x7), beta * b1));
                bf16x2_to_f32x2(vb.x4, b0, b1);
                vo.x4 = f32x2_to_bf16x2(fmaf(alpha, __uint_as_float(va1.x0), beta * b0), fmaf(alpha, __uint_as_float(va1.x1), beta * b1));
                bf16x2_to_f32x2(vb.x5, b0, b1);
                vo.x5 = f32x2_to_bf16x2(fmaf(alpha, __uint_as_float(va1.x2), beta * b0), fmaf(alpha, __uint_as_float(va1.x3), beta * b1));
                bf16x2_to_f32x2(vb.x6, b0, b1);
                vo.x6 = f32x2_to_bf16x2(fmaf(alpha, __uint_as_float(va1.x4), beta * b0), fmaf(alpha, __uint_as_float(va1.x5), beta * b1));
                bf16x2_to_f32x2(vb.x7, b0, b1);
                vo.x7 = f32x2_to_bf16x2(fmaf(alpha, __uint_as_float(va1.x6), beta * b0), fmaf(alpha, __uint_as_float(va1.x7), beta * b1));
            }
            st_global_256_ef(b + i, vo);
            return;
        }
        u32x8 vb = ld_global_256_ef(b + i);
        float f0, f1, f2, f3, f4, f5, f6, f7;
        bf16x2_to_f32x2(vb.x0, f0, f1);
        bf16x2_to_f32x2(vb.x1, f2, f3);
        bf16x2_to_f32x2(vb.x2, f4, f5);
        bf16x2_to_f32x2(vb.x3, f6, f7);
        u32x8 vo0;
        if (mode == 2) {
            u32x8 va0 = ld_global_256_ef(a + i);
            vo0 = {
                __float_as_uint(fmaf(alpha, __uint_as_float(va0.x0), f0) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va0.x1), f1) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va0.x2), f2) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va0.x3), f3) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va0.x4), f4) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va0.x5), f5) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va0.x6), f6) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va0.x7), f7) * out_scale)
            };
        } else {
            vo0 = {
                __float_as_uint(f0 * out_scale), __float_as_uint(f1 * out_scale),
                __float_as_uint(f2 * out_scale), __float_as_uint(f3 * out_scale),
                __float_as_uint(f4 * out_scale), __float_as_uint(f5 * out_scale),
                __float_as_uint(f6 * out_scale), __float_as_uint(f7 * out_scale)
            };
        }
        st_global_256_ef(a + i, vo0);

        bf16x2_to_f32x2(vb.x4, f0, f1);
        bf16x2_to_f32x2(vb.x5, f2, f3);
        bf16x2_to_f32x2(vb.x6, f4, f5);
        bf16x2_to_f32x2(vb.x7, f6, f7);
        u32x8 vo1;
        if (mode == 2) {
            u32x8 va1 = ld_global_256_ef(a + i + 8);
            vo1 = {
                __float_as_uint(fmaf(alpha, __uint_as_float(va1.x0), f0) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va1.x1), f1) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va1.x2), f2) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va1.x3), f3) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va1.x4), f4) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va1.x5), f5) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va1.x6), f6) * out_scale),
                __float_as_uint(fmaf(alpha, __uint_as_float(va1.x7), f7) * out_scale)
            };
        } else {
            vo1 = {
                __float_as_uint(f0 * out_scale), __float_as_uint(f1 * out_scale),
                __float_as_uint(f2 * out_scale), __float_as_uint(f3 * out_scale),
                __float_as_uint(f4 * out_scale), __float_as_uint(f5 * out_scale),
                __float_as_uint(f6 * out_scale), __float_as_uint(f7 * out_scale)
            };
        }
        st_global_256_ef(a + i + 8, vo1);
    } else {
        for (int j = 0; j < 16 && (i + j) < N; ++j) {
            if (mode == 0) {
                float v = (beta == 0.0f) ? (alpha * a[i + j]) : fmaf(alpha, a[i + j], beta * __bfloat162float(b[i + j]));
                b[i + j] = __float2bfloat16(v);
            } else if (mode == 1) {
                a[i + j] = __bfloat162float(b[i + j]) * out_scale;
            } else {
                a[i + j] = fmaf(alpha, a[i + j], __bfloat162float(b[i + j])) * out_scale;
            }
        }
    }
}

 // ============================================================================
 // Single-Tensor & Multi-Tensor Gradient Accumulation Entry Points
 // ============================================================================

extern "C" __global__ void mt_train_grad_accum_bf16_to_f32(
    const __nv_bfloat16* __restrict__ g, float* __restrict__ acc, int64_t N, float alpha, float beta
) {
    int64_t stride = (int64_t)gridDim.x * blockDim.x * 16;
    for (int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16; i < N; i += stride) {
        tu_accum_bf16_to_f32_step(g, acc, i, N, alpha, beta);
    }
}

extern "C" __global__ void mt_train_grad_accum_finalize_f32_to_bf16(
    const float* __restrict__ acc, __nv_bfloat16* __restrict__ g, int64_t N, float alpha, float out_scale, int add_g
) {
    int64_t stride = (int64_t)gridDim.x * blockDim.x * 16;
    for (int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16; i < N; i += stride) {
        tu_finalize_f32_to_bf16_step(acc, g, i, N, alpha, out_scale, add_g);
    }
}

extern "C" __global__ void mt_train_grad_accum_bf16(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int64_t N, float alpha, float beta, float out_scale
) {
    int64_t stride = (int64_t)gridDim.x * blockDim.x * 16;
    for (int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16; i < N; i += stride) {
        tu_accum_bf16_to_bf16_step(src, dst, i, N, alpha, beta, out_scale);
    }
}

extern "C" __global__ void mt_train_grad_accum_f32(
    const float* __restrict__ src, float* __restrict__ dst,
    int64_t N, float alpha, float beta, float out_scale
) {
    int64_t stride = (int64_t)gridDim.x * blockDim.x * 8;
    for (int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8; i < N; i += stride) {
        tu_accum_f32_to_f32_step(src, dst, i, N, alpha, beta, out_scale);
    }
}

 // mode: 0 = accum (b = beta*b + alpha*a), 1 = finalize (a = b*out_scale),
 //       2 = fused last (a = (b + alpha*a)*out_scale), 3 = scale a (a *= out_scale)
extern "C" __global__ void mt_multi_grad_accum(
    const MtTrainTensorDesc* __restrict__ descs,
    const int64_t* __restrict__ prefix_chunks,
    int num_tensors,
    int64_t total_chunks,
    float alpha,
    float beta,
    float out_scale,
    int mode
) {
    int tid = threadIdx.x;
    for (int64_t c = blockIdx.x; c < total_chunks; c += gridDim.x) {
        int t_idx = tu_find_tensor_idx(prefix_chunks, num_tensors, c);
        MtTrainTensorDesc d = descs[t_idx];
        int64_t local_c = c - prefix_chunks[t_idx];
        int vec_w = (d.dtype_a == MT_DTYPE_F32 && d.dtype_b == MT_DTYPE_F32) ? 8 : 16;
        int64_t base = local_c * ((int64_t)MT_CHUNK_ITERS * 256 * vec_w);

        for (int k = 0; k < MT_CHUNK_ITERS; ++k) {
            int64_t i = base + ((int64_t)k * 256 + tid) * vec_w;
            if (i >= d.numel) break;

            if (mode == 3) {
                if (d.dtype_a == MT_DTYPE_BF16) {
                    tu_scale_bf16_inplace_step(reinterpret_cast<__nv_bfloat16*>(d.ptr_a), i, d.numel, out_scale);
                } else {
                    tu_scale_f32_inplace_step(reinterpret_cast<float*>(d.ptr_a), i, d.numel, out_scale);
                }
            } else if (d.dtype_a == MT_DTYPE_BF16 && d.dtype_b == MT_DTYPE_F32) {
                if (mode == 0) {
                    tu_accum_bf16_to_f32_step(
                        reinterpret_cast<const __nv_bfloat16*>(d.ptr_a),
                        reinterpret_cast<float*>(d.ptr_b), i, d.numel, alpha, beta
                    );
                } else {
                    tu_finalize_f32_to_bf16_step(
                        reinterpret_cast<const float*>(d.ptr_b),
                        reinterpret_cast<__nv_bfloat16*>(d.ptr_a), i, d.numel, alpha, out_scale, (mode == 2) ? 1 : 0
                    );
                }
            } else if (d.dtype_a == MT_DTYPE_BF16 && d.dtype_b == MT_DTYPE_BF16) {
                if (mode == 0) {
                    tu_accum_bf16_to_bf16_step(
                        reinterpret_cast<const __nv_bfloat16*>(d.ptr_a),
                        reinterpret_cast<__nv_bfloat16*>(d.ptr_b), i, d.numel, alpha, beta, 1.0f
                    );
                } else if (mode == 1) {
                    tu_accum_bf16_to_bf16_step(
                        reinterpret_cast<const __nv_bfloat16*>(d.ptr_b),
                        reinterpret_cast<__nv_bfloat16*>(d.ptr_a), i, d.numel, 1.0f, 0.0f, out_scale
                    );
                } else {
                    tu_accum_bf16_to_bf16_step(
                        reinterpret_cast<const __nv_bfloat16*>(d.ptr_b),
                        reinterpret_cast<__nv_bfloat16*>(d.ptr_a), i, d.numel, 1.0f, alpha, out_scale
                    );
                }
            } else if (d.dtype_a == MT_DTYPE_F32 && d.dtype_b == MT_DTYPE_F32) {
                if (mode == 0) {
                    tu_accum_f32_to_f32_step(
                        reinterpret_cast<const float*>(d.ptr_a),
                        reinterpret_cast<float*>(d.ptr_b), i, d.numel, alpha, beta, 1.0f
                    );
                } else if (mode == 1) {
                    tu_accum_f32_to_f32_step(
                        reinterpret_cast<const float*>(d.ptr_b),
                        reinterpret_cast<float*>(d.ptr_a), i, d.numel, 1.0f, 0.0f, out_scale
                    );
                } else {
                    tu_accum_f32_to_f32_step(
                        reinterpret_cast<const float*>(d.ptr_b),
                        reinterpret_cast<float*>(d.ptr_a), i, d.numel, 1.0f, alpha, out_scale
                    );
                }
            } else {
                tu_accum_f32_to_bf16_step(
                    reinterpret_cast<float*>(d.ptr_a),
                    reinterpret_cast<__nv_bfloat16*>(d.ptr_b),
                    i, d.numel, alpha, beta, out_scale, mode
                );
            }
        }
    }
}
