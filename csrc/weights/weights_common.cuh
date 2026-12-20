#pragma once
 // Shared SM121A pure-C++ weight-quantization composition helpers.
 // All PTX primitives come strictly from csrc/common/{ptx_math,ptx_mem,ptx_quant,reduce}.cuh.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

__device__ __forceinline__ void wq_load_bf16x16_safe(
    const __nv_bfloat16* src, int64_t base, int64_t N,
    float& v0, float& v1, float& v2, float& v3,
    float& v4, float& v5, float& v6, float& v7,
    float& v8, float& v9, float& v10, float& v11,
    float& v12, float& v13, float& v14, float& v15
) {
    v0 = v1 = v2 = v3 = v4 = v5 = v6 = v7 = 0.0f;
    v8 = v9 = v10 = v11 = v12 = v13 = v14 = v15 = 0.0f;
    if (base + 16 <= N) {
        u32x8 pk = ld_global_256_safe(src + base);
        bf16x2_to_f32x2(pk.x0, v0,  v1);
        bf16x2_to_f32x2(pk.x1, v2,  v3);
        bf16x2_to_f32x2(pk.x2, v4,  v5);
        bf16x2_to_f32x2(pk.x3, v6,  v7);
        bf16x2_to_f32x2(pk.x4, v8,  v9);
        bf16x2_to_f32x2(pk.x5, v10, v11);
        bf16x2_to_f32x2(pk.x6, v12, v13);
        bf16x2_to_f32x2(pk.x7, v14, v15);
    } else if (base < N) {
        int64_t rem = N - base;
        if (rem > 0)  v0  = __bfloat162float(src[base + 0]);
        if (rem > 1)  v1  = __bfloat162float(src[base + 1]);
        if (rem > 2)  v2  = __bfloat162float(src[base + 2]);
        if (rem > 3)  v3  = __bfloat162float(src[base + 3]);
        if (rem > 4)  v4  = __bfloat162float(src[base + 4]);
        if (rem > 5)  v5  = __bfloat162float(src[base + 5]);
        if (rem > 6)  v6  = __bfloat162float(src[base + 6]);
        if (rem > 7)  v7  = __bfloat162float(src[base + 7]);
        if (rem > 8)  v8  = __bfloat162float(src[base + 8]);
        if (rem > 9)  v9  = __bfloat162float(src[base + 9]);
        if (rem > 10) v10 = __bfloat162float(src[base + 10]);
        if (rem > 11) v11 = __bfloat162float(src[base + 11]);
        if (rem > 12) v12 = __bfloat162float(src[base + 12]);
        if (rem > 13) v13 = __bfloat162float(src[base + 13]);
        if (rem > 14) v14 = __bfloat162float(src[base + 14]);
        if (rem > 15) v15 = __bfloat162float(src[base + 15]);
    }
}

__device__ __forceinline__ float wq_amax16(
    float v0, float v1, float v2, float v3,
    float v4, float v5, float v6, float v7,
    float v8, float v9, float v10, float v11,
    float v12, float v13, float v14, float v15
) {
    return fmaxf(
        fast_amax8_f32(v0, v1, v2, v3, v4, v5, v6, v7),
        fast_amax8_f32(v8, v9, v10, v11, v12, v13, v14, v15)
    );
}

__device__ __forceinline__ uint8_t wq_eval_e2m1_pair(
    float va, float vb, float sc, float inv_s,
    const float* col_w, int64_t idx_a, int64_t idx_b,
    float& err_acc
) {
    uint8_t b = ptx_cvt_f32x2_to_e2m1x2(va * inv_s, vb * inv_s);
    float da, db;
    ptx_dequant_e2m1x2(b, sc, da, db);
    float ea = va - da;
    float eb = vb - db;
    if (col_w != nullptr) {
        err_acc = __fmaf_rn(col_w[idx_a], ea * ea, __fmaf_rn(col_w[idx_b], eb * eb, err_acc));
    } else {
        err_acc = __fmaf_rn(ea, ea, __fmaf_rn(eb, eb, err_acc));
    }
    return b;
}

__device__ __forceinline__ uint16_t wq_eval_e2m3_pair(
    float va, float vb, float sc, float inv_s,
    const float* col_w, int64_t idx_a, int64_t idx_b,
    float& err_acc
) {
    uint16_t h = ptx_quant_f32x2_to_e2m3x2(va * inv_s, vb * inv_s);
    float da, db;
    ptx_dequant_e2m3x2(h, sc, da, db);
    float ea = va - da;
    float eb = vb - db;
    if (col_w != nullptr) {
        err_acc = __fmaf_rn(col_w[idx_a], ea * ea, __fmaf_rn(col_w[idx_b], eb * eb, err_acc));
    } else {
        err_acc = __fmaf_rn(ea, ea, __fmaf_rn(eb, eb, err_acc));
    }
    return h;
}

__device__ __forceinline__ uint16_t wq_eval_e4m3_pair(
    float va, float vb, float sc, float inv_s,
    const float* col_w, int64_t idx_a, int64_t idx_b,
    float& err_acc
) {
    uint16_t h = quant_f32x2_to_e4m3x2(va * inv_s, vb * inv_s);
    float da, db;
    dequant_e4m3x2_to_f32x2(h, sc, da, db);
    float ea = va - da;
    float eb = vb - db;
    if (col_w != nullptr) {
        err_acc = __fmaf_rn(col_w[idx_a], ea * ea, __fmaf_rn(col_w[idx_b], eb * eb, err_acc));
    } else {
        err_acc = __fmaf_rn(ea, ea, __fmaf_rn(eb, eb, err_acc));
    }
    return h;
}

__device__ __forceinline__ void wq_store_e2m1_bf16_shadow(
    __nv_bfloat16* dst, int64_t base, int64_t N, uint64_t pk, float sc
) {
    if (dst == nullptr || base >= N) return;
    if (base + 16 <= N) {
        u32x8 out;
        float f0, f1;
        ptx_dequant_e2m1x2((uint8_t)(pk >> 0),  sc, f0, f1);
        out.x0 = f32x2_to_bf16x2(f0, f1);
        ptx_dequant_e2m1x2((uint8_t)(pk >> 8),  sc, f0, f1);
        out.x1 = f32x2_to_bf16x2(f0, f1);
        ptx_dequant_e2m1x2((uint8_t)(pk >> 16), sc, f0, f1);
        out.x2 = f32x2_to_bf16x2(f0, f1);
        ptx_dequant_e2m1x2((uint8_t)(pk >> 24), sc, f0, f1);
        out.x3 = f32x2_to_bf16x2(f0, f1);
        ptx_dequant_e2m1x2((uint8_t)(pk >> 32), sc, f0, f1);
        out.x4 = f32x2_to_bf16x2(f0, f1);
        ptx_dequant_e2m1x2((uint8_t)(pk >> 40), sc, f0, f1);
        out.x5 = f32x2_to_bf16x2(f0, f1);
        ptx_dequant_e2m1x2((uint8_t)(pk >> 48), sc, f0, f1);
        out.x6 = f32x2_to_bf16x2(f0, f1);
        ptx_dequant_e2m1x2((uint8_t)(pk >> 56), sc, f0, f1);
        out.x7 = f32x2_to_bf16x2(f0, f1);
        st_global_256_safe(dst + base, out);
    } else {
        int64_t rem = N - base;
        for (int64_t j = 0; j < rem; j += 2) {
            float f0, f1;
            ptx_dequant_e2m1x2((uint8_t)(pk >> ((j >> 1) * 8)), sc, f0, f1);
            dst[base + j] = __float2bfloat16(f0);
            if (j + 1 < rem) dst[base + j + 1] = __float2bfloat16(f1);
        }
    }
}
