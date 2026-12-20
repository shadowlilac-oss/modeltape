#pragma once
// Canonical shared SM121A Gated Activation (SwiGLU / GeGLU / ReLU^2-GLU) math & vector helpers.
// Reused across csrc/elementwise/gated_act/{gated_act,gated_act_quant,gated_act_gemm_quant_fwd,gated_act_gemm_quant_bwd}.cu.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"

#define MT_ACT_SWIGLU 0
#define MT_ACT_GEGLU  1
#define MT_ACT_RELU2  2

template <int ACT>
__device__ __forceinline__ float mt_eval_glu_act(float g) {
    if constexpr (ACT == MT_ACT_SWIGLU) return fast_silu_f32(g);
    if constexpr (ACT == MT_ACT_GEGLU)  return fast_gelu_f32(g);
    float r = fmaxf(g, 0.0f);
    return r * r;
}

template <int ACT>
__device__ __forceinline__ void mt_eval_glu_act_and_grad(float g, float& a, float& da) {
    if constexpr (ACT == MT_ACT_SWIGLU) {
        fast_silu_val_and_bwd_f32(g, a, da);
    } else if constexpr (ACT == MT_ACT_GEGLU) {
        fast_gelu_val_and_bwd_f32(g, a, da);
    } else {
        float r = fmaxf(g, 0.0f);
        a = r * r;
        da = 2.0f * r;
    }
}

__device__ __forceinline__ float mt_glu_eval_fwd(float g, int act_type) {
    if (act_type == MT_ACT_SWIGLU) return fast_silu_f32(g);
    if (act_type == MT_ACT_GEGLU)  return fast_gelu_f32(g);
    float r = fmaxf(g, 0.0f);
    return r * r;
}

__device__ __forceinline__ void mt_glu_eval_bwd(float g, int act_type, float& a, float& da) {
    if (act_type == MT_ACT_SWIGLU) {
        fast_silu_val_and_bwd_f32(g, a, da);
    } else if (act_type == MT_ACT_GEGLU) {
        fast_gelu_val_and_bwd_f32(g, a, da);
    } else {
        float r = fmaxf(g, 0.0f);
        a = r * r;
        da = 2.0f * r;
    }
}

__device__ __forceinline__ void mt_glu_bwd_4pairs_bf16x2(
    const uint32_t dw[4],
    const uint32_t gw[4],
    const uint32_t uw[4],
    int act_type,
    uint32_t og[4],
    uint32_t ou[4]
) {
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float d0, d1, g0, g1, u0, u1, a0, p0, a1, p1;
        bf16x2_to_f32x2(dw[k], d0, d1);
        bf16x2_to_f32x2(gw[k], g0, g1);
        bf16x2_to_f32x2(uw[k], u0, u1);
        mt_glu_eval_bwd(g0, act_type, a0, p0);
        mt_glu_eval_bwd(g1, act_type, a1, p1);
        og[k] = f32x2_to_bf16x2(d0 * u0 * p0, d1 * u1 * p1);
        ou[k] = f32x2_to_bf16x2(d0 * a0,      d1 * a1);
    }
}

__device__ __forceinline__ void mt_glu_apply_inv_d_16(float (&f)[16], const float* __restrict__ inv_d_blk) {
    const float4* dp = reinterpret_cast<const float4*>(inv_d_blk);
    float4 d0 = dp[0];
    float4 d1 = dp[1];
    float4 d2 = dp[2];
    float4 d3 = dp[3];
    f[0]  *= d0.x;
    f[1]  *= d0.y;
    f[2]  *= d0.z;
    f[3]  *= d0.w;
    f[4]  *= d1.x;
    f[5]  *= d1.y;
    f[6]  *= d1.z;
    f[7]  *= d1.w;
    f[8]  *= d2.x;
    f[9]  *= d2.y;
    f[10] *= d2.z;
    f[11] *= d2.w;
    f[12] *= d3.x;
    f[13] *= d3.y;
    f[14] *= d3.z;
    f[15] *= d3.w;
}
