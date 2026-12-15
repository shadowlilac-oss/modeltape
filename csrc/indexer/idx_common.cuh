#pragma once
// Shared SM121A (Blackwell GB10) Sparse Indexer helper aliases delegating 100% to csrc/common/*.cuh.
// Zero duplicated inline PTX outside csrc/common/.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdint.h>

#include "common/ptx/ptx_barrier.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_mma.cuh"
#include "common/ptx/ptx_prune.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

static constexpr float IDX_LN2_F = LN2_F;

__device__ __forceinline__ float idx_fast_rcp_f32(float x) { return ptx_rcp_f32(x); }
__device__ __forceinline__ float idx_fast_lg2_f32(float x) { return ptx_lg2_f32(x); }

__device__ __forceinline__ uint32_t f32x2_to_bf16x2_relu(float a, float b) { return ptx_f32x2_to_bf16x2_relu(a, b); }
__device__ __forceinline__ uint32_t bf16x2_mul(uint32_t a, uint32_t b) { return ptx_bf16x2_mul(a, b); }
__device__ __forceinline__ uint32_t bf16x2_fma(uint32_t a, uint32_t b, uint32_t c) { return ptx_bf16x2_fma(a, b, c); }
__device__ __forceinline__ uint32_t bf16x2_add(uint32_t a, uint32_t b) { return ptx_bf16x2_add(a, b); }

__device__ __forceinline__ __half2 bf16x2_to_half2_clamped(uint32_t b2) {
    float a, b;
    bf16x2_to_f32x2(b2, a, b);
    a = fminf(fmaxf(a, -65504.0f), 65504.0f);
    b = fminf(fmaxf(b, -65504.0f), 65504.0f);
    return __floats2half2_rn(a, b);
}

__device__ __forceinline__ void idx_load_bf16_16(const __nv_bfloat16* ptr, float out[16]) {
    ptx_load_bf16x16(ptr, out);
}

__device__ __forceinline__ void idx_store_bf16_16(__nv_bfloat16* ptr, const float in[16]) {
    ptx_store_bf16x16(ptr, in);
}

template <int TID_A, int TID_B>
__device__ __forceinline__ void omma_sf_sp_168128(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t e_meta, uint32_t sfa, uint32_t sfb
) {
    ptx_omma_sf_sp_168128<0, TID_A, 0, TID_B>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, b2, b3, e_meta, sfa, sfb);
}

__device__ __forceinline__ void idx_cp_async_cg_16(void* s, const void* g) { ptx_cp_async_cg_16(s, g); }
__device__ __forceinline__ void idx_cp_async_ca_8(void* s, const void* g) { ptx_cp_async_ca_8(s, g); }
__device__ __forceinline__ void idx_cp_async_ca_4(void* s, const void* g) { ptx_cp_async_ca_4(s, g); }
__device__ __forceinline__ void idx_cp_async_commit() { ptx_cp_async_commit(); }
__device__ __forceinline__ void idx_cp_async_wait_all() { ptx_cp_async_wait_all(); }

// Activation modes for universal sparse indexers (DSA ReLU, NSA Linear, Abs, SiLU)
#define IDX_ACT_RELU   0
#define IDX_ACT_LINEAR 1
#define IDX_ACT_ABS    2
#define IDX_ACT_SILU   3

__device__ __forceinline__ float eval_idx_act(float x, int act_mode) {
    if (act_mode == IDX_ACT_RELU)   return fmaxf(0.0f, x);
    if (act_mode == IDX_ACT_LINEAR) return x;
    if (act_mode == IDX_ACT_ABS)    return fabsf(x);
    float sg = 0.5f + 0.5f * fast_tanh_f32(0.5f * x);
    return x * sg;
}

__device__ __forceinline__ void eval_idx_act_grad(float x, int act_mode, float& a, float& da) {
    if (act_mode == IDX_ACT_RELU) {
        a = fmaxf(0.0f, x);
        da = (x > 0.0f) ? 1.0f : 0.0f;
    } else if (act_mode == IDX_ACT_LINEAR) {
        a = x;
        da = 1.0f;
    } else if (act_mode == IDX_ACT_ABS) {
        a = fabsf(x);
        da = (x > 0.0f) ? 1.0f : ((x < 0.0f) ? -1.0f : 0.0f);
    } else {
        float sg = 0.5f + 0.5f * fast_tanh_f32(0.5f * x);
        a = x * sg;
        da = sg + x * sg * (1.0f - sg);
    }
}

__device__ __forceinline__ uint16_t load_head_weight_bf16(
    const __nv_bfloat16* __restrict__ w_I,
    int t_glob, int h_loc, int H_real, int w_stride, int w_off
) {
    if (h_loc >= H_real) return 0u;
    if (w_I == nullptr)  return 0x3f80u;
    return __bfloat16_as_ushort(w_I[(int64_t)t_glob * w_stride + w_off + h_loc]);
}
