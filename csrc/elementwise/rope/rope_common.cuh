#pragma once
// Canonical shared SM121A RoPE `.2pi` cycle computation & QK-norm dW flush helpers.
// Reused across csrc/elementwise/rope/{qk_norm_rope_fwd,qk_norm_rope_bwd,qk_norm_rope_pack,rope_bwd_quant}.cu.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

__device__ __forceinline__ float mt_rope_cycles_pos(int32_t pos, double inv_freq_over_2pi) {
    double cyc = static_cast<double>(pos) * inv_freq_over_2pi;
    cyc = cyc - floor(cyc);
    return static_cast<float>(cyc);
}

// Exact FP32 Dekker TwoProd (hi, lo) cycle reduction -> [-0.5, 0.5], 0 FP64 ops on GB10!
// Preserves <= 1e-6 rad accuracy up to pos = 16M+ while avoiding GB10's 1:64 consumer DFMA pipe.
__device__ __forceinline__ float mt_rope_cycles_f32_hl(float pos_f, float2 inv_freq_hl) {
    float prod_hi = pos_f * inv_freq_hl.x;
    float prod_err = __fmaf_rn(pos_f, inv_freq_hl.x, -prod_hi);
    float prod_lo = __fmaf_rn(pos_f, inv_freq_hl.y, prod_err);
    float frac_hi = prod_hi - rintf(prod_hi);
    float cyc = frac_hi + prod_lo;
    return cyc - rintf(cyc);
}

__device__ __forceinline__ float mt_rope_cycles_pos_hl(int32_t pos, float2 inv_freq_hl) {
    return mt_rope_cycles_f32_hl(static_cast<float>(pos), inv_freq_hl);
}

__device__ __forceinline__ float mt_rope_cycles(
    int t, int pair_idx,
    const int32_t* __restrict__ pos_ids,
    const double* __restrict__ inv_freq_over_2pi
) {
    int32_t pos = (pos_ids != nullptr) ? pos_ids[t] : t;
    return mt_rope_cycles_pos(pos, inv_freq_over_2pi[pair_idx]);
}

__device__ __forceinline__ void mt_rope_flush_dw_tma_or_atomic(
    float* __restrict__ d_w,
    float* __restrict__ s_dw,
    int hd, int tid, int bdim
) {
    if (d_w == nullptr) return;
    uint32_t nbytes = static_cast<uint32_t>(hd * sizeof(float));
    if (((nbytes & 15u) == 0u) && (((uintptr_t)d_w & 15u) == 0u)) {
        tma_reduce_add_f32_cta_async(d_w, s_dw, nbytes);
    } else {
        for (int i = tid; i < hd; i += bdim) atomicAdd(d_w + i, s_dw[i]);
    }
}
