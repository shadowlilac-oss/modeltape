#pragma once
// Shared SM121A RMSNorm & LayerNorm 256-bit streaming, warp/block reduction, and channel-scaling helpers.
// Reused across csrc/elementwise/norms/{layernorm,rmsnorm,rmsnorm_gemm_quant,res_rmsnorm_bwd_quant}.cu.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

// ----------------------------------------------------------------------------
// LayerNorm 256-Bit Alignment-Guarded I/O & Single-Barrier Pair Reduction
// ----------------------------------------------------------------------------

__device__ __forceinline__ u32x8 ln_ld256_safe(const __nv_bfloat16* p) {
    if (((uintptr_t)p & 31u) == 0u) return ld_global_256_ef(p);
    u32x8 v;
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    v.x0 = (uint32_t)q[0]  | ((uint32_t)q[1]  << 16);
    v.x1 = (uint32_t)q[2]  | ((uint32_t)q[3]  << 16);
    v.x2 = (uint32_t)q[4]  | ((uint32_t)q[5]  << 16);
    v.x3 = (uint32_t)q[6]  | ((uint32_t)q[7]  << 16);
    v.x4 = (uint32_t)q[8]  | ((uint32_t)q[9]  << 16);
    v.x5 = (uint32_t)q[10] | ((uint32_t)q[11] << 16);
    v.x6 = (uint32_t)q[12] | ((uint32_t)q[13] << 16);
    v.x7 = (uint32_t)q[14] | ((uint32_t)q[15] << 16);
    return v;
}

__device__ __forceinline__ void ln_st256_safe(__nv_bfloat16* p, const u32x8& v) {
    if (((uintptr_t)p & 31u) == 0u) {
        st_global_256_ef(p, v);
        return;
    }
    uint16_t* q = reinterpret_cast<uint16_t*>(p);
    q[0]  = (uint16_t)(v.x0 & 0xffffu);
    q[1]  = (uint16_t)(v.x0 >> 16);
    q[2]  = (uint16_t)(v.x1 & 0xffffu);
    q[3]  = (uint16_t)(v.x1 >> 16);
    q[4]  = (uint16_t)(v.x2 & 0xffffu);
    q[5]  = (uint16_t)(v.x2 >> 16);
    q[6]  = (uint16_t)(v.x3 & 0xffffu);
    q[7]  = (uint16_t)(v.x3 >> 16);
    q[8]  = (uint16_t)(v.x4 & 0xffffu);
    q[9]  = (uint16_t)(v.x4 >> 16);
    q[10] = (uint16_t)(v.x5 & 0xffffu);
    q[11] = (uint16_t)(v.x5 >> 16);
    q[12] = (uint16_t)(v.x6 & 0xffffu);
    q[13] = (uint16_t)(v.x6 >> 16);
    q[14] = (uint16_t)(v.x7 & 0xffffu);
    q[15] = (uint16_t)(v.x7 >> 16);
}

// Reduce two sums simultaneously with ONE __syncthreads() (works for blockDim.x <= 1024).
__device__ __forceinline__ void ln_reduce_pair_1bar(float& a, float& b) {
    a = warp_reduce_sum(a);
    b = warp_reduce_sum(b);
    if (blockDim.x <= 32) return;
    __shared__ float sa[32], sb[32];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nw = blockDim.x >> 5;
    if (lane == 0) {
        sa[wid] = a;
        sb[wid] = b;
    }
    __syncthreads();
    float ta = 0.0f, tb = 0.0f;
    for (int w = 0; w < nw; ++w) {
        ta += sa[w];
        tb += sb[w];
    }
    a = ta;
    b = tb;
}

// ----------------------------------------------------------------------------
// RMSNorm 256-Bit Packed BF16x16 Reduction, Normalization & Channel Scaling
// ----------------------------------------------------------------------------

__device__ __forceinline__ float mt_sum_sq_packed(const u32x8& v) {
    float a, b, sq = 0.0f;
    bf16x2_to_f32x2(v.x0, a, b);
    sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x1, a, b);
    sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x2, a, b);
    sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x3, a, b);
    sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x4, a, b);
    sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x5, a, b);
    sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x6, a, b);
    sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x7, a, b);
    sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    return sq;
}

__device__ __forceinline__ uint32_t rmsnorm_fwd_pair(uint32_t hp, uint32_t wp, float rstd, float w_off) {
    float h0, h1, w0, w1;
    bf16x2_to_f32x2(hp, h0, h1);
    bf16x2_to_f32x2(wp, w0, w1);
    return f32x2_to_bf16x2(h0 * rstd * (w0 + w_off), h1 * rstd * (w1 + w_off));
}

__device__ __forceinline__ u32x8 mt_norm_packed(const u32x8& h_pk, const u32x8& w_pk, float rstd, float w_off) {
    u32x8 out;
    out.x0 = rmsnorm_fwd_pair(h_pk.x0, w_pk.x0, rstd, w_off);
    out.x1 = rmsnorm_fwd_pair(h_pk.x1, w_pk.x1, rstd, w_off);
    out.x2 = rmsnorm_fwd_pair(h_pk.x2, w_pk.x2, rstd, w_off);
    out.x3 = rmsnorm_fwd_pair(h_pk.x3, w_pk.x3, rstd, w_off);
    out.x4 = rmsnorm_fwd_pair(h_pk.x4, w_pk.x4, rstd, w_off);
    out.x5 = rmsnorm_fwd_pair(h_pk.x5, w_pk.x5, rstd, w_off);
    out.x6 = rmsnorm_fwd_pair(h_pk.x6, w_pk.x6, rstd, w_off);
    out.x7 = rmsnorm_fwd_pair(h_pk.x7, w_pk.x7, rstd, w_off);
    return out;
}

__device__ __forceinline__ float mt_dot_gwh_packed(
    const u32x8& g_pk, const u32x8& w_pk, const u32x8& h_pk, float w_off
) {
    float g0, g1, w0, w1, h0, h1, dot = 0.0f;
    #define _MT_DOT_LANE(F) \
        bf16x2_to_f32x2(g_pk.F, g0, g1); \
        bf16x2_to_f32x2(w_pk.F, w0, w1); \
        bf16x2_to_f32x2(h_pk.F, h0, h1); \
        dot = __fmaf_rn(g0 * (w0 + w_off), h0, __fmaf_rn(g1 * (w1 + w_off), h1, dot));
    _MT_DOT_LANE(x0) _MT_DOT_LANE(x1) _MT_DOT_LANE(x2) _MT_DOT_LANE(x3)
    _MT_DOT_LANE(x4) _MT_DOT_LANE(x5) _MT_DOT_LANE(x6) _MT_DOT_LANE(x7)
    #undef _MT_DOT_LANE
    return dot;
}

__device__ __forceinline__ void rmsnorm_apply_inv_d_16(float (&yv)[16], const float* __restrict__ inv_d_blk) {
    const float4* dp = reinterpret_cast<const float4*>(inv_d_blk);
    float4 d0 = dp[0];
    float4 d1 = dp[1];
    float4 d2 = dp[2];
    float4 d3 = dp[3];
    yv[0]  *= d0.x;
    yv[1]  *= d0.y;
    yv[2]  *= d0.z;
    yv[3]  *= d0.w;
    yv[4]  *= d1.x;
    yv[5]  *= d1.y;
    yv[6]  *= d1.z;
    yv[7]  *= d1.w;
    yv[8]  *= d2.x;
    yv[9]  *= d2.y;
    yv[10] *= d2.z;
    yv[11] *= d2.w;
    yv[12] *= d3.x;
    yv[13] *= d3.y;
    yv[14] *= d3.z;
    yv[15] *= d3.w;
}

// Helper: 1 warp computes rstd (+ optional sum_out = a + b stored L2::evict_last!) for 1 row.
template <bool HAS_RES>
__device__ __forceinline__ float rmsnorm_fwd_warp_rstd(
    const __nv_bfloat16* __restrict__ ar,
    const __nv_bfloat16* __restrict__ br,
    __nv_bfloat16* __restrict__ sr,
    int K, float eps, int lane
) {
    int n_vec16 = K >> 4;
    float sq = 0.0f;
    for (int v = lane; v < n_vec16; v += 32) {
        if constexpr (HAS_RES) {
            u32x8 ap = ld_global_256_ef(ar + v * 16);
            u32x8 bp = ld_global_256_ef(br + v * 16);
            u32x8 sp;
            auto add_sq = [&](uint32_t av, uint32_t bv) -> uint32_t {
                float a0, a1, b0, b1;
                bf16x2_to_f32x2(av, a0, a1);
                bf16x2_to_f32x2(bv, b0, b1);
                float s0 = a0 + b0, s1 = a1 + b1;
                sq = __fmaf_rn(s0, s0, __fmaf_rn(s1, s1, sq));
                return f32x2_to_bf16x2(s0, s1);
            };
            sp.x0 = add_sq(ap.x0, bp.x0);
            sp.x1 = add_sq(ap.x1, bp.x1);
            sp.x2 = add_sq(ap.x2, bp.x2);
            sp.x3 = add_sq(ap.x3, bp.x3);
            sp.x4 = add_sq(ap.x4, bp.x4);
            sp.x5 = add_sq(ap.x5, bp.x5);
            sp.x6 = add_sq(ap.x6, bp.x6);
            sp.x7 = add_sq(ap.x7, bp.x7);
            st_global_256_el(sr + v * 16, sp);
        } else {
            u32x8 ap = ld_global_256_el(ar + v * 16);
            sq += mt_sum_sq_packed(ap);
        }
    }
    sq = warp_reduce_sum(sq);
    return fast_rsqrt_f32(__fmaf_rn(sq, 1.0f / static_cast<float>(K), eps));
}

// Helper: 1 warp computes backward row stats (ir, cr) with 256-bit L2::evict_last loads.
// Shared across Path 1 (128-row slab) and Path 2A (full-SM stats) in res_rmsnorm_bwd_quant.cu.
__device__ __forceinline__ void rmsnorm_bwd_warp_stats(
    const __nv_bfloat16* __restrict__ dnr,
    const __nv_bfloat16* __restrict__ hr,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms_in,
    int r, int D, float inv_D, float eps, float w_offset, int lane,
    float& ir_out, float& cr_out
) {
    int n_vec16 = D >> 4;
    float sq = 0.0f, dot = 0.0f;
    for (int v = lane; v < n_vec16; v += 32) {
        u32x8 gp = ld_global_256_el(dnr + v * 16);
        u32x8 hp = ld_global_256_el(hr  + v * 16);
        u32x8 wp = ld_global_256_nc(w   + v * 16);
        uint32_t ga[8] = {gp.x0, gp.x1, gp.x2, gp.x3, gp.x4, gp.x5, gp.x6, gp.x7};
        uint32_t ha[8] = {hp.x0, hp.x1, hp.x2, hp.x3, hp.x4, hp.x5, hp.x6, hp.x7};
        uint32_t wa[8] = {wp.x0, wp.x1, wp.x2, wp.x3, wp.x4, wp.x5, wp.x6, wp.x7};
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            float g0, g1, h0, h1, w0, w1;
            bf16x2_to_f32x2(ga[k], g0, g1);
            bf16x2_to_f32x2(ha[k], h0, h1);
            bf16x2_to_f32x2(wa[k], w0, w1);
            if (inv_rms_in == nullptr) {
                sq = __fmaf_rn(h0, h0, __fmaf_rn(h1, h1, sq));
            }
            dot = __fmaf_rn(g0 * (w0 + w_offset), h0, __fmaf_rn(g1 * (w1 + w_offset), h1, dot));
        }
    }
    float ir;
    if (inv_rms_in != nullptr) {
        ir = inv_rms_in[r];
    } else {
        sq = warp_reduce_sum(sq);
        ir = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
    }
    dot = warp_reduce_sum(dot);
    ir_out = ir;
    cr_out = dot * (ir * ir * ir) * inv_D;
}
