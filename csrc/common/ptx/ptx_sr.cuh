#pragma once
// Shared SM121A PRNG (Murmur3 + Philox2x32), unbiased stochastic rounding (BF16/E4M3/E2M3/E2M1),
// SR F2FP packers, and dense block-16 / block-32 NVFP4 quantizers.

#include <stdint.h>
#include "common/ptx/ptx_quant.cuh"

// ----------------------------------------------------------------------------
// Fast Counter-Based PRNGs (Murmur3 Finalizer & 4-Round Philox2x32)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ptx_hash_rng_u32(uint32_t seed, uint32_t k0, uint32_t k1) {
    uint32_t h = (k0 * 0x9e3779b1u) ^ seed;
    h += k1 * 0x85ebca6bu;
    h ^= h >> 16;
    h *= 0x7feb352du;
    h ^= h >> 15;
    h *= 0x846ca68bu;
    return h ^ (h >> 16);
}

// 1D Temporal Weyl Golden-Ratio sequence on [0, 2^32): top B bits follow frac(u0 + step_t / phi),
// giving exact marginal uniformity across coordinates AND O(log T) temporal prefix discrepancy.
__device__ __forceinline__ uint32_t ptx_weyl_rng_u32(
    uint32_t coord_seed, uint32_t step_t, uint32_t elem_id, uint32_t salt
) {
    return ptx_hash_rng_u32(coord_seed, elem_id, salt) + step_t * 0x9e3779b9u;
}

__device__ __forceinline__ void ptx_philox2x32(
    uint32_t ctr0, uint32_t ctr1, uint32_t key, uint32_t& out0, uint32_t& out1
) {
    constexpr uint32_t PHILOX_M = 0xd256d193u;
    constexpr uint32_t PHILOX_W = 0x9e3779b9u;
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        uint32_t hi = __umulhi(PHILOX_M, ctr0);
        uint32_t lo = PHILOX_M * ctr0;
        ctr0 = hi ^ key ^ ctr1;
        ctr1 = lo;
        key += PHILOX_W;
    }
    out0 = ctr0;
    out1 = ctr1;
}

// ----------------------------------------------------------------------------
// Exact Unbiased Stochastic Rounding (BF16, E4M3, E2M3, E2M1)
// Extracts top bits of `rng` so 32-bit Weyl golden-ratio sequences (u0 + t * 0x9e3779b9u)
// yield exact golden-ratio equidistribution while keeping r >= 16..23 bits (>> 9-bit bias bound).
// ----------------------------------------------------------------------------

__device__ __forceinline__ float ptx_sr_bf16_f32(float x, uint32_t rng) {
    uint32_t xb = __float_as_uint(x);
    uint32_t sbit = xb & 0x80000000u;
    uint32_t ab = min(xb & 0x7fffffffu, 0x7f7f0000u);
    uint32_t qb = ((ab + (rng >> 16)) & 0xffff0000u) | sbit;
    return __uint_as_float(qb);
}

__device__ __forceinline__ float ptx_sr_e4m3_f32(float x, uint32_t rng) {
    uint32_t sbit = __float_as_uint(x) & 0x80000000u;
    float ax = fminf(fabsf(x), 448.0f);
    // Branchless exact 20-bit SR across both normals [2^-6, 448] and subnormals [0, 2^-6):
    // shifting subnormals by +2^-6 aligns bit 20 with exact E4M3 subnormal ULP 2^-9.
    float sub_bias = (ax < 0.015625f) ? 0.015625f : 0.0f;
    uint32_t yb = __float_as_uint(ax + sub_bias);
    float q_ax = __uint_as_float((yb + (rng >> 12)) & 0xfff00000u) - sub_bias;
    return __uint_as_float(__float_as_uint(q_ax) | sbit);
}

__device__ __forceinline__ float ptx_sr_e2m3_f32(float x, uint32_t rng) {
    uint32_t sbit = __float_as_uint(x) & 0x80000000u;
    float ax = fminf(fabsf(x), 7.5f);
    float sub_bias = (ax < 1.0f) ? 1.0f : 0.0f;
    uint32_t yb = __float_as_uint(ax + sub_bias);
    float q_ax = __uint_as_float((yb + (rng >> 12)) & 0xfff00000u) - sub_bias;
    return __uint_as_float(__float_as_uint(q_ax) | sbit);
}

// Branchless exact 22-bit unbiased SR onto E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}:
// shifting subnormals [0, 1) by +1.0 aligns FP32 mantissa bit 22 with exact ULP (0.5 / 1.0 / 2.0) across all bins.
__device__ __forceinline__ float ptx_sr_e2m1_f32(float x, uint32_t rng) {
    uint32_t sbit = __float_as_uint(x) & 0x80000000u;
    float ax = fminf(fabsf(x), 6.0f);
    float sub_bias = (ax < 1.0f) ? 1.0f : 0.0f;
    uint32_t yb = __float_as_uint(ax + sub_bias);
    float q_ax = __uint_as_float((yb + (rng >> 10)) & 0xffc00000u) - sub_bias;
    return __uint_as_float(__float_as_uint(q_ax) | sbit);
}

// ----------------------------------------------------------------------------
// Packed SR Quantizers (E4M3x2 / E4M3x4 / E2M1x8)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint16_t ptx_cvt_f32x2_to_e4m3x2_sr(
    float a, float b, uint32_t ra, uint32_t rb
) {
    float fa = ptx_sr_e4m3_f32(a, ra);
    float fb = ptx_sr_e4m3_f32(b, rb);
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(out) : "f"(fa), "f"(fb));
    return out;
}

__device__ __forceinline__ uint32_t ptx_cvt_f32x4_to_e4m3x4_sr(
    float a, float b, float c, float d, uint32_t r0, uint32_t r1, uint32_t step_t = 0u
) {
    uint32_t w = step_t * 0x9e3779b9u;
    uint16_t h0 = ptx_cvt_f32x2_to_e4m3x2_sr(a, b, r0 + w, (r0 * 1664525u + 1013904223u) + w);
    uint16_t h1 = ptx_cvt_f32x2_to_e4m3x2_sr(c, d, r1 + w, (r1 * 1664525u + 1013904223u) + w);
    return static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
}

__device__ __forceinline__ uint32_t ptx_cvt_f32x8_to_e2m1x8_sr(
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    uint32_t rng_seed
) {
    uint32_t s = rng_seed;
    s = s * 1664525u + 1013904223u;
    float q0 = ptx_sr_e2m1_f32(x0, s);
    float q1 = ptx_sr_e2m1_f32(x1, s ^ 0x9e3779b9u);
    s = s * 1664525u + 1013904223u;
    float q2 = ptx_sr_e2m1_f32(x2, s);
    float q3 = ptx_sr_e2m1_f32(x3, s ^ 0x9e3779b9u);
    s = s * 1664525u + 1013904223u;
    float q4 = ptx_sr_e2m1_f32(x4, s);
    float q5 = ptx_sr_e2m1_f32(x5, s ^ 0x9e3779b9u);
    s = s * 1664525u + 1013904223u;
    float q6 = ptx_sr_e2m1_f32(x6, s);
    float q7 = ptx_sr_e2m1_f32(x7, s ^ 0x9e3779b9u);
    return ptx_cvt_f32x8_to_e2m1x8(q0, q1, q2, q3, q4, q5, q6, q7);
}

// ----------------------------------------------------------------------------
// Block-16 & Block-32 Dense NVFP4 Quantizers (Shared by GEMM & MoE)
// - USE_SR=true:  Pagès-Wilbertz strictly no-clip ceil UE4M3 scale + temporal Weyl SR.
// - USE_SR=false: Akyol-Rose (IEEE TSP 2013 Thm. 1) orthogonality block-scale s* = s0 * (q.q / q.d).
// ----------------------------------------------------------------------------

template <bool USE_SR>
__device__ __forceinline__ void ptx_quant_16_e2m1_dense(
    const float f[16], float inv_outer, uint32_t sr_seed, uint32_t k0, uint32_t k1,
    uint32_t& p0, uint32_t& p1, uint8_t& sf_out, uint32_t step_t = 0u
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
    float dec_sf, inv_sf;
    if constexpr (USE_SR) {
        sf_out = ptx_encode_ue4m3_ceil_full(amax * inv_outer * (1.0f / 6.0f), dec_sf, inv_sf);
    } else {
        sf_out = ptx_encode_ue4m3_full(amax * inv_outer * (1.0f / 6.0f), dec_sf, inv_sf);
    }
    float sc = inv_outer * inv_sf;
    float q[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) q[i] = f[i] * sc;
    if constexpr (USE_SR) {
        uint32_t w = step_t * 0x9e3779b9u;
        uint32_t r0 = ptx_hash_rng_u32(sr_seed, k0, k1) + w;
        uint32_t r1 = ptx_hash_rng_u32(sr_seed, k0 ^ 0x5bf03635u, k1 + 1u) + w;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i]     = ptx_sr_e2m1_f32(q[i],     r0 + static_cast<uint32_t>(i) * 0x6c8e9cf5u);
            q[i + 8] = ptx_sr_e2m1_f32(q[i + 8], r1 + static_cast<uint32_t>(i) * 0x6c8e9cf5u);
        }
    }
    p0 = ptx_cvt_f32x8_to_e2m1x8(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
    p1 = ptx_cvt_f32x8_to_e2m1x8(q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]);
    if constexpr (!USE_SR) {
        if (dec_sf > 0.0f) {
            float d0, d1, d2, d3, d4, d5, d6, d7;
            ptx_cvt_e2m1x8_to_f32x8(p0, d0, d1, d2, d3, d4, d5, d6, d7);
            float qq = q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]
                     + q[4]*q[4] + q[5]*q[5] + q[6]*q[6] + q[7]*q[7];
            float qd = q[0]*d0   + q[1]*d1   + q[2]*d2   + q[3]*d3
                     + q[4]*d4   + q[5]*d5   + q[6]*d6   + q[7]*d7;
            ptx_cvt_e2m1x8_to_f32x8(p1, d0, d1, d2, d3, d4, d5, d6, d7);
            qq += q[8]*q[8] + q[9]*q[9] + q[10]*q[10] + q[11]*q[11]
                + q[12]*q[12] + q[13]*q[13] + q[14]*q[14] + q[15]*q[15];
            qd += q[8]*d0   + q[9]*d1   + q[10]*d2    + q[11]*d3
                + q[12]*d4  + q[13]*d5  + q[14]*d6    + q[15]*d7;
            if (qd > 0.0f) {
                float dummy_inv;
                sf_out = encode_ue4m3(dec_sf * __fdividef(qq, qd), dummy_inv);
            }
        }
    }
}

template <bool USE_SR>
__device__ __forceinline__ void ptx_quant_32_e2m1_dense(
    const float f[32], float inv_outer, uint32_t sr_seed, uint32_t k0, uint32_t k1,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3, uint8_t& sf_out, uint32_t step_t = 0u
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(f[i]));
    float dec_sf, inv_sf;
    if constexpr (USE_SR) {
        sf_out = ptx_encode_ue4m3_ceil_full(amax * inv_outer * (1.0f / 6.0f), dec_sf, inv_sf);
    } else {
        sf_out = ptx_encode_ue4m3_full(amax * inv_outer * (1.0f / 6.0f), dec_sf, inv_sf);
    }
    float sc = inv_outer * inv_sf;
    float q[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) q[i] = f[i] * sc;
    if constexpr (USE_SR) {
        uint32_t w = step_t * 0x9e3779b9u;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t r = ptx_hash_rng_u32(sr_seed, k0 ^ (static_cast<uint32_t>(g) * 0x11111111u), k1 + static_cast<uint32_t>(g)) + w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[g * 8 + i] = ptx_sr_e2m1_f32(q[g * 8 + i], r + static_cast<uint32_t>(i) * 0x6c8e9cf5u);
            }
        }
    }
    p0 = ptx_cvt_f32x8_to_e2m1x8(q[0],  q[1],  q[2],  q[3],  q[4],  q[5],  q[6],  q[7]);
    p1 = ptx_cvt_f32x8_to_e2m1x8(q[8],  q[9],  q[10], q[11], q[12], q[13], q[14], q[15]);
    p2 = ptx_cvt_f32x8_to_e2m1x8(q[16], q[17], q[18], q[19], q[20], q[21], q[22], q[23]);
    p3 = ptx_cvt_f32x8_to_e2m1x8(q[24], q[25], q[26], q[27], q[28], q[29], q[30], q[31]);
    if constexpr (!USE_SR) {
        if (dec_sf > 0.0f) {
            float qq = 0.0f, qd = 0.0f;
            uint32_t packs[4] = {p0, p1, p2, p3};
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float d[8];
                ptx_cvt_e2m1x8_to_f32x8(packs[g], d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float qi = q[g * 8 + i];
                    qq = __fmaf_rn(qi, qi, qq);
                    qd = __fmaf_rn(qi, d[i], qd);
                }
            }
            if (qd > 0.0f) {
                float dummy_inv;
                sf_out = encode_ue4m3(dec_sf * __fdividef(qq, qd), dummy_inv);
            }
        }
    }
}

// PTX 9.1 Block-16 Dense E2M1 + UE8M0 Quantizer (zero per-tensor amax pass, zero outer scale!).
// `encode_ue8m0_rp(amax * (1/6))` guarantees s * 6 >= amax (no clip -> exact unbiased SR when USE_SR=true).
template <bool USE_SR>
__device__ __forceinline__ void ptx_quant_16_e2m1_ue8m0(
    const float f[16], uint32_t sr_seed, uint32_t k0, uint32_t k1,
    uint32_t& p0, uint32_t& p1, uint8_t& sf_out, uint32_t step_t = 0u
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
    float inv_sf;
    sf_out = encode_ue8m0_rp(amax * (1.0f / 6.0f), inv_sf);
    float q[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) q[i] = f[i] * inv_sf;
    if constexpr (USE_SR) {
        uint32_t w = step_t * 0x9e3779b9u;
        uint32_t r0 = ptx_hash_rng_u32(sr_seed, k0, k1) + w;
        uint32_t r1 = ptx_hash_rng_u32(sr_seed, k0 ^ 0x5bf03635u, k1 + 1u) + w;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i]     = ptx_sr_e2m1_f32(q[i],     r0 + static_cast<uint32_t>(i) * 0x6c8e9cf5u);
            q[i + 8] = ptx_sr_e2m1_f32(q[i + 8], r1 + static_cast<uint32_t>(i) * 0x6c8e9cf5u);
        }
    }
    p0 = ptx_cvt_f32x8_to_e2m1x8(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
    p1 = ptx_cvt_f32x8_to_e2m1x8(q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]);
}
