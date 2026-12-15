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
// ----------------------------------------------------------------------------

__device__ __forceinline__ float ptx_sr_bf16_f32(float x, uint32_t rng) {
    uint32_t xb = __float_as_uint(x);
    uint32_t sbit = xb & 0x80000000u;
    uint32_t ab = min(xb & 0x7fffffffu, 0x7f7f0000u);
    uint32_t qb = ((ab + (rng & 0xffffu)) & 0xffff0000u) | sbit;
    return __uint_as_float(qb);
}

__device__ __forceinline__ float ptx_sr_e4m3_f32(float x, uint32_t rng) {
    uint32_t sbit = __float_as_uint(x) & 0x80000000u;
    float ax = fminf(fabsf(x), 448.0f);
    float q_ax;
    if (ax < 0.015625f) {
        float u01 = __uint_as_float((rng & 0x007fffffu) | 0x3f800000u) - 1.0f;
        q_ax = floorf(__fmaf_rn(ax, 512.0f, u01)) * 0.001953125f;
    } else {
        uint32_t ab = __float_as_uint(ax);
        q_ax = __uint_as_float((ab + (rng & 0x000fffffu)) & 0xfff00000u);
    }
    return __uint_as_float(__float_as_uint(q_ax) | sbit);
}

__device__ __forceinline__ float ptx_sr_e2m3_f32(float x, uint32_t rng) {
    uint32_t sbit = __float_as_uint(x) & 0x80000000u;
    float ax = fminf(fabsf(x), 7.5f);
    float q_ax;
    if (ax < 1.0f) {
        float u01 = __uint_as_float((rng & 0x007fffffu) | 0x3f800000u) - 1.0f;
        q_ax = floorf(__fmaf_rn(ax, 8.0f, u01)) * 0.125f;
    } else {
        uint32_t ab = __float_as_uint(ax);
        q_ax = __uint_as_float((ab + (rng & 0x000fffffu)) & 0xfff00000u);
    }
    return __uint_as_float(__float_as_uint(q_ax) | sbit);
}

// Branchless exact unbiased SR onto E2M1 grid {0, 0.5, 1, 1.5, 2, 3, 4, 6}.
__device__ __forceinline__ float ptx_sr_e2m1_f32(float x, uint32_t rng) {
    float out;
    asm(
        "{\n"
        "  .reg .f32 ax, step, inv_s, u01, q_ax;\n"
        "  .reg .u32 x_bits, s_bit, q_bits, r_u, u_bits;\n"
        "  .reg .pred p_lt2, p_lt4;\n"
        "  mov.b32 x_bits, %1;\n"
        "  and.b32 s_bit, x_bits, 0x80000000;\n"
        "  abs.f32 ax, %1;\n"
        "  min.f32 ax, ax, 0f40c00000;\n"
        "  setp.lt.f32 p_lt2, ax, 0f40000000;\n"
        "  setp.lt.f32 p_lt4, ax, 0f40800000;\n"
        "  selp.f32 step, 0f3f800000, 0f40000000, p_lt4;\n"
        "  selp.f32 step, 0f3f000000, step, p_lt2;\n"
        "  selp.f32 inv_s, 0f3f800000, 0f3f000000, p_lt4;\n"
        "  selp.f32 inv_s, 0f40000000, inv_s, p_lt2;\n"
        "  and.b32 r_u, %2, 0x007fffff;\n"
        "  or.b32 u_bits, r_u, 0x3f800000;\n"
        "  mov.b32 u01, u_bits;\n"
        "  sub.f32 u01, u01, 0f3f800000;\n"
        "  fma.rn.f32 q_ax, ax, inv_s, u01;\n"
        "  cvt.rmi.f32.f32 q_ax, q_ax;\n"
        "  mul.f32 q_ax, q_ax, step;\n"
        "  mov.b32 q_bits, q_ax;\n"
        "  or.b32 q_bits, q_bits, s_bit;\n"
        "  mov.b32 %0, q_bits;\n"
        "}\n"
        : "=f"(out) : "f"(x), "r"(rng)
    );
    return out;
}

// ----------------------------------------------------------------------------
// Packed SR Quantizers (E4M3x2 / E4M3x4 / E2M1x8)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint16_t ptx_cvt_f32x2_to_e4m3x2_sr(
    float a, float b, uint32_t ra, uint32_t rb
) {
    uint16_t out;
    asm(
        "{\n"
        "  .reg .b32 ua, ub, ma, mb, na, nb;\n"
        "  .reg .f32 fa, fb;\n"
        "  mov.b32 ua, %1;\n"
        "  mov.b32 ub, %2;\n"
        "  and.b32 na, %3, 0x000FFFFF;\n"
        "  and.b32 nb, %4, 0x000FFFFF;\n"
        "  add.u32 ma, ua, na;\n"
        "  add.u32 mb, ub, nb;\n"
        "  and.b32 ma, ma, 0xFFF00000;\n"
        "  and.b32 mb, mb, 0xFFF00000;\n"
        "  mov.b32 fa, ma;\n"
        "  mov.b32 fb, mb;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 %0, fb, fa;\n"
        "}\n"
        : "=h"(out) : "f"(a), "f"(b), "r"(ra), "r"(rb)
    );
    return out;
}

__device__ __forceinline__ uint32_t ptx_cvt_f32x4_to_e4m3x4_sr(
    float a, float b, float c, float d, uint32_t r0, uint32_t r1
) {
    uint16_t h0 = ptx_cvt_f32x2_to_e4m3x2_sr(a, b, r0, r0 * 1664525u + 1013904223u);
    uint16_t h1 = ptx_cvt_f32x2_to_e4m3x2_sr(c, d, r1, r1 * 1664525u + 1013904223u);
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
// ----------------------------------------------------------------------------

template <bool USE_SR>
__device__ __forceinline__ void ptx_quant_16_e2m1_dense(
    const float f[16], float inv_outer, uint32_t sr_seed, uint32_t k0, uint32_t k1,
    uint32_t& p0, uint32_t& p1, uint8_t& sf_out
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
    float inv_sf;
    sf_out = encode_ue4m3(amax * inv_outer * (1.0f / 6.0f), inv_sf);
    float sc = inv_outer * inv_sf;
    float q[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) q[i] = f[i] * sc;
    if constexpr (USE_SR) {
        uint32_t r0 = ptx_hash_rng_u32(sr_seed, k0, k1);
        uint32_t r1 = ptx_hash_rng_u32(sr_seed, k0 ^ 0x5bf03635u, k1 + 1u);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            q[i]     = ptx_sr_e2m1_f32(q[i],     r0 + static_cast<uint32_t>(i) * 0x9e3779b9u);
            q[i + 8] = ptx_sr_e2m1_f32(q[i + 8], r1 + static_cast<uint32_t>(i) * 0x9e3779b9u);
        }
    }
    p0 = ptx_cvt_f32x8_to_e2m1x8(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
    p1 = ptx_cvt_f32x8_to_e2m1x8(q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]);
}

template <bool USE_SR>
__device__ __forceinline__ void ptx_quant_32_e2m1_dense(
    const float f[32], float inv_outer, uint32_t sr_seed, uint32_t k0, uint32_t k1,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3, uint8_t& sf_out
) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(f[i]));
    float inv_sf;
    sf_out = encode_ue4m3(amax * inv_outer * (1.0f / 6.0f), inv_sf);
    float sc = inv_outer * inv_sf;
    float q[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) q[i] = f[i] * sc;
    if constexpr (USE_SR) {
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t r = ptx_hash_rng_u32(sr_seed, k0 ^ (static_cast<uint32_t>(g) * 0x11111111u), k1 + static_cast<uint32_t>(g));
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[g * 8 + i] = ptx_sr_e2m1_f32(q[g * 8 + i], r + static_cast<uint32_t>(i) * 0x9e3779b9u);
            }
        }
    }
    p0 = ptx_cvt_f32x8_to_e2m1x8(q[0],  q[1],  q[2],  q[3],  q[4],  q[5],  q[6],  q[7]);
    p1 = ptx_cvt_f32x8_to_e2m1x8(q[8],  q[9],  q[10], q[11], q[12], q[13], q[14], q[15]);
    p2 = ptx_cvt_f32x8_to_e2m1x8(q[16], q[17], q[18], q[19], q[20], q[21], q[22], q[23]);
    p3 = ptx_cvt_f32x8_to_e2m1x8(q[24], q[25], q[26], q[27], q[28], q[29], q[30], q[31]);
}
