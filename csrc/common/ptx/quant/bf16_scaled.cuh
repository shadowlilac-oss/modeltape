#pragma once
// Native SM121A BF16x2 absmax, pow2-scaled BF16 -> E4M3/E2M1 F2FP, and E2M1x8/BF16x8 dot primitives.

#include <stdint.h>
#include "common/ptx/quant/f2fp_convert.cuh"

// ----------------------------------------------------------------------------
// Native SM121A BF16x2 Scaled F2FP, Absmax & Dot Primitives
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint8_t ptx_ue8m0_rp_from_f32(float x) {
    uint16_t s2;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %1;" : "=h"(s2) : "f"(x));
    return static_cast<uint8_t>(s2 & 0xffu);
}

__device__ __forceinline__ void ptx_hw_ue8m0_scale_fp8(float amax, uint32_t& sb_u32, float& inv_s) {
    if (amax > 1e-30f) {
        uint8_t sb = ptx_ue8m0_rp_from_f32(amax * (1.0f / 448.0f));
        if (sb >= 254u) sb = 253u; // Guarantees inv_s >= 2^-126 (always normal in FP32 and BF16)
        sb_u32 = static_cast<uint32_t>(sb);
        inv_s  = __uint_as_float((254u - sb_u32) << 23);
    } else {
        sb_u32 = 127u;
        inv_s  = 0.0f;
    }
}

__device__ __forceinline__ uint32_t ptx_inv_ue8m0_to_bf16x2(uint32_t sb_u32, bool is_zero) {
    if (is_zero) return 0u;
    uint32_t h = ((254u - (sb_u32 & 0xffu)) << 7) & 0xffffu;
    return h | (h << 16);
}

__device__ __forceinline__ uint32_t ptx_bf16x2_absmax(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("max.xorsign.abs.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ float ptx_bf16x16_absmax_f32(const u32x8& v) {
    uint32_t m0 = ptx_bf16x2_absmax(v.x0, v.x1);
    uint32_t m1 = ptx_bf16x2_absmax(v.x2, v.x3);
    uint32_t m2 = ptx_bf16x2_absmax(v.x4, v.x5);
    uint32_t m3 = ptx_bf16x2_absmax(v.x6, v.x7);
    m0 = ptx_bf16x2_absmax(m0, m1);
    m2 = ptx_bf16x2_absmax(m2, m3);
    uint32_t mx = ptx_bf16x2_absmax(m0, m2);
    uint32_t lo = (mx & 0x7fffu) << 16;
    uint32_t hi = (mx & 0x7fff0000u);
    return __uint_as_float(lo > hi ? lo : hi);
}

// Native SM121A BF16x4 * pow2(inv_bf2) -> E4M3x4 (bit-exact for UE8M0 power-of-2 scales, zero FP32 unpack!)
__device__ __forceinline__ uint32_t ptx_cvt_bf16x4_scaled_to_e4m3x4(
    uint32_t b0, uint32_t b1, uint32_t inv_bf2
) {
    uint32_t r;
    asm(
        "{\n"
        "  .reg .b32 s0, s1;\n"
        "  .reg .b16 e0, e1;\n"
        "  mul.rn.bf16x2 s0, %1, %3;\n"
        "  mul.rn.bf16x2 s1, %2, %3;\n"
        "  cvt.rn.satfinite.e4m3x2.bf16x2 e0, s0;\n"
        "  cvt.rn.satfinite.e4m3x2.bf16x2 e1, s1;\n"
        "  mov.b32 %0, {e0, e1};\n"
        "}\n"
        : "=r"(r) : "r"(b0), "r"(b1), "r"(inv_bf2)
    );
    return r;
}

__device__ __forceinline__ uint4 ptx_cvt_bf16x16_scaled_to_e4m3x16(const u32x8& v, uint32_t inv_bf2) {
    return make_uint4(
        ptx_cvt_bf16x4_scaled_to_e4m3x4(v.x0, v.x1, inv_bf2),
        ptx_cvt_bf16x4_scaled_to_e4m3x4(v.x2, v.x3, inv_bf2),
        ptx_cvt_bf16x4_scaled_to_e4m3x4(v.x4, v.x5, inv_bf2),
        ptx_cvt_bf16x4_scaled_to_e4m3x4(v.x6, v.x7, inv_bf2)
    );
}

__device__ __forceinline__ uint32_t ptx_mul_bf16x2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

__device__ __forceinline__ uint32_t ptx_fma_bf16x2(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("fma.rn.bf16x2 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

// Native SM121A BF16x8 * inv_bf2 -> E2M1x8 hardware F2FP (zero FP32 unpack!)
__device__ __forceinline__ uint32_t ptx_cvt_bf16x8_scaled_to_e2m1x8(
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t inv_bf2
) {
    uint32_t out;
    asm(
        "{\n"
        "  .reg .b32 s0, s1, s2, s3;\n"
        "  .reg .b8 e0, e1, e2, e3;\n"
        "  mul.rn.bf16x2 s0, %1, %5;\n"
        "  mul.rn.bf16x2 s1, %2, %5;\n"
        "  mul.rn.bf16x2 s2, %3, %5;\n"
        "  mul.rn.bf16x2 s3, %4, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.bf16x2 e0, s0;\n"
        "  cvt.rn.satfinite.e2m1x2.bf16x2 e1, s1;\n"
        "  cvt.rn.satfinite.e2m1x2.bf16x2 e2, s2;\n"
        "  cvt.rn.satfinite.e2m1x2.bf16x2 e3, s3;\n"
        "  mov.b32 %0, {e0, e1, e2, e3};\n"
        "}\n"
        : "=r"(out) : "r"(b0), "r"(b1), "r"(b2), "r"(b3), "r"(inv_bf2)
    );
    return out;
}

// Hardware F2FP + HFMA2 dot product between quantized E2M1x8 and BF16x8 (for fused Bwd Delta).
__device__ __forceinline__ float ptx_dot_e2m1x8_bf16x8_f32(
    uint32_t e8, uint32_t o0, uint32_t o1, uint32_t o2, uint32_t o3
) {
    uint32_t d0, d1, d2, d3;
    asm(
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(d0), "=r"(d1), "=r"(d2), "=r"(d3) : "r"(e8)
    );
    uint32_t acc0 = ptx_fma_bf16x2(d2, o2, ptx_mul_bf16x2(d0, o0));
    uint32_t acc1 = ptx_fma_bf16x2(d3, o3, ptx_mul_bf16x2(d1, o1));
    float a0, a1, a2, a3;
    bf16x2_to_f32x2(acc0, a0, a1);
    bf16x2_to_f32x2(acc1, a2, a3);
    return (a0 + a1) + (a2 + a3);
}
