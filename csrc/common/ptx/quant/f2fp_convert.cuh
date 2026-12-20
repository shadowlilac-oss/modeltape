#pragma once
// Shared SM121A hardware BF16 / FP16 / MXFP8 (E4M3) / FP6 (E2M3) / NVFP4 (E2M1) F2FP conversions.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"

// ----------------------------------------------------------------------------
// BF16 & FP16 Pack / Unpack + 256-Bit Vector BF16x16 Load/Store
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ void bf16x2_to_f32x2(uint32_t packed, float& a, float& b) {
    a = __uint_as_float((packed & 0xffffu) << 16);
    b = __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ void ptx_bf16x2_to_f32x2(uint32_t packed, float& a, float& b) {
    asm(
        "{\n"
        "  .reg .b32 t0, t1;\n"
        "  shl.b32 t0, %2, 16;\n"
        "  and.b32 t1, %2, 0xffff0000;\n"
        "  mov.b32 %0, t0;\n"
        "  mov.b32 %1, t1;\n"
        "}\n"
        : "=f"(a), "=f"(b) : "r"(packed)
    );
}

__device__ __forceinline__ uint16_t ptx_f32_to_bf16_u16(float v) {
    uint32_t p;
    asm("cvt.rn.bf16x2.f32 %0, %1, %1;" : "=r"(p) : "f"(v));
    return static_cast<uint16_t>(p & 0xffffu);
}

__device__ __forceinline__ float ptx_bf16_u16_to_f32(uint16_t u) {
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

__device__ __forceinline__ uint32_t ptx_f32x2_to_f16x2(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ void ptx_f16x2_to_f32x2(uint32_t packed, float& lo, float& hi) {
    asm(
        "{\n"
        "  .reg .b16 h0, h1;\n"
        "  mov.b32 {h0, h1}, %2;\n"
        "  cvt.f32.f16 %0, h0;\n"
        "  cvt.f32.f16 %1, h1;\n"
        "}\n"
        : "=f"(lo), "=f"(hi) : "r"(packed)
    );
}

__device__ __forceinline__ void ptx_unpack_bf16x16(const u32x8& v, float out[16]) {
    bf16x2_to_f32x2(v.x0, out[0],  out[1]);
    bf16x2_to_f32x2(v.x1, out[2],  out[3]);
    bf16x2_to_f32x2(v.x2, out[4],  out[5]);
    bf16x2_to_f32x2(v.x3, out[6],  out[7]);
    bf16x2_to_f32x2(v.x4, out[8],  out[9]);
    bf16x2_to_f32x2(v.x5, out[10], out[11]);
    bf16x2_to_f32x2(v.x6, out[12], out[13]);
    bf16x2_to_f32x2(v.x7, out[14], out[15]);
}

__device__ __forceinline__ u32x8 ptx_pack_bf16x16(const float in[16]) {
    u32x8 v;
    v.x0 = f32x2_to_bf16x2(in[0],  in[1]);
    v.x1 = f32x2_to_bf16x2(in[2],  in[3]);
    v.x2 = f32x2_to_bf16x2(in[4],  in[5]);
    v.x3 = f32x2_to_bf16x2(in[6],  in[7]);
    v.x4 = f32x2_to_bf16x2(in[8],  in[9]);
    v.x5 = f32x2_to_bf16x2(in[10], in[11]);
    v.x6 = f32x2_to_bf16x2(in[12], in[13]);
    v.x7 = f32x2_to_bf16x2(in[14], in[15]);
    return v;
}

__device__ __forceinline__ void ptx_load_bf16x16(const __nv_bfloat16* ptr, float out[16]) {
    ptx_unpack_bf16x16(ld_global_256_safe(ptr), out);
}

__device__ __forceinline__ void ptx_store_bf16x16(__nv_bfloat16* ptr, const float in[16]) {
    st_global_256_safe(ptr, ptx_pack_bf16x16(in));
}

// ----------------------------------------------------------------------------
// Hardware F2FP: MXFP8 (E4M3) & FP6 (E2M3) Pack / Unpack
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint16_t quant_f32x2_to_e4m3x2(float a, float b) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ uint32_t ptx_cvt_f32x4_to_e4m3x4(float f0, float f1, float f2, float f3) {
    uint32_t r;
    asm(
        "{\n"
        "  .reg .b16 lo, hi;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 lo, %2, %1;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 hi, %4, %3;\n"
        "  mov.b32 %0, {lo, hi};\n"
        "}\n"
        : "=r"(r) : "f"(f0), "f"(f1), "f"(f2), "f"(f3)
    );
    return r;
}

__device__ __forceinline__ void dequant_e4m3x2_to_f32x2(uint16_t bits, float sc, float& a, float& b) {
    uint32_t bf2;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2) : "h"(bits));
    bf16x2_to_f32x2(bf2, a, b);
    a *= sc;
    b *= sc;
}

__device__ __forceinline__ void ptx_cvt_e4m3x4_to_f32x4(
    uint32_t packed, float& f0, float& f1, float& f2, float& f3
) {
    uint32_t bf0, bf1;
    asm(
        "{\n"
        "  .reg .b16 lo, hi;\n"
        "  mov.b32 {lo, hi}, %2;\n"
        "  cvt.rn.bf16x2.e4m3x2 %0, lo;\n"
        "  cvt.rn.bf16x2.e4m3x2 %1, hi;\n"
        "}\n"
        : "=r"(bf0), "=r"(bf1) : "r"(packed)
    );
    bf16x2_to_f32x2(bf0, f0, f1);
    bf16x2_to_f32x2(bf1, f2, f3);
}

__device__ __forceinline__ float ptx_dequant_e4m3_one(uint8_t u8_code) {
    uint16_t h = static_cast<uint16_t>(u8_code);
    uint32_t bf;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf) : "h"(h));
    return __uint_as_float((bf & 0xffffu) << 16);
}

__device__ __forceinline__ uint16_t ptx_quant_f32x2_to_e2m3x2(float a, float b) {
    uint16_t out16;
    asm("cvt.rn.satfinite.e2m3x2.f32 %0, %2, %1;" : "=h"(out16) : "f"(a), "f"(b));
    return out16;
}

__device__ __forceinline__ void ptx_dequant_e2m3x2(uint16_t h16, float sc, float& f0, float& f1) {
    uint32_t bf;
    asm("cvt.rn.bf16x2.e2m3x2 %0, %1;" : "=r"(bf) : "h"(h16));
    bf16x2_to_f32x2(bf, f0, f1);
    f0 *= sc;
    f1 *= sc;
}

// ----------------------------------------------------------------------------
// Hardware F2FP: NVFP4 / MXFP4 (E2M1) Pack / Unpack
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint8_t quant_f32x2_to_e2m1x2(float a, float b) {
    uint32_t bf = f32x2_to_bf16x2(a, b);
    uint16_t out16;
    asm(
        "{\n"
        "  .reg .b8 d;\n"
        "  cvt.rn.satfinite.e2m1x2.bf16x2 d, %1;\n"
        "  mov.b16 %0, {d, d};\n"
        "}\n"
        : "=h"(out16) : "r"(bf)
    );
    return static_cast<uint8_t>(out16 & 0xffu);
}

__device__ __forceinline__ uint8_t ptx_cvt_f32x2_to_e2m1x2(float a, float b) {
    uint16_t out16;
    asm(
        "{\n"
        "  .reg .b8 d;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 d, %2, %1;\n"
        "  mov.b16 %0, {d, d};\n"
        "}\n"
        : "=h"(out16) : "f"(a), "f"(b)
    );
    return static_cast<uint8_t>(out16 & 0xffu);
}

__device__ __forceinline__ uint16_t ptx_cvt_f32x4_to_e2m1x4_u16(float f0, float f1, float f2, float f3) {
    uint16_t h0;
    asm(
        "{\n"
        "  .reg .b8 b0, b1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  mov.b16 %0, {b0, b1};\n"
        "}\n"
        : "=h"(h0) : "f"(f0), "f"(f1), "f"(f2), "f"(f3)
    );
    return h0;
}

// Native SM121A BF16x4 -> E2M1x4 (2x cvt.rn.satfinite.e2m1x2.bf16x2, avoids 4-byte ptxas bug).
__device__ __forceinline__ uint16_t ptx_cvt_bf16x4_to_e2m1x4_u16(uint32_t bf01, uint32_t bf23) {
    uint16_t h0;
    asm(
        "{\n"
        "  .reg .b8 b0, b1;\n"
        "  cvt.rn.satfinite.e2m1x2.bf16x2 b0, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.bf16x2 b1, %2;\n"
        "  mov.b16 %0, {b0, b1};\n"
        "}\n"
        : "=h"(h0) : "r"(bf01), "r"(bf23)
    );
    return h0;
}

__device__ __forceinline__ uint16_t ptx_cvt_bf16x4_scaled_to_e2m1x4_u16(
    uint32_t bf01, uint32_t bf23, uint32_t scale_bf2
) {
    uint16_t h0;
    asm(
        "{\n"
        "  .reg .b32 s0, s1;\n"
        "  .reg .b8 b0, b1;\n"
        "  mul.rn.bf16x2 s0, %1, %3;\n"
        "  mul.rn.bf16x2 s1, %2, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.bf16x2 b0, s0;\n"
        "  cvt.rn.satfinite.e2m1x2.bf16x2 b1, s1;\n"
        "  mov.b16 %0, {b0, b1};\n"
        "}\n"
        : "=h"(h0) : "r"(bf01), "r"(bf23), "r"(scale_bf2)
    );
    return h0;
}

// Hardware paired UE4M3 scale encoder: 1 cvt.e4m3x2 + 1 cvt.bf16x2 + 2 MUFU.RCP for 2 blocks.
__device__ __forceinline__ void ptx_encode_ue4m3x2_pair(
    float raw0, float raw1,
    uint32_t& sf0_out, uint32_t& sf1_out,
    float& inv0_out, float& inv1_out
) {
    uint32_t sf0, sf1;
    float inv0, inv1;
    asm(
        "{\n"
        "  .reg .f32 c0, c1, dec0, dec1, r0, r1;\n"
        "  .reg .b16 h_e4;\n"
        "  .reg .b32 bf, u_e4, d0_u, d1_u;\n"
        "  .reg .pred p0, p1;\n"
        "  max.f32 c0, %4, 0f00000000;\n"
        "  max.f32 c1, %5, 0f00000000;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 h_e4, c1, c0;\n"
        "  cvt.u32.u16 u_e4, h_e4;\n"
        "  and.b32 %0, u_e4, 0x7f;\n"
        "  shr.b32 %1, u_e4, 8;\n"
        "  and.b32 %1, %1, 0x7f;\n"
        "  setp.ne.u32 p0, %0, 0;\n"
        "  setp.ne.u32 p1, %1, 0;\n"
        "  cvt.rn.bf16x2.e4m3x2 bf, h_e4;\n"
        "  shl.b32 d0_u, bf, 16;\n"
        "  and.b32 d1_u, bf, 0xffff0000;\n"
        "  mov.b32 dec0, d0_u;\n"
        "  mov.b32 dec1, d1_u;\n"
        "  rcp.approx.ftz.f32 r0, dec0;\n"
        "  rcp.approx.ftz.f32 r1, dec1;\n"
        "  selp.f32 %2, r0, 0f00000000, p0;\n"
        "  selp.f32 %3, r1, 0f00000000, p1;\n"
        "}\n"
        : "=r"(sf0), "=r"(sf1), "=f"(inv0), "=f"(inv1)
        : "f"(raw0), "f"(raw1)
    );
    sf0_out = sf0;
    sf1_out = sf1;
    inv0_out = inv0;
    inv1_out = inv1;
}

__device__ __forceinline__ uint32_t ptx_cvt_f32x8_to_e2m1x8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7
) {
    // Workaround for ptxas 13.5 SM121A silent codegen bug on 8-input .reg .b8[4] mov.b32
    // inside loops (miscompiles operands to R0,R0 and hoists F2FP before producer ops):
    // compose 4 independent 2-input hardware F2FP calls (exact E2M1x8, zero miscompilation).
    uint32_t b0 = static_cast<uint32_t>(ptx_cvt_f32x2_to_e2m1x2(f0, f1));
    uint32_t b1 = static_cast<uint32_t>(ptx_cvt_f32x2_to_e2m1x2(f2, f3));
    uint32_t b2 = static_cast<uint32_t>(ptx_cvt_f32x2_to_e2m1x2(f4, f5));
    uint32_t b3 = static_cast<uint32_t>(ptx_cvt_f32x2_to_e2m1x2(f6, f7));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void ptx_dequant_e2m1x2(uint8_t byte_val, float sc, float& f0, float& f1) {
    uint32_t bf;
    uint16_t h = static_cast<uint16_t>(byte_val);
    asm(
        "{\n"
        "  .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %1;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "}\n"
        : "=r"(bf) : "h"(h)
    );
    bf16x2_to_f32x2(bf, f0, f1);
    f0 *= sc;
    f1 *= sc;
}

__device__ __forceinline__ void ptx_cvt_e2m1x4_u16_to_f32x4(
    uint16_t packed_u16,
    float& o0, float& o1, float& o2, float& o3
) {
    uint32_t bf0, bf1;
    asm(
        "{\n"
        "  .reg .b8 b0, b1;\n"
        "  mov.b16 {b0, b1}, %2;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "}\n"
        : "=r"(bf0), "=r"(bf1) : "h"(packed_u16)
    );
    bf16x2_to_f32x2(bf0, o0, o1);
    bf16x2_to_f32x2(bf1, o2, o3);
}

__device__ __forceinline__ void ptx_cvt_e2m1x8_to_f32x8(
    uint32_t packed_u32,
    float& o0, float& o1, float& o2, float& o3,
    float& o4, float& o5, float& o6, float& o7
) {
    uint32_t bf0, bf1, bf2, bf3;
    asm(
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  mov.b32 {b0, b1, b2, b3}, %4;\n"
        "  cvt.rn.bf16x2.e2m1x2 %0, b0;\n"
        "  cvt.rn.bf16x2.e2m1x2 %1, b1;\n"
        "  cvt.rn.bf16x2.e2m1x2 %2, b2;\n"
        "  cvt.rn.bf16x2.e2m1x2 %3, b3;\n"
        "}\n"
        : "=r"(bf0), "=r"(bf1), "=r"(bf2), "=r"(bf3) : "r"(packed_u32)
    );
    bf16x2_to_f32x2(bf0, o0, o1);
    bf16x2_to_f32x2(bf1, o2, o3);
    bf16x2_to_f32x2(bf2, o4, o5);
    bf16x2_to_f32x2(bf3, o6, o7);
}
