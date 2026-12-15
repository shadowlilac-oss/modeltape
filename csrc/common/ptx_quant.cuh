#pragma once
// Shared SM121A hardware BF16 / OCP MXFP8 (E4M3+UE8M0) / NVFP4 (E2M1+UE4M3) F2FP conversions.

#include <cuda_bf16.h>
#include <stdint.h>

__device__ __forceinline__ uint32_t f32x2_to_bf16x2(float a, float b) {
    uint32_t r;
    asm("cvt.rn.bf16x2.f32 %0, %2, %1;" : "=r"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ void bf16x2_to_f32x2(uint32_t packed, float& a, float& b) {
    a = __uint_as_float((packed & 0xffffu) << 16);
    b = __uint_as_float(packed & 0xffff0000u);
}

__device__ __forceinline__ uint16_t quant_f32x2_to_e4m3x2(float a, float b) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
}

__device__ __forceinline__ void dequant_e4m3x2_to_f32x2(uint16_t bits, float sc, float& a, float& b) {
    uint32_t bf2;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2) : "h"(bits));
    bf16x2_to_f32x2(bf2, a, b);
    a *= sc;
    b *= sc;
}

__device__ __forceinline__ uint8_t encode_ue8m0_rp(float raw_sf, float& inv_sf_out) {
    uint16_t s2;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %1;" : "=h"(s2) : "f"(raw_sf));
    uint8_t code = static_cast<uint8_t>(s2 & 0xffu);
    if (code == 0u) {
        inv_sf_out = 0.0f;
    } else if (code >= 254u) {
        code = 254u;
        inv_sf_out = __uint_as_float(1u << 23);
    } else {
        uint32_t inv_e = 254u - static_cast<uint32_t>(code);
        inv_sf_out = __uint_as_float(inv_e << 23);
    }
    return code;
}

__device__ __forceinline__ float decode_ue8m0(uint8_t code) {
    return (code == 0u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(code) << 23);
}

__device__ __forceinline__ uint8_t encode_ue4m3(float raw_sf, float& inv_sf) {
    uint32_t u8;
    float inv_f;
    asm(
        "{\n"
        "  .reg .f32 c_sf, dec_sf;\n"
        "  .reg .b16 h_e4;\n"
        "  .reg .b32 bf, lo_u, u_sf;\n"
        "  .reg .pred p_pos;\n"
        "  max.f32 c_sf, %2, 0f00000000;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 h_e4, 0f00000000, c_sf;\n"
        "  cvt.u32.u16 u_sf, h_e4;\n"
        "  and.b32 %0, u_sf, 0x7f;\n"
        "  setp.ne.u32 p_pos, %0, 0;\n"
        "  cvt.rn.bf16x2.e4m3x2 bf, h_e4;\n"
        "  shl.b32 lo_u, bf, 16;\n"
        "  mov.b32 dec_sf, lo_u;\n"
        "  rcp.approx.ftz.f32 %1, dec_sf;\n"
        "  selp.f32 %1, %1, 0f00000000, p_pos;\n"
        "}\n"
        : "=r"(u8), "=f"(inv_f) : "f"(raw_sf)
    );
    inv_sf = inv_f;
    return static_cast<uint8_t>(u8);
}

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
