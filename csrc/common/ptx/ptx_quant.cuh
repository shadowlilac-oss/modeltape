#pragma once
// Shared SM121A hardware BF16 / FP16 / MXFP8 (E4M3+UE8M0) / FP6 (E2M3) / NVFP4 (E2M1+UE4M3) F2FP conversions.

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
    bf16x2_to_f32x2(v.x0, out[0],  out[1]);  bf16x2_to_f32x2(v.x1, out[2],  out[3]);
    bf16x2_to_f32x2(v.x2, out[4],  out[5]);  bf16x2_to_f32x2(v.x3, out[6],  out[7]);
    bf16x2_to_f32x2(v.x4, out[8],  out[9]);  bf16x2_to_f32x2(v.x5, out[10], out[11]);
    bf16x2_to_f32x2(v.x6, out[12], out[13]); bf16x2_to_f32x2(v.x7, out[14], out[15]);
}

__device__ __forceinline__ u32x8 ptx_pack_bf16x16(const float in[16]) {
    u32x8 v;
    v.x0 = f32x2_to_bf16x2(in[0],  in[1]);  v.x1 = f32x2_to_bf16x2(in[2],  in[3]);
    v.x2 = f32x2_to_bf16x2(in[4],  in[5]);  v.x3 = f32x2_to_bf16x2(in[6],  in[7]);
    v.x4 = f32x2_to_bf16x2(in[8],  in[9]);  v.x5 = f32x2_to_bf16x2(in[10], in[11]);
    v.x6 = f32x2_to_bf16x2(in[12], in[13]); v.x7 = f32x2_to_bf16x2(in[14], in[15]);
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

__device__ __forceinline__ uint32_t ptx_cvt_f32x8_to_e2m1x8(
    float f0, float f1, float f2, float f3,
    float f4, float f5, float f6, float f7
) {
    uint32_t out;
    asm(
        "{\n"
        "  .reg .b8 b0, b1, b2, b3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b2, %6, %5;\n"
        "  cvt.rn.satfinite.e2m1x2.f32 b3, %8, %7;\n"
        "  mov.b32 %0, {b0, b1, b2, b3};\n"
        "}\n"
        : "=r"(out)
        : "f"(f0), "f"(f1), "f"(f2), "f"(f3), "f"(f4), "f"(f5), "f"(f6), "f"(f7)
    );
    return out;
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

// ----------------------------------------------------------------------------
// Hardware UE8M0 & UE4M3 Block Scale Encode / Decode + Zero-Div Softmax Pow2 Scales
// ----------------------------------------------------------------------------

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

__device__ __forceinline__ float ptx_decode_ue8m0_ocp(uint8_t code) {
    if (code == 0u) return 0.0f;
    if (code == 255u) return __uint_as_float(0x7fc00000u);
    return __uint_as_float(static_cast<uint32_t>(code) << 23);
}

__device__ __forceinline__ uint8_t ptx_encode_ue4m3_full(float raw_sf, float& dec_sf_out, float& inv_sf_out) {
    uint32_t u8;
    float dec_f, inv_f;
    asm(
        "{\n"
        "  .reg .f32 c_sf, dec_sf, inv_sf;\n"
        "  .reg .b16 h_e4;\n"
        "  .reg .b32 bf, lo_u, u_sf;\n"
        "  .reg .pred p_pos;\n"
        "  max.f32 c_sf, %3, 0f00000000;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 h_e4, 0f00000000, c_sf;\n"
        "  cvt.u32.u16 u_sf, h_e4;\n"
        "  and.b32 %0, u_sf, 0x7f;\n"
        "  setp.ne.u32 p_pos, %0, 0;\n"
        "  cvt.rn.bf16x2.e4m3x2 bf, h_e4;\n"
        "  shl.b32 lo_u, bf, 16;\n"
        "  mov.b32 dec_sf, lo_u;\n"
        "  rcp.approx.ftz.f32 inv_sf, dec_sf;\n"
        "  selp.f32 %1, dec_sf, 0f00000000, p_pos;\n"
        "  selp.f32 %2, inv_sf, 0f00000000, p_pos;\n"
        "}\n"
        : "=r"(u8), "=f"(dec_f), "=f"(inv_f) : "f"(raw_sf)
    );
    dec_sf_out = dec_f;
    inv_sf_out = inv_f;
    return static_cast<uint8_t>(u8);
}

__device__ __forceinline__ uint8_t encode_ue4m3(float raw_sf, float& inv_sf) {
    float dec_sf;
    return ptx_encode_ue4m3_full(raw_sf, dec_sf, inv_sf);
}

__device__ __forceinline__ float ptx_decode_ue4m3(uint8_t u8_code) {
    uint16_t h = static_cast<uint16_t>(u8_code & 0x7fu);
    uint32_t bf;
    asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf) : "h"(h));
    return __uint_as_float(bf << 16);
}

__device__ __forceinline__ void ptx_dequant_e2m1x2_ue4m3(
    uint32_t byte_u32, uint32_t sf_ue4m3, float& f_lo, float& f_hi
) {
    float sc = ptx_decode_ue4m3(static_cast<uint8_t>(sf_ue4m3));
    ptx_dequant_e2m1x2(static_cast<uint8_t>(byte_u32 & 0xffu), sc, f_lo, f_hi);
}

__device__ __forceinline__ void ptx_dequant_e4m3x2_ue8m0(
    uint32_t u16_u32, uint32_t ue8m0_u32, float& f_lo, float& f_hi
) {
    float sc = decode_ue8m0(static_cast<uint8_t>(ue8m0_u32 & 0xffu));
    dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(u16_u32 & 0xffffu), sc, f_lo, f_hi);
}

__device__ __forceinline__ void ptx_ue4m3_scale_from_amax(float amax_val, uint32_t& sfb_out, float& inv_out) {
    float inv_f;
    uint8_t code = encode_ue4m3(amax_val * (1.0f / 6.0f), inv_f);
    sfb_out = static_cast<uint32_t>(code);
    inv_out = inv_f;
}

__device__ __forceinline__ void ptx_ue8m0_scale_from_amax_fp8(float amax_val, uint32_t& sfb_out, float& inv_out) {
    float inv_f;
    uint8_t code = encode_ue8m0_rp(amax_val * (1.0f / 448.0f), inv_f);
    sfb_out = static_cast<uint32_t>(code);
    inv_out = inv_f;
}

// Zero-division exact power-of-2 scale for NVFP4 softmax P_tilde block (UE4M3 +7 prescale).
__device__ __forceinline__ void ptx_pow2_scale_softmax_ue4m3(
    float bmax_minus_m, float& e_f32, uint32_t& sf_byte, float& pow2_f32, int& active
) {
    asm(
        "{\n"
        "  .reg .pred act;\n"
        "  .reg .f32 t, ef;\n"
        "  .reg .s32 ei, sfb, pbits;\n"
        "  setp.ge.f32 act, %4, 0fC1380000;\n"
        "  sub.f32 t, %4, 0f40257006;\n"
        "  cvt.rpi.s32.f32 ei, t;\n"
        "  max.s32 ei, ei, -13;\n"
        "  min.s32 ei, ei, 0;\n"
        "  cvt.rn.f32.s32 ef, ei;\n"
        "  mov.f32 %0, ef;\n"
        "  add.s32 sfb, ei, 14;\n"
        "  shl.b32 sfb, sfb, 3;\n"
        "  selp.u32 %1, sfb, 0, act;\n"
        "  add.s32 pbits, ei, 127;\n"
        "  shl.b32 pbits, pbits, 23;\n"
        "  selp.b32 pbits, pbits, 0, act;\n"
        "  mov.b32 %2, pbits;\n"
        "  selp.s32 %3, 1, 0, act;\n"
        "}\n"
        : "=f"(e_f32), "=r"(sf_byte), "=f"(pow2_f32), "=r"(active)
        : "f"(bmax_minus_m)
    );
}

// Zero-division exact power-of-2 scale for MXFP8 softmax P_tilde block (UE8M0, max=448).
__device__ __forceinline__ void ptx_pow2_scale_softmax_mxfp8(
    float bmax_minus_m, float& e_f32, uint32_t& sf_byte, float& pow2_f32, int& active
) {
    asm(
        "{\n"
        "  .reg .pred act;\n"
        "  .reg .f32 t, ef;\n"
        "  .reg .s32 ei, sfb, pbits;\n"
        "  setp.ge.f32 act, %4, 0fC1C00000;\n"
        "  sub.f32 t, %4, 0f410CEAEA;\n"
        "  cvt.rpi.s32.f32 ei, t;\n"
        "  max.s32 ei, ei, -126;\n"
        "  min.s32 ei, ei, 0;\n"
        "  cvt.rn.f32.s32 ef, ei;\n"
        "  mov.f32 %0, ef;\n"
        "  add.s32 sfb, ei, 127;\n"
        "  selp.u32 %1, sfb, 0, act;\n"
        "  shl.b32 pbits, sfb, 23;\n"
        "  selp.b32 pbits, pbits, 0, act;\n"
        "  mov.b32 %2, pbits;\n"
        "  selp.s32 %3, 1, 0, act;\n"
        "}\n"
        : "=f"(e_f32), "=r"(sf_byte), "=f"(pow2_f32), "=r"(active)
        : "f"(bmax_minus_m)
    );
}

#include "common/ptx/ptx_sr.cuh"
