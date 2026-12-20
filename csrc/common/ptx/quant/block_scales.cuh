#pragma once
// Hardware UE8M0 & UE4M3 block scale encode/decode and zero-division softmax power-of-2 scales.

#include <stdint.h>
#include "common/ptx/quant/f2fp_convert.cuh"

// ----------------------------------------------------------------------------
// Hardware UE8M0 & UE4M3 Block Scale Encode / Decode + Zero-Div Softmax Pow2 Scales
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint8_t encode_ue8m0_rp(float raw_sf, float& inv_sf_out) {
    uint16_t s2;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %1;" : "=h"(s2) : "f"(raw_sf));
    uint8_t code = static_cast<uint8_t>(s2 & 0xffu);
    if (code >= 254u) {
        // Clamp 255 (NaN) -> 254 (2^+127); exact inverse is 2^-127 (IEEE-754 subnormal 0x00400000).
        code = 254u;
        inv_sf_out = __uint_as_float(0x00400000u);
    } else {
        // Covers code in [0..253]: for code == 0 (2^-127), inv_e = 254 -> 2^+127 (0.0f * 2^127 == 0.0f).
        uint32_t inv_e = 254u - static_cast<uint32_t>(code);
        inv_sf_out = __uint_as_float(inv_e << 23);
    }
    return code;
}

__device__ __forceinline__ float decode_ue8m0(uint8_t code) {
    if (code == 0u) return __uint_as_float(0x00400000u);   // 2^-127 (IEEE-754 subnormal)
    if (code == 255u) return __uint_as_float(0x7fc00000u); // OCP MX NaN
    return __uint_as_float(static_cast<uint32_t>(code) << 23);
}

__device__ __forceinline__ float ptx_decode_ue8m0_ocp(uint8_t code) {
    if (code == 0u) return __uint_as_float(0x00400000u);   // 2^-127 (IEEE-754 subnormal)
    if (code == 255u) return __uint_as_float(0x7fc00000u); // OCP MX NaN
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

// Pagès-Wilbertz (arXiv:1010.4642 Prop. 3) strictly no-clip round-up UE4M3 scale encoder:
// guarantees dec_sf_out >= max(raw_sf, 0) for all raw_sf <= 448.0f (0x7e max finite, never 0x7f NaN).
__device__ __forceinline__ uint8_t ptx_encode_ue4m3_ceil_full(
    float raw_sf, float& dec_sf_out, float& inv_sf_out
) {
    uint32_t u8;
    float dec_f, inv_f;
    asm(
        "{\n"
        "  .reg .f32 c_sf, dec_sf, inv_sf;\n"
        "  .reg .b16 h_e4;\n"
        "  .reg .b32 bf, lo_u, u_sf, u_up;\n"
        "  .reg .pred p_pos, p_lt, p_room, p_inc;\n"
        "  max.f32 c_sf, %3, 0f00000000;\n"
        "  cvt.rn.satfinite.e4m3x2.f32 h_e4, 0f00000000, c_sf;\n"
        "  cvt.u32.u16 u_sf, h_e4;\n"
        "  and.b32 u_sf, u_sf, 0x7f;\n"
        "  cvt.rn.bf16x2.e4m3x2 bf, h_e4;\n"
        "  shl.b32 lo_u, bf, 16;\n"
        "  mov.b32 dec_sf, lo_u;\n"
        "  setp.lt.f32 p_lt, dec_sf, c_sf;\n"
        "  setp.lt.u32 p_room, u_sf, 126;\n"
        "  and.pred p_inc, p_lt, p_room;\n"
        "  add.u32 u_up, u_sf, 1;\n"
        "  selp.u32 %0, u_up, u_sf, p_inc;\n"
        "  cvt.u16.u32 h_e4, %0;\n"
        "  cvt.rn.bf16x2.e4m3x2 bf, h_e4;\n"
        "  shl.b32 lo_u, bf, 16;\n"
        "  mov.b32 dec_sf, lo_u;\n"
        "  setp.ne.u32 p_pos, %0, 0;\n"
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

__device__ __forceinline__ uint8_t encode_ue4m3_ceil(float raw_sf, float& inv_sf) {
    float dec_sf;
    return ptx_encode_ue4m3_ceil_full(raw_sf, dec_sf, inv_sf);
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

// Zero-division exact power-of-2 scale for NVFP4 softmax P_tilde block (UE4M3 +7 prescale),
// branchlessly emitting fused neg_off = -(m_base + e) for direct __fmaf_rn(s_raw, mul_s, neg_off).
__device__ __forceinline__ void ptx_pow2_scale_softmax_ue4m3_fast(
    float bmax_minus_m, float m_base, float& neg_off, uint32_t& sf_byte, float& pow2_f32
) {
    asm(
        "{\n"
        "  .reg .pred act;\n"
        "  .reg .f32 t, ef, moff;\n"
        "  .reg .s32 ei, sfb, pbits;\n"
        "  setp.ge.f32 act, %3, 0fC1380000;\n"
        "  sub.f32 t, %3, 0f40257006;\n"
        "  cvt.rpi.s32.f32 ei, t;\n"
        "  max.s32 ei, ei, -13;\n"
        "  min.s32 ei, ei, 0;\n"
        "  cvt.rn.f32.s32 ef, ei;\n"
        "  add.f32 moff, %4, ef;\n"
        "  neg.f32 moff, moff;\n"
        "  selp.f32 %0, moff, 0fE0000000, act;\n"
        "  add.s32 sfb, ei, 14;\n"
        "  shl.b32 sfb, sfb, 3;\n"
        "  selp.u32 %1, sfb, 0, act;\n"
        "  add.s32 pbits, ei, 127;\n"
        "  shl.b32 pbits, pbits, 23;\n"
        "  selp.b32 pbits, pbits, 0, act;\n"
        "  mov.b32 %2, pbits;\n"
        "}\n"
        : "=f"(neg_off), "=r"(sf_byte), "=f"(pow2_f32)
        : "f"(bmax_minus_m), "f"(m_base)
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
