#pragma once
// Shared SM121A PTX 9.1 S2F6 combine conversions, unified block-16 BF16/MXFP8/MXFP6/NVFP4/MXFP4
// pack/unpack (with 6-bit E2M3 bitpacking), and register-resident 32-element Randomized Hadamard Transform.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"

// Unified block-16 quantization format tags
#define MT_QFMT_BF16  0
#define MT_QFMT_MXFP8 1
#define MT_QFMT_MXFP6 2
#define MT_QFMT_NVFP4 3
#define MT_QFMT_MXFP4 4
#define MT_QFMT_S2F6  5
#define MT_QFMT_COUNT 6
static_assert(MT_QFMT_COUNT == 6 && MT_QFMT_S2F6 == 5, "Update ptx_store/load_quant_blk16 for new MT_QFMT");

// ----------------------------------------------------------------------------
// Native SM121A PTX 9.1+ S2F6 Block-Scaled Conversions (`F2FP.SATFINITE.S2_6`)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint16_t ptx_amax_to_ue8m0x2_s2f6(float amax) {
    // s2f6 finite max is 127/64 = 1.984375; rp rounds up to exact power-of-2 UE8M0 scale.
    float scaled = fmaxf(amax * 0.503937008f, 1.17549435e-38f);
    uint16_t sc;
    asm("cvt.rp.satfinite.ue8m0x2.f32 %0, %1, %1;" : "=h"(sc) : "f"(scaled));
    return sc;
}

__device__ __forceinline__ uint16_t ptx_cvt_f32x2_to_s2f6x2_scaled(float a, float b, uint16_t sf16) {
    uint16_t out;
    asm("cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.f32 %0, %2, %1, %3;"
        : "=h"(out) : "f"(a), "f"(b), "h"(sf16));
    return out;
}

__device__ __forceinline__ uint16_t ptx_cvt_bf16x2_to_s2f6x2_scaled(uint32_t bf2, uint16_t sf16) {
    uint16_t out;
    asm("cvt.rn.satfinite.scaled::n2::ue8m0.s2f6x2.bf16x2 %0, %1, %2;"
        : "=h"(out) : "r"(bf2), "h"(sf16));
    return out;
}

__device__ __forceinline__ uint32_t ptx_cvt_s2f6x2_to_bf16x2_scaled(uint16_t s2f6, uint16_t sf16) {
    uint32_t out;
    asm("cvt.rn.satfinite.scaled::n2::ue8m0.bf16x2.s2f6x2 %0, %1, %2;"
        : "=r"(out) : "h"(s2f6), "h"(sf16));
    return out;
}

__device__ __forceinline__ void ptx_dequant_s2f6x2_to_f32x2(
    uint16_t s2f6, uint8_t ue8m0_code, float& f0, float& f1
) {
    uint16_t sf16 = static_cast<uint16_t>(ue8m0_code) | (static_cast<uint16_t>(ue8m0_code) << 8);
    uint32_t bf = ptx_cvt_s2f6x2_to_bf16x2_scaled(s2f6, sf16);
    bf16x2_to_f32x2(bf, f0, f1);
}

// ----------------------------------------------------------------------------
// Unified Block-16 Store / Load (BF16, MXFP8, MXFP6 E2M3 6-bit, NVFP4, MXFP4, S2F6)
// ----------------------------------------------------------------------------

template <int QFMT>
__device__ __forceinline__ void ptx_store_quant_blk16(
    uint8_t* __restrict__ data_ptr,
    uint8_t* __restrict__ scale_ptr,
    int64_t bi,
    const float vals[16]
) {
    static_assert(
        QFMT == MT_QFMT_BF16  || QFMT == MT_QFMT_MXFP8 || QFMT == MT_QFMT_MXFP6 ||
        QFMT == MT_QFMT_NVFP4 || QFMT == MT_QFMT_MXFP4 || QFMT == MT_QFMT_S2F6,
        "Unhandled MT_QFMT in ptx_store_quant_blk16"
    );
    if constexpr (QFMT == MT_QFMT_BF16) {
        ptx_store_bf16x16(reinterpret_cast<__nv_bfloat16*>(data_ptr + bi * 32), vals);
        return;
    } else if constexpr (QFMT == MT_QFMT_S2F6) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));
        uint16_t sc16 = ptx_amax_to_ue8m0x2_s2f6(amax);
        scale_ptr[bi] = static_cast<uint8_t>(sc16 & 0xffu);
        u32x4 v;
        v.x0 = static_cast<uint32_t>(ptx_cvt_f32x2_to_s2f6x2_scaled(vals[0],  vals[1],  sc16))
             | (static_cast<uint32_t>(ptx_cvt_f32x2_to_s2f6x2_scaled(vals[2],  vals[3],  sc16)) << 16);
        v.x1 = static_cast<uint32_t>(ptx_cvt_f32x2_to_s2f6x2_scaled(vals[4],  vals[5],  sc16))
             | (static_cast<uint32_t>(ptx_cvt_f32x2_to_s2f6x2_scaled(vals[6],  vals[7],  sc16)) << 16);
        v.x2 = static_cast<uint32_t>(ptx_cvt_f32x2_to_s2f6x2_scaled(vals[8],  vals[9],  sc16))
             | (static_cast<uint32_t>(ptx_cvt_f32x2_to_s2f6x2_scaled(vals[10], vals[11], sc16)) << 16);
        v.x3 = static_cast<uint32_t>(ptx_cvt_f32x2_to_s2f6x2_scaled(vals[12], vals[13], sc16))
             | (static_cast<uint32_t>(ptx_cvt_f32x2_to_s2f6x2_scaled(vals[14], vals[15], sc16)) << 16);
        st_global_128_safe(data_ptr + bi * 16, v);
        return;
    } else {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vals[i]));

        constexpr float INV_FMT_MAX = (QFMT == MT_QFMT_MXFP8) ? (1.0f / 448.0f)
                                    : ((QFMT == MT_QFMT_MXFP6) ? (1.0f / 7.5f) : (1.0f / 6.0f));
        float raw_sf = amax * INV_FMT_MAX;
        float inv_sf = 0.0f;
        uint8_t sc = (QFMT == MT_QFMT_NVFP4) ? encode_ue4m3(raw_sf, inv_sf) : encode_ue8m0_rp(raw_sf, inv_sf);
        scale_ptr[bi] = sc;

        float qv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) qv[i] = vals[i] * inv_sf;

        if constexpr (QFMT == MT_QFMT_MXFP8) {
            u32x4 v;
            v.x0 = ptx_cvt_f32x4_to_e4m3x4(qv[0],  qv[1],  qv[2],  qv[3]);
            v.x1 = ptx_cvt_f32x4_to_e4m3x4(qv[4],  qv[5],  qv[6],  qv[7]);
            v.x2 = ptx_cvt_f32x4_to_e4m3x4(qv[8],  qv[9],  qv[10], qv[11]);
            v.x3 = ptx_cvt_f32x4_to_e4m3x4(qv[12], qv[13], qv[14], qv[15]);
            st_global_128_safe(data_ptr + bi * 16, v);
        } else if constexpr (QFMT == MT_QFMT_MXFP6) {
            // Pack 16 x 6-bit E2M3 values into 12 contiguous bytes (0.75 B/elem + 1B/16 scale = 0.8125 B/elem)
            uint32_t p24[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint16_t h0 = ptx_quant_f32x2_to_e2m3x2(qv[4 * i],     qv[4 * i + 1]);
                uint16_t h1 = ptx_quant_f32x2_to_e2m3x2(qv[4 * i + 2], qv[4 * i + 3]);
                p24[i] = (h0 & 0x3fu) | (((h0 >> 8) & 0x3fu) << 6)
                       | ((h1 & 0x3fu) << 12) | (((h1 >> 8) & 0x3fu) << 18);
            }
            uint32_t* p = reinterpret_cast<uint32_t*>(data_ptr + bi * 12);
            p[0] = p24[0] | (p24[1] << 24);
            p[1] = (p24[1] >> 8) | (p24[2] << 16);
            p[2] = (p24[2] >> 16) | (p24[3] << 8);
        } else {
            static_assert(QFMT == MT_QFMT_NVFP4 || QFMT == MT_QFMT_MXFP4, "Expected 4-bit E2M1 MT_QFMT");
            uint32_t p0 = ptx_cvt_f32x8_to_e2m1x8(qv[0], qv[1], qv[2], qv[3], qv[4], qv[5], qv[6], qv[7]);
            uint32_t p1 = ptx_cvt_f32x8_to_e2m1x8(qv[8], qv[9], qv[10], qv[11], qv[12], qv[13], qv[14], qv[15]);
            uint64_t w64 = static_cast<uint64_t>(p0) | (static_cast<uint64_t>(p1) << 32);
            st_global_64_safe(data_ptr + bi * 8, w64);
        }
    }
}

__device__ __forceinline__ void ptx_store_quant_blk16(
    uint8_t* __restrict__ data_ptr,
    uint8_t* __restrict__ scale_ptr,
    int64_t bi,
    int fmt,
    const float vals[16]
) {
    switch (fmt) {
        case MT_QFMT_BF16:  ptx_store_quant_blk16<MT_QFMT_BF16>(data_ptr, scale_ptr, bi, vals);  break;
        case MT_QFMT_MXFP8: ptx_store_quant_blk16<MT_QFMT_MXFP8>(data_ptr, scale_ptr, bi, vals); break;
        case MT_QFMT_MXFP6: ptx_store_quant_blk16<MT_QFMT_MXFP6>(data_ptr, scale_ptr, bi, vals); break;
        case MT_QFMT_NVFP4: ptx_store_quant_blk16<MT_QFMT_NVFP4>(data_ptr, scale_ptr, bi, vals); break;
        case MT_QFMT_MXFP4: ptx_store_quant_blk16<MT_QFMT_MXFP4>(data_ptr, scale_ptr, bi, vals); break;
        case MT_QFMT_S2F6:  ptx_store_quant_blk16<MT_QFMT_S2F6>(data_ptr, scale_ptr, bi, vals);  break;
        default: break;
    }
}

template <int QFMT>
__device__ __forceinline__ void ptx_load_quant_blk16(
    const uint8_t* __restrict__ data_ptr,
    const uint8_t* __restrict__ scale_ptr,
    int64_t bi,
    float out[16]
) {
    static_assert(
        QFMT == MT_QFMT_BF16  || QFMT == MT_QFMT_MXFP8 || QFMT == MT_QFMT_MXFP6 ||
        QFMT == MT_QFMT_NVFP4 || QFMT == MT_QFMT_MXFP4 || QFMT == MT_QFMT_S2F6,
        "Unhandled MT_QFMT in ptx_load_quant_blk16"
    );
    if constexpr (QFMT == MT_QFMT_BF16) {
        ptx_load_bf16x16(reinterpret_cast<const __nv_bfloat16*>(data_ptr + bi * 32), out);
        return;
    } else if constexpr (QFMT == MT_QFMT_S2F6) {
        uint8_t sc_u8 = scale_ptr[bi];
        u32x4 v = ld_global_128_safe(data_ptr + bi * 16);
        uint32_t ws[4] = {v.x0, v.x1, v.x2, v.x3};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            ptx_dequant_s2f6x2_to_f32x2(static_cast<uint16_t>(ws[i] & 0xffffu), sc_u8, out[4 * i], out[4 * i + 1]);
            ptx_dequant_s2f6x2_to_f32x2(static_cast<uint16_t>(ws[i] >> 16),     sc_u8, out[4 * i + 2], out[4 * i + 3]);
        }
        return;
    } else {
        float sc = (QFMT == MT_QFMT_NVFP4) ? ptx_decode_ue4m3(scale_ptr[bi]) : decode_ue8m0(scale_ptr[bi]);
        if constexpr (QFMT == MT_QFMT_MXFP8) {
            u32x4 v = ld_global_128_safe(data_ptr + bi * 16);
            uint32_t ws[4] = {v.x0, v.x1, v.x2, v.x3};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(ws[i] & 0xffffu), sc, out[4 * i], out[4 * i + 1]);
                dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(ws[i] >> 16), sc, out[4 * i + 2], out[4 * i + 3]);
            }
        } else if constexpr (QFMT == MT_QFMT_MXFP6) {
            const uint32_t* p = reinterpret_cast<const uint32_t*>(data_ptr + bi * 12);
            uint32_t w0 = p[0], w1 = p[1], w2 = p[2];
            uint32_t p24[4] = {
                w0 & 0x00ffffffu,
                (w0 >> 24) | ((w1 & 0x0000ffffu) << 8),
                (w1 >> 16) | ((w2 & 0x000000ffu) << 16),
                (w2 >> 8)
            };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t c0 = p24[i] & 0x3fu, c1 = (p24[i] >> 6) & 0x3fu;
                uint32_t c2 = (p24[i] >> 12) & 0x3fu, c3 = (p24[i] >> 18) & 0x3fu;
                ptx_dequant_e2m3x2(static_cast<uint16_t>(c0 | (c1 << 8)), sc, out[4 * i], out[4 * i + 1]);
                ptx_dequant_e2m3x2(static_cast<uint16_t>(c2 | (c3 << 8)), sc, out[4 * i + 2], out[4 * i + 3]);
            }
        } else {
            static_assert(QFMT == MT_QFMT_NVFP4 || QFMT == MT_QFMT_MXFP4, "Expected 4-bit E2M1 MT_QFMT");
            uint64_t w64 = ld_global_64_safe(data_ptr + bi * 8);
            ptx_cvt_e2m1x8_to_f32x8(
                static_cast<uint32_t>(w64 & 0xffffffffull),
                out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]
            );
            ptx_cvt_e2m1x8_to_f32x8(
                static_cast<uint32_t>(w64 >> 32),
                out[8], out[9], out[10], out[11], out[12], out[13], out[14], out[15]
            );
            #pragma unroll
            for (int i = 0; i < 16; ++i) out[i] *= sc;
        }
    }
}

__device__ __forceinline__ void ptx_load_quant_blk16(
    const uint8_t* __restrict__ data_ptr,
    const uint8_t* __restrict__ scale_ptr,
    int64_t bi,
    int fmt,
    float out[16]
) {
    switch (fmt) {
        case MT_QFMT_BF16:  ptx_load_quant_blk16<MT_QFMT_BF16>(data_ptr, scale_ptr, bi, out);  break;
        case MT_QFMT_MXFP8: ptx_load_quant_blk16<MT_QFMT_MXFP8>(data_ptr, scale_ptr, bi, out); break;
        case MT_QFMT_MXFP6: ptx_load_quant_blk16<MT_QFMT_MXFP6>(data_ptr, scale_ptr, bi, out); break;
        case MT_QFMT_NVFP4: ptx_load_quant_blk16<MT_QFMT_NVFP4>(data_ptr, scale_ptr, bi, out); break;
        case MT_QFMT_MXFP4: ptx_load_quant_blk16<MT_QFMT_MXFP4>(data_ptr, scale_ptr, bi, out); break;
        case MT_QFMT_S2F6:  ptx_load_quant_blk16<MT_QFMT_S2F6>(data_ptr, scale_ptr, bi, out);  break;
        default: break;
    }
}

// ----------------------------------------------------------------------------
// Register-Resident 32-Element Orthogonal Randomized Hadamard Transform (RHT-32)
// Operates across a 4-thread MMA quad (t_lane = 0..3), each holding 8 elements of
// the same row: (wn0_0, wn0_1, wn1_0, wn1_1, wn2_0, wn2_1, wn3_0, wn3_1).
// Orthogonal: H_32 * D is exact (inv_sqrt32 = 0.1767766953f), zero SMEM!
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_rht32_quad_inplace(float v[8], int t_lane, uint32_t sign_mask) {
    constexpr float INV_SQRT32 = 0.17677669529663688f;
    // Apply deterministic diagonal Rademacher signs D before Walsh-Hadamard butterfly
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int col = (i & ~1) * 4 + t_lane * 2 + (i & 1);
        if ((sign_mask >> (col & 31)) & 1u) v[i] = -v[i];
    }
    // Stage 1: stride-1 butterfly within each (v[2k], v[2k+1])
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float a = v[2 * k], b = v[2 * k + 1];
        v[2 * k] = a + b;
        v[2 * k + 1] = a - b;
    }
    // Stage 2 & 3: stride-2 and stride-4 across quad lanes via SHFL.BFLY (t_lane ^ 1, t_lane ^ 2)
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float p1 = __shfl_xor_sync(0xffffffffu, v[i], 1);
        v[i] = (t_lane & 1) ? (p1 - v[i]) : (v[i] + p1);
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float p2 = __shfl_xor_sync(0xffffffffu, v[i], 2);
        v[i] = (t_lane & 2) ? (p2 - v[i]) : (v[i] + p2);
    }
    // Stage 4: stride-8 across wn pairs (0<->2, 1<->3 -> indices 0<->2, 1<->3 and 4<->6, 5<->7)
    #pragma unroll
    for (int base = 0; base < 8; base += 4) {
        float a0 = v[base + 0], b0 = v[base + 2];
        float a1 = v[base + 1], b1 = v[base + 3];
        v[base + 0] = a0 + b0; v[base + 2] = a0 - b0;
        v[base + 1] = a1 + b1; v[base + 3] = a1 - b1;
    }
    // Stage 5: stride-16 across upper/lower halves (0..3 <-> 4..7) + 1/sqrt(32) normalization
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a = v[i], b = v[i + 4];
        v[i]     = (a + b) * INV_SQRT32;
        v[i + 4] = (a - b) * INV_SQRT32;
    }
}
