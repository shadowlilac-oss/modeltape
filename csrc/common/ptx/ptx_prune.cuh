#pragma once
// Shared SM121A 4:8 NVFP4 & 2:4 MXFP8 structured-sparsity pruning and ordered metadata packers.

#include <stdint.h>
#include "common/ptx/ptx_quant.cuh"

// ----------------------------------------------------------------------------
// 4:8 Pair-Wise Structured Pruning (L2 Energy, Ordered Nibble in {0x4,0x8,0x9,0xC,0xD,0xE})
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ptx_prune_48_pairs_l2(const float v[8], float out4[4]) {
    float s0 = v[0] * v[0] + v[1] * v[1];
    float s1 = v[2] * v[2] + v[3] * v[3];
    float s2 = v[4] * v[4] + v[5] * v[5];
    float s3 = v[6] * v[6] + v[7] * v[7];

    int i0 = 0, i1 = 1;
    float best0 = s0, best1 = s1;
    if (s1 > s0) {
        i0 = 1;
        i1 = 0;
        best0 = s1;
        best1 = s0;
    }
    if (s2 > best0) {
        i1 = i0;
        best1 = best0;
        i0 = 2;
        best0 = s2;
    } else if (s2 > best1) {
        i1 = 2;
        best1 = s2;
    }
    if (s3 > best0) {
        i1 = i0;
        best1 = best0;
        i0 = 3;
        best0 = s3;
    } else if (s3 > best1) {
        i1 = 3;
        best1 = s3;
    }

    int lo = (i0 < i1) ? i0 : i1;
    int hi = (i0 < i1) ? i1 : i0;
    out4[0] = (lo == 0) ? v[0] : ((lo == 1) ? v[2] : v[4]);
    out4[1] = (lo == 0) ? v[1] : ((lo == 1) ? v[3] : v[5]);
    out4[2] = (hi == 3) ? v[6] : ((hi == 2) ? v[4] : v[2]);
    out4[3] = (hi == 3) ? v[7] : ((hi == 2) ? v[5] : v[3]);
    return static_cast<uint32_t>(lo | (hi << 2));
}

__device__ __forceinline__ void ptx_prune_48_pairs_l2_scalars(
    float v0, float v1, float v2, float v3, float v4, float v5, float v6, float v7,
    float& k0, float& k1, float& k2, float& k3, uint32_t& nib
) {
    float v[8] = {v0, v1, v2, v3, v4, v5, v6, v7};
    float out4[4];
    nib = ptx_prune_48_pairs_l2(v, out4);
    k0 = out4[0];
    k1 = out4[1];
    k2 = out4[2];
    k3 = out4[3];
}

// ----------------------------------------------------------------------------
// Branchless Top-2-of-4-Pairs Logit Selector (Pre-EX2 Sparse Softmax) & Paired Gather
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_prune_48_pairs_max(
    float s0, float s1, float s2, float s3, float s4, float s5, float s6, float s7,
    float& oa, float& ob, float& oc, float& od, uint32_t& nib_out, float& gmax_out
) {
    // Tightened 8-SEL 3-case tournament selector (exact top-2 of 4 pairs in index order).
    float p0 = fmaxf(s0, s1), p1 = fmaxf(s2, s3), p2 = fmaxf(s4, s5), p3 = fmaxf(s6, s7);
    bool cA = (p0 >= p1);
    float wA = fmaxf(p0, p1), lA = fminf(p0, p1);
    bool cB = (p2 >= p3);
    float wB = fmaxf(p2, p3), lB = fminf(p2, p3);
    gmax_out = fmaxf(wA, wB);
    bool c01 = (lA > wB);
    bool c23 = (!c01) && (lB > wA);
    bool p0_sel = c01 || cA;
    bool p2_sel = (!c23) && cB;
    float t_lo0 = p0_sel ? s0 : s2;
    float t_lo1 = p0_sel ? s1 : s3;
    oa = c23 ? s4 : t_lo0;
    ob = c23 ? s5 : t_lo1;
    float t_hi0 = p2_sel ? s4 : s6;
    float t_hi1 = p2_sel ? s5 : s7;
    oc = c01 ? s2 : t_hi0;
    od = c01 ? s3 : t_hi1;
    uint32_t lo_idx = c23 ? 2u : (p0_sel ? 0u : 1u);
    uint32_t hi_idx = c01 ? 4u : (p2_sel ? 8u : 12u);
    nib_out = lo_idx | hi_idx;
}

__device__ __forceinline__ void ptx_gather_48_pairs_by_nib(
    float a0, float b0, float a1, float b1, float a2, float b2, float a3, float b3,
    uint32_t nib, float& o0, float& o1, float& o2, float& o3
) {
    // Non-nested conditionals prevent C++ short-circuit CFG -> branchless FSEL with full RA freedom.
    uint32_t i0 = nib & 3u;
    uint32_t i1 = (nib >> 2) & 3u;
    bool e0 = (i0 == 0u);
    bool e1 = (i0 == 1u);
    bool q3 = (i1 == 3u);
    bool q2 = (i1 == 2u);
    float t0 = e1 ? a1 : a2;
    float t1 = e1 ? b1 : b2;
    o0 = e0 ? a0 : t0;
    o1 = e0 ? b0 : t1;
    float u0 = q2 ? a2 : a1;
    float u1 = q2 ? b2 : b1;
    o2 = q3 ? a3 : u0;
    o3 = q3 ? b3 : u1;
}

// ----------------------------------------------------------------------------
// 2:4 Element-Wise Structured Pruning (MXFP8) & Ordered Metadata Packers
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ptx_prune_24_elems_abs(const float v[4], float out2[2]) {
    float s0 = fabsf(v[0]), s1 = fabsf(v[1]), s2 = fabsf(v[2]), s3 = fabsf(v[3]);
    int i0 = 0, i1 = 1;
    float best0 = s0, best1 = s1;
    if (s1 > s0) {
        i0 = 1;
        i1 = 0;
        best0 = s1;
        best1 = s0;
    }
    if (s2 > best0) {
        i1 = i0;
        best1 = best0;
        i0 = 2;
        best0 = s2;
    } else if (s2 > best1) {
        i1 = 2;
        best1 = s2;
    }
    if (s3 > best0) {
        i1 = i0;
        best1 = best0;
        i0 = 3;
        best0 = s3;
    } else if (s3 > best1) {
        i1 = 3;
        best1 = s3;
    }

    int lo = (i0 < i1) ? i0 : i1;
    int hi = (i0 < i1) ? i1 : i0;
    out2[0] = (lo == 0) ? v[0] : ((lo == 1) ? v[1] : v[2]);
    out2[1] = (hi == 3) ? v[3] : ((hi == 2) ? v[2] : v[1]);
    return static_cast<uint32_t>(lo | (hi << 2));
}

__device__ __forceinline__ uint16_t ptx_pack_meta_nib4(
    uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3
) {
    return static_cast<uint16_t>(
        (n0 & 0xfu) | ((n1 & 0xfu) << 4) | ((n2 & 0xfu) << 8) | ((n3 & 0xfu) << 12)
    );
}

__device__ __forceinline__ uint32_t ptx_pack_meta_nib8(
    uint32_t n0, uint32_t n1, uint32_t n2, uint32_t n3,
    uint32_t n4, uint32_t n5, uint32_t n6, uint32_t n7
) {
    return (n0 & 0xfu) | ((n1 & 0xfu) << 4) | ((n2 & 0xfu) << 8) | ((n3 & 0xfu) << 12)
         | ((n4 & 0xfu) << 16) | ((n5 & 0xfu) << 20) | ((n6 & 0xfu) << 24) | ((n7 & 0xfu) << 28);
}

// ----------------------------------------------------------------------------
// Block-32 4:8-Sparse NVFP4 Quantizer (32 FP32 -> 16 E2M1 + UE4M3 + 16-bit Meta)
// ----------------------------------------------------------------------------

template <bool USE_SR>
__device__ __forceinline__ void ptx_quant_32_e2m1_sparse48(
    const float f[32], float inv_outer, uint32_t sr_seed, uint32_t k0, uint32_t k1,
    uint32_t& p0, uint32_t& p1, uint8_t& sf_out, uint16_t& e16_out, uint32_t step_t = 0u
) {
    float kept[16];
    uint32_t e16 = 0u;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint32_t nib = ptx_prune_48_pairs_l2(&f[g * 8], &kept[g * 4]);
        e16 |= (nib << (g * 4));
    }
    e16_out = static_cast<uint16_t>(e16);
    ptx_quant_16_e2m1_dense<USE_SR>(kept, inv_outer, sr_seed, k0, k1, p0, p1, sf_out, step_t);
}

// ----------------------------------------------------------------------------
// Zero-Bandwidth SWAR 4:8 Metadata Complement & Dual Top-2 / Bot-2 Pair Splitter
// ----------------------------------------------------------------------------

// Complement 8 packed 4-bit ordered metadata nibbles in parallel:
// maps {0x4 <-> 0xE, 0x8 <-> 0xD, 0x9 <-> 0xC} in 3 SASS ops (zero E_bot2 DRAM/SMEM!).
__device__ __forceinline__ uint32_t ptx_swar_complement_meta_u32(uint32_t e) {
    uint32_t out;
    asm(
        "{\n"
        "  .reg .b32 ne, s3, s1, flg, msk;\n"
        "  not.b32 ne, %1;\n"
        "  shr.u32 s3, ne, 3;\n"
        "  shr.u32 s1, %1, 1;\n"
        "  or.b32  flg, s3, s1;\n"
        "  and.b32 flg, flg, 0x11111111;\n"
        "  mul.lo.u32 msk, flg, 15;\n"
        "  xor.b32 msk, msk, 0x55555555;\n"
        "  xor.b32 %0, %1, msk;\n"
        "}\n"
        : "=r"(out) : "r"(e)
    );
    return out;
}

// Split 8 floats into Top-2 pairs and exact Bottom-2 complement pairs (returning Top-2 ordered nibble).
__device__ __forceinline__ uint32_t ptx_split_48_pairs_l2(
    const float v[8], float top4[4], float bot4[4], float& e_top_out, float& e_bot_out
) {
    float s0 = v[0] * v[0] + v[1] * v[1];
    float s1 = v[2] * v[2] + v[3] * v[3];
    float s2 = v[4] * v[4] + v[5] * v[5];
    float s3 = v[6] * v[6] + v[7] * v[7];

    int i0 = 0, i1 = 1;
    float best0 = s0, best1 = s1;
    if (s1 > s0) {
        i0 = 1;
        i1 = 0;
        best0 = s1;
        best1 = s0;
    }
    if (s2 > best0) {
        i1 = i0;
        best1 = best0;
        i0 = 2;
        best0 = s2;
    } else if (s2 > best1) {
        i1 = 2;
        best1 = s2;
    }
    if (s3 > best0) {
        i1 = i0;
        best1 = best0;
        i0 = 3;
        best0 = s3;
    } else if (s3 > best1) {
        i1 = 3;
        best1 = s3;
    }

    int lo = (i0 < i1) ? i0 : i1;
    int hi = (i0 < i1) ? i1 : i0;
    // Complement ordered pair indices (clo < chi) in {0,1,2,3} \ {lo, hi}
    int clo = (lo > 0) ? 0 : ((hi > 1) ? 1 : 2);
    int chi = (hi < 3) ? 3 : ((lo < 2) ? 2 : 1);

    top4[0] = (lo == 0) ? v[0] : ((lo == 1) ? v[2] : v[4]);
    top4[1] = (lo == 0) ? v[1] : ((lo == 1) ? v[3] : v[5]);
    top4[2] = (hi == 3) ? v[6] : ((hi == 2) ? v[4] : v[2]);
    top4[3] = (hi == 3) ? v[7] : ((hi == 2) ? v[5] : v[3]);

    bot4[0] = (clo == 0) ? v[0] : ((clo == 1) ? v[2] : v[4]);
    bot4[1] = (clo == 0) ? v[1] : ((clo == 1) ? v[3] : v[5]);
    bot4[2] = (chi == 3) ? v[6] : ((chi == 2) ? v[4] : v[2]);
    bot4[3] = (chi == 3) ? v[7] : ((chi == 2) ? v[5] : v[3]);

    e_top_out = best0 + best1;
    e_bot_out = (s0 + s1 + s2 + s3) - e_top_out;
    return static_cast<uint32_t>(lo | (hi << 2));
}

// ----------------------------------------------------------------------------
// SM12x PTX 9.2 .u8x4 SIMD Scale Arithmetic & 4x4 Quad Byte Transpose
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ptx_simd_u8x4_add(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("add.u8x4 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

__device__ __forceinline__ uint32_t ptx_simd_u8x4_min(uint32_t a, uint32_t b) {
    uint32_t out;
    asm("min.u8x4 %0, %1, %2;" : "=r"(out) : "r"(a), "r"(b));
    return out;
}

// Broadcast log2(p2_scale) exponent shift across 4 packed scale bytes (UE4M3 shift=3, UE8M0 shift=0).
template <bool IS_UE8M0>
__device__ __forceinline__ uint32_t ptx_f32_exp_delta_u8x4(float p2_scale) {
    uint32_t out;
    if constexpr (IS_UE8M0) {
        asm(
            "{\n"
            "  .reg .u32 bits, e;\n"
            "  mov.b32 bits, %1;\n"
            "  bfe.u32 e, bits, 23, 8;\n"
            "  sub.u32 e, e, 127;\n"
            "  prmt.b32 %0, e, e, 0x0000;\n"
            "}\n"
            : "=r"(out) : "f"(p2_scale)
        );
    } else {
        asm(
            "{\n"
            "  .reg .u32 bits, e, d;\n"
            "  mov.b32 bits, %1;\n"
            "  bfe.u32 e, bits, 23, 8;\n"
            "  sub.u32 e, e, 127;\n"
            "  shl.b32 d, e, 3;\n"
            "  prmt.b32 %0, d, d, 0x0000;\n"
            "}\n"
            : "=r"(out) : "f"(p2_scale)
        );
    }
    return out;
}
