#pragma once
// Shared SM121A (Blackwell GB10) 0-SMEM Register-Resident QK-RMSNorm + FP32 Dekker `.2pi` RoPE Helpers.
// Reused by qk_norm_rope_pack.cu (d64/d96/d128 NVFP4/SP4), qk_norm_rope_pack_wide.cu (d256/d512),
// and qk_norm_rope_pack_mxfp8.cu (0-SMEM MXFP8 d64..d512). Strict 0 FP64 ops, 0B register spills.

#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "attention/pack/pack_nvfp4_primitives.cuh"
#include "elementwise/rope/rope_common.cuh"

// Register-safe lane accessor for u32x8 inside non-unrolled loops (0B local memory spills).
__device__ __forceinline__ uint32_t rope_get_u32(const u32x8& v, int j) {
    switch (j) {
        case 0: return v.x0;
        case 1: return v.x1;
        case 2: return v.x2;
        case 3: return v.x3;
        case 4: return v.x4;
        case 5: return v.x5;
        case 6: return v.x6;
        default: return v.x7;
    }
}

__device__ __forceinline__ void rope_set_u32(u32x8& v, int j, uint32_t val) {
    switch (j) {
        case 0: v.x0 = val; return;
        case 1: v.x1 = val; return;
        case 2: v.x2 = val; return;
        case 3: v.x3 = val; return;
        case 4: v.x4 = val; return;
        case 5: v.x5 = val; return;
        case 6: v.x6 = val; return;
        default: v.x7 = val; return;
    }
}

// 256-bit streaming BF16x16 store with safe unaligned fallback (0 raw PTX).
template <bool EVICT_LAST>
__device__ __forceinline__ void rope_st_bf16x16(
    __nv_bfloat16* dst, const u32x8& v, bool fast_aligned
) {
    if (fast_aligned) {
        if constexpr (EVICT_LAST) st_global_256_na_ell2(dst, v);
        else st_global_256_na_efl2(dst, v);
        return;
    }
    uintptr_t addr = reinterpret_cast<uintptr_t>(dst);
    if ((addr & 15u) == 0u) {
        uint64_t pol = EVICT_LAST ? ptx_createpolicy_l2_evict_last() : ptx_createpolicy_l2_evict_first();
        st_global_128_na_hint(dst, v.x0, v.x1, v.x2, v.x3, pol);
        st_global_128_na_hint(dst + 8, v.x4, v.x5, v.x6, v.x7, pol);
        return;
    }
    if ((addr & 3u) == 0u) {
        uint32_t* p32 = reinterpret_cast<uint32_t*>(dst);
        p32[0] = v.x0;
        p32[1] = v.x1;
        p32[2] = v.x2;
        p32[3] = v.x3;
        p32[4] = v.x4;
        p32[5] = v.x5;
        p32[6] = v.x6;
        p32[7] = v.x7;
        return;
    }
    #pragma unroll 1
    for (int i = 0; i < 8; ++i) {
        uint32_t w = rope_get_u32(v, i);
        dst[2 * i]     = __ushort_as_bfloat16(static_cast<uint16_t>(w & 0xffffu));
        dst[2 * i + 1] = __ushort_as_bfloat16(static_cast<uint16_t>(w >> 16));
    }
}

// 1-insn FHFMA.BF16 sum-of-squares over 16 BF16 elements (u32x8).
__device__ __forceinline__ float rope_bf16x16_sum_sq(const u32x8& v, float acc) {
    acc = ptx_bf16x2_dot_acc_f32(v.x0, v.x0, acc);
    acc = ptx_bf16x2_dot_acc_f32(v.x1, v.x1, acc);
    acc = ptx_bf16x2_dot_acc_f32(v.x2, v.x2, acc);
    acc = ptx_bf16x2_dot_acc_f32(v.x3, v.x3, acc);
    acc = ptx_bf16x2_dot_acc_f32(v.x4, v.x4, acc);
    acc = ptx_bf16x2_dot_acc_f32(v.x5, v.x5, acc);
    acc = ptx_bf16x2_dot_acc_f32(v.x6, v.x6, acc);
    acc = ptx_bf16x2_dot_acc_f32(v.x7, v.x7, acc);
    return acc;
}

__device__ __forceinline__ void rope_load_nw_pair(
    const __nv_bfloat16* nw_ptr, int col, float ir, float w_offset, float& w0, float& w1
) {
    if ((reinterpret_cast<uintptr_t>(nw_ptr) & 3u) == 0u) {
        uint32_t nw2 = __ldg(reinterpret_cast<const uint32_t*>(nw_ptr + col));
        bf16x2_to_f32x2(nw2, w0, w1);
    } else {
        w0 = __bfloat162float(__ldg(&nw_ptr[col]));
        w1 = __bfloat162float(__ldg(&nw_ptr[col + 1]));
    }
    w0 = ir * (w0 + w_offset);
    w1 = ir * (w1 + w_offset);
}

__device__ __forceinline__ void rope_neox_pair2(
    uint32_t& u_lo, uint32_t& u_hi,
    const __nv_bfloat16* nw_ptr, const float2* inv_freq_hl,
    int p0, int c_hi_off, float pos_f, float ir, float w_offset
) {
    float x0, x1, y0, y1;
    bf16x2_to_f32x2(u_lo, x0, x1);
    bf16x2_to_f32x2(u_hi, y0, y1);
    if (nw_ptr != nullptr) {
        float wl0, wl1, wh0, wh1;
        rope_load_nw_pair(nw_ptr, p0, ir, w_offset, wl0, wl1);
        rope_load_nw_pair(nw_ptr, c_hi_off, ir, w_offset, wh0, wh1);
        x0 *= wl0;
        x1 *= wl1;
        y0 *= wh0;
        y1 *= wh1;
    }
    float cyc0 = mt_rope_cycles_f32_hl(pos_f, __ldg(&inv_freq_hl[p0]));
    float cyc1 = mt_rope_cycles_f32_hl(pos_f, __ldg(&inv_freq_hl[p0 + 1]));
    float c0 = fast_cos_2pi_f32(cyc0);
    float s0 = fast_sin_2pi_f32(cyc0);
    float c1 = fast_cos_2pi_f32(cyc1);
    float s1 = fast_sin_2pi_f32(cyc1);
    u_lo = f32x2_to_bf16x2(__fmaf_rn(x0, c0, -y0 * s0), __fmaf_rn(x1, c1, -y1 * s1));
    u_hi = f32x2_to_bf16x2(__fmaf_rn(x0, s0,  y0 * c0), __fmaf_rn(x1, s1,  y1 * c1));
}

// Fast-path full NeoX RoPE on a matched 16-element pair (v_lo @ c_lo, v_hi @ c_hi = c_lo + D/2).
__device__ __forceinline__ void rope_neox_full_pair16(
    u32x8& v_lo, u32x8& v_hi,
    const __nv_bfloat16* nw_ptr, const float2* inv_freq_hl,
    int c_lo, int c_hi, float pos_f, float ir, float w_offset
) {
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        uint32_t u_lo = rope_get_u32(v_lo, j);
        uint32_t u_hi = rope_get_u32(v_hi, j);
        rope_neox_pair2(u_lo, u_hi, nw_ptr, inv_freq_hl, c_lo + 2 * j, c_hi + 2 * j, pos_f, ir, w_offset);
        rope_set_u32(v_lo, j, u_lo);
        rope_set_u32(v_hi, j, u_hi);
    }
}

// Interleaved (full or partial) RoPE in-place on a 16-element BF16 block starting at c_base (0 SMEM!).
__device__ __forceinline__ void rope_interleaved_blk16(
    u32x8& v, const __nv_bfloat16* nw_ptr, const float2* inv_freq_hl,
    int c_base, int rotary_dim, float pos_f, float ir, float w_offset
) {
    if (c_base >= rotary_dim && nw_ptr == nullptr) return;
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        int col = c_base + 2 * j;
        float x0, x1;
        bf16x2_to_f32x2(rope_get_u32(v, j), x0, x1);
        if (nw_ptr != nullptr) {
            float w0, w1;
            rope_load_nw_pair(nw_ptr, col, ir, w_offset, w0, w1);
            x0 *= w0;
            x1 *= w1;
        }
        uint32_t out_w;
        if (col < rotary_dim) {
            float cyc = mt_rope_cycles_f32_hl(pos_f, __ldg(&inv_freq_hl[col >> 1]));
            float cs = fast_cos_2pi_f32(cyc);
            float sn = fast_sin_2pi_f32(cyc);
            out_w = f32x2_to_bf16x2(__fmaf_rn(x0, cs, -x1 * sn), __fmaf_rn(x0, sn, x1 * cs));
        } else {
            out_w = f32x2_to_bf16x2(x0, x1);
        }
        rope_set_u32(v, j, out_w);
    }
}

// Partial NeoX RoPE (any even rotary_dim <= D_PAD) on a 16-element BF16 block (0 SMEM, L1-cached partner!).
__device__ __forceinline__ void rope_partial_neox_blk16(
    u32x8& v, const __nv_bfloat16* sp, const __nv_bfloat16* nw_ptr, const float2* inv_freq_hl,
    int c_base, int rotary_dim, float pos_f, float ir, float w_offset
) {
    if (c_base >= rotary_dim && nw_ptr == nullptr) return;
    int half = rotary_dim >> 1;
    #pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        int col0 = c_base + 2 * j;
        int col1 = col0 + 1;
        float x0, x1;
        bf16x2_to_f32x2(rope_get_u32(v, j), x0, x1);
        if (nw_ptr != nullptr) {
            float w0, w1;
            rope_load_nw_pair(nw_ptr, col0, ir, w_offset, w0, w1);
            x0 *= w0;
            x1 *= w1;
        }
        if (c_base >= rotary_dim) {
            rope_set_u32(v, j, f32x2_to_bf16x2(x0, x1));
            continue;
        }
        auto rot_one = [&](int col, float xv) -> float {
            if (col >= rotary_dim) return xv;
            bool lo_h = (col < half);
            int p = lo_h ? col : (col - half);
            int partner = lo_h ? (col + half) : (col - half);
            float pv = __bfloat162float(__ldg(&sp[partner]));
            if (nw_ptr != nullptr) {
                pv *= ir * (__bfloat162float(__ldg(&nw_ptr[partner])) + w_offset);
            }
            float cyc = mt_rope_cycles_f32_hl(pos_f, __ldg(&inv_freq_hl[p]));
            float cs = fast_cos_2pi_f32(cyc);
            float sn = fast_sin_2pi_f32(cyc);
            return lo_h ? __fmaf_rn(xv, cs, -pv * sn) : __fmaf_rn(pv, sn, xv * cs);
        };
        rope_set_u32(v, j, f32x2_to_bf16x2(rot_one(col0, x0), rot_one(col1, x1)));
    }
}

// Unified 0-SMEM RMSNorm + Dekker FP32 RoPE for a LANE_GRP-wide row (returns rotated v_lo, v_hi).
template <int D_PAD, int LANE_GRP>
__device__ __forceinline__ void rope_norm_and_rotate_row(
    u32x8& v_lo, u32x8& v_hi,
    const __nv_bfloat16* sp, const __nv_bfloat16* nw_ptr, const float2* inv_freq_hl,
    float* ir_out, int c_lo, int c_hi, int32_t pos_r,
    int rotary_dim, int interleaved, float eps, float w_offset,
    int g, bool valid_lane
) {
    float ir = 1.0f;
    if (nw_ptr != nullptr) {
        float sq = 0.0f;
        if (valid_lane) {
            sq = rope_bf16x16_sum_sq(v_lo, sq);
            sq = rope_bf16x16_sum_sq(v_hi, sq);
        }
        if constexpr (LANE_GRP >= 2)  sq += __shfl_xor_sync(0xffffffffu, sq, 1);
        if constexpr (LANE_GRP >= 4)  sq += __shfl_xor_sync(0xffffffffu, sq, 2);
        if constexpr (LANE_GRP >= 8)  sq += __shfl_xor_sync(0xffffffffu, sq, 4);
        if constexpr (LANE_GRP >= 16) sq += __shfl_xor_sync(0xffffffffu, sq, 8);
        ir = fast_rsqrt_f32(sq * (1.0f / static_cast<float>(D_PAD)) + eps);
        if (g == 0 && ir_out != nullptr) *ir_out = ir;
    }
    if (!valid_lane) return;

    float pos_f = static_cast<float>(pos_r);
    if (rotary_dim == D_PAD && interleaved == 0) {
        rope_neox_full_pair16(v_lo, v_hi, nw_ptr, inv_freq_hl, c_lo, c_hi, pos_f, ir, w_offset);
    } else if (interleaved != 0) {
        rope_interleaved_blk16(v_lo, nw_ptr, inv_freq_hl, c_lo, rotary_dim, pos_f, ir, w_offset);
        rope_interleaved_blk16(v_hi, nw_ptr, inv_freq_hl, c_hi, rotary_dim, pos_f, ir, w_offset);
    } else {
        rope_partial_neox_blk16(v_lo, sp, nw_ptr, inv_freq_hl, c_lo, rotary_dim, pos_f, ir, w_offset);
        rope_partial_neox_blk16(v_hi, sp, nw_ptr, inv_freq_hl, c_hi, rotary_dim, pos_f, ir, w_offset);
    }
}
