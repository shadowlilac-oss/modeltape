#pragma once
// SM121A (Blackwell GB10) Zero-SMEM Quad-Transpose & 256-Bit Streaming BF16 Epilogue.
// - Converts HMMA.16816.F32 D-fragments directly in registers via 4x4 quad shuffles (0 SMEM).
// - Emits native PTX 8.8 STG.E.NA.EFL2.256 / STG.E.EF.ENL2.256 (32B aligned, 128B per quad).
// - Supports arbitrary even N_DN (incl. N_DN=10 for 320/4, N_DN=12 for 96, N_DN=18 for 576/4)
//   plus optional 128-bit REDG.BF16x8 atomic accumulation for Split-G/Q backward dKV.

#include "attention/attn_common.cuh"

// In-register 4x4 transpose across a quad (lt = lane & 3):
// lane lt receives element v[lt] from lanes {0, 1, 2, 3} into {o0, o1, o2, o3}.
__device__ __forceinline__ void bf16_quad_xpose4(
    uint32_t v0, uint32_t v1, uint32_t v2, uint32_t v3, int lt,
    uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3
) {
    bool lo_bit = (lt & 1) != 0;
    bool hi_bit = (lt & 2) != 0;
    uint32_t t0 = lo_bit ? v1 : v0;
    uint32_t t1 = lo_bit ? v0 : v1;
    uint32_t t2 = lo_bit ? v3 : v2;
    uint32_t t3 = lo_bit ? v2 : v3;
    uint32_t u0 = hi_bit ? t2 : t0;
    uint32_t u1 = hi_bit ? t3 : t1;
    uint32_t u2 = hi_bit ? t0 : t2;
    uint32_t u3 = hi_bit ? t1 : t3;
    uint32_t w1 = __shfl_xor_sync(0xffffffffu, u1, 1);
    uint32_t w2 = __shfl_xor_sync(0xffffffffu, u2, 2);
    uint32_t w3 = __shfl_xor_sync(0xffffffffu, u3, 3);
    uint32_t y0 = lo_bit ? w1 : u0;
    uint32_t y1 = lo_bit ? u0 : w1;
    uint32_t y2 = lo_bit ? w3 : w2;
    uint32_t y3 = lo_bit ? w2 : w3;
    o0 = hi_bit ? y2 : y0;
    o1 = hi_bit ? y3 : y1;
    o2 = hi_bit ? y0 : y2;
    o3 = hi_bit ? y1 : y3;
}

template <bool APPLY_SCALE>
__device__ __forceinline__ uint32_t bf16_pack_scaled(float a, float b, float sc) {
    if constexpr (APPLY_SCALE) {
        return f32x2_to_bf16x2(a * sc, b * sc);
    }
    return f32x2_to_bf16x2(a, b);
}

template <bool ALLOW_RED, bool L2_NORMAL>
__device__ __forceinline__ void bf16_emit_vec16(
    __nv_bfloat16* __restrict__ dst, const u32x8& vec,
    int col, int D_lim, bool active_lane, bool use_red, uint64_t pol_el
) {
    if constexpr (ALLOW_RED) {
        if (use_red) {
            if (active_lane && col + 8 <= D_lim) {
                red_global_add_bf16x8_hint(dst + col, vec.x0, vec.x1, vec.x2, vec.x3, pol_el);
            }
            if (active_lane && col + 16 <= D_lim) {
                red_global_add_bf16x8_hint(dst + col + 8, vec.x4, vec.x5, vec.x6, vec.x7, pol_el);
            }
            return;
        }
    }
    if (active_lane && col + 16 <= D_lim) {
        if constexpr (L2_NORMAL) {
            st_global_256_ef_en(dst + col, vec);
        } else {
            st_global_256_na_efl2(dst + col, vec);
        }
    }
}

// Warp-convergent 0-SMEM 256-bit BF16 row store (or 128-bit REDG.BF16x8 atomic add).
// `use_vec` MUST be warp-uniform:
//   store: (D_lim & 15) == 0 && (d_off & 15) == 0 && (uintptr_t(dst) & 31) == 0
//   red:   (D_lim & 7)  == 0 && (d_off & 7)  == 0 && (uintptr_t(dst) & 15) == 0
template <int N_DN, bool APPLY_SCALE, bool ALLOW_RED = false, bool L2_NORMAL = false>
__device__ __forceinline__ void bf16_store_row_256(
    __nv_bfloat16* __restrict__ dst,
    const float (&r0)[N_DN],
    const float (&r1)[N_DN],
    float sc, int d_off, int D_lim, int lt,
    bool row_valid, bool use_vec, bool use_red = false
) {
    if (use_vec) {
        uint64_t pol_el = ALLOW_RED ? ptx_createpolicy_l2_evict_last() : 0ull;
        constexpr int N_GRP = N_DN / 8;
        #pragma unroll
        for (int grp = 0; grp < N_GRP; ++grp) {
            int b = grp * 8;
            uint32_t a0 = bf16_pack_scaled<APPLY_SCALE>(r0[b + 0], r1[b + 0], sc);
            uint32_t c0 = bf16_pack_scaled<APPLY_SCALE>(r0[b + 1], r1[b + 1], sc);
            uint32_t a1 = bf16_pack_scaled<APPLY_SCALE>(r0[b + 2], r1[b + 2], sc);
            uint32_t c1 = bf16_pack_scaled<APPLY_SCALE>(r0[b + 3], r1[b + 3], sc);
            uint32_t a2 = bf16_pack_scaled<APPLY_SCALE>(r0[b + 4], r1[b + 4], sc);
            uint32_t c2 = bf16_pack_scaled<APPLY_SCALE>(r0[b + 5], r1[b + 5], sc);
            uint32_t a3 = bf16_pack_scaled<APPLY_SCALE>(r0[b + 6], r1[b + 6], sc);
            uint32_t c3 = bf16_pack_scaled<APPLY_SCALE>(r0[b + 7], r1[b + 7], sc);
            u32x8 qv;
            bf16_quad_xpose4(a0, a1, a2, a3, lt, qv.x0, qv.x1, qv.x2, qv.x3);
            bf16_quad_xpose4(c0, c1, c2, c3, lt, qv.x4, qv.x5, qv.x6, qv.x7);
            int col = d_off + (grp * 4 + lt) * 16;
            bf16_emit_vec16<ALLOW_RED, L2_NORMAL>(dst, qv, col, D_lim, row_valid, use_red, pol_el);
        }
        constexpr int REM = N_DN % 8;
        if constexpr (REM > 0) {
            constexpr int b = N_GRP * 8;
            constexpr int ACTIVE_LT = REM / 2;
            uint32_t a0 = bf16_pack_scaled<APPLY_SCALE>(r0[b + 0], r1[b + 0], sc);
            uint32_t c0 = bf16_pack_scaled<APPLY_SCALE>(r0[b + 1], r1[b + 1], sc);
            uint32_t a1 = (REM >= 4) ? bf16_pack_scaled<APPLY_SCALE>(r0[b + 2], r1[b + 2], sc) : 0u;
            uint32_t c1 = (REM >= 4) ? bf16_pack_scaled<APPLY_SCALE>(r0[b + 3], r1[b + 3], sc) : 0u;
            uint32_t a2 = (REM >= 6) ? bf16_pack_scaled<APPLY_SCALE>(r0[b + 4], r1[b + 4], sc) : 0u;
            uint32_t c2 = (REM >= 6) ? bf16_pack_scaled<APPLY_SCALE>(r0[b + 5], r1[b + 5], sc) : 0u;
            u32x8 qv;
            bf16_quad_xpose4(a0, a1, a2, 0u, lt, qv.x0, qv.x1, qv.x2, qv.x3);
            bf16_quad_xpose4(c0, c1, c2, 0u, lt, qv.x4, qv.x5, qv.x6, qv.x7);
            int col = d_off + (N_GRP * 4 + lt) * 16;
            bf16_emit_vec16<ALLOW_RED, L2_NORMAL>(dst, qv, col, D_lim, row_valid && (lt < ACTIVE_LT), use_red, pol_el);
        }
        return;
    }
    if (row_valid) {
        attn_store_bf16_row<N_DN, true, APPLY_SCALE>(dst, r0, r1, sc, d_off, D_lim, lt);
    }
}

template <int N_DN, bool APPLY_SCALE, bool ALLOW_RED = false, bool L2_NORMAL = false>
__device__ __forceinline__ void bf16_store_pair_256(
    __nv_bfloat16* __restrict__ out, const float (&acc)[4][N_DN], float sc_hi, float sc_lo,
    int r_hi, int r_lo, int T, int H, int h, int d_off, int D_lim, int lt, bool use_red = false
) {
    bool use_vec;
    if constexpr (ALLOW_RED) {
        use_vec = use_red
            ? (((D_lim & 7) == 0) && ((d_off & 7) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u))
            : (((D_lim & 15) == 0) && ((d_off & 15) == 0) && ((reinterpret_cast<uintptr_t>(out) & 31u) == 0u));
    } else {
        use_vec = ((D_lim & 15) == 0) && ((d_off & 15) == 0)
               && ((reinterpret_cast<uintptr_t>(out) & 31u) == 0u);
    }
    bool v_hi = (r_hi < T);
    bool v_lo = (r_lo < T);
    __nv_bfloat16* dst_hi = v_hi ? (out + (static_cast<int64_t>(r_hi) * H + h) * D_lim) : out;
    __nv_bfloat16* dst_lo = v_lo ? (out + (static_cast<int64_t>(r_lo) * H + h) * D_lim) : out;
    bf16_store_row_256<N_DN, APPLY_SCALE, ALLOW_RED, L2_NORMAL>(
        dst_hi, acc[0], acc[1], sc_hi, d_off, D_lim, lt, v_hi, use_vec, use_red
    );
    bf16_store_row_256<N_DN, APPLY_SCALE, ALLOW_RED, L2_NORMAL>(
        dst_lo, acc[2], acc[3], sc_lo, d_off, D_lim, lt, v_lo, use_vec, use_red
    );
}
