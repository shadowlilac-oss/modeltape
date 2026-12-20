#pragma once
// Canonical SM121A (Blackwell GB10) Fused Attention O-Quant Epilogue Helper.
// Consolidates direct register-to-GMEM NVFP4 (UE4M3 / UE8M0) and MXFP8 (UE8M0) O_proj input
// quantization across all dense NVFP4 & 4:8-sparse regimes (d64, d96, d128, mla192, d256, d512).
// - Zero duplicate o_acc * inv_l multiplications (emits BF16 O_out + quantized O_q in one pass)
// - Exact 4-float e2m1x4 packing + 2-shuffle __byte_perm (zero wasted half-empty e2m1x8 calls)
// - L1::no_allocate.L2::evict_last 256-bit / 128-bit stores via csrc/common/ptx/mem/global_vec.cuh
// - Supports both WARP_D == 1 (d64..d256) and WARP_D == 2 (d512, zero cross-warp sync)

#include "attention/nvfp4/nvfp4_common.cuh"

template <int O_QMODE>
__device__ __forceinline__ void attn_oquant_pack_b16_nvfp4(
    float v0, float v1, float v2, float v3,
    float inv_outer, uint32_t& p0, uint32_t& p1, uint8_t& sf_b
) {
    float am = attn_quad_max_f32(attn_amax4_f32(v0, v1, v2, v3));
    float inv_sf = 0.0f;
    float sc = 0.0f;
    if constexpr (O_QMODE == 5) {
        sf_b = encode_ue8m0_rp(am * (1.0f / 6.0f), inv_sf);
        sc = inv_sf;
    } else {
        sf_b = encode_ue4m3(am * inv_outer * (1.0f / 6.0f), inv_sf);
        sc = inv_outer * inv_sf;
    }
    uint32_t u16 = static_cast<uint32_t>(
        ptx_cvt_f32x4_to_e2m1x4_u16(v0 * sc, v1 * sc, v2 * sc, v3 * sc)
    );
    uint32_t oth1 = __shfl_xor_sync(0xffffffffu, u16, 1);
    uint32_t lh01 = __byte_perm(u16, oth1, 0x5140u);
    uint32_t lh23 = __shfl_xor_sync(0xffffffffu, lh01, 2);
    p0 = __byte_perm(lh01, lh23, 0x5410u);
    p1 = __byte_perm(lh01, lh23, 0x7632u);
}

template <int D_FULL, int N_DN, int WARP_D, int O_QMODE>
__device__ __forceinline__ void attn_emit_o_and_quant_row(
    const float (&r0)[N_DN],
    const float (&r1)[N_DN],
    float inv_l, int row, int T, int hq, int H_q, int dv_off, int D_v, int wd,
    __nv_bfloat16* __restrict__ O_out,
    uint8_t* __restrict__ O_q,
    uint8_t* __restrict__ O_sf,
    const float* __restrict__ O_sp,
    const float* __restrict__ O_inv_d,
    int K_pad_o, int tm_o, int lt
) {
    int tm_m = tm_o - 1;
    int mp = (T + tm_m) & ~tm_m;
    if (row >= mp) {
        return;
    }
    int tm_sh = __ffs(tm_o) - 1;
    bool row_valid = (row < T);
    __nv_bfloat16* o_dst = O_out + (static_cast<int64_t>(row) * H_q + hq) * D_v;
    int row_tile = row >> tm_sh;
    int row_in_t = row & tm_m;
    int head_col0 = hq * D_FULL + dv_off;
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();
    constexpr int D_LOCAL = N_DN * 8;

    if constexpr (O_QMODE == 1 || O_QMODE == 5) {
        float inv_outer = (O_QMODE == 1 && O_sp != nullptr) ? O_sp[1] : 1.0f;
        int num_kt = K_pad_o >> 7;
        int b16_base = head_col0 >> 4;
        uint8_t* oq_row = O_q + static_cast<int64_t>(row) * (K_pad_o >> 1);
        constexpr int N_B16 = D_LOCAL / 16;

        auto load_store_b16 = [&](int b, uint32_t& p0, uint32_t& p1, uint8_t& sf_b) {
            int dn0 = b * 2;
            int dn1 = dn0 + 1;
            int col_local0 = dv_off + dn0 * 8 + lt * 2;
            int col_local1 = dv_off + dn1 * 8 + lt * 2;
            float v0 = 0.0f;
            float v1 = 0.0f;
            float v2 = 0.0f;
            float v3 = 0.0f;
            if (row_valid) {
                v0 = r0[dn0] * inv_l;
                v1 = r1[dn0] * inv_l;
                v2 = r0[dn1] * inv_l;
                v3 = r1[dn1] * inv_l;
                st_global_32_cs(o_dst + col_local0, f32x2_to_bf16x2(v0, v1));
                st_global_32_cs(o_dst + col_local1, f32x2_to_bf16x2(v2, v3));
                if (O_inv_d != nullptr) {
                    int gc0 = hq * D_FULL + col_local0;
                    int gc1 = hq * D_FULL + col_local1;
                    v0 *= O_inv_d[gc0];
                    v1 *= O_inv_d[gc0 + 1];
                    v2 *= O_inv_d[gc1];
                    v3 *= O_inv_d[gc1 + 1];
                }
            }
            attn_oquant_pack_b16_nvfp4<O_QMODE>(v0, v1, v2, v3, inv_outer, p0, p1, sf_b);
        };

        if constexpr ((N_B16 % 4) == 0) {
            constexpr int N_GRP = N_B16 / 4;
            #pragma unroll
            for (int grp = 0; grp < N_GRP; ++grp) {
                uint32_t sf_pack = 0u;
                uint8_t sb;
                int b16_0 = b16_base + grp * 4;
                if constexpr (N_DN >= 32) {
                    uint32_t p0, p1, p2, p3;
                    load_store_b16(grp * 4 + 0, p0, p1, sb);
                    sf_pack |= static_cast<uint32_t>(sb);
                    load_store_b16(grp * 4 + 1, p2, p3, sb);
                    sf_pack |= static_cast<uint32_t>(sb) << 8;
                    if (lt == 0) {
                        st_global_128_na_hint(oq_row + b16_0 * 8, p0, p1, p2, p3, pol_el);
                    }
                    load_store_b16(grp * 4 + 2, p0, p1, sb);
                    sf_pack |= static_cast<uint32_t>(sb) << 16;
                    load_store_b16(grp * 4 + 3, p2, p3, sb);
                    sf_pack |= static_cast<uint32_t>(sb) << 24;
                    if (lt == 0) {
                        st_global_128_na_hint(oq_row + (b16_0 + 2) * 8, p0, p1, p2, p3, pol_el);
                        int k_tile = b16_0 >> 3;
                        int half_k = (b16_0 >> 2) & 1;
                        int64_t tidx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
                        st_global_32_na_hint(O_sf + (tidx * tm_o + row_in_t) * 8 + half_k * 4, sf_pack, pol_el);
                    }
                } else {
                    u32x8 qv;
                    load_store_b16(grp * 4 + 0, qv.x0, qv.x1, sb);
                    sf_pack |= static_cast<uint32_t>(sb);
                    load_store_b16(grp * 4 + 1, qv.x2, qv.x3, sb);
                    sf_pack |= static_cast<uint32_t>(sb) << 8;
                    load_store_b16(grp * 4 + 2, qv.x4, qv.x5, sb);
                    sf_pack |= static_cast<uint32_t>(sb) << 16;
                    load_store_b16(grp * 4 + 3, qv.x6, qv.x7, sb);
                    sf_pack |= static_cast<uint32_t>(sb) << 24;
                    if (lt == 0) {
                        st_global_256_na_ell2(oq_row + b16_0 * 8, qv);
                        int k_tile = b16_0 >> 3;
                        int half_k = (b16_0 >> 2) & 1;
                        int64_t tidx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
                        st_global_32_na_hint(O_sf + (tidx * tm_o + row_in_t) * 8 + half_k * 4, sf_pack, pol_el);
                    }
                }
            }
        } else {
            // D_FULL == 96: N_B16 == 6 -> 3 aligned 16B pairs (race-free 2B O_sf stores across heads)
            constexpr int N_PAIR = N_B16 / 2;
            #pragma unroll
            for (int pr = 0; pr < N_PAIR; ++pr) {
                uint32_t p0, p1, p2, p3;
                uint8_t s0, s1;
                load_store_b16(pr * 2 + 0, p0, p1, s0);
                load_store_b16(pr * 2 + 1, p2, p3, s1);
                if (lt == 0) {
                    int b16_0 = b16_base + pr * 2;
                    st_global_128_na_hint(oq_row + b16_0 * 8, p0, p1, p2, p3, pol_el);
                    uint16_t sf16 = static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8);
                    int k_tile = b16_0 >> 3;
                    int sub_b = b16_0 & 7;
                    int64_t tidx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
                    *reinterpret_cast<uint16_t*>(O_sf + (tidx * tm_o + row_in_t) * 8 + sub_b) = sf16;
                }
            }
        }

        if (hq == H_q - 1 && wd == (WARP_D - 1) && lt == 0 && H_q * D_FULL < K_pad_o) {
            int b16_start = (H_q * D_FULL) >> 4;
            int b16_end = K_pad_o >> 4;
            for (int b16 = b16_start; b16 < b16_end; b16 += 2) {
                st_global_128_na_hint(oq_row + b16 * 8, 0u, 0u, 0u, 0u, pol_el);
                int k_tile = b16 >> 3;
                int sub_b = b16 & 7;
                int64_t tidx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
                *reinterpret_cast<uint16_t*>(O_sf + (tidx * tm_o + row_in_t) * 8 + sub_b) = 0u;
            }
        }
    } else if constexpr (O_QMODE == 2) {
        int num_kt = K_pad_o >> 6;
        int b32_base = head_col0 >> 5;
        uint8_t* oq_row = O_q + static_cast<int64_t>(row) * K_pad_o;
        constexpr int N_B32 = D_LOCAL / 32;

        auto emit_b32 = [&](int b32_i, uint8_t& sf_b) {
            float f[8];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                int dn = b32_i * 4 + q;
                int col_local = dv_off + dn * 8 + lt * 2;
                float v0 = row_valid ? (r0[dn] * inv_l) : 0.0f;
                float v1 = row_valid ? (r1[dn] * inv_l) : 0.0f;
                if (row_valid && col_local + 1 < D_v) {
                    st_global_32_cs(o_dst + col_local, f32x2_to_bf16x2(v0, v1));
                }
                f[q * 2] = v0;
                f[q * 2 + 1] = v1;
            }
            float am = attn_quad_max_f32(attn_amax8_f32(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]));
            float inv_sf = 0.0f;
            sf_b = encode_ue8m0_rp(am * (1.0f / 448.0f), inv_sf);
            uint32_t w[8];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t e2 = static_cast<uint32_t>(quant_f32x2_to_e4m3x2(f[q * 2] * inv_sf, f[q * 2 + 1] * inv_sf));
                uint32_t e01 = e2 | (__shfl_xor_sync(0xffffffffu, e2, 1) << 16);
                uint32_t e23 = __shfl_xor_sync(0xffffffffu, e01, 2);
                w[q * 2 + 0] = e01;
                w[q * 2 + 1] = e23;
            }
            if (lt == 0) {
                u32x8 qv{w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]};
                st_global_256_na_ell2(oq_row + head_col0 + b32_i * 32, qv);
            }
        };

        if constexpr ((N_B32 % 2) == 0) {
            constexpr int N_GRP = N_B32 / 2;
            #pragma unroll
            for (int grp = 0; grp < N_GRP; ++grp) {
                uint8_t s0, s1;
                emit_b32(grp * 2 + 0, s0);
                emit_b32(grp * 2 + 1, s1);
                if (lt == 0) {
                    int b32_0 = b32_base + grp * 2;
                    int k_tile = b32_0 >> 1;
                    int64_t tidx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
                    uint32_t sf_pack = static_cast<uint32_t>(s0) | (static_cast<uint32_t>(s1) << 8);
                    st_global_32_na_hint(O_sf + (tidx * tm_o + row_in_t) * 4, sf_pack, pol_el);
                }
            }
        } else {
            // D_FULL == 96: N_B32 == 3 -> race-free 1B O_sf stores across heads
            #pragma unroll
            for (int b32_i = 0; b32_i < N_B32; ++b32_i) {
                uint8_t s0;
                emit_b32(b32_i, s0);
                if (lt == 0) {
                    int b32 = b32_base + b32_i;
                    int k_tile = b32 >> 1;
                    int64_t tidx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
                    O_sf[(tidx * tm_o + row_in_t) * 4 + (b32 & 1)] = s0;
                }
            }
        }

        if (hq == H_q - 1 && wd == (WARP_D - 1) && lt == 0 && H_q * D_FULL < K_pad_o) {
            u32x8 z8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            int b32_start = (H_q * D_FULL) >> 5;
            int b32_end = K_pad_o >> 5;
            for (int b32 = b32_start; b32 < b32_end; ++b32) {
                st_global_256_na_ell2(oq_row + b32 * 32, z8);
                int k_tile = b32 >> 1;
                int64_t tidx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
                O_sf[(tidx * tm_o + row_in_t) * 4 + (b32 & 1)] = 0u;
            }
        }
    }
}

template <int D_FULL, int N_DN, int WARP_D, bool USE_QAT_RES, int O_QMODE>
__device__ __forceinline__ void nvfp4_fwd_store_epilogue_oquant(
    const float (&o_acc)[4][N_DN],
    float m_hi, float m_lo, float l_hi, float l_lo, float lp4_hi, float lp4_lo,
    __nv_bfloat16* __restrict__ O_out, float* __restrict__ LSE_log2,
    int r_hi, int r_lo, int T, int hq, int H_q, int dv_off, int D_v,
    int wd, int lt,
    uint8_t* __restrict__ O_q, uint8_t* __restrict__ O_sf,
    const float* __restrict__ O_sp, const float* __restrict__ O_inv_d,
    int K_pad_o, int tm_o
) {
    if constexpr (O_QMODE == 0) {
        float inv_hi = 0.0f;
        float inv_lo = 0.0f;
        nvfp4_fwd_store_epilogue<N_DN, USE_QAT_RES>(
            o_acc, m_hi, m_lo, l_hi, l_lo, lp4_hi, lp4_lo,
            O_out, LSE_log2, r_hi, r_lo, T, hq, H_q, dv_off, D_v, wd, lt, inv_hi, inv_lo
        );
    } else {
        l_hi = attn_quad_sum_f32(l_hi);
        l_lo = attn_quad_sum_f32(l_lo);
        float denom_hi = USE_QAT_RES ? attn_quad_sum_f32(lp4_hi) : l_hi;
        float denom_lo = USE_QAT_RES ? attn_quad_sum_f32(lp4_lo) : l_lo;
        float inv_hi = (denom_hi > 1e-20f) ? (ATTN_PRESCALE_INV * attn_rcp_f32(denom_hi)) : 0.0f;
        float inv_lo = (denom_lo > 1e-20f) ? (ATTN_PRESCALE_INV * attn_rcp_f32(denom_lo)) : 0.0f;
        if (LSE_log2 != nullptr && wd == 0 && lt == 0) {
            if (r_hi < T) {
                float v_hi = (l_hi > 1e-20f) ? (m_hi + attn_lg2_f32(l_hi)) : 1e30f;
                st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(r_hi) * H_q + hq, v_hi);
            }
            if (r_lo < T) {
                float v_lo = (l_lo > 1e-20f) ? (m_lo + attn_lg2_f32(l_lo)) : 1e30f;
                st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(r_lo) * H_q + hq, v_lo);
            }
        }
        attn_emit_o_and_quant_row<D_FULL, N_DN, WARP_D, O_QMODE>(
            o_acc[0], o_acc[1], inv_hi, r_hi, T, hq, H_q, dv_off, D_v, wd,
            O_out, O_q, O_sf, O_sp, O_inv_d, K_pad_o, tm_o, lt
        );
        attn_emit_o_and_quant_row<D_FULL, N_DN, WARP_D, O_QMODE>(
            o_acc[2], o_acc[3], inv_lo, r_lo, T, hq, H_q, dv_off, D_v, wd,
            O_out, O_q, O_sf, O_sp, O_inv_d, K_pad_o, tm_o, lt
        );
    }
}
