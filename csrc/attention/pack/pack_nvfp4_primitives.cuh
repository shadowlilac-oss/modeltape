#pragma once
// Canonical SM121A NVFP4 / SP4 Attention Packer Primitives.
// Shared across pack_nvfp4_{d128,mla192,d256,d512}.cu with zero code duplication:
//   - Hoisted-alignment 256-bit / 128-bit EF+EFL2 / scalar BF16x16 loads
//   - Zero-pad XOR-swizzled SMEM store/load + hardware LDSM.16.MT88 64x8 transpose
//   - PTX 8.8 256-bit STG.E.NA.{ELL2,EFL2}.256 + warp-packed u32 scale stores
//   - 1-barrier per-tile UE8M0 dO exponent reduction, CTA-reduced REDG d_sink
//   - Shared attn_pack_do_fast_impl (used by d64/d96/d128 and mla192 split64)

#include "attention/attn_common.cuh"

template <bool USE_128B = false>
__device__ __forceinline__ u32x8 attn_ld_bf16x16_guarded(
    const __nv_bfloat16* rp, int c0, int D_in
) {
    u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (c0 + 16 <= D_in) {
        uintptr_t addr = reinterpret_cast<uintptr_t>(rp);
        if ((addr & 31u) == 0u) {
            if constexpr (USE_128B) return ld_global_256_ef_efl2_128b(rp);
            else return ld_global_256_ef_efl2(rp);
        }
        if ((addr & 15u) == 0u) {
            uint4 v0 = *reinterpret_cast<const uint4*>(rp);
            uint4 v1 = *reinterpret_cast<const uint4*>(rp + 8);
            return {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        }
        if ((addr & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(rp);
            return {p32[0], p32[1], p32[2], p32[3], p32[4], p32[5], p32[6], p32[7]};
        }
    }
    if (c0 < D_in) {
        uint32_t u[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint16_t lo = (c0 + 2 * i < D_in)     ? __bfloat16_as_ushort(rp[2 * i])     : 0u;
            uint16_t hi = (c0 + 2 * i + 1 < D_in) ? __bfloat16_as_ushort(rp[2 * i + 1]) : 0u;
            u[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
        }
        return {u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]};
    }
    return v;
}

template <bool USE_128B = false>
__device__ __forceinline__ u32x8 attn_ld_bf16x16(
    const __nv_bfloat16* rp, int c0, int D_in, bool fast_aligned
) {
    if (fast_aligned) {
        if constexpr (USE_128B) return ld_global_256_ef_efl2_128b(rp);
        else return ld_global_256_ef_efl2(rp);
    }
    return attn_ld_bf16x16_guarded<USE_128B>(rp, c0, D_in);
}

__device__ __forceinline__ void attn_st_smem_bf16x16_swz(uint16_t* s_buf, int idx0, u32x8 v) {
    *reinterpret_cast<uint4*>(&s_buf[idx0])     = make_uint4(v.x0, v.x1, v.x2, v.x3);
    *reinterpret_cast<uint4*>(&s_buf[idx0 ^ 8]) = make_uint4(v.x4, v.x5, v.x6, v.x7);
}

__device__ __forceinline__ u32x8 attn_ld_smem_bf16x16_swz(const uint16_t* s_buf, int idx0) {
    uint4 a = *reinterpret_cast<const uint4*>(&s_buf[idx0]);
    uint4 b = *reinterpret_cast<const uint4*>(&s_buf[idx0 ^ 8]);
    return {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
}

__device__ __forceinline__ int attn_swz_bf16_32_idx(int r, int c) {
    return r * 32 + (c ^ (((r >> 1) & 3) << 3));
}

__device__ __forceinline__ u32x8 attn_scale_bf16x16(u32x8 v, uint32_t g_bf2) {
    return {
        ptx_mul_bf16x2(v.x0, g_bf2), ptx_mul_bf16x2(v.x1, g_bf2),
        ptx_mul_bf16x2(v.x2, g_bf2), ptx_mul_bf16x2(v.x3, g_bf2),
        ptx_mul_bf16x2(v.x4, g_bf2), ptx_mul_bf16x2(v.x5, g_bf2),
        ptx_mul_bf16x2(v.x6, g_bf2), ptx_mul_bf16x2(v.x7, g_bf2)
    };
}

__device__ __forceinline__ uint2 attn_quant_bf16x16_nvfp4(u32x8 v, uint8_t& sf_out) {
    uint32_t sfb;
    float inv_s;
    ue4m3_scale_from_amax(ptx_bf16x16_absmax_f32(v), sfb, inv_s);
    uint32_t ib2 = f32x2_to_bf16x2(inv_s, inv_s);
    sf_out = static_cast<uint8_t>(sfb);
    return make_uint2(
        ptx_cvt_bf16x8_scaled_to_e2m1x8(v.x0, v.x1, v.x2, v.x3, ib2),
        ptx_cvt_bf16x8_scaled_to_e2m1x8(v.x4, v.x5, v.x6, v.x7, ib2)
    );
}

__device__ __forceinline__ uint2 attn_quant_bf16x16_nvfp4_dec(
    u32x8 v, uint8_t& sf_out, float& dec_sf_out
) {
    float inv_s;
    sf_out = ptx_encode_ue4m3_full(ptx_bf16x16_absmax_f32(v) * (1.0f / 6.0f), dec_sf_out, inv_s);
    uint32_t ib2 = f32x2_to_bf16x2(inv_s, inv_s);
    return make_uint2(
        ptx_cvt_bf16x8_scaled_to_e2m1x8(v.x0, v.x1, v.x2, v.x3, ib2),
        ptx_cvt_bf16x8_scaled_to_e2m1x8(v.x4, v.x5, v.x6, v.x7, ib2)
    );
}

__device__ __forceinline__ float attn_dot_e2m1x16_bf16x16_dec(uint2 pk, u32x8 ov, float dec_sf) {
    float d0 = ptx_dot_e2m1x8_bf16x8_f32(pk.x, ov.x0, ov.x1, ov.x2, ov.x3);
    float d1 = ptx_dot_e2m1x8_bf16x8_f32(pk.y, ov.x4, ov.x5, ov.x6, ov.x7);
    return (d0 + d1) * dec_sf;
}

__device__ __forceinline__ float attn_bf16x16_dot_f32(u32x8 a, u32x8 b) {
    float dot = 0.0f;
    dot = ptx_bf16x2_dot_acc_f32(a.x0, b.x0, dot);
    dot = ptx_bf16x2_dot_acc_f32(a.x1, b.x1, dot);
    dot = ptx_bf16x2_dot_acc_f32(a.x2, b.x2, dot);
    dot = ptx_bf16x2_dot_acc_f32(a.x3, b.x3, dot);
    dot = ptx_bf16x2_dot_acc_f32(a.x4, b.x4, dot);
    dot = ptx_bf16x2_dot_acc_f32(a.x5, b.x5, dot);
    dot = ptx_bf16x2_dot_acc_f32(a.x6, b.x6, dot);
    dot = ptx_bf16x2_dot_acc_f32(a.x7, b.x7, dot);
    return dot;
}

// Warp-gathered PTX 8.8 256-bit STG.E.NA.{ELL2,EFL2}.256 + u32 scale store (4 lanes -> 32B).
template <bool EVICT_LAST>
__device__ __forceinline__ void attn_st_nvfp4_quad256(
    uint8_t* dst_32b, uint8_t* sf_4b, uint2 pk, uint8_t sfb, int lane, int swap_pair
) {
    int base = lane & ~3;
    int s0_l = base | (0 ^ swap_pair);
    int s1_l = base | (1 ^ swap_pair);
    int s2_l = base | (2 ^ swap_pair);
    int s3_l = base | (3 ^ swap_pair);
    uint32_t x0 = __shfl_sync(0xffffffffu, pk.x, s0_l);
    uint32_t x1 = __shfl_sync(0xffffffffu, pk.y, s0_l);
    uint32_t x2 = __shfl_sync(0xffffffffu, pk.x, s1_l);
    uint32_t x3 = __shfl_sync(0xffffffffu, pk.y, s1_l);
    uint32_t x4 = __shfl_sync(0xffffffffu, pk.x, s2_l);
    uint32_t x5 = __shfl_sync(0xffffffffu, pk.y, s2_l);
    uint32_t x6 = __shfl_sync(0xffffffffu, pk.x, s3_l);
    uint32_t x7 = __shfl_sync(0xffffffffu, pk.y, s3_l);
    uint32_t sf0 = static_cast<uint32_t>(sfb);
    uint32_t sf1 = __shfl_sync(0xffffffffu, sf0, base | 1);
    uint32_t sf2 = __shfl_sync(0xffffffffu, sf0, base | 2);
    uint32_t sf3 = __shfl_sync(0xffffffffu, sf0, base | 3);
    if ((lane & 3) == 0) {
        u32x8 out = {x0, x1, x2, x3, x4, x5, x6, x7};
        if constexpr (EVICT_LAST) st_global_256_na_ell2(dst_32b, out);
        else st_global_256_na_efl2(dst_32b, out);
        if (sf_4b != nullptr) {
            *reinterpret_cast<uint32_t*>(sf_4b) = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
        }
    }
}

template <bool EVICT_LAST>
__device__ __forceinline__ void attn_st_nvfp4_quad256_sp4(
    uint8_t* dst_32b, uint8_t* sf_2b, uint2 pk, uint8_t sfb, int lane, int swap_pair
) {
    int base = lane & ~3;
    uint32_t sf0 = static_cast<uint32_t>(sfb);
    uint32_t sf2 = __shfl_sync(0xffffffffu, sf0, base | 2);
    attn_st_nvfp4_quad256<EVICT_LAST>(dst_32b, nullptr, pk, sfb, lane, swap_pair);
    if ((lane & 3) == 0) {
        *reinterpret_cast<uint16_t*>(sf_2b) = static_cast<uint16_t>(sf0 | (sf2 << 8));
    }
}

// 2-lane 128-bit FP4 + 32-bit zero-padded scale store (for d96 tail db in {4, 5}).
template <bool EVICT_LAST>
__device__ __forceinline__ void attn_st_nvfp4_pair128_pad(
    uint8_t* dst_16b, uint8_t* sf_4b, uint2 pk, uint8_t sfb, int lane
) {
    int peer = lane ^ 1;
    uint32_t x2 = __shfl_sync(0xffffffffu, pk.x, peer);
    uint32_t x3 = __shfl_sync(0xffffffffu, pk.y, peer);
    uint32_t sf0 = static_cast<uint32_t>(sfb);
    uint32_t sf1 = __shfl_sync(0xffffffffu, sf0, peer);
    if ((lane & 1) == 0) {
        uint64_t pol = EVICT_LAST ? ptx_createpolicy_l2_evict_last() : ptx_createpolicy_l2_evict_first();
        st_global_128_na_hint(dst_16b, pk.x, pk.y, x2, x3, pol);
        *reinterpret_cast<uint32_t*>(sf_4b) = sf0 | (sf1 << 8);
    }
}

// Hardware LDSM.16.MT88 64x8 transpose from zero-pad XOR-swizzled SMEM (0 bank conflicts).
template <bool TRANS_SP4, bool STRIDE_32 = false>
__device__ __forceinline__ u32x8 attn_ldsm_transpose_64x8(
    const uint16_t* s_strip, int r_base, int c_base, int lane
) {
    int r0 = r_base + lane;
    int r1 = r_base + 32 + lane;
    int off0, off1;
    if constexpr (STRIDE_32) {
        off0 = r0 * 32 + (c_base ^ (((r0 >> 1) & 3) << 3));
        off1 = r1 * 32 + (c_base ^ (((r1 >> 1) & 3) << 3));
    } else {
        off0 = r0 * 64 + (c_base ^ ((r0 & 7) << 3));
        off1 = r1 * 64 + (c_base ^ ((r1 & 7) << 3));
    }
    uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
    ptx_ldmatrix_x4_trans_saddr(a0, a1, a2, a3, ptx_smem_u32(&s_strip[off0]));
    ptx_ldmatrix_x4_trans_saddr(b0, b1, b2, b3, ptx_smem_u32(&s_strip[off1]));
    if constexpr (TRANS_SP4) {
        return {a0, a2, b0, b2, a1, a3, b1, b3};
    }
    int p = lane & 3;
    auto quad_xpose4 = [p](
        uint32_t u0, uint32_t u1, uint32_t u2, uint32_t u3,
        uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3
    ) {
        bool p0 = (p & 1) != 0;
        uint32_t s0 = p0 ? u0 : u1;
        uint32_t s1 = p0 ? u2 : u3;
        uint32_t k0 = p0 ? u1 : u0;
        uint32_t k1 = p0 ? u3 : u2;
        uint32_t r_0 = __shfl_xor_sync(0xffffffffu, s0, 1);
        uint32_t r_1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        uint32_t t0 = p0 ? r_0 : k0;
        uint32_t t1 = p0 ? k0 : r_0;
        uint32_t t2 = p0 ? r_1 : k1;
        uint32_t t3 = p0 ? k1 : r_1;
        bool p1 = (p & 2) != 0;
        uint32_t q0 = p1 ? t0 : t2;
        uint32_t q1 = p1 ? t1 : t3;
        uint32_t m0 = p1 ? t2 : t0;
        uint32_t m1 = p1 ? t3 : t1;
        uint32_t w0 = __shfl_xor_sync(0xffffffffu, q0, 2);
        uint32_t w1 = __shfl_xor_sync(0xffffffffu, q1, 2);
        o0 = p1 ? w0 : m0;
        o1 = p1 ? w1 : m1;
        o2 = p1 ? m0 : w0;
        o3 = p1 ? m1 : w1;
    };
    u32x8 v;
    quad_xpose4(a0, a2, b0, b2, v.x0, v.x1, v.x2, v.x3);
    quad_xpose4(a1, a3, b1, b3, v.x4, v.x5, v.x6, v.x7);
    return v;
}

template <bool TRANS_SP4, bool EVICT_LAST, bool APPLY_SCALE, int OUT_ROW_B, bool STRIDE_32 = false>
__device__ __forceinline__ void attn_quant_transpose_64x8(
    const uint16_t* s_strip, int r_base, int c_base, int d_glob, int half,
    uint8_t* t_fp4_tile, uint8_t* sf_t_tile, uint32_t g_bf2, int lane
) {
    u32x8 v = attn_ldsm_transpose_64x8<TRANS_SP4, STRIDE_32>(s_strip, r_base, c_base, lane);
    if constexpr (APPLY_SCALE) {
        v = attn_scale_bf16x16(v, g_bf2);
    }
    uint8_t sfb;
    uint2 pk;
    if constexpr (TRANS_SP4) {
        float am = pair_reduce_max(ptx_bf16x16_absmax_f32(v));
        uint32_t sfb_u = 0u;
        uint32_t ib2 = 0u;
        if ((lane & 1) == 0) {
            float inv_s;
            ue4m3_scale_from_amax(am, sfb_u, inv_s);
            ib2 = f32x2_to_bf16x2(inv_s, inv_s);
        }
        sfb_u = __shfl_sync(0xffffffffu, sfb_u, lane & ~1);
        ib2 = __shfl_sync(0xffffffffu, ib2, lane & ~1);
        sfb = static_cast<uint8_t>(sfb_u);
        pk = make_uint2(
            ptx_cvt_bf16x8_scaled_to_e2m1x8(v.x0, v.x1, v.x2, v.x3, ib2),
            ptx_cvt_bf16x8_scaled_to_e2m1x8(v.x4, v.x5, v.x6, v.x7, ib2)
        );
    } else {
        pk = attn_quant_bf16x16_nvfp4(v, sfb);
    }
    int d = d_glob + (lane >> 2);
    if constexpr (OUT_ROW_B == 32) {
        int swap_pair = ((d >> 2) & 1) << 1;
        attn_st_nvfp4_quad256<EVICT_LAST>(t_fp4_tile + d * 32, sf_t_tile + d * 4, pk, sfb, lane, swap_pair);
    } else {
        int sw = (d >> 1) & 3;
        int chunk32 = half ^ (sw >> 1);
        int swap_pair = (sw & 1) << 1;
        uint8_t* dst = t_fp4_tile + d * 64 + chunk32 * 32;
        if constexpr (TRANS_SP4) {
            attn_st_nvfp4_quad256_sp4<EVICT_LAST>(dst, sf_t_tile + d * 4 + half * 2, pk, sfb, lane, swap_pair);
        } else {
            attn_st_nvfp4_quad256<EVICT_LAST>(dst, sf_t_tile + d * 8 + half * 4, pk, sfb, lane, swap_pair);
        }
    }
}

// 1-barrier CTA amax reduction -> all-warp redux.sync.max.u32 -> local g_bf2 / inv_g.
__device__ __forceinline__ void attn_do_tile_exp_reduce_1bar(
    float local_am, int tid, int64_t tile_id,
    uint8_t* do_exp_tile, uint32_t s_w[8],
    uint32_t& g_bf2_out, float& inv_g_out
) {
    int wid = tid >> 5;
    int lane = tid & 31;
    uint32_t u = ptx_redux_max_u32(__float_as_uint(local_am) & 0x7fffffffu);
    if (lane == 0) s_w[wid] = u;
    __syncthreads();
    uint32_t w = (lane < 8) ? s_w[lane] : 0u;
    float tile_am = __uint_as_float(ptx_redux_max_u32(w));
    if (tile_am > 1e-30f) {
        uint8_t eb = ptx_ue8m0_rp_from_f32(tile_am * (1.0f / 6.0f));
        if (eb < 2u) eb = 2u;
        if (eb > 253u) eb = 253u;
        if (tid == 0) do_exp_tile[tile_id] = eb;
        uint32_t g_h = ((254u - static_cast<uint32_t>(eb)) << 7) & 0xffffu;
        g_bf2_out = g_h | (g_h << 16);
        inv_g_out = __uint_as_float(static_cast<uint32_t>(eb) << 23);
    } else {
        if (tid == 0) do_exp_tile[tile_id] = 0u;
        g_bf2_out = 0u;
        inv_g_out = 0.0f;
    }
}

__device__ __forceinline__ void attn_dsink_cta_reduce(
    float dsink_acc, int tid, int h, float* d_sink_f32, float s_dsink[8]
) {
    float ws = warp_reduce_sum(dsink_acc);
    int wid = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) s_dsink[wid] = ws;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_dsink[lane] : 0.0f;
        v = warp_reduce_sum(v);
        if (lane == 0 && v != 0.0f) {
            red_global_add_f32_noftz_hint(&d_sink_f32[h], v, ptx_createpolicy_l2_evict_last());
        }
    }
}

__device__ __forceinline__ void attn_write_ld_dsink_row(
    int r, int tok_len, int tok0, int T_pad, int h, int H_q,
    float dot, float dsink_term,
    const float* LSE_log2, const __nv_bfloat16* sink,
    float2* LD_ht, float* d_sink_f32, float sv_log2, float& dsink_acc
) {
    int t_glob = tok0 + r;
    if (r < tok_len) {
        float lse_v = __ldg(&LSE_log2[static_cast<int64_t>(t_glob) * H_q + h]);
        st_global_64_na_el(
            &LD_ht[static_cast<int64_t>(h) * T_pad + t_glob],
            make_uint2(__float_as_uint(lse_v), __float_as_uint(dot))
        );
        if (sink != nullptr && d_sink_f32 != nullptr) {
            dsink_acc -= fast_ex2_f32(sv_log2 - lse_v) * dsink_term;
        }
    } else if (t_glob < T_pad) {
        st_global_64_na_el(
            &LD_ht[static_cast<int64_t>(h) * T_pad + t_glob],
            make_uint2(__float_as_uint(1e30f), 0u)
        );
    }
}

// ============================================================================
// Shared SM121A Fused dO+Delta+dSink Packer (d64 / d96 / d128 & MLA192 split64)
// Grid: (H_q, n_tiles, 1), Block: (256, 1, 1), SMEM: 128 * D_PAD * 2 B (0-pad XOR)
// ============================================================================
template <int D_PAD, bool TRANS_SP4, bool SPLIT_T64 = false>
__device__ __forceinline__ void attn_pack_do_fast_impl(
    const __nv_bfloat16* __restrict__ dO_src, const __nv_bfloat16* __restrict__ O_in,
    const float* __restrict__ LSE_log2, const __nv_bfloat16* __restrict__ sink,
    uint8_t* __restrict__ dO_fp4, uint8_t* __restrict__ SFdO,
    uint8_t* __restrict__ dOT_fp4, uint8_t* __restrict__ SFdOT,
    float2* __restrict__ LD_ht, float* __restrict__ d_sink_f32, uint8_t* __restrict__ do_exp_tile,
    int T, int T_pad, int H_q, int D_v
) {
    constexpr int TILE_R = 128;
    constexpr int ROW_B = D_PAD / 2;
    constexpr int N_BLK16 = D_PAD / 16;
    constexpr int SF_STR = (D_PAD == 64) ? 4 : 8;
    constexpr int SFT_STR = TRANS_SP4 ? 4 : 8;
    extern __shared__ __align__(16) uint16_t s_buf[];
    __shared__ uint32_t s_w[8];
    __shared__ float s_dsink[8];

    int h = static_cast<int>(blockIdx.x);
    int tile = static_cast<int>(blockIdx.y);
    int n_tiles = static_cast<int>(gridDim.y);
    int tid = static_cast<int>(threadIdx.x);
    int wid = tid >> 5;
    int lane = tid & 31;
    int64_t tile_id = static_cast<int64_t>(h) * n_tiles + tile;
    int tok0 = tile * TILE_R;
    int tok_len = min(max(T - tok0, 0), TILE_R);
    bool fast_do = (D_v >= D_PAD) && ((((uintptr_t)dO_src) & 31u) == 0u) && ((D_v & 15) == 0);
    bool fast_o = (D_v >= D_PAD) && ((((uintptr_t)O_in) & 31u) == 0u) && ((D_v & 15) == 0);
    float sv_log2 = (sink != nullptr && d_sink_f32 != nullptr) ? (__bfloat162float(sink[h]) * LOG2E_F) : 0.0f;
    float local_am = 0.0f;
    ptx_pdl_wait();

    // Pass 1: 2-deep SWP load dO -> read-only XOR-swizzled s_buf + amax
    if constexpr (N_BLK16 == 6) {
        int r_w = wid * 16;
        int db_a = lane & 3;
        int r_a0 = r_w + (lane >> 2);
        int r_a1 = r_a0 + 8;
        int r_b = r_w + (lane >> 1);
        int db_b = lane & 1;
        u32x8 v0 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        u32x8 v1 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        u32x8 v2 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (r_a0 < tok_len) {
            v0 = attn_ld_bf16x16(dO_src + (static_cast<int64_t>(tok0 + r_a0) * H_q + h) * D_v + db_a * 16, db_a * 16, D_v, fast_do);
        }
        if (r_a1 < tok_len) {
            v1 = attn_ld_bf16x16(dO_src + (static_cast<int64_t>(tok0 + r_a1) * H_q + h) * D_v + db_a * 16, db_a * 16, D_v, fast_do);
        }
        attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r_a0, db_a * 16, TILE_R), v0);
        if (r_a0 < tok_len) local_am = fmaxf(local_am, ptx_bf16x16_absmax_f32(v0));
        if (r_b < tok_len) {
            v2 = attn_ld_bf16x16(dO_src + (static_cast<int64_t>(tok0 + r_b) * H_q + h) * D_v + 64 + db_b * 16, 64 + db_b * 16, D_v, fast_do);
        }
        attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r_a1, db_a * 16, TILE_R), v1);
        if (r_a1 < tok_len) local_am = fmaxf(local_am, ptx_bf16x16_absmax_f32(v1));
        attn_st_smem_bf16x16_swz(&s_buf[TILE_R * 64], attn_swz_bf16_32_idx(r_b, db_b * 16), v2);
        if (r_b < tok_len) local_am = fmaxf(local_am, ptx_bf16x16_absmax_f32(v2));
    } else {
        constexpr int N_IT = (TILE_R * N_BLK16) / 256;
        auto load_do_it = [&](int it) -> u32x8 {
            int idx = it * 256 + tid;
            int r = (N_BLK16 == 4) ? (idx >> 2) : (idx >> 3);
            int c0 = ((N_BLK16 == 4) ? (idx & 3) : (idx & 7)) * 16;
            u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (r < tok_len) {
                v = attn_ld_bf16x16(dO_src + (static_cast<int64_t>(tok0 + r) * H_q + h) * D_v + c0, c0, D_v, fast_do);
            }
            return v;
        };
        u32x8 v_cur = load_do_it(0);
        #pragma unroll
        for (int it = 0; it < N_IT; ++it) {
            u32x8 v_nxt;
            if (it + 1 < N_IT) v_nxt = load_do_it(it + 1);
            int idx = it * 256 + tid;
            int r = (N_BLK16 == 4) ? (idx >> 2) : (idx >> 3);
            int c0 = ((N_BLK16 == 4) ? (idx & 3) : (idx & 7)) * 16;
            attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c0, TILE_R), v_cur);
            if (r < tok_len) local_am = fmaxf(local_am, ptx_bf16x16_absmax_f32(v_cur));
            if (it + 1 < N_IT) v_cur = v_nxt;
        }
    }

    uint32_t g_bf2 = 0u;
    float inv_g = 0.0f;
    attn_do_tile_exp_reduce_1bar(local_am, tid, tile_id, do_exp_tile, s_w, g_bf2, inv_g);
    float dsink_acc = 0.0f;
    uint8_t* do_tile = dO_fp4 + tile_id * (TILE_R * ROW_B);

    // Pass 2: Hoist O_in loads above dO quant/STG.256 (s_buf stays read-only -> 0 extra barriers!)
    if constexpr (N_BLK16 == 6) {
        int r_w = wid * 16;
        int db_a = lane & 3;
        int r_a0 = r_w + (lane >> 2);
        int r_a1 = r_a0 + 8;
        int r_b = r_w + (lane >> 1);
        int db_b = lane & 1;
        u32x8 ov0 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        u32x8 ov1 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        u32x8 ov2 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (r_a0 < tok_len) {
            ov0 = attn_ld_bf16x16(O_in + (static_cast<int64_t>(tok0 + r_a0) * H_q + h) * D_v + db_a * 16, db_a * 16, D_v, fast_o);
        }
        uint8_t sfb0, sfb1, sfb2;
        float dec0, dec1, dec2;
        u32x8 d0 = attn_scale_bf16x16(attn_ld_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r_a0, db_a * 16, TILE_R)), g_bf2);
        uint2 pk0 = attn_quant_bf16x16_nvfp4_dec(d0, sfb0, dec0);
        if (r_a1 < tok_len) {
            ov1 = attn_ld_bf16x16(O_in + (static_cast<int64_t>(tok0 + r_a1) * H_q + h) * D_v + db_a * 16, db_a * 16, D_v, fast_o);
        }
        attn_st_nvfp4_quad256<true>(
            do_tile + r_a0 * 32, &SFdO[(tile_id * TILE_R + r_a0) * SF_STR], pk0, sfb0, lane, ((r_a0 >> 2) & 1) << 1
        );
        float dot_a0 = (r_a0 < tok_len) ? attn_dot_e2m1x16_bf16x16_dec(pk0, ov0, dec0) : 0.0f;
        dot_a0 = quad_reduce_sum(dot_a0);

        u32x8 d1 = attn_scale_bf16x16(attn_ld_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r_a1, db_a * 16, TILE_R)), g_bf2);
        uint2 pk1 = attn_quant_bf16x16_nvfp4_dec(d1, sfb1, dec1);
        if (r_b < tok_len) {
            ov2 = attn_ld_bf16x16(O_in + (static_cast<int64_t>(tok0 + r_b) * H_q + h) * D_v + 64 + db_b * 16, 64 + db_b * 16, D_v, fast_o);
        }
        attn_st_nvfp4_quad256<true>(
            do_tile + r_a1 * 32, &SFdO[(tile_id * TILE_R + r_a1) * SF_STR], pk1, sfb1, lane, ((r_a1 >> 2) & 1) << 1
        );
        float dot_a1 = (r_a1 < tok_len) ? attn_dot_e2m1x16_bf16x16_dec(pk1, ov1, dec1) : 0.0f;
        dot_a1 = quad_reduce_sum(dot_a1);

        u32x8 d2 = attn_scale_bf16x16(attn_ld_smem_bf16x16_swz(&s_buf[TILE_R * 64], attn_swz_bf16_32_idx(r_b, db_b * 16)), g_bf2);
        uint2 pk2 = attn_quant_bf16x16_nvfp4_dec(d2, sfb2, dec2);
        attn_st_nvfp4_pair128_pad<true>(
            do_tile + TILE_R * 32 + r_b * 16, &SFdO[(tile_id * TILE_R + r_b) * SF_STR + 4], pk2, sfb2, lane
        );
        float dot_b = (r_b < tok_len) ? attn_dot_e2m1x16_bf16x16_dec(pk2, ov2, dec2) : 0.0f;
        dot_b = pair_reduce_sum(dot_b);
        int r_in = lane >> 1;
        float da0 = __shfl_sync(0xffffffffu, dot_a0, (r_in & 7) * 4);
        float da1 = __shfl_sync(0xffffffffu, dot_a1, (r_in & 7) * 4);
        if (db_b == 0) {
            float dot = dot_b + ((r_in < 8) ? da0 : da1);
            attn_write_ld_dsink_row(
                r_b, tok_len, tok0, T_pad, h, H_q,
                dot, dot * inv_g, LSE_log2, sink, LD_ht, d_sink_f32, sv_log2, dsink_acc
            );
        }
    } else {
        constexpr int N_IT = (TILE_R * N_BLK16) / 256;
        auto load_o_it = [&](int it) -> u32x8 {
            int idx = it * 256 + tid;
            int r = (N_BLK16 == 4) ? (idx >> 2) : (idx >> 3);
            int c0 = ((N_BLK16 == 4) ? (idx & 3) : (idx & 7)) * 16;
            u32x8 ov = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (r < tok_len) {
                ov = attn_ld_bf16x16(O_in + (static_cast<int64_t>(tok0 + r) * H_q + h) * D_v + c0, c0, D_v, fast_o);
            }
            return ov;
        };
        u32x8 ov_cur = load_o_it(0);
        #pragma unroll
        for (int it = 0; it < N_IT; ++it) {
            int idx = it * 256 + tid;
            int r = (N_BLK16 == 4) ? (idx >> 2) : (idx >> 3);
            int db = (N_BLK16 == 4) ? (idx & 3) : (idx & 7);
            int c0 = db * 16;
            u32x8 v = attn_scale_bf16x16(attn_ld_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c0, TILE_R)), g_bf2);
            uint8_t sfb;
            float dec_sf;
            uint2 pk = attn_quant_bf16x16_nvfp4_dec(v, sfb, dec_sf);
            u32x8 ov_nxt;
            if (it + 1 < N_IT) ov_nxt = load_o_it(it + 1);
            if constexpr (ROW_B == 32) {
                attn_st_nvfp4_quad256<true>(
                    do_tile + r * 32, &SFdO[(tile_id * TILE_R + r) * SF_STR], pk, sfb, lane, ((r >> 2) & 1) << 1
                );
            } else {
                int sw = (r >> 1) & 3;
                int g = db >> 2;
                attn_st_nvfp4_quad256<true>(
                    do_tile + r * 64 + ((g ^ (sw >> 1)) * 32),
                    &SFdO[(tile_id * TILE_R + r) * SF_STR + (db & ~3)],
                    pk, sfb, lane, (sw & 1) << 1
                );
            }
            float dot = (r < tok_len) ? attn_dot_e2m1x16_bf16x16_dec(pk, ov_cur, dec_sf) : 0.0f;
            dot = quad_reduce_sum(dot);
            if constexpr (N_BLK16 == 8) {
                dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            }
            if (db == 0) {
                attn_write_ld_dsink_row(
                    r, tok_len, tok0, T_pad, h, H_q,
                    dot, dot * inv_g, LSE_log2, sink, LD_ht, d_sink_f32, sv_log2, dsink_acc
                );
            }
            if (it + 1 < N_IT) ov_cur = ov_nxt;
        }
    }

    // Pass 3: Hardware LDSM.16.MT88 transpose from read-only s_buf (0 bank conflicts, 0 extra barriers!)
    if constexpr (SPLIT_T64 && !TRANS_SP4) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int64_t half_id = tile_id * 2 + half;
            uint8_t* dot_h = dOT_fp4 + half_id * (D_PAD * 32);
            uint8_t* sf_h = SFdOT + half_id * (D_PAD * 4);
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                attn_quant_transpose_64x8<false, false, true, 32, false>(
                    &s_buf[st * (TILE_R * 64)], half * 64, wid * 8, st * 64 + wid * 8,
                    0, dot_h, sf_h, g_bf2, lane
                );
            }
        }
    } else {
        uint8_t* dot_t = dOT_fp4 + tile_id * (D_PAD * 64);
        uint8_t* sf_t = SFdOT + tile_id * (D_PAD * SFT_STR);
        if constexpr (D_PAD == 64) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                attn_quant_transpose_64x8<TRANS_SP4, false, true, 64, false>(
                    s_buf, half * 64, wid * 8, wid * 8, half, dot_t, sf_t, g_bf2, lane
                );
            }
        } else if constexpr (D_PAD == 96) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                attn_quant_transpose_64x8<TRANS_SP4, false, true, 64, false>(
                    s_buf, half * 64, wid * 8, wid * 8, half, dot_t, sf_t, g_bf2, lane
                );
            }
            int half_b = wid >> 2;
            int cb_b = (wid & 3) * 8;
            attn_quant_transpose_64x8<TRANS_SP4, false, true, 64, true>(
                &s_buf[TILE_R * 64], half_b * 64, cb_b, 64 + cb_b, half_b, dot_t, sf_t, g_bf2, lane
            );
        } else {
            #pragma unroll
            for (int st = 0; st < 2; ++st) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    attn_quant_transpose_64x8<TRANS_SP4, false, true, 64, false>(
                        &s_buf[st * (TILE_R * 64)], half * 64, wid * 8, st * 64 + wid * 8,
                        half, dot_t, sf_t, g_bf2, lane
                    );
                }
            }
        }
    }

    if (sink != nullptr && d_sink_f32 != nullptr) {
        attn_dsink_cta_reduce(dsink_acc, tid, h, d_sink_f32, s_dsink);
    }
    ptx_pdl_launch_dependents();
}

#define DEF_PACK_DO_FAST_EX(NAME, DP, SP4, ST64) \
extern "C" __global__ __launch_bounds__(256, (DP == 64) ? 4 : 3) void NAME( \
    const __nv_bfloat16* dO, const __nv_bfloat16* O, const float* lse, const __nv_bfloat16* sink, \
    uint8_t* do4, uint8_t* sfdo, uint8_t* dot4, uint8_t* sfdot, \
    float2* ld_ht, float* dsink, uint8_t* do_exp, \
    int T, int T_pad, int Hq, int Dv \
) { \
    attn_pack_do_fast_impl<DP, SP4, ST64>( \
        dO, O, lse, sink, do4, sfdo, dot4, sfdot, ld_ht, dsink, do_exp, T, T_pad, Hq, Dv \
    ); \
}

#define DEF_PACK_DO_FAST(NAME, DP, SP4) DEF_PACK_DO_FAST_EX(NAME, DP, SP4, false)
