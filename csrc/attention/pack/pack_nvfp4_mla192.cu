// SM121A Fused High-BW MLA 192/128 QKV & Split-64 dO+Delta+dSink Packers (Unified TILE_R = 128).
// - Zero-pad 3-strip 64x64 XOR SMEM (24,576 B -> 4 CTAs/SM w/ carveout=100) + LDSM.16.MT88
// - Divergence-free Q/K split: NVFP4 (512 blks, 2-deep SWP) + MXFP8 (256 blks), L2::128B on non-256B rows
// - PTX 8.8 STG.E.NA.{ELL2,EFL2}.256 + warp-packed scale stores, V-first LPT grid (grid_y, n_tiles)

#include "attention/pack/pack_nvfp4_primitives.cuh"

template <bool EMIT_BWD, bool V_ONLY = false>
__device__ __forceinline__ void attn_pack_qkv_mla192_fast_impl(
    const __nv_bfloat16* __restrict__ Q_src,
    const __nv_bfloat16* __restrict__ K_src,
    const __nv_bfloat16* __restrict__ V_src,
    uint8_t* __restrict__ Q_fp4, uint8_t* __restrict__ SFQ,
    uint8_t* __restrict__ Q_fp8, uint8_t* __restrict__ SFQ8,
    uint8_t* __restrict__ QT_fp4, uint8_t* __restrict__ SFQT,
    uint8_t* __restrict__ K_fp4, uint8_t* __restrict__ SFK,
    uint8_t* __restrict__ K_fp8, uint8_t* __restrict__ SFK8,
    uint8_t* __restrict__ KT_fp4, uint8_t* __restrict__ SFKT,
    uint8_t* __restrict__ V_fp4, uint8_t* __restrict__ SFV,
    uint8_t* __restrict__ VT_fp4, uint8_t* __restrict__ SFVT,
    int T, int H_q, int H_k, int D_k, int D_v
) {
    constexpr int TILE_R = 128;
    constexpr int HALF_R = 64;
    extern __shared__ __align__(16) uint16_t s_buf[]; // 3 strips (24 KB) or 2 strips V_ONLY (16 KB) -> 4 CTAs/SM!

    int hg = static_cast<int>(blockIdx.x);
    int tile = static_cast<int>(blockIdx.y);
    int n_tiles = static_cast<int>(gridDim.y);
    int tid = static_cast<int>(threadIdx.x);
    int wid = tid >> 5;
    int lane = tid & 31;

    // V-first LPT scheduling: hg < H_k -> V, < 2*H_k -> K, else -> Q
    bool is_v = V_ONLY ? true : (hg < H_k);
    bool is_q = V_ONLY ? false : (hg >= 2 * H_k);
    int h = V_ONLY ? hg : (is_v ? hg : (is_q ? (hg - 2 * H_k) : (hg - H_k)));
    int H_cur = is_q ? H_q : H_k;
    int D_in = is_v ? D_v : D_k;
    const __nv_bfloat16* src = is_v ? V_src : (is_q ? Q_src : K_src);

    int64_t tile_id = static_cast<int64_t>(h) * n_tiles + tile;
    int tok0 = tile * TILE_R;
    int tok_len = min(max(T - tok0, 0), TILE_R);
    bool use_128b = ((D_in & 127) != 0);
    ptx_pdl_wait();

    if constexpr (!V_ONLY) {
        if (!is_v) {
        uint8_t* r_fp4 = is_q ? Q_fp4 : K_fp4;
        uint8_t* sf_r = is_q ? SFQ : SFK;
        uint8_t* r_fp8 = is_q ? Q_fp8 : K_fp8;
        uint8_t* sf_8 = is_q ? SFQ8 : SFK8;
        uint8_t* t_fp4 = is_q ? QT_fp4 : KT_fp4;
        uint8_t* sf_t = is_q ? SFQT : SFKT;
        uint8_t* r4_tile = r_fp4 + tile_id * (TILE_R * 64);
        uint8_t* r8_tile = r_fp8 + tile_id * (TILE_R * 64);
        bool fast_fp4 = (D_in >= 128) && ((((uintptr_t)src) & 31u) == 0u) && ((D_in & 15) == 0);
        bool fast_fp8 = (D_in >= 192) && ((((uintptr_t)src) & 31u) == 0u) && ((D_in & 15) == 0);

        auto load_qk = [&](int r, int c0, bool fast_ok) -> u32x8 {
            u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (r < tok_len) {
                const __nv_bfloat16* rp = src + (static_cast<int64_t>(tok0 + r) * H_cur + h) * D_in + c0;
                v = use_128b ? attn_ld_bf16x16<true>(rp, c0, D_in, fast_ok)
                             : attn_ld_bf16x16<false>(rp, c0, D_in, fast_ok);
            }
            return v;
        };

        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            if constexpr (EMIT_BWD) {
                if (half > 0) __syncthreads();
            }
            int r_base = half * HALF_R;

            // Divergence-free Pass A: NVFP4 dims [0..127] (512 = 2 * 256 blks, 2-deep SWP)
            int rl0 = tid >> 3;
            int db = tid & 7;
            int c0 = db * 16;
            int rl1 = rl0 + 32;
            u32x8 v0 = load_qk(r_base + rl0, c0, fast_fp4);
            u32x8 v1 = load_qk(r_base + rl1, c0, fast_fp4);
            if constexpr (EMIT_BWD) {
                attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl0, c0, HALF_R), v0);
            }
            {
                int r = r_base + rl0;
                uint8_t sfb;
                uint2 pk = attn_quant_bf16x16_nvfp4(v0, sfb);
                int sw = (r >> 1) & 3;
                int g = db >> 2;
                uint8_t* dst_r4 = r4_tile + r * 64 + ((g ^ (sw >> 1)) * 32);
                uint8_t* dst_sf = &sf_r[(tile_id * TILE_R + r) * 8 + (db & ~3)];
                if (is_q) attn_st_nvfp4_quad256<false>(dst_r4, dst_sf, pk, sfb, lane, (sw & 1) << 1);
                else      attn_st_nvfp4_quad256<true>(dst_r4, dst_sf, pk, sfb, lane, (sw & 1) << 1);
            }
            // Pre-issue MXFP8 tail load (Pass B) BEFORE storing second NVFP4 iter!
            int rl8 = tid >> 2;
            int db8 = tid & 3;
            int r8 = r_base + rl8;
            u32x8 v8 = load_qk(r8, 128 + db8 * 16, fast_fp8);
            if constexpr (EMIT_BWD) {
                attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl1, c0, HALF_R), v1);
            }
            {
                int r = r_base + rl1;
                uint8_t sfb;
                uint2 pk = attn_quant_bf16x16_nvfp4(v1, sfb);
                int sw = (r >> 1) & 3;
                int g = db >> 2;
                uint8_t* dst_r4 = r4_tile + r * 64 + ((g ^ (sw >> 1)) * 32);
                uint8_t* dst_sf = &sf_r[(tile_id * TILE_R + r) * 8 + (db & ~3)];
                if (is_q) attn_st_nvfp4_quad256<false>(dst_r4, dst_sf, pk, sfb, lane, (sw & 1) << 1);
                else      attn_st_nvfp4_quad256<true>(dst_r4, dst_sf, pk, sfb, lane, (sw & 1) << 1);
            }

            // Divergence-free Pass B: MXFP8 tail dims [128..191] (256 blks, 1 iter)
            if constexpr (EMIT_BWD) {
                attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl8, 128 + db8 * 16, HALF_R), v8);
            }
            float am16 = ptx_bf16x16_absmax_f32(v8);
            float am32 = pair_reduce_max(am16);
            uint32_t sb8;
            float inv8;
            ptx_hw_ue8m0_scale_fp8(am32, sb8, inv8);
            uint32_t inv_bf2 = ptx_inv_ue8m0_to_bf16x2(sb8, am32 <= 1e-30f);
            uint4 q8 = ptx_cvt_bf16x16_scaled_to_e4m3x16(v8, inv_bf2);
            int sw8 = (r8 >> 1) & 3;
            int pair_sw = sw8 & 1;
            int g8 = db8 >> 1;
            int src_lo = (lane & ~1) | pair_sw;
            int src_hi = (lane & ~1) | (pair_sw ^ 1);
            uint32_t a0 = __shfl_sync(0xffffffffu, q8.x, src_lo);
            uint32_t a1 = __shfl_sync(0xffffffffu, q8.y, src_lo);
            uint32_t a2 = __shfl_sync(0xffffffffu, q8.z, src_lo);
            uint32_t a3 = __shfl_sync(0xffffffffu, q8.w, src_lo);
            uint32_t a4 = __shfl_sync(0xffffffffu, q8.x, src_hi);
            uint32_t a5 = __shfl_sync(0xffffffffu, q8.y, src_hi);
            uint32_t a6 = __shfl_sync(0xffffffffu, q8.z, src_hi);
            uint32_t a7 = __shfl_sync(0xffffffffu, q8.w, src_hi);
            if ((db8 & 1) == 0) {
                u32x8 out8 = {a0, a1, a2, a3, a4, a5, a6, a7};
                uint8_t* dst_r8 = r8_tile + r8 * 64 + ((g8 ^ (sw8 >> 1)) * 32);
                if (is_q) st_global_256_na_efl2(dst_r8, out8);
                else      st_global_256_na_ell2(dst_r8, out8);
            }
            uint32_t sb8_hi = __shfl_sync(0xffffffffu, sb8, (lane & ~3) | 2);
            if (db8 == 0) {
                *reinterpret_cast<uint32_t*>(&sf_8[(tile_id * TILE_R + r8) * 4]) =
                    (sb8 & 0xffu) | ((sb8_hi & 0xffu) << 8);
            }

            if constexpr (EMIT_BWD) {
                __syncthreads();
                if (is_q) {
                    int64_t half_id = tile_id * 2 + half;
                    uint8_t* qt_h = t_fp4 + half_id * (192 * 32);
                    uint8_t* sf_h = sf_t + half_id * (192 * 4);
                    #pragma unroll
                    for (int st = 0; st < 3; ++st) {
                        attn_quant_transpose_64x8<false, false, false, 32, false>(
                            &s_buf[st * (HALF_R * 64)], 0, wid * 8, st * 64 + wid * 8,
                            0, qt_h, sf_h, 0u, lane
                        );
                    }
                } else {
                    uint8_t* kt_t = t_fp4 + tile_id * (192 * 64);
                    uint8_t* sf_kt = sf_t + tile_id * (192 * 8);
                    #pragma unroll
                    for (int st = 0; st < 3; ++st) {
                        attn_quant_transpose_64x8<false, false, false, 64, false>(
                            &s_buf[st * (HALF_R * 64)], 0, wid * 8, st * 64 + wid * 8,
                            half, kt_t, sf_kt, 0u, lane
                        );
                    }
                }
            }
        }
        ptx_pdl_launch_dependents();
        return;
        }
    }

    // V head (D_v <= 128, 2-half 64-row streaming, 2-deep SWP, LDSM.16.MT88 + STG.256)
    bool fast_v = (D_in >= 128) && ((((uintptr_t)src) & 31u) == 0u) && ((D_in & 15) == 0);
    uint8_t* v_tile = V_fp4 + tile_id * (TILE_R * 64);
    uint8_t* vt_tile = VT_fp4 + tile_id * (128 * 64);
    uint8_t* sfvt_tile = SFVT + tile_id * (128 * 8);

    auto load_v = [&](int r, int c0) -> u32x8 {
        u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (r < tok_len) {
            const __nv_bfloat16* rp = src + (static_cast<int64_t>(tok0 + r) * H_cur + h) * D_in + c0;
            v = attn_ld_bf16x16<false>(rp, c0, D_in, fast_v);
        }
        return v;
    };

    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        if (half > 0) __syncthreads();
        int r_base = half * HALF_R;
        int rl0 = tid >> 3;
        int db = tid & 7;
        int c0 = db * 16;
        int rl1 = rl0 + 32;
        u32x8 v0 = load_v(r_base + rl0, c0);
        u32x8 v1 = load_v(r_base + rl1, c0);
        attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl0, c0, HALF_R), v0);
        if constexpr (EMIT_BWD) {
            int r = r_base + rl0;
            uint8_t sfb;
            uint2 pk = attn_quant_bf16x16_nvfp4(v0, sfb);
            int sw = (r >> 1) & 3;
            int g = db >> 2;
            attn_st_nvfp4_quad256<false>(
                v_tile + r * 64 + ((g ^ (sw >> 1)) * 32),
                &SFV[(tile_id * TILE_R + r) * 8 + (db & ~3)],
                pk, sfb, lane, (sw & 1) << 1
            );
        }
        attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl1, c0, HALF_R), v1);
        if constexpr (EMIT_BWD) {
            int r = r_base + rl1;
            uint8_t sfb;
            uint2 pk = attn_quant_bf16x16_nvfp4(v1, sfb);
            int sw = (r >> 1) & 3;
            int g = db >> 2;
            attn_st_nvfp4_quad256<false>(
                v_tile + r * 64 + ((g ^ (sw >> 1)) * 32),
                &SFV[(tile_id * TILE_R + r) * 8 + (db & ~3)],
                pk, sfb, lane, (sw & 1) << 1
            );
        }
        __syncthreads();

        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            attn_quant_transpose_64x8<false, true, false, 64, false>(
                &s_buf[st * (HALF_R * 64)], 0, wid * 8, st * 64 + wid * 8,
                half, vt_tile, sfvt_tile, 0u, lane
            );
        }
    }
    ptx_pdl_launch_dependents();
}

#define DEF_PACK_QKV_MLA192_FAST(NAME, BWD, VO) \
extern "C" __global__ __launch_bounds__(256, 4) void NAME( \
    const __nv_bfloat16* qs, const __nv_bfloat16* ks, const __nv_bfloat16* vs, \
    uint8_t* q4, uint8_t* sfq, uint8_t* q8, uint8_t* sfq8, uint8_t* qt4, uint8_t* sfqt, \
    uint8_t* k4, uint8_t* sfk, uint8_t* k8, uint8_t* sfk8, uint8_t* kt4, uint8_t* sfkt, \
    uint8_t* v4, uint8_t* sfv, uint8_t* vt4, uint8_t* sfvt, \
    int T, int Hq, int Hk, int Dk, int Dv \
) { \
    attn_pack_qkv_mla192_fast_impl<BWD, VO>( \
        qs, ks, vs, q4, sfq, q8, sfq8, qt4, sfqt, k4, sfk, k8, sfk8, kt4, sfkt, v4, sfv, vt4, sfvt, \
        T, Hq, Hk, Dk, Dv \
    ); \
}

DEF_PACK_QKV_MLA192_FAST(mt_attn_pack_qkv_nvfp4_mla192,     true,  false)
DEF_PACK_QKV_MLA192_FAST(mt_attn_pack_qkv_fwd_nvfp4_mla192, false, false)
DEF_PACK_QKV_MLA192_FAST(mt_attn_pack_v_nvfp4_mla192,       true,  true)
DEF_PACK_QKV_MLA192_FAST(mt_attn_pack_v_fwd_nvfp4_mla192,   false, true)
DEF_PACK_DO_FAST_EX(mt_attn_pack_do_nvfp4_128_split64, 128, false, true)
