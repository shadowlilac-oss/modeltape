// SM121A Fused High-BW NVFP4 / SP4 QKV, V-only, dO+Delta+dSink & Flat-Quant Packers (d64 / d96 / d128).
// Uses canonical pack_nvfp4_primitives.cuh (0B spills, 2-deep SWP, 0-pad XOR SMEM + LDSM.16.MT88,
// PTX 8.8 STG.E.NA.{ELL2,EFL2}.256, V-first LPT grid (grid_y, n_tiles), 3-5 CTAs/SM, PDL).

#include "attention/pack/pack_nvfp4_primitives.cuh"

// Flat Row-Major Quantizer for Gather-Sparse KV: [N_rows, D_in] BF16 -> NVFP4 (+ optional MXFP8-64 tail)
// Grid: (cdiv(N_rows * (D_PAD/16), 256), 1, 1), Block: (256, 1, 1), 0B SMEM (128 KB L1)
template <int D_PAD, int HIGH_PREC_TAIL>
__device__ __forceinline__ void attn_flat_quant_nvfp4_impl(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf4,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf8,
    int N_rows, int D_in
) {
    constexpr int D_FP4 = D_PAD - HIGH_PREC_TAIL;
    constexpr int N_BLK16 = D_PAD / 16;
    constexpr int FP4_B16 = D_FP4 / 16;
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int lane = static_cast<int>(threadIdx.x) & 31;
    int64_t tot = static_cast<int64_t>(N_rows) * N_BLK16;
    bool in_b = (idx < tot);
    int64_t r = 0;
    int db = 0;
    if (in_b) {
        if constexpr (N_BLK16 == 8) {
            r = idx >> 3;
            db = static_cast<int>(idx & 7);
        } else if constexpr (N_BLK16 == 16) {
            r = idx >> 4;
            db = static_cast<int>(idx & 15);
        } else {
            r = idx / N_BLK16;
            db = static_cast<int>(idx - r * N_BLK16);
        }
    }
    int c0 = db * 16;
    bool fast_aligned = (D_in >= D_PAD) && ((((uintptr_t)src) & 31u) == 0u) && ((D_in & 15) == 0);
    ptx_pdl_wait();

    u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (in_b) {
        v = attn_ld_bf16x16(src + r * D_in + c0, c0, D_in, fast_aligned);
    }
    float am16 = ptx_bf16x16_absmax_f32(v);
    float am32 = (HIGH_PREC_TAIL > 0) ? pair_reduce_max(am16) : am16;
    if constexpr (HIGH_PREC_TAIL > 0) {
        bool is_fp8 = in_b && (db >= FP4_B16);
        uint32_t sfb8 = 127u;
        uint4 q8 = make_uint4(0u, 0u, 0u, 0u);
        uint8_t sfb4 = 0u;
        uint2 pk4 = make_uint2(0u, 0u);
        if (is_fp8) {
            float inv8;
            ptx_hw_ue8m0_scale_fp8(am32, sfb8, inv8);
            uint32_t inv_bf2 = ptx_inv_ue8m0_to_bf16x2(sfb8, inv8 == 0.0f);
            q8 = ptx_cvt_bf16x16_scaled_to_e4m3x16(v, inv_bf2);
        } else if (in_b) {
            pk4 = attn_quant_bf16x16_nvfp4(v, sfb4);
        }
        int peer = lane ^ 1;
        uint32_t q4 = __shfl_sync(0xffffffffu, q8.x, peer);
        uint32_t q5 = __shfl_sync(0xffffffffu, q8.y, peer);
        uint32_t q6 = __shfl_sync(0xffffffffu, q8.z, peer);
        uint32_t q7 = __shfl_sync(0xffffffffu, q8.w, peer);
        uint32_t sf8_hi = __shfl_sync(0xffffffffu, sfb8, (lane & ~3) | 2);
        int base = lane & ~3;
        uint32_t x0 = __shfl_sync(0xffffffffu, pk4.x, base | 0);
        uint32_t x1 = __shfl_sync(0xffffffffu, pk4.y, base | 0);
        uint32_t x2 = __shfl_sync(0xffffffffu, pk4.x, base | 1);
        uint32_t x3 = __shfl_sync(0xffffffffu, pk4.y, base | 1);
        uint32_t x4 = __shfl_sync(0xffffffffu, pk4.x, base | 2);
        uint32_t x5 = __shfl_sync(0xffffffffu, pk4.y, base | 2);
        uint32_t x6 = __shfl_sync(0xffffffffu, pk4.x, base | 3);
        uint32_t x7 = __shfl_sync(0xffffffffu, pk4.y, base | 3);
        uint32_t sf0 = static_cast<uint32_t>(sfb4);
        uint32_t sf1 = __shfl_sync(0xffffffffu, sf0, base | 1);
        uint32_t sf2 = __shfl_sync(0xffffffffu, sf0, base | 2);
        uint32_t sf3 = __shfl_sync(0xffffffffu, sf0, base | 3);
        if (is_fp8) {
            int db8 = db - FP4_B16;
            if ((db8 & 1) == 0) {
                u32x8 out8 = {q8.x, q8.y, q8.z, q8.w, q4, q5, q6, q7};
                st_global_256_na_efl2(out_fp8 + r * HIGH_PREC_TAIL + db8 * 16, out8);
            }
            if (db8 == 0) {
                *reinterpret_cast<uint16_t*>(&out_sf8[r * 4]) =
                    static_cast<uint16_t>((sfb8 & 0xffu) | ((sf8_hi & 0xffu) << 8));
            }
        } else if (in_b && (lane & 3) == 0) {
            u32x8 out4 = {x0, x1, x2, x3, x4, x5, x6, x7};
            st_global_256_na_efl2(out_fp4 + r * (D_FP4 / 2) + (db & ~3) * 8, out4);
            uint32_t sf_pk = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
            st_global_32_na_hint(&out_sf4[r * FP4_B16 + (db & ~3)], sf_pk, ptx_createpolicy_l2_evict_first());
        }
    } else {
        uint8_t sfb = 0u;
        uint2 pk = in_b ? attn_quant_bf16x16_nvfp4(v, sfb) : make_uint2(0u, 0u);
        int base = lane & ~3;
        uint32_t x0 = __shfl_sync(0xffffffffu, pk.x, base | 0);
        uint32_t x1 = __shfl_sync(0xffffffffu, pk.y, base | 0);
        uint32_t x2 = __shfl_sync(0xffffffffu, pk.x, base | 1);
        uint32_t x3 = __shfl_sync(0xffffffffu, pk.y, base | 1);
        uint32_t x4 = __shfl_sync(0xffffffffu, pk.x, base | 2);
        uint32_t x5 = __shfl_sync(0xffffffffu, pk.y, base | 2);
        uint32_t x6 = __shfl_sync(0xffffffffu, pk.x, base | 3);
        uint32_t x7 = __shfl_sync(0xffffffffu, pk.y, base | 3);
        uint32_t sf0 = static_cast<uint32_t>(sfb);
        uint32_t sf1 = __shfl_sync(0xffffffffu, sf0, base | 1);
        uint32_t sf2 = __shfl_sync(0xffffffffu, sf0, base | 2);
        uint32_t sf3 = __shfl_sync(0xffffffffu, sf0, base | 3);
        if (in_b && (lane & 3) == 0) {
            u32x8 out4 = {x0, x1, x2, x3, x4, x5, x6, x7};
            st_global_256_na_efl2(out_fp4 + r * (D_FP4 / 2) + (db & ~3) * 8, out4);
            uint32_t sf_pk = sf0 | (sf1 << 8) | (sf2 << 16) | (sf3 << 24);
            st_global_32_na_hint(&out_sf4[r * FP4_B16 + (db & ~3)], sf_pk, ptx_createpolicy_l2_evict_first());
        }
    }
    ptx_pdl_launch_dependents();
}

// Pass 1 helper: 2-deep register SWP -> XOR SMEM + PTX 8.8 STG.256 row-major NVFP4 output
template <int D_CUR, bool EMIT_BWD>
__device__ __forceinline__ void attn_pack_qkv_pass1(
    const __nv_bfloat16* __restrict__ src, uint16_t* s_buf,
    uint8_t* r_tile, uint8_t* sf_r, int64_t tile_id,
    int tok0, int tok_len, int h, int H_cur, int D_in, bool is_v,
    bool fast_aligned, int tid, int wid, int lane
) {
    constexpr int TILE_R = 128;
    constexpr int ROW_B = D_CUR / 2;
    constexpr int N_BLK16 = D_CUR / 16;
    constexpr int SF_STR = (D_CUR == 64) ? 4 : 8;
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
            v0 = attn_ld_bf16x16(
                src + (static_cast<int64_t>(tok0 + r_a0) * H_cur + h) * D_in + db_a * 16,
                db_a * 16, D_in, fast_aligned
            );
        }
        if (r_a1 < tok_len) {
            v1 = attn_ld_bf16x16(
                src + (static_cast<int64_t>(tok0 + r_a1) * H_cur + h) * D_in + db_a * 16,
                db_a * 16, D_in, fast_aligned
            );
        }
        if (is_v || EMIT_BWD) {
            attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r_a0, db_a * 16, TILE_R), v0);
        }
        if (EMIT_BWD || !is_v) {
            uint8_t sf0;
            uint2 pk0 = attn_quant_bf16x16_nvfp4(v0, sf0);
            if (is_v) {
                attn_st_nvfp4_quad256<false>(
                    r_tile + r_a0 * 32, &sf_r[(tile_id * TILE_R + r_a0) * SF_STR],
                    pk0, sf0, lane, ((r_a0 >> 2) & 1) << 1
                );
            } else {
                attn_st_nvfp4_quad256<true>(
                    r_tile + r_a0 * 32, &sf_r[(tile_id * TILE_R + r_a0) * SF_STR],
                    pk0, sf0, lane, ((r_a0 >> 2) & 1) << 1
                );
            }
        }
        if (r_b < tok_len) {
            v2 = attn_ld_bf16x16(
                src + (static_cast<int64_t>(tok0 + r_b) * H_cur + h) * D_in + 64 + db_b * 16,
                64 + db_b * 16, D_in, fast_aligned
            );
        }
        if (is_v || EMIT_BWD) {
            attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r_a1, db_a * 16, TILE_R), v1);
        }
        if (EMIT_BWD || !is_v) {
            uint8_t sf1;
            uint2 pk1 = attn_quant_bf16x16_nvfp4(v1, sf1);
            if (is_v) {
                attn_st_nvfp4_quad256<false>(
                    r_tile + r_a1 * 32, &sf_r[(tile_id * TILE_R + r_a1) * SF_STR],
                    pk1, sf1, lane, ((r_a1 >> 2) & 1) << 1
                );
            } else {
                attn_st_nvfp4_quad256<true>(
                    r_tile + r_a1 * 32, &sf_r[(tile_id * TILE_R + r_a1) * SF_STR],
                    pk1, sf1, lane, ((r_a1 >> 2) & 1) << 1
                );
            }
        }
        if (is_v || EMIT_BWD) {
            attn_st_smem_bf16x16_swz(&s_buf[TILE_R * 64], attn_swz_bf16_32_idx(r_b, db_b * 16), v2);
        }
        if (EMIT_BWD || !is_v) {
            uint8_t sf2;
            uint2 pk2 = attn_quant_bf16x16_nvfp4(v2, sf2);
            if (is_v) {
                attn_st_nvfp4_pair128_pad<false>(
                    r_tile + TILE_R * 32 + r_b * 16, &sf_r[(tile_id * TILE_R + r_b) * SF_STR + 4], pk2, sf2, lane
                );
            } else {
                attn_st_nvfp4_pair128_pad<true>(
                    r_tile + TILE_R * 32 + r_b * 16, &sf_r[(tile_id * TILE_R + r_b) * SF_STR + 4], pk2, sf2, lane
                );
            }
        }
    } else {
        constexpr int N_IT = (TILE_R * N_BLK16) / 256;
        auto load_it = [&](int it) -> u32x8 {
            int idx = it * 256 + tid;
            int r = (N_BLK16 == 4) ? (idx >> 2) : (idx >> 3);
            int c0 = ((N_BLK16 == 4) ? (idx & 3) : (idx & 7)) * 16;
            u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (r < tok_len) {
                v = attn_ld_bf16x16(
                    src + (static_cast<int64_t>(tok0 + r) * H_cur + h) * D_in + c0, c0, D_in, fast_aligned
                );
            }
            return v;
        };
        u32x8 v_cur = load_it(0);
        #pragma unroll
        for (int it = 0; it < N_IT; ++it) {
            u32x8 v_nxt;
            if (it + 1 < N_IT) v_nxt = load_it(it + 1);
            int idx = it * 256 + tid;
            int r = (N_BLK16 == 4) ? (idx >> 2) : (idx >> 3);
            int db = (N_BLK16 == 4) ? (idx & 3) : (idx & 7);
            int c0 = db * 16;
            if (is_v || EMIT_BWD) {
                attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c0, TILE_R), v_cur);
            }
            if (EMIT_BWD || !is_v) {
                uint8_t sfb;
                uint2 pk = attn_quant_bf16x16_nvfp4(v_cur, sfb);
                uint8_t* dst_32b;
                uint8_t* sf_4b = &sf_r[(tile_id * TILE_R + r) * SF_STR + (db & ~3)];
                int swap_pair;
                if constexpr (ROW_B == 32) {
                    dst_32b = r_tile + r * 32;
                    swap_pair = ((r >> 2) & 1) << 1;
                } else {
                    int sw = (r >> 1) & 3;
                    int g = db >> 2;
                    dst_32b = r_tile + r * 64 + ((g ^ (sw >> 1)) * 32);
                    swap_pair = (sw & 1) << 1;
                }
                if constexpr (EMIT_BWD) {
                    if (is_v) attn_st_nvfp4_quad256<false>(dst_32b, sf_4b, pk, sfb, lane, swap_pair);
                    else attn_st_nvfp4_quad256<true>(dst_32b, sf_4b, pk, sfb, lane, swap_pair);
                } else {
                    attn_st_nvfp4_quad256<true>(dst_32b, sf_4b, pk, sfb, lane, swap_pair);
                }
            }
            if (it + 1 < N_IT) v_cur = v_nxt;
        }
    }
}

// Pass 2 helper: Hardware LDSM.16.MT88 transpose + STG.256
template <int D_CUR, bool TRANS_SP4, bool EV_LAST>
__device__ __forceinline__ void attn_pack_qkv_pass2(
    const uint16_t* s_buf, uint8_t* t_fp4, uint8_t* sf_t, int64_t tile_id, int wid, int lane
) {
    constexpr int TILE_R = 128;
    constexpr int SFT_STR = TRANS_SP4 ? 4 : 8;
    uint8_t* tr_t = t_fp4 + tile_id * (D_CUR * 64);
    uint8_t* sf_tr = sf_t + tile_id * (D_CUR * SFT_STR);
    if constexpr (D_CUR == 64) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            attn_quant_transpose_64x8<TRANS_SP4, EV_LAST, false, 64, false>(
                s_buf, half * 64, wid * 8, wid * 8, half, tr_t, sf_tr, 0u, lane
            );
        }
    } else if constexpr (D_CUR == 96) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            attn_quant_transpose_64x8<TRANS_SP4, EV_LAST, false, 64, false>(
                s_buf, half * 64, wid * 8, wid * 8, half, tr_t, sf_tr, 0u, lane
            );
        }
        int half_b = wid >> 2;
        int cb_b = (wid & 3) * 8;
        attn_quant_transpose_64x8<TRANS_SP4, EV_LAST, false, 64, true>(
            &s_buf[TILE_R * 64], half_b * 64, cb_b, 64 + cb_b, half_b, tr_t, sf_tr, 0u, lane
        );
    } else {
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                attn_quant_transpose_64x8<TRANS_SP4, EV_LAST, false, 64, false>(
                    &s_buf[st * (TILE_R * 64)], half * 64, wid * 8, st * 64 + wid * 8,
                    half, tr_t, sf_tr, 0u, lane
                );
            }
        }
    }
}

// Grid: (grid_y, n_tiles, 1) with V-first LPT mapping (hg < H_k -> V, < 2*H_k -> K, else -> Q).
template <int DK_PAD, int DV_PAD, bool TRANS_SP4, bool EMIT_BWD, bool V_ONLY>
__device__ __forceinline__ void attn_pack_qkv_fast_impl(
    const __nv_bfloat16* __restrict__ Q_src,
    const __nv_bfloat16* __restrict__ K_src,
    const __nv_bfloat16* __restrict__ V_src,
    uint8_t* __restrict__ Q_fp4, uint8_t* __restrict__ SFQ,
    uint8_t* __restrict__ QT_fp4, uint8_t* __restrict__ SFQT,
    uint8_t* __restrict__ K_fp4, uint8_t* __restrict__ SFK,
    uint8_t* __restrict__ KT_fp4, uint8_t* __restrict__ SFKT,
    uint8_t* __restrict__ V_fp4, uint8_t* __restrict__ SFV,
    uint8_t* __restrict__ VT_fp4, uint8_t* __restrict__ SFVT,
    int T, int H_q, int H_k, int D_k, int D_v
) {
    constexpr int TILE_R = 128;
    extern __shared__ __align__(16) uint16_t s_buf[];

    int hg = static_cast<int>(blockIdx.x);
    int tile = static_cast<int>(blockIdx.y);
    int n_tiles = static_cast<int>(gridDim.y);
    int tid = static_cast<int>(threadIdx.x);
    int wid = tid >> 5;
    int lane = tid & 31;

    int h;
    int H_cur;
    int D_in;
    bool is_v;
    const __nv_bfloat16* src;
    uint8_t* r_fp4;
    uint8_t* sf_r;
    uint8_t* t_fp4;
    uint8_t* sf_t;
    if constexpr (V_ONLY) {
        is_v = true;
        h = hg;
        H_cur = H_k;
        D_in = D_v;
        src = V_src;
        r_fp4 = V_fp4;
        sf_r = SFV;
        t_fp4 = VT_fp4;
        sf_t = SFVT;
    } else if (hg < H_k) {
        is_v = true;
        h = hg;
        H_cur = H_k;
        D_in = D_v;
        src = V_src;
        r_fp4 = V_fp4;
        sf_r = SFV;
        t_fp4 = VT_fp4;
        sf_t = SFVT;
    } else if (hg < 2 * H_k) {
        is_v = false;
        h = hg - H_k;
        H_cur = H_k;
        D_in = D_k;
        src = K_src;
        r_fp4 = K_fp4;
        sf_r = SFK;
        t_fp4 = KT_fp4;
        sf_t = SFKT;
    } else {
        is_v = false;
        h = hg - 2 * H_k;
        H_cur = H_q;
        D_in = D_k;
        src = Q_src;
        r_fp4 = Q_fp4;
        sf_r = SFQ;
        t_fp4 = QT_fp4;
        sf_t = SFQT;
    }

    int64_t tile_id = static_cast<int64_t>(h) * n_tiles + tile;
    int tok0 = tile * TILE_R;
    int tok_len = min(max(T - tok0, 0), TILE_R);
    int d_cur = (V_ONLY || is_v) ? DV_PAD : DK_PAD;
    bool fast_aligned = (D_in >= d_cur) && ((((uintptr_t)src) & 31u) == 0u) && ((D_in & 15) == 0);
    ptx_pdl_wait();

    if constexpr (V_ONLY || DK_PAD == DV_PAD) {
        constexpr int D_USE = V_ONLY ? DV_PAD : DK_PAD;
        uint8_t* r_tile = r_fp4 + tile_id * (TILE_R * (D_USE / 2));
        attn_pack_qkv_pass1<D_USE, EMIT_BWD>(
            src, s_buf, r_tile, sf_r, tile_id, tok0, tok_len, h, H_cur, D_in, is_v, fast_aligned, tid, wid, lane
        );
        if constexpr (!EMIT_BWD) {
            if (!is_v) {
                ptx_pdl_launch_dependents();
                return;
            }
        }
        __syncthreads();
        if (is_v) attn_pack_qkv_pass2<D_USE, TRANS_SP4, true>(s_buf, t_fp4, sf_t, tile_id, wid, lane);
        else attn_pack_qkv_pass2<D_USE, TRANS_SP4, false>(s_buf, t_fp4, sf_t, tile_id, wid, lane);
    } else if (is_v) {
        uint8_t* r_tile = r_fp4 + tile_id * (TILE_R * (DV_PAD / 2));
        attn_pack_qkv_pass1<DV_PAD, EMIT_BWD>(
            src, s_buf, r_tile, sf_r, tile_id, tok0, tok_len, h, H_cur, D_in, true, fast_aligned, tid, wid, lane
        );
        __syncthreads();
        attn_pack_qkv_pass2<DV_PAD, TRANS_SP4, true>(s_buf, t_fp4, sf_t, tile_id, wid, lane);
    } else {
        uint8_t* r_tile = r_fp4 + tile_id * (TILE_R * (DK_PAD / 2));
        attn_pack_qkv_pass1<DK_PAD, EMIT_BWD>(
            src, s_buf, r_tile, sf_r, tile_id, tok0, tok_len, h, H_cur, D_in, false, fast_aligned, tid, wid, lane
        );
        if constexpr (!EMIT_BWD) {
            ptx_pdl_launch_dependents();
            return;
        }
        __syncthreads();
        attn_pack_qkv_pass2<DK_PAD, TRANS_SP4, false>(s_buf, t_fp4, sf_t, tile_id, wid, lane);
    }
    ptx_pdl_launch_dependents();
}

#define DEF_PACK_QKV_FAST_EX(NAME, DKP, DVP, SP4, BWD, VO) \
extern "C" __global__ __launch_bounds__(256, ((VO ? DVP : DKP) == 64) ? 5 : (((VO ? DVP : DKP) == 96) ? 4 : 3)) void NAME( \
    const __nv_bfloat16* qs, const __nv_bfloat16* ks, const __nv_bfloat16* vs, \
    uint8_t* q4, uint8_t* sfq, uint8_t* qt4, uint8_t* sfqt, \
    uint8_t* k4, uint8_t* sfk, uint8_t* kt4, uint8_t* sfkt, \
    uint8_t* v4, uint8_t* sfv, uint8_t* vt4, uint8_t* sfvt, \
    int T, int Hq, int Hk, int Dk, int Dv \
) { \
    attn_pack_qkv_fast_impl<DKP, DVP, SP4, BWD, VO>( \
        qs, ks, vs, q4, sfq, qt4, sfqt, k4, sfk, kt4, sfkt, v4, sfv, vt4, sfvt, T, Hq, Hk, Dk, Dv \
    ); \
}

#define DEF_PACK_QKV_FAST(NAME, DP, SP4, BWD, VO) DEF_PACK_QKV_FAST_EX(NAME, DP, DP, SP4, BWD, VO)

// Fused high-BW SM121A QKV / V-only / dO+Delta+dSink packers for d64, native d96, d128 & narrow MLA (Dense & 4:8 Sparse)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_nvfp4_64,          64,  false, true,  false)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_nvfp4_96,          96,  false, true,  false)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_nvfp4_128,         128, false, true,  false)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_fwd_nvfp4_64,      64,  false, false, false)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_fwd_nvfp4_96,      96,  false, false, false)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_fwd_nvfp4_128,     128, false, false, false)
DEF_PACK_QKV_FAST_EX(mt_attn_pack_qkv_nvfp4_96_64,      96,  64, false, true,  false)
DEF_PACK_QKV_FAST_EX(mt_attn_pack_qkv_nvfp4_128_64,    128,  64, false, true,  false)
DEF_PACK_QKV_FAST_EX(mt_attn_pack_qkv_nvfp4_128_96,    128,  96, false, true,  false)
DEF_PACK_QKV_FAST_EX(mt_attn_pack_qkv_fwd_nvfp4_96_64,  96,  64, false, false, false)
DEF_PACK_QKV_FAST_EX(mt_attn_pack_qkv_fwd_nvfp4_128_64,128,  64, false, false, false)
DEF_PACK_QKV_FAST_EX(mt_attn_pack_qkv_fwd_nvfp4_128_96,128,  96, false, false, false)
DEF_PACK_QKV_FAST(mt_attn_pack_v_nvfp4_64,            64,  false, true,  true)
DEF_PACK_QKV_FAST(mt_attn_pack_v_nvfp4_96,            96,  false, true,  true)
DEF_PACK_QKV_FAST(mt_attn_pack_v_nvfp4_128,           128, false, true,  true)
DEF_PACK_QKV_FAST(mt_attn_pack_v_fwd_nvfp4_64,        64,  false, false, true)
DEF_PACK_QKV_FAST(mt_attn_pack_v_fwd_nvfp4_96,        96,  false, false, true)
DEF_PACK_QKV_FAST(mt_attn_pack_v_fwd_nvfp4_128,       128, false, false, true)

DEF_PACK_QKV_FAST(mt_attn_pack_qkv_nvfp4_sp4_64,      64,  true,  true,  false)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_nvfp4_sp4_96,      96,  true,  true,  false)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_nvfp4_sp4_128,     128, true,  true,  false)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_fwd_nvfp4_sp4_64,  64,  true,  false, false)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_fwd_nvfp4_sp4_96,  96,  true,  false, false)
DEF_PACK_QKV_FAST(mt_attn_pack_qkv_fwd_nvfp4_sp4_128, 128, true,  false, false)

DEF_PACK_DO_FAST(mt_attn_pack_do_nvfp4_64,            64,  false)
DEF_PACK_DO_FAST(mt_attn_pack_do_nvfp4_96,            96,  false)
DEF_PACK_DO_FAST(mt_attn_pack_do_nvfp4_128,           128, false)
DEF_PACK_DO_FAST(mt_attn_pack_do_nvfp4_sp4_64,        64,  true)
DEF_PACK_DO_FAST(mt_attn_pack_do_nvfp4_sp4_96,        96,  true)
DEF_PACK_DO_FAST(mt_attn_pack_do_nvfp4_sp4_128,       128, true)

extern "C" __global__ __launch_bounds__(256, 4) void mt_attn_flat_quant_nvfp4_128(
    const __nv_bfloat16* s, uint8_t* f4, uint8_t* s4, uint8_t* f8, uint8_t* s8, int N, int D_in
) {
    attn_flat_quant_nvfp4_impl<128, 0>(s, f4, s4, f8, s8, N, D_in);
}

extern "C" __global__ __launch_bounds__(256, 4) void mt_attn_flat_quant_nvfp4_192_t64(
    const __nv_bfloat16* s, uint8_t* f4, uint8_t* s4, uint8_t* f8, uint8_t* s8, int N, int D_in
) {
    attn_flat_quant_nvfp4_impl<192, 64>(s, f4, s4, f8, s8, N, D_in);
}

extern "C" __global__ __launch_bounds__(256, 4) void mt_attn_flat_quant_nvfp4_256(
    const __nv_bfloat16* s, uint8_t* f4, uint8_t* s4, uint8_t* f8, uint8_t* s8, int N, int D_in
) {
    attn_flat_quant_nvfp4_impl<256, 0>(s, f4, s4, f8, s8, N, D_in);
}
