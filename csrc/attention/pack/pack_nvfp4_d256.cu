// SM121A Fused High-BW Wide D<=256 & Asym 256/128 QKV & dO+Delta+dSink Packers (Unified TILE_R = 64).
// - Zero-pad 4-strip (DV_PAD=256, 32 KB -> 3 CTAs/SM) & 2-strip (DV_PAD=128, 16 KB -> 6 CTAs/SM) XOR SMEM
// - 2-deep register SWP, PTX 8.8 STG.E.NA.{ELL2,EFL2}.256 + u32 scale stores + LDSM.16.MT88 transpose
// - Decoupled DV_PAD=128: native 256-bit LDG on D_v=128, compact VT/SFVT (2x smaller), zeroes SFV/SFdO[8..15]
//   so untouched d256/bwd_dkv.cu contributes exact 0.0f on strip 1 with zero extra V_fp4/dO_fp4 writes.
// - V-first LPT grid (grid_y, n_tiles), 1-barrier pack_do + CTA-reduced REDG d_sink, PDL!

#include "attention/pack/pack_nvfp4_primitives.cuh"

template <bool EMIT_BWD, bool V_ONLY = false, int DV_PAD = 256>
__device__ __forceinline__ void attn_pack_qkv_d256_fast_impl(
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
    constexpr int TILE_R = 64;
    constexpr int DK_PAD = 256;
    constexpr int ROW_B = 128;
    constexpr int N_BLK16 = 16;
    extern __shared__ __align__(16) uint16_t s_buf[];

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
    uint8_t* r_fp4 = is_v ? V_fp4 : (is_q ? Q_fp4 : K_fp4);
    uint8_t* sf_r = is_v ? SFV : (is_q ? SFQ : SFK);
    uint8_t* t_fp4 = is_v ? VT_fp4 : (is_q ? QT_fp4 : KT_fp4);
    uint8_t* sf_t = is_v ? SFVT : (is_q ? SFQT : SFKT);

    int64_t tile_id = static_cast<int64_t>(h) * n_tiles + tile;
    int tok0 = tile * TILE_R;
    int tok_len = min(max(T - tok0, 0), TILE_R);
    uint8_t* r_tile = r_fp4 + tile_id * (TILE_R * ROW_B);
    ptx_pdl_wait();

    if (is_v && DV_PAD == 128) {
        bool fast_v = (D_v >= 128) && ((((uintptr_t)src) & 31u) == 0u) && ((D_v & 15) == 0);
        auto load_v_it = [&](int it) -> u32x8 {
            int idx = it * 256 + tid;
            int r = idx >> 3;
            int c0 = (idx & 7) * 16;
            u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (r < tok_len) {
                v = attn_ld_bf16x16(src + (static_cast<int64_t>(tok0 + r) * H_k + h) * D_v + c0, c0, D_v, fast_v);
            }
            return v;
        };
        u32x8 v_cur = load_v_it(0);
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            u32x8 v_nxt;
            if (it + 1 < 2) v_nxt = load_v_it(it + 1);
            int idx = it * 256 + tid;
            int r = idx >> 3;
            int db = idx & 7;
            int c0 = db * 16;
            attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c0, TILE_R), v_cur);
            if constexpr (EMIT_BWD) {
                uint8_t sfb;
                uint2 pk = attn_quant_bf16x16_nvfp4(v_cur, sfb);
                int g = (db >> 2) & 1;
                int sw = (r >> 1) & 3;
                uint8_t* dst_32b = r_tile + r * 64 + ((g ^ (sw >> 1)) * 32);
                uint8_t* sf_row = &sf_r[(tile_id * TILE_R + r) * N_BLK16];
                attn_st_nvfp4_quad256<false>(dst_32b, sf_row + (db & ~3), pk, sfb, lane, (sw & 1) << 1);
                if (db == 0) {
                    st_global_64(sf_row + 8, 0u, 0u);
                }
            }
            if (it + 1 < 2) v_cur = v_nxt;
        }
        __syncthreads();
        uint8_t* tr_t = t_fp4 + tile_id * (128 * 32);
        uint8_t* sf_tr = sf_t + tile_id * (128 * 4);
        #pragma unroll
        for (int st = 0; st < 2; ++st) {
            attn_quant_transpose_64x8<false, true, false, 32, false>(
                &s_buf[st * (TILE_R * 64)], 0, wid * 8, st * 64 + wid * 8, 0, tr_t, sf_tr, 0u, lane
            );
        }
        ptx_pdl_launch_dependents();
        return;
    }

    bool fast_aligned = (D_in >= DK_PAD) && ((((uintptr_t)src) & 31u) == 0u) && ((D_in & 15) == 0);
    auto load_it = [&](int it) -> u32x8 {
        int idx = it * 256 + tid;
        int r = idx >> 4;
        int c0 = (idx & 15) * 16;
        u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (r < tok_len) {
            v = attn_ld_bf16x16(src + (static_cast<int64_t>(tok0 + r) * H_cur + h) * D_in + c0, c0, D_in, fast_aligned);
        }
        return v;
    };

    u32x8 v_cur = load_it(0);
    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        u32x8 v_nxt;
        if (it + 1 < 4) v_nxt = load_it(it + 1);
        int idx = it * 256 + tid;
        int r = idx >> 4;
        int db = idx & 15;
        int c0 = db * 16;
        if (is_v || EMIT_BWD) {
            attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c0, TILE_R), v_cur);
        }
        if (EMIT_BWD || !is_v) {
            uint8_t sfb;
            uint2 pk = attn_quant_bf16x16_nvfp4(v_cur, sfb);
            int st = db >> 3;
            int g = (db >> 2) & 1;
            int sw = (r >> 1) & 3;
            uint8_t* dst_32b = r_tile + st * (TILE_R * 64) + r * 64 + ((g ^ (sw >> 1)) * 32);
            uint8_t* sf_4b = &sf_r[(tile_id * TILE_R + r) * N_BLK16 + (db & ~3)];
            int swap_pair = (sw & 1) << 1;
            if constexpr (EMIT_BWD) {
                if (is_v) attn_st_nvfp4_quad256<false>(dst_32b, sf_4b, pk, sfb, lane, swap_pair);
                else attn_st_nvfp4_quad256<true>(dst_32b, sf_4b, pk, sfb, lane, swap_pair);
            } else {
                attn_st_nvfp4_quad256<true>(dst_32b, sf_4b, pk, sfb, lane, swap_pair);
            }
        }
        if (it + 1 < 4) v_cur = v_nxt;
    }

    if constexpr (!EMIT_BWD) {
        if (!is_v) {
            ptx_pdl_launch_dependents();
            return;
        }
    }
    __syncthreads();

    uint8_t* tr_t = t_fp4 + tile_id * (DK_PAD * 32);
    uint8_t* sf_tr = sf_t + tile_id * (DK_PAD * 4);
    if (is_v) {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            attn_quant_transpose_64x8<false, true, false, 32, false>(
                &s_buf[st * (TILE_R * 64)], 0, wid * 8, st * 64 + wid * 8, 0, tr_t, sf_tr, 0u, lane
            );
        }
    } else {
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            attn_quant_transpose_64x8<false, false, false, 32, false>(
                &s_buf[st * (TILE_R * 64)], 0, wid * 8, st * 64 + wid * 8, 0, tr_t, sf_tr, 0u, lane
            );
        }
    }
    ptx_pdl_launch_dependents();
}

template <int DV_PAD>
__device__ __forceinline__ void attn_pack_do_d256_fast_impl(
    const __nv_bfloat16* __restrict__ dO_src, const __nv_bfloat16* __restrict__ O_in,
    const float* __restrict__ LSE_log2, const __nv_bfloat16* __restrict__ sink,
    uint8_t* __restrict__ dO_fp4, uint8_t* __restrict__ SFdO,
    uint8_t* __restrict__ dOT_fp4, uint8_t* __restrict__ SFdOT,
    float2* __restrict__ LD_ht, float* __restrict__ d_sink_f32, uint8_t* __restrict__ do_exp_tile,
    int T, int T_pad, int H_q, int D_v
) {
    constexpr int TILE_R = 64;
    constexpr int D_STRIDE = 256;
    constexpr int ROW_B = 128;
    constexpr int N_BLK16 = 16;
    constexpr int N_IT = (DV_PAD == 128) ? 2 : 4;
    constexpr int N_ST = (DV_PAD == 128) ? 2 : 4;
    constexpr int R_SH = (DV_PAD == 128) ? 3 : 4;
    constexpr int DB_M = (DV_PAD == 128) ? 7 : 15;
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
    bool fast_do = (D_v >= DV_PAD) && ((((uintptr_t)dO_src) & 31u) == 0u) && ((D_v & 15) == 0);
    bool fast_o = (D_v >= DV_PAD) && ((((uintptr_t)O_in) & 31u) == 0u) && ((D_v & 15) == 0);
    float sv_log2 = (sink != nullptr && d_sink_f32 != nullptr) ? (__bfloat162float(sink[h]) * LOG2E_F) : 0.0f;
    float local_am = 0.0f;
    ptx_pdl_wait();

    // Pass 1: 2-deep SWP load dO -> read-only XOR s_buf + amax
    auto load_do_it = [&](int it) -> u32x8 {
        int idx = it * 256 + tid;
        int r = idx >> R_SH;
        int c0 = (idx & DB_M) * 16;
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
        int r = idx >> R_SH;
        int c0 = (idx & DB_M) * 16;
        attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c0, TILE_R), v_cur);
        if (r < tok_len) local_am = fmaxf(local_am, ptx_bf16x16_absmax_f32(v_cur));
        if (it + 1 < N_IT) v_cur = v_nxt;
    }

    uint32_t g_bf2 = 0u;
    float inv_g = 0.0f;
    attn_do_tile_exp_reduce_1bar(local_am, tid, tile_id, do_exp_tile, s_w, g_bf2, inv_g);
    float dsink_acc = 0.0f;
    uint8_t* do_tile = dO_fp4 + tile_id * (TILE_R * ROW_B);

    // Pass 2: Hoist O_in loads (2-deep SWP) above dO quant/STG.256
    auto load_o_it = [&](int it) -> u32x8 {
        int idx = it * 256 + tid;
        int r = idx >> R_SH;
        int c0 = (idx & DB_M) * 16;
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
        int r = idx >> R_SH;
        int db = idx & DB_M;
        int c0 = db * 16;
        u32x8 v = attn_scale_bf16x16(attn_ld_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c0, TILE_R)), g_bf2);
        uint8_t sfb;
        float dec_sf;
        uint2 pk = attn_quant_bf16x16_nvfp4_dec(v, sfb, dec_sf);
        u32x8 ov_nxt;
        if (it + 1 < N_IT) ov_nxt = load_o_it(it + 1);
        int st = db >> 3;
        int g = (db >> 2) & 1;
        int sw = (r >> 1) & 3;
        uint8_t* sf_row = &SFdO[(tile_id * TILE_R + r) * N_BLK16];
        attn_st_nvfp4_quad256<true>(
            do_tile + st * (TILE_R * 64) + r * 64 + ((g ^ (sw >> 1)) * 32),
            sf_row + (db & ~3),
            pk, sfb, lane, (sw & 1) << 1
        );
        if constexpr (DV_PAD == 128) {
            if (db == 0) {
                st_global_64(sf_row + 8, 0u, 0u);
            }
        }
        float dot = (r < tok_len) ? attn_dot_e2m1x16_bf16x16_dec(pk, ov_cur, dec_sf) : 0.0f;
        dot = quad_reduce_sum(dot);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        if constexpr (DV_PAD == 256) {
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        }
        if (db == 0) {
            attn_write_ld_dsink_row(
                r, tok_len, tok0, T_pad, h, H_q,
                dot, dot * inv_g, LSE_log2, sink, LD_ht, d_sink_f32, sv_log2, dsink_acc
            );
        }
        if (it + 1 < N_IT) ov_cur = ov_nxt;
    }

    // Pass 3: Hardware LDSM.16.MT88 transpose from read-only s_buf (0 extra barriers!)
    uint8_t* dot_t = dOT_fp4 + tile_id * (D_STRIDE * 32);
    uint8_t* sf_dot = SFdOT + tile_id * (D_STRIDE * 4);
    #pragma unroll
    for (int st = 0; st < N_ST; ++st) {
        attn_quant_transpose_64x8<false, false, true, 32, false>(
            &s_buf[st * (TILE_R * 64)], 0, wid * 8, st * 64 + wid * 8, 0, dot_t, sf_dot, g_bf2, lane
        );
    }
    if (sink != nullptr && d_sink_f32 != nullptr) {
        attn_dsink_cta_reduce(dsink_acc, tid, h, d_sink_f32, s_dsink);
    }
    ptx_pdl_launch_dependents();
}

#define DEF_PACK_QKV_D256_FAST(NAME, BWD, VO, DVP, MIN_CTA) \
extern "C" __global__ __launch_bounds__(256, MIN_CTA) void NAME( \
    const __nv_bfloat16* qs, const __nv_bfloat16* ks, const __nv_bfloat16* vs, \
    uint8_t* q4, uint8_t* sfq, uint8_t* qt4, uint8_t* sfqt, \
    uint8_t* k4, uint8_t* sfk, uint8_t* kt4, uint8_t* sfkt, \
    uint8_t* v4, uint8_t* sfv, uint8_t* vt4, uint8_t* sfvt, \
    int T, int Hq, int Hk, int Dk, int Dv \
) { \
    attn_pack_qkv_d256_fast_impl<BWD, VO, DVP>( \
        qs, ks, vs, q4, sfq, qt4, sfqt, k4, sfk, kt4, sfkt, v4, sfv, vt4, sfvt, T, Hq, Hk, Dk, Dv \
    ); \
}

#define DEF_PACK_DO_D256_FAST(NAME, DVP, MIN_CTA) \
extern "C" __global__ __launch_bounds__(256, MIN_CTA) void NAME( \
    const __nv_bfloat16* dO, const __nv_bfloat16* O, const float* lse, const __nv_bfloat16* sink, \
    uint8_t* do4, uint8_t* sfdo, uint8_t* dot4, uint8_t* sfdot, \
    float2* ld_ht, float* dsink, uint8_t* do_exp, \
    int T, int T_pad, int Hq, int Dv \
) { \
    attn_pack_do_d256_fast_impl<DVP>( \
        dO, O, lse, sink, do4, sfdo, dot4, sfdot, ld_ht, dsink, do_exp, T, T_pad, Hq, Dv \
    ); \
}

DEF_PACK_QKV_D256_FAST(mt_attn_pack_qkv_nvfp4_d256,          true,  false, 256, 3)
DEF_PACK_QKV_D256_FAST(mt_attn_pack_qkv_fwd_nvfp4_d256,      false, false, 256, 3)
DEF_PACK_QKV_D256_FAST(mt_attn_pack_v_nvfp4_d256,            true,  true,  256, 3)
DEF_PACK_QKV_D256_FAST(mt_attn_pack_v_fwd_nvfp4_d256,        false, true,  256, 3)
DEF_PACK_DO_D256_FAST(mt_attn_pack_do_nvfp4_d256,            256, 3)
DEF_PACK_QKV_D256_FAST(mt_attn_pack_qkv_nvfp4_d256_v128,     true,  false, 128, 3)
DEF_PACK_QKV_D256_FAST(mt_attn_pack_qkv_fwd_nvfp4_d256_v128, false, false, 128, 3)
DEF_PACK_QKV_D256_FAST(mt_attn_pack_v_nvfp4_d256_v128,       true,  true,  128, 4)
DEF_PACK_QKV_D256_FAST(mt_attn_pack_v_fwd_nvfp4_d256_v128,   false, true,  128, 4)
DEF_PACK_DO_D256_FAST(mt_attn_pack_do_nvfp4_d256_v128,       128, 4)
