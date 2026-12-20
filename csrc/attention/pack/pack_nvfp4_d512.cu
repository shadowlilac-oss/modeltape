// SM121A Fused High-BW Wide / Absorbed-MLA QKV & dO+Delta+dSink Packers (DK_PAD <= 576, DV_PAD <= 512).
// - Decoupled DK_PAD (multiple of 64, <=576: strip64 + optional tail32 swz32) and DV_PAD (128/256/512)
// - QKV: D_CHUNK=256 zero-pad XOR SMEM (32,768 B -> 3 CTAs/SM w/ carveout=100, Fwd-only Q/K 0-SMEM)
// - dO:  Single-pass XOR SMEM (16/32/64 KB for DV_PAD=128/256/512 -> 4/3/1 CTAs/SM, 1 DRAM read of dO)
// - Hardware LDSM.16.MT88 transpose, PTX 8.8 STG.E.NA.{ELL2,EFL2}.256, FHFMA.BF16, CTA-reduced REDG d_sink.

#include "attention/pack/pack_nvfp4_primitives.cuh"

template <bool EMIT_BWD, bool V_ONLY = false>
__device__ __forceinline__ void attn_pack_qkv_d512_fast_impl(
    const __nv_bfloat16* __restrict__ Q_src,
    const __nv_bfloat16* __restrict__ K_src,
    const __nv_bfloat16* __restrict__ V_src,
    uint8_t* __restrict__ Q_fp4, uint8_t* __restrict__ SFQ,
    uint8_t* __restrict__ QT_fp4, uint8_t* __restrict__ SFQT,
    uint8_t* __restrict__ K_fp4, uint8_t* __restrict__ SFK,
    uint8_t* __restrict__ KT_fp4, uint8_t* __restrict__ SFKT,
    uint8_t* __restrict__ V_fp4, uint8_t* __restrict__ SFV,
    uint8_t* __restrict__ VT_fp4, uint8_t* __restrict__ SFVT,
    int T, int H_q, int H_k, int D_k, int D_v, int DK_PAD, int DV_PAD
) {
    constexpr int TILE_R = 64;
    constexpr int HALF_R = 32;
    extern __shared__ __align__(16) uint16_t s_buf[]; // 64 * 256 * 2 = 32,768 B -> 3 CTAs/SM!

    int hg = static_cast<int>(blockIdx.x);
    int tile = static_cast<int>(blockIdx.y);
    int n_tiles = static_cast<int>(gridDim.y);
    int tid = static_cast<int>(threadIdx.x);
    int wid = tid >> 5;
    int lane = tid & 31;

    // V-first LPT scheduling: hg < H_k -> V, < 2*H_k -> K, else -> Q
    bool is_v = V_ONLY ? true : (hg < H_k);
    bool is_q = V_ONLY ? false : (hg >= 2 * H_k);
    bool is_k = V_ONLY ? false : (!is_v && !is_q);
    int h = V_ONLY ? hg : (is_v ? hg : (is_q ? (hg - 2 * H_k) : (hg - H_k)));
    int H_cur = is_q ? H_q : H_k;
    int D_in = is_v ? D_v : D_k;
    int D_PAD = is_v ? DV_PAD : DK_PAD;
    int ROW_B = D_PAD >> 1;
    int N_BLK16 = D_PAD >> 4;
    int N_ST64 = D_PAD >> 7;
    int n_st_bf16 = D_PAD >> 6;

    const __nv_bfloat16* src = is_v ? V_src : (is_q ? Q_src : K_src);
    uint8_t* r_fp4 = is_v ? V_fp4 : (is_q ? Q_fp4 : K_fp4);
    uint8_t* sf_r = is_v ? SFV : (is_q ? SFQ : SFK);
    uint8_t* t_fp4 = is_v ? VT_fp4 : (is_q ? QT_fp4 : KT_fp4);
    uint8_t* sf_t = is_v ? SFVT : (is_q ? SFQT : SFKT);

    int64_t tile_id = static_cast<int64_t>(h) * n_tiles + tile;
    int tok0 = tile * TILE_R;
    int tok_len = min(max(T - tok0, 0), TILE_R);
    bool fast_aligned = (D_in >= D_PAD) && ((((uintptr_t)src) & 31u) == 0u) && ((D_in & 15) == 0);
    uint8_t* r_tile = r_fp4 + tile_id * (TILE_R * ROW_B);
    int r_q = tid >> 2;
    int blk_q = tid & 3;
    int half_q = r_q >> 5;
    int rl_q = r_q & 31;
    const __nv_bfloat16* src_row = src + (static_cast<int64_t>(tok0 + r_q) * H_cur + h) * D_in;
    ptx_pdl_wait();

    auto load_strip = [&](int st_bf) -> u32x8 {
        int c0 = (st_bf * 4 + blk_q) * 16;
        u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (r_q < tok_len) {
            v = attn_ld_bf16x16(src_row + c0, c0, D_in, fast_aligned);
        }
        return v;
    };
    auto store_row_quad = [&](int st_bf, u32x8 v_val) {
        uint8_t sfb;
        uint2 pk = attn_quant_bf16x16_nvfp4(v_val, sfb);
        int st = st_bf >> 1;
        uint8_t* dst_32b;
        int swap_pair;
        if (st < N_ST64) {
            int g = st_bf & 1;
            int sw = (rl_q >> 1) & 3;
            dst_32b = r_tile + half_q * (HALF_R * ROW_B) + st * (HALF_R * 64)
                    + rl_q * 64 + ((g ^ (sw >> 1)) * 32);
            swap_pair = (sw & 1) << 1;
        } else {
            dst_32b = r_tile + half_q * (HALF_R * ROW_B) + N_ST64 * (HALF_R * 64) + rl_q * 32;
            swap_pair = ((rl_q >> 2) & 1) << 1;
        }
        uint8_t* sf_4b = &sf_r[(tile_id * TILE_R + r_q) * N_BLK16 + st_bf * 4];
        if (is_k) attn_st_nvfp4_quad256<true>(dst_32b, sf_4b, pk, sfb, lane, swap_pair);
        else attn_st_nvfp4_quad256<false>(dst_32b, sf_4b, pk, sfb, lane, swap_pair);
    };

    // Fwd-only Q/K fast path: zero SMEM touches, zero barriers, 2-deep SWP!
    if constexpr (!EMIT_BWD) {
        if (!is_v) {
            u32x8 v_cur = load_strip(0);
            for (int st_bf = 0; st_bf < n_st_bf16; ++st_bf) {
                u32x8 v_nxt;
                if (st_bf + 1 < n_st_bf16) v_nxt = load_strip(st_bf + 1);
                store_row_quad(st_bf, v_cur);
                if (st_bf + 1 < n_st_bf16) v_cur = v_nxt;
            }
            ptx_pdl_launch_dependents();
            return;
        }
    }

    // D_CHUNK=256 streaming path (32,768 B SMEM -> 3 CTAs/SM, 2-deep SWP per chunk!)
    uint8_t* tr_t = t_fp4 + tile_id * (D_PAD * 32);
    uint8_t* sf_tr = sf_t + tile_id * (D_PAD * 4);

    for (int st0 = 0; st0 < n_st_bf16; st0 += 4) {
        if (st0 > 0) __syncthreads();
        int chunk_st = min(4, n_st_bf16 - st0);
        u32x8 v_cur = load_strip(st0);
        for (int st_l = 0; st_l < chunk_st; ++st_l) {
            u32x8 v_nxt;
            if (st_l + 1 < chunk_st) v_nxt = load_strip(st0 + st_l + 1);
            int c_l = (st_l * 4 + blk_q) * 16;
            attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r_q, c_l, TILE_R), v_cur);
            if (EMIT_BWD || !is_v) {
                store_row_quad(st0 + st_l, v_cur);
            }
            if (st_l + 1 < chunk_st) v_cur = v_nxt;
        }
        __syncthreads();

        if (is_v) {
            for (int st_l = 0; st_l < chunk_st; ++st_l) {
                attn_quant_transpose_64x8<false, true, false, 32, false>(
                    &s_buf[st_l * (TILE_R * 64)], 0, wid * 8, (st0 + st_l) * 64 + wid * 8,
                    0, tr_t, sf_tr, 0u, lane
                );
            }
        } else {
            for (int st_l = 0; st_l < chunk_st; ++st_l) {
                attn_quant_transpose_64x8<false, false, false, 32, false>(
                    &s_buf[st_l * (TILE_R * 64)], 0, wid * 8, (st0 + st_l) * 64 + wid * 8,
                    0, tr_t, sf_tr, 0u, lane
                );
            }
        }
    }
    ptx_pdl_launch_dependents();
}

template <int DV_PAD>
__device__ __forceinline__ void attn_pack_do_d512_fast_impl(
    const __nv_bfloat16* __restrict__ dO_src, const __nv_bfloat16* __restrict__ O_in,
    const float* __restrict__ LSE_log2, const __nv_bfloat16* __restrict__ sink,
    uint8_t* __restrict__ dO_fp4, uint8_t* __restrict__ SFdO,
    uint8_t* __restrict__ dOT_fp4, uint8_t* __restrict__ SFdOT,
    float2* __restrict__ LD_ht, float* __restrict__ d_sink_f32, uint8_t* __restrict__ do_exp_tile,
    int T, int T_pad, int H_q, int D_v
) {
    constexpr int TILE_R = 64;
    constexpr int HALF_R = 32;
    constexpr int ROW_B = DV_PAD >> 1;
    constexpr int N_BLK16 = DV_PAD >> 4;
    constexpr int N_ITERS = (TILE_R * N_BLK16) / 256;
    constexpr int ROW_SH = (DV_PAD == 128) ? 3 : ((DV_PAD == 256) ? 4 : 5);
    constexpr int BLK_MASK = N_BLK16 - 1;
    constexpr int N_ST_BF16 = DV_PAD >> 6;
    extern __shared__ __align__(16) uint16_t s_buf[]; // 64 * DV_PAD * 2 B (16/32/64 KB -> 4/3/1 CTAs/SM!)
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
    bool has_sink = (sink != nullptr && d_sink_f32 != nullptr);
    float sv_log2 = has_sink ? (__bfloat162float(sink[h]) * LOG2E_F) : 0.0f;
    float local_am = 0.0f;
    ptx_pdl_wait();

    // Pass 1: 2-deep SWP load dO -> read-only XOR s_buf + amax (single DRAM read!)
    auto load_do_it = [&](int it) -> u32x8 {
        int idx = it * 256 + tid;
        int r = idx >> ROW_SH;
        int c0 = (idx & BLK_MASK) * 16;
        u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (r < tok_len) {
            v = attn_ld_bf16x16(dO_src + (static_cast<int64_t>(tok0 + r) * H_q + h) * D_v + c0, c0, D_v, fast_do);
        }
        return v;
    };
    u32x8 v_cur = load_do_it(0);
    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        u32x8 v_nxt;
        if (it + 1 < N_ITERS) v_nxt = load_do_it(it + 1);
        int idx = it * 256 + tid;
        int r = idx >> ROW_SH;
        int c0 = (idx & BLK_MASK) * 16;
        attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c0, TILE_R), v_cur);
        if (r < tok_len) local_am = fmaxf(local_am, ptx_bf16x16_absmax_f32(v_cur));
        if (it + 1 < N_ITERS) v_cur = v_nxt;
    }

    uint32_t g_bf2 = 0u;
    float inv_g = 0.0f;
    attn_do_tile_exp_reduce_1bar(local_am, tid, tile_id, do_exp_tile, s_w, g_bf2, inv_g);
    float dsink_acc = 0.0f;
    uint8_t* do_tile = dO_fp4 + tile_id * (TILE_R * ROW_B);

    auto row_reduce_sum = [](float v) -> float {
        if constexpr (N_BLK16 >= 32) v += __shfl_xor_sync(0xffffffffu, v, 16);
        if constexpr (N_BLK16 >= 16) v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    };

    // Pass 2: Hoist O_in loads (2-deep SWP) above dO quant/STG.256 (s_buf stays read-only!)
    auto load_o_it = [&](int it) -> u32x8 {
        int idx = it * 256 + tid;
        int r = idx >> ROW_SH;
        int c0 = (idx & BLK_MASK) * 16;
        u32x8 ov = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (r < tok_len) {
            ov = attn_ld_bf16x16(O_in + (static_cast<int64_t>(tok0 + r) * H_q + h) * D_v + c0, c0, D_v, fast_o);
        }
        return ov;
    };
    u32x8 ov_cur = load_o_it(0);
    #pragma unroll
    for (int it = 0; it < N_ITERS; ++it) {
        int idx = it * 256 + tid;
        int r = idx >> ROW_SH;
        int db = idx & BLK_MASK;
        int c0 = db * 16;
        u32x8 raw = attn_ld_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c0, TILE_R));
        uint8_t sfb;
        float dec_sf;
        uint2 pk = attn_quant_bf16x16_nvfp4_dec(attn_scale_bf16x16(raw, g_bf2), sfb, dec_sf);
        u32x8 ov_nxt;
        if (it + 1 < N_ITERS) ov_nxt = load_o_it(it + 1);
        int half = r >> 5;
        int rl = r & 31;
        int st = db >> 3;
        int g = (db >> 2) & 1;
        int sw = (rl >> 1) & 3;
        attn_st_nvfp4_quad256<true>(
            do_tile + half * (HALF_R * ROW_B) + st * (HALF_R * 64) + rl * 64 + ((g ^ (sw >> 1)) * 32),
            &SFdO[(tile_id * TILE_R + r) * N_BLK16 + (db & ~3)],
            pk, sfb, lane, (sw & 1) << 1
        );
        float dot = (r < tok_len) ? attn_dot_e2m1x16_bf16x16_dec(pk, ov_cur, dec_sf) : 0.0f;
        dot = row_reduce_sum(dot);
        float dsink_dot = 0.0f;
        if (has_sink) {
            dsink_dot = (r < tok_len) ? attn_bf16x16_dot_f32(raw, ov_cur) : 0.0f;
            dsink_dot = row_reduce_sum(dsink_dot);
        }
        if (db == 0) {
            attn_write_ld_dsink_row(
                r, tok_len, tok0, T_pad, h, H_q,
                dot, dsink_dot, LSE_log2, sink, LD_ht, d_sink_f32, sv_log2, dsink_acc
            );
        }
        if (it + 1 < N_ITERS) ov_cur = ov_nxt;
    }

    // Pass 3: Hardware LDSM.16.MT88 transpose from read-only s_buf (0 extra barriers!)
    uint8_t* dot_t = dOT_fp4 + tile_id * (DV_PAD * 32);
    uint8_t* sf_dot = SFdOT + tile_id * (DV_PAD * 4);
    #pragma unroll
    for (int st = 0; st < N_ST_BF16; ++st) {
        attn_quant_transpose_64x8<false, false, true, 32, false>(
            &s_buf[st * (TILE_R * 64)], 0, wid * 8, st * 64 + wid * 8, 0, dot_t, sf_dot, g_bf2, lane
        );
    }
    if (has_sink) {
        attn_dsink_cta_reduce(dsink_acc, tid, h, d_sink_f32, s_dsink);
    }
    ptx_pdl_launch_dependents();
}

#define DEF_PACK_QKV_D512_FAST(NAME, BWD, VO) \
extern "C" __global__ __launch_bounds__(256, 3) void NAME( \
    const __nv_bfloat16* qs, const __nv_bfloat16* ks, const __nv_bfloat16* vs, \
    uint8_t* q4, uint8_t* sfq, uint8_t* qt4, uint8_t* sfqt, \
    uint8_t* k4, uint8_t* sfk, uint8_t* kt4, uint8_t* sfkt, \
    uint8_t* v4, uint8_t* sfv, uint8_t* vt4, uint8_t* sfvt, \
    int T, int Hq, int Hk, int Dk, int Dv, int dk_pad, int dv_pad \
) { \
    attn_pack_qkv_d512_fast_impl<BWD, VO>( \
        qs, ks, vs, q4, sfq, qt4, sfqt, k4, sfk, kt4, sfkt, v4, sfv, vt4, sfvt, \
        T, Hq, Hk, Dk, Dv, dk_pad, dv_pad \
    ); \
}

#define DEF_PACK_DO_D512_FAST(NAME, DVP, MIN_CTAS) \
extern "C" __global__ __launch_bounds__(256, MIN_CTAS) void NAME( \
    const __nv_bfloat16* dO, const __nv_bfloat16* O, const float* lse, const __nv_bfloat16* sink, \
    uint8_t* do4, uint8_t* sfdo, uint8_t* dot4, uint8_t* sfdot, \
    float2* ld_ht, float* dsink, uint8_t* do_exp, \
    int T, int T_pad, int Hq, int Dv \
) { \
    attn_pack_do_d512_fast_impl<DVP>( \
        dO, O, lse, sink, do4, sfdo, dot4, sfdot, ld_ht, dsink, do_exp, T, T_pad, Hq, Dv \
    ); \
}

DEF_PACK_QKV_D512_FAST(mt_attn_pack_qkv_nvfp4_d512,     true,  false)
DEF_PACK_QKV_D512_FAST(mt_attn_pack_qkv_fwd_nvfp4_d512, false, false)
DEF_PACK_QKV_D512_FAST(mt_attn_pack_v_nvfp4_d512,       true,  true)
DEF_PACK_QKV_D512_FAST(mt_attn_pack_v_fwd_nvfp4_d512,   false, true)
DEF_PACK_DO_D512_FAST(mt_attn_pack_do_nvfp4_d512,       512, 1)
DEF_PACK_DO_D512_FAST(mt_attn_pack_do_nvfp4_d512_v256,  256, 3)
DEF_PACK_DO_D512_FAST(mt_attn_pack_do_nvfp4_d512_v128,  128, 4)
