// SM121A (Blackwell GB10) Fused Dual Q/K RMSNorm + FP32 Dekker `.2pi` RoPE -> NVFP4 / SP4 Pack (d64 / d96 / d128).
// - 0 FP64 ops (exact FP32 Dekker TwoProd + PTX 9.5 MUFU.SIN/COS `.2pi`)
// - 0 SMEM when !EMIT_TRANS (128 KB L1 + 5-6 CTAs/SM); zero-pad XOR + HALF_R=64 + LDSM.16.MT88 when EMIT_TRANS
// - PTX 8.8 256-bit LDG/STG + warp-packed u32/u16 scale stores + end-to-end PDL (PREEXIT / ACQBULK).
// Strict 0B register spills; zero raw inline PTX outside csrc/common/.

#include "elementwise/rope/rope_pack_common.cuh"

// 2-lane 256-bit FP4 + u32 scale store for d64 (lane g=0 holds db=0,2; g=1 holds db=1,3).
__device__ __forceinline__ void rope_st_nvfp4_d64_pair256(
    uint8_t* dst_32b, uint8_t* sf_4b,
    uint2 pk_lo, uint8_t sf_lo, uint2 pk_hi, uint8_t sf_hi, int lane, int r
) {
    uint32_t p1x = __shfl_xor_sync(0xffffffffu, pk_lo.x, 1);
    uint32_t p1y = __shfl_xor_sync(0xffffffffu, pk_lo.y, 1);
    uint32_t p3x = __shfl_xor_sync(0xffffffffu, pk_hi.x, 1);
    uint32_t p3y = __shfl_xor_sync(0xffffffffu, pk_hi.y, 1);
    uint32_t sf1 = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sf_lo), 1);
    uint32_t sf3 = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sf_hi), 1);
    if ((lane & 1) == 0) {
        bool swap = ((r >> 2) & 1) != 0;
        u32x8 out = swap
            ? u32x8{pk_hi.x, pk_hi.y, p3x, p3y, pk_lo.x, pk_lo.y, p1x, p1y}
            : u32x8{pk_lo.x, pk_lo.y, p1x, p1y, pk_hi.x, pk_hi.y, p3x, p3y};
        st_global_256_na_ell2(dst_32b, out);
        uint32_t sf_pk = static_cast<uint32_t>(sf_lo)
            | (sf1 << 8)
            | (static_cast<uint32_t>(sf_hi) << 16)
            | (sf3 << 24);
        *reinterpret_cast<uint32_t*>(sf_4b) = sf_pk;
    }
}

// 4-lane d96 row-major FP4 + u32 scale store (g=0,1,2 hold db=(0,3),(1,4),(2,5)).
__device__ __forceinline__ void rope_st_nvfp4_d96_quad(
    uint8_t* r_tile, uint8_t* sf_row_r,
    uint2 pk_lo, uint8_t sf_lo, uint2 pk_hi, uint8_t sf_hi, int lane, int r
) {
    int base = lane & ~3;
    int g = lane & 3;
    // Gather db=3 (from g=0 pk_hi) into g=3 so lanes 0..3 hold db=0..3 for quad256 store.
    uint32_t d3x = __shfl_sync(0xffffffffu, pk_hi.x, base);
    uint32_t d3y = __shfl_sync(0xffffffffu, pk_hi.y, base);
    uint32_t d3s = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sf_hi), base);
    uint2 q_pk = (g == 3) ? make_uint2(d3x, d3y) : pk_lo;
    uint8_t q_sf = (g == 3) ? static_cast<uint8_t>(d3s) : sf_lo;
    attn_st_nvfp4_quad256<true>(
        r_tile + r * 32, sf_row_r, q_pk, q_sf, lane, ((r >> 2) & 1) << 1
    );
    // Tail db=4 (g=1 pk_hi) and db=5 (g=2 pk_hi) -> 128-bit store + u32 zero-padded scale.
    uint32_t d5x = __shfl_sync(0xffffffffu, pk_hi.x, base | 2);
    uint32_t d5y = __shfl_sync(0xffffffffu, pk_hi.y, base | 2);
    uint32_t d5s = __shfl_sync(0xffffffffu, static_cast<uint32_t>(sf_hi), base | 2);
    if (g == 1) {
        st_global_128_na_hint(
            r_tile + 128 * 32 + r * 16, pk_hi.x, pk_hi.y, d5x, d5y, ptx_createpolicy_l2_evict_last()
        );
        *reinterpret_cast<uint32_t*>(sf_row_r + 4) = static_cast<uint32_t>(sf_hi) | (d5s << 8);
    }
}

// Grid: (Hq + Hkv, cdiv(T, 128), 1), Block: (256, 1, 1)
// Dynamic SMEM: 0 B when !EMIT_TRANS; HALF_R * D_PAD * 2 B (8/12/16 KB) when EMIT_TRANS.
template <int D_PAD, bool TRANS_SP4, bool EMIT_TRANS>
__device__ __forceinline__ void qk_norm_rope_pack_nvfp4_impl(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ qw,
    const __nv_bfloat16* __restrict__ kw,
    const int32_t* __restrict__ pos_ids,
    const float2* __restrict__ inv_freq_hl,
    __nv_bfloat16* __restrict__ q_bf16_out,
    __nv_bfloat16* __restrict__ k_bf16_out,
    float* __restrict__ q_inv_rms,
    float* __restrict__ k_inv_rms,
    uint8_t* __restrict__ q_fp4,
    uint8_t* __restrict__ sfq,
    uint8_t* __restrict__ qt_fp4,
    uint8_t* __restrict__ sfqt,
    uint8_t* __restrict__ k_fp4,
    uint8_t* __restrict__ sfk,
    uint8_t* __restrict__ kt_fp4,
    uint8_t* __restrict__ sfkt,
    int T, int Hq, int Hkv, int rotary_dim, int interleaved, float eps, float w_offset
) {
    static_assert(D_PAD == 64 || D_PAD == 96 || D_PAD == 128, "Supports d64, d96, d128");
    constexpr int TILE_R = 128;
    constexpr int HALF_R = 64;
    constexpr int ROW_B = D_PAD / 2;
    constexpr int SF_STR = (D_PAD == 64) ? 4 : 8;
    constexpr int SFT_STR = TRANS_SP4 ? 4 : 8;
    constexpr int LANE_GRP = (D_PAD == 64) ? 2 : 4;
    constexpr int N_PASSES = (D_PAD == 64) ? 1 : 2;
    extern __shared__ __align__(16) uint16_t s_buf[];

    int h_glob = static_cast<int>(blockIdx.x);
    int tile = static_cast<int>(blockIdx.y);
    int n_tiles = static_cast<int>(gridDim.y);
    int tid = static_cast<int>(threadIdx.x);
    int wid = tid >> 5;
    int lane = tid & 31;

    bool is_q = (h_glob < Hq);
    int h = is_q ? h_glob : (h_glob - Hq);
    int H_cur = is_q ? Hq : Hkv;
    if (h >= H_cur) return;

    const __nv_bfloat16* src_base = is_q ? q_in : k_in;
    const __nv_bfloat16* nw_ptr = is_q ? qw : kw;
    __nv_bfloat16* bf16_base = is_q ? q_bf16_out : k_bf16_out;
    float* ir_base = is_q ? q_inv_rms : k_inv_rms;
    uint8_t* row_fp4 = is_q ? q_fp4 : k_fp4;
    uint8_t* sf_row = is_q ? sfq : sfk;
    uint8_t* tr_fp4 = is_q ? qt_fp4 : kt_fp4;
    uint8_t* sf_tr = is_q ? sfqt : sfkt;

    int64_t tile_id = static_cast<int64_t>(h) * n_tiles + tile;
    int tok0 = tile * TILE_R;
    int tok_len = min(max(T - tok0, 0), TILE_R);
    bool fast_src = ((reinterpret_cast<uintptr_t>(src_base) & 31u) == 0u);
    bool fast_dst = (bf16_base != nullptr) && ((reinterpret_cast<uintptr_t>(bf16_base) & 31u) == 0u);
    uint8_t* r_tile = row_fp4 + tile_id * (TILE_R * ROW_B);
    uint8_t* tr_t = tr_fp4 + tile_id * (D_PAD * 64);
    uint8_t* sf_tr_t = sf_tr + tile_id * (D_PAD * SFT_STR);

    int g = lane & (LANE_GRP - 1);
    int rl = (D_PAD == 64) ? (wid * 16 + (lane >> 1)) : (wid * 8 + (lane >> 2));
    bool lane_active = (D_PAD != 96) || (g < 3);
    int c_lo = g * 16;
    int c_hi = (D_PAD / 2) + c_lo;

    // Preload independent pos_ids before PDL wait so GEMM tail overlaps address/pos fetch.
    int32_t pos_p[N_PASSES];
    #pragma unroll
    for (int p = 0; p < N_PASSES; ++p) {
        int r = p * HALF_R + rl;
        int t = tok0 + r;
        pos_p[p] = (r < tok_len) ? ((pos_ids != nullptr) ? __ldg(&pos_ids[t]) : t) : 0;
    }
    ptx_pdl_wait();

    #pragma unroll
    for (int p = 0; p < N_PASSES; ++p) {
        if constexpr (EMIT_TRANS && N_PASSES > 1) {
            if (p > 0) __syncthreads();
        }
        int r = p * HALF_R + rl;
        bool valid_row = (r < tok_len);
        bool valid_lane = valid_row && lane_active;
        int64_t th_off = static_cast<int64_t>(tok0 + r) * H_cur + h;
        const __nv_bfloat16* sp = src_base + th_off * D_PAD;

        u32x8 v_lo = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        u32x8 v_hi = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (valid_lane) {
            v_lo = attn_ld_bf16x16(sp + c_lo, c_lo, D_PAD, fast_src);
            v_hi = attn_ld_bf16x16(sp + c_hi, c_hi, D_PAD, fast_src);
        }

        float* ir_ptr = (valid_row && ir_base != nullptr) ? (ir_base + th_off) : nullptr;
        rope_norm_and_rotate_row<D_PAD, LANE_GRP>(
            v_lo, v_hi, sp, nw_ptr, inv_freq_hl, ir_ptr,
            c_lo, c_hi, pos_p[p], rotary_dim, interleaved, eps, w_offset, g, valid_lane
        );

        if (bf16_base != nullptr && valid_lane) {
            __nv_bfloat16* dp = bf16_base + th_off * D_PAD;
            rope_st_bf16x16<false>(dp + c_lo, v_lo, fast_dst);
            rope_st_bf16x16<false>(dp + c_hi, v_hi, fast_dst);
        }

        // Row-major NVFP4 pack straight from registers (0 SMEM reads!).
        uint8_t sf_lo = 0u, sf_hi = 0u;
        uint2 pk_lo = make_uint2(0u, 0u);
        uint2 pk_hi = make_uint2(0u, 0u);
        if (lane_active) {
            pk_lo = attn_quant_bf16x16_nvfp4(v_lo, sf_lo);
            pk_hi = attn_quant_bf16x16_nvfp4(v_hi, sf_hi);
        }
        uint8_t* sf_r_ptr = &sf_row[(tile_id * TILE_R + r) * SF_STR];
        if constexpr (D_PAD == 64) {
            rope_st_nvfp4_d64_pair256(r_tile + r * 32, sf_r_ptr, pk_lo, sf_lo, pk_hi, sf_hi, lane, r);
        } else if constexpr (D_PAD == 96) {
            rope_st_nvfp4_d96_quad(r_tile, sf_r_ptr, pk_lo, sf_lo, pk_hi, sf_hi, lane, r);
        } else {
            int sw = (r >> 1) & 3;
            int swap_pair = (sw & 1) << 1;
            attn_st_nvfp4_quad256<true>(
                r_tile + r * 64 + ((0 ^ (sw >> 1)) * 32), sf_r_ptr, pk_lo, sf_lo, lane, swap_pair
            );
            attn_st_nvfp4_quad256<true>(
                r_tile + r * 64 + ((1 ^ (sw >> 1)) * 32), sf_r_ptr + 4, pk_hi, sf_hi, lane, swap_pair
            );
        }

        // Optional transposed NVFP4/SP4 pack via zero-pad XOR SMEM + hardware LDSM.16.MT88!
        if constexpr (EMIT_TRANS) {
            if constexpr (D_PAD == 64) {
                attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl, c_lo, TILE_R), v_lo);
                attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl, c_hi, TILE_R), v_hi);
                __syncthreads();
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    attn_quant_transpose_64x8<TRANS_SP4, false, false, 64, false>(
                        s_buf, half * 64, wid * 8, wid * 8, half, tr_t, sf_tr_t, 0u, lane
                    );
                }
            } else if constexpr (D_PAD == 96) {
                if (lane_active) {
                    attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl, c_lo, HALF_R), v_lo);
                    if (g == 0) {
                        attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl, 48, HALF_R), v_hi);
                    } else {
                        attn_st_smem_bf16x16_swz(
                            &s_buf[HALF_R * 64], attn_swz_bf16_32_idx(rl, (g - 1) * 16), v_hi
                        );
                    }
                }
                __syncthreads();
                attn_quant_transpose_64x8<TRANS_SP4, false, false, 64, false>(
                    s_buf, 0, wid * 8, wid * 8, p, tr_t, sf_tr_t, 0u, lane
                );
                if (wid < 4) {
                    attn_quant_transpose_64x8<TRANS_SP4, false, false, 64, true>(
                        &s_buf[HALF_R * 64], 0, wid * 8, 64 + wid * 8, p, tr_t, sf_tr_t, 0u, lane
                    );
                }
            } else {
                attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl, c_lo, HALF_R), v_lo);
                attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(rl, c_hi, HALF_R), v_hi);
                __syncthreads();
                #pragma unroll
                for (int st = 0; st < 2; ++st) {
                    attn_quant_transpose_64x8<TRANS_SP4, false, false, 64, false>(
                        &s_buf[st * (HALF_R * 64)], 0, wid * 8, st * 64 + wid * 8, p, tr_t, sf_tr_t, 0u, lane
                    );
                }
            }
        }
    }
    ptx_pdl_launch_dependents();
}

#define DEF_QK_ROPE_PACK(NAME, DP, SP4, ET, MINCTA) \
extern "C" __global__ __launch_bounds__(256, MINCTA) void NAME( \
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, \
    const __nv_bfloat16* qw, const __nv_bfloat16* kw, \
    const int32_t* pos_ids, const float2* inv_freq_hl, \
    __nv_bfloat16* q_bf16_out, __nv_bfloat16* k_bf16_out, \
    float* q_inv_rms, float* k_inv_rms, \
    uint8_t* q_fp4, uint8_t* sfq, uint8_t* qt_fp4, uint8_t* sfqt, \
    uint8_t* k_fp4, uint8_t* sfk, uint8_t* kt_fp4, uint8_t* sfkt, \
    int T, int Hq, int Hkv, int rotary_dim, int interleaved, float eps, float w_offset \
) { \
    qk_norm_rope_pack_nvfp4_impl<DP, SP4, ET>( \
        q_in, k_in, qw, kw, pos_ids, inv_freq_hl, \
        q_bf16_out, k_bf16_out, q_inv_rms, k_inv_rms, \
        q_fp4, sfq, qt_fp4, sfqt, k_fp4, sfk, kt_fp4, sfkt, \
        T, Hq, Hkv, rotary_dim, interleaved, eps, w_offset \
    ); \
}

// Forward-only (0 SMEM, 5 CTAs/SM — shared by dense NVFP4 and 4:8 sparse NVFP4!)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_r_d64,       64,  false, false, 5)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_r_d96,       96,  false, false, 5)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_r_d128,      128, false, false, 5)

// Training (row + LDSM.16.MT88 transposed, zero-pad XOR 12-16 KB SMEM, 4-5 CTAs/SM)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_rt_d64,      64,  false, true,  5)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_rt_d96,      96,  false, true,  4)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_rt_d128,     128, false, true,  4)

// Training 4:8 Sparse NVFP4 (TRANS_SP4=true, SFT_STR=4, zero-pad XOR 12-16 KB SMEM, 4-5 CTAs/SM)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_sp4_rt_d64,  64,  true,  true,  5)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_sp4_rt_d96,  96,  true,  true,  4)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_sp4_rt_d128, 128, true,  true,  4)
