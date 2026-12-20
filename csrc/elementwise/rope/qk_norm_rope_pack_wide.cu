// SM121A (Blackwell GB10) Fused Wide Q/K RMSNorm + FP32 Dekker `.2pi` RoPE -> NVFP4 Pack (d256 / d512, TILE_R=64).
// - 0 FP64 ops (exact FP32 Dekker TwoProd + PTX 9.5 MUFU.SIN/COS `.2pi`)
// - 0 SMEM when !EMIT_TRANS (128 KB L1 + 4 CTAs/SM); 32 KB zero-pad XOR + LDSM.16.MT88 when EMIT_TRANS
//   (d512 EMIT_TRANS streams 0..255 then 256..511 through 32 KB SMEM with 1 single DRAM read of Q/K!)
// - PTX 8.8 256-bit LDG/STG + warp-packed u32 scale stores + end-to-end PDL. Strict 0B spills.

#include "elementwise/rope/rope_pack_common.cuh"

// Grid: (Hq + Hkv, cdiv(T, 64), 1), Block: (256, 1, 1)
// Dynamic SMEM: 0 B when !EMIT_TRANS; 32,768 B (64 * 256 * 2) when EMIT_TRANS.
template <int D_PAD, bool EMIT_TRANS>
__device__ __forceinline__ void qk_norm_rope_pack_nvfp4_wide_impl(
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
    static_assert(D_PAD == 256 || D_PAD == 512, "Wide NVFP4 pack supports d256 and d512");
    constexpr int TILE_R = 64;
    constexpr int HALF_R = 32;
    constexpr int ROW_B = D_PAD / 2;
    constexpr int N_BLK16 = D_PAD / 16;
    constexpr int LANE_GRP = (D_PAD == 256) ? 8 : 16;
    constexpr int ROWS_PER_PASS = 256 / LANE_GRP; // 32 (d256) or 16 (d512)
    constexpr int N_PASSES = TILE_R / ROWS_PER_PASS; // 2 (d256) or 4 (d512)
    extern __shared__ __align__(16) uint16_t s_buf[]; // 32,768 B (4 strips * 64 * 64 * 2) when EMIT_TRANS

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

    int g = lane & (LANE_GRP - 1);
    int rl = (D_PAD == 256) ? (wid * 4 + (lane >> 3)) : (wid * 2 + (lane >> 4));
    int c_lo = g * 16;
    int c_hi = (D_PAD / 2) + c_lo;

    int32_t pos_p0 = 0, pos_p1 = 0, pos_p2 = 0, pos_p3 = 0;
    {
        auto load_pos = [&](int p) -> int32_t {
            int r = p * ROWS_PER_PASS + rl;
            int t = tok0 + r;
            return (r < tok_len) ? ((pos_ids != nullptr) ? __ldg(&pos_ids[t]) : t) : 0;
        };
        pos_p0 = load_pos(0);
        if constexpr (N_PASSES > 1) pos_p1 = load_pos(1);
        if constexpr (N_PASSES > 2) pos_p2 = load_pos(2);
        if constexpr (N_PASSES > 3) pos_p3 = load_pos(3);
    }
    ptx_pdl_wait();

    // For d512 EMIT_TRANS, keep second half (cols 256..511) in registers so src is read only ONCE!
    u32x8 hi_hold[(D_PAD == 512 && EMIT_TRANS) ? N_PASSES : 1];

    auto run_pass = [&](int p, int32_t pos_val) {
        int r = p * ROWS_PER_PASS + rl;
        bool valid_row = (r < tok_len);
        int64_t th_off = static_cast<int64_t>(tok0 + r) * H_cur + h;
        const __nv_bfloat16* sp = src_base + th_off * D_PAD;

        u32x8 v_lo = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        u32x8 v_hi = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (valid_row) {
            v_lo = attn_ld_bf16x16(sp + c_lo, c_lo, D_PAD, fast_src);
            v_hi = attn_ld_bf16x16(sp + c_hi, c_hi, D_PAD, fast_src);
        }

        float* ir_ptr = (valid_row && ir_base != nullptr) ? (ir_base + th_off) : nullptr;
        rope_norm_and_rotate_row<D_PAD, LANE_GRP>(
            v_lo, v_hi, sp, nw_ptr, inv_freq_hl, ir_ptr,
            c_lo, c_hi, pos_val, rotary_dim, interleaved, eps, w_offset, g, valid_row
        );

        if (bf16_base != nullptr && valid_row) {
            __nv_bfloat16* dp = bf16_base + th_off * D_PAD;
            rope_st_bf16x16<false>(dp + c_lo, v_lo, fast_dst);
            rope_st_bf16x16<false>(dp + c_hi, v_hi, fast_dst);
        }

        // Row-major NVFP4 pack straight from registers (bit-exact with pack_nvfp4_{d256,d512}.cu!).
        uint8_t sf_lo, sf_hi;
        uint2 pk_lo = attn_quant_bf16x16_nvfp4(v_lo, sf_lo);
        uint2 pk_hi = attn_quant_bf16x16_nvfp4(v_hi, sf_hi);
        int grp = (g >> 2) & 1;
        uint8_t* sf_r_base = &sf_row[(tile_id * TILE_R + r) * N_BLK16];
        if constexpr (D_PAD == 256) {
            int sw = (r >> 1) & 3;
            int swap_pair = (sw & 1) << 1;
            int off32 = r * 64 + ((grp ^ (sw >> 1)) * 32);
            attn_st_nvfp4_quad256<true>(r_tile + off32, sf_r_base + (g & ~3), pk_lo, sf_lo, lane, swap_pair);
            attn_st_nvfp4_quad256<true>(
                r_tile + TILE_R * 64 + off32, sf_r_base + 8 + (g & ~3), pk_hi, sf_hi, lane, swap_pair
            );
        } else {
            int half = r >> 5;
            int r_in = r & 31;
            int sw = (r_in >> 1) & 3;
            int swap_pair = (sw & 1) << 1;
            int st_lo = g >> 3;
            int st_hi = 2 + st_lo;
            uint8_t* h_base = r_tile + half * (HALF_R * ROW_B) + r_in * 64 + ((grp ^ (sw >> 1)) * 32);
            uint8_t* dst_lo = h_base + st_lo * (HALF_R * 64);
            uint8_t* dst_hi = h_base + st_hi * (HALF_R * 64);
            if (!is_q) {
                attn_st_nvfp4_quad256<true>(dst_lo, sf_r_base + (g & ~3), pk_lo, sf_lo, lane, swap_pair);
                attn_st_nvfp4_quad256<true>(dst_hi, sf_r_base + 16 + (g & ~3), pk_hi, sf_hi, lane, swap_pair);
            } else {
                attn_st_nvfp4_quad256<false>(dst_lo, sf_r_base + (g & ~3), pk_lo, sf_lo, lane, swap_pair);
                attn_st_nvfp4_quad256<false>(dst_hi, sf_r_base + 16 + (g & ~3), pk_hi, sf_hi, lane, swap_pair);
            }
        }

        if constexpr (EMIT_TRANS) {
            attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c_lo, TILE_R), v_lo);
            if constexpr (D_PAD == 256) {
                attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c_hi, TILE_R), v_hi);
            } else {
                hi_hold[p] = v_hi;
            }
        }
    };

    auto get_pos = [&](int p) -> int32_t {
        if constexpr (N_PASSES == 2) return (p == 0) ? pos_p0 : pos_p1;
        return (p == 0) ? pos_p0 : ((p == 1) ? pos_p1 : ((p == 2) ? pos_p2 : pos_p3));
    };
    if constexpr (D_PAD == 512 && EMIT_TRANS) {
        #pragma unroll
        for (int p = 0; p < N_PASSES; ++p) run_pass(p, get_pos(p));
    } else {
        #pragma unroll 1
        for (int p = 0; p < N_PASSES; ++p) run_pass(p, get_pos(p));
    }

    if constexpr (EMIT_TRANS) {
        __syncthreads();
        uint8_t* tr_t = tr_fp4 + tile_id * (D_PAD * 32);
        uint8_t* sf_tr_t = sf_tr + tile_id * (D_PAD * 4);
        #pragma unroll
        for (int st = 0; st < 4; ++st) {
            attn_quant_transpose_64x8<false, false, false, 32, false>(
                &s_buf[st * (TILE_R * 64)], 0, wid * 8, st * 64 + wid * 8, 0, tr_t, sf_tr_t, 0u, lane
            );
        }
        if constexpr (D_PAD == 512) {
            __syncthreads();
            #pragma unroll
            for (int p = 0; p < N_PASSES; ++p) {
                int r = p * ROWS_PER_PASS + rl;
                attn_st_smem_bf16x16_swz(s_buf, swz_bf16_strip64(r, c_lo, TILE_R), hi_hold[p]);
            }
            __syncthreads();
            #pragma unroll
            for (int st = 0; st < 4; ++st) {
                attn_quant_transpose_64x8<false, false, false, 32, false>(
                    &s_buf[st * (TILE_R * 64)], 0, wid * 8, 256 + st * 64 + wid * 8, 0, tr_t, sf_tr_t, 0u, lane
                );
            }
        }
    }
    ptx_pdl_launch_dependents();
}

#define DEF_QK_ROPE_PACK_WIDE(NAME, DP, ET, MINCTA) \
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
    qk_norm_rope_pack_nvfp4_wide_impl<DP, ET>( \
        q_in, k_in, qw, kw, pos_ids, inv_freq_hl, \
        q_bf16_out, k_bf16_out, q_inv_rms, k_inv_rms, \
        q_fp4, sfq, qt_fp4, sfqt, k_fp4, sfk, kt_fp4, sfkt, \
        T, Hq, Hkv, rotary_dim, interleaved, eps, w_offset \
    ); \
}

DEF_QK_ROPE_PACK_WIDE(mt_qk_norm_rope_pack_nvfp4_r_d256,  256, false, 4)
DEF_QK_ROPE_PACK_WIDE(mt_qk_norm_rope_pack_nvfp4_rt_d256, 256, true,  3)
DEF_QK_ROPE_PACK_WIDE(mt_qk_norm_rope_pack_nvfp4_r_d512,  512, false, 4)
DEF_QK_ROPE_PACK_WIDE(mt_qk_norm_rope_pack_nvfp4_rt_d512, 512, true,  2)
