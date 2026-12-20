// SM121A (Blackwell GB10) 0-Dynamic-SMEM Register-Only Fused QK-Norm + FP32 Dekker `.2pi` RoPE -> MXFP8 Pack.
// - Covers ALL 5 head dims (d64 / d96 / d128 / d256 / d512) in exact 2D-block32 MXFP8 layout
// - 0 FP64 ops, 0B dynamic SMEM (carveout=0 -> 128 KB L1!), 1 single barrier, 0 SMEM atomics
// - 100% active PTX 8.8 STG.E.NA.{ELL2,EFL2}.256 + warp-packed u32 UE8M0 scale stores + PDL.
// Strict 0B register spills; zero raw inline PTX outside csrc/common/.

#include "elementwise/rope/rope_pack_common.cuh"

template <int N_WARPS, int N_D32>
__device__ __forceinline__ void rope_mxfp8_scale_from_smem(
    const uint32_t (&s_am)[N_WARPS][N_D32], int d32, uint32_t& sbu, uint32_t& inv_bf2
) {
    uint32_t m_bits = s_am[0][d32];
    #pragma unroll
    for (int w = 1; w < N_WARPS; ++w) {
        uint32_t cand = s_am[w][d32];
        if (cand > m_bits) m_bits = cand;
    }
    float inv_s;
    ptx_hw_ue8m0_scale_fp8(__uint_as_float(m_bits), sbu, inv_s);
    inv_bf2 = ptx_inv_ue8m0_to_bf16x2(sbu, inv_s == 0.0f);
}

// Grid: (Hq + Hkv, cdiv(T, 32), 1), Block: (32 * STRIDE_G, 1, 1)
// K heads run first (LPT scheduling) while heads at the same t32 share contiguous DRAM pages & pos_ids!
template <int D_PAD, int STRIDE_G>
__device__ __forceinline__ void qk_norm_rope_pack_mxfp8_impl(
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
    uint8_t* __restrict__ q_fp8,
    uint8_t* __restrict__ sfq,
    uint8_t* __restrict__ k_fp8,
    uint8_t* __restrict__ sfk,
    int T, int Hq, int Hkv, int rotary_dim, int interleaved, float eps, float w_offset
) {
    constexpr int N_D32 = D_PAD / 32;
    constexpr int SF_STR = ((N_D32 + 3) / 4) * 4;
    constexpr int N_WARPS = STRIDE_G;
    constexpr int SHIFT_G = (STRIDE_G == 2) ? 1 : ((STRIDE_G == 4) ? 2 : ((STRIDE_G == 8) ? 3 : 4));
    __shared__ uint32_t s_am[N_WARPS][N_D32];

    int h_glob = static_cast<int>(blockIdx.x);
    int t32 = static_cast<int>(blockIdx.y);
    int n_t32 = static_cast<int>(gridDim.y);
    int tid = static_cast<int>(threadIdx.x);
    int wid = tid >> 5;
    int lane = tid & 31;

    bool is_q = (h_glob >= Hkv);
    int h = is_q ? (h_glob - Hkv) : h_glob;
    int H_cur = is_q ? Hq : Hkv;
    if (h >= H_cur) return;

    const __nv_bfloat16* src_base = is_q ? q_in : k_in;
    const __nv_bfloat16* nw_ptr = is_q ? qw : kw;
    __nv_bfloat16* bf16_base = is_q ? q_bf16_out : k_bf16_out;
    float* ir_base = is_q ? q_inv_rms : k_inv_rms;
    uint8_t* fp8_base = is_q ? q_fp8 : k_fp8;
    uint8_t* sf_base = is_q ? sfq : sfk;

    int r_in = tid >> SHIFT_G;          // 0..31
    int g = tid & (STRIDE_G - 1);       // 0..STRIDE_G-1
    int row = t32 * 32 + r_in;
    bool valid_row = (row < T);
    bool lane_active = (D_PAD != 96) || (g < 3);
    bool valid_lane = valid_row && lane_active;
    int c_lo = g * 16;
    int c_hi = (D_PAD / 2) + c_lo;

    bool fast_src = ((reinterpret_cast<uintptr_t>(src_base) & 31u) == 0u);
    bool fast_dst = (bf16_base != nullptr) && ((reinterpret_cast<uintptr_t>(bf16_base) & 31u) == 0u);
    int32_t pos_r = valid_row ? ((pos_ids != nullptr) ? __ldg(&pos_ids[row]) : row) : 0;
    ptx_pdl_wait();

    int64_t th_off = static_cast<int64_t>(row) * H_cur + h;
    const __nv_bfloat16* sp = src_base + th_off * D_PAD;
    u32x8 v_lo = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    u32x8 v_hi = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (valid_lane) {
        v_lo = attn_ld_bf16x16(sp + c_lo, c_lo, D_PAD, fast_src);
        v_hi = attn_ld_bf16x16(sp + c_hi, c_hi, D_PAD, fast_src);
    }

    float* ir_ptr = (valid_row && ir_base != nullptr) ? (ir_base + th_off) : nullptr;
    rope_norm_and_rotate_row<D_PAD, STRIDE_G>(
        v_lo, v_hi, sp, nw_ptr, inv_freq_hl, ir_ptr,
        c_lo, c_hi, pos_r, rotary_dim, interleaved, eps, w_offset, g, valid_lane
    );

    if (bf16_base != nullptr && valid_lane) {
        __nv_bfloat16* dp = bf16_base + th_off * D_PAD;
        if (is_q) {
            rope_st_bf16x16<true>(dp + c_lo, v_lo, fast_dst);
            rope_st_bf16x16<true>(dp + c_hi, v_hi, fast_dst);
        } else {
            rope_st_bf16x16<false>(dp + c_lo, v_lo, fast_dst);
            rope_st_bf16x16<false>(dp + c_hi, v_hi, fast_dst);
        }
    }

    // Forward-only Q heads skip FP8 quant/store when Q_fp8 is not needed (0 barriers!).
    if (fp8_base == nullptr) {
        ptx_pdl_launch_dependents();
        return;
    }

    // 2D 32x32 block absmax reduction across warp + CTA (0 SMEM atomics, 1 barrier!).
    float am_lo = valid_lane ? ptx_bf16x16_absmax_f32(v_lo) : 0.0f;
    float am_hi = valid_lane ? ptx_bf16x16_absmax_f32(v_hi) : 0.0f;
    if constexpr (D_PAD == 96) {
        #pragma unroll
        for (int off = 16; off >= 4; off >>= 1) {
            am_lo = fmaxf(am_lo, __shfl_xor_sync(0xffffffffu, am_lo, off));
            am_hi = fmaxf(am_hi, __shfl_xor_sync(0xffffffffu, am_hi, off));
        }
        float m_lo0 = __shfl_sync(0xffffffffu, am_lo, 0);
        float m_lo1 = __shfl_sync(0xffffffffu, am_lo, 1);
        float m_lo2 = __shfl_sync(0xffffffffu, am_lo, 2);
        float m_hi0 = __shfl_sync(0xffffffffu, am_hi, 0);
        float m_hi1 = __shfl_sync(0xffffffffu, am_hi, 1);
        float m_hi2 = __shfl_sync(0xffffffffu, am_hi, 2);
        if (lane == 0) {
            s_am[wid][0] = __float_as_uint(fmaxf(m_lo0, m_lo1)) & 0x7fffffffu;
            s_am[wid][1] = __float_as_uint(fmaxf(m_lo2, m_hi0)) & 0x7fffffffu;
            s_am[wid][2] = __float_as_uint(fmaxf(m_hi1, m_hi2)) & 0x7fffffffu;
        }
    } else {
        am_lo = pair_reduce_max(am_lo);
        am_hi = pair_reduce_max(am_hi);
        #pragma unroll
        for (int off = 16; off >= STRIDE_G; off >>= 1) {
            am_lo = fmaxf(am_lo, __shfl_xor_sync(0xffffffffu, am_lo, off));
            am_hi = fmaxf(am_hi, __shfl_xor_sync(0xffffffffu, am_hi, off));
        }
        if (lane < STRIDE_G && (lane & 1) == 0) {
            int d_lo = lane >> 1;
            s_am[wid][d_lo] = __float_as_uint(am_lo) & 0x7fffffffu;
            s_am[wid][(N_D32 >> 1) + d_lo] = __float_as_uint(am_hi) & 0x7fffffffu;
        }
    }
    __syncthreads();

    uint8_t* dst_row = fp8_base + th_off * D_PAD;
    if constexpr (D_PAD == 96) {
        uint4 q_lo = make_uint4(0u, 0u, 0u, 0u);
        uint4 q_hi = make_uint4(0u, 0u, 0u, 0u);
        if (lane_active) {
            int d32_lo = (g == 2) ? 1 : 0;
            int d32_hi = (g == 0) ? 1 : 2;
            uint32_t sbu0, inv0, sbu1, inv1;
            rope_mxfp8_scale_from_smem<N_WARPS, N_D32>(s_am, d32_lo, sbu0, inv0);
            rope_mxfp8_scale_from_smem<N_WARPS, N_D32>(s_am, d32_hi, sbu1, inv1);
            if (valid_row) {
                q_lo = ptx_cvt_bf16x16_scaled_to_e4m3x16(v_lo, inv0);
                q_hi = ptx_cvt_bf16x16_scaled_to_e4m3x16(v_hi, inv1);
            }
        }
        int base = lane & ~3;
        int next_g = (g + 1) & 3;
        uint32_t a0 = __shfl_sync(0xffffffffu, q_lo.x, base | next_g);
        uint32_t a1 = __shfl_sync(0xffffffffu, q_lo.y, base | next_g);
        uint32_t a2 = __shfl_sync(0xffffffffu, q_lo.z, base | next_g);
        uint32_t a3 = __shfl_sync(0xffffffffu, q_lo.w, base | next_g);
        uint32_t b0 = __shfl_sync(0xffffffffu, q_hi.x, base | ((g == 1) ? 0 : 1));
        uint32_t b1 = __shfl_sync(0xffffffffu, q_hi.y, base | ((g == 1) ? 0 : 1));
        uint32_t b2 = __shfl_sync(0xffffffffu, q_hi.z, base | ((g == 1) ? 0 : 1));
        uint32_t b3 = __shfl_sync(0xffffffffu, q_hi.w, base | ((g == 1) ? 0 : 1));
        if (valid_lane) {
            u32x8 out = (g == 0)
                ? u32x8{q_lo.x, q_lo.y, q_lo.z, q_lo.w, a0, a1, a2, a3}
                : ((g == 1)
                    ? u32x8{a0, a1, a2, a3, b0, b1, b2, b3}
                    : u32x8{b0, b1, b2, b3, q_hi.x, q_hi.y, q_hi.z, q_hi.w});
            if (is_q) st_global_256_na_efl2(dst_row + g * 32, out);
            else st_global_256_na_ell2(dst_row + g * 32, out);
        }
    } else {
        int d32_lo = g >> 1;
        int d32_hi = (N_D32 >> 1) + d32_lo;
        uint32_t sbu_lo, inv_lo, sbu_hi, inv_hi;
        rope_mxfp8_scale_from_smem<N_WARPS, N_D32>(s_am, d32_lo, sbu_lo, inv_lo);
        rope_mxfp8_scale_from_smem<N_WARPS, N_D32>(s_am, d32_hi, sbu_hi, inv_hi);
        uint4 q_lo = valid_row ? ptx_cvt_bf16x16_scaled_to_e4m3x16(v_lo, inv_lo) : make_uint4(0u, 0u, 0u, 0u);
        uint4 q_hi = valid_row ? ptx_cvt_bf16x16_scaled_to_e4m3x16(v_hi, inv_hi) : make_uint4(0u, 0u, 0u, 0u);
        bool is_odd = (g & 1) != 0;
        uint32_t s0 = is_odd ? q_lo.x : q_hi.x;
        uint32_t s1 = is_odd ? q_lo.y : q_hi.y;
        uint32_t s2 = is_odd ? q_lo.z : q_hi.z;
        uint32_t s3 = is_odd ? q_lo.w : q_hi.w;
        uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 1);
        uint32_t r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
        uint32_t r2 = __shfl_xor_sync(0xffffffffu, s2, 1);
        uint32_t r3 = __shfl_xor_sync(0xffffffffu, s3, 1);
        if (valid_row) {
            u32x8 out = is_odd
                ? u32x8{r0, r1, r2, r3, q_hi.x, q_hi.y, q_hi.z, q_hi.w}
                : u32x8{q_lo.x, q_lo.y, q_lo.z, q_lo.w, r0, r1, r2, r3};
            int dst_col = (is_odd ? d32_hi : d32_lo) * 32;
            if (is_q) st_global_256_na_efl2(dst_row + dst_col, out);
            else st_global_256_na_ell2(dst_row + dst_col, out);
        }
    }

    // Unified warp-packed u32 UE8M0 scale store (pads d32 >= N_D32 with 127u).
    if (wid == 0 && sf_base != nullptr) {
        uint32_t my_sb = 127u;
        if (lane < N_D32) {
            uint32_t inv_tmp;
            rope_mxfp8_scale_from_smem<N_WARPS, N_D32>(s_am, lane, my_sb, inv_tmp);
            my_sb &= 0xffu;
        }
        uint32_t b1 = __shfl_xor_sync(0xffffffffu, my_sb, 1);
        uint32_t p01 = my_sb | (b1 << 8);
        uint32_t p23 = __shfl_xor_sync(0xffffffffu, p01, 2);
        if (lane < SF_STR && (lane & 3) == 0) {
            int64_t sf_off = (static_cast<int64_t>(h) * n_t32 + t32) * SF_STR + lane;
            *reinterpret_cast<uint32_t*>(&sf_base[sf_off]) = p01 | (p23 << 16);
        }
    }
    ptx_pdl_launch_dependents();
}

#define DEF_QK_ROPE_PACK_MXFP8(NAME, DP, SG, MINCTA) \
extern "C" __global__ __launch_bounds__(32 * SG, MINCTA) void NAME( \
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, \
    const __nv_bfloat16* qw, const __nv_bfloat16* kw, \
    const int32_t* pos_ids, const float2* inv_freq_hl, \
    __nv_bfloat16* q_bf16_out, __nv_bfloat16* k_bf16_out, \
    float* q_inv_rms, float* k_inv_rms, \
    uint8_t* q_fp8, uint8_t* sfq, uint8_t* k_fp8, uint8_t* sfk, \
    int T, int Hq, int Hkv, int rotary_dim, int interleaved, float eps, float w_offset \
) { \
    qk_norm_rope_pack_mxfp8_impl<DP, SG>( \
        q_in, k_in, qw, kw, pos_ids, inv_freq_hl, \
        q_bf16_out, k_bf16_out, q_inv_rms, k_inv_rms, \
        q_fp8, sfq, k_fp8, sfk, \
        T, Hq, Hkv, rotary_dim, interleaved, eps, w_offset \
    ); \
}

DEF_QK_ROPE_PACK_MXFP8(mt_qk_norm_rope_pack_mxfp8_d64,   64,  2, 16)
DEF_QK_ROPE_PACK_MXFP8(mt_qk_norm_rope_pack_mxfp8_d96,   96,  4,  8)
DEF_QK_ROPE_PACK_MXFP8(mt_qk_norm_rope_pack_mxfp8_d128, 128,  4,  8)
DEF_QK_ROPE_PACK_MXFP8(mt_qk_norm_rope_pack_mxfp8_d256, 256,  8,  4)
DEF_QK_ROPE_PACK_MXFP8(mt_qk_norm_rope_pack_mxfp8_d512, 512, 16,  2)
