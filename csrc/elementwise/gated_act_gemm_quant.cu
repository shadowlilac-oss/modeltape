// SM121A (Blackwell GB10) Compiler-Fused Gated Activation <-> GEMM/Quantization Kernels.
//   1. Fwd: Single-pass SwiGLU/GeGLU/ReLU^2 -> BF16 `h` (optional) + direct row-quantized GEMM A operand
//      (supports NVFP4 dense/sparse, MXFP8 dense/sparse, AND NVFP4 Adaptive 1.25-pass!).
//   2. Bwd: Single-read 128x128 SMEM-tiled BWD_FUSED_GATED_ACT -> dual (dX + dW) quantized operands
//      for BOTH `dg` and `du`, eliminating BF16 `dg` and `du` DRAM writes AND reads completely!
// Zero duplicated quant logic (reuses csrc/gemm/quant_dual_helpers.cuh). Strict 0B register spills.
#include "common/ptx/ptx_math.cuh"
#include "gemm/quant_dual_helpers.cuh"

#define MT_GLU_SWIGLU 0
#define MT_GLU_GEGLU  1
#define MT_GLU_RELU2  2

__device__ __forceinline__ float mt_glu_eval_fwd(float g, int act_type) {
    if (act_type == MT_GLU_SWIGLU) return fast_silu_f32(g);
    if (act_type == MT_GLU_GEGLU)  return fast_gelu_f32(g);
    float r = fmaxf(g, 0.0f);
    return r * r;
}

__device__ __forceinline__ void mt_glu_eval_bwd(float g, int act_type, float& a, float& da) {
    if (act_type == MT_GLU_SWIGLU) {
        fast_silu_val_and_bwd_f32(g, a, da);
    } else if (act_type == MT_GLU_GEGLU) {
        fast_gelu_val_and_bwd_f32(g, a, da);
    } else {
        float r = fmaxf(g, 0.0f);
        a = r * r;
        da = 2.0f * r;
    }
}

// 1. 0.004ms Strided Amax Estimator for Fused Forward Gated Activation Output `h = act(g) * u`
extern "C" __global__ void mt_fast_amax_gated_fwd(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    float* __restrict__ out_pair,
    int64_t numel, int act_type
) {
    int tid = threadIdx.x;
    float mx = 0.0f;
    int64_t n8 = numel >> 3;
    const uint4* g4 = reinterpret_cast<const uint4*>(g);
    const uint4* u4 = reinterpret_cast<const uint4*>(u);
    auto accum_v4 = [&](uint4 gv, uint4 uv) {
        uint32_t ga[4] = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ua[4] = {uv.x, uv.y, uv.z, uv.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float g0, g1, u0, u1, h0, h1;
            bf16x2_to_f32x2(ga[k], g0, g1);
            bf16x2_to_f32x2(ua[k], u0, u1);
            bf16x2_to_f32x2(f32x2_to_bf16x2(mt_glu_eval_fwd(g0, act_type) * u0, mt_glu_eval_fwd(g1, act_type) * u1), h0, h1);
            mx = fmaxf(mx, fmaxf(fabsf(h0), fabsf(h1)));
        }
    };
    if (numel <= 65536) {
        for (int64_t i = tid; i < n8; i += 256) accum_v4(g4[i], u4[i]);
    } else {
        int64_t step = (n8 + 4095) / 4096;
        for (int s = tid; s < 4096; s += 256) {
            int64_t idx = static_cast<int64_t>(s) * step;
            if (idx < n8) accum_v4(g4[idx], u4[idx]);
        }
        mx *= 1.5f;
    }
    float v = block_reduce_max_256(mx);
    if (tid == 0) {
        float sc = fmaxf(v / 384.0f, 1e-12f);
        out_pair[0] = sc;
        out_pair[1] = 1.0f / sc;
    }
}

// 2. 0.004ms Strided Dual Amax Estimator for Fused Backward Gated Activation `dg, du`
extern "C" __global__ void mt_fast_amax_gated_bwd(
    const __nv_bfloat16* __restrict__ dh,
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    float* __restrict__ sG_pair,
    float* __restrict__ sU_pair,
    int64_t numel, int act_type
) {
    int tid = threadIdx.x;
    float mxg = 0.0f, mxu = 0.0f;
    int64_t n8 = numel >> 3;
    const uint4* d4 = reinterpret_cast<const uint4*>(dh);
    const uint4* g4 = reinterpret_cast<const uint4*>(g);
    const uint4* u4 = reinterpret_cast<const uint4*>(u);
    auto accum_v4 = [&](uint4 dv, uint4 gv, uint4 uv) {
        uint32_t da_a[4] = {dv.x, dv.y, dv.z, dv.w};
        uint32_t ga[4]   = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ua[4]   = {uv.x, uv.y, uv.z, uv.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float d0, d1, g0, g1, u0, u1, a0, p0, a1, p1, dg0, dg1, du0, du1;
            bf16x2_to_f32x2(da_a[k], d0, d1);
            bf16x2_to_f32x2(ga[k], g0, g1);
            bf16x2_to_f32x2(ua[k], u0, u1);
            mt_glu_eval_bwd(g0, act_type, a0, p0);
            mt_glu_eval_bwd(g1, act_type, a1, p1);
            bf16x2_to_f32x2(f32x2_to_bf16x2(d0 * u0 * p0, d1 * u1 * p1), dg0, dg1);
            bf16x2_to_f32x2(f32x2_to_bf16x2(d0 * a0,      d1 * a1),      du0, du1);
            mxg = fmaxf(mxg, fmaxf(fabsf(dg0), fabsf(dg1)));
            mxu = fmaxf(mxu, fmaxf(fabsf(du0), fabsf(du1)));
        }
    };
    if (numel <= 65536) {
        for (int64_t i = tid; i < n8; i += 256) accum_v4(d4[i], g4[i], u4[i]);
    } else {
        int64_t step = (n8 + 4095) / 4096;
        for (int s = tid; s < 4096; s += 256) {
            int64_t idx = static_cast<int64_t>(s) * step;
            if (idx < n8) accum_v4(d4[idx], g4[idx], u4[idx]);
        }
        mxg *= 1.5f;
        mxu *= 1.5f;
    }
    float vg = block_reduce_max_256(mxg);
    __syncthreads();
    float vu = block_reduce_max_256(mxu);
    if (tid == 0) {
        float scg = fmaxf(vg / 384.0f, 1e-12f);
        float scu = fmaxf(vu / 384.0f, 1e-12f);
        if (sG_pair) { sG_pair[0] = scg; sG_pair[1] = 1.0f / scg; }
        if (sU_pair) { sU_pair[0] = scu; sU_pair[1] = 1.0f / scu; }
    }
}

// 3. Fused Forward `FUSED_GATED_ACT` -> Optional BF16 `h` + Direct Row-Quantized GEMM Operand A
//    MODE: 0=NVFP4_D, 1=NVFP4_SP48, 2=MXFP8_D, 3=MXFP8_SP24, 4=NVFP4_ADAPTIVE
template <int MODE>
__device__ __forceinline__ void mt_gated_act_fwd_quant_impl(
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    __nv_bfloat16* __restrict__ h_bf16,
    uint8_t* __restrict__ out_q,
    uint8_t* __restrict__ out_sf,
    uint32_t* __restrict__ out_e,
    uint8_t* __restrict__ out_q2,
    uint8_t* __restrict__ out_sf2,
    float* __restrict__ tile_e_bot,
    float* __restrict__ tile_e_tot,
    const float* __restrict__ scale_pair,
    int R, int K, int R_pad, int K_pad, int tile_rows, int act_type
) {
    int blks16_per_row = K_pad >> 4;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t total = static_cast<int64_t>(R_pad) * blks16_per_row;
    if (tid >= total) return;

    int row = static_cast<int>(tid / blks16_per_row);
    int b16 = static_cast<int>(tid - static_cast<int64_t>(row) * blks16_per_row);
    bool row_val = (row < R);
    int col0 = b16 * 16;

    float gv[16], uv[16], f[16];
    gemm_load_16_bf16_pred(g_in + static_cast<int64_t>(row) * K, col0, K, row_val, gv);
    gemm_load_16_bf16_pred(u_in + static_cast<int64_t>(row) * K, col0, K, row_val, uv);

    u32x8 h_pk;
    uint32_t* h_words = &h_pk.x0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v0 = (row_val && col0 + i * 2     < K) ? (mt_glu_eval_fwd(gv[i * 2],     act_type) * uv[i * 2])     : 0.0f;
        float v1 = (row_val && col0 + i * 2 + 1 < K) ? (mt_glu_eval_fwd(gv[i * 2 + 1], act_type) * uv[i * 2 + 1]) : 0.0f;
        uint32_t w = f32x2_to_bf16x2(v0, v1);
        h_words[i] = w;
        bf16x2_to_f32x2(w, f[i * 2], f[i * 2 + 1]);
    }
    if (h_bf16 != nullptr && row_val && col0 < K) {
        __nv_bfloat16* hp = h_bf16 + static_cast<int64_t>(row) * K + col0;
        if (col0 + 16 <= K) {
            st_global_256_safe(hp, h_pk);
        } else {
            for (int i = 0; i < 16 && col0 + i < K; ++i) hp[i] = __float2bfloat16(f[i]);
        }
    }

    float inv_outer = scale_pair ? scale_pair[1] : 1.0f;
    int row_tile = row / tile_rows;
    int row_in_t = row - row_tile * tile_rows;

    if constexpr (MODE == 4) {
        // NVFP4 Adaptive 1.25-pass (exact parity with mt_quant_nvfp4_adaptive_row)
        float top[8], bot[8];
        float et0, eb0, et1, eb1;
        uint32_t nib0 = ptx_split_48_pairs_l2(&f[0], &top[0], &bot[0], et0, eb0);
        uint32_t nib1 = ptx_split_48_pairs_l2(&f[8], &top[4], &bot[4], et1, eb1);
        uint32_t e8 = nib0 | (nib1 << 4);
        float am_top = 0.0f, am_bot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            am_top = fmaxf(am_top, fabsf(top[i]));
            am_bot = fmaxf(am_bot, fabsf(bot[i]));
        }
        am_top = pair_reduce_max(am_top);
        am_bot = pair_reduce_max(am_bot);
        float inv_sft, inv_sfb;
        uint8_t sf_t = encode_ue4m3(am_top * inv_outer * (1.0f / 6.0f), inv_sft);
        uint8_t sf_b = encode_ue4m3(am_bot * inv_outer * (1.0f / 6.0f), inv_sfb);
        float sc_t = inv_outer * inv_sft;
        float sc_b = inv_outer * inv_sfb;
        uint32_t pt = ptx_cvt_f32x8_to_e2m1x8(
            top[0]*sc_t, top[1]*sc_t, top[2]*sc_t, top[3]*sc_t, top[4]*sc_t, top[5]*sc_t, top[6]*sc_t, top[7]*sc_t);
        uint32_t pb = ptx_cvt_f32x8_to_e2m1x8(
            bot[0]*sc_b, bot[1]*sc_b, bot[2]*sc_b, bot[3]*sc_b, bot[4]*sc_b, bot[5]*sc_b, bot[6]*sc_b, bot[7]*sc_b);
        int64_t fp4_off = static_cast<int64_t>(row) * (K_pad >> 2) + b16 * 4;
        *reinterpret_cast<uint32_t*>(out_q + fp4_off) = pt;
        *reinterpret_cast<uint32_t*>(out_q2 + fp4_off) = pb;

        int num_kt = K_pad >> 8;
        int k_tile = b16 >> 4;
        int64_t tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
        uint32_t e1 = __shfl_xor_sync(0xffffffffu, e8, 1);
        uint32_t e01 = e8 | (e1 << 8);
        uint32_t e23 = __shfl_xor_sync(0xffffffffu, e01, 2);
        if ((b16 & 3) == 0) {
            out_e[(tile_idx * tile_rows + row_in_t) * 4 + ((b16 >> 2) & 3)] = e01 | (e23 << 16);
        }
        uint32_t st0 = sf_t, st1 = __shfl_xor_sync(0xffffffffu, st0, 2);
        uint32_t st01 = st0 | (st1 << 8), st23 = __shfl_xor_sync(0xffffffffu, st01, 4);
        uint32_t sb0 = sf_b, sb1 = __shfl_xor_sync(0xffffffffu, sb0, 2);
        uint32_t sb01 = sb0 | (sb1 << 8), sb23 = __shfl_xor_sync(0xffffffffu, sb01, 4);
        if ((b16 & 7) == 0) {
            int64_t sf_off = (tile_idx * tile_rows + row_in_t) * 8 + ((b16 >> 3) & 1) * 4;
            *reinterpret_cast<uint32_t*>(out_sf + sf_off) = st01 | (st23 << 16);
            *reinterpret_cast<uint32_t*>(out_sf2 + sf_off) = sb01 | (sb23 << 16);
        }
        float eb = eb0 + eb1, et = (et0 + et1) + eb;
        #pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            eb += __shfl_xor_sync(0xffffffffu, eb, off);
            et += __shfl_xor_sync(0xffffffffu, et, off);
        }
        if ((b16 & 15) == 0 && row_val) {
            red_global_add_f32(tile_e_bot + tile_idx, eb);
            red_global_add_f32(tile_e_tot + tile_idx, et);
        }
    } else if constexpr (MODE == 0) {
        // NVFP4 dense (SF_BLK=16, tile_k=128)
        uint32_t p0, p1;
        uint8_t sf_b;
        ptx_quant_16_e2m1_dense<false>(f, inv_outer, 0u, 0u, 0u, p0, p1, sf_b);
        *reinterpret_cast<uint2*>(out_q + static_cast<int64_t>(row) * (K_pad >> 1) + b16 * 8) = make_uint2(p0, p1);
        uint32_t s0 = sf_b, s1 = __shfl_xor_sync(0xffffffffu, s0, 1);
        uint32_t s01 = s0 | (s1 << 8), s23 = __shfl_xor_sync(0xffffffffu, s01, 2);
        if ((b16 & 3) == 0) {
            int64_t tile_idx = static_cast<int64_t>(row_tile) * (K_pad >> 7) + (b16 >> 3);
            *reinterpret_cast<uint32_t*>(out_sf + (tile_idx * tile_rows + row_in_t) * 8 + ((b16 >> 2) & 1) * 4) = s01 | (s23 << 16);
        }
    } else if constexpr (MODE == 1) {
        // NVFP4 4:8 sparse (SF_BLK=32, tile_k=256)
        float kept[8];
        uint32_t e8 = ptx_prune_48_pairs_l2(&f[0], &kept[0]) | (ptx_prune_48_pairs_l2(&f[8], &kept[4]) << 4);
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(kept[i]));
        amax = pair_reduce_max(amax);
        float inv_sf;
        uint8_t sf_b = encode_ue4m3(amax * inv_outer * (1.0f / 6.0f), inv_sf);
        float sc = inv_outer * inv_sf;
        uint32_t pk = ptx_cvt_f32x8_to_e2m1x8(
            kept[0]*sc, kept[1]*sc, kept[2]*sc, kept[3]*sc, kept[4]*sc, kept[5]*sc, kept[6]*sc, kept[7]*sc);
        *reinterpret_cast<uint32_t*>(out_q + static_cast<int64_t>(row) * (K_pad >> 2) + b16 * 4) = pk;
        int64_t tile_idx = static_cast<int64_t>(row_tile) * (K_pad >> 8) + (b16 >> 4);
        uint32_t e1 = __shfl_xor_sync(0xffffffffu, e8, 1);
        uint32_t e01 = e8 | (e1 << 8), e23 = __shfl_xor_sync(0xffffffffu, e01, 2);
        if ((b16 & 3) == 0) out_e[(tile_idx * tile_rows + row_in_t) * 4 + ((b16 >> 2) & 3)] = e01 | (e23 << 16);
        uint32_t s0 = sf_b, s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
        uint32_t s01 = s0 | (s1 << 8), s23 = __shfl_xor_sync(0xffffffffu, s01, 4);
        if ((b16 & 7) == 0) *reinterpret_cast<uint32_t*>(out_sf + (tile_idx * tile_rows + row_in_t) * 8 + ((b16 >> 3) & 1) * 4) = s01 | (s23 << 16);
    } else if constexpr (MODE == 2) {
        // MXFP8 dense (SF_BLK=32, tile_k=64)
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
        amax = pair_reduce_max(amax);
        float inv_sf;
        uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
        u32x4 pk = {
            gemm_pack_e4m3x4<false>(f[0],  f[1],  f[2],  f[3],  inv_sf, 0u, 0u, 0u, 0u),
            gemm_pack_e4m3x4<false>(f[4],  f[5],  f[6],  f[7],  inv_sf, 0u, 0u, 0u, 0u),
            gemm_pack_e4m3x4<false>(f[8],  f[9],  f[10], f[11], inv_sf, 0u, 0u, 0u, 0u),
            gemm_pack_e4m3x4<false>(f[12], f[13], f[14], f[15], inv_sf, 0u, 0u, 0u, 0u),
        };
        st_global_128_ef(out_q + static_cast<int64_t>(row) * K_pad + b16 * 16, pk);
        uint32_t s0 = sf_b, s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
        if ((b16 & 3) == 0) {
            int64_t tile_idx = static_cast<int64_t>(row_tile) * (K_pad >> 6) + (b16 >> 2);
            *reinterpret_cast<uint32_t*>(out_sf + (tile_idx * tile_rows + row_in_t) * 4) = s0 | (s1 << 8);
        }
    } else {
        // MXFP8 2:4 sparse (SF_BLK=64, tile_k=128)
        float kept[8];
        uint32_t e16 = ptx_prune_24_elems_abs(&f[0], &kept[0])
                     | (ptx_prune_24_elems_abs(&f[4], &kept[2]) << 4)
                     | (ptx_prune_24_elems_abs(&f[8], &kept[4]) << 8)
                     | (ptx_prune_24_elems_abs(&f[12], &kept[6]) << 12);
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(kept[i]));
        amax = quad_reduce_max(amax);
        float inv_sf;
        uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
        uint32_t p0 = gemm_pack_e4m3x4<false>(kept[0], kept[1], kept[2], kept[3], inv_sf, 0u, 0u, 0u, 0u);
        uint32_t p1 = gemm_pack_e4m3x4<false>(kept[4], kept[5], kept[6], kept[7], inv_sf, 0u, 0u, 0u, 0u);
        *reinterpret_cast<uint2*>(out_q + static_cast<int64_t>(row) * (K_pad >> 1) + b16 * 8) = make_uint2(p0, p1);
        int64_t tile_idx = static_cast<int64_t>(row_tile) * (K_pad >> 7) + (b16 >> 3);
        uint32_t e_hi = __shfl_xor_sync(0xffffffffu, e16, 1);
        if ((b16 & 1) == 0) out_e[(tile_idx * tile_rows + row_in_t) * 4 + ((b16 >> 1) & 3)] = e16 | (e_hi << 16);
        uint32_t s0 = sf_b, s1 = __shfl_xor_sync(0xffffffffu, s0, 4);
        if ((b16 & 7) == 0) *reinterpret_cast<uint32_t*>(out_sf + (tile_idx * tile_rows + row_in_t) * 4) = s0 | (s1 << 8);
    }
}

#define DEFINE_GA_FWD_Q(NAME, MODE_C) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* h_bf16, \
    uint8_t* out_q, uint8_t* out_sf, uint32_t* out_e, \
    uint8_t* out_q2, uint8_t* out_sf2, float* e_bot, float* e_tot, const float* sp, \
    int R, int K, int R_pad, int K_pad, int tile_rows, int act_type \
) { \
    mt_gated_act_fwd_quant_impl<MODE_C>( \
        g, u, h_bf16, out_q, out_sf, out_e, out_q2, out_sf2, e_bot, e_tot, sp, \
        R, K, R_pad, K_pad, tile_rows, act_type); \
}

DEFINE_GA_FWD_Q(mt_gated_act_fwd_q_nvfp4_d,    0)
DEFINE_GA_FWD_Q(mt_gated_act_fwd_q_nvfp4_sp,   1)
DEFINE_GA_FWD_Q(mt_gated_act_fwd_q_mxfp8_d,    2)
DEFINE_GA_FWD_Q(mt_gated_act_fwd_q_mxfp8_sp,   3)
DEFINE_GA_FWD_Q(mt_gated_act_fwd_q_nvfp4_adap, 4)

// 4. Fused Backward `BWD_FUSED_GATED_ACT` -> Dual (dX + dW) Quantized Operands for BOTH `dg` & `du`!
//    Dynamic SMEM = 2 * 128 * 136 * 2 = 69,632 B (68 KB <= 99 KB). ZERO BF16 `dg`/`du` DRAM traffic!
template <int DX_MODE, int DW_MODE>
__device__ __forceinline__ void mt_gated_act_bwd_dual_quant_impl(
    const __nv_bfloat16* __restrict__ dh,
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    uint8_t* __restrict__ g_dx_q, uint8_t* __restrict__ g_dx_sf, uint32_t* __restrict__ g_dx_e, const float* __restrict__ g_dx_sp,
    uint8_t* __restrict__ g_dw_q, uint8_t* __restrict__ g_dw_sf, uint32_t* __restrict__ g_dw_e, const float* __restrict__ g_dw_sp,
    uint8_t* __restrict__ u_dx_q, uint8_t* __restrict__ u_dx_sf, uint32_t* __restrict__ u_dx_e, const float* __restrict__ u_dx_sp,
    uint8_t* __restrict__ u_dw_q, uint8_t* __restrict__ u_dw_sf, uint32_t* __restrict__ u_dw_e, const float* __restrict__ u_dw_sp,
    int M, int N,
    int M_pad_dx, int K_pad_dx, int tm_dx_g, int tm_dx_u,
    int M_pad_dw, int K_pad_dw, int tm_dw_g, int tm_dw_u,
    uint32_t seed_dx_g, uint32_t seed_dw_g, uint32_t seed_dx_u, uint32_t seed_dw_u,
    int act_type
) {
    extern __shared__ __align__(128) uint16_t sMem[];
    uint16_t* sTileG = sMem;
    uint16_t* sTileU = sMem + 128 * 136;

    int c_blk = blockIdx.x;
    int r_blk = blockIdx.y;
    int tid = threadIdx.x;
    int c_off = (tid & 15) * 8;
    int r0 = tid >> 4;
    int gc0 = c_blk * 128 + c_off;

    // Single coalesced load of 128x128 (dh, g, u) -> compute dg & du in registers -> store into sTileG & sTileU
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int rl = r0 + it * 16;
        int gr = r_blk * 128 + rl;
        uint4 vg = make_uint4(0u, 0u, 0u, 0u);
        uint4 vu = make_uint4(0u, 0u, 0u, 0u);
        if (gr < M) {
            int64_t off = static_cast<int64_t>(gr) * N + gc0;
            uint32_t dw[4], gw[4], uw[4];
            if (gc0 + 8 <= N && (((reinterpret_cast<uintptr_t>(dh + off) | reinterpret_cast<uintptr_t>(g_in + off) | reinterpret_cast<uintptr_t>(u_in + off)) & 15u) == 0u)) {
                u32x4 ld = ld_global_128_ef(dh + off);   dw[0]=ld.x0; dw[1]=ld.x1; dw[2]=ld.x2; dw[3]=ld.x3;
                u32x4 lg = ld_global_128_ef(g_in + off); gw[0]=lg.x0; gw[1]=lg.x1; gw[2]=lg.x2; gw[3]=lg.x3;
                u32x4 lu = ld_global_128_ef(u_in + off); uw[0]=lu.x0; uw[1]=lu.x1; uw[2]=lu.x2; uw[3]=lu.x3;
            } else {
                uint16_t td[8], tg[8], tu[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int gc = gc0 + j;
                    bool ok = (gc < N);
                    td[j] = ok ? __bfloat16_as_ushort(dh[static_cast<int64_t>(gr) * N + gc]) : 0u;
                    tg[j] = ok ? __bfloat16_as_ushort(g_in[static_cast<int64_t>(gr) * N + gc]) : 0u;
                    tu[j] = ok ? __bfloat16_as_ushort(u_in[static_cast<int64_t>(gr) * N + gc]) : 0u;
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    dw[k] = static_cast<uint32_t>(td[k*2]) | (static_cast<uint32_t>(td[k*2+1]) << 16);
                    gw[k] = static_cast<uint32_t>(tg[k*2]) | (static_cast<uint32_t>(tg[k*2+1]) << 16);
                    uw[k] = static_cast<uint32_t>(tu[k*2]) | (static_cast<uint32_t>(tu[k*2+1]) << 16);
                }
            }
            uint32_t og[4], ou[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float d0, d1, g0, g1, u0, u1, a0, p0, a1, p1;
                bf16x2_to_f32x2(dw[k], d0, d1);
                bf16x2_to_f32x2(gw[k], g0, g1);
                bf16x2_to_f32x2(uw[k], u0, u1);
                mt_glu_eval_bwd(g0, act_type, a0, p0);
                mt_glu_eval_bwd(g1, act_type, a1, p1);
                og[k] = f32x2_to_bf16x2(d0 * u0 * p0, d1 * u1 * p1);
                ou[k] = f32x2_to_bf16x2(d0 * a0,      d1 * a1);
            }
            vg = make_uint4(og[0], og[1], og[2], og[3]);
            vu = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
        *reinterpret_cast<uint4*>(&sTileG[rl * 136 + c_off]) = vg;
        *reinterpret_cast<uint4*>(&sTileU[rl * 136 + c_off]) = vu;
    }
    __syncthreads();

    // Emit dual (dX + dW) quantized operands for dg (from sTileG) and du (from sTileU)
    dual_emit_dx_row<DX_MODE, true>(sTileG, g_dx_q, g_dx_sf, g_dx_e, g_dx_sp, M_pad_dx, K_pad_dx, tm_dx_g, r_blk, c_blk, seed_dx_g);
    dual_emit_dw_col<DW_MODE, true>(sTileG, g_dw_q, g_dw_sf, g_dw_e, g_dw_sp, M_pad_dw, K_pad_dw, tm_dw_g, r_blk, c_blk, seed_dw_g);
    dual_emit_dx_row<DX_MODE, true>(sTileU, u_dx_q, u_dx_sf, u_dx_e, u_dx_sp, M_pad_dx, K_pad_dx, tm_dx_u, r_blk, c_blk, seed_dx_u);
    dual_emit_dw_col<DW_MODE, true>(sTileU, u_dw_q, u_dw_sf, u_dw_e, u_dw_sp, M_pad_dw, K_pad_dw, tm_dw_u, r_blk, c_blk, seed_dw_u);
}

#define DEFINE_GA_BWD_DUAL(NAME, DX_M, DW_M) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* dh, const __nv_bfloat16* g, const __nv_bfloat16* u, \
    uint8_t* g_dx_q, uint8_t* g_dx_sf, uint32_t* g_dx_e, const float* g_dx_sp, \
    uint8_t* g_dw_q, uint8_t* g_dw_sf, uint32_t* g_dw_e, const float* g_dw_sp, \
    uint8_t* u_dx_q, uint8_t* u_dx_sf, uint32_t* u_dx_e, const float* u_dx_sp, \
    uint8_t* u_dw_q, uint8_t* u_dw_sf, uint32_t* u_dw_e, const float* u_dw_sp, \
    int M, int N, int M_pad_dx, int K_pad_dx, int tm_dx_g, int tm_dx_u, \
    int M_pad_dw, int K_pad_dw, int tm_dw_g, int tm_dw_u, \
    uint32_t seed_dx_g, uint32_t seed_dw_g, uint32_t seed_dx_u, uint32_t seed_dw_u, \
    int act_type \
) { \
    mt_gated_act_bwd_dual_quant_impl<DX_M, DW_M>( \
        dh, g, u, g_dx_q, g_dx_sf, g_dx_e, g_dx_sp, g_dw_q, g_dw_sf, g_dw_e, g_dw_sp, \
        u_dx_q, u_dx_sf, u_dx_e, u_dx_sp, u_dw_q, u_dw_sf, u_dw_e, u_dw_sp, \
        M, N, M_pad_dx, K_pad_dx, tm_dx_g, tm_dx_u, M_pad_dw, K_pad_dw, tm_dw_g, tm_dw_u, \
        seed_dx_g, seed_dw_g, seed_dx_u, seed_dw_u, act_type); \
}

DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_nvfp4sp_mxfp8sp, 1, 3)
DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_nvfp4d_nvfp4d,   0, 0)
DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_nvfp4sp_nvfp4sp, 1, 1)
DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_mxfp8d_mxfp8d,   2, 2)
DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_mxfp8sp_mxfp8sp, 3, 3)

// 5. Single-Read Forward Gated Act -> Dual Row (fwd GEMM A) + Col (bwd dW GEMM B) Quantizer!
//    Computes h = act(g) * u into a single 128x128 SMEM tile (34 KB), emits BOTH row-wise fwd A
//    and col-wise bwd B in one pass, and NEVER writes or reads BF16 `h` in DRAM!
template <int MODE>
__device__ __forceinline__ void mt_gated_act_fwd_dual_quant_impl(
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    uint8_t* __restrict__ fwd_q, uint8_t* __restrict__ fwd_sf, const float* __restrict__ sp,
    uint8_t* __restrict__ bwd_q, uint8_t* __restrict__ bwd_sf,
    int M, int K,
    int M_pad_fwd, int K_pad_fwd, int tm_fwd,
    int K_pad_bwd, int M_pad_bwd,
    int act_type
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    int c_blk = blockIdx.x;
    int r_blk = blockIdx.y;
    int tid = threadIdx.x;
    int c_off = (tid & 15) * 8;
    int r0 = tid >> 4;
    int gc0 = c_blk * 128 + c_off;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int rl = r0 + it * 16;
        int gr = r_blk * 128 + rl;
        uint4 vh = make_uint4(0u, 0u, 0u, 0u);
        if (gr < M) {
            int64_t off = static_cast<int64_t>(gr) * K + gc0;
            uint32_t gw[4], uw[4];
            if (gc0 + 8 <= K && (((reinterpret_cast<uintptr_t>(g_in + off) | reinterpret_cast<uintptr_t>(u_in + off)) & 15u) == 0u)) {
                u32x4 lg = ld_global_128_ef(g_in + off); gw[0]=lg.x0; gw[1]=lg.x1; gw[2]=lg.x2; gw[3]=lg.x3;
                u32x4 lu = ld_global_128_ef(u_in + off); uw[0]=lu.x0; uw[1]=lu.x1; uw[2]=lu.x2; uw[3]=lu.x3;
            } else {
                uint16_t tg[8], tu[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int gc = gc0 + j;
                    bool ok = (gc < K);
                    tg[j] = ok ? __bfloat16_as_ushort(g_in[static_cast<int64_t>(gr) * K + gc]) : 0u;
                    tu[j] = ok ? __bfloat16_as_ushort(u_in[static_cast<int64_t>(gr) * K + gc]) : 0u;
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    gw[k] = static_cast<uint32_t>(tg[k * 2]) | (static_cast<uint32_t>(tg[k * 2 + 1]) << 16);
                    uw[k] = static_cast<uint32_t>(tu[k * 2]) | (static_cast<uint32_t>(tu[k * 2 + 1]) << 16);
                }
            }
            uint32_t oh[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float g0, g1, u0, u1;
                bf16x2_to_f32x2(gw[k], g0, g1);
                bf16x2_to_f32x2(uw[k], u0, u1);
                oh[k] = f32x2_to_bf16x2(mt_glu_eval_fwd(g0, act_type) * u0, mt_glu_eval_fwd(g1, act_type) * u1);
            }
            vh = make_uint4(oh[0], oh[1], oh[2], oh[3]);
        }
        *reinterpret_cast<uint4*>(&sTile[rl * 136 + c_off]) = vh;
    }
    __syncthreads();

    dual_emit_dx_row<MODE, false>(sTile, fwd_q, fwd_sf, nullptr, sp, M_pad_fwd, K_pad_fwd, tm_fwd, r_blk, c_blk, 0u);
    dual_emit_dw_col<MODE, false>(sTile, bwd_q, bwd_sf, nullptr, sp, K_pad_bwd, M_pad_bwd, 128, r_blk, c_blk, 0u);
}

#define DEFINE_GA_FWD_DUAL(NAME, MODE_C) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* g, const __nv_bfloat16* u, \
    uint8_t* fwd_q, uint8_t* fwd_sf, const float* sp, \
    uint8_t* bwd_q, uint8_t* bwd_sf, \
    int M, int K, int M_pad_fwd, int K_pad_fwd, int tm_fwd, int K_pad_bwd, int M_pad_bwd, int act_type \
) { \
    mt_gated_act_fwd_dual_quant_impl<MODE_C>( \
        g, u, fwd_q, fwd_sf, sp, bwd_q, bwd_sf, \
        M, K, M_pad_fwd, K_pad_fwd, tm_fwd, K_pad_bwd, M_pad_bwd, act_type); \
}

DEFINE_GA_FWD_DUAL(mt_gated_act_fwd_dual_q_nvfp4_d, 0)
DEFINE_GA_FWD_DUAL(mt_gated_act_fwd_dual_q_mxfp8_d, 2)
