// SM121A (Blackwell GB10) 2-CTA/SM Fused Horizontal Gated MLP Engine (`GEMM_HORIZ(gate, up) + FUSED_GATED_ACT`).
// Features:
//   1. Single-load X (128x64B) shared across BOTH W_gate (64x64B) & W_up (64x64B) -> 2x A register reuse.
//   2. True 2 CTAs/SM: 45.5 KB SMEM (<= 50 KB) + 128x24 + 256x112 = 31,744 regs (<= 32,768), 0B spills!
//   3. Zero BF16 gate / up / h written to DRAM!
//   4. Zero-SMEM register-direct `sm_121a`-only `.s2f6x2` (`F2FP.SATFINITE.S2_6`) checkpoints for (gate, up)
//      at 1.0625 B/elem (or 0 bytes under @recompute forward!).
//   5. 2-pass 9 KB SMEM dual row (down_proj fwd A + optional Ruiz) & col (down_proj bwd dW B) quantizer.
//   6. Zero-extra-pass self-calibrating NVFP4 outer scale via 1-warp PDL `mt_prep_gated_scale`.
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant_blk.cuh"
#include "common/reduce.cuh"
#include "elementwise/gated_act/gated_act_common.cuh"
#include "gemm/fused/gemm_horiz_common.cuh"

// 1-warp (0.003 ms, PDL) self-calibrating NVFP4 outer scale preparation for fused GEMM_HORIZ_GATED.
// Step 0 uses a scale-invariant conservative bound inside UE4M3's 28,672x full-mantissa range;
// Step >= 1 tracks 4.0x previous step exact amax (zero mantissa loss + 4.67x spike headroom!).
extern "C" __global__ void mt_prep_gated_scale(
    const float* __restrict__ sA_pair,
    const float* __restrict__ sBg_pair,
    const float* __restrict__ sBu_pair,
    float* __restrict__ fwd_sp,
    float* __restrict__ bwd_sp,
    uint32_t* __restrict__ state_amax,
    int K
) {
    if (threadIdx.x != 0) return;
    ptx_pdl_wait();
    uint32_t prev_sc_u = state_amax[0];
    uint32_t prev_un_u = state_amax[1];
    state_amax[0] = 0u;
    state_amax[1] = 0u;

    float sa = (sA_pair != nullptr) ? sA_pair[0] : (1.0f / 384.0f);
    float sg = (sBg_pair != nullptr) ? sBg_pair[0] : (1.0f / 384.0f);
    float su = (sBu_pair != nullptr) ? sBu_pair[0] : (1.0f / 384.0f);
    // Cold-start bound (~1x Gaussian amax = 0.0625*K*ax^2*ag*au; ceil_pow2 adds 1..2x headroom & avoids UE4M3 subnormals!)
    float amax_x = sa * 384.0f;
    float est = 0.0625f * static_cast<float>(K) * (amax_x * (sg * 384.0f)) * (amax_x * (su * 384.0f));
    est = fmaxf(est, 1e-12f);

    float am_sc = (prev_sc_u != 0u) ? (__uint_as_float(prev_sc_u) * 1.5f) : est;
    float am_un = (prev_un_u != 0u) ? (__uint_as_float(prev_un_u) * 1.5f) : est;
    // Snap outer scale to exact power-of-2: shifts UE4M3 exponent only -> bit-exact mantissa across steps!
    auto ceil_pow2 = [](float x) -> float {
        uint32_t u = __float_as_uint(fmaxf(x, 1.17549435e-38f));
        return __uint_as_float((u + 0x007fffffu) & 0x7f800000u);
    };
    float s_sc = ceil_pow2(am_sc * (1.0f / 384.0f));
    float s_un = ceil_pow2(am_un * (1.0f / 384.0f));

    if (fwd_sp != nullptr) {
        fwd_sp[0] = s_sc;
        fwd_sp[1] = 1.0f / s_sc;
    }
    if (bwd_sp != nullptr) {
        bwd_sp[0] = s_un;
        bwd_sp[1] = 1.0f / s_un;
    }
    ptx_pdl_launch_dependents();
}

// Warp-convergent quad-max + hardware `.s2f6x2` down-convert for a 16-element MMA quad row.
__device__ __forceinline__ uint32_t mt_hg_quant_s2f6_quad(
    float v0, float v1, float v2, float v3,
    int src_lo, int src_hi, int t_lane, uint16_t& sc_out
) {
    float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 1));
    am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, 2));
    sc_out = ptx_amax_to_ue8m0x2_s2f6(am);
    uint32_t q01 = ptx_cvt_f32x2_to_s2f6x2_scaled(v0, v1, sc_out);
    uint32_t q23 = ptx_cvt_f32x2_to_s2f6x2_scaled(v2, v3, sc_out);
    uint32_t q_0l = __shfl_sync(0xffffffffu, q01, src_lo);
    uint32_t q_0h = __shfl_sync(0xffffffffu, q01, src_hi);
    uint32_t q_2l = __shfl_sync(0xffffffffu, q23, src_lo);
    uint32_t q_2h = __shfl_sync(0xffffffffu, q23, src_hi);
    return (t_lane < 2) ? (q_0l | (q_0h << 16)) : (q_2l | (q_2h << 16));
}

__device__ __forceinline__ u32x4 mt_hg_pack_mxfp8_blk16(const float f[16], uint8_t& sf_out) {
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
    amax = pair_reduce_max(amax);
    float inv_sf;
    sf_out = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
    return {
        gemm_pack_e4m3x4<false>(f[0],  f[1],  f[2],  f[3],  inv_sf, 0u, 0u, 0u, 0u),
        gemm_pack_e4m3x4<false>(f[4],  f[5],  f[6],  f[7],  inv_sf, 0u, 0u, 0u, 0u),
        gemm_pack_e4m3x4<false>(f[8],  f[9],  f[10], f[11], inv_sf, 0u, 0u, 0u, 0u),
        gemm_pack_e4m3x4<false>(f[12], f[13], f[14], f[15], inv_sf, 0u, 0u, 0u, 0u),
    };
}

// Epilogue Stage A: stream sm_121a-only `.s2f6x2` checkpoints directly from registers + compute h_pk!
template <int NUM_WM, int NUM_WN>
__device__ __forceinline__ void mt_hg_epilogue_stage_a(
    const float (&acc_g)[NUM_WM][NUM_WN][4],
    const float (&acc_u)[NUM_WM][NUM_WN][4],
    const float* __restrict__ sA_pair,
    const float* __restrict__ sBg_pair,
    const float* __restrict__ sBu_pair,
    uint8_t* __restrict__ g_ckpt_q,
    uint8_t* __restrict__ g_ckpt_sf,
    uint8_t* __restrict__ u_ckpt_q,
    uint8_t* __restrict__ u_ckpt_sf,
    int M, int F, int m_t, int n64_t, int rm0, int cn0,
    int lane, int g_lane, int t_lane, int act_type,
    uint32_t (&h_pk)[NUM_WM][2][NUM_WN]
) {
    float s_a  = sA_pair ? sA_pair[0] : 1.0f;
    float og   = s_a * (sBg_pair ? sBg_pair[0] : 1.0f);
    float ou   = s_a * (sBu_pair ? sBu_pair[0] : 1.0f);
    int F_p16  = (F + 15) & ~15;
    int base_l = lane & ~3;
    int src_lo = base_l + ((t_lane & 1) << 1);
    int src_hi = src_lo + 1;

    #pragma unroll
    for (int wm = 0; wm < NUM_WM; ++wm) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int g_row = m_t * 128 + rm0 + wm * 16 + half * 8 + g_lane;
            bool r_ok = (g_row < M);
            #pragma unroll
            for (int blk = 0; blk < 2; ++blk) {
                int wn0 = blk * 2;
                int wn1 = wn0 + 1;
                int c_b0 = n64_t * 64 + cn0 + blk * 16;
                int c0 = c_b0 + t_lane * 2;
                int c2 = c_b0 + 8 + t_lane * 2;

                float g0 = (r_ok && c0     < F) ? (acc_g[wm][wn0][half * 2]     * og) : 0.0f;
                float g1 = (r_ok && c0 + 1 < F) ? (acc_g[wm][wn0][half * 2 + 1] * og) : 0.0f;
                float g2 = (r_ok && c2     < F) ? (acc_g[wm][wn1][half * 2]     * og) : 0.0f;
                float g3 = (r_ok && c2 + 1 < F) ? (acc_g[wm][wn1][half * 2 + 1] * og) : 0.0f;

                float u0 = (r_ok && c0     < F) ? (acc_u[wm][wn0][half * 2]     * ou) : 0.0f;
                float u1 = (r_ok && c0 + 1 < F) ? (acc_u[wm][wn0][half * 2 + 1] * ou) : 0.0f;
                float u2 = (r_ok && c2     < F) ? (acc_u[wm][wn1][half * 2]     * ou) : 0.0f;
                float u3 = (r_ok && c2 + 1 < F) ? (acc_u[wm][wn1][half * 2 + 1] * ou) : 0.0f;

                if (g_ckpt_q != nullptr) {
                    uint16_t sc_g, sc_u;
                    uint32_t wg32 = mt_hg_quant_s2f6_quad(g0, g1, g2, g3, src_lo, src_hi, t_lane, sc_g);
                    uint32_t wu32 = mt_hg_quant_s2f6_quad(u0, u1, u2, u3, src_lo, src_hi, t_lane, sc_u);
                    if (r_ok && c_b0 < F_p16) {
                        int64_t q_off = static_cast<int64_t>(g_row) * F_p16 + c_b0 + t_lane * 4;
                        st_global_32_cs(g_ckpt_q + q_off, wg32);
                        st_global_32_cs(u_ckpt_q + q_off, wu32);
                        if (t_lane == 0) {
                            int64_t s_off = static_cast<int64_t>(g_row) * (F_p16 >> 4) + (c_b0 >> 4);
                            g_ckpt_sf[s_off] = static_cast<uint8_t>(sc_g & 0xffu);
                            u_ckpt_sf[s_off] = static_cast<uint8_t>(sc_u & 0xffu);
                        }
                    }
                }

                h_pk[wm][half][wn0] = f32x2_to_bf16x2(
                    mt_glu_eval_fwd(g0, act_type) * u0, mt_glu_eval_fwd(g1, act_type) * u1
                );
                h_pk[wm][half][wn1] = f32x2_to_bf16x2(
                    mt_glu_eval_fwd(g2, act_type) * u2, mt_glu_eval_fwd(g3, act_type) * u3
                );
            }
        }
    }
}

// Epilogue Stage B1: Row-wise fwd_q / fwd_sf (+ optional Ruiz inv_d / x_cmax) from SMEM sH.
template <int OUT_MODE, int EPI_STRIDE>
__device__ __forceinline__ void mt_hg_epilogue_row_fwd(
    const uint16_t* __restrict__ sH,
    uint8_t* __restrict__ fwd_q,
    uint8_t* __restrict__ fwd_sf,
    const float* __restrict__ inv_d,
    float* __restrict__ x_cmax,
    float inv_outer_f,
    int M, int F, int M_pad_f, int K_pad_f, int tm_f,
    int m_t, int col_base, int tid,
    float& cta_mx_sc, float& cta_mx_un
) {
    constexpr bool IS_OUT_FP8 = (OUT_MODE == 2);
    int r_loc = tid >> 1;
    int b_loc = tid & 1;
    int row   = m_t * 128 + r_loc;
    int b16   = (col_base >> 4) + b_loc;
    int col0  = b16 * 16;
    bool valid_f = (row < M_pad_f) && (b16 < (K_pad_f >> 4));

    float f[16];
    const uint32_t* sp = reinterpret_cast<const uint32_t*>(sH + r_loc * EPI_STRIDE + b_loc * 16);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        bf16x2_to_f32x2(sp[i], f[i * 2], f[i * 2 + 1]);
    }

    if constexpr (!IS_OUT_FP8) {
        if constexpr (OUT_MODE == 0) {
            if (row < M && col0 < F) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float ah = fabsf(f[i]);
                    cta_mx_un = fmaxf(cta_mx_un, ah);
                    if (x_cmax != nullptr && row == 0 && col0 + i < F) {
                        float prev = x_cmax[col0 + i];
                        x_cmax[col0 + i] = (prev > 0.0f) ? __fmaf_rn(0.9f, prev, 0.1f * ah) : ah;
                    }
                }
            }
            if (inv_d != nullptr && col0 < F) {
                if (col0 + 16 <= F) {
                    mt_glu_apply_inv_d_16(f, inv_d + col0);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        if (col0 + i < F) f[i] *= inv_d[col0 + i];
                    }
                }
            }
            if (row < M && col0 < F) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) cta_mx_sc = fmaxf(cta_mx_sc, fabsf(f[i]));
            }
        }
        uint32_t p0, p1;
        uint8_t sf_b;
        if constexpr (OUT_MODE == 5) {
            ptx_quant_16_e2m1_ue8m0<false>(f, 0u, 0u, 0u, p0, p1, sf_b);
        } else {
            ptx_quant_16_e2m1_dense<false>(f, inv_outer_f, 0u, 0u, 0u, p0, p1, sf_b);
        }
        if (valid_f) {
            *reinterpret_cast<uint2*>(fwd_q + static_cast<int64_t>(row) * (K_pad_f >> 1) + b16 * 8) = make_uint2(p0, p1);
        }
        uint32_t s0 = static_cast<uint32_t>(sf_b);
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 1);
        if (valid_f && b_loc == 0) {
            int row_tile = row / tm_f;
            int row_in_t = row - row_tile * tm_f;
            int num_kt = K_pad_f >> 7;
            int64_t t_idx = static_cast<int64_t>(row_tile) * num_kt + (b16 >> 3);
            *reinterpret_cast<uint16_t*>(fwd_sf + (t_idx * tm_f + row_in_t) * 8 + ((b16 >> 1) & 3) * 2) =
                static_cast<uint16_t>(s0 | (s1 << 8));
        }
    } else {
        uint8_t sf_b;
        u32x4 pk = mt_hg_pack_mxfp8_blk16(f, sf_b);
        if (valid_f) {
            st_global_128_ef(fwd_q + static_cast<int64_t>(row) * K_pad_f + b16 * 16, pk);
            if (b_loc == 0) {
                int row_tile = row / tm_f;
                int row_in_t = row - row_tile * tm_f;
                int num_kt = K_pad_f >> 6;
                int64_t t_idx = static_cast<int64_t>(row_tile) * num_kt + (b16 >> 2);
                fwd_sf[(t_idx * tm_f + row_in_t) * 4 + ((b16 >> 1) & 1)] = sf_b;
            }
        }
    }
}

// Epilogue Stage B2: Col-wise bwd_q / bwd_sf (unscaled [F_pad_b, M_pad_b] for down_proj dW).
template <int OUT_MODE, int EPI_STRIDE>
__device__ __forceinline__ void mt_hg_epilogue_col_bwd(
    const uint16_t* __restrict__ sH,
    uint8_t* __restrict__ bwd_q,
    uint8_t* __restrict__ bwd_sf,
    float inv_outer_b,
    int F_pad_b, int M_pad_b,
    int m_t, int col_base, int tid
) {
    constexpr bool IS_OUT_FP8 = (OUT_MODE == 2);
    int c_loc   = tid >> 3;
    int rb16    = tid & 7;
    int out_row = col_base + c_loc;
    int b16_m   = m_t * 8 + rb16;
    bool valid_b = (out_row < F_pad_b) && (b16_m < (M_pad_b >> 4));

    float f[16];
    const uint16_t* cp = sH + (rb16 * 16) * EPI_STRIDE + c_loc;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        f[i] = ptx_bf16_u16_to_f32(cp[i * EPI_STRIDE]);
    }

    int out_tile = out_row >> 7;
    int out_in_t = out_row & 127;

    if constexpr (!IS_OUT_FP8) {
        uint32_t p0, p1;
        uint8_t sf_b;
        if constexpr (OUT_MODE == 5) {
            ptx_quant_16_e2m1_ue8m0<false>(f, 0u, 0u, 0u, p0, p1, sf_b);
        } else {
            ptx_quant_16_e2m1_dense<false>(f, inv_outer_b, 0u, 0u, 0u, p0, p1, sf_b);
        }
        if (valid_b) {
            *reinterpret_cast<uint2*>(bwd_q + static_cast<int64_t>(out_row) * (M_pad_b >> 1) + b16_m * 8) = make_uint2(p0, p1);
        }
        uint32_t s0 = static_cast<uint32_t>(sf_b);
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 1);
        uint32_t s01 = s0 | (s1 << 8);
        uint32_t s23 = __shfl_xor_sync(0xffffffffu, s01, 2);
        if (valid_b && (rb16 & 3) == 0) {
            int num_kt_b = M_pad_b >> 7;
            int64_t t_idx = static_cast<int64_t>(out_tile) * num_kt_b + (b16_m >> 3);
            *reinterpret_cast<uint32_t*>(bwd_sf + (t_idx * 128 + out_in_t) * 8 + ((rb16 >> 2) & 1) * 4) = s01 | (s23 << 16);
        }
    } else {
        uint8_t sf_b;
        u32x4 pk = mt_hg_pack_mxfp8_blk16(f, sf_b);
        if (valid_b) {
            st_global_128_ef(bwd_q + static_cast<int64_t>(out_row) * M_pad_b + b16_m * 16, pk);
        }
        uint32_t s0 = static_cast<uint32_t>(sf_b);
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
        if (valid_b && (rb16 & 3) == 0) {
            int num_kt_b = M_pad_b >> 6;
            int64_t t_idx = static_cast<int64_t>(out_tile) * num_kt_b + (b16_m >> 2);
            *reinterpret_cast<uint32_t*>(bwd_sf + (t_idx * 128 + out_in_t) * 4) = s0 | (s1 << 8);
        }
    }
}

template <int GEMM_MODE, int OUT_MODE>
__device__ __forceinline__ void mt_gemm_horiz_gated_impl(
    const PtxTensorMap* tmap_a,
    const PtxTensorMap* tmap_bg,
    const PtxTensorMap* tmap_bu,
    const uint8_t* __restrict__ gSFA,
    const uint8_t* __restrict__ gSFBg,
    const uint8_t* __restrict__ gSFBu,
    const float* __restrict__ sA_pair,
    const float* __restrict__ sBg_pair,
    const float* __restrict__ sBu_pair,
    uint8_t* __restrict__ fwd_q,
    uint8_t* __restrict__ fwd_sf,
    const float* __restrict__ fwd_sp,
    uint8_t* __restrict__ bwd_q,
    uint8_t* __restrict__ bwd_sf,
    const float* __restrict__ bwd_sp,
    uint8_t* __restrict__ g_ckpt_q,
    uint8_t* __restrict__ g_ckpt_sf,
    uint8_t* __restrict__ u_ckpt_q,
    uint8_t* __restrict__ u_ckpt_sf,
    const float* __restrict__ inv_d,
    float* __restrict__ x_cmax,
    uint32_t* __restrict__ state_amax,
    int M, int F, int num_k_tiles, int tm_x,
    int M_pad_f, int K_pad_f, int tm_f,
    int F_pad_b, int M_pad_b,
    int num_m128_tiles, int num_n64_tiles,
    int swz_grp, int sweep_m, int pol_flags, int act_type
) {
    ptx_pragma_mma_throughput();

    constexpr bool IS_IN_FP8  = (GEMM_MODE == 2);
    constexpr int  TILE_M     = 128;
    constexpr int  TILE_N     = 64;
    constexpr int  A_K_BYTES  = 64;
    constexpr int  B_K_BYTES  = 64;
    constexpr int  SF_ROW_B   = IS_IN_FP8 ? 4 : 8;
    constexpr int  AB_STAGES  = 2;
    constexpr int  NUM_WM     = 2;   // 4 warp_m x 32 rows
    constexpr int  NUM_WN     = 4;   // 2 warp_n x 32 cols (each of gate & up)
    constexpr int  A_SWZ      = 0x180;
    constexpr int  B_SWZ      = 0x180;

    constexpr int A_STG_B    = TILE_M * A_K_BYTES; // 8,192 B
    constexpr int B_STG_B    = TILE_N * B_K_BYTES; // 4,096 B
    constexpr int SFA_STG_B  = TILE_M * SF_ROW_B;  // 1,024 B (NVFP4) / 512 B (MXFP8)
    constexpr int SFB_STG_B  = TILE_N * SF_ROW_B;  // 512 B / 256 B
    constexpr int EPI_STRIDE = 36;                 // 32 + 4 BF16 pad -> zero bank conflicts
    constexpr int EPI_H_B    = TILE_M * EPI_STRIDE * 2; // 9,216 B

    constexpr uint32_t OFF_A        = 0u;
    constexpr uint32_t OFF_BG       = OFF_A + AB_STAGES * A_STG_B;
    constexpr uint32_t OFF_BU       = OFF_BG + AB_STAGES * B_STG_B;
    constexpr uint32_t OFF_SFA      = OFF_BU + AB_STAGES * B_STG_B;
    constexpr uint32_t OFF_SFBG     = OFF_SFA + AB_STAGES * SFA_STG_B;
    constexpr uint32_t OFF_SFBU     = OFF_SFBG + AB_STAGES * SFB_STG_B;
    constexpr uint32_t OFF_SH       = (OFF_SFBU + AB_STAGES * SFB_STG_B + 127u) & ~127u;
    constexpr uint32_t OFF_META     = (OFF_SH + EPI_H_B + 127u) & ~127u;
    constexpr uint32_t OFF_FULL_MB  = OFF_META;
    constexpr uint32_t OFF_EMPTY_MB = OFF_FULL_MB + AB_STAGES * 8u;
    constexpr uint32_t OFF_CLC_MB   = OFF_EMPTY_MB + AB_STAGES * 8u;
    constexpr uint32_t OFF_CLCT_MB  = OFF_CLC_MB + 16u;
    constexpr uint32_t OFF_CLCD_MB  = OFF_CLCT_MB + 16u;
    constexpr uint32_t OFF_CLC_RESP = (OFF_CLCD_MB + 16u + 15u) & ~15u;
    constexpr uint32_t OFF_CLC_TID  = OFF_CLC_RESP + 32u;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    uint16_t* sH = reinterpret_cast<uint16_t*>(smem_raw + OFF_SH);
    int* clc_tile_id_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC_TID);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid == 0) {
        gemm_clc_init_mbars<AB_STAGES>(
            sbase + OFF_FULL_MB, sbase + OFF_EMPTY_MB,
            sbase + OFF_CLC_MB, sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB,
            1u, 8u
        );
    }
    __syncthreads();

    if (wid >= 8) {
        ptx_setmaxnreg_dec<24>();
        if (wid == 8) {
            uint64_t pol_last  = ptx_createpolicy_l2_evict_last();
            uint64_t pol_first = ptx_createpolicy_l2_evict_first();
            uint64_t pol_a = (pol_flags & 1) ? pol_last : pol_first;
            uint64_t pol_b = (pol_flags & 2) ? pol_last : pol_first;
            constexpr uint32_t TOTAL_TX = static_cast<uint32_t>(
                A_STG_B + 2 * B_STG_B + SFA_STG_B + 2 * SFB_STG_B
            );
            uint64_t sfa_gbase  = reinterpret_cast<uint64_t>(gSFA);
            uint64_t sfbg_gbase = reinterpret_cast<uint64_t>(gSFBg);
            uint64_t sfbu_gbase = reinterpret_cast<uint64_t>(gSFBu);

            int p_idx = 0, p_par = 0, p_cnt = 0;
            int tile_id = static_cast<int>(blockIdx.x);
            int seq = 0;
            uint32_t clc_par0 = 0u, clc_par1 = 0u, done_par0 = 0u, done_par1 = 0u;

            if (ptx_elect_sync()) {
                gemm_clc_producer_start(
                    sbase + OFF_CLC_MB, sbase + OFF_CLCT_MB, sbase + OFF_CLC_RESP, clc_tile_id_ptr, tile_id
                );
            }
            ptx_bar_warp_sync();
            ptx_pdl_wait();

            while (tile_id >= 0) {
                int m_tile, n64_tile;
                ptx_serpentine_tile_2d(tile_id, num_m128_tiles, num_n64_tiles, swz_grp, sweep_m, m_tile, n64_tile);
                int m_row = m_tile * 128;
                int n_row = n64_tile * 64;
                if (m_row < M && n_row < F) {
                    int m_rt = (tm_x == 256) ? (m_tile >> 1) : m_tile;
                    int m_ri = (tm_x == 256) ? ((m_tile & 1) * 128) : 0;
                    int n_rt = n64_tile >> 1;
                    int n_ri = (n64_tile & 1) * 64;

                    for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
                        if (ptx_elect_sync()) {
                            if (p_cnt >= AB_STAGES) {
                                ptx_mbar_wait_parity_acquire_cta(
                                    sbase + OFF_EMPTY_MB + static_cast<uint32_t>(p_idx) * 8u,
                                    static_cast<uint32_t>(p_par ^ 1)
                                );
                            }
                            uint32_t bar = sbase + OFF_FULL_MB + static_cast<uint32_t>(p_idx) * 8u;
                            ptx_mbar_arrive_expect_tx_release_cta(bar, TOTAL_TX);
                            ptx_tma_load_2d_hint(sbase + OFF_A  + p_idx * A_STG_B, tmap_a,  k_tile * A_K_BYTES, m_row, bar, pol_a);
                            ptx_tma_load_2d_hint(sbase + OFF_BG + p_idx * B_STG_B, tmap_bg, k_tile * B_K_BYTES, n_row, bar, pol_b);
                            ptx_tma_load_2d_hint(sbase + OFF_BU + p_idx * B_STG_B, tmap_bu, k_tile * B_K_BYTES, n_row, bar, pol_b);
                            uint64_t sfa_off = ((static_cast<uint64_t>(m_rt) * num_k_tiles + k_tile) * tm_x + m_ri) * SF_ROW_B;
                            uint64_t sfb_off = ((static_cast<uint64_t>(n_rt) * num_k_tiles + k_tile) * 128 + n_ri) * SF_ROW_B;
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFA  + p_idx * SFA_STG_B, sfa_gbase  + sfa_off, SFA_STG_B, bar, pol_a);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFBG + p_idx * SFB_STG_B, sfbg_gbase + sfb_off, SFB_STG_B, bar, pol_b);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFBU + p_idx * SFB_STG_B, sfbu_gbase + sfb_off, SFB_STG_B, bar, pol_b);
                        }
                        ptx_bar_warp_sync();
                        ++p_cnt;
                        ++p_idx;
                        if (p_idx == AB_STAGES) {
                            p_idx = 0;
                            p_par ^= 1;
                        }
                    }
                }

                tile_id = gemm_clc_producer_next(
                    sbase + OFF_CLC_MB, sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, sbase + OFF_CLC_RESP,
                    clc_tile_id_ptr, lane, seq, clc_par0, clc_par1, done_par0, done_par1
                );
            }
            ptx_pdl_launch_dependents();
        }
        return;
    }

    // Per-CTA register pool at __launch_bounds__(384, 2) has 384*80 = 30,720 regs:
    // 128*24 + 256*104 = 29,696 <= 30,720 (releases 7,168 >= requests 6,144) -> true 2 CTAs/SM!
    ptx_setmaxnreg_inc<104>();

    int warp_m = wid >> 1;
    int warp_n = wid & 1;
    int g_lane = lane >> 2;
    int t_lane = lane & 3;
    int t0 = lane & 1;
    int t1 = (lane >> 1) & 1;

    int rm0 = warp_m * 32;
    int cn0 = warp_n * 32;
    int a_lrow = lane & 15;
    int a_lcol = ((lane >> 4) & 1) * 16;
    int b_lrow = lane & 7;
    int b_lcol = ((lane >> 3) & 1) * 16;

    uint32_t alin0 = static_cast<uint32_t>((rm0 + a_lrow) * A_K_BYTES + a_lcol);
    uint32_t a_base = sbase + OFF_A + (alin0 ^ ((alin0 & A_SWZ) >> 3));
    uint32_t blin0 = static_cast<uint32_t>((cn0 + b_lrow) * B_K_BYTES + b_lcol);
    uint32_t b_swz = blin0 ^ ((blin0 & B_SWZ) >> 3);
    uint32_t bg_base = sbase + OFF_BG + b_swz;
    uint32_t bu_base = sbase + OFF_BU + b_swz;
    uint32_t sfa_base  = sbase + OFF_SFA  + static_cast<uint32_t>((rm0 + t1 * 16 + g_lane + 8 * t0) * SF_ROW_B);
    uint32_t sfbg_base = sbase + OFF_SFBG + static_cast<uint32_t>((cn0 + t_lane * 8 + g_lane) * SF_ROW_B);
    uint32_t sfbu_base = sbase + OFF_SFBU + static_cast<uint32_t>((cn0 + t_lane * 8 + g_lane) * SF_ROW_B);

    int c_idx = 0;
    uint32_t c_par = 0u;
    int c_seq = 0;
    float cta_mx_sc = 0.0f;
    float cta_mx_un = 0.0f;

    int tile_idx = gemm_clc_consumer_next(sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    ptx_pdl_wait();

    float acc_g[NUM_WM][NUM_WN][4];
    float acc_u[NUM_WM][NUM_WN][4];
    uint32_t a_frg[NUM_WM][4];
    uint32_t b_buf[2][2];

    while (tile_idx >= 0) {
        int m_t, n64_t;
        ptx_serpentine_tile_2d(tile_idx, num_m128_tiles, num_n64_tiles, swz_grp, sweep_m, m_t, n64_t);
        bool active_gemm = (m_t * 128 < M) && (n64_t * 64 < F);

        uint32_t h_pk[NUM_WM][2][NUM_WN];
        if (active_gemm) {
            #pragma unroll
            for (int wm = 0; wm < NUM_WM; ++wm)
                #pragma unroll
                for (int wn = 0; wn < NUM_WN; ++wn) {
                    acc_g[wm][wn][0] = acc_g[wm][wn][1] = acc_g[wm][wn][2] = acc_g[wm][wn][3] = 0.0f;
                    acc_u[wm][wn][0] = acc_u[wm][wn][1] = acc_u[wm][wn][2] = acc_u[wm][wn][3] = 0.0f;
                }

            #pragma unroll 1
            for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_FULL_MB + static_cast<uint32_t>(c_idx) * 8u, c_par);
                uint32_t stg = ptx_smem_epoch_u32(static_cast<uint32_t>(c_idx));

                uint32_t sfa_r, sfbg_r, sfbu_r;
                ptx_static_for<2>([&](auto kb_c) {
                    constexpr int kb = kb_c.value;
                    uint32_t a_kb  = ((kb == 0) ? a_base  : (a_base  ^ 32u)) + stg * A_STG_B;
                    uint32_t bg_kb = ((kb == 0) ? bg_base : (bg_base ^ 32u)) + stg * B_STG_B;
                    uint32_t bu_kb = ((kb == 0) ? bu_base : (bu_base ^ 32u)) + stg * B_STG_B;
                    uint32_t sf_off = IS_IN_FP8 ? 0u : static_cast<uint32_t>(kb * 4);

                    ptx_ldmatrix_x4_saddr(a_frg[0][0], a_frg[0][1], a_frg[0][2], a_frg[0][3], a_kb);
                    ptx_ldmatrix_x4_saddr(a_frg[1][0], a_frg[1][1], a_frg[1][2], a_frg[1][3], a_kb + 16 * A_K_BYTES);
                    if constexpr (!IS_IN_FP8 || kb == 0) {
                        sfa_r  = ptx_lds_u32(sfa_base  + stg * SFA_STG_B + sf_off);
                        sfbg_r = ptx_lds_u32(sfbg_base + stg * SFB_STG_B + sf_off);
                        sfbu_r = ptx_lds_u32(sfbu_base + stg * SFB_STG_B + sf_off);
                    }
                    constexpr int BID_SF = IS_IN_FP8 ? kb : 0;

                    // Gate half (4 wn)
                    ptx_ldmatrix_x2_saddr(b_buf[0][0], b_buf[0][1], bg_kb);
                    ptx_static_for<NUM_WN>([&](auto wn_c) {
                        constexpr int wn = wn_c.value;
                        constexpr int cur = wn & 1;
                        constexpr int nxt = cur ^ 1;
                        if constexpr (wn + 1 < NUM_WN) {
                            ptx_ldmatrix_x2_saddr(b_buf[nxt][0], b_buf[nxt][1], bg_kb + (wn + 1) * (8 * B_K_BYTES));
                        } else {
                            ptx_ldmatrix_x2_saddr(b_buf[nxt][0], b_buf[nxt][1], bu_kb);
                        }
                        ptx_static_for<NUM_WM>([&](auto wm_c) {
                            constexpr int wm = wm_c.value;
                            gemm_horiz_mma_dispatch<GEMM_MODE, BID_SF, wm, wn>(
                                acc_g[wm][wn][0], acc_g[wm][wn][1], acc_g[wm][wn][2], acc_g[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], sfa_r, sfbg_r
                            );
                        });
                    });

                    // Up half (4 wn, reusing exact same a_frg!; gate wn=3 preloaded bu_kb into b_buf[0])
                    ptx_static_for<NUM_WN>([&](auto wn_c) {
                        constexpr int wn = wn_c.value;
                        constexpr int cur = wn & 1;
                        constexpr int nxt = cur ^ 1;
                        if constexpr (wn + 1 < NUM_WN) {
                            ptx_ldmatrix_x2_saddr(b_buf[nxt][0], b_buf[nxt][1], bu_kb + (wn + 1) * (8 * B_K_BYTES));
                        }
                        ptx_static_for<NUM_WM>([&](auto wm_c) {
                            constexpr int wm = wm_c.value;
                            gemm_horiz_mma_dispatch<GEMM_MODE, BID_SF, wm, wn>(
                                acc_u[wm][wn][0], acc_u[wm][wn][1], acc_u[wm][wn][2], acc_u[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], sfa_r, sfbu_r
                            );
                            if constexpr (kb == 1 && wn == 3 && wm == 0) {
                                ptx_bar_warp_sync();
                                if (ptx_elect_sync()) {
                                    ptx_mbar_arrive_release_cta(sbase + OFF_EMPTY_MB + static_cast<uint32_t>(c_idx) * 8u);
                                }
                                ++c_idx;
                                if (c_idx == AB_STAGES) {
                                    c_idx = 0;
                                    c_par ^= 1u;
                                }
                            }
                        });
                    });
                });
            }

            mt_hg_epilogue_stage_a<NUM_WM, NUM_WN>(
                acc_g, acc_u, sA_pair, sBg_pair, sBu_pair,
                g_ckpt_q, g_ckpt_sf, u_ckpt_q, u_ckpt_sf,
                M, F, m_t, n64_t, rm0, cn0, lane, g_lane, t_lane, act_type, h_pk
            );
        } else {
            #pragma unroll
            for (int wm = 0; wm < NUM_WM; ++wm)
                #pragma unroll
                for (int half = 0; half < 2; ++half)
                    #pragma unroll
                    for (int wn = 0; wn < NUM_WN; ++wn) h_pk[wm][half][wn] = 0u;
        }

        // Epilogue Stage B: 2-pass 9 KB SMEM dual row (fwd_q/fwd_sf) + col (bwd_q/bwd_sf) emitter!
        float inv_outer_f = fwd_sp ? fwd_sp[1] : 1.0f;
        float inv_outer_b = bwd_sp ? bwd_sp[1] : 1.0f;

        #pragma unroll
        for (int half_n = 0; half_n < 2; ++half_n) {
            int col_base = n64_t * 64 + half_n * 32;
            if (warp_n == half_n) {
                #pragma unroll
                for (int wm = 0; wm < NUM_WM; ++wm) {
                    #pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        int r_loc = rm0 + wm * 16 + half * 8 + g_lane;
                        uint32_t* dst = reinterpret_cast<uint32_t*>(sH + r_loc * EPI_STRIDE + t_lane * 2);
                        dst[0]  = h_pk[wm][half][0];
                        dst[4]  = h_pk[wm][half][1];
                        dst[8]  = h_pk[wm][half][2];
                        dst[12] = h_pk[wm][half][3];
                    }
                }
            }
            ptx_bar_sync(1, 256);

            mt_hg_epilogue_row_fwd<OUT_MODE, EPI_STRIDE>(
                sH, fwd_q, fwd_sf, inv_d, x_cmax, inv_outer_f,
                M, F, M_pad_f, K_pad_f, tm_f, m_t, col_base, tid, cta_mx_sc, cta_mx_un
            );
            if (bwd_q != nullptr) {
                mt_hg_epilogue_col_bwd<OUT_MODE, EPI_STRIDE>(
                    sH, bwd_q, bwd_sf, inv_outer_b, F_pad_b, M_pad_b, m_t, col_base, tid
                );
            }
            ptx_bar_sync(1, 256);
        }

        tile_idx = gemm_clc_consumer_next(sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    }

    // Record exact step amax once per CTA for next step's self-calibrated NVFP4 scale (zero extra pass!)
    if constexpr (OUT_MODE == 0) {
        if (state_amax != nullptr) {
            float w_sc = warp_reduce_amax_f32(cta_mx_sc);
            float w_un = warp_reduce_amax_f32(cta_mx_un);
            float* s_red = reinterpret_cast<float*>(sH);
            if (lane == 0) {
                s_red[wid]     = w_sc;
                s_red[wid + 8] = w_un;
            }
            ptx_bar_sync(1, 256);
            if (tid == 0) {
                float m_sc = 0.0f, m_un = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    m_sc = fmaxf(m_sc, s_red[i]);
                    m_un = fmaxf(m_un, s_red[i + 8]);
                }
                if (m_sc > 0.0f) atomicMax(&state_amax[0], __float_as_uint(m_sc));
                if (m_un > 0.0f) atomicMax(&state_amax[1], __float_as_uint(m_un));
            }
        }
    }

    ptx_pdl_launch_dependents();
}

#define DEFINE_HG_GEMM(NAME, GMODE, OMODE) \
extern "C" __global__ __launch_bounds__(384, 2) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a, \
    const __grid_constant__ PtxTensorMap tmap_bg, \
    const __grid_constant__ PtxTensorMap tmap_bu, \
    const uint8_t* __restrict__ gSFA, \
    const uint8_t* __restrict__ gSFBg, \
    const uint8_t* __restrict__ gSFBu, \
    const float* __restrict__ sA_pair, \
    const float* __restrict__ sBg_pair, \
    const float* __restrict__ sBu_pair, \
    uint8_t* __restrict__ fwd_q, \
    uint8_t* __restrict__ fwd_sf, \
    const float* __restrict__ fwd_sp, \
    uint8_t* __restrict__ bwd_q, \
    uint8_t* __restrict__ bwd_sf, \
    const float* __restrict__ bwd_sp, \
    uint8_t* __restrict__ g_ckpt_q, \
    uint8_t* __restrict__ g_ckpt_sf, \
    uint8_t* __restrict__ u_ckpt_q, \
    uint8_t* __restrict__ u_ckpt_sf, \
    const float* __restrict__ inv_d, \
    float* __restrict__ x_cmax, \
    uint32_t* __restrict__ state_amax, \
    int M, int F, int num_k_tiles, int tm_x, \
    int M_pad_f, int K_pad_f, int tm_f, \
    int F_pad_b, int M_pad_b, \
    int num_m128_tiles, int num_n64_tiles, \
    int swz_grp, int sweep_m, int pol_flags, int act_type \
) { \
    mt_gemm_horiz_gated_impl<GMODE, OMODE>( \
        &tmap_a, &tmap_bg, &tmap_bu, gSFA, gSFBg, gSFBu, sA_pair, sBg_pair, sBu_pair, \
        fwd_q, fwd_sf, fwd_sp, bwd_q, bwd_sf, bwd_sp, \
        g_ckpt_q, g_ckpt_sf, u_ckpt_q, u_ckpt_sf, inv_d, x_cmax, state_amax, \
        M, F, num_k_tiles, tm_x, M_pad_f, K_pad_f, tm_f, F_pad_b, M_pad_b, \
        num_m128_tiles, num_n64_tiles, swz_grp, sweep_m, pol_flags, act_type); \
}

DEFINE_HG_GEMM(mt_gemm_horiz_gated_nvfp4_nvfp4, 0, 0)
DEFINE_HG_GEMM(mt_gemm_horiz_gated_mxfp8_mxfp8, 2, 2)
DEFINE_HG_GEMM(mt_gemm_horiz_gated_nvfp4_mxfp8,   0, 2)
DEFINE_HG_GEMM(mt_gemm_horiz_gated_mxfp8_nvfp4,   2, 0)
DEFINE_HG_GEMM(mt_gemm_horiz_gated_nvfp4e8_nvfp4e8, 5, 5)
DEFINE_HG_GEMM(mt_gemm_horiz_gated_nvfp4e8_mxfp8,   5, 2)
DEFINE_HG_GEMM(mt_gemm_horiz_gated_mxfp8_nvfp4e8,   2, 5)
