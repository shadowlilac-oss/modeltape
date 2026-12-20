#pragma once
// Shared SM121A (Blackwell GB10) Tensor Core BF16 Gather-Sparse Flex-Attention helpers.
// Consolidates L2-hinted swizzled BF16 async gathers, EF 256-bit Q/dO+Delta+dsink loaders,
// HMMA.16816.F32 score/dP GEMM tiles (N_WARP_D = 1, 2, 4), and bank-free pipelined UBLKRED.F32 scatter.

#include "attention/gather/gather_epilogue.cuh"

template <int ROWS, int D_PAD, int NTHR = 256>
__device__ __forceinline__ void gs_bf16_gather_rows_async(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    const int32_t* __restrict__ sIdx_slot,
    int H_k, int hk, int D_in, bool fast_aligned, int tid
) {
    constexpr int V8_PR = D_PAD / 8;
    constexpr int TOT = ROWS * V8_PR;
    constexpr int N_IT = (TOT + NTHR - 1) / NTHR;
    if (fast_aligned) {
        uint32_t s_base = ptx_smem_u32(s_dst);
        uint64_t pol_el = (D_PAD >= 128) ? ptx_createpolicy_l2_evict_last() : 0ull;
        #pragma unroll
        for (int it = 0; it < N_IT; ++it) {
            int i = it * NTHR + tid;
            if constexpr ((TOT % NTHR) != 0) {
                if (i >= TOT) break;
            }
            int r = i / V8_PR;
            int c = (i - r * V8_PR) * 8;
            int tok = sIdx_slot[r];
            uint32_t dp = s_base + static_cast<uint32_t>(swz_bf16_strip64(r, c, ROWS) * 2);
            bool ok = (tok >= 0 && c < D_in);
            const __nv_bfloat16* sp = ok ? (g_src + (static_cast<int64_t>(tok) * H_k + hk) * D_in + c) : g_src;
            int sb = ok ? 16 : 0;
            if constexpr (D_PAD >= 128) {
                ptx_cp_async_cg_16_saddr_l2_256b_hint_pred(dp, sp, sb, pol_el);
            } else {
                ptx_cp_async_cg_16_saddr_pred(dp, sp, sb);
            }
        }
        ptx_cp_async_commit();
    } else {
        for (int i = tid; i < TOT; i += NTHR) {
            int r = i / V8_PR;
            int c = (i - r * V8_PR) * 8;
            int tok = sIdx_slot[r];
            __nv_bfloat16* dp = s_dst + swz_bf16_strip64(r, c, ROWS);
            if (tok >= 0) {
                const __nv_bfloat16* sp = g_src + (static_cast<int64_t>(tok) * H_k + hk) * D_in;
                uint32_t u[4] = {0u, 0u, 0u, 0u};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint16_t lo = (c + 2 * j < D_in)     ? __bfloat16_as_ushort(sp[c + 2 * j])     : 0u;
                    uint16_t hi = (c + 2 * j + 1 < D_in) ? __bfloat16_as_ushort(sp[c + 2 * j + 1]) : 0u;
                    u[j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
                *reinterpret_cast<uint4*>(dp) = make_uint4(u[0], u[1], u[2], u[3]);
            } else {
                *reinterpret_cast<uint4*>(dp) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        ptx_cp_async_commit();
    }
}

// 1-shot Q loader using LDG.256.EF.EFL2 (stops streaming Q from evicting K/V/dK/dV out of 24 MB L2).
template <int HM, int D_PAD, int NTHR = 256>
__device__ __forceinline__ void gs_bf16_load_heads_smem(
    __nv_bfloat16* __restrict__ s_dst,
    const __nv_bfloat16* __restrict__ g_src,
    int q_tok, int H_q, int q_head_base, int hm_len, int D_in, int tid
) {
    constexpr int V16_PR = D_PAD / 16;
    constexpr int TOT = HM * V16_PR;
    #pragma unroll
    for (int i = tid; i < TOT; i += NTHR) {
        int r = i / V16_PR;
        int c = (i - r * V16_PR) * 16;
        if (r < hm_len) {
            const __nv_bfloat16* rp = g_src + (static_cast<int64_t>(q_tok) * H_q + q_head_base + r) * D_in + c;
            u32x8 v = gs_load_bf16x16(rp, c, D_in);
            *reinterpret_cast<uint4*>(s_dst + swz_bf16_strip64(r, c, HM))     = make_uint4(v.x0, v.x1, v.x2, v.x3);
            *reinterpret_cast<uint4*>(s_dst + swz_bf16_strip64(r, c + 8, HM)) = make_uint4(v.x4, v.x5, v.x6, v.x7);
        } else {
            *reinterpret_cast<uint4*>(s_dst + swz_bf16_strip64(r, c, HM))     = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(s_dst + swz_bf16_strip64(r, c + 8, HM)) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Fused dO -> sdO + Delta = dot(dO, O) + LSE_log2 + d_sink prologue (eliminates standalone delta_dsink!).
template <int HM, int DV_PAD, int NWARP>
__device__ __forceinline__ void gs_bf16_load_do_delta_dsink(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ O_fwd,
    const float* __restrict__ LSE_log2,
    const __nv_bfloat16* __restrict__ sink,
    float* __restrict__ d_sink_f32,
    __nv_bfloat16* __restrict__ sdO,
    float* __restrict__ sL,
    float* __restrict__ sD,
    int q_tok, int H_q, int q_head_base, int hm_len, int D_v, int wid, int lane
) {
    constexpr int N16 = DV_PAD / 16;
    static_assert(N16 <= 32, "DV_PAD <= 512 required for single-warp row dot");
    constexpr int SH_START = (N16 > 16) ? 16 : ((N16 > 8) ? 8 : ((N16 > 4) ? 4 : 2));
    bool has_sink = (sink != nullptr && d_sink_f32 != nullptr);
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();
    for (int h = wid; h < HM; h += NWARP) {
        float dot = 0.0f;
        if (lane < N16) {
            int c0 = lane * 16;
            if (h < hm_len) {
                int64_t off = (static_cast<int64_t>(q_tok) * H_q + q_head_base + h) * D_v + c0;
                u32x8 v  = gs_load_bf16x16(dO + off, c0, D_v);
                u32x8 ov = gs_load_bf16x16(O_fwd + off, c0, D_v);
                *reinterpret_cast<uint4*>(sdO + swz_bf16_strip64(h, c0, HM))     = make_uint4(v.x0, v.x1, v.x2, v.x3);
                *reinterpret_cast<uint4*>(sdO + swz_bf16_strip64(h, c0 + 8, HM)) = make_uint4(v.x4, v.x5, v.x6, v.x7);
                dot = ptx_bf16x2_dot_acc_f32(v.x0, ov.x0, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x1, ov.x1, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x2, ov.x2, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x3, ov.x3, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x4, ov.x4, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x5, ov.x5, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x6, ov.x6, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x7, ov.x7, dot);
            } else {
                *reinterpret_cast<uint4*>(sdO + swz_bf16_strip64(h, c0, HM))     = make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sdO + swz_bf16_strip64(h, c0 + 8, HM)) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        #pragma unroll
        for (int sh = SH_START; sh >= 1; sh >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, sh);
        }
        if (lane == 0) {
            if (h < hm_len) {
                int hq = q_head_base + h;
                float lse_h = LSE_log2[static_cast<int64_t>(q_tok) * H_q + hq];
                sL[h] = lse_h;
                sD[h] = dot;
                if (has_sink && lse_h > -1e20f) {
                    float p_sink = fast_ex2_f32(__bfloat162float(sink[hq]) * LOG2E_F - lse_h);
                    red_global_add_f32_noftz_hint(&d_sink_f32[hq], -p_sink * dot, pol_el);
                }
            } else {
                sL[h] = -1e30f;
                sD[h] = 0.0f;
            }
        }
    }
}

template <int HM, int BK, int D_PER_W, int N_WARP_D, int N_WARP_K = 2>
__device__ __forceinline__ void gs_bf16_hmma_qk_tile(
    float (&acc)[4][2],
    const __nv_bfloat16* __restrict__ sA,
    const __nv_bfloat16* __restrict__ sB,
    float* __restrict__ sRed,
    int w_h0, int w_hlen, int wm, int wk, int wd, int d_w0, int lane
) {
    int a_lr = lane & 15;
    int a_lc = ((lane >> 4) & 1) * 8;
    int b_lr = lane & 7;
    int b_lc = ((lane >> 3) & 1) * 8;
    if (w_hlen > 0) {
        int b_r0 = wk * 16 + b_lr;
        #pragma unroll
        for (int d = 0; d < D_PER_W; d += 16) {
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3;
            ldmatrix_x4(a0, a1, a2, a3, sA + swz_bf16_strip64(w_h0 + a_lr, d_w0 + d + a_lc, HM));
            ldmatrix_x2(b0, b1, sB + swz_bf16_strip64(b_r0,     d_w0 + d + b_lc, BK));
            ldmatrix_x2(b2, b3, sB + swz_bf16_strip64(b_r0 + 8, d_w0 + d + b_lc, BK));
            mma_m16n8k16_bf16(acc[0][0], acc[1][0], acc[2][0], acc[3][0], a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16(acc[0][1], acc[1][1], acc[2][1], acc[3][1], a0, a1, a2, a3, b2, b3);
        }
    }
    if constexpr (N_WARP_D == 2) {
        int pair_id = wm * N_WARP_K + wk;
        gs_reduce_wd2_sred<2, 1, true>(acc, sRed, pair_id, wd, pair_id + 1, lane);
    } else if constexpr (N_WARP_D == 4) {
        int grp_id = wm * N_WARP_K + wk;
        gs_reduce_wd4_sred<2, 1, true>(acc, sRed, grp_id, wd, grp_id + 1, lane);
    }
}
