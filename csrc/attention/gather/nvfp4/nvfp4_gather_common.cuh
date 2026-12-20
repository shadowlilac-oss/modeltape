#pragma once
// Shared SM121A (Blackwell GB10) Gather-Sparse NVFP4 (OMMA.SF.16864 + QMMA.SF.16832) helpers.
// Supports general decoupled MLA up to (DK_PAD=576, DV_PAD=512), 4-lane TID_B=0..3 double-buffered
// OMMA.SF.16864, L2::256B hinted async FP4+SF gathers with runtime D_real tail-skip,
// hoisted !has_softcap score paths, 2-slot Hardware CLC, and dual prologue quantizers.

#include "attention/gather/gather_epilogue.cuh"
#include "attention/gather/gather_fp8_qmma.cuh"

static constexpr float GS_NV4_INV_PS2 = 1.0f / 36.0f;

__device__ __forceinline__ int gs_nv4_swz32(int r, int cb, int rows) {
    int st = cb >> 5;
    int ci = cb & 31;
    return st * (rows * 32) + r * 32 + (ci ^ (((r >> 2) & 1) << 4));
}

template <int NTHR>
__device__ __forceinline__ void gs_cta_sync() {
    if constexpr (NTHR == 32) {
        ptx_bar_warp_sync();
    } else {
        __syncthreads();
    }
}

template <int NTHR>
__device__ __forceinline__ bool gs_cta_any(bool cond) {
    if constexpr (NTHR == 32) {
        return __any_sync(0xffffffffu, cond);
    } else {
        return ptx_bar_cta_red_or_pred(cond);
    }
}

// ----------------------------------------------------------------------------
// 1. 2-Slot Non-Warp-Specialized Hardware CLC Scheduler (64B SMEM, 16B-aligned)
//    +0..15:  clc_mb[2]   (16B, cluster-scoped async TX from CLC hardware)
//    +16..47: clc_resp[2] (32B, 16B-aligned cancel response slots)
//    +48..51: clc_next    (4B, broadcast next bid; -1 = terminate)
//    +52..63: clc_state   (12B, tid==0 private [slot, par0, par1] -> 0 live regs!)
// ----------------------------------------------------------------------------
static constexpr int GS_NV4_CLC_SMEM_B = 64;

template <int NTHR>
__device__ __forceinline__ void gs_nv4_clc_init(uint32_t clc_base, uint32_t* clc_meta, int tid) {
    if (tid == 0) {
        ptx_mbar_init(clc_base + 0u, 1u);
        ptx_mbar_init(clc_base + 8u, 1u);
        clc_meta[1] = 0u;
        clc_meta[2] = 0u;
        clc_meta[3] = 0u;
    }
    ptx_fence_mbarrier_init_cluster();
    gs_cta_sync<NTHR>();
    if (tid == 0) {
        ptx_mbar_arrive_expect_tx_relaxed_cluster(clc_base + 0u, 16u);
        ptx_clc_try_cancel_selfcast(clc_base + 16u, clc_base + 0u);
    }
}

template <int NTHR>
__device__ __forceinline__ int gs_nv4_clc_next(uint32_t clc_base, uint32_t* clc_meta, int tid) {
    if (tid == 0) {
        uint32_t clc_slot = clc_meta[1];
        uint32_t cur_mb = clc_base + clc_slot * 8u;
        uint32_t cur_rp = clc_base + 16u + clc_slot * 16u;
        uint32_t par = clc_meta[2u + clc_slot];
        ptx_mbar_wait_parity_acquire_cluster(cur_mb, par);
        clc_meta[2u + clc_slot] = par ^ 1u;
        ptx_fence_proxy_async_cta();
        int32_t nid = 0;
        int next_bid = ptx_clc_query_ctaid_x(cur_rp, nid) ? nid : -1;
        *reinterpret_cast<int32_t*>(clc_meta) = next_bid;
        clc_meta[1] = clc_slot ^ 1u;
        if (next_bid >= 0) {
            uint32_t nxt_slot = clc_slot ^ 1u;
            ptx_fence_proxy_async_read_release_cluster();
            ptx_mbar_arrive_expect_tx_relaxed_cluster(clc_base + nxt_slot * 8u, 16u);
            ptx_clc_try_cancel_selfcast(clc_base + 16u + nxt_slot * 16u, clc_base + nxt_slot * 8u);
        }
    }
    gs_cta_sync<NTHR>();
    return *reinterpret_cast<int32_t*>(clc_meta);
}

// ----------------------------------------------------------------------------
// 2. NVFP4 E2M1 + UE4M3 Block-16 Quantizers (DK_PAD <= 576, DV_PAD <= 512)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void gs_nv4_quant_e2m1_block16(
    const u32x8& v, float am16, float inv8,
    uint32_t& q0, uint32_t& q1, uint8_t& code4
) {
    q0 = 0u;
    q1 = 0u;
    code4 = 0u;
    if (inv8 != 0.0f) {
        float inv4 = 0.0f;
        code4 = encode_ue4m3(am16 * inv8, inv4);
        uint32_t inv4_bf2 = (code4 != 0u) ? f32x2_to_bf16x2(inv4 * inv8 * 6.0f, inv4 * inv8 * 6.0f) : 0u;
        q0 = ptx_cvt_bf16x8_scaled_to_e2m1x8(v.x0, v.x1, v.x2, v.x3, inv4_bf2);
        q1 = ptx_cvt_bf16x8_scaled_to_e2m1x8(v.x4, v.x5, v.x6, v.x7, inv4_bf2);
    }
}

template <int DK_PAD, int STG_ROWS>
__device__ __forceinline__ void gs_nv4_quant_q_row(
    const __nv_bfloat16* __restrict__ Q_bf16,
    uint8_t* __restrict__ sQ4_tmp,
    uint8_t* __restrict__ sSFQ,
    float* __restrict__ sScQ,
    int q_tok, int H_q, int q_head_base, int h, int dst_row, int hm_len, int D_k, int lane
) {
    constexpr int DK_SF = DK_PAD / 16;
    constexpr bool HAS_HI = (DK_SF > 32);
    u32x8 v0{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    u32x8 v1{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float am0 = 0.0f;
    float am1 = 0.0f;
    if (h < hm_len) {
        const __nv_bfloat16* rp = Q_bf16 + (static_cast<int64_t>(q_tok) * H_q + q_head_base + h) * D_k;
        if (lane < DK_SF) {
            int c0 = lane * 16;
            v0 = gs_load_bf16x16(rp + c0, c0, D_k);
            am0 = ptx_bf16x16_absmax_f32(v0);
        }
        if constexpr (HAS_HI) {
            if (lane < (DK_SF - 32)) {
                int c1 = (32 + lane) * 16;
                v1 = gs_load_bf16x16(rp + c1, c1, D_k);
                am1 = ptx_bf16x16_absmax_f32(v1);
            }
        }
    }
    float am_max = warp_reduce_amax_f32(fmaxf(am0, am1));
    uint32_t sb8;
    float inv8;
    ptx_hw_ue8m0_scale_fp8(am_max, sb8, inv8);
    if (lane < DK_SF) {
        uint32_t q0 = 0u, q1 = 0u;
        uint8_t code = 0u;
        if (h < hm_len) {
            gs_nv4_quant_e2m1_block16(v0, am0, inv8, q0, q1, code);
        }
        *reinterpret_cast<uint2*>(sQ4_tmp + gs_nv4_swz32(dst_row, lane * 8, STG_ROWS)) = make_uint2(q0, q1);
        sSFQ[dst_row * DK_SF + lane] = code;
    }
    if constexpr (HAS_HI) {
        if (lane < (DK_SF - 32)) {
            uint32_t q0 = 0u, q1 = 0u;
            uint8_t code = 0u;
            if (h < hm_len) {
                gs_nv4_quant_e2m1_block16(v1, am1, inv8, q0, q1, code);
            }
            *reinterpret_cast<uint2*>(sQ4_tmp + gs_nv4_swz32(dst_row, (32 + lane) * 8, STG_ROWS)) = make_uint2(q0, q1);
            sSFQ[dst_row * DK_SF + 32 + lane] = code;
        }
    }
    if (lane == 0) {
        sScQ[h] = (h < hm_len && inv8 != 0.0f) ? __uint_as_float(sb8 << 23) : 0.0f;
    }
}

// Dual prologue head quantizer: single read of BF16 -> BOTH sX8 (FP8) + temp sX4/sSFX (NVFP4 UE4M3).
template <int D_PAD, int HM, int NWARP = 4>
__device__ __forceinline__ void gs_nv4_quant_heads_dual(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ s_fp8, float* __restrict__ s_sc8,
    uint8_t* __restrict__ s_fp4_tmp, uint8_t* __restrict__ s_sf4_tmp,
    int q_tok, int H_q, int q_head_base, int hm_len, int D_in, int wid, int lane
) {
    constexpr int N16 = D_PAD / 16;
    constexpr bool HAS_HI = (N16 > 32);
    for (int h = wid; h < HM; h += NWARP) {
        u32x8 v0{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        u32x8 v1{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        float am0 = 0.0f;
        float am1 = 0.0f;
        if (h < hm_len) {
            const __nv_bfloat16* rp = src + (static_cast<int64_t>(q_tok) * H_q + q_head_base + h) * D_in;
            if (lane < N16) {
                int c0 = lane * 16;
                v0 = gs_load_bf16x16(rp + c0, c0, D_in);
                am0 = ptx_bf16x16_absmax_f32(v0);
            }
            if constexpr (HAS_HI) {
                if (lane < (N16 - 32)) {
                    int c1 = (32 + lane) * 16;
                    v1 = gs_load_bf16x16(rp + c1, c1, D_in);
                    am1 = ptx_bf16x16_absmax_f32(v1);
                }
            }
        }
        float am_max = warp_reduce_amax_f32(fmaxf(am0, am1));
        uint32_t sb8;
        float inv8;
        ptx_hw_ue8m0_scale_fp8(am_max, sb8, inv8);
        uint32_t inv8_bf2 = ptx_inv_ue8m0_to_bf16x2(sb8, inv8 == 0.0f);
        if (lane < N16) {
            uint32_t q0 = 0u, q1 = 0u;
            uint8_t code4 = 0u;
            if (h < hm_len) {
                gs_nv4_quant_e2m1_block16(v0, am0, inv8, q0, q1, code4);
            }
            *reinterpret_cast<uint2*>(s_fp4_tmp + gs_nv4_swz32(h, lane * 8, HM)) = make_uint2(q0, q1);
            s_sf4_tmp[h * N16 + lane] = code4;
            uint4 q8 = (h < hm_len)
                ? ptx_cvt_bf16x16_scaled_to_e4m3x16(v0, inv8_bf2)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(s_fp8 + swz_strip64(h, lane * 16, HM)) = q8;
        }
        if constexpr (HAS_HI) {
            if (lane < (N16 - 32)) {
                uint32_t q0 = 0u, q1 = 0u;
                uint8_t code4 = 0u;
                if (h < hm_len) {
                    gs_nv4_quant_e2m1_block16(v1, am1, inv8, q0, q1, code4);
                }
                *reinterpret_cast<uint2*>(s_fp4_tmp + gs_nv4_swz32(h, (32 + lane) * 8, HM)) = make_uint2(q0, q1);
                s_sf4_tmp[h * N16 + 32 + lane] = code4;
                uint4 q8 = (h < hm_len)
                    ? ptx_cvt_bf16x16_scaled_to_e4m3x16(v1, inv8_bf2)
                    : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(s_fp8 + swz_strip64(h, (32 + lane) * 16, HM)) = q8;
            }
        }
        if (lane == 0) {
            s_sc8[h] = (h < hm_len && inv8 != 0.0f) ? __uint_as_float(sb8 << 23) : 0.0f;
        }
    }
}

// Fused dO dual-quantizer + Delta = dot(dO, O) + LSE load + d_sink reduction (0 extra SMEM!).
// When Delta_in != nullptr (token-bucketed bwd), skips O_fwd read & d_sink atomic and loads Delta_in.
template <int D_PAD, int HM, int NWARP = 4>
__device__ __forceinline__ void gs_nv4_quant_do_delta_dsink(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ O_fwd,
    const float* __restrict__ LSE_log2,
    const __nv_bfloat16* __restrict__ sink,
    float* __restrict__ d_sink_f32,
    uint8_t* __restrict__ s_fp8, float* __restrict__ s_sc8,
    uint8_t* __restrict__ s_fp4_tmp, uint8_t* __restrict__ s_sf4_tmp,
    float* __restrict__ sL, float* __restrict__ sD,
    int q_tok, int H_q, int q_head_base, int hm_len, int D_in, int wid, int lane,
    const float* __restrict__ Delta_in = nullptr
) {
    constexpr int N16 = D_PAD / 16;
    static_assert(N16 <= 32, "DV_PAD <= 512 required for single-warp dO quant+delta");
    constexpr int SH_START = (N16 > 16) ? 16 : ((N16 > 8) ? 8 : ((N16 > 4) ? 4 : 2));
    bool precomp_delta = (Delta_in != nullptr);
    bool has_sink = (!precomp_delta) && (sink != nullptr && d_sink_f32 != nullptr);
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();
    for (int h = wid; h < HM; h += NWARP) {
        u32x8 v{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        float am16 = 0.0f;
        float dot = 0.0f;
        if (h < hm_len && lane < N16) {
            int c0 = lane * 16;
            int64_t off = (static_cast<int64_t>(q_tok) * H_q + q_head_base + h) * D_in + c0;
            v = gs_load_bf16x16(dO + off, c0, D_in);
            am16 = ptx_bf16x16_absmax_f32(v);
            if (!precomp_delta) {
                u32x8 ov = gs_load_bf16x16(O_fwd + off, c0, D_in);
                dot = ptx_bf16x2_dot_acc_f32(v.x0, ov.x0, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x1, ov.x1, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x2, ov.x2, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x3, ov.x3, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x4, ov.x4, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x5, ov.x5, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x6, ov.x6, dot);
                dot = ptx_bf16x2_dot_acc_f32(v.x7, ov.x7, dot);
            }
        }
        float am_max = warp_reduce_amax_f32(am16);
        if (!precomp_delta) {
            #pragma unroll
            for (int sh = SH_START; sh >= 1; sh >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, sh);
            }
        }
        uint32_t sb8;
        float inv8;
        ptx_hw_ue8m0_scale_fp8(am_max, sb8, inv8);
        uint32_t inv8_bf2 = ptx_inv_ue8m0_to_bf16x2(sb8, inv8 == 0.0f);
        if (lane < N16) {
            uint32_t q0 = 0u, q1 = 0u;
            uint8_t code4 = 0u;
            if (h < hm_len) {
                gs_nv4_quant_e2m1_block16(v, am16, inv8, q0, q1, code4);
            }
            *reinterpret_cast<uint2*>(s_fp4_tmp + gs_nv4_swz32(h, lane * 8, HM)) = make_uint2(q0, q1);
            s_sf4_tmp[h * N16 + lane] = code4;
            uint4 q8 = (h < hm_len)
                ? ptx_cvt_bf16x16_scaled_to_e4m3x16(v, inv8_bf2)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(s_fp8 + swz_strip64(h, lane * 16, HM)) = q8;
        }
        if (lane == 0) {
            s_sc8[h] = (h < hm_len && inv8 != 0.0f) ? __uint_as_float(sb8 << 23) : 0.0f;
            if (h < hm_len) {
                int hq = q_head_base + h;
                int64_t th = static_cast<int64_t>(q_tok) * H_q + hq;
                float lse_h = LSE_log2[th];
                sL[h] = lse_h;
                sD[h] = precomp_delta ? Delta_in[th] : dot;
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

// ----------------------------------------------------------------------------
// 3. L2::256B Hinted Async FP4+SF Row Gather with Runtime D_real Tail-Skip
// ----------------------------------------------------------------------------

template <int ROWS, int D_B, int D_SF, int NTHR, bool USE_L2_256B = true>
__device__ __forceinline__ void gs_nv4_gather_fp4_sf_async(
    uint8_t* __restrict__ s_fp4,
    uint8_t* __restrict__ s_sf,
    const uint8_t* __restrict__ g_fp4,
    const uint8_t* __restrict__ g_sf,
    const int32_t* __restrict__ sIdx_slot,
    int H_k, int hk, int tid, int D_real_lim = D_B * 2
) {
    constexpr int V16 = D_B / 16;
    constexpr int TOT = ROWS * V16;
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();
    auto copy_fp4 = [&](void* dp, const void* sp, int sb) {
        if constexpr (USE_L2_256B) {
            ptx_cp_async_cg_16_l2_256b_hint_pred(dp, sp, sb, pol_el);
        } else {
            ptx_cp_async_cg_16_pred(dp, sp, sb);
        }
    };
    auto do_full = [&](int i) {
        int r = i / V16;
        int c = (i - r * V16) * 16;
        int tok = sIdx_slot[r];
        copy_fp4(
            s_fp4 + gs_nv4_swz32(r, c, ROWS),
            (tok >= 0) ? (g_fp4 + (static_cast<int64_t>(tok) * H_k + hk) * D_B + c) : g_fp4,
            (tok >= 0) ? 16 : 0
        );
    };
    if (D_real_lim >= D_B * 2) {
        if constexpr (TOT > ((D_B <= 128) ? 6 : 4) * NTHR) {
            #pragma unroll 1
            for (int i = tid; i < TOT; i += NTHR) {
                do_full(i);
            }
        } else {
            #pragma unroll
            for (int i = tid; i < TOT; i += NTHR) {
                do_full(i);
            }
        }
    } else {
        int d_b_lim = ((D_real_lim + 31) >> 5) * 16;
        auto do_tail = [&](int i) {
            int r = i / V16;
            int c = (i - r * V16) * 16;
            int tok = sIdx_slot[r];
            bool ok = (tok >= 0) && (c < d_b_lim);
            copy_fp4(
                s_fp4 + gs_nv4_swz32(r, c, ROWS),
                ok ? (g_fp4 + (static_cast<int64_t>(tok) * H_k + hk) * D_B + c) : g_fp4,
                ok ? 16 : 0
            );
        };
        if constexpr (TOT <= 4 * NTHR) {
            #pragma unroll
            for (int i = tid; i < TOT; i += NTHR) {
                do_tail(i);
            }
        } else {
            #pragma unroll 1
            for (int i = tid; i < TOT; i += NTHR) {
                do_tail(i);
            }
        }
    }
    constexpr int SF_U32 = D_SF / 4;
    constexpr int TOT_SF = ROWS * SF_U32;
    if constexpr (TOT_SF > NTHR) {
        #pragma unroll 1
        for (int i = tid; i < TOT_SF; i += NTHR) {
            int r = i / SF_U32;
            int u = i - r * SF_U32;
            int tok = sIdx_slot[r];
            *reinterpret_cast<uint32_t*>(s_sf + r * D_SF + u * 4) =
                (tok >= 0) ? *reinterpret_cast<const uint32_t*>(g_sf + (static_cast<int64_t>(tok) * H_k + hk) * D_SF + u * 4) : 0u;
        }
    } else {
        #pragma unroll
        for (int i = tid; i < TOT_SF; i += NTHR) {
            int r = i / SF_U32;
            int u = i - r * SF_U32;
            int tok = sIdx_slot[r];
            *reinterpret_cast<uint32_t*>(s_sf + r * D_SF + u * 4) =
                (tok >= 0) ? *reinterpret_cast<const uint32_t*>(g_sf + (static_cast<int64_t>(tok) * H_k + hk) * D_SF + u * 4) : 0u;
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Double-Buffered 4-Lane TID_B=0..3 OMMA.SF.16864 & Single-Copy QMMA.SF.16832
// ----------------------------------------------------------------------------

template <int BK, int MAX_K64, int D_SF, int K16_PER_W>
__device__ __forceinline__ void gs_nv4_omma_tile_dyn(
    float (&acc)[4][K16_PER_W * 2],
    const uint32_t (&a_reg)[MAX_K64][4],
    const uint32_t (&sfa_reg)[MAX_K64],
    uint32_t sB4_saddr, const uint8_t* __restrict__ sSFB,
    int k_row_base, int k64_base, int n_k64, int d_lim, int w_hlen, int lane
) {
    if (w_hlen <= 0) {
        return;
    }
    (void)d_lim;
    int g = lane >> 2;
    int lt = lane & 3;
    int b_lr = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lc = ((lane >> 3) & 1) << 4;
    #pragma unroll
    for (int k64 = 0; k64 < MAX_K64; ++k64) {
        if (k64 >= n_k64) {
            break;
        }
        int kk = k64_base + k64;
        if constexpr (K16_PER_W == 1) {
            uint32_t b0, b1, b2, b3;
            ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, sB4_saddr + gs_nv4_swz32(k_row_base + b_lr, kk * 32 + b_lc, BK));
            uint32_t sfb = *reinterpret_cast<const uint32_t*>(sSFB + (k_row_base + g + (lt & 1) * 8) * D_SF + kk * 4);
            ptx_omma_sf_16864<0, 0, 0, 0>(
                acc[0][0], acc[1][0], acc[2][0], acc[3][0],
                a_reg[k64][0], a_reg[k64][1], a_reg[k64][2], a_reg[k64][3], b0, b1, sfa_reg[k64], sfb
            );
            ptx_omma_sf_16864<0, 0, 0, 1>(
                acc[0][1], acc[1][1], acc[2][1], acc[3][1],
                a_reg[k64][0], a_reg[k64][1], a_reg[k64][2], a_reg[k64][3], b2, b3, sfa_reg[k64], sfb
            );
        } else {
            constexpr int N32 = K16_PER_W / 2;
            uint32_t b_buf[2][4];
            uint32_t sfb_cur = *reinterpret_cast<const uint32_t*>(sSFB + (k_row_base + g + lt * 8) * D_SF + kk * 4);
            ptx_ldmatrix_x4_saddr(
                b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3],
                sB4_saddr + gs_nv4_swz32(k_row_base + b_lr, kk * 32 + b_lc, BK)
            );
            #pragma unroll
            for (int r32 = 0; r32 < N32; ++r32) {
                int kr32 = k_row_base + r32 * 32;
                int o0 = r32 * 4;
                ptx_ldmatrix_x4_saddr(
                    b_buf[1][0], b_buf[1][1], b_buf[1][2], b_buf[1][3],
                    sB4_saddr + gs_nv4_swz32(kr32 + 16 + b_lr, kk * 32 + b_lc, BK)
                );
                ptx_omma_sf_16864<0, 0, 0, 0>(
                    acc[0][o0 + 0], acc[1][o0 + 0], acc[2][o0 + 0], acc[3][o0 + 0],
                    a_reg[k64][0], a_reg[k64][1], a_reg[k64][2], a_reg[k64][3], b_buf[0][0], b_buf[0][1], sfa_reg[k64], sfb_cur
                );
                ptx_omma_sf_16864<0, 0, 0, 1>(
                    acc[0][o0 + 1], acc[1][o0 + 1], acc[2][o0 + 1], acc[3][o0 + 1],
                    a_reg[k64][0], a_reg[k64][1], a_reg[k64][2], a_reg[k64][3], b_buf[0][2], b_buf[0][3], sfa_reg[k64], sfb_cur
                );
                uint32_t sfb_nxt = sfb_cur;
                if constexpr (N32 > 1) {
                    if (r32 + 1 < N32) {
                        int nkr = kr32 + 32;
                        sfb_nxt = *reinterpret_cast<const uint32_t*>(sSFB + (nkr + g + lt * 8) * D_SF + kk * 4);
                        ptx_ldmatrix_x4_saddr(
                            b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3],
                            sB4_saddr + gs_nv4_swz32(nkr + b_lr, kk * 32 + b_lc, BK)
                        );
                    }
                }
                ptx_omma_sf_16864<0, 0, 0, 2>(
                    acc[0][o0 + 2], acc[1][o0 + 2], acc[2][o0 + 2], acc[3][o0 + 2],
                    a_reg[k64][0], a_reg[k64][1], a_reg[k64][2], a_reg[k64][3], b_buf[1][0], b_buf[1][1], sfa_reg[k64], sfb_cur
                );
                ptx_omma_sf_16864<0, 0, 0, 3>(
                    acc[0][o0 + 3], acc[1][o0 + 3], acc[2][o0 + 3], acc[3][o0 + 3],
                    a_reg[k64][0], a_reg[k64][1], a_reg[k64][2], a_reg[k64][3], b_buf[1][2], b_buf[1][3], sfa_reg[k64], sfb_cur
                );
                sfb_cur = sfb_nxt;
            }
        }
    }
}

template <int BK, int K64_W, int D_SF, int K16_PER_W>
__device__ __forceinline__ void gs_nv4_omma_tile(
    float (&acc)[4][K16_PER_W * 2],
    const uint32_t (&a_reg)[K64_W][4],
    const uint32_t (&sfa_reg)[K64_W],
    uint32_t sB4_saddr, const uint8_t* __restrict__ sSFB,
    int k_row_base, int k64_base, int w_hlen, int lane
) {
    gs_nv4_omma_tile_dyn<BK, K64_W, D_SF, K16_PER_W>(
        acc, a_reg, sfa_reg, sB4_saddr, sSFB, k_row_base, k64_base, K64_W, (k64_base + K64_W) * 64, w_hlen, lane
    );
}

template <int NT2, int ROWS_SWZ, bool K16_ONLY = false>
__device__ __forceinline__ void gs_nv4_qmma_acc_from_fp8_smem(
    float (&acc)[4][NT2 * 2],
    uint32_t smem_saddr_base,
    int row_idx, int col_base, int col_lim,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t sfa
) {
    (void)col_lim;
    #pragma unroll
    for (int d2 = 0; d2 < NT2; ++d2) {
        uint32_t b0, b1, b2, b3;
        ptx_ldmatrix_m16n16_x2_trans_b8_saddr(
            b0, b1, b2, b3, smem_saddr_base + swz_strip64(row_idx, col_base + d2 * 16, ROWS_SWZ)
        );
        int dn0 = d2 * 2;
        if constexpr (K16_ONLY) {
            qmma_sf_16832_bt<0, 0, 0, 0>(
                acc[0][dn0], acc[1][dn0], acc[2][dn0], acc[3][dn0],
                a0, a1, 0u, 0u, b0, 0u, sfa, 0x7f7f7f7fu
            );
            qmma_sf_16832_bt<0, 0, 0, 0>(
                acc[0][dn0 + 1], acc[1][dn0 + 1], acc[2][dn0 + 1], acc[3][dn0 + 1],
                a0, a1, 0u, 0u, b1, 0u, sfa, 0x7f7f7f7fu
            );
        } else {
            qmma_sf_16832_bt<0, 0, 0, 0>(
                acc[0][dn0], acc[1][dn0], acc[2][dn0], acc[3][dn0],
                a0, a1, a2, a3, b0, b2, sfa, 0x7f7f7f7fu
            );
            qmma_sf_16832_bt<0, 0, 0, 0>(
                acc[0][dn0 + 1], acc[1][dn0 + 1], acc[2][dn0 + 1], acc[3][dn0 + 1],
                a0, a1, a2, a3, b1, b3, sfa, 0x7f7f7f7fu
            );
        }
    }
}

// ----------------------------------------------------------------------------
// 5. Backward dS Helper & dQ Epilogue (Single-Pass Direct + Bucketed L2-EF UBLKRED)
// ----------------------------------------------------------------------------

template <int HM, int BK, int K16_CNT>
__device__ __forceinline__ void gs_nv4_bwd_ds_half(
    const float (&dp_acc)[4][K16_CNT * 2],
    const uint32_t (&p_bf16)[2][K16_CNT * 2],
    const float* __restrict__ sScK_slot,
    const float* __restrict__ sScV_slot,
    uint32_t sdST_saddr,
    float (&dh)[K16_CNT * 4],
    float (&dl)[K16_CNT * 4],
    float sc_q_hi, float sc_q_lo, float o_mul_hi, float o_mul_lo,
    float D_hi, float D_lo, float sm_scale,
    int k_row_base, int k16_off, int st_r0, int st_c, int lane
) {
    int lt = lane & 3;
    #pragma unroll
    for (int k16 = 0; k16 < K16_CNT; ++k16) {
        uint32_t da_bf[4];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int wn = k16 * 2 + sub;
            int kc0 = k_row_base + ((k16_off + k16) * 2 + sub) * 8 + (lt << 1);
            float sv0 = sScV_slot[kc0];
            float sv1 = sScV_slot[kc0 + 1];
            float sk0 = sScK_slot[kc0];
            float sk1 = sScK_slot[kc0 + 1];
            float p0, p1, p2, p3;
            bf16x2_to_f32x2(p_bf16[0][wn], p0, p1);
            bf16x2_to_f32x2(p_bf16[1][wn], p2, p3);
            float ds0 = p0 * (dp_acc[0][wn] * (o_mul_hi * sv0) - D_hi) * sm_scale;
            float ds1 = p1 * (dp_acc[1][wn] * (o_mul_hi * sv1) - D_hi) * sm_scale;
            float ds2 = p2 * (dp_acc[2][wn] * (o_mul_lo * sv0) - D_lo) * sm_scale;
            float ds3 = p3 * (dp_acc[3][wn] * (o_mul_lo * sv1) - D_lo) * sm_scale;
            da_bf[sub * 2 + 0] = f32x2_to_bf16x2(ds0 * sc_q_hi, ds1 * sc_q_hi);
            da_bf[sub * 2 + 1] = f32x2_to_bf16x2(ds2 * sc_q_lo, ds3 * sc_q_lo);
            dh[wn * 2 + 0] = ds0 * sk0;
            dh[wn * 2 + 1] = ds1 * sk1;
            dl[wn * 2 + 0] = ds2 * sk0;
            dl[wn * 2 + 1] = ds3 * sk1;
        }
        uint32_t dst_off = static_cast<uint32_t>(gs_swz_bf16_pt<HM, BK>(st_r0 + (k16_off + k16) * 16, st_c) * 2);
        ptx_stmatrix_x4_trans_saddr(sdST_saddr + dst_off, da_bf[0], da_bf[1], da_bf[2], da_bf[3]);
    }
}

template <int MAX_DK_W, int N_WARP_M, int N_WARP_K, int N_WARP_D, int EPI_SMEM, bool BUCKETED>
__device__ __forceinline__ void gs_nv4_bwd_dq_epilogue(
    uint8_t* __restrict__ smem_raw,
    __nv_bfloat16* __restrict__ dQ_out,
    float (&dq_acc)[4][MAX_DK_W / 8],
    int q_tok, int H_q, int q_head_base, int w_h0, int w_hlen,
    int dk_w0, int dk_cols_w, int D_k,
    int wid, int wm, int wk, int wd, int lane, bool any_act
) {
    if constexpr (BUCKETED) {
        if (!any_act) {
            return;
        }
    }
    constexpr int MAX_DQ_NT = MAX_DK_W / 8;
    constexpr int NWARP = N_WARP_M * N_WARP_K * N_WARP_D;
    constexpr int GRP_M = N_WARP_K * N_WARP_D;
    __syncthreads();
    if constexpr (N_WARP_K > 1) {
        constexpr int EPI_GRP = ((MAX_DQ_NT % 4) == 0 && EPI_SMEM >= NWARP * 2048) ? 4 : 2;
        static_assert(EPI_SMEM >= NWARP * EPI_GRP * 512, "EPI_SMEM too small for Split-K dQ reduction");
        gs_reduce_acc_splitk_inplace<MAX_DQ_NT, N_WARP_K, N_WARP_D, EPI_GRP>(
            dq_acc, reinterpret_cast<float*>(smem_raw), wid, wm * GRP_M + wd, wk, lane
        );
    }
    constexpr int DK_STG_W = ((MAX_DK_W + 63) / 64) * 64;
    constexpr int MAX_STG_WARPS = EPI_SMEM / (16 * DK_STG_W * 2);
    constexpr int STG_BATCH = (MAX_STG_WARPS >= N_WARP_M * N_WARP_D) ? (N_WARP_M * N_WARP_D) : MAX_STG_WARPS;
    constexpr int N_BATCHES = (N_WARP_M * N_WARP_D + STG_BATCH - 1) / STG_BATCH;
    static_assert(STG_BATCH >= 1, "EPI_SMEM must hold at least 1 warp dQ stage");
    if (wk == 0) {
        int stg_id = wm * N_WARP_D + wd;
        int my_grp = stg_id / STG_BATCH;
        int my_loc = stg_id - my_grp * STG_BATCH;
        uint16_t* sDQ = reinterpret_cast<uint16_t*>(smem_raw) + my_loc * (16 * DK_STG_W);
        #pragma unroll
        for (int b = 0; b < N_BATCHES; ++b) {
            if (my_grp == b) {
                if constexpr (BUCKETED) {
                    uint64_t pol_ef = ptx_createpolicy_l2_evict_first();
                    gs_reduce_add_warp_16xD<MAX_DK_W>(
                        dQ_out, sDQ, dq_acc, q_tok, H_q, q_head_base + w_h0, w_hlen, dk_w0, D_k, pol_ef, lane, dk_cols_w
                    );
                } else {
                    gs_store_warp_16xD<MAX_DK_W, false>(
                        dQ_out, sDQ, dq_acc, 1.0f, 1.0f, q_tok, H_q, q_head_base + w_h0, w_hlen, dk_w0, D_k, lane, dk_cols_w
                    );
                }
            }
            if constexpr (N_BATCHES > 1) {
                __syncthreads();
            }
        }
    } else if constexpr (N_BATCHES > 1) {
        #pragma unroll
        for (int b = 0; b < N_BATCHES; ++b) {
            __syncthreads();
        }
    }
}
