#pragma once
// Canonical Shared SM121A NVFP4 Flex-Attention Primitives (Dense d128/mla192/d256/d512 & SP4).
// - Mbarrier + CLC init, Q/KV tile decode, mask/softcap, cross-WARP_D sRed reduction
// - OMMA.SF.16864 & QMMA.SF.16832 inner-loop templates (double-buf & single-buf, native d96 x2, d512 chunk32)
// - Forward score-block scaling, online softmax rescale (-1e20f sentinel guard), P/QAT-residual quantization
// - Forward BF16 epilogue + direct o_proj NVFP4/MXFP8/UE8M0 register quantization

#include "attention/attn_common.cuh"

template <int N_STG>
__device__ __forceinline__ void nvfp4_init_stage_mbars(
    uint32_t sbase, uint32_t off_mbar, uint32_t off_clc, uint32_t n_comp_w, int tid
) {
    if (tid == 0) {
        ptx_mbar_init(sbase + off_mbar + 0u, 1u);
        ptx_mbar_init(sbase + off_mbar + 8u, n_comp_w);
        #pragma unroll
        for (int s = 0; s < N_STG; ++s) {
            ptx_mbar_init(sbase + off_mbar + static_cast<uint32_t>(2 + s) * 8u, 1u);
            ptx_mbar_init(sbase + off_mbar + static_cast<uint32_t>(2 + N_STG + s) * 8u, n_comp_w);
        }
        attn_clc_init(sbase + off_clc, n_comp_w);
    }
    ptx_fence_mbarrier_init_cluster();
    __syncthreads();
}

template <int BQ, int BK>
__device__ __forceinline__ void nvfp4_decode_q_tile(
    int w, const int& n_qt, const int& n_kt, const int& G, const int& T, const int& causal, const int& window_size,
    const int32_t* const __restrict__& doc_start, const int32_t* const __restrict__& doc_end,
    int& qt_o, int& hq_o, int& hk_o, int& ks_o, int& ke_o,
    int& sdoc_o, int& ds_o, int& de_o
) {
    int qg = n_qt * G;
    hk_o = w / qg;
    int rem = w - hk_o * qg;
    int qt_rev = rem / G;
    int gi = rem - qt_rev * G;
    hq_o = hk_o * G + gi;
    qt_o = causal ? (n_qt - 1 - qt_rev) : qt_rev;
    int q0_ = qt_o * BQ;
    int k_min_cta = 0;
    int k_max_cta = T;
    if (causal) {
        int ql = q0_ + BQ;
        if (ql < k_max_cta) k_max_cta = ql;
    }
    if (window_size > 0) {
        int wm_b = q0_ - window_size + 1;
        if (wm_b > k_min_cta) k_min_cta = wm_b;
    }
    int q0_m = min(q0_, T - 1);
    int ql_m = min(q0_ + BQ - 1, T - 1);
    ds_o = (doc_start != nullptr) ? doc_start[q0_m] : 0;
    de_o = (doc_end   != nullptr) ? doc_end[q0_m]   : T;
    sdoc_o = (doc_start == nullptr || (ds_o == doc_start[ql_m] && de_o == doc_end[ql_m])) ? 1 : 0;
    if (doc_start != nullptr) {
        int de1 = doc_end[ql_m];
        if (ds_o > k_min_cta) k_min_cta = ds_o;
        if (de1 < k_max_cta) k_max_cta = de1;
    }
    if (k_min_cta >= k_max_cta) k_max_cta = 0;
    constexpr int BK_SH = (BK == 128) ? 7 : 6;
    ks_o = max(k_min_cta >> BK_SH, 0);
    ke_o = min((k_max_cta + BK - 1) >> BK_SH, n_kt);
}

template <int BK, int BQ>
__device__ __forceinline__ void nvfp4_decode_dkv_tile(
    int w, const bool& kt_outer, const int& n_qt, const int& n_kt, const int& H_k, const int& G, const int& T,
    const int& causal, const int& window_size,
    const int32_t* const __restrict__& doc_start, const int32_t* const __restrict__& doc_end,
    int& kt_o, int& hk_o, int& qt_s_o, int& n_qt_act_o, int& tot_steps_o,
    int& sdoc_o, int& ds0_o, int& de0_o
) {
    if (kt_outer) {
        kt_o = w / H_k;
        hk_o = w - kt_o * H_k;
    } else {
        hk_o = w / n_kt;
        kt_o = w - hk_o * n_kt;
    }
    int k0_ = kt_o * BK;
    int k0_m = min(k0_, T - 1);
    int kl_m = min(k0_ + BK - 1, T - 1);
    ds0_o = (doc_start != nullptr) ? doc_start[k0_m] : 0;
    int ds1_ = (doc_start != nullptr) ? doc_start[kl_m] : 0;
    de0_o = (doc_end != nullptr) ? doc_end[k0_m] : T;
    int de1_ = (doc_end != nullptr) ? doc_end[kl_m] : T;
    int q_min_cta = causal ? k0_ : 0;
    int q_max_cta = T;
    if (window_size > 0) {
        int wm_hi = k0_ + BK - 1 + window_size;
        if (wm_hi < q_max_cta) q_max_cta = wm_hi;
    }
    if (doc_start != nullptr) {
        if (ds0_o > q_min_cta) q_min_cta = ds0_o;
        if (de1_ < q_max_cta) q_max_cta = de1_;
    }
    if (q_min_cta >= q_max_cta) q_max_cta = 0;
    constexpr int BQ_SH = (BQ == 128) ? 7 : 6;
    qt_s_o = max(q_min_cta >> BQ_SH, 0);
    int qt_e = min((q_max_cta + BQ - 1) >> BQ_SH, n_qt);
    n_qt_act_o = max(qt_e - qt_s_o, 0);
    tot_steps_o = G * n_qt_act_o;
    sdoc_o = (ds0_o == ds1_ && de0_o == de1_) ? 1 : 0;
}

__device__ __forceinline__ float nvfp4_apply_mask_q(
    float v, int q_pos, int k_pos, int ds, int de, int causal, int window_size
) {
    bool m = (k_pos >= de) || (k_pos < ds);
    if (causal) m = m || (k_pos > q_pos);
    if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
    return m ? -1e30f : v;
}

__device__ __forceinline__ float nvfp4_apply_mask_dkv(
    float v, int q_pos, int k_pos, int ds, int de, int T, int causal, int window_size
) {
    bool m = (k_pos >= T) || (q_pos >= T) || (q_pos >= de) || (q_pos < ds);
    if (causal) m = m || (k_pos > q_pos);
    if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
    return m ? -1e30f : v;
}

template <int RED_WN>
__device__ __forceinline__ void nvfp4_reduce_s8_wd2(
    float (&arr)[4][8], uint32_t sbase, uint32_t off_sred, int wm, int wd, int lane
) {
    uint32_t r_w = sbase + off_sred + static_cast<uint32_t>(((wm * 2 + wd) * RED_WN * 32 + lane) * 16);
    uint32_t r_p = sbase + off_sred + static_cast<uint32_t>(((wm * 2 + (wd ^ 1)) * RED_WN * 32 + lane) * 16);
    #pragma unroll
    for (int base = 0; base < 8; base += RED_WN) {
        #pragma unroll
        for (int k = 0; k < RED_WN; ++k) {
            ptx_sts_v4_u32(
                r_w + static_cast<uint32_t>(k * 512),
                __float_as_uint(arr[0][base + k]),
                __float_as_uint(arr[1][base + k]),
                __float_as_uint(arr[2][base + k]),
                __float_as_uint(arr[3][base + k])
            );
        }
        ptx_bar_sync(wm + 1, 64);
        #pragma unroll
        for (int k = 0; k < RED_WN; ++k) {
            float p0;
            float p1;
            float p2;
            float p3;
            ptx_lds_v4_f32(r_p + static_cast<uint32_t>(k * 512), p0, p1, p2, p3);
            arr[0][base + k] += p0;
            arr[1][base + k] += p1;
            arr[2][base + k] += p2;
            arr[3][base + k] += p3;
        }
        ptx_bar_sync(wm + 1, 64);
    }
}

__device__ __forceinline__ int nvfp4_prod_clc_next_sp(
    uint32_t sbase, uint32_t off_clc, int* __restrict__ clc_tid_ptr,
    uint32_t* __restrict__ sP, int seq_idx, int cp_idx, int dp_idx
) {
    int seq_l = static_cast<int>(sP[seq_idx]);
    uint32_t cp0 = sP[cp_idx] & 1u;
    uint32_t cp1 = (sP[cp_idx] >> 1) & 1u;
    uint32_t dp0 = sP[dp_idx] & 1u;
    uint32_t dp1 = (sP[dp_idx] >> 1) & 1u;
    int w = attn_clc_producer_next(sbase + off_clc, clc_tid_ptr, seq_l, cp0, cp1, dp0, dp1);
    if (ptx_elect_sync()) {
        sP[seq_idx] = static_cast<uint32_t>(seq_l);
        sP[cp_idx] = cp0 | (cp1 << 1);
        sP[dp_idx] = dp0 | (dp1 << 1);
    }
    ptx_bar_warp_sync();
    return w;
}

template <int N_STG>
__device__ __forceinline__ void nvfp4_prod_drain_stages(
    uint32_t sbase, uint32_t off_mbar, uint32_t& inf, uint32_t& ep
) {
    #pragma unroll
    for (int s = 0; s < N_STG; ++s) {
        uint32_t bit = 1u << s;
        if (inf & bit) {
            ptx_mbar_wait_parity_acquire_cta(
                sbase + off_mbar + static_cast<uint32_t>(2 + N_STG + s) * 8u,
                (ep >> s) & 1u
            );
            ep ^= bit;
        }
    }
    inf = 0u;
}

// ============================================================================
// OMMA.SF.16864 & QMMA.SF.16832 Inner-Loop Primitives
// ============================================================================

__device__ __forceinline__ void nvfp4_omma_wp_pair(
    float (&acc)[4][8], int wp,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t sfa, uint32_t sfb
) {
    int w0 = wp * 2;
    int w1 = w0 + 1;
    if ((wp & 1) == 0) {
        omma_sf_16864_bt<0, 0, 0, 0>(
            acc[0][w0], acc[1][w0], acc[2][w0], acc[3][w0],
            a0, a1, a2, a3, b0, b1, sfa, sfb
        );
        omma_sf_16864_bt<0, 0, 0, 1>(
            acc[0][w1], acc[1][w1], acc[2][w1], acc[3][w1],
            a0, a1, a2, a3, b2, b3, sfa, sfb
        );
    } else {
        omma_sf_16864_bt<0, 0, 0, 2>(
            acc[0][w0], acc[1][w0], acc[2][w0], acc[3][w0],
            a0, a1, a2, a3, b0, b1, sfa, sfb
        );
        omma_sf_16864_bt<0, 0, 0, 3>(
            acc[0][w1], acc[1][w1], acc[2][w1], acc[3][w1],
            a0, a1, a2, a3, b2, b3, sfa, sfb
        );
    }
}

template <int ROW_STRIDE_B>
__device__ __forceinline__ void nvfp4_omma_wp4_db(
    float (&acc)[4][8],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t sfa,
    uint32_t b_addr, uint32_t sfb0, uint32_t sfb1
) {
    uint32_t bb[4][2];
    ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_addr);
    #pragma unroll
    for (int wp = 0; wp < 4; ++wp) {
        int cur = wp & 1;
        int nxt = cur ^ 1;
        if (wp + 1 < 4) {
            ptx_ldmatrix_x4_saddr(
                bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt],
                b_addr + static_cast<uint32_t>((wp + 1) * 16 * ROW_STRIDE_B)
            );
        }
        uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
        nvfp4_omma_wp_pair(acc, wp, a0, a1, a2, a3, bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur], sfa, sfb);
    }
}

template <int ROW_STRIDE_B>
__device__ __forceinline__ void nvfp4_omma_wp4_x2_db(
    float (&acc)[4][8],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t sfa,
    uint32_t b_addr, uint32_t sfb0, uint32_t sfb1
) {
    uint32_t bb[2][2];
    ptx_ldmatrix_x2_saddr(bb[0][0], bb[1][0], b_addr);
    #pragma unroll
    for (int wp = 0; wp < 4; ++wp) {
        int cur = wp & 1;
        int nxt = cur ^ 1;
        if (wp + 1 < 4) {
            ptx_ldmatrix_x2_saddr(
                bb[0][nxt], bb[1][nxt],
                b_addr + static_cast<uint32_t>((wp + 1) * 16 * ROW_STRIDE_B)
            );
        }
        uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
        nvfp4_omma_wp_pair(acc, wp, a0, a1, a2, a3, bb[0][cur], 0u, bb[1][cur], 0u, sfa, sfb);
    }
}

template <int ROW_STRIDE_B, bool CHUNK32 = false>
__device__ __forceinline__ void nvfp4_omma_wp4_sb(
    float (&acc)[4][8],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t sfa,
    uint32_t b_addr, uint32_t sfb0, uint32_t sfb1
) {
    uint32_t b0;
    uint32_t b1;
    uint32_t b2;
    uint32_t b3;
    #pragma unroll
    for (int wp = 0; wp < 4; ++wp) {
        uint32_t addr = CHUNK32
            ? (b_addr + static_cast<uint32_t>((wp >> 1) * 8192 + (wp & 1) * 1024))
            : (b_addr + static_cast<uint32_t>(wp * 16 * ROW_STRIDE_B));
        ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, addr);
        uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
        nvfp4_omma_wp_pair(acc, wp, a0, a1, a2, a3, b0, b1, b2, b3, sfa, sfb);
    }
}

template <int DK8, bool DOUBLE_BUF>
__device__ __forceinline__ void nvfp4_qmma_wp4_mla(
    float (&acc)[4][8],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t sfa,
    uint32_t b_addr, uint32_t sfb0, uint32_t sfb1
) {
    auto emit_qmma = [&](int wp, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
        uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
        int w0 = wp * 2;
        int w1 = w0 + 1;
        if ((wp & 1) == 0) {
            qmma_sf_16832_bt<DK8, 0, DK8, 0>(
                acc[0][w0], acc[1][w0], acc[2][w0], acc[3][w0], a0, a1, a2, a3, b0, b1, sfa, sfb
            );
            qmma_sf_16832_bt<DK8, 0, DK8, 1>(
                acc[0][w1], acc[1][w1], acc[2][w1], acc[3][w1], a0, a1, a2, a3, b2, b3, sfa, sfb
            );
        } else {
            qmma_sf_16832_bt<DK8, 0, DK8, 2>(
                acc[0][w0], acc[1][w0], acc[2][w0], acc[3][w0], a0, a1, a2, a3, b0, b1, sfa, sfb
            );
            qmma_sf_16832_bt<DK8, 0, DK8, 3>(
                acc[0][w1], acc[1][w1], acc[2][w1], acc[3][w1], a0, a1, a2, a3, b2, b3, sfa, sfb
            );
        }
    };
    if constexpr (DOUBLE_BUF) {
        uint32_t bb[4][2];
        ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_addr);
        #pragma unroll
        for (int wp = 0; wp < 4; ++wp) {
            int cur = wp & 1;
            int nxt = cur ^ 1;
            if (wp + 1 < 4) {
                ptx_ldmatrix_x4_saddr(
                    bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt],
                    b_addr + static_cast<uint32_t>((wp + 1) * 16 * 64)
                );
            }
            emit_qmma(wp, bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur]);
        }
    } else {
        uint32_t b0;
        uint32_t b1;
        uint32_t b2;
        uint32_t b3;
        #pragma unroll
        for (int wp = 0; wp < 4; ++wp) {
            ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, b_addr + static_cast<uint32_t>(wp * 16 * 64));
            emit_qmma(wp, b0, b1, b2, b3);
        }
    }
}

template <int N_DP, int N_DN, int B_STEP_B, int SF_STEP_B, bool DOUBLE_BUF, bool USE_QAT_RES, bool PRELOAD_SF>
__device__ __forceinline__ void nvfp4_omma_dp_loop(
    float (&acc)[4][N_DN],
    uint32_t pa0, uint32_t pa1, uint32_t pa2, uint32_t pa3, uint32_t sfp,
    uint32_t b_addr, uint32_t sf_addr,
    bool do_res = false,
    uint32_t ra0 = 0u, uint32_t ra1 = 0u, uint32_t ra2 = 0u, uint32_t ra3 = 0u, uint32_t sfp_res = 0u
) {
    constexpr int N_G32 = (N_DP + 1) / 2;
    uint32_t sf_pre[PRELOAD_SF ? N_G32 : 1];
    if constexpr (PRELOAD_SF) {
        #pragma unroll
        for (int g32 = 0; g32 < N_G32; ++g32) {
            sf_pre[g32] = ptx_lds_u32(sf_addr + static_cast<uint32_t>(g32 * SF_STEP_B));
        }
    }
    uint32_t sfu = 0u;
    auto emit_dp = [&](int dp, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3) {
        int d0 = dp * 2;
        int d1 = d0 + 1;
        if constexpr (PRELOAD_SF) {
            sfu = sf_pre[dp >> 1];
        } else if ((dp & 1) == 0) {
            sfu = ptx_lds_u32(sf_addr + static_cast<uint32_t>((dp >> 1) * SF_STEP_B));
        }
        if ((dp & 1) == 0) {
            omma_sf_16864_bt<0, 0, 0, 0>(
                acc[0][d0], acc[1][d0], acc[2][d0], acc[3][d0], pa0, pa1, pa2, pa3, b0, b1, sfp, sfu
            );
            omma_sf_16864_bt<0, 0, 0, 1>(
                acc[0][d1], acc[1][d1], acc[2][d1], acc[3][d1], pa0, pa1, pa2, pa3, b2, b3, sfp, sfu
            );
            if constexpr (USE_QAT_RES) {
                if (do_res) {
                    omma_sf_16864_bt<0, 0, 0, 0>(
                        acc[0][d0], acc[1][d0], acc[2][d0], acc[3][d0], ra0, ra1, ra2, ra3, b0, b1, sfp_res, sfu
                    );
                    omma_sf_16864_bt<0, 0, 0, 1>(
                        acc[0][d1], acc[1][d1], acc[2][d1], acc[3][d1], ra0, ra1, ra2, ra3, b2, b3, sfp_res, sfu
                    );
                }
            }
        } else {
            omma_sf_16864_bt<0, 0, 0, 2>(
                acc[0][d0], acc[1][d0], acc[2][d0], acc[3][d0], pa0, pa1, pa2, pa3, b0, b1, sfp, sfu
            );
            omma_sf_16864_bt<0, 0, 0, 3>(
                acc[0][d1], acc[1][d1], acc[2][d1], acc[3][d1], pa0, pa1, pa2, pa3, b2, b3, sfp, sfu
            );
            if constexpr (USE_QAT_RES) {
                if (do_res) {
                    omma_sf_16864_bt<0, 0, 0, 2>(
                        acc[0][d0], acc[1][d0], acc[2][d0], acc[3][d0], ra0, ra1, ra2, ra3, b0, b1, sfp_res, sfu
                    );
                    omma_sf_16864_bt<0, 0, 0, 3>(
                        acc[0][d1], acc[1][d1], acc[2][d1], acc[3][d1], ra0, ra1, ra2, ra3, b2, b3, sfp_res, sfu
                    );
                }
            }
        }
    };
    if constexpr (DOUBLE_BUF) {
        uint32_t bb[4][2];
        ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_addr);
        #pragma unroll
        for (int dp = 0; dp < N_DP; ++dp) {
            int cur = dp & 1;
            int nxt = cur ^ 1;
            if (dp + 1 < N_DP) {
                ptx_ldmatrix_x4_saddr(
                    bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt],
                    b_addr + static_cast<uint32_t>((dp + 1) * B_STEP_B)
                );
            }
            emit_dp(dp, bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur]);
        }
    } else {
        uint32_t b0;
        uint32_t b1;
        uint32_t b2;
        uint32_t b3;
        #pragma unroll
        for (int dp = 0; dp < N_DP; ++dp) {
            ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, b_addr + static_cast<uint32_t>(dp * B_STEP_B));
            emit_dp(dp, b0, b1, b2, b3);
        }
    }
}

// ============================================================================
// Forward Score Scaling, Online Softmax Rescale, P/QAT Quant & BF16 Epilogue
// ============================================================================

__device__ __forceinline__ void nvfp4_fwd_score_blocks(
    float (&s_acc)[4][8], float (&blk_mh)[4], float (&blk_ml)[4], float& mul_s,
    bool is_full, int k_base, int r_hi, int r_lo, int T,
    int causal, int window_size, float sm_scale, float softcap,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end, int lt
) {
    float sm_scale_log2 = sm_scale * LOG2E_F;
    mul_s = 1.0f;
    if (is_full && !(softcap > 0.0f)) {
        mul_s = sm_scale_log2;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            int w1 = w0 + 1;
            float mh = fmaxf(fmaxf(s_acc[0][w0], s_acc[1][w0]), fmaxf(s_acc[0][w1], s_acc[1][w1]));
            float ml = fmaxf(fmaxf(s_acc[2][w0], s_acc[3][w0]), fmaxf(s_acc[2][w1], s_acc[3][w1]));
            blk_mh[blk] = attn_quad_max_f32(mh) * sm_scale_log2;
            blk_ml[blk] = attn_quad_max_f32(ml) * sm_scale_log2;
        }
    } else {
        int ds_hi = 0;
        int de_hi = T;
        int ds_lo = 0;
        int de_lo = T;
        if (!is_full) {
            ds_hi = (doc_start != nullptr && r_hi < T) ? doc_start[r_hi] : 0;
            de_hi = (doc_end   != nullptr && r_hi < T) ? doc_end[r_hi]   : T;
            ds_lo = (doc_start != nullptr && r_lo < T) ? doc_start[r_lo] : 0;
            de_lo = (doc_end   != nullptr && r_lo < T) ? doc_end[r_lo]   : T;
        }
        float sc_inv = (softcap > 0.0f) ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float cap_l2 = softcap * LOG2E_F;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            float mh_b = -1e30f;
            float ml_b = -1e30f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int wn = w0 + j;
                float s0;
                float s1;
                float s2;
                float s3;
                if (softcap > 0.0f) {
                    s0 = cap_l2 * fast_tanh_f32(s_acc[0][wn] * sc_inv);
                    s1 = cap_l2 * fast_tanh_f32(s_acc[1][wn] * sc_inv);
                    s2 = cap_l2 * fast_tanh_f32(s_acc[2][wn] * sc_inv);
                    s3 = cap_l2 * fast_tanh_f32(s_acc[3][wn] * sc_inv);
                } else {
                    s0 = s_acc[0][wn] * sm_scale_log2;
                    s1 = s_acc[1][wn] * sm_scale_log2;
                    s2 = s_acc[2][wn] * sm_scale_log2;
                    s3 = s_acc[3][wn] * sm_scale_log2;
                }
                if (!is_full) {
                    int kc0 = k_base + wn * 8 + (lt << 1);
                    int kc1 = kc0 + 1;
                    s0 = nvfp4_apply_mask_q(s0, r_hi, kc0, ds_hi, de_hi, causal, window_size);
                    s1 = nvfp4_apply_mask_q(s1, r_hi, kc1, ds_hi, de_hi, causal, window_size);
                    s2 = nvfp4_apply_mask_q(s2, r_lo, kc0, ds_lo, de_lo, causal, window_size);
                    s3 = nvfp4_apply_mask_q(s3, r_lo, kc1, ds_lo, de_lo, causal, window_size);
                }
                s_acc[0][wn] = s0;
                s_acc[1][wn] = s1;
                s_acc[2][wn] = s2;
                s_acc[3][wn] = s3;
                mh_b = fmaxf(mh_b, fmaxf(s0, s1));
                ml_b = fmaxf(ml_b, fmaxf(s2, s3));
            }
            blk_mh[blk] = attn_quad_max_f32(mh_b);
            blk_ml[blk] = attn_quad_max_f32(ml_b);
        }
    }
}

template <int N_DN, bool USE_QAT_RES>
__device__ __forceinline__ void nvfp4_fwd_rescale_o(
    float bmax_hi, float bmax_lo,
    float& m_hi, float& m_lo, float& l_hi, float& l_lo,
    float& lp4_hi, float& lp4_lo, float (&o_acc)[4][N_DN]
) {
    float m_new_hi = fmaxf(m_hi, bmax_hi);
    float m_new_lo = fmaxf(m_lo, bmax_lo);
    if (__any_sync(0xffffffffu, (m_new_hi > m_hi) || (m_new_lo > m_lo))) {
        float a_hi = (m_hi > -1e20f) ? fast_ex2_f32(m_hi - m_new_hi) : 0.0f;
        float a_lo = (m_lo > -1e20f) ? fast_ex2_f32(m_lo - m_new_lo) : 0.0f;
        l_hi *= a_hi;
        l_lo *= a_lo;
        if constexpr (USE_QAT_RES) {
            lp4_hi *= a_hi;
            lp4_lo *= a_lo;
        }
        #pragma unroll
        for (int dn = 0; dn < N_DN; ++dn) {
            o_acc[0][dn] *= a_hi;
            o_acc[1][dn] *= a_hi;
            o_acc[2][dn] *= a_lo;
            o_acc[3][dn] *= a_lo;
        }
    }
    m_hi = m_new_hi;
    m_lo = m_new_lo;
}

template <bool USE_QAT_RES, bool SPLIT_HILO>
__device__ __forceinline__ void nvfp4_fwd_quant_p_blk(
    int blk, float s0, float s1, float s2, float s3,
    float bm, float m_row, float mul_s, bool do_res,
    float& l_row, float& lp4_row,
    uint32_t& out0, uint32_t& out2,
    uint32_t& rout0, uint32_t& rout2,
    uint32_t& sf_out, uint32_t& sf_res_out, bool write_sf
) {
    float neg_o;
    float p2;
    uint32_t sb;
    pow2_scale_p_fast(bm - m_row, m_row, neg_o, sb, p2);
    if (write_sf) {
        sf_out |= (sb << (blk * 8));
    }
    float q0 = fast_ex2_f32(__fmaf_rn(s0, mul_s, neg_o));
    float q1 = fast_ex2_f32(__fmaf_rn(s1, mul_s, neg_o));
    float q2 = fast_ex2_f32(__fmaf_rn(s2, mul_s, neg_o));
    float q3 = fast_ex2_f32(__fmaf_rn(s3, mul_s, neg_o));
    l_row = __fmaf_rn((q0 + q1) + (q2 + q3), p2, l_row);
    uint16_t pk = ptx_cvt_f32x4_to_e2m1x4_u16(q0, q1, q2, q3);
    if (blk == 0) out0 = pk;
    else if (blk == 1) out0 |= (static_cast<uint32_t>(pk) << 16);
    else if (blk == 2) out2 = pk;
    else out2 |= (static_cast<uint32_t>(pk) << 16);
    if constexpr (USE_QAT_RES) {
        uint32_t sbr = 0u;
        if constexpr (!SPLIT_HILO) {
            sbr = (sb > 24u) ? (sb - 24u) : 0u;
            sf_res_out |= (sbr << (blk * 8));
        }
        float dq0;
        float dq1;
        float dq2;
        float dq3;
        cvt_e2m1x4_u16_to_f32x4(pk, dq0, dq1, dq2, dq3);
        float qsum = (dq0 + dq1) + (dq2 + dq3);
        if (do_res) {
            uint16_t rh = ptx_cvt_f32x4_to_e2m1x4_u16(
                (q0 - dq0) * 8.f, (q1 - dq1) * 8.f, (q2 - dq2) * 8.f, (q3 - dq3) * 8.f
            );
            if (blk == 0) rout0 = rh;
            else if (blk == 1) rout0 |= (static_cast<uint32_t>(rh) << 16);
            else if (blk == 2) rout2 = rh;
            else rout2 |= (static_cast<uint32_t>(rh) << 16);
            bool res_ok = SPLIT_HILO ? (sb > 24u) : (sbr != 0u);
            if (res_ok) {
                float rq0;
                float rq1;
                float rq2;
                float rq3;
                cvt_e2m1x4_u16_to_f32x4(rh, rq0, rq1, rq2, rq3);
                qsum += 0.125f * ((rq0 + rq1) + (rq2 + rq3));
            }
        }
        lp4_row = __fmaf_rn(qsum, p2, lp4_row);
    }
}

template <bool USE_QAT_RES, bool SPLIT_HILO>
__device__ __forceinline__ void nvfp4_fwd_quant_p(
    const float (&s_acc)[4][8], const float (&blk_mh)[4], const float (&blk_ml)[4],
    float mul_s, float m_hi, float m_lo, float bmax_hi, float bmax_lo,
    float& l_hi, float& l_lo, float& lp4_hi, float& lp4_lo,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfp_reg,
    bool& do_res, uint32_t& ra0, uint32_t& ra1, uint32_t& ra2, uint32_t& ra3, uint32_t& sfp_res,
    int lt, int t0
) {
    if constexpr (USE_QAT_RES) {
        do_res = !__all_sync(0xffffffffu, ((bmax_hi - m_hi) <= -2.0f) && ((bmax_lo - m_lo) <= -2.0f));
    }
    if constexpr (SPLIT_HILO) {
        uint32_t sf_acc = 0u;
        uint32_t dummy = 0u;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            nvfp4_fwd_quant_p_blk<USE_QAT_RES, true>(
                blk, s_acc[0][w0], s_acc[1][w0], s_acc[0][w0 + 1], s_acc[1][w0 + 1],
                blk_mh[blk], m_hi, mul_s, do_res, l_hi, lp4_hi, pa0, pa2, ra0, ra2, sf_acc, dummy, t0 == 0
            );
        }
        pa0 = transpose_4x4_bytes_quad(pa0, lt);
        pa2 = transpose_4x4_bytes_quad(pa2, lt);
        if constexpr (USE_QAT_RES) {
            if (do_res) {
                ra0 = transpose_4x4_bytes_quad(ra0, lt);
                ra2 = transpose_4x4_bytes_quad(ra2, lt);
            }
        }
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            nvfp4_fwd_quant_p_blk<USE_QAT_RES, true>(
                blk, s_acc[2][w0], s_acc[3][w0], s_acc[2][w0 + 1], s_acc[3][w0 + 1],
                blk_ml[blk], m_lo, mul_s, do_res, l_lo, lp4_lo, pa1, pa3, ra1, ra3, sf_acc, dummy, t0 != 0
            );
        }
        pa1 = transpose_4x4_bytes_quad(pa1, lt);
        pa3 = transpose_4x4_bytes_quad(pa3, lt);
        sfp_reg = sf_acc;
        if constexpr (USE_QAT_RES) {
            if (do_res) {
                ra1 = transpose_4x4_bytes_quad(ra1, lt);
                ra3 = transpose_4x4_bytes_quad(ra3, lt);
                // SM12x-exclusive PTX 9.2 1-cycle saturating byte sub (VIADD.U8): max(s - 24, 0) x 4
                sfp_res = ptx_sub_sat_u8x4(sfp_reg, 0x18181818u);
            }
        }
    } else {
        uint32_t sf_hi = 0u;
        uint32_t sf_lo = 0u;
        uint32_t sf_hi_r = 0u;
        uint32_t sf_lo_r = 0u;
        uint32_t raw0 = 0u;
        uint32_t raw1 = 0u;
        uint32_t raw2 = 0u;
        uint32_t raw3 = 0u;
        uint32_t rraw0 = 0u;
        uint32_t rraw1 = 0u;
        uint32_t rraw2 = 0u;
        uint32_t rraw3 = 0u;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            nvfp4_fwd_quant_p_blk<USE_QAT_RES, false>(
                blk, s_acc[0][w0], s_acc[1][w0], s_acc[0][w0 + 1], s_acc[1][w0 + 1],
                blk_mh[blk], m_hi, mul_s, do_res, l_hi, lp4_hi, raw0, raw2, rraw0, rraw2, sf_hi, sf_hi_r, true
            );
            nvfp4_fwd_quant_p_blk<USE_QAT_RES, false>(
                blk, s_acc[2][w0], s_acc[3][w0], s_acc[2][w0 + 1], s_acc[3][w0 + 1],
                blk_ml[blk], m_lo, mul_s, do_res, l_lo, lp4_lo, raw1, raw3, rraw1, rraw3, sf_lo, sf_lo_r, true
            );
        }
        pa0 = transpose_4x4_bytes_quad(raw0, lt);
        pa1 = transpose_4x4_bytes_quad(raw1, lt);
        pa2 = transpose_4x4_bytes_quad(raw2, lt);
        pa3 = transpose_4x4_bytes_quad(raw3, lt);
        sfp_reg = (t0 == 0) ? sf_hi : sf_lo;
        if constexpr (USE_QAT_RES) {
            if (do_res) {
                ra0 = transpose_4x4_bytes_quad(rraw0, lt);
                ra1 = transpose_4x4_bytes_quad(rraw1, lt);
                ra2 = transpose_4x4_bytes_quad(rraw2, lt);
                ra3 = transpose_4x4_bytes_quad(rraw3, lt);
                sfp_res = (t0 == 0) ? sf_hi_r : sf_lo_r;
            }
        }
    }
}

template <int N_DN, bool USE_QAT_RES>
__device__ __forceinline__ void nvfp4_fwd_store_epilogue(
    const float (&o_acc)[4][N_DN],
    float m_hi, float m_lo, float l_hi, float l_lo, float lp4_hi, float lp4_lo,
    __nv_bfloat16* __restrict__ O_out, float* __restrict__ LSE_log2,
    int r_hi, int r_lo, int T, int hq, int H_q, int dv_off, int D_v,
    int wd, int lt, float& inv_hi_out, float& inv_lo_out
) {
    l_hi = attn_quad_sum_f32(l_hi);
    l_lo = attn_quad_sum_f32(l_lo);
    float denom_hi = USE_QAT_RES ? attn_quad_sum_f32(lp4_hi) : l_hi;
    float denom_lo = USE_QAT_RES ? attn_quad_sum_f32(lp4_lo) : l_lo;
    float inv_hi = (denom_hi > 1e-20f) ? (ATTN_PRESCALE_INV * attn_rcp_f32(denom_hi)) : 0.0f;
    float inv_lo = (denom_lo > 1e-20f) ? (ATTN_PRESCALE_INV * attn_rcp_f32(denom_lo)) : 0.0f;
    inv_hi_out = inv_hi;
    inv_lo_out = inv_lo;
    if (LSE_log2 != nullptr && wd == 0 && lt == 0) {
        if (r_hi < T) {
            float v_hi = (l_hi > 1e-20f) ? (m_hi + attn_lg2_f32(l_hi)) : 1e30f;
            st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(r_hi) * H_q + hq, v_hi);
        }
        if (r_lo < T) {
            float v_lo = (l_lo > 1e-20f) ? (m_lo + attn_lg2_f32(l_lo)) : 1e30f;
            st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(r_lo) * H_q + hq, v_lo);
        }
    }
    if (r_hi < T) {
        __nv_bfloat16* dst = O_out + (static_cast<int64_t>(r_hi) * H_q + hq) * D_v;
        attn_store_bf16_row<N_DN, true, true>(dst, o_acc[0], o_acc[1], inv_hi, dv_off, D_v, lt);
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = O_out + (static_cast<int64_t>(r_lo) * H_q + hq) * D_v;
        attn_store_bf16_row<N_DN, true, true>(dst, o_acc[2], o_acc[3], inv_lo, dv_off, D_v, lt);
    }
}
