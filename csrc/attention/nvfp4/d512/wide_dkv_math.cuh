#pragma once
// SM121A (Blackwell GB10) Wide & Absorbed-MLA NVFP4 Backward dK / dV Shared Primitives (DK<=576, DV<=512).
// - Physics-driven L2 + Causal-LPT H_grp scheduler (48-SM tail-balance bound + lockstep reuse)
// - Hoisted per-row 1-cmp bounds (eliminates OFF_SDOC SMEM & inter-tile WAR races)
// - Double-buffered SMEM-A / SMEM-B OMMA.SF.16864 GEMM (LDS.128 SF for D=512, tail32 for 320/448/576)
// - Half-split warp-pair reduce-scatter, 8x LDS.128 L/D loads, early skip before MUFU.EX2,
//   quad-distributed single MUFU.RCP scale encode, and 1-barrier STS.128/LDS.128 exchange

#include "attention/nvfp4/d512/wide_primitives.cuh"
#include "attention/nvfp4/nvfp4_bwd_common.cuh"

// Physics-driven L2 + Causal-LPT head-group size for wide dK/dV (48 SMs on GB10).
// Causal LPT bound: H_grp * n_kt * (n_kt + 1) / 2 >= 48 * n_kt => H_grp >= ceil(96 / (n_kt + 1))
// so the final head-group's kt=0 tile never leaves SMs idle, while capping H_grp to maximize L2 lockstep reuse.
template <int BK, int BQ, int Q_TX_B>
__device__ __forceinline__ int nvfp4_calc_wide_l2_hgrp(
    int n_qt, int n_kt, int H_k, int G, int causal, int window_size
) {
    if (!causal || window_size > 0) return 1;
    int h_lpt = (96 + n_kt) / (n_kt + 1);
    constexpr int MAX_TILES_L2 = 16777216 / Q_TX_B;
    int max_h = MAX_TILES_L2 / max(G * max(n_qt, 1), 1);
    int wave_h = (128 + max(n_kt, 1) - 1) / max(n_kt, 1);
    int h_tgt = max(h_lpt, min(max_h, wave_h));
    if (h_tgt < 1) h_tgt = 1;
    if (h_tgt >= H_k) return H_k;
    int n_grp = max(1, H_k / h_tgt);
    return (H_k + n_grp - 1) / n_grp;
}

__device__ __forceinline__ void nvfp4_wide_dkv_hoist_bounds(
    int rk, int T, int causal, int window_size, int single_doc, int ds0, int de0,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int& q_lo_out, uint32_t& q_span_out
) {
    if (rk >= T) {
        q_lo_out = 0;
        q_span_out = 0u;
        return;
    }
    int ds = (single_doc != 0) ? ds0 : ((doc_start != nullptr) ? doc_start[rk] : 0);
    int de = (single_doc != 0) ? de0 : ((doc_end   != nullptr) ? doc_end[rk]   : T);
    int q_lo = causal ? max(ds, rk) : ds;
    int q_hi = min(de, T);
    if (window_size > 0) q_hi = min(q_hi, rk + window_size);
    q_lo_out = q_lo;
    q_span_out = static_cast<uint32_t>(max(q_hi - q_lo, 0));
}

__device__ __forceinline__ void nvfp4_wide_dkv_decode_split(
    int w, int n_splits, uint32_t hg_g, int n_t64, int H_k, int T,
    int causal, int window_size,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int& kt, int& hk, int& qt_hi, int& g_beg, int& g_end, int& n_steps,
    int& single_doc, int& ds0, int& de0
) {
    int tile_w = (n_splits > 1) ? (w / n_splits) : w;
    int sp = (n_splits > 1) ? (w - tile_w * n_splits) : 0;
    int G = static_cast<int>(hg_g >> 16);
    int qt_start = 0, n_qt_act = 0, total_steps = 0;
    nvfp4_decode_dkv_tile_l2_hgrp<64, 64>(
        tile_w, static_cast<int>(hg_g & 0xFFFFu), n_t64, n_t64, H_k, G, T,
        causal, window_size, doc_start, doc_end,
        kt, hk, qt_start, n_qt_act, total_steps, single_doc, ds0, de0
    );
    if (n_splits <= 1) {
        g_beg = 0;
        g_end = G;
        qt_hi = qt_start + n_qt_act - 1;
        n_steps = total_steps;
    } else if (G >= n_splits) {
        // Pure Split-G: all splits march qt descending in 100% L2 lockstep (zero L2 thrash).
        g_beg = (G * sp) / n_splits;
        g_end = (G * (sp + 1)) / n_splits;
        qt_hi = qt_start + n_qt_act - 1;
        n_steps = (g_end - g_beg) * n_qt_act;
    } else {
        int q_beg = (n_qt_act * sp) / n_splits;
        int q_end = (n_qt_act * (sp + 1)) / n_splits;
        g_beg = 0;
        g_end = G;
        qt_hi = qt_start + q_end - 1;
        n_steps = G * (q_end - q_beg);
    }
}

// Warp-private 1 KB STSM.16.x4 + 2x LDS.128 -> STG.E.NA.EFL2.256 (or 2x REDG.BF16x8 evict_last for Split-G).
template <int N_DN, bool APPLY_SCALE>
__device__ __forceinline__ void nvfp4_wide_stsm_store_or_red_bf16_pair_256(
    __nv_bfloat16* __restrict__ out,
    const float (&acc)[4][N_DN],
    float sc_hi, float sc_lo,
    uint32_t s_ep_warp, int row_base, int T, int H, int h, int d_off, int D_lim, int lane, bool use_red
) {
    bool use_vec = use_red
        ? (((D_lim & 7) == 0) && ((d_off & 7) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u))
        : (((D_lim & 15) == 0) && ((d_off & 15) == 0) && ((reinterpret_cast<uintptr_t>(out) & 31u) == 0u));
    if (use_vec) {
        int st_row = lane & 15;
        int st_hi16 = (lane >> 4) << 4;
        uint32_t st_addr0 = s_ep_warp + static_cast<uint32_t>(swz_fp8<64>(st_row, st_hi16));
        int ld_row = lane >> 1;
        int ld_half = lane & 1;
        uint32_t ld_addr0 = s_ep_warp + static_cast<uint32_t>(swz_fp8<64>(ld_row, ld_half * 32));
        int gr = row_base + ld_row;
        bool row_ok = (gr < T);
        __nv_bfloat16* dst_row = row_ok ? (out + (static_cast<int64_t>(gr) * H + h) * D_lim) : out;
        uint64_t pol_el = use_red ? ptx_createpolicy_l2_evict_last() : 0ull;
        constexpr int N_GRP = N_DN / 4;
        #pragma unroll
        for (int grp = 0; grp < N_GRP; ++grp) {
            int dn0 = grp * 4;
            uint32_t r0, r1, r2, r3, s0, s1, s2, s3;
            if constexpr (APPLY_SCALE) {
                r0 = f32x2_to_bf16x2(acc[0][dn0 + 0] * sc_hi, acc[1][dn0 + 0] * sc_hi);
                r1 = f32x2_to_bf16x2(acc[2][dn0 + 0] * sc_lo, acc[3][dn0 + 0] * sc_lo);
                r2 = f32x2_to_bf16x2(acc[0][dn0 + 1] * sc_hi, acc[1][dn0 + 1] * sc_hi);
                r3 = f32x2_to_bf16x2(acc[2][dn0 + 1] * sc_lo, acc[3][dn0 + 1] * sc_lo);
                s0 = f32x2_to_bf16x2(acc[0][dn0 + 2] * sc_hi, acc[1][dn0 + 2] * sc_hi);
                s1 = f32x2_to_bf16x2(acc[2][dn0 + 2] * sc_lo, acc[3][dn0 + 2] * sc_lo);
                s2 = f32x2_to_bf16x2(acc[0][dn0 + 3] * sc_hi, acc[1][dn0 + 3] * sc_hi);
                s3 = f32x2_to_bf16x2(acc[2][dn0 + 3] * sc_lo, acc[3][dn0 + 3] * sc_lo);
            } else {
                r0 = f32x2_to_bf16x2(acc[0][dn0 + 0], acc[1][dn0 + 0]);
                r1 = f32x2_to_bf16x2(acc[2][dn0 + 0], acc[3][dn0 + 0]);
                r2 = f32x2_to_bf16x2(acc[0][dn0 + 1], acc[1][dn0 + 1]);
                r3 = f32x2_to_bf16x2(acc[2][dn0 + 1], acc[3][dn0 + 1]);
                s0 = f32x2_to_bf16x2(acc[0][dn0 + 2], acc[1][dn0 + 2]);
                s1 = f32x2_to_bf16x2(acc[2][dn0 + 2], acc[3][dn0 + 2]);
                s2 = f32x2_to_bf16x2(acc[0][dn0 + 3], acc[1][dn0 + 3]);
                s3 = f32x2_to_bf16x2(acc[2][dn0 + 3], acc[3][dn0 + 3]);
            }
            ptx_stmatrix_x4_saddr(st_addr0, r0, r1, r2, r3);
            ptx_stmatrix_x4_saddr(st_addr0 ^ 32u, s0, s1, s2, s3);
            ptx_bar_warp_sync();
            u32x8 qv;
            ptx_lds_v4_u32(ld_addr0, qv.x0, qv.x1, qv.x2, qv.x3);
            ptx_lds_v4_u32(ld_addr0 ^ 16u, qv.x4, qv.x5, qv.x6, qv.x7);
            int col = d_off + grp * 32 + ld_half * 16;
            if (use_red) {
                if (row_ok && col + 8 <= D_lim) {
                    red_global_add_bf16x8_hint(dst_row + col, qv.x0, qv.x1, qv.x2, qv.x3, pol_el);
                }
                if (row_ok && col + 16 <= D_lim) {
                    red_global_add_bf16x8_hint(dst_row + col + 8, qv.x4, qv.x5, qv.x6, qv.x7, pol_el);
                }
            } else if (row_ok && col + 16 <= D_lim) {
                st_global_256_na_efl2(dst_row + col, qv);
            }
            ptx_bar_warp_sync();
        }
    } else {
        int g = lane >> 2;
        int lt = lane & 3;
        int r_hi = row_base + g;
        int r_lo = r_hi + 8;
        if (r_hi < T) {
            __nv_bfloat16* dst = out + (static_cast<int64_t>(r_hi) * H + h) * D_lim;
            attn_store_bf16_row<N_DN, true, APPLY_SCALE>(dst, acc[0], acc[1], sc_hi, d_off, D_lim, lt);
        }
        if (r_lo < T) {
            __nv_bfloat16* dst = out + (static_cast<int64_t>(r_lo) * H + h) * D_lim;
            attn_store_bf16_row<N_DN, true, APPLY_SCALE>(dst, acc[2], acc[3], sc_lo, d_off, D_lim, lt);
        }
    }
}

// ============================================================================
// Double-Buffered SMEM-A / SMEM-B GEMM (K@Q^T for DK=576 & V@dO^T for DV<=512)
// ============================================================================

template <int HALF_STRIDE_B, int STRIP_ROW_B>
__device__ __forceinline__ void nvfp4_omma_wp4_chunk32_db(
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
            int nwp = wp + 1;
            uint32_t addr = b_addr
                + static_cast<uint32_t>((nwp >> 1) * HALF_STRIDE_B + (nwp & 1) * (16 * STRIP_ROW_B));
            ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], addr);
        }
        nvfp4_omma_wp_pair(
            acc, wp, a0, a1, a2, a3, bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur],
            sfa, (wp < 2) ? sfb0 : sfb1
        );
    }
}

template <int D_PAD, bool LOW_REG = false>
__device__ __forceinline__ void nvfp4_wide_dkv_gemm_asmem_b_db(
    float (&s_acc)[4][8],
    uint32_t s_a_base, uint32_t s_sfa_base,
    uint32_t s_b_base, uint32_t s_sfb_base,
    int wm, int wd, int lane
) {
    constexpr int HALF_STRIDE_B = 16 * D_PAD;
    constexpr int SF_ROW_B = D_PAD >> 4;
    constexpr int N_ST64 = D_PAD >> 7;
    constexpr bool HAS_TAIL32 = ((D_PAD & 64) != 0);
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int q_chunk = wm >> 1;
    int q_rc = (wm & 1) * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;

    if constexpr (D_PAD == 512) {
        uint32_t sfa_s = s_sfa_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * 32 + wd * 16);
        uint32_t sfb_s = s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * 32 + wd * 16);
        uint32_t a_s0 = s_a_base + static_cast<uint32_t>(
            q_chunk * 8192 + (wd * 2) * 2048 + swz_strip64(q_rc + (lane & 15), ((lane >> 4) & 1) << 4, 32)
        );
        uint32_t b_s0 = s_b_base + static_cast<uint32_t>((wd * 2) * 2048 + swz_strip64(b_lrow, b_lcol, 32));
        if constexpr (LOW_REG) {
            #pragma unroll 1
            for (int loc = 0; loc < 4; ++loc) {
                uint32_t a_addr = (a_s0 + static_cast<uint32_t>((loc >> 1) * 2048))
                                ^ static_cast<uint32_t>((loc & 1) * 32);
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_addr);
                uint32_t sfa  = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 4));
                uint32_t sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 4));
                uint32_t sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(1024 + loc * 4));
                uint32_t b_loc = (b_s0 + static_cast<uint32_t>((loc >> 1) * 2048))
                               ^ static_cast<uint32_t>((loc & 1) * 32);
                nvfp4_omma_wp4_chunk32_db<8192, 64>(s_acc, a0, a1, a2, a3, sfa, b_loc, sfb0, sfb1);
            }
        } else {
            #pragma unroll 1
            for (int grp = 0; grp < 2; ++grp) {
                uint32_t a_grp = a_s0 + static_cast<uint32_t>(grp * 2048);
                uint32_t b_grp = b_s0 + static_cast<uint32_t>(grp * 2048);
                uint32_t bb[4][2];
                ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_grp);
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                uint32_t sfa = 0u, sfb0 = 0u, sfb1 = 0u;
                #pragma unroll
                for (int step = 0; step < 8; ++step) {
                    int cur = step & 1;
                    int nxt = cur ^ 1;
                    int sub = step >> 2;
                    int wp = step & 3;
                    if (wp == 0) {
                        uint32_t sf_off = static_cast<uint32_t>((grp * 2 + sub) * 4);
                        ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_grp ^ static_cast<uint32_t>(sub * 32));
                        sfa  = ptx_lds_u32(sfa_s + sf_off);
                        sfb0 = ptx_lds_u32(sfb_s + sf_off);
                        sfb1 = ptx_lds_u32(sfb_s + 1024u + sf_off);
                    }
                    if (step + 1 < 8) {
                        int nsub = (step + 1) >> 2;
                        int nwp = (step + 1) & 3;
                        uint32_t b_addr = (b_grp ^ static_cast<uint32_t>(nsub * 32))
                                        + static_cast<uint32_t>((nwp >> 1) * 8192 + (nwp & 1) * 1024);
                        ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], b_addr);
                    }
                    nvfp4_omma_wp_pair(
                        s_acc, wp, a0, a1, a2, a3, bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur],
                        sfa, (wp < 2) ? sfb0 : sfb1
                    );
                }
            }
        }
    } else {
        uint32_t a_s0 = s_a_base + static_cast<uint32_t>(
            q_chunk * HALF_STRIDE_B + swz_strip64(q_rc + (lane & 15), wd * 32 + (((lane >> 4) & 1) << 4), 32)
        );
        uint32_t b_s0 = s_b_base + static_cast<uint32_t>(swz_strip64(b_lrow, wd * 32 + b_lcol, 32));
        uint32_t sfa_s = s_sfa_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * SF_ROW_B + wd * 4);
        uint32_t sfb_s = s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * SF_ROW_B + wd * 4);
        if constexpr (LOW_REG) {
            #pragma unroll 1
            for (int loc = 0; loc < N_ST64; ++loc) {
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_s0 + static_cast<uint32_t>(loc * 2048));
                uint32_t sfa  = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 8));
                uint32_t sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 8));
                uint32_t sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(32 * SF_ROW_B + loc * 8));
                nvfp4_omma_wp4_chunk32_db<HALF_STRIDE_B, 64>(
                    s_acc, a0, a1, a2, a3, sfa, b_s0 + static_cast<uint32_t>(loc * 2048), sfb0, sfb1
                );
            }
        } else {
            constexpr int TOTAL_STEPS = N_ST64 * 4;
            uint32_t bb[4][2];
            ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_s0);
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            uint32_t sfa = 0u, sfb0 = 0u, sfb1 = 0u;
            #pragma unroll
            for (int step = 0; step < TOTAL_STEPS; ++step) {
                int cur = step & 1;
                int nxt = cur ^ 1;
                int loc = step >> 2;
                int wp = step & 3;
                if (wp == 0) {
                    ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_s0 + static_cast<uint32_t>(loc * 2048));
                    sfa  = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 8));
                    sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 8));
                    sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(32 * SF_ROW_B + loc * 8));
                }
                if (step + 1 < TOTAL_STEPS) {
                    int nloc = (step + 1) >> 2;
                    int nwp = (step + 1) & 3;
                    uint32_t b_addr = b_s0 + static_cast<uint32_t>(
                        nloc * 2048 + (nwp >> 1) * HALF_STRIDE_B + (nwp & 1) * 1024
                    );
                    ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], b_addr);
                }
                nvfp4_omma_wp_pair(
                    s_acc, wp, a0, a1, a2, a3, bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur],
                    sfa, (wp < 2) ? sfb0 : sfb1
                );
            }
        }
        if constexpr (HAS_TAIL32) {
            if (wd == 0) {
                uint32_t a_tail = s_a_base + static_cast<uint32_t>(
                    q_chunk * HALF_STRIDE_B + N_ST64 * 2048
                    + swz_fp8<32>(q_rc + (lane & 15), ((lane >> 4) & 1) << 4)
                );
                uint32_t sfa_t = s_sfa_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * SF_ROW_B + N_ST64 * 8);
                uint32_t b_tail = s_b_base + static_cast<uint32_t>(N_ST64 * 2048 + swz_fp8<32>(b_lrow, b_lcol));
                uint32_t sfb_t = s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * SF_ROW_B + N_ST64 * 8);
                uint32_t a0, a1, a2, a3;
                ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_tail);
                uint32_t sfa_u = ptx_lds_u32(sfa_t);
                uint32_t sfb0 = ptx_lds_u32(sfb_t);
                uint32_t sfb1 = ptx_lds_u32(sfb_t + static_cast<uint32_t>(32 * SF_ROW_B));
                nvfp4_omma_wp4_chunk32_db<HALF_STRIDE_B, 32>(s_acc, a0, a1, a2, a3, sfa_u, b_tail, sfb0, sfb1);
            }
        }
    }
}

// ============================================================================
// Half-Split Warp-Pair Reduce-Scatter (wd=0 owns r_hi, wd=1 owns r_lo; 1 bar)
// ============================================================================

template <int SRED_PASSES>
__device__ __forceinline__ void nvfp4_wide_dkv_s_reduce_scatter(
    float (&st_acc)[4][8], uint32_t sbase, uint32_t off_sred, int wm, int wd, int lane
) {
    constexpr int K_PER_PASS = 4 / SRED_PASSES;
    constexpr int WARP_STRIDE = K_PER_PASS * 512;
    uint32_t w_base = sbase + off_sred + static_cast<uint32_t>((wm * 2 + wd) * WARP_STRIDE + lane * 16);
    uint32_t r_base = sbase + off_sred + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * WARP_STRIDE + lane * 16);
    #pragma unroll
    for (int pass = 0; pass < SRED_PASSES; ++pass) {
        int kb = pass * K_PER_PASS;
        #pragma unroll
        for (int j = 0; j < K_PER_PASS; ++j) {
            int w0 = (kb + j) * 2;
            int w1 = w0 + 1;
            float v0 = (wd == 0) ? st_acc[2][w0] : st_acc[0][w0];
            float v1 = (wd == 0) ? st_acc[3][w0] : st_acc[1][w0];
            float v2 = (wd == 0) ? st_acc[2][w1] : st_acc[0][w1];
            float v3 = (wd == 0) ? st_acc[3][w1] : st_acc[1][w1];
            ptx_sts_v4_u32(
                w_base + static_cast<uint32_t>(j * 512),
                __float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), __float_as_uint(v3)
            );
        }
        ptx_bar_sync(1 + wm, 64);
        #pragma unroll
        for (int j = 0; j < K_PER_PASS; ++j) {
            int w0 = (kb + j) * 2;
            int w1 = w0 + 1;
            float p0, p1, p2, p3;
            ptx_lds_v4_f32(r_base + static_cast<uint32_t>(j * 512), p0, p1, p2, p3);
            st_acc[0][w0] = ((wd == 0) ? st_acc[0][w0] : st_acc[2][w0]) + p0;
            st_acc[1][w0] = ((wd == 0) ? st_acc[1][w0] : st_acc[3][w0]) + p1;
            st_acc[0][w1] = ((wd == 0) ? st_acc[0][w1] : st_acc[2][w1]) + p2;
            st_acc[1][w1] = ((wd == 0) ? st_acc[1][w1] : st_acc[3][w1]) + p3;
        }
        if (pass + 1 < SRED_PASSES) ptx_bar_sync(1 + wm, 64);
    }
}

// ============================================================================
// Half-Split Backward dV: Score -> Early Skip -> Quant P^T -> 1-Bar Exchange
// ============================================================================

__device__ __forceinline__ bool nvfp4_wide_dv_score_quant_exchange(
    float (&st_acc)[4][8], float log2_ratio, uint32_t sld_base,
    bool is_full, int q0, int rk_mine, int T, int causal, int window_size,
    uint32_t s_ds_addr, uint32_t s_sd_addr,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    float sm_scale, float softcap,
    uint32_t sbase, uint32_t off_pexch, int wm, int wd, int lane,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfp_reg
) {
    int lt = lane & 3;
    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_sc = (softcap > 0.0f);
    float tmax = -1e30f;
    if (is_full && !has_sc) {
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float l0, du0, l1, du1;
            ptx_lds_v4_f32(sld_base + static_cast<uint32_t>((wn * 4 + lt) * 16), l0, du0, l1, du1);
            float d0 = __fmaf_rn(st_acc[0][wn], sm_scale_log2, -l0);
            float d1 = __fmaf_rn(st_acc[1][wn], sm_scale_log2, -l1);
            st_acc[0][wn] = d0;
            st_acc[1][wn] = d1;
            tmax = fmaxf(tmax, fmaxf(d0, d1));
        }
    } else {
        int q_lo_m = 0;
        uint32_t q_span_m = 0u;
        if (!is_full) {
            int single_doc = static_cast<int>(ptx_lds_u32(s_sd_addr) & 1u);
            int ds0 = static_cast<int>(ptx_lds_u32(s_ds_addr));
            int de0 = static_cast<int>(ptx_lds_u32(s_ds_addr + 4u));
            nvfp4_wide_dkv_hoist_bounds(rk_mine, T, causal, window_size, single_doc, ds0, de0, doc_start, doc_end, q_lo_m, q_span_m);
        }
        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float cap_l2 = softcap * LOG2E_F;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float l0, du0, l1, du1;
            ptx_lds_v4_f32(sld_base + static_cast<uint32_t>((wn * 4 + lt) * 16), l0, du0, l1, du1);
            float s0 = has_sc ? (cap_l2 * fast_tanh_f32(st_acc[0][wn] * sc_inv)) : (st_acc[0][wn] * sm_scale_log2);
            float s1 = has_sc ? (cap_l2 * fast_tanh_f32(st_acc[1][wn] * sc_inv)) : (st_acc[1][wn] * sm_scale_log2);
            if (!is_full) {
                int qp0 = q0 + wn * 8 + (lt << 1);
                s0 = (static_cast<uint32_t>(qp0 - q_lo_m) < q_span_m) ? s0 : -1e30f;
                s1 = (static_cast<uint32_t>(qp0 + 1 - q_lo_m) < q_span_m) ? s1 : -1e30f;
            }
            float d0 = s0 - l0;
            float d1 = s1 - l1;
            st_acc[0][wn] = d0;
            st_acc[1][wn] = d1;
            tmax = fmaxf(tmax, fmaxf(d0, d1));
        }
    }

    bool my_active = !__all_sync(0xffffffffu, (tmax + log2_ratio) < -11.5f);
    uint32_t pa0_m = 0u, pa2_m = 0u, sfp_m = 0u;
    if (my_active) {
        float bm[4];
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            int w1 = w0 + 1;
            float mx = fmaxf(fmaxf(st_acc[0][w0], st_acc[1][w0]), fmaxf(st_acc[0][w1], st_acc[1][w1]));
            bm[blk] = attn_quad_max_f32(mx) + log2_ratio;
        }
        // Quad-distributed pow2 scale (1 eval per quad instead of 4).
        float my_bm = (lt == 0) ? bm[0] : ((lt == 1) ? bm[1] : ((lt == 2) ? bm[2] : bm[3]));
        float my_nego = 0.0f, my_p2 = 0.0f;
        uint32_t my_sb = 0u;
        pow2_scale_p_fast(my_bm, -log2_ratio, my_nego, my_sb, my_p2);
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            int w1 = w0 + 1;
            sfp_m |= (__shfl_sync(0xffffffffu, my_sb, blk, 4) << (blk * 8));
            float neg_o = __shfl_sync(0xffffffffu, my_nego, blk, 4);
            uint16_t pk = ptx_cvt_f32x4_to_e2m1x4_u16(
                fast_ex2_f32(st_acc[0][w0] + neg_o),
                fast_ex2_f32(st_acc[1][w0] + neg_o),
                fast_ex2_f32(st_acc[0][w1] + neg_o),
                fast_ex2_f32(st_acc[1][w1] + neg_o)
            );
            if (blk == 0) pa0_m = pk;
            else if (blk == 1) pa0_m |= (static_cast<uint32_t>(pk) << 16);
            else if (blk == 2) pa2_m = pk;
            else pa2_m |= (static_cast<uint32_t>(pk) << 16);
        }
        pa0_m = transpose_4x4_bytes_quad(pa0_m, lt);
        pa2_m = transpose_4x4_bytes_quad(pa2_m, lt);
    }

    uint32_t pw = sbase + off_pexch + static_cast<uint32_t>((wm * 2 + wd) * 512 + lane * 16);
    uint32_t pr = sbase + off_pexch + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * 512 + lane * 16);
    ptx_sts_v4_u32(pw, pa0_m, pa2_m, sfp_m, my_active ? 1u : 0u);
    ptx_bar_sync(1 + wm, 64);

    uint32_t peer_a0, peer_a2, peer_sfp, peer_act;
    ptx_lds_v4_u32(pr, peer_a0, peer_a2, peer_sfp, peer_act);
    if (!my_active && (peer_act == 0u)) {
        return false;
    }
    pa0 = (wd == 0) ? pa0_m : peer_a0;
    pa1 = (wd == 0) ? peer_a0 : pa0_m;
    pa2 = (wd == 0) ? pa2_m : peer_a2;
    pa3 = (wd == 0) ? peer_a2 : pa2_m;
    sfp_reg = (((lane & 1) == 0) ^ (wd != 0)) ? sfp_m : peer_sfp;
    return true;
}

// ============================================================================
// Half-Split Backward dK: Score Check -> Early Skip -> P -> Quant dS^T -> Exchange
// ============================================================================

__device__ __forceinline__ bool nvfp4_wide_dk_scores_half_check(
    float (&st_acc)[4][8], float log2_ratio, uint32_t sld_base,
    bool is_full, int q0, int rk_mine, int T, int causal, int window_size,
    uint32_t s_ds_addr, uint32_t s_sd_addr,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    float sm_scale, float softcap,
    uint32_t sbase, uint32_t off_act, int wm, int wd, int lane, bool& my_active_out
) {
    int lt = lane & 3;
    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_sc = (softcap > 0.0f);
    float tmax = -1e30f;
    if (is_full && !has_sc) {
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float l0, du0, l1, du1;
            ptx_lds_v4_f32(sld_base + static_cast<uint32_t>((wn * 4 + lt) * 16), l0, du0, l1, du1);
            float d0 = __fmaf_rn(st_acc[0][wn], sm_scale_log2, log2_ratio - l0);
            float d1 = __fmaf_rn(st_acc[1][wn], sm_scale_log2, log2_ratio - l1);
            st_acc[0][wn] = d0;
            st_acc[1][wn] = d1;
            tmax = fmaxf(tmax, fmaxf(d0, d1));
        }
    } else {
        int q_lo_m = 0;
        uint32_t q_span_m = 0u;
        if (!is_full) {
            int single_doc = static_cast<int>(ptx_lds_u32(s_sd_addr) & 1u);
            int ds0 = static_cast<int>(ptx_lds_u32(s_ds_addr));
            int de0 = static_cast<int>(ptx_lds_u32(s_ds_addr + 4u));
            nvfp4_wide_dkv_hoist_bounds(rk_mine, T, causal, window_size, single_doc, ds0, de0, doc_start, doc_end, q_lo_m, q_span_m);
        }
        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float cap_l2 = softcap * LOG2E_F;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float l0, du0, l1, du1;
            ptx_lds_v4_f32(sld_base + static_cast<uint32_t>((wn * 4 + lt) * 16), l0, du0, l1, du1);
            float s0 = has_sc ? (cap_l2 * fast_tanh_f32(st_acc[0][wn] * sc_inv)) : (st_acc[0][wn] * sm_scale_log2);
            float s1 = has_sc ? (cap_l2 * fast_tanh_f32(st_acc[1][wn] * sc_inv)) : (st_acc[1][wn] * sm_scale_log2);
            if (!is_full) {
                int qp0 = q0 + wn * 8 + (lt << 1);
                s0 = (static_cast<uint32_t>(qp0 - q_lo_m) < q_span_m) ? s0 : -1e30f;
                s1 = (static_cast<uint32_t>(qp0 + 1 - q_lo_m) < q_span_m) ? s1 : -1e30f;
            }
            float d0 = s0 - l0 + log2_ratio;
            float d1 = s1 - l1 + log2_ratio;
            st_acc[0][wn] = d0;
            st_acc[1][wn] = d1;
            tmax = fmaxf(tmax, fmaxf(d0, d1));
        }
    }
    bool my_active = !__all_sync(0xffffffffu, tmax < -11.5f);
    my_active_out = my_active;
    if (lane == 0) {
        ptx_sts_u32(sbase + off_act + static_cast<uint32_t>((wm * 2 + wd) * 4), my_active ? 1u : 0u);
    }
    ptx_bar_sync(1 + wm, 64);
    bool peer_active = (ptx_lds_u32(sbase + off_act + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * 4)) != 0u);
    return my_active || peer_active;
}

template <bool STORE_BF16>
__device__ __forceinline__ void nvfp4_wide_dk_ex2_half(
    const float (&st_acc)[4][8],
    float (&p_f32)[2][STORE_BF16 ? 1 : 8],
    uint32_t (&p_bf16)[STORE_BF16 ? 8 : 1],
    float log2_ratio, uint32_t sld_base, float softcap, int lt, bool my_active
) {
    if (!my_active) {
        if constexpr (STORE_BF16) {
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) p_bf16[wn] = 0u;
        } else {
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) {
                p_f32[0][wn] = 0.0f;
                p_f32[1][wn] = 0.0f;
            }
        }
        return;
    }
    bool has_sc = (softcap > 0.0f);
    float inv_cl2 = has_sc ? attn_rcp_f32(softcap * LOG2E_F) : 0.0f;
    #pragma unroll
    for (int wn = 0; wn < 8; ++wn) {
        float p0 = fast_ex2_f32(st_acc[0][wn]);
        float p1 = fast_ex2_f32(st_acc[1][wn]);
        if (has_sc) {
            float l0, du0, l1, du1;
            ptx_lds_v4_f32(sld_base + static_cast<uint32_t>((wn * 4 + lt) * 16), l0, du0, l1, du1);
            float t0 = fminf(fmaxf((st_acc[0][wn] + l0 - log2_ratio) * inv_cl2, -1.0f), 1.0f);
            float t1 = fminf(fmaxf((st_acc[1][wn] + l1 - log2_ratio) * inv_cl2, -1.0f), 1.0f);
            p0 *= (1.0f - t0 * t0);
            p1 *= (1.0f - t1 * t1);
        }
        if constexpr (STORE_BF16) {
            p_bf16[wn] = f32x2_to_bf16x2(p0, p1);
        } else {
            p_f32[0][wn] = p0;
            p_f32[1][wn] = p1;
        }
    }
}

template <bool LOAD_BF16>
__device__ __forceinline__ void nvfp4_wide_dk_quant_dst_exchange(
    float (&st_acc)[4][8],
    const float (&p_f32)[2][LOAD_BF16 ? 1 : 8],
    const uint32_t (&p_bf16)[LOAD_BF16 ? 8 : 1],
    float sm_scale, uint32_t sld_base,
    uint32_t sbase, uint32_t off_exch, uint32_t off_act, int wm, int wd, int lane,
    uint32_t& da0, uint32_t& da1, uint32_t& da2, uint32_t& da3, uint32_t& sfds_reg
) {
    int lt = lane & 3;
    uint32_t da0_m = 0u, da2_m = 0u, sfds_m = 0u;
    bool my_active = (ptx_lds_u32(sbase + off_act + static_cast<uint32_t>((wm * 2 + wd) * 4)) != 0u);
    if (my_active) {
        float sm_scale_pre = sm_scale * ATTN_PRESCALE_F;
        float sm_scale_pre_div6 = sm_scale_pre * (1.0f / 6.0f);
        float am[4];
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            int w1 = w0 + 1;
            float l00, D00, l01, D01, l10, D10, l11, D11;
            ptx_lds_v4_f32(sld_base + static_cast<uint32_t>((w0 * 4 + lt) * 16), l00, D00, l01, D01);
            ptx_lds_v4_f32(sld_base + static_cast<uint32_t>((w1 * 4 + lt) * 16), l10, D10, l11, D11);
            float p0, p1, p2, p3;
            if constexpr (LOAD_BF16) {
                ptx_bf16x2_to_f32x2(p_bf16[w0], p0, p1);
                ptx_bf16x2_to_f32x2(p_bf16[w1], p2, p3);
            } else {
                p0 = p_f32[0][w0];
                p1 = p_f32[1][w0];
                p2 = p_f32[0][w1];
                p3 = p_f32[1][w1];
            }
            float d0 = p0 * (st_acc[0][w0] - D00);
            float d1 = p1 * (st_acc[1][w0] - D01);
            float d2 = p2 * (st_acc[0][w1] - D10);
            float d3 = p3 * (st_acc[1][w1] - D11);
            st_acc[0][w0] = d0;
            st_acc[1][w0] = d1;
            st_acc[0][w1] = d2;
            st_acc[1][w1] = d3;
            am[blk] = attn_quad_max_f32(attn_amax4_f32(d0, d1, d2, d3));
        }
        // Quad-distributed single encode_ue4m3: 1 MUFU.RCP per warp (8x fewer vs full-row)!
        float my_am = (lt == 0) ? am[0] : ((lt == 1) ? am[1] : ((lt == 2) ? am[2] : am[3]));
        float my_inv = 0.0f;
        uint32_t my_sfb = static_cast<uint32_t>(encode_ue4m3(my_am * sm_scale_pre_div6, my_inv));
        float my_sc = my_inv * sm_scale_pre;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            int w1 = w0 + 1;
            sfds_m |= (__shfl_sync(0xffffffffu, my_sfb, blk, 4) << (blk * 8));
            float sc = __shfl_sync(0xffffffffu, my_sc, blk, 4);
            uint16_t pk = ptx_cvt_f32x4_to_e2m1x4_u16(
                st_acc[0][w0] * sc, st_acc[1][w0] * sc, st_acc[0][w1] * sc, st_acc[1][w1] * sc
            );
            if (blk == 0) da0_m = pk;
            else if (blk == 1) da0_m |= (static_cast<uint32_t>(pk) << 16);
            else if (blk == 2) da2_m = pk;
            else da2_m |= (static_cast<uint32_t>(pk) << 16);
        }
        da0_m = transpose_4x4_bytes_quad(da0_m, lt);
        da2_m = transpose_4x4_bytes_quad(da2_m, lt);
    }

    uint32_t dw = sbase + off_exch + static_cast<uint32_t>((wm * 2 + wd) * 512 + lane * 16);
    uint32_t dr = sbase + off_exch + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * 512 + lane * 16);
    ptx_sts_v4_u32(dw, da0_m, da2_m, sfds_m, 0u);
    ptx_bar_sync(1 + wm, 64);

    uint32_t peer_da0, peer_da2, peer_sfds, unused_w;
    ptx_lds_v4_u32(dr, peer_da0, peer_da2, peer_sfds, unused_w);
    da0 = (wd == 0) ? da0_m : peer_da0;
    da1 = (wd == 0) ? peer_da0 : da0_m;
    da2 = (wd == 0) ? da2_m : peer_da2;
    da3 = (wd == 0) ? peer_da2 : da2_m;
    sfds_reg = (((lane & 1) == 0) ^ (wd != 0)) ? sfds_m : peer_sfds;
}
