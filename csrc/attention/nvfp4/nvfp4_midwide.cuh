#pragma once
// SM121A (Blackwell GB10) Mid-Wide Attention (MLA192 & D256/Asym-256x128) Shared Primitives.
// - Physics-driven <=16 MB L2-budgeted causal-LPT tile schedulers (Fwd, dQ, dKV)
// - Hoisted per-row 1-cmp mask bounds + per-warp diagonal-chunk live check
// - Continuous double-buffered OMMA.SF.16864 loc/wp and DP+SF inner loops
// - Warp-private 1 KB STSM.16.x4 + 2x LDS.128 + STG.E.NA.EFL2.256 BF16 epilogue
// - Hybrid Reg+SMEM p_bf16 backward dQ score/quant helpers (early-skip + folded scale)

#include "attention/nvfp4/nvfp4_epilogue.cuh"

// ============================================================================
// Physics-Driven <=16 MB L2-Budgeted Causal-LPT Schedulers (Fwd / dQ / dKV)
// ============================================================================

template <int BQ, int BK, int KV_TX_B, bool CAP_TO_WAVE = false>
__device__ __forceinline__ int nvfp4_calc_l2_shk(int n_qt, int n_kt, int H_k, int G, int causal, int window_size) {
    if (!causal) return 1;
    constexpr int MAX_TILES_L2 = 16777216 / KV_TX_B;
    int act_kt = (window_size > 0) ? min(n_kt, (window_size + BQ + BK - 1) / BK) : n_kt;
    int max_s = MAX_TILES_L2 / max(act_kt, 1);
    if constexpr (CAP_TO_WAVE) {
        int ctas_per_hk = max(G * n_qt, 1);
        int wave_s = (128 + ctas_per_hk - 1) / ctas_per_hk;
        if (wave_s <= 1) return 1;
        max_s = min(max_s, wave_s);
    }
    if (max_s < 1) max_s = 1;
    if (max_s >= H_k) return H_k;
    int n_grp = (H_k + max_s - 1) / max_s;
    return (H_k + n_grp - 1) / n_grp;
}

template <int BQ, int BK>
__device__ __forceinline__ void nvfp4_decode_q_tile_l2_shk(
    int w, int S_hk, int n_qt, int n_kt, int H_k, int G, int T, int causal, int window_size,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int& qt_o, int& hq_o, int& hk_o, int& ks_o, int& ke_o,
    int& sdoc_o, int& ds_o, int& de_o
) {
    uint32_t wu = static_cast<uint32_t>(w);
    uint32_t gu = static_cast<uint32_t>(G);
    uint32_t grp_tiles = static_cast<uint32_t>(S_hk) * gu * static_cast<uint32_t>(n_qt);
    uint32_t grp = wu / grp_tiles;
    uint32_t rem = wu - grp * grp_tiles;
    int hk_base = static_cast<int>(grp) * S_hk;
    uint32_t hk_cnt = static_cast<uint32_t>(min(S_hk, H_k - hk_base));
    uint32_t per_qt = hk_cnt * gu;
    uint32_t qt_rev = rem / per_qt;
    uint32_t rem2 = rem - qt_rev * per_qt;
    uint32_t hk_in = rem2 / gu;
    uint32_t gi = rem2 - hk_in * gu;
    hk_o = hk_base + static_cast<int>(hk_in);
    hq_o = hk_o * G + static_cast<int>(gi);
    qt_o = causal ? (n_qt - 1 - static_cast<int>(qt_rev)) : static_cast<int>(qt_rev);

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

template <int BK, int BQ, int Q_TX_B, bool CAP_TO_WAVE = false>
__device__ __forceinline__ int nvfp4_calc_l2_hgrp(
    int n_qt, int n_kt, int H_k, int G, int causal, int window_size
) {
    if (!causal || window_size > 0) return 1;
    constexpr int MAX_TILES_L2 = 16777216 / Q_TX_B;
    int max_h = MAX_TILES_L2 / max(G * max(n_qt, 1), 1);
    if constexpr (CAP_TO_WAVE) {
        int wave_h = (128 + max(n_kt, 1) - 1) / max(n_kt, 1);
        if (wave_h <= 1) return 1;
        max_h = min(max_h, wave_h);
    }
    if (max_h < 1) max_h = 1;
    if (max_h >= H_k) return H_k;
    int n_grp = (H_k + max_h - 1) / max_h;
    return (H_k + n_grp - 1) / n_grp;
}

template <int BK, int BQ>
__device__ __forceinline__ void nvfp4_decode_dkv_tile_l2_hgrp(
    int w, int H_grp, int n_qt, int n_kt, int H_k, int G, int T, int causal, int window_size,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int& kt_o, int& hk_o, int& qt_s_o, int& n_qt_act_o, int& tot_steps_o,
    int& sdoc_o, int& ds0_o, int& de0_o
) {
    uint32_t wu = static_cast<uint32_t>(w);
    uint32_t grp_tiles = static_cast<uint32_t>(H_grp) * static_cast<uint32_t>(n_kt);
    uint32_t grp = wu / grp_tiles;
    uint32_t rem = wu - grp * grp_tiles;
    int hk_base = static_cast<int>(grp) * H_grp;
    uint32_t hk_cnt = static_cast<uint32_t>(min(H_grp, H_k - hk_base));
    uint32_t kt_u = rem / hk_cnt;
    kt_o = static_cast<int>(kt_u);
    hk_o = hk_base + static_cast<int>(rem - kt_u * hk_cnt);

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

// ============================================================================
// Hoisted Per-Row 1-Cmp Mask + Warp Diagonal Skip
// ============================================================================

__device__ __forceinline__ void nvfp4_hoist_q_bounds(
    int r_pos, int T, int causal, int window_size, int single_doc, int cta_ds, int cta_de,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int& k_lo_out, uint32_t& k_span_out
) {
    if (r_pos >= T) {
        k_lo_out = 0;
        k_span_out = 0u;
        return;
    }
    int ds = (single_doc != 0) ? cta_ds : ((doc_start != nullptr) ? doc_start[r_pos] : 0);
    int de = (single_doc != 0) ? cta_de : ((doc_end   != nullptr) ? doc_end[r_pos]   : T);
    int k_lo = (window_size > 0) ? max(ds, r_pos - window_size + 1) : ds;
    int k_hi = causal ? min(de, r_pos + 1) : min(de, T);
    k_lo_out = k_lo;
    k_span_out = static_cast<uint32_t>(max(k_hi - k_lo, 0));
}

__device__ __forceinline__ bool nvfp4_kc_warp_live(
    bool is_full, int k_base, int k_lo_hi, uint32_t k_span_hi, int k_lo_lo, uint32_t k_span_lo
) {
    if (is_full) return true;
    int k_end = k_base + 64;
    bool h_ok = (k_span_hi > 0u) && (k_lo_hi < k_end) && (k_lo_hi + static_cast<int>(k_span_hi) > k_base);
    bool l_ok = (k_span_lo > 0u) && (k_lo_lo < k_end) && (k_lo_lo + static_cast<int>(k_span_lo) > k_base);
    return __any_sync(0xffffffffu, h_ok || l_ok);
}

__device__ __forceinline__ bool nvfp4_kc_warp_live_ondemand(
    bool is_full, int k_base, int r_hi, int r_lo, int T,
    int causal, int window_size, int single_doc, int cta_ds, int cta_de,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end
) {
    if (is_full) return true;
    int k_lo_hi, k_lo_lo;
    uint32_t k_span_hi, k_span_lo;
    nvfp4_hoist_q_bounds(r_hi, T, causal, window_size, single_doc, cta_ds, cta_de, doc_start, doc_end, k_lo_hi, k_span_hi);
    nvfp4_hoist_q_bounds(r_lo, T, causal, window_size, single_doc, cta_ds, cta_de, doc_start, doc_end, k_lo_lo, k_span_lo);
    return nvfp4_kc_warp_live(false, k_base, k_lo_hi, k_span_hi, k_lo_lo, k_span_lo);
}

__device__ __forceinline__ void nvfp4_fwd_score_blocks_hoisted(
    float (&s_acc)[4][8], float (&blk_mh)[4], float (&blk_ml)[4], float& mul_s,
    bool is_full, int k_base,
    int k_lo_hi, uint32_t k_span_hi, int k_lo_lo, uint32_t k_span_lo,
    float sm_scale_log2, float sc_inv, float cap_l2, bool has_sc, int lt
) {
    if (is_full && !has_sc) {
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
        float post_mul = has_sc ? cap_l2 : sm_scale_log2;
        mul_s = post_mul;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            float mh_b = -1e25f;
            float ml_b = -1e25f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int wn = w0 + j;
                float s0 = s_acc[0][wn];
                float s1 = s_acc[1][wn];
                float s2 = s_acc[2][wn];
                float s3 = s_acc[3][wn];
                if (has_sc) {
                    s0 = fast_tanh_f32(s0 * sc_inv);
                    s1 = fast_tanh_f32(s1 * sc_inv);
                    s2 = fast_tanh_f32(s2 * sc_inv);
                    s3 = fast_tanh_f32(s3 * sc_inv);
                }
                if (!is_full) {
                    int kc0 = k_base + wn * 8 + (lt << 1);
                    int kc1 = kc0 + 1;
                    s0 = (static_cast<uint32_t>(kc0 - k_lo_hi) < k_span_hi) ? s0 : -1e25f;
                    s1 = (static_cast<uint32_t>(kc1 - k_lo_hi) < k_span_hi) ? s1 : -1e25f;
                    s2 = (static_cast<uint32_t>(kc0 - k_lo_lo) < k_span_lo) ? s2 : -1e25f;
                    s3 = (static_cast<uint32_t>(kc1 - k_lo_lo) < k_span_lo) ? s3 : -1e25f;
                }
                s_acc[0][wn] = s0;
                s_acc[1][wn] = s1;
                s_acc[2][wn] = s2;
                s_acc[3][wn] = s3;
                mh_b = fmaxf(mh_b, fmaxf(s0, s1));
                ml_b = fmaxf(ml_b, fmaxf(s2, s3));
            }
            blk_mh[blk] = attn_quad_max_f32(mh_b) * post_mul;
            blk_ml[blk] = attn_quad_max_f32(ml_b) * post_mul;
        }
    }
}

// ============================================================================
// Continuous Double-Buffered OMMA.SF.16864 Inner Loops (Zero LDSM/SF Stalls)
// ============================================================================

// MLA192 QK^T: Q_fp4/Q_fp8 in regs, continuous 16-step double-buffered K/K8 LDSM (0 prefetch gaps) + 2x LDS.64 SFK.
__device__ __forceinline__ void nvfp4_mla192_qk_db(
    float (&s_acc)[4][8],
    const uint32_t (&q_reg)[4][2], const uint32_t (&q8_reg)[4][2],
    const uint32_t (&sfq_reg)[2], uint32_t sfq8_reg,
    uint32_t k_kc, uint32_t sfk_kc, uint32_t k8_kc, uint32_t sfk8_kc
) {
    uint32_t sfk0_0 = ptx_lds_u32(sfk_kc);
    uint32_t sfk0_1 = ptx_lds_u32(sfk_kc + 4u);
    uint32_t sfk1_0 = ptx_lds_u32(sfk_kc + 32u * 8u);
    uint32_t sfk1_1 = ptx_lds_u32(sfk_kc + 32u * 8u + 4u);
    uint32_t sfk8_0 = ptx_lds_u32(sfk8_kc);
    uint32_t sfk8_1 = ptx_lds_u32(sfk8_kc + 32u * 4u);
    uint32_t bb[4][2];
    ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], k_kc);
    #pragma unroll
    for (int step = 0; step < 16; ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        int grp = step >> 2;
        int wp = step & 3;
        if (step + 1 < 16) {
            int ngrp = (step + 1) >> 2;
            int nwp = (step + 1) & 3;
            uint32_t base = (ngrp < 2) ? k_kc : k8_kc;
            uint32_t addr = (base ^ static_cast<uint32_t>((ngrp & 1) * 32)) + static_cast<uint32_t>(nwp * 1024);
            ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], addr);
        }
        if (grp < 2) {
            uint32_t sfb = (grp == 0) ? ((wp < 2) ? sfk0_0 : sfk1_0) : ((wp < 2) ? sfk0_1 : sfk1_1);
            nvfp4_omma_wp_pair(
                s_acc, wp, q_reg[0][grp], q_reg[1][grp], q_reg[2][grp], q_reg[3][grp],
                bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur], sfq_reg[grp], sfb
            );
        } else {
            uint32_t sfb = (wp < 2) ? sfk8_0 : sfk8_1;
            int w0 = wp * 2;
            int w1 = w0 + 1;
            int d8 = grp - 2;
            if (d8 == 0) {
                if ((wp & 1) == 0) {
                    qmma_sf_16832_bt<0, 0, 0, 0>(s_acc[0][w0], s_acc[1][w0], s_acc[2][w0], s_acc[3][w0], q8_reg[0][0], q8_reg[1][0], q8_reg[2][0], q8_reg[3][0], bb[0][cur], bb[1][cur], sfq8_reg, sfb);
                    qmma_sf_16832_bt<0, 0, 0, 1>(s_acc[0][w1], s_acc[1][w1], s_acc[2][w1], s_acc[3][w1], q8_reg[0][0], q8_reg[1][0], q8_reg[2][0], q8_reg[3][0], bb[2][cur], bb[3][cur], sfq8_reg, sfb);
                } else {
                    qmma_sf_16832_bt<0, 0, 0, 2>(s_acc[0][w0], s_acc[1][w0], s_acc[2][w0], s_acc[3][w0], q8_reg[0][0], q8_reg[1][0], q8_reg[2][0], q8_reg[3][0], bb[0][cur], bb[1][cur], sfq8_reg, sfb);
                    qmma_sf_16832_bt<0, 0, 0, 3>(s_acc[0][w1], s_acc[1][w1], s_acc[2][w1], s_acc[3][w1], q8_reg[0][0], q8_reg[1][0], q8_reg[2][0], q8_reg[3][0], bb[2][cur], bb[3][cur], sfq8_reg, sfb);
                }
            } else {
                if ((wp & 1) == 0) {
                    qmma_sf_16832_bt<1, 0, 1, 0>(s_acc[0][w0], s_acc[1][w0], s_acc[2][w0], s_acc[3][w0], q8_reg[0][1], q8_reg[1][1], q8_reg[2][1], q8_reg[3][1], bb[0][cur], bb[1][cur], sfq8_reg, sfb);
                    qmma_sf_16832_bt<1, 0, 1, 1>(s_acc[0][w1], s_acc[1][w1], s_acc[2][w1], s_acc[3][w1], q8_reg[0][1], q8_reg[1][1], q8_reg[2][1], q8_reg[3][1], bb[2][cur], bb[3][cur], sfq8_reg, sfb);
                } else {
                    qmma_sf_16832_bt<1, 0, 1, 2>(s_acc[0][w0], s_acc[1][w0], s_acc[2][w0], s_acc[3][w0], q8_reg[0][1], q8_reg[1][1], q8_reg[2][1], q8_reg[3][1], bb[0][cur], bb[1][cur], sfq8_reg, sfb);
                    qmma_sf_16832_bt<1, 0, 1, 3>(s_acc[0][w1], s_acc[1][w1], s_acc[2][w1], s_acc[3][w1], q8_reg[0][1], q8_reg[1][1], q8_reg[2][1], q8_reg[3][1], bb[2][cur], bb[3][cur], sfq8_reg, sfb);
                }
            }
        }
    }
}

// D=256 Fwd QK^T: Q in regs, continuous 16-step double-buffered K LDSM, low-reg per-loc SFK load.
template <bool PRELOAD_ALL_SF = false>
__device__ __forceinline__ void nvfp4_omma_d256_qk_db(
    float (&s_acc)[4][8],
    const uint32_t (&q_reg)[4][4],
    const uint32_t (&sfq_reg)[4],
    uint32_t k_stg, uint32_t sfk_s
) {
    uint32_t sfk0[PRELOAD_ALL_SF ? 4 : 1];
    uint32_t sfk1[PRELOAD_ALL_SF ? 4 : 1];
    if constexpr (PRELOAD_ALL_SF) {
        ptx_lds_v4_u32(sfk_s, sfk0[0], sfk0[1], sfk0[2], sfk0[3]);
        ptx_lds_v4_u32(sfk_s + 512u, sfk1[0], sfk1[1], sfk1[2], sfk1[3]);
    }
    uint32_t bb[4][2];
    ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], k_stg);
    uint32_t sfb0_c = 0u;
    uint32_t sfb1_c = 0u;
    #pragma unroll
    for (int step = 0; step < 16; ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        int loc = step >> 2;
        int wp = step & 3;
        if constexpr (!PRELOAD_ALL_SF) {
            if (wp == 0) {
                sfb0_c = ptx_lds_u32(sfk_s + static_cast<uint32_t>(loc * 4));
                sfb1_c = ptx_lds_u32(sfk_s + static_cast<uint32_t>(512 + loc * 4));
            }
        }
        if (step + 1 < 16) {
            int nloc = (step + 1) >> 2;
            int nwp = (step + 1) & 3;
            uint32_t k_nxt = ((k_stg + static_cast<uint32_t>((nloc >> 1) * 4096))
                            ^ static_cast<uint32_t>((nloc & 1) * 32))
                           + static_cast<uint32_t>(nwp * 1024);
            ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], k_nxt);
        }
        uint32_t sfb;
        if constexpr (PRELOAD_ALL_SF) {
            sfb = (wp < 2) ? sfk0[loc] : sfk1[loc];
        } else {
            sfb = (wp < 2) ? sfb0_c : sfb1_c;
        }
        nvfp4_omma_wp_pair(
            s_acc, wp, q_reg[0][loc], q_reg[1][loc], q_reg[2][loc], q_reg[3][loc],
            bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur], sfq_reg[loc], sfb
        );
    }
}

// D=256 / V=128 Bwd dQ: SMEM A (Q/dO) & SMEM B (K/V), double-buffered B LDSM per loc (0-spill).
template <int N_LOC>
__device__ __forceinline__ void nvfp4_omma_ab_loc_db(
    float (&s_acc)[4][8],
    uint32_t a_s0, uint32_t sfa_s,
    uint32_t b_stg, uint32_t sfb_s
) {
    #pragma unroll 1
    for (int loc = 0; loc < N_LOC; ++loc) {
        uint32_t a0, a1, a2, a3;
        uint32_t a_loc = (a_s0 + static_cast<uint32_t>((loc >> 1) * 4096))
                       ^ static_cast<uint32_t>((loc & 1) * 32);
        ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_loc);
        uint32_t sfa_c  = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 4));
        uint32_t sfb0_c = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 4));
        uint32_t sfb1_c = ptx_lds_u32(sfb_s + static_cast<uint32_t>(512 + loc * 4));
        uint32_t b_loc = (b_stg + static_cast<uint32_t>((loc >> 1) * 4096))
                       ^ static_cast<uint32_t>((loc & 1) * 32);
        nvfp4_omma_wp4_db<64>(s_acc, a0, a1, a2, a3, sfa_c, b_loc, sfb0_c, sfb1_c);
    }
}

// OMMA.SF.16864 DP loop with BOTH double-buffered LDSM (bb[4][2]) AND 2-reg double-buffered SF (sf_cur/sf_nxt).
template <int N_DP, int N_DN, int B_STEP_B, int SF_STEP_B, bool USE_QAT_RES>
__device__ __forceinline__ void nvfp4_omma_dp_loop_db_sf(
    float (&acc)[4][N_DN],
    uint32_t pa0, uint32_t pa1, uint32_t pa2, uint32_t pa3, uint32_t sfp,
    uint32_t b_addr, uint32_t sf_addr,
    bool do_res = false,
    uint32_t ra0 = 0u, uint32_t ra1 = 0u, uint32_t ra2 = 0u, uint32_t ra3 = 0u, uint32_t sfp_res = 0u
) {
    uint32_t bb[4][2];
    ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_addr);
    uint32_t sf_cur = ptx_lds_u32(sf_addr);
    uint32_t sf_nxt = (N_DP > 2) ? ptx_lds_u32(sf_addr + static_cast<uint32_t>(SF_STEP_B)) : 0u;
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
        int d0 = dp * 2;
        int d1 = d0 + 1;
        if ((dp & 1) == 0) {
            omma_sf_16864_bt<0, 0, 0, 0>(
                acc[0][d0], acc[1][d0], acc[2][d0], acc[3][d0],
                pa0, pa1, pa2, pa3, bb[0][cur], bb[1][cur], sfp, sf_cur
            );
            omma_sf_16864_bt<0, 0, 0, 1>(
                acc[0][d1], acc[1][d1], acc[2][d1], acc[3][d1],
                pa0, pa1, pa2, pa3, bb[2][cur], bb[3][cur], sfp, sf_cur
            );
            if constexpr (USE_QAT_RES) {
                if (do_res) {
                    omma_sf_16864_bt<0, 0, 0, 0>(
                        acc[0][d0], acc[1][d0], acc[2][d0], acc[3][d0],
                        ra0, ra1, ra2, ra3, bb[0][cur], bb[1][cur], sfp_res, sf_cur
                    );
                    omma_sf_16864_bt<0, 0, 0, 1>(
                        acc[0][d1], acc[1][d1], acc[2][d1], acc[3][d1],
                        ra0, ra1, ra2, ra3, bb[2][cur], bb[3][cur], sfp_res, sf_cur
                    );
                }
            }
        } else {
            omma_sf_16864_bt<0, 0, 0, 2>(
                acc[0][d0], acc[1][d0], acc[2][d0], acc[3][d0],
                pa0, pa1, pa2, pa3, bb[0][cur], bb[1][cur], sfp, sf_cur
            );
            omma_sf_16864_bt<0, 0, 0, 3>(
                acc[0][d1], acc[1][d1], acc[2][d1], acc[3][d1],
                pa0, pa1, pa2, pa3, bb[2][cur], bb[3][cur], sfp, sf_cur
            );
            if constexpr (USE_QAT_RES) {
                if (do_res) {
                    omma_sf_16864_bt<0, 0, 0, 2>(
                        acc[0][d0], acc[1][d0], acc[2][d0], acc[3][d0],
                        ra0, ra1, ra2, ra3, bb[0][cur], bb[1][cur], sfp_res, sf_cur
                    );
                    omma_sf_16864_bt<0, 0, 0, 3>(
                        acc[0][d1], acc[1][d1], acc[2][d1], acc[3][d1],
                        ra0, ra1, ra2, ra3, bb[2][cur], bb[3][cur], sfp_res, sf_cur
                    );
                }
            }
            sf_cur = sf_nxt;
            if (dp + 3 < N_DP) {
                sf_nxt = ptx_lds_u32(sf_addr + static_cast<uint32_t>(((dp >> 1) + 2) * SF_STEP_B));
            }
        }
    }
}

// ============================================================================
// Warp-Private 1 KB STSM.16.x4 + 2x LDS.128 + STG.E.NA.EFL2.256 Epilogue
// ============================================================================

template <int N_DN, bool APPLY_SCALE>
__device__ __forceinline__ void nvfp4_stsm_store_bf16_pair_256(
    __nv_bfloat16* __restrict__ out,
    const float (&acc)[4][N_DN],
    float sc_hi, float sc_lo,
    uint32_t s_ep_warp, int row_base, int T, int H, int h, int d_off, int D_lim, int lane
) {
    bool use_256 = ((D_lim & 15) == 0) && ((d_off & 15) == 0)
                && ((reinterpret_cast<uintptr_t>(out) & 31u) == 0u);
    if (use_256) {
        int st_row = lane & 15;
        int st_hi16 = (lane >> 4) << 4;
        uint32_t st_addr0 = s_ep_warp + static_cast<uint32_t>(swz_fp8<64>(st_row, st_hi16));
        int ld_row = lane >> 1;
        int ld_half = lane & 1;
        uint32_t ld_addr0 = s_ep_warp + static_cast<uint32_t>(swz_fp8<64>(ld_row, ld_half * 32));
        int gr = row_base + ld_row;
        bool row_ok = (gr < T);
        __nv_bfloat16* dst_row = row_ok ? (out + (static_cast<int64_t>(gr) * H + h) * D_lim) : out;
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
            if (row_ok && col + 16 <= D_lim) {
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
// Hybrid Reg+SMEM p_bf16 Backward dQ Helpers (Early-Skip + Folded Scale)
// ============================================================================

__device__ __forceinline__ bool nvfp4_dq_scores_to_pbf16_hybrid(
    float (&s_acc)[4][8],
    uint32_t (&p_bf16_h)[8],
    uint32_t sptl_base,
    float L_hi, float L_lo,
    bool is_full, int k_base,
    int k_lo_hi, uint32_t k_span_hi, int k_lo_lo, uint32_t k_span_lo,
    float sm_scale_log2, float sc_inv, float cap_l2, bool has_sc, int lt
) {
    float tmax_hi = -1e30f;
    float tmax_lo = -1e30f;
    float neg_Lh = -L_hi;
    float neg_Ll = -L_lo;
    if (is_full && !has_sc) {
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float d0 = __fmaf_rn(s_acc[0][wn], sm_scale_log2, neg_Lh);
            float d1 = __fmaf_rn(s_acc[1][wn], sm_scale_log2, neg_Lh);
            float d2 = __fmaf_rn(s_acc[2][wn], sm_scale_log2, neg_Ll);
            float d3 = __fmaf_rn(s_acc[3][wn], sm_scale_log2, neg_Ll);
            s_acc[0][wn] = d0;
            s_acc[1][wn] = d1;
            s_acc[2][wn] = d2;
            s_acc[3][wn] = d3;
            tmax_hi = fmaxf(tmax_hi, fmaxf(d0, d1));
            tmax_lo = fmaxf(tmax_lo, fmaxf(d2, d3));
        }
    } else {
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float s0 = s_acc[0][wn];
            float s1 = s_acc[1][wn];
            float s2 = s_acc[2][wn];
            float s3 = s_acc[3][wn];
            if (has_sc) {
                s0 = cap_l2 * fast_tanh_f32(s0 * sc_inv);
                s1 = cap_l2 * fast_tanh_f32(s1 * sc_inv);
                s2 = cap_l2 * fast_tanh_f32(s2 * sc_inv);
                s3 = cap_l2 * fast_tanh_f32(s3 * sc_inv);
            } else {
                s0 *= sm_scale_log2;
                s1 *= sm_scale_log2;
                s2 *= sm_scale_log2;
                s3 *= sm_scale_log2;
            }
            if (!is_full) {
                int kc0 = k_base + wn * 8 + (lt << 1);
                int kc1 = kc0 + 1;
                s0 = (static_cast<uint32_t>(kc0 - k_lo_hi) < k_span_hi) ? s0 : -1e30f;
                s1 = (static_cast<uint32_t>(kc1 - k_lo_hi) < k_span_hi) ? s1 : -1e30f;
                s2 = (static_cast<uint32_t>(kc0 - k_lo_lo) < k_span_lo) ? s2 : -1e30f;
                s3 = (static_cast<uint32_t>(kc1 - k_lo_lo) < k_span_lo) ? s3 : -1e30f;
            }
            float d0 = s0 + neg_Lh;
            float d1 = s1 + neg_Lh;
            float d2 = s2 + neg_Ll;
            float d3 = s3 + neg_Ll;
            s_acc[0][wn] = d0;
            s_acc[1][wn] = d1;
            s_acc[2][wn] = d2;
            s_acc[3][wn] = d3;
            tmax_hi = fmaxf(tmax_hi, fmaxf(d0, d1));
            tmax_lo = fmaxf(tmax_lo, fmaxf(d2, d3));
        }
    }
    if (__all_sync(0xffffffffu, (tmax_hi < -13.0f) && (tmax_lo < -13.0f))) {
        return false;
    }
    #pragma unroll
    for (int wn = 0; wn < 8; ++wn) {
        p_bf16_h[wn] = f32x2_to_bf16x2(fast_ex2_f32(s_acc[0][wn]), fast_ex2_f32(s_acc[1][wn]));
        uint32_t pl = f32x2_to_bf16x2(fast_ex2_f32(s_acc[2][wn]), fast_ex2_f32(s_acc[3][wn]));
        ptx_sts_u32(sptl_base + static_cast<uint32_t>(wn * 128), pl);
    }
    return true;
}

__device__ __forceinline__ void nvfp4_dq_quant_ds_blk_hybrid(
    int blk,
    float s00, float s10, float s01, float s11,
    float s20, float s30, float s21, float s31,
    uint32_t ph0, uint32_t ph1, uint32_t sptl_base,
    float L_hi, float L_lo, float D_hi, float D_lo,
    float sm_scale_pre, float sm_scale_pre_div6, float inv_cl2, bool has_sc,
    float& d_sc_hi, float& d_sc_lo,
    uint32_t& da0, uint32_t& da1, uint32_t& da2, uint32_t& da3, uint32_t& sf_acc, int t0
) {
    int w0 = blk * 2;
    int w1 = w0 + 1;
    uint32_t pl0 = ptx_lds_u32(sptl_base + static_cast<uint32_t>(w0 * 128));
    uint32_t pl1 = ptx_lds_u32(sptl_base + static_cast<uint32_t>(w1 * 128));
    float ph_0, ph_1, ph_2, ph_3;
    float pl_0, pl_1, pl_2, pl_3;
    ptx_bf16x2_to_f32x2(ph0, ph_0, ph_1);
    ptx_bf16x2_to_f32x2(ph1, ph_2, ph_3);
    ptx_bf16x2_to_f32x2(pl0, pl_0, pl_1);
    ptx_bf16x2_to_f32x2(pl1, pl_2, pl_3);
    d_sc_hi = __fmaf_rn(ph_0, s00, __fmaf_rn(ph_1, s10, __fmaf_rn(ph_2, s01, __fmaf_rn(ph_3, s11, d_sc_hi))));
    d_sc_lo = __fmaf_rn(pl_0, s20, __fmaf_rn(pl_1, s30, __fmaf_rn(pl_2, s21, __fmaf_rn(pl_3, s31, d_sc_lo))));
    if (has_sc) {
        auto apply_sc = [&](float& pv, float l_row) {
            float th = fminf(fmaxf((attn_lg2_f32(pv) + l_row) * inv_cl2, -1.0f), 1.0f);
            pv *= (1.0f - th * th);
        };
        apply_sc(ph_0, L_hi);
        apply_sc(ph_1, L_hi);
        apply_sc(ph_2, L_hi);
        apply_sc(ph_3, L_hi);
        apply_sc(pl_0, L_lo);
        apply_sc(pl_1, L_lo);
        apply_sc(pl_2, L_lo);
        apply_sc(pl_3, L_lo);
    }
    float dh0 = ph_0 * (s00 - D_hi);
    float dh1 = ph_1 * (s10 - D_hi);
    float dh2 = ph_2 * (s01 - D_hi);
    float dh3 = ph_3 * (s11 - D_hi);
    float dl0 = pl_0 * (s20 - D_lo);
    float dl1 = pl_1 * (s30 - D_lo);
    float dl2 = pl_2 * (s21 - D_lo);
    float dl3 = pl_3 * (s31 - D_lo);
    float am_h = attn_quad_max_f32(attn_amax4_f32(dh0, dh1, dh2, dh3));
    float am_l = attn_quad_max_f32(attn_amax4_f32(dl0, dl1, dl2, dl3));
    float my_am = (t0 == 0) ? am_h : am_l;
    float my_inv = 0.0f;
    uint32_t my_sf = static_cast<uint32_t>(encode_ue4m3(my_am * sm_scale_pre_div6, my_inv));
    sf_acc |= (my_sf << (blk * 8));
    float my_sc = my_inv * sm_scale_pre;
    float peer_sc = __shfl_xor_sync(0xffffffffu, my_sc, 1);
    float sc_h = (t0 == 0) ? my_sc : peer_sc;
    float sc_l = (t0 == 0) ? peer_sc : my_sc;
    uint16_t pkh = ptx_cvt_f32x4_to_e2m1x4_u16(dh0 * sc_h, dh1 * sc_h, dh2 * sc_h, dh3 * sc_h);
    uint16_t pkl = ptx_cvt_f32x4_to_e2m1x4_u16(dl0 * sc_l, dl1 * sc_l, dl2 * sc_l, dl3 * sc_l);
    if (blk == 0) {
        da0 = pkh;
        da1 = pkl;
    } else if (blk == 1) {
        da0 |= (static_cast<uint32_t>(pkh) << 16);
        da1 |= (static_cast<uint32_t>(pkl) << 16);
    } else if (blk == 2) {
        da2 = pkh;
        da3 = pkl;
    } else {
        da2 |= (static_cast<uint32_t>(pkh) << 16);
        da3 |= (static_cast<uint32_t>(pkl) << 16);
    }
}

__device__ __forceinline__ void nvfp4_dq_quant_ds_hybrid(
    const float (&s_acc)[4][8],
    const uint32_t (&p_bf16_h)[8],
    uint32_t sptl_base,
    float L_hi, float L_lo, float D_hi, float D_lo,
    float sm_scale_pre, float sm_scale_pre_div6, float inv_cl2, bool has_sc,
    float& d_sc_hi, float& d_sc_lo,
    uint32_t& da0, uint32_t& da1, uint32_t& da2, uint32_t& da3, uint32_t& sfds_reg,
    int lt, int t0
) {
    uint32_t sf_acc = 0u;
    da0 = 0u;
    da1 = 0u;
    da2 = 0u;
    da3 = 0u;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int w0 = blk * 2;
        int w1 = w0 + 1;
        nvfp4_dq_quant_ds_blk_hybrid(
            blk,
            s_acc[0][w0], s_acc[1][w0], s_acc[0][w1], s_acc[1][w1],
            s_acc[2][w0], s_acc[3][w0], s_acc[2][w1], s_acc[3][w1],
            p_bf16_h[w0], p_bf16_h[w1], sptl_base,
            L_hi, L_lo, D_hi, D_lo, sm_scale_pre, sm_scale_pre_div6, inv_cl2, has_sc,
            d_sc_hi, d_sc_lo, da0, da1, da2, da3, sf_acc, t0
        );
    }
    da0 = transpose_4x4_bytes_quad(da0, lt);
    da1 = transpose_4x4_bytes_quad(da1, lt);
    da2 = transpose_4x4_bytes_quad(da2, lt);
    da3 = transpose_4x4_bytes_quad(da3, lt);
    sfds_reg = sf_acc;
}
