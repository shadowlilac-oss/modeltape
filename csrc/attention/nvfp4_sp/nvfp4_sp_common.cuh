#pragma once
// Canonical Shared SM121A 4:8 Sparse NVFP4 Flex-Attention Primitives (OMMA.SF.SP.168128).
// Reuses dense nvfp4_bwd_common.cuh helpers (mbar init, tile decode, 4-wp OMMA, epilogue stores)
// and consolidates SP4-specific 8-wp/4-wp OMMA, OMMA.SF.SP.168128, and top-2 quantization helpers.

#include "attention/nvfp4/nvfp4_bwd_common.cuh"
#include "attention/nvfp4/nvfp4_epilogue.cuh"

template <int V> struct SpIntC { static constexpr int value = V; };

// Hybrid L2-budgeted causal-LPT / hk-outer Q-tile decode for SP4 Forward & Backward dQ.
// Uses grouped qt_rev-outer when causal without SWA and per-head tile count < 2*SM_SLOTS
// (eliminates tail stragglers on MHA / short T while bounding L2 KV working set <= 18 MiB).
template <int BQ, int BK, int KV_TX_B>
__device__ __forceinline__ void nvfp4_sp_decode_q_tile(
    int w, int n_qt, int n_kt, int H_k, int G, int T, int causal, int window_size,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int& qt_o, int& hq_o, int& hk_o, int& ks_o, int& ke_o,
    int& sdoc_o, int& ds_o, int& de_o
) {
    constexpr int SM_SLOTS = (BQ == 64) ? 96 : 48;
    int qg = n_qt * G;
    if (causal != 0 && window_size <= 0 && H_k > 1 && qg < 2 * SM_SLOTS) {
        constexpr uint32_t MAX_KT_L2 = (18u * 1024u * 1024u) / static_cast<uint32_t>(KV_TX_B);
        int h_grp = static_cast<int>(MAX_KT_L2 / static_cast<uint32_t>(max(n_kt, 1)));
        h_grp = max(1, min(H_k, h_grp));
        int grp_tiles = h_grp * qg;
        int grp = w / grp_tiles;
        int rem_g = w - grp * grp_tiles;
        int hk0 = grp * h_grp;
        int cur_h = min(h_grp, H_k - hk0);
        int row_tiles = cur_h * G;
        int qt_rev = rem_g / row_tiles;
        int rem_r = rem_g - qt_rev * row_tiles;
        int hk_l = rem_r / G;
        int gi = rem_r - hk_l * G;
        hk_o = hk0 + hk_l;
        hq_o = hk_o * G + gi;
        qt_o = n_qt - 1 - qt_rev;
    } else {
        hk_o = w / qg;
        int rem = w - hk_o * qg;
        int qt_rev = rem / G;
        int gi = rem - qt_rev * G;
        hq_o = hk_o * G + gi;
        qt_o = causal ? (n_qt - 1 - qt_rev) : qt_rev;
    }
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

// Precompute hoisted valid key range [k_lo, k_lo + k_span) for a fixed query row r.
__device__ __forceinline__ void nvfp4_sp_row_k_range(
    int r, int T, int causal, int window_size,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int& k_lo_out, uint32_t& k_span_out
) {
    if (r >= T) {
        k_lo_out = 0;
        k_span_out = 0u;
        return;
    }
    int lo = (doc_start != nullptr) ? doc_start[r] : 0;
    int hi = (doc_end   != nullptr) ? doc_end[r]   : T;
    if (hi > T) hi = T;
    if (causal && (r + 1) < hi) hi = r + 1;
    if (window_size > 0) {
        int wl = r - window_size + 1;
        if (wl > lo) lo = wl;
    }
    k_lo_out = lo;
    k_span_out = (hi > lo) ? static_cast<uint32_t>(hi - lo) : 0u;
}

template <int NW, int BW, int COUNT>
__device__ __forceinline__ void nvfp4_sp_mask_scores_slice(
    float (&s_acc)[4][NW], int kc_base,
    int k_lo_hi, uint32_t k_span_hi, int k_lo_lo, uint32_t k_span_lo
) {
    #pragma unroll
    for (int wn = 0; wn < COUNT; ++wn) {
        int kc0 = kc_base + wn * 8;
        int kc1 = kc0 + 1;
        if (static_cast<uint32_t>(kc0 - k_lo_hi) >= k_span_hi) s_acc[0][BW + wn] = -1e25f;
        if (static_cast<uint32_t>(kc1 - k_lo_hi) >= k_span_hi) s_acc[1][BW + wn] = -1e25f;
        if (static_cast<uint32_t>(kc0 - k_lo_lo) >= k_span_lo) s_acc[2][BW + wn] = -1e25f;
        if (static_cast<uint32_t>(kc1 - k_lo_lo) >= k_span_lo) s_acc[3][BW + wn] = -1e25f;
    }
}

// Mask-only raw scores using hoisted unsigned range check (zero FMUL, zero doc loads in K-loop).
// Uses a 2-step non-unrolled loop with static array slices so ptxas emits a uniform BRA.U
// (never if-converting onto full tiles, and zero local-memory array indexing).
template <int NW>
__device__ __forceinline__ void nvfp4_sp_mask_scores_raw(
    float (&s_acc)[4][NW], int k_col_base, int lt,
    int k_lo_hi, uint32_t k_span_hi, int k_lo_lo, uint32_t k_span_lo
) {
    int base_kc = k_col_base + (lt << 1);
    constexpr int HALF = NW / 2;
    #pragma unroll 1
    for (int h = 0; h < 2; ++h) {
        if (h == 0) {
            nvfp4_sp_mask_scores_slice<NW, 0, HALF>(s_acc, base_kc, k_lo_hi, k_span_hi, k_lo_lo, k_span_lo);
        } else {
            nvfp4_sp_mask_scores_slice<NW, HALF, HALF>(s_acc, base_kc + HALF * 8, k_lo_hi, k_span_hi, k_lo_lo, k_span_lo);
        }
    }
}

template <int IDX>
__device__ __forceinline__ float nvfp4_sp_cap4_kept(
    float (&kv)[4][4], float sc_inv, bool is_full
) {
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = kv[j][IDX];
        float t = fast_tanh_f32(v * sc_inv);
        kv[j][IDX] = (!is_full && v <= -1e24f) ? -1e24f : t;
    }
    return fmaxf(fmaxf(kv[0][IDX], kv[1][IDX]), fmaxf(kv[2][IDX], kv[3][IDX]));
}

// Fast 8-element E2M1x8 quantizer via 2x hardware F2FP u16 (avoids 4-byte scalar shifts & ptxas bug).
__device__ __forceinline__ uint32_t nvfp4_sp_cvt_f32x8_e2m1x8(
    float f0, float f1, float f2, float f3, float f4, float f5, float f6, float f7
) {
    uint32_t lo16 = static_cast<uint32_t>(ptx_cvt_f32x4_to_e2m1x4_u16(f0, f1, f2, f3));
    uint32_t hi16 = static_cast<uint32_t>(ptx_cvt_f32x4_to_e2m1x4_u16(f4, f5, f6, f7));
    return lo16 | (hi16 << 16);
}

// SP4 Forward 8-element softmax + NVFP4 quantize (FP32 EX2 + 2x hardware F2FP u16).
template <bool USE_LP4>
__device__ __forceinline__ uint32_t nvfp4_sp_fwd_quant8(
    const float (&kv)[4][4], int ga, float mul_s, float no, float p2,
    float& l_row, float& lp4_row
) {
    float x0 = fast_ex2_f32(__fmaf_rn(kv[0][ga],     mul_s, no));
    float x1 = fast_ex2_f32(__fmaf_rn(kv[1][ga],     mul_s, no));
    float x2 = fast_ex2_f32(__fmaf_rn(kv[2][ga],     mul_s, no));
    float x3 = fast_ex2_f32(__fmaf_rn(kv[3][ga],     mul_s, no));
    float x4 = fast_ex2_f32(__fmaf_rn(kv[0][ga + 1], mul_s, no));
    float x5 = fast_ex2_f32(__fmaf_rn(kv[1][ga + 1], mul_s, no));
    float x6 = fast_ex2_f32(__fmaf_rn(kv[2][ga + 1], mul_s, no));
    float x7 = fast_ex2_f32(__fmaf_rn(kv[3][ga + 1], mul_s, no));
    l_row = __fmaf_rn((x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7), p2, l_row);
    uint32_t pk = nvfp4_sp_cvt_f32x8_e2m1x8(x0, x1, x2, x3, x4, x5, x6, x7);
    if constexpr (USE_LP4) {
        cvt_e2m1x8_u32_to_f32x8(pk, x0, x1, x2, x3, x4, x5, x6, x7);
        lp4_row = __fmaf_rn((x0 + x1 + x2 + x3) + (x4 + x5 + x6 + x7), p2, lp4_row);
    }
    return pk;
}

// Hybrid L2-budgeted causal-LPT / hk-outer KV-tile decode for SP4 Backward dKV.
template <int BK, int BQ, int Q_TX_B>
__device__ __forceinline__ void nvfp4_sp_decode_dkv_tile(
    int tile_w, int n_qt, int n_kt, int H_k, int G, int T, int causal, int window_size,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int& kt_o, int& hk_o, int& qt_s_o, int& n_qt_act_o, int& tot_steps_o,
    int& sdoc_o, int& ds0_o, int& de0_o
) {
    constexpr int SM_SLOTS = (BK == 64) ? 96 : 48;
    if (causal != 0 && window_size <= 0 && H_k > 1 && n_kt < 2 * SM_SLOTS) {
        constexpr uint32_t MAX_QT_L2 = (18u * 1024u * 1024u) / static_cast<uint32_t>(Q_TX_B);
        int per_hk_qt = max(G * n_qt, 1);
        int h_grp = static_cast<int>(MAX_QT_L2 / static_cast<uint32_t>(per_hk_qt));
        h_grp = max(1, min(H_k, h_grp));
        int grp_tiles = h_grp * n_kt;
        int grp = tile_w / grp_tiles;
        int rem_g = tile_w - grp * grp_tiles;
        int hk0 = grp * h_grp;
        int cur_h = min(h_grp, H_k - hk0);
        kt_o = rem_g / cur_h;
        hk_o = hk0 + (rem_g - kt_o * cur_h);
    } else {
        hk_o = tile_w / n_kt;
        kt_o = tile_w - hk_o * n_kt;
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

// Precompute hoisted valid query range [q_lo, q_lo + q_span) for a fixed key row rk.
__device__ __forceinline__ void nvfp4_sp_row_q_range(
    int rk, int T, int causal, int window_size,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int& q_lo_out, uint32_t& q_span_out
) {
    if (rk >= T) {
        q_lo_out = 0;
        q_span_out = 0u;
        return;
    }
    int lo = (doc_start != nullptr) ? doc_start[rk] : 0;
    int hi = (doc_end   != nullptr) ? doc_end[rk]   : T;
    if (hi > T) hi = T;
    if (causal && rk > lo) lo = rk;
    if (window_size > 0) {
        int wh = rk + window_size;
        if (wh < hi) hi = wh;
    }
    q_lo_out = lo;
    q_span_out = (hi > lo) ? static_cast<uint32_t>(hi - lo) : 0u;
}

// 8-wp double-buffered OMMA.SF.16864 loop for BK=128 SP4 Forward S = Q @ K^T (d64 / native d96 / d128).
template <int D_PAD, int ROW_B, int SF_STR, int N_DK>
__device__ __forceinline__ void nvfp4_sp_omma_wp8_qk(
    float (&s_acc)[4][16],
    const uint32_t (&q_reg)[4][N_DK], const uint32_t (&sfq_reg)[N_DK],
    uint32_t k_stg_0, uint32_t k_stg_1, uint32_t sfk_stg
) {
    uint32_t b_buf[4][2];
    auto emit_wp8 = [&](int wp, uint32_t q0r, uint32_t q1r, uint32_t q2r, uint32_t q3r,
                        uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t sfq_u, uint32_t sfk_u) {
        int w0 = wp * 2;
        int w1 = w0 + 1;
        if ((wp & 1) == 0) {
            omma_sf_16864_bt<0, 0, 0, 0>(
                s_acc[0][w0], s_acc[1][w0], s_acc[2][w0], s_acc[3][w0], q0r, q1r, q2r, q3r, b0, b1, sfq_u, sfk_u
            );
            omma_sf_16864_bt<0, 0, 0, 1>(
                s_acc[0][w1], s_acc[1][w1], s_acc[2][w1], s_acc[3][w1], q0r, q1r, q2r, q3r, b2, b3, sfq_u, sfk_u
            );
        } else {
            omma_sf_16864_bt<0, 0, 0, 2>(
                s_acc[0][w0], s_acc[1][w0], s_acc[2][w0], s_acc[3][w0], q0r, q1r, q2r, q3r, b0, b1, sfq_u, sfk_u
            );
            omma_sf_16864_bt<0, 0, 0, 3>(
                s_acc[0][w1], s_acc[1][w1], s_acc[2][w1], s_acc[3][w1], q0r, q1r, q2r, q3r, b2, b3, sfq_u, sfk_u
            );
        }
    };

    #pragma unroll
    for (int dk = 0; dk < N_DK; ++dk) {
        uint32_t q0r = q_reg[0][dk];
        uint32_t q1r = q_reg[1][dk];
        uint32_t q2r = q_reg[2][dk];
        uint32_t q3r = q_reg[3][dk];
        uint32_t sfq_u = sfq_reg[dk];
        uint32_t sfk_r[4];
        #pragma unroll
        for (int g32 = 0; g32 < 4; ++g32) {
            sfk_r[g32] = ptx_lds_u32(sfk_stg + static_cast<uint32_t>(g32 * 32 * SF_STR + dk * 4));
        }
        if constexpr (D_PAD == 96) {
            if (dk == 0) {
                ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], k_stg_0);
                #pragma unroll
                for (int wp = 0; wp < 8; ++wp) {
                    int cur = wp & 1;
                    int nxt = cur ^ 1;
                    if (wp + 1 < 8) {
                        ptx_ldmatrix_x4_saddr(
                            b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt],
                            k_stg_0 + static_cast<uint32_t>((wp + 1) * 16 * 32)
                        );
                    }
                    emit_wp8(
                        wp, q0r, q1r, q2r, q3r,
                        b_buf[0][cur], b_buf[1][cur], b_buf[2][cur], b_buf[3][cur], sfq_u, sfk_r[wp >> 1]
                    );
                }
            } else {
                // d96 tail (cols 64..95) is linear 16B/row: 1x ldmatrix.x4 loads 32 rows (2 wp pairs).
                ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], k_stg_1);
                #pragma unroll
                for (int g32 = 0; g32 < 4; ++g32) {
                    int cur = g32 & 1;
                    int nxt = cur ^ 1;
                    if (g32 + 1 < 4) {
                        ptx_ldmatrix_x4_saddr(
                            b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt],
                            k_stg_1 + static_cast<uint32_t>((g32 + 1) * 32 * 16)
                        );
                    }
                    emit_wp8(g32 * 2,     q0r, q1r, q2r, q3r, b_buf[0][cur], 0u, b_buf[1][cur], 0u, sfq_u, sfk_r[g32]);
                    emit_wp8(g32 * 2 + 1, q0r, q1r, q2r, q3r, b_buf[2][cur], 0u, b_buf[3][cur], 0u, sfq_u, sfk_r[g32]);
                }
            }
        } else {
            uint32_t k_dk_s = (dk == 0) ? k_stg_0 : k_stg_1;
            ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], k_dk_s);
            #pragma unroll
            for (int wp = 0; wp < 8; ++wp) {
                int cur = wp & 1;
                int nxt = cur ^ 1;
                if (wp + 1 < 8) {
                    ptx_ldmatrix_x4_saddr(
                        b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt],
                        k_dk_s + static_cast<uint32_t>((wp + 1) * 16 * ROW_B)
                    );
                }
                emit_wp8(
                    wp, q0r, q1r, q2r, q3r,
                    b_buf[0][cur], b_buf[1][cur], b_buf[2][cur], b_buf[3][cur], sfq_u, sfk_r[wp >> 1]
                );
            }
        }
    }
}

// Double-buffered d96 tail (cols 64..95) 4-wp OMMA.SF.16864 using 2x ldmatrix.x4 (vs 4x ldmatrix.x2).
// Expects b_addr initialized with linear `lane * 16` (32 rows per ldmatrix.x4).
template <int TID_A = 0>
__device__ __forceinline__ void nvfp4_sp_omma_wp4_d96_x4_db(
    float (&acc)[4][8],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t sfa,
    uint32_t b_addr, uint32_t sfb0, uint32_t sfb1
) {
    uint32_t bb[4][2];
    ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_addr);
    ptx_ldmatrix_x4_saddr(bb[0][1], bb[1][1], bb[2][1], bb[3][1], b_addr + static_cast<uint32_t>(32 * 16));
    auto emit_pair = [&](int wp, uint32_t b0, uint32_t b2, uint32_t sfb) {
        int w0 = wp * 2;
        int w1 = w0 + 1;
        if ((wp & 1) == 0) {
            ptx_omma_sf_16864<0, TID_A, 0, 0>(
                acc[0][w0], acc[1][w0], acc[2][w0], acc[3][w0], a0, a1, a2, a3, b0, 0u, sfa, sfb
            );
            ptx_omma_sf_16864<0, TID_A, 0, 1>(
                acc[0][w1], acc[1][w1], acc[2][w1], acc[3][w1], a0, a1, a2, a3, b2, 0u, sfa, sfb
            );
        } else {
            ptx_omma_sf_16864<0, TID_A, 0, 2>(
                acc[0][w0], acc[1][w0], acc[2][w0], acc[3][w0], a0, a1, a2, a3, b0, 0u, sfa, sfb
            );
            ptx_omma_sf_16864<0, TID_A, 0, 3>(
                acc[0][w1], acc[1][w1], acc[2][w1], acc[3][w1], a0, a1, a2, a3, b2, 0u, sfa, sfb
            );
        }
    };
    emit_pair(0, bb[0][0], bb[1][0], sfb0);
    emit_pair(1, bb[2][0], bb[3][0], sfb0);
    emit_pair(2, bb[0][1], bb[1][1], sfb1);
    emit_pair(3, bb[2][1], bb[3][1], sfb1);
}

// 4-wp double-buffered OMMA.SF.16864 loop for 64-col half-tiles with compile-time TID_A (zero sfa SHFL)
// and optional A register caching (Bwd dQ & Bwd dKV). Uses 2x ldmatrix.x4 for d96 tail (cols 64..95).
template <int D_PAD, int ROW_B, int SF_STR, int N_DK, bool A_IN_REG, bool USE_TIDA = false>
__device__ __forceinline__ void nvfp4_sp_omma_wp4_half(
    float (&acc)[4][8],
    const uint32_t (*a_reg)[N_DK], const uint32_t* sfa_reg,
    uint32_t a_smem_0, uint32_t a_smem_1, uint32_t sfa_tida,
    uint32_t b_kc_dk0, uint32_t b_kc_dk1, uint32_t sfb_kc_s, int lane
) {
    auto emit_dk = [&](auto dk_c) {
        constexpr int DK = decltype(dk_c)::value;
        constexpr int TID_A = USE_TIDA ? DK : 0;
        uint32_t a0, a1, a2, a3, sfa_u;
        if constexpr (A_IN_REG) {
            a0 = a_reg[0][DK];
            a1 = a_reg[1][DK];
            a2 = a_reg[2][DK];
            a3 = a_reg[3][DK];
            sfa_u = USE_TIDA ? sfa_tida : sfa_reg[DK];
        } else {
            if constexpr (D_PAD == 96 && DK == 1) {
                ptx_ldmatrix_x2_saddr(a0, a1, a_smem_1);
                a2 = 0u;
                a3 = 0u;
            } else {
                ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, (DK == 0) ? a_smem_0 : a_smem_1);
            }
            sfa_u = sfa_tida;
        }
        uint32_t sfb0 = ptx_lds_u32(sfb_kc_s + static_cast<uint32_t>(DK * 4));
        uint32_t sfb1 = ptx_lds_u32(sfb_kc_s + static_cast<uint32_t>(32 * SF_STR + DK * 4));
        if constexpr (D_PAD == 96 && DK == 1) {
            nvfp4_sp_omma_wp4_d96_x4_db<TID_A>(acc, a0, a1, a2, a3, sfa_u, b_kc_dk1, sfb0, sfb1);
        } else {
            constexpr int STR = (D_PAD == 96) ? 32 : ROW_B;
            uint32_t b_dk = (DK == 0) ? b_kc_dk0 : b_kc_dk1;
            uint32_t bb[4][2];
            ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_dk);
            #pragma unroll
            for (int wp = 0; wp < 4; ++wp) {
                int cur = wp & 1;
                int nxt = cur ^ 1;
                if (wp + 1 < 4) {
                    ptx_ldmatrix_x4_saddr(
                        bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt],
                        b_dk + static_cast<uint32_t>((wp + 1) * 16 * STR)
                    );
                }
                uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
                int w0 = wp * 2;
                int w1 = w0 + 1;
                if ((wp & 1) == 0) {
                    ptx_omma_sf_16864<0, TID_A, 0, 0>(
                        acc[0][w0], acc[1][w0], acc[2][w0], acc[3][w0],
                        a0, a1, a2, a3, bb[0][cur], bb[1][cur], sfa_u, sfb
                    );
                    ptx_omma_sf_16864<0, TID_A, 0, 1>(
                        acc[0][w1], acc[1][w1], acc[2][w1], acc[3][w1],
                        a0, a1, a2, a3, bb[2][cur], bb[3][cur], sfa_u, sfb
                    );
                } else {
                    ptx_omma_sf_16864<0, TID_A, 0, 2>(
                        acc[0][w0], acc[1][w0], acc[2][w0], acc[3][w0],
                        a0, a1, a2, a3, bb[0][cur], bb[1][cur], sfa_u, sfb
                    );
                    ptx_omma_sf_16864<0, TID_A, 0, 3>(
                        acc[0][w1], acc[1][w1], acc[2][w1], acc[3][w1],
                        a0, a1, a2, a3, bb[2][cur], bb[3][cur], sfa_u, sfb
                    );
                }
            }
        }
    };
    (void)lane;
    emit_dk(SpIntC<0>{});
    if constexpr (N_DK == 2) {
        emit_dk(SpIntC<1>{});
    }
}

// Double-buffered 4:8 Sparse OMMA.SF.SP.168128 loop (P @ VT, dS @ KT, P^T @ dOT, dS^T @ QT).
// When PRELOAD_SF=false, double-buffers sfb_buf[2] (1 extra reg) to hide LDS->OMMA.SF.SP latency.
template <int N_DN, int N_G32, bool PRELOAD_SF>
__device__ __forceinline__ void nvfp4_sp_omma_168128_loop(
    float (&acc)[4][N_DN],
    uint32_t pa0, uint32_t pa1, uint32_t pa2, uint32_t pa3,
    uint32_t ep_reg, uint32_t sfa_reg, uint32_t b_sp_stg, uint32_t sfb_stg
) {
    uint32_t sf_pre[PRELOAD_SF ? N_G32 : 1];
    if constexpr (PRELOAD_SF) {
        #pragma unroll
        for (int g32 = 0; g32 < N_G32; ++g32) {
            sf_pre[g32] = ptx_lds_u32(sfb_stg + static_cast<uint32_t>(g32 * 32 * 4));
        }
    }
    uint32_t b_buf[4][2];
    uint32_t sfb_buf[2];
    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], b_sp_stg);
    if constexpr (!PRELOAD_SF) {
        sfb_buf[0] = ptx_lds_u32(sfb_stg);
    }
    #pragma unroll
    for (int dn = 0; dn < N_DN; ++dn) {
        int cur = dn & 1;
        int nxt = cur ^ 1;
        if (dn + 1 < N_DN) {
            ptx_ldmatrix_x4_saddr(
                b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt],
                b_sp_stg + static_cast<uint32_t>((dn + 1) * 8 * 64)
            );
        }
        uint32_t sfb_u;
        if constexpr (PRELOAD_SF) {
            sfb_u = sf_pre[dn >> 2];
        } else {
            int g32 = dn >> 2;
            sfb_u = sfb_buf[g32 & 1];
            if ((dn & 3) == 0 && (g32 + 1) < N_G32) {
                sfb_buf[(g32 + 1) & 1] = ptx_lds_u32(sfb_stg + static_cast<uint32_t>((g32 + 1) * 32 * 4));
            }
        }
        if ((dn & 3) == 0) {
            omma_sf_sp_168128_bt<0, 0, 0, 0>(
                acc[0][dn], acc[1][dn], acc[2][dn], acc[3][dn],
                pa0, pa1, pa2, pa3, b_buf[0][cur], b_buf[1][cur], b_buf[2][cur], b_buf[3][cur], ep_reg, sfa_reg, sfb_u
            );
        } else if ((dn & 3) == 1) {
            omma_sf_sp_168128_bt<0, 0, 0, 1>(
                acc[0][dn], acc[1][dn], acc[2][dn], acc[3][dn],
                pa0, pa1, pa2, pa3, b_buf[0][cur], b_buf[1][cur], b_buf[2][cur], b_buf[3][cur], ep_reg, sfa_reg, sfb_u
            );
        } else if ((dn & 3) == 2) {
            omma_sf_sp_168128_bt<0, 0, 0, 2>(
                acc[0][dn], acc[1][dn], acc[2][dn], acc[3][dn],
                pa0, pa1, pa2, pa3, b_buf[0][cur], b_buf[1][cur], b_buf[2][cur], b_buf[3][cur], ep_reg, sfa_reg, sfb_u
            );
        } else {
            omma_sf_sp_168128_bt<0, 0, 0, 3>(
                acc[0][dn], acc[1][dn], acc[2][dn], acc[3][dn],
                pa0, pa1, pa2, pa3, b_buf[0][cur], b_buf[1][cur], b_buf[2][cur], b_buf[3][cur], ep_reg, sfa_reg, sfb_u
            );
        }
    }
}
