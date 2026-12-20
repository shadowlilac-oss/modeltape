#pragma once
// Canonical Shared SM121A NVFP4 Backward Primitives (dQ & dKV/dK/dV across d128/mla192/d256/d512).
// - Bwd dQ score -> P(f16x2) & dS NVFP4 quantization (pure hardware F2FP, NO-SR)
// - Bwd dKV online e_max rescaling, score -> log-prob, P^T & dS^T NVFP4 quantization
// - Shared BF16 streaming store epilogue helper

#include "attention/nvfp4/nvfp4_common.cuh"

// ============================================================================
// Backward dQ Helpers
// ============================================================================

template <bool STORE_SMEM_H, bool STORE_SMEM_L, bool GUARD_WD0>
__device__ __forceinline__ bool nvfp4_bwd_dq_scores_to_pf16(
    const float (&s_acc)[4][8],
    uint32_t (&p_reg_h)[8], uint32_t (&p_reg_l)[8],
    uint32_t spt_base_h, uint32_t spt_base_l,
    float L_hi, float L_lo,
    bool is_full, int k_base, int r_hi, int r_lo, int T,
    int causal, int window_size, float sm_scale, float softcap,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end, int wd, int lt
) {
    float tmax_hi = -1e30f;
    float tmax_lo = -1e30f;
    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_sc = (softcap > 0.0f);
    if (is_full && !has_sc) {
        float neg_Lh = -L_hi;
        float neg_Ll = -L_lo;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float d0 = __fmaf_rn(s_acc[0][wn], sm_scale_log2, neg_Lh);
            float d1 = __fmaf_rn(s_acc[1][wn], sm_scale_log2, neg_Lh);
            float d2 = __fmaf_rn(s_acc[2][wn], sm_scale_log2, neg_Ll);
            float d3 = __fmaf_rn(s_acc[3][wn], sm_scale_log2, neg_Ll);
            tmax_hi = fmaxf(tmax_hi, fmaxf(d0, d1));
            tmax_lo = fmaxf(tmax_lo, fmaxf(d2, d3));
            uint32_t ph = pack_f32x2_to_f16x2_u32(fast_ex2_f32(d0), fast_ex2_f32(d1));
            uint32_t pl = pack_f32x2_to_f16x2_u32(fast_ex2_f32(d2), fast_ex2_f32(d3));
            if constexpr (STORE_SMEM_H) {
                if (!GUARD_WD0 || wd == 0) {
                    ptx_sts_u32(spt_base_h + static_cast<uint32_t>(wn * 128), ph);
                }
            } else {
                p_reg_h[wn] = ph;
            }
            if constexpr (STORE_SMEM_L) {
                if (!GUARD_WD0 || wd == 0) {
                    ptx_sts_u32(spt_base_l + static_cast<uint32_t>(wn * 128), pl);
                }
            } else {
                p_reg_l[wn] = pl;
            }
        }
    } else {
        int ds_hi = (!is_full && doc_start != nullptr && r_hi < T) ? doc_start[r_hi] : 0;
        int de_hi = (!is_full && doc_end   != nullptr && r_hi < T) ? doc_end[r_hi]   : T;
        int ds_lo = (!is_full && doc_start != nullptr && r_lo < T) ? doc_start[r_lo] : 0;
        int de_lo = (!is_full && doc_end   != nullptr && r_lo < T) ? doc_end[r_lo]   : T;
        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float cap_l2 = softcap * LOG2E_F;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            float s0;
            float s1;
            float s2;
            float s3;
            if (has_sc) {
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
                s0 = nvfp4_apply_mask_q(s0, r_hi, kc0,     ds_hi, de_hi, causal, window_size);
                s1 = nvfp4_apply_mask_q(s1, r_hi, kc0 + 1, ds_hi, de_hi, causal, window_size);
                s2 = nvfp4_apply_mask_q(s2, r_lo, kc0,     ds_lo, de_lo, causal, window_size);
                s3 = nvfp4_apply_mask_q(s3, r_lo, kc0 + 1, ds_lo, de_lo, causal, window_size);
            }
            float d0 = s0 - L_hi;
            float d1 = s1 - L_hi;
            float d2 = s2 - L_lo;
            float d3 = s3 - L_lo;
            tmax_hi = fmaxf(tmax_hi, fmaxf(d0, d1));
            tmax_lo = fmaxf(tmax_lo, fmaxf(d2, d3));
            uint32_t ph = pack_f32x2_to_f16x2_u32(fast_ex2_f32(d0), fast_ex2_f32(d1));
            uint32_t pl = pack_f32x2_to_f16x2_u32(fast_ex2_f32(d2), fast_ex2_f32(d3));
            if constexpr (STORE_SMEM_H) {
                if (!GUARD_WD0 || wd == 0) {
                    ptx_sts_u32(spt_base_h + static_cast<uint32_t>(wn * 128), ph);
                }
            } else {
                p_reg_h[wn] = ph;
            }
            if constexpr (STORE_SMEM_L) {
                if (!GUARD_WD0 || wd == 0) {
                    ptx_sts_u32(spt_base_l + static_cast<uint32_t>(wn * 128), pl);
                }
            } else {
                p_reg_l[wn] = pl;
            }
        }
    }
    return !__all_sync(0xffffffffu, (tmax_hi < -13.0f) && (tmax_lo < -13.0f));
}

template <bool LOAD_SMEM_H, bool LOAD_SMEM_L>
__device__ __forceinline__ void nvfp4_bwd_dq_quant_ds(
    const float (&s_acc)[4][8],
    const uint32_t (&p_reg_h)[8], const uint32_t (&p_reg_l)[8],
    uint32_t spt_base_h, uint32_t spt_base_l,
    float L_hi, float L_lo, float D_hi, float D_lo, float sm_scale, float softcap,
    float& d_sc_hi, float& d_sc_lo,
    uint32_t& da0, uint32_t& da1, uint32_t& da2, uint32_t& da3, uint32_t& sfds_reg,
    int lt, int t0
) {
    uint32_t sf_acc = 0u;
    uint32_t raw_h0 = 0u;
    uint32_t raw_h2 = 0u;
    float sm_scale_pre = sm_scale * 128.0f;
    auto apply_sc = [&](float& pv, float l_row) {
        float inv_cl2 = attn_rcp_f32(softcap * LOG2E_F);
        float th = fminf(fmaxf((attn_lg2_f32(pv) + l_row) * inv_cl2, -1.0f), 1.0f);
        pv *= (1.0f - th * th);
    };
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int w0 = blk * 2;
        int w1 = w0 + 1;
        uint32_t pk0 = LOAD_SMEM_H ? ptx_lds_u32(spt_base_h + static_cast<uint32_t>(w0 * 128)) : p_reg_h[w0];
        uint32_t pk1 = LOAD_SMEM_H ? ptx_lds_u32(spt_base_h + static_cast<uint32_t>(w1 * 128)) : p_reg_h[w1];
        float p0;
        float p1;
        float p2;
        float p3;
        unpack_f16x2_to_f32x2(pk0, p0, p1);
        unpack_f16x2_to_f32x2(pk1, p2, p3);
        d_sc_hi = __fmaf_rn(
            p0, s_acc[0][w0],
            __fmaf_rn(p1, s_acc[1][w0], __fmaf_rn(p2, s_acc[0][w1], __fmaf_rn(p3, s_acc[1][w1], d_sc_hi)))
        );
        if (softcap > 0.0f) {
            apply_sc(p0, L_hi);
            apply_sc(p1, L_hi);
            apply_sc(p2, L_hi);
            apply_sc(p3, L_hi);
        }
        float d0 = p0 * (s_acc[0][w0] - D_hi) * sm_scale_pre;
        float d1 = p1 * (s_acc[1][w0] - D_hi) * sm_scale_pre;
        float d2 = p2 * (s_acc[0][w1] - D_hi) * sm_scale_pre;
        float d3 = p3 * (s_acc[1][w1] - D_hi) * sm_scale_pre;
        uint32_t sfb;
        float inv_s;
        ue4m3_scale_from_amax(attn_quad_max_f32(attn_amax4_f32(d0, d1, d2, d3)), sfb, inv_s);
        if (t0 == 0) sf_acc |= (sfb << (blk * 8));
        uint16_t pk_h = ptx_cvt_f32x4_to_e2m1x4_u16(d0 * inv_s, d1 * inv_s, d2 * inv_s, d3 * inv_s);
        if (blk == 0) raw_h0 = pk_h;
        else if (blk == 1) raw_h0 |= (static_cast<uint32_t>(pk_h) << 16);
        else if (blk == 2) raw_h2 = pk_h;
        else raw_h2 |= (static_cast<uint32_t>(pk_h) << 16);
    }
    da0 = transpose_4x4_bytes_quad(raw_h0, lt);
    da2 = transpose_4x4_bytes_quad(raw_h2, lt);
    uint32_t raw_l1 = 0u;
    uint32_t raw_l3 = 0u;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int w0 = blk * 2;
        int w1 = w0 + 1;
        uint32_t pk0 = LOAD_SMEM_L ? ptx_lds_u32(spt_base_l + static_cast<uint32_t>(w0 * 128)) : p_reg_l[w0];
        uint32_t pk1 = LOAD_SMEM_L ? ptx_lds_u32(spt_base_l + static_cast<uint32_t>(w1 * 128)) : p_reg_l[w1];
        float p0;
        float p1;
        float p2;
        float p3;
        unpack_f16x2_to_f32x2(pk0, p0, p1);
        unpack_f16x2_to_f32x2(pk1, p2, p3);
        d_sc_lo = __fmaf_rn(
            p0, s_acc[2][w0],
            __fmaf_rn(p1, s_acc[3][w0], __fmaf_rn(p2, s_acc[2][w1], __fmaf_rn(p3, s_acc[3][w1], d_sc_lo)))
        );
        if (softcap > 0.0f) {
            apply_sc(p0, L_lo);
            apply_sc(p1, L_lo);
            apply_sc(p2, L_lo);
            apply_sc(p3, L_lo);
        }
        float d0 = p0 * (s_acc[2][w0] - D_lo) * sm_scale_pre;
        float d1 = p1 * (s_acc[3][w0] - D_lo) * sm_scale_pre;
        float d2 = p2 * (s_acc[2][w1] - D_lo) * sm_scale_pre;
        float d3 = p3 * (s_acc[3][w1] - D_lo) * sm_scale_pre;
        uint32_t sfb;
        float inv_s;
        ue4m3_scale_from_amax(attn_quad_max_f32(attn_amax4_f32(d0, d1, d2, d3)), sfb, inv_s);
        if (t0 != 0) sf_acc |= (sfb << (blk * 8));
        uint16_t pk_l = ptx_cvt_f32x4_to_e2m1x4_u16(d0 * inv_s, d1 * inv_s, d2 * inv_s, d3 * inv_s);
        if (blk == 0) raw_l1 = pk_l;
        else if (blk == 1) raw_l1 |= (static_cast<uint32_t>(pk_l) << 16);
        else if (blk == 2) raw_l3 = pk_l;
        else raw_l3 |= (static_cast<uint32_t>(pk_l) << 16);
    }
    da1 = transpose_4x4_bytes_quad(raw_l1, lt);
    da3 = transpose_4x4_bytes_quad(raw_l3, lt);
    sfds_reg = sf_acc;
}

// ============================================================================
// Backward dKV / dK / dV Helpers
// ============================================================================

template <int N_DN>
__device__ __forceinline__ float nvfp4_bwd_dkv_rescale_one(
    int e_tile, int& e_max, float (&acc)[4][N_DN]
) {
    if (e_tile > e_max) {
        if (e_max > 0) {
            int diff = e_tile - e_max;
            float r_sc = (diff < 126) ? __uint_as_float(static_cast<uint32_t>(127 - diff) << 23) : 0.0f;
            #pragma unroll
            for (int dn = 0; dn < N_DN; ++dn) {
                acc[0][dn] *= r_sc;
                acc[1][dn] *= r_sc;
                acc[2][dn] *= r_sc;
                acc[3][dn] *= r_sc;
            }
        }
        e_max = e_tile;
    }
    return static_cast<float>(e_tile - e_max);
}

template <int N_DK_N, int N_DV_N>
__device__ __forceinline__ float nvfp4_bwd_dkv_rescale_pair(
    int e_tile, int& e_max, float (&dk_acc)[4][N_DK_N], float (&dv_acc)[4][N_DV_N]
) {
    if (e_tile > e_max) {
        if (e_max > 0) {
            int diff = e_tile - e_max;
            float r_sc = (diff < 126) ? __uint_as_float(static_cast<uint32_t>(127 - diff) << 23) : 0.0f;
            #pragma unroll
            for (int dn = 0; dn < N_DK_N; ++dn) {
                dk_acc[0][dn] *= r_sc;
                dk_acc[1][dn] *= r_sc;
                dk_acc[2][dn] *= r_sc;
                dk_acc[3][dn] *= r_sc;
            }
            #pragma unroll
            for (int dn = 0; dn < N_DV_N; ++dn) {
                dv_acc[0][dn] *= r_sc;
                dv_acc[1][dn] *= r_sc;
                dv_acc[2][dn] *= r_sc;
                dv_acc[3][dn] *= r_sc;
            }
        }
        e_max = e_tile;
    }
    return static_cast<float>(e_tile - e_max);
}

template <
    bool USE_SDOC, bool EMIT_PF16_DIRECT, uint32_t OFF_SLD_C = 0u, bool LAZY_META = false, bool EMIT_PF16_SMEM = false
>
__device__ __forceinline__ bool nvfp4_bwd_dkv_scores_to_logp(
    float (&st_acc)[4][8], uint32_t (&p_f16)[2][8],
    uint32_t sld_base, int q_row_base, float log2_ratio,
    bool is_full, int q0_in, int rk_hi_in, int rk_lo_in, int T,
    int causal, int window_size, float sm_scale, float softcap,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end, uint32_t sdoc_h_addr,
    uint32_t sld_off = 0u, uint32_t meta_qt_addr = 0u, int bq_tile = 0,
    int kt_cur = 0, int bk_tile = 0, int k_row_g = 0,
    uint32_t spt_h = 0u, uint32_t spt_l = 0u, int wd_s = 0
) {
    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_sc = (softcap > 0.0f);
    float tmax_p = -1e30f;
    if (is_full && !has_sc) {
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int qo0 = q_row_base + wn * 8;
            float l0 = __uint_as_float(ptx_lds_u32(sld_base + OFF_SLD_C + sld_off + static_cast<uint32_t>(qo0 * 8)));
            float l1 = __uint_as_float(ptx_lds_u32(sld_base + OFF_SLD_C + sld_off + static_cast<uint32_t>((qo0 + 1) * 8)));
            float nl0 = EMIT_PF16_DIRECT ? (log2_ratio - l0) : -l0;
            float nl1 = EMIT_PF16_DIRECT ? (log2_ratio - l1) : -l1;
            float d0 = __fmaf_rn(st_acc[0][wn], sm_scale_log2, nl0);
            float d1 = __fmaf_rn(st_acc[1][wn], sm_scale_log2, nl1);
            float d2 = __fmaf_rn(st_acc[2][wn], sm_scale_log2, nl0);
            float d3 = __fmaf_rn(st_acc[3][wn], sm_scale_log2, nl1);
            tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
            if constexpr (EMIT_PF16_DIRECT) {
                if constexpr (EMIT_PF16_SMEM) {
                    if (wd_s == 0) {
                        ptx_sts_u32(spt_h + static_cast<uint32_t>(wn * 128), pack_f32x2_to_f16x2_u32(fast_ex2_f32(d0), fast_ex2_f32(d1)));
                        ptx_sts_u32(spt_l + static_cast<uint32_t>(wn * 128), pack_f32x2_to_f16x2_u32(fast_ex2_f32(d2), fast_ex2_f32(d3)));
                    }
                } else {
                    p_f16[0][wn] = pack_f32x2_to_f16x2_u32(fast_ex2_f32(d0), fast_ex2_f32(d1));
                    p_f16[1][wn] = pack_f32x2_to_f16x2_u32(fast_ex2_f32(d2), fast_ex2_f32(d3));
                }
            } else {
                st_acc[0][wn] = d0;
                st_acc[1][wn] = d1;
                st_acc[2][wn] = d2;
                st_acc[3][wn] = d3;
            }
        }
    } else {
        int q0 = LAZY_META ? (static_cast<int>(ptx_lds_u32(meta_qt_addr)) * bq_tile) : q0_in;
        int rk_hi = LAZY_META ? (kt_cur * bk_tile + k_row_g) : rk_hi_in;
        int rk_lo = LAZY_META ? (rk_hi + 8) : rk_lo_in;
        int ds_h;
        int de_h;
        int ds_l;
        int de_l;
        if constexpr (USE_SDOC) {
            ds_h = static_cast<int>(ptx_lds_u32(sdoc_h_addr));
            de_h = static_cast<int>(ptx_lds_u32(sdoc_h_addr + 4u));
            ds_l = static_cast<int>(ptx_lds_u32(sdoc_h_addr + 64u));
            de_l = static_cast<int>(ptx_lds_u32(sdoc_h_addr + 68u));
        } else {
            ds_h = (!is_full && doc_start != nullptr && rk_hi < T) ? doc_start[rk_hi] : 0;
            de_h = (!is_full && doc_end   != nullptr && rk_hi < T) ? doc_end[rk_hi]   : T;
            ds_l = (!is_full && doc_start != nullptr && rk_lo < T) ? doc_start[rk_lo] : 0;
            de_l = (!is_full && doc_end   != nullptr && rk_lo < T) ? doc_end[rk_lo]   : T;
        }
        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float cap_l2 = softcap * LOG2E_F;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int qo0 = q_row_base + wn * 8;
            float l0 = __uint_as_float(ptx_lds_u32(sld_base + OFF_SLD_C + sld_off + static_cast<uint32_t>(qo0 * 8)));
            float l1 = __uint_as_float(ptx_lds_u32(sld_base + OFF_SLD_C + sld_off + static_cast<uint32_t>((qo0 + 1) * 8)));
            float s0;
            float s1;
            float s2;
            float s3;
            float c0 = 1.0f;
            float c1 = 1.0f;
            float c2 = 1.0f;
            float c3 = 1.0f;
            if (has_sc) {
                float t0v = fast_tanh_f32(st_acc[0][wn] * sc_inv);
                float t1v = fast_tanh_f32(st_acc[1][wn] * sc_inv);
                float t2v = fast_tanh_f32(st_acc[2][wn] * sc_inv);
                float t3v = fast_tanh_f32(st_acc[3][wn] * sc_inv);
                s0 = cap_l2 * t0v;
                s1 = cap_l2 * t1v;
                s2 = cap_l2 * t2v;
                s3 = cap_l2 * t3v;
                if constexpr (EMIT_PF16_DIRECT) {
                    c0 = 1.0f - t0v * t0v;
                    c1 = 1.0f - t1v * t1v;
                    c2 = 1.0f - t2v * t2v;
                    c3 = 1.0f - t3v * t3v;
                }
            } else {
                s0 = st_acc[0][wn] * sm_scale_log2;
                s1 = st_acc[1][wn] * sm_scale_log2;
                s2 = st_acc[2][wn] * sm_scale_log2;
                s3 = st_acc[3][wn] * sm_scale_log2;
            }
            if (!is_full) {
                s0 = nvfp4_apply_mask_dkv(s0, q0 + qo0,     rk_hi, ds_h, de_h, T, causal, window_size);
                s1 = nvfp4_apply_mask_dkv(s1, q0 + qo0 + 1, rk_hi, ds_h, de_h, T, causal, window_size);
                s2 = nvfp4_apply_mask_dkv(s2, q0 + qo0,     rk_lo, ds_l, de_l, T, causal, window_size);
                s3 = nvfp4_apply_mask_dkv(s3, q0 + qo0 + 1, rk_lo, ds_l, de_l, T, causal, window_size);
            }
            if constexpr (EMIT_PF16_DIRECT) {
                float d0 = s0 - l0 + log2_ratio;
                float d1 = s1 - l1 + log2_ratio;
                float d2 = s2 - l0 + log2_ratio;
                float d3 = s3 - l1 + log2_ratio;
                tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                if constexpr (EMIT_PF16_SMEM) {
                    if (wd_s == 0) {
                        ptx_sts_u32(spt_h + static_cast<uint32_t>(wn * 128), pack_f32x2_to_f16x2_u32(fast_ex2_f32(d0) * c0, fast_ex2_f32(d1) * c1));
                        ptx_sts_u32(spt_l + static_cast<uint32_t>(wn * 128), pack_f32x2_to_f16x2_u32(fast_ex2_f32(d2) * c2, fast_ex2_f32(d3) * c3));
                    }
                } else {
                    p_f16[0][wn] = pack_f32x2_to_f16x2_u32(fast_ex2_f32(d0) * c0, fast_ex2_f32(d1) * c1);
                    p_f16[1][wn] = pack_f32x2_to_f16x2_u32(fast_ex2_f32(d2) * c2, fast_ex2_f32(d3) * c3);
                }
            } else {
                float d0 = s0 - l0;
                float d1 = s1 - l1;
                float d2 = s2 - l0;
                float d3 = s3 - l1;
                tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                st_acc[0][wn] = d0;
                st_acc[1][wn] = d1;
                st_acc[2][wn] = d2;
                st_acc[3][wn] = d3;
            }
        }
    }
    return !__all_sync(0xffffffffu, tmax_p < -13.0f);
}

template <bool USE_SDOC, uint32_t OFF_SLD_C = 0u, bool LAZY_META = false>
__device__ __forceinline__ bool nvfp4_bwd_dkv_scores_to_logp_noproj(
    float (&st_acc)[4][8],
    uint32_t sld_base, int q_row_base, float log2_ratio,
    bool is_full, int q0, int rk_hi, int rk_lo, int T,
    int causal, int window_size, float sm_scale, float softcap,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end, uint32_t sdoc_h_addr,
    uint32_t sld_off = 0u, uint32_t meta_qt_addr = 0u, int bq_tile = 0,
    int kt_cur = 0, int bk_tile = 0, int k_row_g = 0
) {
    uint32_t unused_pf[2][8];
    return nvfp4_bwd_dkv_scores_to_logp<USE_SDOC, false, OFF_SLD_C, LAZY_META>(
        st_acc, unused_pf, sld_base, q_row_base, log2_ratio,
        is_full, q0, rk_hi, rk_lo, T, causal, window_size, sm_scale, softcap,
        doc_start, doc_end, sdoc_h_addr,
        sld_off, meta_qt_addr, bq_tile, kt_cur, bk_tile, k_row_g
    );
}

template <bool SAVE_PF16_REG, bool SAVE_PF16_SMEM, bool GUARD_WD0>
__device__ __forceinline__ void nvfp4_bwd_dkv_quant_pt_blk(
    int blk, float d0, float d1, float d2, float d3,
    float log2_ratio, uint32_t sld_base, int q_row_base, float softcap,
    uint32_t& pf0, uint32_t& pf1, uint32_t spt_base,
    uint32_t& out0, uint32_t& out2, uint32_t& sf_out, int wd, bool write_sf
) {
    int w0 = blk * 2;
    int w1 = w0 + 1;
    float neg_o;
    float p2;
    uint32_t sb;
    float bmax = attn_quad_max_f32(fmaxf(fmaxf(d0, d1), fmaxf(d2, d3))) + log2_ratio;
    pow2_scale_p_fast(bmax, -log2_ratio, neg_o, sb, p2);
    if (write_sf) {
        sf_out |= (sb << (blk * 8));
    }
    float q0 = fast_ex2_f32(d0 + neg_o);
    float q1 = fast_ex2_f32(d1 + neg_o);
    float q2 = fast_ex2_f32(d2 + neg_o);
    float q3 = fast_ex2_f32(d3 + neg_o);
    uint16_t pk = ptx_cvt_f32x4_to_e2m1x4_u16(q0, q1, q2, q3);
    if (blk == 0) out0 = pk;
    else if (blk == 1) out0 |= (static_cast<uint32_t>(pk) << 16);
    else if (blk == 2) out2 = pk;
    else out2 |= (static_cast<uint32_t>(pk) << 16);
    if constexpr (SAVE_PF16_REG || SAVE_PF16_SMEM) {
        if (!GUARD_WD0 || wd == 0) {
            float c0 = 1.0f;
            float c1 = 1.0f;
            float c2 = 1.0f;
            float c3 = 1.0f;
            if (softcap > 0.0f) {
                float inv_cl2 = attn_rcp_f32(softcap * LOG2E_F);
                int q0a = q_row_base + w0 * 8;
                int q0b = q_row_base + w1 * 8;
                float th0 = fminf(fmaxf(
                    (d0 + __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q0a * 8)))) * inv_cl2, -1.0f
                ), 1.0f);
                c0 = 1.0f - th0 * th0;
                float th1 = fminf(fmaxf(
                    (d1 + __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q0a + 1) * 8)))) * inv_cl2, -1.0f
                ), 1.0f);
                c1 = 1.0f - th1 * th1;
                float th2 = fminf(fmaxf(
                    (d2 + __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q0b * 8)))) * inv_cl2, -1.0f
                ), 1.0f);
                c2 = 1.0f - th2 * th2;
                float th3 = fminf(fmaxf(
                    (d3 + __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q0b + 1) * 8)))) * inv_cl2, -1.0f
                ), 1.0f);
                c3 = 1.0f - th3 * th3;
            }
            if constexpr (SAVE_PF16_SMEM) {
                ptx_sts_u32(spt_base + static_cast<uint32_t>(w0 * 128), pack_f32x2_to_f16x2_u32(q0 * p2 * c0, q1 * p2 * c1));
                ptx_sts_u32(spt_base + static_cast<uint32_t>(w1 * 128), pack_f32x2_to_f16x2_u32(q2 * p2 * c2, q3 * p2 * c3));
            } else {
                pf0 = pack_f32x2_to_f16x2_u32(q0 * p2 * c0, q1 * p2 * c1);
                pf1 = pack_f32x2_to_f16x2_u32(q2 * p2 * c2, q3 * p2 * c3);
            }
        }
    }
}

template <bool SAVE_PF16_REG, bool SAVE_PF16_SMEM, bool GUARD_WD0, bool SPLIT_HILO>
__device__ __forceinline__ void nvfp4_bwd_dkv_quant_pt(
    const float (&st_acc)[4][8], float log2_ratio,
    uint32_t sld_base, int q_row_base, float softcap,
    uint32_t (&p_f16)[2][8], uint32_t spt_base_h, uint32_t spt_base_l,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfp_reg,
    int wd, int lt, int t0
) {
    pa0 = 0u;
    pa1 = 0u;
    pa2 = 0u;
    pa3 = 0u;
    if constexpr (SPLIT_HILO) {
        uint32_t sf_acc = 0u;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            nvfp4_bwd_dkv_quant_pt_blk<SAVE_PF16_REG, SAVE_PF16_SMEM, GUARD_WD0>(
                blk, st_acc[0][w0], st_acc[1][w0], st_acc[0][w0 + 1], st_acc[1][w0 + 1],
                log2_ratio, sld_base, q_row_base, softcap,
                p_f16[0][w0], p_f16[0][w0 + 1], spt_base_h, pa0, pa2, sf_acc, wd, t0 == 0
            );
        }
        pa0 = transpose_4x4_bytes_quad(pa0, lt);
        pa2 = transpose_4x4_bytes_quad(pa2, lt);
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            nvfp4_bwd_dkv_quant_pt_blk<SAVE_PF16_REG, SAVE_PF16_SMEM, GUARD_WD0>(
                blk, st_acc[2][w0], st_acc[3][w0], st_acc[2][w0 + 1], st_acc[3][w0 + 1],
                log2_ratio, sld_base, q_row_base, softcap,
                p_f16[1][w0], p_f16[1][w0 + 1], spt_base_l, pa1, pa3, sf_acc, wd, t0 != 0
            );
        }
        pa1 = transpose_4x4_bytes_quad(pa1, lt);
        pa3 = transpose_4x4_bytes_quad(pa3, lt);
        sfp_reg = sf_acc;
    } else {
        uint32_t sf_hp = 0u;
        uint32_t sf_lp = 0u;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            nvfp4_bwd_dkv_quant_pt_blk<SAVE_PF16_REG, SAVE_PF16_SMEM, GUARD_WD0>(
                blk, st_acc[0][w0], st_acc[1][w0], st_acc[0][w0 + 1], st_acc[1][w0 + 1],
                log2_ratio, sld_base, q_row_base, softcap,
                p_f16[0][w0], p_f16[0][w0 + 1], spt_base_h, pa0, pa2, sf_hp, wd, true
            );
            nvfp4_bwd_dkv_quant_pt_blk<SAVE_PF16_REG, SAVE_PF16_SMEM, GUARD_WD0>(
                blk, st_acc[2][w0], st_acc[3][w0], st_acc[2][w0 + 1], st_acc[3][w0 + 1],
                log2_ratio, sld_base, q_row_base, softcap,
                p_f16[1][w0], p_f16[1][w0 + 1], spt_base_l, pa1, pa3, sf_lp, wd, true
            );
        }
        pa0 = transpose_4x4_bytes_quad(pa0, lt);
        pa1 = transpose_4x4_bytes_quad(pa1, lt);
        pa2 = transpose_4x4_bytes_quad(pa2, lt);
        pa3 = transpose_4x4_bytes_quad(pa3, lt);
        sfp_reg = (t0 == 0) ? sf_hp : sf_lp;
    }
}

template <bool LOAD_PF16_SMEM>
__device__ __forceinline__ void nvfp4_bwd_dkv_quant_dst_blk(
    int blk, float s0, float s1, float s2, float s3,
    float D00, float D01, float D10, float D11, float sm_scale_pre,
    uint32_t pf0, uint32_t pf1, uint32_t spt_base,
    uint32_t& out0, uint32_t& out2, uint32_t& sf_out, bool write_sf
) {
    int w0 = blk * 2;
    int w1 = w0 + 1;
    uint32_t pk0 = LOAD_PF16_SMEM ? ptx_lds_u32(spt_base + static_cast<uint32_t>(w0 * 128)) : pf0;
    uint32_t pk1 = LOAD_PF16_SMEM ? ptx_lds_u32(spt_base + static_cast<uint32_t>(w1 * 128)) : pf1;
    float p0;
    float p1;
    float p2;
    float p3;
    unpack_f16x2_to_f32x2(pk0, p0, p1);
    unpack_f16x2_to_f32x2(pk1, p2, p3);
    float d0 = p0 * (s0 - D00) * sm_scale_pre;
    float d1 = p1 * (s1 - D01) * sm_scale_pre;
    float d2 = p2 * (s2 - D10) * sm_scale_pre;
    float d3 = p3 * (s3 - D11) * sm_scale_pre;
    uint32_t sfb;
    float inv_s;
    ue4m3_scale_from_amax(attn_quad_max_f32(attn_amax4_f32(d0, d1, d2, d3)), sfb, inv_s);
    if (write_sf) {
        sf_out |= (sfb << (blk * 8));
    }
    uint16_t pk = ptx_cvt_f32x4_to_e2m1x4_u16(d0 * inv_s, d1 * inv_s, d2 * inv_s, d3 * inv_s);
    if (blk == 0) out0 = pk;
    else if (blk == 1) out0 |= (static_cast<uint32_t>(pk) << 16);
    else if (blk == 2) out2 = pk;
    else out2 |= (static_cast<uint32_t>(pk) << 16);
}

template <bool LOAD_PF16_SMEM, bool SPLIT_HILO>
__device__ __forceinline__ void nvfp4_bwd_dkv_quant_dst(
    const float (&st_acc)[4][8], float sm_scale,
    uint32_t sld_base, int q_row_base,
    const uint32_t (&p_f16)[2][8], uint32_t spt_base_h, uint32_t spt_base_l,
    uint32_t& da0, uint32_t& da1, uint32_t& da2, uint32_t& da3, uint32_t& sfds_reg,
    int lt, int t0
) {
    float sm_scale_pre = sm_scale * 128.0f;
    da0 = 0u;
    da1 = 0u;
    da2 = 0u;
    da3 = 0u;
    if constexpr (SPLIT_HILO) {
        uint32_t sf_acc = 0u;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            int q00 = q_row_base + w0 * 8;
            int q10 = q00 + 8;
            float D00 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q00 * 8 + 4)));
            float D01 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q00 + 1) * 8 + 4)));
            float D10 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q10 * 8 + 4)));
            float D11 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q10 + 1) * 8 + 4)));
            nvfp4_bwd_dkv_quant_dst_blk<LOAD_PF16_SMEM>(
                blk, st_acc[0][w0], st_acc[1][w0], st_acc[0][w0 + 1], st_acc[1][w0 + 1],
                D00, D01, D10, D11, sm_scale_pre, p_f16[0][w0], p_f16[0][w0 + 1],
                spt_base_h, da0, da2, sf_acc, t0 == 0
            );
        }
        da0 = transpose_4x4_bytes_quad(da0, lt);
        da2 = transpose_4x4_bytes_quad(da2, lt);
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            int q00 = q_row_base + w0 * 8;
            int q10 = q00 + 8;
            float D00 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q00 * 8 + 4)));
            float D01 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q00 + 1) * 8 + 4)));
            float D10 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q10 * 8 + 4)));
            float D11 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q10 + 1) * 8 + 4)));
            nvfp4_bwd_dkv_quant_dst_blk<LOAD_PF16_SMEM>(
                blk, st_acc[2][w0], st_acc[3][w0], st_acc[2][w0 + 1], st_acc[3][w0 + 1],
                D00, D01, D10, D11, sm_scale_pre, p_f16[1][w0], p_f16[1][w0 + 1],
                spt_base_l, da1, da3, sf_acc, t0 != 0
            );
        }
        da1 = transpose_4x4_bytes_quad(da1, lt);
        da3 = transpose_4x4_bytes_quad(da3, lt);
        sfds_reg = sf_acc;
    } else {
        uint32_t sf_hd = 0u;
        uint32_t sf_ld = 0u;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            int q00 = q_row_base + w0 * 8;
            int q10 = q00 + 8;
            float D00 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q00 * 8 + 4)));
            float D01 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q00 + 1) * 8 + 4)));
            float D10 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q10 * 8 + 4)));
            float D11 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q10 + 1) * 8 + 4)));
            nvfp4_bwd_dkv_quant_dst_blk<LOAD_PF16_SMEM>(
                blk, st_acc[0][w0], st_acc[1][w0], st_acc[0][w0 + 1], st_acc[1][w0 + 1],
                D00, D01, D10, D11, sm_scale_pre, p_f16[0][w0], p_f16[0][w0 + 1],
                spt_base_h, da0, da2, sf_hd, true
            );
            nvfp4_bwd_dkv_quant_dst_blk<LOAD_PF16_SMEM>(
                blk, st_acc[2][w0], st_acc[3][w0], st_acc[2][w0 + 1], st_acc[3][w0 + 1],
                D00, D01, D10, D11, sm_scale_pre, p_f16[1][w0], p_f16[1][w0 + 1],
                spt_base_l, da1, da3, sf_ld, true
            );
        }
        da0 = transpose_4x4_bytes_quad(da0, lt);
        da1 = transpose_4x4_bytes_quad(da1, lt);
        da2 = transpose_4x4_bytes_quad(da2, lt);
        da3 = transpose_4x4_bytes_quad(da3, lt);
        sfds_reg = (t0 == 0) ? sf_hd : sf_ld;
    }
}

template <bool SAVE_PF16_SMEM, bool GUARD_WD0, bool SPLIT_HILO>
__device__ __forceinline__ void nvfp4_bwd_dkv_quant_pt_smem(
    const float (&st_acc)[4][8], float log2_ratio,
    uint32_t sld_base, int q_row_base, float softcap,
    uint32_t spt_base_h, uint32_t spt_base_l,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfp_reg,
    int wd, int lt, int t0
) {
    uint32_t unused_pf[2][8];
    nvfp4_bwd_dkv_quant_pt<false, SAVE_PF16_SMEM, GUARD_WD0, SPLIT_HILO>(
        st_acc, log2_ratio, sld_base, q_row_base, softcap,
        unused_pf, spt_base_h, spt_base_l, pa0, pa1, pa2, pa3, sfp_reg, wd, lt, t0
    );
}

template <bool SPLIT_HILO>
__device__ __forceinline__ void nvfp4_bwd_dkv_quant_dst_smem(
    const float (&st_acc)[4][8], float sm_scale,
    uint32_t sld_base, int q_row_base,
    uint32_t spt_base_h, uint32_t spt_base_l,
    uint32_t& da0, uint32_t& da1, uint32_t& da2, uint32_t& da3, uint32_t& sfds_reg,
    int lt, int t0
) {
    uint32_t unused_pf[2][8];
    nvfp4_bwd_dkv_quant_dst<true, SPLIT_HILO>(
        st_acc, sm_scale, sld_base, q_row_base,
        unused_pf, spt_base_h, spt_base_l, da0, da1, da2, da3, sfds_reg, lt, t0
    );
}

template <int N_DN>
__device__ __forceinline__ void nvfp4_bwd_store_bf16_pair(
    __nv_bfloat16* __restrict__ out, const float (&acc)[4][N_DN], float out_sc,
    int r_hi, int r_lo, int T, int H, int h, int d_off, int D_lim, int lt
) {
    if (r_hi < T) {
        __nv_bfloat16* dst = out + (static_cast<int64_t>(r_hi) * H + h) * D_lim;
        attn_store_bf16_row<N_DN, true, true>(dst, acc[0], acc[1], out_sc, d_off, D_lim, lt);
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = out + (static_cast<int64_t>(r_lo) * H + h) * D_lim;
        attn_store_bf16_row<N_DN, true, true>(dst, acc[2], acc[3], out_sc, d_off, D_lim, lt);
    }
}
