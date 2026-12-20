// SM121A (GB10) Intra-CTA Role-Split NVFP4 Flex-Attention Backward dK/dV (D<=256 & Asym 256/128, BK=BQ=64).
// 4 dV warps (S^T + softmax + E4M3 sPT STS.128 + dV) + 4 dK warps (overlapped dP^T + LDS.128 + dK) + 1 TMA producer.
// DV=128: N_STG=3 (Stage-0 K/V reuse), N_PT_STG=2 (95,712B); DV=256: N_STG=2, N_PT_STG=1 (98,160B). 0B spills.
#include "attention/nvfp4/nvfp4_bwd_common.cuh"
#include "attention/nvfp4/nvfp4_midwide.cuh"

template <int DV_PAD, int N_STG, int N_PT_STG, bool REUSE_STG0_KV>
struct D256DkvCfg {
    static constexpr int BK = 64, BQ = 64, N_COMP_W = 8;
    static constexpr uint32_t K64_B = 8192u, V64_B = static_cast<uint32_t>(64 * (DV_PAD / 2)), SF64_B = 1024u;
    static constexpr uint32_t SDOT_STG = static_cast<uint32_t>(DV_PAD * 32);
    static constexpr uint32_t SFDOT_STG = static_cast<uint32_t>(DV_PAD * 4), SLD_STG = 512u;

    static constexpr uint32_t OFF_Q = 0u, OFF_DO = OFF_Q + K64_B, OFF_QT = OFF_DO + V64_B, OFF_DOT = OFF_QT + K64_B;
    static constexpr uint32_t OFF_SFQ = OFF_DOT + SDOT_STG, OFF_SFDO = OFF_SFQ + SF64_B, OFF_SFQT = OFF_SFDO + SF64_B;
    static constexpr uint32_t OFF_SFDOT = OFF_SFQT + SF64_B, OFF_SLD = OFF_SFDOT + SFDOT_STG, STG_B = OFF_SLD + SLD_STG;

    static constexpr uint32_t OFF_K = 0u, OFF_V = K64_B, OFF_SFK = OFF_V + V64_B, OFF_SFV = OFF_SFK + SF64_B;
    static constexpr uint32_t KV_B = OFF_SFV + SF64_B;
    static constexpr uint32_t OFF_STG_BASE = REUSE_STG0_KV ? 0u : KV_B;
    static_assert(!REUSE_STG0_KV || KV_B <= STG_B, "KV preload must fit inside Stage 0");

    static constexpr uint32_t OFF_SPT = (OFF_STG_BASE + static_cast<uint32_t>(N_STG) * STG_B + 127u) & ~127u;
    static constexpr uint32_t OFF_SFP = OFF_SPT + static_cast<uint32_t>(N_PT_STG) * 4096u;
    static constexpr uint32_t OFF_PT_FLAG = OFF_SFP + static_cast<uint32_t>(N_PT_STG) * 512u;
    static constexpr uint32_t OFF_MBAR = OFF_PT_FLAG + static_cast<uint32_t>(N_PT_STG) * 32u;
    static constexpr uint32_t OFF_MBAR_PT = OFF_MBAR + static_cast<uint32_t>(16 + 2 * N_STG * 8);
    static constexpr uint32_t OFF_META = OFF_MBAR_PT + static_cast<uint32_t>(N_PT_STG) * 64u;
    static constexpr uint32_t OFF_PROD = OFF_META + 64u;
    static constexpr uint32_t OFF_CLC = (OFF_PROD + 32u + 15u) & ~15u;
    static constexpr uint32_t TOTAL_SMEM = OFF_CLC + ATTN_CLC_SMEM_BYTES;
    static_assert(TOTAL_SMEM <= 101376u, "D256 dKV SMEM exceeded");
};

template <int N_LOC>
static __device__ __forceinline__ void d256_omma_ab_db_fast(
    float (&s_acc)[4][8], uint32_t a_s0, uint32_t sfa_s, uint32_t b_stg, uint32_t sfb_s
) {
    uint32_t bb[4][2];
    ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_stg);
    #pragma unroll 1
    for (int loc = 0; loc < N_LOC; ++loc) {
        uint32_t a0, a1, a2, a3;
        uint32_t a_loc = (a_s0 + static_cast<uint32_t>((loc >> 1) * 4096)) ^ static_cast<uint32_t>((loc & 1) * 32);
        ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_loc);
        uint32_t sfa_c = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 4));
        uint32_t sfb0_c = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 4));
        uint32_t sfb1_c = ptx_lds_u32(sfb_s + static_cast<uint32_t>(512 + loc * 4));
        uint32_t b_loc = (b_stg + static_cast<uint32_t>((loc >> 1) * 4096)) ^ static_cast<uint32_t>((loc & 1) * 32);
        #pragma unroll
        for (int wp = 0; wp < 4; ++wp) {
            int cur = wp & 1, nxt = cur ^ 1;
            if (wp < 3) {
                ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], b_loc + static_cast<uint32_t>((wp + 1) * 1024));
            } else if (loc + 1 < N_LOC) {
                int nloc = loc + 1;
                uint32_t b_nxt = (b_stg + static_cast<uint32_t>((nloc >> 1) * 4096)) ^ static_cast<uint32_t>((nloc & 1) * 32);
                ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_nxt);
            }
            nvfp4_omma_wp_pair(
                s_acc, wp, a0, a1, a2, a3, bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur],
                sfa_c, (wp < 2) ? sfb0_c : sfb1_c
            );
        }
    }
}

static __device__ __forceinline__ void d256_omma_v128_reg_db(
    float (&st_acc)[4][8], const uint32_t (&v_reg)[4][2], const uint32_t (&sfv_reg)[2],
    uint32_t do_stg, uint32_t sfdo_s
) {
    uint32_t sfdo0[2] = {ptx_lds_u32(sfdo_s), ptx_lds_u32(sfdo_s + 4u)};
    uint32_t sfdo1[2] = {ptx_lds_u32(sfdo_s + 512u), ptx_lds_u32(sfdo_s + 516u)};
    uint32_t bb[4][2];
    ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], do_stg);
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int cur = step & 1, nxt = cur ^ 1, loc = step >> 2, wp = step & 3;
        if (step + 1 < 8) {
            int nloc = (step + 1) >> 2, nwp = (step + 1) & 3;
            uint32_t nxt_addr = (do_stg ^ static_cast<uint32_t>(nloc * 32)) + static_cast<uint32_t>(nwp * 1024);
            ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], nxt_addr);
        }
        nvfp4_omma_wp_pair(
            st_acc, wp, v_reg[0][loc], v_reg[1][loc], v_reg[2][loc], v_reg[3][loc],
            bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur], sfv_reg[loc], (wp < 2) ? sfdo0[loc] : sfdo1[loc]
        );
    }
}

static __device__ __forceinline__ void d256_dkv_hoist_bounds(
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

static __device__ __forceinline__ void d256_dkv_decode_split(
    int w, int n_splits, uint32_t hg_g, int n_t64, int H_k, int T,
    int causal, int window_size, const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int& kt, int& hk, int& qt_start, int& n_qt_act, int& step_begin, int& step_end,
    int& single_doc, int& ds0, int& de0
) {
    int tile_w = (n_splits > 1) ? (w / n_splits) : w;
    int sp = (n_splits > 1) ? (w - tile_w * n_splits) : 0;
    int total_steps = 0;
    nvfp4_decode_dkv_tile_l2_hgrp<64, 64>(
        tile_w, static_cast<int>(hg_g & 0xFFFFu), n_t64, n_t64, H_k, static_cast<int>(hg_g >> 16), T,
        causal, window_size, doc_start, doc_end,
        kt, hk, qt_start, n_qt_act, total_steps, single_doc, ds0, de0
    );
    step_begin = (n_splits > 1) ? ((total_steps * sp) / n_splits) : 0;
    step_end = (n_splits > 1) ? ((total_steps * (sp + 1)) / n_splits) : total_steps;
}

static __device__ __forceinline__ void d256_pack_e2m1_quad(
    int blk, uint16_t pkh, uint16_t pkl, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3
) {
    if (blk == 0) {
        a0 = pkh;
        a1 = pkl;
    } else if (blk == 1) {
        a0 |= (static_cast<uint32_t>(pkh) << 16);
        a1 |= (static_cast<uint32_t>(pkl) << 16);
    } else if (blk == 2) {
        a2 = pkh;
        a3 = pkl;
    } else {
        a2 |= (static_cast<uint32_t>(pkh) << 16);
        a3 |= (static_cast<uint32_t>(pkl) << 16);
    }
}

static __device__ __forceinline__ bool d256_dkv_scores_to_logp(
    float (&st_acc)[4][8], uint32_t sld_base, int q_row_base, float log2_ratio,
    bool is_full, int q0,
    int q_lo_hi, uint32_t q_span_hi, int q_lo_lo, uint32_t q_span_lo,
    float sm_scale, float softcap
) {
    float sm_scale_l2 = sm_scale * LOG2E_F;
    bool has_sc = (softcap > 0.0f);
    float tmax_p = -1e30f;
    if (is_full && !has_sc) {
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int qo0 = q_row_base + wn * 8;
            float l0 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(qo0 * 8)));
            float l1 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((qo0 + 1) * 8)));
            float d0 = __fmaf_rn(st_acc[0][wn], sm_scale_l2, -l0);
            float d1 = __fmaf_rn(st_acc[1][wn], sm_scale_l2, -l1);
            float d2 = __fmaf_rn(st_acc[2][wn], sm_scale_l2, -l0);
            float d3 = __fmaf_rn(st_acc[3][wn], sm_scale_l2, -l1);
            tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
            st_acc[0][wn] = d0;
            st_acc[1][wn] = d1;
            st_acc[2][wn] = d2;
            st_acc[3][wn] = d3;
        }
    } else {
        float cap_l2 = softcap * LOG2E_F;
        float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int qo0 = q_row_base + wn * 8;
            float l0 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(qo0 * 8)));
            float l1 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((qo0 + 1) * 8)));
            float s[4] = {st_acc[0][wn], st_acc[1][wn], st_acc[2][wn], st_acc[3][wn]};
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[i] = has_sc ? (cap_l2 * fast_tanh_f32(s[i] * sc_inv)) : (s[i] * sm_scale_l2);
            }
            if (!is_full) {
                int qp0 = q0 + qo0, qp1 = qp0 + 1;
                if (static_cast<uint32_t>(qp0 - q_lo_hi) >= q_span_hi) s[0] = -1e30f;
                if (static_cast<uint32_t>(qp1 - q_lo_hi) >= q_span_hi) s[1] = -1e30f;
                if (static_cast<uint32_t>(qp0 - q_lo_lo) >= q_span_lo) s[2] = -1e30f;
                if (static_cast<uint32_t>(qp1 - q_lo_lo) >= q_span_lo) s[3] = -1e30f;
            }
            float d0 = s[0] - l0, d1 = s[1] - l1, d2 = s[2] - l0, d3 = s[3] - l1;
            tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
            st_acc[0][wn] = d0;
            st_acc[1][wn] = d1;
            st_acc[2][wn] = d2;
            st_acc[3][wn] = d3;
        }
    }
    return !__all_sync(0xffffffffu, (tmax_p + log2_ratio) < -11.5f);
}

template <bool HAS_SC, bool USE_STS128>
static __device__ __forceinline__ void d256_dkv_quant_pt_e4m3_impl(
    const float (&st_acc)[4][8], float log2_ratio,
    uint32_t sld_base, int q_row_base, float softcap, uint32_t spt_lane, uint32_t sfp_lane,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfp_reg, int t0
) {
    uint32_t sf_acc = 0u, prev_eh = 0u, prev_el = 0u;
    pa0 = pa1 = pa2 = pa3 = 0u;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int w0 = blk * 2, w1 = w0 + 1;
        float dh[4] = {st_acc[0][w0], st_acc[1][w0], st_acc[0][w1], st_acc[1][w1]};
        float dl[4] = {st_acc[2][w0], st_acc[3][w0], st_acc[2][w1], st_acc[3][w1]};
        float bm_h = attn_quad_max_f32(fmaxf(fmaxf(dh[0], dh[1]), fmaxf(dh[2], dh[3]))) + log2_ratio;
        float bm_l = attn_quad_max_f32(fmaxf(fmaxf(dl[0], dl[1]), fmaxf(dl[2], dl[3]))) + log2_ratio;
        float my_nego, my_p2;
        uint32_t my_sb;
        pow2_scale_p_fast((t0 == 0) ? bm_h : bm_l, -log2_ratio, my_nego, my_sb, my_p2);
        sf_acc |= (my_sb << (blk * 8));
        float peer_nego = __shfl_xor_sync(0xffffffffu, my_nego, 1);
        float nego_h = (t0 == 0) ? my_nego : peer_nego, nego_l = (t0 == 0) ? peer_nego : my_nego;

        float qh[4], ql[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            qh[i] = fast_ex2_f32(dh[i] + nego_h);
            ql[i] = fast_ex2_f32(dl[i] + nego_l);
        }
        d256_pack_e2m1_quad(
            blk,
            ptx_cvt_f32x4_to_e2m1x4_u16(qh[0], qh[1], qh[2], qh[3]),
            ptx_cvt_f32x4_to_e2m1x4_u16(ql[0], ql[1], ql[2], ql[3]),
            pa0, pa1, pa2, pa3
        );
        if constexpr (HAS_SC) {
            float inv_cl2 = attn_rcp_f32(softcap * LOG2E_F);
            int q0a = q_row_base + w0 * 8, q0b = q0a + 8;
            float lv[4] = {
                __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q0a * 8))),
                __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q0a + 1) * 8))),
                __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q0b * 8))),
                __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q0b + 1) * 8)))
            };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float th = fminf(fmaxf((dh[i] + lv[i]) * inv_cl2, -1.0f), 1.0f);
                float tl = fminf(fmaxf((dl[i] + lv[i]) * inv_cl2, -1.0f), 1.0f);
                qh[i] *= (1.0f - th * th);
                ql[i] *= (1.0f - tl * tl);
            }
        }
        uint32_t eh = ptx_cvt_f32x4_to_e4m3x4(qh[0], qh[1], qh[2], qh[3]);
        uint32_t el = ptx_cvt_f32x4_to_e4m3x4(ql[0], ql[1], ql[2], ql[3]);
        if constexpr (USE_STS128) {
            if ((blk & 1) == 0) {
                prev_eh = eh;
                prev_el = el;
            } else {
                ptx_sts_v4_u32(spt_lane + static_cast<uint32_t>((blk >> 1) * 512), prev_eh, prev_el, eh, el);
            }
        } else {
            ptx_sts_u32(spt_lane + static_cast<uint32_t>(blk * 256), eh);
            ptx_sts_u32(spt_lane + static_cast<uint32_t>(blk * 256 + 128), el);
        }
    }
    ptx_sts_u32(sfp_lane, sf_acc);
    sfp_reg = sf_acc;
}

template <bool USE_STS128>
static __device__ __forceinline__ void d256_dkv_quant_dst_e4m3(
    const float (&st_acc)[4][8], float sm_scale,
    uint32_t sld_base, int q_row_base, uint32_t spt_lane, uint32_t sf_p,
    uint32_t& da0, uint32_t& da1, uint32_t& da2, uint32_t& da3, uint32_t& sfds_reg, int t0
) {
    float sm_scale_pre = sm_scale * 128.0f;
    uint32_t sf_acc = 0u, nx_eh = 0u, nx_el = 0u;
    da0 = da1 = da2 = da3 = 0u;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int w0 = blk * 2, w1 = w0 + 1, q00 = q_row_base + w0 * 8, q10 = q00 + 8;
        float D00 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q00 * 8 + 4)));
        float D01 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q00 + 1) * 8 + 4)));
        float D10 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q10 * 8 + 4)));
        float D11 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q10 + 1) * 8 + 4)));
        uint32_t eh, el;
        if constexpr (USE_STS128) {
            if ((blk & 1) == 0) {
                ptx_lds_v4_u32(spt_lane + static_cast<uint32_t>((blk >> 1) * 512), eh, el, nx_eh, nx_el);
            } else {
                eh = nx_eh;
                el = nx_el;
            }
        } else {
            eh = ptx_lds_u32(spt_lane + static_cast<uint32_t>(blk * 256));
            el = ptx_lds_u32(spt_lane + static_cast<uint32_t>(blk * 256 + 128));
        }
        float ph0, ph1, ph2, ph3, pl0, pl1, pl2, pl3;
        ptx_cvt_e4m3x4_to_f32x4(eh, ph0, ph1, ph2, ph3);
        ptx_cvt_e4m3x4_to_f32x4(el, pl0, pl1, pl2, pl3);
        float dh0 = ph0 * (st_acc[0][w0] - D00), dh1 = ph1 * (st_acc[1][w0] - D01);
        float dh2 = ph2 * (st_acc[0][w1] - D10), dh3 = ph3 * (st_acc[1][w1] - D11);
        float dl0 = pl0 * (st_acc[2][w0] - D00), dl1 = pl1 * (st_acc[3][w0] - D01);
        float dl2 = pl2 * (st_acc[2][w1] - D10), dl3 = pl3 * (st_acc[3][w1] - D11);

        float am_h = attn_quad_max_f32(attn_amax4_f32(dh0, dh1, dh2, dh3));
        float am_l = attn_quad_max_f32(attn_amax4_f32(dl0, dl1, dl2, dl3));
        uint32_t my_sb = (sf_p >> (blk * 8)) & 0xFFu;
        float p2_sc = ((my_sb != 0u) ? __uint_as_float(((my_sb >> 3) + 113u) << 23) : 0.0f) * sm_scale_pre;
        float my_inv = 0.0f;
        uint32_t my_sf = static_cast<uint32_t>(encode_ue4m3(((t0 == 0) ? am_h : am_l) * p2_sc * (1.0f / 6.0f), my_inv));
        sf_acc |= (my_sf << (blk * 8));
        float my_sc = my_inv * p2_sc, peer_sc = __shfl_xor_sync(0xffffffffu, my_sc, 1);
        float sc_h = (t0 == 0) ? my_sc : peer_sc, sc_l = (t0 == 0) ? peer_sc : my_sc;

        d256_pack_e2m1_quad(
            blk,
            ptx_cvt_f32x4_to_e2m1x4_u16(dh0 * sc_h, dh1 * sc_h, dh2 * sc_h, dh3 * sc_h),
            ptx_cvt_f32x4_to_e2m1x4_u16(dl0 * sc_l, dl1 * sc_l, dl2 * sc_l, dl3 * sc_l),
            da0, da1, da2, da3
        );
    }
    sfds_reg = sf_acc;
}

template <int DV_PAD, int N_STG, int N_PT_STG, bool REUSE_STG0_KV>
static __device__ __forceinline__ void d256_dkv_producer_loop(
    uint8_t* smem_raw, uint32_t sbase,
    const uint8_t* __restrict__ K_fp4,   const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp4,   const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ Q_fp4,   const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp4,  const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ QT_fp4,  const uint8_t* __restrict__ SFQT,
    const uint8_t* __restrict__ dOT_fp4, const uint8_t* __restrict__ SFdOT,
    const float2*  __restrict__ LD_ht,   const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int T, int T_pad, int H_k, int causal, int window_size, int n_splits
) {
    using C = D256DkvCfg<DV_PAD, N_STG, N_PT_STG, REUSE_STG0_KV>;
    uint32_t sP_base = sbase + C::OFF_PROD;
    // sP[0] bits: [1:0]=p_st, [2]=kv_used, [3]=kv_epar, [4]=pdl_done. sP[1]: [2:0]=stg_inf, [5:3]=stg_epar.
    int w = static_cast<int>(blockIdx.x);
    if (ptx_elect_sync()) {
        #pragma unroll
        for (int i = 0; i < 7; ++i) ptx_sts_u32(sP_base + static_cast<uint32_t>(i * 4), 0u);
        attn_clc_producer_start(sbase + C::OFF_CLC, reinterpret_cast<int*>(smem_raw + C::OFF_CLC + 80u), w);
    }
    ptx_bar_warp_sync();

    while (w >= 0) {
        uint32_t hg_g = ptx_lds_u32(sbase + C::OFF_META + 56u);
        int G_p = static_cast<int>(hg_g >> 16);
        int n_t64 = (T + C::BK - 1) >> 6;
        int kt, hk, qt_start, n_qt_act, sb, se, single_doc, ds0, de0;
        d256_dkv_decode_split(
            w, n_splits, hg_g, n_t64, H_k, T, causal, window_size, doc_start, doc_end,
            kt, hk, qt_start, n_qt_act, sb, se, single_doc, ds0, de0
        );
        int n_steps = se - sb;
        if (n_steps > 0) {
            int q_off = (sb > 0) ? (sb / G_p) : 0;
            // Stash tile loop metadata in OFF_META[36..55] so 24-reg producer has 0B spills across 64b TMA math.
            if (ptx_elect_sync()) {
                ptx_sts_u32(sbase + C::OFF_META + 36u, static_cast<uint32_t>(sb - q_off * G_p));
                ptx_sts_u32(sbase + C::OFF_META + 40u, static_cast<uint32_t>(qt_start + n_qt_act - 1 - q_off));
                ptx_sts_u32(sbase + C::OFF_META + 44u, static_cast<uint32_t>(single_doc));
                ptx_sts_u32(sbase + C::OFF_META + 48u, static_cast<uint32_t>(ds0));
                ptx_sts_u32(sbase + C::OFF_META + 52u, static_cast<uint32_t>(de0));
                if constexpr (REUSE_STG0_KV) {
                    uint32_t sm = ptx_lds_u32(sP_base + 4u);
                    if (sm & 1u) {
                        ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR + (2u + N_STG) * 8u, (sm >> 3) & 1u);
                        ptx_sts_u32(sP_base + 4u, sm ^ (1u | (1u << 3)));
                    }
                } else {
                    uint32_t st = ptx_lds_u32(sP_base);
                    if (st & 4u) {
                        ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR + 8u, (st >> 3) & 1u);
                        st ^= 8u;
                    }
                    ptx_sts_u32(sP_base, st | 4u);
                }
                int64_t kvid = static_cast<int64_t>(hk) * n_t64 + kt;
                uint64_t pol_ef = ptx_createpolicy_l2_evict_first();
                uint32_t mb0 = sbase + C::OFF_MBAR;
                ptx_mbar_arrive_expect_tx_release_cta(mb0, C::KV_B);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_K,   K_fp4 + kvid * C::K64_B,  C::K64_B,  mb0, pol_ef);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_V,   V_fp4 + kvid * C::K64_B,  C::V64_B,  mb0, pol_ef);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_SFK, SFK   + kvid * C::SF64_B, C::SF64_B, mb0, pol_ef);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + C::OFF_SFV, SFV   + kvid * C::SF64_B, C::SF64_B, mb0, pol_ef);
                if constexpr (REUSE_STG0_KV) {
                    uint32_t st = ptx_lds_u32(sP_base);
                    ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR + 8u, (st >> 3) & 1u);
                    ptx_sts_u32(sP_base, st ^ 8u);
                }
            }
            ptx_bar_warp_sync();
            if ((ptx_lds_u32(sP_base) & 16u) == 0u) {
                ptx_pdl_wait();
                if (ptx_elect_sync()) ptx_sts_u32(sP_base, ptx_lds_u32(sP_base) | 16u);
                ptx_bar_warp_sync();
            }
            int gi = static_cast<int>(ptx_lds_u32(sbase + C::OFF_META + 36u));
            int qt = static_cast<int>(ptx_lds_u32(sbase + C::OFF_META + 40u));
            int k0_p = kt * C::BK;
            for (int step = 0; step < n_steps; ++step) {
                int hq = hk * G_p + gi, qt_cur = qt;
                if (++gi == G_p) {
                    gi = 0;
                    --qt;
                }
                if (ptx_elect_sync()) {
                    uint32_t st = ptx_lds_u32(sP_base), sm = ptx_lds_u32(sP_base + 4u);
                    uint32_t p_st = st & 3u, bit = 1u << p_st;
                    if (sm & bit) {
                        ptx_mbar_wait_parity_acquire_cta(
                            sbase + C::OFF_MBAR + (2u + N_STG + p_st) * 8u, (sm >> (3u + p_st)) & 1u
                        );
                        sm ^= (bit << 3);
                    }
                    sm |= bit;
                    int64_t qid = static_cast<int64_t>(hq) * n_t64 + qt_cur;
                    uint32_t eb = static_cast<uint32_t>(do_exp_tile[qid]);
                    uint32_t mb_f = sbase + C::OFF_MBAR + (2u + p_st) * 8u;
                    ptx_sts_u32(sbase + C::OFF_META + (2u * N_STG + p_st) * 4u, eb);
                    if (eb != 0u) {
                        int q0_p = qt_cur * C::BQ, q1_p = q0_p + C::BQ;
                        int sd_l = static_cast<int>(ptx_lds_u32(sbase + C::OFF_META + 44u));
                        int ds_l = static_cast<int>(ptx_lds_u32(sbase + C::OFF_META + 48u));
                        int de_l = static_cast<int>(ptx_lds_u32(sbase + C::OFF_META + 52u));
                        uint32_t full_p = ((sd_l != 0) && (q0_p >= ds_l) && (q1_p <= de_l)
                                        && (q1_p <= T) && (k0_p + C::BK <= T)
                                        && (!causal || q0_p >= (k0_p + C::BK - 1))
                                        && (window_size <= 0 || ((q1_p - 1) - window_size + 1) <= k0_p))
                                        ? 1u : 0u;
                        ptx_sts_u32(sbase + C::OFF_META + p_st * 4u, static_cast<uint32_t>(qt_cur));
                        ptx_sts_u32(sbase + C::OFF_META + (N_STG + p_st) * 4u, full_p);
                        uint32_t stg_s = sbase + C::OFF_STG_BASE + p_st * C::STG_B;
                        uint64_t pol_el = ptx_createpolicy_l2_evict_last();
                        ptx_mbar_arrive_expect_tx_release_cta(mb_f, C::STG_B);
                        ptx_cp_async_bulk_g2s_oob_hint(stg_s + C::OFF_Q,     Q_fp4   + qid * C::K64_B,  C::K64_B,     mb_f, pol_el);
                        ptx_cp_async_bulk_g2s_oob_hint(stg_s + C::OFF_DO,    dO_fp4  + qid * C::K64_B,  C::V64_B,     mb_f, pol_el);
                        ptx_cp_async_bulk_g2s_oob_hint(stg_s + C::OFF_QT,    QT_fp4  + qid * C::K64_B,  C::K64_B,     mb_f, pol_el);
                        ptx_cp_async_bulk_g2s_oob_hint(stg_s + C::OFF_DOT,   dOT_fp4 + qid * C::K64_B,  C::SDOT_STG,  mb_f, pol_el);
                        ptx_cp_async_bulk_g2s_oob_hint(stg_s + C::OFF_SFQ,   SFQ     + qid * C::SF64_B, C::SF64_B,    mb_f, pol_el);
                        ptx_cp_async_bulk_g2s_oob_hint(stg_s + C::OFF_SFDO,  SFdO    + qid * C::SF64_B, C::SF64_B,    mb_f, pol_el);
                        ptx_cp_async_bulk_g2s_oob_hint(stg_s + C::OFF_SFQT,  SFQT    + qid * C::SF64_B, C::SF64_B,    mb_f, pol_el);
                        ptx_cp_async_bulk_g2s_oob_hint(stg_s + C::OFF_SFDOT, SFdOT   + qid * C::SF64_B, C::SFDOT_STG, mb_f, pol_el);
                        ptx_cp_async_bulk_g2s_oob_hint(
                            stg_s + C::OFF_SLD, LD_ht + static_cast<int64_t>(hq) * T_pad + q0_p, C::SLD_STG, mb_f, pol_el
                        );
                    } else {
                        ptx_mbar_arrive_expect_tx_release_cta(mb_f, 0u);
                    }
                    p_st = (p_st == static_cast<uint32_t>(N_STG - 1)) ? 0u : (p_st + 1u);
                    ptx_sts_u32(sP_base, (st & ~3u) | p_st);
                    ptx_sts_u32(sP_base + 4u, sm);
                }
                ptx_bar_warp_sync();
            }
        }
        w = nvfp4_prod_clc_next_sp(sbase, C::OFF_CLC, reinterpret_cast<int*>(smem_raw + C::OFF_CLC + 80u), reinterpret_cast<uint32_t*>(smem_raw + C::OFF_PROD), 4, 5, 6);
    }
    if ((ptx_lds_u32(sP_base) & 16u) == 0u) ptx_pdl_wait();
    ptx_pdl_launch_dependents();
}

template <int DV_PAD, int ROLE, int N_STG, int N_PT_STG, bool REUSE_STG0_KV>
static __device__ __forceinline__ void d256_dkv_consumer_loop(
    uint8_t* smem_raw, uint32_t sbase, int wp, int lane,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ out_ptr,
    int T, int H_k, int D_out, int causal, int window_size, float sm_scale, float softcap, int n_splits
) {
    using C = D256DkvCfg<DV_PAD, N_STG, N_PT_STG, REUSE_STG0_KV>;
    constexpr int D_ACC = (ROLE == 0) ? DV_PAD : 256, N_DN = D_ACC / 8, N_DP = D_ACC / 16;
    constexpr int N_LOC_KV = (ROLE == 0) ? 4 : (DV_PAD / 64);
    constexpr bool CACHE_KV = (DV_PAD == 128);
    constexpr uint32_t OFF_KV = (ROLE == 0) ? C::OFF_K : C::OFF_V;
    constexpr uint32_t OFF_SFKV = (ROLE == 0) ? C::OFF_SFK : C::OFF_SFV;
    constexpr uint32_t OFF_B_STG = (ROLE == 0) ? C::OFF_Q : C::OFF_DO;
    constexpr uint32_t OFF_SFB_STG = (ROLE == 0) ? C::OFF_SFQ : C::OFF_SFDO;
    constexpr uint32_t OFF_DP_STG = (ROLE == 0) ? C::OFF_DOT : C::OFF_QT;
    constexpr uint32_t OFF_SFDP_STG = (ROLE == 0) ? C::OFF_SFDOT : C::OFF_SFQT;

    int n_t64 = (T + C::BK - 1) >> 6;
    int g = lane >> 2, lt = lane & 3, t0 = lane & 1;
    auto swz64_f = [&]() -> uint32_t {
        int r = (lane & 7) + ((lane >> 4) & 1) * 8;
        return static_cast<uint32_t>(swz_strip64(r, ((lane >> 3) & 1) << 4, 64));
    };
    auto swz32_f = [&]() -> uint32_t {
        int r = (lane & 7) + ((lane >> 4) & 1) * 8;
        return static_cast<uint32_t>(swz_fp8<32>(r, ((lane >> 3) & 1) << 4));
    };
    auto sf16_f = [&]() -> uint32_t { return static_cast<uint32_t>((lt * 8 + g) * 16); };
    auto sf4_f = [&]() -> uint32_t { return static_cast<uint32_t>((lt * 8 + g) * 4); };
    auto kv_swz_f = [&]() -> uint32_t {
        return static_cast<uint32_t>(swz_strip64(wp * 16 + (lane & 15), ((lane >> 4) & 1) << 4, 64));
    };
    auto sfkv_off_f = [&]() -> uint32_t { return static_cast<uint32_t>((wp * 16 + g + 8 * t0) * 16); };

    int buf = 0, c_par = 0, kv_par = 0, c_seq = 0, pt_seq = 0;
    int w = attn_clc_consumer_next(sbase + C::OFF_CLC, reinterpret_cast<int*>(smem_raw + C::OFF_CLC + 80u), c_seq);

    while (w >= 0) {
        uint32_t hg_g = ptx_lds_u32(sbase + C::OFF_META + 56u);
        int kt, hk, qt_s_, n_qa_, sb, se, sd_, ds_, de_;
        d256_dkv_decode_split(
            w, n_splits, hg_g, n_t64, H_k, T, causal, window_size, doc_start, doc_end,
            kt, hk, qt_s_, n_qa_, sb, se, sd_, ds_, de_
        );
        int my_steps = se - sb;
        float acc[4][N_DN];
        attn_zero_acc4<N_DN>(acc);
        int e_max = 0;

        if (my_steps > 0) {
            ptx_mbar_wait_parity_acquire_cta(sbase + C::OFF_MBAR, static_cast<uint32_t>(kv_par));
            kv_par ^= 1;
            uint32_t kv_reg[4][CACHE_KV ? N_LOC_KV : 1];
            uint32_t sfkv_reg[CACHE_KV ? N_LOC_KV : 1];
            if constexpr (CACHE_KV) {
                uint32_t kvs = sbase + OFF_KV + kv_swz_f();
                ptx_ldmatrix_x4_saddr(kv_reg[0][0], kv_reg[1][0], kv_reg[2][0], kv_reg[3][0], kvs);
                ptx_ldmatrix_x4_saddr(kv_reg[0][1], kv_reg[1][1], kv_reg[2][1], kv_reg[3][1], kvs ^ 32u);
                if constexpr (N_LOC_KV == 4) {
                    ptx_ldmatrix_x4_saddr(kv_reg[0][2], kv_reg[1][2], kv_reg[2][2], kv_reg[3][2], kvs + 4096u);
                    ptx_ldmatrix_x4_saddr(kv_reg[0][3], kv_reg[1][3], kv_reg[2][3], kv_reg[3][3], (kvs + 4096u) ^ 32u);
                    ptx_lds_v4_u32(sbase + OFF_SFKV + sfkv_off_f(), sfkv_reg[0], sfkv_reg[1], sfkv_reg[2], sfkv_reg[3]);
                } else {
                    sfkv_reg[0] = ptx_lds_u32(sbase + OFF_SFKV + sfkv_off_f());
                    sfkv_reg[1] = ptx_lds_u32(sbase + OFF_SFKV + sfkv_off_f() + 4u);
                }
                if constexpr (REUSE_STG0_KV) attn_release_smem(sbase + C::OFF_MBAR + 8u);
            }
            for (int step = 0; step < my_steps; ++step) {
                ptx_mbar_wait_parity_acquire_cta(
                    sbase + C::OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par)
                );
                int e_tile = static_cast<int>(ptx_lds_u32(sbase + C::OFF_META + static_cast<uint32_t>(2 * N_STG + buf) * 4u));
                if (e_tile > 0) {
                    bool is_full = (ptx_lds_u32(sbase + C::OFF_META + static_cast<uint32_t>(N_STG + buf) * 4u) != 0u);
                    int q0 = 0, q_lo_hi = 0, q_lo_lo = 0;
                    uint32_t q_span_hi = 0u, q_span_lo = 0u;
                    bool live = is_full;
                    if (!live) {
                        q0 = static_cast<int>(ptx_lds_u32(sbase + C::OFF_META + static_cast<uint32_t>(buf) * 4u)) * C::BQ;
                        int rk_hi = kt * C::BK + wp * 16 + g;
                        d256_dkv_hoist_bounds(rk_hi,     T, causal, window_size, sd_, ds_, de_, doc_start, doc_end, q_lo_hi, q_span_hi);
                        d256_dkv_hoist_bounds(rk_hi + 8, T, causal, window_size, sd_, ds_, de_, doc_start, doc_end, q_lo_lo, q_span_lo);
                        live = nvfp4_kc_warp_live(false, q0, q_lo_hi, q_span_hi, q_lo_lo, q_span_lo);
                    }
                    if (live) {
                        float log2_ratio = nvfp4_bwd_dkv_rescale_one<N_DN>(e_tile, e_max, acc);
                        uint32_t stg_s = sbase + C::OFF_STG_BASE + static_cast<uint32_t>(buf) * C::STG_B;
                        uint32_t sld_base = stg_s + C::OFF_SLD;
                        float st_acc[4][8];
                        attn_zero_acc4<8>(st_acc);
                        if constexpr (CACHE_KV && ROLE == 0) {
                            nvfp4_omma_d256_qk_db<true>(st_acc, kv_reg, sfkv_reg, stg_s + OFF_B_STG + swz64_f(), stg_s + OFF_SFB_STG + sf16_f());
                        } else if constexpr (CACHE_KV && ROLE == 1) {
                            d256_omma_v128_reg_db(st_acc, kv_reg, sfkv_reg, stg_s + OFF_B_STG + swz64_f(), stg_s + OFF_SFB_STG + sf16_f());
                        } else {
                            d256_omma_ab_db_fast<N_LOC_KV>(
                                st_acc, sbase + OFF_KV + kv_swz_f(), sbase + OFF_SFKV + sfkv_off_f(),
                                stg_s + OFF_B_STG + swz64_f(), stg_s + OFF_SFB_STG + sf16_f()
                            );
                        }
                        constexpr bool USE_STS128 = (DV_PAD == 128);
                        uint32_t ps = (N_PT_STG == 1) ? 0u : static_cast<uint32_t>(pt_seq & 1);
                        uint32_t slot = ps * 4u + static_cast<uint32_t>(wp);
                        uint32_t mb_full = sbase + C::OFF_MBAR_PT + slot * 8u;
                        uint32_t mb_empty = sbase + C::OFF_MBAR_PT + (static_cast<uint32_t>(N_PT_STG) * 4u + slot) * 8u;
                        uint32_t spt_l = sbase + C::OFF_SPT + slot * 1024u + static_cast<uint32_t>(lane * (USE_STS128 ? 16 : 4));
                        uint32_t sfp_l = sbase + C::OFF_SFP + slot * 128u + static_cast<uint32_t>(lane * 4);
                        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u, sfa = 0u;
                        bool do_dp = false;

                        if constexpr (ROLE == 0) {
                            bool active = d256_dkv_scores_to_logp(
                                st_acc, sld_base, lt << 1, log2_ratio, is_full, q0,
                                q_lo_hi, q_span_hi, q_lo_lo, q_span_lo, sm_scale, softcap
                            );
                            if (pt_seq >= N_PT_STG) {
                                uint32_t wpar = (N_PT_STG == 1)
                                    ? static_cast<uint32_t>((pt_seq - 1) & 1)
                                    : static_cast<uint32_t>(((pt_seq >> 1) & 1) ^ 1);
                                ptx_mbar_wait_parity_acquire_cta(mb_empty, wpar);
                            }
                            if (active) {
                                if (softcap <= 0.0f) {
                                    d256_dkv_quant_pt_e4m3_impl<false, USE_STS128>(st_acc, log2_ratio, sld_base, lt << 1, softcap, spt_l, sfp_l, a0, a1, a2, a3, sfa, t0);
                                } else {
                                    d256_dkv_quant_pt_e4m3_impl<true, USE_STS128>(st_acc, log2_ratio, sld_base, lt << 1, softcap, spt_l, sfp_l, a0, a1, a2, a3, sfa, t0);
                                }
                                ptx_bar_warp_sync();
                                if (ptx_elect_sync()) {
                                    ptx_sts_u32(sbase + C::OFF_PT_FLAG + slot * 4u, 1u);
                                    ptx_mbar_arrive_release_cta(mb_full);
                                }
                                do_dp = true;
                            } else if (ptx_elect_sync()) {
                                ptx_sts_u32(sbase + C::OFF_PT_FLAG + slot * 4u, 0u);
                                ptx_mbar_arrive_release_cta(mb_full);
                            }
                        } else {
                            uint32_t wpar = (N_PT_STG == 1)
                                ? static_cast<uint32_t>(pt_seq & 1)
                                : static_cast<uint32_t>((pt_seq >> 1) & 1);
                            ptx_mbar_wait_parity_acquire_cta(mb_full, wpar);
                            if (ptx_lds_u32(sbase + C::OFF_PT_FLAG + slot * 4u) != 0u) {
                                d256_dkv_quant_dst_e4m3<USE_STS128>(st_acc, sm_scale, sld_base, lt << 1, spt_l, ptx_lds_u32(sfp_l), a0, a1, a2, a3, sfa, t0);
                                do_dp = true;
                            }
                            ptx_bar_warp_sync();
                            if (ptx_elect_sync()) ptx_mbar_arrive_release_cta(mb_empty);
                        }
                        if (do_dp) {
                            a0 = transpose_4x4_bytes_quad(a0, lt);
                            a1 = transpose_4x4_bytes_quad(a1, lt);
                            a2 = transpose_4x4_bytes_quad(a2, lt);
                            a3 = transpose_4x4_bytes_quad(a3, lt);
                            nvfp4_omma_dp_loop_db_sf<N_DP, N_DN, 16 * 32, 32 * 4, false>(
                                acc, a0, a1, a2, a3, sfa, stg_s + OFF_DP_STG + swz32_f(), stg_s + OFF_SFDP_STG + sf4_f()
                            );
                        }
                        ++pt_seq;
                    }
                }
                attn_release_smem(sbase + C::OFF_MBAR + static_cast<uint32_t>(2 + N_STG + buf) * 8u);
                if (++buf == N_STG) {
                    buf = 0;
                    c_par ^= 1;
                }
            }
            if constexpr (!REUSE_STG0_KV) attn_release_smem(sbase + C::OFF_MBAR + 8u);
        }

        bool use_red = (n_splits > 1);
        if (!use_red || e_max > 0) {
            int rk_hi = kt * C::BK + wp * 16 + g;
            float out_sc = ATTN_PRESCALE_INV * ((e_max > 0) ? __uint_as_float(static_cast<uint32_t>(e_max) << 23) : 0.0f);
            nvfp4_bwd_store_or_red_bf16_pair_256<N_DN>(
                out_ptr, acc, out_sc, rk_hi, rk_hi + 8, T, H_k, hk, 0, D_out, lt, use_red
            );
        }
        w = attn_clc_consumer_next(sbase + C::OFF_CLC, reinterpret_cast<int*>(smem_raw + C::OFF_CLC + 80u), c_seq);
    }
}

template <int DV_PAD>
static __device__ __forceinline__ void attn_nvfp4_bwd_dkv_d256_impl(
    const uint8_t* __restrict__ K_fp4,   const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ V_fp4,   const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ Q_fp4,   const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ dO_fp4,  const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ QT_fp4,  const uint8_t* __restrict__ SFQT,
    const uint8_t* __restrict__ dOT_fp4, const uint8_t* __restrict__ SFdOT,
    const float2*  __restrict__ LD_ht,   const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dK_out,    __nv_bfloat16* __restrict__ dV_out,
    int T, int T_pad, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap, int n_splits
) {
    ptx_pragma_mma_throughput();
    static_assert(AttnRegPoolGuard<384, 1, 8, 24, 240>::ok, "D256 dKV reg pool exceeded");
    constexpr int N_STG = (DV_PAD == 128) ? 3 : 2;
    constexpr int N_PT_STG = (DV_PAD == 128) ? 2 : 1;
    constexpr bool REUSE_STG0_KV = (DV_PAD == 128);
    using C = D256DkvCfg<DV_PAD, N_STG, N_PT_STG, REUSE_STG0_KV>;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    if (tid == 0) {
        int n_t64 = (T + C::BK - 1) >> 6;
        uint32_t g0 = static_cast<uint32_t>(H_q) / static_cast<uint32_t>(H_k);
        uint32_t h_grp0 = static_cast<uint32_t>(nvfp4_calc_l2_hgrp<C::BK, C::BQ, C::STG_B, true>(
            n_t64, n_t64, H_k, static_cast<int>(g0), causal, window_size
        ));
        ptx_sts_u32(sbase + C::OFF_META + 56u, (g0 << 16) | (h_grp0 & 0xFFFFu));
        ptx_mbar_init(sbase + C::OFF_MBAR + 0u, 1u);
        ptx_mbar_init(sbase + C::OFF_MBAR + 8u, C::N_COMP_W);
        #pragma unroll
        for (int s = 0; s < N_STG; ++s) {
            ptx_mbar_init(sbase + C::OFF_MBAR + static_cast<uint32_t>(2 + s) * 8u, 1u);
            ptx_mbar_init(sbase + C::OFF_MBAR + static_cast<uint32_t>(2 + N_STG + s) * 8u, C::N_COMP_W);
        }
        #pragma unroll
        for (int i = 0; i < N_PT_STG * 8; ++i) ptx_mbar_init(sbase + C::OFF_MBAR_PT + static_cast<uint32_t>(i * 8), 1u);
        attn_clc_init(sbase + C::OFF_CLC, C::N_COMP_W);
    }
    ptx_fence_mbarrier_init_cluster();
    __syncthreads();

    if (wid >= C::N_COMP_W) {
        ptx_setmaxnreg_dec<24>();
        if (wid == C::N_COMP_W) {
            d256_dkv_producer_loop<DV_PAD, N_STG, N_PT_STG, REUSE_STG0_KV>(
                smem_raw, sbase, K_fp4, SFK, V_fp4, SFV, Q_fp4, SFQ, dO_fp4, SFdO, QT_fp4, SFQT,
                dOT_fp4, SFdOT, LD_ht, do_exp_tile, doc_start, doc_end,
                T, T_pad, H_k, causal, window_size, n_splits
            );
        }
    } else {
        ptx_setmaxnreg_inc<240>();
        if (wid < 4) {
            d256_dkv_consumer_loop<DV_PAD, 0, N_STG, N_PT_STG, REUSE_STG0_KV>(
                smem_raw, sbase, wid, lane, doc_start, doc_end, dV_out,
                T, H_k, D_v, causal, window_size, sm_scale, softcap, n_splits
            );
        } else {
            d256_dkv_consumer_loop<DV_PAD, 1, N_STG, N_PT_STG, REUSE_STG0_KV>(
                smem_raw, sbase, wid & 3, lane, doc_start, doc_end, dK_out,
                T, H_k, D_k, causal, window_size, sm_scale, softcap, n_splits
            );
        }
    }
}

#define DEFINE_ATTN_D256_BWD_DKV(NAME, DVP) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const uint8_t* k4, const uint8_t* sfk, const uint8_t* v4, const uint8_t* sfv, \
    const uint8_t* q4, const uint8_t* sfq, const uint8_t* do4, const uint8_t* sfdo, \
    const uint8_t* qt4, const uint8_t* sfqt, const uint8_t* dot4, const uint8_t* sfdot, \
    const float2* ld_ht, const uint8_t* do_exp, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dk, __nv_bfloat16* dv, \
    int T, int T_pad, int Hq, int Hk, int Dk, int Dv, \
    int causal, int win, float scale, float cap, int n_splits \
) { \
    attn_nvfp4_bwd_dkv_d256_impl<DVP>( \
        k4, sfk, v4, sfv, q4, sfq, do4, sfdo, qt4, sfqt, dot4, sfdot, ld_ht, do_exp, \
        ds, de, dk, dv, T, T_pad, Hq, Hk, Dk, Dv, causal, win, scale, cap, n_splits \
    ); \
}

DEFINE_ATTN_D256_BWD_DKV(mt_attn_nvfp4_bwd_dkv_d256,      256)
DEFINE_ATTN_D256_BWD_DKV(mt_attn_nvfp4_bwd_dkv_d256_v128, 128)
