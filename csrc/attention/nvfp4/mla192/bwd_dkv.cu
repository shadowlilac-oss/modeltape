// SM121A (Blackwell GB10) Tensor Core Flex-Attention Fused Backward dK/dV for MLA 192/128.
// BK=128, BQ=64 (split-64 halves from unified 128-row tiles), WARP_M=8, WARP_D=1 (ZERO sRed!).
// - 2-stage TMA (94,960 B <= 99 KB) with resident K/K8/V + barrier-free per-warp bf16x2 sPT (16 KB)
// - 2-slot CLC, <=16 MB L2 causal-LPT H_grp scheduler + descending qt64 lockstep + deferred PDL wait
// - Double-buffered OMMA/QMMA on S^T & dP^T, db-SF dV & dK, hoisted 1-cmp bounds + warp skip
// - Paired t0-split quant (bf16x2 sPT + folded sm_scale_pre), STSM.16.x4 + STG.E.NA.EFL2.256 epilogue

#include "attention/nvfp4/nvfp4_bwd_common.cuh"
#include "attention/nvfp4/nvfp4_midwide.cuh"

static __device__ __forceinline__ void mla192_hoist_dkv_bounds(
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
    if (window_size > 0) {
        q_hi = min(q_hi, rk + window_size);
    }
    q_lo_out = q_lo;
    q_span_out = static_cast<uint32_t>(max(q_hi - q_lo, 0));
}

static __device__ __forceinline__ bool mla192_dkv_scores_to_logp(
    float (&st_acc)[4][8], uint32_t sld_base, int q_row_base, float log2_ratio,
    bool is_full, int q0,
    int q_lo_hi, uint32_t q_span_hi, int q_lo_lo, uint32_t q_span_lo,
    float sm_scale_l2, float sc_inv, float cap_l2, bool has_sc
) {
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
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int qo0 = q_row_base + wn * 8;
            float l0 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(qo0 * 8)));
            float l1 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((qo0 + 1) * 8)));
            float s0 = st_acc[0][wn];
            float s1 = st_acc[1][wn];
            float s2 = st_acc[2][wn];
            float s3 = st_acc[3][wn];
            if (has_sc) {
                s0 = cap_l2 * fast_tanh_f32(s0 * sc_inv);
                s1 = cap_l2 * fast_tanh_f32(s1 * sc_inv);
                s2 = cap_l2 * fast_tanh_f32(s2 * sc_inv);
                s3 = cap_l2 * fast_tanh_f32(s3 * sc_inv);
            } else {
                s0 *= sm_scale_l2;
                s1 *= sm_scale_l2;
                s2 *= sm_scale_l2;
                s3 *= sm_scale_l2;
            }
            if (!is_full) {
                int qp0 = q0 + qo0;
                int qp1 = qp0 + 1;
                s0 = (static_cast<uint32_t>(qp0 - q_lo_hi) < q_span_hi) ? s0 : -1e30f;
                s1 = (static_cast<uint32_t>(qp1 - q_lo_hi) < q_span_hi) ? s1 : -1e30f;
                s2 = (static_cast<uint32_t>(qp0 - q_lo_lo) < q_span_lo) ? s2 : -1e30f;
                s3 = (static_cast<uint32_t>(qp1 - q_lo_lo) < q_span_lo) ? s3 : -1e30f;
            }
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
    return !__all_sync(0xffffffffu, (tmax_p + log2_ratio) < -13.0f);
}

static __device__ __forceinline__ void mla192_dkv_quant_pt_bf16(
    const float (&st_acc)[4][8], float log2_ratio,
    uint32_t sld_base, int q_row_base, float inv_cl2, bool has_sc,
    uint32_t spt_base_h, uint32_t spt_base_l,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfp_reg,
    int lt, int t0
) {
    uint32_t sf_acc = 0u;
    pa0 = 0u;
    pa1 = 0u;
    pa2 = 0u;
    pa3 = 0u;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int w0 = blk * 2;
        int w1 = w0 + 1;
        float dh0 = st_acc[0][w0], dh1 = st_acc[1][w0], dh2 = st_acc[0][w1], dh3 = st_acc[1][w1];
        float dl0 = st_acc[2][w0], dl1 = st_acc[3][w0], dl2 = st_acc[2][w1], dl3 = st_acc[3][w1];
        float bm_h = attn_quad_max_f32(fmaxf(fmaxf(dh0, dh1), fmaxf(dh2, dh3))) + log2_ratio;
        float bm_l = attn_quad_max_f32(fmaxf(fmaxf(dl0, dl1), fmaxf(dl2, dl3))) + log2_ratio;
        float my_nego, my_p2;
        uint32_t my_sb;
        pow2_scale_p_fast((t0 == 0) ? bm_h : bm_l, -log2_ratio, my_nego, my_sb, my_p2);
        sf_acc |= (my_sb << (blk * 8));
        float peer_nego = __shfl_xor_sync(0xffffffffu, my_nego, 1);
        float peer_p2   = __shfl_xor_sync(0xffffffffu, my_p2,   1);
        float nego_h = (t0 == 0) ? my_nego : peer_nego;
        float nego_l = (t0 == 0) ? peer_nego : my_nego;
        float p2_h   = (t0 == 0) ? my_p2 : peer_p2;
        float p2_l   = (t0 == 0) ? peer_p2 : my_p2;

        float qh0 = fast_ex2_f32(dh0 + nego_h);
        float qh1 = fast_ex2_f32(dh1 + nego_h);
        float qh2 = fast_ex2_f32(dh2 + nego_h);
        float qh3 = fast_ex2_f32(dh3 + nego_h);
        float ql0 = fast_ex2_f32(dl0 + nego_l);
        float ql1 = fast_ex2_f32(dl1 + nego_l);
        float ql2 = fast_ex2_f32(dl2 + nego_l);
        float ql3 = fast_ex2_f32(dl3 + nego_l);
        uint16_t pkh = ptx_cvt_f32x4_to_e2m1x4_u16(qh0, qh1, qh2, qh3);
        uint16_t pkl = ptx_cvt_f32x4_to_e2m1x4_u16(ql0, ql1, ql2, ql3);
        if (blk == 0) {
            pa0 = pkh;
            pa1 = pkl;
        } else if (blk == 1) {
            pa0 |= (static_cast<uint32_t>(pkh) << 16);
            pa1 |= (static_cast<uint32_t>(pkl) << 16);
        } else if (blk == 2) {
            pa2 = pkh;
            pa3 = pkl;
        } else {
            pa2 |= (static_cast<uint32_t>(pkh) << 16);
            pa3 |= (static_cast<uint32_t>(pkl) << 16);
        }

        float sh0 = qh0 * p2_h, sh1 = qh1 * p2_h, sh2 = qh2 * p2_h, sh3 = qh3 * p2_h;
        float sl0 = ql0 * p2_l, sl1 = ql1 * p2_l, sl2 = ql2 * p2_l, sl3 = ql3 * p2_l;
        if (has_sc) {
            int q0a = q_row_base + w0 * 8;
            int q0b = q_row_base + w1 * 8;
            float l0a = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q0a * 8)));
            float l1a = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q0a + 1) * 8)));
            float l0b = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q0b * 8)));
            float l1b = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q0b + 1) * 8)));
            auto apply_c = [&](float& pv, float dv, float lv) {
                float th = fminf(fmaxf((dv + lv) * inv_cl2, -1.0f), 1.0f);
                pv *= (1.0f - th * th);
            };
            apply_c(sh0, dh0, l0a);
            apply_c(sh1, dh1, l1a);
            apply_c(sh2, dh2, l0b);
            apply_c(sh3, dh3, l1b);
            apply_c(sl0, dl0, l0a);
            apply_c(sl1, dl1, l1a);
            apply_c(sl2, dl2, l0b);
            apply_c(sl3, dl3, l1b);
        }
        ptx_sts_u32(spt_base_h + static_cast<uint32_t>(w0 * 128), f32x2_to_bf16x2(sh0, sh1));
        ptx_sts_u32(spt_base_h + static_cast<uint32_t>(w1 * 128), f32x2_to_bf16x2(sh2, sh3));
        ptx_sts_u32(spt_base_l + static_cast<uint32_t>(w0 * 128), f32x2_to_bf16x2(sl0, sl1));
        ptx_sts_u32(spt_base_l + static_cast<uint32_t>(w1 * 128), f32x2_to_bf16x2(sl2, sl3));
    }
    pa0 = transpose_4x4_bytes_quad(pa0, lt);
    pa1 = transpose_4x4_bytes_quad(pa1, lt);
    pa2 = transpose_4x4_bytes_quad(pa2, lt);
    pa3 = transpose_4x4_bytes_quad(pa3, lt);
    sfp_reg = sf_acc;
}

static __device__ __forceinline__ void mla192_dkv_quant_dst_bf16(
    const float (&st_acc)[4][8], float sm_scale_pre, float sm_scale_pre_div6,
    uint32_t sld_base, int q_row_base, uint32_t spt_base_h, uint32_t spt_base_l,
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
        int q00 = q_row_base + w0 * 8;
        int q10 = q00 + 8;
        float D00 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q00 * 8 + 4)));
        float D01 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q00 + 1) * 8 + 4)));
        float D10 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>(q10 * 8 + 4)));
        float D11 = __uint_as_float(ptx_lds_u32(sld_base + static_cast<uint32_t>((q10 + 1) * 8 + 4)));

        float ph0, ph1, ph2, ph3, pl0, pl1, pl2, pl3;
        ptx_bf16x2_to_f32x2(ptx_lds_u32(spt_base_h + static_cast<uint32_t>(w0 * 128)), ph0, ph1);
        ptx_bf16x2_to_f32x2(ptx_lds_u32(spt_base_h + static_cast<uint32_t>(w1 * 128)), ph2, ph3);
        ptx_bf16x2_to_f32x2(ptx_lds_u32(spt_base_l + static_cast<uint32_t>(w0 * 128)), pl0, pl1);
        ptx_bf16x2_to_f32x2(ptx_lds_u32(spt_base_l + static_cast<uint32_t>(w1 * 128)), pl2, pl3);

        float dh0 = ph0 * (st_acc[0][w0] - D00);
        float dh1 = ph1 * (st_acc[1][w0] - D01);
        float dh2 = ph2 * (st_acc[0][w1] - D10);
        float dh3 = ph3 * (st_acc[1][w1] - D11);
        float dl0 = pl0 * (st_acc[2][w0] - D00);
        float dl1 = pl1 * (st_acc[3][w0] - D01);
        float dl2 = pl2 * (st_acc[2][w1] - D10);
        float dl3 = pl3 * (st_acc[3][w1] - D11);

        float am_h = attn_quad_max_f32(attn_amax4_f32(dh0, dh1, dh2, dh3));
        float am_l = attn_quad_max_f32(attn_amax4_f32(dl0, dl1, dl2, dl3));
        float my_inv = 0.0f;
        uint32_t my_sf = static_cast<uint32_t>(encode_ue4m3(((t0 == 0) ? am_h : am_l) * sm_scale_pre_div6, my_inv));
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
    da0 = transpose_4x4_bytes_quad(da0, lt);
    da1 = transpose_4x4_bytes_quad(da1, lt);
    da2 = transpose_4x4_bytes_quad(da2, lt);
    da3 = transpose_4x4_bytes_quad(da3, lt);
    sfds_reg = sf_acc;
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_bwd_dkv_mla192(
    const uint8_t* __restrict__ K_fp4,   const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ K_fp8,   const uint8_t* __restrict__ SFK8,
    const uint8_t* __restrict__ V_fp4,   const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ Q_fp4,   const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ Q_fp8,   const uint8_t* __restrict__ SFQ8,
    const uint8_t* __restrict__ dO_fp4,  const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ QT_fp4,  const uint8_t* __restrict__ SFQT,
    const uint8_t* __restrict__ dOT_fp4, const uint8_t* __restrict__ SFdOT,
    const float2*  __restrict__ LD_ht,
    const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dK_out,    __nv_bfloat16* __restrict__ dV_out,
    int T, int T_pad, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BK = 128;
    constexpr int BQ = 64;
    constexpr int N_STG = 2;
    constexpr int N_COMP_W = 8;

    constexpr int SK_R_B = BK * 64;
    constexpr int SK8_R_B = BK * 64;
    constexpr int SV_R_B = BK * 64;
    constexpr int SFK_R_B = BK * 8;
    constexpr int SFK8_R_B = BK * 4;
    constexpr int SFV_R_B = BK * 8;
    constexpr int KV_TX_B = SK_R_B + SK8_R_B + SV_R_B + SFK_R_B + SFK8_R_B + SFV_R_B; // 27,136 B

    constexpr int SQ_STG = BQ * 64;
    constexpr int SQ8_STG = BQ * 64;
    constexpr int SDO_STG = BQ * 64;
    constexpr int SQT_STG = 192 * 32;
    constexpr int SDOT_STG = 128 * 32;
    constexpr int SFQ_STG = BQ * 8;
    constexpr int SFQ8_STG = BQ * 4;
    constexpr int SFDO_STG = BQ * 8;
    constexpr int SFQT_STG = 192 * 4;
    constexpr int SFDOT_STG = 128 * 4;
    constexpr int SLD_STG = BQ * 8;
    constexpr int Q_TX_B = SQ_STG + SQ8_STG + SDO_STG + SQT_STG + SDOT_STG
                         + SFQ_STG + SFQ8_STG + SFDO_STG + SFQT_STG + SFDOT_STG + SLD_STG; // 25,600 B

    constexpr int OFF_SK_R = 0;
    constexpr int OFF_SK8_R = OFF_SK_R + SK_R_B;
    constexpr int OFF_SV_R = OFF_SK8_R + SK8_R_B;
    constexpr int OFF_SFK_R = OFF_SV_R + SV_R_B;
    constexpr int OFF_SFK8_R = OFF_SFK_R + SFK_R_B;
    constexpr int OFF_SFV_R = OFF_SFK8_R + SFK8_R_B;
    constexpr int OFF_SQ = OFF_SFV_R + SFV_R_B; // 27,136
    constexpr int OFF_SQ8 = OFF_SQ + N_STG * SQ_STG;
    constexpr int OFF_SDO = OFF_SQ8 + N_STG * SQ8_STG;
    constexpr int OFF_SQT = OFF_SDO + N_STG * SDO_STG;
    constexpr int OFF_SDOT = OFF_SQT + N_STG * SQT_STG;
    constexpr int OFF_SFQ = OFF_SDOT + N_STG * SDOT_STG;
    constexpr int OFF_SFQ8 = OFF_SFQ + N_STG * SFQ_STG;
    constexpr int OFF_SFDO = OFF_SFQ8 + N_STG * SFQ8_STG;
    constexpr int OFF_SFQT = OFF_SFDO + N_STG * SFDO_STG;
    constexpr int OFF_SFDOT = OFF_SFQT + N_STG * SFQT_STG;
    constexpr int OFF_SLD = OFF_SFDOT + N_STG * SFDOT_STG;
    constexpr int OFF_SPT = OFF_SLD + N_STG * SLD_STG; // 78,336
    constexpr int OFF_MBAR = OFF_SPT + N_COMP_W * 16 * 32 * 4; // 94,720
    constexpr uint32_t OFF_STG_META = static_cast<uint32_t>(OFF_MBAR + 48); // 94,768 (32 B: [0..5]=stage, [6]=H_grp|G)
    constexpr uint32_t OFF_PROD = OFF_STG_META + 32u; // 94,800 (32 B producer scratch -> <=24 regs!)
    constexpr uint32_t OFF_CLC = static_cast<uint32_t>((OFF_PROD + 32u + 15u) & ~15u); // 94,832 -> +128 = 94,960 B
    static_assert(OFF_CLC + ATTN_CLC_SMEM_BYTES <= 101376, "MLA192 dKV SMEM exceeded");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid == 0) {
        int n_qt64_0 = (T + BQ - 1) >> 6;
        int n_kt_0 = (T + BK - 1) >> 7;
        uint32_t g0 = static_cast<uint32_t>(H_q) / static_cast<uint32_t>(H_k);
        uint32_t h_grp0 = static_cast<uint32_t>(
            nvfp4_calc_l2_hgrp<BK, BQ, Q_TX_B, true>(n_qt64_0, n_kt_0, H_k, static_cast<int>(g0), causal, window_size)
        );
        reinterpret_cast<uint32_t*>(smem_raw + OFF_STG_META)[6] = (g0 << 16) | (h_grp0 & 0xFFFFu);
    }
    nvfp4_init_stage_mbars<N_STG>(sbase, static_cast<uint32_t>(OFF_MBAR), OFF_CLC, N_COMP_W, tid);

    if (wid >= N_COMP_W) {
        ptx_setmaxnreg_dec<24>();
        if (wid == N_COMP_W) {
            // sP[0]=packed(p_st:1 | p_epar:1 | kv_used:1 | kv_dpar:1 | pdl_done:1 | p_filled:2), sP[5..7]=CLC
            if (ptx_elect_sync()) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    ptx_sts_u32(sbase + OFF_PROD + static_cast<uint32_t>(i * 4), 0u);
                }
                attn_clc_producer_start(
                    sbase + OFF_CLC, reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u), static_cast<int>(blockIdx.x)
                );
            }
            ptx_bar_warp_sync();
            int w = static_cast<int>(blockIdx.x);
            while (w >= 0) {
                int kt, hk, qt_start, n_qt_act, total_steps, single_doc, ds0, de0;
                uint32_t hg_g = ptx_lds_u32(sbase + OFF_STG_META + 24u);
                int G_p = static_cast<int>(hg_g >> 16);
                {
                    int n_qt64 = (T + BQ - 1) >> 6;
                    int n_kt = (T + BK - 1) >> 7;
                    nvfp4_decode_dkv_tile_l2_hgrp<BK, BQ>(
                        w, static_cast<int>(hg_g & 0xFFFFu), n_qt64, n_kt, H_k, G_p, T,
                        causal, window_size, doc_start, doc_end,
                        kt, hk, qt_start, n_qt_act, total_steps, single_doc, ds0, de0
                    );
                }
                if (total_steps > 0) {
                    // Resident K/K8/V TMA runs BEFORE ptx_pdl_wait() so it overlaps with bwd_dq tail!
                    if (ptx_elect_sync()) {
                        uint32_t st = ptx_lds_u32(sbase + OFF_PROD);
                        if (st & 4u) {
                            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, (st >> 3) & 1u);
                            st ^= 8u;
                        }
                        ptx_sts_u32(sbase + OFF_PROD, st | 4u);
                        int n_kt = (T + BK - 1) >> 7;
                        uint64_t pol = ptx_createpolicy_l2_evict_first();
                        int64_t kvid = static_cast<int64_t>(hk) * n_kt + kt;
                        uint32_t mb0 = sbase + OFF_MBAR;
                        ptx_mbar_arrive_expect_tx_release_cta(mb0, KV_TX_B);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK_R,   K_fp4 + kvid * SK_R_B,   SK_R_B,   mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK8_R,  K_fp8 + kvid * SK8_R_B,  SK8_R_B,  mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SV_R,   V_fp4 + kvid * SV_R_B,   SV_R_B,   mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFK_R,  SFK   + kvid * SFK_R_B,  SFK_R_B,  mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFK8_R, SFK8  + kvid * SFK8_R_B, SFK8_R_B, mb0, pol);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFV_R,  SFV   + kvid * SFV_R_B,  SFV_R_B,  mb0, pol);
                    }
                    ptx_bar_warp_sync();
                    if ((ptx_lds_u32(sbase + OFF_PROD) & 16u) == 0u) {
                        ptx_pdl_wait();
                        if (ptx_elect_sync()) {
                            ptx_sts_u32(sbase + OFF_PROD, ptx_lds_u32(sbase + OFF_PROD) | 16u);
                        }
                        ptx_bar_warp_sync();
                    }
                    int k0_p = kt * BK;
                    int qt_end = qt_start + n_qt_act;
                    int n_qt128 = (T + 127) >> 7;
                    int gi = 0;
                    int local_q = 0;
                    for (int step = 0; step < total_steps; ++step) {
                        int qt64 = qt_end - 1 - local_q;
                        int hq = hk * G_p + gi;
                        if (++local_q == n_qt_act) {
                            local_q = 0;
                            ++gi;
                        }
                        if (ptx_elect_sync()) {
                            uint32_t st = ptx_lds_u32(sbase + OFF_PROD);
                            uint32_t p_st = st & 1u;
                            uint32_t p_epar = (st >> 1) & 1u;
                            uint32_t p_filled = (st >> 5) & 3u;
                            if (p_filled >= N_STG) {
                                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + (4u + p_st) * 8u, p_epar);
                            }
                            int64_t qid128 = static_cast<int64_t>(hq) * n_qt128 + (qt64 >> 1);
                            uint32_t eb = static_cast<uint32_t>(do_exp_tile[qid128]);
                            uint32_t mb_f = sbase + OFF_MBAR + (2u + p_st) * 8u;
                            ptx_sts_u32(sbase + OFF_STG_META + (4u + p_st) * 4u, eb);
                            if (eb != 0u) {
                                int q0_p = qt64 * BQ;
                                int q1_p = q0_p + BQ;
                                uint32_t full_p = ((single_doc != 0) && (q0_p >= ds0) && (q1_p <= de0)
                                                && (q1_p <= T) && (k0_p + BK <= T)
                                                && (!causal || q0_p >= (k0_p + BK - 1))
                                                && (window_size <= 0 || ((q1_p - 1) - window_size + 1) <= k0_p))
                                                ? 1u : 0u;
                                ptx_sts_u32(sbase + OFF_STG_META + p_st * 4u, static_cast<uint32_t>(qt64));
                                ptx_sts_u32(sbase + OFF_STG_META + (2u + p_st) * 4u, full_p);
                                int64_t qhalf = qid128 * 2 + (qt64 & 1);
                                uint64_t pol = ptx_createpolicy_l2_evict_last();
                                ptx_mbar_arrive_expect_tx_release_cta(mb_f, Q_TX_B);
                                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ    + p_st * SQ_STG,    Q_fp4   + qhalf * SQ_STG,    SQ_STG,    mb_f, pol);
                                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ8   + p_st * SQ8_STG,   Q_fp8   + qhalf * SQ8_STG,   SQ8_STG,   mb_f, pol);
                                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SDO   + p_st * SDO_STG,   dO_fp4  + qhalf * SDO_STG,   SDO_STG,   mb_f, pol);
                                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQT   + p_st * SQT_STG,   QT_fp4  + qhalf * SQT_STG,   SQT_STG,   mb_f, pol);
                                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SDOT  + p_st * SDOT_STG,  dOT_fp4 + qhalf * SDOT_STG,  SDOT_STG,  mb_f, pol);
                                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFQ   + p_st * SFQ_STG,   SFQ     + qhalf * SFQ_STG,   SFQ_STG,   mb_f, pol);
                                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFQ8  + p_st * SFQ8_STG,  SFQ8    + qhalf * SFQ8_STG,  SFQ8_STG,  mb_f, pol);
                                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFDO  + p_st * SFDO_STG,  SFdO    + qhalf * SFDO_STG,  SFDO_STG,  mb_f, pol);
                                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFQT  + p_st * SFQT_STG,  SFQT    + qhalf * SFQT_STG,  SFQT_STG,  mb_f, pol);
                                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFDOT + p_st * SFDOT_STG, SFdOT   + qhalf * SFDOT_STG, SFDOT_STG, mb_f, pol);
                                ptx_cp_async_bulk_g2s_oob_hint(
                                    sbase + OFF_SLD + p_st * SLD_STG,
                                    LD_ht + static_cast<int64_t>(hq) * T_pad + q0_p, SLD_STG, mb_f, pol
                                );
                            } else {
                                ptx_mbar_arrive_expect_tx_release_cta(mb_f, 0u);
                            }
                            if (p_st == 1u) {
                                p_st = 0u;
                                if (p_filled >= N_STG) p_epar ^= 1u;
                            } else {
                                p_st = 1u;
                            }
                            if (p_filled < N_STG) ++p_filled;
                            st = (st & 28u) | p_st | (p_epar << 1) | (p_filled << 5);
                            ptx_sts_u32(sbase + OFF_PROD, st);
                        }
                        ptx_bar_warp_sync();
                    }
                }
                w = nvfp4_prod_clc_next_sp(
                    sbase, OFF_CLC, reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u),
                    reinterpret_cast<uint32_t*>(smem_raw + OFF_PROD), 5, 6, 7
                );
            }
            ptx_pdl_launch_dependents();
        }
        return;
    }

    ptx_setmaxnreg_inc<240>();
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int n_qt64 = (T + BQ - 1) >> 6;
    int n_kt = (T + BK - 1) >> 7;
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int k_row_off = wid * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    uint32_t s_ep_warp = sbase + OFF_SPT + static_cast<uint32_t>(wid * 2048);
    uint32_t spt_base_h = s_ep_warp + static_cast<uint32_t>(lane * 4);
    uint32_t spt_base_l = spt_base_h + 8u * 128u;
    uint32_t k_s0 = sbase + OFF_SK_R + static_cast<uint32_t>(
        swz_fp8<64>(k_row_off + (lane & 15), ((lane >> 4) & 1) << 4)
    );
    uint32_t swz64_b = static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
    uint32_t swz32_b = static_cast<uint32_t>(swz_fp8<32>(b_lrow, b_lcol));
    uint32_t sf_r = static_cast<uint32_t>((k_row_off + g + 8 * t0) * 8);
    uint32_t sf_c = static_cast<uint32_t>((lt * 8 + g) * 4);

    bool has_sc = (softcap > 0.0f);
    float sm_scale_l2 = sm_scale * LOG2E_F;
    float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float cap_l2 = softcap * LOG2E_F;
    float inv_cl2 = has_sc ? attn_rcp_f32(cap_l2) : 0.0f;
    float sm_scale_pre = sm_scale * 128.0f;
    float sm_scale_pre_div6 = sm_scale_pre * (1.0f / 6.0f);

    int buf = 0;
    int c_par = 0;
    int kv_par = 0;
    int c_seq = 0;
    int w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);

    while (w >= 0) {
        int kt_cur, hk_cur, qt_s_, n_qa_, total_steps, sd_, ds_, de_;
        uint32_t hg_g = reinterpret_cast<const volatile uint32_t*>(smem_raw + OFF_STG_META)[6];
        nvfp4_decode_dkv_tile_l2_hgrp<BK, BQ>(
            w, static_cast<int>(hg_g & 0xFFFFu), n_qt64, n_kt, H_k, static_cast<int>(hg_g >> 16), T,
            causal, window_size, doc_start, doc_end,
            kt_cur, hk_cur, qt_s_, n_qa_, total_steps, sd_, ds_, de_
        );
        int rk_hi = kt_cur * BK + k_row_off + g;
        int rk_lo = rk_hi + 8;
        int q_lo_hi, q_lo_lo;
        uint32_t q_span_hi, q_span_lo;
        mla192_hoist_dkv_bounds(rk_hi, T, causal, window_size, sd_, ds_, de_, doc_start, doc_end, q_lo_hi, q_span_hi);
        mla192_hoist_dkv_bounds(rk_lo, T, causal, window_size, sd_, ds_, de_, doc_start, doc_end, q_lo_lo, q_span_lo);

        float dk_acc[4][24];
        float dv_acc[4][16];
        attn_zero_acc4<24>(dk_acc);
        attn_zero_acc4<16>(dv_acc);
        int e_max = 0;

        if (total_steps > 0) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(kv_par));
            kv_par ^= 1;

            for (int step = 0; step < total_steps; ++step) {
                ptx_mbar_wait_parity_acquire_cta(
                    sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u,
                    static_cast<uint32_t>(c_par)
                );
                int e_tile = static_cast<int>(ptx_lds_u32(sbase + OFF_STG_META + static_cast<uint32_t>((4 + buf) * 4)));
                if (e_tile > 0) {
                    bool is_full = (ptx_lds_u32(sbase + OFF_STG_META + static_cast<uint32_t>((2 + buf) * 4)) != 0u);
                    int q0 = static_cast<int>(ptx_lds_u32(sbase + OFF_STG_META + static_cast<uint32_t>(buf * 4))) * BQ;
                    bool step_live = is_full || nvfp4_kc_warp_live(false, q0, q_lo_hi, q_span_hi, q_lo_lo, q_span_lo);
                    if (step_live) {
                        float log2_ratio = nvfp4_bwd_dkv_rescale_pair<24, 16>(e_tile, e_max, dk_acc, dv_acc);
                        uint32_t stg_u = static_cast<uint32_t>(buf);
                        uint32_t sld_base = sbase + OFF_SLD + stg_u * SLD_STG;

                        float st_acc[4][8];
                        attn_zero_acc4<8>(st_acc);

                        // 1. S^T = K_fp4 @ Q_fp4^T + K_fp8 @ Q_fp8^T (double-buffered B LDSM!)
                        {
                            uint32_t sfkr = sbase + OFF_SFK_R + sf_r;
                            uint32_t q_stg = sbase + OFF_SQ + stg_u * SQ_STG + swz64_b;
                            uint32_t sfq_s = sbase + OFF_SFQ + stg_u * SFQ_STG + (sf_c << 1);
                            #pragma unroll 1
                            for (int dk = 0; dk < 2; ++dk) {
                                uint32_t k0r, k1r, k2r, k3r;
                                ptx_ldmatrix_x4_saddr(k0r, k1r, k2r, k3r, (dk == 0) ? k_s0 : (k_s0 ^ 32u));
                                uint32_t sfk_u = ptx_lds_u32(sfkr + static_cast<uint32_t>(dk * 4));
                                uint32_t sfq0 = ptx_lds_u32(sfq_s + static_cast<uint32_t>(dk * 4));
                                uint32_t sfq1 = ptx_lds_u32(sfq_s + static_cast<uint32_t>(32 * 8 + dk * 4));
                                uint32_t q_dk = (dk == 0) ? q_stg : (q_stg ^ 32u);
                                nvfp4_omma_wp4_db<64>(st_acc, k0r, k1r, k2r, k3r, sfk_u, q_dk, sfq0, sfq1);
                            }
                            uint32_t k8_s0 = k_s0 + static_cast<uint32_t>(OFF_SK8_R - OFF_SK_R);
                            uint32_t sfk8_u = ptx_lds_u32(sbase + OFF_SFK8_R + (sf_r >> 1));
                            uint32_t q8_stg = sbase + OFF_SQ8 + stg_u * SQ8_STG + swz64_b;
                            uint32_t sfq8_s = sbase + OFF_SFQ8 + stg_u * SFQ8_STG + sf_c;
                            uint32_t sfq8_0 = ptx_lds_u32(sfq8_s);
                            uint32_t sfq8_1 = ptx_lds_u32(sfq8_s + 32u * 4u);
                            uint32_t k0r, k1r, k2r, k3r;
                            ptx_ldmatrix_x4_saddr(k0r, k1r, k2r, k3r, k8_s0);
                            nvfp4_qmma_wp4_mla<0, true>(st_acc, k0r, k1r, k2r, k3r, sfk8_u, q8_stg, sfq8_0, sfq8_1);
                            ptx_ldmatrix_x4_saddr(k0r, k1r, k2r, k3r, k8_s0 ^ 32u);
                            nvfp4_qmma_wp4_mla<1, true>(st_acc, k0r, k1r, k2r, k3r, sfk8_u, q8_stg ^ 32u, sfq8_0, sfq8_1);
                        }

                        // 2. Softmax log-probs + dead-tile skip
                        bool active = mla192_dkv_scores_to_logp(
                            st_acc, sld_base, lt << 1, log2_ratio, is_full, q0,
                            q_lo_hi, q_span_hi, q_lo_lo, q_span_lo, sm_scale_l2, sc_inv, cap_l2, has_sc
                        );
                        if (active) {
                            // 3. Quantize P^T -> NVFP4 + stash scaled P^T (bf16x2) in barrier-free per-warp sPT
                            uint32_t pa0, pa1, pa2, pa3, sfp_reg;
                            mla192_dkv_quant_pt_bf16(
                                st_acc, log2_ratio, sld_base, lt << 1, inv_cl2, has_sc,
                                spt_base_h, spt_base_l, pa0, pa1, pa2, pa3, sfp_reg, lt, t0
                            );

                            // 4. dV += P^T @ dOT (D_v = 128 => 8 dp steps, db LDSM + db SF!)
                            uint32_t sdot_s = sbase + OFF_SDOT + stg_u * SDOT_STG + swz32_b;
                            uint32_t sfdot_s = sbase + OFF_SFDOT + stg_u * SFDOT_STG + sf_c;
                            nvfp4_omma_dp_loop_db_sf<8, 16, 16 * 32, 32 * 4, false>(
                                dv_acc, pa0, pa1, pa2, pa3, sfp_reg, sdot_s, sfdot_s
                            );

                            // 5. dP^T = V_fp4 @ dO_fp4^T (double-buffered B LDSM!)
                            attn_zero_acc4<8>(st_acc);
                            {
                                uint32_t v_s0 = k_s0 + static_cast<uint32_t>(OFF_SV_R - OFF_SK_R);
                                uint32_t sfv_rs = sbase + OFF_SFV_R + sf_r;
                                uint32_t do_stg = sbase + OFF_SDO + stg_u * SDO_STG + swz64_b;
                                uint32_t sfdo_s = sbase + OFF_SFDO + stg_u * SFDO_STG + (sf_c << 1);
                                #pragma unroll 1
                                for (int dv = 0; dv < 2; ++dv) {
                                    uint32_t v0r, v1r, v2r, v3r;
                                    ptx_ldmatrix_x4_saddr(v0r, v1r, v2r, v3r, (dv == 0) ? v_s0 : (v_s0 ^ 32u));
                                    uint32_t sfv_u = ptx_lds_u32(sfv_rs + static_cast<uint32_t>(dv * 4));
                                    uint32_t sfdo0 = ptx_lds_u32(sfdo_s + static_cast<uint32_t>(dv * 4));
                                    uint32_t sfdo1 = ptx_lds_u32(sfdo_s + static_cast<uint32_t>(32 * 8 + dv * 4));
                                    uint32_t do_dv = (dv == 0) ? do_stg : (do_stg ^ 32u);
                                    nvfp4_omma_wp4_db<64>(st_acc, v0r, v1r, v2r, v3r, sfv_u, do_dv, sfdo0, sfdo1);
                                }
                            }

                            // 6. Quantize dS^T -> NVFP4 (folded sm_scale_pre, t0-split encode_ue4m3, bf16x2 sPT)
                            mla192_dkv_quant_dst_bf16(
                                st_acc, sm_scale_pre, sm_scale_pre_div6, sld_base, lt << 1,
                                spt_base_h, spt_base_l, pa0, pa1, pa2, pa3, sfp_reg, lt, t0
                            );

                            // 7. dK += dS^T @ QT (D_k = 192 => 12 dp steps, db LDSM + db SF!)
                            uint32_t sqt_s = sbase + OFF_SQT + stg_u * SQT_STG + swz32_b;
                            uint32_t sfqt_s = sbase + OFF_SFQT + stg_u * SFQT_STG + sf_c;
                            nvfp4_omma_dp_loop_db_sf<12, 24, 16 * 32, 32 * 4, false>(
                                dk_acc, pa0, pa1, pa2, pa3, sfp_reg, sqt_s, sfqt_s
                            );
                        }
                    }
                }
                attn_release_smem(sbase + OFF_MBAR + static_cast<uint32_t>(4 + buf) * 8u);
                if (++buf == N_STG) {
                    buf = 0;
                    c_par ^= 1;
                }
            }
            attn_release_smem(sbase + OFF_MBAR + 8u);
        }

        float out_sc = ATTN_PRESCALE_INV * ((e_max > 0) ? __uint_as_float(static_cast<uint32_t>(e_max) << 23) : 0.0f);
        nvfp4_stsm_store_bf16_pair_256<24, true>(
            dK_out, dk_acc, out_sc, out_sc, s_ep_warp, kt_cur * BK + k_row_off, T, H_k, hk_cur, 0, D_k, lane
        );
        nvfp4_stsm_store_bf16_pair_256<16, true>(
            dV_out, dv_acc, out_sc, out_sc, s_ep_warp, kt_cur * BK + k_row_off, T, H_k, hk_cur, 0, D_v, lane
        );
        w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    }
}
