#pragma once
// Shared SM121A (Blackwell GB10) Gather-Sparse MXFP8 (QMMA.16832 / QMMA.SF.16832) helpers.
// Supports general decoupled MLA up to (DK_PAD=576, DV_PAD=512), conflict-free sPT/sdST,
// deferred EX2 + STSM(sPT) past cta_act, native p_bf16, and N_WARP_D in {1, 2, 4}.

#include "attention/gather/gather_epilogue.cuh"
#include "attention/gather/gather_fp8_qmma.cuh"

template <int D_PAD, int HM_ROWS>
__device__ __forceinline__ void gs_mxfp8_quant_head_row_to_smem(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ s_dst,
    float* __restrict__ s_sc,
    int q_tok, int H_q, int q_head_base, int h, int dst_row, int hm_len, int D_in, int lane
) {
    constexpr int N16 = D_PAD / 16;
    constexpr bool HAS_HI = (N16 > 32);
    u32x8 v0{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    u32x8 v1{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float am = 0.0f;
    if (h < hm_len) {
        const __nv_bfloat16* rp = src + (static_cast<int64_t>(q_tok) * H_q + q_head_base + h) * D_in;
        if (lane < N16) {
            int c0 = lane * 16;
            v0 = gs_load_bf16x16(rp + c0, c0, D_in);
            am = ptx_bf16x16_absmax_f32(v0);
        }
        if constexpr (HAS_HI) {
            if (lane < (N16 - 32)) {
                int c1 = (32 + lane) * 16;
                v1 = gs_load_bf16x16(rp + c1, c1, D_in);
                am = fmaxf(am, ptx_bf16x16_absmax_f32(v1));
            }
        }
    }
    float am_max = warp_reduce_amax_f32(am);
    uint32_t sb;
    float inv_s;
    ptx_hw_ue8m0_scale_fp8(am_max, sb, inv_s);
    uint32_t inv_bf2 = ptx_inv_ue8m0_to_bf16x2(sb, inv_s == 0.0f);
    if (lane < N16) {
        uint4 q4 = (h < hm_len)
            ? ptx_cvt_bf16x16_scaled_to_e4m3x16(v0, inv_bf2)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(s_dst + swz_strip64(dst_row, lane * 16, HM_ROWS)) = q4;
    }
    if constexpr (HAS_HI) {
        if (lane < (N16 - 32)) {
            uint4 q4 = (h < hm_len)
                ? ptx_cvt_bf16x16_scaled_to_e4m3x16(v1, inv_bf2)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(s_dst + swz_strip64(dst_row, (32 + lane) * 16, HM_ROWS)) = q4;
        }
    }
    if (lane == 0) {
        s_sc[h] = (h < hm_len && inv_s != 0.0f) ? __uint_as_float(sb << 23) : 0.0f;
    }
}

template <int D_PAD, int HM, int NWARP>
__device__ __forceinline__ void gs_mxfp8_quant_heads_to_smem(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ s_dst,
    float* __restrict__ s_sc,
    int q_tok, int H_q, int q_head_base, int hm_len, int D_in, int wid, int lane
) {
    for (int h = wid; h < HM; h += NWARP) {
        gs_mxfp8_quant_head_row_to_smem<D_PAD, HM>(
            src, s_dst, s_sc, q_tok, H_q, q_head_base, h, h, hm_len, D_in, lane
        );
    }
}

// Fused dO FP8 quantizer + Delta = dot(dO, O) + LSE load + d_sink reduction (0 extra SMEM!).
template <int D_PAD, int HM, int NWARP>
__device__ __forceinline__ void gs_mxfp8_quant_do_delta_dsink(
    const __nv_bfloat16* __restrict__ dO,
    const __nv_bfloat16* __restrict__ O_fwd,
    const float* __restrict__ LSE_log2,
    const __nv_bfloat16* __restrict__ sink,
    float* __restrict__ d_sink_f32,
    uint8_t* __restrict__ s_dst,
    float* __restrict__ s_sc,
    float* __restrict__ sL,
    float* __restrict__ sD,
    int q_tok, int H_q, int q_head_base, int hm_len, int D_in, int wid, int lane
) {
    constexpr int N16 = D_PAD / 16;
    static_assert(N16 <= 32, "DV_PAD <= 512 required for single-warp dO quant+delta");
    constexpr int SH_START = (N16 > 16) ? 16 : ((N16 > 8) ? 8 : ((N16 > 4) ? 4 : 2));
    bool has_sink = (sink != nullptr && d_sink_f32 != nullptr);
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();
    for (int h = wid; h < HM; h += NWARP) {
        u32x8 v{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        float am = 0.0f;
        float dot = 0.0f;
        if (h < hm_len && lane < N16) {
            int c0 = lane * 16;
            int64_t off = (static_cast<int64_t>(q_tok) * H_q + q_head_base + h) * D_in + c0;
            v = gs_load_bf16x16(dO + off, c0, D_in);
            u32x8 ov = gs_load_bf16x16(O_fwd + off, c0, D_in);
            am = ptx_bf16x16_absmax_f32(v);
            dot = ptx_bf16x2_dot_acc_f32(v.x0, ov.x0, dot);
            dot = ptx_bf16x2_dot_acc_f32(v.x1, ov.x1, dot);
            dot = ptx_bf16x2_dot_acc_f32(v.x2, ov.x2, dot);
            dot = ptx_bf16x2_dot_acc_f32(v.x3, ov.x3, dot);
            dot = ptx_bf16x2_dot_acc_f32(v.x4, ov.x4, dot);
            dot = ptx_bf16x2_dot_acc_f32(v.x5, ov.x5, dot);
            dot = ptx_bf16x2_dot_acc_f32(v.x6, ov.x6, dot);
            dot = ptx_bf16x2_dot_acc_f32(v.x7, ov.x7, dot);
        }
        float am_max = warp_reduce_amax_f32(am);
        #pragma unroll
        for (int sh = SH_START; sh >= 1; sh >>= 1) {
            dot += __shfl_xor_sync(0xffffffffu, dot, sh);
        }
        uint32_t sb;
        float inv_s;
        ptx_hw_ue8m0_scale_fp8(am_max, sb, inv_s);
        uint32_t inv_bf2 = ptx_inv_ue8m0_to_bf16x2(sb, inv_s == 0.0f);
        if (lane < N16) {
            uint4 q4 = (h < hm_len)
                ? ptx_cvt_bf16x16_scaled_to_e4m3x16(v, inv_bf2)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(s_dst + swz_strip64(h, lane * 16, HM)) = q4;
        }
        if (lane == 0) {
            s_sc[h] = (h < hm_len && inv_s != 0.0f) ? __uint_as_float(sb << 23) : 0.0f;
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

template <int HM, int BK, int MAX_K32>
__device__ __forceinline__ void gs_mxfp8_qmma_qk_smem_dyn(
    float (&acc)[4][4],
    uint32_t sA_saddr, uint32_t sB_saddr,
    int w_h0, int w_hlen, int wk, int d_w0, int n_k32, int lane
) {
    if (w_hlen <= 0) {
        return;
    }
    int a_lr = lane & 15;
    int a_lc = ((lane >> 4) & 1) << 4;
    int b_lr = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lc = ((lane >> 3) & 1) << 4;
    int b_r0 = wk * 32 + b_lr;
    #pragma unroll
    for (int dk = 0; dk < MAX_K32; ++dk) {
        if (dk < n_k32) {
            int d = d_w0 + dk * 32;
            uint32_t a0, a1, a2, a3, b0, b1, b2, b3, b4, b5, b6, b7;
            ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, sA_saddr + swz_strip64(w_h0 + a_lr, d + a_lc, HM));
            ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, sB_saddr + swz_strip64(b_r0,      d + b_lc, BK));
            ptx_ldmatrix_x4_saddr(b4, b5, b6, b7, sB_saddr + swz_strip64(b_r0 + 16, d + b_lc, BK));
            ptx_qmma_16832(acc[0][0], acc[1][0], acc[2][0], acc[3][0], a0, a1, a2, a3, b0, b1);
            ptx_qmma_16832(acc[0][1], acc[1][1], acc[2][1], acc[3][1], a0, a1, a2, a3, b2, b3);
            ptx_qmma_16832(acc[0][2], acc[1][2], acc[2][2], acc[3][2], a0, a1, a2, a3, b4, b5);
            ptx_qmma_16832(acc[0][3], acc[1][3], acc[2][3], acc[3][3], a0, a1, a2, a3, b6, b7);
        }
    }
}

template <int BK, int MAX_K32>
__device__ __forceinline__ void gs_mxfp8_qmma_qreg_sk(
    float (&acc)[4][4],
    const uint32_t (&q_reg)[MAX_K32][4],
    uint32_t sK_saddr, int d_w0, int n_k32, int w_hlen, int lane
) {
    if (w_hlen <= 0) {
        return;
    }
    int b_lr = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lc = ((lane >> 3) & 1) << 4;
    #pragma unroll
    for (int dk = 0; dk < MAX_K32; ++dk) {
        if (dk < n_k32) {
            uint32_t b0, b1, b2, b3, b4, b5, b6, b7;
            ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, sK_saddr + swz_strip64(b_lr,      d_w0 + dk * 32 + b_lc, BK));
            ptx_ldmatrix_x4_saddr(b4, b5, b6, b7, sK_saddr + swz_strip64(b_lr + 16, d_w0 + dk * 32 + b_lc, BK));
            ptx_qmma_16832(acc[0][0], acc[1][0], acc[2][0], acc[3][0], q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3], b0, b1);
            ptx_qmma_16832(acc[0][1], acc[1][1], acc[2][1], acc[3][1], q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3], b2, b3);
            ptx_qmma_16832(acc[0][2], acc[1][2], acc[2][2], acc[3][2], q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3], b4, b5);
            ptx_qmma_16832(acc[0][3], acc[1][3], acc[2][3], acc[3][3], q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3], b6, b7);
        }
    }
}

template <int DV_NT2, int BK>
__device__ __forceinline__ void gs_mxfp8_fwd_pv_step(
    float (&o_acc)[4][DV_NT2 * 2],
    const float (&s_acc)[4][4],
    const float* __restrict__ sScV_slot,
    uint32_t sV_saddr,
    float& l_hi, float& l_lo,
    float m_hi, float m_lo,
    int wk, int dv_w0, int w_hlen, int lane
) {
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    bool vh = (g < w_hlen && m_hi > -1e20f);
    bool vl = (g + 8 < w_hlen && m_lo > -1e20f);
    float ph[8];
    float pl[8];
    float sh = 0.0f;
    float sl = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int kc0 = wk * 32 + j * 8 + (lt << 1);
        float sv0 = sScV_slot[kc0];
        float sv1 = sScV_slot[kc0 + 1];
        float p0 = (vh && s_acc[0][j] > -1e20f) ? fast_ex2_f32(s_acc[0][j] - m_hi) : 0.0f;
        float p1 = (vh && s_acc[1][j] > -1e20f) ? fast_ex2_f32(s_acc[1][j] - m_hi) : 0.0f;
        float p2 = (vl && s_acc[2][j] > -1e20f) ? fast_ex2_f32(s_acc[2][j] - m_lo) : 0.0f;
        float p3 = (vl && s_acc[3][j] > -1e20f) ? fast_ex2_f32(s_acc[3][j] - m_lo) : 0.0f;
        sh += p0 + p1;
        sl += p2 + p3;
        ph[2 * j]     = p0 * sv0;
        ph[2 * j + 1] = p1 * sv1;
        pl[2 * j]     = p2 * sv0;
        pl[2 * j + 1] = p3 * sv1;
    }
    l_hi += attn_quad_sum_f32(sh);
    l_lo += attn_quad_sum_f32(sl);

    uint32_t pa0, pa1, pa2, pa3, sfp;
    gs_quant_f32_row8_to_fp8_frag(ph, pl, lane, t0, pa0, pa1, pa2, pa3, sfp);
    gs_qmma_acc_from_fp8_smem<DV_NT2, BK>(
        o_acc, sV_saddr, wk * 32 + lane, dv_w0, pa0, pa1, pa2, pa3, sfp
    );
}

// Fused Bwd score + EX2 + native p_bf16 + conflict-free STSM(sPT) overlapped with sV cp.async!
// Hoists !has_softcap outside the wn loop so NVCC never emits predicated MUFU.TANH on softcap==0.
template <int HM, int BK>
__device__ __forceinline__ void gs_mxfp8_bwd_score_and_pt(
    const float (&s_acc)[4][4],
    const int32_t* __restrict__ sIdx_slot,
    const float* __restrict__ sScK_slot,
    uint32_t sPT_saddr,
    uint32_t (&p_bf16)[2][4],
    float& tmax_hi, float& tmax_lo,
    float sc_q_hi_log2, float sc_q_lo_log2,
    float sc_q_hi_cap, float sc_q_lo_cap,
    float sc_o_hi, float sc_o_lo,
    float L_hi, float L_lo,
    bool has_softcap, float softcap_log2,
    int wk, int st_r0, int st_c, int w_hlen, int lane, bool write_smem
) {
    int g = lane >> 2;
    int lt = lane & 3;
    bool vh = (g < w_hlen && L_hi > -1e20f);
    bool vl = (g + 8 < w_hlen && L_lo > -1e20f);
    tmax_hi = -1e30f;
    tmax_lo = -1e30f;
    if (!has_softcap) {
        #pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            uint32_t pa[4];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int wn = k16 * 2 + sub;
                int kc0 = wk * 32 + wn * 8 + (lt << 1);
                bool v0 = (sIdx_slot[kc0] >= 0);
                bool v1 = (sIdx_slot[kc0 + 1] >= 0);
                float sk0 = sScK_slot[kc0];
                float sk1 = sScK_slot[kc0 + 1];
                float s0 = v0 ? (s_acc[0][wn] * (sc_q_hi_log2 * sk0)) : -1e30f;
                float s1 = v1 ? (s_acc[1][wn] * (sc_q_hi_log2 * sk1)) : -1e30f;
                float s2 = v0 ? (s_acc[2][wn] * (sc_q_lo_log2 * sk0)) : -1e30f;
                float s3 = v1 ? (s_acc[3][wn] * (sc_q_lo_log2 * sk1)) : -1e30f;
                tmax_hi = fmaxf(tmax_hi, fmaxf(s0, s1));
                tmax_lo = fmaxf(tmax_lo, fmaxf(s2, s3));
                float p0 = (vh && v0) ? fast_ex2_f32(s0 - L_hi) : 0.0f;
                float p1 = (vh && v1) ? fast_ex2_f32(s1 - L_hi) : 0.0f;
                float p2 = (vl && v0) ? fast_ex2_f32(s2 - L_lo) : 0.0f;
                float p3 = (vl && v1) ? fast_ex2_f32(s3 - L_lo) : 0.0f;
                pa[sub * 2 + 0] = f32x2_to_bf16x2(p0 * sc_o_hi, p1 * sc_o_hi);
                pa[sub * 2 + 1] = f32x2_to_bf16x2(p2 * sc_o_lo, p3 * sc_o_lo);
                p_bf16[0][wn] = f32x2_to_bf16x2(p0, p1);
                p_bf16[1][wn] = f32x2_to_bf16x2(p2, p3);
            }
            if (write_smem) {
                uint32_t pt_off = static_cast<uint32_t>(gs_swz_bf16_pt<HM, BK>(st_r0 + k16 * 16, st_c) * 2);
                ptx_stmatrix_x4_trans_saddr(sPT_saddr + pt_off, pa[0], pa[1], pa[2], pa[3]);
            }
        }
    } else {
        ptx_bar_warp_sync();
        #pragma unroll
        for (int k16 = 0; k16 < 2; ++k16) {
            uint32_t pa[4];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int wn = k16 * 2 + sub;
                int kc0 = wk * 32 + wn * 8 + (lt << 1);
                bool v0 = (sIdx_slot[kc0] >= 0);
                bool v1 = (sIdx_slot[kc0 + 1] >= 0);
                float sk0 = sScK_slot[kc0];
                float sk1 = sScK_slot[kc0 + 1];
                float cd0, cd1, cd2, cd3;
                float r0 = gs_softcap_tanh_log2_deriv(s_acc[0][wn] * (sc_q_hi_cap * sk0), softcap_log2, cd0);
                float r1 = gs_softcap_tanh_log2_deriv(s_acc[1][wn] * (sc_q_hi_cap * sk1), softcap_log2, cd1);
                float r2 = gs_softcap_tanh_log2_deriv(s_acc[2][wn] * (sc_q_lo_cap * sk0), softcap_log2, cd2);
                float r3 = gs_softcap_tanh_log2_deriv(s_acc[3][wn] * (sc_q_lo_cap * sk1), softcap_log2, cd3);
                float s0 = v0 ? r0 : -1e30f;
                float s1 = v1 ? r1 : -1e30f;
                float s2 = v0 ? r2 : -1e30f;
                float s3 = v1 ? r3 : -1e30f;
                tmax_hi = fmaxf(tmax_hi, fmaxf(s0, s1));
                tmax_lo = fmaxf(tmax_lo, fmaxf(s2, s3));
                float p0 = (vh && v0) ? fast_ex2_f32(s0 - L_hi) : 0.0f;
                float p1 = (vh && v1) ? fast_ex2_f32(s1 - L_hi) : 0.0f;
                float p2 = (vl && v0) ? fast_ex2_f32(s2 - L_lo) : 0.0f;
                float p3 = (vl && v1) ? fast_ex2_f32(s3 - L_lo) : 0.0f;
                pa[sub * 2 + 0] = f32x2_to_bf16x2(p0 * sc_o_hi, p1 * sc_o_hi);
                pa[sub * 2 + 1] = f32x2_to_bf16x2(p2 * sc_o_lo, p3 * sc_o_lo);
                p_bf16[0][wn] = f32x2_to_bf16x2(p0 * cd0, p1 * cd1);
                p_bf16[1][wn] = f32x2_to_bf16x2(p2 * cd2, p3 * cd3);
            }
            if (write_smem) {
                uint32_t pt_off = static_cast<uint32_t>(gs_swz_bf16_pt<HM, BK>(st_r0 + k16 * 16, st_c) * 2);
                ptx_stmatrix_x4_trans_saddr(sPT_saddr + pt_off, pa[0], pa[1], pa[2], pa[3]);
            }
        }
    }
    gs_quad_max_clamped(tmax_hi, tmax_lo, g, w_hlen);
}

template <int HM, int BK, int MAX_DQ_NT2>
__device__ __forceinline__ void gs_mxfp8_bwd_ds_dq_block(
    float (&dq_acc)[4][MAX_DQ_NT2 * 2],
    const float (&dp_acc)[4][4],
    const uint32_t (&p_bf16)[2][4],
    const float* __restrict__ sScK_slot,
    const float* __restrict__ sScV_slot,
    uint32_t sdST_saddr, uint32_t sK_saddr,
    float sc_q_hi, float sc_q_lo, float sc_o_hi, float sc_o_lo,
    float D_hi, float D_lo, float sm_scale,
    int wk, int dk_w0, int dq_nt2_lim, int st_r0, int st_c, int w_hlen, int lane, bool write_smem
) {
    int lt = lane & 3;
    int t0 = lane & 1;
    float dh[8];
    float dl[8];
    #pragma unroll
    for (int k16 = 0; k16 < 2; ++k16) {
        uint32_t da_bf[4];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int wn = k16 * 2 + sub;
            int kc0 = wk * 32 + wn * 8 + (lt << 1);
            float sv0 = sScV_slot[kc0];
            float sv1 = sScV_slot[kc0 + 1];
            float sk0 = sScK_slot[kc0];
            float sk1 = sScK_slot[kc0 + 1];
            float p0, p1, p2, p3;
            bf16x2_to_f32x2(p_bf16[0][wn], p0, p1);
            bf16x2_to_f32x2(p_bf16[1][wn], p2, p3);
            float ds0 = p0 * (dp_acc[0][wn] * (sc_o_hi * sv0) - D_hi) * sm_scale;
            float ds1 = p1 * (dp_acc[1][wn] * (sc_o_hi * sv1) - D_hi) * sm_scale;
            float ds2 = p2 * (dp_acc[2][wn] * (sc_o_lo * sv0) - D_lo) * sm_scale;
            float ds3 = p3 * (dp_acc[3][wn] * (sc_o_lo * sv1) - D_lo) * sm_scale;
            da_bf[sub * 2 + 0] = f32x2_to_bf16x2(ds0 * sc_q_hi, ds1 * sc_q_hi);
            da_bf[sub * 2 + 1] = f32x2_to_bf16x2(ds2 * sc_q_lo, ds3 * sc_q_lo);
            dh[wn * 2 + 0] = ds0 * sk0;
            dh[wn * 2 + 1] = ds1 * sk1;
            dl[wn * 2 + 0] = ds2 * sk0;
            dl[wn * 2 + 1] = ds3 * sk1;
        }
        if (write_smem) {
            uint32_t dst_off = static_cast<uint32_t>(gs_swz_bf16_pt<HM, BK>(st_r0 + k16 * 16, st_c) * 2);
            ptx_stmatrix_x4_trans_saddr(sdST_saddr + dst_off, da_bf[0], da_bf[1], da_bf[2], da_bf[3]);
        }
    }
    if (w_hlen > 0) {
        uint32_t da0, da1, da2, da3, sfds;
        gs_quant_f32_row8_to_fp8_frag(dh, dl, lane, t0, da0, da1, da2, da3, sfds);
        if (dq_nt2_lim == MAX_DQ_NT2) {
            gs_qmma_acc_from_fp8_smem<MAX_DQ_NT2, BK>(
                dq_acc, sK_saddr, wk * 32 + lane, dk_w0, da0, da1, da2, da3, sfds
            );
        } else {
            #pragma unroll
            for (int d2 = 0; d2 < MAX_DQ_NT2; ++d2) {
                if (d2 < dq_nt2_lim) {
                    uint32_t b0, b1, b2, b3;
                    ptx_ldmatrix_m16n16_x2_trans_b8_saddr(
                        b0, b1, b2, b3, sK_saddr + swz_strip64(wk * 32 + lane, dk_w0 + d2 * 16, BK)
                    );
                    int dn0 = d2 * 2;
                    qmma_sf_16832_bt<0, 0, 0, 0>(
                        dq_acc[0][dn0], dq_acc[1][dn0], dq_acc[2][dn0], dq_acc[3][dn0],
                        da0, da1, da2, da3, b0, b2, sfds, 0x7f7f7f7fu
                    );
                    qmma_sf_16832_bt<0, 0, 0, 0>(
                        dq_acc[0][dn0 + 1], dq_acc[1][dn0 + 1], dq_acc[2][dn0 + 1], dq_acc[3][dn0 + 1],
                        da0, da1, da2, da3, b1, b3, sfds, 0x7f7f7f7fu
                    );
                }
            }
        }
    }
}
