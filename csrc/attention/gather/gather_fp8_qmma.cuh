#pragma once
// Shared FP8 on-the-fly fragment quantization & QMMA.SF.16832 accumulator helpers
// used by both MXFP8 and NVFP4 Gather-Sparse forward/backward kernels.

#include "attention/gather/gather_common.cuh"

__device__ __forceinline__ void gs_quant_f32_row8_to_fp8_frag(
    const float (&rh)[8], const float (&rl)[8], int lane, int t0,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, uint32_t& sf
) {
    uint32_t sbh;
    uint32_t sbl;
    float inv_h;
    float inv_l;
    float am_h = attn_quad_max_f32(attn_amax8_f32(rh[0], rh[1], rh[2], rh[3], rh[4], rh[5], rh[6], rh[7]));
    float am_l = attn_quad_max_f32(attn_amax8_f32(rl[0], rl[1], rl[2], rl[3], rl[4], rl[5], rl[6], rl[7]));
    ptx_hw_ue8m0_scale_fp8(am_h, sbh, inv_h);
    ptx_hw_ue8m0_scale_fp8(am_l, sbl, inv_l);
    a0 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(rh[0] * inv_h, rh[1] * inv_h, rh[2] * inv_h, rh[3] * inv_h), lane);
    a1 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(rl[0] * inv_l, rl[1] * inv_l, rl[2] * inv_l, rl[3] * inv_l), lane);
    a2 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(rh[4] * inv_h, rh[5] * inv_h, rh[6] * inv_h, rh[7] * inv_h), lane);
    a3 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(rl[4] * inv_l, rl[5] * inv_l, rl[6] * inv_l, rl[7] * inv_l), lane);
    sf = (t0 == 0) ? sbh : sbl;
}

__device__ __forceinline__ void gs_quant_f32_row4_to_fp8_frag(
    const float (&rh)[4], const float (&rl)[4], int lane, int t0,
    uint32_t& a0, uint32_t& a1, uint32_t& sf
) {
    uint32_t sbh;
    uint32_t sbl;
    float inv_h;
    float inv_l;
    ptx_hw_ue8m0_scale_fp8(attn_quad_max_f32(attn_amax4_f32(rh[0], rh[1], rh[2], rh[3])), sbh, inv_h);
    ptx_hw_ue8m0_scale_fp8(attn_quad_max_f32(attn_amax4_f32(rl[0], rl[1], rl[2], rl[3])), sbl, inv_l);
    a0 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(rh[0] * inv_h, rh[1] * inv_h, rh[2] * inv_h, rh[3] * inv_h), lane);
    a1 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(rl[0] * inv_l, rl[1] * inv_l, rl[2] * inv_l, rl[3] * inv_l), lane);
    sf = (t0 == 0) ? sbh : sbl;
}

template <int HM, int BK_SWZ, bool CONFLICT_FREE_SWZ = false>
__device__ __forceinline__ void gs_quant_bf16_16x32_to_fp8(
    const __nv_bfloat16* s_mat, int k_row_base, int h_col_base, int lane,
    uint32_t& qa0, uint32_t& qa1, uint32_t& qa2, uint32_t& qa3, uint32_t& sf_out
) {
    int a_lr = lane & 15;
    int a16_lc = ((lane >> 4) & 1) * 8;
    int t0 = lane & 1;
    uint32_t a0, a1, a2, a3, a4, a5, a6, a7;
    int ka_r = k_row_base + a_lr;
    if constexpr (CONFLICT_FREE_SWZ) {
        ldmatrix_x4(a0, a1, a2, a3, s_mat + gs_swz_bf16_pt<HM, BK_SWZ>(ka_r, h_col_base + 0 + a16_lc));
        ldmatrix_x4(a4, a5, a6, a7, s_mat + gs_swz_bf16_pt<HM, BK_SWZ>(ka_r, h_col_base + 16 + a16_lc));
    } else if constexpr (HM <= 64) {
        ldmatrix_x4(a0, a1, a2, a3, s_mat + swz_idx<HM>(ka_r, h_col_base + 0 + a16_lc));
        ldmatrix_x4(a4, a5, a6, a7, s_mat + swz_idx<HM>(ka_r, h_col_base + 16 + a16_lc));
    } else {
        ldmatrix_x4(a0, a1, a2, a3, s_mat + swz_bf16_strip64(ka_r, h_col_base + 0 + a16_lc, BK_SWZ));
        ldmatrix_x4(a4, a5, a6, a7, s_mat + swz_bf16_strip64(ka_r, h_col_base + 16 + a16_lc, BK_SWZ));
    }
    uint32_t mh = ptx_bf16x2_absmax(ptx_bf16x2_absmax(a0, a2), ptx_bf16x2_absmax(a4, a6));
    uint32_t mh_lo = (mh & 0x7fffu) << 16;
    uint32_t mh_hi = mh & 0x7fff0000u;
    float am_h = attn_quad_max_f32(__uint_as_float(mh_lo > mh_hi ? mh_lo : mh_hi));
    uint32_t sbh;
    float inv_h;
    ptx_hw_ue8m0_scale_fp8(am_h, sbh, inv_h);
    uint32_t ih2 = ptx_inv_ue8m0_to_bf16x2(sbh, inv_h == 0.0f);
    qa0 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(a0, a2, ih2), lane);
    qa2 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(a4, a6, ih2), lane);

    uint32_t ml = ptx_bf16x2_absmax(ptx_bf16x2_absmax(a1, a3), ptx_bf16x2_absmax(a5, a7));
    uint32_t ml_lo = (ml & 0x7fffu) << 16;
    uint32_t ml_hi = ml & 0x7fff0000u;
    float am_l = attn_quad_max_f32(__uint_as_float(ml_lo > ml_hi ? ml_lo : ml_hi));
    uint32_t sbl;
    float inv_l;
    ptx_hw_ue8m0_scale_fp8(am_l, sbl, inv_l);
    uint32_t il2 = ptx_inv_ue8m0_to_bf16x2(sbl, inv_l == 0.0f);
    qa1 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(a1, a3, il2), lane);
    qa3 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(a5, a7, il2), lane);
    sf_out = (t0 == 0) ? sbh : sbl;
}

template <bool CONFLICT_FREE_SWZ = false>
__device__ __forceinline__ void gs_quant_bf16_16x16_to_fp8(
    const __nv_bfloat16* s_mat, int k_row_base, int lane,
    uint32_t& qa0, uint32_t& qa1, uint32_t& sf_out
) {
    int a_lr = lane & 15;
    int a16_lc = ((lane >> 4) & 1) * 8;
    int t0 = lane & 1;
    uint32_t a0, a1, a2, a3;
    int ka_r = k_row_base + a_lr;
    if constexpr (CONFLICT_FREE_SWZ) {
        ldmatrix_x4(a0, a1, a2, a3, s_mat + gs_swz_bf16_pt<16, 16>(ka_r, a16_lc));
    } else {
        ldmatrix_x4(a0, a1, a2, a3, s_mat + swz_idx<16>(ka_r, a16_lc));
    }
    uint32_t mh = ptx_bf16x2_absmax(a0, a2);
    uint32_t mh_lo = (mh & 0x7fffu) << 16;
    uint32_t mh_hi = mh & 0x7fff0000u;
    float am_h = attn_quad_max_f32(__uint_as_float(mh_lo > mh_hi ? mh_lo : mh_hi));
    uint32_t sbh;
    float inv_h;
    ptx_hw_ue8m0_scale_fp8(am_h, sbh, inv_h);
    uint32_t ih2 = ptx_inv_ue8m0_to_bf16x2(sbh, inv_h == 0.0f);
    qa0 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(a0, a2, ih2), lane);

    uint32_t ml = ptx_bf16x2_absmax(a1, a3);
    uint32_t ml_lo = (ml & 0x7fffu) << 16;
    uint32_t ml_hi = ml & 0x7fff0000u;
    float am_l = attn_quad_max_f32(__uint_as_float(ml_lo > ml_hi ? ml_lo : ml_hi));
    uint32_t sbl;
    float inv_l;
    ptx_hw_ue8m0_scale_fp8(am_l, sbl, inv_l);
    uint32_t il2 = ptx_inv_ue8m0_to_bf16x2(sbl, inv_l == 0.0f);
    qa1 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(a1, a3, il2), lane);
    sf_out = (t0 == 0) ? sbh : sbl;
}

template <int NT2, int ROWS_SWZ, bool K16_ONLY = false>
__device__ __forceinline__ void gs_qmma_acc_from_fp8_smem(
    float (&acc)[4][NT2 * 2],
    uint32_t smem_saddr_base,
    int row_idx, int col_base,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t sfa
) {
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
