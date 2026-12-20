#pragma once
// SM121A (Blackwell GB10) Wide & Absorbed-MLA NVFP4 Shared Primitives (DK_PAD <= 576, DV_PAD <= 512).
// - Supports decoupled 32-row-chunked strip64 + optional trailing 32B swz32 strip (320/384/448/512/576)
// - Shared across d512/{fwd*, bwd_dq, bwd_dk, bwd_dv} with zero code duplication

#include "attention/nvfp4/nvfp4_midwide.cuh"

template <int HALF_STRIDE_B, int STRIP_ROW_B>
__device__ __forceinline__ void nvfp4_omma_wp4_chunk32_sb(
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
        uint32_t addr = b_addr
            + static_cast<uint32_t>((wp >> 1) * HALF_STRIDE_B + (wp & 1) * (16 * STRIP_ROW_B));
        ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, addr);
        uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
        nvfp4_omma_wp_pair(acc, wp, a0, a1, a2, a3, b0, b1, b2, b3, sfa, sfb);
    }
}

template <int D_PAD>
__device__ __forceinline__ void nvfp4_wide_load_a_reg(
    uint32_t (&a_reg)[4][(D_PAD + 127) / 128],
    uint32_t (&sfa_reg)[(D_PAD + 127) / 128],
    uint32_t s_a_base, uint32_t s_sfa_base,
    int wm, int wd, int lane
) {
    constexpr int HALF_STRIDE_B = 16 * D_PAD;
    constexpr int SF_ROW_B = D_PAD >> 4;
    constexpr int N_ST64 = D_PAD >> 7;
    constexpr bool HAS_TAIL32 = ((D_PAD & 64) != 0);
    int g = lane >> 2;
    int t0 = lane & 1;
    int q_chunk = wm >> 1;
    int q_rc = (wm & 1) * 16;
    uint32_t a_s0 = s_a_base + static_cast<uint32_t>(
        q_chunk * HALF_STRIDE_B + swz_strip64(q_rc + (lane & 15), wd * 32 + (((lane >> 4) & 1) << 4), 32)
    );
    uint32_t sfa_s = s_sfa_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * SF_ROW_B + wd * 4);
    #pragma unroll
    for (int loc = 0; loc < N_ST64; ++loc) {
        ptx_ldmatrix_x4_saddr(
            a_reg[0][loc], a_reg[1][loc], a_reg[2][loc], a_reg[3][loc],
            a_s0 + static_cast<uint32_t>(loc * 2048)
        );
        sfa_reg[loc] = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 8));
    }
    if constexpr (HAS_TAIL32) {
        uint32_t t0r = 0u, t1r = 0u, t2r = 0u, t3r = 0u, tsfa = 0u;
        if (wd == 0) {
            uint32_t a_tail = s_a_base + static_cast<uint32_t>(
                q_chunk * HALF_STRIDE_B + N_ST64 * 2048
                + swz_fp8<32>(q_rc + (lane & 15), ((lane >> 4) & 1) << 4)
            );
            uint32_t sfa_tail = s_sfa_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * SF_ROW_B + N_ST64 * 8);
            ptx_ldmatrix_x4_saddr(t0r, t1r, t2r, t3r, a_tail);
            tsfa = ptx_lds_u32(sfa_tail);
        }
        a_reg[0][N_ST64] = t0r;
        a_reg[1][N_ST64] = t1r;
        a_reg[2][N_ST64] = t2r;
        a_reg[3][N_ST64] = t3r;
        sfa_reg[N_ST64] = tsfa;
    }
}

template <int D_PAD>
__device__ __forceinline__ void nvfp4_wide_gemm_areg_b_sb(
    float (&s_acc)[4][8],
    const uint32_t (&a_reg)[4][(D_PAD + 127) / 128],
    const uint32_t (&sfa_reg)[(D_PAD + 127) / 128],
    uint32_t s_b_base, uint32_t s_sfb_base,
    int wd, int lane
) {
    constexpr int HALF_STRIDE_B = 16 * D_PAD;
    constexpr int SF_ROW_B = D_PAD >> 4;
    constexpr int N_ST64 = D_PAD >> 7;
    constexpr bool HAS_TAIL32 = ((D_PAD & 64) != 0);
    int g = lane >> 2;
    int lt = lane & 3;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    uint32_t b_s0 = s_b_base + static_cast<uint32_t>(swz_strip64(b_lrow, wd * 32 + b_lcol, 32));
    uint32_t sfb_s = s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * SF_ROW_B + wd * 4);
    #pragma unroll
    for (int loc = 0; loc < N_ST64; ++loc) {
        uint32_t sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 8));
        uint32_t sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(32 * SF_ROW_B + loc * 8));
        nvfp4_omma_wp4_chunk32_sb<HALF_STRIDE_B, 64>(
            s_acc, a_reg[0][loc], a_reg[1][loc], a_reg[2][loc], a_reg[3][loc], sfa_reg[loc],
            b_s0 + static_cast<uint32_t>(loc * 2048), sfb0, sfb1
        );
    }
    if constexpr (HAS_TAIL32) {
        uint32_t b_tail = s_b_base + static_cast<uint32_t>(N_ST64 * 2048 + swz_fp8<32>(b_lrow, b_lcol));
        uint32_t sfb_t = s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * SF_ROW_B + N_ST64 * 8);
        uint32_t sfb0 = ptx_lds_u32(sfb_t);
        uint32_t sfb1 = ptx_lds_u32(sfb_t + static_cast<uint32_t>(32 * SF_ROW_B));
        nvfp4_omma_wp4_chunk32_sb<HALF_STRIDE_B, 32>(
            s_acc, a_reg[0][N_ST64], a_reg[1][N_ST64], a_reg[2][N_ST64], a_reg[3][N_ST64], sfa_reg[N_ST64],
            b_tail, sfb0, sfb1
        );
    }
}

template <int D_PAD, int K_KEEP>
__device__ __forceinline__ void nvfp4_wide_load_a_hybrid(
    uint32_t (&a_reg)[4][K_KEEP], uint32_t (&sfa_reg)[K_KEEP],
    uint32_t s_a_base, uint32_t s_sfa_base, uint32_t s_kst,
    int wid, int wm, int wd, int lane
) {
    constexpr int HALF_STRIDE_B = 16 * D_PAD;
    constexpr int SF_ROW_B = D_PAD >> 4;
    constexpr int N_ST64 = D_PAD >> 7;
    constexpr int STASH_N = N_ST64 - K_KEEP;
    constexpr int STASH_A_B = (8 * STASH_N + 4) * 512;
    int g = lane >> 2;
    int t0 = lane & 1;
    int q_chunk = wm >> 1;
    int q_rc = (wm & 1) * 16;
    uint32_t a_s0 = s_a_base + static_cast<uint32_t>(
        q_chunk * HALF_STRIDE_B + swz_strip64(q_rc + (lane & 15), wd * 32 + (((lane >> 4) & 1) << 4), 32)
    );
    uint32_t sfa_s = s_sfa_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * SF_ROW_B + wd * 4);
    #pragma unroll
    for (int loc = 0; loc < K_KEEP; ++loc) {
        ptx_ldmatrix_x4_saddr(
            a_reg[0][loc], a_reg[1][loc], a_reg[2][loc], a_reg[3][loc],
            a_s0 + static_cast<uint32_t>(loc * 2048)
        );
        sfa_reg[loc] = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 8));
    }
    #pragma unroll
    for (int loc = K_KEEP; loc < N_ST64; ++loc) {
        uint32_t r0, r1, r2, r3;
        ptx_ldmatrix_x4_saddr(r0, r1, r2, r3, a_s0 + static_cast<uint32_t>(loc * 2048));
        uint32_t sfu = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 8));
        int si = (loc - K_KEEP) * 8 + wid;
        ptx_sts_v4_u32(s_kst + static_cast<uint32_t>(si * 512 + lane * 16), r0, r1, r2, r3);
        ptx_sts_u32(s_kst + static_cast<uint32_t>(STASH_A_B + si * 128 + lane * 4), sfu);
    }
    if (wd == 0) {
        uint32_t a_tail = s_a_base + static_cast<uint32_t>(
            q_chunk * HALF_STRIDE_B + N_ST64 * 2048 + swz_fp8<32>(q_rc + (lane & 15), ((lane >> 4) & 1) << 4)
        );
        uint32_t sfa_t = s_sfa_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * SF_ROW_B + N_ST64 * 8);
        uint32_t r0, r1, r2, r3;
        ptx_ldmatrix_x4_saddr(r0, r1, r2, r3, a_tail);
        uint32_t sfu = ptx_lds_u32(sfa_t);
        int ti = 8 * STASH_N + wm;
        ptx_sts_v4_u32(s_kst + static_cast<uint32_t>(ti * 512 + lane * 16), r0, r1, r2, r3);
        ptx_sts_u32(s_kst + static_cast<uint32_t>(STASH_A_B + ti * 128 + lane * 4), sfu);
    }
}

template <int D_PAD, int K_KEEP>
__device__ __forceinline__ void nvfp4_wide_gemm_ahybrid_b_sb(
    float (&s_acc)[4][8],
    const uint32_t (&a_reg)[4][K_KEEP], const uint32_t (&sfa_reg)[K_KEEP],
    uint32_t s_kst, uint32_t s_b_base, uint32_t s_sfb_base,
    int wid, int wm, int wd, int lane
) {
    constexpr int HALF_STRIDE_B = 16 * D_PAD;
    constexpr int SF_ROW_B = D_PAD >> 4;
    constexpr int N_ST64 = D_PAD >> 7;
    constexpr int STASH_N = N_ST64 - K_KEEP;
    constexpr int STASH_A_B = (8 * STASH_N + 4) * 512;
    int g = lane >> 2;
    int lt = lane & 3;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    uint32_t b_s0 = s_b_base + static_cast<uint32_t>(swz_strip64(b_lrow, wd * 32 + b_lcol, 32));
    uint32_t sfb_s = s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * SF_ROW_B + wd * 4);
    #pragma unroll
    for (int loc = 0; loc < K_KEEP; ++loc) {
        uint32_t sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 8));
        uint32_t sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(32 * SF_ROW_B + loc * 8));
        nvfp4_omma_wp4_chunk32_sb<HALF_STRIDE_B, 64>(
            s_acc, a_reg[0][loc], a_reg[1][loc], a_reg[2][loc], a_reg[3][loc], sfa_reg[loc],
            b_s0 + static_cast<uint32_t>(loc * 2048), sfb0, sfb1
        );
    }
    #pragma unroll
    for (int loc = K_KEEP; loc < N_ST64; ++loc) {
        int si = (loc - K_KEEP) * 8 + wid;
        uint32_t r0, r1, r2, r3;
        ptx_lds_v4_u32(s_kst + static_cast<uint32_t>(si * 512 + lane * 16), r0, r1, r2, r3);
        uint32_t sfa = ptx_lds_u32(s_kst + static_cast<uint32_t>(STASH_A_B + si * 128 + lane * 4));
        uint32_t sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 8));
        uint32_t sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(32 * SF_ROW_B + loc * 8));
        nvfp4_omma_wp4_chunk32_sb<HALF_STRIDE_B, 64>(
            s_acc, r0, r1, r2, r3, sfa, b_s0 + static_cast<uint32_t>(loc * 2048), sfb0, sfb1
        );
    }
    if (wd == 0) {
        int ti = 8 * STASH_N + wm;
        uint32_t r0, r1, r2, r3;
        ptx_lds_v4_u32(s_kst + static_cast<uint32_t>(ti * 512 + lane * 16), r0, r1, r2, r3);
        uint32_t sfa = ptx_lds_u32(s_kst + static_cast<uint32_t>(STASH_A_B + ti * 128 + lane * 4));
        uint32_t b_tail = s_b_base + static_cast<uint32_t>(N_ST64 * 2048 + swz_fp8<32>(b_lrow, b_lcol));
        uint32_t sfb_t = s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * SF_ROW_B + N_ST64 * 8);
        uint32_t sfb0 = ptx_lds_u32(sfb_t);
        uint32_t sfb1 = ptx_lds_u32(sfb_t + static_cast<uint32_t>(32 * SF_ROW_B));
        nvfp4_omma_wp4_chunk32_sb<HALF_STRIDE_B, 32>(s_acc, r0, r1, r2, r3, sfa, b_tail, sfb0, sfb1);
    }
}

template <int D_PAD>
__device__ __forceinline__ void nvfp4_wide_gemm_asmem_b_sb(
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
    uint32_t a_s0 = s_a_base + static_cast<uint32_t>(
        q_chunk * HALF_STRIDE_B + swz_strip64(q_rc + (lane & 15), wd * 32 + (((lane >> 4) & 1) << 4), 32)
    );
    uint32_t sfa_s = s_sfa_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * SF_ROW_B + wd * 4);
    uint32_t b_s0 = s_b_base + static_cast<uint32_t>(swz_strip64(b_lrow, wd * 32 + b_lcol, 32));
    uint32_t sfb_s = s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * SF_ROW_B + wd * 4);
    #pragma unroll 1
    for (int loc = 0; loc < N_ST64; ++loc) {
        uint32_t a0, a1, a2, a3;
        ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, a_s0 + static_cast<uint32_t>(loc * 2048));
        uint32_t sfa_u = ptx_lds_u32(sfa_s + static_cast<uint32_t>(loc * 8));
        uint32_t sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 8));
        uint32_t sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(32 * SF_ROW_B + loc * 8));
        nvfp4_omma_wp4_chunk32_sb<HALF_STRIDE_B, 64>(
            s_acc, a0, a1, a2, a3, sfa_u, b_s0 + static_cast<uint32_t>(loc * 2048), sfb0, sfb1
        );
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
            nvfp4_omma_wp4_chunk32_sb<HALF_STRIDE_B, 32>(s_acc, a0, a1, a2, a3, sfa_u, b_tail, sfb0, sfb1);
        }
    }
}

template <int N_DP, int N_DN, int B_STEP_B, int SF_STEP_B>
__device__ __forceinline__ void nvfp4_omma_dp_loop_lowreg(
    float (&acc)[4][N_DN],
    uint32_t pa0, uint32_t pa1, uint32_t pa2, uint32_t pa3, uint32_t sfp,
    uint32_t b_addr, uint32_t sf_addr
) {
    uint32_t sfu = 0u;
    #pragma unroll
    for (int dp = 0; dp < N_DP; ++dp) {
        uint32_t b0, b1, b2, b3;
        ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, b_addr + static_cast<uint32_t>(dp * B_STEP_B));
        int d0 = dp * 2;
        int d1 = d0 + 1;
        if ((dp & 1) == 0) {
            sfu = ptx_lds_u32(sf_addr + static_cast<uint32_t>((dp >> 1) * SF_STEP_B));
            omma_sf_16864_bt<0, 0, 0, 0>(
                acc[0][d0], acc[1][d0], acc[2][d0], acc[3][d0], pa0, pa1, pa2, pa3, b0, b1, sfp, sfu
            );
            omma_sf_16864_bt<0, 0, 0, 1>(
                acc[0][d1], acc[1][d1], acc[2][d1], acc[3][d1], pa0, pa1, pa2, pa3, b2, b3, sfp, sfu
            );
        } else {
            omma_sf_16864_bt<0, 0, 0, 2>(
                acc[0][d0], acc[1][d0], acc[2][d0], acc[3][d0], pa0, pa1, pa2, pa3, b0, b1, sfp, sfu
            );
            omma_sf_16864_bt<0, 0, 0, 3>(
                acc[0][d1], acc[1][d1], acc[2][d1], acc[3][d1], pa0, pa1, pa2, pa3, b2, b3, sfp, sfu
            );
        }
    }
}

// ============================================================================
// Half-Split Warp-Pair Primitives (wd=0 owns r_hi, wd=1 owns r_lo; 2 bars/kt)
// ============================================================================

__device__ __forceinline__ void nvfp4_wide_s_reduce_scatter_half(
    const float (&s_acc)[4][8], float (&s_mine)[2][8],
    uint32_t sbase, uint32_t off_sred, int wm, int wd, int lane
) {
    uint32_t w_base = sbase + off_sred + static_cast<uint32_t>((wm * 2 + wd) * 2048 + lane * 16);
    uint32_t r_base = sbase + off_sred + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * 2048 + lane * 16);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int w0 = k * 2;
        int w1 = w0 + 1;
        float v0 = (wd == 0) ? s_acc[2][w0] : s_acc[0][w0];
        float v1 = (wd == 0) ? s_acc[3][w0] : s_acc[1][w0];
        float v2 = (wd == 0) ? s_acc[2][w1] : s_acc[0][w1];
        float v3 = (wd == 0) ? s_acc[3][w1] : s_acc[1][w1];
        ptx_sts_v4_u32(
            w_base + static_cast<uint32_t>(k * 512),
            __float_as_uint(v0), __float_as_uint(v1), __float_as_uint(v2), __float_as_uint(v3)
        );
    }
    ptx_bar_sync(1 + wm, 64);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int w0 = k * 2;
        int w1 = w0 + 1;
        float p0, p1, p2, p3;
        ptx_lds_v4_f32(r_base + static_cast<uint32_t>(k * 512), p0, p1, p2, p3);
        s_mine[0][w0] = ((wd == 0) ? s_acc[0][w0] : s_acc[2][w0]) + p0;
        s_mine[1][w0] = ((wd == 0) ? s_acc[1][w0] : s_acc[3][w0]) + p1;
        s_mine[0][w1] = ((wd == 0) ? s_acc[0][w1] : s_acc[2][w1]) + p2;
        s_mine[1][w1] = ((wd == 0) ? s_acc[1][w1] : s_acc[3][w1]) + p3;
    }
}

__device__ __forceinline__ void nvfp4_wide_fwd_score_half(
    float (&s_mine)[2][8], float (&blk_m)[4], float& mul_s,
    bool is_full, int k_base, int k_lo_mine, uint32_t k_span_mine,
    float sm_scale_log2, float sc_inv, float cap_l2, bool has_sc, int lt
) {
    if (is_full && !has_sc) {
        mul_s = sm_scale_log2;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            int w1 = w0 + 1;
            float mh = fmaxf(fmaxf(s_mine[0][w0], s_mine[1][w0]), fmaxf(s_mine[0][w1], s_mine[1][w1]));
            blk_m[blk] = attn_quad_max_f32(mh) * sm_scale_log2;
        }
    } else {
        float post_mul = has_sc ? cap_l2 : sm_scale_log2;
        mul_s = post_mul;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2;
            float mb = -1e25f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                int wn = w0 + j;
                float s0 = s_mine[0][wn];
                float s1 = s_mine[1][wn];
                if (has_sc) {
                    s0 = fast_tanh_f32(s0 * sc_inv);
                    s1 = fast_tanh_f32(s1 * sc_inv);
                }
                if (!is_full) {
                    int kc0 = k_base + wn * 8 + (lt << 1);
                    int kc1 = kc0 + 1;
                    s0 = (static_cast<uint32_t>(kc0 - k_lo_mine) < k_span_mine) ? s0 : -1e25f;
                    s1 = (static_cast<uint32_t>(kc1 - k_lo_mine) < k_span_mine) ? s1 : -1e25f;
                }
                s_mine[0][wn] = s0;
                s_mine[1][wn] = s1;
                mb = fmaxf(mb, fmaxf(s0, s1));
            }
            blk_m[blk] = attn_quad_max_f32(mb) * post_mul;
        }
    }
}

template <bool USE_QAT_RES>
__device__ __forceinline__ void nvfp4_wide_fwd_quant_half(
    const float (&s_mine)[2][8], const float (&blk_m)[4],
    float mul_s, float m_mine, float bmax_mine,
    float& l_mine, float& lp4_mine,
    uint32_t& pa0_m, uint32_t& pa2_m, uint32_t& sfp_m,
    bool& do_res_m, uint32_t& ra0_m, uint32_t& ra2_m, int lt
) {
    pa0_m = 0u;
    pa2_m = 0u;
    sfp_m = 0u;
    ra0_m = 0u;
    ra2_m = 0u;
    do_res_m = false;
    if constexpr (USE_QAT_RES) {
        do_res_m = !__all_sync(0xffffffffu, (bmax_mine - m_mine) <= -2.0f);
    }
    uint32_t dummy = 0u;
    #pragma unroll
    for (int blk = 0; blk < 4; ++blk) {
        int w0 = blk * 2;
        nvfp4_fwd_quant_p_blk<USE_QAT_RES, true>(
            blk, s_mine[0][w0], s_mine[1][w0], s_mine[0][w0 + 1], s_mine[1][w0 + 1],
            blk_m[blk], m_mine, mul_s, do_res_m, l_mine, lp4_mine,
            pa0_m, pa2_m, ra0_m, ra2_m, sfp_m, dummy, true
        );
    }
    pa0_m = transpose_4x4_bytes_quad(pa0_m, lt);
    pa2_m = transpose_4x4_bytes_quad(pa2_m, lt);
    if constexpr (USE_QAT_RES) {
        if (do_res_m) {
            ra0_m = transpose_4x4_bytes_quad(ra0_m, lt);
            ra2_m = transpose_4x4_bytes_quad(ra2_m, lt);
        }
    }
}

template <int N_DN, bool USE_QAT_RES>
__device__ __forceinline__ bool nvfp4_wide_fwd_exchange_and_rescale(
    float (&o_acc)[4][N_DN],
    uint32_t pa0_m, uint32_t pa2_m, uint32_t sfp_m, float rsc_m, bool skip_m,
    bool do_res_m, uint32_t ra0_m, uint32_t ra2_m,
    uint32_t sbase, uint32_t off_pexch, int wm, int wd, int lane,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfp_reg,
    bool& do_res_pair, uint32_t& ra0, uint32_t& ra1, uint32_t& ra2, uint32_t& ra3, uint32_t& sfp_res
) {
    uint32_t pw = sbase + off_pexch + static_cast<uint32_t>((wm * 2 + wd) * 512 + lane * 16);
    uint32_t pr = sbase + off_pexch + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * 512 + lane * 16);
    uint32_t rsc_enc = __float_as_uint(skip_m ? -1.0f : rsc_m);
    ptx_sts_v4_u32(pw, pa0_m, pa2_m, sfp_m, rsc_enc);
    if constexpr (USE_QAT_RES) {
        uint32_t rw = sbase + off_pexch + 4096u + static_cast<uint32_t>((wm * 2 + wd) * 256 + lane * 8);
        ptx_sts_v2_u32(rw, ra0_m, ra2_m);
        if (lane == 0) {
            ptx_sts_u32(sbase + off_pexch + 6144u + static_cast<uint32_t>((wm * 2 + wd) * 4), do_res_m ? 1u : 0u);
        }
    }
    ptx_bar_sync(1 + wm, 64);

    uint32_t peer_a0, peer_a2, peer_sfp, peer_rsc_enc;
    ptx_lds_v4_u32(pr, peer_a0, peer_a2, peer_sfp, peer_rsc_enc);
    float peer_rsc_raw = __uint_as_float(peer_rsc_enc);
    bool skip_p = (peer_rsc_raw < 0.0f);
    float rsc_p = skip_p ? 1.0f : peer_rsc_raw;
    float rsc_hi = (wd == 0) ? rsc_m : rsc_p;
    float rsc_lo = (wd == 0) ? rsc_p : rsc_m;
    if (__any_sync(0xffffffffu, (rsc_hi != 1.0f) || (rsc_lo != 1.0f))) {
        #pragma unroll
        for (int dn = 0; dn < N_DN; ++dn) {
            o_acc[0][dn] *= rsc_hi;
            o_acc[1][dn] *= rsc_hi;
            o_acc[2][dn] *= rsc_lo;
            o_acc[3][dn] *= rsc_lo;
        }
    }
    if (skip_m && skip_p) {
        return false;
    }
    pa0 = (wd == 0) ? pa0_m : peer_a0;
    pa1 = (wd == 0) ? peer_a0 : pa0_m;
    pa2 = (wd == 0) ? pa2_m : peer_a2;
    pa3 = (wd == 0) ? peer_a2 : pa2_m;
    sfp_reg = (((lane & 1) == 0) ^ (wd != 0)) ? sfp_m : peer_sfp;
    do_res_pair = false;
    if constexpr (USE_QAT_RES) {
        bool do_res_p = (ptx_lds_u32(sbase + off_pexch + 6144u + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * 4)) != 0u);
        do_res_pair = do_res_m || do_res_p;
        if (do_res_pair) {
            uint32_t rr = sbase + off_pexch + 4096u + static_cast<uint32_t>((wm * 2 + (wd ^ 1)) * 256 + lane * 8);
            uint32_t peer_r0 = ptx_lds_u32(rr);
            uint32_t peer_r2 = ptx_lds_u32(rr + 4u);
            ra0 = (wd == 0) ? ra0_m : peer_r0;
            ra1 = (wd == 0) ? peer_r0 : ra0_m;
            ra2 = (wd == 0) ? ra2_m : peer_r2;
            ra3 = (wd == 0) ? peer_r2 : ra2_m;
            sfp_res = ptx_sub_sat_u8x4(sfp_reg, 0x18181818u);
        }
    }
    return true;
}

// ============================================================================
// Double-Buffered QK^T + Contiguous-512 LDS.128 SF Loader
// ============================================================================

template <int D_PAD>
__device__ __forceinline__ void nvfp4_wide_load_a_reg_fast(
    uint32_t (&a_reg)[4][(D_PAD + 127) / 128],
    uint32_t (&sfa_reg)[(D_PAD + 127) / 128],
    uint32_t s_a_base, uint32_t s_sfa_base,
    int wm, int wd, int lane
) {
    if constexpr (D_PAD == 512) {
        int g = lane >> 2;
        int t0 = lane & 1;
        int q_chunk = wm >> 1;
        int q_rc = (wm & 1) * 16;
        uint32_t a_s0 = s_a_base + static_cast<uint32_t>(
            q_chunk * 8192 + (wd * 2) * 2048 + swz_strip64(q_rc + (lane & 15), ((lane >> 4) & 1) << 4, 32)
        );
        #pragma unroll
        for (int loc = 0; loc < 4; ++loc) {
            uint32_t addr = (a_s0 + static_cast<uint32_t>((loc >> 1) * 2048)) ^ static_cast<uint32_t>((loc & 1) * 32);
            ptx_ldmatrix_x4_saddr(a_reg[0][loc], a_reg[1][loc], a_reg[2][loc], a_reg[3][loc], addr);
        }
        uint32_t sfa_s = s_sfa_base + static_cast<uint32_t>((wm * 16 + g + 8 * t0) * 32 + wd * 16);
        ptx_lds_v4_u32(sfa_s, sfa_reg[0], sfa_reg[1], sfa_reg[2], sfa_reg[3]);
    } else {
        nvfp4_wide_load_a_reg<D_PAD>(a_reg, sfa_reg, s_a_base, s_sfa_base, wm, wd, lane);
    }
}

template <int D_PAD>
__device__ __forceinline__ void nvfp4_wide_gemm_areg_b_db(
    float (&s_acc)[4][8],
    const uint32_t (&a_reg)[4][(D_PAD + 127) / 128],
    const uint32_t (&sfa_reg)[(D_PAD + 127) / 128],
    uint32_t s_b_base, uint32_t s_sfb_base,
    int wd, int lane
) {
    constexpr int HALF_STRIDE_B = 16 * D_PAD;
    constexpr int SF_ROW_B = D_PAD >> 4;
    constexpr int N_ST64 = D_PAD >> 7;
    constexpr int N_LOC = (D_PAD + 127) / 128;
    constexpr bool HAS_TAIL32 = ((D_PAD & 64) != 0);
    constexpr int TOTAL_STEPS = N_LOC * 4;
    int g = lane >> 2;
    int lt = lane & 3;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;

    if constexpr (D_PAD == 512) {
        uint32_t sfb_s = s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * 32 + wd * 16);
        uint32_t sfb[4];
        ptx_lds_v4_u32(sfb_s, sfb[0], sfb[1], sfb[2], sfb[3]);
        uint32_t b_s0 = s_b_base + static_cast<uint32_t>((wd * 2) * 2048 + swz_strip64(b_lrow, b_lcol, 32));
        uint32_t bb[4][2];
        ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_s0);
        #pragma unroll
        for (int step = 0; step < 16; ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            int half = step >> 3;
            int loc = (step >> 1) & 3;
            int wp = (half << 1) | (step & 1);
            if (step == 8) {
                ptx_lds_v4_u32(sfb_s + 1024u, sfb[0], sfb[1], sfb[2], sfb[3]);
            }
            if (step + 1 < 16) {
                int nhalf = (step + 1) >> 3;
                int nloc = ((step + 1) >> 1) & 3;
                int nwp = (nhalf << 1) | ((step + 1) & 1);
                uint32_t addr = ((b_s0 + static_cast<uint32_t>((nloc >> 1) * 2048))
                              ^ static_cast<uint32_t>((nloc & 1) * 32))
                              + static_cast<uint32_t>(nhalf * 8192 + (nwp & 1) * 1024);
                ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], addr);
            }
            nvfp4_omma_wp_pair(
                s_acc, wp, a_reg[0][loc], a_reg[1][loc], a_reg[2][loc], a_reg[3][loc],
                bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur], sfa_reg[loc], sfb[loc]
            );
        }
    } else {
        uint32_t b_s0 = s_b_base + static_cast<uint32_t>(swz_strip64(b_lrow, wd * 32 + b_lcol, 32));
        uint32_t b_tail = HAS_TAIL32
            ? (s_b_base + static_cast<uint32_t>(N_ST64 * 2048 + swz_fp8<32>(b_lrow, b_lcol))) : 0u;
        uint32_t sfb_s = s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * SF_ROW_B + wd * 4);
        uint32_t sfb_t = HAS_TAIL32
            ? (s_sfb_base + static_cast<uint32_t>((lt * 8 + g) * SF_ROW_B + N_ST64 * 8)) : 0u;
        uint32_t bb[4][2];
        ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_s0);
        uint32_t sfb0 = 0u;
        uint32_t sfb1 = 0u;
        #pragma unroll
        for (int step = 0; step < TOTAL_STEPS; ++step) {
            int cur = step & 1;
            int nxt = cur ^ 1;
            int loc = step >> 2;
            int wp = step & 3;
            if (wp == 0) {
                if (HAS_TAIL32 && loc == N_ST64) {
                    sfb0 = ptx_lds_u32(sfb_t);
                    sfb1 = ptx_lds_u32(sfb_t + static_cast<uint32_t>(32 * SF_ROW_B));
                } else {
                    sfb0 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(loc * 8));
                    sfb1 = ptx_lds_u32(sfb_s + static_cast<uint32_t>(32 * SF_ROW_B + loc * 8));
                }
            }
            if (step + 1 < TOTAL_STEPS) {
                int nloc = (step + 1) >> 2;
                int nwp = (step + 1) & 3;
                uint32_t addr = (HAS_TAIL32 && nloc == N_ST64)
                    ? (b_tail + static_cast<uint32_t>((nwp >> 1) * HALF_STRIDE_B + (nwp & 1) * 512))
                    : (b_s0 + static_cast<uint32_t>(nloc * 2048 + (nwp >> 1) * HALF_STRIDE_B + (nwp & 1) * 1024));
                ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], addr);
            }
            uint32_t sfb = (wp < 2) ? sfb0 : sfb1;
            nvfp4_omma_wp_pair(
                s_acc, wp, a_reg[0][loc], a_reg[1][loc], a_reg[2][loc], a_reg[3][loc],
                bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur], sfa_reg[loc], sfb
            );
        }
    }
}
