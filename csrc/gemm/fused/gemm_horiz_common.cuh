#pragma once
// Canonical shared SM121A persistent horizontal GEMM layout, MMA dispatch, producer K-tile loader,
// consumer K-tile block-scaled MMA loop, and TMA BF16 epilogue helpers.
// Reused across csrc/gemm/fused/{gemm_horiz,gemm_horiz_gated,gemm_bwd_horiz_dx,gemm_bwd_horiz_dw}.cu.
#include "gemm/gemm_common.cuh"

template <int MODE, int TILE_M, bool USE_TMA_EPI>
struct GemmHorizLayout {
    static constexpr bool IS_MXFP8  = (MODE == 2);
    static constexpr int  TILE_N    = 128;
    static constexpr int  A_K_BYTES = 64;
    static constexpr int  B_K_BYTES = 64;
    static constexpr int  SF_ROW_B  = IS_MXFP8 ? 4 : 8;
    static constexpr int  AB_STAGES = (TILE_M == 256) ? 3 : 4;
    static constexpr int  NUM_WM    = (TILE_M / 4) / 16;
    static constexpr int  WARP_M_ST = TILE_M / 4;
    static constexpr int  A_SWZ     = 0x180;
    static constexpr int  B_SWZ     = 0x180;

    static constexpr int A_STG_B   = TILE_M * A_K_BYTES;
    static constexpr int B_STG_B   = TILE_N * B_K_BYTES;
    static constexpr int SFA_STG_B = TILE_M * SF_ROW_B;
    static constexpr int SFB_STG_B = TILE_N * SF_ROW_B;
    static constexpr int SC_BYTES  = USE_TMA_EPI ? 16384 : 8192;

    static constexpr uint32_t TOTAL_TX = static_cast<uint32_t>(A_STG_B + B_STG_B + SFA_STG_B + SFB_STG_B);

    static constexpr uint32_t OFF_A        = 0u;
    static constexpr uint32_t OFF_B        = OFF_A + AB_STAGES * A_STG_B;
    static constexpr uint32_t OFF_SC       = OFF_B + AB_STAGES * B_STG_B;
    static constexpr uint32_t OFF_SFA      = OFF_SC + SC_BYTES;
    static constexpr uint32_t OFF_SFB      = OFF_SFA + AB_STAGES * SFA_STG_B;
    static constexpr uint32_t OFF_META     = (OFF_SFB + AB_STAGES * SFB_STG_B + 127u) & ~127u;
    static constexpr uint32_t OFF_FULL_MB  = OFF_META;
    static constexpr uint32_t OFF_EMPTY_MB = OFF_FULL_MB + AB_STAGES * 8u;
    static constexpr uint32_t OFF_CLC_MB   = OFF_EMPTY_MB + AB_STAGES * 8u;
    static constexpr uint32_t OFF_CLCT_MB  = OFF_CLC_MB + 16u;
    static constexpr uint32_t OFF_CLCD_MB  = OFF_CLCT_MB + 16u;
    static constexpr uint32_t OFF_CLC_RESP = (OFF_CLCD_MB + 16u + 15u) & ~15u;
    static constexpr uint32_t OFF_CLC_TID  = OFF_CLC_RESP + 32u;
};

template <int MODE, int BID_SF, int A_SLOT, int B_SLOT>
__device__ __forceinline__ void gemm_horiz_mma_dispatch(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
    if constexpr (MODE == 0) {
        ptx_omma_sf_16864<0, A_SLOT, 0, B_SLOT>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    } else if constexpr (MODE == 5) {
        ptx_omma_sf_16864_e8<0, A_SLOT, 0, B_SLOT>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    } else {
        ptx_qmma_sf_16832<BID_SF, A_SLOT, BID_SF, B_SLOT>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, sfb);
    }
}

template <typename L, int TILE_M>
__device__ __forceinline__ void gemm_horiz_producer_issue_k_tile(
    uint32_t sbase,
    const PtxTensorMap* ta,
    const PtxTensorMap* tb,
    uint64_t sfa_gbase,
    uint64_t sfb_gbase,
    int m_loc, int n_loc, int k_tile, int num_k_tiles,
    uint64_t pol_a, uint64_t pol_b,
    int& p_idx, int& p_par, int& p_cnt
) {
    if (ptx_elect_sync()) {
        if (p_cnt >= L::AB_STAGES) {
            ptx_mbar_wait_parity_acquire_cta(
                sbase + L::OFF_EMPTY_MB + static_cast<uint32_t>(p_idx) * 8u,
                static_cast<uint32_t>(p_par ^ 1)
            );
        }
        uint32_t bar = sbase + L::OFF_FULL_MB + static_cast<uint32_t>(p_idx) * 8u;
        ptx_mbar_arrive_expect_tx_release_cta(bar, L::TOTAL_TX);
        ptx_tma_load_2d_hint(
            sbase + L::OFF_A + p_idx * L::A_STG_B, ta, k_tile * L::A_K_BYTES, m_loc * TILE_M, bar, pol_a
        );
        ptx_tma_load_2d_hint(
            sbase + L::OFF_B + p_idx * L::B_STG_B, tb, k_tile * L::B_K_BYTES, n_loc * L::TILE_N, bar, pol_b
        );
        uint64_t tm = static_cast<uint64_t>(m_loc) * num_k_tiles + k_tile;
        uint64_t tn = static_cast<uint64_t>(n_loc) * num_k_tiles + k_tile;
        ptx_cp_async_bulk_g2s_oob_hint(
            sbase + L::OFF_SFA + p_idx * L::SFA_STG_B, sfa_gbase + tm * L::SFA_STG_B, L::SFA_STG_B, bar, pol_a
        );
        ptx_cp_async_bulk_g2s_oob_hint(
            sbase + L::OFF_SFB + p_idx * L::SFB_STG_B, sfb_gbase + tn * L::SFB_STG_B, L::SFB_STG_B, bar, pol_b
        );
    }
    ptx_bar_warp_sync();
    ++p_cnt;
    ++p_idx;
    if (p_idx == L::AB_STAGES) {
        p_idx = 0;
        p_par ^= 1;
    }
}

template <int MODE, typename L>
__device__ __forceinline__ void gemm_horiz_consumer_mma_k_tile(
    uint32_t sbase,
    uint32_t a_base,
    uint32_t b_base,
    uint32_t sfa_base,
    uint32_t sfb_base,
    float (&acc)[L::NUM_WM][8][4],
    uint32_t (&a_frg)[L::NUM_WM][4],
    uint32_t (&b_buf)[2][2],
    uint32_t (&sfa_r)[L::NUM_WM / 2],
    uint32_t (&sfb_r)[2],
    int& c_idx,
    uint32_t& c_par
) {
    ptx_mbar_wait_parity_acquire_cta(sbase + L::OFF_FULL_MB + static_cast<uint32_t>(c_idx) * 8u, c_par);
    uint32_t stg = ptx_smem_epoch_u32(static_cast<uint32_t>(c_idx));

    ptx_static_for<2>([&](auto kb_c) {
        constexpr int kb = kb_c.value;
        uint32_t a_kb   = ((kb == 0) ? a_base : (a_base ^ static_cast<uint32_t>(L::A_K_BYTES / 2))) + stg * L::A_STG_B;
        uint32_t b_kb   = ((kb == 0) ? b_base : (b_base ^ static_cast<uint32_t>(L::B_K_BYTES / 2))) + stg * L::B_STG_B;
        uint32_t sfa_kb = sfa_base + stg * L::SFA_STG_B + (L::IS_MXFP8 ? 0u : static_cast<uint32_t>(kb * 4));
        uint32_t sfb_kb = sfb_base + stg * L::SFB_STG_B + (L::IS_MXFP8 ? 0u : static_cast<uint32_t>(kb * 4));

        #pragma unroll
        for (int wm = 0; wm < L::NUM_WM; ++wm) {
            ptx_ldmatrix_x4_saddr(
                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3], a_kb + wm * (16 * L::A_K_BYTES)
            );
        }
        if constexpr (!L::IS_MXFP8 || kb == 0) {
            #pragma unroll
            for (int wp = 0; wp < L::NUM_WM / 2; ++wp) {
                sfa_r[wp] = ptx_lds_u32(sfa_kb + wp * (32 * L::SF_ROW_B));
            }
            sfb_r[0] = ptx_lds_u32(sfb_kb);
            sfb_r[1] = ptx_lds_u32(sfb_kb + 32 * L::SF_ROW_B);
        }
        ptx_ldmatrix_x2_saddr(b_buf[0][0], b_buf[0][1], b_kb);

        constexpr int BID_SF = L::IS_MXFP8 ? kb : 0;
        ptx_static_for<8>([&](auto wn_c) {
            constexpr int wn = wn_c.value;
            constexpr int cur = wn & 1;
            constexpr int nxt = cur ^ 1;
            if constexpr (wn + 1 < 8) {
                ptx_ldmatrix_x2_saddr(b_buf[nxt][0], b_buf[nxt][1], b_kb + (wn + 1) * (8 * L::B_K_BYTES));
            }
            uint32_t sfb_reg = sfb_r[wn >> 2];
            ptx_static_for<L::NUM_WM>([&](auto wm_c) {
                constexpr int wm = wm_c.value;
                gemm_horiz_mma_dispatch<MODE, BID_SF, wm & 1, wn & 3>(
                    acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                    a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                    b_buf[cur][0], b_buf[cur][1], sfa_r[wm >> 1], sfb_reg
                );
                if constexpr (kb == 1 && wn == 7 && wm == 0) {
                    ptx_bar_warp_sync();
                    if (ptx_elect_sync()) {
                        ptx_mbar_arrive_release_cta(sbase + L::OFF_EMPTY_MB + static_cast<uint32_t>(c_idx) * 8u);
                    }
                    ++c_idx;
                    if (c_idx == L::AB_STAGES) {
                        c_idx = 0;
                        c_par ^= 1u;
                    }
                }
            });
        });
    });
}

template <int NUM_WM, int TILE_M, uint32_t OFF_SC, bool ALLOW_ACCUM>
__device__ __forceinline__ void gemm_horiz_epilogue_tma_bf16(
    const float (&acc)[NUM_WM][8][4],
    float outer_scale,
    uint32_t sbase,
    const PtxTensorMap* tc,
    int m_tile_loc,
    int n_tile_loc,
    int rm0,
    int wid,
    int warp_n,
    int lane,
    uint64_t pol_first,
    int accum_c,
    int& tma_buf_idx
) {
    int stsm_row8 = lane & 7;
    int stsm_mat  = lane >> 3;
    uint32_t off0 = static_cast<uint32_t>((stsm_row8 << 7) + ((stsm_mat ^ stsm_row8) << 4));
    uint32_t off1 = static_cast<uint32_t>((stsm_row8 << 7) + (((stsm_mat + 4) ^ stsm_row8) << 4));
    int n_byte = (n_tile_loc * 128 + warp_n * 64) * 2;
    #pragma unroll
    for (int wm = 0; wm < NUM_WM; ++wm) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int slot = wid * 2 + (tma_buf_idx & 1);
            ptx_tma_bulk_wait_read<1>();
            __syncwarp();
            uint32_t slot_base = sbase + OFF_SC + static_cast<uint32_t>(slot * 1024);
            uint32_t bf0 = f32x2_to_bf16x2(acc[wm][0][half * 2] * outer_scale, acc[wm][0][half * 2 + 1] * outer_scale);
            uint32_t bf1 = f32x2_to_bf16x2(acc[wm][1][half * 2] * outer_scale, acc[wm][1][half * 2 + 1] * outer_scale);
            uint32_t bf2 = f32x2_to_bf16x2(acc[wm][2][half * 2] * outer_scale, acc[wm][2][half * 2 + 1] * outer_scale);
            uint32_t bf3 = f32x2_to_bf16x2(acc[wm][3][half * 2] * outer_scale, acc[wm][3][half * 2 + 1] * outer_scale);
            ptx_stmatrix_x4_saddr(slot_base + off0, bf0, bf1, bf2, bf3);
            uint32_t bf4 = f32x2_to_bf16x2(acc[wm][4][half * 2] * outer_scale, acc[wm][4][half * 2 + 1] * outer_scale);
            uint32_t bf5 = f32x2_to_bf16x2(acc[wm][5][half * 2] * outer_scale, acc[wm][5][half * 2 + 1] * outer_scale);
            uint32_t bf6 = f32x2_to_bf16x2(acc[wm][6][half * 2] * outer_scale, acc[wm][6][half * 2 + 1] * outer_scale);
            uint32_t bf7 = f32x2_to_bf16x2(acc[wm][7][half * 2] * outer_scale, acc[wm][7][half * 2 + 1] * outer_scale);
            ptx_stmatrix_x4_saddr(slot_base + off1, bf4, bf5, bf6, bf7);
            ptx_fence_proxy_async_cta();
            ptx_bar_warp_sync();
            if (ptx_elect_sync()) {
                int m_row = m_tile_loc * TILE_M + rm0 + wm * 16 + half * 8;
                if constexpr (ALLOW_ACCUM) {
                    if (accum_c) {
                        ptx_tma_reduce_2d_add_hint(tc, n_byte >> 1, m_row, slot_base, pol_first);
                    } else {
                        ptx_tma_store_2d_hint(tc, n_byte, m_row, slot_base, pol_first);
                    }
                } else {
                    (void)accum_c;
                    ptx_tma_store_2d_hint(tc, n_byte, m_row, slot_base, pol_first);
                }
                ptx_tma_bulk_commit();
            }
            ++tma_buf_idx;
        }
    }
}
