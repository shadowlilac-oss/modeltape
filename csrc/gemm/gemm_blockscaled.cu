// SM121A (Blackwell GB10) Persistent Warp-Specialized Block-Scaled Tensor Core GEMM Engine
//   MODE 0: Dense NVFP4      (OMMA.SF.16864)     TILE_K=128, A=64B, B=64B,  SF=8B, E=0
//   MODE 1: Sparse 4:8 NVFP4 (OMMA.SF.SP.168128) TILE_K=256, A=64B, B=128B, SF=8B, E=16B
//   MODE 2: Dense MXFP8      (QMMA.SF.16832)     TILE_K=64,  A=64B, B=64B,  SF=4B, E=0
//   MODE 3: Sparse 2:4 MXFP8 (QMMA.SF.SP.16864)  TILE_K=128, A=64B, B=128B, SF=4B, E=16B
// Zero spills, <= 99 KB SMEM, 2D TMA + 1D Bulk OOB + 2-slot Hardware CLC Work Stealing.
#include "gemm_common.cuh"

template <int MODE, int TILE_M, bool USE_TMA_EPI, bool IS_SPLITK = false>
__device__ __forceinline__ void mt_gemm_blockscaled_impl(
    const PtxTensorMap* tmap_a,
    const PtxTensorMap* tmap_b,
    const PtxTensorMap* tmap_c,
    const uint8_t* __restrict__ gSFA,
    const uint8_t* __restrict__ gSFB,
    const uint32_t* __restrict__ gE,
    __nv_bfloat16* __restrict__ gC,
    const float* __restrict__ sA_pair,
    const float* __restrict__ sB_pair,
    float outer_scale_const,
    int M, int N, int num_k_tiles,
    int k_start, int k_end,
    int num_m_tiles, int num_n_tiles, int total_tiles,
    int swz_grp, int sweep_m, int pol_flags, int accum_c
) {
    if constexpr (!IS_SPLITK) (void)total_tiles;
    ptx_pragma_mma_throughput();

    constexpr bool IS_SPARSE = (MODE == 1 || MODE == 3);
    constexpr bool IS_MXFP8  = (MODE == 2 || MODE == 3);
    constexpr int  TILE_N    = 128;
    constexpr int  A_K_BYTES = 64;
    constexpr int  B_K_BYTES = IS_SPARSE ? 128 : 64;
    constexpr int  SF_ROW_B  = IS_MXFP8 ? 4 : 8;
    constexpr int  E_ROW_B   = IS_SPARSE ? 16 : 0;
    constexpr int  AB_STAGES = IS_SPARSE ? ((TILE_M == 256) ? 2 : 3) : ((TILE_M == 256) ? 3 : 4);
    constexpr int  NUM_WM    = (TILE_M / 4) / 16; // 4 for 256, 2 for 128
    constexpr int  WARP_M_ST = TILE_M / 4;        // 64 for 256, 32 for 128
    constexpr int  A_SWZ     = 0x180;
    constexpr int  B_SWZ     = IS_SPARSE ? 0x380 : 0x180;

    constexpr int A_STG_B   = TILE_M * A_K_BYTES;
    constexpr int B_STG_B   = TILE_N * B_K_BYTES;
    constexpr int SFA_STG_B = TILE_M * SF_ROW_B;
    constexpr int SFB_STG_B = TILE_N * SF_ROW_B;
    constexpr int E_STG_B   = IS_SPARSE ? (TILE_M * E_ROW_B) : 0;
    constexpr int SC_BYTES  = USE_TMA_EPI ? 16384 : 8192;

    // Dynamic shared memory layout (strictly <= 99 KB, 1024B-aligned TMA buffers)
    constexpr uint32_t OFF_A        = 0u;
    constexpr uint32_t OFF_B        = OFF_A + AB_STAGES * A_STG_B;
    constexpr uint32_t OFF_SC       = OFF_B + AB_STAGES * B_STG_B;
    constexpr uint32_t OFF_SFA      = OFF_SC + SC_BYTES;
    constexpr uint32_t OFF_SFB      = OFF_SFA + AB_STAGES * SFA_STG_B;
    constexpr uint32_t OFF_E        = OFF_SFB + AB_STAGES * SFB_STG_B;
    constexpr uint32_t OFF_META     = (OFF_E + AB_STAGES * E_STG_B + 127u) & ~127u;
    constexpr uint32_t OFF_FULL_MB  = OFF_META;
    constexpr uint32_t OFF_EMPTY_MB = OFF_FULL_MB + AB_STAGES * 8u;
    constexpr uint32_t OFF_CLC_MB   = OFF_EMPTY_MB + AB_STAGES * 8u;
    constexpr uint32_t OFF_CLCT_MB  = OFF_CLC_MB + 16u;
    constexpr uint32_t OFF_CLCD_MB  = OFF_CLCT_MB + 16u;
    constexpr uint32_t OFF_CLC_RESP = (OFF_CLCD_MB + 16u + 15u) & ~15u;
    constexpr uint32_t OFF_CLC_TID  = OFF_CLC_RESP + 32u;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int* clc_tile_id_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC_TID);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid == 0) {
        gemm_clc_init_mbars<AB_STAGES>(
            sbase + OFF_FULL_MB, sbase + OFF_EMPTY_MB,
            sbase + OFF_CLC_MB, sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB,
            1u, 256u
        );
    }
    __syncthreads();

    if (wid >= 8) {
        ptx_setmaxnreg_dec<40>();
        if (wid == 8) {
            uint64_t pol_last  = ptx_createpolicy_l2_evict_last();
            uint64_t pol_first = ptx_createpolicy_l2_evict_first();
            uint64_t pol_a = (pol_flags & 1) ? pol_last : pol_first;
            uint64_t pol_b = (pol_flags & 2) ? pol_last : pol_first;
            constexpr uint32_t TOTAL_TX = static_cast<uint32_t>(A_STG_B + B_STG_B + SFA_STG_B + SFB_STG_B + E_STG_B);
            uint64_t sfa_gbase = reinterpret_cast<uint64_t>(gSFA);
            uint64_t sfb_gbase = reinterpret_cast<uint64_t>(gSFB);
            uint64_t e_gbase   = reinterpret_cast<uint64_t>(gE);

            int p_idx = 0, p_par = 0, p_cnt = 0;
            int tile_id = static_cast<int>(blockIdx.x);
            int seq = 0;
            uint32_t clc_par0 = 0u, clc_par1 = 0u, done_par0 = 0u, done_par1 = 0u;

            if (lane == 0) {
                gemm_clc_producer_start(
                    sbase + OFF_CLC_MB, sbase + OFF_CLCT_MB, sbase + OFF_CLC_RESP, clc_tile_id_ptr, tile_id
                );
            }

            while (tile_id >= 0) {
                int local_tid = tile_id;
                int ks = k_start, ke = k_end;
                if constexpr (IS_SPLITK) {
                    int s_id = tile_id / total_tiles;
                    local_tid = tile_id - s_id * total_tiles;
                    ks = (s_id * num_k_tiles) / k_start;
                    ke = ((s_id + 1) * num_k_tiles) / k_start;
                }
                int m_tile, n_tile;
                ptx_serpentine_tile_2d(local_tid, num_m_tiles, num_n_tiles, swz_grp, sweep_m, m_tile, n_tile);

                for (int k_tile = ks; k_tile < ke; ++k_tile) {
                    if (p_cnt >= AB_STAGES) {
                        if (lane == 0) {
                            ptx_mbar_wait_parity_acquire_cta(
                                sbase + OFF_EMPTY_MB + static_cast<uint32_t>(p_idx) * 8u,
                                static_cast<uint32_t>(p_par ^ 1)
                            );
                        }
                    }
                    if (lane == 0) {
                        uint32_t bar = sbase + OFF_FULL_MB + static_cast<uint32_t>(p_idx) * 8u;
                        ptx_mbar_arrive_expect_tx_release_cta(bar, TOTAL_TX);
                        ptx_tma_load_2d_hint(sbase + OFF_A + p_idx * A_STG_B, tmap_a, k_tile * A_K_BYTES, m_tile * TILE_M, bar, pol_a);
                        ptx_tma_load_2d_hint(sbase + OFF_B + p_idx * B_STG_B, tmap_b, k_tile * B_K_BYTES, n_tile * TILE_N, bar, pol_b);
                        uint64_t tm = static_cast<uint64_t>(m_tile) * num_k_tiles + k_tile;
                        uint64_t tn = static_cast<uint64_t>(n_tile) * num_k_tiles + k_tile;
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFA + p_idx * SFA_STG_B, sfa_gbase + tm * SFA_STG_B, SFA_STG_B, bar, pol_a);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFB + p_idx * SFB_STG_B, sfb_gbase + tn * SFB_STG_B, SFB_STG_B, bar, pol_b);
                        if constexpr (IS_SPARSE) {
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_E + p_idx * E_STG_B, e_gbase + tm * E_STG_B, E_STG_B, bar, pol_a);
                        }
                    }
                    ++p_cnt;
                    ++p_idx;
                    if (p_idx == AB_STAGES) { p_idx = 0; p_par ^= 1; }
                }

                tile_id = gemm_clc_producer_next(
                    sbase + OFF_CLC_MB, sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, sbase + OFF_CLC_RESP,
                    clc_tile_id_ptr, lane, seq, clc_par0, clc_par1, done_par0, done_par1
                );
            }
        }
        return;
    }

    // --- MMA Consumer Warps 0..7 (232 regs/thread) ---
    ptx_setmaxnreg_inc<232>();

    int warp_m = wid >> 1;
    int warp_n = wid & 1;
    int g_lane = lane >> 2;
    int t_lane = lane & 3;
    int t0 = lane & 1;
    int t1 = (lane >> 1) & 1;

    int rm0 = warp_m * WARP_M_ST;
    int cn0 = warp_n * 64;
    int a_lrow = lane & 15;
    int a_lcol = ((lane >> 4) & 1) * 16;
    int b_lrow = lane & 7;
    int b_lcol = IS_SPARSE ? (((lane >> 3) & 3) * 16) : (((lane >> 3) & 1) * 16);

    uint32_t alin0 = static_cast<uint32_t>((rm0 + a_lrow) * A_K_BYTES + a_lcol);
    uint32_t a_base = sbase + OFF_A + (alin0 ^ ((alin0 & A_SWZ) >> 3));
    uint32_t blin0 = static_cast<uint32_t>((cn0 + b_lrow) * B_K_BYTES + b_lcol);
    uint32_t b_base = sbase + OFF_B + (blin0 ^ ((blin0 & B_SWZ) >> 3));
    uint32_t sfa_base = sbase + OFF_SFA + static_cast<uint32_t>((rm0 + t1 * 16 + g_lane + 8 * t0) * SF_ROW_B);
    uint32_t sfb_base = sbase + OFF_SFB + static_cast<uint32_t>((cn0 + t_lane * 8 + g_lane) * SF_ROW_B);
    uint32_t e_base   = sbase + OFF_E   + static_cast<uint32_t>(((rm0 + g_lane + 8 * t0) * 4 + t1) * 4);

    int c_idx = 0;
    uint32_t c_par = 0u;
    int c_seq = 0;
    int tma_buf_idx = 0;

    int tile_idx = gemm_clc_consumer_next(sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, clc_tile_id_ptr, c_seq);

    float acc[NUM_WM][8][4];
    uint32_t a_frg[NUM_WM][4];
    uint32_t b_buf[2][IS_SPARSE ? 4 : 2];
    uint32_t sfa_r[NUM_WM / 2];
    uint32_t sfb_r[2];
    uint32_t e_r[NUM_WM];

    while (tile_idx >= 0) {
        int s_id = 0, local_tid = tile_idx;
        int ks = k_start, ke = k_end;
        if constexpr (IS_SPLITK) {
            s_id = tile_idx / total_tiles;
            local_tid = tile_idx - s_id * total_tiles;
            ks = (s_id * num_k_tiles) / k_start;
            ke = ((s_id + 1) * num_k_tiles) / k_start;
        }
        #pragma unroll
        for (int wm = 0; wm < NUM_WM; ++wm)
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn)
                acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;

        #pragma unroll 1
        for (int k_tile = ks; k_tile < ke; ++k_tile) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_FULL_MB + static_cast<uint32_t>(c_idx) * 8u, c_par);
            uint32_t stg = ptx_smem_epoch_u32(static_cast<uint32_t>(c_idx));

            ptx_static_for<2>([&](auto kb_c) {
                constexpr int kb = kb_c.value;
                uint32_t a_kb   = ((kb == 0) ? a_base : (a_base ^ static_cast<uint32_t>(A_K_BYTES / 2))) + stg * A_STG_B;
                uint32_t b_kb   = ((kb == 0) ? b_base : (b_base ^ static_cast<uint32_t>(B_K_BYTES / 2))) + stg * B_STG_B;
                uint32_t sfa_kb = sfa_base + stg * SFA_STG_B + (IS_MXFP8 ? 0u : static_cast<uint32_t>(kb * 4));
                uint32_t sfb_kb = sfb_base + stg * SFB_STG_B + (IS_MXFP8 ? 0u : static_cast<uint32_t>(kb * 4));
                uint32_t e_kb   = e_base   + stg * E_STG_B   + static_cast<uint32_t>(kb * 8);

                #pragma unroll
                for (int wm = 0; wm < NUM_WM; ++wm) {
                    ptx_ldmatrix_x4_saddr(a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3], a_kb + wm * (16 * A_K_BYTES));
                    if constexpr (IS_SPARSE) {
                        e_r[wm] = ptx_lds_u32(e_kb + wm * (16 * E_ROW_B));
                    }
                }
                if constexpr (!IS_MXFP8 || kb == 0) {
                    #pragma unroll
                    for (int wp = 0; wp < NUM_WM / 2; ++wp)
                        sfa_r[wp] = ptx_lds_u32(sfa_kb + wp * (32 * SF_ROW_B));
                    sfb_r[0] = ptx_lds_u32(sfb_kb);
                    sfb_r[1] = ptx_lds_u32(sfb_kb + 32 * SF_ROW_B);
                }

                if constexpr (!IS_SPARSE) {
                    ptx_ldmatrix_x2_saddr(b_buf[0][0], b_buf[0][1], b_kb);
                } else {
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_kb);
                }

                constexpr int BID_SF = IS_MXFP8 ? kb : 0;
                ptx_static_for<8>([&](auto wn_c) {
                    constexpr int wn = wn_c.value;
                    constexpr int cur = wn & 1;
                    constexpr int nxt = cur ^ 1;
                    if constexpr (wn + 1 < 8) {
                        if constexpr (!IS_SPARSE) {
                            ptx_ldmatrix_x2_saddr(b_buf[nxt][0], b_buf[nxt][1], b_kb + (wn + 1) * (8 * B_K_BYTES));
                        } else {
                            ptx_ldmatrix_x4_saddr(b_buf[nxt][0], b_buf[nxt][1], b_buf[nxt][2], b_buf[nxt][3], b_kb + (wn + 1) * (8 * B_K_BYTES));
                        }
                    }
                    uint32_t sfb_reg = sfb_r[wn >> 2];
                    ptx_static_for<NUM_WM>([&](auto wm_c) {
                        constexpr int wm = wm_c.value;
                        if constexpr (MODE == 0) {
                            ptx_omma_sf_16864<0, wm & 1, 0, wn & 3>(
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], sfa_r[wm >> 1], sfb_reg
                            );
                        } else if constexpr (MODE == 1) {
                            ptx_omma_sf_sp_168128<0, wm & 1, 0, wn & 3>(
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], b_buf[cur][2], b_buf[cur][3],
                                e_r[wm], sfa_r[wm >> 1], sfb_reg
                            );
                        } else if constexpr (MODE == 2) {
                            ptx_qmma_sf_16832<BID_SF, wm & 1, BID_SF, wn & 3>(
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], sfa_r[wm >> 1], sfb_reg
                            );
                        } else {
                            ptx_qmma_sf_sp_16864<BID_SF, wm & 1, BID_SF, wn & 3>(
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], b_buf[cur][2], b_buf[cur][3],
                                e_r[wm], sfa_r[wm >> 1], sfb_reg
                            );
                        }
                        if constexpr (kb == 1 && wn == 7 && wm == 0) {
                            ptx_mbar_arrive_release_cta(sbase + OFF_EMPTY_MB + static_cast<uint32_t>(c_idx) * 8u);
                            ++c_idx;
                            if (c_idx == AB_STAGES) { c_idx = 0; c_par ^= 1u; }
                        }
                    });
                });
            });
        }

        // --- Epilogue (compute scale / tile coords / policy AFTER K-loop to minimize live K-loop regs) ---
        int m_t, n_t;
        ptx_serpentine_tile_2d(local_tid, num_m_tiles, num_n_tiles, swz_grp, sweep_m, m_t, n_t);
        float outer_scale = outer_scale_const
            * (sA_pair ? sA_pair[0] : 1.0f)
            * (sB_pair ? sB_pair[0] : 1.0f);
        uint64_t pol_first = ptx_createpolicy_l2_evict_first();

        if constexpr (IS_SPLITK) {
            float* dst_base = reinterpret_cast<float*>(gC) + static_cast<int64_t>(s_id) * static_cast<int64_t>(M) * N;
            int r_tile = m_t * TILE_M + rm0;
            int c_tile = n_t * TILE_N + cn0;
            #pragma unroll
            for (int wm = 0; wm < NUM_WM; ++wm) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int g_row = r_tile + wm * 16 + half * 8 + g_lane;
                    if (g_row < M) {
                        float* rptr = dst_base + static_cast<int64_t>(g_row) * N;
                        #pragma unroll
                        for (int wn = 0; wn < 8; ++wn) {
                            int g_col = c_tile + wn * 8 + t_lane * 2;
                            float v0 = acc[wm][wn][half * 2] * outer_scale;
                            float v1 = acc[wm][wn][half * 2 + 1] * outer_scale;
                            if (g_col + 1 < N) {
                                *reinterpret_cast<float2*>(rptr + g_col) = make_float2(v0, v1);
                            } else if (g_col < N) {
                                rptr[g_col] = v0;
                            }
                        }
                    }
                }
            }
        } else if constexpr (USE_TMA_EPI) {
            int stsm_row8 = lane & 7;
            int stsm_mat  = lane >> 3;
            uint32_t off0 = static_cast<uint32_t>((stsm_row8 << 7) + ((stsm_mat ^ stsm_row8) << 4));
            uint32_t off1 = static_cast<uint32_t>((stsm_row8 << 7) + (((stsm_mat + 4) ^ stsm_row8) << 4));
            int n_byte = (n_t * 128 + warp_n * 64) * 2;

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
                    __syncwarp();
                    if (lane == 0) {
                        int m_row = m_t * TILE_M + rm0 + wm * 16 + half * 8;
                        ptx_tma_store_2d_hint(tmap_c, n_byte, m_row, slot_base, pol_first);
                        ptx_tma_bulk_commit();
                    }
                    ++tma_buf_idx;
                }
            }
        } else {
            gemm_epilogue_stg_bf16<NUM_WM, true>(
                acc, outer_scale, sbase + OFF_SC + static_cast<uint32_t>(wid * 1024),
                gC, M, N, m_t * TILE_M + rm0, n_t * TILE_N + cn0,
                g_lane, t_lane, lane, pol_first, accum_c
            );
        }

        tile_idx = gemm_clc_consumer_next(sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    }

    if constexpr (USE_TMA_EPI) {
        ptx_tma_bulk_wait_read<0>();
    }
}

#define DEFINE_BS_GEMM(NAME, MODE, TM, TMA_EPI) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a, \
    const __grid_constant__ PtxTensorMap tmap_b, \
    const __grid_constant__ PtxTensorMap tmap_c, \
    const uint8_t* __restrict__ gSFA, \
    const uint8_t* __restrict__ gSFB, \
    const uint32_t* __restrict__ gE, \
    __nv_bfloat16* __restrict__ gC, \
    const float* __restrict__ sA_pair, \
    const float* __restrict__ sB_pair, \
    float outer_scale_const, \
    int M, int N, int num_k_tiles, \
    int k_start, int k_end, \
    int num_m_tiles, int num_n_tiles, int total_tiles, \
    int swz_grp, int sweep_m, int pol_flags, int accum_c \
) { \
    mt_gemm_blockscaled_impl<MODE, TM, TMA_EPI>( \
        &tmap_a, &tmap_b, &tmap_c, gSFA, gSFB, gE, gC, sA_pair, sB_pair, outer_scale_const, \
        M, N, num_k_tiles, k_start, k_end, num_m_tiles, num_n_tiles, total_tiles, \
        swz_grp, sweep_m, pol_flags, accum_c); \
}

DEFINE_BS_GEMM(mt_gemm_nvfp4_d_256_tma,  0, 256, true)
DEFINE_BS_GEMM(mt_gemm_nvfp4_d_256_stg,  0, 256, false)
DEFINE_BS_GEMM(mt_gemm_nvfp4_d_128_stg,  0, 128, false)
DEFINE_BS_GEMM(mt_gemm_nvfp4_sp_256_tma, 1, 256, true)
DEFINE_BS_GEMM(mt_gemm_nvfp4_sp_256_stg, 1, 256, false)
DEFINE_BS_GEMM(mt_gemm_nvfp4_sp_128_stg, 1, 128, false)
DEFINE_BS_GEMM(mt_gemm_mxfp8_d_256_tma,  2, 256, true)
DEFINE_BS_GEMM(mt_gemm_mxfp8_d_256_stg,  2, 256, false)
DEFINE_BS_GEMM(mt_gemm_mxfp8_d_128_stg,  2, 128, false)
DEFINE_BS_GEMM(mt_gemm_mxfp8_sp_256_tma, 3, 256, true)
DEFINE_BS_GEMM(mt_gemm_mxfp8_sp_256_stg, 3, 256, false)
DEFINE_BS_GEMM(mt_gemm_mxfp8_sp_128_stg, 3, 128, false)

#define DEFINE_BS_GEMM_SK(NAME, MODE, TM) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a, \
    const __grid_constant__ PtxTensorMap tmap_b, \
    const __grid_constant__ PtxTensorMap tmap_c, \
    const uint8_t* __restrict__ gSFA, \
    const uint8_t* __restrict__ gSFB, \
    const uint32_t* __restrict__ gE, \
    __nv_bfloat16* __restrict__ gC, \
    const float* __restrict__ sA_pair, \
    const float* __restrict__ sB_pair, \
    float outer_scale_const, \
    int M, int N, int num_k_tiles, \
    int split_k, int unused_kend, \
    int num_m_tiles, int num_n_tiles, int total_tiles, \
    int swz_grp, int sweep_m, int pol_flags, int accum_c \
) { \
    mt_gemm_blockscaled_impl<MODE, TM, false, true>( \
        &tmap_a, &tmap_b, &tmap_c, gSFA, gSFB, gE, gC, sA_pair, sB_pair, outer_scale_const, \
        M, N, num_k_tiles, split_k, unused_kend, num_m_tiles, num_n_tiles, total_tiles, \
        swz_grp, sweep_m, pol_flags, accum_c); \
}

DEFINE_BS_GEMM_SK(mt_gemm_nvfp4_d_256_sk, 0, 256)
DEFINE_BS_GEMM_SK(mt_gemm_nvfp4_d_128_sk, 0, 128)
DEFINE_BS_GEMM_SK(mt_gemm_mxfp8_d_256_sk, 2, 256)
DEFINE_BS_GEMM_SK(mt_gemm_mxfp8_d_128_sk, 2, 128)

// Vectorized FP32 Split-K partial reduction -> BF16 (optional in-place accum_c=1).
extern "C" __global__ void mt_splitk_reduce_f32_to_bf16(
    const float* __restrict__ partials,
    __nv_bfloat16* __restrict__ out,
    int64_t MN, int split_k, int accum_c
) {
    int64_t idx4 = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
    if (idx4 + 3 < MN && ((MN & 3) == 0)) {
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int k = 0; k < split_k; ++k) {
            float4 v = *reinterpret_cast<const float4*>(partials + static_cast<int64_t>(k) * MN + idx4);
            s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w;
        }
        uint2 dst_v;
        if (accum_c) {
            uint2 prev = *reinterpret_cast<const uint2*>(out + idx4);
            float p0, p1, p2, p3;
            bf16x2_to_f32x2(prev.x, p0, p1);
            bf16x2_to_f32x2(prev.y, p2, p3);
            dst_v.x = f32x2_to_bf16x2(s0 + p0, s1 + p1);
            dst_v.y = f32x2_to_bf16x2(s2 + p2, s3 + p3);
        } else {
            dst_v.x = f32x2_to_bf16x2(s0, s1);
            dst_v.y = f32x2_to_bf16x2(s2, s3);
        }
        *reinterpret_cast<uint2*>(out + idx4) = dst_v;
    } else {
        for (int64_t i = idx4; i < idx4 + 4 && i < MN; ++i) {
            float s = accum_c ? __bfloat162float(out[i]) : 0.0f;
            for (int k = 0; k < split_k; ++k) s += partials[static_cast<int64_t>(k) * MN + i];
            out[i] = __float2bfloat16(s);
        }
    }
}
