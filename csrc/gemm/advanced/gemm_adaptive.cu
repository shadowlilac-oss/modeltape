// SM121A (Blackwell GB10) Persistent Warp-Specialized CLC Adaptive 1.25-Pass NVFP4 GEMM
// Pass 1: OMMA.SF.SP.168128 on Top-2 (A_top2, SFA_top2, E_top2) x Dense B (1x32 UE4M3).
// Pass 2 (conditional on per-(m_tile, k_tile) pass2_scale > 0):
//   - Prefetched A_bot2 & SFA_bot2 by TMA Producer Warp 8
//   - ZERO-BANDWIDTH 3-SASS-op SWAR E_bot2 = ptx_swar_complement_meta_u32(e_r[wm])
//   - Hot-in-SMEM B + hot-in-register sfb_r reuse
//   - Overflow-safe SM12x PTX 9.2 VIADD.U8x4 + VIMNMX.U8x4 Russian-Roulette scale shift!
// Zero spills, <= 99 KB SMEM, supports TILE_M=128 (73 KB disjoint sA2/sC) & TILE_M=256 (97 KB).
#include "gemm/gemm_common.cuh"

template <int TILE_M>
__device__ __forceinline__ void mt_gemm_nvfp4_adaptive_impl(
    const PtxTensorMap* tmap_a,
    const PtxTensorMap* tmap_a2,
    const PtxTensorMap* tmap_b,
    const uint8_t* __restrict__ gSFA,
    const uint8_t* __restrict__ gSFA2,
    const uint8_t* __restrict__ gSFB,
    const uint32_t* __restrict__ gE,
    const float* __restrict__ gPass2Scale,
    __nv_bfloat16* __restrict__ gC,
    const float* __restrict__ sA_pair,
    const float* __restrict__ sB_pair,
    float outer_scale_const,
    int M, int N, int num_k_tiles,
    int num_m_tiles, int num_n_tiles, int total_tiles,
    int swz_grp, int sweep_m
) {
    (void)total_tiles;
    ptx_pragma_mma_throughput();

    constexpr int  TILE_N    = 128;
    constexpr int  A_K_BYTES = 64;
    constexpr int  B_K_BYTES = 128;
    constexpr int  SF_ROW_B  = 8;
    constexpr int  E_ROW_B   = 16;
    constexpr int  AB_STAGES = 2;
    constexpr int  NUM_WM    = (TILE_M / 4) / 16;
    constexpr int  WARP_M_ST = TILE_M / 4;
    constexpr int  A_SWZ     = 0x180;
    constexpr int  B_SWZ     = 0x380;
    constexpr bool ALIAS_SC  = (TILE_M == 256);

    constexpr int A_STG_B   = TILE_M * A_K_BYTES;
    constexpr int B_STG_B   = TILE_N * B_K_BYTES;
    constexpr int SFA_STG_B = TILE_M * SF_ROW_B;
    constexpr int SFB_STG_B = TILE_N * SF_ROW_B;
    constexpr int E_STG_B   = TILE_M * E_ROW_B;
    constexpr int SC_BYTES  = 8192;

    // Layout: TILE_M=128 -> ~75 KB (sA2 & sC disjoint); TILE_M=256 -> ~98 KB (sA2 aliases sC via epi_done_mb)
    constexpr uint32_t OFF_A        = 0u;
    constexpr uint32_t OFF_B        = OFF_A + AB_STAGES * A_STG_B;
    constexpr uint32_t OFF_A2       = OFF_B + AB_STAGES * B_STG_B;
    constexpr uint32_t OFF_SC       = ALIAS_SC ? OFF_A2 : (OFF_A2 + A_STG_B);
    constexpr uint32_t OFF_SFA      = ALIAS_SC ? (OFF_A2 + A_STG_B) : (OFF_SC + SC_BYTES);
    constexpr uint32_t OFF_SFA2     = OFF_SFA + AB_STAGES * SFA_STG_B;
    constexpr uint32_t OFF_SFB      = OFF_SFA2 + SFA_STG_B;
    constexpr uint32_t OFF_E        = OFF_SFB + AB_STAGES * SFB_STG_B;
    constexpr uint32_t OFF_META     = (OFF_E + AB_STAGES * E_STG_B + 127u) & ~127u;
    constexpr uint32_t OFF_FULL_MB  = OFF_META;
    constexpr uint32_t OFF_EMPTY_MB = OFF_FULL_MB + AB_STAGES * 8u;
    constexpr uint32_t OFF_CLC_MB   = OFF_EMPTY_MB + AB_STAGES * 8u;
    constexpr uint32_t OFF_CLCT_MB  = OFF_CLC_MB + 16u;
    constexpr uint32_t OFF_CLCD_MB  = OFF_CLCT_MB + 16u;
    constexpr uint32_t OFF_P2F_MB   = OFF_CLCD_MB + 16u;
    constexpr uint32_t OFF_P2E_MB   = OFF_P2F_MB + 8u;
    constexpr uint32_t OFF_EPI_MB   = OFF_P2E_MB + 8u;
    constexpr uint32_t OFF_CLC_RESP = (OFF_EPI_MB + 8u + 15u) & ~15u;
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
            1u, 8u
        );
        ptx_mbar_init(sbase + OFF_P2F_MB, 1u);
        ptx_mbar_init(sbase + OFF_P2E_MB, 8u);
        if constexpr (ALIAS_SC) ptx_mbar_init(sbase + OFF_EPI_MB, 8u);
        ptx_fence_mbarrier_init_cluster();
    }
    __syncthreads();

    if (wid >= 8) {
        ptx_setmaxnreg_dec<40>();
        if (wid == 8) {
            uint64_t pol_last = ptx_createpolicy_l2_evict_last();
            constexpr uint32_t TOTAL_TX = static_cast<uint32_t>(A_STG_B + B_STG_B + SFA_STG_B + SFB_STG_B + E_STG_B);
            constexpr uint32_t P2_TX    = static_cast<uint32_t>(A_STG_B + SFA_STG_B);
            uint64_t sfa_gbase  = reinterpret_cast<uint64_t>(gSFA);
            uint64_t sfa2_gbase = reinterpret_cast<uint64_t>(gSFA2);
            uint64_t sfb_gbase  = reinterpret_cast<uint64_t>(gSFB);
            uint64_t e_gbase    = reinterpret_cast<uint64_t>(gE);

            int p_idx = 0, p_par = 0, p_cnt = 0;
            int p2_in_flight = 0;
            uint32_t p2_empty_par = 0u;
            uint32_t epi_par = 0u;

            int tile_id = static_cast<int>(blockIdx.x);
            int seq = 0;
            uint32_t clc_par0 = 0u, clc_par1 = 0u, done_par0 = 0u, done_par1 = 0u;

            if (ptx_elect_sync()) {
                gemm_clc_producer_start(
                    sbase + OFF_CLC_MB, sbase + OFF_CLCT_MB, sbase + OFF_CLC_RESP, clc_tile_id_ptr, tile_id
                );
            }
            ptx_bar_warp_sync();
            ptx_pdl_wait();

            while (tile_id >= 0) {
                if constexpr (ALIAS_SC) {
                    if (seq > 0 && ptx_elect_sync()) {
                        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_EPI_MB, epi_par);
                        epi_par ^= 1u;
                    }
                    ptx_bar_warp_sync();
                }
                int m_tile, n_tile;
                ptx_serpentine_tile_2d(tile_id, num_m_tiles, num_n_tiles, swz_grp, sweep_m, m_tile, n_tile);

                for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
                    uint64_t tm = static_cast<uint64_t>(m_tile) * num_k_tiles + k_tile;
                    uint64_t tn = static_cast<uint64_t>(n_tile) * num_k_tiles + k_tile;
                    if (ptx_elect_sync()) {
                        if (p_cnt >= AB_STAGES) {
                            ptx_mbar_wait_parity_acquire_cta(
                                sbase + OFF_EMPTY_MB + static_cast<uint32_t>(p_idx) * 8u,
                                static_cast<uint32_t>(p_par ^ 1)
                            );
                        }
                        uint32_t bar = sbase + OFF_FULL_MB + static_cast<uint32_t>(p_idx) * 8u;
                        ptx_mbar_arrive_expect_tx_release_cta(bar, TOTAL_TX);
                        ptx_tma_load_2d_hint(sbase + OFF_A + p_idx * A_STG_B, tmap_a, k_tile * A_K_BYTES, m_tile * TILE_M, bar, pol_last);
                        ptx_tma_load_2d_hint(sbase + OFF_B + p_idx * B_STG_B, tmap_b, k_tile * B_K_BYTES, n_tile * TILE_N, bar, pol_last);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFA + p_idx * SFA_STG_B, sfa_gbase + tm * SFA_STG_B, SFA_STG_B, bar, pol_last);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFB + p_idx * SFB_STG_B, sfb_gbase + tn * SFB_STG_B, SFB_STG_B, bar, pol_last);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_E   + p_idx * E_STG_B,   e_gbase   + tm * E_STG_B,   E_STG_B,   bar, pol_last);

                        // Conditional Pass-2 prefetch for high-residual (m_tile, k_tile) blocks only
                        if (gPass2Scale[tm] > 0.0f) {
                            if (p2_in_flight) {
                                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_P2E_MB, p2_empty_par);
                                p2_empty_par ^= 1u;
                            }
                            p2_in_flight = 1;
                            uint32_t p2b = sbase + OFF_P2F_MB;
                            ptx_mbar_arrive_expect_tx_release_cta(p2b, P2_TX);
                            ptx_tma_load_2d_hint(sbase + OFF_A2, tmap_a2, k_tile * A_K_BYTES, m_tile * TILE_M, p2b, pol_last);
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFA2, sfa2_gbase + tm * SFA_STG_B, SFA_STG_B, p2b, pol_last);
                        }
                    }
                    ptx_bar_warp_sync();
                    ++p_cnt;
                    ++p_idx;
                    if (p_idx == AB_STAGES) { p_idx = 0; p_par ^= 1; }
                }

                tile_id = gemm_clc_producer_next(
                    sbase + OFF_CLC_MB, sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, sbase + OFF_CLC_RESP,
                    clc_tile_id_ptr, lane, seq, clc_par0, clc_par1, done_par0, done_par1
                );
            }
            ptx_pdl_launch_dependents();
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
    int b_lcol = ((lane >> 3) & 3) * 16;

    uint32_t alin0 = static_cast<uint32_t>((rm0 + a_lrow) * A_K_BYTES + a_lcol);
    uint32_t a_swz = alin0 ^ ((alin0 & A_SWZ) >> 3);
    uint32_t a_base  = sbase + OFF_A  + a_swz;
    uint32_t a2_base = sbase + OFF_A2 + a_swz;
    uint32_t blin0 = static_cast<uint32_t>((cn0 + b_lrow) * B_K_BYTES + b_lcol);
    uint32_t b_base = sbase + OFF_B + (blin0 ^ ((blin0 & B_SWZ) >> 3));

    uint32_t sfa_off = static_cast<uint32_t>((rm0 + t1 * 16 + g_lane + 8 * t0) * SF_ROW_B);
    uint32_t sfa_base  = sbase + OFF_SFA  + sfa_off;
    uint32_t sfa2_base = sbase + OFF_SFA2 + sfa_off;
    uint32_t sfb_base  = sbase + OFF_SFB  + static_cast<uint32_t>((cn0 + t_lane * 8 + g_lane) * SF_ROW_B);
    uint32_t e_base    = sbase + OFF_E    + static_cast<uint32_t>(((rm0 + g_lane + 8 * t0) * 4 + t1) * 4);

    int c_idx = 0;
    uint32_t c_par = 0u;
    uint32_t p2_par = 0u;
    int c_seq = 0;

    int tile_idx = gemm_clc_consumer_next(sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    ptx_pdl_wait();

    float acc[NUM_WM][8][4];
    uint32_t a_frg[NUM_WM][4];
    uint32_t b_buf[2][4];
    uint32_t sfa_r[NUM_WM / 2];
    uint32_t sfb_r[2];
    uint32_t e_r[NUM_WM];

    while (tile_idx >= 0) {
        int m_t, n_t;
        ptx_serpentine_tile_2d(tile_idx, num_m_tiles, num_n_tiles, swz_grp, sweep_m, m_t, n_t);

        #pragma unroll
        for (int wm = 0; wm < NUM_WM; ++wm)
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn)
                acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;

        #pragma unroll 1
        for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_FULL_MB + static_cast<uint32_t>(c_idx) * 8u, c_par);
            uint32_t stg = ptx_smem_epoch_u32(static_cast<uint32_t>(c_idx));

            float p2_sc = gPass2Scale[static_cast<int64_t>(m_t) * num_k_tiles + k_tile];
            if (p2_sc > 0.0f) {
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_P2F_MB, p2_par);
                p2_par ^= 1u;
            }

            ptx_static_for<2>([&](auto kb_c) {
                constexpr int kb = kb_c.value;
                uint32_t a_kb   = ((kb == 0) ? a_base : (a_base ^ static_cast<uint32_t>(A_K_BYTES / 2))) + stg * A_STG_B;
                uint32_t b_kb   = ((kb == 0) ? b_base : (b_base ^ static_cast<uint32_t>(B_K_BYTES / 2))) + stg * B_STG_B;
                uint32_t sfa_kb = sfa_base + stg * SFA_STG_B + static_cast<uint32_t>(kb * 4);
                uint32_t sfb_kb = sfb_base + stg * SFB_STG_B + static_cast<uint32_t>(kb * 4);
                uint32_t e_kb   = e_base   + stg * E_STG_B   + static_cast<uint32_t>(kb * 8);

                #pragma unroll
                for (int wm = 0; wm < NUM_WM; ++wm) {
                    ptx_ldmatrix_x4_saddr(a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3], a_kb + wm * (16 * A_K_BYTES));
                    e_r[wm] = ptx_lds_u32(e_kb + wm * (16 * E_ROW_B));
                }
                #pragma unroll
                for (int wp = 0; wp < NUM_WM / 2; ++wp)
                    sfa_r[wp] = ptx_lds_u32(sfa_kb + wp * (32 * SF_ROW_B));
                sfb_r[0] = ptx_lds_u32(sfb_kb);
                sfb_r[1] = ptx_lds_u32(sfb_kb + 32 * SF_ROW_B);

                // Pass 1: Top-2 sparse 4:8 OMMA.SF.SP.168128
                ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_kb);
                ptx_static_for<8>([&](auto wn_c) {
                    constexpr int wn = wn_c.value;
                    constexpr int cur = wn & 1;
                    constexpr int nxt = cur ^ 1;
                    if constexpr (wn + 1 < 8) {
                        ptx_ldmatrix_x4_saddr(b_buf[nxt][0], b_buf[nxt][1], b_buf[nxt][2], b_buf[nxt][3], b_kb + (wn + 1) * (8 * B_K_BYTES));
                    }
                    uint32_t sfb_reg = sfb_r[wn >> 2];
                    ptx_static_for<NUM_WM>([&](auto wm_c) {
                        constexpr int wm = wm_c.value;
                        ptx_omma_sf_sp_168128<0, wm & 1, 0, wn & 3>(
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                            a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                            b_buf[cur][0], b_buf[cur][1], b_buf[cur][2], b_buf[cur][3],
                            e_r[wm], sfa_r[wm >> 1], sfb_reg
                        );
                    });
                });

                // Pass 2: Conditional zero-BW SWAR complement E_bot2 + hot-B/sfb reuse!
                if (p2_sc > 0.0f) {
                    uint32_t a2_kb   = (kb == 0) ? a2_base : (a2_base ^ static_cast<uint32_t>(A_K_BYTES / 2));
                    uint32_t sfa2_kb = sfa2_base + static_cast<uint32_t>(kb * 4);
                    #pragma unroll
                    for (int wm = 0; wm < NUM_WM; ++wm) {
                        ptx_ldmatrix_x4_saddr(a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3], a2_kb + wm * (16 * A_K_BYTES));
                        e_r[wm] = ptx_swar_complement_meta_u32(e_r[wm]);
                    }
                    #pragma unroll
                    for (int wp = 0; wp < NUM_WM / 2; ++wp) {
                        uint32_t sf2_v = ptx_lds_u32(sfa2_kb + wp * (32 * SF_ROW_B));
                        if (p2_sc != 1.0f) {
                            uint32_t delta = ptx_f32_exp_delta_u8x4<false>(p2_sc);
                            sf2_v = ptx_simd_u8x4_min(ptx_simd_u8x4_add(sf2_v, delta), 0x7e7e7e7eu);
                        }
                        sfa_r[wp] = sf2_v;
                    }
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_kb);
                    ptx_static_for<8>([&](auto wn_c) {
                        constexpr int wn = wn_c.value;
                        constexpr int cur = wn & 1;
                        constexpr int nxt = cur ^ 1;
                        if constexpr (wn + 1 < 8) {
                            ptx_ldmatrix_x4_saddr(b_buf[nxt][0], b_buf[nxt][1], b_buf[nxt][2], b_buf[nxt][3], b_kb + (wn + 1) * (8 * B_K_BYTES));
                        }
                        uint32_t sfb_reg = sfb_r[wn >> 2];
                        ptx_static_for<NUM_WM>([&](auto wm_c) {
                            constexpr int wm = wm_c.value;
                            ptx_omma_sf_sp_168128<0, wm & 1, 0, wn & 3>(
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], b_buf[cur][2], b_buf[cur][3],
                                e_r[wm], sfa_r[wm >> 1], sfb_reg
                            );
                        });
                    });
                    if constexpr (kb == 1) {
                        ptx_bar_warp_sync();
                        if (ptx_elect_sync()) ptx_mbar_arrive_release_cta(sbase + OFF_P2E_MB);
                    }
                }
            });

            ptx_bar_warp_sync();
            if (ptx_elect_sync()) {
                ptx_mbar_arrive_release_cta(sbase + OFF_EMPTY_MB + static_cast<uint32_t>(c_idx) * 8u);
            }
            ++c_idx;
            if (c_idx == AB_STAGES) { c_idx = 0; c_par ^= 1u; }
        }

        if constexpr (ALIAS_SC) ptx_bar_sync(1, 256);

        float outer_scale = outer_scale_const
            * (sA_pair ? sA_pair[0] : 1.0f)
            * (sB_pair ? sB_pair[0] : 1.0f);
        uint64_t pol_first = ptx_createpolicy_l2_evict_first();

        gemm_epilogue_stg_bf16<NUM_WM, true>(
            acc, outer_scale, sbase + OFF_SC + static_cast<uint32_t>(wid * 1024),
            gC, M, N, m_t * TILE_M + rm0, n_t * TILE_N + cn0,
            g_lane, t_lane, lane, pol_first
        );

        if constexpr (ALIAS_SC) {
            ptx_bar_warp_sync();
            if (ptx_elect_sync()) ptx_mbar_arrive_release_cta(sbase + OFF_EPI_MB);
        }

        tile_idx = gemm_clc_consumer_next(sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    }
    ptx_pdl_launch_dependents();
}

#define DEFINE_ADAPTIVE_GEMM(NAME, TM) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a, \
    const __grid_constant__ PtxTensorMap tmap_a2, \
    const __grid_constant__ PtxTensorMap tmap_b, \
    const uint8_t* __restrict__ gSFA, \
    const uint8_t* __restrict__ gSFA2, \
    const uint8_t* __restrict__ gSFB, \
    const uint32_t* __restrict__ gE, \
    const float* __restrict__ gPass2Scale, \
    __nv_bfloat16* __restrict__ gC, \
    const float* __restrict__ sA_pair, \
    const float* __restrict__ sB_pair, \
    float outer_scale_const, \
    int M, int N, int num_k_tiles, \
    int num_m_tiles, int num_n_tiles, int total_tiles, \
    int swz_grp, int sweep_m \
) { \
    mt_gemm_nvfp4_adaptive_impl<TM>( \
        &tmap_a, &tmap_a2, &tmap_b, gSFA, gSFA2, gSFB, gE, gPass2Scale, gC, \
        sA_pair, sB_pair, outer_scale_const, M, N, num_k_tiles, \
        num_m_tiles, num_n_tiles, total_tiles, swz_grp, sweep_m); \
}

DEFINE_ADAPTIVE_GEMM(mt_gemm_nvfp4_adaptive_128, 128)
DEFINE_ADAPTIVE_GEMM(mt_gemm_nvfp4_adaptive_256, 256)
