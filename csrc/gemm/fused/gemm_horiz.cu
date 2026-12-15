// SM121A (Blackwell GB10) Persistent Horizontal Sibling GEMM Engine (G=2 or G=3 outputs sharing X).
// Computes Y_g = X @ W_g^T (g in 0..G-1) in ONE persistent CLC kernel launch so shared X stays
// L2-resident across Q/K/V or gate/up while keeping all W_g weights & Y_g outputs strictly separate.
// Supports MODE 0 (Dense NVFP4) & MODE 2 (Dense MXFP8), TM=256 (TMA epilogue) & TM=128 (STG). 0B spills.
#include "gemm/gemm_common.cuh"

template <int MODE, int TILE_M, bool USE_TMA_EPI>
__device__ __forceinline__ void mt_gemm_horiz_impl(
    const PtxTensorMap* tmap_a,
    const PtxTensorMap* tmap_b0, const PtxTensorMap* tmap_b1, const PtxTensorMap* tmap_b2,
    const PtxTensorMap* tmap_c0, const PtxTensorMap* tmap_c1, const PtxTensorMap* tmap_c2,
    const uint8_t* __restrict__ gSFA,
    const uint8_t* __restrict__ gSFB0, const uint8_t* __restrict__ gSFB1, const uint8_t* __restrict__ gSFB2,
    __nv_bfloat16* __restrict__ gC0, __nv_bfloat16* __restrict__ gC1, __nv_bfloat16* __restrict__ gC2,
    const float* __restrict__ sA_pair,
    const float* __restrict__ sB0, const float* __restrict__ sB1, const float* __restrict__ sB2,
    int M, int num_k_tiles, int num_m_tiles,
    int n_tiles0, int n_tiles1, int n_tiles_tot,
    int N0, int N1, int N2,
    int swz_grp, int sweep_m, int pol_flags
) {
    ptx_pragma_mma_throughput();

    constexpr bool IS_MXFP8  = (MODE == 2);
    constexpr int  TILE_N    = 128;
    constexpr int  A_K_BYTES = 64;
    constexpr int  B_K_BYTES = 64;
    constexpr int  SF_ROW_B  = IS_MXFP8 ? 4 : 8;
    constexpr int  AB_STAGES = (TILE_M == 256) ? 3 : 4;
    constexpr int  NUM_WM    = (TILE_M / 4) / 16;
    constexpr int  WARP_M_ST = TILE_M / 4;
    constexpr int  A_SWZ     = 0x180;
    constexpr int  B_SWZ     = 0x180;

    constexpr int A_STG_B   = TILE_M * A_K_BYTES;
    constexpr int B_STG_B   = TILE_N * B_K_BYTES;
    constexpr int SFA_STG_B = TILE_M * SF_ROW_B;
    constexpr int SFB_STG_B = TILE_N * SF_ROW_B;
    constexpr int SC_BYTES  = USE_TMA_EPI ? 16384 : 8192;

    constexpr uint32_t OFF_A        = 0u;
    constexpr uint32_t OFF_B        = OFF_A + AB_STAGES * A_STG_B;
    constexpr uint32_t OFF_SC       = OFF_B + AB_STAGES * B_STG_B;
    constexpr uint32_t OFF_SFA      = OFF_SC + SC_BYTES;
    constexpr uint32_t OFF_SFB      = OFF_SFA + AB_STAGES * SFA_STG_B;
    constexpr uint32_t OFF_META     = (OFF_SFB + AB_STAGES * SFB_STG_B + 127u) & ~127u;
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
            constexpr uint32_t TOTAL_TX = static_cast<uint32_t>(A_STG_B + B_STG_B + SFA_STG_B + SFB_STG_B);
            uint64_t sfa_gbase = reinterpret_cast<uint64_t>(gSFA);
            int n_end1 = n_tiles0 + n_tiles1;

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
                int m_tile, n_tile;
                ptx_serpentine_tile_2d(tile_id, num_m_tiles, n_tiles_tot, swz_grp, sweep_m, m_tile, n_tile);

                const PtxTensorMap* tb;
                uint64_t sfb_gbase;
                int n_loc;
                if (n_tile < n_tiles0) {
                    tb = tmap_b0; sfb_gbase = reinterpret_cast<uint64_t>(gSFB0); n_loc = n_tile;
                } else if (n_tile < n_end1) {
                    tb = tmap_b1; sfb_gbase = reinterpret_cast<uint64_t>(gSFB1); n_loc = n_tile - n_tiles0;
                } else {
                    tb = tmap_b2; sfb_gbase = reinterpret_cast<uint64_t>(gSFB2); n_loc = n_tile - n_end1;
                }

                for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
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
                        ptx_tma_load_2d_hint(sbase + OFF_B + p_idx * B_STG_B, tb,     k_tile * B_K_BYTES, n_loc * TILE_N,  bar, pol_b);
                        uint64_t tm = static_cast<uint64_t>(m_tile) * num_k_tiles + k_tile;
                        uint64_t tn = static_cast<uint64_t>(n_loc)  * num_k_tiles + k_tile;
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFA + p_idx * SFA_STG_B, sfa_gbase + tm * SFA_STG_B, SFA_STG_B, bar, pol_a);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFB + p_idx * SFB_STG_B, sfb_gbase + tn * SFB_STG_B, SFB_STG_B, bar, pol_b);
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
    int b_lcol = ((lane >> 3) & 1) * 16;

    uint32_t alin0 = static_cast<uint32_t>((rm0 + a_lrow) * A_K_BYTES + a_lcol);
    uint32_t a_base = sbase + OFF_A + (alin0 ^ ((alin0 & A_SWZ) >> 3));
    uint32_t blin0 = static_cast<uint32_t>((cn0 + b_lrow) * B_K_BYTES + b_lcol);
    uint32_t b_base = sbase + OFF_B + (blin0 ^ ((blin0 & B_SWZ) >> 3));
    uint32_t sfa_base = sbase + OFF_SFA + static_cast<uint32_t>((rm0 + t1 * 16 + g_lane + 8 * t0) * SF_ROW_B);
    uint32_t sfb_base = sbase + OFF_SFB + static_cast<uint32_t>((cn0 + t_lane * 8 + g_lane) * SF_ROW_B);

    int c_idx = 0;
    uint32_t c_par = 0u;
    int c_seq = 0;
    int tma_buf_idx = 0;
    int n_end1 = n_tiles0 + n_tiles1;

    int tile_idx = gemm_clc_consumer_next(sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, clc_tile_id_ptr, c_seq);

    float acc[NUM_WM][8][4];
    uint32_t a_frg[NUM_WM][4];
    uint32_t b_buf[2][2];
    uint32_t sfa_r[NUM_WM / 2];
    uint32_t sfb_r[2];

    while (tile_idx >= 0) {
        #pragma unroll
        for (int wm = 0; wm < NUM_WM; ++wm)
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn)
                acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;

        #pragma unroll 1
        for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_FULL_MB + static_cast<uint32_t>(c_idx) * 8u, c_par);
            uint32_t stg = ptx_smem_epoch_u32(static_cast<uint32_t>(c_idx));

            ptx_static_for<2>([&](auto kb_c) {
                constexpr int kb = kb_c.value;
                uint32_t a_kb   = ((kb == 0) ? a_base : (a_base ^ static_cast<uint32_t>(A_K_BYTES / 2))) + stg * A_STG_B;
                uint32_t b_kb   = ((kb == 0) ? b_base : (b_base ^ static_cast<uint32_t>(B_K_BYTES / 2))) + stg * B_STG_B;
                uint32_t sfa_kb = sfa_base + stg * SFA_STG_B + (IS_MXFP8 ? 0u : static_cast<uint32_t>(kb * 4));
                uint32_t sfb_kb = sfb_base + stg * SFB_STG_B + (IS_MXFP8 ? 0u : static_cast<uint32_t>(kb * 4));

                #pragma unroll
                for (int wm = 0; wm < NUM_WM; ++wm)
                    ptx_ldmatrix_x4_saddr(a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3], a_kb + wm * (16 * A_K_BYTES));
                if constexpr (!IS_MXFP8 || kb == 0) {
                    #pragma unroll
                    for (int wp = 0; wp < NUM_WM / 2; ++wp)
                        sfa_r[wp] = ptx_lds_u32(sfa_kb + wp * (32 * SF_ROW_B));
                    sfb_r[0] = ptx_lds_u32(sfb_kb);
                    sfb_r[1] = ptx_lds_u32(sfb_kb + 32 * SF_ROW_B);
                }
                ptx_ldmatrix_x2_saddr(b_buf[0][0], b_buf[0][1], b_kb);

                constexpr int BID_SF = IS_MXFP8 ? kb : 0;
                ptx_static_for<8>([&](auto wn_c) {
                    constexpr int wn = wn_c.value;
                    constexpr int cur = wn & 1;
                    constexpr int nxt = cur ^ 1;
                    if constexpr (wn + 1 < 8) {
                        ptx_ldmatrix_x2_saddr(b_buf[nxt][0], b_buf[nxt][1], b_kb + (wn + 1) * (8 * B_K_BYTES));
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
                        } else {
                            ptx_qmma_sf_16832<BID_SF, wm & 1, BID_SF, wn & 3>(
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], sfa_r[wm >> 1], sfb_reg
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

        int m_t, n_t;
        ptx_serpentine_tile_2d(tile_idx, num_m_tiles, n_tiles_tot, swz_grp, sweep_m, m_t, n_t);
        const PtxTensorMap* tc;
        __nv_bfloat16* gC;
        const float* sB;
        int N_g, n_loc;
        if (n_t < n_tiles0) {
            tc = tmap_c0; gC = gC0; sB = sB0; N_g = N0; n_loc = n_t;
        } else if (n_t < n_end1) {
            tc = tmap_c1; gC = gC1; sB = sB1; N_g = N1; n_loc = n_t - n_tiles0;
        } else {
            tc = tmap_c2; gC = gC2; sB = sB2; N_g = N2; n_loc = n_t - n_end1;
        }
        float outer_scale = (sA_pair ? sA_pair[0] : 1.0f) * (sB ? sB[0] : 1.0f);
        uint64_t pol_first = ptx_createpolicy_l2_evict_first();

        if constexpr (USE_TMA_EPI) {
            int stsm_row8 = lane & 7;
            int stsm_mat  = lane >> 3;
            uint32_t off0 = static_cast<uint32_t>((stsm_row8 << 7) + ((stsm_mat ^ stsm_row8) << 4));
            uint32_t off1 = static_cast<uint32_t>((stsm_row8 << 7) + (((stsm_mat + 4) ^ stsm_row8) << 4));
            int n_byte = (n_loc * 128 + warp_n * 64) * 2;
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
                        ptx_tma_store_2d_hint(tc, n_byte, m_row, slot_base, pol_first);
                        ptx_tma_bulk_commit();
                    }
                    ++tma_buf_idx;
                }
            }
        } else {
            gemm_epilogue_stg_bf16<NUM_WM, true>(
                acc, outer_scale, sbase + OFF_SC + static_cast<uint32_t>(wid * 1024),
                gC, M, N_g, m_t * TILE_M + rm0, n_loc * TILE_N + cn0,
                g_lane, t_lane, lane, pol_first, 0
            );
        }

        tile_idx = gemm_clc_consumer_next(sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    }

    if constexpr (USE_TMA_EPI) {
        ptx_tma_bulk_wait_read<0>();
    }
}

#define DEFINE_HORIZ_GEMM(NAME, MODE, TM, TMA_EPI) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a, \
    const __grid_constant__ PtxTensorMap tmap_b0, \
    const __grid_constant__ PtxTensorMap tmap_b1, \
    const __grid_constant__ PtxTensorMap tmap_b2, \
    const __grid_constant__ PtxTensorMap tmap_c0, \
    const __grid_constant__ PtxTensorMap tmap_c1, \
    const __grid_constant__ PtxTensorMap tmap_c2, \
    const uint8_t* __restrict__ gSFA, \
    const uint8_t* __restrict__ gSFB0, \
    const uint8_t* __restrict__ gSFB1, \
    const uint8_t* __restrict__ gSFB2, \
    __nv_bfloat16* __restrict__ gC0, \
    __nv_bfloat16* __restrict__ gC1, \
    __nv_bfloat16* __restrict__ gC2, \
    const float* __restrict__ sA_pair, \
    const float* __restrict__ sB0, \
    const float* __restrict__ sB1, \
    const float* __restrict__ sB2, \
    int M, int num_k_tiles, int num_m_tiles, \
    int n_tiles0, int n_tiles1, int n_tiles_tot, \
    int N0, int N1, int N2, \
    int swz_grp, int sweep_m, int pol_flags \
) { \
    mt_gemm_horiz_impl<MODE, TM, TMA_EPI>( \
        &tmap_a, &tmap_b0, &tmap_b1, &tmap_b2, &tmap_c0, &tmap_c1, &tmap_c2, \
        gSFA, gSFB0, gSFB1, gSFB2, gC0, gC1, gC2, sA_pair, sB0, sB1, sB2, \
        M, num_k_tiles, num_m_tiles, n_tiles0, n_tiles1, n_tiles_tot, \
        N0, N1, N2, swz_grp, sweep_m, pol_flags); \
}

DEFINE_HORIZ_GEMM(mt_gemm_horiz_nvfp4_d_256_tma, 0, 256, true)
DEFINE_HORIZ_GEMM(mt_gemm_horiz_nvfp4_d_256_stg, 0, 256, false)
DEFINE_HORIZ_GEMM(mt_gemm_horiz_nvfp4_d_128_stg, 0, 128, false)
DEFINE_HORIZ_GEMM(mt_gemm_horiz_mxfp8_d_256_tma, 2, 256, true)
DEFINE_HORIZ_GEMM(mt_gemm_horiz_mxfp8_d_256_stg, 2, 256, false)
DEFINE_HORIZ_GEMM(mt_gemm_horiz_mxfp8_d_128_stg, 2, 128, false)
