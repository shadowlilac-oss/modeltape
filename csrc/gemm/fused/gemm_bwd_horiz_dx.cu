// SM121A (Blackwell GB10) Persistent Backward Horizontal K-Concatenated dX GEMM Engine (G=2 or G=3):
//   dX[M, K] = sum_{g=0}^{G-1} dY_g[M, N_g] @ W_g[N_g, K] in ONE persistent CLC launch
//   (FP32 register sum across all G segments, zero intermediate dX BF16 RMW, cures narrow-K TMA collapse).
// Supports MODE 0 (Dense NVFP4), MODE 2 (Dense MXFP8), MODE 5 (NVFP4 UE8M0), TM in {128, 256}. 0B spills.
#include "gemm/fused/gemm_horiz_common.cuh"

template <int MODE, int TILE_M, bool USE_TMA_EPI>
__device__ __forceinline__ void mt_gemm_kcat_impl(
    const PtxTensorMap* tmap_a0, const PtxTensorMap* tmap_a1, const PtxTensorMap* tmap_a2,
    const PtxTensorMap* tmap_b0, const PtxTensorMap* tmap_b1, const PtxTensorMap* tmap_b2,
    const PtxTensorMap* tmap_c,
    const uint8_t* __restrict__ gSFA0, const uint8_t* __restrict__ gSFA1, const uint8_t* __restrict__ gSFA2,
    const uint8_t* __restrict__ gSFB0, const uint8_t* __restrict__ gSFB1, const uint8_t* __restrict__ gSFB2,
    __nv_bfloat16* __restrict__ gC,
    const float* __restrict__ sA0, const float* __restrict__ sA1, const float* __restrict__ sA2,
    const float* __restrict__ sB0, const float* __restrict__ sB1, const float* __restrict__ sB2,
    int M, int N,
    int num_kt0, int num_kt1, int num_kt2,
    int num_m_tiles, int num_n_tiles,
    int swz_grp, int sweep_m, int pol_flags, int accum_c
) {
    ptx_pragma_mma_throughput();
    using L = GemmHorizLayout<MODE, TILE_M, USE_TMA_EPI>;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int* clc_tile_id_ptr = reinterpret_cast<int*>(smem_raw + L::OFF_CLC_TID);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_seg = (num_kt2 > 0) ? 3 : 2;

    if (tid == 0) {
        gemm_clc_init_mbars<L::AB_STAGES>(
            sbase + L::OFF_FULL_MB, sbase + L::OFF_EMPTY_MB,
            sbase + L::OFF_CLC_MB, sbase + L::OFF_CLCT_MB, sbase + L::OFF_CLCD_MB,
            1u, 8u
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

            int p_idx = 0, p_par = 0, p_cnt = 0;
            int tile_id = static_cast<int>(blockIdx.x);
            int seq = 0;
            uint32_t clc_par0 = 0u, clc_par1 = 0u, done_par0 = 0u, done_par1 = 0u;

            if (ptx_elect_sync()) {
                gemm_clc_producer_start(
                    sbase + L::OFF_CLC_MB, sbase + L::OFF_CLCT_MB, sbase + L::OFF_CLC_RESP, clc_tile_id_ptr, tile_id
                );
            }
            ptx_bar_warp_sync();
            ptx_pdl_wait();

            while (tile_id >= 0) {
                int m_tile, n_tile;
                ptx_serpentine_tile_2d(tile_id, num_m_tiles, num_n_tiles, swz_grp, sweep_m, m_tile, n_tile);

                for (int g = 0; g < n_seg; ++g) {
                    const PtxTensorMap* ta = (g == 0) ? tmap_a0 : ((g == 1) ? tmap_a1 : tmap_a2);
                    const PtxTensorMap* tb = (g == 0) ? tmap_b0 : ((g == 1) ? tmap_b1 : tmap_b2);
                    uint64_t sfa_gb = reinterpret_cast<uint64_t>((g == 0) ? gSFA0 : ((g == 1) ? gSFA1 : gSFA2));
                    uint64_t sfb_gb = reinterpret_cast<uint64_t>((g == 0) ? gSFB0 : ((g == 1) ? gSFB1 : gSFB2));
                    int nkt_g = (g == 0) ? num_kt0 : ((g == 1) ? num_kt1 : num_kt2);

                    for (int k_tile = 0; k_tile < nkt_g; ++k_tile) {
                        gemm_horiz_producer_issue_k_tile<L, TILE_M>(
                            sbase, ta, tb, sfa_gb, sfb_gb,
                            m_tile, n_tile, k_tile, nkt_g, pol_a, pol_b, p_idx, p_par, p_cnt
                        );
                    }
                }

                tile_id = gemm_clc_producer_next(
                    sbase + L::OFF_CLC_MB, sbase + L::OFF_CLCT_MB, sbase + L::OFF_CLCD_MB, sbase + L::OFF_CLC_RESP,
                    clc_tile_id_ptr, lane, seq, clc_par0, clc_par1, done_par0, done_par1
                );
            }
            ptx_pdl_launch_dependents();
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

    int rm0 = warp_m * L::WARP_M_ST;
    int cn0 = warp_n * 64;
    int a_lrow = lane & 15;
    int a_lcol = ((lane >> 4) & 1) * 16;
    int b_lrow = lane & 7;
    int b_lcol = ((lane >> 3) & 1) * 16;

    uint32_t alin0 = static_cast<uint32_t>((rm0 + a_lrow) * L::A_K_BYTES + a_lcol);
    uint32_t a_base = sbase + L::OFF_A + (alin0 ^ ((alin0 & L::A_SWZ) >> 3));
    uint32_t blin0 = static_cast<uint32_t>((cn0 + b_lrow) * L::B_K_BYTES + b_lcol);
    uint32_t b_base = sbase + L::OFF_B + (blin0 ^ ((blin0 & L::B_SWZ) >> 3));
    uint32_t sfa_base = sbase + L::OFF_SFA + static_cast<uint32_t>((rm0 + t1 * 16 + g_lane + 8 * t0) * L::SF_ROW_B);
    uint32_t sfb_base = sbase + L::OFF_SFB + static_cast<uint32_t>((cn0 + t_lane * 8 + g_lane) * L::SF_ROW_B);

    int c_idx = 0;
    uint32_t c_par = 0u;
    int c_seq = 0;
    int tma_buf_idx = 0;

    int tile_idx = gemm_clc_consumer_next(sbase + L::OFF_CLCT_MB, sbase + L::OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    ptx_pdl_wait();

    float acc[L::NUM_WM][8][4];
    uint32_t a_frg[L::NUM_WM][4];
    uint32_t b_buf[2][2];
    uint32_t sfa_r[L::NUM_WM / 2];
    uint32_t sfb_r[2];

    while (tile_idx >= 0) {
        #pragma unroll
        for (int wm = 0; wm < L::NUM_WM; ++wm)
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn)
                acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;

        float prev_sc = 1.0f;
        #pragma unroll 1
        for (int g = 0; g < n_seg; ++g) {
            int nkt_g = (g == 0) ? num_kt0 : ((g == 1) ? num_kt1 : num_kt2);
            if constexpr (MODE == 0) {
                const float* sa_p = (g == 0) ? sA0 : ((g == 1) ? sA1 : sA2);
                const float* sb_p = (g == 0) ? sB0 : ((g == 1) ? sB1 : sB2);
                float cur_sc = fmaxf((sa_p ? sa_p[0] : 1.0f) * (sb_p ? sb_p[0] : 1.0f), 1e-24f);
                if (g > 0) {
                    float ratio = prev_sc / cur_sc;
                    #pragma unroll
                    for (int wm = 0; wm < L::NUM_WM; ++wm)
                        #pragma unroll
                        for (int wn = 0; wn < 8; ++wn) {
                            acc[wm][wn][0] *= ratio;
                            acc[wm][wn][1] *= ratio;
                            acc[wm][wn][2] *= ratio;
                            acc[wm][wn][3] *= ratio;
                        }
                }
                prev_sc = cur_sc;
            }

            #pragma unroll 1
            for (int k_tile = 0; k_tile < nkt_g; ++k_tile) {
                gemm_horiz_consumer_mma_k_tile<MODE, L>(
                    sbase, a_base, b_base, sfa_base, sfb_base,
                    acc, a_frg, b_buf, sfa_r, sfb_r, c_idx, c_par
                );
            }
        }

        int m_t, n_t;
        ptx_serpentine_tile_2d(tile_idx, num_m_tiles, num_n_tiles, swz_grp, sweep_m, m_t, n_t);
        float outer_scale = (MODE == 0) ? prev_sc : 1.0f;
        uint64_t pol_first = ptx_createpolicy_l2_evict_first();

        if constexpr (USE_TMA_EPI) {
            gemm_horiz_epilogue_tma_bf16<L::NUM_WM, TILE_M, L::OFF_SC, true>(
                acc, outer_scale, sbase, tmap_c, m_t, n_t, rm0, wid, warp_n, lane, pol_first, accum_c, tma_buf_idx
            );
        } else {
            gemm_epilogue_stg_bf16<L::NUM_WM, true>(
                acc, outer_scale, sbase + L::OFF_SC + static_cast<uint32_t>(wid * 1024),
                gC, M, N, m_t * TILE_M + rm0, n_t * L::TILE_N + cn0,
                g_lane, t_lane, lane, pol_first, accum_c
            );
        }

        tile_idx = gemm_clc_consumer_next(sbase + L::OFF_CLCT_MB, sbase + L::OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    }

    ptx_pdl_launch_dependents();
    if constexpr (USE_TMA_EPI) {
        ptx_tma_bulk_wait_read<0>();
    }
}

#define DEFINE_KCAT_GEMM(NAME, MODE, TM, TMA_EPI) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a0, \
    const __grid_constant__ PtxTensorMap tmap_a1, \
    const __grid_constant__ PtxTensorMap tmap_a2, \
    const __grid_constant__ PtxTensorMap tmap_b0, \
    const __grid_constant__ PtxTensorMap tmap_b1, \
    const __grid_constant__ PtxTensorMap tmap_b2, \
    const __grid_constant__ PtxTensorMap tmap_c, \
    const uint8_t* __restrict__ gSFA0, const uint8_t* __restrict__ gSFA1, const uint8_t* __restrict__ gSFA2, \
    const uint8_t* __restrict__ gSFB0, const uint8_t* __restrict__ gSFB1, const uint8_t* __restrict__ gSFB2, \
    __nv_bfloat16* __restrict__ gC, \
    const float* __restrict__ sA0, const float* __restrict__ sA1, const float* __restrict__ sA2, \
    const float* __restrict__ sB0, const float* __restrict__ sB1, const float* __restrict__ sB2, \
    int M, int N, int num_kt0, int num_kt1, int num_kt2, \
    int num_m_tiles, int num_n_tiles, int swz_grp, int sweep_m, int pol_flags, int accum_c \
) { \
    mt_gemm_kcat_impl<MODE, TM, TMA_EPI>( \
        &tmap_a0, &tmap_a1, &tmap_a2, &tmap_b0, &tmap_b1, &tmap_b2, &tmap_c, \
        gSFA0, gSFA1, gSFA2, gSFB0, gSFB1, gSFB2, gC, sA0, sA1, sA2, sB0, sB1, sB2, \
        M, N, num_kt0, num_kt1, num_kt2, num_m_tiles, num_n_tiles, swz_grp, sweep_m, pol_flags, accum_c); \
}

DEFINE_KCAT_GEMM(mt_gemm_kcat_nvfp4_d_256_tma, 0, 256, true)
DEFINE_KCAT_GEMM(mt_gemm_kcat_nvfp4_d_256_stg, 0, 256, false)
DEFINE_KCAT_GEMM(mt_gemm_kcat_nvfp4_d_128_stg, 0, 128, false)
DEFINE_KCAT_GEMM(mt_gemm_kcat_mxfp8_d_256_tma, 2, 256, true)
DEFINE_KCAT_GEMM(mt_gemm_kcat_mxfp8_d_256_stg, 2, 256, false)
DEFINE_KCAT_GEMM(mt_gemm_kcat_mxfp8_d_128_stg, 2, 128, false)
DEFINE_KCAT_GEMM(mt_gemm_kcat_nvfp4_e8_256_tma, 5, 256, true)
DEFINE_KCAT_GEMM(mt_gemm_kcat_nvfp4_e8_256_stg, 5, 256, false)
DEFINE_KCAT_GEMM(mt_gemm_kcat_nvfp4_e8_128_stg, 5, 128, false)
