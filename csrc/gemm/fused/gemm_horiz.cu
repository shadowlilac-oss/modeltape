// SM121A (Blackwell GB10) Persistent Horizontal Sibling GEMM Engine (G=2 or G=3 outputs sharing X).
// Computes Y_g = X @ W_g^T (g in 0..G-1) in ONE persistent CLC kernel launch so shared X stays
// L2-resident across Q/K/V or gate/up while keeping all W_g weights & Y_g outputs strictly separate.
// Supports MODE 0 (Dense NVFP4), MODE 2 (Dense MXFP8), MODE 5 (NVFP4 UE8M0), TM in {128, 256}. 0B spills.
#include "gemm/fused/gemm_horiz_common.cuh"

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
    using L = GemmHorizLayout<MODE, TILE_M, USE_TMA_EPI>;

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int* clc_tile_id_ptr = reinterpret_cast<int*>(smem_raw + L::OFF_CLC_TID);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid == 0) {
        gemm_clc_init_mbars<L::AB_STAGES>(
            sbase + L::OFF_FULL_MB, sbase + L::OFF_EMPTY_MB,
            sbase + L::OFF_CLC_MB, sbase + L::OFF_CLCT_MB, sbase + L::OFF_CLCD_MB,
            1u, 8u
        );
    }
    __syncthreads();

    if (wid >= 8) {
        ptx_setmaxnreg_dec<24>();
        if (wid == 8) {
            uint64_t pol_last  = ptx_createpolicy_l2_evict_last();
            uint64_t pol_first = ptx_createpolicy_l2_evict_first();
            uint64_t pol_a = (pol_flags & 1) ? pol_last : pol_first;
            uint64_t pol_b = (pol_flags & 2) ? pol_last : pol_first;
            uint64_t sfa_gbase = reinterpret_cast<uint64_t>(gSFA);
            int n_end1 = n_tiles0 + n_tiles1;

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
                ptx_serpentine_tile_2d(tile_id, num_m_tiles, n_tiles_tot, swz_grp, sweep_m, m_tile, n_tile);

                const PtxTensorMap* tb;
                uint64_t sfb_gbase;
                int n_loc;
                if (n_tile < n_tiles0) {
                    tb = tmap_b0;
                    sfb_gbase = reinterpret_cast<uint64_t>(gSFB0);
                    n_loc = n_tile;
                } else if (n_tile < n_end1) {
                    tb = tmap_b1;
                    sfb_gbase = reinterpret_cast<uint64_t>(gSFB1);
                    n_loc = n_tile - n_tiles0;
                } else {
                    tb = tmap_b2;
                    sfb_gbase = reinterpret_cast<uint64_t>(gSFB2);
                    n_loc = n_tile - n_end1;
                }

                for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
                    gemm_horiz_producer_issue_k_tile<L, TILE_M>(
                        sbase, tmap_a, tb, sfa_gbase, sfb_gbase,
                        m_tile, n_loc, k_tile, num_k_tiles, pol_a, pol_b, p_idx, p_par, p_cnt
                    );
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

    ptx_setmaxnreg_inc<240>();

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
    int n_end1 = n_tiles0 + n_tiles1;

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

        #pragma unroll 1
        for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
            gemm_horiz_consumer_mma_k_tile<MODE, L>(
                sbase, a_base, b_base, sfa_base, sfb_base,
                acc, a_frg, b_buf, sfa_r, sfb_r, c_idx, c_par
            );
        }

        int m_t, n_t;
        ptx_serpentine_tile_2d(tile_idx, num_m_tiles, n_tiles_tot, swz_grp, sweep_m, m_t, n_t);
        const PtxTensorMap* tc;
        __nv_bfloat16* gC;
        const float* sB;
        int N_g, n_loc;
        if (n_t < n_tiles0) {
            tc = tmap_c0;
            gC = gC0;
            sB = sB0;
            N_g = N0;
            n_loc = n_t;
        } else if (n_t < n_end1) {
            tc = tmap_c1;
            gC = gC1;
            sB = sB1;
            N_g = N1;
            n_loc = n_t - n_tiles0;
        } else {
            tc = tmap_c2;
            gC = gC2;
            sB = sB2;
            N_g = N2;
            n_loc = n_t - n_end1;
        }
        float outer_scale = (sA_pair ? sA_pair[0] : 1.0f) * (sB ? sB[0] : 1.0f);
        uint64_t pol_first = ptx_createpolicy_l2_evict_first();

        if constexpr (USE_TMA_EPI) {
            gemm_horiz_epilogue_tma_bf16<L::NUM_WM, TILE_M, L::OFF_SC, false>(
                acc, outer_scale, sbase, tc, m_t, n_loc, rm0, wid, warp_n, lane, pol_first, 0, tma_buf_idx
            );
        } else {
            gemm_epilogue_stg_bf16<L::NUM_WM, true>(
                acc, outer_scale, sbase + L::OFF_SC + static_cast<uint32_t>(wid * 1024),
                gC, M, N_g, m_t * TILE_M + rm0, n_loc * L::TILE_N + cn0,
                g_lane, t_lane, lane, pol_first, 0
            );
        }

        tile_idx = gemm_clc_consumer_next(sbase + L::OFF_CLCT_MB, sbase + L::OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    }

    ptx_pdl_launch_dependents();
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
DEFINE_HORIZ_GEMM(mt_gemm_horiz_nvfp4_e8_256_tma, 5, 256, true)
DEFINE_HORIZ_GEMM(mt_gemm_horiz_nvfp4_e8_256_stg, 5, 256, false)
DEFINE_HORIZ_GEMM(mt_gemm_horiz_nvfp4_e8_128_stg, 5, 128, false)
