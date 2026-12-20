// SM121A (Blackwell GB10) Persistent Backward Horizontal V-Concatenated dW GEMM Engine (G=2 or G=3):
//   dW_g[N_g, K] = dY_g^T[N_g, M] @ X[M, K] in ONE persistent CLC launch sharing X^T in L2
//   (with optional Parallel FP32 Split-K to eliminate wave quantization & keep X^T slices L2-resident).
// Supports MODE 0 (Dense NVFP4), MODE 2 (Dense MXFP8), MODE 5 (NVFP4 UE8M0), TM in {128, 256}. 0B spills.
#include "gemm/fused/gemm_horiz_common.cuh"

template <int MODE, int TILE_M, bool USE_TMA_EPI, bool IS_SPLITK = false>
__device__ __forceinline__ void mt_gemm_vcat_impl(
    const PtxTensorMap* tmap_a0, const PtxTensorMap* tmap_a1, const PtxTensorMap* tmap_a2,
    const PtxTensorMap* tmap_b,
    const PtxTensorMap* tmap_c0, const PtxTensorMap* tmap_c1, const PtxTensorMap* tmap_c2,
    const uint8_t* __restrict__ gSFA0, const uint8_t* __restrict__ gSFA1, const uint8_t* __restrict__ gSFA2,
    const uint8_t* __restrict__ gSFB,
    __nv_bfloat16* __restrict__ gC0, __nv_bfloat16* __restrict__ gC1, __nv_bfloat16* __restrict__ gC2,
    const float* __restrict__ sA0, const float* __restrict__ sA1, const float* __restrict__ sA2,
    const float* __restrict__ sB_pair,
    int N, int num_k_tiles, int split_k,
    int m_tiles0, int m_tiles1, int m_tiles_tot,
    int M0, int M1, int M2,
    int num_n_tiles, int total_tiles,
    int swz_grp, int sweep_m, int pol_flags, int accum_mask
) {
    if constexpr (!IS_SPLITK) {
        (void)split_k;
        (void)total_tiles;
    }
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
        ptx_setmaxnreg_dec<40>();
        if (wid == 8) {
            uint64_t pol_last  = ptx_createpolicy_l2_evict_last();
            uint64_t pol_first = ptx_createpolicy_l2_evict_first();
            uint64_t pol_a = (pol_flags & 1) ? pol_last : pol_first;
            uint64_t pol_b = (pol_flags & 2) ? pol_last : pol_first;
            uint64_t sfb_gbase = reinterpret_cast<uint64_t>(gSFB);
            int m_end1 = m_tiles0 + m_tiles1;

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
                int local_tid = tile_id;
                int ks = 0, ke = num_k_tiles;
                if constexpr (IS_SPLITK) {
                    int s_id = tile_id / total_tiles;
                    local_tid = tile_id - s_id * total_tiles;
                    ks = (s_id * num_k_tiles) / split_k;
                    ke = ((s_id + 1) * num_k_tiles) / split_k;
                }
                int m_tile, n_tile;
                ptx_serpentine_tile_2d(local_tid, m_tiles_tot, num_n_tiles, swz_grp, sweep_m, m_tile, n_tile);

                const PtxTensorMap* ta;
                uint64_t sfa_gbase;
                int m_loc;
                if (m_tile < m_tiles0) {
                    ta = tmap_a0;
                    sfa_gbase = reinterpret_cast<uint64_t>(gSFA0);
                    m_loc = m_tile;
                } else if (m_tile < m_end1) {
                    ta = tmap_a1;
                    sfa_gbase = reinterpret_cast<uint64_t>(gSFA1);
                    m_loc = m_tile - m_tiles0;
                } else {
                    ta = tmap_a2;
                    sfa_gbase = reinterpret_cast<uint64_t>(gSFA2);
                    m_loc = m_tile - m_end1;
                }

                for (int k_tile = ks; k_tile < ke; ++k_tile) {
                    gemm_horiz_producer_issue_k_tile<L, TILE_M>(
                        sbase, ta, tmap_b, sfa_gbase, sfb_gbase,
                        m_loc, n_tile, k_tile, num_k_tiles, pol_a, pol_b, p_idx, p_par, p_cnt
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
    int m_end1 = m_tiles0 + m_tiles1;

    int tile_idx = gemm_clc_consumer_next(sbase + L::OFF_CLCT_MB, sbase + L::OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    ptx_pdl_wait();

    float acc[L::NUM_WM][8][4];
    uint32_t a_frg[L::NUM_WM][4];
    uint32_t b_buf[2][2];
    uint32_t sfa_r[L::NUM_WM / 2];
    uint32_t sfb_r[2];

    while (tile_idx >= 0) {
        int s_id = 0, local_tid = tile_idx;
        int ks = 0, ke = num_k_tiles;
        if constexpr (IS_SPLITK) {
            s_id = tile_idx / total_tiles;
            local_tid = tile_idx - s_id * total_tiles;
            ks = (s_id * num_k_tiles) / split_k;
            ke = ((s_id + 1) * num_k_tiles) / split_k;
        }
        #pragma unroll
        for (int wm = 0; wm < L::NUM_WM; ++wm)
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn)
                acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;

        #pragma unroll 1
        for (int k_tile = ks; k_tile < ke; ++k_tile) {
            gemm_horiz_consumer_mma_k_tile<MODE, L>(
                sbase, a_base, b_base, sfa_base, sfb_base,
                acc, a_frg, b_buf, sfa_r, sfb_r, c_idx, c_par
            );
        }

        int m_t, n_t;
        ptx_serpentine_tile_2d(local_tid, m_tiles_tot, num_n_tiles, swz_grp, sweep_m, m_t, n_t);
        const PtxTensorMap* tc;
        __nv_bfloat16* gC;
        const float* sA;
        int M_g, m_loc, acc_g;
        if (m_t < m_tiles0) {
            tc = tmap_c0;
            gC = gC0;
            sA = sA0;
            M_g = M0;
            m_loc = m_t;
            acc_g = accum_mask & 1;
        } else if (m_t < m_end1) {
            tc = tmap_c1;
            gC = gC1;
            sA = sA1;
            M_g = M1;
            m_loc = m_t - m_tiles0;
            acc_g = (accum_mask >> 1) & 1;
        } else {
            tc = tmap_c2;
            gC = gC2;
            sA = sA2;
            M_g = M2;
            m_loc = m_t - m_end1;
            acc_g = (accum_mask >> 2) & 1;
        }
        float outer_scale = (sA ? sA[0] : 1.0f) * (sB_pair ? sB_pair[0] : 1.0f);
        uint64_t pol_first = ptx_createpolicy_l2_evict_first();

        if constexpr (IS_SPLITK) {
            float* dst_base = reinterpret_cast<float*>(gC) + static_cast<int64_t>(s_id) * static_cast<int64_t>(M_g) * N;
            int r_tile = m_loc * TILE_M + rm0;
            int c_tile = n_t * L::TILE_N + cn0;
            #pragma unroll
            for (int wm = 0; wm < L::NUM_WM; ++wm) {
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int g_row = r_tile + wm * 16 + half * 8 + g_lane;
                    if (g_row < M_g) {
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
            gemm_horiz_epilogue_tma_bf16<L::NUM_WM, TILE_M, L::OFF_SC, true>(
                acc, outer_scale, sbase, tc, m_loc, n_t, rm0, wid, warp_n, lane, pol_first, acc_g, tma_buf_idx
            );
        } else {
            gemm_epilogue_stg_bf16<L::NUM_WM, true>(
                acc, outer_scale, sbase + L::OFF_SC + static_cast<uint32_t>(wid * 1024),
                gC, M_g, N, m_loc * TILE_M + rm0, n_t * L::TILE_N + cn0,
                g_lane, t_lane, lane, pol_first, acc_g
            );
        }

        tile_idx = gemm_clc_consumer_next(sbase + L::OFF_CLCT_MB, sbase + L::OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    }

    ptx_pdl_launch_dependents();
    if constexpr (USE_TMA_EPI) {
        ptx_tma_bulk_wait_read<0>();
    }
}

#define DEFINE_VCAT_GEMM(NAME, MODE, TM, TMA_EPI, SK) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a0, \
    const __grid_constant__ PtxTensorMap tmap_a1, \
    const __grid_constant__ PtxTensorMap tmap_a2, \
    const __grid_constant__ PtxTensorMap tmap_b, \
    const __grid_constant__ PtxTensorMap tmap_c0, \
    const __grid_constant__ PtxTensorMap tmap_c1, \
    const __grid_constant__ PtxTensorMap tmap_c2, \
    const uint8_t* __restrict__ gSFA0, const uint8_t* __restrict__ gSFA1, const uint8_t* __restrict__ gSFA2, \
    const uint8_t* __restrict__ gSFB, \
    __nv_bfloat16* __restrict__ gC0, __nv_bfloat16* __restrict__ gC1, __nv_bfloat16* __restrict__ gC2, \
    const float* __restrict__ sA0, const float* __restrict__ sA1, const float* __restrict__ sA2, \
    const float* __restrict__ sB_pair, \
    int N, int num_k_tiles, int split_k, \
    int m_tiles0, int m_tiles1, int m_tiles_tot, \
    int M0, int M1, int M2, \
    int num_n_tiles, int total_tiles, \
    int swz_grp, int sweep_m, int pol_flags, int accum_mask \
) { \
    mt_gemm_vcat_impl<MODE, TM, TMA_EPI, SK>( \
        &tmap_a0, &tmap_a1, &tmap_a2, &tmap_b, &tmap_c0, &tmap_c1, &tmap_c2, \
        gSFA0, gSFA1, gSFA2, gSFB, gC0, gC1, gC2, sA0, sA1, sA2, sB_pair, \
        N, num_k_tiles, split_k, m_tiles0, m_tiles1, m_tiles_tot, \
        M0, M1, M2, num_n_tiles, total_tiles, swz_grp, sweep_m, pol_flags, accum_mask); \
}

DEFINE_VCAT_GEMM(mt_gemm_vcat_nvfp4_d_256_tma, 0, 256, true,  false)
DEFINE_VCAT_GEMM(mt_gemm_vcat_nvfp4_d_256_stg, 0, 256, false, false)
DEFINE_VCAT_GEMM(mt_gemm_vcat_nvfp4_d_128_stg, 0, 128, false, false)
DEFINE_VCAT_GEMM(mt_gemm_vcat_nvfp4_d_256_sk,  0, 256, false, true)
DEFINE_VCAT_GEMM(mt_gemm_vcat_nvfp4_d_128_sk,  0, 128, false, true)
DEFINE_VCAT_GEMM(mt_gemm_vcat_mxfp8_d_256_tma, 2, 256, true,  false)
DEFINE_VCAT_GEMM(mt_gemm_vcat_mxfp8_d_256_stg, 2, 256, false, false)
DEFINE_VCAT_GEMM(mt_gemm_vcat_mxfp8_d_128_stg, 2, 128, false, false)
DEFINE_VCAT_GEMM(mt_gemm_vcat_mxfp8_d_256_sk,  2, 256, false, true)
DEFINE_VCAT_GEMM(mt_gemm_vcat_mxfp8_d_128_sk,  2, 128, false, true)
DEFINE_VCAT_GEMM(mt_gemm_vcat_nvfp4_e8_256_tma, 5, 256, true,  false)
DEFINE_VCAT_GEMM(mt_gemm_vcat_nvfp4_e8_256_stg, 5, 256, false, false)
DEFINE_VCAT_GEMM(mt_gemm_vcat_nvfp4_e8_128_stg, 5, 128, false, false)
DEFINE_VCAT_GEMM(mt_gemm_vcat_nvfp4_e8_256_sk,  5, 256, false, true)
DEFINE_VCAT_GEMM(mt_gemm_vcat_nvfp4_e8_128_sk,  5, 128, false, true)
