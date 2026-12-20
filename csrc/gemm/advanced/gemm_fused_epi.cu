// SM121A (Blackwell GB10) Block-Scaled GEMM with Fused Quantized Epilogues:
//   - EPI 1: Fused Block-16 NVFP4 (E2M1 + UE4M3) + optional RHT-32
//   - EPI 2: Fused Block-32 MXFP8 (E4M3 + UE8M0) + optional RHT-32
//   - EPI 3: Fused Native PTX 9.1 S2F6 (`F2FP.SATFINITE.S2_6` + UE8M0) + optional RHT-32
// Plus 256-bit streaming dequantizers (NVFP4 / MXFP8 / S2F6) & inverse RHT-32 for exact verification.
#include "gemm/gemm_common.cuh"
#include "gemm/gemm_epilogue.cuh"

template <int MODE, int EPI_MODE, bool USE_RHT>
__device__ __forceinline__ void mt_gemm_fused_epi_impl(
    const PtxTensorMap* tmap_a,
    const PtxTensorMap* tmap_b,
    const uint8_t* __restrict__ gSFA,
    const uint8_t* __restrict__ gSFB,
    const uint32_t* __restrict__ gE,
    uint8_t* __restrict__ gOut,
    uint8_t* __restrict__ gOutSF,
    const float* __restrict__ sA_pair,
    const float* __restrict__ sB_pair,
    float outer_scale_const,
    uint32_t rht_mask,
    int M, int N, int num_k_tiles,
    int num_m_tiles, int num_n_tiles, int total_tiles,
    int swz_grp, int sweep_m
) {
    (void)total_tiles;
    ptx_pragma_mma_throughput();

    constexpr bool IS_SPARSE = (MODE == 1 || MODE == 3);
    constexpr bool IS_MXFP8  = (MODE == 2 || MODE == 3);
    constexpr int  TILE_M    = 128;
    constexpr int  TILE_N    = 128;
    constexpr int  A_K_BYTES = 64;
    constexpr int  B_K_BYTES = IS_SPARSE ? 128 : 64;
    constexpr int  SF_ROW_B  = IS_MXFP8 ? 4 : 8;
    constexpr int  E_ROW_B   = IS_SPARSE ? 16 : 0;
    constexpr int  AB_STAGES = IS_SPARSE ? 3 : 4;
    constexpr int  NUM_WM    = 2;
    constexpr int  WARP_M_ST = 32;
    constexpr int  A_SWZ     = 0x180;
    constexpr int  B_SWZ     = IS_SPARSE ? 0x380 : 0x180;

    constexpr int A_STG_B   = TILE_M * A_K_BYTES;
    constexpr int B_STG_B   = TILE_N * B_K_BYTES;
    constexpr int SFA_STG_B = TILE_M * SF_ROW_B;
    constexpr int SFB_STG_B = TILE_N * SF_ROW_B;
    constexpr int E_STG_B   = IS_SPARSE ? (TILE_M * E_ROW_B) : 0;
    constexpr int SC_BYTES  = 8192;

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
            1u, 8u
        );
    }
    __syncthreads();

    if (wid >= 8) {
        ptx_setmaxnreg_dec<24>();
        if (wid == 8) {
            uint64_t pol_last = ptx_createpolicy_l2_evict_last();
            constexpr uint32_t TOTAL_TX = static_cast<uint32_t>(A_STG_B + B_STG_B + SFA_STG_B + SFB_STG_B + E_STG_B);
            uint64_t sfa_gbase = reinterpret_cast<uint64_t>(gSFA);
            uint64_t sfb_gbase = reinterpret_cast<uint64_t>(gSFB);
            uint64_t e_gbase   = reinterpret_cast<uint64_t>(gE);

            int p_idx = 0, p_par = 0, p_cnt = 0;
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
                int m_tile, n_tile;
                ptx_serpentine_tile_2d(tile_id, num_m_tiles, num_n_tiles, swz_grp, sweep_m, m_tile, n_tile);
                for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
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
                        uint64_t tm = static_cast<uint64_t>(m_tile) * num_k_tiles + k_tile;
                        uint64_t tn = static_cast<uint64_t>(n_tile) * num_k_tiles + k_tile;
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFA + p_idx * SFA_STG_B, sfa_gbase + tm * SFA_STG_B, SFA_STG_B, bar, pol_last);
                        ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SFB + p_idx * SFB_STG_B, sfb_gbase + tn * SFB_STG_B, SFB_STG_B, bar, pol_last);
                        if constexpr (IS_SPARSE) {
                            ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_E + p_idx * E_STG_B, e_gbase + tm * E_STG_B, E_STG_B, bar, pol_last);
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

    ptx_setmaxnreg_inc<240>();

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
    int tile_idx = gemm_clc_consumer_next(sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    ptx_pdl_wait();

    float acc[NUM_WM][8][4];
    uint32_t a_frg[NUM_WM][4];
    uint32_t b_buf[2][IS_SPARSE ? 4 : 2];
    uint32_t sfa_r[NUM_WM / 2];
    uint32_t sfb_r[2];
    uint32_t e_r[NUM_WM];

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
                uint32_t e_kb   = e_base   + stg * E_STG_B   + static_cast<uint32_t>(kb * 8);

                #pragma unroll
                for (int wm = 0; wm < NUM_WM; ++wm) {
                    ptx_ldmatrix_x4_saddr(a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3], a_kb + wm * (16 * A_K_BYTES));
                    if constexpr (IS_SPARSE) e_r[wm] = ptx_lds_u32(e_kb + wm * (16 * E_ROW_B));
                }
                if constexpr (!IS_MXFP8 || kb == 0) {
                    sfa_r[0] = ptx_lds_u32(sfa_kb);
                    sfb_r[0] = ptx_lds_u32(sfb_kb);
                    sfb_r[1] = ptx_lds_u32(sfb_kb + 32 * SF_ROW_B);
                }

                if constexpr (!IS_SPARSE) ptx_ldmatrix_x2_saddr(b_buf[0][0], b_buf[0][1], b_kb);
                else                      ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[0][1], b_buf[0][2], b_buf[0][3], b_kb);

                constexpr int BID_SF = IS_MXFP8 ? kb : 0;
                ptx_static_for<8>([&](auto wn_c) {
                    constexpr int wn = wn_c.value;
                    constexpr int cur = wn & 1;
                    constexpr int nxt = cur ^ 1;
                    if constexpr (wn + 1 < 8) {
                        if constexpr (!IS_SPARSE) ptx_ldmatrix_x2_saddr(b_buf[nxt][0], b_buf[nxt][1], b_kb + (wn + 1) * (8 * B_K_BYTES));
                        else                      ptx_ldmatrix_x4_saddr(b_buf[nxt][0], b_buf[nxt][1], b_buf[nxt][2], b_buf[nxt][3], b_kb + (wn + 1) * (8 * B_K_BYTES));
                    }
                    uint32_t sfb_reg = sfb_r[wn >> 2];
                    ptx_static_for<NUM_WM>([&](auto wm_c) {
                        constexpr int wm = wm_c.value;
                        if constexpr (MODE == 0) {
                            ptx_omma_sf_16864<0, wm & 1, 0, wn & 3>(
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], sfa_r[0], sfb_reg
                            );
                        } else if constexpr (MODE == 1) {
                            ptx_omma_sf_sp_168128<0, wm & 1, 0, wn & 3>(
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], b_buf[cur][2], b_buf[cur][3],
                                e_r[wm], sfa_r[0], sfb_reg
                            );
                        } else {
                            ptx_qmma_sf_16832<BID_SF, wm & 1, BID_SF, wn & 3>(
                                acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                                a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                                b_buf[cur][0], b_buf[cur][1], sfa_r[0], sfb_reg
                            );
                        }
                        if constexpr (kb == 1 && wn == 7 && wm == 0) {
                            ptx_bar_warp_sync();
                            if (ptx_elect_sync()) {
                                ptx_mbar_arrive_release_cta(sbase + OFF_EMPTY_MB + static_cast<uint32_t>(c_idx) * 8u);
                            }
                            ++c_idx;
                            if (c_idx == AB_STAGES) { c_idx = 0; c_par ^= 1u; }
                        }
                    });
                });
            });
        }

        int m_t, n_t;
        ptx_serpentine_tile_2d(tile_idx, num_m_tiles, num_n_tiles, swz_grp, sweep_m, m_t, n_t);
        float outer_scale = outer_scale_const
            * (sA_pair ? sA_pair[0] : 1.0f)
            * (sB_pair ? sB_pair[0] : 1.0f);
        uint64_t pol_first = ptx_createpolicy_l2_evict_first();
        uint32_t epi_base = sbase + OFF_SC + static_cast<uint32_t>(wid * 1024);

        if constexpr (EPI_MODE == 1) {
            gemm_epilogue_quant_nvfp4<NUM_WM, USE_RHT>(
                acc, outer_scale, epi_base, gOut, gOutSF,
                M, N, m_t * TILE_M + rm0, n_t * TILE_N + cn0,
                g_lane, t_lane, lane, rht_mask, pol_first
            );
        } else {
            gemm_epilogue_quant_8bit<NUM_WM, (EPI_MODE == 3), USE_RHT>(
                acc, outer_scale, epi_base, gOut, gOutSF,
                M, N, m_t * TILE_M + rm0, n_t * TILE_N + cn0,
                g_lane, t_lane, lane, rht_mask, pol_first
            );
        }

        tile_idx = gemm_clc_consumer_next(sbase + OFF_CLCT_MB, sbase + OFF_CLCD_MB, clc_tile_id_ptr, c_seq);
    }
    ptx_pdl_launch_dependents();
}

#define DEFINE_FUSED_EPI_GEMM(NAME, MODE, EPI, RHT) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a, \
    const __grid_constant__ PtxTensorMap tmap_b, \
    const uint8_t* __restrict__ gSFA, \
    const uint8_t* __restrict__ gSFB, \
    const uint32_t* __restrict__ gE, \
    uint8_t* __restrict__ gOut, \
    uint8_t* __restrict__ gOutSF, \
    const float* __restrict__ sA_pair, \
    const float* __restrict__ sB_pair, \
    float outer_scale_const, \
    uint32_t rht_mask, \
    int M, int N, int num_k_tiles, \
    int num_m_tiles, int num_n_tiles, int total_tiles, \
    int swz_grp, int sweep_m \
) { \
    mt_gemm_fused_epi_impl<MODE, EPI, RHT>( \
        &tmap_a, &tmap_b, gSFA, gSFB, gE, gOut, gOutSF, sA_pair, sB_pair, \
        outer_scale_const, rht_mask, M, N, num_k_tiles, num_m_tiles, num_n_tiles, \
        total_tiles, swz_grp, sweep_m); \
}

// 12 focused instantiations: (NVFP4 dense, NVFP4 sparse, MXFP8 dense) x (nvfp4, mxfp8, s2f6) + RHT variants
DEFINE_FUSED_EPI_GEMM(mt_gemm_nvfp4_d_epi_nvfp4,     0, 1, false)
DEFINE_FUSED_EPI_GEMM(mt_gemm_nvfp4_d_epi_nvfp4_rht, 0, 1, true)
DEFINE_FUSED_EPI_GEMM(mt_gemm_nvfp4_d_epi_mxfp8,     0, 2, false)
DEFINE_FUSED_EPI_GEMM(mt_gemm_nvfp4_d_epi_s2f6,      0, 3, false)
DEFINE_FUSED_EPI_GEMM(mt_gemm_nvfp4_d_epi_s2f6_rht,  0, 3, true)
DEFINE_FUSED_EPI_GEMM(mt_gemm_nvfp4_sp_epi_nvfp4,    1, 1, false)
DEFINE_FUSED_EPI_GEMM(mt_gemm_nvfp4_sp_epi_mxfp8,    1, 2, false)
DEFINE_FUSED_EPI_GEMM(mt_gemm_nvfp4_sp_epi_s2f6,     1, 3, false)
DEFINE_FUSED_EPI_GEMM(mt_gemm_mxfp8_d_epi_nvfp4,     2, 1, false)
DEFINE_FUSED_EPI_GEMM(mt_gemm_mxfp8_d_epi_mxfp8,     2, 2, false)
DEFINE_FUSED_EPI_GEMM(mt_gemm_mxfp8_d_epi_s2f6,      2, 3, false)

// Fast dequantizer from GEMM fused epilogue (EPI 1=NVFP4 blk16, 2=MXFP8 blk32, 3=S2F6 blk32) + optional inv-RHT-32 -> BF16.
// Grid: (cdiv(M * (N / 32), 256),), Block: (256,)
extern "C" __global__ void mt_dequant_gemm_epi_to_bf16(
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ q_sf,
    __nv_bfloat16* __restrict__ dst_bf16,
    int M, int N, int epi_mode, int inv_rht, uint32_t rht_mask
) {
    int n_blk32 = N >> 5;
    int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t total = static_cast<int64_t>(M) * n_blk32;
    if (bi >= total) return;

    int row = static_cast<int>(bi / n_blk32);
    int b32 = static_cast<int>(bi - static_cast<int64_t>(row) * n_blk32);
    float v[32];

    if (epi_mode == 1) {
        int64_t b16 = static_cast<int64_t>(row) * (N >> 4) + b32 * 2;
        ptx_load_quant_blk16(q_data, q_sf, b16,     MT_QFMT_NVFP4, &v[0]);
        ptx_load_quant_blk16(q_data, q_sf, b16 + 1, MT_QFMT_NVFP4, &v[16]);
    } else if (epi_mode == 2) {
        float sc = decode_ue8m0(q_sf[bi]);
        const uint8_t* p = q_data + static_cast<int64_t>(row) * N + b32 * 32;
        u32x4 a = ld_global_128_safe(p);
        u32x4 b = ld_global_128_safe(p + 16);
        uint32_t ws[8] = {a.x0, a.x1, a.x2, a.x3, b.x0, b.x1, b.x2, b.x3};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(ws[i] & 0xffffu), sc, v[4 * i], v[4 * i + 1]);
            dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(ws[i] >> 16),     sc, v[4 * i + 2], v[4 * i + 3]);
        }
    } else {
        uint8_t sf_c = q_sf[bi];
        const uint8_t* p = q_data + static_cast<int64_t>(row) * N + b32 * 32;
        u32x4 a = ld_global_128_safe(p);
        u32x4 b = ld_global_128_safe(p + 16);
        uint32_t ws[8] = {a.x0, a.x1, a.x2, a.x3, b.x0, b.x1, b.x2, b.x3};
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ptx_dequant_s2f6x2_to_f32x2(static_cast<uint16_t>(ws[i] & 0xffffu), sf_c, v[4 * i], v[4 * i + 1]);
            ptx_dequant_s2f6x2_to_f32x2(static_cast<uint16_t>(ws[i] >> 16),     sf_c, v[4 * i + 2], v[4 * i + 3]);
        }
    }

    if (inv_rht) {
        constexpr float INV_SQRT32 = 0.17677669529663688f;
        // Inverse of H_32 * D is D * H_32 (self-adjoint orthogonal!)
        for (int step = 1; step < 32; step <<= 1) {
            for (int base = 0; base < 32; base += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    float a = v[base + j], b = v[base + j + step];
                    v[base + j] = a + b;
                    v[base + j + step] = a - b;
                }
            }
        }
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            float s = ((rht_mask >> i) & 1u) ? -INV_SQRT32 : INV_SQRT32;
            v[i] *= s;
        }
    }

    __nv_bfloat16* dst = dst_bf16 + static_cast<int64_t>(row) * N + b32 * 32;
    ptx_store_bf16x16(dst,      &v[0]);
    ptx_store_bf16x16(dst + 16, &v[16]);
}
