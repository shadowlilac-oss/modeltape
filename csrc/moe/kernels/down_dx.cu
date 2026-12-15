// SM121A (Blackwell GB10) Unified Grouped MoE Down-Proj & Bwd-dX Kernel
// with 128-Bit Hardware Atomic Scatter-Add (REDG.E.ADD.BF16x8, zero Y / dX_exp, 0 spills).
#include "moe/moe_common.cuh"

template <bool IS_SPARSE>
__device__ __forceinline__ void mt_moe_down_dx_impl(
    const PtxTensorMap* tmap_a,
    const PtxTensorMap* tmap_b,
    const uint8_t* __restrict__ sfa,
    const uint8_t* __restrict__ sfb,
    const uint8_t* __restrict__ e_ptr,
    const int32_t* __restrict__ sorted_tok,
    const float* __restrict__ sorted_scores,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_tok_start,
    const int32_t* __restrict__ tile_valid,
    const int32_t* __restrict__ plan_meta,
    __nv_bfloat16* __restrict__ out_bf16,
    const float* __restrict__ scale_ptr, int scale_idx,
    int H_orig, int H_pad, int K_pad, int swz_n, int apply_score
) {
    constexpr int AB_STAGE = IS_SPARSE ? 3 : 4;
    using L = MoeSmemLayout<IS_SPARSE, AB_STAGE, false>;

    ptx_pragma_mma_throughput();

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    if (threadIdx.x == 0) {
        ptx_prefetch_tensormap(tmap_a);
        ptx_prefetch_tensormap(tmap_b);
        moe_init_cta_mbars<IS_SPARSE, AB_STAGE, false>(ptx_smem_u32(smem_raw), 1u, 256u);
    }
    ptx_fence_mbarrier_init_cluster();
    __syncthreads();

    if ((threadIdx.x >> 5) >= 8) {
        ptx_setmaxnreg_dec<88>();
        if ((threadIdx.x >> 5) == 8) {
            uint32_t smem_base = ptx_smem_u32(smem_raw);
            int lane_idx = threadIdx.x & 31;
            int total_m_tiles = plan_meta[0];
            int num_n_tiles = H_pad >> 7;
            int total_tiles = total_m_tiles * num_n_tiles;
            int num_k_tiles = K_pad >> (IS_SPARSE ? 8 : 7);
            uint64_t pol_last = ptx_createpolicy_l2_evict_last();
            constexpr uint32_t TOTAL_TX = L::A_STG_B + L::B_STG_B + 2048u + L::E_STG_B;

            int p_idx = 0, p_par = 0, p_cnt = 0;
            int tile_id = static_cast<int>(blockIdx.x);
            if (tile_id >= total_tiles) tile_id = -1;
            int seq = 0, clc_p0 = 0, clc_p1 = 0, done_p0 = 0, done_p1 = 0;

            if (lane_idx == 0) {
                ptx_sts_u32(smem_base + L::CLC_TILE_ID_OFF, static_cast<uint32_t>(tile_id));
                ptx_mbar_arrive(smem_base + L::CLC_TILE_MBAR_OFF);
                if (tile_id >= 0) {
                    ptx_mbar_arrive_expect_tx(smem_base + L::CLC_MBAR_OFF + 8u, 16u);
                    ptx_clc_try_cancel_selfcast(smem_base + L::CLC_RESP_OFF + 16u, smem_base + L::CLC_MBAR_OFF + 8u);
                }
            }

            while (tile_id >= 0) {
                int m_tile, n_tile;
                ptx_rasterize_tile_2d_swz8(tile_id, total_m_tiles, num_n_tiles, swz_n, m_tile, n_tile);
                int e = tile_expert[m_tile];
                int b_row_tile = e * num_n_tiles + n_tile;

                for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
                    if (p_cnt >= AB_STAGE) {
                        if (lane_idx == 0) {
                            ptx_mbar_wait_parity(smem_base + L::EMPTY_MBAR_OFF + static_cast<uint32_t>(p_idx * 8), static_cast<uint32_t>(p_par ^ 1));
                        }
                        __syncwarp();
                    }
                    if (lane_idx == 0) {
                        uint32_t bar_u32 = smem_base + L::FULL_MBAR_OFF + static_cast<uint32_t>(p_idx * 8);
                        ptx_mbar_arrive_expect_tx(bar_u32, TOTAL_TX);
                        int64_t tm = static_cast<int64_t>(m_tile) * num_k_tiles + k_tile;
                        int64_t tn = static_cast<int64_t>(b_row_tile) * num_k_tiles + k_tile;
                        ptx_cp_async_bulk_g2s_oob_hint(smem_base + L::SSFA_OFF + static_cast<uint32_t>(p_idx * 1024), sfa + tm * 1024, 1024u, bar_u32, pol_last);
                        ptx_cp_async_bulk_g2s_oob_hint(smem_base + L::SSFB_OFF + static_cast<uint32_t>(p_idx * 1024), sfb + tn * 1024, 1024u, bar_u32, pol_last);
                        if constexpr (IS_SPARSE) {
                            ptx_cp_async_bulk_g2s_oob_hint(smem_base + L::SE_OFF + static_cast<uint32_t>(p_idx * 2048), e_ptr + tm * 2048, 2048u, bar_u32, pol_last);
                        }
                        ptx_tma_load_2d_hint(smem_base + L::SA_OFF + static_cast<uint32_t>(p_idx) * L::A_STG_B, tmap_a, k_tile * 64, m_tile * 128, bar_u32, pol_last);
                        ptx_tma_load_2d_hint(smem_base + L::SB_OFF + static_cast<uint32_t>(p_idx) * L::B_STG_B, tmap_b, k_tile * static_cast<int>(L::B_K_B), b_row_tile * 128, bar_u32, pol_last);
                    }
                    p_cnt++;
                    p_idx++;
                    if (p_idx == AB_STAGE) { p_idx = 0; p_par ^= 1; }
                }

                tile_id = moe_clc_producer_next(
                    smem_base, L::CLC_RESP_OFF, L::CLC_MBAR_OFF,
                    L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF,
                    lane_idx, total_tiles, seq, clc_p0, clc_p1, done_p0, done_p1
                );
            }
        }
        return;
    }

    ptx_setmaxnreg_inc<208>();
    uint32_t smem_base = ptx_smem_u32(smem_raw);
    int tidx = threadIdx.x;
    int warp_idx = tidx >> 5;
    int lane_idx = tidx & 31;
    int total_m_tiles = plan_meta[0];
    int num_n_tiles = H_pad >> 7;
    int num_k_tiles = K_pad >> (IS_SPARSE ? 8 : 7);
    int warp_n = warp_idx & 1;
    int g_lane = lane_idx >> 2;
    int t_lane = lane_idx & 3;
    int rm0 = (warp_idx >> 1) * 32;

    uint32_t a_off0, b_off0, sfa_off0, sfb_off0, e_off0;
    moe_consumer_init_offs<IS_SPARSE, AB_STAGE, false>(warp_idx, lane_idx, a_off0, b_off0, sfa_off0, sfb_off0, e_off0);

    float acc[4][2][8];
    int c_idx = 0, c_par = 0, c_seq = 0;
    int tile_idx = moe_clc_follower_next(smem_base, L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF, c_seq);

    while (tile_idx >= 0) {
        int m_tile, n_tile;
        ptx_rasterize_tile_2d_swz8(tile_idx, total_m_tiles, num_n_tiles, swz_n, m_tile, n_tile);

        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm)
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) acc[i][wm][wn] = 0.0f;

        for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
            moe_mma_k_step<IS_SPARSE, AB_STAGE, false>(
                smem_base, a_off0, b_off0, sfa_off0, sfb_off0, e_off0, c_idx, c_par, acc
            );
        }

        // === FUSED 128-BIT REDG.E.ADD.BF16x8 EPILOGUE (ZERO Y / ZERO dX_expanded) ===
        float outer_scale = scale_ptr[scale_idx];
        int tok_start = tile_tok_start[m_tile];
        int valid_rows = tile_valid[m_tile];
        int red_row4 = lane_idx >> 3;
        int red_col8 = lane_idx & 7;
        int col_g_base = n_tile * 128 + warp_n * 64 + red_col8 * 8;
        uint32_t warp_sc = smem_base + L::SC_OFF + static_cast<uint32_t>(warp_idx * 1024);

        ptx_static_for<2>([&](auto WM) {
            constexpr int wm = WM.value;
            ptx_static_for<2>([&](auto HALF) {
                constexpr int half = HALF.value;
                int r_in128 = rm0 + wm * 16 + half * 8 + g_lane;
                float sc_row = 1.0f;
                if (apply_score) {
                    sc_row = (r_in128 < valid_rows) ? sorted_scores[tok_start + r_in128] : 0.0f;
                }
                float mul_s = outer_scale * sc_row;

                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) {
                    uint32_t bf_p = f32x2_to_bf16x2(acc[half * 2][wm][wn] * mul_s, acc[half * 2 + 1][wm][wn] * mul_s);
                    ptx_sts_u32(warp_sc + static_cast<uint32_t>(g_lane * 128 + wn * 16 + t_lane * 4), bf_p);
                }
                __syncwarp();
                uint32_t sc_rd = ptx_smem_epoch_u32(warp_sc);

                #pragma unroll
                for (int w2 = 0; w2 < 2; ++w2) {
                    int r8 = w2 * 4 + red_row4;
                    int rr_in128 = rm0 + wm * 16 + half * 8 + r8;
                    if (rr_in128 < valid_rows && col_g_base < H_orig) {
                        int tok = sorted_tok[tok_start + rr_in128];
                        uint32_t rv0, rv1, rv2, rv3;
                        ptx_lds_v4_u32(sc_rd + static_cast<uint32_t>(r8 * 128 + red_col8 * 16), rv0, rv1, rv2, rv3);
                        __nv_bfloat16* dst = out_bf16 + static_cast<int64_t>(tok) * H_orig + col_g_base;
                        if (col_g_base + 8 <= H_orig && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                            red_global_add_bf16x8(dst, rv0, rv1, rv2, rv3);
                        } else {
                            uint32_t wv[4] = {rv0, rv1, rv2, rv3};
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int c0 = col_g_base + j * 2;
                                if (c0 < H_orig) {
                                    uint16_t lo16 = static_cast<uint16_t>(wv[j] & 0xffffu);
                                    atomicAdd(&dst[j * 2], *reinterpret_cast<__nv_bfloat16*>(&lo16));
                                }
                                if (c0 + 1 < H_orig) {
                                    uint16_t hi16 = static_cast<uint16_t>(wv[j] >> 16);
                                    atomicAdd(&dst[j * 2 + 1], *reinterpret_cast<__nv_bfloat16*>(&hi16));
                                }
                            }
                        }
                    }
                }
                __syncwarp();
            });
        });

        tile_idx = moe_clc_follower_next(smem_base, L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF, c_seq);
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_down_dx_d(
    __grid_constant__ const PtxTensorMap tmap_a, __grid_constant__ const PtxTensorMap tmap_b,
    const uint8_t* __restrict__ sfa, const uint8_t* __restrict__ sfb, const uint8_t* __restrict__ e_ptr,
    const int32_t* __restrict__ sorted_tok, const float* __restrict__ sorted_scores,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_tok_start,
    const int32_t* __restrict__ tile_valid, const int32_t* __restrict__ plan_meta,
    __nv_bfloat16* __restrict__ out_bf16, const float* __restrict__ scale_ptr, int scale_idx,
    int H_orig, int H_pad, int K_pad, int swz_n, int apply_score
) {
    mt_moe_down_dx_impl<false>(&tmap_a, &tmap_b, sfa, sfb, e_ptr, sorted_tok, sorted_scores, tile_expert, tile_tok_start, tile_valid, plan_meta, out_bf16, scale_ptr, scale_idx, H_orig, H_pad, K_pad, swz_n, apply_score);
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_down_dx_s(
    __grid_constant__ const PtxTensorMap tmap_a, __grid_constant__ const PtxTensorMap tmap_b,
    const uint8_t* __restrict__ sfa, const uint8_t* __restrict__ sfb, const uint8_t* __restrict__ e_ptr,
    const int32_t* __restrict__ sorted_tok, const float* __restrict__ sorted_scores,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_tok_start,
    const int32_t* __restrict__ tile_valid, const int32_t* __restrict__ plan_meta,
    __nv_bfloat16* __restrict__ out_bf16, const float* __restrict__ scale_ptr, int scale_idx,
    int H_orig, int H_pad, int K_pad, int swz_n, int apply_score
) {
    mt_moe_down_dx_impl<true>(&tmap_a, &tmap_b, sfa, sfb, e_ptr, sorted_tok, sorted_scores, tile_expert, tile_tok_start, tile_valid, plan_meta, out_bf16, scale_ptr, scale_idx, H_orig, H_pad, K_pad, swz_n, apply_score);
}
