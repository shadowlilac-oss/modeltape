 // SM121A (Blackwell GB10) Longest-First Varlen-K CLC Grouped MoE Wgrad Kernel
 // (fused split-write dW_gate/dW_up & 32B-sector-coalesced transposed dW_down, 0 spills).
#include "moe/moe_common.cuh"

template <bool IS_SPARSE, bool TRANSPOSE_OUT>
__device__ __forceinline__ void mt_moe_wgrad_impl(
    const PtxTensorMap* tmap_a,
    const PtxTensorMap* tmap_b,
    const uint8_t* __restrict__ sfa,
    const uint8_t* __restrict__ sfb,
    const uint8_t* __restrict__ e_ptr,
    const int32_t* __restrict__ ord_expert,
    const int32_t* __restrict__ ord_k_start,
    const int32_t* __restrict__ ord_nk,
    __nv_bfloat16* __restrict__ out_a,
    __nv_bfloat16* __restrict__ out_b,
    const float* __restrict__ bwd_scales, int scale_idx,
    int E, int M_pad, int N_pad, int M_orig, int N_orig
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
            int num_m_tiles = M_pad >> 7;
            int num_n_tiles = N_pad >> 7;
            int tiles_per_e = num_m_tiles * num_n_tiles;
            int total_tiles = E * tiles_per_e;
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
                int o = tile_id / tiles_per_e;
                int rem = tile_id - o * tiles_per_e;
                int m_tile = rem / num_n_tiles;
                int n_tile = rem - m_tile * num_n_tiles;
                int k_start = ord_k_start[o];
                int nk = ord_nk[o];

                for (int kl = 0; kl < nk; ++kl) {
                    if (p_cnt >= AB_STAGE) {
                        if (lane_idx == 0) {
                            ptx_mbar_wait_parity(
                                smem_base + L::EMPTY_MBAR_OFF + static_cast<uint32_t>(p_idx * 8), static_cast<uint32_t>(p_par ^ 1));
                        }
                        __syncwarp();
                    }
                    if (lane_idx == 0) {
                        uint32_t bar_u32 = smem_base + L::FULL_MBAR_OFF + static_cast<uint32_t>(p_idx * 8);
                        ptx_mbar_arrive_expect_tx(bar_u32, TOTAL_TX);
                        int slab = k_start + kl;
                        int a_row_tile = slab * num_m_tiles + m_tile;
                        int b_row_tile = slab * num_n_tiles + n_tile;
                        ptx_cp_async_bulk_g2s_oob_hint(
                            smem_base + L::SSFA_OFF + static_cast<uint32_t>(p_idx * 1024),
                            sfa + static_cast<int64_t>(a_row_tile) * 1024, 1024u, bar_u32, pol_last);
                        ptx_cp_async_bulk_g2s_oob_hint(
                            smem_base + L::SSFB_OFF + static_cast<uint32_t>(p_idx * 1024),
                            sfb + static_cast<int64_t>(b_row_tile) * 1024, 1024u, bar_u32, pol_last);
                        if constexpr (IS_SPARSE) {
                            ptx_cp_async_bulk_g2s_oob_hint(
                                smem_base + L::SE_OFF + static_cast<uint32_t>(p_idx * 2048),
                                e_ptr + static_cast<int64_t>(a_row_tile) * 2048, 2048u, bar_u32, pol_last);
                        }
                        ptx_tma_load_2d_hint(
                            smem_base + L::SA_OFF + static_cast<uint32_t>(p_idx) * L::A_STG_B, tmap_a, 0, a_row_tile * 128, bar_u32,
                            pol_last);
                        ptx_tma_load_2d_hint(
                            smem_base + L::SB_OFF + static_cast<uint32_t>(p_idx) * L::B_STG_B, tmap_b, 0, b_row_tile * 128, bar_u32,
                            pol_last);
                    }
                    p_cnt++;
                    p_idx++;
                    if (p_idx == AB_STAGE) {
                        p_idx = 0;
                        p_par ^= 1;
                    }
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
    int num_m_tiles = M_pad >> 7;
    int num_n_tiles = N_pad >> 7;
    int tiles_per_e = num_m_tiles * num_n_tiles;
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
        int o = tile_idx / tiles_per_e;
        int rem = tile_idx - o * tiles_per_e;
        int m_tile = rem / num_n_tiles;
        int n_tile = rem - m_tile * num_n_tiles;
        int e = ord_expert[o];
        int nk = ord_nk[o];

        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm)
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) acc[i][wm][wn] = 0.0f;

        for (int kl = 0; kl < nk; ++kl) {
            moe_mma_k_step<IS_SPARSE, AB_STAGE, false>(
                smem_base, a_off0, b_off0, sfa_off0, sfb_off0, e_off0, c_idx, c_par, acc
            );
        }

        float outer_scale = bwd_scales[scale_idx];
        uint32_t warp_sc = smem_base + L::SC_OFF + static_cast<uint32_t>(warp_idx * 1024);

        if constexpr (!TRANSPOSE_OUT) {
             // Fused split-write directly into dW_gate (even rows) and dW_up (odd rows)
            int stg_row4 = lane_idx >> 3;
            int stg_col8 = lane_idx & 7;
            int col_g = n_tile * 128 + warp_n * 64 + stg_col8 * 8;
            ptx_static_for<2>([&](auto WM) {
                constexpr int wm = WM.value;
                ptx_static_for<2>([&](auto HALF) {
                    constexpr int half = HALF.value;
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) {
                        uint32_t bf_p = f32x2_to_bf16x2(acc[half * 2][wm][wn] * outer_scale, acc[half * 2 + 1][wm][wn] * outer_scale);
                        ptx_sts_u32(warp_sc + static_cast<uint32_t>(g_lane * 128 + wn * 16 + t_lane * 4), bf_p);
                    }
                    __syncwarp();
                    uint32_t sc_rd = ptx_smem_epoch_u32(warp_sc);
                    #pragma unroll
                    for (int w2 = 0; w2 < 2; ++w2) {
                        int r8 = w2 * 4 + stg_row4;
                        int r_m = m_tile * 128 + rm0 + wm * 16 + half * 8 + r8;
                        int i_row = r_m >> 1;
                        int is_up = r_m & 1;
                        if (i_row < M_orig && col_g < N_orig) {
                            uint32_t sv0, sv1, sv2, sv3;
                            ptx_lds_v4_u32(sc_rd + static_cast<uint32_t>(r8 * 128 + stg_col8 * 16), sv0, sv1, sv2, sv3);
                            __nv_bfloat16* dst = (is_up ? out_b : out_a) + (static_cast<int64_t>(e) * M_orig + i_row) * N_orig + col_g;
                            if (col_g + 8 <= N_orig && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                                st_global_128_na(dst, sv0, sv1, sv2, sv3);
                            } else {
                                uint32_t wv[4] = {sv0, sv1, sv2, sv3};
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    if (col_g + j * 2 < N_orig) reinterpret_cast<uint16_t*>(dst)[j * 2] = static_cast<uint16_t>(wv[j] & 0xffffu);
                                    if (col_g + j * 2 + 1 < N_orig) reinterpret_cast<uint16_t*>(dst)[j * 2 + 1] = static_cast<uint16_t>(wv[j] >> 16);
                                }
                            }
                        }
                    }
                    __syncwarp();
                });
            });
        } else {
             // 32B-sector-coalesced transposed store directly into dW_down: (E, H_orig=N_orig, I_orig=M_orig)
            int tr_row16 = lane_idx >> 1;
            int tr_col2 = lane_idx & 1;
            ptx_static_for<2>([&](auto WM) {
                constexpr int wm = WM.value;
                int i_col_g = m_tile * 128 + rm0 + wm * 16 + tr_col2 * 8;
                ptx_static_for<2>([&](auto WNH) {
                    constexpr int wn_half = WNH.value;
                    ptx_static_for<2>([&](auto HALF) {
                        constexpr int half = HALF.value;
                        int i_loc = half * 8 + g_lane;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            int wn = wn_half * 4 + j;
                            int h_loc0 = j * 8 + t_lane * 2;
                            ptx_sts_u16(
                                warp_sc + static_cast<uint32_t>((h_loc0 * 16 + i_loc) * 2),
                                ptx_f32_to_bf16_u16(acc[half * 2][wm][wn] * outer_scale));
                            ptx_sts_u16(
                                warp_sc + static_cast<uint32_t>(((h_loc0 + 1) * 16 + i_loc) * 2),
                                ptx_f32_to_bf16_u16(acc[half * 2 + 1][wm][wn] * outer_scale));
                        }
                    });
                    __syncwarp();
                    uint32_t sc_rd = ptx_smem_epoch_u32(warp_sc);
                    #pragma unroll
                    for (int w2 = 0; w2 < 2; ++w2) {
                        int h_loc = w2 * 16 + tr_row16;
                        int h_row_g = n_tile * 128 + warp_n * 64 + wn_half * 32 + h_loc;
                        if (h_row_g < N_orig && i_col_g < M_orig) {
                            uint32_t sv0, sv1, sv2, sv3;
                            ptx_lds_v4_u32(sc_rd + static_cast<uint32_t>(h_loc * 32 + tr_col2 * 16), sv0, sv1, sv2, sv3);
                            __nv_bfloat16* dst = out_a + (static_cast<int64_t>(e) * N_orig + h_row_g) * M_orig + i_col_g;
                            if (i_col_g + 8 <= M_orig && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                                st_global_128_na(dst, sv0, sv1, sv2, sv3);
                            } else {
                                uint32_t wv[4] = {sv0, sv1, sv2, sv3};
                                #pragma unroll
                                for (int j = 0; j < 4; ++j) {
                                    if (i_col_g + j * 2 < M_orig) reinterpret_cast<uint16_t*>(dst)[j * 2] = static_cast<uint16_t>(wv[j] & 0xffffu);
                                    if (i_col_g + j * 2 + 1 < M_orig) reinterpret_cast<uint16_t*>(dst)[j * 2 + 1] = static_cast<uint16_t>(wv[j] >> 16);
                                }
                            }
                        }
                    }
                    __syncwarp();
                });
            });
        }

        tile_idx = moe_clc_follower_next(smem_base, L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF, c_seq);
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_wgrad_d_w1(
    __grid_constant__ const PtxTensorMap tmap_a, __grid_constant__ const PtxTensorMap tmap_b,
    const uint8_t* __restrict__ sfa, const uint8_t* __restrict__ sfb, const uint8_t* __restrict__ e_ptr,
    const int32_t* __restrict__ ord_expert, const int32_t* __restrict__ ord_k_start, const int32_t* __restrict__ ord_nk,
    __nv_bfloat16* __restrict__ dw_gate, __nv_bfloat16* __restrict__ dw_up,
    const float* __restrict__ bwd_scales, int scale_idx, int E, int N1_pad, int H_pad, int I_orig, int H_orig
) {
    mt_moe_wgrad_impl<false, false>(
        &tmap_a, &tmap_b, sfa, sfb, e_ptr, ord_expert, ord_k_start, ord_nk, dw_gate, dw_up, bwd_scales, scale_idx, E, N1_pad, H_pad,
        I_orig, H_orig);
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_wgrad_s_w1(
    __grid_constant__ const PtxTensorMap tmap_a, __grid_constant__ const PtxTensorMap tmap_b,
    const uint8_t* __restrict__ sfa, const uint8_t* __restrict__ sfb, const uint8_t* __restrict__ e_ptr,
    const int32_t* __restrict__ ord_expert, const int32_t* __restrict__ ord_k_start, const int32_t* __restrict__ ord_nk,
    __nv_bfloat16* __restrict__ dw_gate, __nv_bfloat16* __restrict__ dw_up,
    const float* __restrict__ bwd_scales, int scale_idx, int E, int N1_pad, int H_pad, int I_orig, int H_orig
) {
    mt_moe_wgrad_impl<true, false>(
        &tmap_a, &tmap_b, sfa, sfb, e_ptr, ord_expert, ord_k_start, ord_nk, dw_gate, dw_up, bwd_scales, scale_idx, E, N1_pad, H_pad,
        I_orig, H_orig);
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_wgrad_d_w2(
    __grid_constant__ const PtxTensorMap tmap_a, __grid_constant__ const PtxTensorMap tmap_b,
    const uint8_t* __restrict__ sfa, const uint8_t* __restrict__ sfb, const uint8_t* __restrict__ e_ptr,
    const int32_t* __restrict__ ord_expert, const int32_t* __restrict__ ord_k_start, const int32_t* __restrict__ ord_nk,
    __nv_bfloat16* __restrict__ dw_down, __nv_bfloat16* __restrict__ unused_b,
    const float* __restrict__ bwd_scales, int scale_idx, int E, int I_pad, int H_pad, int I_orig, int H_orig
) {
    mt_moe_wgrad_impl<false, true>(
        &tmap_a, &tmap_b, sfa, sfb, e_ptr, ord_expert, ord_k_start, ord_nk, dw_down, unused_b, bwd_scales, scale_idx, E, I_pad, H_pad,
        I_orig, H_orig);
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_wgrad_s_w2(
    __grid_constant__ const PtxTensorMap tmap_a, __grid_constant__ const PtxTensorMap tmap_b,
    const uint8_t* __restrict__ sfa, const uint8_t* __restrict__ sfb, const uint8_t* __restrict__ e_ptr,
    const int32_t* __restrict__ ord_expert, const int32_t* __restrict__ ord_k_start, const int32_t* __restrict__ ord_nk,
    __nv_bfloat16* __restrict__ dw_down, __nv_bfloat16* __restrict__ unused_b,
    const float* __restrict__ bwd_scales, int scale_idx, int E, int I_pad, int H_pad, int I_orig, int H_orig
) {
    mt_moe_wgrad_impl<true, true>(
        &tmap_a, &tmap_b, sfa, sfb, e_ptr, ord_expert, ord_k_start, ord_nk, dw_down, unused_b, bwd_scales, scale_idx, E, I_pad, H_pad,
        I_orig, H_orig);
}
