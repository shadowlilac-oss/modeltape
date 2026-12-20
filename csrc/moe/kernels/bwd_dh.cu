 // SM121A (Blackwell GB10) Fused Triple-Output Grouped MoE Bwd-dH Kernel
 // (dSwiGLU/dGeGLU + dS contraction swap + dH_row [SR] + dH_col [SR] + A'_col, 0 spills).
#include "moe/moe_common.cuh"

 // Low-register warp-cooperative quantizers for 34 KB sEpi (2-lane/16 dense, 4-lane/32 sparse-4:8)
__device__ __forceinline__ void moe_coop2_quant8_e2m1(
    float f[8], float inv_outer, bool use_sr, uint32_t seed, uint32_t k0, uint32_t k1,
    uint32_t& p_lo, uint32_t& p_hi, uint32_t& sf_u8
) {
    float am = pair_reduce_max(fast_amax8_f32(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]));
    float inv_sf;
    sf_u8 = static_cast<uint32_t>(encode_ue4m3(am * inv_outer * (1.0f / 6.0f), inv_sf));
    float sc = inv_outer * inv_sf;
    #pragma unroll
    for (int i = 0; i < 8; ++i) f[i] *= sc;
    if (use_sr) {
        uint32_t r = ptx_hash_rng_u32(seed, k0, k1);
        #pragma unroll
        for (int i = 0; i < 8; ++i) f[i] = ptx_sr_e2m1_f32(f[i], r + static_cast<uint32_t>(i) * 0x9e3779b9u);
    }
    p_lo = ptx_cvt_f32x8_to_e2m1x8(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]);
    p_hi = __shfl_xor_sync(0xffffffffu, p_lo, 1);
}

__device__ __forceinline__ void moe_coop4_quant8_sp48(
    const float f[8], int q4, float inv_outer, bool use_sr, uint32_t seed, uint32_t k0, uint32_t k1,
    uint32_t& pk_lo, uint32_t& pk_hi, uint32_t& sf_u8, uint32_t& e_u16
) {
    float k0v, k1v, k2v, k3v;
    uint32_t nib;
    ptx_prune_48_pairs_l2_scalars(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7], k0v, k1v, k2v, k3v, nib);
    float am = quad_reduce_max(fast_amax4_f32(k0v, k1v, k2v, k3v));
    float inv_sf;
    sf_u8 = static_cast<uint32_t>(encode_ue4m3(am * inv_outer * (1.0f / 6.0f), inv_sf));
    float sc = inv_outer * inv_sf;
    k0v *= sc;
    k1v *= sc;
    k2v *= sc;
    k3v *= sc;
    if (use_sr) {
        uint32_t r = ptx_hash_rng_u32(seed, k0, k1);
        k0v = ptx_sr_e2m1_f32(k0v, r);
        k1v = ptx_sr_e2m1_f32(k1v, r + 0x9e3779b9u);
        k2v = ptx_sr_e2m1_f32(k2v, r + 0x3c6ef372u);
        k3v = ptx_sr_e2m1_f32(k3v, r + 0xdaa66d2bu);
    }
    uint32_t pk16 = static_cast<uint32_t>(ptx_cvt_f32x4_to_e2m1x4_u16(k0v, k1v, k2v, k3v));
    uint32_t nsh = nib << (q4 * 4);
    e_u16 = nsh | __shfl_xor_sync(0xffffffffu, nsh, 1);
    e_u16 |= __shfl_xor_sync(0xffffffffu, e_u16, 2);
    pk_lo = pk16 | (__shfl_xor_sync(0xffffffffu, pk16, 1) << 16);
    pk_hi = __shfl_xor_sync(0xffffffffu, pk_lo, 2);
}

template <bool DO_SP, bool DH_SP, bool AP_SP>
__device__ __forceinline__ void mt_moe_bwd_dh_impl(
    const uint8_t* __restrict__ do_fp4,
    const uint8_t* __restrict__ do_sfa,
    const uint32_t* __restrict__ do_e,
    const PtxTensorMap* tmap_w2c,
    const uint8_t* __restrict__ w2c_sfb,
    const uint8_t* __restrict__ h_fp8,
    const uint8_t* __restrict__ h_sf,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ sorted_slot,
    const float* __restrict__ sorted_scores,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_tok_start,
    const int32_t* __restrict__ tile_valid,
    const int32_t* __restrict__ tile_k256_idx,
    const int32_t* __restrict__ tile_k256_half,
    const int32_t* __restrict__ tile_is_last_odd,
    const int32_t* __restrict__ plan_meta,
    float* __restrict__ ds_f32,
    uint8_t* __restrict__ dh_row_fp4,
    uint8_t* __restrict__ dh_row_sfa,
    uint8_t* __restrict__ dh_row_e,
    uint8_t* __restrict__ dh_col_fp4,
    uint8_t* __restrict__ dh_col_sfa,
    uint8_t* __restrict__ dh_col_e,
    uint8_t* __restrict__ ap_col_fp4,
    uint8_t* __restrict__ ap_col_sfa,
    uint8_t* __restrict__ ap_col_e,
    const float* __restrict__ bwd_scales,
    uint32_t sr_seed, int H_pad, int I_pad, int is_gelu
) {
    constexpr int AB_STAGE = DO_SP ? 2 : 3;
    using L = MoeSmemLayout<DO_SP, AB_STAGE, true>;

    ptx_pragma_mma_throughput();

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    if (threadIdx.x == 0) {
        ptx_prefetch_tensormap(tmap_w2c);
        moe_init_cta_mbars<DO_SP, AB_STAGE, true>(ptx_smem_u32(smem_raw), 129u, 352u);
    }
    ptx_fence_mbarrier_init_cluster();
    __syncthreads();

    if ((threadIdx.x >> 5) >= 8) {
        moe_gather_producer_run<DO_SP, AB_STAGE, true>(
            ptx_smem_u32(smem_raw), do_fp4, do_sfa, do_e, tmap_w2c, w2c_sfb,
            sorted_tok, tile_expert, tile_tok_start, tile_valid,
            plan_meta[0], I_pad >> 7, H_pad
        );
        return;
    }

    ptx_setmaxnreg_inc<208>();
    uint32_t smem_base = ptx_smem_u32(smem_raw);
    int tidx = threadIdx.x;
    int warp_idx = tidx >> 5;
    int lane_idx = tidx & 31;
    int total_m_tiles = plan_meta[0];
    int num_n_tiles = I_pad >> 7;
    int num_k_tiles = H_pad >> (DO_SP ? 8 : 7);

    float acc[4][2][8];
    int c_idx = 0, c_par = 0, c_seq = 0;
    int tile_idx = moe_clc_follower_next(smem_base, L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF, c_seq);

    while (tile_idx >= 0) {
        int m_tile, n_tile;
        ptx_rasterize_tile_swz8(tile_idx, total_m_tiles, num_n_tiles, m_tile, n_tile);

        {
            uint32_t a_off0, b_off0, sfa_off0, sfb_off0, e_off0;
            moe_consumer_init_offs<DO_SP, AB_STAGE, true>(warp_idx, lane_idx, a_off0, b_off0, sfa_off0, sfb_off0, e_off0);

            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int wm = 0; wm < 2; ++wm)
                    #pragma unroll
                    for (int wn = 0; wn < 8; ++wn) acc[i][wm][wn] = 0.0f;

            for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
                moe_mma_k_step<DO_SP, AB_STAGE, true>(
                    smem_base, a_off0, b_off0, sfa_off0, sfb_off0, e_off0, c_idx, c_par, acc
                );
            }
        }

         // === FUSED TRIPLE EPILOGUE: dSwiGLU/dGeGLU + dS + dH_row [SR] + dH_col [SR] + A'_col ===
        constexpr uint32_t EPI_RSB = 272u; // 136 * 2B
        int rm0 = (warp_idx >> 1) * 32;
        int warp_n = warp_idx & 1;
        int g_lane = lane_idx >> 2;
        int t_lane = lane_idx & 3;
        uint32_t epi_sbase = smem_base + L::SC_OFF;

         // 1) Two GLU passes (hp=0, 1) of 128 H-cols through sEpi
        ptx_static_for<2>([&](auto HP) {
            constexpr int hp = HP.value;
            {
                float outer_scale = bwd_scales[6]; // sDO * sW2
                int N1_pad = I_pad << 1;
                int tok_start = tile_tok_start[m_tile];
                int valid_rows = tile_valid[m_tile];
                ptx_static_for<2>([&](auto WM) {
                    constexpr int wm = WM.value;
                    ptx_static_for<2>([&](auto HALF) {
                        constexpr int half = HALF.value;
                        int r_in128 = rm0 + wm * 16 + half * 8 + g_lane;
                        int r_glob = m_tile * 128 + r_in128;
                        bool is_val = (r_in128 < valid_rows);
                        float s_row = is_val ? sorted_scores[tok_start + r_in128] : 0.0f;

                        const uint8_t* h_row = h_fp8 + static_cast<int64_t>(r_glob) * N1_pad;
                        const uint8_t* hsf_row = h_sf + static_cast<int64_t>(r_glob) * (N1_pad >> 5);
                        uint32_t epi_row = epi_sbase + static_cast<uint32_t>(r_in128 * 272);

                        uint16_t hsf_pair = *reinterpret_cast<const uint16_t*>(hsf_row + n_tile * 8 + warp_n * 4 + hp * 2);
                        float h_sf_01 = decode_ue8m0(static_cast<uint8_t>(hsf_pair & 0xffu));
                        float h_sf_23 = decode_ue8m0(static_cast<uint8_t>(hsf_pair >> 8));
                        float ds_part = 0.0f;

                        ptx_static_for<4>([&](auto J) {
                            constexpr int j = J.value;
                            constexpr int wn = hp * 4 + j;
                            int i_col0 = n_tile * 128 + warp_n * 64 + wn * 8 + t_lane * 2;
                            float da0 = acc[half * 2][wm][wn] * outer_scale;
                            float da1 = acc[half * 2 + 1][wm][wn] * outer_scale;
                            float h_sf_v = (j < 2) ? h_sf_01 : h_sf_23;
                            uint32_t h4 = *reinterpret_cast<const uint32_t*>(h_row + (i_col0 << 1));
                            float g0, u0, g1, u1;
                            dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(h4 & 0xffffu), h_sf_v, g0, u0);
                            dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(h4 >> 16), h_sf_v, g1, u1);
                            float a0, dg0, du0, a1, dg1, du1;
                            moe_eval_glu_bwd(s_row * da0, g0, u0, is_gelu, a0, dg0, du0);
                            moe_eval_glu_bwd(s_row * da1, g1, u1, is_gelu, a1, dg1, du1);
                            if (!is_val) {
                                a0 = a1 = dg0 = du0 = dg1 = du1 = 0.0f;
                            }
                            ds_part += da0 * a0 + da1 * a1;
                            acc[half * 2][wm][wn] = s_row * a0;
                            acc[half * 2 + 1][wm][wn] = s_row * a1;
                            int c_epi = warp_n * 64 + j * 16 + t_lane * 4;
                            ptx_sts_v2_u32(
                                epi_row + static_cast<uint32_t>(c_epi * 2),
                                f32x2_to_bf16x2(dg0, du0),
                                f32x2_to_bf16x2(dg1, du1)
                            );
                        });

                        ds_part = quad_reduce_sum(ds_part);
                        if (t_lane == 0 && is_val) {
                            int slot_row = sorted_slot[tok_start + r_in128];
                            red_global_add_f32(ds_f32 + slot_row, ds_part);
                        }
                    });
                });
            }

            ptx_bar_sync(1, 256);
            {
                uint32_t epi_rd = ptx_smem_epoch_u32(epi_sbase);
                float inv_sDH = bwd_scales[3]; // 1 / sDH
                int N1_pad = I_pad << 1;
                int num_k_dx = N1_pad >> (DH_SP ? 8 : 7);

                 // --- Emit dH_row from sEpi (2-lane/16 dense or 4-lane/32 sparse-4:8, unbiased E2M1 SR) ---
                if constexpr (!DH_SP) {
                    int r_epi = tidx >> 1;
                    int q2 = tidx & 1;
                    int r_glob_epi = m_tile * 128 + r_epi;
                    uint32_t row_sb = epi_rd + static_cast<uint32_t>(r_epi * 272);
                    #pragma unroll 1
                    for (int b16 = 0; b16 < 8; ++b16) {
                        uint32_t u0, u1, u2, u3;
                        ptx_lds_v4_u32(row_sb + static_cast<uint32_t>((b16 * 16 + q2 * 8) * 2), u0, u1, u2, u3);
                        float f[8];
                        bf16x2_to_f32x2(u0, f[0], f[1]);
                        bf16x2_to_f32x2(u1, f[2], f[3]);
                        bf16x2_to_f32x2(u2, f[4], f[5]);
                        bf16x2_to_f32x2(u3, f[6], f[7]);
                        int h_col = n_tile * 256 + ((b16 >> 2) * 128) + hp * 64 + ((b16 & 3) * 16);
                        uint32_t p_lo, p_hi, sf;
                        moe_coop2_quant8_e2m1(f, inv_sDH, true, sr_seed, static_cast<uint32_t>(r_glob_epi), static_cast<uint32_t>((h_col >> 3) + q2), p_lo, p_hi, sf);
                        if (q2 == 0) {
                            st_global_64(dh_row_fp4 + static_cast<int64_t>(r_glob_epi) * (N1_pad >> 1) + (h_col >> 1), p_lo, p_hi);
                            int k_dx = h_col >> 7;
                            int sf_sub = (h_col >> 4) & 7;
                            dh_row_sfa[static_cast<int64_t>(m_tile * num_k_dx + k_dx) * 1024 + r_epi * 8 + sf_sub] = static_cast<uint8_t>(sf);
                        }
                    }
                } else {
                    int g64 = tidx >> 2;
                    int q4 = tidx & 3;
                    #pragma unroll 1
                    for (int rh = 0; rh < 2; ++rh) {
                        int r_epi = rh * 64 + g64;
                        int r_glob_epi = m_tile * 128 + r_epi;
                        uint32_t row_sb = epi_rd + static_cast<uint32_t>(r_epi * 272);
                        #pragma unroll 1
                        for (int b32 = 0; b32 < 4; ++b32) {
                            uint32_t u0, u1, u2, u3;
                            ptx_lds_v4_u32(row_sb + static_cast<uint32_t>((b32 * 32 + q4 * 8) * 2), u0, u1, u2, u3);
                            float f[8];
                            bf16x2_to_f32x2(u0, f[0], f[1]);
                            bf16x2_to_f32x2(u1, f[2], f[3]);
                            bf16x2_to_f32x2(u2, f[4], f[5]);
                            bf16x2_to_f32x2(u3, f[6], f[7]);
                            int h_col = n_tile * 256 + ((b32 >> 1) * 128) + hp * 64 + ((b32 & 1) * 32);
                            uint32_t pk_lo, pk_hi, sf, e_u16;
                            moe_coop4_quant8_sp48(f, q4, inv_sDH, true, sr_seed, static_cast<uint32_t>(r_glob_epi), static_cast<uint32_t>((h_col >> 3) + q4), pk_lo, pk_hi, sf, e_u16);
                            if (q4 == 0) {
                                st_global_64(dh_row_fp4 + static_cast<int64_t>(r_glob_epi) * (N1_pad >> 2) + (h_col >> 2), pk_lo, pk_hi);
                                int k_dx = h_col >> 8;
                                int sf_sub = (h_col >> 5) & 7;
                                dh_row_sfa[static_cast<int64_t>(m_tile * num_k_dx + k_dx) * 1024 + r_epi * 8 + sf_sub] = static_cast<uint8_t>(sf);
                                *reinterpret_cast<uint16_t*>(dh_row_e + static_cast<int64_t>(m_tile * num_k_dx + k_dx) * 2048 + r_epi * 16 + sf_sub * 2) = static_cast<uint16_t>(e_u16);
                            }
                        }
                    }
                }

                 // --- Emit transposed dH_col from sEpi (2-lane/16 dense or 4-lane/32 sparse-4:8, SR) ---
                int num_n1_128 = N1_pad >> 7;
                if constexpr (!DH_SP) {
                    int c_epi = tidx >> 1;
                    int q2 = tidx & 1;
                    int h_dim_col = n_tile * 256 + (c_epi >> 6) * 128 + hp * 64 + (c_epi & 63);
                    int h_tile128 = h_dim_col >> 7;
                    int h_in128 = h_dim_col & 127;
                    #pragma unroll 1
                    for (int t16 = 0; t16 < 8; ++t16) {
                        uint32_t cb = epi_rd + static_cast<uint32_t>((t16 * 16 + q2 * 8) * 272 + c_epi * 2);
                        float f[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) f[i] = ptx_bf16_u16_to_f32(ptx_lds_u16(cb + static_cast<uint32_t>(i) * EPI_RSB));
                        uint32_t p_lo, p_hi, sf;
                        moe_coop2_quant8_e2m1(f, inv_sDH, true, sr_seed ^ 0xA5A5A5A5u, static_cast<uint32_t>(m_tile * 16 + t16 * 2 + q2), static_cast<uint32_t>(h_dim_col), p_lo, p_hi, sf);
                        if (q2 == 0) {
                            st_global_64(dh_col_fp4 + (static_cast<int64_t>(m_tile) * N1_pad + h_dim_col) * 64 + t16 * 8, p_lo, p_hi);
                            dh_col_sfa[static_cast<int64_t>(m_tile * num_n1_128 + h_tile128) * 1024 + h_in128 * 8 + t16] = static_cast<uint8_t>(sf);
                        }
                    }
                } else {
                    int g64 = tidx >> 2;
                    int q4 = tidx & 3;
                    int k256_idx = tile_k256_idx[m_tile];
                    int k256_half = tile_k256_half[m_tile];
                    int is_last_odd = tile_is_last_odd[m_tile];
                    #pragma unroll 1
                    for (int ch = 0; ch < 2; ++ch) {
                        int c_epi = ch * 64 + g64;
                        int h_dim_col = n_tile * 256 + (c_epi >> 6) * 128 + hp * 64 + (c_epi & 63);
                        int h_tile128 = h_dim_col >> 7;
                        int h_in128 = h_dim_col & 127;
                        #pragma unroll 1
                        for (int t32 = 0; t32 < 4; ++t32) {
                            uint32_t cb = epi_rd + static_cast<uint32_t>((t32 * 32 + q4 * 8) * 272 + c_epi * 2);
                            float f[8];
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) f[i] = ptx_bf16_u16_to_f32(ptx_lds_u16(cb + static_cast<uint32_t>(i) * EPI_RSB));
                            uint32_t pk_lo, pk_hi, sf, e_u16;
                            moe_coop4_quant8_sp48(f, q4, inv_sDH, true, sr_seed ^ 0xA5A5A5A5u, static_cast<uint32_t>(m_tile * 16 + t32 * 4 + q4), static_cast<uint32_t>(h_dim_col), pk_lo, pk_hi, sf, e_u16);
                            if (q4 == 0) {
                                uint8_t* base_fp4 = dh_col_fp4 + (static_cast<int64_t>(k256_idx) * N1_pad + h_dim_col) * 64;
                                st_global_64(base_fp4 + k256_half * 32 + t32 * 8, pk_lo, pk_hi);
                                int64_t sfa_tc = static_cast<int64_t>(k256_idx) * num_n1_128 + h_tile128;
                                dh_col_sfa[sfa_tc * 1024 + h_in128 * 8 + k256_half * 4 + t32] = static_cast<uint8_t>(sf);
                                *reinterpret_cast<uint16_t*>(dh_col_e + sfa_tc * 2048 + h_in128 * 16 + k256_half * 8 + t32 * 2) = static_cast<uint16_t>(e_u16);
                                if (is_last_odd) {
                                    st_global_64(base_fp4 + 32 + t32 * 8, 0u, 0u);
                                    dh_col_sfa[sfa_tc * 1024 + h_in128 * 8 + 4 + t32] = 0u;
                                    *reinterpret_cast<uint16_t*>(dh_col_e + sfa_tc * 2048 + h_in128 * 16 + 8 + t32 * 2) = 0x4444u;
                                }
                            }
                        }
                    }
                }
            }
            ptx_bar_sync(1, 256);
        });

         // 2) Emit transposed A'_col from acc (now holding s_row * A) via 1 pass of sEpi
        ptx_static_for<2>([&](auto WM) {
            constexpr int wm = WM.value;
            ptx_static_for<2>([&](auto HALF) {
                constexpr int half = HALF.value;
                int r_in128 = rm0 + wm * 16 + half * 8 + g_lane;
                uint32_t epi_row = epi_sbase + static_cast<uint32_t>(r_in128 * 272);
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) {
                    int c_epi_w = warp_n * 64 + wn * 8 + t_lane * 2;
                    ptx_sts_u32(epi_row + static_cast<uint32_t>(c_epi_w * 2), f32x2_to_bf16x2(acc[half * 2][wm][wn], acc[half * 2 + 1][wm][wn]));
                }
            });
        });
        ptx_bar_sync(1, 256);
        {
            uint32_t epi_ap = ptx_smem_epoch_u32(epi_sbase);
            float inv_sAp = bwd_scales[5]; // 1 / sAp
            int num_i_128 = I_pad >> 7;

            if constexpr (!AP_SP) {
                int c_ap = tidx >> 1;
                int q2 = tidx & 1;
                int i_dim_col = n_tile * 128 + c_ap;
                #pragma unroll 1
                for (int t16 = 0; t16 < 8; ++t16) {
                    uint32_t cb = epi_ap + static_cast<uint32_t>((t16 * 16 + q2 * 8) * 272 + c_ap * 2);
                    float f[8];
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) f[i] = ptx_bf16_u16_to_f32(ptx_lds_u16(cb + static_cast<uint32_t>(i) * EPI_RSB));
                    uint32_t p_lo, p_hi, sf;
                    moe_coop2_quant8_e2m1(f, inv_sAp, false, 0u, 0u, 0u, p_lo, p_hi, sf);
                    if (q2 == 0) {
                        st_global_64(ap_col_fp4 + (static_cast<int64_t>(m_tile) * I_pad + i_dim_col) * 64 + t16 * 8, p_lo, p_hi);
                        ap_col_sfa[static_cast<int64_t>(m_tile * num_i_128 + n_tile) * 1024 + c_ap * 8 + t16] = static_cast<uint8_t>(sf);
                    }
                }
            } else {
                int g64 = tidx >> 2;
                int q4 = tidx & 3;
                int k256_idx = tile_k256_idx[m_tile];
                int k256_half = tile_k256_half[m_tile];
                int is_last_odd = tile_is_last_odd[m_tile];
                #pragma unroll 1
                for (int ch = 0; ch < 2; ++ch) {
                    int c_ap = ch * 64 + g64;
                    int i_dim_col = n_tile * 128 + c_ap;
                    #pragma unroll 1
                    for (int t32 = 0; t32 < 4; ++t32) {
                        uint32_t cb = epi_ap + static_cast<uint32_t>((t32 * 32 + q4 * 8) * 272 + c_ap * 2);
                        float f[8];
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) f[i] = ptx_bf16_u16_to_f32(ptx_lds_u16(cb + static_cast<uint32_t>(i) * EPI_RSB));
                        uint32_t pk_lo, pk_hi, sf, e_u16;
                        moe_coop4_quant8_sp48(f, q4, inv_sAp, false, 0u, 0u, 0u, pk_lo, pk_hi, sf, e_u16);
                        if (q4 == 0) {
                            uint8_t* base_fp4 = ap_col_fp4 + (static_cast<int64_t>(k256_idx) * I_pad + i_dim_col) * 64;
                            st_global_64(base_fp4 + k256_half * 32 + t32 * 8, pk_lo, pk_hi);
                            int64_t sfa_tap = static_cast<int64_t>(k256_idx) * num_i_128 + n_tile;
                            ap_col_sfa[sfa_tap * 1024 + c_ap * 8 + k256_half * 4 + t32] = static_cast<uint8_t>(sf);
                            *reinterpret_cast<uint16_t*>(ap_col_e + sfa_tap * 2048 + c_ap * 16 + k256_half * 8 + t32 * 2) = static_cast<uint16_t>(e_u16);
                            if (is_last_odd) {
                                st_global_64(base_fp4 + 32 + t32 * 8, 0u, 0u);
                                ap_col_sfa[sfa_tap * 1024 + c_ap * 8 + 4 + t32] = 0u;
                                *reinterpret_cast<uint16_t*>(ap_col_e + sfa_tap * 2048 + c_ap * 16 + 8 + t32 * 2) = 0x4444u;
                            }
                        }
                    }
                }
            }
        }
        ptx_bar_sync(1, 256);

        tile_idx = moe_clc_follower_next(smem_base, L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF, c_seq);
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_bwd_dh_ddd(
    const uint8_t* __restrict__ do_fp4, const uint8_t* __restrict__ do_sfa, const uint32_t* __restrict__ do_e,
    __grid_constant__ const PtxTensorMap tmap_w2c, const uint8_t* __restrict__ w2c_sfb,
    const uint8_t* __restrict__ h_fp8, const uint8_t* __restrict__ h_sf,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot, const float* __restrict__ sorted_scores,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_tok_start, const int32_t* __restrict__ tile_valid,
    const int32_t* __restrict__ tile_k256_idx, const int32_t* __restrict__ tile_k256_half, const int32_t* __restrict__ tile_is_last_odd,
    const int32_t* __restrict__ plan_meta, float* __restrict__ ds_f32,
    uint8_t* __restrict__ dh_row_fp4, uint8_t* __restrict__ dh_row_sfa, uint8_t* __restrict__ dh_row_e,
    uint8_t* __restrict__ dh_col_fp4, uint8_t* __restrict__ dh_col_sfa, uint8_t* __restrict__ dh_col_e,
    uint8_t* __restrict__ ap_col_fp4, uint8_t* __restrict__ ap_col_sfa, uint8_t* __restrict__ ap_col_e,
    const float* __restrict__ bwd_scales, uint32_t sr_seed, int H_pad, int I_pad, int is_gelu
) {
    mt_moe_bwd_dh_impl<false, false, false>(do_fp4, do_sfa, do_e, &tmap_w2c, w2c_sfb, h_fp8, h_sf, sorted_tok, sorted_slot, sorted_scores, tile_expert, tile_tok_start, tile_valid, tile_k256_idx, tile_k256_half, tile_is_last_odd, plan_meta, ds_f32, dh_row_fp4, dh_row_sfa, dh_row_e, dh_col_fp4, dh_col_sfa, dh_col_e, ap_col_fp4, ap_col_sfa, ap_col_e, bwd_scales, sr_seed, H_pad, I_pad, is_gelu);
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_bwd_dh_dds(
    const uint8_t* __restrict__ do_fp4, const uint8_t* __restrict__ do_sfa, const uint32_t* __restrict__ do_e,
    __grid_constant__ const PtxTensorMap tmap_w2c, const uint8_t* __restrict__ w2c_sfb,
    const uint8_t* __restrict__ h_fp8, const uint8_t* __restrict__ h_sf,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot, const float* __restrict__ sorted_scores,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_tok_start, const int32_t* __restrict__ tile_valid,
    const int32_t* __restrict__ tile_k256_idx, const int32_t* __restrict__ tile_k256_half, const int32_t* __restrict__ tile_is_last_odd,
    const int32_t* __restrict__ plan_meta, float* __restrict__ ds_f32,
    uint8_t* __restrict__ dh_row_fp4, uint8_t* __restrict__ dh_row_sfa, uint8_t* __restrict__ dh_row_e,
    uint8_t* __restrict__ dh_col_fp4, uint8_t* __restrict__ dh_col_sfa, uint8_t* __restrict__ dh_col_e,
    uint8_t* __restrict__ ap_col_fp4, uint8_t* __restrict__ ap_col_sfa, uint8_t* __restrict__ ap_col_e,
    const float* __restrict__ bwd_scales, uint32_t sr_seed, int H_pad, int I_pad, int is_gelu
) {
    mt_moe_bwd_dh_impl<false, false, true>(do_fp4, do_sfa, do_e, &tmap_w2c, w2c_sfb, h_fp8, h_sf, sorted_tok, sorted_slot, sorted_scores, tile_expert, tile_tok_start, tile_valid, tile_k256_idx, tile_k256_half, tile_is_last_odd, plan_meta, ds_f32, dh_row_fp4, dh_row_sfa, dh_row_e, dh_col_fp4, dh_col_sfa, dh_col_e, ap_col_fp4, ap_col_sfa, ap_col_e, bwd_scales, sr_seed, H_pad, I_pad, is_gelu);
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_bwd_dh_sss(
    const uint8_t* __restrict__ do_fp4, const uint8_t* __restrict__ do_sfa, const uint32_t* __restrict__ do_e,
    __grid_constant__ const PtxTensorMap tmap_w2c, const uint8_t* __restrict__ w2c_sfb,
    const uint8_t* __restrict__ h_fp8, const uint8_t* __restrict__ h_sf,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ sorted_slot, const float* __restrict__ sorted_scores,
    const int32_t* __restrict__ tile_expert, const int32_t* __restrict__ tile_tok_start, const int32_t* __restrict__ tile_valid,
    const int32_t* __restrict__ tile_k256_idx, const int32_t* __restrict__ tile_k256_half, const int32_t* __restrict__ tile_is_last_odd,
    const int32_t* __restrict__ plan_meta, float* __restrict__ ds_f32,
    uint8_t* __restrict__ dh_row_fp4, uint8_t* __restrict__ dh_row_sfa, uint8_t* __restrict__ dh_row_e,
    uint8_t* __restrict__ dh_col_fp4, uint8_t* __restrict__ dh_col_sfa, uint8_t* __restrict__ dh_col_e,
    uint8_t* __restrict__ ap_col_fp4, uint8_t* __restrict__ ap_col_sfa, uint8_t* __restrict__ ap_col_e,
    const float* __restrict__ bwd_scales, uint32_t sr_seed, int H_pad, int I_pad, int is_gelu
) {
    mt_moe_bwd_dh_impl<true, true, true>(do_fp4, do_sfa, do_e, &tmap_w2c, w2c_sfb, h_fp8, h_sf, sorted_tok, sorted_slot, sorted_scores, tile_expert, tile_tok_start, tile_valid, tile_k256_idx, tile_k256_half, tile_is_last_odd, plan_meta, ds_f32, dh_row_fp4, dh_row_sfa, dh_row_e, dh_col_fp4, dh_col_sfa, dh_col_e, ap_col_fp4, ap_col_sfa, ap_col_e, bwd_scales, sr_seed, H_pad, I_pad, is_gelu);
}
