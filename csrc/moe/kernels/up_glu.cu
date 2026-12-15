// SM121A (Blackwell GB10) Fused Grouped MoE Up-Proj + SwiGLU/GeGLU + MXFP8 H Save + Dense/4:8-Sparse A.
// 384-thread Warp-Specialized (88/208 setmaxnreg), 4-warp coalesced X gather + TMA W1 + CLC (0 spills).
#include "moe/moe_common.cuh"

template <bool X_SP, bool A_SP>
__device__ __forceinline__ void mt_moe_up_proj_impl(
    const uint8_t* __restrict__ x_fp4,
    const uint8_t* __restrict__ x_sfa,
    const uint32_t* __restrict__ x_e,
    const PtxTensorMap* tmap_w1,
    const uint8_t* __restrict__ w1_sfb,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_tok_start,
    const int32_t* __restrict__ tile_valid,
    const int32_t* __restrict__ plan_meta,
    uint8_t* __restrict__ h_fp8,
    uint8_t* __restrict__ h_sf,
    uint8_t* __restrict__ a_fp4,
    uint8_t* __restrict__ a_sfa,
    uint8_t* __restrict__ a_e,
    const float* __restrict__ fwd_scales,
    int H_pad, int N1_pad, int is_gelu, int save_h
) {
    constexpr int AB_STAGE = X_SP ? 3 : 4;
    using L = MoeSmemLayout<X_SP, AB_STAGE, false>;

    ptx_pragma_mma_throughput();

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    if (threadIdx.x == 0) {
        ptx_prefetch_tensormap(tmap_w1);
        moe_init_cta_mbars<X_SP, AB_STAGE, false>(ptx_smem_u32(smem_raw), 129u, 352u);
    }
    ptx_fence_mbarrier_init_cluster();
    __syncthreads();

    if ((threadIdx.x >> 5) >= 8) {
        moe_gather_producer_run<X_SP, AB_STAGE, false>(
            ptx_smem_u32(smem_raw), x_fp4, x_sfa, x_e, tmap_w1, w1_sfb,
            sorted_tok, tile_expert, tile_tok_start, tile_valid,
            plan_meta[0], N1_pad >> 7, H_pad
        );
        return;
    }

    ptx_setmaxnreg_inc<208>();
    uint32_t smem_base = ptx_smem_u32(smem_raw);
    int tidx = threadIdx.x;
    int warp_idx = tidx >> 5;
    int lane_idx = tidx & 31;
    int total_m_tiles = plan_meta[0];
    int num_n_tiles = N1_pad >> 7;
    int num_k_tiles = H_pad >> (X_SP ? 8 : 7);
    int warp_n = warp_idx & 1;
    int g_lane = lane_idx >> 2;
    int t_lane = lane_idx & 3;
    int rm0 = (warp_idx >> 1) * 32;

    uint32_t a_off0, b_off0, sfa_off0, sfb_off0, e_off0;
    moe_consumer_init_offs<X_SP, AB_STAGE, false>(warp_idx, lane_idx, a_off0, b_off0, sfa_off0, sfb_off0, e_off0);

    float acc[4][2][8];
    int c_idx = 0, c_par = 0, c_seq = 0;
    int tile_idx = moe_clc_follower_next(smem_base, L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF, c_seq);

    while (tile_idx >= 0) {
        int m_tile, n_tile;
        ptx_rasterize_tile_swz8(tile_idx, total_m_tiles, num_n_tiles, m_tile, n_tile);

        #pragma unroll
        for (int i = 0; i < 4; ++i)
            #pragma unroll
            for (int wm = 0; wm < 2; ++wm)
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) acc[i][wm][wn] = 0.0f;

        for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
            moe_mma_k_step<X_SP, AB_STAGE, false>(
                smem_base, a_off0, b_off0, sfa_off0, sfb_off0, e_off0, c_idx, c_par, acc
            );
        }

        // === FUSED EPILOGUE: MXFP8 H Save + Zero-Shuffle SwiGLU/GeGLU + Dense/4:8-Sparse A ===
        float outer_scale = fwd_scales[11]; // sX * sW1
        float inv_sA = fwd_scales[10];      // 1 / sA
        int valid_rows = tile_valid[m_tile];
        int I_pad = N1_pad >> 1;
        int a_row_bytes = I_pad >> (A_SP ? 2 : 1);
        int num_k_down = I_pad >> (A_SP ? 8 : 7);
        uint32_t warp_sc = smem_base + L::SC_OFF + static_cast<uint32_t>(warp_idx * 1024);

        float h0[8], h1[8];
        ptx_static_for<2>([&](auto WM) {
            constexpr int wm = WM.value;
            ptx_static_for<2>([&](auto HALF) {
                constexpr int half = HALF.value;
                int r_in128 = rm0 + wm * 16 + half * 8 + g_lane;
                int r_glob = m_tile * 128 + r_in128;
                bool is_val = (r_in128 < valid_rows);

                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) {
                    h0[wn] = is_val ? (acc[half * 2][wm][wn] * outer_scale) : 0.0f;
                    h1[wn] = is_val ? (acc[half * 2 + 1][wm][wn] * outer_scale) : 0.0f;
                }

                // 1) Optional MXFP8 saved H (E4M3 + UE8M0/32)
                if (save_h) {
                    uint32_t sf_h_pack = 0u;
                    #pragma unroll
                    for (int blk32 = 0; blk32 < 2; ++blk32) {
                        int w_off = blk32 * 4;
                        float am = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            am = fmaxf(am, fmaxf(fabsf(h0[w_off + j]), fabsf(h1[w_off + j])));
                        }
                        am = quad_reduce_max(am);
                        float inv_sf;
                        uint8_t sf_u8 = encode_ue8m0_rp(am * (1.0f / 448.0f), inv_sf);
                        sf_h_pack |= (static_cast<uint32_t>(sf_u8) << (blk32 * 8));
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint16_t q16 = quant_f32x2_to_e4m3x2(h0[w_off + j] * inv_sf, h1[w_off + j] * inv_sf);
                            ptx_sts_u16(warp_sc + static_cast<uint32_t>(g_lane * 64 + (w_off + j) * 8 + t_lane * 2), q16);
                        }
                    }
                    __syncwarp();
                    uint32_t sc_rd = ptx_smem_epoch_u32(warp_sc);
                    uint32_t lv0, lv1, lv2, lv3;
                    ptx_lds_v4_u32(sc_rd + static_cast<uint32_t>(g_lane * 64 + t_lane * 16), lv0, lv1, lv2, lv3);
                    st_global_128_na(h_fp8 + static_cast<int64_t>(r_glob) * N1_pad + n_tile * 128 + warp_n * 64 + t_lane * 16, lv0, lv1, lv2, lv3);
                    if (t_lane == 0) {
                        *reinterpret_cast<uint16_t*>(h_sf + static_cast<int64_t>(r_glob) * (N1_pad >> 5) + n_tile * 4 + warp_n * 2) = static_cast<uint16_t>(sf_h_pack);
                    }
                    __syncwarp();
                }

                // 2) Fused GLU activation -> stage 8 rows x 32 floats in warp_sc
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) {
                    float av = is_val ? moe_eval_glu_fwd(h0[wn], h1[wn], is_gelu) : 0.0f;
                    ptx_sts_f32(warp_sc + static_cast<uint32_t>((g_lane * 32 + wn * 4 + t_lane) * 4), av);
                }
                __syncwarp();
                uint32_t sc_a = ptx_smem_epoch_u32(warp_sc);

                if constexpr (!A_SP) {
                    uint32_t p0 = 0u, p1 = 0u, sf_a = 0u;
                    int r8 = (lane_idx & 15) >> 1;
                    int b16 = lane_idx & 1;
                    if (lane_idx < 16) {
                        uint32_t sb = sc_a + static_cast<uint32_t>((r8 * 32 + b16 * 16) * 4);
                        float f[16];
                        ptx_lds_v4_f32(sb, f[0], f[1], f[2], f[3]);
                        ptx_lds_v4_f32(sb + 16u, f[4], f[5], f[6], f[7]);
                        ptx_lds_v4_f32(sb + 32u, f[8], f[9], f[10], f[11]);
                        ptx_lds_v4_f32(sb + 48u, f[12], f[13], f[14], f[15]);
                        moe_quant_16_e2m1(f, inv_sA, false, 0u, 0u, 0u, p0, p1, sf_a);
                    }
                    uint32_t p2 = __shfl_xor_sync(0xffffffffu, p0, 1);
                    uint32_t p3 = __shfl_xor_sync(0xffffffffu, p1, 1);
                    uint32_t sf_hi = __shfl_xor_sync(0xffffffffu, sf_a, 1);
                    if (lane_idx < 16 && b16 == 0) {
                        int rr_in128 = rm0 + wm * 16 + half * 8 + r8;
                        int rr_glob = m_tile * 128 + rr_in128;
                        int a_byte_off = n_tile * 32 + warp_n * 16;
                        int k_down = n_tile >> 1;
                        int sf_sub = (n_tile & 1) * 4 + warp_n * 2;
                        st_global_128_na(a_fp4 + static_cast<int64_t>(rr_glob) * a_row_bytes + a_byte_off, p0, p1, p2, p3);
                        *reinterpret_cast<uint16_t*>(a_sfa + static_cast<int64_t>(m_tile * num_k_down + k_down) * 1024 + rr_in128 * 8 + sf_sub) = static_cast<uint16_t>(sf_a | (sf_hi << 8));
                    }
                } else {
                    uint32_t sb = sc_a + static_cast<uint32_t>((g_lane * 32 + t_lane * 8) * 4);
                    float f0, f1, f2, f3, f4, f5, f6, f7;
                    ptx_lds_v4_f32(sb, f0, f1, f2, f3);
                    ptx_lds_v4_f32(sb + 16u, f4, f5, f6, f7);
                    float k0, k1, k2, k3;
                    uint32_t nib;
                    ptx_prune_48_pairs_l2_scalars(f0, f1, f2, f3, f4, f5, f6, f7, k0, k1, k2, k3, nib);
                    float am = quad_reduce_max(fast_amax4_f32(k0, k1, k2, k3));
                    float inv_sf;
                    uint8_t sf_a = encode_ue4m3(am * inv_sA * (1.0f / 6.0f), inv_sf);
                    float sc = inv_sA * inv_sf;
                    uint32_t pk16 = static_cast<uint32_t>(ptx_cvt_f32x4_to_e2m1x4_u16(k0 * sc, k1 * sc, k2 * sc, k3 * sc));
                    uint32_t nib_sh = nib << (t_lane * 4);
                    uint32_t e_u16 = nib_sh | __shfl_xor_sync(0xffffffffu, nib_sh, 1);
                    e_u16 |= __shfl_xor_sync(0xffffffffu, e_u16, 2);
                    uint32_t pk_lo = pk16 | (__shfl_xor_sync(0xffffffffu, pk16, 1) << 16);
                    uint32_t pk_hi = __shfl_xor_sync(0xffffffffu, pk_lo, 2);
                    if (t_lane == 0) {
                        int a_byte_off = n_tile * 16 + warp_n * 8;
                        int k_down = n_tile >> 2;
                        int sf_sub = (n_tile & 3) * 2 + warp_n;
                        int e_sub  = (n_tile & 3) * 4 + warp_n * 2;
                        st_global_64(a_fp4 + static_cast<int64_t>(r_glob) * a_row_bytes + a_byte_off, pk_lo, pk_hi);
                        a_sfa[static_cast<int64_t>(m_tile * num_k_down + k_down) * 1024 + r_in128 * 8 + sf_sub] = sf_a;
                        *reinterpret_cast<uint16_t*>(a_e + static_cast<int64_t>(m_tile * num_k_down + k_down) * 2048 + r_in128 * 16 + e_sub) = static_cast<uint16_t>(e_u16);
                    }
                }
                __syncwarp();
            });
        });

        tile_idx = moe_clc_follower_next(smem_base, L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF, c_seq);
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_up_d_d(
    const uint8_t* __restrict__ x_fp4, const uint8_t* __restrict__ x_sfa, const uint32_t* __restrict__ x_e,
    __grid_constant__ const PtxTensorMap tmap_w1, const uint8_t* __restrict__ w1_sfb,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_tok_start, const int32_t* __restrict__ tile_valid,
    const int32_t* __restrict__ plan_meta,
    uint8_t* __restrict__ h_fp8, uint8_t* __restrict__ h_sf,
    uint8_t* __restrict__ a_fp4, uint8_t* __restrict__ a_sfa, uint8_t* __restrict__ a_e,
    const float* __restrict__ fwd_scales, int H_pad, int N1_pad, int is_gelu, int save_h
) {
    mt_moe_up_proj_impl<false, false>(x_fp4, x_sfa, x_e, &tmap_w1, w1_sfb, sorted_tok, tile_expert, tile_tok_start, tile_valid, plan_meta, h_fp8, h_sf, a_fp4, a_sfa, a_e, fwd_scales, H_pad, N1_pad, is_gelu, save_h);
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_up_d_s(
    const uint8_t* __restrict__ x_fp4, const uint8_t* __restrict__ x_sfa, const uint32_t* __restrict__ x_e,
    __grid_constant__ const PtxTensorMap tmap_w1, const uint8_t* __restrict__ w1_sfb,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_tok_start, const int32_t* __restrict__ tile_valid,
    const int32_t* __restrict__ plan_meta,
    uint8_t* __restrict__ h_fp8, uint8_t* __restrict__ h_sf,
    uint8_t* __restrict__ a_fp4, uint8_t* __restrict__ a_sfa, uint8_t* __restrict__ a_e,
    const float* __restrict__ fwd_scales, int H_pad, int N1_pad, int is_gelu, int save_h
) {
    mt_moe_up_proj_impl<false, true>(x_fp4, x_sfa, x_e, &tmap_w1, w1_sfb, sorted_tok, tile_expert, tile_tok_start, tile_valid, plan_meta, h_fp8, h_sf, a_fp4, a_sfa, a_e, fwd_scales, H_pad, N1_pad, is_gelu, save_h);
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_moe_up_s_s(
    const uint8_t* __restrict__ x_fp4, const uint8_t* __restrict__ x_sfa, const uint32_t* __restrict__ x_e,
    __grid_constant__ const PtxTensorMap tmap_w1, const uint8_t* __restrict__ w1_sfb,
    const int32_t* __restrict__ sorted_tok, const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_tok_start, const int32_t* __restrict__ tile_valid,
    const int32_t* __restrict__ plan_meta,
    uint8_t* __restrict__ h_fp8, uint8_t* __restrict__ h_sf,
    uint8_t* __restrict__ a_fp4, uint8_t* __restrict__ a_sfa, uint8_t* __restrict__ a_e,
    const float* __restrict__ fwd_scales, int H_pad, int N1_pad, int is_gelu, int save_h
) {
    mt_moe_up_proj_impl<true, true>(x_fp4, x_sfa, x_e, &tmap_w1, w1_sfb, sorted_tok, tile_expert, tile_tok_start, tile_valid, plan_meta, h_fp8, h_sf, a_fp4, a_sfa, a_e, fwd_scales, H_pad, N1_pad, is_gelu, save_h);
}
