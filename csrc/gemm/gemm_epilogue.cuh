#pragma once
// Shared SM121A Fused GEMM Epilogue Quantizers:
//   EPI_NVFP4 (1): Block-16 E2M1 + UE4M3 scales (optional 32-elem RHT Hadamard)
//   EPI_MXFP8 (2): Block-32 E4M3 + UE8M0 scales (optional 32-elem RHT Hadamard)
//   EPI_S2F6  (3): Native PTX 9.1 S2F6x2 (`F2FP.SATFINITE.S2_6`) + UE8M0 scales (optional 32-elem RHT)
// Zero BF16 DRAM round-trip, zero spills, arbitrary (M, N) edge-safe!

#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_prune.cuh"
#include "common/ptx/ptx_quant_blk.cuh"
#include "common/swizzle.cuh"

// Quad max reduction over 4 threads sharing the same MMA row (t_lane = 0..3).
__device__ __forceinline__ float gemm_quad_max_f32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

// Fused Epilogue: Block-16 NVFP4 (E2M1 [M, N/2] + UE4M3 scales [M, N/16]) + optional RHT-32.
template <int NUM_WM, bool USE_RHT>
__device__ __forceinline__ void gemm_epilogue_quant_nvfp4(
    const float (&acc)[NUM_WM][8][4],
    float outer_scale,
    uint32_t epi_base,
    uint8_t* gOut,
    uint8_t* gScale,
    int M, int N, int row_tile, int col_tile,
    int g_lane, int t_lane, int lane,
    uint32_t rht_mask, uint64_t pol_first
) {
    int n_bytes = N >> 1;
    int n_sf = N >> 4;
    #pragma unroll
    for (int wm = 0; wm < NUM_WM; ++wm) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int g_row_lane = row_tile + wm * 16 + half * 8 + g_lane;
            #pragma unroll
            for (int w32 = 0; w32 < 2; ++w32) {
                float v[8];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v[2 * k]     = acc[wm][w32 * 4 + k][half * 2]     * outer_scale;
                    v[2 * k + 1] = acc[wm][w32 * 4 + k][half * 2 + 1] * outer_scale;
                }
                if constexpr (USE_RHT) {
                    ptx_rht32_quad_inplace(v, t_lane, rht_mask);
                }
                // Two independent block-16 scales (cols 0..15 -> v[0..3], cols 16..31 -> v[4..7])
                float am0 = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
                float am1 = fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7])));
                am0 = gemm_quad_max_f32(am0);
                am1 = gemm_quad_max_f32(am1);
                float inv0, inv1;
                uint8_t sf0 = encode_ue4m3(am0 * (1.0f / 6.0f), inv0);
                uint8_t sf1 = encode_ue4m3(am1 * (1.0f / 6.0f), inv1);

                uint32_t pk = ptx_cvt_f32x8_to_e2m1x8(
                    v[0] * inv0, v[1] * inv0, v[2] * inv0, v[3] * inv0,
                    v[4] * inv1, v[5] * inv1, v[6] * inv1, v[7] * inv1
                );
                uint32_t p_tr = ptx_transpose_4x4_bytes_quad(pk, t_lane);
                ptx_sts_u32(epi_base + static_cast<uint32_t>((g_lane << 5) + (w32 << 4) + (t_lane << 2)), p_tr);

                if (t_lane == 0 && g_row_lane < M && gScale != nullptr) {
                    int sf_col = (col_tile >> 4) + w32 * 2;
                    if (sf_col < n_sf)     gScale[static_cast<int64_t>(g_row_lane) * n_sf + sf_col]     = sf0;
                    if (sf_col + 1 < n_sf) gScale[static_cast<int64_t>(g_row_lane) * n_sf + sf_col + 1] = sf1;
                }
            }
            __syncwarp();
            uint32_t epi_rd = ptx_smem_epoch_u32(epi_base);
            int r_loc = lane >> 1;
            if (r_loc < 8) {
                int c_16 = (lane & 1) << 4;
                int g_row = row_tile + wm * 16 + half * 8 + r_loc;
                int g_col_b = (col_tile >> 1) + c_16;
                if (g_row < M) {
                    uint8_t* gptr = gOut + static_cast<int64_t>(g_row) * n_bytes + g_col_b;
                    uint32_t smem_p = epi_rd + static_cast<uint32_t>((r_loc << 5) + c_16);
                    if (g_col_b + 15 < n_bytes && ((reinterpret_cast<uintptr_t>(gptr) & 15u) == 0u)) {
                        uint32_t q0, q1, q2, q3;
                        ptx_lds_v4_u32(smem_p, q0, q1, q2, q3);
                        st_global_128_na_hint(gptr, q0, q1, q2, q3, pol_first);
                    } else {
                        #pragma unroll
                        for (int b = 0; b < 16; ++b) {
                            if (g_col_b + b < n_bytes) {
                                uint32_t w32 = ptx_lds_u32(smem_p + static_cast<uint32_t>((b & ~3)));
                                gptr[b] = static_cast<uint8_t>((w32 >> ((b & 3) * 8)) & 0xffu);
                            }
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
}

// Fused Epilogue: Block-32 MXFP8 (E4M3 [M, N] + UE8M0 [M, N/32]) OR Native PTX 9.1 S2F6 (S2F6 [M, N] + UE8M0 [M, N/32]).
template <int NUM_WM, bool IS_S2F6, bool USE_RHT>
__device__ __forceinline__ void gemm_epilogue_quant_8bit(
    const float (&acc)[NUM_WM][8][4],
    float outer_scale,
    uint32_t epi_base,
    uint8_t* gOut,
    uint8_t* gScale,
    int M, int N, int row_tile, int col_tile,
    int g_lane, int t_lane, int lane,
    uint32_t rht_mask, uint64_t pol_first
) {
    int n_sf = N >> 5;
    #pragma unroll
    for (int wm = 0; wm < NUM_WM; ++wm) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            int r_off = half * 8 + g_lane;
            int g_row_lane = row_tile + wm * 16 + r_off;
            #pragma unroll
            for (int w32 = 0; w32 < 2; ++w32) {
                float v[8];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    v[2 * k]     = acc[wm][w32 * 4 + k][half * 2]     * outer_scale;
                    v[2 * k + 1] = acc[wm][w32 * 4 + k][half * 2 + 1] * outer_scale;
                }
                if constexpr (USE_RHT) {
                    ptx_rht32_quad_inplace(v, t_lane, rht_mask);
                }
                float am = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(v[i]));
                am = gemm_quad_max_f32(am);

                float inv_sf = 0.0f;
                uint8_t sf_code;
                if constexpr (IS_S2F6) {
                    // S2F6 range is [-2.0, +1.984375] (Q1.6 signed fixed-point); scale by pow2 >= am / 1.9375f
                    sf_code = encode_ue8m0_rp(am * (1.0f / 1.9375f), inv_sf);
                } else {
                    sf_code = encode_ue8m0_rp(am * (1.0f / 448.0f), inv_sf);
                }
                uint16_t sf16_inv = 0x7f7fu;
                if constexpr (IS_S2F6) {
                    // Hardware s2f6x2.f32 divides by 2^(sf_code-127) OR scales by inv_sf directly with sf16=0x7f7f!
                    // Using prescaled (v * inv_sf) with unit sf16=0x7f7f is invariant to scale-polarity and exact!
                    sf16_inv = 0x7f7fu;
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float a0 = v[2 * k] * inv_sf;
                    float a1 = v[2 * k + 1] * inv_sf;
                    uint16_t h16 = IS_S2F6
                        ? ptx_cvt_f32x2_to_s2f6x2_scaled(a0, a1, sf16_inv)
                        : quant_f32x2_to_e4m3x2(a0, a1);
                    ptx_sts_u16(epi_base + static_cast<uint32_t>((r_off << 6) + ((w32 * 4 + k) << 3) + (t_lane << 1)), h16);
                }
                if (t_lane == 0 && g_row_lane < M && gScale != nullptr) {
                    int sf_col = (col_tile >> 5) + w32;
                    if (sf_col < n_sf) gScale[static_cast<int64_t>(g_row_lane) * n_sf + sf_col] = sf_code;
                }
            }
        }
        __syncwarp();
        uint32_t epi_rd = ptx_smem_epoch_u32(epi_base);
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int r_loc = p * 8 + (lane >> 2);
            int c_16 = (lane & 3) << 4;
            int g_row = row_tile + wm * 16 + r_loc;
            int g_col = col_tile + c_16;
            if (g_row < M) {
                uint8_t* gptr = gOut + static_cast<int64_t>(g_row) * N + g_col;
                uint32_t smem_p = epi_rd + static_cast<uint32_t>((r_loc << 6) + c_16);
                if (g_col + 15 < N && ((reinterpret_cast<uintptr_t>(gptr) & 15u) == 0u)) {
                    uint32_t q0, q1, q2, q3;
                    ptx_lds_v4_u32(smem_p, q0, q1, q2, q3);
                    st_global_128_na_hint(gptr, q0, q1, q2, q3, pol_first);
                } else {
                    #pragma unroll
                    for (int b = 0; b < 16; ++b) {
                        if (g_col + b < N) {
                            uint32_t w32 = ptx_lds_u32(smem_p + static_cast<uint32_t>((b & ~3)));
                            gptr[b] = static_cast<uint8_t>((w32 >> ((b & 3) * 8)) & 0xffu);
                        }
                    }
                }
            }
        }
        __syncwarp();
    }
}
