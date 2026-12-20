#pragma once
// Shared SM121A (Blackwell GB10) GEMM tile loaders, 2-slot CLC scheduler, and warp-private STG epilogue.
// All raw SM121A PTX instructions live strictly in csrc/common/*.cuh.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_barrier.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_mma.cuh"
#include "common/ptx/ptx_prune.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/ptx/ptx_tma.cuh"
#include "common/reduce.cuh"
#include "common/swizzle.cuh"

// ----------------------------------------------------------------------------
// Predicated 256-Bit / 128-Bit Coalesced BF16 Row & SMEM Tile Loaders
// ----------------------------------------------------------------------------

__device__ __forceinline__ void gemm_load_16_bf16_pred(
    const __nv_bfloat16* row_ptr, int col0, int K, bool row_valid, float out[16]
) {
    if (row_valid && col0 + 16 <= K && ((reinterpret_cast<uintptr_t>(row_ptr + col0) & 31u) == 0u)) {
        ptx_unpack_bf16x16(ld_global_256_ef(row_ptr + col0), out);
    } else if (row_valid && col0 + 16 <= K && ((reinterpret_cast<uintptr_t>(row_ptr + col0) & 15u) == 0u)) {
        u32x4 a = ld_global_128_ef(row_ptr + col0);
        u32x4 b = ld_global_128_ef(row_ptr + col0 + 8);
        bf16x2_to_f32x2(a.x0, out[0], out[1]);   bf16x2_to_f32x2(a.x1, out[2], out[3]);
        bf16x2_to_f32x2(a.x2, out[4], out[5]);   bf16x2_to_f32x2(a.x3, out[6], out[7]);
        bf16x2_to_f32x2(b.x0, out[8], out[9]);   bf16x2_to_f32x2(b.x1, out[10], out[11]);
        bf16x2_to_f32x2(b.x2, out[12], out[13]); bf16x2_to_f32x2(b.x3, out[14], out[15]);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            int c = col0 + i;
            out[i] = (row_valid && c < K) ? __bfloat162float(row_ptr[c]) : 0.0f;
        }
    }
}

// Coalesced load of ROWS x 128 BF16 into bank-conflict-free ROWS x 136 SMEM tile (256 threads).
template <int ROWS>
__device__ __forceinline__ void gemm_load_bf16_tile_128c(
    uint16_t* __restrict__ sTile,
    const __nv_bfloat16* __restrict__ src,
    int R, int C, int r_blk, int c_blk
) {
    constexpr int ITERS = ROWS / 16;
    int tid = threadIdx.x;
    int c_off = (tid & 15) * 8;
    int r0 = tid >> 4;
    int gc0 = c_blk * 128 + c_off;
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int rl = r0 + it * 16;
        int gr = r_blk * ROWS + rl;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gr < R) {
            const __nv_bfloat16* rp = src + static_cast<int64_t>(gr) * C;
            if (gc0 + 8 <= C && ((reinterpret_cast<uintptr_t>(rp + gc0) & 15u) == 0u)) {
                u32x4 ld = ld_global_128_ef(rp + gc0);
                v = make_uint4(ld.x0, ld.x1, ld.x2, ld.x3);
            } else {
                uint16_t tmp[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int gc = gc0 + j;
                    tmp[j] = (gc < C) ? __bfloat16_as_ushort(rp[gc]) : 0u;
                }
                v = *reinterpret_cast<uint4*>(tmp);
            }
        }
        *reinterpret_cast<uint4*>(&sTile[rl * 136 + c_off]) = v;
    }
    __syncthreads();
}

// ----------------------------------------------------------------------------
// 2-Slot Pipelined Hardware CLC Work-Stealing Scheduler (PTX 9.4/9.5 Cluster Scope + ELECT)
// ----------------------------------------------------------------------------

template <int AB_STAGES>
__device__ __forceinline__ void gemm_clc_init_mbars(
    uint32_t full_mb, uint32_t empty_mb, uint32_t clc_mb, uint32_t clct_mb, uint32_t clcd_mb,
    uint32_t full_cnt, uint32_t clcd_cnt, uint32_t empty_cnt = 8u
) {
    #pragma unroll
    for (int s = 0; s < AB_STAGES; ++s) {
        ptx_mbar_init(full_mb + static_cast<uint32_t>(s) * 8u, full_cnt);
        ptx_mbar_init(empty_mb + static_cast<uint32_t>(s) * 8u, empty_cnt);
    }
    ptx_mbar_init(clc_mb, 1u);
    ptx_mbar_init(clc_mb + 8u, 1u);
    ptx_mbar_init(clct_mb, 1u);
    ptx_mbar_init(clct_mb + 8u, 1u);
    ptx_mbar_init(clcd_mb, clcd_cnt);
    ptx_mbar_init(clcd_mb + 8u, clcd_cnt);
    ptx_fence_mbarrier_init_cluster();
}

__device__ __forceinline__ void gemm_clc_producer_start(
    uint32_t clc_mb, uint32_t clct_mb, uint32_t clc_resp, int* clc_tid_ptr, int tile_id
) {
    clc_tid_ptr[0] = tile_id;
    ptx_mbar_arrive_release_cta(clct_mb);
    ptx_mbar_arrive_expect_tx_relaxed_cluster(clc_mb + 8u, 16u);
    ptx_clc_try_cancel_selfcast(clc_resp + 16u, clc_mb + 8u);
}

__device__ __forceinline__ int gemm_clc_producer_next(
    uint32_t clc_mb, uint32_t clct_mb, uint32_t clcd_mb, uint32_t clc_resp, int* clc_tid_ptr,
    int lane, int& seq, uint32_t& clc_par0, uint32_t& clc_par1, uint32_t& done_par0, uint32_t& done_par1
) {
    (void)lane;
    ptx_bar_warp_sync();
    int cur_slot = seq & 1;
    int next_slot = cur_slot ^ 1;
    int next_tid = -1;
    if (ptx_elect_sync()) {
        if (next_slot == 1) {
            ptx_mbar_wait_parity_acquire_cluster(clc_mb + 8u, clc_par1);
            clc_par1 ^= 1u;
        } else {
            ptx_mbar_wait_parity_acquire_cluster(clc_mb, clc_par0);
            clc_par0 ^= 1u;
        }
        ptx_fence_proxy_async_cta();
        int32_t nid = 0;
        if (ptx_clc_query_ctaid_x(clc_resp + static_cast<uint32_t>(next_slot) * 16u, nid)) next_tid = nid;
        if (seq > 0) {
            if (next_slot == 0) {
                ptx_mbar_wait_parity_acquire_cta(clcd_mb, done_par0);
                done_par0 ^= 1u;
            } else {
                ptx_mbar_wait_parity_acquire_cta(clcd_mb + 8u, done_par1);
                done_par1 ^= 1u;
            }
        }
        clc_tid_ptr[next_slot] = next_tid;
        ptx_mbar_arrive_release_cta(clct_mb + static_cast<uint32_t>(next_slot) * 8u);
        if (next_tid >= 0) {
            ptx_fence_proxy_async_read_release_cluster();
            ptx_mbar_arrive_expect_tx_relaxed_cluster(clc_mb + static_cast<uint32_t>(cur_slot) * 8u, 16u);
            ptx_clc_try_cancel_selfcast(
                clc_resp + static_cast<uint32_t>(cur_slot) * 16u,
                clc_mb + static_cast<uint32_t>(cur_slot) * 8u
            );
        }
    }
    ++seq;
    return __shfl_sync(0xffffffffu, next_tid, 0);
}

__device__ __forceinline__ int gemm_clc_consumer_next(
    uint32_t clct_mb, uint32_t clcd_mb, const int* clc_tid_ptr, int& c_seq
) {
    int c_slot = c_seq & 1;
    uint32_t clc_p = static_cast<uint32_t>((c_seq >> 1) & 1);
    ptx_mbar_wait_parity_acquire_cta(clct_mb + static_cast<uint32_t>(c_slot) * 8u, clc_p);
    int tile_idx = clc_tid_ptr[c_slot];
    ptx_bar_warp_sync();
    if (ptx_elect_sync()) {
        ptx_mbar_arrive_release_cta(clcd_mb + static_cast<uint32_t>(c_slot) * 8u);
    }
    ++c_seq;
    return tile_idx;
}

// ----------------------------------------------------------------------------
// Coalesced Bank-Conflict-Free Warp-Private 1 KB STG.NA BF16 Epilogue
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t gemm_add_bf16x2_f32(uint32_t a, uint32_t b) {
    float a0, a1, b0, b1;
    bf16x2_to_f32x2(a, a0, a1);
    bf16x2_to_f32x2(b, b0, b1);
    return f32x2_to_bf16x2(a0 + b0, a1 + b1);
}

template <int NUM_WM, bool APPLY_SCALE>
__device__ __forceinline__ void gemm_epilogue_stg_bf16(
    const float (&acc)[NUM_WM][8][4],
    float outer_scale,
    uint32_t epi_base,
    __nv_bfloat16* gC,
    int M, int N, int row_tile, int col_tile,
    int g_lane, int t_lane, int lane, uint64_t pol_c,
    int accum_c = 0,
    const __nv_bfloat16* gRes = nullptr
) {
    uint64_t gC_base = reinterpret_cast<uint64_t>(gC);
    const __nv_bfloat16* gAdd = (gRes != nullptr) ? gRes : (accum_c ? gC : nullptr);
    uint64_t gAdd_base = reinterpret_cast<uint64_t>(gAdd);
    #pragma unroll
    for (int wm = 0; wm < NUM_WM; ++wm) {
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) {
                float v0 = APPLY_SCALE ? (acc[wm][wn][half * 2] * outer_scale) : acc[wm][wn][half * 2];
                float v1 = APPLY_SCALE ? (acc[wm][wn][half * 2 + 1] * outer_scale) : acc[wm][wn][half * 2 + 1];
                uint32_t bf = f32x2_to_bf16x2(v0, v1);
                int chk = wn ^ g_lane;
                ptx_sts_u32(epi_base + static_cast<uint32_t>((g_lane << 7) + (chk << 4) + (t_lane << 2)), bf);
            }
            __syncwarp();
            uint32_t epi_rd = ptx_smem_epoch_u32(epi_base);
            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                int r_loc = p * 4 + (lane >> 3);
                int c_chk = lane & 7;
                int c_phy = c_chk ^ r_loc;
                uint32_t smem_p = epi_rd + static_cast<uint32_t>((r_loc << 7) + (c_phy << 4));
                int g_row = row_tile + wm * 16 + half * 8 + r_loc;
                int g_col = col_tile + (c_chk << 3);
                if (g_row < M) {
                    uint64_t off_b = (static_cast<uint64_t>(g_row) * N + g_col) * 2ull;
                    uint64_t gptr = gC_base + off_b;
                    uint64_t rptr = gAdd_base + off_b;
                    if (g_col + 7 < N && ((gptr & 15ull) == 0ull) && (gAdd == nullptr || ((rptr & 15ull) == 0ull))) {
                        uint32_t q0, q1, q2, q3;
                        ptx_lds_v4_u32(smem_p, q0, q1, q2, q3);
                        if (gAdd != nullptr) {
                            u32x4 prev = ld_global_128_ef(reinterpret_cast<const void*>(rptr));
                            q0 = gemm_add_bf16x2_f32(prev.x0, q0);
                            q1 = gemm_add_bf16x2_f32(prev.x1, q1);
                            q2 = gemm_add_bf16x2_f32(prev.x2, q2);
                            q3 = gemm_add_bf16x2_f32(prev.x3, q3);
                        }
                        st_global_128_na_hint(reinterpret_cast<void*>(gptr), q0, q1, q2, q3, pol_c);
                    } else {
                        #pragma unroll
                        for (int cr = 0; cr < 8; ++cr) {
                            if (g_col + cr < N) {
                                uint16_t raw_new = ptx_lds_u16(smem_p + cr * 2);
                                if (gAdd != nullptr) {
                                    uint16_t raw_old = *reinterpret_cast<const uint16_t*>(rptr + cr * 2);
                                    float sum = ptx_bf16_u16_to_f32(raw_old) + ptx_bf16_u16_to_f32(raw_new);
                                    *reinterpret_cast<__nv_bfloat16*>(gptr + cr * 2) = __float2bfloat16(sum);
                                } else {
                                    *reinterpret_cast<uint16_t*>(gptr + cr * 2) = raw_new;
                                }
                            }
                        }
                    }
                }
            }
            __syncwarp();
        }
    }
}

template <bool USE_SR>
__device__ __forceinline__ uint32_t gemm_pack_e4m3x4(
    float f0, float f1, float f2, float f3, float inv_sf,
    uint32_t seed, uint32_t k0, uint32_t k1, uint32_t salt, uint32_t step_t = 0u
) {
    if constexpr (USE_SR) {
        uint32_t r0 = ptx_hash_rng_u32(seed, k0, k1);
        return ptx_cvt_f32x4_to_e4m3x4_sr(f0 * inv_sf, f1 * inv_sf, f2 * inv_sf, f3 * inv_sf, r0, r0 ^ salt, step_t);
    } else {
        return ptx_cvt_f32x4_to_e4m3x4(f0 * inv_sf, f1 * inv_sf, f2 * inv_sf, f3 * inv_sf);
    }
}
