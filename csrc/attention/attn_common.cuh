#pragma once
// Shared SM121A (Blackwell GB10) Flex-Attention helper aliases delegating 100% to csrc/common/*.cuh.
// Zero duplicated inline PTX outside csrc/common/.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <stdint.h>

#include "common/ptx/ptx_barrier.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_mma.cuh"
#include "common/ptx/ptx_prune.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/ptx/ptx_tma.cuh"
#include "common/reduce.cuh"
#include "common/swizzle.cuh"

static constexpr float ATTN_PRESCALE_F   = 128.0f;
static constexpr float ATTN_PRESCALE_INV = 1.0f / 128.0f;

// Math & Reduction aliases -> csrc/common/ptx_math.cuh & reduce.cuh
__device__ __forceinline__ float attn_rcp_f32(float x) { return ptx_rcp_f32(x); }
__device__ __forceinline__ float attn_lg2_f32(float x) { return ptx_lg2_f32(x); }
__device__ __forceinline__ float attn_amax4_f32(float a0, float a1, float a2, float a3) {
    return fast_amax4_f32(a0, a1, a2, a3);
}
__device__ __forceinline__ float attn_amax8_f32(
    float a0, float a1, float a2, float a3, float a4, float a5, float a6, float a7
) {
    return fast_amax8_f32(a0, a1, a2, a3, a4, a5, a6, a7);
}
__device__ __forceinline__ float attn_quad_max_f32(float x) { return quad_reduce_max(x); }
__device__ __forceinline__ float attn_quad_sum_f32(float x) { return quad_reduce_sum(x); }
__device__ __forceinline__ float attn_bfly_max_1_f32(float x) { return pair_reduce_max(x); }

// Async copy, barrier & TMA aliases -> csrc/common/ptx_mem.cuh, ptx_barrier.cuh, ptx_tma.cuh
__device__ __forceinline__ void attn_cp_async_cg_16(void* s, const void* g) { ptx_cp_async_cg_16(s, g); }
__device__ __forceinline__ void attn_cp_async_commit() { ptx_cp_async_commit(); }
__device__ __forceinline__ void attn_cp_async_wait_all() { ptx_cp_async_wait_all(); }
__device__ __forceinline__ void attn_bar_sync(int bar_id, int nthr) { ptx_bar_sync(bar_id, nthr); }
__device__ __forceinline__ void attn_bar_arrive(int bar_id, int nthr) { ptx_bar_arrive(bar_id, nthr); }
__device__ __forceinline__ void attn_mbar_init(uint64_t* m, int cnt) { ptx_mbar_init(ptx_smem_u32(m), (uint32_t)cnt); }
__device__ __forceinline__ void attn_mbar_fence() { ptx_fence_mbarrier_init_cluster(); }
__device__ __forceinline__ void attn_mbar_expect_tx(uint64_t* m, int b) {
    ptx_mbar_arrive_expect_tx_release_cta(ptx_smem_u32(m), (uint32_t)b);
}
__device__ __forceinline__ void attn_mbar_arrive(uint64_t* m) { ptx_mbar_arrive_release_cta(ptx_smem_u32(m)); }
__device__ __forceinline__ void attn_mbar_wait(uint64_t* m, int par) {
    ptx_mbar_wait_parity_acquire_cta(ptx_smem_u32(m), (uint32_t)par);
}
__device__ __forceinline__ uint64_t attn_l2_evict_last() { return ptx_createpolicy_l2_evict_last(); }
__device__ __forceinline__ void attn_cp_bulk_g2s(
    void* dst, const void* src, int nbytes, uint64_t* mbar, uint64_t pol
) {
    ptx_cp_async_bulk_g2s_oob_hint(ptx_smem_u32(dst), src, (uint32_t)nbytes, ptx_smem_u32(mbar), pol);
}
template <int REGS> __device__ __forceinline__ void attn_setmaxnreg_inc() { ptx_setmaxnreg_inc<REGS>(); }
template <int REGS> __device__ __forceinline__ void attn_setmaxnreg_dec() { ptx_setmaxnreg_dec<REGS>(); }

// Tensor Core MMA aliases -> csrc/common/ptx_mma.cuh
template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void omma_sf_16864_bt(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    ptx_omma_sf_16864<BID_A, TID_A, BID_B, TID_B>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}

template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void omma_sf_sp_168128_bt(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    uint32_t e_reg, uint32_t sfa, uint32_t sfb
) {
    ptx_omma_sf_sp_168128<BID_A, TID_A, BID_B, TID_B>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, b2, b3, e_reg, sfa, sfb);
}

template <int BID_A, int TID_A, int BID_B, int TID_B>
__device__ __forceinline__ void qmma_sf_16832_bt(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb
) {
    ptx_qmma_sf_16832<BID_A, TID_A, BID_B, TID_B>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, sfb);
}

// Quantization, Scale, Transpose, Pruning & Atomic aliases -> csrc/common/
__device__ __forceinline__ void pow2_scale_for_p_block_ue4m3(
    float bm, float& ef, uint32_t& sfb, float& p2, int& act
) { ptx_pow2_scale_softmax_ue4m3(bm, ef, sfb, p2, act); }

__device__ __forceinline__ void pow2_scale_p_fast(
    float bm, float m_base, float& neg_off, uint32_t& sfb, float& p2
) { ptx_pow2_scale_softmax_ue4m3_fast(bm, m_base, neg_off, sfb, p2); }

__device__ __forceinline__ void st_global_64_na_el(void* ptr, uint2 v) {
    st_global_64_na_hint(ptr, v, ptx_createpolicy_l2_evict_last());
}
__device__ __forceinline__ void st_global_64_na_ef(void* ptr, uint2 v) {
    st_global_64_na_hint(ptr, v, ptx_createpolicy_l2_evict_first());
}

template <int ROW_B>
__device__ __forceinline__ int swz_nvfp4_row(int r, int col_b) {
    if constexpr (ROW_B == 32) return swz_fp8<32>(r, col_b);
    else if constexpr (ROW_B == 64) return swz_fp8<64>(r, col_b);
    else return (col_b < 32) ? swz_fp8<32>(r, col_b) : (128 * 32 + r * 16 + (col_b - 32));
}

__device__ __forceinline__ void pow2_scale_for_p_block_mxfp8(
    float bm, float& ef, uint32_t& sfb, float& p2, int& act
) { ptx_pow2_scale_softmax_mxfp8(bm, ef, sfb, p2, act); }

__device__ __forceinline__ void ue4m3_scale_from_amax(float am, uint32_t& sfb, float& inv) {
    ptx_ue4m3_scale_from_amax(am, sfb, inv);
}
__device__ __forceinline__ void ue8m0_scale_from_amax_fp8(float am, uint32_t& sfb, float& inv) {
    ptx_ue8m0_scale_from_amax_fp8(am, sfb, inv);
}
__device__ __forceinline__ uint32_t cvt_f32x8_to_e2m1x8_u32(
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7
) { return ptx_cvt_f32x8_to_e2m1x8(x0, x1, x2, x3, x4, x5, x6, x7); }

// Low-register LCG proportional dither + hardware F2FP E2M1x8 for unbiased NVFP4 Bwd dS / dS^T.
__device__ __forceinline__ uint32_t cvt_f32x8_to_e2m1x8_sr_u32(
    float x0, float x1, float x2, float x3, float x4, float x5, float x6, float x7, uint32_t s
) {
    auto step_pair = [&](float a, float b, float& oa, float& ob) {
        s = s * 1664525u + 1013904223u;
        float ua = __uint_as_float((s >> 9) | 0x3F800000u) - 1.5f;
        float ub = __uint_as_float(((s << 3) & 0x007FFFFFu) | 0x3F800000u) - 1.5f;
        oa = __fmaf_rn(ua, fabsf(a) * 0.25f, a);
        ob = __fmaf_rn(ub, fabsf(b) * 0.25f, b);
    };
    float d0, d1, d2, d3, d4, d5, d6, d7;
    step_pair(x0, x1, d0, d1);
    step_pair(x2, x3, d2, d3);
    step_pair(x4, x5, d4, d5);
    step_pair(x6, x7, d6, d7);
    return ptx_cvt_f32x8_to_e2m1x8(d0, d1, d2, d3, d4, d5, d6, d7);
}

__device__ __forceinline__ void cvt_e2m1x4_u16_to_f32x4(
    uint16_t pk, float& o0, float& o1, float& o2, float& o3
) { ptx_cvt_e2m1x4_u16_to_f32x4(pk, o0, o1, o2, o3); }

__device__ __forceinline__ void cvt_e2m1x8_u32_to_f32x8(
    uint32_t pk, float& o0, float& o1, float& o2, float& o3, float& o4, float& o5, float& o6, float& o7
) { ptx_cvt_e2m1x8_to_f32x8(pk, o0, o1, o2, o3, o4, o5, o6, o7); }

__device__ __forceinline__ uint32_t cvt_f32x4_to_e4m3x4_u32(float f0, float f1, float f2, float f3) {
    return ptx_cvt_f32x4_to_e4m3x4(f0, f1, f2, f3);
}
__device__ __forceinline__ uint32_t transpose_4x4_bytes_quad(uint32_t v, int lt) {
    return ptx_transpose_4x4_bytes_quad(v, lt);
}
__device__ __forceinline__ uint32_t transpose_2x2_u16_quad(uint32_t v, int lane) {
    return ptx_transpose_2x2_u16_quad(v, lane);
}
__device__ __forceinline__ void select_top2_of_4_pairs_f32_fast(
    float s0, float s1, float s2, float s3, float s4, float s5, float s6, float s7,
    float& oa, float& ob, float& oc, float& od, uint32_t& nib, float& gmax
) { ptx_prune_48_pairs_max(s0, s1, s2, s3, s4, s5, s6, s7, oa, ob, oc, od, nib, gmax); }

__device__ __forceinline__ void gather_2_of_4_pairs_by_nib_f32(
    float a0, float b0, float a1, float b1, float a2, float b2, float a3, float b3,
    uint32_t nib, float& o0, float& o1, float& o2, float& o3
) { ptx_gather_48_pairs_by_nib(a0, b0, a1, b1, a2, b2, a3, b3, nib, o0, o1, o2, o3); }

__device__ __forceinline__ uint32_t pack_f32x2_to_f16x2_u32(float lo, float hi) { return ptx_f32x2_to_f16x2(lo, hi); }
__device__ __forceinline__ void unpack_f16x2_to_f32x2(uint32_t pk, float& lo, float& hi) { ptx_f16x2_to_f32x2(pk, lo, hi); }
__device__ __forceinline__ void decode_e2m1x2_byte_scaled(uint32_t b, uint32_t sf, float& lo, float& hi) {
    ptx_dequant_e2m1x2_ue4m3(b, sf, lo, hi);
}
__device__ __forceinline__ void decode_e4m3x2_u16_scaled(uint32_t u, uint32_t sf, float& lo, float& hi) {
    ptx_dequant_e4m3x2_ue8m0(u, sf, lo, hi);
}
__device__ __forceinline__ void red_global_add_v4_f16x2(void* p, uint32_t p0, uint32_t p1, uint32_t p2, uint32_t p3) {
    red_global_add_f16x8(p, p0, p1, p2, p3);
}
__device__ __forceinline__ int swz_strip64(int r, int cb, int rows) { return swz_strip64_bytes(r, cb, rows); }
__device__ __forceinline__ int swz_bf16_strip64(int r, int c, int rows) { return swz_bf16_strip64_idx(r, c, rows); }

template <int ROWS, int D_PAD>
__device__ __forceinline__ void bf16_load_tile_swz(
    __nv_bfloat16* s_dst, const __nv_bfloat16* src_base,
    int tok0, int T, int H, int h, int D_in, int tid, int nthreads
) {
    constexpr int V8_PR = D_PAD / 8;
    constexpr int TOT_V8 = ROWS * V8_PR;
    for (int i = tid; i < TOT_V8; i += nthreads) {
        int r = i / V8_PR;
        int c = (i - r * V8_PR) * 8;
        int t = tok0 + r;
        __nv_bfloat16* dp = s_dst + swz_bf16_strip64(r, c, ROWS);
        if (t < T) {
            const __nv_bfloat16* sp = src_base + ((int64_t)t * H + h) * D_in;
            if (c + 8 <= D_in && ((((uintptr_t)(sp + c)) & 15u) == 0u)) {
                attn_cp_async_cg_16(dp, sp + c);
            } else {
                uint32_t u[4] = {0u, 0u, 0u, 0u};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint16_t lo = (c + 2 * j < D_in)     ? __bfloat16_as_ushort(sp[c + 2 * j])     : 0u;
                    uint16_t hi = (c + 2 * j + 1 < D_in) ? __bfloat16_as_ushort(sp[c + 2 * j + 1]) : 0u;
                    u[j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
                *reinterpret_cast<uint4*>(dp) = make_uint4(u[0], u[1], u[2], u[3]);
            }
        } else {
            *reinterpret_cast<uint4*>(dp) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// ============================================================================
// Shared SM121A 2-Slot Pipelined Hardware CLC Work-Stealing Scheduler (128B SMEM)
// Layout at `clc_base` (16B-aligned):
//   +0..15:  clc_mb[2]    (16B, cluster-scoped async TX from CLC hardware)
//   +16..31: clct_mb[2]   (16B, producer -> 8 compute warps tile-ready)
//   +32..47: clcd_mb[2]   (16B, 8 compute warps -> producer tile-consumed)
//   +48..79: clc_resp[2]  (32B, 16B-aligned hardware cancel response slots)
//   +80..87: clc_tid[2]   (8B,  broadcast next tile IDs; -1 = terminate)
// ============================================================================
static constexpr uint32_t ATTN_CLC_SMEM_BYTES = 128u;

__device__ __forceinline__ void attn_clc_init(uint32_t clc_base, uint32_t consumer_warps = 8u) {
    ptx_mbar_init(clc_base + 0u,  1u);
    ptx_mbar_init(clc_base + 8u,  1u);
    ptx_mbar_init(clc_base + 16u, 1u);
    ptx_mbar_init(clc_base + 24u, 1u);
    ptx_mbar_init(clc_base + 32u, consumer_warps);
    ptx_mbar_init(clc_base + 40u, consumer_warps);
}

__device__ __forceinline__ void attn_clc_producer_start(
    uint32_t clc_base, int* clc_tid_ptr, int first_tile_id
) {
    clc_tid_ptr[0] = first_tile_id;
    ptx_mbar_arrive_release_cta(clc_base + 16u);
    ptx_mbar_arrive_expect_tx_relaxed_cluster(clc_base + 8u, 16u);
    ptx_clc_try_cancel_selfcast(clc_base + 64u, clc_base + 8u);
}

__device__ __forceinline__ int attn_clc_producer_next(
    uint32_t clc_base, int* clc_tid_ptr,
    int& seq, uint32_t& clc_par0, uint32_t& clc_par1, uint32_t& done_par0, uint32_t& done_par1
) {
    ptx_bar_warp_sync();
    int cur_slot = seq & 1;
    int next_slot = cur_slot ^ 1;
    int next_tid = -1;
    if (ptx_elect_sync()) {
        if (next_slot == 1) {
            ptx_mbar_wait_parity_acquire_cluster(clc_base + 8u, clc_par1);
            clc_par1 ^= 1u;
        } else {
            ptx_mbar_wait_parity_acquire_cluster(clc_base + 0u, clc_par0);
            clc_par0 ^= 1u;
        }
        ptx_fence_proxy_async_cta();
        int32_t nid = 0;
        if (ptx_clc_query_ctaid_x(clc_base + 48u + static_cast<uint32_t>(next_slot) * 16u, nid)) next_tid = nid;
        if (seq > 0) {
            if (next_slot == 0) {
                ptx_mbar_wait_parity_acquire_cta(clc_base + 32u, done_par0);
                done_par0 ^= 1u;
            } else {
                ptx_mbar_wait_parity_acquire_cta(clc_base + 40u, done_par1);
                done_par1 ^= 1u;
            }
        }
        clc_tid_ptr[next_slot] = next_tid;
        ptx_mbar_arrive_release_cta(clc_base + 16u + static_cast<uint32_t>(next_slot) * 8u);
        if (next_tid >= 0) {
            ptx_fence_proxy_async_read_release_cluster();
            ptx_mbar_arrive_expect_tx_relaxed_cluster(clc_base + static_cast<uint32_t>(cur_slot) * 8u, 16u);
            ptx_clc_try_cancel_selfcast(
                clc_base + 48u + static_cast<uint32_t>(cur_slot) * 16u,
                clc_base + static_cast<uint32_t>(cur_slot) * 8u
            );
        }
    }
    ++seq;
    return __shfl_sync(0xffffffffu, next_tid, 0);
}

__device__ __forceinline__ int attn_clc_consumer_next(
    uint32_t clc_base, const int* clc_tid_ptr, int& c_seq
) {
    int c_slot = c_seq & 1;
    uint32_t clc_p = static_cast<uint32_t>((c_seq >> 1) & 1);
    ptx_mbar_wait_parity_acquire_cta(clc_base + 16u + static_cast<uint32_t>(c_slot) * 8u, clc_p);
    int tile_idx = clc_tid_ptr[c_slot];
    ptx_bar_warp_sync();
    if (ptx_elect_sync()) {
        ptx_mbar_arrive_release_cta(clc_base + 32u + static_cast<uint32_t>(c_slot) * 8u);
    }
    ++c_seq;
    return tile_idx;
}

// ============================================================================
// Shared SM121A 2-Slot Pipelined Multicast Cluster CLC Scheduler (144B SMEM)
// Uses native UGETNEXTWORKID.BROADCAST + peer_done mbarrier (0 barrier.cluster/tile).
// Layout at `clc_base` (16B-aligned):
//   +0..15:   clc_mb[2]      (16B, cluster-scoped async TX from CLC broadcast)
//   +16..31:  clct_mb[2]     (16B, producer -> local compute warps tile-ready)
//   +32..47:  clcd_mb[2]     (16B, local compute warps -> producer tile-consumed)
//   +48..63:  clc_peer_mb[2] (16B, rank>0 producers -> rank 0 slot-read-done)
//   +64..95:  clc_resp[2]    (32B, 16B-aligned hardware cancel response slots)
//   +96..103: clc_tid[2]     (8B,  broadcast next cluster IDs; -1 = terminate)
// ============================================================================
static constexpr uint32_t ATTN_CLUSTER_CLC_SMEM_BYTES = 144u;

__device__ __forceinline__ void attn_cluster_clc_init(
    uint32_t clc_base, uint32_t consumer_warps = 8u, uint32_t peer_ctas = 1u
) {
    ptx_mbar_init(clc_base + 0u,  1u);
    ptx_mbar_init(clc_base + 8u,  1u);
    ptx_mbar_init(clc_base + 16u, 1u);
    ptx_mbar_init(clc_base + 24u, 1u);
    ptx_mbar_init(clc_base + 32u, consumer_warps);
    ptx_mbar_init(clc_base + 40u, consumer_warps);
    ptx_mbar_init(clc_base + 48u, peer_ctas);
    ptx_mbar_init(clc_base + 56u, peer_ctas);
}

__device__ __forceinline__ void attn_cluster_clc_producer_start(
    uint32_t clc_base, int* clc_tid_ptr, int first_cluster_id, uint32_t rank
) {
    clc_tid_ptr[0] = first_cluster_id;
    ptx_mbar_arrive_release_cta(clc_base + 16u);
    ptx_mbar_arrive_expect_tx_relaxed_cluster(clc_base + 8u, 16u);
    if (rank == 0u) {
        ptx_clc_try_cancel_multicast_all(clc_base + 80u, clc_base + 8u);
    }
}

__device__ __forceinline__ int attn_cluster_clc_producer_next(
    uint32_t clc_base, int* clc_tid_ptr, uint32_t rank, int cluster_dim_x,
    int& seq, uint32_t& clc_par, uint32_t& done_par, uint32_t& peer_par
) {
    ptx_bar_warp_sync();
    int cur_slot = seq & 1;
    int next_slot = cur_slot ^ 1;
    uint32_t cur_bit = 1u << cur_slot;
    uint32_t nxt_bit = 1u << next_slot;
    int next_cid = -1;
    if (ptx_elect_sync()) {
        ptx_mbar_wait_parity_acquire_cluster(
            clc_base + static_cast<uint32_t>(next_slot) * 8u, (clc_par >> next_slot) & 1u
        );
        clc_par ^= nxt_bit;
        ptx_fence_proxy_async_cta();
        int32_t first_x = 0;
        if (ptx_clc_query_ctaid_x(clc_base + 64u + static_cast<uint32_t>(next_slot) * 16u, first_x)) {
            next_cid = first_x / cluster_dim_x;
        }
        if (next_cid >= 0) {
            ptx_fence_proxy_async_read_release_cluster();
            if (rank != 0u) {
                uint32_t r_peer = ptx_mapa_shared_cluster_u32(
                    clc_base + 48u + static_cast<uint32_t>(next_slot) * 8u, 0u
                );
                ptx_mbar_arrive_relaxed_cluster_remote(r_peer);
            }
        }
        if (seq > 0) {
            ptx_mbar_wait_parity_acquire_cta(
                clc_base + 32u + static_cast<uint32_t>(next_slot) * 8u, (done_par >> next_slot) & 1u
            );
            done_par ^= nxt_bit;
        }
        clc_tid_ptr[next_slot] = next_cid;
        ptx_mbar_arrive_release_cta(clc_base + 16u + static_cast<uint32_t>(next_slot) * 8u);
        if (next_cid >= 0) {
            ptx_mbar_arrive_expect_tx_relaxed_cluster(clc_base + static_cast<uint32_t>(cur_slot) * 8u, 16u);
            if (rank == 0u) {
                if (seq > 0) {
                    ptx_mbar_wait_parity_acquire_cluster(
                        clc_base + 48u + static_cast<uint32_t>(cur_slot) * 8u, (peer_par >> cur_slot) & 1u
                    );
                    peer_par ^= cur_bit;
                    ptx_fence_proxy_async_acquire_cluster();
                }
                ptx_clc_try_cancel_multicast_all(
                    clc_base + 64u + static_cast<uint32_t>(cur_slot) * 16u,
                    clc_base + static_cast<uint32_t>(cur_slot) * 8u
                );
            }
        }
    }
    ++seq;
    return __shfl_sync(0xffffffffu, next_cid, 0);
}

__device__ __forceinline__ int attn_cluster_clc_consumer_next(
    uint32_t clc_base, const int* clc_tid_ptr, int& c_seq
) {
    return attn_clc_consumer_next(clc_base, clc_tid_ptr, c_seq);
}

// ============================================================================
// Shared Cross-Attention Helpers (BF16 / MXFP8 / NVFP4 / SP4)
// ============================================================================

// Compile-time SM121A per-CTA register pool overflow guard (prevents deadlock).
template <int NTHR, int MINCTA, int N_CWARPS, int REGP, int REGC>
struct AttnRegPoolGuard {
    static constexpr int INIT_REGS = (65536 / (NTHR * MINCTA)) & ~7;
    static constexpr int POOL      = INIT_REGS * NTHR;
    static constexpr int NEED      = (NTHR - N_CWARPS * 32) * REGP + (N_CWARPS * 32) * REGC;
    static_assert(NEED <= POOL, "SM121A per-CTA register pool overflow (would deadlock)!");
    static constexpr bool ok = (NEED <= POOL);
};

// SM121A PTX 9.4 read-release proxy fence + warp-leader mbarrier arrive (0 races verified).
__device__ __forceinline__ void attn_release_smem(uint32_t mbar_addr) {
    ptx_fence_proxy_async_read_release_cluster();
    ptx_bar_warp_sync();
    if (ptx_elect_sync()) {
        ptx_mbar_arrive_release_cta(mbar_addr);
    }
}

template <int N_W>
__device__ __forceinline__ void attn_zero_acc4(float (&acc)[4][N_W]) {
    #pragma unroll
    for (int w = 0; w < N_W; ++w) {
        acc[0][w] = 0.0f;
        acc[1][w] = 0.0f;
        acc[2][w] = 0.0f;
        acc[3][w] = 0.0f;
    }
}

// L2-preserving hk-outer + causal-LPT Q-tile decode (used by BF16 & MXFP8 Fwd/Bwd dQ).
__device__ __forceinline__ void attn_decode_q_tile_lpt(
    int tile_id, int n_qt, int G, int causal,
    int& hq, int& hk, int& qt
) {
    int per_hk = n_qt * G;
    hk = tile_id / per_hk;
    int rem = tile_id - hk * per_hk;
    int qt_rev = rem / G;
    hq = hk * G + (rem - qt_rev * G);
    qt = causal ? (n_qt - 1 - qt_rev) : qt_rev;
}

// Hybrid causal-LPT KV-tile decode (used by BF16 & MXFP8 Bwd dKV).
__device__ __forceinline__ void attn_decode_dkv_tile_lpt(
    int tile_id, int n_kt, int H_k, int G, int causal,
    int& hk, int& kt
) {
    if (causal && (H_k <= 16 || G > 1)) {
        kt = tile_id / H_k;
        hk = tile_id - kt * H_k;
    } else {
        hk = tile_id / n_kt;
        kt = tile_id - hk * n_kt;
    }
}

template <int BQ, int BK>
__device__ __forceinline__ void attn_compute_k_range(
    int q0, int T, int n_kt, int causal, int window_size,
    const int32_t* doc_start, const int32_t* doc_end,
    int& kt_start, int& kt_end
) {
    int k_min = 0;
    int k_max = T;
    if (causal) {
        int ql = q0 + BQ;
        if (ql < k_max) k_max = ql;
    }
    if (window_size > 0) {
        int wb = q0 - window_size + 1;
        if (wb > k_min) k_min = wb;
    }
    if (doc_start != nullptr) {
        int ds0 = doc_start[q0 < T ? q0 : (T - 1)];
        int de1 = doc_end[(q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1)];
        if (ds0 > k_min) k_min = ds0;
        if (de1 < k_max) k_max = de1;
    }
    if (k_min >= k_max) k_max = 0;
    kt_start = k_min / BK;
    kt_end = (k_max + BK - 1) / BK;
    if (kt_start < 0) kt_start = 0;
    if (kt_end > n_kt) kt_end = n_kt;
}

template <int BK, int BQ>
__device__ __forceinline__ void attn_compute_q_range(
    int k0, int T, int n_qt, int causal, int window_size,
    const int32_t* doc_start, const int32_t* doc_end,
    int& qt_start, int& qt_end
) {
    int q_min = causal ? k0 : 0;
    int q_max = T;
    if (window_size > 0) {
        int q_hi = k0 + BK + window_size - 1;
        if (q_hi < q_max) q_max = q_hi;
    }
    if (doc_start != nullptr) {
        int ds0 = doc_start[k0 < T ? k0 : (T - 1)];
        int de1 = doc_end[(k0 + BK - 1 < T) ? (k0 + BK - 1) : (T - 1)];
        if (ds0 > q_min) q_min = ds0;
        if (de1 < q_max) q_max = de1;
    }
    if (q_min >= q_max) q_max = 0;
    qt_start = q_min / BQ;
    qt_end = (q_max + BQ - 1) / BQ;
    if (qt_start < 0) qt_start = 0;
    if (qt_end > n_qt) qt_end = n_qt;
}

__device__ __forceinline__ float attn_apply_mask_fwd(
    float v, int q_pos, int k_pos, int ds, int de,
    int T, int causal, int window_size, float neg_inf
) {
    bool m = (k_pos >= de) || (k_pos < ds) || (k_pos >= T);
    if (causal) m = m || (k_pos > q_pos);
    if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
    return m ? neg_inf : v;
}

__device__ __forceinline__ float attn_apply_mask_dkv(
    float v, int k_pos, int q_pos, int ds_k, int de_k,
    int T, int causal, int window_size, float neg_inf
) {
    bool m = (k_pos >= T) || (q_pos >= T) || (q_pos < ds_k) || (q_pos >= de_k);
    if (causal) m = m || (k_pos > q_pos);
    if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
    return m ? neg_inf : v;
}

template <int N_DN, bool USE_CS, bool APPLY_SCALE>
__device__ __forceinline__ void attn_store_bf16_row(
    __nv_bfloat16* dst,
    const float (&r0)[N_DN],
    const float (&r1)[N_DN],
    float sc, int d_off, int D_lim, int lt
) {
    #pragma unroll
    for (int dn = 0; dn < N_DN; ++dn) {
        int col = d_off + dn * 8 + lt * 2;
        float v0 = APPLY_SCALE ? (r0[dn] * sc) : r0[dn];
        float v1 = APPLY_SCALE ? (r1[dn] * sc) : r1[dn];
        if (col + 1 < D_lim) {
            uint32_t pk = f32x2_to_bf16x2(v0, v1);
            if constexpr (USE_CS) {
                st_global_32_cs(dst + col, pk);
            } else {
                *reinterpret_cast<uint32_t*>(dst + col) = pk;
            }
        } else if (col < D_lim) {
            dst[col] = __float2bfloat16(v0);
        }
    }
}



