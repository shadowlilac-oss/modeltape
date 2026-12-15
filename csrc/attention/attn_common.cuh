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

