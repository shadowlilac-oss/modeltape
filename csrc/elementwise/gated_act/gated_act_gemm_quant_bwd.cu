// SM121A (Blackwell GB10) Compiler-Fused Backward Gated Activation -> Dual (dX + dW) Quantizers.
//   1. Multi-CTA strided dual amax estimators for BF16 and `.s2f6x2` checkpoints.
//   2. Single-read 128x128 SMEM-tiled BWD_FUSED_GATED_ACT -> dual (dX + dW) quantized operands
//      for BOTH `dg` & `du` (BF16 and `.s2f6x2` compressed checkpoints), ZERO BF16 `dg`/`du` DRAM traffic!
//   3. `.s2f6x2` checkpoint backward to BF16 (`mt_gated_act_bwd_s2f6_bf16`).
// Zero duplicated quant logic (reuses csrc/gemm/quant_dual_helpers.cuh). Strict 0B register spills.
#include "common/ptx/ptx_quant_blk.cuh"
#include "elementwise/gated_act/gated_act_common.cuh"
#include "gemm/quant_dual_helpers.cuh"

// 1. 0.008ms Multi-CTA Parallel Strided Dual Amax Estimator for Fused Backward Gated Activation `dg, du`
extern "C" __global__ void mt_fast_amax_gated_bwd(
    const __nv_bfloat16* __restrict__ dh,
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    float* __restrict__ sG_pair,
    float* __restrict__ sU_pair,
    int64_t numel, int act_type
) {
    int tid = threadIdx.x;
    int bid = static_cast<int>(blockIdx.x);
    int gdim = static_cast<int>(gridDim.x);
    float mxg = 0.0f, mxu = 0.0f;
    int64_t n8 = numel >> 3;
    const uint4* d4 = reinterpret_cast<const uint4*>(dh);
    const uint4* g4 = reinterpret_cast<const uint4*>(g);
    const uint4* u4 = reinterpret_cast<const uint4*>(u);
    auto accum_v4 = [&](uint4 dv, uint4 gv, uint4 uv) {
        uint32_t da_a[4] = {dv.x, dv.y, dv.z, dv.w};
        uint32_t ga[4]   = {gv.x, gv.y, gv.z, gv.w};
        uint32_t ua[4]   = {uv.x, uv.y, uv.z, uv.w};
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float d0, d1, g0, g1, u0, u1, a0, p0, a1, p1, dg0, dg1, du0, du1;
            bf16x2_to_f32x2(da_a[k], d0, d1);
            bf16x2_to_f32x2(ga[k], g0, g1);
            bf16x2_to_f32x2(ua[k], u0, u1);
            mt_glu_eval_bwd(g0, act_type, a0, p0);
            mt_glu_eval_bwd(g1, act_type, a1, p1);
            bf16x2_to_f32x2(f32x2_to_bf16x2(d0 * u0 * p0, d1 * u1 * p1), dg0, dg1);
            bf16x2_to_f32x2(f32x2_to_bf16x2(d0 * a0,      d1 * a1),      du0, du1);
            mxg = fmaxf(mxg, fmaxf(fabsf(dg0), fabsf(dg1)));
            mxu = fmaxf(mxu, fmaxf(fabsf(du0), fabsf(du1)));
        }
    };
    float safety_div = 1.0f / 384.0f;
    if (numel <= 65536) {
        int64_t stride = static_cast<int64_t>(gdim) * 256;
        for (int64_t i = static_cast<int64_t>(bid) * 256 + tid; i < n8; i += stride) accum_v4(d4[i], g4[i], u4[i]);
    } else {
        int64_t step = (n8 + 4095) / 4096;
        int stride = gdim * 256;
        for (int s = bid * 256 + tid; s < 4096; s += stride) {
            int64_t idx = static_cast<int64_t>(s) * step;
            if (idx < n8) accum_v4(d4[idx], g4[idx], u4[idx]);
        }
        safety_div = 1.5f / 384.0f;
    }
    if (sG_pair != nullptr) ptx_amax_grid_finalize(mxg, sG_pair, safety_div);
    if (sU_pair != nullptr) {
        __syncthreads();
        ptx_amax_grid_finalize(mxu, sU_pair, safety_div);
    }
}

// 2. Fused Backward `BWD_FUSED_GATED_ACT` -> Dual (dX + dW) Quantized Operands for BOTH `dg` & `du`!
//    Dynamic SMEM = 2 * 128 * 136 * 2 = 69,632 B (68 KB <= 99 KB). ZERO BF16 `dg`/`du` DRAM traffic!
template <int DX_MODE, int DW_MODE>
__device__ __forceinline__ void mt_gated_act_bwd_dual_quant_impl(
    const __nv_bfloat16* __restrict__ dh,
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    uint8_t* __restrict__ g_dx_q, uint8_t* __restrict__ g_dx_sf, uint32_t* __restrict__ g_dx_e, const float* __restrict__ g_dx_sp,
    uint8_t* __restrict__ g_dw_q, uint8_t* __restrict__ g_dw_sf, uint32_t* __restrict__ g_dw_e, const float* __restrict__ g_dw_sp,
    uint8_t* __restrict__ u_dx_q, uint8_t* __restrict__ u_dx_sf, uint32_t* __restrict__ u_dx_e, const float* __restrict__ u_dx_sp,
    uint8_t* __restrict__ u_dw_q, uint8_t* __restrict__ u_dw_sf, uint32_t* __restrict__ u_dw_e, const float* __restrict__ u_dw_sp,
    int M, int N,
    int M_pad_dx, int K_pad_dx, int tm_dx_g, int tm_dx_u,
    int M_pad_dw, int K_pad_dw, int tm_dw_g, int tm_dw_u,
    uint32_t seed_dx_g, uint32_t seed_dw_g, uint32_t seed_dx_u, uint32_t seed_dw_u,
    int act_type, const int32_t* __restrict__ rng_state
) {
    extern __shared__ __align__(128) uint16_t sMem[];
    uint16_t* sTileG = sMem;
    uint16_t* sTileU = sMem + 128 * 136;

    int c_blk = blockIdx.x;
    int r_blk = blockIdx.y;
    int tid = threadIdx.x;
    int c_off = (tid & 15) * 8;
    int r0 = tid >> 4;
    int gc0 = c_blk * 128 + c_off;

    // Single coalesced load of 128x128 (dh, g, u) -> compute dg & du in registers -> store into sTileG & sTileU
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int rl = r0 + it * 16;
        int gr = r_blk * 128 + rl;
        uint4 vg = make_uint4(0u, 0u, 0u, 0u);
        uint4 vu = make_uint4(0u, 0u, 0u, 0u);
        if (gr < M) {
            int64_t off = static_cast<int64_t>(gr) * N + gc0;
            uint32_t dw[4], gw[4], uw[4];
            if (gc0 + 8 <= N && (((reinterpret_cast<uintptr_t>(dh + off) | reinterpret_cast<uintptr_t>(g_in + off) | reinterpret_cast<uintptr_t>(u_in + off)) & 15u) == 0u)) {
                u32x4 ld = ld_global_128_ef(dh + off);
                dw[0] = ld.x0;
                dw[1] = ld.x1;
                dw[2] = ld.x2;
                dw[3] = ld.x3;
                u32x4 lg = ld_global_128_ef(g_in + off);
                gw[0] = lg.x0;
                gw[1] = lg.x1;
                gw[2] = lg.x2;
                gw[3] = lg.x3;
                u32x4 lu = ld_global_128_ef(u_in + off);
                uw[0] = lu.x0;
                uw[1] = lu.x1;
                uw[2] = lu.x2;
                uw[3] = lu.x3;
            } else {
                uint16_t td[8], tg[8], tu[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int gc = gc0 + j;
                    bool ok = (gc < N);
                    td[j] = ok ? __bfloat16_as_ushort(dh[static_cast<int64_t>(gr) * N + gc]) : 0u;
                    tg[j] = ok ? __bfloat16_as_ushort(g_in[static_cast<int64_t>(gr) * N + gc]) : 0u;
                    tu[j] = ok ? __bfloat16_as_ushort(u_in[static_cast<int64_t>(gr) * N + gc]) : 0u;
                }
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    dw[k] = static_cast<uint32_t>(td[k * 2]) | (static_cast<uint32_t>(td[k * 2 + 1]) << 16);
                    gw[k] = static_cast<uint32_t>(tg[k * 2]) | (static_cast<uint32_t>(tg[k * 2 + 1]) << 16);
                    uw[k] = static_cast<uint32_t>(tu[k * 2]) | (static_cast<uint32_t>(tu[k * 2 + 1]) << 16);
                }
            }
            uint32_t og[4], ou[4];
            mt_glu_bwd_4pairs_bf16x2(dw, gw, uw, act_type, og, ou);
            vg = make_uint4(og[0], og[1], og[2], og[3]);
            vu = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
        *reinterpret_cast<uint4*>(&sTileG[rl * 136 + c_off]) = vg;
        *reinterpret_cast<uint4*>(&sTileU[rl * 136 + c_off]) = vu;
    }
    __syncthreads();

    // Emit dual (dX + dW) quantized operands for dg (from sTileG) and du (from sTileU)
    uint32_t step_t = (rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;
    dual_emit_dx_row<DX_MODE, true>(sTileG, g_dx_q, g_dx_sf, g_dx_e, g_dx_sp, M_pad_dx, K_pad_dx, tm_dx_g, r_blk, c_blk, seed_dx_g, step_t);
    dual_emit_dw_col<DW_MODE, true>(sTileG, g_dw_q, g_dw_sf, g_dw_e, g_dw_sp, M_pad_dw, K_pad_dw, tm_dw_g, r_blk, c_blk, seed_dw_g, step_t);
    dual_emit_dx_row<DX_MODE, true>(sTileU, u_dx_q, u_dx_sf, u_dx_e, u_dx_sp, M_pad_dx, K_pad_dx, tm_dx_u, r_blk, c_blk, seed_dx_u, step_t);
    dual_emit_dw_col<DW_MODE, true>(sTileU, u_dw_q, u_dw_sf, u_dw_e, u_dw_sp, M_pad_dw, K_pad_dw, tm_dw_u, r_blk, c_blk, seed_dw_u, step_t);
}

#define DEFINE_GA_BWD_DUAL(NAME, DX_M, DW_M) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* dh, const __nv_bfloat16* g, const __nv_bfloat16* u, \
    uint8_t* g_dx_q, uint8_t* g_dx_sf, uint32_t* g_dx_e, const float* g_dx_sp, \
    uint8_t* g_dw_q, uint8_t* g_dw_sf, uint32_t* g_dw_e, const float* g_dw_sp, \
    uint8_t* u_dx_q, uint8_t* u_dx_sf, uint32_t* u_dx_e, const float* u_dx_sp, \
    uint8_t* u_dw_q, uint8_t* u_dw_sf, uint32_t* u_dw_e, const float* u_dw_sp, \
    int M, int N, int M_pad_dx, int K_pad_dx, int tm_dx_g, int tm_dx_u, \
    int M_pad_dw, int K_pad_dw, int tm_dw_g, int tm_dw_u, \
    uint32_t seed_dx_g, uint32_t seed_dw_g, uint32_t seed_dx_u, uint32_t seed_dw_u, \
    int act_type, const int32_t* rng_state \
) { \
    mt_gated_act_bwd_dual_quant_impl<DX_M, DW_M>( \
        dh, g, u, g_dx_q, g_dx_sf, g_dx_e, g_dx_sp, g_dw_q, g_dw_sf, g_dw_e, g_dw_sp, \
        u_dx_q, u_dx_sf, u_dx_e, u_dx_sp, u_dw_q, u_dw_sf, u_dw_e, u_dw_sp, \
        M, N, M_pad_dx, K_pad_dx, tm_dx_g, tm_dx_u, M_pad_dw, K_pad_dw, tm_dw_g, tm_dw_u, \
        seed_dx_g, seed_dw_g, seed_dx_u, seed_dw_u, act_type, rng_state); \
}

DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_nvfp4sp_mxfp8sp, 1, 3)
DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_nvfp4d_nvfp4d,   0, 0)
DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_nvfp4sp_nvfp4sp, 1, 1)
DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_mxfp8d_mxfp8d,   2, 2)
DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_mxfp8sp_mxfp8sp, 3, 3)
DEFINE_GA_BWD_DUAL(mt_gated_act_bwd_dual_nvfp4e8_nvfp4e8, 5, 5)

// ----------------------------------------------------------------------------
// 3. SM121A-Only `.s2f6x2` Checkpoint Backward Readers (1.0625 B/elem vs 2 B BF16!)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void mt_load_s2f6_8_to_bf16x2(
    const uint8_t* __restrict__ q_ptr,
    const uint8_t* __restrict__ sf_ptr,
    int row, int col0, int F_p16,
    uint32_t out_bf2[4]
) {
    uint8_t sc = sf_ptr[static_cast<int64_t>(row) * (F_p16 >> 4) + (col0 >> 4)];
    uint16_t sc16 = static_cast<uint16_t>(sc) | (static_cast<uint16_t>(sc) << 8);
    uint2 q = *reinterpret_cast<const uint2*>(q_ptr + static_cast<int64_t>(row) * F_p16 + col0);
    out_bf2[0] = ptx_cvt_s2f6x2_to_bf16x2_scaled(static_cast<uint16_t>(q.x & 0xffffu), sc16);
    out_bf2[1] = ptx_cvt_s2f6x2_to_bf16x2_scaled(static_cast<uint16_t>(q.x >> 16),      sc16);
    out_bf2[2] = ptx_cvt_s2f6x2_to_bf16x2_scaled(static_cast<uint16_t>(q.y & 0xffffu), sc16);
    out_bf2[3] = ptx_cvt_s2f6x2_to_bf16x2_scaled(static_cast<uint16_t>(q.y >> 16),      sc16);
}

extern "C" __global__ void mt_fast_amax_gated_bwd_s2f6(
    const __nv_bfloat16* __restrict__ dh,
    const uint8_t* __restrict__ g_q, const uint8_t* __restrict__ g_sf,
    const uint8_t* __restrict__ u_q, const uint8_t* __restrict__ u_sf,
    float* __restrict__ sG_pair, float* __restrict__ sU_pair,
    int M, int N, int act_type
) {
    int tid = threadIdx.x;
    int bid = static_cast<int>(blockIdx.x);
    int gdim = static_cast<int>(gridDim.x);
    int F_p16 = (N + 15) & ~15;
    int n8_row = N >> 3;
    int64_t total8 = static_cast<int64_t>(M) * n8_row;
    float mxg = 0.0f, mxu = 0.0f;

    auto proc8 = [&](int64_t idx8) {
        int row = static_cast<int>(idx8 / n8_row);
        int col0 = static_cast<int>(idx8 - static_cast<int64_t>(row) * n8_row) * 8;
        u32x4 ld = ld_global_128_ef(dh + static_cast<int64_t>(row) * N + col0);
        uint32_t dw[4] = {ld.x0, ld.x1, ld.x2, ld.x3};
        uint32_t gw[4], uw[4];
        mt_load_s2f6_8_to_bf16x2(g_q, g_sf, row, col0, F_p16, gw);
        mt_load_s2f6_8_to_bf16x2(u_q, u_sf, row, col0, F_p16, uw);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float d0, d1, g0, g1, u0, u1, a0, p0, a1, p1, dg0, dg1, du0, du1;
            bf16x2_to_f32x2(dw[k], d0, d1);
            bf16x2_to_f32x2(gw[k], g0, g1);
            bf16x2_to_f32x2(uw[k], u0, u1);
            mt_glu_eval_bwd(g0, act_type, a0, p0);
            mt_glu_eval_bwd(g1, act_type, a1, p1);
            bf16x2_to_f32x2(f32x2_to_bf16x2(d0 * u0 * p0, d1 * u1 * p1), dg0, dg1);
            bf16x2_to_f32x2(f32x2_to_bf16x2(d0 * a0,      d1 * a1),      du0, du1);
            mxg = fmaxf(mxg, fmaxf(fabsf(dg0), fabsf(dg1)));
            mxu = fmaxf(mxu, fmaxf(fabsf(du0), fabsf(du1)));
        }
    };

    float safety_div = 1.0f / 384.0f;
    if (total8 <= 8192) {
        int64_t stride = static_cast<int64_t>(gdim) * 256;
        for (int64_t i = static_cast<int64_t>(bid) * 256 + tid; i < total8; i += stride) proc8(i);
    } else {
        int64_t step = (total8 + 4095) / 4096;
        int stride = gdim * 256;
        for (int s = bid * 256 + tid; s < 4096; s += stride) {
            int64_t idx = static_cast<int64_t>(s) * step;
            if (idx < total8) proc8(idx);
        }
        safety_div = 1.5f / 384.0f;
    }
    if (sG_pair != nullptr) ptx_amax_grid_finalize(mxg, sG_pair, safety_div);
    if (sU_pair != nullptr) {
        __syncthreads();
        ptx_amax_grid_finalize(mxu, sU_pair, safety_div);
    }
}

template <int DX_MODE, int DW_MODE>
__device__ __forceinline__ void mt_gated_act_bwd_dual_s2f6_impl(
    const __nv_bfloat16* __restrict__ dh,
    const uint8_t* __restrict__ g_q, const uint8_t* __restrict__ g_sf,
    const uint8_t* __restrict__ u_q, const uint8_t* __restrict__ u_sf,
    uint8_t* __restrict__ g_dx_q, uint8_t* __restrict__ g_dx_sf, uint32_t* __restrict__ g_dx_e, const float* __restrict__ g_dx_sp,
    uint8_t* __restrict__ g_dw_q, uint8_t* __restrict__ g_dw_sf, uint32_t* __restrict__ g_dw_e, const float* __restrict__ g_dw_sp,
    uint8_t* __restrict__ u_dx_q, uint8_t* __restrict__ u_dx_sf, uint32_t* __restrict__ u_dx_e, const float* __restrict__ u_dx_sp,
    uint8_t* __restrict__ u_dw_q, uint8_t* __restrict__ u_dw_sf, uint32_t* __restrict__ u_dw_e, const float* __restrict__ u_dw_sp,
    int M, int N,
    int M_pad_dx, int K_pad_dx, int tm_dx_g, int tm_dx_u,
    int M_pad_dw, int K_pad_dw, int tm_dw_g, int tm_dw_u,
    uint32_t seed_dx_g, uint32_t seed_dw_g, uint32_t seed_dx_u, uint32_t seed_dw_u,
    int act_type, const int32_t* __restrict__ rng_state
) {
    extern __shared__ __align__(128) uint16_t sMem[];
    uint16_t* sTileG = sMem;
    uint16_t* sTileU = sMem + 128 * 136;

    int c_blk = blockIdx.x;
    int r_blk = blockIdx.y;
    int tid = threadIdx.x;
    int c_off = (tid & 15) * 8;
    int r0 = tid >> 4;
    int gc0 = c_blk * 128 + c_off;
    int F_p16 = (N + 15) & ~15;

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int rl = r0 + it * 16;
        int gr = r_blk * 128 + rl;
        uint4 vg = make_uint4(0u, 0u, 0u, 0u);
        uint4 vu = make_uint4(0u, 0u, 0u, 0u);
        if (gr < M && gc0 < N) {
            int64_t off = static_cast<int64_t>(gr) * N + gc0;
            uint32_t dw[4], gw[4], uw[4];
            if (gc0 + 8 <= N && ((reinterpret_cast<uintptr_t>(dh + off) & 15u) == 0u)) {
                u32x4 ld = ld_global_128_ef(dh + off);
                dw[0] = ld.x0;
                dw[1] = ld.x1;
                dw[2] = ld.x2;
                dw[3] = ld.x3;
            } else {
                uint16_t td[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j)
                    td[j] = (gc0 + j < N) ? __bfloat16_as_ushort(dh[static_cast<int64_t>(gr) * N + gc0 + j]) : 0u;
                #pragma unroll
                for (int k = 0; k < 4; ++k)
                    dw[k] = static_cast<uint32_t>(td[k * 2]) | (static_cast<uint32_t>(td[k * 2 + 1]) << 16);
            }
            mt_load_s2f6_8_to_bf16x2(g_q, g_sf, gr, gc0, F_p16, gw);
            mt_load_s2f6_8_to_bf16x2(u_q, u_sf, gr, gc0, F_p16, uw);
            uint32_t og[4], ou[4];
            mt_glu_bwd_4pairs_bf16x2(dw, gw, uw, act_type, og, ou);
            vg = make_uint4(og[0], og[1], og[2], og[3]);
            vu = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
        *reinterpret_cast<uint4*>(&sTileG[rl * 136 + c_off]) = vg;
        *reinterpret_cast<uint4*>(&sTileU[rl * 136 + c_off]) = vu;
    }
    __syncthreads();

    uint32_t step_t = (rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;
    dual_emit_dx_row<DX_MODE, true>(sTileG, g_dx_q, g_dx_sf, g_dx_e, g_dx_sp, M_pad_dx, K_pad_dx, tm_dx_g, r_blk, c_blk, seed_dx_g, step_t);
    dual_emit_dw_col<DW_MODE, true>(sTileG, g_dw_q, g_dw_sf, g_dw_e, g_dw_sp, M_pad_dw, K_pad_dw, tm_dw_g, r_blk, c_blk, seed_dw_g, step_t);
    dual_emit_dx_row<DX_MODE, true>(sTileU, u_dx_q, u_dx_sf, u_dx_e, u_dx_sp, M_pad_dx, K_pad_dx, tm_dx_u, r_blk, c_blk, seed_dx_u, step_t);
    dual_emit_dw_col<DW_MODE, true>(sTileU, u_dw_q, u_dw_sf, u_dw_e, u_dw_sp, M_pad_dw, K_pad_dw, tm_dw_u, r_blk, c_blk, seed_dw_u, step_t);
}

#define DEFINE_GA_BWD_DUAL_S2F6(NAME, DX_M, DW_M) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* dh, \
    const uint8_t* g_q, const uint8_t* g_sf, const uint8_t* u_q, const uint8_t* u_sf, \
    uint8_t* g_dx_q, uint8_t* g_dx_sf, uint32_t* g_dx_e, const float* g_dx_sp, \
    uint8_t* g_dw_q, uint8_t* g_dw_sf, uint32_t* g_dw_e, const float* g_dw_sp, \
    uint8_t* u_dx_q, uint8_t* u_dx_sf, uint32_t* u_dx_e, const float* u_dx_sp, \
    uint8_t* u_dw_q, uint8_t* u_dw_sf, uint32_t* u_dw_e, const float* u_dw_sp, \
    int M, int N, int M_pad_dx, int K_pad_dx, int tm_dx_g, int tm_dx_u, \
    int M_pad_dw, int K_pad_dw, int tm_dw_g, int tm_dw_u, \
    uint32_t seed_dx_g, uint32_t seed_dw_g, uint32_t seed_dx_u, uint32_t seed_dw_u, \
    int act_type, const int32_t* rng_state \
) { \
    mt_gated_act_bwd_dual_s2f6_impl<DX_M, DW_M>( \
        dh, g_q, g_sf, u_q, u_sf, \
        g_dx_q, g_dx_sf, g_dx_e, g_dx_sp, g_dw_q, g_dw_sf, g_dw_e, g_dw_sp, \
        u_dx_q, u_dx_sf, u_dx_e, u_dx_sp, u_dw_q, u_dw_sf, u_dw_e, u_dw_sp, \
        M, N, M_pad_dx, K_pad_dx, tm_dx_g, tm_dx_u, M_pad_dw, K_pad_dw, tm_dw_g, tm_dw_u, \
        seed_dx_g, seed_dw_g, seed_dx_u, seed_dw_u, act_type, rng_state); \
}

DEFINE_GA_BWD_DUAL_S2F6(mt_gated_act_bwd_dual_s2f6_nvfp4sp_mxfp8sp, 1, 3)
DEFINE_GA_BWD_DUAL_S2F6(mt_gated_act_bwd_dual_s2f6_nvfp4d_nvfp4d,   0, 0)
DEFINE_GA_BWD_DUAL_S2F6(mt_gated_act_bwd_dual_s2f6_nvfp4sp_nvfp4sp, 1, 1)
DEFINE_GA_BWD_DUAL_S2F6(mt_gated_act_bwd_dual_s2f6_mxfp8d_mxfp8d,   2, 2)
DEFINE_GA_BWD_DUAL_S2F6(mt_gated_act_bwd_dual_s2f6_mxfp8sp_mxfp8sp, 3, 3)
DEFINE_GA_BWD_DUAL_S2F6(mt_gated_act_bwd_dual_s2f6_nvfp4e8_nvfp4e8, 5, 5)

extern "C" __global__ void mt_gated_act_bwd_s2f6_bf16(
    const __nv_bfloat16* __restrict__ dh,
    const uint8_t* __restrict__ g_q, const uint8_t* __restrict__ g_sf,
    const uint8_t* __restrict__ u_q, const uint8_t* __restrict__ u_sf,
    __nv_bfloat16* __restrict__ dg, __nv_bfloat16* __restrict__ du,
    int M, int N, int act_type
) {
    int F_p16 = (N + 15) & ~15;
    int n8_row = F_p16 >> 3;
    int64_t idx8 = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (idx8 >= static_cast<int64_t>(M) * n8_row) return;
    int row = static_cast<int>(idx8 / n8_row);
    int col0 = static_cast<int>(idx8 - static_cast<int64_t>(row) * n8_row) * 8;
    if (col0 >= N) return;
    int64_t off = static_cast<int64_t>(row) * N + col0;
    u32x4 ld = ld_global_128_ef(dh + off);
    uint32_t dw[4] = {ld.x0, ld.x1, ld.x2, ld.x3};
    uint32_t gw[4], uw[4], og[4], ou[4];
    mt_load_s2f6_8_to_bf16x2(g_q, g_sf, row, col0, F_p16, gw);
    mt_load_s2f6_8_to_bf16x2(u_q, u_sf, row, col0, F_p16, uw);
    mt_glu_bwd_4pairs_bf16x2(dw, gw, uw, act_type, og, ou);
    st_global_128_ef(dg + off, {og[0], og[1], og[2], og[3]});
    st_global_128_ef(du + off, {ou[0], ou[1], ou[2], ou[3]});
}
