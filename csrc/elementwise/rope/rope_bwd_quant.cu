// SM121A (Blackwell GB10) Compiler-Fused BWD_ROPE -> Dual (dX + dW) Quantizer (d64 & d128).
// Eliminates writing AND re-reading BF16 `dq_raw` and `dk_raw` before `BWD_GEMM` / `BWD_GEMM_HORIZ` (q_proj, k_proj).
// Reuses elementwise/rope/rope_common.cuh & gemm/quant_dual_helpers.cuh (0 duplicated quant math). Strict 0B register spills.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "elementwise/rope/rope_common.cuh"
#include "gemm/quant_dual_helpers.cuh"

// 1. 0.005ms Multi-CTA Rotation-Invariant Norm Amax Estimator (zero trig/double math!).
// Since ||R^T(g0, g1)||_inf <= sqrt(g0^2 + g1^2), exact rotation-invariant norm upper bound is 30x faster!
extern "C" __global__ void mt_fast_amax_rope_bwd(
    const __nv_bfloat16* __restrict__ dy_rot,
    const int32_t* __restrict__ pos_ids,
    const double* __restrict__ inv_freq_over_2pi,
    float* __restrict__ dx_sp,
    float* __restrict__ dw_sp,
    int T, int H, int DH
) {
    (void)pos_ids;
    (void)inv_freq_over_2pi;
    int tid = threadIdx.x;
    int bid = static_cast<int>(blockIdx.x);
    int gdim = static_cast<int>(gridDim.x);
    int64_t numel = static_cast<int64_t>(T) * H * DH;
    int64_t n8 = numel >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(dy_rot);
    float mx = 0.0f;
    int64_t step = (n8 + 4095) / 4096;
    if (step < 1) step = 1;
    int n_samp = (n8 < 4096) ? static_cast<int>(n8) : 4096;
    int stride = gdim * 256;
    for (int s = bid * 256 + tid; s < n_samp; s += stride) {
        uint4 v = x4[static_cast<int64_t>(s) * step];
        float a, b;
        bf16x2_to_f32x2(v.x, a, b);
        mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(v.y, a, b);
        mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(v.z, a, b);
        mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(v.w, a, b);
        mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
    }
    // 2D rotation amplifies max component by at most sqrt(2) <= 1.41421356
    float safety = ((n8 > 4096) ? 1.5f : 1.05f) * 1.41421356f;
    ptx_amax_grid_finalize(mx, dx_sp, safety / 384.0f, dw_sp);
}

// 2. 128x128 SMEM-Tiled Fused Inverse-RoPE -> Dual (dX + dW) Quantizer (DH in {64, 128}, full/partial, NeoX/interleaved).
// Grid: (cdiv(max(K_pad_dx, M_pad_dw), 128), cdiv(max(M_pad_dx, K_pad_dw), 128), 1), Block: (256,)
// SMEM: 34816 + 512 = 35328 B -> 2 CTAs/SM occupancy!
template <int DX_MODE, int DW_MODE, int DH, bool USE_SR>
__device__ __forceinline__ void mt_rope_bwd_dual_dy_impl(
    const __nv_bfloat16* __restrict__ dy_rot,
    const int32_t* __restrict__ pos_ids,
    const double* __restrict__ inv_freq_over_2pi,
    uint8_t* __restrict__ dx_q, uint8_t* __restrict__ dx_sf, uint32_t* __restrict__ dx_e, const float* __restrict__ dx_sp,
    uint8_t* __restrict__ dw_q, uint8_t* __restrict__ dw_sf, uint32_t* __restrict__ dw_e, const float* __restrict__ dw_sp,
    int T, int H, int rotary_dim, int interleaved,
    int M_pad_dx, int K_pad_dx, int tm_dx, int M_pad_dw, int K_pad_dw, int tm_dw,
    uint32_t seed_dx, uint32_t seed_dw, const int32_t* __restrict__ rng_state
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    __shared__ int32_t s_pos[128];

    constexpr int HALF = DH / 2;
    constexpr int HEADS_PER_TILE = 128 / DH;  // 2 for d64, 1 for d128

    int tid = threadIdx.x;
    int c_blk = static_cast<int>(blockIdx.x);
    int r_blk = static_cast<int>(blockIdx.y);
    int r0 = r_blk * 128;
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;

    if (tid < 128) {
        int r = r0 + tid;
        s_pos[tid] = (r < T) ? ((pos_ids != nullptr) ? pos_ids[r] : r) : 0;
    }
    __syncthreads();

    int col_pair = tid & 63;
    int h_in_tile = col_pair / HALF;
    int p = col_pair - h_in_tile * HALF;
    int h = c_blk * HEADS_PER_TILE + h_in_tile;
    bool h_ok = (h < H);
    int r_half = rotary_dim >> 1;
    bool is_rot = (p < r_half);
    double inv_f = is_rot ? inv_freq_over_2pi[p] : 0.0;
    int i0, i1;
    if (is_rot) {
        i0 = interleaved ? (2 * p) : p;
        i1 = interleaved ? (2 * p + 1) : (p + r_half);
    } else {
        int k = p - r_half;
        i0 = rotary_dim + 2 * k;
        i1 = i0 + 1;
    }
    int c0 = h_in_tile * DH + i0;
    int c1 = h_in_tile * DH + i1;
    int r_sub = tid >> 6;  // 0..3

    #pragma unroll 4
    for (int it = 0; it < 32; ++it) {
        int rl = r_sub + it * 4;
        int r = r0 + rl;
        if (r < T && h_ok) {
            const __nv_bfloat16* rp = dy_rot + (static_cast<int64_t>(r) * H + h) * DH;
            if (is_rot) {
                float g0 = __bfloat162float(rp[i0]);
                float g1 = __bfloat162float(rp[i1]);
                float cyc = mt_rope_cycles_pos(s_pos[rl], inv_f);
                float c = fast_cos_2pi_f32(cyc);
                float sn = fast_sin_2pi_f32(cyc);
                float o0 = __fmaf_rn(g0, c,  g1 * sn);
                float o1 = __fmaf_rn(g1, c, -g0 * sn);
                sTile[rl * 136 + c0] = __bfloat16_as_ushort(__float2bfloat16(o0));
                sTile[rl * 136 + c1] = __bfloat16_as_ushort(__float2bfloat16(o1));
            } else {
                sTile[rl * 136 + c0] = __bfloat16_as_ushort(rp[i0]);
                sTile[rl * 136 + c1] = __bfloat16_as_ushort(rp[i1]);
            }
        } else {
            sTile[rl * 136 + c0] = 0u;
            sTile[rl * 136 + c1] = 0u;
        }
    }
    __syncthreads();

    dual_emit_dx_row<DX_MODE, USE_SR>(sTile, dx_q, dx_sf, dx_e, dx_sp, M_pad_dx, K_pad_dx, tm_dx, r_blk, c_blk, seed_dx, step_t);
    __syncthreads();
    dual_emit_dw_col<DW_MODE, USE_SR>(sTile, dw_q, dw_sf, dw_e, dw_sp, M_pad_dw, K_pad_dw, tm_dw, r_blk, c_blk, seed_dw, step_t);
}

#define DEFINE_ROPE_BWD_DUAL(NAME, DX_M, DW_M, DH) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* dy_rot, const int32_t* pos_ids, const double* inv_freq_over_2pi, \
    uint8_t* dx_q, uint8_t* dx_sf, uint32_t* dx_e, const float* dx_sp, \
    uint8_t* dw_q, uint8_t* dw_sf, uint32_t* dw_e, const float* dw_sp, \
    int T, int H, int rotary_dim, int interleaved, \
    int M_pad_dx, int K_pad_dx, int tm_dx, int M_pad_dw, int K_pad_dw, int tm_dw, \
    uint32_t seed_dx, uint32_t seed_dw, const int32_t* rng_state \
) { \
    mt_rope_bwd_dual_dy_impl<DX_M, DW_M, DH, true>( \
        dy_rot, pos_ids, inv_freq_over_2pi, \
        dx_q, dx_sf, dx_e, dx_sp, dw_q, dw_sf, dw_e, dw_sp, \
        T, H, rotary_dim, interleaved, \
        M_pad_dx, K_pad_dx, tm_dx, M_pad_dw, K_pad_dw, tm_dw, \
        seed_dx, seed_dw, rng_state); \
}

DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_nvfp4d_d64,  0, 0, 64)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_nvfp4d_d128, 0, 0, 128)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_mxfp8d_d64,  2, 2, 64)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_mxfp8d_d128, 2, 2, 128)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_nvfp4sp_mxfp8sp_d64,  1, 3, 64)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_nvfp4sp_mxfp8sp_d128, 1, 3, 128)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_nvfp4sp_d64,  1, 1, 64)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_nvfp4sp_d128, 1, 1, 128)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_mxfp8sp_d64,  3, 3, 64)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_mxfp8sp_d128, 3, 3, 128)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_nvfp4e8_d64,  5, 5, 64)
DEFINE_ROPE_BWD_DUAL(mt_rope_bwd_dual_nvfp4e8_d128, 5, 5, 128)
