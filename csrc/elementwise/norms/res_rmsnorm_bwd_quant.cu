// SM121A (Blackwell GB10) Compiler-Fused BWD_RES_RMSNORM -> Single BF16 Residual + Dual (dX + dW) Quantizer.
// Features:
//   1. Multi-CTA parallel 32-row amax estimator (`ptx_amax_grid_finalize`).
//   2. Path 1 (1-pass L2-resident slab when cdiv(M,128) >= 48 & D <= 3072): 256-bit L2::evict_last Phase 1
//      keeping d_norm/sum_in L2-hot into 256-bit streaming Phase 2 + warp-reduced dW (0 SMEM bank contention).
//   3. Path 2 (2-stage full-SM 2D grid when cdiv(M,128) < 48 or D > 3072): 0-SMEM stats + PDL 2-CTA/SM 35KB 2D tile.
// Strict 0B register spills.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_barrier.cuh"
#include "elementwise/norms/norms_common.cuh"
#include "gemm/quant_dual_helpers.cuh"

// 1. 0.008ms Multi-CTA Parallel Strided 32-Row Amax Estimator (1 row/CTA, 0 SMEM).
extern "C" __global__ void mt_fast_amax_res_rmsnorm_bwd(
    const __nv_bfloat16* __restrict__ d_norm,
    const __nv_bfloat16* __restrict__ d_sum,
    const __nv_bfloat16* __restrict__ sum_in,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms_in,
    float* __restrict__ dx_sp,
    float* __restrict__ dw_sp,
    int64_t rows, int D, float eps, float w_offset
) {
    int tid = threadIdx.x;
    int bid = static_cast<int>(blockIdx.x);
    int gdim = static_cast<int>(gridDim.x);
    int n_blk = D >> 4;
    float inv_D = 1.0f / static_cast<float>(D);
    int n_samp = (rows < 32) ? static_cast<int>(rows) : 32;
    int64_t step = (rows + n_samp - 1) / max(1, n_samp);
    float mx = 0.0f;

    if (n_blk <= 256) {
        float wv[16];
        if (tid < n_blk) {
            ptx_unpack_bf16x16(ld_global_256_nc_safe(w + tid * 16), wv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) wv[i] += w_offset;
        }
        for (int s = bid; s < n_samp; s += gdim) {
            int64_t r = static_cast<int64_t>(s) * step;
            if (r >= rows) break;
            const __nv_bfloat16* dnr = d_norm + r * D;
            const __nv_bfloat16* dsr = d_sum  + r * D;
            const __nv_bfloat16* hr  = sum_in + r * D;
            float gv[16], hv[16], sv[16];
            float sq = 0.0f, dot = 0.0f;
            if (tid < n_blk) {
                ptx_load_bf16x16(dnr + tid * 16, gv);
                ptx_load_bf16x16(hr  + tid * 16, hv);
                ptx_load_bf16x16(dsr + tid * 16, sv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    sq  = __fmaf_rn(hv[i], hv[i], sq);
                    dot = __fmaf_rn(gv[i] * wv[i], hv[i], dot);
                }
            }
            float ir;
            if (inv_rms_in != nullptr) {
                ir = inv_rms_in[r];
            } else {
                sq = block_reduce_sum_1bar(sq);
                __syncthreads();
                ir = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
            }
            dot = block_reduce_sum_1bar(dot);
            float cr = dot * (ir * ir * ir) * inv_D;
            if (tid < n_blk) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float dx = __fmaf_rn(gv[i] * wv[i], ir, -cr * hv[i]) + sv[i];
                    mx = fmaxf(mx, fabsf(dx));
                }
            }
            if (s + gdim < n_samp) __syncthreads();
        }
    } else {
        for (int s = bid; s < n_samp; s += gdim) {
            int64_t r = static_cast<int64_t>(s) * step;
            if (r >= rows) break;
            const __nv_bfloat16* dnr = d_norm + r * D;
            const __nv_bfloat16* dsr = d_sum  + r * D;
            const __nv_bfloat16* hr  = sum_in + r * D;
            float sq = 0.0f, dot = 0.0f;
            for (int b = tid; b < n_blk; b += 256) {
                float gv[16], hv[16], wv[16];
                ptx_load_bf16x16(dnr + b * 16, gv);
                ptx_load_bf16x16(hr  + b * 16, hv);
                ptx_unpack_bf16x16(ld_global_256_nc_safe(w + b * 16), wv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float wi = wv[i] + w_offset;
                    sq  = __fmaf_rn(hv[i], hv[i], sq);
                    dot = __fmaf_rn(gv[i] * wi, hv[i], dot);
                }
            }
            float ir;
            if (inv_rms_in != nullptr) {
                ir = inv_rms_in[r];
            } else {
                sq = block_reduce_sum_1bar(sq);
                __syncthreads();
                ir = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
            }
            dot = block_reduce_sum_1bar(dot);
            float cr = dot * (ir * ir * ir) * inv_D;
            for (int b = tid; b < n_blk; b += 256) {
                float gv[16], hv[16], sv[16], wv[16];
                ptx_load_bf16x16(dnr + b * 16, gv);
                ptx_load_bf16x16(hr  + b * 16, hv);
                ptx_load_bf16x16(dsr + b * 16, sv);
                ptx_unpack_bf16x16(ld_global_256_nc_safe(w + b * 16), wv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float dx = __fmaf_rn(gv[i] * (wv[i] + w_offset), ir, -cr * hv[i]) + sv[i];
                    mx = fmaxf(mx, fabsf(dx));
                }
            }
            if (s + gdim < n_samp) __syncthreads();
        }
    }

    float safety = (rows > 32) ? 1.5f : 1.05f;
    ptx_amax_grid_finalize(mx, dx_sp, safety / 384.0f, dw_sp);
}

// Helper: 256-bit (16 BF16s) compute dx + accumulate dw_acc + store keep_out + store to sTile[rl, col_grp*16]
// Uses packed u32x8 w_pk (8 regs instead of 16) to stay comfortably <= 112 regs for 2 CTAs/SM (0B spills).
__device__ __forceinline__ uint32_t res_rmsnorm_bwd_pair(
    uint32_t gp, uint32_t hp, uint32_t sp, uint32_t wp,
    float& dw0, float& dw1, float ir, float cr, float w_off
) {
    float g0, g1, h0, h1, s0, s1, w0, w1;
    bf16x2_to_f32x2(gp, g0, g1);
    bf16x2_to_f32x2(hp, h0, h1);
    bf16x2_to_f32x2(sp, s0, s1);
    bf16x2_to_f32x2(wp, w0, w1);
    dw0 = __fmaf_rn(g0, h0 * ir, dw0);
    dw1 = __fmaf_rn(g1, h1 * ir, dw1);
    return f32x2_to_bf16x2(
        __fmaf_rn(g0 * (w0 + w_off), ir, -cr * h0) + s0,
        __fmaf_rn(g1 * (w1 + w_off), ir, -cr * h1) + s1
    );
}

__device__ __forceinline__ void res_rmsnorm_bwd_step16(
    const __nv_bfloat16* __restrict__ d_norm_p,
    const __nv_bfloat16* __restrict__ sum_in_p,
    const __nv_bfloat16* __restrict__ d_sum_p,
    __nv_bfloat16* __restrict__ keep_out_p,
    uint16_t* __restrict__ sTile_p,
    const u32x8& w_pk,
    float (&dw_acc)[16],
    float ir, float cr, float w_off, bool valid
) {
    u32x8 out_v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (valid) {
        u32x8 gp = ld_global_256_ef(d_norm_p);
        u32x8 hp = ld_global_256_ef(sum_in_p);
        u32x8 sp = ld_global_256_ef(d_sum_p);
        out_v.x0 = res_rmsnorm_bwd_pair(gp.x0, hp.x0, sp.x0, w_pk.x0, dw_acc[0],  dw_acc[1],  ir, cr, w_off);
        out_v.x1 = res_rmsnorm_bwd_pair(gp.x1, hp.x1, sp.x1, w_pk.x1, dw_acc[2],  dw_acc[3],  ir, cr, w_off);
        out_v.x2 = res_rmsnorm_bwd_pair(gp.x2, hp.x2, sp.x2, w_pk.x2, dw_acc[4],  dw_acc[5],  ir, cr, w_off);
        out_v.x3 = res_rmsnorm_bwd_pair(gp.x3, hp.x3, sp.x3, w_pk.x3, dw_acc[6],  dw_acc[7],  ir, cr, w_off);
        out_v.x4 = res_rmsnorm_bwd_pair(gp.x4, hp.x4, sp.x4, w_pk.x4, dw_acc[8],  dw_acc[9],  ir, cr, w_off);
        out_v.x5 = res_rmsnorm_bwd_pair(gp.x5, hp.x5, sp.x5, w_pk.x5, dw_acc[10], dw_acc[11], ir, cr, w_off);
        out_v.x6 = res_rmsnorm_bwd_pair(gp.x6, hp.x6, sp.x6, w_pk.x6, dw_acc[12], dw_acc[13], ir, cr, w_off);
        out_v.x7 = res_rmsnorm_bwd_pair(gp.x7, hp.x7, sp.x7, w_pk.x7, dw_acc[14], dw_acc[15], ir, cr, w_off);
        if (keep_out_p != nullptr) st_global_256_na_ef(keep_out_p, out_v);
    }
    *reinterpret_cast<uint4*>(sTile_p)     = make_uint4(out_v.x0, out_v.x1, out_v.x2, out_v.x3);
    *reinterpret_cast<uint4*>(sTile_p + 8) = make_uint4(out_v.x4, out_v.x5, out_v.x6, out_v.x7);
}

// Helper: warp-reduce 16 floats across 4 rows (lanes tid, tid^8, tid^16) -> only lane < 8 & col_in updates s_dw!
// IMPORTANT: Must be called warp-convergently (NEVER guarded by per-lane col_in!) because of __shfl_xor_sync(0xffffffff).
__device__ __forceinline__ void res_rmsnorm_bwd_reduce_dw16(
    float (&dw_acc)[16], float* __restrict__ s_dw_col, int lane, bool col_in
) {
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        float v = dw_acc[j];
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        if (lane < 8 && col_in) atomicAdd(s_dw_col + j, v);
    }
}

// 2. Path 1: 128-Row L2-Resident Slab (256-bit L2::evict_last Phase 1 -> 256-bit streaming Phase 2).
// Grid: (cdiv(max(M_pad_dx, K_pad_dw), 128),), Block: (256,), SMEM = 35840 + D*4 (<= 48 KB for D <= 3072 -> 2 CTAs/SM!)
template <int DX_MODE, int DW_MODE, bool USE_SR>
__device__ __forceinline__ void mt_res_rmsnorm_bwd_dual_dy_impl(
    const __nv_bfloat16* __restrict__ d_norm,
    const __nv_bfloat16* __restrict__ d_sum,
    const __nv_bfloat16* __restrict__ sum_in,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms_in,
    __nv_bfloat16* __restrict__ keep_out,
    float* __restrict__ dw_f32,
    uint8_t* __restrict__ dx_q, uint8_t* __restrict__ dx_sf, uint32_t* __restrict__ dx_e, const float* __restrict__ dx_sp,
    uint8_t* __restrict__ dw_q, uint8_t* __restrict__ dw_sf, uint32_t* __restrict__ dw_e, const float* __restrict__ dw_sp,
    int M, int D, int M_pad_dx, int K_pad_dx, int tm_dx, int M_pad_dw, int K_pad_dw, int tm_dw,
    float eps, float w_offset, uint32_t seed_dx, uint32_t seed_dw, const int32_t* __restrict__ rng_state
) {
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint16_t* sTile = reinterpret_cast<uint16_t*>(smem_raw);       // 128 * 136 * 2 = 34816 B
    float* s_ir     = reinterpret_cast<float*>(smem_raw + 34816u); // 512 B
    float* s_cr     = reinterpret_cast<float*>(smem_raw + 35328u); // 512 B
    float* s_dw     = reinterpret_cast<float*>(smem_raw + 35840u); // D * 4 B

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int r_blk = static_cast<int>(blockIdx.x);
    int r0 = r_blk * 128;
    float inv_D = 1.0f / static_cast<float>(D);
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;

    for (int i = tid; i < D; i += 256) s_dw[i] = 0.0f;

    // Phase 1: 256-bit L2::evict_last loads keep this 128-row slab L2-hot (2,227 GB/s) for Phase 2!
    for (int it = 0; it < 16; ++it) {
        int rl = wid + it * 8;
        int r = r0 + rl;
        if (r >= M) {
            if (lane == 0) {
                s_ir[rl] = 0.0f;
                s_cr[rl] = 0.0f;
            }
            continue;
        }
        float ir, cr;
        rmsnorm_bwd_warp_stats(
            d_norm + static_cast<int64_t>(r) * D,
            sum_in + static_cast<int64_t>(r) * D,
            w, inv_rms_in, r, D, inv_D, eps, w_offset, lane, ir, cr
        );
        if (lane == 0) {
            s_ir[rl] = ir;
            s_cr[rl] = cr;
        }
    }
    __syncthreads();

    // Phase 2: 256-bit streaming (8 col groups x 16 cols = 128 cols; 32 rows/iter x 4 iters = 128 rows)
    int max_cols_pad = (K_pad_dx > M_pad_dw) ? K_pad_dx : M_pad_dw;
    int n_cblk = (max_cols_pad + 127) >> 7;
    int col_grp = tid & 7;
    int row_sub = tid >> 3;

    for (int c_blk = 0; c_blk < n_cblk; ++c_blk) {
        int c_off = c_blk * 128 + col_grp * 16;
        bool col_in = (c_off < D);
        u32x8 w_pk = col_in ? ld_global_256_nc(w + c_off) : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        float dw_acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

        #pragma unroll 1
        for (int it = 0; it < 4; ++it) {
            int rl = row_sub + it * 32;
            int r = r0 + rl;
            int64_t goff = static_cast<int64_t>(r) * D + c_off;
            res_rmsnorm_bwd_step16(
                d_norm + goff, sum_in + goff, d_sum + goff,
                (keep_out != nullptr) ? (keep_out + goff) : nullptr,
                sTile + rl * 136 + col_grp * 16,
                w_pk, dw_acc, s_ir[rl], s_cr[rl], w_offset, (r < M && col_in)
            );
        }
        if (r0 < M) res_rmsnorm_bwd_reduce_dw16(dw_acc, s_dw + c_off, lane, col_in);
        __syncthreads();

        dual_emit_dx_row<DX_MODE, USE_SR>(sTile, dx_q, dx_sf, dx_e, dx_sp, M_pad_dx, K_pad_dx, tm_dx, r_blk, c_blk, seed_dx, step_t);
        __syncthreads();
        dual_emit_dw_col<DW_MODE, USE_SR>(sTile, dw_q, dw_sf, dw_e, dw_sp, M_pad_dw, K_pad_dw, tm_dw, r_blk, c_blk, seed_dw, step_t);
        __syncthreads();
    }

    if (r0 < M) {
        tma_reduce_add_f32_cta_async(dw_f32, s_dw, static_cast<uint32_t>(D) * sizeof(float));
    }
}

// 3. Path 2A: 0-SMEM Full-SM Row-Stats Kernel (1 warp/row, 128 KB L1, 256-bit L2::evict_last + PDL PREEXIT).
extern "C" __global__ void mt_res_rmsnorm_bwd_stats(
    const __nv_bfloat16* __restrict__ d_norm,
    const __nv_bfloat16* __restrict__ sum_in,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms_in,
    float* __restrict__ ir_out,
    float* __restrict__ cr_out,
    int M, int D, float eps, float w_offset
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int r = static_cast<int>(blockIdx.x) * 8 + wid;
    ptx_pdl_wait();
    if (r >= M) {
        ptx_pdl_launch_dependents();
        return;
    }
    float inv_D = 1.0f / static_cast<float>(D);
    float ir, cr;
    rmsnorm_bwd_warp_stats(
        d_norm + static_cast<int64_t>(r) * D,
        sum_in + static_cast<int64_t>(r) * D,
        w, inv_rms_in, r, D, inv_D, eps, w_offset, lane, ir, cr
    );
    if (lane == 0) {
        if (inv_rms_in == nullptr && ir_out != nullptr) ir_out[r] = ir;
        cr_out[r] = cr;
    }
    ptx_pdl_launch_dependents();
}

// 4. Path 2B: Full-SM 2D-Tiled Kernel (Grid: (n_cblk, n_rblk), SMEM = 35.3 KB -> 2 CTAs/SM for ANY D!).
template <int DX_MODE, int DW_MODE, bool USE_SR>
__device__ __forceinline__ void mt_res_rmsnorm_bwd_dual_2d_impl(
    const __nv_bfloat16* __restrict__ d_norm,
    const __nv_bfloat16* __restrict__ d_sum,
    const __nv_bfloat16* __restrict__ sum_in,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ ir_buf,
    const float* __restrict__ cr_buf,
    __nv_bfloat16* __restrict__ keep_out,
    float* __restrict__ dw_f32,
    uint8_t* __restrict__ dx_q, uint8_t* __restrict__ dx_sf, uint32_t* __restrict__ dx_e, const float* __restrict__ dx_sp,
    uint8_t* __restrict__ dw_q, uint8_t* __restrict__ dw_sf, uint32_t* __restrict__ dw_e, const float* __restrict__ dw_sp,
    int M, int D, int M_pad_dx, int K_pad_dx, int tm_dx, int M_pad_dw, int K_pad_dw, int tm_dw,
    float w_offset, uint32_t seed_dx, uint32_t seed_dw, const int32_t* __restrict__ rng_state
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136]; // 34816 B
    __shared__ float s_ir[128];                          //   512 B
    __shared__ float s_cr[128];                          //   512 B
    __shared__ __align__(16) float s_dw[128];            //   512 B -> total 36352 B (<= 50 KB -> 2 CTAs/SM!)

    int tid = threadIdx.x;
    int lane = tid & 31;
    int c_blk = static_cast<int>(blockIdx.x);
    int r_blk = static_cast<int>(blockIdx.y);
    int r0 = r_blk * 128;
    int col_grp = tid & 7;
    int row_sub = tid >> 3;
    int c_off = c_blk * 128 + col_grp * 16;
    bool col_in = (c_off < D);
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;

    if (tid < 128) s_dw[tid] = 0.0f;
    u32x8 w_pk = col_in ? ld_global_256_nc(w + c_off) : u32x8{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float dw_acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};

    ptx_pdl_wait();
    if (tid < 128) {
        int r = r0 + tid;
        s_ir[tid] = (r < M) ? ir_buf[r] : 0.0f;
        s_cr[tid] = (r < M) ? cr_buf[r] : 0.0f;
    }
    __syncthreads();

    #pragma unroll 1
    for (int it = 0; it < 4; ++it) {
        int rl = row_sub + it * 32;
        int r = r0 + rl;
        int64_t goff = static_cast<int64_t>(r) * D + c_off;
        res_rmsnorm_bwd_step16(
            d_norm + goff, sum_in + goff, d_sum + goff,
            (keep_out != nullptr) ? (keep_out + goff) : nullptr,
            sTile + rl * 136 + col_grp * 16,
            w_pk, dw_acc, s_ir[rl], s_cr[rl], w_offset, (r < M && col_in)
        );
    }
    if (r0 < M) res_rmsnorm_bwd_reduce_dw16(dw_acc, s_dw + col_grp * 16, lane, col_in);
    __syncthreads();

    int c_base = c_blk * 128;
    if (r0 < M && c_base < D) {
        int n_valid = (D - c_base < 128) ? (D - c_base) : 128;
        tma_reduce_add_f32_cta_async(dw_f32 + c_base, s_dw, static_cast<uint32_t>(n_valid) * sizeof(float));
    }

    dual_emit_dx_row<DX_MODE, USE_SR>(sTile, dx_q, dx_sf, dx_e, dx_sp, M_pad_dx, K_pad_dx, tm_dx, r_blk, c_blk, seed_dx, step_t);
    __syncthreads();
    dual_emit_dw_col<DW_MODE, USE_SR>(sTile, dw_q, dw_sf, dw_e, dw_sp, M_pad_dw, K_pad_dw, tm_dw, r_blk, c_blk, seed_dw, step_t);
}

#define DEFINE_RES_RMSNORM_BWD_DUAL(NAME, NAME2D, DX_M, DW_M) \
extern "C" __global__ __launch_bounds__(256, 2) void NAME( \
    const __nv_bfloat16* d_norm, const __nv_bfloat16* d_sum, const __nv_bfloat16* sum_in, \
    const __nv_bfloat16* w, const float* inv_rms_in, __nv_bfloat16* keep_out, float* dw_f32, \
    uint8_t* dx_q, uint8_t* dx_sf, uint32_t* dx_e, const float* dx_sp, \
    uint8_t* dw_q, uint8_t* dw_sf, uint32_t* dw_e, const float* dw_sp, \
    int M, int D, int M_pad_dx, int K_pad_dx, int tm_dx, int M_pad_dw, int K_pad_dw, int tm_dw, \
    float eps, float w_offset, uint32_t seed_dx, uint32_t seed_dw, const int32_t* rng_state \
) { \
    mt_res_rmsnorm_bwd_dual_dy_impl<DX_M, DW_M, true>( \
        d_norm, d_sum, sum_in, w, inv_rms_in, keep_out, dw_f32, \
        dx_q, dx_sf, dx_e, dx_sp, dw_q, dw_sf, dw_e, dw_sp, \
        M, D, M_pad_dx, K_pad_dx, tm_dx, M_pad_dw, K_pad_dw, tm_dw, \
        eps, w_offset, seed_dx, seed_dw, rng_state); \
} \
extern "C" __global__ __launch_bounds__(256, 2) void NAME2D( \
    const __nv_bfloat16* d_norm, const __nv_bfloat16* d_sum, const __nv_bfloat16* sum_in, \
    const __nv_bfloat16* w, const float* ir_buf, const float* cr_buf, __nv_bfloat16* keep_out, float* dw_f32, \
    uint8_t* dx_q, uint8_t* dx_sf, uint32_t* dx_e, const float* dx_sp, \
    uint8_t* dw_q, uint8_t* dw_sf, uint32_t* dw_e, const float* dw_sp, \
    int M, int D, int M_pad_dx, int K_pad_dx, int tm_dx, int M_pad_dw, int K_pad_dw, int tm_dw, \
    float w_offset, uint32_t seed_dx, uint32_t seed_dw, const int32_t* rng_state \
) { \
    mt_res_rmsnorm_bwd_dual_2d_impl<DX_M, DW_M, true>( \
        d_norm, d_sum, sum_in, w, ir_buf, cr_buf, keep_out, dw_f32, \
        dx_q, dx_sf, dx_e, dx_sp, dw_q, dw_sf, dw_e, dw_sp, \
        M, D, M_pad_dx, K_pad_dx, tm_dx, M_pad_dw, K_pad_dw, tm_dw, \
        w_offset, seed_dx, seed_dw, rng_state); \
}

DEFINE_RES_RMSNORM_BWD_DUAL(mt_res_rmsnorm_bwd_dual_nvfp4d_nvfp4d,   mt_res_rmsnorm_bwd_dual2d_nvfp4d_nvfp4d,   0, 0)
DEFINE_RES_RMSNORM_BWD_DUAL(mt_res_rmsnorm_bwd_dual_mxfp8d_mxfp8d,   mt_res_rmsnorm_bwd_dual2d_mxfp8d_mxfp8d,   2, 2)
DEFINE_RES_RMSNORM_BWD_DUAL(mt_res_rmsnorm_bwd_dual_nvfp4sp_mxfp8sp, mt_res_rmsnorm_bwd_dual2d_nvfp4sp_mxfp8sp, 1, 3)
DEFINE_RES_RMSNORM_BWD_DUAL(mt_res_rmsnorm_bwd_dual_nvfp4sp_nvfp4sp, mt_res_rmsnorm_bwd_dual2d_nvfp4sp_nvfp4sp, 1, 1)
DEFINE_RES_RMSNORM_BWD_DUAL(mt_res_rmsnorm_bwd_dual_mxfp8sp_mxfp8sp, mt_res_rmsnorm_bwd_dual2d_mxfp8sp_mxfp8sp, 3, 3)
DEFINE_RES_RMSNORM_BWD_DUAL(mt_res_rmsnorm_bwd_dual_nvfp4e8_nvfp4e8, mt_res_rmsnorm_bwd_dual2d_nvfp4e8_nvfp4e8, 5, 5)
