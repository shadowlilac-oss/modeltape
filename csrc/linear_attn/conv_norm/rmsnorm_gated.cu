// SM121A (Blackwell GB10) Fused 256-Bit RMSNormGated: y = RMSNorm(o, w, eps) * SiLU(z) (Fwd & Bwd).
// Single-pass register-cached multi-row-per-warp (D <= 512), streaming 256-bit (D > 512),
// predicated odd-D tails, and PTX 9.5 TMA UBLKRED.G.S.ADD.F32 weight gradient reduction.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

__device__ __forceinline__ float sq_sum_u32x8(const u32x8& op) {
    float sq = 0.0f, f0, f1;
    bf16x2_to_f32x2(op.x0, f0, f1); sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
    bf16x2_to_f32x2(op.x1, f0, f1); sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
    bf16x2_to_f32x2(op.x2, f0, f1); sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
    bf16x2_to_f32x2(op.x3, f0, f1); sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
    bf16x2_to_f32x2(op.x4, f0, f1); sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
    bf16x2_to_f32x2(op.x5, f0, f1); sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
    bf16x2_to_f32x2(op.x6, f0, f1); sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
    bf16x2_to_f32x2(op.x7, f0, f1); sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
    return sq;
}

__device__ __forceinline__ uint32_t rmsnorm_gated_fwd_pair(uint32_t op, uint32_t zp, uint32_t wp, float ir) {
    float o0, o1, z0, z1, w0, w1;
    bf16x2_to_f32x2(op, o0, o1);
    bf16x2_to_f32x2(zp, z0, z1);
    bf16x2_to_f32x2(wp, w0, w1);
    float y0 = (o0 * ir * w0) * fast_silu_f32(z0);
    float y1 = (o1 * ir * w1) * fast_silu_f32(z1);
    return f32x2_to_bf16x2(y0, y1);
}

__device__ __forceinline__ float rmsnorm_gated_dot_pair(uint32_t dyp, uint32_t op, uint32_t zp, uint32_t wp) {
    float d0, d1, o0, o1, z0, z1, w0, w1;
    bf16x2_to_f32x2(dyp, d0, d1);
    bf16x2_to_f32x2(op,  o0, o1);
    bf16x2_to_f32x2(zp,  z0, z1);
    bf16x2_to_f32x2(wp,  w0, w1);
    float acc = __fmaf_rn(d0 * fast_silu_f32(z0) * w0, o0, 0.0f);
    return __fmaf_rn(d1 * fast_silu_f32(z1) * w1, o1, acc);
}

__device__ __forceinline__ void rmsnorm_gated_bwd_pair(
    uint32_t dyp, uint32_t op, uint32_t zp, uint32_t wp,
    float ir, float c_rad, uint32_t& go_out, uint32_t& gz_out, float& dw0, float& dw1
) {
    float d0, d1, o0, o1, z0, z1, w0, w1;
    bf16x2_to_f32x2(dyp, d0, d1);
    bf16x2_to_f32x2(op,  o0, o1);
    bf16x2_to_f32x2(zp,  z0, z1);
    bf16x2_to_f32x2(wp,  w0, w1);
    float sg0 = fast_sigmoid_f32(z0), sg1 = fast_sigmoid_f32(z1);
    float silu0 = z0 * sg0, silu1 = z1 * sg1;
    float dsilu0 = sg0 + z0 * sg0 * (1.0f - sg0);
    float dsilu1 = sg1 + z1 * sg1 * (1.0f - sg1);
    float on0 = o0 * ir, on1 = o1 * ir;
    float go0 = d0 * silu0 * w0 * ir - c_rad * o0;
    float go1 = d1 * silu1 * w1 * ir - c_rad * o1;
    float gz0 = d0 * (on0 * w0) * dsilu0;
    float gz1 = d1 * (on1 * w1) * dsilu1;
    dw0 = __fmaf_rn(d0 * silu0, on0, dw0);
    dw1 = __fmaf_rn(d1 * silu1, on1, dw1);
    go_out = f32x2_to_bf16x2(go0, go1);
    gz_out = f32x2_to_bf16x2(gz0, gz1);
}

// Block = (256, 1, 1) (8 warps); Grid = (cdiv(N_rows, rows_per_cta), 1, 1).
extern "C" __global__ void mt_rmsnorm_gated_fwd(
    const __nv_bfloat16* __restrict__ o,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ inv_rms_out,
    int64_t N_rows, int D, float eps, int lanes_per_row
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;

    const bool fast_256 =
        ((D & 15) == 0) &&
        (((uintptr_t)o & 31u) == 0u) && (((uintptr_t)z & 31u) == 0u) &&
        (((uintptr_t)w & 31u) == 0u) && (((uintptr_t)y & 31u) == 0u);

    if (fast_256 && D <= 512) {
        int n_blk = D >> 4;
        int lpr = lanes_per_row;
        int rows_per_warp = 32 / lpr;
        int rows_per_cta = nwarps * rows_per_warp;
        int sub_r = lane / lpr;
        int blk = lane - sub_r * lpr;
        int64_t row = (int64_t)blockIdx.x * rows_per_cta + wid * rows_per_warp + sub_r;

        u32x8 op = {0, 0, 0, 0, 0, 0, 0, 0};
        u32x8 zp = {0, 0, 0, 0, 0, 0, 0, 0};
        u32x8 wp = {0, 0, 0, 0, 0, 0, 0, 0};
        float sq = 0.0f;
        bool active = (row < N_rows) && (blk < n_blk);
        if (active) {
            op = ld_global_256_ef(o + row * D + blk * 16);
            zp = ld_global_256_ef(z + row * D + blk * 16);
            wp = ld_global_256_ef(w + blk * 16);
            sq = sq_sum_u32x8(op);
        }
        for (int off = lpr >> 1; off > 0; off >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, off);
        }
        float ir = fast_rsqrt_f32(sq / (float)D + eps);
        if (blk == 0 && row < N_rows && inv_rms_out != nullptr) inv_rms_out[row] = ir;

        if (active) {
            u32x8 yp;
            yp.x0 = rmsnorm_gated_fwd_pair(op.x0, zp.x0, wp.x0, ir);
            yp.x1 = rmsnorm_gated_fwd_pair(op.x1, zp.x1, wp.x1, ir);
            yp.x2 = rmsnorm_gated_fwd_pair(op.x2, zp.x2, wp.x2, ir);
            yp.x3 = rmsnorm_gated_fwd_pair(op.x3, zp.x3, wp.x3, ir);
            yp.x4 = rmsnorm_gated_fwd_pair(op.x4, zp.x4, wp.x4, ir);
            yp.x5 = rmsnorm_gated_fwd_pair(op.x5, zp.x5, wp.x5, ir);
            yp.x6 = rmsnorm_gated_fwd_pair(op.x6, zp.x6, wp.x6, ir);
            yp.x7 = rmsnorm_gated_fwd_pair(op.x7, zp.x7, wp.x7, ir);
            st_global_256_ef(y + row * D + blk * 16, yp);
        }
        return;
    }

    int64_t row = (int64_t)blockIdx.x * nwarps + wid;
    if (row >= N_rows) return;
    const __nv_bfloat16* orow = o + row * D;
    const __nv_bfloat16* zrow = z + row * D;
    __nv_bfloat16* yrow = y + row * D;

    if (fast_256) {
        int n_blk = D >> 4;
        float sq = 0.0f;
        for (int blk = lane; blk < n_blk; blk += 32) {
            sq += sq_sum_u32x8(ld_global_256_ef(orow + blk * 16));
        }
        sq = warp_reduce_sum(sq);
        float ir = fast_rsqrt_f32(sq / (float)D + eps);
        if (lane == 0 && inv_rms_out != nullptr) inv_rms_out[row] = ir;

        for (int blk = lane; blk < n_blk; blk += 32) {
            u32x8 op = ld_global_256_ef(orow + blk * 16);
            u32x8 zp = ld_global_256_ef(zrow + blk * 16);
            u32x8 wp = ld_global_256_ef(w + blk * 16);
            u32x8 yp;
            yp.x0 = rmsnorm_gated_fwd_pair(op.x0, zp.x0, wp.x0, ir);
            yp.x1 = rmsnorm_gated_fwd_pair(op.x1, zp.x1, wp.x1, ir);
            yp.x2 = rmsnorm_gated_fwd_pair(op.x2, zp.x2, wp.x2, ir);
            yp.x3 = rmsnorm_gated_fwd_pair(op.x3, zp.x3, wp.x3, ir);
            yp.x4 = rmsnorm_gated_fwd_pair(op.x4, zp.x4, wp.x4, ir);
            yp.x5 = rmsnorm_gated_fwd_pair(op.x5, zp.x5, wp.x5, ir);
            yp.x6 = rmsnorm_gated_fwd_pair(op.x6, zp.x6, wp.x6, ir);
            yp.x7 = rmsnorm_gated_fwd_pair(op.x7, zp.x7, wp.x7, ir);
            st_global_256_ef(yrow + blk * 16, yp);
        }
    } else {
        float sq = 0.0f;
        for (int c = lane; c < D; c += 32) {
            float v = __bfloat162float(orow[c]);
            sq = __fmaf_rn(v, v, sq);
        }
        sq = warp_reduce_sum(sq);
        float ir = fast_rsqrt_f32(sq / (float)D + eps);
        if (lane == 0 && inv_rms_out != nullptr) inv_rms_out[row] = ir;
        for (int c = lane; c < D; c += 32) {
            float xn = __bfloat162float(orow[c]) * ir * __bfloat162float(w[c]);
            yrow[c] = __float2bfloat16(xn * fast_silu_f32(__bfloat162float(zrow[c])));
        }
    }
}

// Block = (256, 1, 1); Grid = (min(N_rows, 192), 1, 1); SMEM = D * 4 (when D <= 24576).
extern "C" __global__ void mt_rmsnorm_gated_bwd(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ o,
    const __nv_bfloat16* __restrict__ z,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms,
    __nv_bfloat16* __restrict__ do_out,
    __nv_bfloat16* __restrict__ dz_out,
    float* __restrict__ dw_out,
    int64_t N_rows, int D, float eps, int64_t rows_per_cta, int lanes_per_row
) {
    extern __shared__ float s_dw[];
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    float inv_D = 1.0f / (float)D;
    const bool use_smem_dw = (D <= 24576);

    if (use_smem_dw) {
        for (int i = tid; i < D; i += blockDim.x) s_dw[i] = 0.0f;
        __syncthreads();
    }

    int64_t r_start = (int64_t)blockIdx.x * rows_per_cta;
    int64_t r_end = min(N_rows, r_start + rows_per_cta);

    const bool fast_256 =
        ((D & 15) == 0) &&
        (((uintptr_t)dy & 31u) == 0u) && (((uintptr_t)o & 31u) == 0u) &&
        (((uintptr_t)z  & 31u) == 0u) && (((uintptr_t)w & 31u) == 0u) &&
        (((uintptr_t)do_out & 31u) == 0u) && (((uintptr_t)dz_out & 31u) == 0u);

    if (fast_256 && D <= 512) {
        int n_blk = D >> 4;
        int lpr = lanes_per_row;
        int rows_per_warp = 32 / lpr;
        int rows_per_step = nwarps * rows_per_warp;
        int sub_r = lane / lpr;
        int blk = lane - sub_r * lpr;
        int slot = wid * rows_per_warp + sub_r;

        u32x8 wp = (blk < n_blk) ? ld_global_256_ef(w + blk * 16) : u32x8{0, 0, 0, 0, 0, 0, 0, 0};
        float dw_reg[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) dw_reg[i] = 0.0f;

        for (int64_t r_base = r_start; r_base < r_end; r_base += rows_per_step) {
            int64_t row = r_base + slot;
            bool active = (row < r_end) && (blk < n_blk);
            u32x8 dyp = {0,0,0,0,0,0,0,0};
            u32x8 op  = {0,0,0,0,0,0,0,0};
            u32x8 zp  = {0,0,0,0,0,0,0,0};
            float sq = 0.0f;
            float dot = 0.0f;
            if (active) {
                dyp = ld_global_256_ef(dy + row * D + blk * 16);
                op  = ld_global_256_ef(o  + row * D + blk * 16);
                zp  = ld_global_256_ef(z  + row * D + blk * 16);
                if (inv_rms == nullptr) sq = sq_sum_u32x8(op);
                dot += rmsnorm_gated_dot_pair(dyp.x0, op.x0, zp.x0, wp.x0);
                dot += rmsnorm_gated_dot_pair(dyp.x1, op.x1, zp.x1, wp.x1);
                dot += rmsnorm_gated_dot_pair(dyp.x2, op.x2, zp.x2, wp.x2);
                dot += rmsnorm_gated_dot_pair(dyp.x3, op.x3, zp.x3, wp.x3);
                dot += rmsnorm_gated_dot_pair(dyp.x4, op.x4, zp.x4, wp.x4);
                dot += rmsnorm_gated_dot_pair(dyp.x5, op.x5, zp.x5, wp.x5);
                dot += rmsnorm_gated_dot_pair(dyp.x6, op.x6, zp.x6, wp.x6);
                dot += rmsnorm_gated_dot_pair(dyp.x7, op.x7, zp.x7, wp.x7);
            }
            for (int off = lpr >> 1; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
                if (inv_rms == nullptr) sq += __shfl_xor_sync(0xffffffffu, sq, off);
            }
            if (active) {
                float ir = (inv_rms != nullptr) ? inv_rms[row] : fast_rsqrt_f32(sq * inv_D + eps);
                float c_rad = dot * (ir * ir * ir) * inv_D;
                rmsnorm_gated_bwd_pair(dyp.x0, op.x0, zp.x0, wp.x0, ir, c_rad, dyp.x0, zp.x0, dw_reg[0],  dw_reg[1]);
                rmsnorm_gated_bwd_pair(dyp.x1, op.x1, zp.x1, wp.x1, ir, c_rad, dyp.x1, zp.x1, dw_reg[2],  dw_reg[3]);
                rmsnorm_gated_bwd_pair(dyp.x2, op.x2, zp.x2, wp.x2, ir, c_rad, dyp.x2, zp.x2, dw_reg[4],  dw_reg[5]);
                rmsnorm_gated_bwd_pair(dyp.x3, op.x3, zp.x3, wp.x3, ir, c_rad, dyp.x3, zp.x3, dw_reg[6],  dw_reg[7]);
                rmsnorm_gated_bwd_pair(dyp.x4, op.x4, zp.x4, wp.x4, ir, c_rad, dyp.x4, zp.x4, dw_reg[8],  dw_reg[9]);
                rmsnorm_gated_bwd_pair(dyp.x5, op.x5, zp.x5, wp.x5, ir, c_rad, dyp.x5, zp.x5, dw_reg[10], dw_reg[11]);
                rmsnorm_gated_bwd_pair(dyp.x6, op.x6, zp.x6, wp.x6, ir, c_rad, dyp.x6, zp.x6, dw_reg[12], dw_reg[13]);
                rmsnorm_gated_bwd_pair(dyp.x7, op.x7, zp.x7, wp.x7, ir, c_rad, dyp.x7, zp.x7, dw_reg[14], dw_reg[15]);
                st_global_256_ef(do_out + row * D + blk * 16, dyp);
                st_global_256_ef(dz_out + row * D + blk * 16, zp);
            }
        }
        if (blk < n_blk) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) atomicAdd(&s_dw[blk * 16 + i], dw_reg[i]);
        }
        tma_reduce_add_f32_cta(dw_out, s_dw, (uint32_t)D * sizeof(float));
        return;
    }

    if (fast_256) {
        int n_blk = D >> 4;
        for (int64_t row = r_start + wid; row < r_end; row += nwarps) {
            const __nv_bfloat16* dyr = dy + row * D;
            const __nv_bfloat16* orw = o  + row * D;
            const __nv_bfloat16* zrw = z  + row * D;

            float sq = 0.0f;
            float dot = 0.0f;
            for (int blk = lane; blk < n_blk; blk += 32) {
                u32x8 dyp = ld_global_256_ef(dyr + blk * 16);
                u32x8 op  = ld_global_256_ef(orw + blk * 16);
                u32x8 zp  = ld_global_256_ef(zrw + blk * 16);
                u32x8 wp  = ld_global_256_ef(w   + blk * 16);
                if (inv_rms == nullptr) sq += sq_sum_u32x8(op);
                dot += rmsnorm_gated_dot_pair(dyp.x0, op.x0, zp.x0, wp.x0);
                dot += rmsnorm_gated_dot_pair(dyp.x1, op.x1, zp.x1, wp.x1);
                dot += rmsnorm_gated_dot_pair(dyp.x2, op.x2, zp.x2, wp.x2);
                dot += rmsnorm_gated_dot_pair(dyp.x3, op.x3, zp.x3, wp.x3);
                dot += rmsnorm_gated_dot_pair(dyp.x4, op.x4, zp.x4, wp.x4);
                dot += rmsnorm_gated_dot_pair(dyp.x5, op.x5, zp.x5, wp.x5);
                dot += rmsnorm_gated_dot_pair(dyp.x6, op.x6, zp.x6, wp.x6);
                dot += rmsnorm_gated_dot_pair(dyp.x7, op.x7, zp.x7, wp.x7);
            }
            dot = warp_reduce_sum(dot);
            float ir = (inv_rms != nullptr) ? inv_rms[row] : fast_rsqrt_f32(warp_reduce_sum(sq) * inv_D + eps);
            float c_rad = dot * (ir * ir * ir) * inv_D;

            for (int blk = lane; blk < n_blk; blk += 32) {
                u32x8 dyp = ld_global_256_ef(dyr + blk * 16);
                u32x8 op  = ld_global_256_ef(orw + blk * 16);
                u32x8 zp  = ld_global_256_ef(zrw + blk * 16);
                u32x8 wp  = ld_global_256_ef(w   + blk * 16);
                float dw_t[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
                rmsnorm_gated_bwd_pair(dyp.x0, op.x0, zp.x0, wp.x0, ir, c_rad, dyp.x0, zp.x0, dw_t[0],  dw_t[1]);
                rmsnorm_gated_bwd_pair(dyp.x1, op.x1, zp.x1, wp.x1, ir, c_rad, dyp.x1, zp.x1, dw_t[2],  dw_t[3]);
                rmsnorm_gated_bwd_pair(dyp.x2, op.x2, zp.x2, wp.x2, ir, c_rad, dyp.x2, zp.x2, dw_t[4],  dw_t[5]);
                rmsnorm_gated_bwd_pair(dyp.x3, op.x3, zp.x3, wp.x3, ir, c_rad, dyp.x3, zp.x3, dw_t[6],  dw_t[7]);
                rmsnorm_gated_bwd_pair(dyp.x4, op.x4, zp.x4, wp.x4, ir, c_rad, dyp.x4, zp.x4, dw_t[8],  dw_t[9]);
                rmsnorm_gated_bwd_pair(dyp.x5, op.x5, zp.x5, wp.x5, ir, c_rad, dyp.x5, zp.x5, dw_t[10], dw_t[11]);
                rmsnorm_gated_bwd_pair(dyp.x6, op.x6, zp.x6, wp.x6, ir, c_rad, dyp.x6, zp.x6, dw_t[12], dw_t[13]);
                rmsnorm_gated_bwd_pair(dyp.x7, op.x7, zp.x7, wp.x7, ir, c_rad, dyp.x7, zp.x7, dw_t[14], dw_t[15]);
                st_global_256_ef(do_out + row * D + blk * 16, dyp);
                st_global_256_ef(dz_out + row * D + blk * 16, zp);
                if (use_smem_dw) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) atomicAdd(&s_dw[blk * 16 + i], dw_t[i]);
                } else {
                    red_global_add_f32x4(dw_out + blk * 16 +  0, dw_t[0],  dw_t[1],  dw_t[2],  dw_t[3]);
                    red_global_add_f32x4(dw_out + blk * 16 +  4, dw_t[4],  dw_t[5],  dw_t[6],  dw_t[7]);
                    red_global_add_f32x4(dw_out + blk * 16 +  8, dw_t[8],  dw_t[9],  dw_t[10], dw_t[11]);
                    red_global_add_f32x4(dw_out + blk * 16 + 12, dw_t[12], dw_t[13], dw_t[14], dw_t[15]);
                }
            }
        }
        if (use_smem_dw) tma_reduce_add_f32_cta(dw_out, s_dw, (uint32_t)D * sizeof(float));
        return;
    }

    // Predicated unaligned / odd-D path
    for (int64_t row = r_start + wid; row < r_end; row += nwarps) {
        const __nv_bfloat16* dyr = dy + row * D;
        const __nv_bfloat16* orw = o  + row * D;
        const __nv_bfloat16* zrw = z  + row * D;
        float sq = 0.0f, dot = 0.0f;
        for (int c = lane; c < D; c += 32) {
            float ov = __bfloat162float(orw[c]);
            float zv = __bfloat162float(zrw[c]);
            float wv = __bfloat162float(w[c]);
            float dv = __bfloat162float(dyr[c]);
            if (inv_rms == nullptr) sq = __fmaf_rn(ov, ov, sq);
            dot = __fmaf_rn(dv * fast_silu_f32(zv) * wv, ov, dot);
        }
        dot = warp_reduce_sum(dot);
        float ir = (inv_rms != nullptr) ? inv_rms[row] : fast_rsqrt_f32(warp_reduce_sum(sq) * inv_D + eps);
        float c_rad = dot * (ir * ir * ir) * inv_D;
        for (int c = lane; c < D; c += 32) {
            float ov = __bfloat162float(orw[c]);
            float zv = __bfloat162float(zrw[c]);
            float wv = __bfloat162float(w[c]);
            float dv = __bfloat162float(dyr[c]);
            float sg = fast_sigmoid_f32(zv);
            float silu_z = zv * sg;
            float dsilu_z = sg + zv * sg * (1.0f - sg);
            float on = ov * ir;
            do_out[row * D + c] = __float2bfloat16(dv * silu_z * wv * ir - c_rad * ov);
            dz_out[row * D + c] = __float2bfloat16(dv * (on * wv) * dsilu_z);
            if (use_smem_dw) atomicAdd(&s_dw[c], dv * silu_z * on);
            else atomicAdd(&dw_out[c], dv * silu_z * on);
        }
    }
    if (use_smem_dw) {
        int d_tma = D & ~3;
        if (d_tma > 0) tma_reduce_add_f32_cta(dw_out, s_dw, (uint32_t)d_tma * sizeof(float));
        else __syncthreads();
        for (int c = d_tma + tid; c < D; c += blockDim.x) atomicAdd(&dw_out[c], s_dw[c]);
    }
}
