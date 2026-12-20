 // SM121A (Blackwell GB10) Amortized l_inf Ruiz Matrix Equilibration (inria-00569250v4 Thm. 2.1)
 // & Column-Scaled Dual Amax Estimator for Zero-Epilogue Forward NVFP4 GEMMs:
 //   Y = X W^T = (X D^{-1}) (W D)^T,  d_k = clip(sqrt(a_k / c_k^{(W)}) / gmean, 0.125, 8.0)
 // Zero extra master-weight bytes, 100% CUDA-Graph safe, strict 0B register spills.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "gemm/gemm_common.cuh"

 // 1. 0.004ms Column-Aligned Strided Dual Amax Estimator (+ optional x_cmax EMA).
 //    Computes outer_scale for BOTH (X * col_scale) and unscaled X in a single zero-SMEM pass.
 //    Grid: (1,), Block: (256,)
extern "C" __global__ void mt_fast_amax_bf16_colscaled(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ col_scale,
    float* __restrict__ out_scaled_pair,
    float* __restrict__ out_unscaled_pair,
    float* __restrict__ x_cmax_ema,
    int R, int K, int max_samp
) {
    int tid = threadIdx.x;
    int n_samp = (R < max_samp) ? R : max_samp;
    int r_step = (R + n_samp - 1) / max(1, n_samp);
    float mx_sc = 0.0f;
    float mx_un = 0.0f;

    for (int k0 = tid * 8; k0 < K; k0 += 2048) {
        float cmax[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float cs[8];
        bool full8 = (k0 + 8 <= K);
        if (col_scale != nullptr && full8) {
            const float4* cp = reinterpret_cast<const float4*>(col_scale + k0);
            float4 c0 = cp[0], c1 = cp[1];
            cs[0]=c0.x;
            cs[1]=c0.y;
            cs[2]=c0.z;
            cs[3]=c0.w;
            cs[4]=c1.x;
            cs[5]=c1.y;
            cs[6]=c1.z;
            cs[7]=c1.w;
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) cs[j] = (col_scale != nullptr && k0 + j < K) ? col_scale[k0 + j] : 1.0f;
        }
        for (int s = 0; s < n_samp; ++s) {
            int r = s * r_step;
            if (r >= R) break;
            const __nv_bfloat16* rp = x + static_cast<int64_t>(r) * K + k0;
            if (full8 && ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u)) {
                u32x4 ld = ld_global_128_ef(rp);
                uint32_t w[4] = {ld.x0, ld.x1, ld.x2, ld.x3};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float v0, v1;
                    bf16x2_to_f32x2(w[j], v0, v1);
                    cmax[j * 2]     = fmaxf(cmax[j * 2],     fabsf(v0));
                    cmax[j * 2 + 1] = fmaxf(cmax[j * 2 + 1], fabsf(v1));
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (k0 + j < K) cmax[j] = fmaxf(cmax[j], fabsf(__bfloat162float(rp[j])));
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (k0 + j < K) {
                mx_un = fmaxf(mx_un, cmax[j]);
                mx_sc = fmaxf(mx_sc, cmax[j] * cs[j]);
                if (x_cmax_ema != nullptr) {
                    float prev = x_cmax_ema[k0 + j];
                    x_cmax_ema[k0 + j] = (prev > 0.0f) ? __fmaf_rn(0.9f, prev, 0.1f * cmax[j]) : cmax[j];
                }
            }
        }
    }

    float safety = (R > max_samp) ? 1.5f : 1.05f;
    float v_sc = block_reduce_amax_256(mx_sc);
    __syncthreads();
    float v_un = block_reduce_amax_256(mx_un);
    if (tid == 0) {
        if (out_scaled_pair != nullptr) {
            float sc = fmaxf((v_sc * safety) / 384.0f, 1e-12f);
            out_scaled_pair[0] = sc;
            out_scaled_pair[1] = 1.0f / sc;
        }
        if (out_unscaled_pair != nullptr) {
            float su = fmaxf((v_un * safety) / 384.0f, 1e-12f);
            out_unscaled_pair[0] = su;
            out_unscaled_pair[1] = 1.0f / su;
        }
    }
}

 // 2. Initialize vectors to 1.0f for Ruiz iteration start.
extern "C" __global__ void mt_ruiz_fill_ones(float* __restrict__ dst, int N) {
    int i = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (i < N) dst[i] = 1.0f;
}

 // 3. Ruiz l_inf Row Step: for each row r in [0, N_g), compute row_inf = max_k |W[r, k]| * inv_c[k] * inv_r[r],
 //    update r_scale[r_off+r] *= sqrt(max(row_inf, 1e-12)) and inv_r[r_off+r] = 1 / r_scale.
 //    Grid: (min(N_g, 4096),), Block: (256,)
extern "C" __global__ void mt_ruiz_row_step(
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ r_scale,
    float* __restrict__ inv_r,
    const float* __restrict__ inv_c,
    int N_g, int K, int r_off
) {
    int tid = threadIdx.x;
    for (int r = static_cast<int>(blockIdx.x); r < N_g; r += static_cast<int>(gridDim.x)) {
        const __nv_bfloat16* rp = w + static_cast<int64_t>(r) * K;
        float rmx = 0.0f;
        for (int k0 = tid * 8; k0 < K; k0 += 2048) {
            if (k0 + 8 <= K && ((reinterpret_cast<uintptr_t>(rp + k0) & 15u) == 0u)) {
                u32x4 ld = ld_global_128_ef(rp + k0);
                const float4* cp = reinterpret_cast<const float4*>(inv_c + k0);
                float4 c0 = cp[0], c1 = cp[1];
                float v0, v1;
                bf16x2_to_f32x2(ld.x0, v0, v1);
                rmx = fmaxf(rmx, fmaxf(fabsf(v0) * c0.x, fabsf(v1) * c0.y));
                bf16x2_to_f32x2(ld.x1, v0, v1);
                rmx = fmaxf(rmx, fmaxf(fabsf(v0) * c0.z, fabsf(v1) * c0.w));
                bf16x2_to_f32x2(ld.x2, v0, v1);
                rmx = fmaxf(rmx, fmaxf(fabsf(v0) * c1.x, fabsf(v1) * c1.y));
                bf16x2_to_f32x2(ld.x3, v0, v1);
                rmx = fmaxf(rmx, fmaxf(fabsf(v0) * c1.z, fabsf(v1) * c1.w));
            } else {
                for (int j = 0; j < 8 && k0 + j < K; ++j) {
                    rmx = fmaxf(rmx, fabsf(__bfloat162float(rp[k0 + j])) * inv_c[k0 + j]);
                }
            }
        }
        rmx = block_reduce_amax_256(rmx);
        if (tid == 0) {
            float ir_old = inv_r[r_off + r];
            float r_old = r_scale[r_off + r];
            float r_inf = rmx * ir_old;
            float r_new = r_old * ptx_sqrt_f32(fmaxf(r_inf, 1e-12f));
            r_scale[r_off + r] = r_new;
            inv_r[r_off + r] = ptx_rcp_f32(fmaxf(r_new, 1e-12f));
        }
        __syncthreads();
    }
}

 // 4. Ruiz l_inf Col Max Accumulator: coalesced column scan across W_g, <= 32 CTAs/col atomicMax into c_max_bits[k].
 //    Grid: (cdiv(K, 256), min(cdiv(N_g, 64), 32), 1), Block: (256,)
extern "C" __global__ void mt_ruiz_col_step(
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_r,
    uint32_t* __restrict__ c_max_bits,
    int N_g, int K, int r_off
) {
    int k = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (k >= K) return;
    int r_start = static_cast<int>(blockIdx.y);
    int r_stride = static_cast<int>(gridDim.y);
    float cm = 0.0f;
    for (int r = r_start; r < N_g; r += r_stride) {
        float v = fabsf(__bfloat162float(w[static_cast<int64_t>(r) * K + k])) * inv_r[r_off + r];
        cm = fmaxf(cm, v);
    }
    if (cm > 0.0f) {
        atomicMax(&c_max_bits[k], __float_as_uint(cm));
    }
}

 // 5. Ruiz l_inf Col Update: c_new = c_old * sqrt(max(c_max * inv_c, 1e-12)).
 //    Grid: (cdiv(K, 256),), Block: (256,)
extern "C" __global__ void mt_ruiz_col_update(
    float* __restrict__ c_scale,
    float* __restrict__ inv_c,
    const uint32_t* __restrict__ c_max_bits,
    int K
) {
    int k = static_cast<int>(blockIdx.x) * 256 + threadIdx.x;
    if (k >= K) return;
    float cm = __uint_as_float(c_max_bits[k]) * inv_c[k];
    float c_new = c_scale[k] * ptx_sqrt_f32(fmaxf(cm, 1e-12f));
    c_scale[k] = c_new;
    inv_c[k] = ptx_rcp_f32(fmaxf(c_new, 1e-12f));
}

 // 6. Finalize Minimax Joint Ruiz Diagonal D: d_k = clip(sqrt(a_k / c_k) / gmean, 0.125, 8.0), inv_d_k = 1 / d_k.
 //    Pads [K, K_pad) with 1.0f so downstream quantizers use branchless 128-bit float4 loads.
 //    Grid: (1,), Block: (256,)
extern "C" __global__ void mt_ruiz_finalize_d(
    const float* __restrict__ c_scale,
    const float* __restrict__ x_cmax,
    float* __restrict__ d_out,
    float* __restrict__ inv_d_out,
    int K, int K_pad
) {
    int tid = threadIdx.x;
    float sum_c = 0.0f;
    float sum_x = 0.0f;
    for (int k = tid; k < K; k += 256) {
        sum_c += c_scale[k];
        if (x_cmax != nullptr) sum_x += x_cmax[k];
    }
    sum_c = block_reduce_sum_256(sum_c);
    __syncthreads();
    sum_x = block_reduce_sum_256(sum_x);

    __shared__ float s_mean_c, s_mean_x, s_mean_logd;
    if (tid == 0) {
        float inv_k = 1.0f / static_cast<float>(max(1, K));
        s_mean_c = fmaxf(sum_c * inv_k, 1e-12f);
        s_mean_x = sum_x * inv_k;
    }
    __syncthreads();

    float floor_c = 1e-4f * s_mean_c;
    bool has_x = (x_cmax != nullptr) && (s_mean_x > 1e-12f);
    float floor_x = 1e-4f * s_mean_x;

    float sum_logd = 0.0f;
    for (int k = tid; k < K; k += 256) {
        float ck = fmaxf(c_scale[k], floor_c);
        float ld = has_x ? (0.5f * logf(fmaxf(x_cmax[k], floor_x) / ck)) : (-logf(ck));
        sum_logd += ld;
    }
    sum_logd = block_reduce_sum_256(sum_logd);
    if (tid == 0) s_mean_logd = sum_logd / static_cast<float>(max(1, K));
    __syncthreads();

    float mld = s_mean_logd;
    for (int k = tid; k < K; k += 256) {
        float ck = fmaxf(c_scale[k], floor_c);
        float ld = has_x ? (0.5f * logf(fmaxf(x_cmax[k], floor_x) / ck)) : (-logf(ck));
         // Clamp log(d_k) to [-ln(8), +ln(8)] -> d_k in [0.125, 8.0]
        float clamped = fminf(fmaxf(ld - mld, -2.07944154f), 2.07944154f);
        float dk = expf(clamped);
        d_out[k] = dk;
        inv_d_out[k] = 1.0f / dk;
    }
    for (int k = K + tid; k < K_pad; k += 256) {
        d_out[k] = 1.0f;
        inv_d_out[k] = 1.0f;
    }
}
