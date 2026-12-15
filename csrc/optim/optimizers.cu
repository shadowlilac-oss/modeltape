// External decoupled SM121A Optimizer Kernels (strictly outside .tape models):
//   1. mt_laprop_adamw_step      — Reference LaProp-AdamW (BF16 compute + optional FP32 master)
//   2. mt_adafactor_v_rowcol     — Row/col factored second-moment EMA for 2D params
//   3. mt_q_adafactor_eco_step   — LaProp + Factored-V + ECO quantized master weights (BF16/FP8/FP4)
//   4. mt_q_soap_eco_step        — LaProp + Preconditioned rotated update + ECO quantized master weights
// Uses csrc/common/ptx_quant.cuh (hardware SM121A F2FP E4M3/UE8M0 & E2M1/UE4M3) with 0 register spills!
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"
#include "common/ptx_quant.cuh"
#include "common/reduce.cuh"

__device__ __constant__ float E2M1_MAG_LUT[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};

__device__ __forceinline__ float decode_e2m1_nibble(uint8_t nib) {
    float mag = E2M1_MAG_LUT[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

// ---------------- 1. LaProp-AdamW Step (1D / small params & reference) ----------------
extern "C" __global__ void mt_laprop_adamw_step(
    __nv_bfloat16* __restrict__ w_bf16,         // [N]
    const __nv_bfloat16* __restrict__ grad_bf16,// [N]
    float* __restrict__ m_f32,                  // [N]
    float* __restrict__ v_f32,                  // [N]
    float* __restrict__ w_master_f32,           // optional [N] (nullable -> pure BF16 + ECO!)
    int64_t N,
    float lr, float beta1, float beta2, float eps, float wd,
    float bc1, float bc2, float eco_alpha
) {
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t i = idx + k;
        if (i >= N) return;
        float g = __bfloat162float(grad_bf16[i]);
        float v = beta2 * v_f32[i] + (1.0f - beta2) * (g * g);
        v_f32[i] = v;
        float g_norm = g / (sqrtf(v / bc2) + eps);
        float m = beta1 * m_f32[i] + (1.0f - beta1) * g_norm;
        float w_cur = (w_master_f32 != nullptr) ? w_master_f32[i] : __bfloat162float(w_bf16[i]);
        float w_tgt = w_cur * (1.0f - lr * wd) - lr * (m / bc1);
        if (w_master_f32 != nullptr) {
            w_master_f32[i] = w_tgt;
            w_bf16[i] = __float2bfloat16(w_tgt);
            m_f32[i] = m;
        } else {
            __nv_bfloat16 wq_bf = __float2bfloat16(w_tgt);
            float wq = __bfloat162float(wq_bf);
            float q_err = w_tgt - wq;
            // ECO error-compensation feedback folded cleanly into momentum m (0 extra VRAM!)
            float eco_corr = -(eco_alpha * (1.0f - beta1) / fmaxf(lr, 1e-6f)) * q_err;
            m_f32[i] = m + fminf(fmaxf(eco_corr, -2.0f), 2.0f);
            w_bf16[i] = wq_bf;
        }
    }
}

// ---------------- 2. Factored Row/Col Second-Moment EMA (2D Matrix [M, N]) ----------------
extern "C" __global__ void mt_adafactor_v_row(
    const __nv_bfloat16* __restrict__ grad_bf16,// [M, N]
    float* __restrict__ v_row,                  // [M]
    int M, int N, float beta2
) {
    int r = blockIdx.x;
    if (r >= M) return;
    int tid = threadIdx.x;
    const __nv_bfloat16* gr = grad_bf16 + (int64_t)r * N;
    float sq = 0.0f;
    for (int c = tid; c < N; c += blockDim.x) {
        float g = __bfloat162float(gr[c]);
        sq = __fmaf_rn(g, g, sq);
    }
    sq = block_reduce_sum_256(sq);
    if (tid == 0) {
        v_row[r] = beta2 * v_row[r] + (1.0f - beta2) * (sq / (float)N);
    }
}

extern "C" __global__ void mt_adafactor_v_col(
    const __nv_bfloat16* __restrict__ grad_bf16,// [M, N]
    float* __restrict__ v_col,                  // [N]
    int M, int N, float beta2
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= N) return;
    float sq = 0.0f;
    for (int r = 0; r < M; ++r) {
        float g = __bfloat162float(grad_bf16[(int64_t)r * N + c]);
        sq = __fmaf_rn(g, g, sq);
    }
    v_col[c] = beta2 * v_col[c] + (1.0f - beta2) * (sq / (float)M);
}

// ---------------- 3. Q-Adafactor-ECO Step (BF16 / FP8-MX / FP4-NV Master Weights!) ----------------
// Processes 16-element blocks (exact NVFP4 block size, half MXFP8 block) so hardware F2FP
// quantization + ECO error compensation + BF16 compute weight update run in ONE single pass!
// master_mode: 0 = bf16, 1 = fp8 (E4M3 + UE8M0 scale per 16 elems), 2 = fp4 (E2M1 + UE4M3 scale per 16 elems)
extern "C" __global__ void mt_q_adafactor_eco_step(
    __nv_bfloat16* __restrict__ w_bf16,         // [M, N] compute shadow weights
    const __nv_bfloat16* __restrict__ grad_bf16,// [M, N]
    const float* __restrict__ v_row,            // [M]
    const float* __restrict__ v_col,            // [N]
    float* __restrict__ m_f32,                  // [M, N] LaProp momentum + ECO carrier
    uint8_t* __restrict__ q_data,               // packed FP8 [M*N] or FP4 [M*N/2] (nullable if mode==0)
    uint8_t* __restrict__ q_scale,              // [ceil(M*N / 16)] scale bytes (nullable if mode==0)
    int M, int N, float v_row_mean,
    float lr, float beta1, float eps, float wd,
    float bc1, float bc2, float eco_alpha, int master_mode
) {
    // 1 block of 16 contiguous elements per thread -> 256 threads/CTA, 0 spills!
    int64_t total = (int64_t)M * N;
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base >= total) return;

    float inv_v_mean = 1.0f / fmaxf(v_row_mean, 1e-12f);
    float inv_bc1 = 1.0f / bc1;
    float inv_bc2 = 1.0f / bc2;
    float eco_gain = -(eco_alpha * (1.0f - beta1) / fmaxf(lr, 1e-6f));

    // Shared scratch per thread would waste SMEM; instead 2 tiny passes over the 16 elements
    // (Pass A finds amax & writes w_tgt temporarily into w_bf16? No, we want FP32 accuracy for q_err!)
    // Use 16 static-indexed registers? Only if unrolled! Let's use __shared__ float s_wtgt[256][16] = 16 KB!
    __shared__ float s_wtgt[256 * 16]; // 16 KB SMEM -> GUARANTEED 0 REGISTER SPILLS!
    __shared__ float s_mcur[256 * 16]; // 16 KB SMEM -> total 32 KB SMEM!
    float* wt = s_wtgt + threadIdx.x * 16;
    float* mc = s_mcur + threadIdx.x * 16;

    int count = (int)((base + 16 <= total) ? 16 : (total - base));
    float amax = 0.0f;

    // Decode existing quantized master weight (if mode 1/2) or read w_bf16 (mode 0)
    float sc_in = 1.0f;
    if (master_mode == 1 && q_scale != nullptr) sc_in = decode_ue8m0(q_scale[blk]);
    else if (master_mode == 2 && q_scale != nullptr) {
        uint16_t h_e4 = (uint16_t)(q_scale[blk] & 0x7fu);
        uint32_t bf2;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2) : "h"(h_e4));
        float a_s, b_s;
        bf16x2_to_f32x2(bf2, a_s, b_s);
        sc_in = a_s;
    }

    for (int k = 0; k < count; ++k) {
        int64_t idx = base + k;
        int r = (int)(idx / N);
        int c = (int)(idx % N);
        float g = __bfloat162float(grad_bf16[idx]);
        float v_hat = (v_row[r] * v_col[c]) * inv_v_mean * inv_bc2;
        float g_norm = g / (sqrtf(fmaxf(v_hat, 0.0f)) + eps);
        float m = beta1 * m_f32[idx] + (1.0f - beta1) * g_norm;
        mc[k] = m;

        // Read current master weight
        float w_cur = __bfloat162float(w_bf16[idx]);
        if (master_mode == 1 && q_data != nullptr && sc_in > 0.0f) {
            uint16_t e4 = (uint16_t)q_data[idx];
            float a_d, b_d;
            dequant_e4m3x2_to_f32x2(e4, sc_in, a_d, b_d);
            w_cur = a_d;
        }
        // Note: for mode 2 (FP4), w_bf16 already holds exact dequantized FP4 value from previous step!
        float w_target = w_cur * (1.0f - lr * wd) - lr * (m * inv_bc1);
        wt[k] = w_target;
        amax = fmaxf(amax, fabsf(w_target));
    }

    if (master_mode == 0) {
        // BF16 master + ECO
        for (int k = 0; k < count; ++k) {
            int64_t idx = base + k;
            __nv_bfloat16 wq_bf = __float2bfloat16(wt[k]);
            float wq = __bfloat162float(wq_bf);
            float q_err = wt[k] - wq;
            float corr = fminf(fmaxf(eco_gain * q_err, -2.0f), 2.0f);
            m_f32[idx] = mc[k] + corr;
            w_bf16[idx] = wq_bf;
        }
    } else if (master_mode == 1) {
        // OCP FP8 (E4M3 + UE8M0 scale) + ECO!
        float inv_sf = 0.0f;
        uint8_t sc_code = encode_ue8m0_rp(fmaxf(amax / 448.0f, 1e-30f), inv_sf);
        float dec_sf = decode_ue8m0(sc_code);
        if (q_scale != nullptr) q_scale[blk] = sc_code;
        for (int k = 0; k < count; k += 2) {
            float a = wt[k] * inv_sf;
            float b = (k + 1 < count) ? (wt[k + 1] * inv_sf) : 0.0f;
            uint16_t pk = quant_f32x2_to_e4m3x2(a, b);
            if (q_data != nullptr) {
                q_data[base + k] = (uint8_t)(pk & 0xffu);
                if (k + 1 < count) q_data[base + k + 1] = (uint8_t)((pk >> 8) & 0xffu);
            }
            float qa, qb;
            dequant_e4m3x2_to_f32x2(pk, dec_sf, qa, qb);
            m_f32[base + k] = mc[k] + fminf(fmaxf(eco_gain * (wt[k] - qa), -2.0f), 2.0f);
            w_bf16[base + k] = __float2bfloat16(qa);
            if (k + 1 < count) {
                m_f32[base + k + 1] = mc[k + 1] + fminf(fmaxf(eco_gain * (wt[k + 1] - qb), -2.0f), 2.0f);
                w_bf16[base + k + 1] = __float2bfloat16(qb);
            }
        }
    } else {
        // NVFP4 (E2M1 + UE4M3 scale) + ECO!
        float inv_sf = 0.0f;
        uint8_t sc_code = encode_ue4m3(fmaxf(amax / 6.0f, 1e-12f), inv_sf);
        // Decode exact UE4M3 scale back to FP32
        uint16_t h_e4 = (uint16_t)(sc_code & 0x7fu);
        uint32_t bf2_s;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2_s) : "h"(h_e4));
        float dec_sf, dummy_s;
        bf16x2_to_f32x2(bf2_s, dec_sf, dummy_s);
        if (q_scale != nullptr) q_scale[blk] = sc_code;

        for (int k = 0; k < count; k += 2) {
            float a = wt[k] * inv_sf;
            float b = (k + 1 < count) ? (wt[k + 1] * inv_sf) : 0.0f;
            uint8_t pk = quant_f32x2_to_e2m1x2(a, b);
            if (q_data != nullptr) q_data[(base + k) >> 1] = pk;
            float qa = decode_e2m1_nibble(pk & 0xfu) * dec_sf;
            float qb = decode_e2m1_nibble((pk >> 4) & 0xfu) * dec_sf;
            m_f32[base + k] = mc[k] + fminf(fmaxf(eco_gain * (wt[k] - qa), -2.0f), 2.0f);
            w_bf16[base + k] = __float2bfloat16(qa);
            if (k + 1 < count) {
                m_f32[base + k + 1] = mc[k + 1] + fminf(fmaxf(eco_gain * (wt[k + 1] - qb), -2.0f), 2.0f);
                w_bf16[base + k + 1] = __float2bfloat16(qb);
            }
        }
    }
}

// ---------------- 4. Q-SOAP Eigenbasis Variance Normalization + Weight-Space LaProp-ECO Update ----------------
// Step A: Update eigenbasis second moment v_rot and normalize g_rot BEFORE momentum (LaProp!)
extern "C" __global__ void mt_q_soap_inner_step(
    const float* __restrict__ g_rot,            // [M, N] = Q_L^T @ G @ Q_R
    float* __restrict__ v_rot,                  // [M, N]
    float* __restrict__ g_norm_out,             // [M, N]
    int64_t N, float beta2, float eps, float bc2
) {
    int64_t idx = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int64_t i = idx + k;
        if (i >= N) return;
        float g = g_rot[i];
        float v = beta2 * v_rot[i] + (1.0f - beta2) * (g * g);
        v_rot[i] = v;
        g_norm_out[i] = g / (sqrtf(v / bc2) + eps);
    }
}

// Step B: Weight-space LaProp momentum (invariant to Q_L/Q_R sign flips!) + ECO quantized master update (0 extra eco_err buffer!)
extern "C" __global__ void mt_apply_update_eco(
    __nv_bfloat16* __restrict__ w_bf16,         // [N]
    const float* __restrict__ g_precond_f32,    // [N] = Q_L @ g_norm @ Q_R^T
    float* __restrict__ m_f32,                  // [N] weight-space LaProp momentum + ECO carrier
    uint8_t* __restrict__ q_data,               // optional FP8/FP4 packed master
    uint8_t* __restrict__ q_scale,              // optional block scales (per 16 elems)
    int64_t N, float lr, float beta1, float wd, float bc1, float eco_alpha, int master_mode
) {
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base >= N) return;

    __shared__ float s_wtgt[256 * 16];
    __shared__ float s_mcur[256 * 16];
    float* wt = s_wtgt + threadIdx.x * 16;
    float* mc = s_mcur + threadIdx.x * 16;
    int count = (int)((base + 16 <= N) ? 16 : (N - base));
    float amax = 0.0f;
    float inv_bc1 = 1.0f / bc1;
    float eco_gain = -(eco_alpha * (1.0f - beta1) / fmaxf(lr, 1e-6f));

    for (int k = 0; k < count; ++k) {
        int64_t idx = base + k;
        float m = beta1 * m_f32[idx] + (1.0f - beta1) * g_precond_f32[idx];
        mc[k] = m;
        float w_cur = __bfloat162float(w_bf16[idx]);
        float w_t = w_cur * (1.0f - lr * wd) - lr * (m * inv_bc1);
        wt[k] = w_t;
        amax = fmaxf(amax, fabsf(w_t));
    }

    if (master_mode == 0) {
        for (int k = 0; k < count; ++k) {
            int64_t idx = base + k;
            __nv_bfloat16 bf = __float2bfloat16(wt[k]);
            float wq = __bfloat162float(bf);
            m_f32[idx] = mc[k] + fminf(fmaxf(eco_gain * (wt[k] - wq), -2.0f), 2.0f);
            w_bf16[idx] = bf;
        }
    } else if (master_mode == 1) {
        float inv_sf = 0.0f;
        uint8_t sc_code = encode_ue8m0_rp(fmaxf(amax / 448.0f, 1e-30f), inv_sf);
        float dec_sf = decode_ue8m0(sc_code);
        if (q_scale != nullptr) q_scale[blk] = sc_code;
        for (int k = 0; k < count; k += 2) {
            float a = wt[k] * inv_sf;
            float b = (k + 1 < count) ? (wt[k + 1] * inv_sf) : 0.0f;
            uint16_t pk = quant_f32x2_to_e4m3x2(a, b);
            if (q_data != nullptr) {
                q_data[base + k] = (uint8_t)(pk & 0xffu);
                if (k + 1 < count) q_data[base + k + 1] = (uint8_t)((pk >> 8) & 0xffu);
            }
            float qa, qb;
            dequant_e4m3x2_to_f32x2(pk, dec_sf, qa, qb);
            m_f32[base + k] = mc[k] + fminf(fmaxf(eco_gain * (wt[k] - qa), -2.0f), 2.0f);
            w_bf16[base + k] = __float2bfloat16(qa);
            if (k + 1 < count) {
                m_f32[base + k + 1] = mc[k + 1] + fminf(fmaxf(eco_gain * (wt[k + 1] - qb), -2.0f), 2.0f);
                w_bf16[base + k + 1] = __float2bfloat16(qb);
            }
        }
    } else {
        float inv_sf = 0.0f;
        uint8_t sc_code = encode_ue4m3(fmaxf(amax / 6.0f, 1e-12f), inv_sf);
        uint16_t h_e4 = (uint16_t)(sc_code & 0x7fu);
        uint32_t bf2_s;
        asm("cvt.rn.bf16x2.e4m3x2 %0, %1;" : "=r"(bf2_s) : "h"(h_e4));
        float dec_sf, dummy_s;
        bf16x2_to_f32x2(bf2_s, dec_sf, dummy_s);
        if (q_scale != nullptr) q_scale[blk] = sc_code;
        for (int k = 0; k < count; k += 2) {
            float a = wt[k] * inv_sf;
            float b = (k + 1 < count) ? (wt[k + 1] * inv_sf) : 0.0f;
            uint8_t pk = quant_f32x2_to_e2m1x2(a, b);
            if (q_data != nullptr) q_data[(base + k) >> 1] = pk;
            float qa = decode_e2m1_nibble(pk & 0xfu) * dec_sf;
            float qb = decode_e2m1_nibble((pk >> 4) & 0xfu) * dec_sf;
            m_f32[base + k] = mc[k] + fminf(fmaxf(eco_gain * (wt[k] - qa), -2.0f), 2.0f);
            w_bf16[base + k] = __float2bfloat16(qa);
            if (k + 1 < count) {
                m_f32[base + k + 1] = mc[k + 1] + fminf(fmaxf(eco_gain * (wt[k + 1] - qb), -2.0f), 2.0f);
                w_bf16[base + k + 1] = __float2bfloat16(qb);
            }
        }
    }
}
