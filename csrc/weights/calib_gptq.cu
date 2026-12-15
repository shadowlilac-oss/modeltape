// SM121A (Blackwell GB10) Calibration & Block-128 GPTQ/LDLQ Kernels (WMSE col_sq + Gram H + GPTQ).
// Zero spills, pure csrc/common/*.cuh primitives via weights_common.cuh.

#include "weights_common.cuh"

extern "C" __global__ void mt_wq_accum_col_sq_bf16(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ row_weights,
    float* __restrict__ d_col,
    int64_t rows, int64_t K, float scale
) {
    int64_t c4 = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (c4 >= K) return;
    if (c4 + 4 <= K) {
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
            float rw = (row_weights != nullptr) ? row_weights[r] : 1.0f;
            const __nv_bfloat16* rp = x + r * K + c4;
            float x0 = __bfloat162float(rp[0]);
            float x1 = __bfloat162float(rp[1]);
            float x2 = __bfloat162float(rp[2]);
            float x3 = __bfloat162float(rp[3]);
            a0 = __fmaf_rn(rw, x0 * x0, a0);
            a1 = __fmaf_rn(rw, x1 * x1, a1);
            a2 = __fmaf_rn(rw, x2 * x2, a2);
            a3 = __fmaf_rn(rw, x3 * x3, a3);
        }
        if (((uintptr_t)(d_col + c4) & 15u) == 0u) {
            red_global_add_f32x4(d_col + c4, a0 * scale, a1 * scale, a2 * scale, a3 * scale);
        } else {
            atomicAdd(d_col + c4 + 0, a0 * scale);
            atomicAdd(d_col + c4 + 1, a1 * scale);
            atomicAdd(d_col + c4 + 2, a2 * scale);
            atomicAdd(d_col + c4 + 3, a3 * scale);
        }
    } else {
        for (int64_t c = c4; c < K; ++c) {
            float acc = 0.0f;
            for (int64_t r = blockIdx.y; r < rows; r += gridDim.y) {
                float rw = (row_weights != nullptr) ? row_weights[r] : 1.0f;
                float xv = __bfloat162float(x[r * K + c]);
                acc = __fmaf_rn(rw, xv * xv, acc);
            }
            atomicAdd(d_col + c, acc * scale);
        }
    }
}

extern "C" __global__ void mt_wq_accum_gram_bf16(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ H,
    int64_t rows, int64_t K, float scale
) {
    __shared__ float sa[16][17];
    __shared__ float sb[16][17];
    int64_t tiles_k = (K + 15) / 16;
    int64_t tid = (int64_t)blockIdx.x;
    int64_t bi = tid / tiles_k;
    int64_t bj = tid - bi * tiles_k;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int64_t ci = bi * 16 + ty;
    int64_t cj = bj * 16 + tx;
    float acc = 0.0f;
    for (int64_t r0 = 0; r0 < rows; r0 += 16) {
        int64_t ra = r0 + tx;
        int64_t rb = r0 + ty;
        sa[ty][tx] = (ra < rows && ci < K) ? __bfloat162float(x[ra * K + ci]) : 0.0f;
        sb[ty][tx] = (rb < rows && cj < K) ? __bfloat162float(x[rb * K + cj]) : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = __fmaf_rn(sa[ty][k], sb[k][tx], acc);
        }
        __syncthreads();
    }
    if (ci < K && cj < K) {
        H[ci * K + cj] += acc * scale;
    }
}

// Block-128 GPTQ/LDLQ micro-block (16-elem) NVFP4 ScaleSweep + in-block Cholesky error propagation
extern "C" __global__ void mt_wq_gptq_block_quant_nvfp4(
    float* __restrict__ W_f32,
    const float* __restrict__ H_inv,
    float* __restrict__ E_block,
    uint8_t* __restrict__ q_data,
    uint8_t* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ dst_bf16_shadow,
    int64_t M, int64_t K, int64_t b0, int64_t b_len,
    float tensor_scale, float inv_tensor_scale,
    int sweep_lo, int sweep_hi
) {
    int64_t r = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= M) return;

    int64_t k_blks = K / 16;
    float* w_row = W_f32 + r * K;
    float* e_row = E_block + r * b_len;

    for (int64_t g = 0; g < b_len; g += 16) {
        int64_t col = b0 + g;
        int64_t blk = r * k_blks + (col / 16);

        float v0  = w_row[col + 0],  v1  = w_row[col + 1];
        float v2  = w_row[col + 2],  v3  = w_row[col + 3];
        float v4  = w_row[col + 4],  v5  = w_row[col + 5];
        float v6  = w_row[col + 6],  v7  = w_row[col + 7];
        float v8  = w_row[col + 8],  v9  = w_row[col + 9];
        float v10 = w_row[col + 10], v11 = w_row[col + 11];
        float v12 = w_row[col + 12], v13 = w_row[col + 13];
        float v14 = w_row[col + 14], v15 = w_row[col + 15];

        float amax = wq_amax16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
        int best_c = 0;
        uint64_t best_pk = 0ull;
        float sc_best = 0.0f;

        if (amax > 0.0f) {
            float dummy_inv = 0.0f;
            int c0 = (int)encode_ue4m3((amax * inv_tensor_scale) * (1.0f / 6.0f), dummy_inv);
            c0 = min(126, max(1, c0));
            int c_lo = max(1, c0 + sweep_lo);
            int c_hi = min(126, c0 + sweep_hi);
            float best_err = 3.402823466e38f;
            best_c = c0;
            for (int c = c_lo; c <= c_hi; ++c) {
                float sc = ptx_decode_ue4m3((uint8_t)c) * tensor_scale;
                float inv_s = ptx_rcp_f32(sc);
                float err = 0.0f;
                uint64_t pk = 0ull;
                pk |= (uint64_t)wq_eval_e2m1_pair(v0,  v1,  sc, inv_s, nullptr, 0, 0, err) << 0;
                pk |= (uint64_t)wq_eval_e2m1_pair(v2,  v3,  sc, inv_s, nullptr, 0, 0, err) << 8;
                pk |= (uint64_t)wq_eval_e2m1_pair(v4,  v5,  sc, inv_s, nullptr, 0, 0, err) << 16;
                pk |= (uint64_t)wq_eval_e2m1_pair(v6,  v7,  sc, inv_s, nullptr, 0, 0, err) << 24;
                pk |= (uint64_t)wq_eval_e2m1_pair(v8,  v9,  sc, inv_s, nullptr, 0, 0, err) << 32;
                pk |= (uint64_t)wq_eval_e2m1_pair(v10, v11, sc, inv_s, nullptr, 0, 0, err) << 40;
                pk |= (uint64_t)wq_eval_e2m1_pair(v12, v13, sc, inv_s, nullptr, 0, 0, err) << 48;
                pk |= (uint64_t)wq_eval_e2m1_pair(v14, v15, sc, inv_s, nullptr, 0, 0, err) << 56;
                if (err < best_err) {
                    best_err = err;
                    best_c = c;
                    best_pk = pk;
                }
            }
            sc_best = ptx_decode_ue4m3((uint8_t)best_c) * tensor_scale;
        }

        q_scale[blk] = (uint8_t)best_c;
        st_global_64_safe(q_data + blk * 8, best_pk);
        if (dst_bf16_shadow != nullptr) {
            wq_store_e2m1_bf16_shadow(dst_bf16_shadow, r * K + col, M * K, best_pk, sc_best);
        }

        float d0, d1;
        auto store_err = [&](int k0, int k1, float a, float b, uint8_t byte_q) {
            ptx_dequant_e2m1x2(byte_q, sc_best, d0, d1);
            float diag0 = H_inv[(col + k0) * K + (col + k0)];
            float diag1 = H_inv[(col + k1) * K + (col + k1)];
            e_row[g + k0] = (diag0 > 0.0f) ? ((a - d0) * ptx_rcp_f32(diag0)) : 0.0f;
            e_row[g + k1] = (diag1 > 0.0f) ? ((b - d1) * ptx_rcp_f32(diag1)) : 0.0f;
        };
        store_err(0,  1,  v0,  v1,  (uint8_t)(best_pk >> 0));
        store_err(2,  3,  v2,  v3,  (uint8_t)(best_pk >> 8));
        store_err(4,  5,  v4,  v5,  (uint8_t)(best_pk >> 16));
        store_err(6,  7,  v6,  v7,  (uint8_t)(best_pk >> 24));
        store_err(8,  9,  v8,  v9,  (uint8_t)(best_pk >> 32));
        store_err(10, 11, v10, v11, (uint8_t)(best_pk >> 40));
        store_err(12, 13, v12, v13, (uint8_t)(best_pk >> 48));
        store_err(14, 15, v14, v15, (uint8_t)(best_pk >> 56));

        for (int64_t j = g + 16; j < b_len; ++j) {
            float delta = 0.0f;
            int64_t cj = b0 + j;
            for (int64_t k = 0; k < 16; ++k) {
                delta = __fmaf_rn(e_row[g + k], H_inv[(col + k) * K + cj], delta);
            }
            w_row[cj] -= delta;
        }
    }
}

extern "C" __global__ void mt_wq_gptq_trailing_update(
    float* __restrict__ W_f32,
    const float* __restrict__ E_block,
    const float* __restrict__ H_inv,
    int64_t M, int64_t K, int64_t b0, int64_t b_len
) {
    __shared__ float se[16][17];
    __shared__ float sh[16][17];
    int64_t c_start = b0 + b_len;
    int64_t c_rem = K - c_start;
    if (c_rem <= 0) return;
    int64_t tiles_c = (c_rem + 15) / 16;
    int64_t tid = (int64_t)blockIdx.x;
    int64_t br = tid / tiles_c;
    int64_t bc = tid - br * tiles_c;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int64_t r = br * 16 + ty;
    int64_t c = c_start + bc * 16 + tx;
    float acc = 0.0f;
    for (int64_t k0 = 0; k0 < b_len; k0 += 16) {
        se[ty][tx] = (r < M && (k0 + tx) < b_len) ? E_block[r * b_len + k0 + tx] : 0.0f;
        sh[ty][tx] = ((k0 + ty) < b_len && c < K) ? H_inv[(b0 + k0 + ty) * K + c] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            acc = __fmaf_rn(se[ty][k], sh[k][tx], acc);
        }
        __syncthreads();
    }
    if (r < M && c < K) {
        W_f32[r * K + c] -= acc;
    }
}
