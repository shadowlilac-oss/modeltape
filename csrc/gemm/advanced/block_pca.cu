 // SM121A (Blackwell GB10) On-GPU 8x8 Block-PCA Orthogonal Rotation (`nvfp4_pca`).
 // Computes per-8-channel covariance C_b = (1/M) X_b^T X_b, runs exact 12-sweep cyclic
 // symmetric Jacobi eigendecomposition to obtain orthogonal Q [K/8, 8, 8] sorted by descending
 // eigenvalue, and rotates X' = X Q, W' = W Q so (X Q)(W Q)^T == X W^T while concentrating
 // activation energy into the top-2 pairs (drastically reducing 4:8 sparse pruning error!).
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

 // Compute 8x8 covariance + Jacobi eigendecomposition for every 8-channel block b in [0, K/8).
 // Grid: (K / 8,), Block: (256,)
extern "C" __global__ void mt_block_pca_fit_8x8(
    const __nv_bfloat16* __restrict__ X,
    float* __restrict__ Q_out,
    int M, int K
) {
    int blk = blockIdx.x;
    int col0 = blk * 8;
    if (col0 + 8 > K) return;
    int tid = threadIdx.x;

     // 36 unique upper-triangle entries of symmetric 8x8 covariance matrix
    __shared__ float s_cov[8][8];
    __shared__ float s_q[8][8];

    float loc[36];
    #pragma unroll
    for (int p = 0; p < 36; ++p) loc[p] = 0.0f;

    for (int m = tid; m < M; m += 256) {
        const __nv_bfloat16* row = X + static_cast<int64_t>(m) * K + col0;
        float v[8];
        if ((reinterpret_cast<uintptr_t>(row) & 15u) == 0u) {
            u32x4 ld = ld_global_128_ef(row);
            bf16x2_to_f32x2(ld.x0, v[0], v[1]);
            bf16x2_to_f32x2(ld.x1, v[2], v[3]);
            bf16x2_to_f32x2(ld.x2, v[4], v[5]);
            bf16x2_to_f32x2(ld.x3, v[6], v[7]);
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) v[i] = __bfloat162float(row[i]);
        }
        int idx = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            #pragma unroll
            for (int j = i; j < 8; ++j) {
                loc[idx] = __fmaf_rn(v[i], v[j], loc[idx]);
                ++idx;
            }
        }
    }

     // Single-barrier 8-warp shared-memory reduction across all 36 unique upper-triangle entries!
    __shared__ float s_w36[8][36];
    int wid = tid >> 5;
    int lane = tid & 31;
    #pragma unroll
    for (int p = 0; p < 36; ++p) {
        float ws = warp_reduce_sum(loc[p]);
        if (lane == 0) s_w36[wid][p] = ws;
    }
    __syncthreads();

    float inv_m = (M > 0) ? (1.0f / static_cast<float>(M)) : 1.0f;
    if (tid < 36) {
        float tot = s_w36[0][tid] + s_w36[1][tid] + s_w36[2][tid] + s_w36[3][tid]
                  + s_w36[4][tid] + s_w36[5][tid] + s_w36[6][tid] + s_w36[7][tid];
         // Map flat upper-triangle index tid -> (i, j)
        int ii = 0, rem = tid;
        while (rem >= 8 - ii) {
            rem -= (8 - ii);
            ++ii;
        }
        int jj = ii + rem;
        s_cov[ii][jj] = tot * inv_m;
        s_cov[jj][ii] = tot * inv_m;
    }
    __syncthreads();

    if (tid == 0) {
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 8; ++j)
                s_q[i][j] = (i == j) ? 1.0f : 0.0f;

         // 12-sweep cyclic Jacobi eigendecomposition (converges to machine precision for 8x8)
        for (int sw = 0; sw < 12; ++sw) {
            for (int p = 0; p < 7; ++p) {
                for (int q = p + 1; q < 8; ++q) {
                    float apq = s_cov[p][q];
                    if (fabsf(apq) < 1e-12f) continue;
                    float app = s_cov[p][p];
                    float aqq = s_cov[q][q];
                    float tau = (aqq - app) / (2.0f * apq);
                    float t = (tau >= 0.0f)
                        ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                        : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
                    float c = rsqrtf(1.0f + t * t);
                    float s = t * c;
                    for (int k = 0; k < 8; ++k) {
                        if (k != p && k != q) {
                            float akp = s_cov[k][p];
                            float akq = s_cov[k][q];
                            s_cov[k][p] = s_cov[p][k] = c * akp - s * akq;
                            s_cov[k][q] = s_cov[q][k] = s * akp + c * akq;
                        }
                    }
                    s_cov[p][p] = c * c * app - 2.0f * s * c * apq + s * s * aqq;
                    s_cov[q][q] = s * s * app + 2.0f * s * c * apq + c * c * aqq;
                    s_cov[p][q] = s_cov[q][p] = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        float vkp = s_q[k][p];
                        float vkq = s_q[k][q];
                        s_q[k][p] = c * vkp - s * vkq;
                        s_q[k][q] = s * vkp + c * vkq;
                    }
                }
            }
        }

         // Sort columns of Q by descending eigenvalue so pair 0=(0,1) & pair 1=(2,3) hold max energy!
        int order[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        float evals[8];
        for (int i = 0; i < 8; ++i) evals[i] = s_cov[i][i];
        for (int i = 0; i < 7; ++i) {
            int best = i;
            for (int j = i + 1; j < 8; ++j) {
                if (evals[order[j]] > evals[order[best]]) best = j;
            }
            int tmp = order[i];
            order[i] = order[best];
            order[best] = tmp;
        }
        float* qdst = Q_out + static_cast<int64_t>(blk) * 64;
        for (int r = 0; r < 8; ++r) {
            for (int c = 0; c < 8; ++c) {
                qdst[r * 8 + c] = s_q[r][order[c]];
            }
        }
    }
}

 // Apply 8x8 block orthogonal rotation Y[row, 8*b : 8*b+8] = X[row, 8*b : 8*b+8] @ Q[b]
 // (exact identity copy for any trailing K % 8 columns; 1 thread per 8-elem block).
 // Grid: (cdiv(R * cdiv(K, 8), 256),), Block: (256,)
extern "C" __global__ void mt_block_pca_rotate_bf16(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ Q,
    __nv_bfloat16* __restrict__ dst,
    int R, int K
) {
    int n_blk = (K + 7) >> 3;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t total = static_cast<int64_t>(R) * n_blk;
    if (tid >= total) return;

    int row = static_cast<int>(tid / n_blk);
    int b = static_cast<int>(tid - static_cast<int64_t>(row) * n_blk);
    int col0 = b * 8;
    const __nv_bfloat16* rp = src + static_cast<int64_t>(row) * K + col0;
    __nv_bfloat16* wp = dst + static_cast<int64_t>(row) * K + col0;

    if (col0 + 8 > K) {
        for (int c = 0; col0 + c < K; ++c) wp[c] = rp[c];
        return;
    }

    float x[8];
    if ((reinterpret_cast<uintptr_t>(rp) & 15u) == 0u) {
        u32x4 ld = ld_global_128_ef(rp);
        bf16x2_to_f32x2(ld.x0, x[0], x[1]);
        bf16x2_to_f32x2(ld.x1, x[2], x[3]);
        bf16x2_to_f32x2(ld.x2, x[4], x[5]);
        bf16x2_to_f32x2(ld.x3, x[6], x[7]);
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = __bfloat162float(rp[i]);
    }

    const float* qb = Q + static_cast<int64_t>(b) * 64;
    float y[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        float acc = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc = __fmaf_rn(x[r], qb[r * 8 + c], acc);
        y[c] = acc;
    }

    u32x4 out;
    out.x0 = f32x2_to_bf16x2(y[0], y[1]);
    out.x1 = f32x2_to_bf16x2(y[2], y[3]);
    out.x2 = f32x2_to_bf16x2(y[4], y[5]);
    out.x3 = f32x2_to_bf16x2(y[6], y[7]);
    st_global_128_safe(wp, out);
}
