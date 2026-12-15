// SM121A O(1)-VRAM Causal Sparse Attention Indexer (DeepSeek-V4 DSA / Qwen 4 QSA).
// Computes score(t, j) = sum_h w_head[t, h] * relu(dot(q[t, h], k[j, h])) and selects exact top_k
// causal indices j <= t within the same ragged document without materializing [T, T] scores.
// Strictly 0 register spills across arbitrary T, H_idx, D_idx, and top_k <= 4096.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"
#include "common/reduce.cuh"

// Grid: (T,), Block: (256,) (8 warps)
// Dynamic SMEM: (H_q * D_idx + top_k) * sizeof(float) + top_k * sizeof(int32_t)
extern "C" __global__ void mt_sparse_index_fwd(
    const __nv_bfloat16* __restrict__ Q,        // [T, H_q, D_idx]
    const __nv_bfloat16* __restrict__ K,        // [T, H_k, D_idx] (H_k == H_q or H_k == 1)
    const __nv_bfloat16* __restrict__ w_head,   // optional [T, H_q] (nullable -> 1.0)
    const int32_t* __restrict__ cu_seqlens,     // optional [n_docs + 1]
    int32_t* __restrict__ out_indices,          // [T, top_k]
    int T, int H_q, int H_k, int D_idx, int top_k, int use_relu, int n_docs
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    // Resolve ragged doc start
    int doc_start = 0;
    if (cu_seqlens != nullptr && n_docs > 0) {
        int lo = 0, hi = n_docs - 1;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (cu_seqlens[mid + 1] <= t) lo = mid + 1;
            else hi = mid;
        }
        doc_start = cu_seqlens[lo];
    }

    int avail = t - doc_start + 1;
    int32_t* dst = out_indices + (int64_t)t * top_k;

    // Fast path: fewer causal tokens available than top_k -> take all valid causal tokens directly!
    if (avail <= top_k) {
        for (int k = tid; k < top_k; k += blockDim.x) {
            dst[k] = (k < avail) ? (doc_start + k) : -1;
        }
        return;
    }

    extern __shared__ float smem[];
    float* s_q   = smem;                           // [H_q * D_idx]
    float* s_val = s_q + H_q * D_idx;              // [top_k]
    int32_t* s_idx = reinterpret_cast<int32_t*>(s_val + top_k); // [top_k]

    const __nv_bfloat16* qt = Q + (int64_t)t * H_q * D_idx;
    for (int i = tid; i < H_q * D_idx; i += blockDim.x) {
        s_q[i] = __bfloat162float(qt[i]);
    }
    for (int k = tid; k < top_k; k += blockDim.x) {
        s_val[k] = -1e38f;
        s_idx[k] = -1;
    }

    __shared__ float s_cand_val[8];
    __shared__ int32_t s_cand_idx[8];
    __shared__ float s_min_val;
    __shared__ int32_t s_min_pos;
    if (tid == 0) {
        s_min_val = -1e38f;
        s_min_pos = 0;
    }
    __syncthreads();

    // Stream keys j in batches of 8 warps
    for (int j_base = doc_start; j_base <= t; j_base += 8) {
        int j = j_base + wid;
        float score = -1e38f;
        if (j <= t) {
            float total = 0.0f;
            for (int h = 0; h < H_q; ++h) {
                int hk = (H_k == 1) ? 0 : h;
                const __nv_bfloat16* kj = K + ((int64_t)j * H_k + hk) * D_idx;
                const float* qh = s_q + h * D_idx;
                float dot = 0.0f;
                for (int d = lane; d < D_idx; d += 32) {
                    dot = __fmaf_rn(qh[d], __bfloat162float(kj[d]), dot);
                }
                dot = warp_reduce_sum(dot);
                if (lane == 0) {
                    float act = use_relu ? fmaxf(dot, 0.0f) : dot;
                    float wh = (w_head != nullptr) ? __bfloat162float(w_head[(int64_t)t * H_q + h]) : 1.0f;
                    total = __fmaf_rn(wh, act, total);
                }
            }
            if (lane == 0) score = total;
        }
        if (lane == 0) {
            s_cand_val[wid] = score;
            s_cand_idx[wid] = (j <= t) ? j : -1;
        }
        __syncthreads();

        // Check if any of the 8 candidates beats the current threshold s_min_val
        for (int c = 0; c < 8; ++c) {
            int cj = s_cand_idx[c];
            float cv = s_cand_val[c];
            if (cj >= 0 && cv > s_min_val) {
                if (tid == 0) {
                    s_val[s_min_pos] = cv;
                    s_idx[s_min_pos] = cj;
                }
                __syncthreads();
                // Parallel 256-thread argmin over s_val[0..top_k-1] to refresh (s_min_val, s_min_pos)
                float my_v = 1e38f;
                int my_p = 0;
                for (int k = tid; k < top_k; k += blockDim.x) {
                    float vk = s_val[k];
                    if (vk < my_v) { my_v = vk; my_p = k; }
                }
                // Warp argmin
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_xor_sync(0xffffffffu, my_v, off);
                    int op = __shfl_xor_sync(0xffffffffu, my_p, off);
                    if (ov < my_v || (ov == my_v && op < my_p)) { my_v = ov; my_p = op; }
                }
                __shared__ float sw_v[8];
                __shared__ int sw_p[8];
                if (lane == 0) { sw_v[wid] = my_v; sw_p[wid] = my_p; }
                __syncthreads();
                if (tid == 0) {
                    float gv = 1e38f;
                    int gp = 0;
                    for (int w = 0; w < 8; ++w) {
                        if (sw_v[w] < gv || (sw_v[w] == gv && sw_p[w] < gp)) {
                            gv = sw_v[w];
                            gp = sw_p[w];
                        }
                    }
                    s_min_val = gv;
                    s_min_pos = gp;
                }
                __syncthreads();
            }
        }
    }

    for (int k = tid; k < top_k; k += blockDim.x) {
        dst[k] = s_idx[k];
    }
}
