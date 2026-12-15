// SM121A Fused Top-K Mixture-of-Experts (Router + SwiGLU/GeGLU Experts, Fwd + Exact Bwd, 0 spills).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"
#include "common/reduce.cuh"

// ---------------- 1. Top-K Softmax Router Forward ----------------
// Grid: (T,), Block: (256,)
extern "C" __global__ void mt_moe_router_fwd(
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const __nv_bfloat16* __restrict__ w_router, // [E, D]
    int32_t* __restrict__ topk_idx,             // [T, K]
    float* __restrict__ topk_w,                 // [T, K]
    float* __restrict__ probs_out,              // [T, E] (saved for exact router bwd)
    int T, int D, int E, int K, int norm_topk
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    extern __shared__ float smem[];
    float* s_x = smem;        // [D]
    float* s_logits = s_x + D;// [E]

    for (int d = tid; d < D; d += blockDim.x) s_x[d] = __bfloat162float(x[(int64_t)t * D + d]);
    __syncthreads();

    // 8 warps compute E expert logits in parallel
    for (int e = wid; e < E; e += 8) {
        const __nv_bfloat16* we = w_router + (int64_t)e * D;
        float dot = 0.0f;
        for (int d = lane; d < D; d += 32) {
            dot = __fmaf_rn(s_x[d], __bfloat162float(we[d]), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) s_logits[e] = dot;
    }
    __syncthreads();

    if (tid == 0) {
        float mx = -1e38f;
        for (int e = 0; e < E; ++e) mx = fmaxf(mx, s_logits[e]);
        float sm = 0.0f;
        for (int e = 0; e < E; ++e) {
            float p = expf(s_logits[e] - mx);
            s_logits[e] = p;
            sm += p;
        }
        float inv_sm = 1.0f / fmaxf(sm, 1e-20f);
        for (int e = 0; e < E; ++e) {
            float p = s_logits[e] * inv_sm;
            s_logits[e] = p;
            probs_out[(int64_t)t * E + e] = p;
        }

        // Exact Top-K selection (K <= 16)
        float sum_k = 0.0f;
        for (int k = 0; k < K; ++k) {
            int best_e = 0;
            float best_p = -1.0f;
            for (int e = 0; e < E; ++e) {
                float p = s_logits[e];
                if (p > best_p) {
                    best_p = p;
                    best_e = e;
                }
            }
            topk_idx[(int64_t)t * K + k] = best_e;
            topk_w[(int64_t)t * K + k] = best_p;
            s_logits[best_e] = -2.0f; // mark selected
            sum_k += best_p;
        }
        if (norm_topk && sum_k > 1e-20f) {
            float inv_k = 1.0f / sum_k;
            for (int k = 0; k < K; ++k) topk_w[(int64_t)t * K + k] *= inv_k;
        }
    }
}

// ---------------- 2. Fused Expert MLP Forward (1 CTA per active (t, k_slot)) ----------------
// Grid: (T * K,), Block: (256,)
extern "C" __global__ void mt_moe_expert_fwd(
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const int32_t* __restrict__ topk_idx,       // [T, K]
    const float* __restrict__ topk_w,           // [T, K]
    const __nv_bfloat16* __restrict__ w_gate,   // [E, H_e, D]
    const __nv_bfloat16* __restrict__ w_up,     // [E, H_e, D]
    const __nv_bfloat16* __restrict__ w_down,   // [E, D, H_e]
    float* __restrict__ out_f32,                // [T, D] (zeroed before launch)
    int T, int D, int H_e, int K, int is_gelu
) {
    int slot = blockIdx.x;
    if (slot >= T * K) return;
    int t = slot / K;
    int e = topk_idx[slot];
    float rw = topk_w[slot];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    extern __shared__ float smem[];
    float* s_x = smem;        // [D]
    float* s_h = s_x + D;     // [H_e]

    const __nv_bfloat16* xt = x + (int64_t)t * D;
    for (int d = tid; d < D; d += blockDim.x) s_x[d] = __bfloat162float(xt[d]);
    __syncthreads();

    const __nv_bfloat16* wg = w_gate + (int64_t)e * H_e * D;
    const __nv_bfloat16* wu = w_up   + (int64_t)e * H_e * D;
    for (int h = wid; h < H_e; h += 8) {
        const __nv_bfloat16* wgh = wg + (int64_t)h * D;
        const __nv_bfloat16* wuh = wu + (int64_t)h * D;
        float g_dot = 0.0f, u_dot = 0.0f;
        for (int d = lane; d < D; d += 32) {
            float xv = s_x[d];
            g_dot = __fmaf_rn(xv, __bfloat162float(wgh[d]), g_dot);
            u_dot = __fmaf_rn(xv, __bfloat162float(wuh[d]), u_dot);
        }
        g_dot = warp_reduce_sum(g_dot);
        u_dot = warp_reduce_sum(u_dot);
        if (lane == 0) {
            float act = is_gelu ? fast_gelu_f32(g_dot) : fast_silu_f32(g_dot);
            s_h[h] = act * u_dot;
        }
    }
    __syncthreads();

    const __nv_bfloat16* wd = w_down + (int64_t)e * D * H_e;
    float* dst = out_f32 + (int64_t)t * D;
    for (int d = wid; d < D; d += 8) {
        const __nv_bfloat16* wdd = wd + (int64_t)d * H_e;
        float y_dot = 0.0f;
        for (int h = lane; h < H_e; h += 32) {
            y_dot = __fmaf_rn(s_h[h], __bfloat162float(wdd[h]), y_dot);
        }
        y_dot = warp_reduce_sum(y_dot);
        if (lane == 0) atomicAdd(&dst[d], rw * y_dot);
    }
}

// ---------------- 3. Exact Expert MLP Backward (1 CTA per active (t, k_slot)) ----------------
// Grid: (T * K,), Block: (256,)
extern "C" __global__ void mt_moe_expert_bwd(
    const __nv_bfloat16* __restrict__ dy,       // [T, D]
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const int32_t* __restrict__ topk_idx,       // [T, K]
    const float* __restrict__ topk_w,           // [T, K]
    const __nv_bfloat16* __restrict__ w_gate,   // [E, H_e, D]
    const __nv_bfloat16* __restrict__ w_up,     // [E, H_e, D]
    const __nv_bfloat16* __restrict__ w_down,   // [E, D, H_e]
    float* __restrict__ dx_f32,                 // [T, D] (zeroed)
    float* __restrict__ dw_gate_f32,            // [E, H_e, D] (zeroed)
    float* __restrict__ dw_up_f32,              // [E, H_e, D] (zeroed)
    float* __restrict__ dw_down_f32,            // [E, D, H_e] (zeroed)
    float* __restrict__ d_topk_w,               // [T, K]
    int T, int D, int H_e, int K, int is_gelu
) {
    int slot = blockIdx.x;
    if (slot >= T * K) return;
    int t = slot / K;
    int e = topk_idx[slot];
    float rw = topk_w[slot];

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    extern __shared__ float smem[];
    float* s_x  = smem;             // [D]
    float* s_dy = s_x + D;          // [D]
    float* s_g  = s_dy + D;         // [H_e]
    float* s_u  = s_g + H_e;        // [H_e]
    float* s_h  = s_u + H_e;        // [H_e]
    float* s_dh = s_h + H_e;        // [H_e]

    for (int d = tid; d < D; d += blockDim.x) {
        s_x[d]  = __bfloat162float(x[(int64_t)t * D + d]);
        s_dy[d] = __bfloat162float(dy[(int64_t)t * D + d]);
    }
    for (int h = tid; h < H_e; h += blockDim.x) s_dh[h] = 0.0f;
    __syncthreads();

    const __nv_bfloat16* wg = w_gate + (int64_t)e * H_e * D;
    const __nv_bfloat16* wu = w_up   + (int64_t)e * H_e * D;
    const __nv_bfloat16* wd = w_down + (int64_t)e * D * H_e;

    // 1. Recompute g, u, h in SMEM
    for (int h = wid; h < H_e; h += 8) {
        const __nv_bfloat16* wgh = wg + (int64_t)h * D;
        const __nv_bfloat16* wuh = wu + (int64_t)h * D;
        float g_dot = 0.0f, u_dot = 0.0f;
        for (int d = lane; d < D; d += 32) {
            float xv = s_x[d];
            g_dot = __fmaf_rn(xv, __bfloat162float(wgh[d]), g_dot);
            u_dot = __fmaf_rn(xv, __bfloat162float(wuh[d]), u_dot);
        }
        g_dot = warp_reduce_sum(g_dot);
        u_dot = warp_reduce_sum(u_dot);
        if (lane == 0) {
            s_g[h] = g_dot;
            s_u[h] = u_dot;
            float act = is_gelu ? fast_gelu_f32(g_dot) : fast_silu_f32(g_dot);
            s_h[h] = act * u_dot;
        }
    }
    __syncthreads();

    // 2. Backprop through w_down: d_topk_w, dw_down, s_dh
    float d_rw_part = 0.0f;
    float* dwd = dw_down_f32 + (int64_t)e * D * H_e;
    for (int d = wid; d < D; d += 8) {
        const __nv_bfloat16* wdd = wd + (int64_t)d * H_e;
        float* dwdd = dwd + (int64_t)d * H_e;
        float y_dot = 0.0f;
        float g_ye = rw * s_dy[d];
        for (int h = lane; h < H_e; h += 32) {
            float hv = s_h[h];
            float wv = __bfloat162float(wdd[h]);
            y_dot = __fmaf_rn(hv, wv, y_dot);
            atomicAdd(&dwdd[h], g_ye * hv);
            atomicAdd(&s_dh[h], g_ye * wv);
        }
        y_dot = warp_reduce_sum(y_dot);
        if (lane == 0) d_rw_part = __fmaf_rn(s_dy[d], y_dot, d_rw_part);
    }
    float d_rw = block_reduce_sum_256(d_rw_part);
    if (tid == 0) d_topk_w[slot] = d_rw;
    __syncthreads();

    // 3. Backprop through gated act, w_gate, w_up -> dw_gate, dw_up, dx_f32
    float* dwg = dw_gate_f32 + (int64_t)e * H_e * D;
    float* dwu = dw_up_f32   + (int64_t)e * H_e * D;
    float* dxt = dx_f32 + (int64_t)t * D;

    for (int h = wid; h < H_e; h += 8) {
        float gv = s_g[h];
        float uv = s_u[h];
        float dhv = s_dh[h];
        float act, dact;
        if (is_gelu) {
            act = fast_gelu_f32(gv);
            dact = fast_gelu_bwd_f32(gv);
        } else {
            float sig = fast_sigmoid_f32(gv);
            act = gv * sig;
            dact = sig * (1.0f + gv * (1.0f - sig));
        }
        float dg = dhv * uv * dact;
        float du = dhv * act;

        const __nv_bfloat16* wgh = wg + (int64_t)h * D;
        const __nv_bfloat16* wuh = wu + (int64_t)h * D;
        float* dwgh = dwg + (int64_t)h * D;
        float* dwuh = dwu + (int64_t)h * D;
        for (int d = lane; d < D; d += 32) {
            float xv = s_x[d];
            atomicAdd(&dwgh[d], dg * xv);
            atomicAdd(&dwuh[d], du * xv);
            float g_x = __fmaf_rn(dg, __bfloat162float(wgh[d]), du * __bfloat162float(wuh[d]));
            atomicAdd(&dxt[d], g_x);
        }
    }
}

// ---------------- 4. Exact Router Backward (Top-K Renorm + Softmax) ----------------
// Grid: (T,), Block: (256,)
extern "C" __global__ void mt_moe_router_bwd(
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const __nv_bfloat16* __restrict__ w_router, // [E, D]
    const int32_t* __restrict__ topk_idx,       // [T, K]
    const float* __restrict__ probs,            // [T, E]
    const float* __restrict__ d_topk_w,         // [T, K]
    float* __restrict__ dx_f32,                 // [T, D] (adds into existing dx_f32!)
    float* __restrict__ dw_router_f32,          // [E, D] (zeroed)
    int T, int D, int E, int K, int norm_topk
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    extern __shared__ float smem[];
    float* s_x = smem;          // [D]
    float* s_dz = s_x + D;      // [E]

    for (int d = tid; d < D; d += blockDim.x) s_x[d] = __bfloat162float(x[(int64_t)t * D + d]);
    for (int e = tid; e < E; e += blockDim.x) s_dz[e] = 0.0f;
    __syncthreads();

    __shared__ float s_dp_sel[16];
    __shared__ int s_idx_sel[16];

    if (tid == 0) {
        const float* pt = probs + (int64_t)t * E;
        float sum_p = 0.0f;
        for (int k = 0; k < K; ++k) {
            int e = topk_idx[(int64_t)t * K + k];
            s_idx_sel[k] = e;
            sum_p += pt[e];
        }
        if (norm_topk && sum_p > 1e-20f) {
            float dot_dw_p = 0.0f;
            for (int k = 0; k < K; ++k) {
                dot_dw_p += d_topk_w[(int64_t)t * K + k] * (pt[s_idx_sel[k]] / sum_p);
            }
            for (int k = 0; k < K; ++k) {
                s_dp_sel[k] = (d_topk_w[(int64_t)t * K + k] - dot_dw_p) / sum_p;
            }
        } else {
            for (int k = 0; k < K; ++k) s_dp_sel[k] = d_topk_w[(int64_t)t * K + k];
        }
        // Softmax backward: dz[e] = p[e] * (dp[e] - sum_j p[j]*dp[j])
        float dot_p_dp = 0.0f;
        for (int k = 0; k < K; ++k) {
            int e = s_idx_sel[k];
            dot_p_dp += pt[e] * s_dp_sel[k];
            s_dz[e] = s_dp_sel[k];
        }
        for (int e = 0; e < E; ++e) {
            s_dz[e] = pt[e] * (s_dz[e] - dot_p_dp);
        }
    }
    __syncthreads();

    float* dxt = dx_f32 + (int64_t)t * D;
    for (int e = wid; e < E; e += 8) {
        float dz = s_dz[e];
        const __nv_bfloat16* we = w_router + (int64_t)e * D;
        float* dwe = dw_router_f32 + (int64_t)e * D;
        for (int d = lane; d < D; d += 32) {
            atomicAdd(&dwe[d], dz * s_x[d]);
            atomicAdd(&dxt[d], dz * __bfloat162float(we[d]));
        }
    }
}
