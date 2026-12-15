// SM121A (Blackwell GB10) Zero-Sync MoE Router Forward/Backward (BF16 & FP32 precomputed logits).
// Supports arbitrary E, K <= 32, topk_over_softmax / softmax_over_topk / sigmoid,
// route_scale, Aux-Loss-Free selection bias, and Rollout Routing Replay.
#include "moe/moe_common.cuh"

template <typename T_LOGIT>
__device__ __forceinline__ float router_load_f32(const T_LOGIT* p);
template <> __device__ __forceinline__ float router_load_f32<__nv_bfloat16>(const __nv_bfloat16* p) { return __bfloat162float(*p); }
template <> __device__ __forceinline__ float router_load_f32<float>(const float* p) { return *p; }

template <typename T_LOGIT>
__device__ __forceinline__ void router_store_f32(T_LOGIT* p, float v);
template <> __device__ __forceinline__ void router_store_f32<__nv_bfloat16>(__nv_bfloat16* p, float v) { *p = __float2bfloat16(v); }
template <> __device__ __forceinline__ void router_store_f32<float>(float* p, float v) { *p = v; }

template <bool FROM_PROBS, typename T_LOGIT>
__device__ __forceinline__ void moe_warp_select_topk(
    const float* __restrict__ prow,
    const T_LOGIT* __restrict__ row,
    const float* __restrict__ bias,
    const int32_t* __restrict__ replay_idx,
    int s_sel[32], float s_val[32],
    int t, int E, int K, int lane
) {
    if (replay_idx != nullptr) {
        if (lane < K) {
            int e = replay_idx[static_cast<int64_t>(t) * K + lane];
            s_sel[lane] = e;
            s_val[lane] = FROM_PROBS ? prow[e] : router_load_f32(row + e);
        }
        __syncwarp();
        return;
    }
    for (int k = 0; k < K; ++k) {
        float best_v = -1e38f;
        int best_e = 0x7fffffff;
        for (int e = lane; e < E; e += 32) {
            bool used = false;
            for (int prev = 0; prev < k; ++prev) {
                if (s_sel[prev] == e) used = true;
            }
            if (!used) {
                float base_v = FROM_PROBS ? prow[e] : router_load_f32(row + e);
                float sc = base_v + ((bias != nullptr) ? bias[e] : 0.0f);
                if (sc > best_v || (sc == best_v && e < best_e)) {
                    best_v = sc;
                    best_e = e;
                }
            }
        }
        #pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, best_v, off);
            int oe = __shfl_xor_sync(0xffffffffu, best_e, off);
            if (ov > best_v || (ov == best_v && oe < best_e)) {
                best_v = ov;
                best_e = oe;
            }
        }
        if (lane == 0) {
            s_sel[k] = best_e;
            s_val[k] = FROM_PROBS ? prow[best_e] : router_load_f32(row + best_e);
        }
        __syncwarp();
    }
}

template <typename T_LOGIT>
__device__ __forceinline__ void moe_warp_softmax(
    const T_LOGIT* __restrict__ row,
    float* __restrict__ prow,
    int E, int lane
) {
    float mx = -1e38f;
    for (int e = lane; e < E; e += 32) mx = fmaxf(mx, router_load_f32(row + e));
    mx = warp_reduce_max(mx);

    float sm = 0.0f;
    for (int e = lane; e < E; e += 32) sm += expf(router_load_f32(row + e) - mx);
    sm = warp_reduce_sum(sm);
    float inv_sm = 1.0f / fmaxf(sm, 1e-20f);

    for (int e = lane; e < E; e += 32) prow[e] = expf(router_load_f32(row + e) - mx) * inv_sm;
    __syncwarp();
}

// 1 warp per token (8 warps / CTA).
// routing_mode: 0 = topk_over_softmax, 1 = softmax_over_topk, 2 = sigmoid
template <typename T_LOGIT>
__device__ __forceinline__ void moe_router_topk_fwd_impl(
    const T_LOGIT* __restrict__ logits,
    const float* __restrict__ bias,
    const int32_t* __restrict__ replay_idx,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    float* __restrict__ probs_out,
    int T, int E, int K, int norm_topk, int routing_mode, float route_scale
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int t = blockIdx.x * 8 + wid;
    if (t >= T) return;

    __shared__ int s_sel[8][32];
    __shared__ float s_val[8][32];
    const T_LOGIT* row = logits + static_cast<int64_t>(t) * E;
    float* prow = probs_out + static_cast<int64_t>(t) * E;

    if (routing_mode == 0) {
        moe_warp_softmax(row, prow, E, lane);
        moe_warp_select_topk<true>(prow, row, bias, replay_idx, s_sel[wid], s_val[wid], t, E, K, lane);
        float sv = (lane < K) ? s_val[wid][lane] : 0.0f;
        float sum_k = warp_reduce_sum(sv);
        if (lane < K) {
            float inv_k = (norm_topk && sum_k > 1e-20f) ? (1.0f / sum_k) : 1.0f;
            topk_idx[static_cast<int64_t>(t) * K + lane] = s_sel[wid][lane];
            topk_w[static_cast<int64_t>(t) * K + lane] = sv * inv_k * route_scale;
        }
    } else if (routing_mode == 1) {
        moe_warp_select_topk<false>(prow, row, bias, replay_idx, s_sel[wid], s_val[wid], t, E, K, lane);
        float mx = (lane < K) ? s_val[wid][lane] : -1e38f;
        mx = warp_reduce_max(mx);
        float ev = (lane < K) ? expf(s_val[wid][lane] - mx) : 0.0f;
        float sm = warp_reduce_sum(ev);
        if (lane < K) {
            topk_idx[static_cast<int64_t>(t) * K + lane] = s_sel[wid][lane];
            topk_w[static_cast<int64_t>(t) * K + lane] = (ev / fmaxf(sm, 1e-20f)) * route_scale;
        }
    } else {
        for (int e = lane; e < E; e += 32) {
            float z = router_load_f32(row + e);
            prow[e] = 1.0f / (1.0f + expf(-z));
        }
        __syncwarp();
        moe_warp_select_topk<true>(prow, row, bias, replay_idx, s_sel[wid], s_val[wid], t, E, K, lane);
        float sv = (lane < K) ? s_val[wid][lane] : 0.0f;
        float sum_k = warp_reduce_sum(sv);
        if (lane < K) {
            float inv_k = (norm_topk && sum_k > 1e-20f) ? (1.0f / sum_k) : 1.0f;
            topk_idx[static_cast<int64_t>(t) * K + lane] = s_sel[wid][lane];
            topk_w[static_cast<int64_t>(t) * K + lane] = sv * inv_k * route_scale;
        }
    }
}

extern "C" __global__ void mt_moe_router_topk_fwd(
    const __nv_bfloat16* logits, const float* bias, const int32_t* replay_idx,
    int32_t* topk_idx, float* topk_w, float* probs_out,
    int T, int E, int K, int norm_topk, int routing_mode, float route_scale
) {
    moe_router_topk_fwd_impl(logits, bias, replay_idx, topk_idx, topk_w, probs_out,
                             T, E, K, norm_topk, routing_mode, route_scale);
}

extern "C" __global__ void mt_moe_router_topk_fwd_f32(
    const float* logits, const float* bias, const int32_t* replay_idx,
    int32_t* topk_idx, float* topk_w, float* probs_out,
    int T, int E, int K, int norm_topk, int routing_mode, float route_scale
) {
    moe_router_topk_fwd_impl(logits, bias, replay_idx, topk_idx, topk_w, probs_out,
                             T, E, K, norm_topk, routing_mode, route_scale);
}

// Exact Router Backward (all 3 routing modes + route_scale)
template <typename T_LOGIT>
__device__ __forceinline__ void moe_router_bwd_logits_impl(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const float* __restrict__ probs,
    const float* __restrict__ dS_f32,
    T_LOGIT* __restrict__ d_logits,
    int T, int E, int K, int norm_topk, int routing_mode, float route_scale
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int t = blockIdx.x * 8 + wid;
    if (t >= T) return;

    __shared__ int s_idx[8][32];
    __shared__ float s_dp[8][32];
    const float* prow = probs + static_cast<int64_t>(t) * E;
    T_LOGIT* out = d_logits + static_cast<int64_t>(t) * E;

    if (routing_mode == 0) {
        float p_k = 0.0f, ds_k = 0.0f;
        if (lane < K) {
            int e = topk_idx[static_cast<int64_t>(t) * K + lane];
            s_idx[wid][lane] = e;
            p_k = prow[e];
            ds_k = dS_f32[static_cast<int64_t>(t) * K + lane] * route_scale;
        }
        float sum_p = warp_reduce_sum(p_k);
        float dp_k = ds_k;
        if (norm_topk && sum_p > 1e-20f) {
            float inv_sp = 1.0f / sum_p;
            float dot = warp_reduce_sum((lane < K) ? (ds_k * (p_k * inv_sp)) : 0.0f);
            dp_k = (ds_k - dot) * inv_sp;
        }
        float dot_p_dp = warp_reduce_sum((lane < K) ? (p_k * dp_k) : 0.0f);
        if (lane < K) s_dp[wid][lane] = dp_k;
        __syncwarp();
        for (int e = lane; e < E; e += 32) {
            float dp_e = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (s_idx[wid][k] == e) dp_e += s_dp[wid][k];
            }
            router_store_f32(out + e, prow[e] * (dp_e - dot_p_dp));
        }
    } else if (routing_mode == 1) {
        float w_unscaled = 0.0f, ds_scaled = 0.0f;
        float inv_rs = (fabsf(route_scale) > 1e-20f) ? (1.0f / route_scale) : 0.0f;
        if (lane < K) {
            s_idx[wid][lane] = topk_idx[static_cast<int64_t>(t) * K + lane];
            w_unscaled = topk_w[static_cast<int64_t>(t) * K + lane] * inv_rs;
            ds_scaled = dS_f32[static_cast<int64_t>(t) * K + lane] * route_scale;
        }
        float dot = warp_reduce_sum((lane < K) ? (w_unscaled * ds_scaled) : 0.0f);
        if (lane < K) s_dp[wid][lane] = w_unscaled * (ds_scaled - dot);
        __syncwarp();
        for (int e = lane; e < E; e += 32) {
            float dz = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (s_idx[wid][k] == e) dz += s_dp[wid][k];
            }
            router_store_f32(out + e, dz);
        }
    } else {
        float s_k = 0.0f, ds_k = 0.0f;
        if (lane < K) {
            int e = topk_idx[static_cast<int64_t>(t) * K + lane];
            s_idx[wid][lane] = e;
            s_k = prow[e];
            ds_k = dS_f32[static_cast<int64_t>(t) * K + lane] * route_scale;
        }
        float sum_sk = warp_reduce_sum(s_k);
        float ds_gate_k = ds_k;
        if (norm_topk && sum_sk > 1e-20f) {
            float inv_sk = 1.0f / sum_sk;
            float dot = warp_reduce_sum((lane < K) ? (ds_k * (s_k * inv_sk)) : 0.0f);
            ds_gate_k = (ds_k - dot) * inv_sk;
        }
        if (lane < K) s_dp[wid][lane] = ds_gate_k;
        __syncwarp();
        for (int e = lane; e < E; e += 32) {
            float s_e = prow[e];
            float ds_e = 0.0f;
            for (int k = 0; k < K; ++k) {
                if (s_idx[wid][k] == e) ds_e += s_dp[wid][k];
            }
            router_store_f32(out + e, ds_e * s_e * (1.0f - s_e));
        }
    }
}

extern "C" __global__ void mt_moe_router_bwd_logits(
    const int32_t* topk_idx, const float* topk_w, const float* probs, const float* dS_f32,
    __nv_bfloat16* d_logits, int T, int E, int K, int norm_topk, int routing_mode, float route_scale
) {
    moe_router_bwd_logits_impl(topk_idx, topk_w, probs, dS_f32, d_logits, T, E, K, norm_topk, routing_mode, route_scale);
}

extern "C" __global__ void mt_moe_router_bwd_logits_f32(
    const int32_t* topk_idx, const float* topk_w, const float* probs, const float* dS_f32,
    float* d_logits, int T, int E, int K, int norm_topk, int routing_mode, float route_scale
) {
    moe_router_bwd_logits_impl(topk_idx, topk_w, probs, dS_f32, d_logits, T, E, K, norm_topk, routing_mode, route_scale);
}
