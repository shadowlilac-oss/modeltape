// SM121A (Blackwell GB10) Zero-Sync MoE Router Forward/Backward & 256-Bit Residual Add.
// Supports arbitrary E, K <= 32, topk_over_softmax / softmax_over_topk / sigmoid,
// route_scale, Aux-Loss-Free selection bias, Rollout Routing Replay, ST-MoE Z-loss & LB aux loss.
#include "moe/moe_common.cuh"

template <bool FROM_PROBS>
__device__ __forceinline__ void moe_warp_select_topk(
    const float* __restrict__ prow,
    const __nv_bfloat16* __restrict__ row,
    const float* __restrict__ bias,
    const int32_t* __restrict__ replay_idx,
    int s_sel[32], float s_val[32],
    int t, int E, int K, int lane
) {
    if (replay_idx != nullptr) {
        if (lane < K) {
            int e = replay_idx[static_cast<int64_t>(t) * K + lane];
            s_sel[lane] = e;
            s_val[lane] = FROM_PROBS ? prow[e] : __bfloat162float(row[e]);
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
                float base_v = FROM_PROBS ? prow[e] : __bfloat162float(row[e]);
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
            s_val[k] = FROM_PROBS ? prow[best_e] : __bfloat162float(row[best_e]);
        }
        __syncwarp();
    }
}

__device__ __forceinline__ void moe_warp_softmax_and_aux(
    const __nv_bfloat16* __restrict__ row,
    float* __restrict__ prow,
    float* __restrict__ lse_out,
    float* __restrict__ rz_loss_out,
    int t, int T, int E, int lane, int want_aux
) {
    float mx = -1e38f;
    for (int e = lane; e < E; e += 32) mx = fmaxf(mx, __bfloat162float(row[e]));
    mx = warp_reduce_max(mx);

    float sm = 0.0f;
    for (int e = lane; e < E; e += 32) sm += expf(__bfloat162float(row[e]) - mx);
    sm = warp_reduce_sum(sm);
    float inv_sm = 1.0f / fmaxf(sm, 1e-20f);

    for (int e = lane; e < E; e += 32) prow[e] = expf(__bfloat162float(row[e]) - mx) * inv_sm;
    if (want_aux && lane == 0) {
        float lse = mx + logf(fmaxf(sm, 1e-20f));
        if (lse_out != nullptr) lse_out[t] = lse;
        if (rz_loss_out != nullptr) red_global_add_f32(rz_loss_out, (lse * lse) / static_cast<float>(T));
    }
    __syncwarp();
}

// 1 warp per token (8 warps / CTA).
// routing_mode: 0 = topk_over_softmax, 1 = softmax_over_topk, 2 = sigmoid
extern "C" __global__ void mt_moe_router_topk_fwd(
    const __nv_bfloat16* __restrict__ logits,
    const float* __restrict__ bias,
    const int32_t* __restrict__ replay_idx,
    int32_t* __restrict__ topk_idx,
    float* __restrict__ topk_w,
    float* __restrict__ probs_out,
    float* __restrict__ lse_out,
    float* __restrict__ rz_loss_out,
    int T, int E, int K, int norm_topk, int routing_mode, float route_scale, int want_aux
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int t = blockIdx.x * 8 + wid;
    if (t >= T) return;

    __shared__ int s_sel[8][32];
    __shared__ float s_val[8][32];
    const __nv_bfloat16* row = logits + static_cast<int64_t>(t) * E;
    float* prow = probs_out + static_cast<int64_t>(t) * E;

    if (routing_mode == 0) {
        moe_warp_softmax_and_aux(row, prow, lse_out, rz_loss_out, t, T, E, lane, want_aux);
        moe_warp_select_topk<true>(prow, row, bias, replay_idx, s_sel[wid], s_val[wid], t, E, K, lane);
        float sv = (lane < K) ? s_val[wid][lane] : 0.0f;
        float sum_k = warp_reduce_sum(sv);
        if (lane < K) {
            float inv_k = (norm_topk && sum_k > 1e-20f) ? (1.0f / sum_k) : 1.0f;
            topk_idx[static_cast<int64_t>(t) * K + lane] = s_sel[wid][lane];
            topk_w[static_cast<int64_t>(t) * K + lane] = sv * inv_k * route_scale;
        }
    } else if (routing_mode == 1) {
        if (want_aux) moe_warp_softmax_and_aux(row, prow, lse_out, rz_loss_out, t, T, E, lane, 1);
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
            float z = __bfloat162float(row[e]);
            prow[e] = 1.0f / (1.0f + expf(-z));
        }
        if (want_aux && lane == 0 && lse_out != nullptr) lse_out[t] = 0.0f;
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

// Exact Router Backward (all 3 routing modes + route_scale + exact d_lb_loss + exact d_rz_loss)
extern "C" __global__ void mt_moe_router_bwd_logits(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const float* __restrict__ probs,
    const float* __restrict__ dS_f32,
    const float* __restrict__ lse_in,
    const float* __restrict__ f_table,
    const int32_t* __restrict__ tok_doc,
    const int32_t* __restrict__ doc_len,
    const float* __restrict__ d_lb_ptr,
    const float* __restrict__ d_rz_ptr,
    __nv_bfloat16* __restrict__ d_logits,
    int T, int E, int K, int max_docs, int norm_topk, int routing_mode, float route_scale, int is_seq
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int t = blockIdx.x * 8 + wid;
    if (t >= T) return;

    __shared__ int s_idx[8][32];
    __shared__ float s_dp[8][32];

    float d_lb = (d_lb_ptr != nullptr) ? d_lb_ptr[0] : 0.0f;
    float d_rz = (d_rz_ptr != nullptr) ? d_rz_ptr[0] : 0.0f;
    const float* f_row = nullptr;
    float lb_coeff = 0.0f;
    if (f_table != nullptr && d_lb != 0.0f) {
        if (is_seq) {
            int d = tok_doc[t];
            int L = doc_len[d];
            int n_docs = doc_len[max_docs];
            f_row = f_table + static_cast<int64_t>(d) * E;
            lb_coeff = (L > 0 && n_docs > 0) ? (d_lb / (static_cast<float>(n_docs) * static_cast<float>(L))) : 0.0f;
        } else {
            f_row = f_table;
            lb_coeff = d_lb / static_cast<float>(T);
        }
    }
    float rz_coeff = (lse_in != nullptr && routing_mode != 2 && d_rz != 0.0f)
        ? (d_rz * (2.0f / static_cast<float>(T)) * lse_in[t])
        : 0.0f;

    const float* prow = probs + static_cast<int64_t>(t) * E;
    __nv_bfloat16* out = d_logits + static_cast<int64_t>(t) * E;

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
        if (f_row != nullptr) {
            float dot_lb = 0.0f;
            for (int e = lane; e < E; e += 32) dot_lb += prow[e] * (lb_coeff * f_row[e]);
            dot_p_dp += warp_reduce_sum(dot_lb);
        }
        __syncwarp();
        for (int e = lane; e < E; e += 32) {
            float dp_e = (f_row != nullptr) ? (lb_coeff * f_row[e]) : 0.0f;
            for (int k = 0; k < K; ++k) {
                if (s_idx[wid][k] == e) dp_e += s_dp[wid][k];
            }
            float p_e = prow[e];
            out[e] = __float2bfloat16(p_e * (dp_e - dot_p_dp) + rz_coeff * p_e);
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
        float dot_lb = 0.0f;
        if (f_row != nullptr) {
            for (int e = lane; e < E; e += 32) dot_lb += prow[e] * (lb_coeff * f_row[e]);
            dot_lb = warp_reduce_sum(dot_lb);
        }
        __syncwarp();
        for (int e = lane; e < E; e += 32) {
            float dz = 0.0f;
            if (f_row != nullptr || rz_coeff != 0.0f) {
                float p_e = prow[e];
                float dp_lb = (f_row != nullptr) ? (lb_coeff * f_row[e]) : 0.0f;
                dz += p_e * (dp_lb - dot_lb) + rz_coeff * p_e;
            }
            for (int k = 0; k < K; ++k) {
                if (s_idx[wid][k] == e) dz += s_dp[wid][k];
            }
            out[e] = __float2bfloat16(dz);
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
        float inv_s_all = 0.0f, dot_sp = 0.0f;
        if (f_row != nullptr) {
            float s_all = 0.0f;
            for (int e = lane; e < E; e += 32) s_all += prow[e];
            inv_s_all = 1.0f / fmaxf(warp_reduce_sum(s_all), 1e-20f);
            for (int e = lane; e < E; e += 32) dot_sp += (prow[e] * inv_s_all) * (lb_coeff * f_row[e]);
            dot_sp = warp_reduce_sum(dot_sp);
        }
        __syncwarp();
        for (int e = lane; e < E; e += 32) {
            float s_e = prow[e];
            float ds_e = (f_row != nullptr) ? ((lb_coeff * f_row[e] - dot_sp) * inv_s_all) : 0.0f;
            for (int k = 0; k < K; ++k) {
                if (s_idx[wid][k] == e) ds_e += s_dp[wid][k];
            }
            out[e] = __float2bfloat16(ds_e * s_e * (1.0f - s_e));
        }
    }
}

// 256-bit vectorized BF16 in-place addition: dst[i] += src[i] (LDG.256 / STG.256)
extern "C" __global__ void mt_add_bf16_inplace_256(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    int64_t n
) {
    int64_t tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = tid * 16;
    if (base + 16 <= n && ((reinterpret_cast<uintptr_t>(dst) & 31u) == 0u) && ((reinterpret_cast<uintptr_t>(src) & 31u) == 0u)) {
        u32x8 a = ld_global_256_ef_en(dst + base);
        u32x8 b = ld_global_256_ef_en(src + base);
        float af[16], bf[16];
        ptx_unpack_bf16x16(a, af);
        ptx_unpack_bf16x16(b, bf);
        #pragma unroll
        for (int i = 0; i < 16; ++i) af[i] += bf[i];
        st_global_256_ef_en(dst + base, ptx_pack_bf16x16(af));
    } else if (base < n) {
        for (int64_t i = base; i < n && i < base + 16; ++i) {
            dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
        }
    }
}
