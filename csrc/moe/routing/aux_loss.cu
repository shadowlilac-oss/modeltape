// SM121A (Blackwell GB10) Zero-Sync MoE Load-Balancing Aux Loss ("micro"|"global"|"seq")
// and Aux-Loss-Free Dynamic Router Bias Update kernels.
#include "moe/moe_common.cuh"

extern "C" __global__ void mt_moe_aux_make_f_e(
    const int32_t* __restrict__ expert_counts,
    float* __restrict__ f_e,
    int E, int TK
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E) {
        f_e[e] = (TK > 0) ? (static_cast<float>(expert_counts[e]) * (static_cast<float>(E) / static_cast<float>(TK))) : 0.0f;
    }
}

extern "C" __global__ void mt_moe_aux_seq_init(
    const int32_t* __restrict__ cu_seqlens,
    int32_t* __restrict__ doc_len,
    int32_t* __restrict__ tok_doc,
    int T, int max_docs
) {
    __shared__ int32_t s_red[8];
    int tid = threadIdx.x;
    int local_valid = 0;
    for (int d = tid; d < max_docs; d += 256) {
        int s0 = cu_seqlens[d];
        int s1 = cu_seqlens[d + 1];
        if (s0 < 0) s0 = 0;
        if (s1 > T) s1 = T;
        int L = (s1 > s0) ? (s1 - s0) : 0;
        doc_len[d] = L;
        if (L > 0) local_valid++;
    }
    #pragma unroll
    for (int off = 16; off >= 1; off >>= 1) local_valid += __shfl_xor_sync(0xffffffffu, local_valid, off);
    if ((tid & 31) == 0) s_red[tid >> 5] = local_valid;
    __syncthreads();
    if (tid < 32) {
        int v = (tid < 8) ? s_red[tid] : 0;
        #pragma unroll
        for (int off = 4; off >= 1; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (tid == 0) doc_len[max_docs] = v;
    }
    __syncthreads();

    for (int t = tid; t < T; t += 256) {
        int lo = 0, hi = max_docs;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (cu_seqlens[mid] <= t) lo = mid + 1;
            else hi = mid;
        }
        int d = lo - 1;
        if (d < 0) d = 0;
        if (d >= max_docs) d = max_docs - 1;
        tok_doc[t] = d;
    }
}

extern "C" __global__ void mt_moe_aux_seq_accum(
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ tok_doc,
    float* __restrict__ doc_f,
    int TK, int K, int E
) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < TK) {
        int d = tok_doc[slot / K];
        int e = topk_idx[slot];
        atomicAdd(&doc_f[static_cast<int64_t>(d) * E + e], 1.0f);
    }
}

extern "C" __global__ void mt_moe_aux_seq_scale(
    float* __restrict__ doc_f,
    const int32_t* __restrict__ doc_len,
    int max_docs, int E, int K
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = max_docs * E;
    if (idx < total) {
        int d = idx / E;
        int L = doc_len[d];
        doc_f[idx] *= (L > 0) ? (static_cast<float>(E) / (static_cast<float>(K) * static_cast<float>(L))) : 0.0f;
    }
}

extern "C" __global__ void mt_moe_aux_lb_reduce(
    const float* __restrict__ probs,
    const float* __restrict__ f_table,
    const int32_t* __restrict__ tok_doc,
    const int32_t* __restrict__ doc_len,
    float* __restrict__ lb_loss_out,
    int T, int E, int max_docs, int routing_mode, int is_seq
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 8 + wid;
    if (t >= T) return;

    const float* prow = probs + static_cast<int64_t>(t) * E;
    const float* f_row = f_table;
    float tok_scale = 1.0f / static_cast<float>(T);
    if (is_seq) {
        int d = tok_doc[t];
        int L = doc_len[d];
        int n_docs = doc_len[max_docs];
        f_row = f_table + static_cast<int64_t>(d) * E;
        tok_scale = (L > 0 && n_docs > 0) ? (1.0f / (static_cast<float>(n_docs) * static_cast<float>(L))) : 0.0f;
    }

    float inv_sum_s = 1.0f;
    if (routing_mode == 2) {
        float ss = 0.0f;
        for (int e = lane; e < E; e += 32) ss += prow[e];
        inv_sum_s = 1.0f / fmaxf(warp_reduce_sum(ss), 1e-20f);
    }

    float acc = 0.0f;
    for (int e = lane; e < E; e += 32) acc += f_row[e] * (prow[e] * inv_sum_s);
    acc = warp_reduce_sum(acc);
    if (lane == 0) red_global_add_f32(lb_loss_out, acc * tok_scale);
}

// Aux-Loss-Free Dynamic Bias Update (called ONCE at end of BWD_MOE -> 100% @recompute safe)
extern "C" __global__ void mt_moe_update_router_bias(
    float* __restrict__ bias,
    const int32_t* __restrict__ expert_counts,
    const float* __restrict__ f_e_global,
    int E, int TK, float gamma, int use_global_f
) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e < E) {
        float sgn = 0.0f;
        if (use_global_f && f_e_global != nullptr) {
            float diff = 1.0f - f_e_global[e];
            sgn = (diff > 1e-6f) ? 1.0f : ((diff < -1e-6f) ? -1.0f : 0.0f);
        } else {
            int64_t diff = static_cast<int64_t>(TK) - static_cast<int64_t>(expert_counts[e]) * static_cast<int64_t>(E);
            sgn = (diff > 0) ? 1.0f : ((diff < 0) ? -1.0f : 0.0f);
        }
        bias[e] += gamma * sgn;
    }
}

// Standalone moe_aux_loss forward: compute probs[T, E] (softmax or sigmoid), lse[T], and ST-MoE router z-loss.
template <typename T_LOGIT>
__device__ __forceinline__ void moe_aux_probs_rz_fwd_impl(
    const T_LOGIT* __restrict__ logits,
    float* __restrict__ probs_out,
    float* __restrict__ lse_out,
    float* __restrict__ rz_loss_out,
    int T, int E, int routing_mode
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 8 + wid;
    if (t >= T) return;

    const T_LOGIT* row = logits + static_cast<int64_t>(t) * E;
    float* prow = probs_out + static_cast<int64_t>(t) * E;
    auto load_v = [&](int e) -> float {
        if constexpr (sizeof(T_LOGIT) == 4) return static_cast<float>(row[e]);
        else return __bfloat162float(row[e]);
    };

    if (routing_mode == 2) {
        for (int e = lane; e < E; e += 32) {
            float z = load_v(e);
            prow[e] = 1.0f / (1.0f + expf(-z));
        }
        if (lane == 0 && lse_out != nullptr) lse_out[t] = 0.0f;
        return;
    }

    float mx = -1e38f;
    for (int e = lane; e < E; e += 32) mx = fmaxf(mx, load_v(e));
    mx = warp_reduce_max(mx);

    float sm = 0.0f;
    for (int e = lane; e < E; e += 32) sm += expf(load_v(e) - mx);
    sm = warp_reduce_sum(sm);
    float inv_sm = 1.0f / fmaxf(sm, 1e-20f);

    for (int e = lane; e < E; e += 32) prow[e] = expf(load_v(e) - mx) * inv_sm;
    if (lane == 0) {
        float lse = mx + logf(fmaxf(sm, 1e-20f));
        if (lse_out != nullptr) lse_out[t] = lse;
        if (rz_loss_out != nullptr) red_global_add_f32(rz_loss_out, (lse * lse) / static_cast<float>(T));
    }
}

// Standalone moe_aux_loss backward: exact d_logits from (d_lb, d_rz) for softmax/sigmoid x (micro/global/seq).
template <typename T_LOGIT>
__device__ __forceinline__ void moe_aux_bwd_logits_impl(
    const float* __restrict__ probs,
    const float* __restrict__ lse_in,
    const float* __restrict__ f_table,
    const int32_t* __restrict__ tok_doc,
    const int32_t* __restrict__ doc_len,
    const float* __restrict__ d_lb_ptr,
    const float* __restrict__ d_rz_ptr,
    T_LOGIT* __restrict__ d_logits,
    int T, int E, int max_docs, int routing_mode, int is_seq
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 8 + wid;
    if (t >= T) return;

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
    T_LOGIT* out = d_logits + static_cast<int64_t>(t) * E;
    auto store_v = [&](int e, float v) {
        if constexpr (sizeof(T_LOGIT) == 4) out[e] = v;
        else out[e] = __float2bfloat16(v);
    };

    if (routing_mode == 2) {
        float inv_s_all = 0.0f, dot_sp = 0.0f;
        if (f_row != nullptr) {
            float s_all = 0.0f;
            for (int e = lane; e < E; e += 32) s_all += prow[e];
            inv_s_all = 1.0f / fmaxf(warp_reduce_sum(s_all), 1e-20f);
            for (int e = lane; e < E; e += 32) dot_sp += (prow[e] * inv_s_all) * (lb_coeff * f_row[e]);
            dot_sp = warp_reduce_sum(dot_sp);
        }
        for (int e = lane; e < E; e += 32) {
            float s_e = prow[e];
            float ds_e = (f_row != nullptr) ? ((lb_coeff * f_row[e] - dot_sp) * inv_s_all) : 0.0f;
            store_v(e, ds_e * s_e * (1.0f - s_e));
        }
        return;
    }

    float dot_lb = 0.0f;
    if (f_row != nullptr) {
        for (int e = lane; e < E; e += 32) dot_lb += prow[e] * (lb_coeff * f_row[e]);
        dot_lb = warp_reduce_sum(dot_lb);
    }
    for (int e = lane; e < E; e += 32) {
        float p_e = prow[e];
        float dp_e = (f_row != nullptr) ? (lb_coeff * f_row[e]) : 0.0f;
        store_v(e, p_e * (dp_e - dot_lb) + rz_coeff * p_e);
    }
}

extern "C" __global__ void mt_moe_aux_probs_rz_fwd_bf16(
    const __nv_bfloat16* logits, float* probs_out, float* lse_out, float* rz_loss_out, int T, int E, int routing_mode
) { moe_aux_probs_rz_fwd_impl(logits, probs_out, lse_out, rz_loss_out, T, E, routing_mode); }

extern "C" __global__ void mt_moe_aux_probs_rz_fwd_f32(
    const float* logits, float* probs_out, float* lse_out, float* rz_loss_out, int T, int E, int routing_mode
) { moe_aux_probs_rz_fwd_impl(logits, probs_out, lse_out, rz_loss_out, T, E, routing_mode); }

extern "C" __global__ void mt_moe_aux_bwd_logits_bf16(
    const float* probs, const float* lse_in, const float* f_table, const int32_t* tok_doc, const int32_t* doc_len,
    const float* d_lb_ptr, const float* d_rz_ptr, __nv_bfloat16* d_logits,
    int T, int E, int max_docs, int routing_mode, int is_seq
) { moe_aux_bwd_logits_impl(probs, lse_in, f_table, tok_doc, doc_len, d_lb_ptr, d_rz_ptr, d_logits, T, E, max_docs, routing_mode, is_seq); }

extern "C" __global__ void mt_moe_aux_bwd_logits_f32(
    const float* probs, const float* lse_in, const float* f_table, const int32_t* tok_doc, const int32_t* doc_len,
    const float* d_lb_ptr, const float* d_rz_ptr, float* d_logits,
    int T, int E, int max_docs, int routing_mode, int is_seq
) { moe_aux_bwd_logits_impl(probs, lse_in, f_table, tok_doc, doc_len, d_lb_ptr, d_rz_ptr, d_logits, T, E, max_docs, routing_mode, is_seq); }
