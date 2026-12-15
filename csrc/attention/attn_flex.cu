// SM121A Unified Flex-Attention (Fwd + exact Bwd):
// Supports GQA, asymmetric MLA (D_k != D_v), causal, SWA (window_size), softcap,
// learnable attention sinks, ragged cu_seqlens, and sparse top-k token indices.
// Uses csrc/common/ PTX 9.5 headers; strictly 0 register spills across all head dims <= 256.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"
#include "common/reduce.cuh"

static constexpr int ATTN_MAX_SLOTS = 8; // 8 * 32 lanes = up to D_k, D_v <= 256

__device__ __forceinline__ void find_doc_bounds(
    int t, const int32_t* cu_seqlens, int n_docs, int T, int& doc_start, int& doc_end
) {
    if (cu_seqlens == nullptr || n_docs <= 0) {
        doc_start = 0;
        doc_end = T;
        return;
    }
    int lo = 0, hi = n_docs - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid + 1] <= t) lo = mid + 1;
        else hi = mid;
    }
    doc_start = cu_seqlens[lo];
    doc_end = cu_seqlens[lo + 1];
}

// 4 warps (128 threads) per CTA, 1 warp per query token t for head h_q.
extern "C" __global__ void mt_attn_flex_fwd(
    const __nv_bfloat16* __restrict__ Q,        // [T, H_q, D_k]
    const __nv_bfloat16* __restrict__ K,        // [T, H_k, D_k]
    const __nv_bfloat16* __restrict__ V,        // [T, H_k, D_v]
    const __nv_bfloat16* __restrict__ sink,     // optional [H_q] (nullable)
    const int32_t* __restrict__ indices,        // optional [T, K_sp] (nullable)
    const int32_t* __restrict__ cu_seqlens,     // optional [n_docs + 1] (nullable)
    __nv_bfloat16* __restrict__ O,              // [T, H_q, D_v]
    float* __restrict__ LSE,                    // [T, H_q]
    int T, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float scale, float softcap,
    int k_sparse, int n_docs
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 4 + wid;
    int hq = blockIdx.y;
    if (t >= T || hq >= H_q) return;

    int group = H_q / H_k;
    int hk = hq / group;

    int doc_start, doc_end;
    find_doc_bounds(t, cu_seqlens, n_docs, T, doc_start, doc_end);

    // Load Q[t, hq, :] into 8 registers per lane (static unroll -> 0 spills!)
    const __nv_bfloat16* q_ptr = Q + ((int64_t)t * H_q + hq) * D_k;
    float qr[ATTN_MAX_SLOTS];
    float acc[ATTN_MAX_SLOTS];
    #pragma unroll
    for (int s = 0; s < ATTN_MAX_SLOTS; ++s) {
        int dk = lane + s * 32;
        qr[s] = (dk < D_k) ? __bfloat162float(q_ptr[dk]) : 0.0f;
        acc[s] = 0.0f;
    }

    float m_val = -1e30f;
    float l_val = 0.0f;

    int j_start = doc_start;
    int j_end = causal ? (t + 1) : doc_end;
    if (window_size > 0 && j_start < t - window_size + 1) {
        j_start = t - window_size + 1;
    }

    int use_sparse = (indices != nullptr && k_sparse > 0);
    int n_steps = use_sparse ? k_sparse : (j_end - j_start);

    for (int step = 0; step < n_steps; ++step) {
        int j = use_sparse ? indices[(int64_t)t * k_sparse + step] : (j_start + step);
        if (j < doc_start || j >= doc_end) continue;
        if (causal && j > t) continue;
        if (window_size > 0 && j < t - window_size + 1) continue;

        const __nv_bfloat16* k_ptr = K + ((int64_t)j * H_k + hk) * D_k;
        float dot = 0.0f;
        #pragma unroll
        for (int s = 0; s < ATTN_MAX_SLOTS; ++s) {
            int dk = lane + s * 32;
            if (dk < D_k) dot = __fmaf_rn(qr[s], __bfloat162float(k_ptr[dk]), dot);
        }
        dot = warp_reduce_sum(dot) * scale;
        if (softcap > 0.0f) {
            dot = softcap * fast_tanh_f32(dot / softcap);
        }

        float m_new = fmaxf(m_val, dot);
        float alpha = (l_val > 0.0f) ? fast_ex2_f32((m_val - m_new) * LOG2E_F) : 0.0f;
        float p = fast_ex2_f32((dot - m_new) * LOG2E_F);
        l_val = l_val * alpha + p;
        m_val = m_new;

        const __nv_bfloat16* v_ptr = V + ((int64_t)j * H_k + hk) * D_v;
        #pragma unroll
        for (int s = 0; s < ATTN_MAX_SLOTS; ++s) {
            int dv = lane + s * 32;
            if (dv < D_v) {
                acc[s] = __fmaf_rn(p, __bfloat162float(v_ptr[dv]), acc[s] * alpha);
            }
        }
    }

    // Optional learnable Attention Sink (adds exp(sink[hq]) to softmax denominator only)
    if (sink != nullptr) {
        float sv = __bfloat162float(sink[hq]);
        float m_new = fmaxf(m_val, sv);
        float alpha = (l_val > 0.0f) ? fast_ex2_f32((m_val - m_new) * LOG2E_F) : 0.0f;
        float p_sink = fast_ex2_f32((sv - m_new) * LOG2E_F);
        l_val = l_val * alpha + p_sink;
        m_val = m_new;
        #pragma unroll
        for (int s = 0; s < ATTN_MAX_SLOTS; ++s) {
            acc[s] *= alpha;
        }
    }

    float inv_l = (l_val > 1e-20f) ? (1.0f / l_val) : 0.0f;
    float lse = (l_val > 1e-20f) ? (m_val + logf(l_val)) : -1e30f;

    __nv_bfloat16* o_ptr = O + ((int64_t)t * H_q + hq) * D_v;
    #pragma unroll
    for (int s = 0; s < ATTN_MAX_SLOTS; ++s) {
        int dv = lane + s * 32;
        if (dv < D_v) o_ptr[dv] = __float2bfloat16(acc[s] * inv_l);
    }
    if (lane == 0) {
        LSE[(int64_t)t * H_q + hq] = lse;
    }
}

// Exact Unified Flex-Attention Backward (computes exact dQ, dK_f32, dV_f32, and optional d_sink_f32).
// Works identically across GQA, MLA (D_k != D_v), SWA, softcap, sinks, ragged, and sparse indices.
extern "C" __global__ void mt_attn_flex_bwd(
    const __nv_bfloat16* __restrict__ dO,       // [T, H_q, D_v]
    const __nv_bfloat16* __restrict__ Q,        // [T, H_q, D_k]
    const __nv_bfloat16* __restrict__ K,        // [T, H_k, D_k]
    const __nv_bfloat16* __restrict__ V,        // [T, H_k, D_v]
    const __nv_bfloat16* __restrict__ O,        // [T, H_q, D_v]
    const float* __restrict__ LSE,              // [T, H_q]
    const __nv_bfloat16* __restrict__ sink,     // optional [H_q]
    const int32_t* __restrict__ indices,        // optional [T, K_sp]
    const int32_t* __restrict__ cu_seqlens,     // optional [n_docs + 1]
    __nv_bfloat16* __restrict__ dQ,             // [T, H_q, D_k]
    float* __restrict__ dK_f32,                 // [T, H_k, D_k] (zeroed before launch)
    float* __restrict__ dV_f32,                 // [T, H_k, D_v] (zeroed before launch)
    float* __restrict__ d_sink_f32,             // optional [H_q] (zeroed before launch)
    int T, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float scale, float softcap,
    int k_sparse, int n_docs
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int t = blockIdx.x * 4 + wid;
    int hq = blockIdx.y;
    if (t >= T || hq >= H_q) return;

    int group = H_q / H_k;
    int hk = hq / group;

    int doc_start, doc_end;
    find_doc_bounds(t, cu_seqlens, n_docs, T, doc_start, doc_end);

    const __nv_bfloat16* q_ptr  = Q  + ((int64_t)t * H_q + hq) * D_k;
    const __nv_bfloat16* do_ptr = dO + ((int64_t)t * H_q + hq) * D_v;
    const __nv_bfloat16* o_ptr  = O  + ((int64_t)t * H_q + hq) * D_v;

    float qr[ATTN_MAX_SLOTS];
    float dor[ATTN_MAX_SLOTS];
    float dqr[ATTN_MAX_SLOTS];
    float Di = 0.0f;

    #pragma unroll
    for (int s = 0; s < ATTN_MAX_SLOTS; ++s) {
        int dk = lane + s * 32;
        qr[s] = (dk < D_k) ? __bfloat162float(q_ptr[dk]) : 0.0f;
        dqr[s] = 0.0f;
        int dv = lane + s * 32;
        if (dv < D_v) {
            float g = __bfloat162float(do_ptr[dv]);
            dor[s] = g;
            Di = __fmaf_rn(g, __bfloat162float(o_ptr[dv]), Di);
        } else {
            dor[s] = 0.0f;
        }
    }
    Di = warp_reduce_sum(Di);
    float lse = LSE[(int64_t)t * H_q + hq];

    // Exact sink gradient: dL/dsink = -p_sink * Di
    if (sink != nullptr && d_sink_f32 != nullptr && lane == 0) {
        float sv = __bfloat162float(sink[hq]);
        float p_sink = fast_ex2_f32((sv - lse) * LOG2E_F);
        atomicAdd(&d_sink_f32[hq], -p_sink * Di);
    }

    int j_start = doc_start;
    int j_end = causal ? (t + 1) : doc_end;
    if (window_size > 0 && j_start < t - window_size + 1) {
        j_start = t - window_size + 1;
    }
    int use_sparse = (indices != nullptr && k_sparse > 0);
    int n_steps = use_sparse ? k_sparse : (j_end - j_start);

    for (int step = 0; step < n_steps; ++step) {
        int j = use_sparse ? indices[(int64_t)t * k_sparse + step] : (j_start + step);
        if (j < doc_start || j >= doc_end) continue;
        if (causal && j > t) continue;
        if (window_size > 0 && j < t - window_size + 1) continue;

        const __nv_bfloat16* k_ptr = K + ((int64_t)j * H_k + hk) * D_k;
        const __nv_bfloat16* v_ptr = V + ((int64_t)j * H_k + hk) * D_v;

        float raw = 0.0f;
        float dp = 0.0f;
        #pragma unroll
        for (int s = 0; s < ATTN_MAX_SLOTS; ++s) {
            int dk = lane + s * 32;
            if (dk < D_k) raw = __fmaf_rn(qr[s], __bfloat162float(k_ptr[dk]), raw);
            int dv = lane + s * 32;
            if (dv < D_v) dp = __fmaf_rn(dor[s], __bfloat162float(v_ptr[dv]), dp);
        }
        raw = warp_reduce_sum(raw) * scale;
        dp  = warp_reduce_sum(dp);

        float score = raw;
        float dcap = 1.0f;
        if (softcap > 0.0f) {
            float th = fast_tanh_f32(raw / softcap);
            score = softcap * th;
            dcap = 1.0f - th * th;
        }
        float p = fast_ex2_f32((score - lse) * LOG2E_F);
        float ds = p * (dp - Di) * dcap * scale;

        float* dk_ptr = dK_f32 + ((int64_t)j * H_k + hk) * D_k;
        float* dv_ptr = dV_f32 + ((int64_t)j * H_k + hk) * D_v;

        #pragma unroll
        for (int s = 0; s < ATTN_MAX_SLOTS; ++s) {
            int dk = lane + s * 32;
            if (dk < D_k) {
                float kv = __bfloat162float(k_ptr[dk]);
                dqr[s] = __fmaf_rn(ds, kv, dqr[s]);
                atomicAdd(&dk_ptr[dk], ds * qr[s]);
            }
            int dv = lane + s * 32;
            if (dv < D_v) {
                atomicAdd(&dv_ptr[dv], p * dor[s]);
            }
        }
    }

    __nv_bfloat16* dq_ptr = dQ + ((int64_t)t * H_q + hq) * D_k;
    #pragma unroll
    for (int s = 0; s < ATTN_MAX_SLOTS; ++s) {
        int dk = lane + s * 32;
        if (dk < D_k) dq_ptr[dk] = __float2bfloat16(dqr[s]);
    }
}
