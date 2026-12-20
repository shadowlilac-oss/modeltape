#pragma once
 // Shared ragged document cursor & K=4 pair helpers for CausalConv1d+SiLU kernels.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"

static constexpr int32_t LA_INV_DOC = -2147483647 - 1;

__device__ __forceinline__ int read_cu_elem(const void* cu_seqlens, int idx, int cu_is_i64) {
    return cu_is_i64
        ? static_cast<int>(reinterpret_cast<const int64_t*>(cu_seqlens)[idx])
        : static_cast<int>(reinterpret_cast<const int32_t*>(cu_seqlens)[idx]);
}

__device__ __forceinline__ int find_doc_id_cu(int t, const void* cu_seqlens, int n_docs, int cu_is_i64) {
    if (cu_seqlens == nullptr || n_docs <= 0) return 0;
    int lo = 0, hi = n_docs - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (read_cu_elem(cu_seqlens, mid + 1, cu_is_i64) <= t) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ int32_t get_doc_id_at(
    int t, const void* cu_seqlens, const int32_t* doc_ids, int n_docs, int cu_is_i64
) {
    if (doc_ids != nullptr) return doc_ids[t];
    if (cu_seqlens != nullptr && n_docs > 0) return find_doc_id_cu(t, cu_seqlens, n_docs, cu_is_i64);
    return 0;
}

__device__ __forceinline__ uint32_t conv_step_pair_k4(
    uint32_t bx, uint32_t x0, uint32_t x1, uint32_t x2, uint32_t x3,
    uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
    bool m1, bool m2, bool m3, int apply_silu
) {
    float a0, a1, xv0, xv1, wv0, wv1;
    bf16x2_to_f32x2(bx, a0, a1);
    bf16x2_to_f32x2(x0, xv0, xv1);
    bf16x2_to_f32x2(w0, wv0, wv1);
    a0 = __fmaf_rn(xv0, wv0, a0);
    a1 = __fmaf_rn(xv1, wv1, a1);
    if (m1) {
        bf16x2_to_f32x2(x1, xv0, xv1);
        bf16x2_to_f32x2(w1, wv0, wv1);
        a0 = __fmaf_rn(xv0, wv0, a0);
        a1 = __fmaf_rn(xv1, wv1, a1);
    }
    if (m2) {
        bf16x2_to_f32x2(x2, xv0, xv1);
        bf16x2_to_f32x2(w2, wv0, wv1);
        a0 = __fmaf_rn(xv0, wv0, a0);
        a1 = __fmaf_rn(xv1, wv1, a1);
    }
    if (m3) {
        bf16x2_to_f32x2(x3, xv0, xv1);
        bf16x2_to_f32x2(w3, wv0, wv1);
        a0 = __fmaf_rn(xv0, wv0, a0);
        a1 = __fmaf_rn(xv1, wv1, a1);
    }
    if (apply_silu) {
        a0 = fast_silu_f32(a0);
        a1 = fast_silu_f32(a1);
    }
    return f32x2_to_bf16x2(a0, a1);
}
