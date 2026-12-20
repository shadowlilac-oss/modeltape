 // SM121A (Blackwell GB10) Ragged CausalConv1d + SiLU Forward (K=4 sliding-ring & arbitrary K).
 // Uses 256-bit streaming LDG.256 / STG.256, O(1) incremental doc cursor, and predicated odd-C tails.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "linear_attn/conv_norm/conv_doc.cuh"

 // ============================================================================
 // 1A. ULTRA-FAST 256-BIT SLIDING-REGISTER-RING K=4 CAUSAL CONV1D + SILU FWD
 // ============================================================================
 // Grid: (n_t_chunks, cdiv(cdiv(C, 16), blockDim.x), 1)
extern "C" __global__ void mt_causal_conv1d_fwd_k4(
    const __nv_bfloat16* __restrict__ x, // [T, C]
    const __nv_bfloat16* __restrict__ w, // [C, 4] (w_is_kc=0) or [4, C] (w_is_kc=1)
    const __nv_bfloat16* __restrict__ b, // optional [C]
    const void* __restrict__ cu_seqlens, // optional [n_docs + 1] (i32 or i64)
    const int32_t* __restrict__ doc_ids, // optional [T]
    __nv_bfloat16* __restrict__ y, // [T, C]
    int T, int C, int apply_silu, int n_docs, int cu_is_i64, int w_is_kc, int T_chunk
) {
    int c0 = (blockIdx.y * blockDim.x + threadIdx.x) * 16;
    if (c0 >= C) return;
    int t_start = blockIdx.x * T_chunk;
    int t_end = min(T, t_start + T_chunk);
    if (t_start >= t_end) return;

     // Initialize O(1) incremental doc cursor at max(0, t_start - 3)
    int cur_doc = 0;
    int cur_doc_end = T;
    if (doc_ids == nullptr && cu_seqlens != nullptr && n_docs > 0) {
        int p_init = max(0, t_start - 3);
        cur_doc = find_doc_id_cu(p_init, cu_seqlens, n_docs, cu_is_i64);
        cur_doc_end = read_cu_elem(cu_seqlens, cur_doc + 1, cu_is_i64);
    }
    auto doc_at = [&](int pos) -> int32_t {
        if (pos < 0 || pos >= T) return LA_INV_DOC;
        if (doc_ids != nullptr) return doc_ids[pos];
        if (cu_seqlens != nullptr && n_docs > 0) {
            while (cur_doc < n_docs && pos >= cur_doc_end) {
                cur_doc++;
                cur_doc_end = (cur_doc < n_docs) ? read_cu_elem(cu_seqlens, cur_doc + 1, cu_is_i64) : T;
            }
            return cur_doc;
        }
        return 0;
    };

    const bool fast_256 =
        (c0 + 16 <= C) && ((C & 15) == 0) &&
        (((uintptr_t)x & 31u) == 0u) && (((uintptr_t)y & 31u) == 0u) &&
        (b == nullptr || ((uintptr_t)b & 31u) == 0u) &&
        (((uintptr_t)w & 31u) == 0u);

    if (fast_256) {
        u32x8 bv = (b != nullptr) ? ld_global_256_ef(b + c0) : u32x8{0, 0, 0, 0, 0, 0, 0, 0};
        u32x8 w0, w1, w2, w3;
        if (w_is_kc) {
            w0 = ld_global_256_ef(w + (int64_t)0 * C + c0);
            w1 = ld_global_256_ef(w + (int64_t)1 * C + c0);
            w2 = ld_global_256_ef(w + (int64_t)2 * C + c0);
            w3 = ld_global_256_ef(w + (int64_t)3 * C + c0);
        } else {
             // [C, 4]: 4 consecutive channels = 16 BF16 = one 256-bit load; tap 3 is lag 0, tap 0 is lag 3!
            u32x8 g0 = ld_global_256_ef(w + (int64_t)(c0 + 0) * 4);
            u32x8 g1 = ld_global_256_ef(w + (int64_t)(c0 + 4) * 4);
            u32x8 g2 = ld_global_256_ef(w + (int64_t)(c0 + 8) * 4);
            u32x8 g3 = ld_global_256_ef(w + (int64_t)(c0 + 12) * 4);
            auto unpack_pair = [&](uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1,
                                   uint32_t& o0, uint32_t& o1, uint32_t& o2, uint32_t& o3) {
                o3 = (a0 & 0xffffu) | ((b0 & 0xffffu) << 16);
                o2 = (a0 >> 16)     | (b0 & 0xffff0000u);
                o1 = (a1 & 0xffffu) | ((b1 & 0xffffu) << 16);
                o0 = (a1 >> 16)     | (b1 & 0xffff0000u);
            };
            unpack_pair(g0.x0, g0.x1, g0.x2, g0.x3, w0.x0, w1.x0, w2.x0, w3.x0);
            unpack_pair(g0.x4, g0.x5, g0.x6, g0.x7, w0.x1, w1.x1, w2.x1, w3.x1);
            unpack_pair(g1.x0, g1.x1, g1.x2, g1.x3, w0.x2, w1.x2, w2.x2, w3.x2);
            unpack_pair(g1.x4, g1.x5, g1.x6, g1.x7, w0.x3, w1.x3, w2.x3, w3.x3);
            unpack_pair(g2.x0, g2.x1, g2.x2, g2.x3, w0.x4, w1.x4, w2.x4, w3.x4);
            unpack_pair(g2.x4, g2.x5, g2.x6, g2.x7, w0.x5, w1.x5, w2.x5, w3.x5);
            unpack_pair(g3.x0, g3.x1, g3.x2, g3.x3, w0.x6, w1.x6, w2.x6, w3.x6);
            unpack_pair(g3.x4, g3.x5, g3.x6, g3.x7, w0.x7, w1.x7, w2.x7, w3.x7);
        }

         // Preload x[t_start-3], x[t_start-2], x[t_start-1] in chronological order for cursor!
        u32x8 x0 = {0, 0, 0, 0, 0, 0, 0, 0};
        u32x8 x1 = {0, 0, 0, 0, 0, 0, 0, 0};
        u32x8 x2 = {0, 0, 0, 0, 0, 0, 0, 0};
        u32x8 x3 = {0, 0, 0, 0, 0, 0, 0, 0};
        int32_t id2 = doc_at(t_start - 3);
        if (id2 != LA_INV_DOC) x2 = ld_global_256_ef(x + (int64_t)(t_start - 3) * C + c0);
        int32_t id1 = doc_at(t_start - 2);
        if (id1 != LA_INV_DOC) x1 = ld_global_256_ef(x + (int64_t)(t_start - 2) * C + c0);
        int32_t id0 = doc_at(t_start - 1);
        if (id0 != LA_INV_DOC) x0 = ld_global_256_ef(x + (int64_t)(t_start - 1) * C + c0);
        int32_t id3 = LA_INV_DOC;

        for (int t = t_start; t < t_end; ++t) {
            x3 = x2;
            x2 = x1;
            x1 = x0;
            id3 = id2;
            id2 = id1;
            id1 = id0;
            id0 = doc_at(t);
            x0 = ld_global_256_ef(x + (int64_t)t * C + c0);
            bool m1 = (id1 == id0), m2 = (id2 == id0), m3 = (id3 == id0);

            u32x8 op;
            op.x0 = conv_step_pair_k4(bv.x0, x0.x0, x1.x0, x2.x0, x3.x0, w0.x0, w1.x0, w2.x0, w3.x0, m1, m2, m3, apply_silu);
            op.x1 = conv_step_pair_k4(bv.x1, x0.x1, x1.x1, x2.x1, x3.x1, w0.x1, w1.x1, w2.x1, w3.x1, m1, m2, m3, apply_silu);
            op.x2 = conv_step_pair_k4(bv.x2, x0.x2, x1.x2, x2.x2, x3.x2, w0.x2, w1.x2, w2.x2, w3.x2, m1, m2, m3, apply_silu);
            op.x3 = conv_step_pair_k4(bv.x3, x0.x3, x1.x3, x2.x3, x3.x3, w0.x3, w1.x3, w2.x3, w3.x3, m1, m2, m3, apply_silu);
            op.x4 = conv_step_pair_k4(bv.x4, x0.x4, x1.x4, x2.x4, x3.x4, w0.x4, w1.x4, w2.x4, w3.x4, m1, m2, m3, apply_silu);
            op.x5 = conv_step_pair_k4(bv.x5, x0.x5, x1.x5, x2.x5, x3.x5, w0.x5, w1.x5, w2.x5, w3.x5, m1, m2, m3, apply_silu);
            op.x6 = conv_step_pair_k4(bv.x6, x0.x6, x1.x6, x2.x6, x3.x6, w0.x6, w1.x6, w2.x6, w3.x6, m1, m2, m3, apply_silu);
            op.x7 = conv_step_pair_k4(bv.x7, x0.x7, x1.x7, x2.x7, x3.x7, w0.x7, w1.x7, w2.x7, w3.x7, m1, m2, m3, apply_silu);
            st_global_256_ef(y + (int64_t)t * C + c0, op);
        }
        return;
    }

     // Predicated tail / unaligned C path (same kernel, zero fallback dispatch!)
    int n_ch = min(16, C - c0);
    for (int i = 0; i < n_ch; ++i) {
        int c = c0 + i;
        float bv_s = (b != nullptr) ? __bfloat162float(b[c]) : 0.0f;
        float ww0 = w_is_kc ? __bfloat162float(w[(int64_t)0 * C + c]) : __bfloat162float(w[(int64_t)c * 4 + 3]);
        float ww1 = w_is_kc ? __bfloat162float(w[(int64_t)1 * C + c]) : __bfloat162float(w[(int64_t)c * 4 + 2]);
        float ww2 = w_is_kc ? __bfloat162float(w[(int64_t)2 * C + c]) : __bfloat162float(w[(int64_t)c * 4 + 1]);
        float ww3 = w_is_kc ? __bfloat162float(w[(int64_t)3 * C + c]) : __bfloat162float(w[(int64_t)c * 4 + 0]);

        int ld = 0, lde = T;
        if (doc_ids == nullptr && cu_seqlens != nullptr && n_docs > 0) {
            int pi = max(0, t_start - 3);
            ld = find_doc_id_cu(pi, cu_seqlens, n_docs, cu_is_i64);
            lde = read_cu_elem(cu_seqlens, ld + 1, cu_is_i64);
        }
        auto ldoc = [&](int pos) -> int32_t {
            if (pos < 0 || pos >= T) return LA_INV_DOC;
            if (doc_ids != nullptr) return doc_ids[pos];
            if (cu_seqlens != nullptr && n_docs > 0) {
                while (ld < n_docs && pos >= lde) {
                    ld++;
                    lde = (ld < n_docs) ? read_cu_elem(cu_seqlens, ld + 1, cu_is_i64) : T;
                }
                return ld;
            }
            return 0;
        };
        int32_t id2 = ldoc(t_start - 3);
        float xx2 = (id2 != LA_INV_DOC) ? __bfloat162float(x[(int64_t)(t_start - 3) * C + c]) : 0.0f;
        int32_t id1 = ldoc(t_start - 2);
        float xx1 = (id1 != LA_INV_DOC) ? __bfloat162float(x[(int64_t)(t_start - 2) * C + c]) : 0.0f;
        int32_t id0 = ldoc(t_start - 1);
        float xx0 = (id0 != LA_INV_DOC) ? __bfloat162float(x[(int64_t)(t_start - 1) * C + c]) : 0.0f;
        int32_t id3 = LA_INV_DOC;
        float xx3 = 0.0f;
        for (int t = t_start; t < t_end; ++t) {
            xx3 = xx2;
            xx2 = xx1;
            xx1 = xx0;
            id3 = id2;
            id2 = id1;
            id1 = id0;
            id0 = ldoc(t);
            xx0 = __bfloat162float(x[(int64_t)t * C + c]);
            float acc = __fmaf_rn(xx0, ww0, bv_s);
            if (id1 == id0) acc = __fmaf_rn(xx1, ww1, acc);
            if (id2 == id0) acc = __fmaf_rn(xx2, ww2, acc);
            if (id3 == id0) acc = __fmaf_rn(xx3, ww3, acc);
            if (apply_silu) acc = fast_silu_f32(acc);
            y[(int64_t)t * C + c] = __float2bfloat16(acc);
        }
    }
}

 // ============================================================================
 // 1B. GENERAL 256-BIT RAGGED CAUSAL CONV1D + SILU FWD (ARBITRARY K >= 1, C)
 // ============================================================================
extern "C" __global__ void mt_causal_conv1d_fwd(
    const __nv_bfloat16* __restrict__ x, // [T, C]
    const __nv_bfloat16* __restrict__ w, // [C, K] (w_is_kc=0) or [K, C] (w_is_kc=1)
    const __nv_bfloat16* __restrict__ b, // optional [C]
    const void* __restrict__ cu_seqlens, // optional [n_docs + 1]
    const int32_t* __restrict__ doc_ids, // optional [T]
    __nv_bfloat16* __restrict__ y, // [T, C]
    int T, int C, int K, int apply_silu, int n_docs, int cu_is_i64, int w_is_kc
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int32_t dcur = get_doc_id_at(t, cu_seqlens, doc_ids, n_docs, cu_is_i64);

    __shared__ int s_valid[64];
    int k_smem = min(K, 64);
    for (int j = tid; j < k_smem; j += bdim) {
        int p = t - j;
        s_valid[j] = (p >= 0 && get_doc_id_at(p, cu_seqlens, doc_ids, n_docs, cu_is_i64) == dcur) ? 1 : 0;
    }
    __syncthreads();

    const bool aligned_256 =
        ((C & 15) == 0) &&
        (((uintptr_t)x & 31u) == 0u) && (((uintptr_t)y & 31u) == 0u) &&
        (b == nullptr || ((uintptr_t)b & 31u) == 0u) &&
        (!w_is_kc || ((uintptr_t)w & 31u) == 0u);

    int n_vec16 = aligned_256 ? (C >> 4) : 0;
    for (int blk = tid; blk < n_vec16; blk += bdim) {
        int c0 = blk * 16;
        float acc[16];
        if (b != nullptr) {
            ptx_unpack_bf16x16(ld_global_256_ef(b + c0), acc);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
        }
        for (int j = 0; j < K; ++j) {
            bool ok = (j < 64) ? (s_valid[j] != 0)
                               : (t - j >= 0 && get_doc_id_at(t - j, cu_seqlens, doc_ids, n_docs, cu_is_i64) == dcur);
            if (!ok) continue;
            float xv[16];
            ptx_unpack_bf16x16(ld_global_256_ef(x + (int64_t)(t - j) * C + c0), xv);
            if (w_is_kc) {
                float wv[16];
                ptx_unpack_bf16x16(ld_global_256_ef(w + (int64_t)j * C + c0), wv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc[i] = __fmaf_rn(xv[i], wv[i], acc[i]);
            } else {
                int tap = K - 1 - j;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc[i] = __fmaf_rn(xv[i], __bfloat162float(w[(int64_t)(c0 + i) * K + tap]), acc[i]);
                }
            }
        }
        if (apply_silu) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = fast_silu_f32(acc[i]);
        }
        st_global_256_ef(y + (int64_t)t * C + c0, ptx_pack_bf16x16(acc));
    }

     // Predicated tail for unaligned / non-multiple-of-16 C
    for (int c = n_vec16 * 16 + tid; c < C; c += bdim) {
        float acc = (b != nullptr) ? __bfloat162float(b[c]) : 0.0f;
        for (int j = 0; j < K; ++j) {
            bool ok = (j < 64) ? (s_valid[j] != 0)
                               : (t - j >= 0 && get_doc_id_at(t - j, cu_seqlens, doc_ids, n_docs, cu_is_i64) == dcur);
            if (!ok) continue;
            float wv = w_is_kc ? __bfloat162float(w[(int64_t)j * C + c])
                               : __bfloat162float(w[(int64_t)c * K + (K - 1 - j)]);
            acc = __fmaf_rn(__bfloat162float(x[(int64_t)(t - j) * C + c]), wv, acc);
        }
        if (apply_silu) acc = fast_silu_f32(acc);
        y[(int64_t)t * C + c] = __float2bfloat16(acc);
    }
}
