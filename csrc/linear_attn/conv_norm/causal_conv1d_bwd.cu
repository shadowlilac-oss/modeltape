 // SM121A (Blackwell GB10) Ragged CausalConv1d + SiLU Backward (K=4 sliding-ring & arbitrary K).
 // Uses 0-stack sliding-register-ring for K=4 and 128-bit REDG.E.ADD.F32x4 weight/bias grad reductions.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "linear_attn/conv_norm/conv_doc.cuh"

 // ============================================================================
 // 1C. ULTRA-FAST 0-STACK SLIDING-REGISTER-RING K=4 CONV1D + SILU BWD (REDG.F32x4)
 // ============================================================================
extern "C" __global__ void mt_causal_conv1d_bwd_k4(
    const __nv_bfloat16* __restrict__ dy, // [T, C]
    const __nv_bfloat16* __restrict__ x, // [T, C]
    const __nv_bfloat16* __restrict__ w, // [C, 4] (w_is_kc=0) or [4, C] (w_is_kc=1)
    const __nv_bfloat16* __restrict__ b, // optional [C]
    const void* __restrict__ cu_seqlens, // optional [n_docs + 1]
    const int32_t* __restrict__ doc_ids, // optional [T]
    __nv_bfloat16* __restrict__ dx, // [T, C]
    float* __restrict__ dw, // [C, 4] or [4, C] (zeroed before launch)
    float* __restrict__ db, // optional [C] (zeroed before launch)
    int T, int C, int apply_silu, int n_docs, int cu_is_i64, int w_is_kc, int T_chunk
) {
    int c0 = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (c0 >= C) return;
    int t_start = blockIdx.x * T_chunk;
    int t_end = min(T, t_start + T_chunk);
    if (t_start >= t_end) return;

    int cur_doc = 0, cur_doc_end = T;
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

    const bool fast_v4 =
        (c0 + 4 <= C) && ((C & 3) == 0) &&
        (((uintptr_t)x & 7u) == 0u) && (((uintptr_t)dy & 7u) == 0u) && (((uintptr_t)dx & 7u) == 0u) &&
        (b == nullptr || ((uintptr_t)b & 7u) == 0u) &&
        (w_is_kc ? (((uintptr_t)w & 7u) == 0u) : (((uintptr_t)w & 31u) == 0u)) &&
        (((uintptr_t)dw & 15u) == 0u) &&
        (db == nullptr || ((uintptr_t)db & 15u) == 0u);

    float bv[4] = {0, 0, 0, 0};
    float w0[4] = {0, 0, 0, 0}, w1[4] = {0, 0, 0, 0}, w2[4] = {0, 0, 0, 0}, w3[4] = {0, 0, 0, 0};
    if (fast_v4) {
        if (b != nullptr) {
            uint2 bp = *reinterpret_cast<const uint2*>(b + c0);
            bf16x2_to_f32x2(bp.x, bv[0], bv[1]);
            bf16x2_to_f32x2(bp.y, bv[2], bv[3]);
        }
        if (w_is_kc) {
            uint2 p0 = *reinterpret_cast<const uint2*>(w + (int64_t)0 * C + c0);
            uint2 p1 = *reinterpret_cast<const uint2*>(w + (int64_t)1 * C + c0);
            uint2 p2 = *reinterpret_cast<const uint2*>(w + (int64_t)2 * C + c0);
            uint2 p3 = *reinterpret_cast<const uint2*>(w + (int64_t)3 * C + c0);
            bf16x2_to_f32x2(p0.x, w0[0], w0[1]);
            bf16x2_to_f32x2(p0.y, w0[2], w0[3]);
            bf16x2_to_f32x2(p1.x, w1[0], w1[1]);
            bf16x2_to_f32x2(p1.y, w1[2], w1[3]);
            bf16x2_to_f32x2(p2.x, w2[0], w2[1]);
            bf16x2_to_f32x2(p2.y, w2[2], w2[3]);
            bf16x2_to_f32x2(p3.x, w3[0], w3[1]);
            bf16x2_to_f32x2(p3.y, w3[2], w3[3]);
        } else {
            u32x8 wp = ld_global_256_ef(w + (int64_t)c0 * 4);
            bf16x2_to_f32x2(wp.x0, w3[0], w2[0]);
            bf16x2_to_f32x2(wp.x1, w1[0], w0[0]);
            bf16x2_to_f32x2(wp.x2, w3[1], w2[1]);
            bf16x2_to_f32x2(wp.x3, w1[1], w0[1]);
            bf16x2_to_f32x2(wp.x4, w3[2], w2[2]);
            bf16x2_to_f32x2(wp.x5, w1[2], w0[2]);
            bf16x2_to_f32x2(wp.x6, w3[3], w2[3]);
            bf16x2_to_f32x2(wp.x7, w1[3], w0[3]);
        }
    } else {
        int n_ch = min(4, C - c0);
        for (int i = 0; i < n_ch; ++i) {
            int c = c0 + i;
            if (b != nullptr) bv[i] = __bfloat162float(b[c]);
            w0[i] = w_is_kc ? __bfloat162float(w[(int64_t)0 * C + c]) : __bfloat162float(w[(int64_t)c * 4 + 3]);
            w1[i] = w_is_kc ? __bfloat162float(w[(int64_t)1 * C + c]) : __bfloat162float(w[(int64_t)c * 4 + 2]);
            w2[i] = w_is_kc ? __bfloat162float(w[(int64_t)2 * C + c]) : __bfloat162float(w[(int64_t)c * 4 + 1]);
            w3[i] = w_is_kc ? __bfloat162float(w[(int64_t)3 * C + c]) : __bfloat162float(w[(int64_t)c * 4 + 0]);
        }
    }

    float dw0[4] = {0,0,0,0}, dw1[4] = {0,0,0,0}, dw2[4] = {0,0,0,0}, dw3[4] = {0,0,0,0};
    float db_acc[4] = {0,0,0,0};

    float x0[4] = {0,0,0,0}, x1[4] = {0,0,0,0}, x2[4] = {0,0,0,0}, x3[4] = {0,0,0,0};
    int32_t id0 = LA_INV_DOC, id1 = LA_INV_DOC, id2 = LA_INV_DOC, id3 = LA_INV_DOC;
    auto load_x_slot = [&](int pos, float dst[4], int32_t& id_out) {
        id_out = doc_at(pos);
        if (id_out != LA_INV_DOC) {
            if (fast_v4) {
                uint2 xp = *reinterpret_cast<const uint2*>(x + (int64_t)pos * C + c0);
                bf16x2_to_f32x2(xp.x, dst[0], dst[1]);
                bf16x2_to_f32x2(xp.y, dst[2], dst[3]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    dst[i] = (c0 + i < C) ? __bfloat162float(x[(int64_t)pos * C + c0 + i]) : 0.0f;
            }
        } else {
            dst[0] = dst[1] = dst[2] = dst[3] = 0.0f;
        }
    };
    load_x_slot(t_start - 3, x2, id2);
    load_x_slot(t_start - 2, x1, id1);
    load_x_slot(t_start - 1, x0, id0);

    float dc0[4] = {0,0,0,0}, dc1[4] = {0,0,0,0}, dc2[4] = {0,0,0,0}, dc3[4] = {0,0,0,0};
    int32_t did0 = LA_INV_DOC, did1 = LA_INV_DOC, did2 = LA_INV_DOC, did3 = LA_INV_DOC;

    for (int p = t_start; p < t_end + 3; ++p) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x3[i] = x2[i];
            x2[i] = x1[i];
            x1[i] = x0[i];
        }
        id3 = id2;
        id2 = id1;
        id1 = id0;

        float dc_cur[4] = {0, 0, 0, 0};
        if (p < T) {
            load_x_slot(p, x0, id0);
            float dyo[4];
            if (fast_v4) {
                uint2 dyp = *reinterpret_cast<const uint2*>(dy + (int64_t)p * C + c0);
                bf16x2_to_f32x2(dyp.x, dyo[0], dyo[1]);
                bf16x2_to_f32x2(dyp.y, dyo[2], dyo[3]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    dyo[i] = (c0 + i < C) ? __bfloat162float(dy[(int64_t)p * C + c0 + i]) : 0.0f;
            }
            bool m1 = (id1 == id0), m2 = (id2 == id0), m3 = (id3 == id0);
            if (apply_silu) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float cv = __fmaf_rn(x0[i], w0[i], bv[i]);
                    if (m1) cv = __fmaf_rn(x1[i], w1[i], cv);
                    if (m2) cv = __fmaf_rn(x2[i], w2[i], cv);
                    if (m3) cv = __fmaf_rn(x3[i], w3[i], cv);
                    float sg = fast_sigmoid_f32(cv);
                    dc_cur[i] = dyo[i] * (sg + cv * sg * (1.0f - sg));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) dc_cur[i] = dyo[i];
            }
            if (p < t_end) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    db_acc[i] += dc_cur[i];
                    dw0[i] = __fmaf_rn(dc_cur[i], x0[i], dw0[i]);
                    if (m1) dw1[i] = __fmaf_rn(dc_cur[i], x1[i], dw1[i]);
                    if (m2) dw2[i] = __fmaf_rn(dc_cur[i], x2[i], dw2[i]);
                    if (m3) dw3[i] = __fmaf_rn(dc_cur[i], x3[i], dw3[i]);
                }
            }
        } else {
            id0 = LA_INV_DOC;
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            dc3[i] = dc2[i];
            dc2[i] = dc1[i];
            dc1[i] = dc0[i];
            dc0[i] = dc_cur[i];
        }
        did3 = did2;
        did2 = did1;
        did1 = did0;
        did0 = id0;

        int t_out = p - 3;
        if (t_out >= t_start) {
            bool o1 = (did2 == did3), o2 = (did1 == did3), o3 = (did0 == did3);
            float dxv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float a = dc3[i] * w0[i];
                if (o1) a = __fmaf_rn(dc2[i], w1[i], a);
                if (o2) a = __fmaf_rn(dc1[i], w2[i], a);
                if (o3) a = __fmaf_rn(dc0[i], w3[i], a);
                dxv[i] = a;
            }
            if (fast_v4) {
                uint2 op = make_uint2(f32x2_to_bf16x2(dxv[0], dxv[1]), f32x2_to_bf16x2(dxv[2], dxv[3]));
                *reinterpret_cast<uint2*>(dx + (int64_t)t_out * C + c0) = op;
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    if (c0 + i < C) dx[(int64_t)t_out * C + c0 + i] = __float2bfloat16(dxv[i]);
                }
            }
        }
    }

    if (fast_v4) {
        if (db != nullptr) red_global_add_f32x4(db + c0, db_acc[0], db_acc[1], db_acc[2], db_acc[3]);
        if (w_is_kc) {
            red_global_add_f32x4(dw + (int64_t)0 * C + c0, dw0[0], dw0[1], dw0[2], dw0[3]);
            red_global_add_f32x4(dw + (int64_t)1 * C + c0, dw1[0], dw1[1], dw1[2], dw1[3]);
            red_global_add_f32x4(dw + (int64_t)2 * C + c0, dw2[0], dw2[1], dw2[2], dw2[3]);
            red_global_add_f32x4(dw + (int64_t)3 * C + c0, dw3[0], dw3[1], dw3[2], dw3[3]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                red_global_add_f32x4(dw + (int64_t)(c0 + i) * 4, dw3[i], dw2[i], dw1[i], dw0[i]);
            }
        }
    } else {
        int n_ch = min(4, C - c0);
        for (int i = 0; i < n_ch; ++i) {
            int c = c0 + i;
            if (db != nullptr) atomicAdd(db + c, db_acc[i]);
            if (w_is_kc) {
                atomicAdd(dw + (int64_t)0 * C + c, dw0[i]);
                atomicAdd(dw + (int64_t)1 * C + c, dw1[i]);
                atomicAdd(dw + (int64_t)2 * C + c, dw2[i]);
                atomicAdd(dw + (int64_t)3 * C + c, dw3[i]);
            } else {
                red_global_add_f32x4(dw + (int64_t)c * 4, dw3[i], dw2[i], dw1[i], dw0[i]);
            }
        }
    }
}

 // ============================================================================
 // 1D. GENERAL CAUSAL CONV1D + SILU BWD (ARBITRARY K in 1..8, REDG.F32x4!)
 // ============================================================================
extern "C" __global__ void mt_causal_conv1d_bwd(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ b,
    const void* __restrict__ cu_seqlens,
    const int32_t* __restrict__ doc_ids,
    __nv_bfloat16* __restrict__ dx,
    float* __restrict__ dw,
    float* __restrict__ db,
    int T, int C, int K, int apply_silu, int n_docs, int cu_is_i64, int w_is_kc, int T_chunk
) {
    int c0 = (blockIdx.y * blockDim.x + threadIdx.x) * 4;
    if (c0 >= C) return;
    int t_start = blockIdx.x * T_chunk;
    int t_end = min(T, t_start + T_chunk);
    if (t_start >= t_end) return;

    const bool fast_v4 =
        (c0 + 4 <= C) && ((C & 3) == 0) &&
        (((uintptr_t)x & 7u) == 0u) && (((uintptr_t)dy & 7u) == 0u) && (((uintptr_t)dx & 7u) == 0u) &&
        (b == nullptr || ((uintptr_t)b & 7u) == 0u) &&
        (w_is_kc ? (((uintptr_t)w & 7u) == 0u) : (((uintptr_t)w & 31u) == 0u)) &&
        (((uintptr_t)dw & 15u) == 0u) &&
        (db == nullptr || ((uintptr_t)db & 15u) == 0u);

    float bv[4] = {0, 0, 0, 0};
    if (b != nullptr) {
        if (fast_v4) {
            uint2 bp = *reinterpret_cast<const uint2*>(b + c0);
            bf16x2_to_f32x2(bp.x, bv[0], bv[1]);
            bf16x2_to_f32x2(bp.y, bv[2], bv[3]);
        } else {
            for (int i = 0; i < 4 && c0 + i < C; ++i) bv[i] = __bfloat162float(b[c0 + i]);
        }
    }
    float w_reg[8][4];
    float dw_acc[8][4];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        dw_acc[j][0] = dw_acc[j][1] = dw_acc[j][2] = dw_acc[j][3] = 0.0f;
        if (j < K) {
            if (w_is_kc && fast_v4) {
                uint2 wp = *reinterpret_cast<const uint2*>(w + (int64_t)j * C + c0);
                bf16x2_to_f32x2(wp.x, w_reg[j][0], w_reg[j][1]);
                bf16x2_to_f32x2(wp.y, w_reg[j][2], w_reg[j][3]);
            } else {
                int tap = K - 1 - j;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w_reg[j][i] = (c0 + i < C)
                        ? __bfloat162float(w_is_kc ? w[(int64_t)j * C + c0 + i] : w[(int64_t)(c0 + i) * K + tap])
                        : 0.0f;
                }
            }
        } else {
            w_reg[j][0] = w_reg[j][1] = w_reg[j][2] = w_reg[j][3] = 0.0f;
        }
    }
    float db_acc[4] = {0, 0, 0, 0};

    for (int t = t_start; t < t_end; ++t) {
        int32_t dcur = get_doc_id_at(t, cu_seqlens, doc_ids, n_docs, cu_is_i64);
        float dx_acc[4] = {0, 0, 0, 0};
        for (int q = 0; q < K; ++q) {
            int p = t + q;
            if (p >= T || get_doc_id_at(p, cu_seqlens, doc_ids, n_docs, cu_is_i64) != dcur) continue;
            float dyo[4];
            if (fast_v4) {
                uint2 dyp = *reinterpret_cast<const uint2*>(dy + (int64_t)p * C + c0);
                bf16x2_to_f32x2(dyp.x, dyo[0], dyo[1]);
                bf16x2_to_f32x2(dyp.y, dyo[2], dyo[3]);
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) dyo[i] = (c0 + i < C) ? __bfloat162float(dy[(int64_t)p * C + c0 + i]) : 0.0f;
            }
            float dc[4];
            if (apply_silu) {
                float cv[4] = {bv[0], bv[1], bv[2], bv[3]};
                for (int j = 0; j < K; ++j) {
                    int pj = p - j;
                    if (pj < 0 || get_doc_id_at(pj, cu_seqlens, doc_ids, n_docs, cu_is_i64) != dcur) continue;
                    float xv[4];
                    if (fast_v4) {
                        uint2 xp = *reinterpret_cast<const uint2*>(x + (int64_t)pj * C + c0);
                        bf16x2_to_f32x2(xp.x, xv[0], xv[1]);
                        bf16x2_to_f32x2(xp.y, xv[2], xv[3]);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) xv[i] = (c0 + i < C) ? __bfloat162float(x[(int64_t)pj * C + c0 + i]) : 0.0f;
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) cv[i] = __fmaf_rn(xv[i], w_reg[j][i], cv[i]);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float sg = fast_sigmoid_f32(cv[i]);
                    dc[i] = dyo[i] * (sg + cv[i] * sg * (1.0f - sg));
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 4; ++i) dc[i] = dyo[i];
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) dx_acc[i] = __fmaf_rn(dc[i], w_reg[q][i], dx_acc[i]);
            if (q == 0) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) db_acc[i] += dc[i];
                for (int j = 0; j < K; ++j) {
                    int tj = t - j;
                    if (tj < 0 || get_doc_id_at(tj, cu_seqlens, doc_ids, n_docs, cu_is_i64) != dcur) continue;
                    float xv[4];
                    if (fast_v4) {
                        uint2 xp = *reinterpret_cast<const uint2*>(x + (int64_t)tj * C + c0);
                        bf16x2_to_f32x2(xp.x, xv[0], xv[1]);
                        bf16x2_to_f32x2(xp.y, xv[2], xv[3]);
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) xv[i] = (c0 + i < C) ? __bfloat162float(x[(int64_t)tj * C + c0 + i]) : 0.0f;
                    }
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) dw_acc[j][i] = __fmaf_rn(dc[i], xv[i], dw_acc[j][i]);
                }
            }
        }
        if (fast_v4) {
            uint2 op = make_uint2(f32x2_to_bf16x2(dx_acc[0], dx_acc[1]), f32x2_to_bf16x2(dx_acc[2], dx_acc[3]));
            *reinterpret_cast<uint2*>(dx + (int64_t)t * C + c0) = op;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                if (c0 + i < C) dx[(int64_t)t * C + c0 + i] = __float2bfloat16(dx_acc[i]);
            }
        }
    }

    if (fast_v4) {
        if (db != nullptr) red_global_add_f32x4(db + c0, db_acc[0], db_acc[1], db_acc[2], db_acc[3]);
        if (w_is_kc) {
            for (int j = 0; j < K; ++j) {
                red_global_add_f32x4(dw + (int64_t)j * C + c0, dw_acc[j][0], dw_acc[j][1], dw_acc[j][2], dw_acc[j][3]);
            }
        } else {
            for (int j = 0; j < K; ++j) {
                int tap = K - 1 - j;
                #pragma unroll
                for (int i = 0; i < 4; ++i) atomicAdd(dw + (int64_t)(c0 + i) * K + tap, dw_acc[j][i]);
            }
        }
    } else {
        int n_ch = min(4, C - c0);
        for (int i = 0; i < n_ch; ++i) {
            int c = c0 + i;
            if (db != nullptr) atomicAdd(db + c, db_acc[i]);
            for (int j = 0; j < K; ++j) {
                if (w_is_kc) atomicAdd(dw + (int64_t)j * C + c, dw_acc[j][i]);
                else atomicAdd(dw + (int64_t)c * K + (K - 1 - j), dw_acc[j][i]);
            }
        }
    }
}
