// SM121A (Blackwell GB10) Low-GQA (MHA G == 1, D_k <= 256, D_v <= 256) Warp-Per-Query
// Gather-Sparse BF16 Forward & Pipelined Bulk-UBLKRED.F32 Backward.
// - D <= 128: EPL=4 (col = lane * 4) -> 100% active lanes, 2x native ptx_bf16x2_dot_acc_f32!
// - D <= 256: EPL=8 (col = lane * 8) -> full 256 support.
// - Backward: 1x 512B/1024B UBLKRED.F32 per key (pipelined wait overlapped with next key dot!)
//   via compact per-warp SMEM staging, reverse-causal LPT, NA/EF LSE store, PDL-safe, 0 B spills.
#include "attention/gather/gather_epilogue.cuh"

template <int EPL>
__device__ __forceinline__ void gs_warp_load_bf16_pk(
    const __nv_bfloat16* __restrict__ row, int col, int D, bool fast_aligned, uint32_t (&pk)[EPL / 2]
) {
    if constexpr (EPL == 4) {
        if (fast_aligned && col + 4 <= D) {
            ld_global_64(row + col, pk[0], pk[1]);
            return;
        }
    } else {
        if (fast_aligned && col + 8 <= D) {
            u32x4 v = ld_global_128_ca(row + col);
            pk[0] = v.x0;
            pk[1] = v.x1;
            pk[2] = v.x2;
            pk[3] = v.x3;
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < EPL / 2; ++i) {
        uint16_t lo = (col + 2 * i < D)     ? __bfloat16_as_ushort(row[col + 2 * i])     : 0u;
        uint16_t hi = (col + 2 * i + 1 < D) ? __bfloat16_as_ushort(row[col + 2 * i + 1]) : 0u;
        pk[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
}

template <int EPL>
__device__ __forceinline__ float gs_warp_dot_bf16_pk(
    const uint32_t (&a)[EPL / 2], const uint32_t (&b)[EPL / 2]
) {
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < EPL / 2; ++i) {
        acc = ptx_bf16x2_dot_acc_f32(a[i], b[i], acc);
    }
    return acc;
}

template <int EPL>
__device__ __forceinline__ void gs_warp_store_bf16(
    __nv_bfloat16* __restrict__ row, int col, int D, const float (&vals)[EPL], float scale
) {
    if constexpr (EPL == 4) {
        if (col + 4 <= D && ((reinterpret_cast<uintptr_t>(row + col) & 7u) == 0u)) {
            uint32_t p0 = f32x2_to_bf16x2(vals[0] * scale, vals[1] * scale);
            uint32_t p1 = f32x2_to_bf16x2(vals[2] * scale, vals[3] * scale);
            st_global_64(row + col, p0, p1);
            return;
        }
    } else {
        if (col + 8 <= D && ((reinterpret_cast<uintptr_t>(row + col) & 15u) == 0u)) {
            uint32_t p0 = f32x2_to_bf16x2(vals[0] * scale, vals[1] * scale);
            uint32_t p1 = f32x2_to_bf16x2(vals[2] * scale, vals[3] * scale);
            uint32_t p2 = f32x2_to_bf16x2(vals[4] * scale, vals[5] * scale);
            uint32_t p3 = f32x2_to_bf16x2(vals[6] * scale, vals[7] * scale);
            st_global_128_na(row + col, p0, p1, p2, p3);
            return;
        }
    }
    #pragma unroll
    for (int i = 0; i < EPL; ++i) {
        if (col + i < D) {
            row[col + i] = __float2bfloat16(vals[i] * scale);
        }
    }
}

template <int EPL>
__device__ __forceinline__ void gs_warp_red_fallback(
    float* __restrict__ dst_row, int col, int D,
    const uint32_t (&src_pk)[EPL / 2], float weight, uint64_t pol_el
) {
    #pragma unroll
    for (int i = 0; i < EPL / 2; i += 2) {
        float a0, a1, a2, a3;
        bf16x2_to_f32x2(src_pk[i], a0, a1);
        bf16x2_to_f32x2(src_pk[i + 1], a2, a3);
        int c = col + i * 2;
        if (c + 4 <= D && ((reinterpret_cast<uintptr_t>(dst_row + c) & 15u) == 0u)) {
            red_global_add_f32x4_noftz_hint(dst_row + c, weight * a0, weight * a1, weight * a2, weight * a3, pol_el);
        } else {
            if (c + 0 < D) red_global_add_f32_noftz_hint(dst_row + c + 0, weight * a0, pol_el);
            if (c + 1 < D) red_global_add_f32_noftz_hint(dst_row + c + 1, weight * a1, pol_el);
            if (c + 2 < D) red_global_add_f32_noftz_hint(dst_row + c + 2, weight * a2, pol_el);
            if (c + 3 < D) red_global_add_f32_noftz_hint(dst_row + c + 3, weight * a3, pol_el);
        }
    }
}

// ============================================================================
// 1. Low-GQA Warp-Per-Query Gather-Sparse Forward
// ============================================================================
template <int EPL>
__device__ __forceinline__ void gs_warp_fwd_impl(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const int32_t* __restrict__ indices,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ LSE_log2,
    float* __restrict__ p_teacher,
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_raw = blockIdx.x * 8 + wid;
    int hq = blockIdx.y;
    ptx_pdl_wait();
    if (q_raw >= T || hq >= H_q) {
        ptx_pdl_launch_dependents();
        return;
    }

    int q_tok = causal ? (T - 1 - q_raw) : q_raw;
    int G  = H_q / H_k;
    int hk = hq / G;
    int col = lane * EPL;
    int ds_q = (doc_start != nullptr) ? doc_start[q_tok] : 0;
    int de_q = (doc_end   != nullptr) ? doc_end[q_tok]   : T;

    constexpr int ALIGN_MASK = (EPL == 4) ? 7 : 15;
    constexpr int D_MASK     = (EPL == 4) ? 3 : 7;
    bool fast_q = ((D_k & D_MASK) == 0) && ((reinterpret_cast<uintptr_t>(Q) & ALIGN_MASK) == 0u);
    bool fast_k = ((D_k & D_MASK) == 0) && ((reinterpret_cast<uintptr_t>(K) & ALIGN_MASK) == 0u);
    bool fast_v = ((D_v & D_MASK) == 0) && ((reinterpret_cast<uintptr_t>(V) & ALIGN_MASK) == 0u);

    uint32_t q_pk[EPL / 2];
    const __nv_bfloat16* q_row = Q + (static_cast<int64_t>(q_tok) * H_q + hq) * D_k;
    gs_warp_load_bf16_pk<EPL>(q_row, col, D_k, fast_q, q_pk);

    bool has_softcap = (softcap > 0.0f);
    float inv_softcap = has_softcap ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    float q_mul = has_softcap ? (sm_scale * inv_softcap) : (sm_scale * LOG2E_F);

    float m = -1e30f;
    float l = 0.0f;
    if (sink != nullptr) {
        m = __bfloat162float(sink[hq]) * LOG2E_F;
        l = 1.0f;
    }
    float o_acc[EPL];
    #pragma unroll
    for (int i = 0; i < EPL; ++i) o_acc[i] = 0.0f;

    const int32_t* idx_row = gs_idx_row_ptr(indices, idx_has_head, q_tok, H_k, hk, K_sp);
    int64_t k_stride_tok = static_cast<int64_t>(H_k) * D_k;
    int64_t v_stride_tok = static_cast<int64_t>(H_k) * D_v;
    const __nv_bfloat16* k_head_base = K + static_cast<int64_t>(hk) * D_k;
    const __nv_bfloat16* v_head_base = V + static_cast<int64_t>(hk) * D_v;
    int min_win = (window_size > 0) ? (q_tok - window_size + 1) : -1;

    extern __shared__ float s_scores_all[];
    bool cache_pt = (p_teacher != nullptr && K_sp <= 1024);
    float* s_scores = cache_pt ? (s_scores_all + wid * K_sp) : nullptr;
    if (cache_pt) {
        for (int j = lane; j < K_sp; j += 32) s_scores[j] = -1e30f;
    }

    for (int k0 = 0; k0 < K_sp; k0 += 32) {
        int my_tok = gs_load_valid_tok(
            idx_row, k0 + lane, K_sp, T, ds_q, de_q, causal, q_tok, window_size, min_win
        );
        uint32_t valid_mask = __ballot_sync(0xffffffffu, my_tok >= 0);
        while (valid_mask) {
            int j = __ffs(valid_mask) - 1;
            valid_mask &= valid_mask - 1u;
            int tok = __shfl_sync(0xffffffffu, my_tok, j);

            uint32_t k_pk[EPL / 2];
            gs_warp_load_bf16_pk<EPL>(k_head_base + static_cast<int64_t>(tok) * k_stride_tok, col, D_k, fast_k, k_pk);
            float dot = (col < D_k) ? gs_warp_dot_bf16_pk<EPL>(q_pk, k_pk) : 0.0f;
            dot = warp_reduce_sum(dot) * q_mul;
            float s_log2 = has_softcap ? (softcap_log2 * fast_tanh_f32(dot)) : dot;
            if (cache_pt && lane == 0) s_scores[k0 + j] = s_log2;

            float p;
            if (s_log2 > m) {
                float alpha = (m > -1e20f) ? fast_ex2_f32(m - s_log2) : 0.0f;
                l = l * alpha + 1.0f;
                #pragma unroll
                for (int i = 0; i < EPL; ++i) o_acc[i] *= alpha;
                m = s_log2;
                p = 1.0f;
            } else {
                float diff = s_log2 - m;
                if (diff < -24.0f) continue;
                p = fast_ex2_f32(diff);
                l += p;
            }

            if (col < D_v) {
                uint32_t v_pk[EPL / 2];
                gs_warp_load_bf16_pk<EPL>(v_head_base + static_cast<int64_t>(tok) * v_stride_tok, col, D_v, fast_v, v_pk);
                #pragma unroll
                for (int i = 0; i < EPL / 2; ++i) {
                    float v0, v1;
                    bf16x2_to_f32x2(v_pk[i], v0, v1);
                    o_acc[2 * i]     = __fmaf_rn(p, v0, o_acc[2 * i]);
                    o_acc[2 * i + 1] = __fmaf_rn(p, v1, o_acc[2 * i + 1]);
                }
            }
        }
    }

    float inv_l = (l > 1e-20f) ? attn_rcp_f32(l) : 0.0f;
    float lse = (l > 1e-20f) ? (m + attn_lg2_f32(l)) : -1e30f;
    __nv_bfloat16* o_row = O_out + (static_cast<int64_t>(q_tok) * H_q + hq) * D_v;
    gs_warp_store_bf16<EPL>(o_row, col, D_v, o_acc, inv_l);
    if (lane == 0) {
        st_global_f32_na_ef(&LSE_log2[static_cast<int64_t>(q_tok) * H_q + hq], lse);
    }

    if (p_teacher != nullptr && l > 1e-20f) {
        uint64_t pol_el = ptx_createpolicy_l2_evict_last();
        float* pt_row = p_teacher + static_cast<int64_t>(q_tok) * K_sp;
        if (cache_pt) {
            __syncwarp();
            for (int gk = lane; gk < K_sp; gk += 32) {
                float diff = s_scores[gk] - lse;
                if (diff >= -24.0f) {
                    float pv = fast_ex2_f32(diff);
                    if (pv > 0.0f) red_global_add_f32_noftz_hint(pt_row + gk, pv, pol_el);
                }
            }
        } else {
            for (int k0 = 0; k0 < K_sp; k0 += 32) {
                int my_tok = gs_load_valid_tok(
                    idx_row, k0 + lane, K_sp, T, ds_q, de_q, causal, q_tok, window_size, min_win
                );
                uint32_t valid_mask = __ballot_sync(0xffffffffu, my_tok >= 0);
                while (valid_mask) {
                    int j = __ffs(valid_mask) - 1;
                    valid_mask &= valid_mask - 1u;
                    int tok = __shfl_sync(0xffffffffu, my_tok, j);
                    uint32_t k_pk[EPL / 2];
                    gs_warp_load_bf16_pk<EPL>(k_head_base + static_cast<int64_t>(tok) * k_stride_tok, col, D_k, fast_k, k_pk);
                    float dot = (col < D_k) ? gs_warp_dot_bf16_pk<EPL>(q_pk, k_pk) : 0.0f;
                    dot = warp_reduce_sum(dot) * q_mul;
                    float s_log2 = has_softcap ? (softcap_log2 * fast_tanh_f32(dot)) : dot;
                    float diff = s_log2 - lse;
                    if (lane == 0 && diff >= -24.0f) {
                        float pv = fast_ex2_f32(diff);
                        if (pv > 0.0f) red_global_add_f32_noftz_hint(pt_row + k0 + j, pv, pol_el);
                    }
                }
            }
        }
    }
    ptx_pdl_launch_dependents();
}

// ============================================================================
// 2. Low-GQA Warp-Per-Query Gather-Sparse Backward (Pipelined 1D UBLKRED.F32!)
// ============================================================================
template <int EPL>
__device__ __forceinline__ void gs_warp_bwd_f32_impl(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const int32_t* __restrict__ indices,
    const float* __restrict__ LSE_log2,
    const float* __restrict__ Delta,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    float* __restrict__ dK_f32,
    float* __restrict__ dV_f32,
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    constexpr int ROW_MAX = EPL * 32;
    __shared__ __align__(128) float sStage[8 * 2 * ROW_MAX];
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int q_raw = blockIdx.x * 8 + wid;
    int hq = blockIdx.y;
    ptx_pdl_wait();
    if (q_raw >= T || hq >= H_q) {
        ptx_pdl_launch_dependents();
        return;
    }

    int q_tok = causal ? (T - 1 - q_raw) : q_raw;
    int G  = H_q / H_k;
    int hk = hq / G;
    int col = lane * EPL;
    int ds_q = (doc_start != nullptr) ? doc_start[q_tok] : 0;
    int de_q = (doc_end   != nullptr) ? doc_end[q_tok]   : T;

    int64_t th = static_cast<int64_t>(q_tok) * H_q + hq;
    float lse   = LSE_log2[th];
    float delta = Delta[th];

    constexpr int ALIGN_MASK = (EPL == 4) ? 7 : 15;
    constexpr int D_MASK     = (EPL == 4) ? 3 : 7;
    bool fast_q  = ((D_k & D_MASK) == 0) && ((reinterpret_cast<uintptr_t>(Q)  & ALIGN_MASK) == 0u);
    bool fast_k  = ((D_k & D_MASK) == 0) && ((reinterpret_cast<uintptr_t>(K)  & ALIGN_MASK) == 0u);
    bool fast_v  = ((D_v & D_MASK) == 0) && ((reinterpret_cast<uintptr_t>(V)  & ALIGN_MASK) == 0u);
    bool fast_do = ((D_v & D_MASK) == 0) && ((reinterpret_cast<uintptr_t>(dO) & ALIGN_MASK) == 0u);

    uint32_t q_pk[EPL / 2], do_pk[EPL / 2];
    gs_warp_load_bf16_pk<EPL>(Q  + th * D_k, col, D_k, fast_q,  q_pk);
    gs_warp_load_bf16_pk<EPL>(dO + th * D_v, col, D_v, fast_do, do_pk);
    float dq_acc[EPL];
    #pragma unroll
    for (int i = 0; i < EPL; ++i) dq_acc[i] = 0.0f;

    bool has_softcap = (softcap > 0.0f);
    float inv_softcap   = has_softcap ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
    float sm_scale_log2 = sm_scale * LOG2E_F;

    const int32_t* idx_row = gs_idx_row_ptr(indices, idx_has_head, q_tok, H_k, hk, K_sp);
    int64_t k_stride_tok = static_cast<int64_t>(H_k) * D_k;
    int64_t v_stride_tok = static_cast<int64_t>(H_k) * D_v;
    const __nv_bfloat16* k_head_base = K + static_cast<int64_t>(hk) * D_k;
    const __nv_bfloat16* v_head_base = V + static_cast<int64_t>(hk) * D_v;
    int min_win = (window_size > 0) ? (q_tok - window_size + 1) : -1;

    float* dk_f32_base = dK_f32 + static_cast<int64_t>(hk) * D_k;
    float* dv_f32_base = dV_f32 + static_cast<int64_t>(hk) * D_v;
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();

    bool ublk_dk = ((D_k & 3) == 0) && ((reinterpret_cast<uintptr_t>(dK_f32) & 15u) == 0u);
    bool ublk_dv = ((D_v & 3) == 0) && ((reinterpret_cast<uintptr_t>(dV_f32) & 15u) == 0u);
    bool use_ublk = ublk_dk && ublk_dv;
    float* sK_w = sStage + wid * (2 * ROW_MAX);
    float* sV_w = sK_w + ROW_MAX;
    uint32_t sK_w_saddr = ptx_smem_u32(sK_w);
    uint32_t sV_w_saddr = ptx_smem_u32(sV_w);
    uint32_t dk_nbytes = static_cast<uint32_t>(D_k * 4);
    uint32_t dv_nbytes = static_cast<uint32_t>(D_v * 4);

    if (lse > -1e20f) {
        for (int k0 = 0; k0 < K_sp; k0 += 32) {
            int my_tok = gs_load_valid_tok(
                idx_row, k0 + lane, K_sp, T, ds_q, de_q, causal, q_tok, window_size, min_win
            );
            uint32_t valid_mask = __ballot_sync(0xffffffffu, my_tok >= 0);
            while (valid_mask) {
                int j = __ffs(valid_mask) - 1;
                valid_mask &= valid_mask - 1u;
                int tok = __shfl_sync(0xffffffffu, my_tok, j);

                uint32_t k_pk[EPL / 2];
                gs_warp_load_bf16_pk<EPL>(k_head_base + static_cast<int64_t>(tok) * k_stride_tok, col, D_k, fast_k, k_pk);
                float dot = (col < D_k) ? gs_warp_dot_bf16_pk<EPL>(q_pk, k_pk) : 0.0f;
                dot = warp_reduce_sum(dot);

                float s_log2;
                float cap_deriv = 1.0f;
                if (has_softcap) {
                    s_log2 = gs_softcap_tanh_log2_deriv((dot * sm_scale) * inv_softcap, softcap_log2, cap_deriv);
                } else {
                    s_log2 = dot * sm_scale_log2;
                }
                float diff = s_log2 - lse;
                if (diff < -24.0f) continue;
                float p = fast_ex2_f32(diff);

                uint32_t v_pk[EPL / 2];
                gs_warp_load_bf16_pk<EPL>(v_head_base + static_cast<int64_t>(tok) * v_stride_tok, col, D_v, fast_v, v_pk);
                float dp = (col < D_v) ? gs_warp_dot_bf16_pk<EPL>(do_pk, v_pk) : 0.0f;
                dp = warp_reduce_sum(dp);

                float ds = p * cap_deriv * (dp - delta) * sm_scale;
                if (col < D_k) {
                    #pragma unroll
                    for (int i = 0; i < EPL / 2; ++i) {
                        float k0v, k1v;
                        bf16x2_to_f32x2(k_pk[i], k0v, k1v);
                        dq_acc[2 * i]     = __fmaf_rn(ds, k0v, dq_acc[2 * i]);
                        dq_acc[2 * i + 1] = __fmaf_rn(ds, k1v, dq_acc[2 * i + 1]);
                    }
                }
                if (use_ublk) {
                    if (ptx_elect_sync()) ptx_tma_bulk_wait_read<0>();
                    ptx_bar_warp_sync();
                    if (col < D_k) {
                        #pragma unroll
                        for (int i = 0; i < EPL / 2; ++i) {
                            float q0, q1;
                            bf16x2_to_f32x2(q_pk[i], q0, q1);
                            *reinterpret_cast<float2*>(&sK_w[col + 2 * i]) = make_float2(ds * q0, ds * q1);
                        }
                    }
                    if (col < D_v) {
                        #pragma unroll
                        for (int i = 0; i < EPL / 2; ++i) {
                            float o0, o1;
                            bf16x2_to_f32x2(do_pk[i], o0, o1);
                            *reinterpret_cast<float2*>(&sV_w[col + 2 * i]) = make_float2(p * o0, p * o1);
                        }
                    }
                    ptx_fence_proxy_async_cta();
                    ptx_bar_warp_sync();
                    if (ptx_elect_sync()) {
                        if (ds != 0.0f) {
                            ptx_tma_reduce_add_f32_hint(
                                dk_f32_base + static_cast<int64_t>(tok) * k_stride_tok, sK_w_saddr, dk_nbytes, pol_el
                            );
                        }
                        ptx_tma_reduce_add_f32_hint(
                            dv_f32_base + static_cast<int64_t>(tok) * v_stride_tok, sV_w_saddr, dv_nbytes, pol_el
                        );
                        ptx_tma_bulk_commit();
                    }
                } else {
                    if (col < D_k && ds != 0.0f) {
                        gs_warp_red_fallback<EPL>(
                            dk_f32_base + static_cast<int64_t>(tok) * k_stride_tok, col, D_k, q_pk, ds, pol_el
                        );
                    }
                    if (col < D_v) {
                        gs_warp_red_fallback<EPL>(
                            dv_f32_base + static_cast<int64_t>(tok) * v_stride_tok, col, D_v, do_pk, p, pol_el
                        );
                    }
                }
            }
        }
        if (use_ublk) {
            gs_scatter_bulk_drain();
        }
    }

    ptx_pdl_launch_dependents();
    gs_warp_store_bf16<EPL>(dQ_out + th * D_k, col, D_k, dq_acc, 1.0f);
}

extern "C" __global__ __launch_bounds__(256, 4) void mt_attn_gs_warp_fwd(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const int32_t* indices, const __nv_bfloat16* sink, const int32_t* doc_start, const int32_t* doc_end,
    __nv_bfloat16* O_out, float* LSE_log2, float* p_teacher,
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    gs_warp_fwd_impl<4>(
        Q, K, V, indices, sink, doc_start, doc_end, O_out, LSE_log2, p_teacher,
        T, H_q, H_k, D_k, D_v, K_sp, idx_has_head, causal, window_size, sm_scale, softcap
    );
}

extern "C" __global__ __launch_bounds__(256, 4) void mt_attn_gs_warp_fwd_256(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V,
    const int32_t* indices, const __nv_bfloat16* sink, const int32_t* doc_start, const int32_t* doc_end,
    __nv_bfloat16* O_out, float* LSE_log2, float* p_teacher,
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    gs_warp_fwd_impl<8>(
        Q, K, V, indices, sink, doc_start, doc_end, O_out, LSE_log2, p_teacher,
        T, H_q, H_k, D_k, D_v, K_sp, idx_has_head, causal, window_size, sm_scale, softcap
    );
}

extern "C" __global__ __launch_bounds__(256, 2) void mt_attn_gs_warp_bwd_f32(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, const __nv_bfloat16* dO,
    const int32_t* indices, const float* LSE_log2, const float* Delta,
    const int32_t* doc_start, const int32_t* doc_end,
    __nv_bfloat16* dQ_out, float* dK_f32, float* dV_f32,
    int T, int H_q, int H_k, int D_k, int D_v, int d_k_pad, int d_v_pad, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    (void)d_k_pad;
    (void)d_v_pad;
    gs_warp_bwd_f32_impl<4>(
        Q, K, V, dO, indices, LSE_log2, Delta, doc_start, doc_end, dQ_out, dK_f32, dV_f32,
        T, H_q, H_k, D_k, D_v, K_sp, idx_has_head, causal, window_size, sm_scale, softcap
    );
}

extern "C" __global__ __launch_bounds__(256, 2) void mt_attn_gs_warp_bwd_f32_256(
    const __nv_bfloat16* Q, const __nv_bfloat16* K, const __nv_bfloat16* V, const __nv_bfloat16* dO,
    const int32_t* indices, const float* LSE_log2, const float* Delta,
    const int32_t* doc_start, const int32_t* doc_end,
    __nv_bfloat16* dQ_out, float* dK_f32, float* dV_f32,
    int T, int H_q, int H_k, int D_k, int D_v, int d_k_pad, int d_v_pad, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    (void)d_k_pad;
    (void)d_v_pad;
    gs_warp_bwd_f32_impl<8>(
        Q, K, V, dO, indices, LSE_log2, Delta, doc_start, doc_end, dQ_out, dK_f32, dV_f32,
        T, H_q, H_k, D_k, D_v, K_sp, idx_has_head, causal, window_size, sm_scale, softcap
    );
}
