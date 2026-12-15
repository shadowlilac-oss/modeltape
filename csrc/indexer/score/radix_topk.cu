// SM121A (Blackwell GB10) Tensor Core Sparse Attention Indexer.
#include "indexer/idx_common.cuh"

__device__ __forceinline__ uint16_t fp16_bits_to_ordered_u16(uint16_t bits) {
    return (bits & 0x8000u) ? static_cast<uint16_t>(~bits) : static_cast<uint16_t>(bits ^ 0x8000u);
}

__device__ __forceinline__ uint16_t fp16_to_ordered_u16(__half h) {
    uint16_t bits = *reinterpret_cast<uint16_t*>(&h);
    return fp16_bits_to_ordered_u16(bits);
}

__device__ __forceinline__ void warp_scatter_topk(
    uint32_t* s_pos, __half* row_ov, int32_t* row_oi,
    bool cond, __half val, int32_t idx, uint32_t K, int lane
) {
    uint32_t mask = __ballot_sync(0xffffffffu, cond);
    if (mask == 0u) return;
    int leader = __ffs(mask) - 1;
    uint32_t base = 0u;
    if (lane == leader) base = atomicAdd(s_pos, __popc(mask));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (cond) {
        uint32_t p = base + __popc(mask & ((1u << lane) - 1u));
        if (p < K) {
            row_ov[p] = val;
            row_oi[p] = idx;
        }
    }
}

__device__ __forceinline__ void warp_stash_tie(
    uint32_t* s_cnt, uint16_t* s_tie_b, int32_t* s_tie_id,
    bool cond, uint16_t bits, int32_t idx, int lane
) {
    uint32_t mask = __ballot_sync(0xffffffffu, cond);
    if (mask == 0u) return;
    int leader = __ffs(mask) - 1;
    uint32_t base = 0u;
    if (lane == leader) base = atomicAdd(s_cnt, __popc(mask));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (cond) {
        uint32_t p = base + __popc(mask & ((1u << lane) - 1u));
        if (p < 2048u) {
            s_tie_b[p]  = bits;
            s_tie_id[p] = idx;
        }
    }
}

__device__ __forceinline__ void radix_topk_build_hist11(
    const __half* __restrict__ row_new, const __half* __restrict__ row_pv,
    uint32_t* s_h11, int n8_new, int tail_new, int N_new,
    int n8_pv, int tail_pv, int K, int has_prev, int tid,
    uint16_t NEG_INF_KEY, uint32_t NEG_INF_X2
) {
    for (int i8 = tid; i8 < n8_new; i8 += 256) {
        uint4 v4 = reinterpret_cast<const uint4*>(row_new)[i8];
        if (v4.x == NEG_INF_X2 && v4.y == NEG_INF_X2 && v4.z == NEG_INF_X2 && v4.w == NEG_INF_X2) continue;
        uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint16_t u0 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(w[p] & 0xffffu));
            uint16_t u1 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(w[p] >> 16));
            if (u0 > NEG_INF_KEY) atomicAdd(&s_h11[u0 >> 5], 1u);
            if (u1 > NEG_INF_KEY) atomicAdd(&s_h11[u1 >> 5], 1u);
        }
    }
    for (int i = tail_new + tid; i < N_new; i += 256) {
        uint16_t u = fp16_to_ordered_u16(row_new[i]);
        if (u > NEG_INF_KEY) atomicAdd(&s_h11[u >> 5], 1u);
    }
    if (has_prev) {
        for (int i8 = tid; i8 < n8_pv; i8 += 256) {
            uint4 v4 = reinterpret_cast<const uint4*>(row_pv)[i8];
            if (v4.x == NEG_INF_X2 && v4.y == NEG_INF_X2 && v4.z == NEG_INF_X2 && v4.w == NEG_INF_X2) continue;
            uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint16_t u0 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(w[p] & 0xffffu));
                uint16_t u1 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(w[p] >> 16));
                if (u0 > NEG_INF_KEY) atomicAdd(&s_h11[u0 >> 5], 1u);
                if (u1 > NEG_INF_KEY) atomicAdd(&s_h11[u1 >> 5], 1u);
            }
        }
        for (int i = tail_pv + tid; i < K; i += 256) {
            uint16_t u = fp16_to_ordered_u16(row_pv[i]);
            if (u > NEG_INF_KEY) atomicAdd(&s_h11[u >> 5], 1u);
        }
    }
}

__device__ __forceinline__ void radix_topk_scatter_all_valid(
    const __half* __restrict__ row_new, const __half* __restrict__ row_pv,
    const int32_t* __restrict__ row_pi, __half* __restrict__ row_ov, int32_t* __restrict__ row_oi,
    uint32_t* s_write_pos, int n8_new, int n8_new_p, int tail_new, int new_rem_p, int N_new,
    int n8_pv, int n8_pv_p, int tail_pv, int pv_rem_p, int K, int k_off, int has_prev,
    int tid, int lane, uint16_t NEG_INF_KEY, uint32_t NEG_INF_X2
) {
        __syncthreads();
        for (int i8 = tid; i8 < n8_new_p; i8 += 256) {
            bool act = (i8 < n8_new);
            uint4 v4 = act ? reinterpret_cast<const uint4*>(row_new)[i8] : make_uint4(NEG_INF_X2, NEG_INF_X2, NEG_INF_X2, NEG_INF_X2);
            bool any_v = act && !(v4.x == NEG_INF_X2 && v4.y == NEG_INF_X2 && v4.z == NEG_INF_X2 && v4.w == NEG_INF_X2);
            if (!__any_sync(0xffffffffu, any_v)) continue;
            uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
            int base_i = i8 << 3;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint16_t b0 = static_cast<uint16_t>(w[p] & 0xffffu);
                uint16_t b1 = static_cast<uint16_t>(w[p] >> 16);
                __half h0 = *reinterpret_cast<__half*>(&b0);
                __half h1 = *reinterpret_cast<__half*>(&b1);
                uint32_t u0 = fp16_bits_to_ordered_u16(b0);
                uint32_t u1 = fp16_bits_to_ordered_u16(b1);
                warp_scatter_topk(s_write_pos, row_ov, row_oi, act && (u0 > NEG_INF_KEY), h0, k_off + base_i + 2 * p,     (uint32_t)K, lane);
                warp_scatter_topk(s_write_pos, row_ov, row_oi, act && (u1 > NEG_INF_KEY), h1, k_off + base_i + 2 * p + 1, (uint32_t)K, lane);
            }
        }
        for (int j = tid; j < new_rem_p; j += 256) {
            int i = tail_new + j;
            bool act = (i < N_new);
            __half hv = act ? row_new[i] : __float2half(-65504.0f);
            uint32_t u = act ? fp16_to_ordered_u16(hv) : 0u;
            warp_scatter_topk(s_write_pos, row_ov, row_oi, act && (u > NEG_INF_KEY), hv, k_off + i, (uint32_t)K, lane);
        }
        if (has_prev) {
            for (int i8 = tid; i8 < n8_pv_p; i8 += 256) {
                bool act = (i8 < n8_pv);
                uint4 v4 = act ? reinterpret_cast<const uint4*>(row_pv)[i8] : make_uint4(NEG_INF_X2, NEG_INF_X2, NEG_INF_X2, NEG_INF_X2);
                bool any_v = act && !(v4.x == NEG_INF_X2 && v4.y == NEG_INF_X2 && v4.z == NEG_INF_X2 && v4.w == NEG_INF_X2);
                if (!__any_sync(0xffffffffu, any_v)) continue;
                uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
                int base_i = i8 << 3;
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    uint16_t b0 = static_cast<uint16_t>(w[p] & 0xffffu);
                    uint16_t b1 = static_cast<uint16_t>(w[p] >> 16);
                    __half h0 = *reinterpret_cast<__half*>(&b0);
                    __half h1 = *reinterpret_cast<__half*>(&b1);
                    bool v0 = act && (fp16_bits_to_ordered_u16(b0) > NEG_INF_KEY);
                    bool v1 = act && (fp16_bits_to_ordered_u16(b1) > NEG_INF_KEY);
                    int32_t id0 = v0 ? row_pi[base_i + 2 * p]     : -1;
                    int32_t id1 = v1 ? row_pi[base_i + 2 * p + 1] : -1;
                    warp_scatter_topk(s_write_pos, row_ov, row_oi, v0, h0, id0, (uint32_t)K, lane);
                    warp_scatter_topk(s_write_pos, row_ov, row_oi, v1, h1, id1, (uint32_t)K, lane);
                }
            }
            for (int j = tid; j < pv_rem_p; j += 256) {
                int i = tail_pv + j;
                bool act = (i < K);
                __half hv = act ? row_pv[i] : __float2half(-65504.0f);
                bool vv = act && (fp16_to_ordered_u16(hv) > NEG_INF_KEY);
                int32_t id = vv ? row_pi[i] : -1;
                warp_scatter_topk(s_write_pos, row_ov, row_oi, vv, hv, id, (uint32_t)K, lane);
            }
        }
        __syncthreads();
        uint32_t wp = *s_write_pos;
        __half neg_h = __float2half(-65504.0f);
        for (int i = (int)wp + tid; i < K; i += 256) {
            row_ov[i] = neg_h;
            row_oi[i] = -1;
        }
}

extern "C" __global__ __launch_bounds__(256, 4) void radix_topk_merge_fp16_kernel(
    const __half* __restrict__ new_scores,
    const __half* __restrict__ prev_vals,
    const int32_t* __restrict__ prev_idx,
    __half* __restrict__ out_vals,
    int32_t* __restrict__ out_idx,
    int B_q, int N_new, int K, int k_off, int has_prev
) {
    int r = blockIdx.x;
    if (r >= B_q) return;

    __shared__ uint32_t s_h11[2048];
    __shared__ uint16_t s_tie_b[2048];
    __shared__ int32_t  s_tie_id[2048];
    __shared__ uint32_t s_h32[32];
    __shared__ uint32_t s_wsum[8];
    __shared__ uint32_t s_hi_thr;
    __shared__ uint32_t s_lo_thr;
    __shared__ uint32_t s_gt_cnt;
    __shared__ uint32_t s_lo_gt;
    __shared__ uint32_t s_valid_tot;
    __shared__ uint32_t s_write_pos;
    __shared__ uint32_t s_eq_pos;
    __shared__ uint32_t s_tie_cnt;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    const __half* row_new = new_scores + (int64_t)r * N_new;
    const __half* row_pv  = has_prev ? (prev_vals + (int64_t)r * K) : nullptr;
    const int32_t* row_pi = has_prev ? (prev_idx  + (int64_t)r * K) : nullptr;
    __half* row_ov  = out_vals + (int64_t)r * K;
    int32_t* row_oi = out_idx  + (int64_t)r * K;

    const uint16_t NEG_INF_KEY = 0x0400u;
    const uint32_t NEG_INF_X2  = 0xfbfffbffu;
    int n_prev = has_prev ? K : 0;
    int total_cands = N_new + n_prev;

    if (total_cands <= K) {
        for (int i = tid; i < K; i += 256) {
            if (i < N_new) {
                __half v = row_new[i];
                uint16_t uk = fp16_to_ordered_u16(v);
                row_ov[i] = v;
                row_oi[i] = (uk <= NEG_INF_KEY) ? -1 : (k_off + i);
            } else if (i < total_cands) {
                int pi = i - N_new;
                row_ov[i] = row_pv[pi];
                row_oi[i] = row_pi[pi];
            } else {
                row_ov[i] = __float2half(-65504.0f);
                row_oi[i] = -1;
            }
        }
        return;
    }

    bool vec_new = ((((uintptr_t)row_new) & 15u) == 0u) && (N_new >= 8);
    int n8_new   = vec_new ? (N_new >> 3) : 0;
    int tail_new = n8_new << 3;
    int n8_new_p = (n8_new + 255) & ~255;
    int new_rem_p = ((N_new - tail_new) + 255) & ~255;

    bool vec_pv  = has_prev && ((((uintptr_t)row_pv) & 15u) == 0u) && (K >= 8);
    int n8_pv    = vec_pv ? (K >> 3) : 0;
    int tail_pv  = n8_pv << 3;
    int n8_pv_p  = (n8_pv + 255) & ~255;
    int pv_rem_p = has_prev ? (((K - tail_pv) + 255) & ~255) : 0;

    #pragma unroll
    for (int b = tid; b < 2048; b += 256) s_h11[b] = 0u;
    __syncthreads();

    radix_topk_build_hist11(row_new, row_pv, s_h11, n8_new, tail_new, N_new, n8_pv, tail_pv, K, has_prev, tid, NEG_INF_KEY, NEG_INF_X2);
    __syncthreads();

    int b_hi = 2047 - tid * 8;
    uint32_t t_sum = 0u;
    #pragma unroll
    for (int d = 0; d < 8; ++d) t_sum += s_h11[b_hi - d];

    uint32_t v = t_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
        if (lane >= off) v += n;
    }
    if (lane == 31) s_wsum[wid] = v;
    __syncthreads();
    if (wid == 0) {
        uint32_t ws = (lane < 8) ? s_wsum[lane] : 0u;
        #pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            uint32_t n = __shfl_up_sync(0xffffffffu, ws, off);
            if (lane >= off) ws += n;
        }
        if (lane < 8) s_wsum[lane] = ws;
        if (lane == 7) s_valid_tot = ws;
    }
    __syncthreads();

    uint32_t valid_tot = s_valid_tot;
    if (tid == 0) {
        s_write_pos = 0u;
        s_tie_cnt   = 0u;
    }

    if (valid_tot <= (uint32_t)K) {
        radix_topk_scatter_all_valid(row_new, row_pv, row_pi, row_ov, row_oi, &s_write_pos, n8_new, n8_new_p, tail_new, new_rem_p, N_new, n8_pv, n8_pv_p, tail_pv, pv_rem_p, K, k_off, has_prev, tid, lane, NEG_INF_KEY, NEG_INF_X2);
        return;
    }

    uint32_t woff = (wid > 0) ? s_wsum[wid - 1] : 0u;
    uint32_t incl = v + woff;
    uint32_t excl = incl - t_sum;
    if (excl < (uint32_t)K && incl >= (uint32_t)K) {
        uint32_t acc = excl;
        #pragma unroll
        for (int d = 0; d < 8; ++d) {
            uint32_t c = s_h11[b_hi - d];
            if (acc + c >= (uint32_t)K) {
                s_hi_thr = (uint32_t)(b_hi - d);
                s_gt_cnt = acc;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();

    uint32_t hi_thr  = s_hi_thr;
    uint32_t min_u   = hi_thr << 5;
    if (min_u <= NEG_INF_KEY) min_u = NEG_INF_KEY + 1u;
    uint32_t gt_min_u = (hi_thr + 1u) << 5;

    for (int i8 = tid; i8 < n8_new_p; i8 += 256) {
        bool act = (i8 < n8_new);
        uint4 v4 = act ? reinterpret_cast<const uint4*>(row_new)[i8] : make_uint4(NEG_INF_X2, NEG_INF_X2, NEG_INF_X2, NEG_INF_X2);
        uint16_t b[8];
        uint32_t u[8];
        bool any_ge = false;
        if (act && !(v4.x == NEG_INF_X2 && v4.y == NEG_INF_X2 && v4.z == NEG_INF_X2 && v4.w == NEG_INF_X2)) {
            uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                b[2 * p]     = static_cast<uint16_t>(w[p] & 0xffffu);
                b[2 * p + 1] = static_cast<uint16_t>(w[p] >> 16);
                u[2 * p]     = fp16_bits_to_ordered_u16(b[2 * p]);
                u[2 * p + 1] = fp16_bits_to_ordered_u16(b[2 * p + 1]);
                any_ge |= (u[2 * p] >= min_u) | (u[2 * p + 1] >= min_u);
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) { b[q] = 0u; u[q] = 0u; }
        }
        if (!__any_sync(0xffffffffu, any_ge)) continue;

        bool any_eq = false;
        #pragma unroll
        for (int q = 0; q < 8; ++q) any_eq |= (u[q] >= min_u && u[q] < gt_min_u);
        bool warp_has_eq = __any_sync(0xffffffffu, any_eq);
        int base_i = i8 << 3;
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            __half hq = *reinterpret_cast<__half*>(&b[q]);
            int32_t idq = k_off + base_i + q;
            warp_scatter_topk(&s_write_pos, row_ov, row_oi, u[q] >= gt_min_u, hq, idq, (uint32_t)K, lane);
            if (warp_has_eq) {
                warp_stash_tie(&s_tie_cnt, s_tie_b, s_tie_id, u[q] >= min_u && u[q] < gt_min_u, b[q], idq, lane);
            }
        }
    }
    for (int j = tid; j < new_rem_p; j += 256) {
        int i = tail_new + j;
        bool act = (i < N_new);
        __half hv = act ? row_new[i] : __float2half(-65504.0f);
        uint16_t b = *reinterpret_cast<uint16_t*>(&hv);
        uint32_t u = act ? fp16_bits_to_ordered_u16(b) : 0u;
        warp_scatter_topk(&s_write_pos, row_ov, row_oi, u >= gt_min_u, hv, k_off + i, (uint32_t)K, lane);
        warp_stash_tie(&s_tie_cnt, s_tie_b, s_tie_id, u >= min_u && u < gt_min_u, b, k_off + i, lane);
    }
    if (has_prev) {
        for (int i8 = tid; i8 < n8_pv_p; i8 += 256) {
            bool act = (i8 < n8_pv);
            uint4 v4 = act ? reinterpret_cast<const uint4*>(row_pv)[i8] : make_uint4(NEG_INF_X2, NEG_INF_X2, NEG_INF_X2, NEG_INF_X2);
            uint16_t b[8];
            uint32_t u[8];
            bool any_ge = false;
            if (act && !(v4.x == NEG_INF_X2 && v4.y == NEG_INF_X2 && v4.z == NEG_INF_X2 && v4.w == NEG_INF_X2)) {
                uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
                #pragma unroll
                for (int p = 0; p < 4; ++p) {
                    b[2 * p]     = static_cast<uint16_t>(w[p] & 0xffffu);
                    b[2 * p + 1] = static_cast<uint16_t>(w[p] >> 16);
                    u[2 * p]     = fp16_bits_to_ordered_u16(b[2 * p]);
                    u[2 * p + 1] = fp16_bits_to_ordered_u16(b[2 * p + 1]);
                    any_ge |= (u[2 * p] >= min_u) | (u[2 * p + 1] >= min_u);
                }
            } else {
                #pragma unroll
                for (int q = 0; q < 8; ++q) { b[q] = 0u; u[q] = 0u; }
            }
            if (!__any_sync(0xffffffffu, any_ge)) continue;

            bool any_eq = false;
            #pragma unroll
            for (int q = 0; q < 8; ++q) any_eq |= (u[q] >= min_u && u[q] < gt_min_u);
            bool warp_has_eq = __any_sync(0xffffffffu, any_eq);
            int base_i = i8 << 3;
            #pragma unroll
            for (int q = 0; q < 8; ++q) {
                bool gq = (u[q] >= gt_min_u);
                bool tq = (u[q] >= min_u && u[q] < gt_min_u);
                __half hq = *reinterpret_cast<__half*>(&b[q]);
                int32_t idq = (gq || tq) ? row_pi[base_i + q] : -1;
                warp_scatter_topk(&s_write_pos, row_ov, row_oi, gq, hq, idq, (uint32_t)K, lane);
                if (warp_has_eq) {
                    warp_stash_tie(&s_tie_cnt, s_tie_b, s_tie_id, tq, b[q], idq, lane);
                }
            }
        }
        for (int j = tid; j < pv_rem_p; j += 256) {
            int i = tail_pv + j;
            bool act = (i < K);
            __half hv = act ? row_pv[i] : __float2half(-65504.0f);
            uint16_t b = *reinterpret_cast<uint16_t*>(&hv);
            uint32_t u = act ? fp16_bits_to_ordered_u16(b) : 0u;
            bool gt = (u >= gt_min_u), ti = (u >= min_u && u < gt_min_u);
            int32_t id = (gt || ti) ? row_pi[i] : -1;
            warp_scatter_topk(&s_write_pos, row_ov, row_oi, gt, hv, id, (uint32_t)K, lane);
            warp_stash_tie(&s_tie_cnt, s_tie_b, s_tie_id, ti, b, id, lane);
        }
    }
    __syncthreads();

    uint32_t rem_k = (uint32_t)K - s_gt_cnt;
    if (rem_k == 0u) return;

    if (tid < 32) s_h32[tid] = 0u;
    __syncthreads();

    auto find_5bit_thresh = [&]() {
        if (wid == 0) {
            uint32_t c = s_h32[31 - lane];
            uint32_t s = c;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                uint32_t n = __shfl_up_sync(0xffffffffu, s, off);
                if (lane >= off) s += n;
            }
            uint32_t ex = s - c;
            if (ex < rem_k && s >= rem_k) {
                s_lo_thr = (uint32_t)(31 - lane);
                s_lo_gt  = ex;
            }
        }
        __syncthreads();
        if (tid == 0) {
            s_write_pos = s_gt_cnt;
            s_eq_pos    = s_gt_cnt + s_lo_gt;
        }
        __syncthreads();
    };

    uint32_t tie_cnt = s_tie_cnt;
    if (tie_cnt <= 2048u) {
        for (uint32_t i = (uint32_t)tid; i < tie_cnt; i += 256u) {
            uint32_t lo = fp16_bits_to_ordered_u16(s_tie_b[i]) & 31u;
            atomicAdd(&s_h32[lo], 1u);
        }
        __syncthreads();
        find_5bit_thresh();
        uint32_t lo_thr = s_lo_thr;
        uint32_t tie_p  = (tie_cnt + 255u) & ~255u;
        for (uint32_t i = (uint32_t)tid; i < tie_p; i += 256u) {
            bool act = (i < tie_cnt);
            uint16_t b = act ? s_tie_b[i] : 0u;
            __half hv = *reinterpret_cast<__half*>(&b);
            int32_t id = act ? s_tie_id[i] : -1;
            uint32_t lo = act ? (fp16_bits_to_ordered_u16(b) & 31u) : 0u;
            warp_scatter_topk(&s_write_pos, row_ov, row_oi, act && (lo > lo_thr),  hv, id, (uint32_t)K, lane);
            warp_scatter_topk(&s_eq_pos,    row_ov, row_oi, act && (lo == lo_thr), hv, id, (uint32_t)K, lane);
        }
        return;
    }

    for (int i8 = tid; i8 < n8_new; i8 += 256) {
        uint4 v4 = reinterpret_cast<const uint4*>(row_new)[i8];
        uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint16_t u0 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(w[p] & 0xffffu));
            uint16_t u1 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(w[p] >> 16));
            if (u0 >= min_u && u0 < gt_min_u) atomicAdd(&s_h32[u0 & 31u], 1u);
            if (u1 >= min_u && u1 < gt_min_u) atomicAdd(&s_h32[u1 & 31u], 1u);
        }
    }
    for (int i = tail_new + tid; i < N_new; i += 256) {
        uint16_t u = fp16_to_ordered_u16(row_new[i]);
        if (u >= min_u && u < gt_min_u) atomicAdd(&s_h32[u & 31u], 1u);
    }
    if (has_prev) {
        for (int i8 = tid; i8 < n8_pv; i8 += 256) {
            uint4 v4 = reinterpret_cast<const uint4*>(row_pv)[i8];
            uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint16_t u0 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(w[p] & 0xffffu));
                uint16_t u1 = fp16_bits_to_ordered_u16(static_cast<uint16_t>(w[p] >> 16));
                if (u0 >= min_u && u0 < gt_min_u) atomicAdd(&s_h32[u0 & 31u], 1u);
                if (u1 >= min_u && u1 < gt_min_u) atomicAdd(&s_h32[u1 & 31u], 1u);
            }
        }
        for (int i = tail_pv + tid; i < K; i += 256) {
            uint16_t u = fp16_to_ordered_u16(row_pv[i]);
            if (u >= min_u && u < gt_min_u) atomicAdd(&s_h32[u & 31u], 1u);
        }
    }
    __syncthreads();
    find_5bit_thresh();
    uint32_t exact_thr = (hi_thr << 5) | s_lo_thr;
    for (int i8 = tid; i8 < n8_new_p; i8 += 256) {
        bool act = (i8 < n8_new);
        uint4 v4 = act ? reinterpret_cast<const uint4*>(row_new)[i8] : make_uint4(0u, 0u, 0u, 0u);
        uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
        int base_i = i8 << 3;
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            uint16_t b0 = static_cast<uint16_t>(w[p] & 0xffffu);
            uint16_t b1 = static_cast<uint16_t>(w[p] >> 16);
            __half h0 = *reinterpret_cast<__half*>(&b0);
            __half h1 = *reinterpret_cast<__half*>(&b1);
            uint32_t u0 = fp16_bits_to_ordered_u16(b0);
            uint32_t u1 = fp16_bits_to_ordered_u16(b1);
            bool in0 = act && (u0 >= min_u && u0 < gt_min_u);
            bool in1 = act && (u1 >= min_u && u1 < gt_min_u);
            warp_scatter_topk(&s_write_pos, row_ov, row_oi, in0 && (u0 > exact_thr),  h0, k_off + base_i + 2 * p,     (uint32_t)K, lane);
            warp_scatter_topk(&s_eq_pos,    row_ov, row_oi, in0 && (u0 == exact_thr), h0, k_off + base_i + 2 * p,     (uint32_t)K, lane);
            warp_scatter_topk(&s_write_pos, row_ov, row_oi, in1 && (u1 > exact_thr),  h1, k_off + base_i + 2 * p + 1, (uint32_t)K, lane);
            warp_scatter_topk(&s_eq_pos,    row_ov, row_oi, in1 && (u1 == exact_thr), h1, k_off + base_i + 2 * p + 1, (uint32_t)K, lane);
        }
    }
    for (int j = tid; j < new_rem_p; j += 256) {
        int i = tail_new + j;
        bool act = (i < N_new);
        __half hv = act ? row_new[i] : __float2half(-65504.0f);
        uint32_t u = act ? fp16_to_ordered_u16(hv) : 0u;
        bool inb = act && (u >= min_u && u < gt_min_u);
        warp_scatter_topk(&s_write_pos, row_ov, row_oi, inb && (u > exact_thr),  hv, k_off + i, (uint32_t)K, lane);
        warp_scatter_topk(&s_eq_pos,    row_ov, row_oi, inb && (u == exact_thr), hv, k_off + i, (uint32_t)K, lane);
    }
    if (has_prev) {
        for (int i8 = tid; i8 < n8_pv_p; i8 += 256) {
            bool act = (i8 < n8_pv);
            uint4 v4 = act ? reinterpret_cast<const uint4*>(row_pv)[i8] : make_uint4(0u, 0u, 0u, 0u);
            uint32_t w[4] = {v4.x, v4.y, v4.z, v4.w};
            int base_i = i8 << 3;
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint16_t b0 = static_cast<uint16_t>(w[p] & 0xffffu);
                uint16_t b1 = static_cast<uint16_t>(w[p] >> 16);
                __half h0 = *reinterpret_cast<__half*>(&b0);
                __half h1 = *reinterpret_cast<__half*>(&b1);
                uint32_t u0 = fp16_bits_to_ordered_u16(b0);
                uint32_t u1 = fp16_bits_to_ordered_u16(b1);
                bool in0 = act && (u0 >= min_u && u0 < gt_min_u);
                bool in1 = act && (u1 >= min_u && u1 < gt_min_u);
                bool g0 = in0 && (u0 > exact_thr), e0 = in0 && (u0 == exact_thr);
                bool g1 = in1 && (u1 > exact_thr), e1 = in1 && (u1 == exact_thr);
                int32_t id0 = (g0 || e0) ? row_pi[base_i + 2 * p]     : -1;
                int32_t id1 = (g1 || e1) ? row_pi[base_i + 2 * p + 1] : -1;
                warp_scatter_topk(&s_write_pos, row_ov, row_oi, g0, h0, id0, (uint32_t)K, lane);
                warp_scatter_topk(&s_eq_pos,    row_ov, row_oi, e0, h0, id0, (uint32_t)K, lane);
                warp_scatter_topk(&s_write_pos, row_ov, row_oi, g1, h1, id1, (uint32_t)K, lane);
                warp_scatter_topk(&s_eq_pos,    row_ov, row_oi, e1, h1, id1, (uint32_t)K, lane);
            }
        }
        for (int j = tid; j < pv_rem_p; j += 256) {
            int i = tail_pv + j;
            bool act = (i < K);
            __half hv = act ? row_pv[i] : __float2half(-65504.0f);
            uint32_t u = act ? fp16_to_ordered_u16(hv) : 0u;
            bool inb = act && (u >= min_u && u < gt_min_u);
            bool gt = inb && (u > exact_thr), eq = inb && (u == exact_thr);
            int32_t id = (gt || eq) ? row_pi[i] : -1;
            warp_scatter_topk(&s_write_pos, row_ov, row_oi, gt, hv, id, (uint32_t)K, lane);
            warp_scatter_topk(&s_eq_pos,    row_ov, row_oi, eq, hv, id, (uint32_t)K, lane);
        }
    }
}
