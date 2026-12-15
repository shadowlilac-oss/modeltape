// SM121A (Blackwell GB10) Zero-Sync GPU MoE Routing Plan (count -> longest-first meta -> scatter).
#include "moe/moe_common.cuh"

extern "C" __global__ void mt_moe_count_experts(
    const int32_t* __restrict__ topk_idx,
    int32_t* __restrict__ expert_counts,
    int TK
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < TK) {
        atomicAdd(&expert_counts[topk_idx[i]], 1);
    }
}

extern "C" __global__ void mt_moe_build_plan_meta(
    const int32_t* __restrict__ expert_counts, // [E]
    int32_t* __restrict__ expert_offsets,      // [E]
    int32_t* __restrict__ ord_expert,          // [E] (ALL E experts, longest-first, inactive last)
    int32_t* __restrict__ ord_tile_start,      // [E]
    int32_t* __restrict__ ord_ntiles,          // [E] (0 for inactive)
    int32_t* __restrict__ ord_k256_start,      // [E]
    int32_t* __restrict__ ord_nk256,           // [E] (0 for inactive)
    int32_t* __restrict__ tile_expert,         // [MAX_M_TILES]
    int32_t* __restrict__ tile_tok_start,      // [MAX_M_TILES]
    int32_t* __restrict__ tile_valid_rows,     // [MAX_M_TILES]
    int32_t* __restrict__ tile_k256_idx,       // [MAX_M_TILES]
    int32_t* __restrict__ tile_k256_half,      // [MAX_M_TILES]
    int32_t* __restrict__ tile_is_last_odd,    // [MAX_M_TILES]
    int32_t* __restrict__ k256_expert,         // [MAX_K256_TILES]
    int32_t* __restrict__ k256_tok_start,      // [MAX_K256_TILES]
    int32_t* __restrict__ k256_valid_rows,     // [MAX_K256_TILES]
    int32_t* __restrict__ plan_meta,           // [3]: total_m_tiles, total_k256_tiles, num_active
    int E
) {
    __shared__ int32_t s_cnt[1024];
    __shared__ int32_t s_off[1024];
    __shared__ int32_t s_ord[1024];
    __shared__ int32_t s_nt[1024];
    __shared__ int32_t s_ts[1024];
    __shared__ int32_t s_ks[1024];
    __shared__ int32_t s_tot[3];

    int tid = threadIdx.x;
    for (int e = tid; e < E; e += 256) s_cnt[e] = expert_counts[e];
    __syncthreads();

    // Parallel exact stable descending rank sort by s_cnt[e]
    for (int e = tid; e < E; e += 256) {
        int ce = s_cnt[e];
        int rk = 0;
        for (int j = 0; j < E; ++j) {
            int cj = s_cnt[j];
            if (cj > ce || (cj == ce && j < e)) rk++;
        }
        s_ord[rk] = e;
    }
    __syncthreads();

    if (tid == 0) {
        int off = 0;
        for (int e = 0; e < E; ++e) {
            s_off[e] = off;
            expert_offsets[e] = off;
            off += s_cnt[e];
        }
        int tot_t = 0, tot_k = 0, n_act = 0;
        for (int o = 0; o < E; ++o) {
            int e = s_ord[o];
            int c = s_cnt[e];
            int nt = (c + 127) >> 7;
            int nk = (c + 255) >> 8;
            s_nt[o] = nt;
            s_ts[o] = tot_t;
            s_ks[o] = tot_k;
            ord_expert[o] = e;
            ord_tile_start[o] = tot_t;
            ord_ntiles[o] = nt;
            ord_k256_start[o] = tot_k;
            ord_nk256[o] = nk;
            tot_t += nt;
            tot_k += nk;
            if (c > 0) n_act++;
        }
        s_tot[0] = tot_t;
        s_tot[1] = tot_k;
        s_tot[2] = n_act;
        plan_meta[0] = tot_t;
        plan_meta[1] = tot_k;
        plan_meta[2] = n_act;
    }
    __syncthreads();

    int total_m_tiles = s_tot[0];
    int total_k256 = s_tot[1];
    int num_act = s_tot[2];

    for (int t = tid; t < total_m_tiles; t += 256) {
        int lo = 0, hi = num_act - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (s_ts[mid] <= t) lo = mid; else hi = mid - 1;
        }
        int o = lo;
        int e = s_ord[o];
        int loc = t - s_ts[o];
        int rem = s_cnt[e] - loc * 128;
        tile_expert[t] = e;
        tile_tok_start[t] = s_off[e] + loc * 128;
        tile_valid_rows[t] = (rem > 128) ? 128 : rem;
        tile_k256_idx[t] = s_ks[o] + (loc >> 1);
        tile_k256_half[t] = loc & 1;
        tile_is_last_odd[t] = (((loc & 1) == 0) && (loc + 1 == s_nt[o])) ? 1 : 0;
    }

    for (int k = tid; k < total_k256; k += 256) {
        int lo = 0, hi = num_act - 1;
        while (lo < hi) {
            int mid = (lo + hi + 1) >> 1;
            if (s_ks[mid] <= k) lo = mid; else hi = mid - 1;
        }
        int o = lo;
        int e = s_ord[o];
        int loc = k - s_ks[o];
        int rem = s_cnt[e] - loc * 256;
        k256_expert[k] = e;
        k256_tok_start[k] = s_off[e] + loc * 256;
        k256_valid_rows[k] = (rem > 256) ? 256 : rem;
    }
}

extern "C" __global__ void mt_moe_scatter_sorted(
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ topk_w,
    const int32_t* __restrict__ expert_offsets,
    int32_t* __restrict__ expert_cursor,
    int32_t* __restrict__ sorted_tok_idx,
    int32_t* __restrict__ sorted_slot_idx,
    float* __restrict__ sorted_scores,
    int TK, int K
) {
    int slot = blockIdx.x * blockDim.x + threadIdx.x;
    if (slot < TK) {
        int e = topk_idx[slot];
        int pos = expert_offsets[e] + atomicAdd(&expert_cursor[e], 1);
        sorted_tok_idx[pos] = slot / K;
        sorted_slot_idx[pos] = slot;
        sorted_scores[pos] = topk_w[slot];
    }
}
