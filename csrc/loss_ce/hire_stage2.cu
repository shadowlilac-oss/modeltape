 // SM121A (Blackwell GB10) HiRE Stage-2: On-GPU Lock-Free Active-Set Builder, Gather/Scatter & 1-Pass Stage-2 CE.
 // Zero duplicated PTX: reuses csrc/common/{ptx_mem,ptx_math,ptx_quant,reduce}.cuh + hire_feistel.cuh. Strict 0-spill.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"
#include "loss_ce/hire_feistel.cuh"

 // ============================================================================
 // ON-GPU LOCK-FREE ACTIVE-SET BUILDER (100% CUDA-GRAPH SAFE, ZERO CPU SYNCS)
 // ============================================================================

extern "C" __global__ void mt_hire_topk_hist(
    const float* __restrict__ col_mass,
    uint32_t* __restrict__ g_hist,
    int V
) {
    __shared__ uint32_t s_hist[2048];
    int tid = threadIdx.x;
    for (int b = tid; b < 2048; b += blockDim.x) s_hist[b] = 0u;
    __syncthreads();

    int stride = gridDim.x * blockDim.x;
    for (int v = blockIdx.x * blockDim.x + tid; v < V; v += stride) {
        float m = fmaxf(col_mass[v], 0.0f);
        uint32_t bin = (__float_as_uint(m) >> 20) & 2047u;
        atomicAdd(&s_hist[bin], 1u);
    }
    __syncthreads();

    for (int b = tid; b < 2048; b += blockDim.x) {
        uint32_t c = s_hist[b];
        if (c) atomicAdd(&g_hist[b], c);
    }
}

extern "C" __global__ void mt_hire_topk_thresh(
    const uint32_t* __restrict__ g_hist,
    uint32_t* __restrict__ thresh_out,
    uint32_t* __restrict__ step_rng,
    int K_mass
) {
    if (threadIdx.x != 0) return;
    step_rng[0] = step_rng[0] + 1u;
    uint32_t acc = 0u, km = (uint32_t)K_mass;
    for (int b = 2047; b >= 0; --b) {
        uint32_t c = g_hist[b];
        if (acc + c >= km) {
            thresh_out[0] = (uint32_t)(b + 1) << 20;
            thresh_out[1] = (uint32_t)b << 20;
            thresh_out[2] = km - acc;
            return;
        }
        acc += c;
    }
    thresh_out[0] = 0u;
    thresh_out[1] = 0u;
    thresh_out[2] = km;
}

extern "C" __global__ void mt_hire_insert_targets_p1(
    const int32_t* __restrict__ targets,
    int32_t* __restrict__ vocab_to_slot,
    int32_t* __restrict__ u_idx,
    int32_t* __restrict__ counters,
    const uint32_t* __restrict__ thresh,
    int s0, int T_sup, int V, int S_MAX, int ignore_index
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0) counters[3] = (int32_t)thresh[2];
    if (t >= T_sup) return;
    int32_t y = targets[s0 + t];
    if (y == ignore_index || y < 0 || y >= V) return;
    if (atomicCAS(&vocab_to_slot[y], -1, -2) == -1) {
        int slot = atomicAdd(&counters[0], 1);
        if (slot < S_MAX) {
            u_idx[slot] = y;
            vocab_to_slot[y] = slot;
        }
    }
}

extern "C" __global__ void mt_hire_insert_targets_p2(
    const int32_t* __restrict__ targets,
    const int32_t* __restrict__ vocab_to_slot,
    int32_t* __restrict__ y_loc,
    int s0, int T_sup, int V, int ignore_index
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T_sup) return;
    int32_t y = targets[s0 + t];
    y_loc[t] = (y != ignore_index && y >= 0 && y < V) ? vocab_to_slot[y] : -1;
}

extern "C" __global__ void mt_hire_insert_topkmass(
    const float* __restrict__ col_mass,
    const uint32_t* __restrict__ thresh,
    int32_t* __restrict__ vocab_to_slot,
    int32_t* __restrict__ u_idx,
    int32_t* __restrict__ counters,
    int V, int S_MAX
) {
    uint32_t t_hi = thresh[0], t_lo = thresh[1];
    int stride = gridDim.x * blockDim.x;
    for (int v = blockIdx.x * blockDim.x + threadIdx.x; v < V; v += stride) {
        uint32_t key = __float_as_uint(fmaxf(col_mass[v], 0.0f));
        bool take = (key >= t_hi);
        if (!take && key >= t_lo) take = (atomicSub(&counters[3], 1) > 0);
        if (take && atomicCAS(&vocab_to_slot[v], -1, -2) == -1) {
            int slot = atomicAdd(&counters[0], 1);
            if (slot < S_MAX) {
                u_idx[slot] = v;
                vocab_to_slot[v] = slot;
            }
        }
    }
}

extern "C" __global__ void mt_hire_fill_random_tail(
    const int32_t* __restrict__ vocab_to_slot,
    int32_t* __restrict__ u_idx,
    int32_t* __restrict__ counters,
    const uint32_t* __restrict__ step_rng,
    int32_t* __restrict__ meta_n_S_out,
    float* __restrict__ meta_tail_out,
    int V, int S_MAX, int U_FIXED, uint32_t half_bits, uint32_t half_mask, uint32_t sup_salt
) {
    int n_S = counters[0];
    if (n_S > S_MAX) n_S = S_MAX;
    if (n_S > U_FIXED) n_S = U_FIXED;
    int n_R = U_FIXED - n_S;

    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) {
        meta_n_S_out[0] = n_S;
        float tw = (n_R > 0 && V > n_S) ? ((float)(V - n_S) / (float)n_R) : 1.0f;
        float tlw = (n_R > 0 && V > n_S) ? logf(tw) : 0.0f;
        meta_tail_out[0] = tlw;
        meta_tail_out[1] = tw;
    }
    if (idx >= n_R) return;

    uint32_t seed = step_rng[0] * 0x85ebca6bu + sup_salt * 0x27d4eb2du + 0x517cc1b7u;
    while (true) {
        uint32_t k = (uint32_t)atomicAdd(&counters[2], 1);
        if (k >= (uint32_t)V) {
            u_idx[n_S + idx] = 0;
            break;
        }
        uint32_t v = mt_feistel_perm(k, (uint32_t)V, half_bits, half_mask, seed);
        if (vocab_to_slot[v] == -1) {
            u_idx[n_S + idx] = (int32_t)v;
            break;
        }
    }
}

 // ============================================================================
 // 256-BIT STREAMING GATHER / SCATTER-ADD & 1-PASS STAGE-2 CE FWD+BWD
 // ============================================================================

extern "C" __global__ void mt_hire_gather_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_idx,
    __nv_bfloat16* __restrict__ dst,
    int U, int D
) {
    if ((D & 15) == 0) {
        int n_blk16 = D >> 4;
        int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (bi >= (int64_t)U * n_blk16) return;
        int u = (int)(bi / n_blk16);
        int b = (int)(bi - (int64_t)u * n_blk16);
        int v = row_idx[u];
        const __nv_bfloat16* sp = src + (int64_t)v * D + (b << 4);
        __nv_bfloat16* dp = dst + (int64_t)u * D + (b << 4);
        st_global_256_safe(dp, ld_global_256_safe(sp));
    } else {
        int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (int64_t)U * D) return;
        int u = (int)(idx / D);
        int c = (int)(idx - (int64_t)u * D);
        dst[idx] = src[(int64_t)row_idx[u] * D + c];
    }
}

extern "C" __global__ void mt_hire_zero_rows_bf16(
    __nv_bfloat16* __restrict__ dw_out,
    const int32_t* __restrict__ prev_idx,
    const int32_t* __restrict__ prev_cnt,
    int max_rows, int D, int V
) {
    int n_rows = *prev_cnt;
    if (n_rows <= 0) return;
    if (n_rows > max_rows) n_rows = max_rows;
    if ((D & 15) == 0) {
        int n_blk16 = D >> 4;
        int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (bi >= (int64_t)n_rows * n_blk16) return;
        int u = (int)(bi / n_blk16);
        int b = (int)(bi - (int64_t)u * n_blk16);
        int v = prev_idx[u];
        if (v < 0 || v >= V) return;
        __nv_bfloat16* dp = dw_out + (int64_t)v * D + (b << 4);
        u32x8 z = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if ((((uintptr_t)dp) & 31u) == 0u) st_global_256_na_ef(dp, z);
        else st_global_256_safe(dp, z);
    } else {
        int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (int64_t)n_rows * D) return;
        int u = (int)(idx / D);
        int c = (int)(idx - (int64_t)u * D);
        int v = prev_idx[u];
        if (v >= 0 && v < V) dw_out[(int64_t)v * D + c] = __float2bfloat16(0.0f);
    }
}

extern "C" __global__ void mt_hire_copy_prev_idx(
    const int32_t* __restrict__ u_idx_all,
    int32_t* __restrict__ prev_idx,
    int32_t* __restrict__ prev_cnt,
    int n_tot
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx == 0) prev_cnt[0] = n_tot;
    if (idx < n_tot) prev_idx[idx] = u_idx_all[idx];
}

extern "C" __global__ void mt_hire_scatter_add_rows_bf16(
    const __nv_bfloat16* __restrict__ src,
    const int32_t* __restrict__ row_idx,
    __nv_bfloat16* __restrict__ dst,
    int U, int D, int accumulate,
    const float* __restrict__ d_loss_ptr,
    const float* __restrict__ inv_valid_ptr
) {
    float g_sc = (d_loss_ptr != nullptr && inv_valid_ptr != nullptr) ? (d_loss_ptr[0] * inv_valid_ptr[0]) : 1.0f;
    bool has_sc = (d_loss_ptr != nullptr && inv_valid_ptr != nullptr);
    if ((D & 15) == 0) {
        int n_blk16 = D >> 4;
        int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (bi >= (int64_t)U * n_blk16) return;
        int u = (int)(bi / n_blk16);
        int b = (int)(bi - (int64_t)u * n_blk16);
        int v = row_idx[u];
        const __nv_bfloat16* sp = src + (int64_t)u * D + (b << 4);
        __nv_bfloat16* dp = dst + (int64_t)v * D + (b << 4);
        if (!accumulate && !has_sc) {
            st_global_256_safe(dp, ld_global_256_safe(sp));
        } else {
            float s[16];
            ptx_load_bf16x16(sp, s);
            if (has_sc) {
                #pragma unroll
                for (int i = 0; i < 16; ++i) s[i] *= g_sc;
            }
            if (!accumulate) {
                ptx_store_bf16x16(dp, s);
            } else {
                float d[16];
                ptx_load_bf16x16(dp, d);
                #pragma unroll
                for (int i = 0; i < 16; ++i) d[i] += s[i];
                ptx_store_bf16x16(dp, d);
            }
        }
    } else {
        int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= (int64_t)U * D) return;
        int u = (int)(idx / D);
        int c = (int)(idx - (int64_t)u * D);
        int64_t dpos = (int64_t)row_idx[u] * D + c;
        float sv = __bfloat162float(src[idx]) * (has_sc ? g_sc : 1.0f);
        if (!accumulate) dst[dpos] = __float2bfloat16(sv);
        else dst[dpos] = __float2bfloat16(__bfloat162float(dst[dpos]) + sv);
    }
}

extern "C" __global__ void mt_hire_scale_bf16_inplace(
    __nv_bfloat16* __restrict__ data,
    const float* __restrict__ d_loss_ptr,
    const float* __restrict__ inv_valid_ptr,
    int64_t n_elems
) {
    float g_sc = d_loss_ptr[0] * inv_valid_ptr[0];
    int64_t n16 = n_elems >> 4;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    for (int64_t bi = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; bi < n16; bi += stride) {
        __nv_bfloat16* p = data + (bi << 4);
        float v[16];
        ptx_load_bf16x16(p, v);
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] *= g_sc;
        ptx_store_bf16x16(p, v);
    }
    int64_t rem0 = n16 << 4;
    for (int64_t i = rem0 + static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n_elems; i += stride) {
        data[i] = __float2bfloat16(__bfloat162float(data[i]) * g_sc);
    }
}

 // Kernel H5: 1-Pass Stage-2 Unbiased Horvitz-Thompson CE Fwd+Bwd In-Place
extern "C" __global__ void mt_hire_stage2_ce_fwdbwd_tile(
    __nv_bfloat16* __restrict__ logits_tile,
    const int32_t* __restrict__ y_loc_tile,
    const int32_t* __restrict__ meta_n_S,
    const float* __restrict__ meta_tail,
    float* __restrict__ loss_out,
    int T_tile, int U, int V_total,
    float softcap, float z_loss_w, float label_smoothing, int do_bwd,
    const float* __restrict__ d_loss_ptr,
    const float* __restrict__ inv_valid_ptr
) {
    int t = blockIdx.x;
    if (t >= T_tile) return;
    int tid = threadIdx.x, bdim = blockDim.x;
    int lane = tid & 31, wid = tid >> 5, nw = bdim >> 5;

    int n_S = meta_n_S[0];
    float tail_log_w = meta_tail[0];
    float tail_w_lin = meta_tail[1];

    __shared__ float s_wm[8], s_wd[8], s_wz[8];
    __nv_bfloat16* row = logits_tile + (int64_t)t * U;
    int32_t y_loc = y_loc_tile[t];

    if (y_loc < 0) {
        if (tid == 0 && loss_out != nullptr) loss_out[t] = 0.0f;
        if (do_bwd) {
            int n_blk16 = U >> 4;
            int rem_start = n_blk16 << 4;
            if (((uintptr_t)row & 31u) == 0u) {
                float zeros[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
                for (int b = tid; b < n_blk16; b += bdim) ptx_store_bf16x16(row + (b << 4), zeros);
                for (int j = rem_start + tid; j < U; j += bdim) row[j] = __float2bfloat16(0.0f);
            } else {
                for (int j = tid; j < U; j += bdim) row[j] = __float2bfloat16(0.0f);
            }
        }
        return;
    }

    bool has_cap = (softcap > 0.0f);
    float inv_cap = has_cap ? ptx_rcp_f32(softcap) : 0.0f;
    bool has_ls = (label_smoothing > 0.0f);

    float loc_m = -1e30f, loc_d = 0.0f, loc_sz = 0.0f;
    int n_blk16 = U >> 4, rem_start = n_blk16 << 4;
    bool aligned32 = (((uintptr_t)row & 31u) == 0u);

    if (aligned32) {
        for (int b = tid; b < n_blk16; b += bdim) {
            int j0 = b << 4;
            float v[16];
            ptx_load_bf16x16(row + j0, v);
            float bm = -1e30f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float z = has_cap ? (softcap * fast_tanh_f32(v[i] * inv_cap)) : v[i];
                bool is_tail = (j0 + i >= n_S);
                if (has_ls) loc_sz += is_tail ? (z * tail_w_lin) : z;
                float zw = is_tail ? (z + tail_log_w) : z;
                v[i] = zw;
                bm = fmaxf(bm, zw);
            }
            float nm = fmaxf(loc_m, bm);
            float bd = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) bd += fast_ex2_f32((v[i] - nm) * LOG2E_F);
            loc_d = (loc_d > 0.0f) ? __fmaf_rn(loc_d, fast_ex2_f32((loc_m - nm) * LOG2E_F), bd) : bd;
            loc_m = nm;
        }
    } else {
        for (int j = tid; j < rem_start; j += bdim) {
            float raw = __bfloat162float(row[j]);
            float z = has_cap ? (softcap * fast_tanh_f32(raw * inv_cap)) : raw;
            bool is_tail = (j >= n_S);
            if (has_ls) loc_sz += is_tail ? (z * tail_w_lin) : z;
            float zw = is_tail ? (z + tail_log_w) : z;
            float nm = fmaxf(loc_m, zw);
            loc_d = (loc_d > 0.0f)
                ? __fmaf_rn(loc_d, fast_ex2_f32((loc_m - nm) * LOG2E_F), fast_ex2_f32((zw - nm) * LOG2E_F))
                : 1.0f;
            loc_m = nm;
        }
    }
    for (int j = rem_start + tid; j < U; j += bdim) {
        float raw = __bfloat162float(row[j]);
        float z = has_cap ? (softcap * fast_tanh_f32(raw * inv_cap)) : raw;
        bool is_tail = (j >= n_S);
        if (has_ls) loc_sz += is_tail ? (z * tail_w_lin) : z;
        float zw = is_tail ? (z + tail_log_w) : z;
        float nm = fmaxf(loc_m, zw);
        loc_d = (loc_d > 0.0f)
            ? __fmaf_rn(loc_d, fast_ex2_f32((loc_m - nm) * LOG2E_F), fast_ex2_f32((zw - nm) * LOG2E_F))
            : 1.0f;
        loc_m = nm;
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, loc_m, off);
        float od = __shfl_xor_sync(0xffffffffu, loc_d, off);
        float nm = fmaxf(loc_m, om);
        float s1 = (loc_d > 0.0f) ? (loc_d * fast_ex2_f32((loc_m - nm) * LOG2E_F)) : 0.0f;
        float s2 = (od > 0.0f)    ? (od    * fast_ex2_f32((om    - nm) * LOG2E_F)) : 0.0f;
        loc_m = nm;
        loc_d = s1 + s2;
    }
    float wz = has_ls ? warp_reduce_sum(loc_sz) : 0.0f;
    if (lane == 0) {
        s_wm[wid] = loc_m;
        s_wd[wid] = loc_d;
        s_wz[wid] = wz;
    }
    __syncthreads();

    __shared__ float s_lse_t;
    if (tid == 0) {
        float m = -1e30f;
        for (int w = 0; w < nw; ++w) m = fmaxf(m, s_wm[w]);
        float d = 0.0f;
        for (int w = 0; w < nw; ++w) if (s_wd[w] > 0.0f) d += s_wd[w] * fast_ex2_f32((s_wm[w] - m) * LOG2E_F);
        float lse = m + ptx_lg2_f32(fmaxf(d, 1e-30f)) * LN2_F;
        s_lse_t = lse;
        if (loss_out != nullptr) {
            float raw_y = __bfloat162float(row[y_loc]);
            float z_y = has_cap ? (softcap * fast_tanh_f32(raw_y * inv_cap)) : raw_y;
            float ce;
            if (has_ls) {
                float sz = 0.0f;
                for (int w = 0; w < nw; ++w) sz += s_wz[w];
                ce = lse - (1.0f - label_smoothing) * z_y - (label_smoothing / (float)V_total) * sz;
            } else {
                ce = lse - z_y;
            }
            if (z_loss_w > 0.0f) ce = __fmaf_rn(z_loss_w, lse * lse, ce);
            loss_out[t] = ce;
        }
    }
    __syncthreads();
    if (!do_bwd) return;

    float lse = s_lse_t;
    float p_mult = 1.0f + 2.0f * z_loss_w * lse;
    float ls_bias = label_smoothing / (float)V_total;
    float y_sub = 1.0f - label_smoothing;
    float g_sc = (d_loss_ptr != nullptr && inv_valid_ptr != nullptr) ? (d_loss_ptr[0] * inv_valid_ptr[0]) : 1.0f;

    if (aligned32) {
        for (int b = tid; b < n_blk16; b += bdim) {
            int j0 = b << 4;
            float v[16];
            ptx_load_bf16x16(row + j0, v);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float raw = v[i], z = raw, dcap = 1.0f;
                if (has_cap) {
                    float th = fast_tanh_f32(raw * inv_cap);
                    z = softcap * th;
                    dcap = 1.0f - th * th;
                }
                int j = j0 + i;
                bool is_tail = (j >= n_S);
                float zw = is_tail ? (z + tail_log_w) : z;
                float p = fast_ex2_f32((zw - lse) * LOG2E_F);
                float lb = is_tail ? (ls_bias * tail_w_lin) : ls_bias;
                float gz = __fmaf_rn(p, p_mult, -lb);
                if (j == y_loc) gz -= y_sub;
                v[i] = gz * dcap * g_sc;
            }
            ptx_store_bf16x16(row + j0, v);
        }
    } else {
        for (int j = tid; j < rem_start; j += bdim) {
            float raw = __bfloat162float(row[j]), z = raw, dcap = 1.0f;
            if (has_cap) {
                float th = fast_tanh_f32(raw * inv_cap);
                z = softcap * th;
                dcap = 1.0f - th * th;
            }
            bool is_tail = (j >= n_S);
            float zw = is_tail ? (z + tail_log_w) : z;
            float p = fast_ex2_f32((zw - lse) * LOG2E_F);
            float lb = is_tail ? (ls_bias * tail_w_lin) : ls_bias;
            float gz = __fmaf_rn(p, p_mult, -lb);
            if (j == y_loc) gz -= y_sub;
            row[j] = __float2bfloat16(gz * dcap * g_sc);
        }
    }
    for (int j = rem_start + tid; j < U; j += bdim) {
        float raw = __bfloat162float(row[j]), z = raw, dcap = 1.0f;
        if (has_cap) {
            float th = fast_tanh_f32(raw * inv_cap);
            z = softcap * th;
            dcap = 1.0f - th * th;
        }
        bool is_tail = (j >= n_S);
        float zw = is_tail ? (z + tail_log_w) : z;
        float p = fast_ex2_f32((zw - lse) * LOG2E_F);
        float lb = is_tail ? (ls_bias * tail_w_lin) : ls_bias;
        float gz = __fmaf_rn(p, p_mult, -lb);
        if (j == y_loc) gz -= y_sub;
        row[j] = __float2bfloat16(gz * dcap * g_sc);
    }
}

extern "C" __global__ void mt_hire_reduce_loss(
    const float* __restrict__ loss_buf,
    const int32_t* __restrict__ targets,
    float* __restrict__ loss_out,
    float* __restrict__ inv_valid_out,
    int T, int V, int ignore_index
) {
    int tid = threadIdx.x;
    float loc_l = 0.0f, loc_c = 0.0f;
    for (int t = tid; t < T; t += blockDim.x) {
        int32_t y = targets[t];
        if (y != ignore_index && y >= 0 && y < V) {
            loc_l += loss_buf[t];
            loc_c += 1.0f;
        }
    }
    float tot_l = block_reduce_sum_256(loc_l);
    float tot_c = block_reduce_sum_256(loc_c);
    if (tid == 0) {
        float inv_c = (tot_c > 0.0f) ? (1.0f / tot_c) : 0.0f;
        loss_out[0] = tot_l * inv_c;
        inv_valid_out[0] = inv_c;
    }
}
