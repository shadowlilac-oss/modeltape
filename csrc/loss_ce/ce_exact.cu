 // SM121A (Blackwell GB10) MTP Target Shift + L2-Tiled Exact Cut Cross-Entropy (Online LSE Fwd + In-Place Bwd).
 // Zero duplicated PTX: reuses csrc/common/{ptx_mem,ptx_math,ptx_quant,reduce}.cuh. Strict 0-spill SM121A.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

 // Zero-overhead GPU MTP target shift + packed cu_seqlens / pos doc-boundary masking (CUDA-Graph safe).
extern "C" __global__ void mt_ce_shift_targets(
    const int32_t* __restrict__ targets,
    const int32_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ pos,
    int32_t* __restrict__ shifted_out,
    int T, int num_cu, int shift, int ignore_index
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    int ts = t + shift;
    if (ts >= T) {
        shifted_out[t] = ignore_index;
        return;
    }
    if (cu_seqlens != nullptr && num_cu >= 2) {
        int lo = 0, hi = num_cu;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (cu_seqlens[mid] <= t) lo = mid + 1;
            else hi = mid;
        }
        if (lo == 0 || lo >= num_cu || ts >= cu_seqlens[lo]) {
            shifted_out[t] = ignore_index;
            return;
        }
    } else if (pos != nullptr) {
        int p0 = pos[t];
        bool same_doc = (pos[ts] == p0 + shift);
        if (same_doc && shift > 1) {
            for (int s = 1; s < shift; ++s) {
                if (pos[t + s] != p0 + s) {
                    same_doc = false;
                    break;
                }
            }
        }
        if (!same_doc) {
            shifted_out[t] = ignore_index;
            return;
        }
    }
    shifted_out[t] = targets[ts];
}

 // 1-pass 256-bit streaming Online LSE + Softcap (MUFU.TANH) + Label Smoothing + Ignore Index
extern "C" __global__ void mt_ce_tile_online_lse_fwd(
    const __nv_bfloat16* __restrict__ logits_tile,
    const int32_t* __restrict__ targets_tile,
    float* __restrict__ lse_acc,
    float* __restrict__ target_logit,
    float* __restrict__ sum_z_acc,
    int T_tile, int V_tile, int v0, int V_total,
    float softcap, int ignore_index, int is_first_vtile
) {
    int t = blockIdx.x;
    if (t >= T_tile) return;

    int tid = threadIdx.x, bdim = blockDim.x;
    int wid = tid >> 5, lane = tid & 31, nw = bdim >> 5;

    int32_t y = targets_tile[t];
    if (y == ignore_index || y < 0 || y >= V_total) {
        if (tid == 0 && is_first_vtile) {
            lse_acc[t] = 0.0f;
            target_logit[t] = 0.0f;
            if (sum_z_acc != nullptr) sum_z_acc[t] = 0.0f;
        }
        return;
    }

    const __nv_bfloat16* row = logits_tile + (int64_t)t * V_tile;
    bool has_cap = (softcap > 0.0f);
    float inv_cap = has_cap ? ptx_rcp_f32(softcap) : 0.0f;

    __shared__ float s_wm[8], s_wd[8], s_wz[8];

    if (tid == 0 && y >= v0 && y < v0 + V_tile) {
        float raw_y = __bfloat162float(row[y - v0]);
        target_logit[t] = has_cap ? (softcap * fast_tanh_f32(raw_y * inv_cap)) : raw_y;
    }

    float loc_m = -1e30f, loc_d = 0.0f, loc_sumz = 0.0f;
    int n_blk = V_tile >> 4;
    int rem_start = n_blk << 4;

    if (((uintptr_t)row & 31u) == 0u) {
        for (int blk = tid; blk < n_blk; blk += bdim) {
            float v[16];
            ptx_load_bf16x16(row + blk * 16, v);
            float bm = -1e30f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float z = has_cap ? (softcap * fast_tanh_f32(v[i] * inv_cap)) : v[i];
                v[i] = z;
                bm = fmaxf(bm, z);
                if (sum_z_acc != nullptr) loc_sumz += z;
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
            float fv = __bfloat162float(row[j]);
            float z = has_cap ? (softcap * fast_tanh_f32(fv * inv_cap)) : fv;
            if (sum_z_acc != nullptr) loc_sumz += z;
            float nm = fmaxf(loc_m, z);
            loc_d = (loc_d > 0.0f)
                ? __fmaf_rn(loc_d, fast_ex2_f32((loc_m - nm) * LOG2E_F), fast_ex2_f32((z - nm) * LOG2E_F))
                : 1.0f;
            loc_m = nm;
        }
    }
    for (int j = rem_start + tid; j < V_tile; j += bdim) {
        float fv = __bfloat162float(row[j]);
        float z = has_cap ? (softcap * fast_tanh_f32(fv * inv_cap)) : fv;
        if (sum_z_acc != nullptr) loc_sumz += z;
        float nm = fmaxf(loc_m, z);
        loc_d = (loc_d > 0.0f)
            ? __fmaf_rn(loc_d, fast_ex2_f32((loc_m - nm) * LOG2E_F), fast_ex2_f32((z - nm) * LOG2E_F))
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
    float wz = (sum_z_acc != nullptr) ? warp_reduce_sum(loc_sumz) : 0.0f;
    if (lane == 0) {
        s_wm[wid] = loc_m;
        s_wd[wid] = loc_d;
        s_wz[wid] = wz;
    }
    __syncthreads();

    if (tid == 0) {
        float m = -1e30f;
        for (int w = 0; w < nw; ++w) m = fmaxf(m, s_wm[w]);
        float d = 0.0f;
        for (int w = 0; w < nw; ++w) {
            if (s_wd[w] > 0.0f) d += s_wd[w] * fast_ex2_f32((s_wm[w] - m) * LOG2E_F);
        }
        float lse_tile = m + ptx_lg2_f32(fmaxf(d, 1e-30f)) * LN2_F;
        if (is_first_vtile) {
            lse_acc[t] = lse_tile;
        } else {
            float lse_old = lse_acc[t];
            float hi = fmaxf(lse_old, lse_tile);
            float diff = -fabsf(lse_old - lse_tile);
            lse_acc[t] = hi + log1pf(fast_ex2_f32(diff * LOG2E_F));
        }
        if (sum_z_acc != nullptr) {
            float sz = 0.0f;
            for (int w = 0; w < nw; ++w) sz += s_wz[w];
            sum_z_acc[t] = is_first_vtile ? sz : (sum_z_acc[t] + sz);
        }
    }
}

extern "C" __global__ void mt_ce_finalize_loss(
    const int32_t* __restrict__ targets,
    const float* __restrict__ lse,
    const float* __restrict__ target_logit,
    const float* __restrict__ sum_z,
    float* __restrict__ loss_out,
    float* __restrict__ inv_valid_out,
    int T, int V, float z_loss_w, float label_smoothing, int ignore_index
) {
    int tid = threadIdx.x;
    float loc_loss = 0.0f, loc_cnt = 0.0f;
    float inv_V = label_smoothing / (float)V;
    float keep_y = 1.0f - label_smoothing;

    for (int t = tid; t < T; t += blockDim.x) {
        int32_t y = targets[t];
        if (y != ignore_index && y >= 0 && y < V) {
            float lv = lse[t];
            float tl = target_logit[t];
            float ce = (sum_z != nullptr && label_smoothing > 0.0f)
                ? (lv - keep_y * tl - inv_V * sum_z[t])
                : (lv - tl);
            if (z_loss_w > 0.0f) ce = __fmaf_rn(z_loss_w, lv * lv, ce);
            loc_loss += ce;
            loc_cnt += 1.0f;
        }
    }
    float tot_loss = block_reduce_sum_256(loc_loss);
    float tot_cnt = block_reduce_sum_256(loc_cnt);
    if (tid == 0) {
        float inv_c = (tot_cnt > 0.0f) ? (1.0f / tot_cnt) : 0.0f;
        loss_out[0] = tot_loss * inv_c;
        inv_valid_out[0] = inv_c;
    }
}

extern "C" __global__ void mt_ce_tile_bwd_inplace(
    __nv_bfloat16* __restrict__ logits_tile,
    const int32_t* __restrict__ targets_tile,
    const float* __restrict__ lse_tile,
    int T_tile, int V_tile, int v0, int V_total,
    float softcap, float z_loss_w, float label_smoothing, int ignore_index
) {
    int t = blockIdx.x;
    if (t >= T_tile) return;

    int tid = threadIdx.x, bdim = blockDim.x;
    __nv_bfloat16* row = logits_tile + (int64_t)t * V_tile;
    int32_t y = targets_tile[t];
    int n_blk = V_tile >> 4;
    int rem_start = n_blk << 4;

    if (y == ignore_index || y < 0 || y >= V_total) {
        if (((uintptr_t)row & 31u) == 0u) {
            float zeros[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
            for (int blk = tid; blk < n_blk; blk += bdim) ptx_store_bf16x16(row + blk * 16, zeros);
            for (int j = rem_start + tid; j < V_tile; j += bdim) row[j] = __float2bfloat16(0.0f);
        } else {
            for (int j = tid; j < V_tile; j += bdim) row[j] = __float2bfloat16(0.0f);
        }
        return;
    }

    float lse = lse_tile[t];
    float p_mult = 1.0f + 2.0f * z_loss_w * lse;
    float ls_bias = label_smoothing / (float)V_total;
    float y_sub = 1.0f - label_smoothing;
    bool has_cap = (softcap > 0.0f);
    float inv_cap = has_cap ? ptx_rcp_f32(softcap) : 0.0f;
    int y_local = y - v0;

    if (((uintptr_t)row & 31u) == 0u) {
        for (int blk = tid; blk < n_blk; blk += bdim) {
            float v[16], g[16];
            ptx_load_bf16x16(row + blk * 16, v);
            int base_j = blk * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float raw = v[i], z = raw, dcap = 1.0f;
                if (has_cap) {
                    float th = fast_tanh_f32(raw * inv_cap);
                    z = softcap * th;
                    dcap = 1.0f - th * th;
                }
                float p = fast_ex2_f32((z - lse) * LOG2E_F);
                float gz = __fmaf_rn(p, p_mult, -ls_bias);
                if (base_j + i == y_local) gz -= y_sub;
                g[i] = gz * dcap;
            }
            ptx_store_bf16x16(row + blk * 16, g);
        }
    } else {
        for (int j = tid; j < rem_start; j += bdim) {
            float raw = __bfloat162float(row[j]), z = raw, dcap = 1.0f;
            if (has_cap) {
                float th = fast_tanh_f32(raw * inv_cap);
                z = softcap * th;
                dcap = 1.0f - th * th;
            }
            float p = fast_ex2_f32((z - lse) * LOG2E_F);
            float gz = __fmaf_rn(p, p_mult, -ls_bias);
            if (j == y_local) gz -= y_sub;
            row[j] = __float2bfloat16(gz * dcap);
        }
    }
    for (int j = rem_start + tid; j < V_tile; j += bdim) {
        float raw = __bfloat162float(row[j]), z = raw, dcap = 1.0f;
        if (has_cap) {
            float th = fast_tanh_f32(raw * inv_cap);
            z = softcap * th;
            dcap = 1.0f - th * th;
        }
        float p = fast_ex2_f32((z - lse) * LOG2E_F);
        float gz = __fmaf_rn(p, p_mult, -ls_bias);
        if (j == y_local) gz -= y_sub;
        row[j] = __float2bfloat16(gz * dcap);
    }
}
