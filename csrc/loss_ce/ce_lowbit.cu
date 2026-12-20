 // SM121A (Blackwell GB10) Low-Bit Exact Chunked Cross-Entropy Support Kernels
 // (NVFP4 / MXFP8 / Hybrid L2-tiled exact CE):
 //   1. `mt_ce_tile_bwd_boost_inplace`: 256-bit fused dZ = boost * (softmax(Z) - onehot) with
 //      softcap / z_loss / label_smoothing / ignore_index so NVFP4 E2M1 preserves small probabilities!
 //   2. `mt_ce_axpy_scaled_bf16`: 256-bit streaming dst = (d_loss * inv_valid * scale) * src + beta * dst
 //      (100% GPU-resident, zero CPU sync, CUDA-Graph safe!).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"

 // In-place boosted backward gradient over a [T_tile, V_tile] logits tile.
 // Grid: (T_tile,), Block: (128,)
extern "C" __global__ void mt_ce_tile_bwd_boost_inplace(
    __nv_bfloat16* __restrict__ logits_tile,
    const int32_t* __restrict__ targets_tile,
    const float* __restrict__ lse_tile,
    int T_tile, int V_tile, int v0, int V_total,
    float softcap, float z_loss_w, float label_smoothing, int ignore_index,
    float boost
) {
    int t = blockIdx.x;
    if (t >= T_tile) return;

    int tid = threadIdx.x, bdim = blockDim.x;
    __nv_bfloat16* row = logits_tile + static_cast<int64_t>(t) * V_tile;
    int32_t y = targets_tile[t];
    int n_blk = V_tile >> 4;
    int rem_start = n_blk << 4;

    if (y == ignore_index || y < 0 || y >= V_total) {
        if ((reinterpret_cast<uintptr_t>(row) & 31u) == 0u) {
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
    float ls_bias = label_smoothing / static_cast<float>(V_total);
    float y_sub = 1.0f - label_smoothing;
    bool has_cap = (softcap > 0.0f);
    float inv_cap = has_cap ? ptx_rcp_f32(softcap) : 0.0f;
    int y_local = y - v0;

    if ((reinterpret_cast<uintptr_t>(row) & 31u) == 0u) {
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
                g[i] = gz * dcap * boost;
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
            row[j] = __float2bfloat16(gz * dcap * boost);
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
        row[j] = __float2bfloat16(gz * dcap * boost);
    }
}

 // 256-bit streaming GPU-scaled AXPY: dst[i] = (d_loss[0] * inv_valid[0] * scale_const) * src[i] + beta * dst[i].
 // Grid: (cdiv((N >> 4) + 1, 256),), Block: (256,)
extern "C" __global__ void mt_ce_axpy_scaled_bf16(
    __nv_bfloat16* __restrict__ dst,
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ d_loss_ptr,
    const float* __restrict__ inv_valid_ptr,
    int64_t N, float scale_const, float beta
) {
    float alpha = scale_const
        * (d_loss_ptr ? d_loss_ptr[0] : 1.0f)
        * (inv_valid_ptr ? inv_valid_ptr[0] : 1.0f);

    int64_t n_blk = N >> 4;
    int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (bi < n_blk) {
        float sv[16], dv[16];
        ptx_load_bf16x16(src + (bi << 4), sv);
        if (beta != 0.0f) {
            ptx_load_bf16x16(dst + (bi << 4), dv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) dv[i] = __fmaf_rn(alpha, sv[i], beta * dv[i]);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) dv[i] = alpha * sv[i];
        }
        ptx_store_bf16x16(dst + (bi << 4), dv);
    } else if (bi == n_blk) {
        for (int64_t p = n_blk << 4; p < N; ++p) {
            float s = __bfloat162float(src[p]);
            float d = (beta != 0.0f) ? __bfloat162float(dst[p]) : 0.0f;
            dst[p] = __float2bfloat16(__fmaf_rn(alpha, s, beta * d));
        }
    }
}
