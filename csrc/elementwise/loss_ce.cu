// SM121A online-softmax chunked Cross-Entropy (zero [T, V] logit allocation, optional softcap & z-loss).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_math.cuh"
#include "common/reduce.cuh"

// Exact online-softmax CE Fwd (1 CTA per token, tiles across vocab V -> O(1) VRAM!)
extern "C" __global__ void mt_ce_fwd(
    const __nv_bfloat16* __restrict__ x,       // [T, D]
    const __nv_bfloat16* __restrict__ w,       // [V, D]
    const int32_t* __restrict__ targets,       // [T]
    float* __restrict__ lse_out,               // [T]
    float* __restrict__ loss_sum_out,          // [1] (zeroed before launch!)
    int T, int D, int V, float softcap, float z_loss_w
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int tgt = targets[t];
    if (tgt < 0 || tgt >= V) {
        if (tid == 0) lse_out[t] = 0.0f;
        return;
    }

    extern __shared__ float smem[];
    float* s_x = smem; // [D]
    for (int d = tid; d < D; d += blockDim.x) s_x[d] = __bfloat162float(x[(int64_t)t * D + d]);
    __syncthreads();

    float local_max = -1e38f;
    float local_sum = 0.0f;
    float tgt_logit = 0.0f;

    // 8 warps process 8 vocab rows in parallel per iteration!
    for (int v = wid; v < V; v += 8) {
        const __nv_bfloat16* wv = w + (int64_t)v * D;
        float dot = 0.0f;
        for (int d = lane; d < D; d += 32) {
            dot = __fmaf_rn(s_x[d], __bfloat162float(wv[d]), dot);
        }
        dot = warp_reduce_sum(dot);
        if (lane == 0) {
            if (softcap > 0.0f) dot = softcap * fast_tanh_f32(dot / softcap);
            if (v == tgt) tgt_logit = dot;
            if (dot > local_max) {
                local_sum = local_sum * expf(local_max - dot) + 1.0f;
                local_max = dot;
            } else {
                local_sum += expf(dot - local_max);
            }
        }
    }

    __shared__ float s_max[8], s_sum[8], s_tgt[8];
    if (lane == 0) {
        s_max[wid] = local_max;
        s_sum[wid] = local_sum;
        s_tgt[wid] = (tgt % 8 == wid) ? tgt_logit : 0.0f;
    }
    __syncthreads();

    if (tid == 0) {
        float gmax = -1e38f;
        for (int k = 0; k < 8; ++k) gmax = fmaxf(gmax, s_max[k]);
        float gsum = 0.0f;
        for (int k = 0; k < 8; ++k) gsum += s_sum[k] * expf(s_max[k] - gmax);
        float lse = gmax + logf(fmaxf(gsum, 1e-20f));
        float tl = s_tgt[tgt & 7];
        lse_out[t] = lse;
        float tok_loss = (lse - tl) + z_loss_w * lse * lse;
        atomicAdd(loss_sum_out, tok_loss / (float)T);
    }
}

// Exact online-softmax CE Bwd (computes exact dx [T, D] and exact dw_f32 [V, D], O(1) VRAM!)
extern "C" __global__ void mt_ce_bwd(
    const float* __restrict__ d_loss,          // [1]
    const __nv_bfloat16* __restrict__ x,       // [T, D]
    const __nv_bfloat16* __restrict__ w,       // [V, D]
    const int32_t* __restrict__ targets,       // [T]
    const float* __restrict__ lse_in,          // [T]
    __nv_bfloat16* __restrict__ dx_out,        // [T, D]
    float* __restrict__ dw_f32,                // [V, D] (zeroed before launch!)
    int T, int D, int V, float softcap, float z_loss_w
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int tgt = targets[t];
    if (tgt < 0 || tgt >= V) {
        for (int d = tid; d < D; d += blockDim.x) dx_out[(int64_t)t * D + d] = __float2bfloat16(0.0f);
        return;
    }

    extern __shared__ float smem[];
    float* s_x  = smem;       // [D]
    float* s_dx = smem + D;   // [D]
    for (int d = tid; d < D; d += blockDim.x) {
        s_x[d] = __bfloat162float(x[(int64_t)t * D + d]);
        s_dx[d] = 0.0f;
    }
    __syncthreads();

    float lse = lse_in[t];
    float g_scale = d_loss[0] / (float)T;
    float z_mult = 1.0f + 2.0f * z_loss_w * lse;

    for (int v = wid; v < V; v += 8) {
        const __nv_bfloat16* wv = w + (int64_t)v * D;
        float raw = 0.0f;
        for (int d = lane; d < D; d += 32) {
            raw = __fmaf_rn(s_x[d], __bfloat162float(wv[d]), raw);
        }
        raw = warp_reduce_sum(raw);
        float z = raw;
        float dcap = 1.0f;
        if (softcap > 0.0f) {
            float th = fast_tanh_f32(raw / softcap);
            z = softcap * th;
            dcap = 1.0f - th * th;
        }
        float prob = expf(z - lse);
        float dz = g_scale * (prob * z_mult - ((v == tgt) ? 1.0f : 0.0f)) * dcap;
        float* dw_v = dw_f32 + (int64_t)v * D;
        for (int d = lane; d < D; d += 32) {
            float w_val = __bfloat162float(wv[d]);
            atomicAdd(&s_dx[d], dz * w_val);
            atomicAdd(&dw_v[d], dz * s_x[d]);
        }
    }
    __syncthreads();
    for (int d = tid; d < D; d += blockDim.x) {
        dx_out[(int64_t)t * D + d] = __float2bfloat16(s_dx[d]);
    }
}
