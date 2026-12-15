// SM121A (Blackwell GB10) Tensor Core Sparse Attention Indexer.
#include "indexer/idx_common.cuh"

extern "C" __global__ void kpool_compress_fwd_kernel(
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ logits,
    const int32_t* __restrict__ pool_beg,
    const int32_t* __restrict__ pool_end,
    __nv_bfloat16* __restrict__ k_pool_out,
    float* __restrict__ alpha_out,
    int N_p, int D, int mode, int H_k, int hk_idx
) {
    int b = blockIdx.x;
    if (b >= N_p) return;
    int beg = pool_beg[b];
    int end = pool_end[b];
    int tid = threadIdx.x;
    if (beg < 0 || end < beg) {
        for (int d = tid; d < D; d += blockDim.x)
            k_pool_out[(int64_t)b * D + d] = __float2bfloat16(0.0f);
        return;
    }
    int len = end - beg + 1;
    __shared__ float s_alpha[128];

    if (mode == 0) {
        float w = 1.0f / (float)len;
        for (int i = tid; i < len; i += blockDim.x) {
            s_alpha[i] = w;
            if (alpha_out != nullptr) alpha_out[beg + i] = w;
        }
    } else if (mode == 1) {
        if (tid == 0) {
            float mx = -1e30f;
            for (int i = 0; i < len; ++i) mx = fmaxf(mx, __bfloat162float(logits[beg + i]));
            float sum = 0.0f;
            for (int i = 0; i < len; ++i) {
                float e = fast_ex2_f32((__bfloat162float(logits[beg + i]) - mx) * LOG2E_F);
                s_alpha[i] = e;
                sum += e;
            }
            float inv = idx_fast_rcp_f32(fmaxf(sum, 1e-30f));
            for (int i = 0; i < len; ++i) {
                float a = s_alpha[i] * inv;
                s_alpha[i] = a;
                if (alpha_out != nullptr) alpha_out[beg + i] = a;
            }
        }
    } else {
        if (tid < len) {
            const __nv_bfloat16* kp = k_in + ((int64_t)(beg + tid) * H_k + hk_idx) * D;
            float sq = 0.0f;
            for (int d = 0; d < D; ++d) {
                float v = __bfloat162float(kp[d]);
                sq = __fmaf_rn(v, v, sq);
            }
            s_alpha[tid] = sqrtf(sq + 1e-8f);
        }
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
            for (int i = 0; i < len; ++i) sum += s_alpha[i];
            float inv = idx_fast_rcp_f32(fmaxf(sum, 1e-30f));
            for (int i = 0; i < len; ++i) {
                float a = s_alpha[i] * inv;
                s_alpha[i] = a;
                if (alpha_out != nullptr) alpha_out[beg + i] = a;
            }
        }
    }
    __syncthreads();

    int n_blk = D >> 4;
    int rem0 = n_blk << 4;
    for (int blk = tid; blk < n_blk; blk += blockDim.x) {
        float acc[16] = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        for (int i = 0; i < len; ++i) {
            float a = s_alpha[i];
            float kv[16];
            idx_load_bf16_16(k_in + ((int64_t)(beg + i) * H_k + hk_idx) * D + blk * 16, kv);
            #pragma unroll
            for (int j = 0; j < 16; ++j) acc[j] = __fmaf_rn(a, kv[j], acc[j]);
        }
        idx_store_bf16_16(k_pool_out + (int64_t)b * D + blk * 16, acc);
    }
    for (int d = rem0 + tid; d < D; d += blockDim.x) {
        float acc = 0.0f;
        for (int i = 0; i < len; ++i) acc = __fmaf_rn(s_alpha[i], __bfloat162float(k_in[((int64_t)(beg + i) * H_k + hk_idx) * D + d]), acc);
        k_pool_out[(int64_t)b * D + d] = __float2bfloat16(acc);
    }
}

extern "C" __global__ void kpool_compress_bwd_kernel(
    const __nv_bfloat16* __restrict__ dk_pool,
    const __nv_bfloat16* __restrict__ k_in,
    const float* __restrict__ alpha,
    const int32_t* __restrict__ pool_beg,
    const int32_t* __restrict__ pool_end,
    __nv_bfloat16* __restrict__ dk_in,
    __nv_bfloat16* __restrict__ d_logits,
    int N_p, int D, int mode_id, int need_dlogits
) {
    int b = blockIdx.x;
    if (b >= N_p) return;
    int beg = pool_beg[b];
    int end = pool_end[b];
    if (beg < 0 || end < beg) return;
    int len = end - beg + 1;
    int tid = threadIdx.x;
    int n_blk = D >> 4;
    int rem0 = n_blk << 4;

    __shared__ float s_da[128];
    __shared__ float s_coeff[128];

    if (need_dlogits || mode_id == 2) {
        if (tid < len) {
            int t = beg + tid;
            float dot = 0.0f;
            float nsq = 1e-8f;
            for (int blk = 0; blk < n_blk; ++blk) {
                float kv[16], g[16];
                idx_load_bf16_16(k_in + (int64_t)t * D + blk * 16, kv);
                idx_load_bf16_16(dk_pool + (int64_t)b * D + blk * 16, g);
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    dot = __fmaf_rn(kv[j], g[j], dot);
                    if (mode_id == 2) nsq = __fmaf_rn(kv[j], kv[j], nsq);
                }
            }
            for (int d = rem0; d < D; ++d) {
                float kv = __bfloat162float(k_in[(int64_t)t * D + d]);
                float gv = __bfloat162float(dk_pool[(int64_t)b * D + d]);
                dot = __fmaf_rn(kv, gv, dot);
                if (mode_id == 2) nsq = __fmaf_rn(kv, kv, nsq);
            }
            s_da[tid] = dot;
            s_coeff[tid] = nsq;
        }
        __syncthreads();
        if (tid == 0) {
            float ad = 0.0f;
            for (int i = 0; i < len; ++i) ad = __fmaf_rn(alpha[beg + i], s_da[i], ad);
            for (int i = 0; i < len; ++i) {
                float a = alpha[beg + i];
                if (need_dlogits) d_logits[beg + i] = __float2bfloat16(a * (s_da[i] - ad));
                if (mode_id == 2) s_coeff[i] = a * (s_da[i] - ad) * idx_fast_rcp_f32(s_coeff[i]);
            }
        }
        __syncthreads();
    }

    for (int blk = tid; blk < n_blk; blk += blockDim.x) {
        float g[16];
        idx_load_bf16_16(dk_pool + (int64_t)b * D + blk * 16, g);
        for (int i = 0; i < len; ++i) {
            float a = alpha[beg + i];
            float out[16];
            if (mode_id == 2) {
                float kv[16];
                idx_load_bf16_16(k_in + (int64_t)(beg + i) * D + blk * 16, kv);
                float c = s_coeff[i];
                #pragma unroll
                for (int j = 0; j < 16; ++j) out[j] = __fmaf_rn(a, g[j], c * kv[j]);
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) out[j] = a * g[j];
            }
            idx_store_bf16_16(dk_in + (int64_t)(beg + i) * D + blk * 16, out);
        }
    }
    for (int d = rem0 + tid; d < D; d += blockDim.x) {
        float gd = __bfloat162float(dk_pool[(int64_t)b * D + d]);
        for (int i = 0; i < len; ++i) {
            float val = alpha[beg + i] * gd;
            if (mode_id == 2) val = __fmaf_rn(s_coeff[i], __bfloat162float(k_in[(int64_t)(beg + i) * D + d]), val);
            dk_in[(int64_t)(beg + i) * D + d] = __float2bfloat16(val);
        }
    }
}
