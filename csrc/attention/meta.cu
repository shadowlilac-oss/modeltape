// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

extern "C" __global__ void mt_attn_doc_bounds_kernel(
    const int32_t* __restrict__ cu_seqlens,  // [n_docs + 1]
    int32_t* __restrict__ doc_start_arr,     // [T]
    int32_t* __restrict__ doc_end_arr,       // [T]
    int T, int n_docs
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    if (cu_seqlens == nullptr || n_docs <= 0) {
        doc_start_arr[t] = 0;
        doc_end_arr[t]   = T;
        return;
    }
    int lo = 0, hi = n_docs - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid + 1] <= t) lo = mid + 1;
        else hi = mid;
    }
    doc_start_arr[t] = cu_seqlens[lo];
    doc_end_arr[t]   = cu_seqlens[lo + 1];
}

// Computes exact Delta[t, hq] = dot(dO[t, hq], O[t, hq]) AND exact d_sink[hq] = -sum_t p_sink * Delta!
// Vectorized 128-bit loads (8 BF16s/lane) -> ~250 GB/s on GB10 LPDDR5X!
// Grid: (cdiv(T * H_q, 8), 1, 1), Block: (256, 1, 1) — 1 warp per contiguous (t, hq) row!
extern "C" __global__ void mt_attn_delta_dsink_kernel(
    const __nv_bfloat16* __restrict__ dO,    // [T, H_q, D_v]
    const __nv_bfloat16* __restrict__ O,     // [T, H_q, D_v]
    const float* __restrict__ LSE_log2,      // [T, H_q]
    const __nv_bfloat16* __restrict__ sink,  // optional [H_q]
    float* __restrict__ Delta,               // [T, H_q]
    float* __restrict__ d_sink_f32,          // optional [H_q] (zeroed before launch)
    int T, int H_q, int D_v
) {
    int64_t row = (int64_t)blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= (int64_t)T * H_q) return;

    int64_t row_off = row * D_v;
    const __nv_bfloat16* dop = dO + row_off;
    const __nv_bfloat16* op  = O  + row_off;
    float acc = 0.0f;
    if ((D_v & 15) == 0 && ((((uintptr_t)dop | (uintptr_t)op) & 31u) == 0u)) {
        int n16 = D_v >> 4;
        for (int i = lane; i < n16; i += 32) {
            u32x8 a = ld_global_256_ef(dop + (i << 4));
            u32x8 b = ld_global_256_ef(op  + (i << 4));
            float a0, a1, b0, b1;
            bf16x2_to_f32x2(a.x0, a0, a1); bf16x2_to_f32x2(b.x0, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
            bf16x2_to_f32x2(a.x1, a0, a1); bf16x2_to_f32x2(b.x1, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
            bf16x2_to_f32x2(a.x2, a0, a1); bf16x2_to_f32x2(b.x2, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
            bf16x2_to_f32x2(a.x3, a0, a1); bf16x2_to_f32x2(b.x3, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
            bf16x2_to_f32x2(a.x4, a0, a1); bf16x2_to_f32x2(b.x4, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
            bf16x2_to_f32x2(a.x5, a0, a1); bf16x2_to_f32x2(b.x5, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
            bf16x2_to_f32x2(a.x6, a0, a1); bf16x2_to_f32x2(b.x6, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
            bf16x2_to_f32x2(a.x7, a0, a1); bf16x2_to_f32x2(b.x7, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
        }
    } else if ((D_v & 7) == 0 && ((((uintptr_t)dop | (uintptr_t)op) & 15u) == 0u)) {
        const uint4* dop4 = reinterpret_cast<const uint4*>(dop);
        const uint4* op4  = reinterpret_cast<const uint4*>(op);
        int n8 = D_v >> 3;
        for (int i = lane; i < n8; i += 32) {
            uint4 a = dop4[i], b = op4[i];
            float a0, a1, b0, b1;
            bf16x2_to_f32x2(a.x, a0, a1); bf16x2_to_f32x2(b.x, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
            bf16x2_to_f32x2(a.y, a0, a1); bf16x2_to_f32x2(b.y, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
            bf16x2_to_f32x2(a.z, a0, a1); bf16x2_to_f32x2(b.z, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
            bf16x2_to_f32x2(a.w, a0, a1); bf16x2_to_f32x2(b.w, b0, b1); acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
        }
    } else {
        for (int d = lane; d < D_v; d += 32) {
            acc = __fmaf_rn(__bfloat162float(dop[d]), __bfloat162float(op[d]), acc);
        }
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        Delta[row] = acc;
        if (sink != nullptr && d_sink_f32 != nullptr) {
            int hq = static_cast<int>(row % H_q);
            float sv_log2 = __bfloat162float(sink[hq]) * LOG2E_F;
            float p_sink = fast_ex2_f32(sv_log2 - LSE_log2[row]);
            atomicAdd(&d_sink_f32[hq], -p_sink * acc);
        }
    }
}

// L1-normalize each row of p_teacher[T, K] in-place (for DSA Sparse Indexer KL distillation).
// Grid: (T, 1, 1), Block: (128, 1, 1)
extern "C" __global__ void mt_attn_l1_norm_rows_kernel(
    float* __restrict__ p_teacher,  // [T, K]
    int T, int K
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_w[4];
    float* row = p_teacher + (int64_t)t * K;
    float acc = 0.0f;
    for (int k = tid; k < K; k += 128) acc += row[k];
    acc = warp_reduce_sum(acc);
    if (lane == 0) s_w[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
        s_w[0] = (tot > 1e-20f) ? attn_rcp_f32(tot) : 0.0f;
    }
    __syncthreads();
    float inv = s_w[0];
    for (int k = tid; k < K; k += 128) row[k] *= inv;
}

// Zero-sync on-GPU BF16 dynamic per-tensor dO scale estimator (CUDA-Graph safe).
// Computes out_pair[0] = G = 6.0 / amax(|dO|) and out_pair[1] = 1 / G so dO' = G * dO
// never underflows NVFP4 UE4M3 scales (min 2^-9) when CE divides loss by large T!
extern "C" __global__ void mt_attn_do_scale_bf16(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ out_pair, // [0] = scale_up (G), [1] = scale_down (1/G)
    int64_t numel
) {
    int tid = threadIdx.x;
    float mx = 0.0f;
    int64_t n8 = numel >> 3;
    const uint4* x4 = reinterpret_cast<const uint4*>(x);
    if (numel <= 131072) {
        for (int64_t i = tid; i < n8; i += 256) {
            uint4 v = x4[i];
            float a, b;
            bf16x2_to_f32x2(v.x, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            bf16x2_to_f32x2(v.y, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            bf16x2_to_f32x2(v.z, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            bf16x2_to_f32x2(v.w, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
        }
        for (int64_t i = (n8 << 3) + tid; i < numel; i += 256) {
            mx = fmaxf(mx, fabsf(__bfloat162float(x[i])));
        }
    } else {
        int64_t step = (n8 + 16383) / 16384;
        for (int s = tid; s < 16384; s += 256) {
            int64_t idx = static_cast<int64_t>(s) * step;
            if (idx < n8) {
                uint4 v = x4[idx];
                float a, b;
                bf16x2_to_f32x2(v.x, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
                bf16x2_to_f32x2(v.y, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
                bf16x2_to_f32x2(v.z, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
                bf16x2_to_f32x2(v.w, a, b); mx = fmaxf(mx, fmaxf(fabsf(a), fabsf(b)));
            }
        }
        mx *= 1.5f;
    }

    float v = block_reduce_max_256(mx);
    if (tid == 0) {
        if (v > 1e-20f) {
            out_pair[0] = 6.0f / v;
            out_pair[1] = v * (1.0f / 6.0f);
        } else {
            out_pair[0] = 0.0f;
            out_pair[1] = 0.0f;
        }
    }
}

// Fast FP16 -> BF16 unscale cast (for 128-bit FP16x2 Gather-Sparse atomic dK/dV buffer!)
extern "C" __global__ void mt_attn_f16_unscale_to_bf16(
    const uint16_t* __restrict__ src_f16,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t N_elem, float inv_scale,
    const float* __restrict__ do_scale_pair
) {
    float eff = inv_scale * ((do_scale_pair != nullptr) ? do_scale_pair[1] : 1.0f);
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < N_elem) {
        uint2 v = *reinterpret_cast<const uint2*>(src_f16 + i);
        float a0, a1, a2, a3;
        unpack_f16x2_to_f32x2(v.x, a0, a1);
        unpack_f16x2_to_f32x2(v.y, a2, a3);
        uint32_t b0 = f32x2_to_bf16x2(a0 * eff, a1 * eff);
        uint32_t b1 = f32x2_to_bf16x2(a2 * eff, a3 * eff);
        *reinterpret_cast<uint2*>(dst_bf16 + i) = make_uint2(b0, b1);
    } else {
        for (int64_t j = i; j < N_elem; ++j) {
            float lo, hi;
            unpack_f16x2_to_f32x2(static_cast<uint32_t>(src_f16[j]), lo, hi);
            dst_bf16[j] = __float2bfloat16(lo * eff);
        }
    }
}

// Strided FP16 [N_rows, D_pad] -> BF16 [N_rows, D_out] unscale cast
extern "C" __global__ void mt_attn_f16_unscale_to_bf16_2d(
    const uint16_t* __restrict__ src_f16,
    __nv_bfloat16* __restrict__ dst_bf16,
    int N_rows, int D_pad, int D_out, float inv_scale,
    const float* __restrict__ do_scale_pair
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)N_rows * D_out;
    if (idx >= tot) return;
    float eff = inv_scale * ((do_scale_pair != nullptr) ? do_scale_pair[1] : 1.0f);
    int r = (int)(idx / D_out);
    int c = (int)(idx - (int64_t)r * D_out);
    float lo, hi;
    unpack_f16x2_to_f32x2(static_cast<uint32_t>(src_f16[(int64_t)r * D_pad + c]), lo, hi);
    dst_bf16[idx] = __float2bfloat16(lo * eff);
}
