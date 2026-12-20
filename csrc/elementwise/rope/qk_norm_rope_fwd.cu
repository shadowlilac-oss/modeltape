// SM121A (Blackwell GB10) Unified Dual Q/K RMSNorm + PTX 9.5 `.2pi` 1-op MUFU.SIN/COS RoPE (Forward).
// Zero duplicated PTX: reuses elementwise/rope/rope_common.cuh & csrc/common/*.cuh. Strict 0-spill SM121A.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "elementwise/rope/rope_common.cuh"

extern "C" __global__ void mt_qk_norm_rope_fwd(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ qw,
    const __nv_bfloat16* __restrict__ kw,
    const int32_t* __restrict__ pos_ids,
    const double* __restrict__ inv_freq_over_2pi,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_out,
    float* __restrict__ q_inv_rms,
    float* __restrict__ k_inv_rms,
    int T, int Hq, int Hkv, int hd, int rotary_dim,
    int interleaved, int is_bwd_rope, float eps, float w_offset
) {
    extern __shared__ float s_x_pool[];
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];
    __shared__ float s_qw[512];
    __shared__ float s_kw[512];

    int t = blockIdx.x;
    if (t >= T) return;

    int tid = threadIdx.x, bdim = blockDim.x;
    int wid = tid >> 5, lane = tid & 31, nw = bdim >> 5;
    int half = rotary_dim >> 1;
    float sin_sign = is_bwd_rope ? -1.0f : 1.0f;

    for (int p = tid; p < half; p += bdim) {
        float cyc = mt_rope_cycles(t, p, pos_ids, inv_freq_over_2pi);
        s_sin[p] = sin_sign * fast_sin_2pi_f32(cyc);
        s_cos[p] = fast_cos_2pi_f32(cyc);
    }
    if (qw != nullptr) {
        for (int i = tid; i < hd; i += bdim) s_qw[i] = __bfloat162float(qw[i]) + w_offset;
    }
    if (kw != nullptr) {
        for (int i = tid; i < hd; i += bdim) s_kw[i] = __bfloat162float(kw[i]) + w_offset;
    }
    __syncthreads();

    int total_h = Hq + Hkv;
    bool fast_neox128 = (hd == 128 && rotary_dim == 128 && !interleaved);
    bool fast_neox64  = (hd == 64  && rotary_dim == 64  && !interleaved);
    float inv_hd = 1.0f / (float)hd;

    for (int h_glob = wid; h_glob < total_h; h_glob += nw) {
        bool is_q = (h_glob < Hq);
        int h = is_q ? h_glob : (h_glob - Hq);
        const __nv_bfloat16* src = is_q ? (q_in + ((int64_t)t * Hq + h) * hd) : (k_in + ((int64_t)t * Hkv + h) * hd);
        __nv_bfloat16* dst       = is_q ? (q_out + ((int64_t)t * Hq + h) * hd) : (k_out + ((int64_t)t * Hkv + h) * hd);
        const float* s_nw        = is_q ? (qw ? s_qw : nullptr) : (kw ? s_kw : nullptr);
        float* ir_out            = is_q ? (q_inv_rms ? q_inv_rms + (int64_t)t * Hq + h : nullptr)
                                        : (k_inv_rms ? k_inv_rms + (int64_t)t * Hkv + h : nullptr);

        if (fast_neox128 && (((uintptr_t)src & 3u) == 0u) && (((uintptr_t)dst & 3u) == 0u)) {
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
            uint32_t* d32       = reinterpret_cast<uint32_t*>(dst);
            float x0, x1, y0, y1;
            bf16x2_to_f32x2(s32[lane],      x0, x1);
            bf16x2_to_f32x2(s32[32 + lane], y0, y1);
            int p0 = lane << 1;
            int p1 = p0 + 1;
            if (s_nw != nullptr) {
                float sq = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(y0, y0, y1 * y1)));
                sq = warp_reduce_sum(sq);
                float ir = fast_rsqrt_f32(sq * (1.0f / 128.0f) + eps);
                if (lane == 0 && ir_out != nullptr) *ir_out = ir;
                x0 *= ir * s_nw[p0];
                x1 *= ir * s_nw[p1];
                y0 *= ir * s_nw[64 + p0];
                y1 *= ir * s_nw[64 + p1];
            }
            float c0 = s_cos[p0], s0 = s_sin[p0];
            float c1 = s_cos[p1], s1 = s_sin[p1];
            d32[lane]      = f32x2_to_bf16x2(__fmaf_rn(x0, c0, -y0 * s0), __fmaf_rn(x1, c1, -y1 * s1));
            d32[32 + lane] = f32x2_to_bf16x2(__fmaf_rn(x0, s0,  y0 * c0), __fmaf_rn(x1, s1,  y1 * c1));
        } else if (fast_neox64) {
            float x0 = __bfloat162float(src[lane]);
            float y0 = __bfloat162float(src[32 + lane]);
            if (s_nw != nullptr) {
                float sq = warp_reduce_sum(__fmaf_rn(x0, x0, y0 * y0));
                float ir = fast_rsqrt_f32(sq * (1.0f / 64.0f) + eps);
                if (lane == 0 && ir_out != nullptr) *ir_out = ir;
                x0 *= ir * s_nw[lane];
                y0 *= ir * s_nw[32 + lane];
            }
            float c0 = s_cos[lane], s0 = s_sin[lane];
            dst[lane]      = __float2bfloat16(__fmaf_rn(x0, c0, -y0 * s0));
            dst[32 + lane] = __float2bfloat16(__fmaf_rn(x0, s0,  y0 * c0));
        } else {
            float* sx = s_x_pool + wid * hd;
            float sq = 0.0f;
            if (((hd & 1) == 0) && (((uintptr_t)src & 3u) == 0u)) {
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(src);
                int hd2 = hd >> 1;
                for (int i = lane; i < hd2; i += 32) {
                    float a, b;
                    bf16x2_to_f32x2(s32[i], a, b);
                    sx[2 * i] = a;
                    sx[2 * i + 1] = b;
                    sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
                }
            } else {
                for (int i = lane; i < hd; i += 32) {
                    float v = __bfloat162float(src[i]);
                    sx[i] = v;
                    sq = __fmaf_rn(v, v, sq);
                }
            }
            if (s_nw != nullptr) {
                sq = warp_reduce_sum(sq);
                float ir = fast_rsqrt_f32(sq * inv_hd + eps);
                if (lane == 0 && ir_out != nullptr) *ir_out = ir;
                for (int i = lane; i < hd; i += 32) sx[i] *= ir * s_nw[i];
            }
            __syncwarp();
            for (int p = lane; p < half; p += 32) {
                float c = s_cos[p], s = s_sin[p];
                int i0 = interleaved ? (2 * p) : p;
                int i1 = interleaved ? (2 * p + 1) : (p + half);
                float x0 = sx[i0], x1 = sx[i1];
                dst[i0] = __float2bfloat16(__fmaf_rn(x0, c, -x1 * s));
                dst[i1] = __float2bfloat16(__fmaf_rn(x0, s,  x1 * c));
            }
            for (int i = rotary_dim + lane; i < hd; i += 32) dst[i] = __float2bfloat16(sx[i]);
        }
    }
}
