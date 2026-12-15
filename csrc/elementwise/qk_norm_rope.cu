// SM121A (Blackwell GB10) Unified Dual Q/K RMSNorm + PTX 9.5 `.2pi` 1-op MUFU.SIN/COS RoPE (Fwd + TMA UBLKRED Bwd).
// Zero duplicated PTX: reuses csrc/common/{ptx_mem,ptx_math,ptx_quant,reduce}.cuh. Strict 0-spill SM121A.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

__device__ __forceinline__ float mt_rope_cycles(
    int t, int pair_idx,
    const int32_t* __restrict__ pos_ids,
    const double* __restrict__ inv_freq_over_2pi
) {
    int32_t pos = (pos_ids != nullptr) ? pos_ids[t] : t;
    double cyc = (double)pos * inv_freq_over_2pi[pair_idx];
    cyc = cyc - floor(cyc);
    return static_cast<float>(cyc);
}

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
                x0 *= ir * s_nw[p0];      x1 *= ir * s_nw[p1];
                y0 *= ir * s_nw[64 + p0]; y1 *= ir * s_nw[64 + p1];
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
                    sx[2 * i] = a; sx[2 * i + 1] = b;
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

// Persistent Warp-Parallel Fused QK-RMSNorm + `.2pi` RoPE Backward (1 warp/head fast path + TMA UBLKRED)
extern "C" __global__ void mt_qk_norm_rope_bwd(
    const __nv_bfloat16* __restrict__ dq_out,
    const __nv_bfloat16* __restrict__ dk_out,
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ qw,
    const __nv_bfloat16* __restrict__ kw,
    const float* __restrict__ q_inv_rms,
    const float* __restrict__ k_inv_rms,
    const int32_t* __restrict__ pos_ids,
    const double* __restrict__ inv_freq_over_2pi,
    __nv_bfloat16* __restrict__ dq_in,
    __nv_bfloat16* __restrict__ dk_in,
    float* __restrict__ d_qw,
    float* __restrict__ d_kw,
    int T, int Hq, int Hkv, int hd, int rotary_dim,
    int interleaved, float eps, float w_offset
) {
    __shared__ __align__(16) float s_dqw[512];
    __shared__ __align__(16) float s_dkw[512];
    __shared__ float s_qw[512];
    __shared__ float s_kw[512];
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];
    __shared__ float s_g[512];
    __shared__ float s_x[512];
    __shared__ float s_wred[16];
    __shared__ float s_cr;
    __shared__ float s_ir;
    __shared__ float s_warp_dw[8][128];

    int tid = threadIdx.x, bdim = blockDim.x;
    int wid = tid >> 5, lane = tid & 31, nw_cnt = bdim >> 5;
    int half = rotary_dim >> 1;
    float inv_hd = 1.0f / (float)hd;
    int total_h = Hq + Hkv;

    // Fast Path 1: Warp-per-head register-direct coalesced backward for hd == 128 NeoX
    if (hd == 128 && rotary_dim == 128 && !interleaved && nw_cnt <= 8
        && ((((uintptr_t)dq_out | (uintptr_t)q_in | (uintptr_t)dq_in) & 3u) == 0u)
        && (Hkv == 0 || ((((uintptr_t)dk_out | (uintptr_t)k_in | (uintptr_t)dk_in) & 3u) == 0u))) {
        int p0 = lane << 1;
        int p1 = p0 + 1;
        float qw0 = 0.0f, qw1 = 0.0f, qw2 = 0.0f, qw3 = 0.0f;
        float kw0 = 0.0f, kw1 = 0.0f, kw2 = 0.0f, kw3 = 0.0f;
        if (qw != nullptr) {
            qw0 = __bfloat162float(qw[p0]) + w_offset;
            qw1 = __bfloat162float(qw[p1]) + w_offset;
            qw2 = __bfloat162float(qw[64 + p0]) + w_offset;
            qw3 = __bfloat162float(qw[64 + p1]) + w_offset;
        }
        if (kw != nullptr) {
            kw0 = __bfloat162float(kw[p0]) + w_offset;
            kw1 = __bfloat162float(kw[p1]) + w_offset;
            kw2 = __bfloat162float(kw[64 + p0]) + w_offset;
            kw3 = __bfloat162float(kw[64 + p1]) + w_offset;
        }
        float dqw0 = 0.0f, dqw1 = 0.0f, dqw2 = 0.0f, dqw3 = 0.0f;
        float dkw0 = 0.0f, dkw1 = 0.0f, dkw2 = 0.0f, dkw3 = 0.0f;

        for (int t = blockIdx.x; t < T; t += gridDim.x) {
            for (int p = tid; p < 64; p += bdim) {
                float cyc = mt_rope_cycles(t, p, pos_ids, inv_freq_over_2pi);
                s_sin[p] = fast_sin_2pi_f32(cyc);
                s_cos[p] = fast_cos_2pi_f32(cyc);
            }
            __syncthreads();

            float c0 = s_cos[p0], s0 = s_sin[p0];
            float c1 = s_cos[p1], s1 = s_sin[p1];

            for (int h_glob = wid; h_glob < total_h; h_glob += nw_cnt) {
                bool is_q = (h_glob < Hq);
                int h = is_q ? h_glob : (h_glob - Hq);
                const uint32_t* go32 = reinterpret_cast<const uint32_t*>(
                    is_q ? (dq_out + ((int64_t)t * Hq + h) * 128) : (dk_out + ((int64_t)t * Hkv + h) * 128)
                );
                const uint32_t* xi32 = reinterpret_cast<const uint32_t*>(
                    is_q ? (q_in   + ((int64_t)t * Hq + h) * 128) : (k_in   + ((int64_t)t * Hkv + h) * 128)
                );
                uint32_t* gi32 = reinterpret_cast<uint32_t*>(
                    is_q ? (dq_in  + ((int64_t)t * Hq + h) * 128) : (dk_in  + ((int64_t)t * Hkv + h) * 128)
                );

                float g0, g1, g2, g3;
                bf16x2_to_f32x2(go32[lane],      g0, g1);
                bf16x2_to_f32x2(go32[32 + lane], g2, g3);

                float gn0 = __fmaf_rn(g0, c0,  g2 * s0);
                float gn1 = __fmaf_rn(g1, c1,  g3 * s1);
                float gn2 = __fmaf_rn(g2, c0, -g0 * s0);
                float gn3 = __fmaf_rn(g3, c1, -g1 * s1);

                bool has_n = is_q ? (qw != nullptr) : (kw != nullptr);
                if (has_n) {
                    float x0, x1, x2, x3;
                    bf16x2_to_f32x2(xi32[lane],      x0, x1);
                    bf16x2_to_f32x2(xi32[32 + lane], x2, x3);

                    const float* ir_ptr = is_q ? q_inv_rms : k_inv_rms;
                    float ir;
                    if (ir_ptr != nullptr) {
                        ir = ir_ptr[(int64_t)t * (is_q ? Hq : Hkv) + h];
                    } else {
                        float sq = warp_reduce_sum(__fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(x2, x2, x3 * x3))));
                        ir = fast_rsqrt_f32(sq * (1.0f / 128.0f) + eps);
                    }

                    float w0 = is_q ? qw0 : kw0, w1 = is_q ? qw1 : kw1;
                    float w2 = is_q ? qw2 : kw2, w3 = is_q ? qw3 : kw3;

                    float dot = warp_reduce_sum(
                        __fmaf_rn(gn0 * w0, x0, __fmaf_rn(gn1 * w1, x1, __fmaf_rn(gn2 * w2, x2, (gn3 * w3) * x3)))
                    );
                    float cr = dot * (ir * ir * ir) * (1.0f / 128.0f);

                    gi32[lane]      = f32x2_to_bf16x2(__fmaf_rn(gn0 * w0, ir, -cr * x0), __fmaf_rn(gn1 * w1, ir, -cr * x1));
                    gi32[32 + lane] = f32x2_to_bf16x2(__fmaf_rn(gn2 * w2, ir, -cr * x2), __fmaf_rn(gn3 * w3, ir, -cr * x3));

                    if (is_q) {
                        dqw0 = __fmaf_rn(gn0, x0 * ir, dqw0); dqw1 = __fmaf_rn(gn1, x1 * ir, dqw1);
                        dqw2 = __fmaf_rn(gn2, x2 * ir, dqw2); dqw3 = __fmaf_rn(gn3, x3 * ir, dqw3);
                    } else {
                        dkw0 = __fmaf_rn(gn0, x0 * ir, dkw0); dkw1 = __fmaf_rn(gn1, x1 * ir, dkw1);
                        dkw2 = __fmaf_rn(gn2, x2 * ir, dkw2); dkw3 = __fmaf_rn(gn3, x3 * ir, dkw3);
                    }
                } else {
                    gi32[lane]      = f32x2_to_bf16x2(gn0, gn1);
                    gi32[32 + lane] = f32x2_to_bf16x2(gn2, gn3);
                }
            }
            __syncthreads();
        }

        if (d_qw != nullptr) {
            s_warp_dw[wid][p0] = dqw0; s_warp_dw[wid][p1] = dqw1;
            s_warp_dw[wid][64 + p0] = dqw2; s_warp_dw[wid][64 + p1] = dqw3;
            __syncthreads();
            if (tid < 128) {
                float acc = 0.0f;
                for (int w = 0; w < nw_cnt; ++w) acc += s_warp_dw[w][tid];
                s_dqw[tid] = acc;
            }
            tma_reduce_add_f32_cta_async(d_qw, s_dqw, 128u * sizeof(float));
        }
        if (d_kw != nullptr) {
            s_warp_dw[wid][p0] = dkw0; s_warp_dw[wid][p1] = dkw1;
            s_warp_dw[wid][64 + p0] = dkw2; s_warp_dw[wid][64 + p1] = dkw3;
            __syncthreads();
            if (tid < 128) {
                float acc = 0.0f;
                for (int w = 0; w < nw_cnt; ++w) acc += s_warp_dw[w][tid];
                s_dkw[tid] = acc;
            }
            tma_reduce_add_f32_cta_async(d_kw, s_dkw, 128u * sizeof(float));
        }
        return;
    }

    // General path for ALL other hd <= 512 (hd=16, 64, 256, 512, partial RoPE, interleaved)
    for (int i = tid; i < hd; i += bdim) {
        s_dqw[i] = 0.0f; s_dkw[i] = 0.0f;
        if (qw != nullptr) s_qw[i] = __bfloat162float(qw[i]) + w_offset;
        if (kw != nullptr) s_kw[i] = __bfloat162float(kw[i]) + w_offset;
    }
    __syncthreads();

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        for (int p = tid; p < half; p += bdim) {
            float cyc = mt_rope_cycles(t, p, pos_ids, inv_freq_over_2pi);
            s_sin[p] = fast_sin_2pi_f32(cyc);
            s_cos[p] = fast_cos_2pi_f32(cyc);
        }
        __syncthreads();

        for (int h_glob = 0; h_glob < total_h; ++h_glob) {
            bool is_q = (h_glob < Hq);
            int h = is_q ? h_glob : (h_glob - Hq);
            const __nv_bfloat16* go = is_q ? (dq_out + ((int64_t)t * Hq + h) * hd) : (dk_out + ((int64_t)t * Hkv + h) * hd);
            const __nv_bfloat16* xi = is_q ? (q_in   + ((int64_t)t * Hq + h) * hd) : (k_in   + ((int64_t)t * Hkv + h) * hd);
            __nv_bfloat16* gi       = is_q ? (dq_in  + ((int64_t)t * Hq + h) * hd) : (dk_in  + ((int64_t)t * Hkv + h) * hd);
            const float* s_nw       = is_q ? (qw ? s_qw : nullptr) : (kw ? s_kw : nullptr);

            for (int p = tid; p < half; p += bdim) {
                float c = s_cos[p], s = s_sin[p];
                int i0 = interleaved ? (2 * p) : p;
                int i1 = interleaved ? (2 * p + 1) : (p + half);
                float g0 = __bfloat162float(go[i0]);
                float g1 = __bfloat162float(go[i1]);
                s_g[i0] = __fmaf_rn(g0, c,  g1 * s);
                s_g[i1] = __fmaf_rn(g1, c, -g0 * s);
            }
            for (int i = rotary_dim + tid; i < hd; i += bdim) s_g[i] = __bfloat162float(go[i]);
            __syncthreads();

            if (s_nw != nullptr) {
                const float* ir_ptr = is_q ? q_inv_rms : k_inv_rms;
                float sq = 0.0f, dot = 0.0f;
                for (int i = tid; i < hd; i += bdim) {
                    float xv = __bfloat162float(xi[i]);
                    s_x[i] = xv;
                    if (ir_ptr == nullptr) sq = __fmaf_rn(xv, xv, sq);
                    dot = __fmaf_rn(s_g[i] * s_nw[i], xv, dot);
                }
                if (ir_ptr == nullptr) {
                    sq = warp_reduce_sum(sq);
                    if (lane == 0) s_wred[wid] = sq;
                    __syncthreads();
                    if (tid == 0) {
                        float tot = 0.0f;
                        for (int w = 0; w < nw_cnt; ++w) tot += s_wred[w];
                        s_ir = fast_rsqrt_f32(tot * inv_hd + eps);
                    }
                    __syncthreads();
                } else {
                    if (tid == 0) s_ir = ir_ptr[(int64_t)t * (is_q ? Hq : Hkv) + h];
                    __syncthreads();
                }
                float ir = s_ir;
                dot = warp_reduce_sum(dot);
                if (lane == 0) s_wred[wid] = dot;
                __syncthreads();
                if (tid == 0) {
                    float tot = 0.0f;
                    for (int w = 0; w < nw_cnt; ++w) tot += s_wred[w];
                    s_cr = tot * (ir * ir * ir) * inv_hd;
                }
                __syncthreads();
                float cr = s_cr;
                float* s_dw_tgt = is_q ? s_dqw : s_dkw;
                for (int i = tid; i < hd; i += bdim) {
                    float xv = s_x[i], g = s_g[i];
                    gi[i] = __float2bfloat16(__fmaf_rn(g * s_nw[i], ir, -cr * xv));
                    s_dw_tgt[i] = __fmaf_rn(g, xv * ir, s_dw_tgt[i]);
                }
            } else {
                for (int i = tid; i < hd; i += bdim) gi[i] = __float2bfloat16(s_g[i]);
            }
            __syncthreads();
        }
    }

    uint32_t nbytes = (uint32_t)hd * sizeof(float);
    bool tma_ok = ((nbytes & 15u) == 0u);
    if (d_qw != nullptr) {
        if (tma_ok && (((uintptr_t)d_qw & 15u) == 0u)) tma_reduce_add_f32_cta_async(d_qw, s_dqw, nbytes);
        else for (int i = tid; i < hd; i += bdim) atomicAdd(d_qw + i, s_dqw[i]);
    }
    if (d_kw != nullptr) {
        if (tma_ok && (((uintptr_t)d_kw & 15u) == 0u)) tma_reduce_add_f32_cta_async(d_kw, s_dkw, nbytes);
        else for (int i = tid; i < hd; i += bdim) atomicAdd(d_kw + i, s_dkw[i]);
    }
}
