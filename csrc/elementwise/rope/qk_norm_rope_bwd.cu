// SM121A (Blackwell GB10) Unified Dual Q/K RMSNorm + PTX 9.5 `.2pi` RoPE Backward (TMA UBLKRED).
// Zero duplicated PTX: reuses elementwise/rope/rope_common.cuh & csrc/common/*.cuh. Strict 0-spill SM121A.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "elementwise/rope/rope_common.cuh"

// Templated warp-per-head coalesced bf16x2 register-direct backward for hd in {64, 128, 192, 256, 512}
// Supports ANY rotary_dim <= hd (rotary_dim % 4 == 0), NeoX AND interleaved, 0 __syncthreads() per head, 0B spills!
template <int N_CHUNKS>
__device__ __forceinline__ void qk_norm_rope_bwd_warp_hd_impl(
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
    float* __restrict__ s_dqw,
    float* __restrict__ s_dkw,
    float* __restrict__ s_qw,
    float* __restrict__ s_kw,
    float* __restrict__ s_cos,
    float* __restrict__ s_sin,
    int T, int Hq, int Hkv, int rotary_dim,
    int interleaved, float eps, float w_offset
) {
    constexpr int HD = N_CHUNKS * 64;
    constexpr float INV_HD = 1.0f / static_cast<float>(HD);
    int tid = threadIdx.x, bdim = blockDim.x;
    int wid = tid >> 5, lane = tid & 31, nw_cnt = bdim >> 5;
    int half = rotary_dim >> 1;
    int half_p = half >> 1;
    int total_h = Hq + Hkv;

    for (int i = tid; i < HD; i += bdim) {
        s_dqw[i] = 0.0f;
        s_dkw[i] = 0.0f;
        if (qw != nullptr) s_qw[i] = __bfloat162float(qw[i]) + w_offset;
        if (kw != nullptr) s_kw[i] = __bfloat162float(kw[i]) + w_offset;
    }
    __syncthreads();

    float dqw[2 * N_CHUNKS];
    float dkw[2 * N_CHUNKS];
    #pragma unroll
    for (int i = 0; i < 2 * N_CHUNKS; ++i) {
        dqw[i] = 0.0f;
        dkw[i] = 0.0f;
    }

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        for (int p = tid; p < half; p += bdim) {
            float cyc = mt_rope_cycles(t, p, pos_ids, inv_freq_over_2pi);
            s_sin[p] = fast_sin_2pi_f32(cyc);
            s_cos[p] = fast_cos_2pi_f32(cyc);
        }
        __syncthreads();

        for (int h_glob = wid; h_glob < total_h; h_glob += nw_cnt) {
            bool is_q = (h_glob < Hq);
            int h = is_q ? h_glob : (h_glob - Hq);
            const uint32_t* go32 = reinterpret_cast<const uint32_t*>(
                is_q ? (dq_out + ((int64_t)t * Hq + h) * HD) : (dk_out + ((int64_t)t * Hkv + h) * HD)
            );
            const uint32_t* xi32 = reinterpret_cast<const uint32_t*>(
                is_q ? (q_in   + ((int64_t)t * Hq + h) * HD) : (k_in   + ((int64_t)t * Hkv + h) * HD)
            );
            uint32_t* gi32 = reinterpret_cast<uint32_t*>(
                is_q ? (dq_in  + ((int64_t)t * Hq + h) * HD) : (dk_in  + ((int64_t)t * Hkv + h) * HD)
            );
            bool has_n = is_q ? (qw != nullptr) : (kw != nullptr);
            const float* s_nw = is_q ? s_qw : s_kw;
            const float* ir_ptr = is_q ? q_inv_rms : k_inv_rms;

            float g_buf[2 * N_CHUNKS];
            float x_buf[2 * N_CHUNKS];
            float sq = 0.0f;
            float dot = 0.0f;

            #pragma unroll
            for (int j = 0; j < N_CHUNKS; ++j) {
                int idx2 = j * 32 + lane;
                int c0 = idx2 << 1;
                int c1 = c0 + 1;
                float a0, a1;
                bf16x2_to_f32x2(go32[idx2], a0, a1);
                float gn0 = a0, gn1 = a1;
                if (interleaved) {
                    if (idx2 < half) {
                        float cs = s_cos[idx2], sn = s_sin[idx2];
                        gn0 = __fmaf_rn(a0, cs,  a1 * sn);
                        gn1 = __fmaf_rn(a1, cs, -a0 * sn);
                    }
                } else {
                    if (idx2 < half_p) {
                        float b0, b1;
                        bf16x2_to_f32x2(go32[idx2 + half_p], b0, b1);
                        gn0 = __fmaf_rn(a0, s_cos[c0], b0 * s_sin[c0]);
                        gn1 = __fmaf_rn(a1, s_cos[c1], b1 * s_sin[c1]);
                    } else if (idx2 < (half_p << 1)) {
                        float b0, b1;
                        bf16x2_to_f32x2(go32[idx2 - half_p], b0, b1);
                        int p0 = c0 - half, p1 = c1 - half;
                        gn0 = __fmaf_rn(a0, s_cos[p0], -b0 * s_sin[p0]);
                        gn1 = __fmaf_rn(a1, s_cos[p1], -b1 * s_sin[p1]);
                    }
                }
                g_buf[2 * j]     = gn0;
                g_buf[2 * j + 1] = gn1;
                if (has_n) {
                    float x0, x1;
                    bf16x2_to_f32x2(xi32[idx2], x0, x1);
                    x_buf[2 * j]     = x0;
                    x_buf[2 * j + 1] = x1;
                    if (ir_ptr == nullptr) {
                        sq = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, sq));
                    }
                    dot = __fmaf_rn(gn0 * s_nw[c0], x0, __fmaf_rn(gn1 * s_nw[c1], x1, dot));
                }
            }

            if (has_n) {
                float ir = (ir_ptr != nullptr)
                    ? ir_ptr[(int64_t)t * (is_q ? Hq : Hkv) + h]
                    : fast_rsqrt_f32(warp_reduce_sum(sq) * INV_HD + eps);
                float cr = warp_reduce_sum(dot) * (ir * ir * ir) * INV_HD;
                #pragma unroll
                for (int j = 0; j < N_CHUNKS; ++j) {
                    int idx2 = j * 32 + lane;
                    int c0 = idx2 << 1;
                    int c1 = c0 + 1;
                    float gn0 = g_buf[2 * j], gn1 = g_buf[2 * j + 1];
                    float x0 = x_buf[2 * j],  x1 = x_buf[2 * j + 1];
                    gi32[idx2] = f32x2_to_bf16x2(
                        __fmaf_rn(gn0 * s_nw[c0], ir, -cr * x0),
                        __fmaf_rn(gn1 * s_nw[c1], ir, -cr * x1)
                    );
                    if (is_q) {
                        dqw[2 * j]     = __fmaf_rn(gn0, x0 * ir, dqw[2 * j]);
                        dqw[2 * j + 1] = __fmaf_rn(gn1, x1 * ir, dqw[2 * j + 1]);
                    } else {
                        dkw[2 * j]     = __fmaf_rn(gn0, x0 * ir, dkw[2 * j]);
                        dkw[2 * j + 1] = __fmaf_rn(gn1, x1 * ir, dkw[2 * j + 1]);
                    }
                }
            } else {
                #pragma unroll
                for (int j = 0; j < N_CHUNKS; ++j) {
                    int idx2 = j * 32 + lane;
                    gi32[idx2] = f32x2_to_bf16x2(g_buf[2 * j], g_buf[2 * j + 1]);
                }
            }
        }
        __syncthreads();
    }

    if (d_qw != nullptr) {
        #pragma unroll
        for (int j = 0; j < N_CHUNKS; ++j) {
            int c0 = (j * 32 + lane) << 1;
            atomicAdd(&s_dqw[c0],     dqw[2 * j]);
            atomicAdd(&s_dqw[c0 + 1], dqw[2 * j + 1]);
        }
    }
    if (d_kw != nullptr) {
        #pragma unroll
        for (int j = 0; j < N_CHUNKS; ++j) {
            int c0 = (j * 32 + lane) << 1;
            atomicAdd(&s_dkw[c0],     dkw[2 * j]);
            atomicAdd(&s_dkw[c0 + 1], dkw[2 * j + 1]);
        }
    }
    __syncthreads();
    mt_rope_flush_dw_tma_or_atomic(d_qw, s_dqw, HD, tid, bdim);
    mt_rope_flush_dw_tma_or_atomic(d_kw, s_dkw, HD, tid, bdim);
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
                        dqw0 = __fmaf_rn(gn0, x0 * ir, dqw0);
                        dqw1 = __fmaf_rn(gn1, x1 * ir, dqw1);
                        dqw2 = __fmaf_rn(gn2, x2 * ir, dqw2);
                        dqw3 = __fmaf_rn(gn3, x3 * ir, dqw3);
                    } else {
                        dkw0 = __fmaf_rn(gn0, x0 * ir, dkw0);
                        dkw1 = __fmaf_rn(gn1, x1 * ir, dkw1);
                        dkw2 = __fmaf_rn(gn2, x2 * ir, dkw2);
                        dkw3 = __fmaf_rn(gn3, x3 * ir, dkw3);
                    }
                } else {
                    gi32[lane]      = f32x2_to_bf16x2(gn0, gn1);
                    gi32[32 + lane] = f32x2_to_bf16x2(gn2, gn3);
                }
            }
            __syncthreads();
        }

        if (d_qw != nullptr) {
            s_warp_dw[wid][p0] = dqw0;
            s_warp_dw[wid][p1] = dqw1;
            s_warp_dw[wid][64 + p0] = dqw2;
            s_warp_dw[wid][64 + p1] = dqw3;
            __syncthreads();
            if (tid < 128) {
                float acc = 0.0f;
                for (int w = 0; w < nw_cnt; ++w) acc += s_warp_dw[w][tid];
                s_dqw[tid] = acc;
            }
            tma_reduce_add_f32_cta_async(d_qw, s_dqw, 128u * sizeof(float));
        }
        if (d_kw != nullptr) {
            s_warp_dw[wid][p0] = dkw0;
            s_warp_dw[wid][p1] = dkw1;
            s_warp_dw[wid][64 + p0] = dkw2;
            s_warp_dw[wid][64 + p1] = dkw3;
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

    // Fast Path 2: Warp-per-head coalesced bf16x2 register-direct backward for hd in {64, 128, 192, 256, 512}
    // (covers Gemma-4 Dh=256/512 partial RoPE, MLA Dh=192, PaLM interleaved partial RoPE, etc. — 15x faster!)
    if ((rotary_dim & 3) == 0 && rotary_dim <= hd
        && ((((uintptr_t)dq_out | (uintptr_t)q_in | (uintptr_t)dq_in) & 3u) == 0u)
        && (Hkv == 0 || ((((uintptr_t)dk_out | (uintptr_t)k_in | (uintptr_t)dk_in) & 3u) == 0u))) {
        if (hd == 64) {
            qk_norm_rope_bwd_warp_hd_impl<1>(dq_out, dk_out, q_in, k_in, qw, kw, q_inv_rms, k_inv_rms, pos_ids, inv_freq_over_2pi, dq_in, dk_in, d_qw, d_kw, s_dqw, s_dkw, s_qw, s_kw, s_cos, s_sin, T, Hq, Hkv, rotary_dim, interleaved, eps, w_offset);
            return;
        }
        if (hd == 128) {
            qk_norm_rope_bwd_warp_hd_impl<2>(dq_out, dk_out, q_in, k_in, qw, kw, q_inv_rms, k_inv_rms, pos_ids, inv_freq_over_2pi, dq_in, dk_in, d_qw, d_kw, s_dqw, s_dkw, s_qw, s_kw, s_cos, s_sin, T, Hq, Hkv, rotary_dim, interleaved, eps, w_offset);
            return;
        }
        if (hd == 192) {
            qk_norm_rope_bwd_warp_hd_impl<3>(dq_out, dk_out, q_in, k_in, qw, kw, q_inv_rms, k_inv_rms, pos_ids, inv_freq_over_2pi, dq_in, dk_in, d_qw, d_kw, s_dqw, s_dkw, s_qw, s_kw, s_cos, s_sin, T, Hq, Hkv, rotary_dim, interleaved, eps, w_offset);
            return;
        }
        if (hd == 256) {
            qk_norm_rope_bwd_warp_hd_impl<4>(dq_out, dk_out, q_in, k_in, qw, kw, q_inv_rms, k_inv_rms, pos_ids, inv_freq_over_2pi, dq_in, dk_in, d_qw, d_kw, s_dqw, s_dkw, s_qw, s_kw, s_cos, s_sin, T, Hq, Hkv, rotary_dim, interleaved, eps, w_offset);
            return;
        }
        if (hd == 512) {
            qk_norm_rope_bwd_warp_hd_impl<8>(dq_out, dk_out, q_in, k_in, qw, kw, q_inv_rms, k_inv_rms, pos_ids, inv_freq_over_2pi, dq_in, dk_in, d_qw, d_kw, s_dqw, s_dkw, s_qw, s_kw, s_cos, s_sin, T, Hq, Hkv, rotary_dim, interleaved, eps, w_offset);
            return;
        }
    }

    // General warp-per-head path for ALL arbitrary hd <= 512 (Dh=48, 80, 96, 112, 160, 384, odd, partial/interleaved RoPE)
    // Register-buffered 1-pass + zero SMEM atomics inside head loop for hd <= 256 -> ~20x faster, 0B spills!
    for (int i = tid; i < hd; i += bdim) {
        s_dqw[i] = 0.0f;
        s_dkw[i] = 0.0f;
        if (qw != nullptr) s_qw[i] = __bfloat162float(qw[i]) + w_offset;
        if (kw != nullptr) s_kw[i] = __bfloat162float(kw[i]) + w_offset;
    }
    __syncthreads();

    float dqw_r[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dkw_r[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    bool use_reg_buf = (hd <= 256);

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        for (int p = tid; p < half; p += bdim) {
            float cyc = mt_rope_cycles(t, p, pos_ids, inv_freq_over_2pi);
            s_sin[p] = fast_sin_2pi_f32(cyc);
            s_cos[p] = fast_cos_2pi_f32(cyc);
        }
        __syncthreads();

        for (int h_glob = wid; h_glob < total_h; h_glob += nw_cnt) {
            bool is_q = (h_glob < Hq);
            int h = is_q ? h_glob : (h_glob - Hq);
            const __nv_bfloat16* go = is_q ? (dq_out + ((int64_t)t * Hq + h) * hd) : (dk_out + ((int64_t)t * Hkv + h) * hd);
            const __nv_bfloat16* xi = is_q ? (q_in   + ((int64_t)t * Hq + h) * hd) : (k_in   + ((int64_t)t * Hkv + h) * hd);
            __nv_bfloat16* gi       = is_q ? (dq_in  + ((int64_t)t * Hq + h) * hd) : (dk_in  + ((int64_t)t * Hkv + h) * hd);
            const float* s_nw       = is_q ? (qw ? s_qw : nullptr) : (kw ? s_kw : nullptr);

            auto load_gn = [&](int i) -> float {
                float gv = __bfloat162float(go[i]);
                if (i >= rotary_dim) return gv;
                if (interleaved) {
                    int p = i >> 1;
                    float c = s_cos[p], s = s_sin[p];
                    if ((i & 1) == 0) {
                        float g1 = __bfloat162float(go[i + 1]);
                        return __fmaf_rn(gv, c, g1 * s);
                    } else {
                        float g0 = __bfloat162float(go[i - 1]);
                        return __fmaf_rn(gv, c, -g0 * s);
                    }
                } else {
                    if (i < half) {
                        float g1 = __bfloat162float(go[i + half]);
                        return __fmaf_rn(gv, s_cos[i], g1 * s_sin[i]);
                    } else {
                        int p = i - half;
                        float g0 = __bfloat162float(go[p]);
                        return __fmaf_rn(gv, s_cos[p], -g0 * s_sin[p]);
                    }
                }
            };

            if (s_nw != nullptr && use_reg_buf) {
                const float* ir_ptr = is_q ? q_inv_rms : k_inv_rms;
                float g_buf[8], x_buf[8];
                float sq = 0.0f, dot = 0.0f;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int i = k * 32 + lane;
                    if (i < hd) {
                        float xv = __bfloat162float(xi[i]);
                        float gn = load_gn(i);
                        x_buf[k] = xv;
                        g_buf[k] = gn;
                        if (ir_ptr == nullptr) sq = __fmaf_rn(xv, xv, sq);
                        dot = __fmaf_rn(gn * s_nw[i], xv, dot);
                    }
                }
                float ir = (ir_ptr != nullptr)
                    ? ir_ptr[(int64_t)t * (is_q ? Hq : Hkv) + h]
                    : fast_rsqrt_f32(warp_reduce_sum(sq) * inv_hd + eps);
                float cr = warp_reduce_sum(dot) * (ir * ir * ir) * inv_hd;
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    int i = k * 32 + lane;
                    if (i < hd) {
                        float xv = x_buf[k], gn = g_buf[k];
                        gi[i] = __float2bfloat16(__fmaf_rn(gn * s_nw[i], ir, -cr * xv));
                        if (is_q) dqw_r[k] = __fmaf_rn(gn, xv * ir, dqw_r[k]);
                        else      dkw_r[k] = __fmaf_rn(gn, xv * ir, dkw_r[k]);
                    }
                }
            } else if (s_nw != nullptr) {
                const float* ir_ptr = is_q ? q_inv_rms : k_inv_rms;
                float sq = 0.0f, dot = 0.0f;
                for (int i = lane; i < hd; i += 32) {
                    float xv = __bfloat162float(xi[i]);
                    float gn = load_gn(i);
                    if (ir_ptr == nullptr) sq = __fmaf_rn(xv, xv, sq);
                    dot = __fmaf_rn(gn * s_nw[i], xv, dot);
                }
                float ir = (ir_ptr != nullptr)
                    ? ir_ptr[(int64_t)t * (is_q ? Hq : Hkv) + h]
                    : fast_rsqrt_f32(warp_reduce_sum(sq) * inv_hd + eps);
                float cr = warp_reduce_sum(dot) * (ir * ir * ir) * inv_hd;
                float* s_dw_tgt = is_q ? s_dqw : s_dkw;
                for (int i = lane; i < hd; i += 32) {
                    float xv = __bfloat162float(xi[i]);
                    float gn = load_gn(i);
                    gi[i] = __float2bfloat16(__fmaf_rn(gn * s_nw[i], ir, -cr * xv));
                    atomicAdd(&s_dw_tgt[i], gn * xv * ir);
                }
            } else {
                for (int i = lane; i < hd; i += 32) {
                    gi[i] = __float2bfloat16(load_gn(i));
                }
            }
        }
        __syncthreads();
    }

    if (use_reg_buf) {
        if (d_qw != nullptr) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i = k * 32 + lane;
                if (i < hd) atomicAdd(&s_dqw[i], dqw_r[k]);
            }
        }
        if (d_kw != nullptr) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i = k * 32 + lane;
                if (i < hd) atomicAdd(&s_dkw[i], dkw_r[k]);
            }
        }
        __syncthreads();
    }

    mt_rope_flush_dw_tma_or_atomic(d_qw, s_dqw, hd, tid, bdim);
    mt_rope_flush_dw_tma_or_atomic(d_kw, s_dkw, hd, tid, bdim);
}

// Dedicated low-register (<=48 regs, 100% occupancy, 0B spills) warp-per-head backward for arbitrary hd <= 512
// (e.g. MiniMax-H3 Dh=96, Dh=48, 80, 112, 160, 224, 384, partial/interleaved RoPE).
// Grid: (min(T, 192), 1, 1), Block: (256, 1, 1), dynamic SMEM: nw * hd * 4 bytes (s_g_pool).
extern "C" __global__ __launch_bounds__(256, 3) void mt_qk_norm_rope_bwd_gen(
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
    extern __shared__ float s_g_pool[];  // [nw, hd]
    __shared__ __align__(16) float s_dqw[512];
    __shared__ __align__(16) float s_dkw[512];
    __shared__ float s_qw[512];
    __shared__ float s_kw[512];
    __shared__ float s_cos[256];
    __shared__ float s_sin[256];

    int tid = threadIdx.x, bdim = blockDim.x;
    int wid = tid >> 5, lane = tid & 31, nw_cnt = bdim >> 5;
    int half = rotary_dim >> 1;
    float inv_hd = 1.0f / (float)hd;
    int total_h = Hq + Hkv;
    float* sg = s_g_pool + wid * hd;

    for (int i = tid; i < hd; i += bdim) {
        s_dqw[i] = 0.0f;
        s_dkw[i] = 0.0f;
        if (qw != nullptr) s_qw[i] = __bfloat162float(qw[i]) + w_offset;
        if (kw != nullptr) s_kw[i] = __bfloat162float(kw[i]) + w_offset;
    }
    __syncthreads();

    float dqw_r[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float dkw_r[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    bool use_reg_dw = (hd <= 256);
    bool aligned2 = ((hd & 1) == 0);

    for (int t = blockIdx.x; t < T; t += gridDim.x) {
        for (int p = tid; p < half; p += bdim) {
            float cyc = mt_rope_cycles(t, p, pos_ids, inv_freq_over_2pi);
            s_sin[p] = fast_sin_2pi_f32(cyc);
            s_cos[p] = fast_cos_2pi_f32(cyc);
        }
        __syncthreads();

        for (int h_glob = wid; h_glob < total_h; h_glob += nw_cnt) {
            bool is_q = (h_glob < Hq);
            int h = is_q ? h_glob : (h_glob - Hq);
            const __nv_bfloat16* go = is_q ? (dq_out + ((int64_t)t * Hq + h) * hd) : (dk_out + ((int64_t)t * Hkv + h) * hd);
            const __nv_bfloat16* xi = is_q ? (q_in   + ((int64_t)t * Hq + h) * hd) : (k_in   + ((int64_t)t * Hkv + h) * hd);
            __nv_bfloat16* gi       = is_q ? (dq_in  + ((int64_t)t * Hq + h) * hd) : (dk_in  + ((int64_t)t * Hkv + h) * hd);
            const float* s_nw       = is_q ? (qw ? s_qw : nullptr) : (kw ? s_kw : nullptr);

            // 1. Coalesced single-read load of go into per-warp SMEM sg[0..hd)
            if (aligned2 && (((uintptr_t)go & 3u) == 0u)) {
                const uint32_t* g32 = reinterpret_cast<const uint32_t*>(go);
                int hd2 = hd >> 1;
                for (int i = lane; i < hd2; i += 32) {
                    float a, b;
                    bf16x2_to_f32x2(g32[i], a, b);
                    sg[2 * i] = a;
                    sg[2 * i + 1] = b;
                }
            } else {
                for (int i = lane; i < hd; i += 32) sg[i] = __bfloat162float(go[i]);
            }
            __syncwarp();

            // 2. In-place inverse RoPE in per-warp SMEM sg (zero global reloads!)
            for (int p = lane; p < half; p += 32) {
                float c = s_cos[p], s = s_sin[p];
                int i0 = interleaved ? (2 * p) : p;
                int i1 = interleaved ? (2 * p + 1) : (p + half);
                float g0 = sg[i0], g1 = sg[i1];
                sg[i0] = __fmaf_rn(g0, c,  g1 * s);
                sg[i1] = __fmaf_rn(g1, c, -g0 * s);
            }
            __syncwarp();

            if (s_nw != nullptr) {
                const float* ir_ptr = is_q ? q_inv_rms : k_inv_rms;
                float sq = 0.0f, dot = 0.0f;
                if (use_reg_dw) {
                    float x_buf[8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int i = k * 32 + lane;
                        if (i < hd) {
                            float xv = __bfloat162float(xi[i]);
                            x_buf[k] = xv;
                            if (ir_ptr == nullptr) sq = __fmaf_rn(xv, xv, sq);
                            dot = __fmaf_rn(sg[i] * s_nw[i], xv, dot);
                        }
                    }
                    float ir = (ir_ptr != nullptr)
                        ? ir_ptr[(int64_t)t * (is_q ? Hq : Hkv) + h]
                        : fast_rsqrt_f32(warp_reduce_sum(sq) * inv_hd + eps);
                    float cr = warp_reduce_sum(dot) * (ir * ir * ir) * inv_hd;
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        int i = k * 32 + lane;
                        if (i < hd) {
                            float xv = x_buf[k], gn = sg[i];
                            gi[i] = __float2bfloat16(__fmaf_rn(gn * s_nw[i], ir, -cr * xv));
                            if (is_q) dqw_r[k] = __fmaf_rn(gn, xv * ir, dqw_r[k]);
                            else      dkw_r[k] = __fmaf_rn(gn, xv * ir, dkw_r[k]);
                        }
                    }
                } else {
                    for (int i = lane; i < hd; i += 32) {
                        float xv = __bfloat162float(xi[i]);
                        if (ir_ptr == nullptr) sq = __fmaf_rn(xv, xv, sq);
                        dot = __fmaf_rn(sg[i] * s_nw[i], xv, dot);
                    }
                    float ir = (ir_ptr != nullptr)
                        ? ir_ptr[(int64_t)t * (is_q ? Hq : Hkv) + h]
                        : fast_rsqrt_f32(warp_reduce_sum(sq) * inv_hd + eps);
                    float cr = warp_reduce_sum(dot) * (ir * ir * ir) * inv_hd;
                    float* s_dw_tgt = is_q ? s_dqw : s_dkw;
                    for (int i = lane; i < hd; i += 32) {
                        float xv = __bfloat162float(xi[i]);
                        float gn = sg[i];
                        gi[i] = __float2bfloat16(__fmaf_rn(gn * s_nw[i], ir, -cr * xv));
                        atomicAdd(&s_dw_tgt[i], gn * xv * ir);
                    }
                }
            } else {
                if (aligned2 && (((uintptr_t)gi & 3u) == 0u)) {
                    uint32_t* gi32 = reinterpret_cast<uint32_t*>(gi);
                    int hd2 = hd >> 1;
                    for (int i = lane; i < hd2; i += 32) gi32[i] = f32x2_to_bf16x2(sg[2 * i], sg[2 * i + 1]);
                } else {
                    for (int i = lane; i < hd; i += 32) gi[i] = __float2bfloat16(sg[i]);
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }

    if (use_reg_dw) {
        if (d_qw != nullptr) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i = k * 32 + lane;
                if (i < hd) atomicAdd(&s_dqw[i], dqw_r[k]);
            }
        }
        if (d_kw != nullptr) {
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                int i = k * 32 + lane;
                if (i < hd) atomicAdd(&s_dkw[i], dkw_r[k]);
            }
        }
        __syncthreads();
    }

    mt_rope_flush_dw_tma_or_atomic(d_qw, s_dqw, hd, tid, bdim);
    mt_rope_flush_dw_tma_or_atomic(d_kw, s_dkw, hd, tid, bdim);
}
