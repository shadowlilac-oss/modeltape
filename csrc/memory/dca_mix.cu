// SM121A (Blackwell GB10) DeepCrossAttention (DCA / GRN-v3, arXiv:2502.06785).
// Single-pass 256-bit LDG/STG.256 multi-head depth mixing (reads each H_k ONCE across all M heads!):
//   z_{t,m,k} = <w_m, H_k[t]>
//   a_{t,m,k} = b_{m,k} + ReLU(z_{t,m,k})
//   Y_m[t, d] = sum_{k=0..K-1} a_{t,m,k} * H_k[t, d]
// Persistent SMEM-reduced backward (single read of H_k & dY_m, <=128 global atomics for dW & dB).
// Strict 0B register spills; fast templates for M in {1, 3} + arbitrary (M, K, D) general fallback.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

// ----------------------------------------------------------------------------
// 1. Single-Pass Multi-Head Forward Fast Path (M in {1, 3}, D <= 4096, D % 16 == 0)
// ----------------------------------------------------------------------------
template <int M_FAST>
__device__ __forceinline__ void dca_mix_fwd_fast_impl(
    const uint64_t* __restrict__ H_ptrs,   // [K] const __nv_bfloat16*
    const uint64_t* __restrict__ W_ptrs,   // [M_FAST] const __nv_bfloat16* (each [D])
    const uint64_t* __restrict__ B_ptrs,   // [M_FAST] const __nv_bfloat16* (each [K])
    const uint64_t* __restrict__ Y_ptrs,   // [M_FAST] __nv_bfloat16* (each [T, D])
    float* __restrict__ z_out,             // [T, M_FAST, K] f32 (nullable)
    int T, int K, int D
) {
    int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_blk = D >> 4;
    int d0 = tid * 16;

    // Cache w[m][d0..d0+15] in SMEM (per-thread exclusive slice: 0 bank conflicts, frees 24 regs for M=3).
    __shared__ __align__(16) uint32_t s_w[M_FAST][256 * 8];
    __shared__ float s_dot[M_FAST][8];
    __shared__ float s_a[M_FAST];

    if (tid < n_blk) {
        #pragma unroll
        for (int m = 0; m < M_FAST; ++m) {
            const __nv_bfloat16* wm = reinterpret_cast<const __nv_bfloat16*>(W_ptrs[m]);
            u32x8 wp = ld_global_256_safe(wm + d0);
            uint32_t* dst = &s_w[m][tid * 8];
            dst[0] = wp.x0; dst[1] = wp.x1; dst[2] = wp.x2; dst[3] = wp.x3;
            dst[4] = wp.x4; dst[5] = wp.x5; dst[6] = wp.x6; dst[7] = wp.x7;
        }
    }

    float acc[M_FAST][16];
    #pragma unroll
    for (int m = 0; m < M_FAST; ++m) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[m][i] = 0.0f;
    }

    int64_t tok_off = static_cast<int64_t>(t) * D;
    for (int k = 0; k < K; ++k) {
        float hv[16];
        if (tid < n_blk) {
            const __nv_bfloat16* hk = reinterpret_cast<const __nv_bfloat16*>(H_ptrs[k]) + tok_off;
            ptx_load_bf16x16(hk + d0, hv);
        }

        #pragma unroll
        for (int m = 0; m < M_FAST; ++m) {
            float dm = 0.0f;
            if (tid < n_blk) {
                const uint32_t* wp = &s_w[m][tid * 8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    float w0, w1;
                    bf16x2_to_f32x2(wp[j], w0, w1);
                    dm = __fmaf_rn(hv[2 * j],     w0, dm);
                    dm = __fmaf_rn(hv[2 * j + 1], w1, dm);
                }
            }
            dm = warp_reduce_sum(dm);
            if (lane == 0) s_dot[m][wid] = dm;
        }
        __syncthreads();

        if (tid < M_FAST) {
            float zm = s_dot[tid][0] + s_dot[tid][1] + s_dot[tid][2] + s_dot[tid][3]
                     + s_dot[tid][4] + s_dot[tid][5] + s_dot[tid][6] + s_dot[tid][7];
            if (z_out != nullptr) {
                z_out[(static_cast<int64_t>(t) * M_FAST + tid) * K + k] = zm;
            }
            const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(B_ptrs[tid]);
            s_a[tid] = __bfloat162float(bm[k]) + fmaxf(0.0f, zm);
        }
        __syncthreads();

        if (tid < n_blk) {
            #pragma unroll
            for (int m = 0; m < M_FAST; ++m) {
                float am = s_a[m];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc[m][i] = __fmaf_rn(am, hv[i], acc[m][i]);
                }
            }
        }
    }

    if (tid < n_blk) {
        #pragma unroll
        for (int m = 0; m < M_FAST; ++m) {
            __nv_bfloat16* ym = reinterpret_cast<__nv_bfloat16*>(Y_ptrs[m]) + tok_off;
            ptx_store_bf16x16(ym + d0, acc[m]);
        }
    }
}

extern "C" __global__ void mt_dca_mix_fwd_m1(
    const uint64_t* H_ptrs, const uint64_t* W_ptrs, const uint64_t* B_ptrs,
    const uint64_t* Y_ptrs, float* z_out, int T, int K, int D
) {
    dca_mix_fwd_fast_impl<1>(H_ptrs, W_ptrs, B_ptrs, Y_ptrs, z_out, T, K, D);
}

extern "C" __global__ void mt_dca_mix_fwd_m3(
    const uint64_t* H_ptrs, const uint64_t* W_ptrs, const uint64_t* B_ptrs,
    const uint64_t* Y_ptrs, float* z_out, int T, int K, int D
) {
    dca_mix_fwd_fast_impl<3>(H_ptrs, W_ptrs, B_ptrs, Y_ptrs, z_out, T, K, D);
}

// ----------------------------------------------------------------------------
// 2. General Forward Path (Arbitrary M, K, D including D > 4096 or odd D)
//    Grid = (T, M, 1), Block = (256, 1, 1), smem_bytes = K * sizeof(float)
// ----------------------------------------------------------------------------
extern "C" __global__ void mt_dca_mix_fwd_general(
    const uint64_t* __restrict__ H_ptrs,
    const uint64_t* __restrict__ W_ptrs,
    const uint64_t* __restrict__ B_ptrs,
    const uint64_t* __restrict__ Y_ptrs,
    float* __restrict__ z_out,
    int T, int M, int K, int D
) {
    extern __shared__ float s_a[];
    int t = static_cast<int>(blockIdx.x);
    int m = static_cast<int>(blockIdx.y);
    if (t >= T || m >= M) return;

    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_blk = D >> 4;
    int64_t tok_off = static_cast<int64_t>(t) * D;
    const __nv_bfloat16* wm = reinterpret_cast<const __nv_bfloat16*>(W_ptrs[m]);
    const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(B_ptrs[m]);
    __nv_bfloat16* ym = reinterpret_cast<__nv_bfloat16*>(Y_ptrs[m]) + tok_off;

    for (int k = 0; k < K; ++k) {
        const __nv_bfloat16* hk = reinterpret_cast<const __nv_bfloat16*>(H_ptrs[k]) + tok_off;
        float dot = 0.0f;
        for (int b = tid; b < n_blk; b += bdim) {
            float hv[16], wv[16];
            ptx_load_bf16x16(hk + b * 16, hv);
            ptx_load_bf16x16(wm + b * 16, wv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) dot = __fmaf_rn(hv[i], wv[i], dot);
        }
        int tail = n_blk << 4;
        for (int d = tail + tid; d < D; d += bdim) {
            dot = __fmaf_rn(__bfloat162float(hk[d]), __bfloat162float(wm[d]), dot);
        }
        dot = block_reduce_sum_256(dot);
        if (tid == 0) {
            if (z_out != nullptr) z_out[(static_cast<int64_t>(t) * M + m) * K + k] = dot;
            s_a[k] = __bfloat162float(bm[k]) + fmaxf(0.0f, dot);
        }
    }
    __syncthreads();

    for (int b = tid; b < n_blk; b += bdim) {
        float acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int k = 0; k < K; ++k) {
            float ak = s_a[k];
            float hv[16];
            const __nv_bfloat16* hk = reinterpret_cast<const __nv_bfloat16*>(H_ptrs[k]) + tok_off;
            ptx_load_bf16x16(hk + b * 16, hv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = __fmaf_rn(ak, hv[i], acc[i]);
        }
        ptx_store_bf16x16(ym + b * 16, acc);
    }
    int tail = n_blk << 4;
    for (int d = tail + tid; d < D; d += bdim) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            const __nv_bfloat16* hk = reinterpret_cast<const __nv_bfloat16*>(H_ptrs[k]) + tok_off;
            acc = __fmaf_rn(s_a[k], __bfloat162float(hk[d]), acc);
        }
        ym[d] = __float2bfloat16(acc);
    }
}

// ----------------------------------------------------------------------------
// 3. Single-Pass Persistent Multi-Head Backward Fast Path (M in {1, 3}, D <= 4096, D % 16 == 0)
//    Grid = (min(T, 128), 1, 1), Block = (256, 1, 1), smem_bytes = (M_FAST * D + M_FAST * K) * 4
// ----------------------------------------------------------------------------
template <int M_FAST>
__device__ __forceinline__ void dca_mix_bwd_fast_impl(
    const uint64_t* __restrict__ dY_ptrs,  // [M_FAST] const __nv_bfloat16* (each [T, D])
    const uint64_t* __restrict__ H_ptrs,   // [K] const __nv_bfloat16* (each [T, D])
    const uint64_t* __restrict__ W_ptrs,   // [M_FAST] const __nv_bfloat16* (each [D])
    const uint64_t* __restrict__ B_ptrs,   // [M_FAST] const __nv_bfloat16* (each [K])
    const float* __restrict__ z_in,        // [T, M_FAST, K] f32
    const uint64_t* __restrict__ dH_ptrs,  // [K] __nv_bfloat16* (nullable entries)
    float* __restrict__ dW_f32,            // [M_FAST, D] f32 (zeroed)
    float* __restrict__ dB_f32,            // [M_FAST, K] f32 (zeroed)
    int T, int K, int D
) {
    extern __shared__ float s_dyn[];
    float* s_dw = s_dyn;
    float* s_db = s_dyn + static_cast<int64_t>(M_FAST) * D;

    __shared__ float s_red[M_FAST][8];
    __shared__ float s_a[M_FAST];
    __shared__ float s_s[M_FAST];

    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_blk = D >> 4;
    int d0 = tid * 16;

    for (int i = tid; i < M_FAST * D; i += bdim) s_dw[i] = 0.0f;
    for (int i = tid; i < M_FAST * K; i += bdim) s_db[i] = 0.0f;
    __syncthreads();

    for (int t = static_cast<int>(blockIdx.x); t < T; t += static_cast<int>(gridDim.x)) {
        int64_t tok_off = static_cast<int64_t>(t) * D;
        u32x8 dy_pk[M_FAST];
        if (tid < n_blk) {
            #pragma unroll
            for (int m = 0; m < M_FAST; ++m) {
                const __nv_bfloat16* dym = reinterpret_cast<const __nv_bfloat16*>(dY_ptrs[m]) + tok_off;
                dy_pk[m] = ld_global_256_safe(dym + d0);
            }
        }

        for (int k = 0; k < K; ++k) {
            float hv[16];
            if (tid < n_blk) {
                const __nv_bfloat16* hk = reinterpret_cast<const __nv_bfloat16*>(H_ptrs[k]) + tok_off;
                ptx_load_bf16x16(hk + d0, hv);
            }

            #pragma unroll
            for (int m = 0; m < M_FAST; ++m) {
                float gm = 0.0f;
                if (tid < n_blk) {
                    const uint32_t* dp = reinterpret_cast<const uint32_t*>(&dy_pk[m]);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        float y0, y1;
                        bf16x2_to_f32x2(dp[j], y0, y1);
                        gm = __fmaf_rn(y0, hv[2 * j],     gm);
                        gm = __fmaf_rn(y1, hv[2 * j + 1], gm);
                    }
                }
                gm = warp_reduce_sum(gm);
                if (lane == 0) s_red[m][wid] = gm;
            }
            __syncthreads();

            if (tid < M_FAST) {
                float gm = s_red[tid][0] + s_red[tid][1] + s_red[tid][2] + s_red[tid][3]
                         + s_red[tid][4] + s_red[tid][5] + s_red[tid][6] + s_red[tid][7];
                float zm = z_in[(static_cast<int64_t>(t) * M_FAST + tid) * K + k];
                const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(B_ptrs[tid]);
                s_a[tid] = __bfloat162float(bm[k]) + fmaxf(0.0f, zm);
                s_s[tid] = (zm > 0.0f) ? gm : 0.0f;
                s_db[tid * K + k] += gm;
            }
            __syncthreads();

            if (tid < n_blk) {
                uint64_t raw_dh = dH_ptrs[k];
                bool do_accum = (raw_dh & 1ULL) != 0ULL;
                __nv_bfloat16* dhk = reinterpret_cast<__nv_bfloat16*>(raw_dh & ~1ULL);
                float dh[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                if (dhk != nullptr && do_accum) {
                    ptx_load_bf16x16(dhk + tok_off + d0, dh);
                }
                #pragma unroll
                for (int m = 0; m < M_FAST; ++m) {
                    float am = s_a[m];
                    float sm = s_s[m];
                    float* sdw_m = s_dw + m * D + d0;
                    if (sm != 0.0f) {
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) sdw_m[i] = __fmaf_rn(sm, hv[i], sdw_m[i]);
                    }
                    if (dhk != nullptr) {
                        const uint32_t* dp = reinterpret_cast<const uint32_t*>(&dy_pk[m]);
                        const __nv_bfloat16* wm = reinterpret_cast<const __nv_bfloat16*>(W_ptrs[m]);
                        u32x8 wp = ld_global_256_safe(wm + d0);
                        const uint32_t* wpu = reinterpret_cast<const uint32_t*>(&wp);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float y0, y1, w0, w1;
                            bf16x2_to_f32x2(dp[j],  y0, y1);
                            bf16x2_to_f32x2(wpu[j], w0, w1);
                            dh[2 * j]     = __fmaf_rn(am, y0, __fmaf_rn(sm, w0, dh[2 * j]));
                            dh[2 * j + 1] = __fmaf_rn(am, y1, __fmaf_rn(sm, w1, dh[2 * j + 1]));
                        }
                    }
                }
                if (dhk != nullptr) {
                    ptx_store_bf16x16(dhk + tok_off + d0, dh);
                }
            }
        }
    }

    __syncthreads();
    if (dW_f32 != nullptr) {
        for (int i = tid; i < M_FAST * D; i += bdim) {
            float v = s_dw[i];
            if (v != 0.0f) atomicAdd(dW_f32 + i, v);
        }
    }
    if (dB_f32 != nullptr) {
        for (int i = tid; i < M_FAST * K; i += bdim) {
            float v = s_db[i];
            if (v != 0.0f) atomicAdd(dB_f32 + i, v);
        }
    }
}

extern "C" __global__ void mt_dca_mix_bwd_m1(
    const uint64_t* dY_ptrs, const uint64_t* H_ptrs, const uint64_t* W_ptrs, const uint64_t* B_ptrs,
    const float* z_in, const uint64_t* dH_ptrs, float* dW_f32, float* dB_f32, int T, int K, int D
) {
    dca_mix_bwd_fast_impl<1>(dY_ptrs, H_ptrs, W_ptrs, B_ptrs, z_in, dH_ptrs, dW_f32, dB_f32, T, K, D);
}

extern "C" __global__ void mt_dca_mix_bwd_m3(
    const uint64_t* dY_ptrs, const uint64_t* H_ptrs, const uint64_t* W_ptrs, const uint64_t* B_ptrs,
    const float* z_in, const uint64_t* dH_ptrs, float* dW_f32, float* dB_f32, int T, int K, int D
) {
    dca_mix_bwd_fast_impl<3>(dY_ptrs, H_ptrs, W_ptrs, B_ptrs, z_in, dH_ptrs, dW_f32, dB_f32, T, K, D);
}

// ----------------------------------------------------------------------------
// 4. General Backward Path (Arbitrary M, K, D including D > 4096 or odd D)
//    Grid = (T, 1, 1), Block = (256, 1, 1), smem_bytes = 2 * M * sizeof(float)
// ----------------------------------------------------------------------------
extern "C" __global__ void mt_dca_mix_bwd_general(
    const uint64_t* __restrict__ dY_ptrs,
    const uint64_t* __restrict__ H_ptrs,
    const uint64_t* __restrict__ W_ptrs,
    const uint64_t* __restrict__ B_ptrs,
    const float* __restrict__ z_in,
    const uint64_t* __restrict__ dH_ptrs,
    float* __restrict__ dW_f32,
    float* __restrict__ dB_f32,
    int T, int M, int K, int D
) {
    extern __shared__ float s_ms[];
    float* s_a = s_ms;
    float* s_s = s_ms + M;

    int t = static_cast<int>(blockIdx.x);
    if (t >= T) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_blk = D >> 4;
    int tail = n_blk << 4;
    int64_t tok_off = static_cast<int64_t>(t) * D;

    for (int k = 0; k < K; ++k) {
        const __nv_bfloat16* hk = reinterpret_cast<const __nv_bfloat16*>(H_ptrs[k]) + tok_off;
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* dym = reinterpret_cast<const __nv_bfloat16*>(dY_ptrs[m]) + tok_off;
            float gm = 0.0f;
            for (int b = tid; b < n_blk; b += bdim) {
                float hv[16], yv[16];
                ptx_load_bf16x16(hk + b * 16, hv);
                ptx_load_bf16x16(dym + b * 16, yv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) gm = __fmaf_rn(hv[i], yv[i], gm);
            }
            for (int d = tail + tid; d < D; d += bdim) {
                gm = __fmaf_rn(__bfloat162float(hk[d]), __bfloat162float(dym[d]), gm);
            }
            gm = block_reduce_sum_256(gm);
            if (tid == 0) {
                float zm = z_in[(static_cast<int64_t>(t) * M + m) * K + k];
                const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(B_ptrs[m]);
                s_a[m] = __bfloat162float(bm[k]) + fmaxf(0.0f, zm);
                s_s[m] = (zm > 0.0f) ? gm : 0.0f;
                if (dB_f32 != nullptr && gm != 0.0f) atomicAdd(dB_f32 + m * K + k, gm);
            }
        }
        __syncthreads();

        uint64_t raw_dh = dH_ptrs[k];
        bool do_accum = (raw_dh & 1ULL) != 0ULL;
        __nv_bfloat16* dhk = reinterpret_cast<__nv_bfloat16*>(raw_dh & ~1ULL);
        for (int b = tid; b < n_blk; b += bdim) {
            int d0 = b * 16;
            float hv[16];
            ptx_load_bf16x16(hk + d0, hv);
            float dh[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            if (dhk != nullptr && do_accum) {
                ptx_load_bf16x16(dhk + tok_off + d0, dh);
            }
            for (int m = 0; m < M; ++m) {
                float am = s_a[m], sm = s_s[m];
                if (dW_f32 != nullptr && sm != 0.0f) {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) atomicAdd(dW_f32 + m * D + d0 + i, sm * hv[i]);
                }
                if (dhk != nullptr) {
                    float yv[16], wv[16];
                    const __nv_bfloat16* dym = reinterpret_cast<const __nv_bfloat16*>(dY_ptrs[m]) + tok_off;
                    const __nv_bfloat16* wm = reinterpret_cast<const __nv_bfloat16*>(W_ptrs[m]);
                    ptx_load_bf16x16(dym + d0, yv);
                    ptx_load_bf16x16(wm + d0, wv);
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) dh[i] = __fmaf_rn(am, yv[i], __fmaf_rn(sm, wv[i], dh[i]));
                }
            }
            if (dhk != nullptr) ptx_store_bf16x16(dhk + tok_off + d0, dh);
        }
        for (int d = tail + tid; d < D; d += bdim) {
            float hv = __bfloat162float(hk[d]);
            float dh = (dhk != nullptr && do_accum) ? __bfloat162float(dhk[tok_off + d]) : 0.0f;
            for (int m = 0; m < M; ++m) {
                float am = s_a[m], sm = s_s[m];
                if (dW_f32 != nullptr && sm != 0.0f) atomicAdd(dW_f32 + m * D + d, sm * hv);
                if (dhk != nullptr) {
                    const __nv_bfloat16* dym = reinterpret_cast<const __nv_bfloat16*>(dY_ptrs[m]) + tok_off;
                    const __nv_bfloat16* wm = reinterpret_cast<const __nv_bfloat16*>(W_ptrs[m]);
                    dh = __fmaf_rn(am, __bfloat162float(dym[d]), __fmaf_rn(sm, __bfloat162float(wm[d]), dh));
                }
            }
            if (dhk != nullptr) dhk[tok_off + d] = __float2bfloat16(dh);
        }
    }
}
