 // SM121A (Blackwell GB10) DeepCrossAttention (DCA / GRN-v3, arXiv:2502.06785).
 // Persistent single-pass 256-bit LDG/STG.256 multi-head depth mixing (reads each H_k ONCE across M heads!):
 //   z_{t,m,k}   = <w_m, H_k[t]>
 //   a_{t,m,k,d} = b_{m,k[,d]} + ReLU(z_{t,m,k})   (scalar b: [M, K] or per-channel b: [M, K, D])
 //   Y_m[t, d]   = sum_{k=0..K-1} a_{t,m,k,d} * H_k[t, d]
 // Persistent SMEM-reduced backward with bit-0 in-place dH accumulation + 100%-coalesced float4
 // transposed L2-resident dB_part reduction for per-channel b. Strict 0B register spills across all 6 kernels.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

 // ----------------------------------------------------------------------------
 // 1. Persistent Single-Pass Multi-Head Forward Fast Path (M in {1, 3}, D <= 4096, D % 16 == 0)
 //    Grid = (min(T, 192), 1, 1), Block = (256, 1, 1) -> loads W into SMEM ONCE per CTA!
 // ----------------------------------------------------------------------------
template <int M_FAST>
__device__ __forceinline__ void dca_mix_fwd_fast_impl(
    const uint64_t* __restrict__ H_ptrs, // [K] const __nv_bfloat16*
    const uint64_t* __restrict__ W_ptrs, // [M_FAST] const __nv_bfloat16* (each [D])
    const uint64_t* __restrict__ B_ptrs, // [M_FAST] const __nv_bfloat16* (each [K] or [K, D])
    const uint64_t* __restrict__ Y_ptrs, // [M_FAST] __nv_bfloat16* (each [T, D])
    float* __restrict__ z_out, // [T, M_FAST, K] f32 (nullable)
    int T, int K, int D, int b_per_channel
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_blk = D >> 4;
    int d0 = tid * 16;

     // Cache w[m][d0..d0+15] ONCE per persistent CTA (0 bank conflicts, amortized over T/gridDim.x tokens).
    __shared__ __align__(16) uint32_t s_w[M_FAST][256 * 8];
    __shared__ float s_dot[M_FAST][8];
    __shared__ float s_a[M_FAST];

    if (tid < n_blk) {
        #pragma unroll
        for (int m = 0; m < M_FAST; ++m) {
            const __nv_bfloat16* wm = reinterpret_cast<const __nv_bfloat16*>(W_ptrs[m]);
            u32x8 wp = ld_global_256_safe(wm + d0);
            uint32_t* dst = &s_w[m][tid * 8];
            dst[0] = wp.x0;
            dst[1] = wp.x1;
            dst[2] = wp.x2;
            dst[3] = wp.x3;
            dst[4] = wp.x4;
            dst[5] = wp.x5;
            dst[6] = wp.x6;
            dst[7] = wp.x7;
        }
    }
    __syncthreads();

    for (int t = static_cast<int>(blockIdx.x); t < T; t += static_cast<int>(gridDim.x)) {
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
                float rm = fmaxf(0.0f, zm);
                if (b_per_channel) {
                    s_a[tid] = rm;
                } else {
                    const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(B_ptrs[tid]);
                    s_a[tid] = __bfloat162float(bm[k]) + rm;
                }
            }
            __syncthreads();

            if (tid < n_blk) {
                if (b_per_channel) {
                    int64_t k_off = static_cast<int64_t>(k) * D + d0;
                    #pragma unroll
                    for (int m = 0; m < M_FAST; ++m) {
                        float rm = s_a[m];
                        const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(B_ptrs[m]);
                        u32x8 bp = ld_global_256_safe(bm + k_off);
                        const uint32_t* bpu = reinterpret_cast<const uint32_t*>(&bp);
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float b0, b1;
                            bf16x2_to_f32x2(bpu[j], b0, b1);
                            acc[m][2 * j]     = __fmaf_rn(b0 + rm, hv[2 * j],     acc[m][2 * j]);
                            acc[m][2 * j + 1] = __fmaf_rn(b1 + rm, hv[2 * j + 1], acc[m][2 * j + 1]);
                        }
                    }
                } else {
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
        }

        if (tid < n_blk) {
            #pragma unroll
            for (int m = 0; m < M_FAST; ++m) {
                __nv_bfloat16* ym = reinterpret_cast<__nv_bfloat16*>(Y_ptrs[m]) + tok_off;
                ptx_store_bf16x16(ym + d0, acc[m]);
            }
        }
    }
}

extern "C" __global__ void mt_dca_mix_fwd_m1(
    const uint64_t* H_ptrs, const uint64_t* W_ptrs, const uint64_t* B_ptrs,
    const uint64_t* Y_ptrs, float* z_out, int T, int K, int D, int b_per_channel
) {
    dca_mix_fwd_fast_impl<1>(H_ptrs, W_ptrs, B_ptrs, Y_ptrs, z_out, T, K, D, b_per_channel);
}

extern "C" __global__ void mt_dca_mix_fwd_m3(
    const uint64_t* H_ptrs, const uint64_t* W_ptrs, const uint64_t* B_ptrs,
    const uint64_t* Y_ptrs, float* z_out, int T, int K, int D, int b_per_channel
) {
    dca_mix_fwd_fast_impl<3>(H_ptrs, W_ptrs, B_ptrs, Y_ptrs, z_out, T, K, D, b_per_channel);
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
    int T, int M, int K, int D, int b_per_channel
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
            float rm = fmaxf(0.0f, dot);
            s_a[k] = b_per_channel ? rm : (__bfloat162float(bm[k]) + rm);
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
            if (b_per_channel) {
                float bv[16];
                ptx_load_bf16x16(bm + static_cast<int64_t>(k) * D + b * 16, bv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc[i] = __fmaf_rn(bv[i] + ak, hv[i], acc[i]);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) acc[i] = __fmaf_rn(ak, hv[i], acc[i]);
            }
        }
        ptx_store_bf16x16(ym + b * 16, acc);
    }
    int tail = n_blk << 4;
    for (int d = tail + tid; d < D; d += bdim) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            const __nv_bfloat16* hk = reinterpret_cast<const __nv_bfloat16*>(H_ptrs[k]) + tok_off;
            float ak = b_per_channel ? (__bfloat162float(bm[static_cast<int64_t>(k) * D + d]) + s_a[k]) : s_a[k];
            acc = __fmaf_rn(ak, __bfloat162float(hk[d]), acc);
        }
        ym[d] = __float2bfloat16(acc);
    }
}

 // ----------------------------------------------------------------------------
 // 3. Single-Pass Persistent Multi-Head Backward Fast Path (M in {1, 3}, D <= 4096, D % 16 == 0)
 //    b_per_channel=0: Grid=(min(T,128),1,1), smem = M*(D+K)*4
 //    b_per_channel=1:
 //      - If dB_part == nullptr: s_db lives in SMEM (smem = M*(D + K*D)*4 <= 48KB, 0 global dB traffic!)
 //      - Else: 100%-coalesced float4 transposed L2-resident dB_part4[cta, m, k, q=0..3, tid=0..n_blk-1]
 // ----------------------------------------------------------------------------
template <int M_FAST>
__device__ __forceinline__ void dca_mix_bwd_fast_impl(
    const uint64_t* __restrict__ dY_ptrs, // [M_FAST] const __nv_bfloat16* (each [T, D])
    const uint64_t* __restrict__ H_ptrs, // [K] const __nv_bfloat16* (each [T, D])
    const uint64_t* __restrict__ W_ptrs, // [M_FAST] const __nv_bfloat16* (each [D])
    const uint64_t* __restrict__ B_ptrs, // [M_FAST] const __nv_bfloat16* (each [K] or [K, D])
    const float* __restrict__ z_in, // [T, M_FAST, K] f32
    const uint64_t* __restrict__ dH_ptrs, // [K] __nv_bfloat16* (bit-0=1 => accumulate in-place)
    float* __restrict__ dW_f32, // [M_FAST, D] f32 (zeroed)
    float* __restrict__ dB_f32, // [M_FAST, K] or [M_FAST, K, D] f32 (zeroed)
    float* __restrict__ dB_part, // [gridDim.x, M_FAST, K, 4, n_blk] float4 (nullable)
    int T, int K, int D, int b_per_channel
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

    const bool use_smem_db_ch = (b_per_channel != 0) && (dB_f32 != nullptr) && (dB_part == nullptr);
    const bool use_part_db_ch = (b_per_channel != 0) && (dB_f32 != nullptr) && (dB_part != nullptr);
    float4* my_db4 = nullptr;
    if (use_part_db_ch) {
        int64_t cta_f4 = static_cast<int64_t>(M_FAST) * K * 4 * n_blk;
        my_db4 = reinterpret_cast<float4*>(dB_part) + static_cast<int64_t>(blockIdx.x) * cta_f4;
        float4 z4 = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int64_t i = tid; i < cta_f4; i += bdim) my_db4[i] = z4;
    } else if (use_smem_db_ch) {
        int total_db = M_FAST * K * D;
        for (int i = tid; i < total_db; i += bdim) s_db[i] = 0.0f;
    } else if (!b_per_channel) {
        for (int i = tid; i < M_FAST * K; i += bdim) s_db[i] = 0.0f;
    }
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
                    if (use_part_db_ch) {
                        float4* db_mk4 = my_db4 + (static_cast<int64_t>(m) * K + k) * 4 * n_blk;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float y0, y1, y2, y3;
                            bf16x2_to_f32x2(dp[2 * q],     y0, y1);
                            bf16x2_to_f32x2(dp[2 * q + 1], y2, y3);
                            float p0 = y0 * hv[4 * q + 0];
                            float p1 = y1 * hv[4 * q + 1];
                            float p2 = y2 * hv[4 * q + 2];
                            float p3 = y3 * hv[4 * q + 3];
                            gm += (p0 + p1) + (p2 + p3);
                            float4 cur = db_mk4[static_cast<int64_t>(q) * n_blk + tid];
                            cur.x += p0;
                            cur.y += p1;
                            cur.z += p2;
                            cur.w += p3;
                            db_mk4[static_cast<int64_t>(q) * n_blk + tid] = cur;
                        }
                    } else if (use_smem_db_ch) {
                        float* sdb_mk = s_db + (static_cast<int64_t>(m) * K + k) * D + d0;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float y0, y1;
                            bf16x2_to_f32x2(dp[j], y0, y1);
                            float p0 = y0 * hv[2 * j];
                            float p1 = y1 * hv[2 * j + 1];
                            gm += p0 + p1;
                            sdb_mk[2 * j]     += p0;
                            sdb_mk[2 * j + 1] += p1;
                        }
                    } else {
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            float y0, y1;
                            bf16x2_to_f32x2(dp[j], y0, y1);
                            gm = __fmaf_rn(y0, hv[2 * j],     gm);
                            gm = __fmaf_rn(y1, hv[2 * j + 1], gm);
                        }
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
                float rm = fmaxf(0.0f, zm);
                s_s[tid] = (zm > 0.0f) ? gm : 0.0f;
                if (b_per_channel) {
                    s_a[tid] = rm;
                } else {
                    const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(B_ptrs[tid]);
                    s_a[tid] = __bfloat162float(bm[k]) + rm;
                    s_db[tid * K + k] += gm;
                }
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
                int64_t k_off = static_cast<int64_t>(k) * D + d0;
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
                        if (b_per_channel) {
                            const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(B_ptrs[m]);
                            u32x8 bp = ld_global_256_safe(bm + k_off);
                            const uint32_t* bpu = reinterpret_cast<const uint32_t*>(&bp);
                            #pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                float y0, y1, w0, w1, b0, b1;
                                bf16x2_to_f32x2(dp[j],  y0, y1);
                                bf16x2_to_f32x2(wpu[j], w0, w1);
                                bf16x2_to_f32x2(bpu[j], b0, b1);
                                dh[2 * j]     = __fmaf_rn(b0 + am, y0, __fmaf_rn(sm, w0, dh[2 * j]));
                                dh[2 * j + 1] = __fmaf_rn(b1 + am, y1, __fmaf_rn(sm, w1, dh[2 * j + 1]));
                            }
                        } else {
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
        if (use_part_db_ch) {
            if (tid < n_blk) {
                for (int m = 0; m < M_FAST; ++m) {
                    for (int k = 0; k < K; ++k) {
                        int64_t dst_base = (static_cast<int64_t>(m) * K + k) * D + d0;
                        float4* db_mk4 = my_db4 + (static_cast<int64_t>(m) * K + k) * 4 * n_blk;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            float4 v = db_mk4[static_cast<int64_t>(q) * n_blk + tid];
                            if (v.x != 0.0f) atomicAdd(dB_f32 + dst_base + 4 * q + 0, v.x);
                            if (v.y != 0.0f) atomicAdd(dB_f32 + dst_base + 4 * q + 1, v.y);
                            if (v.z != 0.0f) atomicAdd(dB_f32 + dst_base + 4 * q + 2, v.z);
                            if (v.w != 0.0f) atomicAdd(dB_f32 + dst_base + 4 * q + 3, v.w);
                        }
                    }
                }
            }
        } else if (use_smem_db_ch) {
            int total_db = M_FAST * K * D;
            for (int i = tid; i < total_db; i += bdim) {
                float v = s_db[i];
                if (v != 0.0f) atomicAdd(dB_f32 + i, v);
            }
        } else if (!b_per_channel) {
            for (int i = tid; i < M_FAST * K; i += bdim) {
                float v = s_db[i];
                if (v != 0.0f) atomicAdd(dB_f32 + i, v);
            }
        }
    }
}

extern "C" __global__ void mt_dca_mix_bwd_m1(
    const uint64_t* dY_ptrs, const uint64_t* H_ptrs, const uint64_t* W_ptrs, const uint64_t* B_ptrs,
    const float* z_in, const uint64_t* dH_ptrs, float* dW_f32, float* dB_f32, float* dB_part,
    int T, int K, int D, int b_per_channel
) {
    dca_mix_bwd_fast_impl<1>(dY_ptrs, H_ptrs, W_ptrs, B_ptrs, z_in, dH_ptrs, dW_f32, dB_f32, dB_part, T, K, D, b_per_channel);
}

extern "C" __global__ void mt_dca_mix_bwd_m3(
    const uint64_t* dY_ptrs, const uint64_t* H_ptrs, const uint64_t* W_ptrs, const uint64_t* B_ptrs,
    const float* z_in, const uint64_t* dH_ptrs, float* dW_f32, float* dB_f32, float* dB_part,
    int T, int K, int D, int b_per_channel
) {
    dca_mix_bwd_fast_impl<3>(dY_ptrs, H_ptrs, W_ptrs, B_ptrs, z_in, dH_ptrs, dW_f32, dB_f32, dB_part, T, K, D, b_per_channel);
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
    int T, int M, int K, int D, int b_per_channel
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
                float rm = fmaxf(0.0f, zm);
                s_s[m] = (zm > 0.0f) ? gm : 0.0f;
                if (b_per_channel) {
                    s_a[m] = rm;
                } else {
                    const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(B_ptrs[m]);
                    s_a[m] = __bfloat162float(bm[k]) + rm;
                    if (dB_f32 != nullptr && gm != 0.0f) atomicAdd(dB_f32 + m * K + k, gm);
                }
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
                if (dhk != nullptr || (b_per_channel && dB_f32 != nullptr)) {
                    float yv[16];
                    const __nv_bfloat16* dym = reinterpret_cast<const __nv_bfloat16*>(dY_ptrs[m]) + tok_off;
                    ptx_load_bf16x16(dym + d0, yv);
                    if (b_per_channel && dB_f32 != nullptr) {
                        int64_t db_base = (static_cast<int64_t>(m) * K + k) * D + d0;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            float p = yv[i] * hv[i];
                            if (p != 0.0f) atomicAdd(dB_f32 + db_base + i, p);
                        }
                    }
                    if (dhk != nullptr) {
                        float wv[16];
                        const __nv_bfloat16* wm = reinterpret_cast<const __nv_bfloat16*>(W_ptrs[m]);
                        ptx_load_bf16x16(wm + d0, wv);
                        if (b_per_channel) {
                            float bv[16];
                            const __nv_bfloat16* bm = reinterpret_cast<const __nv_bfloat16*>(B_ptrs[m]);
                            ptx_load_bf16x16(bm + static_cast<int64_t>(k) * D + d0, bv);
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) dh[i] = __fmaf_rn(bv[i] + am, yv[i], __fmaf_rn(sm, wv[i], dh[i]));
                        } else {
                            #pragma unroll
                            for (int i = 0; i < 16; ++i) dh[i] = __fmaf_rn(am, yv[i], __fmaf_rn(sm, wv[i], dh[i]));
                        }
                    }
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
                if (dhk != nullptr || (b_per_channel && dB_f32 != nullptr)) {
                    const __nv_bfloat16* dym = reinterpret_cast<const __nv_bfloat16*>(dY_ptrs[m]) + tok_off;
                    float yv = __bfloat162float(dym[d]);
                    if (b_per_channel && dB_f32 != nullptr) {
                        float p = yv * hv;
                        if (p != 0.0f) atomicAdd(dB_f32 + (static_cast<int64_t>(m) * K + k) * D + d, p);
                    }
                    if (dhk != nullptr) {
                        const __nv_bfloat16* wm = reinterpret_cast<const __nv_bfloat16*>(W_ptrs[m]);
                        float bm_val = b_per_channel
                            ? (__bfloat162float(reinterpret_cast<const __nv_bfloat16*>(B_ptrs[m])[static_cast<int64_t>(k) * D + d]) + am)
                            : am;
                        dh = __fmaf_rn(bm_val, yv, __fmaf_rn(sm, __bfloat162float(wm[d]), dh));
                    }
                }
            }
            if (dhk != nullptr) dhk[tok_off + d] = __float2bfloat16(dh);
        }
    }
}
