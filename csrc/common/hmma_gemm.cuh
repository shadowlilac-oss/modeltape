#pragma once
// Reusable SM121A 2-stage cp.async.cg BF16 HMMA.16816.F32 tile GEMM primitives (NT / NN / TN).
// Eliminates duplicated BF16 Tensor Core GEMMs across gemm/, memory/, elementwise/, and optim/.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_barrier.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_mma.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/swizzle.cuh"

static constexpr int HMMA_MODE_NT = 0; // C[M,N] = A[M,K]   @ B[N,K]^T
static constexpr int HMMA_MODE_NN = 1; // C[M,N] = A[M,K]   @ B[K,N]
static constexpr int HMMA_MODE_TN = 2; // C[M,N] = A[K,M]^T @ B[K,N]

// ----------------------------------------------------------------------------
// Generic Coalesced Swizzled cp.async.cg BF16 Tile Loader (128x32 / 64x32 / 32x64 / 32x128)
// ----------------------------------------------------------------------------

template <int ROWS, int COLS, int NTHREADS>
__device__ __forceinline__ void hmma_load_tile_cpasync(
    __nv_bfloat16* s_dst, const __nv_bfloat16* src,
    int r_base, int c_base, int lim_r, int lim_c, int stride,
    int tid, bool fast_align
) {
    static_assert((COLS % 8) == 0 && ((ROWS * (COLS / 8)) % NTHREADS) == 0, "Invalid HMMA tile geometry");
    constexpr int VEC8_PER_ROW = COLS / 8;
    static_assert((VEC8_PER_ROW & (VEC8_PER_ROW - 1)) == 0, "COLS / 8 must be a power of two");
    constexpr int TOTAL_VEC8 = ROWS * VEC8_PER_ROW;
    constexpr int ITERS = TOTAL_VEC8 / NTHREADS;

    bool full_tile = fast_align && (r_base + ROWS <= lim_r) && (c_base + COLS <= lim_c);
    #pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        int v = tid + it * NTHREADS;
        int r = v / VEC8_PER_ROW;
        int c8 = (v & (VEC8_PER_ROW - 1)) << 3;
        __nv_bfloat16* dst = s_dst + swz_idx<COLS>(r, c8);
        int gr = r_base + r;
        int gc = c_base + c8;
        if (full_tile || (fast_align && gr < lim_r && gc + 8 <= lim_c)) {
            ptx_cp_async_cg_16(dst, src + static_cast<int64_t>(gr) * stride + gc);
        } else if (gr < lim_r) {
            const __nv_bfloat16* gptr = src + static_cast<int64_t>(gr) * stride + gc;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                dst[j] = (gc + j < lim_c) ? gptr[j] : __float2bfloat16(0.0f);
            }
        } else {
            *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// ----------------------------------------------------------------------------
// Reusable 2-Stage Double-Buffered cp.async.cg HMMA.16816.F32 K-Loop Accumulator
// Supported (BM, BN, NTHREADS): (128,128,256), (128,64,256), (64,128,256), (64,64,128)
// ----------------------------------------------------------------------------

template <int MODE, int BM, int BN, int NTHREADS>
__device__ __forceinline__ void hmma_gemm_accum_k_loop(
    float acc[2][(BN / ((NTHREADS / 32) / (BM / 32))) / 8][4],
    __nv_bfloat16* sA0, __nv_bfloat16* sA1,
    __nv_bfloat16* sB0, __nv_bfloat16* sB1,
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    int bm, int bn, int M, int N, int K,
    int lda, int ldb
) {
    constexpr int WARPS = NTHREADS / 32;
    constexpr int WARPS_M = BM / 32;
    constexpr int WARPS_N = WARPS / WARPS_M;
    constexpr int WARP_M = BM / WARPS_M; // 32 -> 2x m16 tiles
    constexpr int WARP_N = BN / WARPS_N;
    constexpr int WN_TILES = WARP_N / 8;
    static_assert(WARP_M == 32 && (WARP_N == 32 || WARP_N == 64), "Unsupported HMMA warp tile");

    ptx_pragma_mma_throughput();

    int k_tiles = (K + 31) >> 5;
    if (k_tiles <= 0) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wr = wid / WARPS_N;
    int wc = wid - wr * WARPS_N;

    bool fast_A = ((lda & 7) == 0) && ((reinterpret_cast<uintptr_t>(A) & 15u) == 0u);
    bool fast_B = ((ldb & 7) == 0) && ((reinterpret_cast<uintptr_t>(B) & 15u) == 0u);

    auto issue_stage = [&](__nv_bfloat16* sA_cur, __nv_bfloat16* sB_cur, int kt) {
        int k0 = kt << 5;
        if constexpr (MODE == HMMA_MODE_TN) {
            hmma_load_tile_cpasync<32, BM, NTHREADS>(sA_cur, A, k0, bm, K, M, lda, tid, fast_A);
        } else {
            hmma_load_tile_cpasync<BM, 32, NTHREADS>(sA_cur, A, bm, k0, M, K, lda, tid, fast_A);
        }
        if constexpr (MODE == HMMA_MODE_NT) {
            hmma_load_tile_cpasync<BN, 32, NTHREADS>(sB_cur, B, bn, k0, N, K, ldb, tid, fast_B);
        } else {
            hmma_load_tile_cpasync<32, BN, NTHREADS>(sB_cur, B, k0, bn, K, N, ldb, tid, fast_B);
        }
        ptx_cp_async_commit();
    };

    issue_stage(sA0, sB0, 0);
    ptx_cp_async_wait_all();
    __syncthreads();

    #pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur = kt & 1;
        __nv_bfloat16* sA_cur = (cur == 0) ? sA0 : sA1;
        __nv_bfloat16* sB_cur = (cur == 0) ? sB0 : sB1;
        __nv_bfloat16* sA_nxt = (cur == 0) ? sA1 : sA0;
        __nv_bfloat16* sB_nxt = (cur == 0) ? sB1 : sB0;

        if (kt + 1 < k_tiles) {
            issue_stage(sA_nxt, sB_nxt, kt + 1);
        }

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if constexpr (MODE == HMMA_MODE_TN) {
                    load_frag_A_tn<BM>(a0[mi], a1[mi], a2[mi], a3[mi], sA_cur, wr * 32 + mi * 16, ks, lane);
                } else {
                    load_frag_A_nn<32>(a0[mi], a1[mi], a2[mi], a3[mi], sA_cur, wr * 32 + mi * 16, ks, lane);
                }
            }

            uint32_t b0[2], b1[2];
            if constexpr (MODE == HMMA_MODE_NT) {
                load_frag_B_nt<32>(b0[0], b1[0], sB_cur, wc * WARP_N, ks, lane);
            } else {
                load_frag_B_nn<BN>(b0[0], b1[0], sB_cur, ks, wc * WARP_N, lane);
            }

            #pragma unroll
            for (int ni = 0; ni < WN_TILES; ++ni) {
                int c = ni & 1;
                int nx = c ^ 1;
                if (ni + 1 < WN_TILES) {
                    if constexpr (MODE == HMMA_MODE_NT) {
                        load_frag_B_nt<32>(b0[nx], b1[nx], sB_cur, wc * WARP_N + (ni + 1) * 8, ks, lane);
                    } else {
                        load_frag_B_nn<BN>(b0[nx], b1[nx], sB_cur, ks, wc * WARP_N + (ni + 1) * 8, lane);
                    }
                }
                mma_m16n8k16_bf16(
                    acc[0][ni][0], acc[0][ni][1], acc[0][ni][2], acc[0][ni][3],
                    a0[0], a1[0], a2[0], a3[0], b0[c], b1[c]
                );
                mma_m16n8k16_bf16(
                    acc[1][ni][0], acc[1][ni][1], acc[1][ni][2], acc[1][ni][3],
                    a0[1], a1[1], a2[1], a3[1], b0[c], b1[c]
                );
            }
        }

        if (kt + 1 < k_tiles) {
            ptx_cp_async_wait_all();
            __syncthreads();
        }
    }
    __syncthreads();
}

// ----------------------------------------------------------------------------
// BF16 Epilogue Pair Store Helpers (Plain, Residual Add, Alpha/Beta, EMA)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void hmma_store_pair_bf16(
    __nv_bfloat16* C, int r, int c0, int M, int N, int ldc, float v0, float v1, bool vec2_ok
) {
    if (r >= M) return;
    __nv_bfloat16* p = C + static_cast<int64_t>(r) * ldc + c0;
    if (vec2_ok && c0 + 1 < N && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
        *reinterpret_cast<uint32_t*>(p) = f32x2_to_bf16x2(v0, v1);
    } else {
        if (c0     < N) p[0] = __float2bfloat16(v0);
        if (c0 + 1 < N) p[1] = __float2bfloat16(v1);
    }
}

__device__ __forceinline__ void hmma_store_pair_bf16_res(
    __nv_bfloat16* C, const __nv_bfloat16* res,
    int r, int c0, int M, int N, int ldc, float v0, float v1, bool vec2_ok
) {
    if (r >= M) return;
    __nv_bfloat16* p = C + static_cast<int64_t>(r) * ldc + c0;
    const __nv_bfloat16* rp = (res != nullptr) ? (res + static_cast<int64_t>(r) * ldc + c0) : nullptr;
    if (vec2_ok && c0 + 1 < N && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u) &&
        (rp == nullptr || ((reinterpret_cast<uintptr_t>(rp) & 3u) == 0u))) {
        if (rp != nullptr) {
            float r0, r1;
            bf16x2_to_f32x2(*reinterpret_cast<const uint32_t*>(rp), r0, r1);
            v0 += r0; v1 += r1;
        }
        *reinterpret_cast<uint32_t*>(p) = f32x2_to_bf16x2(v0, v1);
    } else {
        if (rp != nullptr) {
            if (c0     < N) p[0] = __float2bfloat16(v0 + __bfloat162float(rp[0]));
            if (c0 + 1 < N) p[1] = __float2bfloat16(v1 + __bfloat162float(rp[1]));
        } else {
            if (c0     < N) p[0] = __float2bfloat16(v0);
            if (c0 + 1 < N) p[1] = __float2bfloat16(v1);
        }
    }
}

__device__ __forceinline__ void hmma_store_pair_bf16_alpha_beta(
    __nv_bfloat16* C, int r, int c0, int M, int N, int ldc,
    float a0, float a1, float alpha, float beta, bool has_beta
) {
    if (r >= M) return;
    __nv_bfloat16* p = C + static_cast<int64_t>(r) * ldc + c0;
    if (c0 + 1 < N && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
        float v0 = alpha * a0;
        float v1 = alpha * a1;
        if (has_beta) {
            float e0, e1;
            bf16x2_to_f32x2(*reinterpret_cast<const uint32_t*>(p), e0, e1);
            v0 = __fmaf_rn(beta, e0, v0);
            v1 = __fmaf_rn(beta, e1, v1);
        }
        *reinterpret_cast<uint32_t*>(p) = f32x2_to_bf16x2(v0, v1);
    } else {
        if (c0 < N) {
            float v0 = alpha * a0;
            if (has_beta) v0 = __fmaf_rn(beta, __bfloat162float(p[0]), v0);
            p[0] = __float2bfloat16(v0);
        }
        if (c0 + 1 < N) {
            float v1 = alpha * a1;
            if (has_beta) v1 = __fmaf_rn(beta, __bfloat162float(p[1]), v1);
            p[1] = __float2bfloat16(v1);
        }
    }
}

// ----------------------------------------------------------------------------
// Complete Ready-to-Call Tile GEMMs: 128x128x32 (alpha/beta) & 128x64x32 (+res)
// ----------------------------------------------------------------------------

template <int MODE>
__device__ __forceinline__ void hmma_gemm_128x128_bf16_alpha_beta(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    const float* __restrict__ alpha_num_ptr,
    const float* __restrict__ alpha_inv_den_ptr,
    float alpha_const, float beta,
    int M, int N, int K,
    int lda, int ldb, int ldc
) {
    __shared__ __align__(16) __nv_bfloat16 sA[2][128 * 32];
    __shared__ __align__(16) __nv_bfloat16 sB[2][128 * 32];

    int num_m = (M + 127) >> 7;
    int num_n = (N + 127) >> 7;
    int lin = static_cast<int>(blockIdx.x);
    if (lin >= num_m * num_n) return;

    int m_tile, n_tile;
    ptx_serpentine_tile_2d(lin, num_m, num_n, 8, 1, m_tile, n_tile);
    int bm = m_tile << 7;
    int bn = n_tile << 7;

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<MODE, 128, 128, 256>(
        acc, sA[0], sA[1], sB[0], sB[1], A, B, bm, bn, M, N, K, lda, ldb
    );

    float alpha = alpha_const;
    if (alpha_num_ptr != nullptr) alpha *= (*alpha_num_ptr);
    if (alpha_inv_den_ptr != nullptr) alpha *= (*alpha_inv_den_ptr);
    bool has_beta = (beta != 0.0f);

    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wr = wid >> 1, wc = wid & 1;
    int grp = lane >> 2, t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = bm + wr * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            int c0 = bn + wc * 64 + ni * 8 + (t4 << 1);
            hmma_store_pair_bf16_alpha_beta(C, r0, c0, M, N, ldc, acc[mi][ni][0], acc[mi][ni][1], alpha, beta, has_beta);
            hmma_store_pair_bf16_alpha_beta(C, r1, c0, M, N, ldc, acc[mi][ni][2], acc[mi][ni][3], alpha, beta, has_beta);
        }
    }
}

template <int MODE>
__device__ __forceinline__ void hmma_gemm_128x64_bf16_res(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K,
    int lda, int ldb, int ldc
) {
    __shared__ __align__(16) __nv_bfloat16 sA[2][128 * 32];
    __shared__ __align__(16) __nv_bfloat16 sB[2][64 * 32];

    int bm = static_cast<int>(blockIdx.y) * 128;
    int bn = static_cast<int>(blockIdx.x) * 64;
    if (bm >= M || bn >= N) return;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<MODE, 128, 64, 256>(
        acc, sA[0], sA[1], sB[0], sB[1], A, B, bm, bn, M, N, K, lda, ldb
    );

    bool vec2_ok = ((ldc & 1) == 0);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wr = wid >> 1, wc = wid & 1;
    int grp = lane >> 2, t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = bm + wr * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = bn + wc * 32 + ni * 8 + (t4 << 1);
            hmma_store_pair_bf16_res(C, res, r0, c0, M, N, ldc, acc[mi][ni][0], acc[mi][ni][1], vec2_ok);
            hmma_store_pair_bf16_res(C, res, r1, c0, M, N, ldc, acc[mi][ni][2], acc[mi][ni][3], vec2_ok);
        }
    }
}
