// SM121A HMMA.16816.F32 Tensor Core General GEMM (NT fwd, NN dX, TN dW — arbitrary M, N, K, 0 spills!).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx_mem.cuh"
#include "common/ptx_quant.cuh"
#include "common/ptx_mma.cuh"

// 64x64x32 tiled HMMA.16816.F32 kernel (4 warps = 128 threads, 2x2 warp grid, each warp computes 32x32!)
// op_mode:
//   0 (NT): C[M, N] = A[M, K]   @ B[N, K]^T   (Forward Linear: Y = X @ W^T)
//   1 (NN): C[M, N] = A[M, K]   @ B[K, N]     (Backward dX:   dX = dY @ W)
//   2 (TN): C[M, N] = A[K, M]^T @ B[K, N]     (Backward dW:   dW = dY^T @ X)
template <int MODE>
__device__ __forceinline__ void mt_gemm_hmma_impl(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    __shared__ __nv_bfloat16 sA[64 * 32]; // 4 KB swz_idx<32>
    __shared__ __nv_bfloat16 sB[64 * 32]; // 4 KB swz_idx<32>

    int bm = blockIdx.y * 64;
    int bn = blockIdx.x * 64;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wr = wid >> 1; // 0..1 -> 32 rows each
    int wc = wid & 1;  // 0..1 -> 32 cols each

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Load sA[64, 32] (row = m in [0..64), col = k in [0..32))
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            int gm = bm + r, gk = k0 + c;
            __nv_bfloat16 v = __float2bfloat16(0.0f);
            if (gm < M && gk < K) {
                if constexpr (MODE == 2) v = A[(int64_t)gk * M + gm];
                else                     v = A[(int64_t)gm * K + gk];
            }
            sA[swz_idx<32>(r, c)] = v;
        }
        // Load sB[64, 32] (row = n in [0..64), col = k in [0..32)) -> ALWAYS NT layout for LDSM!
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            int gn = bn + r, gk = k0 + c;
            __nv_bfloat16 v = __float2bfloat16(0.0f);
            if (gn < N && gk < K) {
                if constexpr (MODE == 0) v = B[(int64_t)gn * K + gk];
                else                     v = B[(int64_t)gk * N + gn];
            }
            sB[swz_idx<32>(r, c)] = v;
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                load_frag_A_nn<32>(a0[mi], a1[mi], a2[mi], a3[mi], sA, wr * 32 + mi * 16, ks, lane);
            }
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0, b1;
                load_frag_B_nt<32>(b0, b1, sB, wc * 32 + ni * 8, ks, lane);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi) {
                    mma_m16n8k16_bf16(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0, b1
                    );
                }
            }
        }
        __syncthreads();
    }

    int grp = lane >> 2, t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = bm + wr * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = bn + wc * 32 + ni * 8 + 2 * t4;
            if (r0 < M && c0     < N) C[(int64_t)r0 * N + c0    ] = __float2bfloat16(acc[mi][ni][0]);
            if (r0 < M && c0 + 1 < N) C[(int64_t)r0 * N + c0 + 1] = __float2bfloat16(acc[mi][ni][1]);
            if (r1 < M && c0     < N) C[(int64_t)r1 * N + c0    ] = __float2bfloat16(acc[mi][ni][2]);
            if (r1 < M && c0 + 1 < N) C[(int64_t)r1 * N + c0 + 1] = __float2bfloat16(acc[mi][ni][3]);
        }
    }
}

extern "C" __global__ void mt_gemm_nt_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { mt_gemm_hmma_impl<0>(A, B, C, M, N, K); }

extern "C" __global__ void mt_gemm_nn_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { mt_gemm_hmma_impl<1>(A, B, C, M, N, K); }

extern "C" __global__ void mt_gemm_tn_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, __nv_bfloat16* C, int M, int N, int K
) { mt_gemm_hmma_impl<2>(A, B, C, M, N, K); }
