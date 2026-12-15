// SM121A (Blackwell GB10) Memory-Wrapper BF16 HMMA.16816.F32 GEMMs & 256-bit FP32->BF16 Cast.
// Thin kernels reusing csrc/common/hmma_gemm.cuh (0 register spills, ZERO duplicated HMMA/PTX).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/hmma_gemm.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"

// Vectorized 256-bit FP32 -> BF16 cast (used for AttnRes/PLE/Engram sparse scatter buffers).
extern "C" __global__ void mt_mem_cast_f32_to_bf16_vec(
    const float* __restrict__ src,
    __nv_bfloat16* __restrict__ dst,
    int64_t N
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base + 16 <= N) {
        const float4* sf = reinterpret_cast<const float4*>(src + base);
        float4 f0 = sf[0], f1 = sf[1], f2 = sf[2], f3 = sf[3];
        u32x8 pk;
        pk.x0 = f32x2_to_bf16x2(f0.x, f0.y);
        pk.x1 = f32x2_to_bf16x2(f0.z, f0.w);
        pk.x2 = f32x2_to_bf16x2(f1.x, f1.y);
        pk.x3 = f32x2_to_bf16x2(f1.z, f1.w);
        pk.x4 = f32x2_to_bf16x2(f2.x, f2.y);
        pk.x5 = f32x2_to_bf16x2(f2.z, f2.w);
        pk.x6 = f32x2_to_bf16x2(f3.x, f3.y);
        pk.x7 = f32x2_to_bf16x2(f3.z, f3.w);
        st_global_256_safe(dst + base, pk);
    } else if (base < N) {
        for (int64_t i = base; i < N; ++i) {
            dst[i] = __float2bfloat16(src[i]);
        }
    }
}

// 128x64x32 2-stage cp.async.cg HMMA GEMMs (NT / NN / TN) with optional residual add.
// Grid: (cdiv(N, 64), cdiv(M, 128), 1), Block: (256, 1, 1)
extern "C" __global__ void mt_mem_hmma_nt_res(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    hmma_gemm_128x64_bf16_res<HMMA_MODE_NT>(A, B, res, C, M, N, K, K, K, N);
}

extern "C" __global__ void mt_mem_hmma_nn_res(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    const __nv_bfloat16* __restrict__ res,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    hmma_gemm_128x64_bf16_res<HMMA_MODE_NN>(A, B, res, C, M, N, K, K, N, N);
}

extern "C" __global__ void mt_mem_hmma_tn(
    const __nv_bfloat16* __restrict__ A,
    const __nv_bfloat16* __restrict__ B,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    hmma_gemm_128x64_bf16_res<HMMA_MODE_TN>(A, B, nullptr, C, M, N, K, M, N, N);
}

// Dual fused 2-stage 128x64x32 NN HMMA GEMM for Engram backward: C = A1 @ B1 + A2 @ B2 in ONE launch.
// Grid: (cdiv(N, 64), cdiv(M, 128), 1), Block: (256, 1, 1)
extern "C" __global__ void mt_mem_hmma_nn_dual(
    const __nv_bfloat16* __restrict__ A1,
    const __nv_bfloat16* __restrict__ B1,
    const __nv_bfloat16* __restrict__ A2,
    const __nv_bfloat16* __restrict__ B2,
    __nv_bfloat16* __restrict__ C,
    int M, int N, int K
) {
    __shared__ __align__(16) __nv_bfloat16 sA[2][128 * 32];
    __shared__ __align__(16) __nv_bfloat16 sB[2][32 * 64];

    int bm = static_cast<int>(blockIdx.y) * 128;
    int bn = static_cast<int>(blockIdx.x) * 64;
    if (bm >= M || bn >= N) return;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<HMMA_MODE_NN, 128, 64, 256>(
        acc, sA[0], sA[1], sB[0], sB[1], A1, B1, bm, bn, M, N, K, K, N
    );
    hmma_gemm_accum_k_loop<HMMA_MODE_NN, 128, 64, 256>(
        acc, sA[0], sA[1], sB[0], sB[1], A2, B2, bm, bn, M, N, K, K, N
    );

    bool vec2_ok = ((N & 1) == 0);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wr = wid >> 1;
    int wc = wid & 1;
    int grp = lane >> 2;
    int t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = bm + wr * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = bn + wc * 32 + ni * 8 + (t4 << 1);
            hmma_store_pair_bf16(C, r0, c0, M, N, N, acc[mi][ni][0], acc[mi][ni][1], vec2_ok);
            hmma_store_pair_bf16(C, r1, c0, M, N, N, acc[mi][ni][2], acc[mi][ni][3], vec2_ok);
        }
    }
}
