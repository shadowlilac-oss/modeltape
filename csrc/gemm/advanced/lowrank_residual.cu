 // SM121A (Blackwell GB10) Sparse 4:8 Base Weight + Compact Dense Rank-r Residual (`nvfp4_lowrank`):
 //   W = U V^T + W_4:8  (U: [N, r], V: [r, K], r <= 32, LoSparse alternating subspace order!)
 // 1. GPU randomized power-iteration extracts the top-r singular subspace U V^T directly from W
 //    (zero 4:8 masking distortion on low-rank weight components + zero intermediate R buffer!).
 // 2. Fused subtract-and-prune quantizes W_rem = W - U V^T into 4:8 sparse NVFP4 in registers.
 // 3. OMMA.SF.SP.168128 computes Y_T = W_4:8 @ X^T + fused 32x32 SMEM transpose-add XV @ U^T.
 // Zero spills, 100% CUDA-Graph safe, arbitrary (M, N, K, r <= 32).
#include "gemm/gemm_common.cuh"

 // Fused register-resident residual subtraction + 4:8 sparse NVFP4 quantization:
 //   W_rem = W - U @ V  (computed in registers, zero DRAM residual buffer!)
 //   out = quant_nvfp4_sp48(W_rem)
 // Grid: (cdiv(N_pad * (K_pad / 16), 256),), Block: (256,)
extern "C" __global__ void mt_lowrank_sub_uv_and_quant_w_sp48(
    const __nv_bfloat16* __restrict__ W,
    const float* __restrict__ U,
    const float* __restrict__ V,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf_tm,
    uint32_t* __restrict__ out_e_tm,
    const float* __restrict__ scale_pair,
    int N, int K, int r, int N_pad, int K_pad, int tile_rows
) {
    int blks16_per_row = K_pad >> 4;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t total = static_cast<int64_t>(N_pad) * blks16_per_row;
    if (tid >= total) return;

    int row = static_cast<int>(tid / blks16_per_row);
    int b16 = static_cast<int>(tid - static_cast<int64_t>(row) * blks16_per_row);
    bool row_val = (row < N);
    const __nv_bfloat16* rptr = W + static_cast<int64_t>(row) * K;
    float inv_outer = scale_pair ? scale_pair[1] : 1.0f;

    float f[16];
    int col0 = b16 * 16;
    gemm_load_16_bf16_pred(rptr, col0, K, row_val, f);

     // Subtract low-rank component U[row, :] @ V[:, col0..col0+15] in registers (L2-resident U, V).
    if (row_val && col0 < K) {
        const float* u_row = U + static_cast<int64_t>(row) * r;
        if (col0 + 16 <= K && ((K & 3) == 0)) {
            for (int rk = 0; rk < r; ++rk) {
                float u_val = -u_row[rk];
                const float4* v4 = reinterpret_cast<const float4*>(V + static_cast<int64_t>(rk) * K + col0);
                float4 a = v4[0], b = v4[1], c = v4[2], d = v4[3];
                f[0]  = __fmaf_rn(u_val, a.x, f[0]);
                f[1]  = __fmaf_rn(u_val, a.y, f[1]);
                f[2]  = __fmaf_rn(u_val, a.z, f[2]);
                f[3]  = __fmaf_rn(u_val, a.w, f[3]);
                f[4]  = __fmaf_rn(u_val, b.x, f[4]);
                f[5]  = __fmaf_rn(u_val, b.y, f[5]);
                f[6]  = __fmaf_rn(u_val, b.z, f[6]);
                f[7]  = __fmaf_rn(u_val, b.w, f[7]);
                f[8]  = __fmaf_rn(u_val, c.x, f[8]);
                f[9]  = __fmaf_rn(u_val, c.y, f[9]);
                f[10] = __fmaf_rn(u_val, c.z, f[10]);
                f[11] = __fmaf_rn(u_val, c.w, f[11]);
                f[12] = __fmaf_rn(u_val, d.x, f[12]);
                f[13] = __fmaf_rn(u_val, d.y, f[13]);
                f[14] = __fmaf_rn(u_val, d.z, f[14]);
                f[15] = __fmaf_rn(u_val, d.w, f[15]);
            }
        } else {
            for (int rk = 0; rk < r; ++rk) {
                float u_val = -u_row[rk];
                const float* v_row = V + static_cast<int64_t>(rk) * K + col0;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (col0 + i < K) f[i] = __fmaf_rn(u_val, v_row[i], f[i]);
                }
            }
        }
    }

    float kept[8];
    uint32_t nib0 = ptx_prune_48_pairs_l2(&f[0], &kept[0]);
    uint32_t nib1 = ptx_prune_48_pairs_l2(&f[8], &kept[4]);
    uint32_t e8 = nib0 | (nib1 << 4);

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(kept[i]));
    amax = pair_reduce_max(amax);

    float inv_sf;
    uint8_t sf_b = encode_ue4m3(amax * inv_outer * (1.0f / 6.0f), inv_sf);
    float sc = inv_outer * inv_sf;

    uint32_t p = ptx_cvt_f32x8_to_e2m1x8(
        kept[0] * sc, kept[1] * sc, kept[2] * sc, kept[3] * sc,
        kept[4] * sc, kept[5] * sc, kept[6] * sc, kept[7] * sc
    );
    *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<int64_t>(row) * (K_pad >> 2) + b16 * 4) = p;

    int row_tile = row / tile_rows;
    int row_in_t = row - row_tile * tile_rows;
    int num_kt = K_pad >> 8;
    int k_tile = b16 >> 4;
    int64_t tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;

    uint32_t e1 = __shfl_xor_sync(0xffffffffu, e8, 1);
    uint32_t e01 = e8 | (e1 << 8);
    uint32_t e23 = __shfl_xor_sync(0xffffffffu, e01, 2);
    if ((b16 & 3) == 0) {
        int qtr_k = (b16 >> 2) & 3;
        out_e_tm[(tile_idx * tile_rows + row_in_t) * 4 + qtr_k] = e01 | (e23 << 16);
    }
    uint32_t s0 = static_cast<uint32_t>(sf_b);
    uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
    uint32_t s01 = s0 | (s1 << 8);
    uint32_t s23 = __shfl_xor_sync(0xffffffffu, s01, 4);
    if ((b16 & 7) == 0) {
        int half_k = (b16 >> 3) & 1;
        *reinterpret_cast<uint32_t*>(out_sf_tm + (tile_idx * tile_rows + row_in_t) * 8 + half_k * 4) =
            s01 | (s23 << 16);
    }
}

 // Deterministic GPU Rademacher sketch init for V [r, K] (zero host RNG, CUDA-Graph safe).
 // Grid: (cdiv(r * K, 256),), Block: (256,)
extern "C" __global__ void mt_lowrank_init_v(float* __restrict__ V, int r, int K, uint32_t seed) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t total = static_cast<int64_t>(r) * K;
    if (idx >= total) return;
    uint32_t h = ptx_hash_rng_u32(seed, static_cast<uint32_t>(idx), 0x85ebca6bu);
    float s = (h & 1u) ? 1.0f : -1.0f;
    V[idx] = s * rsqrtf(static_cast<float>(K));
}

 // Fast register-tiled rank-r projection: Out [M, r] = A_bf16 [M, K] @ B_f32^T [r, K] (0 spills, reads A once for r<=8).
 // Grid: (M,), Block: (256,)
extern "C" __global__ void mt_lowrank_a_bt_f32(
    const __nv_bfloat16* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ Out,
    int M, int K, int r
) {
    int row = blockIdx.x;
    if (row >= M) return;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    const __nv_bfloat16* arow = A + static_cast<int64_t>(row) * K;
    __shared__ float s_w[8][8];

    for (int r0 = 0; r0 < r; r0 += 8) {
        int r_cnt = min(8, r - r0);
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
        const float* b0 = B + static_cast<int64_t>(r0 + 0) * K;
        const float* b1 = (r_cnt > 1) ? (B + static_cast<int64_t>(r0 + 1) * K) : b0;
        const float* b2 = (r_cnt > 2) ? (B + static_cast<int64_t>(r0 + 2) * K) : b0;
        const float* b3 = (r_cnt > 3) ? (B + static_cast<int64_t>(r0 + 3) * K) : b0;
        const float* b4 = (r_cnt > 4) ? (B + static_cast<int64_t>(r0 + 4) * K) : b0;
        const float* b5 = (r_cnt > 5) ? (B + static_cast<int64_t>(r0 + 5) * K) : b0;
        const float* b6 = (r_cnt > 6) ? (B + static_cast<int64_t>(r0 + 6) * K) : b0;
        const float* b7 = (r_cnt > 7) ? (B + static_cast<int64_t>(r0 + 7) * K) : b0;

        for (int k = tid; k < K; k += 256) {
            float av = __bfloat162float(arow[k]);
            a0 = __fmaf_rn(av, b0[k], a0);
            if (r_cnt > 1) a1 = __fmaf_rn(av, b1[k], a1);
            if (r_cnt > 2) a2 = __fmaf_rn(av, b2[k], a2);
            if (r_cnt > 3) a3 = __fmaf_rn(av, b3[k], a3);
            if (r_cnt > 4) a4 = __fmaf_rn(av, b4[k], a4);
            if (r_cnt > 5) a5 = __fmaf_rn(av, b5[k], a5);
            if (r_cnt > 6) a6 = __fmaf_rn(av, b6[k], a6);
            if (r_cnt > 7) a7 = __fmaf_rn(av, b7[k], a7);
        }
        a0 = warp_reduce_sum(a0);
        a1 = warp_reduce_sum(a1);
        a2 = warp_reduce_sum(a2);
        a3 = warp_reduce_sum(a3);
        a4 = warp_reduce_sum(a4);
        a5 = warp_reduce_sum(a5);
        a6 = warp_reduce_sum(a6);
        a7 = warp_reduce_sum(a7);
        if (lane == 0) {
            s_w[wid][0] = a0;
            s_w[wid][1] = a1;
            s_w[wid][2] = a2;
            s_w[wid][3] = a3;
            s_w[wid][4] = a4;
            s_w[wid][5] = a5;
            s_w[wid][6] = a6;
            s_w[wid][7] = a7;
        }
        __syncthreads();
        if (tid < r_cnt) {
            Out[static_cast<int64_t>(row) * r + r0 + tid] =
                s_w[0][tid] + s_w[1][tid] + s_w[2][tid] + s_w[3][tid]
                + s_w[4][tid] + s_w[5][tid] + s_w[6][tid] + s_w[7][tid];
        }
        __syncthreads();
    }
}

 // Split-N parallel rank-r transpose projection: V_out [r, K] += U_f32^T [N, r] @ R_bf16 [N, K].
 // Grid: (cdiv(K, 256), r, n_splits), Block: (256,)
extern "C" __global__ void mt_lowrank_ut_r_f32(
    const float* __restrict__ U,
    const __nv_bfloat16* __restrict__ R,
    float* __restrict__ V_out,
    int N, int K, int r
) {
    int k = blockIdx.x * 256 + threadIdx.x;
    int rk = blockIdx.y;
    if (k >= K || rk >= r) return;
    int ns = gridDim.z;
    int s = blockIdx.z;
    int chunk = (N + ns - 1) / ns;
    int n0 = s * chunk;
    int n1 = min(N, n0 + chunk);
    float acc = 0.0f;
    for (int n = n0; n < n1; ++n) {
        acc = __fmaf_rn(U[static_cast<int64_t>(n) * r + rk], __bfloat162float(R[static_cast<int64_t>(n) * K + k]), acc);
    }
    if (ns == 1) V_out[static_cast<int64_t>(rk) * K + k] = acc;
    else         red_global_add_f32(V_out + static_cast<int64_t>(rk) * K + k, acc);
}

 // Single-CTA Modified Gram-Schmidt orthonormalization of columns of U [N, r] (r <= 32).
 // Grid: (1,), Block: (256,)
extern "C" __global__ void mt_lowrank_orthonormalize_u(float* __restrict__ U, int N, int r) {
    int tid = threadIdx.x;
    __shared__ float s_val;
    for (int c = 0; c < r; ++c) {
        for (int prev = 0; prev < c; ++prev) {
            float dot = 0.0f;
            for (int n = tid; n < N; n += 256) {
                dot = __fmaf_rn(U[static_cast<int64_t>(n) * r + c], U[static_cast<int64_t>(n) * r + prev], dot);
            }
            dot = block_reduce_sum_256(dot);
            if (tid == 0) s_val = dot;
            __syncthreads();
            float d = s_val;
            for (int n = tid; n < N; n += 256) {
                U[static_cast<int64_t>(n) * r + c] -= d * U[static_cast<int64_t>(n) * r + prev];
            }
            __syncthreads();
        }
        float nsq = 0.0f;
        for (int n = tid; n < N; n += 256) {
            float v = U[static_cast<int64_t>(n) * r + c];
            nsq = __fmaf_rn(v, v, nsq);
        }
        nsq = block_reduce_sum_256(nsq);
        if (tid == 0) s_val = (nsq > 1e-18f) ? rsqrtf(nsq) : 0.0f;
        __syncthreads();
        float inv_n = s_val;
        for (int n = tid; n < N; n += 256) {
            U[static_cast<int64_t>(n) * r + c] *= inv_n;
        }
        __syncthreads();
    }
}

 // Fused 32x32 Bank-Conflict-Free SMEM Transpose + Rank-r Residual Add:
 //   Y [M, N] = Y_T^T [N, M] + XV [M, r] @ U^T [N, r]
 // Grid: (cdiv(N, 32), cdiv(M, 32)), Block: (32, 8)
extern "C" __global__ void mt_lowrank_transpose_add_uv(
    const __nv_bfloat16* __restrict__ Y_T,
    const float* __restrict__ XV,
    const float* __restrict__ U,
    __nv_bfloat16* __restrict__ Y_out,
    int M, int N, int r
) {
    __shared__ float s_tile[32][33];
    int n0 = blockIdx.x * 32;
    int m0 = blockIdx.y * 32;
    int tx = threadIdx.x;
    int ty = threadIdx.y;

     // Coalesced load of Y_T [n0..n0+31, m0..m0+31]
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int gn = n0 + ty + j;
        int gm = m0 + tx;
        s_tile[ty + j][tx] = (gn < N && gm < M)
            ? __bfloat162float(Y_T[static_cast<int64_t>(gn) * M + gm])
            : 0.0f;
    }
    __syncthreads();

     // Coalesced write of transposed Y [m0..m0+31, n0..n0+31] + rank-r dot(XV[gm,:], U[gn,:])
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        int gm = m0 + ty + j;
        int gn = n0 + tx;
        if (gm < M && gn < N) {
            float acc = s_tile[tx][ty + j];
            const float* xv_r = XV + static_cast<int64_t>(gm) * r;
            const float* u_r  = U  + static_cast<int64_t>(gn) * r;
            for (int rk = 0; rk < r; ++rk) {
                acc = __fmaf_rn(xv_r[rk], u_r[rk], acc);
            }
            Y_out[static_cast<int64_t>(gm) * N + gn] = __float2bfloat16(acc);
        }
    }
}
