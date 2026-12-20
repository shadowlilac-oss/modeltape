 // SM121A (Blackwell GB10) mHC (DeepSeek-V4 Sinkhorn-Knopp Doubly-Stochastic Hyper-Connections).
 // 256-bit LDG/STG.256 + Register Sinkhorn-Knopp + Persistent TMA UBLKRED Backward (0 register spills).
 // out[t, i, d] = sum_j M[i, j] * streams[t, j, d] + sigmoid(w_out[i]) * branch[t, d]
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

static constexpr int MHC_MAX_N = 8;

__device__ __forceinline__ void sinkhorn_fwd_smem(
    const __nv_bfloat16* w_mix, float* s_M, int N, int iters
) {
    int nn = N * N;
    float mx = -1e30f;
    for (int i = 0; i < nn; ++i) {
        float z = fminf(fmaxf(__bfloat162float(w_mix[i]), -10.0f), 10.0f);
        s_M[i] = z;
        mx = fmaxf(mx, z);
    }
    for (int i = 0; i < nn; ++i) {
        s_M[i] = fast_ex2_f32((s_M[i] - mx) * LOG2E_F);
    }
    for (int it = 0; it < iters; ++it) {
        for (int i = 0; i < N; ++i) {
            float rs = 0.0f;
            for (int j = 0; j < N; ++j) rs += s_M[i * N + j];
            float inv = ptx_rcp_f32(fmaxf(rs, 1e-12f));
            for (int j = 0; j < N; ++j) s_M[i * N + j] *= inv;
        }
        for (int j = 0; j < N; ++j) {
            float cs = 0.0f;
            for (int i = 0; i < N; ++i) cs += s_M[i * N + j];
            float inv = ptx_rcp_f32(fmaxf(cs, 1e-12f));
            for (int i = 0; i < N; ++i) s_M[i * N + j] *= inv;
        }
    }
}

__device__ __forceinline__ uint32_t mhc_mix_word_n4(
    uint32_t bw, uint32_t s0w, uint32_t s1w, uint32_t s2w, uint32_t s3w,
    float gi, float m0, float m1, float m2, float m3
) {
    float b0, b1, x0, x1;
    bf16x2_to_f32x2(bw, b0, b1);
    float a0 = gi * b0, a1 = gi * b1;
    bf16x2_to_f32x2(s0w, x0, x1);
    a0 = __fmaf_rn(m0, x0, a0);
    a1 = __fmaf_rn(m0, x1, a1);
    bf16x2_to_f32x2(s1w, x0, x1);
    a0 = __fmaf_rn(m1, x0, a0);
    a1 = __fmaf_rn(m1, x1, a1);
    bf16x2_to_f32x2(s2w, x0, x1);
    a0 = __fmaf_rn(m2, x0, a0);
    a1 = __fmaf_rn(m2, x1, a1);
    bf16x2_to_f32x2(s3w, x0, x1);
    a0 = __fmaf_rn(m3, x0, a0);
    a1 = __fmaf_rn(m3, x1, a1);
    return f32x2_to_bf16x2(a0, a1);
}

template <int N_FIXED>
__device__ __forceinline__ void mt_mhc_fwd_impl(
    const __nv_bfloat16* __restrict__ streams, // [T, N, D]
    const __nv_bfloat16* __restrict__ branch, // [T, D]
    const __nv_bfloat16* __restrict__ w_mix, // [N, N]
    const __nv_bfloat16* __restrict__ w_out, // [N]
    __nv_bfloat16* __restrict__ out, // [T, N, D]
    int T, int N_arg, int D, int iters
) {
    const int N = (N_FIXED > 0) ? N_FIXED : N_arg;
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;

    __shared__ float s_M[MHC_MAX_N * MHC_MAX_N];
    __shared__ float s_g[MHC_MAX_N];
    if (tid == 0) {
        sinkhorn_fwd_smem(w_mix, s_M, N, iters);
        for (int i = 0; i < N; ++i) s_g[i] = fast_sigmoid_f32(__bfloat162float(w_out[i]));
    }
    __syncthreads();

    const __nv_bfloat16* st = streams + static_cast<int64_t>(t) * N * D;
    const __nv_bfloat16* bt = branch  + static_cast<int64_t>(t) * D;
    __nv_bfloat16* ot       = out     + static_cast<int64_t>(t) * N * D;
    int n_blk = ((D & 15) == 0) ? (D >> 4) : 0;

    if constexpr (N_FIXED == 4) {
        float M[4][4];
        float g[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            g[i] = s_g[i];
            #pragma unroll
            for (int j = 0; j < 4; ++j) M[i][j] = s_M[i * 4 + j];
        }
        for (int blk = tid; blk < n_blk; blk += bdim) {
            int d0 = blk * 16;
            u32x8 bp  = ld_global_256_safe(bt + d0);
            u32x8 sp0 = ld_global_256_safe(st + static_cast<int64_t>(0) * D + d0);
            u32x8 sp1 = ld_global_256_safe(st + static_cast<int64_t>(1) * D + d0);
            u32x8 sp2 = ld_global_256_safe(st + static_cast<int64_t>(2) * D + d0);
            u32x8 sp3 = ld_global_256_safe(st + static_cast<int64_t>(3) * D + d0);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                u32x8 op;
                op.x0 = mhc_mix_word_n4(bp.x0, sp0.x0, sp1.x0, sp2.x0, sp3.x0, g[i], M[i][0], M[i][1], M[i][2], M[i][3]);
                op.x1 = mhc_mix_word_n4(bp.x1, sp0.x1, sp1.x1, sp2.x1, sp3.x1, g[i], M[i][0], M[i][1], M[i][2], M[i][3]);
                op.x2 = mhc_mix_word_n4(bp.x2, sp0.x2, sp1.x2, sp2.x2, sp3.x2, g[i], M[i][0], M[i][1], M[i][2], M[i][3]);
                op.x3 = mhc_mix_word_n4(bp.x3, sp0.x3, sp1.x3, sp2.x3, sp3.x3, g[i], M[i][0], M[i][1], M[i][2], M[i][3]);
                op.x4 = mhc_mix_word_n4(bp.x4, sp0.x4, sp1.x4, sp2.x4, sp3.x4, g[i], M[i][0], M[i][1], M[i][2], M[i][3]);
                op.x5 = mhc_mix_word_n4(bp.x5, sp0.x5, sp1.x5, sp2.x5, sp3.x5, g[i], M[i][0], M[i][1], M[i][2], M[i][3]);
                op.x6 = mhc_mix_word_n4(bp.x6, sp0.x6, sp1.x6, sp2.x6, sp3.x6, g[i], M[i][0], M[i][1], M[i][2], M[i][3]);
                op.x7 = mhc_mix_word_n4(bp.x7, sp0.x7, sp1.x7, sp2.x7, sp3.x7, g[i], M[i][0], M[i][1], M[i][2], M[i][3]);
                st_global_256_safe(ot + static_cast<int64_t>(i) * D + d0, op);
            }
        }
    } else {
        for (int blk = tid; blk < n_blk; blk += bdim) {
            int d0 = blk * 16;
            float bv[16];
            ptx_load_bf16x16(bt + d0, bv);
            for (int i = 0; i < N; ++i) {
                float gi = s_g[i];
                float acc[16];
                #pragma unroll
                for (int k = 0; k < 16; ++k) acc[k] = gi * bv[k];
                for (int j = 0; j < N; ++j) {
                    float mij = s_M[i * N + j];
                    float sv[16];
                    ptx_load_bf16x16(st + static_cast<int64_t>(j) * D + d0, sv);
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) acc[k] = __fmaf_rn(mij, sv[k], acc[k]);
                }
                ptx_store_bf16x16(ot + static_cast<int64_t>(i) * D + d0, acc);
            }
        }
    }

     // Predicated tail for D % 16 != 0
    for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
        float bv = __bfloat162float(bt[d]);
        for (int i = 0; i < N; ++i) {
            float acc = s_g[i] * bv;
            for (int j = 0; j < N; ++j) {
                acc = __fmaf_rn(s_M[i * N + j], __bfloat162float(st[static_cast<int64_t>(j) * D + d]), acc);
            }
            ot[static_cast<int64_t>(i) * D + d] = __float2bfloat16(acc);
        }
    }
}

extern "C" __global__ void mt_mhc_fwd_n4(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ w_mix,
    const __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ out,
    int T, int /*N*/, int D, int iters
) {
    mt_mhc_fwd_impl<4>(streams, branch, w_mix, w_out, out, T, 4, D, iters);
}

extern "C" __global__ void mt_mhc_fwd(
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ w_mix,
    const __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ out,
    int T, int N, int D, int iters
) {
    mt_mhc_fwd_impl<0>(streams, branch, w_mix, w_out, out, T, N, D, iters);
}

 // Persistent 256-bit mHC Backward with ZERO inner atomics + single TMA UBLKRED flush per CTA.
 // dM_f32 padded to >= 16-byte multiple; dw_out_f32 padded to >= ((N+3)&~3) floats.
template <int N_FIXED>
__device__ __forceinline__ void mt_mhc_bwd_data_impl(
    const __nv_bfloat16* __restrict__ dy, // [T, N, D]
    const __nv_bfloat16* __restrict__ streams, // [T, N, D]
    const __nv_bfloat16* __restrict__ branch, // [T, D]
    const __nv_bfloat16* __restrict__ w_mix, // [N, N]
    const __nv_bfloat16* __restrict__ w_out, // [N]
    __nv_bfloat16* __restrict__ d_streams, // [T, N, D]
    __nv_bfloat16* __restrict__ d_branch, // [T, D]
    float* __restrict__ dM_f32, // [padded >= N*N] (zeroed)
    float* __restrict__ dw_out_f32, // [padded >= N]   (zeroed)
    int T, int N_arg, int D, int iters
) {
    const int N = (N_FIXED > 0) ? N_FIXED : N_arg;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int lane = tid & 31;
    int nn = N * N;
    int nn_pad = (nn + 3) & ~3;
    int n_pad  = (N + 3) & ~3;

    __shared__ __align__(16) float s_M[MHC_MAX_N * MHC_MAX_N];
    __shared__ __align__(16) float s_g[MHC_MAX_N];
    __shared__ __align__(16) float s_dM[MHC_MAX_N * MHC_MAX_N];
    __shared__ __align__(16) float s_dg[MHC_MAX_N];

    if (tid == 0) {
        sinkhorn_fwd_smem(w_mix, s_M, N, iters);
        for (int i = 0; i < N; ++i) s_g[i] = fast_sigmoid_f32(__bfloat162float(w_out[i]));
    }
    for (int k = tid; k < MHC_MAX_N * MHC_MAX_N; k += bdim) s_dM[k] = 0.0f;
    if (tid < MHC_MAX_N) s_dg[tid] = 0.0f;
    __syncthreads();

    int n_blk = ((D & 15) == 0) ? (D >> 4) : 0;

    if constexpr (N_FIXED == 4) {
        float loc_dM[4][4];
        float loc_dg[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            loc_dg[i] = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) loc_dM[i][j] = 0.0f;
        }
        float g0 = s_g[0], g1 = s_g[1], g2 = s_g[2], g3 = s_g[3];

        for (int t = blockIdx.x; t < T; t += gridDim.x) {
            const __nv_bfloat16* st  = streams   + static_cast<int64_t>(t) * 4 * D;
            const __nv_bfloat16* bt  = branch    + static_cast<int64_t>(t) * D;
            const __nv_bfloat16* dyt = dy        + static_cast<int64_t>(t) * 4 * D;
            __nv_bfloat16* dst       = d_streams + static_cast<int64_t>(t) * 4 * D;
            __nv_bfloat16* dbt       = d_branch  + static_cast<int64_t>(t) * D;

            for (int blk = tid; blk < n_blk; blk += bdim) {
                int d0 = blk * 16;
                u32x8 dyp0 = ld_global_256_safe(dyt + static_cast<int64_t>(0) * D + d0);
                u32x8 dyp1 = ld_global_256_safe(dyt + static_cast<int64_t>(1) * D + d0);
                u32x8 dyp2 = ld_global_256_safe(dyt + static_cast<int64_t>(2) * D + d0);
                u32x8 dyp3 = ld_global_256_safe(dyt + static_cast<int64_t>(3) * D + d0);

                 // Compute d_branch + loc_dg[0..3]
                {
                    u32x8 bp = ld_global_256_safe(bt + d0);
                    u32x8 dbo;
                    auto do_db = [&](uint32_t bw, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) -> uint32_t {
                        float b0, b1, y0, y1, a0 = 0.0f, a1 = 0.0f;
                        bf16x2_to_f32x2(bw, b0, b1);
                        bf16x2_to_f32x2(w0, y0, y1);
                        a0 = __fmaf_rn(g0, y0, a0);
                        a1 = __fmaf_rn(g0, y1, a1);
                        loc_dg[0] = __fmaf_rn(y0, b0, __fmaf_rn(y1, b1, loc_dg[0]));
                        bf16x2_to_f32x2(w1, y0, y1);
                        a0 = __fmaf_rn(g1, y0, a0);
                        a1 = __fmaf_rn(g1, y1, a1);
                        loc_dg[1] = __fmaf_rn(y0, b0, __fmaf_rn(y1, b1, loc_dg[1]));
                        bf16x2_to_f32x2(w2, y0, y1);
                        a0 = __fmaf_rn(g2, y0, a0);
                        a1 = __fmaf_rn(g2, y1, a1);
                        loc_dg[2] = __fmaf_rn(y0, b0, __fmaf_rn(y1, b1, loc_dg[2]));
                        bf16x2_to_f32x2(w3, y0, y1);
                        a0 = __fmaf_rn(g3, y0, a0);
                        a1 = __fmaf_rn(g3, y1, a1);
                        loc_dg[3] = __fmaf_rn(y0, b0, __fmaf_rn(y1, b1, loc_dg[3]));
                        return f32x2_to_bf16x2(a0, a1);
                    };
                    dbo.x0 = do_db(bp.x0, dyp0.x0, dyp1.x0, dyp2.x0, dyp3.x0);
                    dbo.x1 = do_db(bp.x1, dyp0.x1, dyp1.x1, dyp2.x1, dyp3.x1);
                    dbo.x2 = do_db(bp.x2, dyp0.x2, dyp1.x2, dyp2.x2, dyp3.x2);
                    dbo.x3 = do_db(bp.x3, dyp0.x3, dyp1.x3, dyp2.x3, dyp3.x3);
                    dbo.x4 = do_db(bp.x4, dyp0.x4, dyp1.x4, dyp2.x4, dyp3.x4);
                    dbo.x5 = do_db(bp.x5, dyp0.x5, dyp1.x5, dyp2.x5, dyp3.x5);
                    dbo.x6 = do_db(bp.x6, dyp0.x6, dyp1.x6, dyp2.x6, dyp3.x6);
                    dbo.x7 = do_db(bp.x7, dyp0.x7, dyp1.x7, dyp2.x7, dyp3.x7);
                    st_global_256_safe(dbt + d0, dbo);
                }

                 // Compute d_streams[j] + loc_dM[0..3][j] reading each stream j ONCE.
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float m0 = s_M[0 * 4 + j], m1 = s_M[1 * 4 + j], m2 = s_M[2 * 4 + j], m3 = s_M[3 * 4 + j];
                    u32x8 sp = ld_global_256_safe(st + static_cast<int64_t>(j) * D + d0);
                    u32x8 dso;
                    auto do_ds = [&](uint32_t sw, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3) -> uint32_t {
                        float s0, s1, y0, y1, a0 = 0.0f, a1 = 0.0f;
                        bf16x2_to_f32x2(sw, s0, s1);
                        bf16x2_to_f32x2(w0, y0, y1);
                        a0 = __fmaf_rn(m0, y0, a0);
                        a1 = __fmaf_rn(m0, y1, a1);
                        loc_dM[0][j] = __fmaf_rn(y0, s0, __fmaf_rn(y1, s1, loc_dM[0][j]));
                        bf16x2_to_f32x2(w1, y0, y1);
                        a0 = __fmaf_rn(m1, y0, a0);
                        a1 = __fmaf_rn(m1, y1, a1);
                        loc_dM[1][j] = __fmaf_rn(y0, s0, __fmaf_rn(y1, s1, loc_dM[1][j]));
                        bf16x2_to_f32x2(w2, y0, y1);
                        a0 = __fmaf_rn(m2, y0, a0);
                        a1 = __fmaf_rn(m2, y1, a1);
                        loc_dM[2][j] = __fmaf_rn(y0, s0, __fmaf_rn(y1, s1, loc_dM[2][j]));
                        bf16x2_to_f32x2(w3, y0, y1);
                        a0 = __fmaf_rn(m3, y0, a0);
                        a1 = __fmaf_rn(m3, y1, a1);
                        loc_dM[3][j] = __fmaf_rn(y0, s0, __fmaf_rn(y1, s1, loc_dM[3][j]));
                        return f32x2_to_bf16x2(a0, a1);
                    };
                    dso.x0 = do_ds(sp.x0, dyp0.x0, dyp1.x0, dyp2.x0, dyp3.x0);
                    dso.x1 = do_ds(sp.x1, dyp0.x1, dyp1.x1, dyp2.x1, dyp3.x1);
                    dso.x2 = do_ds(sp.x2, dyp0.x2, dyp1.x2, dyp2.x2, dyp3.x2);
                    dso.x3 = do_ds(sp.x3, dyp0.x3, dyp1.x3, dyp2.x3, dyp3.x3);
                    dso.x4 = do_ds(sp.x4, dyp0.x4, dyp1.x4, dyp2.x4, dyp3.x4);
                    dso.x5 = do_ds(sp.x5, dyp0.x5, dyp1.x5, dyp2.x5, dyp3.x5);
                    dso.x6 = do_ds(sp.x6, dyp0.x6, dyp1.x6, dyp2.x6, dyp3.x6);
                    dso.x7 = do_ds(sp.x7, dyp0.x7, dyp1.x7, dyp2.x7, dyp3.x7);
                    st_global_256_safe(dst + static_cast<int64_t>(j) * D + d0, dso);
                }
            }

            for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
                float bv = __bfloat162float(bt[d]);
                float y0 = __bfloat162float(dyt[static_cast<int64_t>(0) * D + d]);
                float y1 = __bfloat162float(dyt[static_cast<int64_t>(1) * D + d]);
                float y2 = __bfloat162float(dyt[static_cast<int64_t>(2) * D + d]);
                float y3 = __bfloat162float(dyt[static_cast<int64_t>(3) * D + d]);
                dbt[d] = __float2bfloat16(g0 * y0 + g1 * y1 + g2 * y2 + g3 * y3);
                loc_dg[0] += y0 * bv;
                loc_dg[1] += y1 * bv;
                loc_dg[2] += y2 * bv;
                loc_dg[3] += y3 * bv;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float sv = __bfloat162float(st[static_cast<int64_t>(j) * D + d]);
                    float ds = s_M[0 * 4 + j] * y0 + s_M[1 * 4 + j] * y1 + s_M[2 * 4 + j] * y2 + s_M[3 * 4 + j] * y3;
                    dst[static_cast<int64_t>(j) * D + d] = __float2bfloat16(ds);
                    loc_dM[0][j] += y0 * sv;
                    loc_dM[1][j] += y1 * sv;
                    loc_dM[2][j] += y2 * sv;
                    loc_dM[3][j] += y3 * sv;
                }
            }
        }

         // Warp reduce -> CTA SMEM -> single TMA UBLKRED.
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float wg = warp_reduce_sum(loc_dg[i]);
            if (lane == 0) atomicAdd(&s_dg[i], wg);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float wm = warp_reduce_sum(loc_dM[i][j]);
                if (lane == 0) atomicAdd(&s_dM[i * 4 + j], wm);
            }
        }
    } else {
        for (int t = blockIdx.x; t < T; t += gridDim.x) {
            const __nv_bfloat16* st  = streams   + static_cast<int64_t>(t) * N * D;
            const __nv_bfloat16* bt  = branch    + static_cast<int64_t>(t) * D;
            const __nv_bfloat16* dyt = dy        + static_cast<int64_t>(t) * N * D;
            __nv_bfloat16* dst       = d_streams + static_cast<int64_t>(t) * N * D;
            __nv_bfloat16* dbt       = d_branch  + static_cast<int64_t>(t) * D;

            for (int blk = tid; blk < n_blk; blk += bdim) {
                int d0 = blk * 16;
                float bv[16];
                ptx_load_bf16x16(bt + d0, bv);
                float dbv[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                for (int i = 0; i < N; ++i) {
                    float gi = s_g[i];
                    float yv[16];
                    ptx_load_bf16x16(dyt + static_cast<int64_t>(i) * D + d0, yv);
                    float dot_g = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        dbv[k] = __fmaf_rn(gi, yv[k], dbv[k]);
                        dot_g  = __fmaf_rn(yv[k], bv[k], dot_g);
                    }
                    atomicAdd(&s_dg[i], dot_g);
                }
                ptx_store_bf16x16(dbt + d0, dbv);

                for (int j = 0; j < N; ++j) {
                    float sv[16];
                    ptx_load_bf16x16(st + static_cast<int64_t>(j) * D + d0, sv);
                    float dsv[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                    for (int i = 0; i < N; ++i) {
                        float mij = s_M[i * N + j];
                        float yv[16];
                        ptx_load_bf16x16(dyt + static_cast<int64_t>(i) * D + d0, yv);
                        float dot_m = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            dsv[k] = __fmaf_rn(mij, yv[k], dsv[k]);
                            dot_m  = __fmaf_rn(yv[k], sv[k], dot_m);
                        }
                        atomicAdd(&s_dM[i * N + j], dot_m);
                    }
                    ptx_store_bf16x16(dst + static_cast<int64_t>(j) * D + d0, dsv);
                }
            }

            for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
                float bv = __bfloat162float(bt[d]);
                float db = 0.0f;
                for (int i = 0; i < N; ++i) {
                    float gy = __bfloat162float(dyt[static_cast<int64_t>(i) * D + d]);
                    db = __fmaf_rn(gy, s_g[i], db);
                    atomicAdd(&s_dg[i], gy * bv);
                }
                dbt[d] = __float2bfloat16(db);
                for (int j = 0; j < N; ++j) {
                    float sv = __bfloat162float(st[static_cast<int64_t>(j) * D + d]);
                    float ds = 0.0f;
                    for (int i = 0; i < N; ++i) {
                        float gy = __bfloat162float(dyt[static_cast<int64_t>(i) * D + d]);
                        ds = __fmaf_rn(s_M[i * N + j], gy, ds);
                        atomicAdd(&s_dM[i * N + j], gy * sv);
                    }
                    dst[static_cast<int64_t>(j) * D + d] = __float2bfloat16(ds);
                }
            }
        }
    }

    __syncthreads();
    if (tid < N) {
        float gi = s_g[tid];
        s_dg[tid] = s_dg[tid] * gi * (1.0f - gi);
    }
    tma_reduce_add_f32_cta(dM_f32, s_dM, static_cast<uint32_t>(nn_pad * sizeof(float)));
    tma_reduce_add_f32_cta(dw_out_f32, s_dg, static_cast<uint32_t>(n_pad * sizeof(float)));
}

extern "C" __global__ void mt_mhc_bwd_data_n4(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ w_mix,
    const __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ d_streams,
    __nv_bfloat16* __restrict__ d_branch,
    float* __restrict__ dM_f32,
    float* __restrict__ dw_out_f32,
    int T, int /*N*/, int D, int iters
) {
    mt_mhc_bwd_data_impl<4>(dy, streams, branch, w_mix, w_out, d_streams, d_branch, dM_f32, dw_out_f32, T, 4, D, iters);
}

extern "C" __global__ void mt_mhc_bwd_data(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ streams,
    const __nv_bfloat16* __restrict__ branch,
    const __nv_bfloat16* __restrict__ w_mix,
    const __nv_bfloat16* __restrict__ w_out,
    __nv_bfloat16* __restrict__ d_streams,
    __nv_bfloat16* __restrict__ d_branch,
    float* __restrict__ dM_f32,
    float* __restrict__ dw_out_f32,
    int T, int N, int D, int iters
) {
    mt_mhc_bwd_data_impl<0>(dy, streams, branch, w_mix, w_out, d_streams, d_branch, dM_f32, dw_out_f32, T, N, D, iters);
}

 // Phase 2 of mHC backward: exact reverse-mode Sinkhorn using cumulative (u_k, v_k) in SMEM.
 // Supports iters <= 32, N <= 8 with 0 stack bytes / 0 register spills, and casts dw_out_f32 -> dw_out.
extern "C" __global__ void mt_mhc_bwd_sinkhorn(
    const __nv_bfloat16* __restrict__ w_mix, // [N, N]
    const float* __restrict__ dM_f32, // [N, N]
    const float* __restrict__ dw_out_f32, // [N]
    __nv_bfloat16* __restrict__ dw_mix, // [N, N]
    __nv_bfloat16* __restrict__ dw_out, // [N]
    int N, int iters
) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    __shared__ float s_M0[MHC_MAX_N * MHC_MAX_N];
    __shared__ float s_G[MHC_MAX_N * MHC_MAX_N];
    __shared__ float s_u_hist[32][MHC_MAX_N];
    __shared__ float s_v_hist[32][MHC_MAX_N];
    __shared__ float s_inv_r[32][MHC_MAX_N];
    __shared__ float s_inv_c[32][MHC_MAX_N];
    __shared__ float s_u[MHC_MAX_N];
    __shared__ float s_v[MHC_MAX_N];

    int nn = N * N;
    int K = (iters > 32) ? 32 : iters;
    float mx = -1e30f;
    for (int i = 0; i < nn; ++i) {
        float z = fminf(fmaxf(__bfloat162float(w_mix[i]), -10.0f), 10.0f);
        s_M0[i] = z;
        mx = fmaxf(mx, z);
    }
    for (int i = 0; i < nn; ++i) {
        s_M0[i] = fast_ex2_f32((s_M0[i] - mx) * LOG2E_F);
        s_G[i]  = dM_f32[i];
    }
    for (int i = 0; i < N; ++i) {
        s_u[i] = 1.0f;
        s_v[i] = 1.0f;
    }

    for (int k = 0; k < K; ++k) {
        for (int r = 0; r < N; ++r) {
            float s = 0.0f;
            float ur = s_u[r];
            for (int c = 0; c < N; ++c) s += ur * s_M0[r * N + c] * s_v[c];
            float ir = 1.0f / fmaxf(s, 1e-12f);
            s_inv_r[k][r] = ir;
            s_u[r] = ur * ir;
            s_u_hist[k][r] = s_u[r];
        }
        for (int c = 0; c < N; ++c) {
            float s = 0.0f;
            float vc = s_v[c];
            for (int r = 0; r < N; ++r) s += s_u[r] * s_M0[r * N + c] * vc;
            float ic = 1.0f / fmaxf(s, 1e-12f);
            s_inv_c[k][c] = ic;
            s_v[c] = vc * ic;
            s_v_hist[k][c] = s_v[c];
        }
    }

    for (int k = K - 1; k >= 0; --k) {
        for (int c = 0; c < N; ++c) {
            float dot = 0.0f;
            float vc = s_v_hist[k][c];
            for (int r = 0; r < N; ++r) {
                float C_rc = s_u_hist[k][r] * s_M0[r * N + c] * vc;
                dot += C_rc * s_G[r * N + c];
            }
            float ic = s_inv_c[k][c];
            for (int r = 0; r < N; ++r) s_G[r * N + c] = (s_G[r * N + c] - dot) * ic;
        }
        for (int r = 0; r < N; ++r) {
            float dot = 0.0f;
            float ur = s_u_hist[k][r];
            for (int c = 0; c < N; ++c) {
                float vp = (k > 0) ? s_v_hist[k - 1][c] : 1.0f;
                float B_rc = ur * s_M0[r * N + c] * vp;
                dot += B_rc * s_G[r * N + c];
            }
            float ir = s_inv_r[k][r];
            for (int c = 0; c < N; ++c) s_G[r * N + c] = (s_G[r * N + c] - dot) * ir;
        }
    }

    for (int i = 0; i < nn; ++i) {
        float raw = __bfloat162float(w_mix[i]);
        float d = (raw >= -10.0f && raw <= 10.0f) ? (s_G[i] * s_M0[i]) : 0.0f;
        dw_mix[i] = __float2bfloat16(d);
    }
    if (dw_out != nullptr && dw_out_f32 != nullptr) {
        for (int i = 0; i < N; ++i) dw_out[i] = __float2bfloat16(dw_out_f32[i]);
    }
}
