// SM121A (Blackwell GB10) Q-SOAP-ECO Kronecker Gram EMA, Symmetric Power Step & Batched MGS QR/Rayleigh.
// Reuses csrc/common/hmma_gemm.cuh (0 register spills, ZERO duplicated HMMA/PTX).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/hmma_gemm.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_mma.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"
#include "common/swizzle.cuh"

extern "C" __global__ void mt_soap_init_eye_bf16(
    __nv_bfloat16* __restrict__ Q, // [nb, B, B]
    int nb, int B
) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t bb = static_cast<int64_t>(B) * B;
    int64_t tot = static_cast<int64_t>(nb) * bb;
    if (idx >= tot) return;
    int64_t rem = idx % bb;
    int r = static_cast<int>(rem / B);
    int c = static_cast<int>(rem - static_cast<int64_t>(r) * B);
    Q[idx] = __float2bfloat16((r == c) ? 1.0f : 0.0f);
}

// 1. Batched Left Gram EMA on 2-Stage cp.async.cg HMMA: L[b] = sb * L[b] + (1-sb) * G_b @ G_b^T
//    G: [M, N] BF16, L: [nb_l, bm, bm] BF16, grid = (cdiv(bm, 64), cdiv(bm, 64), nb_l), block = 128
extern "C" __global__ void mt_soap_gram_left_ema_hmma(
    const __nv_bfloat16* __restrict__ G,
    __nv_bfloat16* __restrict__ L,
    int M, int N, int bm, float sb
) {
    __shared__ __align__(16) __nv_bfloat16 sA[2][64 * 32];
    __shared__ __align__(16) __nv_bfloat16 sB[2][64 * 32];

    int b = blockIdx.z;
    int r_tile = static_cast<int>(blockIdx.y) * 64;
    int c_tile = static_cast<int>(blockIdx.x) * 64;
    if (r_tile >= bm || c_tile >= bm) return;
    (void)M;

    const __nv_bfloat16* Gb = G + static_cast<int64_t>(b) * bm * N;
    __nv_bfloat16* Lb = L + static_cast<int64_t>(b) * bm * bm;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<HMMA_MODE_NT, 64, 64, 128>(
        acc, sA[0], sA[1], sB[0], sB[1], Gb, Gb, r_tile, c_tile, bm, bm, N, N, N
    );

    float one_m_sb = 1.0f - sb;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wr = wid >> 1;
    int wc = wid & 1;
    int grp = lane >> 2;
    int t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = r_tile + wr * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = c_tile + wc * 32 + ni * 8 + (t4 << 1);
            hmma_store_pair_bf16_alpha_beta(Lb, r0, c0, bm, bm, bm, acc[mi][ni][0], acc[mi][ni][1], one_m_sb, sb, true);
            hmma_store_pair_bf16_alpha_beta(Lb, r1, c0, bm, bm, bm, acc[mi][ni][2], acc[mi][ni][3], one_m_sb, sb, true);
        }
    }
}

// 2. Batched Right Gram EMA on 2-Stage Coalesced cp.async.cg + LDSM.MT88 HMMA: R[b] = sb * R[b] + (1-sb) * G_b^T @ G_b
//    G: [M, N] BF16, R: [nb_r, bn, bn] BF16, grid = (cdiv(bn, 64), cdiv(bn, 64), nb_r), block = 128
extern "C" __global__ void mt_soap_gram_right_ema_hmma(
    const __nv_bfloat16* __restrict__ G,
    __nv_bfloat16* __restrict__ R,
    int M, int N, int bn, float sb
) {
    __shared__ __align__(16) __nv_bfloat16 sA[2][32 * 64];
    __shared__ __align__(16) __nv_bfloat16 sB[2][32 * 64];

    int b = blockIdx.z;
    int r_tile = static_cast<int>(blockIdx.y) * 64;
    int c_tile = static_cast<int>(blockIdx.x) * 64;
    if (r_tile >= bn || c_tile >= bn) return;

    int col_off = b * bn;
    const __nv_bfloat16* Gb = G + col_off;
    __nv_bfloat16* Rb = R + static_cast<int64_t>(b) * bn * bn;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<HMMA_MODE_TN, 64, 64, 128>(
        acc, sA[0], sA[1], sB[0], sB[1], Gb, Gb, r_tile, c_tile, bn, bn, M, N, N
    );

    float one_m_sb = 1.0f - sb;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wr = wid >> 1;
    int wc = wid & 1;
    int grp = lane >> 2;
    int t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = r_tile + wr * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = c_tile + wc * 32 + ni * 8 + (t4 << 1);
            hmma_store_pair_bf16_alpha_beta(Rb, r0, c0, bn, bn, bn, acc[mi][ni][0], acc[mi][ni][1], one_m_sb, sb, true);
            hmma_store_pair_bf16_alpha_beta(Rb, r1, c0, bn, bn, bn, acc[mi][ni][2], acc[mi][ni][3], one_m_sb, sb, true);
        }
    }
}

// 3. Batched Symmetric Power Step on 2-Stage Coalesced HMMA: Z_col[b, col, row] = (0.5*(L+L^T) + damp*I) @ Q[b]
extern "C" __global__ void mt_soap_bmm_lq_hmma(
    const __nv_bfloat16* __restrict__ L,     // [nb, B, B]
    const __nv_bfloat16* __restrict__ Q,     // [nb, B, B]
    float* __restrict__ Z_col,               // [nb, B, B] column-major FP32
    int B, float damp
) {
    __shared__ __align__(16) __nv_bfloat16 sA[2][64 * 32];
    __shared__ __align__(16) __nv_bfloat16 sB[2][32 * 64];

    int b = blockIdx.z;
    int r_tile = static_cast<int>(blockIdx.y) * 64;
    int c_tile = static_cast<int>(blockIdx.x) * 64;
    if (r_tile >= B || c_tile >= B) return;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wr = wid >> 1, wc = wid & 1;

    const __nv_bfloat16* Lb = L + static_cast<int64_t>(b) * B * B;
    const __nv_bfloat16* Qb = Q + static_cast<int64_t>(b) * B * B;
    float* Zb = Z_col + static_cast<int64_t>(b) * B * B;
    bool fast_q = ((B & 7) == 0) && ((reinterpret_cast<uintptr_t>(Qb) & 15u) == 0u);

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    auto load_sym_L = [&](int st, int k0) {
        for (int idx = tid; idx < 64 * 32; idx += 128) {
            int r = idx >> 5, c = idx & 31;
            int gr = r_tile + r, gk = k0 + c;
            float lv = 0.0f;
            if (gr < B && gk < B) {
                lv = 0.5f * (__bfloat162float(Lb[static_cast<int64_t>(gr) * B + gk])
                           + __bfloat162float(Lb[static_cast<int64_t>(gk) * B + gr]));
                if (gr == gk) lv += damp;
            }
            sA[st][swz_idx<32>(r, c)] = __float2bfloat16(lv);
        }
    };

    int num_k = (B + 31) >> 5;
    if (num_k > 0) {
        hmma_load_tile_cpasync<32, 64, 128>(sB[0], Qb, 0, c_tile, B, B, B, tid, fast_q);
        ptx_cp_async_commit();
        load_sym_L(0, 0);
    }

    for (int kt = 0; kt < num_k; ++kt) {
        int cur = kt & 1, nxt = cur ^ 1;
        if (kt + 1 < num_k) {
            hmma_load_tile_cpasync<32, 64, 128>(sB[nxt], Qb, (kt + 1) * 32, c_tile, B, B, B, tid, fast_q);
            ptx_cp_async_commit();
            load_sym_L(nxt, (kt + 1) * 32);
            ptx_cp_async_wait_group<1>();
        } else {
            ptx_cp_async_wait_all();
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi)
                load_frag_A_nn<32>(a0[mi], a1[mi], a2[mi], a3[mi], sA[cur], wr * 32 + mi * 16, ks, lane);
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                uint32_t b0, b1;
                load_frag_B_nn<64>(b0, b1, sB[cur], ks, wc * 32 + ni * 8, lane);
                #pragma unroll
                for (int mi = 0; mi < 2; ++mi)
                    mma_m16n8k16_bf16(
                        acc[mi][ni][0], acc[mi][ni][1], acc[mi][ni][2], acc[mi][ni][3],
                        a0[mi], a1[mi], a2[mi], a3[mi], b0, b1
                    );
            }
        }
        __syncthreads();
    }

    int grp = lane >> 2, t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = r_tile + wr * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = c_tile + wc * 32 + ni * 8 + (t4 << 1);
            if (r0 < B && c0     < B) Zb[static_cast<int64_t>(c0)       * B + r0] = acc[mi][ni][0];
            if (r0 < B && c0 + 1 < B) Zb[static_cast<int64_t>(c0 + 1)   * B + r0] = acc[mi][ni][1];
            if (r1 < B && c0     < B) Zb[static_cast<int64_t>(c0)       * B + r1] = acc[mi][ni][2];
            if (r1 < B && c0 + 1 < B) Zb[static_cast<int64_t>(c0 + 1)   * B + r1] = acc[mi][ni][3];
        }
    }
}

// 4. On-GPU Batched Modified Gram-Schmidt QR + Rayleigh Norm Sort + Sign Match (float4 128-bit, B <= 512, 0 SPILLS).
//    Grid = (nb, 1, 1), block = (256, 1, 1) (8 warps parallelize trailing columns)
extern "C" __global__ void mt_soap_batched_qr_rayleigh(
    float* __restrict__ Z_col,               // [nb, B, B] column-major FP32 (in-place orthonormalized)
    const __nv_bfloat16* __restrict__ Q_old, // [nb, B, B] row-major BF16
    __nv_bfloat16* __restrict__ Q_new,       // [nb, B, B] row-major BF16
    int B
) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    float* Zb = Z_col + static_cast<int64_t>(b) * B * B;
    const __nv_bfloat16* Qob = Q_old + static_cast<int64_t>(b) * B * B;
    __nv_bfloat16* Qnb       = Q_new + static_cast<int64_t>(b) * B * B;

    __shared__ __align__(16) float s_qj[512];
    __shared__ float s_norms[512];
    __shared__ int32_t s_ord[512];
    __shared__ float s_nrm_inv;

    bool vec4_ok = ((B & 3) == 0);
    int B4 = B >> 2;

    // 1. Compute column norms ||L_s q_j||^2 across 8 warps (128-bit float4).
    for (int j = wid; j < B; j += 8) {
        const float* cj = Zb + static_cast<int64_t>(j) * B;
        float sq = 0.0f;
        if (vec4_ok) {
            const float4* cj4 = reinterpret_cast<const float4*>(cj);
            for (int r4 = lane; r4 < B4; r4 += 32) {
                float4 v = cj4[r4];
                sq = __fmaf_rn(v.x, v.x, sq);
                sq = __fmaf_rn(v.y, v.y, sq);
                sq = __fmaf_rn(v.z, v.z, sq);
                sq = __fmaf_rn(v.w, v.w, sq);
            }
        } else {
            for (int r = lane; r < B; r += 32) sq = __fmaf_rn(cj[r], cj[r], sq);
        }
        sq = warp_reduce_sum(sq);
        if (lane == 0) {
            s_norms[j] = sq;
            s_ord[j] = j;
        }
    }
    __syncthreads();

    // 2. Sort column order descending by Rayleigh norm (single thread, fast for B <= 512).
    if (tid == 0) {
        for (int i = 1; i < B; ++i) {
            int key_id = s_ord[i];
            float key_v = s_norms[key_id];
            int k = i - 1;
            while (k >= 0 && s_norms[s_ord[k]] < key_v) {
                s_ord[k + 1] = s_ord[k];
                k--;
            }
            s_ord[k + 1] = key_id;
        }
    }
    __syncthreads();

    // 3. Parallel 128-bit Modified Gram-Schmidt QR (8 warps process trailing columns concurrently).
    for (int step = 0; step < B; ++step) {
        int j = s_ord[step];
        float* cj = Zb + static_cast<int64_t>(j) * B;
        float sq = 0.0f;
        for (int r = tid; r < B; r += bdim) {
            float v = cj[r];
            s_qj[r] = v;
            sq = __fmaf_rn(v, v, sq);
        }
        sq = block_reduce_sum_256(sq);
        if (sq < 1e-20f) {
            for (int r = tid; r < B; r += bdim) s_qj[r] = (r == step) ? 1.0f : 0.0f;
            __syncthreads();
            for (int p = 0; p < step; ++p) {
                const float* cp = Zb + static_cast<int64_t>(s_ord[p]) * B;
                float dp = 0.0f;
                for (int r = tid; r < B; r += bdim) dp = __fmaf_rn(s_qj[r], cp[r], dp);
                dp = block_reduce_sum_256(dp);
                for (int r = tid; r < B; r += bdim) s_qj[r] = __fmaf_rn(-dp, cp[r], s_qj[r]);
                __syncthreads();
            }
            sq = 0.0f;
            for (int r = tid; r < B; r += bdim) sq = __fmaf_rn(s_qj[r], s_qj[r], sq);
            sq = block_reduce_sum_256(sq);
        }
        if (tid == 0) s_nrm_inv = fast_rsqrt_f32(fmaxf(sq, 1e-24f));
        __syncthreads();
        float inv_n = s_nrm_inv;
        for (int r = tid; r < B; r += bdim) {
            float qv = s_qj[r] * inv_n;
            s_qj[r] = qv;
            cj[r] = qv;
        }
        __syncthreads();

        if (vec4_ok) {
            const float4* qj4 = reinterpret_cast<const float4*>(s_qj);
            for (int s2 = step + 1 + wid; s2 < B; s2 += 8) {
                float4* ck4 = reinterpret_cast<float4*>(Zb + static_cast<int64_t>(s_ord[s2]) * B);
                float dot = 0.0f;
                if (B4 <= 32) {
                    float4 c0 = (lane < B4) ? ck4[lane] : make_float4(0, 0, 0, 0);
                    float4 q0 = (lane < B4) ? qj4[lane] : make_float4(0, 0, 0, 0);
                    dot = __fmaf_rn(q0.x, c0.x, __fmaf_rn(q0.y, c0.y, __fmaf_rn(q0.z, c0.z, q0.w * c0.w)));
                    dot = warp_reduce_sum(dot);
                    if (lane < B4) {
                        c0.x = __fmaf_rn(-dot, q0.x, c0.x);
                        c0.y = __fmaf_rn(-dot, q0.y, c0.y);
                        c0.z = __fmaf_rn(-dot, q0.z, c0.z);
                        c0.w = __fmaf_rn(-dot, q0.w, c0.w);
                        ck4[lane] = c0;
                    }
                } else if (B4 <= 64) {
                    float4 c0 = ck4[lane];
                    float4 q0 = qj4[lane];
                    float4 c1 = (lane + 32 < B4) ? ck4[lane + 32] : make_float4(0, 0, 0, 0);
                    float4 q1 = (lane + 32 < B4) ? qj4[lane + 32] : make_float4(0, 0, 0, 0);
                    dot = __fmaf_rn(q0.x, c0.x, __fmaf_rn(q0.y, c0.y, __fmaf_rn(q0.z, c0.z, q0.w * c0.w)));
                    dot = __fmaf_rn(q1.x, c1.x, __fmaf_rn(q1.y, c1.y, __fmaf_rn(q1.z, c1.z, __fmaf_rn(q1.w, c1.w, dot))));
                    dot = warp_reduce_sum(dot);
                    c0.x = __fmaf_rn(-dot, q0.x, c0.x); c0.y = __fmaf_rn(-dot, q0.y, c0.y);
                    c0.z = __fmaf_rn(-dot, q0.z, c0.z); c0.w = __fmaf_rn(-dot, q0.w, c0.w);
                    ck4[lane] = c0;
                    if (lane + 32 < B4) {
                        c1.x = __fmaf_rn(-dot, q1.x, c1.x); c1.y = __fmaf_rn(-dot, q1.y, c1.y);
                        c1.z = __fmaf_rn(-dot, q1.z, c1.z); c1.w = __fmaf_rn(-dot, q1.w, c1.w);
                        ck4[lane + 32] = c1;
                    }
                } else {
                    for (int r4 = lane; r4 < B4; r4 += 32) {
                        float4 q = qj4[r4], c = ck4[r4];
                        dot = __fmaf_rn(q.x, c.x, __fmaf_rn(q.y, c.y, __fmaf_rn(q.z, c.z, __fmaf_rn(q.w, c.w, dot))));
                    }
                    dot = warp_reduce_sum(dot);
                    for (int r4 = lane; r4 < B4; r4 += 32) {
                        float4 q = qj4[r4], c = ck4[r4];
                        c.x = __fmaf_rn(-dot, q.x, c.x); c.y = __fmaf_rn(-dot, q.y, c.y);
                        c.z = __fmaf_rn(-dot, q.z, c.z); c.w = __fmaf_rn(-dot, q.w, c.w);
                        ck4[r4] = c;
                    }
                }
            }
        } else {
            for (int s2 = step + 1 + wid; s2 < B; s2 += 8) {
                float* ck = Zb + static_cast<int64_t>(s_ord[s2]) * B;
                float dot = 0.0f;
                for (int r = lane; r < B; r += 32) dot = __fmaf_rn(s_qj[r], ck[r], dot);
                dot = warp_reduce_sum(dot);
                for (int r = lane; r < B; r += 32) ck[r] = __fmaf_rn(-dot, s_qj[r], ck[r]);
            }
        }
        __syncthreads();
    }

    // 4. Sign-match against Q_old & store row-major BF16 Q_new.
    for (int step = wid; step < B; step += 8) {
        const float* cj = Zb + static_cast<int64_t>(s_ord[step]) * B;
        float dot_o = 0.0f;
        for (int r = lane; r < B; r += 32) {
            dot_o = __fmaf_rn(cj[r], __bfloat162float(Qob[static_cast<int64_t>(r) * B + step]), dot_o);
        }
        dot_o = warp_reduce_sum(dot_o);
        float sgn = (dot_o >= 0.0f) ? 1.0f : -1.0f;
        for (int r = lane; r < B; r += 32) {
            Qnb[static_cast<int64_t>(r) * B + step] = __float2bfloat16(sgn * cj[r]);
        }
    }
}
