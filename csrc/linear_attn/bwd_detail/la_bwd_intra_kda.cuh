#pragma once
// Stage B3 Phase C2 (KDA MODE=1): sub-block-16 zero-overflow intra-chunk backward accumulation.

#include "linear_attn/common/la_types.cuh"

template <int DK_MAX, int NK_W, int NK_DW>
__device__ __forceinline__ void bwd_dqkg_intra_kda(
    const __nv_bfloat16* s_W,
    const __nv_bfloat16* s_K,
    __nv_bfloat16* s_Tbf,
    const float* s_A,
    const float* s_G_c,
    const float* s_beta,
    float* s_dbeta,
    float (&frag_dQg)[NK_W][4], float (&frag_dW)[NK_DW][4], float (&frag_dKdec)[NK_W][4],
    int c_len, int D_k, float scale
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t4 = lane & 3;
    int warp_r = wid >> 1;
    int warp_c = wid & 1;
    int r0 = warp_r * 16;
    int i0 = r0 + grp, i1 = r0 + grp + 8;
    int nk_base = warp_c * NK_W;

    __nv_bfloat16* s_blk0  = s_Tbf;
    __nv_bfloat16* s_strip = s_Tbf + 768;
    float dbL0 = 0.0f, dbL1 = 0.0f;
    float b0_s = s_beta[i0], b1_s = s_beta[i1];

    #pragma unroll 1
    for (int bj = 0; bj < 3; ++bj) {
        int cb = bj * 16;
        int cb_end = cb + 15;
        if (cb + 16 >= c_len) break;
        int n_hi = 3 - bj;
        for (int idx = tid; idx < 16 * DK_MAX; idx += 256) {
            int c = idx / DK_MAX, d = idx - c * DK_MAX;
            int gj = cb + c;
            float val = (d < D_k)
                ? (__bfloat162float(s_K[swz_idx<DK_MAX>(gj, d)]) * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(cb_end, d)] - s_G_c[kda_g_idx<DK_MAX>(gj, d)]))
                : 0.0f;
            s_strip[swz_idx<DK_MAX>(c, d)] = __float2bfloat16(val);
        }
        for (int idx = tid; idx < n_hi * 256; idx += 256) {
            int slot = idx >> 8;
            int rem  = idx & 255;
            int r = rem >> 4, c = rem & 15;
            int rb = (bj + 1 + slot) * 16;
            s_blk0[slot * 256 + swz_idx<16>(r, c)] = __float2bfloat16(s_A[a_idx(rb + r, cb + c)]);
        }
        __syncthreads();
        if (warp_r > bj && r0 < c_len) {
            int slot = warp_r - (bj + 1);
            uint32_t a0, a1, a2, a3;
            load_frag_A_nn<16>(a0, a1, a2, a3, s_blk0 + slot * 256, 0, 0, lane);
            #pragma unroll
            for (int lk = 0; lk < NK_W; ++lk) {
                int nk = nk_base + lk;
                int d0_c = nk * 8 + 2 * t4, d1_c = d0_c + 1;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                uint32_t b0, b1;
                load_frag_B_nn<DK_MAX>(b0, b1, s_strip, 0, nk * 8, lane);
                mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                float g_e0 = s_G_c[kda_g_idx<DK_MAX>(cb_end, d0_c)], g_e1 = s_G_c[kda_g_idx<DK_MAX>(cb_end, d1_c)];
                frag_dQg[lk][0] += scale * t0 * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(i0, d0_c)] - g_e0);
                frag_dQg[lk][1] += scale * t1 * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(i0, d1_c)] - g_e1);
                frag_dQg[lk][2] += scale * t2 * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(i1, d0_c)] - g_e0);
                frag_dQg[lk][3] += scale * t3 * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(i1, d1_c)] - g_e1);
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_hi * 256; idx += 256) {
            int slot = idx >> 8;
            int rem  = idx & 255;
            int r = rem >> 4, c = rem & 15;
            int rb = (bj + 1 + slot) * 16;
            s_blk0[slot * 256 + swz_idx<16>(r, c)] = __float2bfloat16(s_A[a_idx(cb + c, rb + r)]);
        }
        __syncthreads();
        if (warp_r > bj && r0 < c_len) {
            int slot = warp_r - (bj + 1);
            uint32_t a0, a1, a2, a3;
            load_frag_A_nn<16>(a0, a1, a2, a3, s_blk0 + slot * 256, 0, 0, lane);
            #pragma unroll
            for (int lk = 0; lk < NK_W; ++lk) {
                int nk = nk_base + lk;
                int d0_c = nk * 8 + 2 * t4, d1_c = d0_c + 1;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                uint32_t b0, b1;
                load_frag_B_nn<DK_MAX>(b0, b1, s_strip, 0, nk * 8, lane);
                mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                float g_e0 = s_G_c[kda_g_idx<DK_MAX>(cb_end, d0_c)], g_e1 = s_G_c[kda_g_idx<DK_MAX>(cb_end, d1_c)];
                float ml0 = t0 * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(i0, d0_c)] - g_e0);
                float ml1 = t1 * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(i0, d1_c)] - g_e1);
                float ml2 = t2 * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(i1, d0_c)] - g_e0);
                float ml3 = t3 * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(i1, d1_c)] - g_e1);
                frag_dW[lk][0] += b0_s * ml0; frag_dW[lk][1] += b0_s * ml1;
                frag_dW[lk][2] += b1_s * ml2; frag_dW[lk][3] += b1_s * ml3;
                if (d0_c < D_k) {
                    float k01 = (d1_c < D_k) ? __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d1_c)]) : 0.0f;
                    float k11 = (d1_c < D_k) ? __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d1_c)]) : 0.0f;
                    dbL0 = __fmaf_rn(ml0, __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d0_c)]), __fmaf_rn(ml1, k01, dbL0));
                    dbL1 = __fmaf_rn(ml2, __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d0_c)]), __fmaf_rn(ml3, k11, dbL1));
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll 1
    for (int bi = 1; bi < 4; ++bi) {
        int rb = bi * 16;
        if (rb >= c_len) break;
        for (int idx = tid; idx < 16 * DK_MAX; idx += 256) {
            int r = idx / DK_MAX, d = idx - r * DK_MAX;
            int gi = rb + r;
            float val = (gi < c_len && d < D_k)
                ? (__bfloat162float(s_W[swz_idx<DK_MAX>(gi, d)]) * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(gi, d)] - s_G_c[kda_g_idx<DK_MAX>(rb, d)]))
                : 0.0f;
            s_strip[swz_idx<DK_MAX>(r, d)] = __float2bfloat16(val);
        }
        for (int idx = tid; idx < bi * 256; idx += 256) {
            int bj  = idx >> 8;
            int rem = idx & 255;
            int c = rem >> 4, r = rem & 15;
            s_blk0[bj * 256 + swz_idx<16>(c, r)] = __float2bfloat16(s_A[a_idx(rb + r, bj * 16 + c)]);
        }
        __syncthreads();
        if (warp_r < bi) {
            uint32_t a0, a1, a2, a3;
            load_frag_A_nn<16>(a0, a1, a2, a3, s_blk0 + warp_r * 256, 0, 0, lane);
            #pragma unroll
            for (int lk = 0; lk < NK_W; ++lk) {
                int nk = nk_base + lk;
                int d0_c = nk * 8 + 2 * t4, d1_c = d0_c + 1;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                uint32_t b0, b1;
                load_frag_B_nn<DK_MAX>(b0, b1, s_strip, 0, nk * 8, lane);
                mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                float g_r0 = s_G_c[kda_g_idx<DK_MAX>(rb, d0_c)], g_r1 = s_G_c[kda_g_idx<DK_MAX>(rb, d1_c)];
                frag_dKdec[lk][0] += scale * t0 * fast_ex2_f32(g_r0 - s_G_c[kda_g_idx<DK_MAX>(i0, d0_c)]);
                frag_dKdec[lk][1] += scale * t1 * fast_ex2_f32(g_r1 - s_G_c[kda_g_idx<DK_MAX>(i0, d1_c)]);
                frag_dKdec[lk][2] += scale * t2 * fast_ex2_f32(g_r0 - s_G_c[kda_g_idx<DK_MAX>(i1, d0_c)]);
                frag_dKdec[lk][3] += scale * t3 * fast_ex2_f32(g_r1 - s_G_c[kda_g_idx<DK_MAX>(i1, d1_c)]);
            }
        }
        __syncthreads();

        for (int idx = tid; idx < 16 * DK_MAX; idx += 256) {
            int r = idx / DK_MAX, d = idx - r * DK_MAX;
            int gi = rb + r;
            float val = (gi < c_len && d < D_k)
                ? (__bfloat162float(s_K[swz_idx<DK_MAX>(gi, d)]) * fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(gi, d)] - s_G_c[kda_g_idx<DK_MAX>(rb, d)]))
                : 0.0f;
            s_strip[swz_idx<DK_MAX>(r, d)] = __float2bfloat16(val);
        }
        for (int idx = tid; idx < bi * 256; idx += 256) {
            int bj  = idx >> 8;
            int rem = idx & 255;
            int c = rem >> 4, r = rem & 15;
            s_blk0[bj * 256 + swz_idx<16>(c, r)] = __float2bfloat16(s_beta[rb + r] * s_A[a_idx(bj * 16 + c, rb + r)]);
        }
        __syncthreads();
        if (warp_r < bi) {
            uint32_t a0, a1, a2, a3;
            load_frag_A_nn<16>(a0, a1, a2, a3, s_blk0 + warp_r * 256, 0, 0, lane);
            #pragma unroll
            for (int lk = 0; lk < NK_W; ++lk) {
                int nk = nk_base + lk;
                int d0_c = nk * 8 + 2 * t4, d1_c = d0_c + 1;
                float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
                uint32_t b0, b1;
                load_frag_B_nn<DK_MAX>(b0, b1, s_strip, 0, nk * 8, lane);
                mma_m16n8k16_bf16(t0, t1, t2, t3, a0, a1, a2, a3, b0, b1);
                float g_r0 = s_G_c[kda_g_idx<DK_MAX>(rb, d0_c)], g_r1 = s_G_c[kda_g_idx<DK_MAX>(rb, d1_c)];
                frag_dKdec[lk][0] += t0 * fast_ex2_f32(g_r0 - s_G_c[kda_g_idx<DK_MAX>(i0, d0_c)]);
                frag_dKdec[lk][1] += t1 * fast_ex2_f32(g_r1 - s_G_c[kda_g_idx<DK_MAX>(i0, d1_c)]);
                frag_dKdec[lk][2] += t2 * fast_ex2_f32(g_r0 - s_G_c[kda_g_idx<DK_MAX>(i1, d0_c)]);
                frag_dKdec[lk][3] += t3 * fast_ex2_f32(g_r1 - s_G_c[kda_g_idx<DK_MAX>(i1, d1_c)]);
            }
        }
        __syncthreads();
    }

    int blk_end = min(c_len, r0 + 16);
    #pragma unroll
    for (int lk = 0; lk < NK_W; ++lk) {
        int nk = nk_base + lk;
        int cols[2] = {nk * 8 + 2 * t4, nk * 8 + 2 * t4 + 1};
        #pragma unroll
        for (int ci = 0; ci < 2; ++ci) {
            int d = cols[ci];
            if (d >= D_k) continue;
            if (i0 < c_len) {
                float gi = s_G_c[kda_g_idx<DK_MAX>(i0, d)];
                float dq_a = 0.0f, ml_a = 0.0f, dkn_a = 0.0f;
                for (int j = r0; j <= i0; ++j) {
                    float ej = fast_ex2_f32(gi - s_G_c[kda_g_idx<DK_MAX>(j, d)]);
                    float kj = __bfloat162float(s_K[swz_idx<DK_MAX>(j, d)]) * ej;
                    dq_a = __fmaf_rn(s_A[a_idx(i0, j)], kj, dq_a);
                    if (j < i0) ml_a = __fmaf_rn(s_A[a_idx(j, i0)], kj, ml_a);
                }
                for (int ii = i0; ii < blk_end; ++ii) {
                    float eii = fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(ii, d)] - gi);
                    float qii = __bfloat162float(s_W[swz_idx<DK_MAX>(ii, d)]) * eii;
                    dkn_a = __fmaf_rn(scale * s_A[a_idx(ii, i0)], qii, dkn_a);
                    if (ii > i0) {
                        float kii = __bfloat162float(s_K[swz_idx<DK_MAX>(ii, d)]) * eii;
                        dkn_a = __fmaf_rn(s_beta[ii] * s_A[a_idx(i0, ii)], kii, dkn_a);
                    }
                }
                frag_dQg[lk][ci]   += scale * dq_a;
                frag_dW[lk][ci]    += b0_s * ml_a;
                frag_dKdec[lk][ci] += dkn_a;
                dbL0 = __fmaf_rn(ml_a, __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d)]), dbL0);
            }
            if (i1 < c_len) {
                float gi = s_G_c[kda_g_idx<DK_MAX>(i1, d)];
                float dq_a = 0.0f, ml_a = 0.0f, dkn_a = 0.0f;
                for (int j = r0; j <= i1; ++j) {
                    float ej = fast_ex2_f32(gi - s_G_c[kda_g_idx<DK_MAX>(j, d)]);
                    float kj = __bfloat162float(s_K[swz_idx<DK_MAX>(j, d)]) * ej;
                    dq_a = __fmaf_rn(s_A[a_idx(i1, j)], kj, dq_a);
                    if (j < i1) ml_a = __fmaf_rn(s_A[a_idx(j, i1)], kj, ml_a);
                }
                for (int ii = i1; ii < blk_end; ++ii) {
                    float eii = fast_ex2_f32(s_G_c[kda_g_idx<DK_MAX>(ii, d)] - gi);
                    float qii = __bfloat162float(s_W[swz_idx<DK_MAX>(ii, d)]) * eii;
                    dkn_a = __fmaf_rn(scale * s_A[a_idx(ii, i1)], qii, dkn_a);
                    if (ii > i1) {
                        float kii = __bfloat162float(s_K[swz_idx<DK_MAX>(ii, d)]) * eii;
                        dkn_a = __fmaf_rn(s_beta[ii] * s_A[a_idx(i1, ii)], kii, dkn_a);
                    }
                }
                frag_dQg[lk][2 + ci]   += scale * dq_a;
                frag_dW[lk][2 + ci]    += b1_s * ml_a;
                frag_dKdec[lk][2 + ci] += dkn_a;
                dbL1 = __fmaf_rn(ml_a, __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d)]), dbL1);
            }
        }
    }
    dbL0 = quad_reduce_sum(dbL0);
    dbL1 = quad_reduce_sum(dbL1);
    if (t4 == 0) {
        if (i0 < c_len) atomicAdd(&s_dbeta[i0], dbL0);
        if (i1 < c_len) atomicAdd(&s_dbeta[i1], dbL1);
    }
}
