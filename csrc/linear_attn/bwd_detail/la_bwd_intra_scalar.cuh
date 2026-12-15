#pragma once
// Stage B3 Phase C1 (dK_b = T^T @ -dW, dL -= StrictTril(dK_b @ W^T)) and
// Phase C2 scalar-gate intra-chunk backward accumulation (GDN MODE=0 & SSD MODE=2).

#include "linear_attn/common/la_types.cuh"

template <int DK_MAX, int NK_W, int NK_DW>
__device__ __forceinline__ void bwd_dqkg_phase_c1(
    const __nv_bfloat16* s_W,
    const __nv_bfloat16* s_Tbf,
    float* s_A,
    uint8_t* region_x,
    float (&frag_dW)[NK_DW][4],
    int c_len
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

    __nv_bfloat16* s_C1 = reinterpret_cast<__nv_bfloat16*>(region_x);
    #pragma unroll 1
    for (int kh = 0; kh < DK_MAX; kh += 64) {
        int nk0 = kh >> 3;
        #pragma unroll
        for (int lk = 0; lk < NK_W; ++lk) {
            int j = (nk_base + lk) - nk0;
            if (j >= 0 && j < 8) {
                int c0 = j * 8 + 2 * t4;
                *reinterpret_cast<uint32_t*>(s_C1 + swz_idx<64>(i0, c0)) = f32x2_to_bf16x2(-frag_dW[lk][0], -frag_dW[lk][1]);
                *reinterpret_cast<uint32_t*>(s_C1 + swz_idx<64>(i1, c0)) = f32x2_to_bf16x2(-frag_dW[lk][2], -frag_dW[lk][3]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int lk = 0; lk < NK_W; ++lk) {
            int j = (nk_base + lk) - nk0;
            if (j >= 0 && j < 8) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll 1
                for (int k0 = r0; k0 < 64; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_tn<64>(a0, a1, a2, a3, s_Tbf, r0, k0, lane);
                    load_frag_B_nn<64>(b0, b1, s_C1, k0, j * 8, lane);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                frag_dW[lk][0] = d0; frag_dW[lk][1] = d1;
                frag_dW[lk][2] = d2; frag_dW[lk][3] = d3;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int lk = 0; lk < NK_W; ++lk) {
            int j = (nk_base + lk) - nk0;
            if (j >= 0 && j < 8) {
                int c0 = j * 8 + 2 * t4;
                *reinterpret_cast<uint32_t*>(s_C1 + swz_idx<64>(i0, c0)) = f32x2_to_bf16x2(frag_dW[lk][0], frag_dW[lk][1]);
                *reinterpret_cast<uint32_t*>(s_C1 + swz_idx<64>(i1, c0)) = f32x2_to_bf16x2(frag_dW[lk][2], frag_dW[lk][3]);
            }
        }
        __syncthreads();
        int max_nb = (warp_r + 1) * 2;
        #pragma unroll 1
        for (int nb = warp_c; nb < max_nb; nb += 2) {
            int c0 = nb * 8;
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll 1
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                load_frag_A_nn<64>(a0, a1, a2, a3, s_C1, r0, k0, lane);
                load_frag_B_nt<DK_MAX>(b0, b1, s_W, c0, kh + k0, lane);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int j0 = c0 + 2 * t4, j1 = j0 + 1;
            if (i0 > j0 && i0 < c_len) s_A[a_idx(j0, i0)] -= d0;
            if (i0 > j1 && i0 < c_len) s_A[a_idx(j1, i0)] -= d1;
            if (i1 > j0 && i1 < c_len) s_A[a_idx(j0, i1)] -= d2;
            if (i1 > j1 && i1 < c_len) s_A[a_idx(j1, i1)] -= d3;
        }
        __syncthreads();
    }
}

template <int MODE, int DK_MAX, int NK_W, int NK_DW>
__device__ __forceinline__ void bwd_dqkg_intra_scalar(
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

    if constexpr (MODE == 2 && DK_MAX <= 128) {
        uint32_t tmp_bf[8];
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx0 = tid + (it * 2 + 0) * 256;
            int idx1 = tid + (it * 2 + 1) * 256;
            int r0_a = idx0 >> 6, c0_a = idx0 & 63;
            int r1_a = idx1 >> 6, c1_a = idx1 & 63;
            float v0 = (r0_a >= c0_a && r0_a < c_len) ? (scale * s_A[a_idx(r0_a, c0_a)] * fast_ex2_f32(s_G_c[r0_a] - s_G_c[c0_a])) : 0.0f;
            float v1 = (r1_a >= c1_a && r1_a < c_len) ? (scale * s_A[a_idx(r1_a, c1_a)] * fast_ex2_f32(s_G_c[r1_a] - s_G_c[c1_a])) : 0.0f;
            tmp_bf[it] = f32x2_to_bf16x2(v0, v1);
        }
        __syncthreads();
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            int idx0 = tid + (it * 2 + 0) * 256;
            int idx1 = tid + (it * 2 + 1) * 256;
            int r0_a = idx0 >> 6, c0_a = idx0 & 63;
            int r1_a = idx1 >> 6, c1_a = idx1 & 63;
            s_Tbf[swz_idx<64>(r0_a, c0_a)] = __ushort_as_bfloat16((uint16_t)(tmp_bf[it] & 0xffffu));
            s_Tbf[swz_idx<64>(r1_a, c1_a)] = __ushort_as_bfloat16((uint16_t)(tmp_bf[it] >> 16));
        }
    } else {
        for (int idx = tid; idx < 4096; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            float val = (r >= c && r < c_len) ? (scale * s_A[a_idx(r, c)] * fast_ex2_f32(s_G_c[r] - s_G_c[c])) : 0.0f;
            s_Tbf[swz_idx<64>(r, c)] = __float2bfloat16(val);
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int k0 = 0; k0 <= r0; k0 += 16) {
        uint32_t a0, a1, a2, a3;
        load_frag_A_nn<64>(a0, a1, a2, a3, s_Tbf, r0, k0, lane);
        #pragma unroll
        for (int lk = 0; lk < NK_W; ++lk) {
            uint32_t b0, b1;
            load_frag_B_nn<DK_MAX>(b0, b1, s_K, k0, (nk_base + lk) * 8, lane);
            mma_m16n8k16_bf16(frag_dQg[lk][0], frag_dQg[lk][1], frag_dQg[lk][2], frag_dQg[lk][3], a0, a1, a2, a3, b0, b1);
        }
    }
    #pragma unroll 1
    for (int k0 = r0; k0 < 64; k0 += 16) {
        uint32_t a0, a1, a2, a3;
        load_frag_A_tn<64>(a0, a1, a2, a3, s_Tbf, r0, k0, lane);
        #pragma unroll
        for (int lk = 0; lk < NK_W; ++lk) {
            uint32_t b0, b1;
            load_frag_B_nn<DK_MAX>(b0, b1, s_W, k0, (nk_base + lk) * 8, lane);
            mma_m16n8k16_bf16(frag_dKdec[lk][0], frag_dKdec[lk][1], frag_dKdec[lk][2], frag_dKdec[lk][3], a0, a1, a2, a3, b0, b1);
        }
    }
    __syncthreads();

    if constexpr (MODE == 0) {
        for (int idx = tid; idx < 4096; idx += 256) {
            int r = idx >> 6, c = idx & 63;
            float val = (r > c && r < c_len) ? (s_A[a_idx(c, r)] * fast_ex2_f32(s_G_c[r] - s_G_c[c])) : 0.0f;
            s_Tbf[swz_idx<64>(r, c)] = __float2bfloat16(val);
        }
        __syncthreads();
        float dbL0 = 0.0f, dbL1 = 0.0f;
        float b0_s = s_beta[i0], b1_s = s_beta[i1];
        #pragma unroll
        for (int lk = 0; lk < NK_W; ++lk) {
            int nk = nk_base + lk;
            float ml0 = 0.0f, ml1 = 0.0f, ml2 = 0.0f, ml3 = 0.0f;
            #pragma unroll 1
            for (int k0 = 0; k0 <= r0; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                load_frag_A_nn<64>(a0, a1, a2, a3, s_Tbf, r0, k0, lane);
                load_frag_B_nn<DK_MAX>(b0, b1, s_K, k0, nk * 8, lane);
                mma_m16n8k16_bf16(ml0, ml1, ml2, ml3, a0, a1, a2, a3, b0, b1);
            }
            frag_dW[lk][0] += b0_s * ml0; frag_dW[lk][1] += b0_s * ml1;
            frag_dW[lk][2] += b1_s * ml2; frag_dW[lk][3] += b1_s * ml3;
            int d0_c = nk * 8 + 2 * t4, d1_c = d0_c + 1;
            if (d0_c < D_k) {
                float k00 = __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d0_c)]);
                float k01 = __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d1_c)]);
                float k10 = __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d0_c)]);
                float k11 = __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d1_c)]);
                dbL0 = __fmaf_rn(ml0, k00, __fmaf_rn(ml1, k01, dbL0));
                dbL1 = __fmaf_rn(ml2, k10, __fmaf_rn(ml3, k11, dbL1));
            }
        }
        dbL0 = quad_reduce_sum(dbL0);
        dbL1 = quad_reduce_sum(dbL1);
        if (t4 == 0) {
            if (i0 < c_len) atomicAdd(&s_dbeta[i0], dbL0);
            if (i1 < c_len) atomicAdd(&s_dbeta[i1], dbL1);
        }
        __syncthreads();
        for (int idx = tid; idx < 2048; idx += 256) {
            int r = idx >> 5, c = (idx & 31) * 2;
            float br = s_beta[r];
            uint32_t* p = reinterpret_cast<uint32_t*>(s_Tbf + swz_idx<64>(r, c));
            float a0, a1;
            bf16x2_to_f32x2(*p, a0, a1);
            *p = f32x2_to_bf16x2(a0 * br, a1 * br);
        }
        __syncthreads();
        #pragma unroll 1
        for (int k0 = r0; k0 < 64; k0 += 16) {
            uint32_t a0, a1, a2, a3;
            load_frag_A_tn<64>(a0, a1, a2, a3, s_Tbf, r0, k0, lane);
            #pragma unroll
            for (int lk = 0; lk < NK_W; ++lk) {
                uint32_t b0, b1;
                load_frag_B_nn<DK_MAX>(b0, b1, s_K, k0, (nk_base + lk) * 8, lane);
                mma_m16n8k16_bf16(frag_dKdec[lk][0], frag_dKdec[lk][1], frag_dKdec[lk][2], frag_dKdec[lk][3], a0, a1, a2, a3, b0, b1);
            }
        }
    }
}
