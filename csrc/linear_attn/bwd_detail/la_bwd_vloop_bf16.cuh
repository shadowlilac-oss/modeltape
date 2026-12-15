#pragma once
// Stage B3 Phase B (BF16 HMMA path): V-tile accumulation of dQ_g, dW, dK_dec, dA, dV, and dbeta.

#include "linear_attn/common/la_chunk_io.cuh"
#include "linear_attn/bwd_detail/la_bwd_dh_dot.cuh"

template <int MODE, int DK_MAX, int BV, int NV_W, int NK_W, int NK_DW>
__device__ __forceinline__ void bwd_dqkg_vloop_bf16(
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ dO_in,
    const void* __restrict__ u_data, const uint8_t* __restrict__ u_sc,
    const void* __restrict__ v_new_data, const uint8_t* __restrict__ v_new_sc,
    const void* __restrict__ dv_new_data, const uint8_t* __restrict__ dv_new_sc,
    const void* __restrict__ beta_in,
    const uint8_t* __restrict__ h_ckpt_data, const uint8_t* __restrict__ h_ckpt_scales,
    const uint8_t* __restrict__ dh_ckpt_data, const uint8_t* __restrict__ dh_ckpt_scales,
    __nv_bfloat16* __restrict__ dv_out_bf,
    const __nv_bfloat16* s_Tbf,
    float* s_A, const float* s_beta, float* s_dbeta, float* s_dbeta_ssd,
    const float* s_G_last, float* s_dG_last,
    uint8_t* region_x,
    float (&frag_dQg)[NK_W][4], float (&frag_dW)[NK_DW][4], float (&frag_dKdec)[NK_W][4],
    int64_t t_start, int c_len, int last_r, int h_v, int H_v, int D_k, int D_v,
    int ckpt_mxfp8, int64_t ckpt_off, int64_t sc_off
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
    int ni_base = warp_c * NV_W;

    __nv_bfloat16* s_V1 = reinterpret_cast<__nv_bfloat16*>(region_x);
    __nv_bfloat16* s_V2 = s_V1 + 64 * BV;
    __nv_bfloat16* s_U  = (MODE == 2) ? s_V2 : (s_V2 + 64 * BV);
    __nv_bfloat16* s_S  = (MODE == 2) ? (s_V2 + 64 * BV) : (s_U + 64 * BV);

    for (int v_off = 0; v_off < D_v; v_off += BV) {
        load_state_ckpt<DK_MAX, BV>(
            s_S,
            h_ckpt_data + ckpt_off,
            (h_ckpt_scales != nullptr) ? (h_ckpt_scales + sc_off) : nullptr,
            D_k, D_v, v_off, ckpt_mxfp8);
        load_v_chunk_smem<BV>(dO_in, s_V2, t_start, c_len, h_v, H_v, D_v, v_off, nullptr);
        if constexpr (MODE == 2) {
            load_v_chunk_smem<BV>(v, s_V1, t_start, c_len, h_v, H_v, D_v, v_off,
                                  (beta_in != nullptr) ? s_beta : nullptr);
        } else {
            load_chunk_compact<BV>(v_new_data, v_new_sc, s_V1, t_start, c_len, h_v, H_v, D_v, v_off);
            load_chunk_compact<BV>(u_data, u_sc, s_U, t_start, c_len, h_v, H_v, D_v, v_off);
        }
        __syncthreads();

        #pragma unroll 1
        for (int k0 = 0; k0 < BV; k0 += 16) {
            uint32_t a0, a1, a2, a3;
            load_frag_A_nn<BV>(a0, a1, a2, a3, s_V2, r0, k0, lane);
            #pragma unroll
            for (int lk = 0; lk < NK_W; ++lk) {
                uint32_t b0, b1;
                load_frag_B_nt<BV>(b0, b1, s_S, (nk_base + lk) * 8, k0, lane);
                mma_m16n8k16_bf16(frag_dQg[lk][0], frag_dQg[lk][1], frag_dQg[lk][2], frag_dQg[lk][3], a0, a1, a2, a3, b0, b1);
            }
        }
        {
            int max_nb = (warp_r + 1) * 2;
            #pragma unroll 1
            for (int nb = warp_c; nb < max_nb; nb += 2) {
                int c0 = nb * 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll 1
                for (int k0 = 0; k0 < BV; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_nn<BV>(a0, a1, a2, a3, s_V2, r0, k0, lane);
                    load_frag_B_nt<BV>(b0, b1, s_V1, c0, k0, lane);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                int j0 = c0 + 2 * t4, j1 = j0 + 1;
                if (i0 >= j0 && i0 < c_len) s_A[a_idx(i0, j0)] += d0;
                if (i0 >= j1 && i0 < c_len) s_A[a_idx(i0, j1)] += d1;
                if (i1 >= j0 && i1 < c_len) s_A[a_idx(i1, j0)] += d2;
                if (i1 >= j1 && i1 < c_len) s_A[a_idx(i1, j1)] += d3;
            }
        }
        __syncthreads();

        if constexpr (MODE != 2) {
            load_chunk_compact<BV>(dv_new_data, dv_new_sc, s_V2, t_start, c_len, h_v, H_v, D_v, v_off);
            __syncthreads();
            #pragma unroll 1
            for (int k0 = 0; k0 < BV; k0 += 16) {
                uint32_t a0, a1, a2, a3;
                load_frag_A_nn<BV>(a0, a1, a2, a3, s_V2, r0, k0, lane);
                #pragma unroll
                for (int lk = 0; lk < NK_W; ++lk) {
                    uint32_t b0, b1;
                    load_frag_B_nt<BV>(b0, b1, s_S, (nk_base + lk) * 8, k0, lane);
                    mma_m16n8k16_bf16(frag_dW[lk][0], frag_dW[lk][1], frag_dW[lk][2], frag_dW[lk][3], a0, a1, a2, a3, b0, b1);
                }
            }
            __syncthreads();
        }

        load_dh_ckpt_and_dot<MODE, DK_MAX, BV>(
            s_S,
            dh_ckpt_data + ckpt_off,
            (dh_ckpt_scales != nullptr) ? (dh_ckpt_scales + sc_off) : nullptr,
            s_G_last, s_dG_last, D_k, D_v, v_off, last_r, ckpt_mxfp8);
        __syncthreads();

        #pragma unroll 1
        for (int k0 = 0; k0 < BV; k0 += 16) {
            uint32_t a0, a1, a2, a3;
            load_frag_A_nn<BV>(a0, a1, a2, a3, s_V1, r0, k0, lane);
            #pragma unroll
            for (int lk = 0; lk < NK_W; ++lk) {
                uint32_t b0, b1;
                load_frag_B_nt<BV>(b0, b1, s_S, (nk_base + lk) * 8, k0, lane);
                mma_m16n8k16_bf16(frag_dKdec[lk][0], frag_dKdec[lk][1], frag_dKdec[lk][2], frag_dKdec[lk][3], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();

        if constexpr (MODE != 2) {
            float b0_s = s_beta[i0], b1_s = s_beta[i1];
            #pragma unroll
            for (int li = 0; li < NV_W; ++li) {
                int ni = ni_base + li;
                float r0_v = 0.0f, r1_v = 0.0f, r2_v = 0.0f, r3_v = 0.0f;
                #pragma unroll 1
                for (int k0 = r0; k0 < 64; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_tn<64>(a0, a1, a2, a3, s_Tbf, r0, k0, lane);
                    load_frag_B_nn<BV>(b0, b1, s_V2, k0, ni * 8, lane);
                    mma_m16n8k16_bf16(r0_v, r1_v, r2_v, r3_v, a0, a1, a2, a3, b0, b1);
                }
                int c0 = ni * 8 + 2 * t4;
                *reinterpret_cast<uint32_t*>(s_V1 + swz_idx<BV>(i0, c0)) = (i0 < c_len) ? f32x2_to_bf16x2(r0_v, r1_v) : 0u;
                *reinterpret_cast<uint32_t*>(s_V1 + swz_idx<BV>(i1, c0)) = (i1 < c_len) ? f32x2_to_bf16x2(r2_v, r3_v) : 0u;
                *reinterpret_cast<uint32_t*>(s_S  + swz_idx<BV>(i0, c0)) = f32x2_to_bf16x2(r0_v * b0_s, r1_v * b0_s);
                *reinterpret_cast<uint32_t*>(s_S  + swz_idx<BV>(i1, c0)) = f32x2_to_bf16x2(r2_v * b1_s, r3_v * b1_s);
            }
            __syncthreads();
            load_v_chunk_smem<BV>(v, s_V2, t_start, c_len, h_v, H_v, D_v, v_off, nullptr);
            if (dv_out_bf != nullptr) {
                store_v_chunk_gmem<BV>(s_S, dv_out_bf, t_start, c_len, h_v, H_v, D_v, v_off);
            }
            __syncthreads();

            for (int rr = wid * 8; rr < wid * 8 + 8; ++rr) {
                if (rr < c_len) {
                    float p = 0.0f;
                    #pragma unroll
                    for (int vc = lane; vc < BV; vc += 32) {
                        if (v_off + vc < D_v) {
                            p = __fmaf_rn(__bfloat162float(s_V1[swz_idx<BV>(rr, vc)]),
                                          __bfloat162float(s_V2[swz_idx<BV>(rr, vc)]), p);
                        }
                    }
                    p = warp_reduce_sum(p);
                    if (lane == 0) s_dbeta[rr] += p;
                }
            }
            int max_nb = (warp_r + 1) * 2;
            #pragma unroll 1
            for (int nb = warp_c; nb < max_nb; nb += 2) {
                int c0 = nb * 8;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll 1
                for (int k0 = 0; k0 < BV; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_nn<BV>(a0, a1, a2, a3, s_V1, r0, k0, lane);
                    load_frag_B_nt<BV>(b0, b1, s_U, c0, k0, lane);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                int j0 = c0 + 2 * t4, j1 = j0 + 1;
                if (i0 > j0 && i0 < c_len) s_A[a_idx(j0, i0)] -= d0;
                if (i0 > j1 && i0 < c_len) s_A[a_idx(j1, i0)] -= d1;
                if (i1 > j0 && i1 < c_len) s_A[a_idx(j0, i1)] -= d2;
                if (i1 > j1 && i1 < c_len) s_A[a_idx(j1, i1)] -= d3;
            }
        } else if (beta_in != nullptr) {
            load_v_chunk_smem<BV>(reinterpret_cast<const __nv_bfloat16*>(dv_new_data), s_V1, t_start, c_len, h_v, H_v, D_v, v_off, nullptr);
            load_v_chunk_smem<BV>(v, s_V2, t_start, c_len, h_v, H_v, D_v, v_off, nullptr);
            __syncthreads();
            for (int rr = wid * 8; rr < wid * 8 + 8; ++rr) {
                if (rr < c_len) {
                    float br = s_beta[rr];
                    float p = 0.0f;
                    #pragma unroll
                    for (int vc = lane; vc < BV; vc += 32) {
                        if (v_off + vc < D_v) {
                            int si = swz_idx<BV>(rr, vc);
                            float dve = __bfloat162float(s_V1[si]);
                            p = __fmaf_rn(dve, __bfloat162float(s_V2[si]), p);
                            s_V1[si] = __float2bfloat16(dve * br);
                        }
                    }
                    p = warp_reduce_sum(p);
                    if (lane == 0) s_dbeta_ssd[rr] += p;
                }
            }
            __syncthreads();
            if (dv_out_bf != nullptr) {
                store_v_chunk_gmem<BV>(s_V1, dv_out_bf, t_start, c_len, h_v, H_v, D_v, v_off);
            }
        }
        __syncthreads();
    }
}
