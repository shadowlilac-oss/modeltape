#pragma once
// Shared SM121A causal 64x64 Q @ K^T * exp2(G_i - G_j) builder (OMMA.SF / QMMA.SF / HMMA)
// used by both F3 (fwd_output.cu) and B1 (bwd_prep.cu) for scalar-gate GDN & SSD modes.

#include "linear_attn/common/la_quant_tiles.cuh"

template <int DK_MAX>
__device__ __forceinline__ void compute_causal_qk_tc(
    const __nv_bfloat16* s_Q,
    const __nv_bfloat16* s_K,
    const float* s_G,
    __nv_bfloat16* s_out_bf,
    uint8_t* reg_scratch,
    int c_len, int D_k, int prec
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
    int max_nb = (warp_r + 1) * 2;

    if (prec == 2) {
        constexpr int KB_FP4 = DK_MAX >> 1;
        constexpr int N_SC32 = DK_MAX >> 6;
        uint8_t* s_Q4  = reg_scratch + 64 * DK_MAX * 2;
        uint8_t* s_K4  = reinterpret_cast<uint8_t*>(s_out_bf);
        uint8_t* s_Qsc = s_Q4 + 64 * KB_FP4;
        uint8_t* s_Ksc = s_Qsc + 64 * (DK_MAX >> 4);
        quant_bf16_smem_to_nvfp4<64, DK_MAX>(s_Q, s_Q4, s_Qsc, D_k);
        quant_bf16_smem_to_nvfp4<64, DK_MAX>(s_K, s_K4, s_Ksc, D_k);
        __syncthreads();
        {
            u32x4* dst4 = reinterpret_cast<u32x4*>(reg_scratch);
            const u32x4* src4 = reinterpret_cast<const u32x4*>(s_K4);
            constexpr int N_U4 = (64 * KB_FP4) >> 4;
            for (int idx = tid; idx < N_U4; idx += 256) dst4[idx] = src4[idx];
        }
        s_K4 = reg_scratch;
        __syncthreads();
        const uint32_t* qsc32 = reinterpret_cast<const uint32_t*>(s_Qsc);
        const uint32_t* ksc32 = reinterpret_cast<const uint32_t*>(s_Ksc);
        for (int nb = warp_c; nb < 8; nb += 2) {
            int c0 = nb * 8;
            if (nb < max_nb) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < N_SC32; ++ks) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_fp8_nn<KB_FP4>(a0, a1, a2, a3, s_Q4, r0, ks * 32, lane);
                    load_frag_B_fp8_nt<KB_FP4>(b0, b1, s_K4, c0, ks * 32, lane);
                    uint32_t sfa = (t4 < 2) ? qsc32[(r0 + grp + t4 * 8) * N_SC32 + ks] : 0u;
                    uint32_t sfb = (t4 == 0) ? ksc32[(c0 + grp) * N_SC32 + ks] : 0u;
                    omma_sf_16864(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
                int j0 = c0 + 2 * t4, j1 = j0 + 1;
                float gi0 = s_G[i0], gi1 = s_G[i1], gj0 = s_G[j0], gj1 = s_G[j1];
                float v0 = (i0 >= j0 && i0 < c_len) ? (d0 * fast_ex2_f32(gi0 - gj0)) : 0.0f;
                float v1 = (i0 >= j1 && i0 < c_len) ? (d1 * fast_ex2_f32(gi0 - gj1)) : 0.0f;
                float v2 = (i1 >= j0 && i1 < c_len) ? (d2 * fast_ex2_f32(gi1 - gj0)) : 0.0f;
                float v3 = (i1 >= j1 && i1 < c_len) ? (d3 * fast_ex2_f32(gi1 - gj1)) : 0.0f;
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i0, j0)) = f32x2_to_bf16x2(v0, v1);
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i1, j0)) = f32x2_to_bf16x2(v2, v3);
            } else {
                int j0 = c0 + 2 * t4;
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i0, j0)) = 0u;
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i1, j0)) = 0u;
            }
        }
    } else if (prec == 1 && DK_MAX <= 128) {
        constexpr int N_BLK32 = DK_MAX >> 5;
        uint8_t* s_Qf  = reg_scratch + 64 * DK_MAX * 2;
        uint8_t* s_Kf  = reinterpret_cast<uint8_t*>(s_out_bf);
        uint8_t* s_Qsc = s_Qf + 64 * DK_MAX;
        uint8_t* s_Ksc = s_Qsc + 64 * N_BLK32;
        quant_bf16_smem_to_fp8<64, DK_MAX>(s_Q, s_Qf, s_Qsc, D_k);
        quant_bf16_smem_to_fp8<64, DK_MAX>(s_K, s_Kf, s_Ksc, D_k);
        __syncthreads();
        {
            u32x4* dst4 = reinterpret_cast<u32x4*>(reg_scratch);
            const u32x4* src4 = reinterpret_cast<const u32x4*>(s_Kf);
            constexpr int N_U4 = (64 * DK_MAX) >> 4;
            for (int idx = tid; idx < N_U4; idx += 256) dst4[idx] = src4[idx];
        }
        s_Kf = reg_scratch;
        __syncthreads();
        for (int nb = warp_c; nb < 8; nb += 2) {
            int c0 = nb * 8;
            if (nb < max_nb) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < N_BLK32; ++ks) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_fp8_nn<DK_MAX>(a0, a1, a2, a3, s_Qf, r0, ks * 32, lane);
                    load_frag_B_fp8_nt<DK_MAX>(b0, b1, s_Kf, c0, ks * 32, lane);
                    uint32_t sfa = (t4 < 2) ? (uint32_t)s_Qsc[(r0 + grp + t4 * 8) * N_BLK32 + ks] : 0u;
                    uint32_t sfb = (t4 == 0) ? (uint32_t)s_Ksc[(c0 + grp) * N_BLK32 + ks] : 0u;
                    qmma_sf_16832(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
                int j0 = c0 + 2 * t4, j1 = j0 + 1;
                float gi0 = s_G[i0], gi1 = s_G[i1], gj0 = s_G[j0], gj1 = s_G[j1];
                float v0 = (i0 >= j0 && i0 < c_len) ? (d0 * fast_ex2_f32(gi0 - gj0)) : 0.0f;
                float v1 = (i0 >= j1 && i0 < c_len) ? (d1 * fast_ex2_f32(gi0 - gj1)) : 0.0f;
                float v2 = (i1 >= j0 && i1 < c_len) ? (d2 * fast_ex2_f32(gi1 - gj0)) : 0.0f;
                float v3 = (i1 >= j1 && i1 < c_len) ? (d3 * fast_ex2_f32(gi1 - gj1)) : 0.0f;
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i0, j0)) = f32x2_to_bf16x2(v0, v1);
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i1, j0)) = f32x2_to_bf16x2(v2, v3);
            } else {
                int j0 = c0 + 2 * t4;
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i0, j0)) = 0u;
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i1, j0)) = 0u;
            }
        }
    } else {
        for (int nb = warp_c; nb < 8; nb += 2) {
            int c0 = nb * 8;
            if (nb < max_nb) {
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (int k0 = 0; k0 < DK_MAX; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_nn<DK_MAX>(a0, a1, a2, a3, s_Q, r0, k0, lane);
                    load_frag_B_nt<DK_MAX>(b0, b1, s_K, c0, k0, lane);
                    mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                }
                int j0 = c0 + 2 * t4, j1 = j0 + 1;
                float gi0 = s_G[i0], gi1 = s_G[i1], gj0 = s_G[j0], gj1 = s_G[j1];
                float v0 = (i0 >= j0 && i0 < c_len) ? (d0 * fast_ex2_f32(gi0 - gj0)) : 0.0f;
                float v1 = (i0 >= j1 && i0 < c_len) ? (d1 * fast_ex2_f32(gi0 - gj1)) : 0.0f;
                float v2 = (i1 >= j0 && i1 < c_len) ? (d2 * fast_ex2_f32(gi1 - gj0)) : 0.0f;
                float v3 = (i1 >= j1 && i1 < c_len) ? (d3 * fast_ex2_f32(gi1 - gj1)) : 0.0f;
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i0, j0)) = f32x2_to_bf16x2(v0, v1);
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i1, j0)) = f32x2_to_bf16x2(v2, v3);
            } else {
                int j0 = c0 + 2 * t4;
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i0, j0)) = 0u;
                *reinterpret_cast<uint32_t*>(s_out_bf + swz_idx<64>(i1, j0)) = 0u;
            }
        }
    }
    __syncthreads();
}
