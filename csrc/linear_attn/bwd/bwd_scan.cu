 // SM121A (Blackwell GB10) Stage B2: Ultra-Lean 3-HMMA Backward State Scan (dS + dV_new + dh_ckpt).
 // Maintains FP32 register-resident reverse state dS, stores BF16 / OCP-MXFP8 dh checkpoints,
 // computes dV_new = dV_intra + K_dec @ dS, and supports both serial and 2-level segment scans.

#include "linear_attn/common/la_types.cuh"
#include "linear_attn/common/la_chunk_io.cuh"
#include "linear_attn/common/la_qk_gate_io.cuh"

template <int MODE, int DK_MAX, int BV>
__device__ __forceinline__ void chunk_bwd_dhu_scan_impl(
    const void* __restrict__ q_or_qg_data, const uint8_t* __restrict__ q_g_sc,
    const void* __restrict__ k_or_kdec_data, const uint8_t* __restrict__ k_dec_sc,
    const void* __restrict__ w_data, const uint8_t* __restrict__ w_sc,
    const __nv_bfloat16* __restrict__ dO_in,
    const void* __restrict__ dvi_data, const uint8_t* __restrict__ dvi_sc,
    const void* __restrict__ g_or_glast,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ q_rstd_in,
    const float* __restrict__ k_rstd_in,
    const float* __restrict__ dht_in,
    const int64_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ doc_chunk_off,
    void* __restrict__ dvn_data, uint8_t* __restrict__ dvn_sc,
    uint8_t* __restrict__ dh_ckpt_data,
    uint8_t* __restrict__ dh_ckpt_scales,
    float* __restrict__ dh0_out,
    int H_k, int H_v, int D_k, int D_v,
    float scale, int use_gate_in_kernel, int ckpt_mxfp8, int io_flags
) {
    extern __shared__ uint8_t smem_raw[];
    int v_tiles = (D_v + BV - 1) / BV;
    int vh = blockIdx.x;
    int doc = blockIdx.y;
    int h_v = vh / v_tiles;
    int v_tile = vh - h_v * v_tiles;
    int v_off = v_tile * BV;
    int h_k = h_v / (H_v / H_k);

    int64_t seq_s = cu_seqlens[doc];
    int64_t seq_e = cu_seqlens[doc + 1];
    if (seq_e <= seq_s && dh0_out == nullptr) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t4 = lane & 3;

    size_t off = 0;
    __nv_bfloat16* s_B1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += 64 * DK_MAX * 2;
    __nv_bfloat16* s_V1 = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += 64 * BV * 2;
    __nv_bfloat16* s_V2 = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += 64 * BV * 2;
    __nv_bfloat16* s_dS = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
    off += DK_MAX * BV * 2;
    float*         s_G  = reinterpret_cast<float*>(smem_raw + off);

    constexpr int M_PER_W = DK_MAX / 64;
    constexpr int N_BLKS  = BV / 8;
    float frag_dS[M_PER_W][N_BLKS][4];

    if (dht_in != nullptr) {
        const float* d0 = dht_in + ((int64_t)doc * H_v + h_v) * ((int64_t)D_k * D_v);
        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi) {
            int r0 = (wid * M_PER_W + mi) * 16;
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                int c0 = v_off + ni * 8 + 2 * t4;
                int r_lo = r0 + grp, r_hi = r0 + grp + 8;
                frag_dS[mi][ni][0] = (r_lo < D_k && c0     < D_v) ? d0[(int64_t)r_lo * D_v + c0    ] : 0.0f;
                frag_dS[mi][ni][1] = (r_lo < D_k && c0 + 1 < D_v) ? d0[(int64_t)r_lo * D_v + c0 + 1] : 0.0f;
                frag_dS[mi][ni][2] = (r_hi < D_k && c0     < D_v) ? d0[(int64_t)r_hi * D_v + c0    ] : 0.0f;
                frag_dS[mi][ni][3] = (r_hi < D_k && c0 + 1 < D_v) ? d0[(int64_t)r_hi * D_v + c0 + 1] : 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni)
                frag_dS[mi][ni][0] = frag_dS[mi][ni][1] = frag_dS[mi][ni][2] = frag_dS[mi][ni][3] = 0.0f;
    }

    int n_chunks = (seq_e > seq_s) ? (int)((seq_e - seq_s + BT - 1) / BT) : 0;
    int chunk_base = doc_chunk_off[doc];
    int d_v_pad32 = (D_v + 31) & ~31;

    for (int ch = n_chunks - 1; ch >= 0; --ch) {
        int64_t t_start = seq_s + (int64_t)ch * BT;
        int c_len = (int)min((int64_t)BT, seq_e - t_start);
        int last_r = c_len - 1;
        int64_t g_ch = (int64_t)(chunk_base + ch) * H_v + h_v;

         // 1. Snapshot dS_{c+1} -> s_dS + store dh_ckpt
        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi) {
            int r0 = (wid * M_PER_W + mi) * 16;
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                int c0 = ni * 8 + 2 * t4;
                *reinterpret_cast<uint32_t*>(s_dS + swz_idx<BV>(r0 + grp,     c0)) = f32x2_to_bf16x2(frag_dS[mi][ni][0], frag_dS[mi][ni][1]);
                *reinterpret_cast<uint32_t*>(s_dS + swz_idx<BV>(r0 + grp + 8, c0)) = f32x2_to_bf16x2(frag_dS[mi][ni][2], frag_dS[mi][ni][3]);
            }
        }
        __syncthreads();
        if (dh_ckpt_data != nullptr) {
            uint8_t* dp = ckpt_mxfp8
                ? (dh_ckpt_data + g_ch * ((int64_t)D_k * d_v_pad32))
                : (dh_ckpt_data + g_ch * ((int64_t)D_k * D_v * 2));
            uint8_t* sp = (dh_ckpt_scales != nullptr)
                ? (dh_ckpt_scales + g_ch * ((int64_t)D_k * (d_v_pad32 >> 5))) : nullptr;
            store_state_ckpt<DK_MAX, BV>(s_dS, dp, sp, D_k, D_v, v_off, ckpt_mxfp8);
        }

         // 2. Load K/K_dec, dV_intra, dO, G -> dV_new = dV_intra + K_dec @ dS_{c+1}
        load_v_chunk_smem<BV>(dO_in, s_V2, t_start, c_len, h_v, H_v, D_v, v_off, nullptr);
        const bool skip_ssd_step2 = (MODE == 2) && (dvn_data == nullptr);
        if (!skip_ssd_step2) {
            load_chunk_compact<BV>(dvi_data, dvi_sc, s_V1, t_start, c_len, h_v, H_v, D_v, v_off);
        }
        if constexpr (MODE != 1) {
            load_gate_beta_chunk<MODE, DK_MAX>(g_or_glast, nullptr, A_log, dt_bias, s_G, nullptr,
                                               t_start, c_len, h_v, H_v, D_k, use_gate_in_kernel, 0, 1.0f, io_flags);
            if (!skip_ssd_step2) {
                load_qk_rstd_smem<DK_MAX>(reinterpret_cast<const __nv_bfloat16*>(k_or_kdec_data), s_B1, k_rstd_in,
                                          t_start, c_len, h_k, H_k, D_k, 1.0f);
            }
        } else {
            const float* gl_src = reinterpret_cast<const float*>(g_or_glast) + g_ch * D_k;
            for (int d = tid; d < DK_MAX; d += 128) s_G[d] = (d < D_k) ? gl_src[d] : 0.0f;
            load_chunk_compact<DK_MAX>(k_or_kdec_data, k_dec_sc, s_B1, t_start, c_len, h_v, H_v, D_k, 0);
        }
        __syncthreads();

        if (!skip_ssd_step2) {
            int r0 = wid * 16;
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                float kd0 = 0.0f, kd1 = 0.0f, kd2 = 0.0f, kd3 = 0.0f;
                for (int k0 = 0; k0 < DK_MAX; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_nn<DK_MAX>(a0, a1, a2, a3, s_B1, r0, k0, lane);
                    load_frag_B_nn<BV>(b0, b1, s_dS, k0, ni * 8, lane);
                    mma_m16n8k16_bf16(kd0, kd1, kd2, kd3, a0, a1, a2, a3, b0, b1);
                }
                int i0 = r0 + grp, i1 = r0 + grp + 8;
                if constexpr (MODE != 1) {
                    float e0 = (i0 < c_len) ? fast_ex2_f32(s_G[last_r] - s_G[i0]) : 0.0f;
                    float e1 = (i1 < c_len) ? fast_ex2_f32(s_G[last_r] - s_G[i1]) : 0.0f;
                    kd0 *= e0;
                    kd1 *= e0;
                    kd2 *= e1;
                    kd3 *= e1;
                }
                int c0 = ni * 8 + 2 * t4;
                uint32_t vi0 = *reinterpret_cast<const uint32_t*>(s_V1 + swz_idx<BV>(i0, c0));
                uint32_t vi1 = *reinterpret_cast<const uint32_t*>(s_V1 + swz_idx<BV>(i1, c0));
                float a0, a1, b0, b1;
                bf16x2_to_f32x2(vi0, a0, a1);
                bf16x2_to_f32x2(vi1, b0, b1);
                *reinterpret_cast<uint32_t*>(s_V1 + swz_idx<BV>(i0, c0)) = (i0 < c_len) ? f32x2_to_bf16x2(a0 + kd0, a1 + kd1) : 0u;
                *reinterpret_cast<uint32_t*>(s_V1 + swz_idx<BV>(i1, c0)) = (i1 < c_len) ? f32x2_to_bf16x2(b0 + kd2, b1 + kd3) : 0u;
            }
            __syncthreads();
            if (dvn_data != nullptr) {
                store_chunk_compact<BV>(s_V1, dvn_data, dvn_sc, t_start, c_len, h_v, H_v, D_v, v_off);
            }
        }

         // 3. Decay frag_dS *= exp2(G_last)
        if constexpr (MODE != 1) {
            float d_last = fast_ex2_f32(s_G[last_r]);
            #pragma unroll
            for (int mi = 0; mi < M_PER_W; ++mi)
                #pragma unroll
                for (int ni = 0; ni < N_BLKS; ++ni) {
                    frag_dS[mi][ni][0] *= d_last;
                    frag_dS[mi][ni][1] *= d_last;
                    frag_dS[mi][ni][2] *= d_last;
                    frag_dS[mi][ni][3] *= d_last;
                }
        } else {
            #pragma unroll
            for (int mi = 0; mi < M_PER_W; ++mi) {
                int m0 = (wid * M_PER_W + mi) * 16;
                float d_lo = fast_ex2_f32(s_G[m0 + grp]);
                float d_hi = fast_ex2_f32(s_G[m0 + grp + 8]);
                #pragma unroll
                for (int ni = 0; ni < N_BLKS; ++ni) {
                    frag_dS[mi][ni][0] *= d_lo;
                    frag_dS[mi][ni][1] *= d_lo;
                    frag_dS[mi][ni][2] *= d_hi;
                    frag_dS[mi][ni][3] *= d_hi;
                }
            }
        }

         // 4. Load Q_g -> frag_dS += Q_g^T @ dO
        if constexpr (MODE != 1) {
            load_qk_rstd_smem<DK_MAX>(reinterpret_cast<const __nv_bfloat16*>(q_or_qg_data), s_B1, q_rstd_in,
                                      t_start, c_len, h_k, H_k, D_k, scale, s_G, 1, 0);
        } else {
            load_chunk_compact<DK_MAX>(q_or_qg_data, q_g_sc, s_B1, t_start, c_len, h_v, H_v, D_k, 0);
        }
        __syncthreads();
        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi) {
            int m0 = (wid * M_PER_W + mi) * 16;
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a0, a1, a2, a3;
                load_frag_A_tn<DK_MAX>(a0, a1, a2, a3, s_B1, m0, k0, lane);
                #pragma unroll
                for (int ni = 0; ni < N_BLKS; ++ni) {
                    uint32_t b0, b1;
                    load_frag_B_nn<BV>(b0, b1, s_V2, k0, ni * 8, lane);
                    mma_m16n8k16_bf16(frag_dS[mi][ni][0], frag_dS[mi][ni][1], frag_dS[mi][ni][2], frag_dS[mi][ni][3],
                                      a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();

         // 5. GDN/KDA: Load W -> frag_dS -= W^T @ dV_new
        if constexpr (MODE != 2) {
            load_chunk_compact<DK_MAX>(w_data, w_sc, s_B1, t_start, c_len, h_v, H_v, D_k, 0);
            __syncthreads();
            #pragma unroll
            for (int mi = 0; mi < M_PER_W; ++mi) {
                int m0 = (wid * M_PER_W + mi) * 16;
                float wd[N_BLKS][4];
                #pragma unroll
                for (int ni = 0; ni < N_BLKS; ++ni) wd[ni][0] = wd[ni][1] = wd[ni][2] = wd[ni][3] = 0.0f;
                for (int k0 = 0; k0 < 64; k0 += 16) {
                    uint32_t a0, a1, a2, a3;
                    load_frag_A_tn<DK_MAX>(a0, a1, a2, a3, s_B1, m0, k0, lane);
                    #pragma unroll
                    for (int ni = 0; ni < N_BLKS; ++ni) {
                        uint32_t b0, b1;
                        load_frag_B_nn<BV>(b0, b1, s_V1, k0, ni * 8, lane);
                        mma_m16n8k16_bf16(wd[ni][0], wd[ni][1], wd[ni][2], wd[ni][3], a0, a1, a2, a3, b0, b1);
                    }
                }
                #pragma unroll
                for (int ni = 0; ni < N_BLKS; ++ni) {
                    frag_dS[mi][ni][0] -= wd[ni][0];
                    frag_dS[mi][ni][1] -= wd[ni][1];
                    frag_dS[mi][ni][2] -= wd[ni][2];
                    frag_dS[mi][ni][3] -= wd[ni][3];
                }
            }
            __syncthreads();
        }
    }

    if (dh0_out != nullptr) {
        float* ds0 = dh0_out + ((int64_t)doc * H_v + h_v) * ((int64_t)D_k * D_v);
        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi) {
            int r0 = (wid * M_PER_W + mi) * 16;
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                int c0 = v_off + ni * 8 + 2 * t4;
                int r_lo = r0 + grp, r_hi = r0 + grp + 8;
                if (r_lo < D_k && c0     < D_v) ds0[(int64_t)r_lo * D_v + c0    ] = frag_dS[mi][ni][0];
                if (r_lo < D_k && c0 + 1 < D_v) ds0[(int64_t)r_lo * D_v + c0 + 1] = frag_dS[mi][ni][1];
                if (r_hi < D_k && c0     < D_v) ds0[(int64_t)r_hi * D_v + c0    ] = frag_dS[mi][ni][2];
                if (r_hi < D_k && c0 + 1 < D_v) ds0[(int64_t)r_hi * D_v + c0 + 1] = frag_dS[mi][ni][3];
            }
        }
    }
}

#define DEF_BWD_DHU(NAME, MODE, DK, BV) \
extern "C" __global__ void NAME( \
    const void* q_d, const uint8_t* qg_s, const void* k_d, const uint8_t* kd_s, \
    const void* w_d, const uint8_t* w_s, const __nv_bfloat16* dO, \
    const void* dvi_d, const uint8_t* dvi_s, const void* g_in, const float* A_log, const float* dt_bias, \
    const float* qr_in, const float* kr_in, const float* dht, const int64_t* cu, const int32_t* dco, \
    void* dvn_d, uint8_t* dvn_s, uint8_t* dhc_d, uint8_t* dhc_s, float* dh0_out, \
    int H_k, int H_v, int D_k, int D_v, float sc, int gk, int fp8, int iof \
) { \
    chunk_bwd_dhu_scan_impl<MODE, DK, BV>(q_d,qg_s,k_d,kd_s,w_d,w_s,dO,dvi_d,dvi_s,g_in,A_log,dt_bias,qr_in,kr_in,dht,cu,dco,dvn_d,dvn_s,dhc_d,dhc_s,dh0_out,H_k,H_v,D_k,D_v,sc,gk,fp8,iof); \
}

DEF_BWD_DHU(gdn_bwd_dhu_dk64_bv32,   0,  64, 32)
DEF_BWD_DHU(gdn_bwd_dhu_dk64_bv64,   0,  64, 64)
DEF_BWD_DHU(gdn_bwd_dhu_dk128_bv32,  0, 128, 32)
DEF_BWD_DHU(gdn_bwd_dhu_dk128_bv64,  0, 128, 64)
DEF_BWD_DHU(gdn_bwd_dhu_dk256_bv32,  0, 256, 32)

DEF_BWD_DHU(kda_bwd_dhu_dk64_bv32,   1,  64, 32)
DEF_BWD_DHU(kda_bwd_dhu_dk64_bv64,   1,  64, 64)
DEF_BWD_DHU(kda_bwd_dhu_dk128_bv32,  1, 128, 32)
DEF_BWD_DHU(kda_bwd_dhu_dk128_bv64,  1, 128, 64)

DEF_BWD_DHU(ssd_bwd_dhu_dk64_bv32,   2,  64, 32)
DEF_BWD_DHU(ssd_bwd_dhu_dk64_bv64,   2,  64, 64)
DEF_BWD_DHU(ssd_bwd_dhu_dk128_bv32,  2, 128, 32)
DEF_BWD_DHU(ssd_bwd_dhu_dk128_bv64,  2, 128, 64)
DEF_BWD_DHU(ssd_bwd_dhu_dk256_bv32,  2, 256, 32)
