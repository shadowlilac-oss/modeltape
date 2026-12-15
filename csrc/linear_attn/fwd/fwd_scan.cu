// SM121A (Blackwell GB10) Stage F2: Ultra-Lean 2-HMMA Forward State Scan (GDN / KDA / SSD).
// Maintains FP32 register-resident recurrent state S, stores BF16 / OCP-MXFP8 state checkpoints,
// computes V_new = U - W @ S, and supports both full-doc serial scan and 2-level segment scan.

#include "linear_attn/common/la_types.cuh"
#include "linear_attn/common/la_chunk_io.cuh"
#include "linear_attn/common/la_qk_gate_io.cuh"

template <int MODE, int DK_MAX, int BV>
__device__ __forceinline__ void chunk_state_scan_impl(
    const void* __restrict__ k_or_kdec_data,
    const uint8_t* __restrict__ k_dec_sc,
    const void* __restrict__ w_data, const uint8_t* __restrict__ w_sc,
    const void* __restrict__ u_or_v_data, const uint8_t* __restrict__ u_sc,
    const void* __restrict__ g_or_glast,
    const void* __restrict__ beta_ssd,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ init_state,
    const float* __restrict__ k_rstd_in,
    float* __restrict__ k_rstd_out,
    const int64_t* __restrict__ cu_seqlens,
    const int32_t* __restrict__ doc_chunk_off,
    void* __restrict__ v_new_data, uint8_t* __restrict__ v_new_sc,
    float* __restrict__ final_state_out,
    uint8_t* __restrict__ h_ckpt_data,
    uint8_t* __restrict__ h_ckpt_scales,
    int H_k, int H_v, int D_k, int D_v,
    int use_qk_l2norm, int use_gate_in_kernel, int ckpt_mxfp8, int io_flags
) {
    extern __shared__ uint8_t smem_raw[];
    int v_tiles = (D_v + BV - 1) / BV;
    int vh = blockIdx.x;
    int doc = blockIdx.y;
    int h_v = vh / v_tiles;
    int v_tile = vh - h_v * v_tiles;
    int v_off = v_tile * BV;
    int G_ratio = H_v / H_k;
    int h_k = h_v / G_ratio;
    int is_first_v_and_g = (v_tile == 0) && ((h_v % G_ratio) == 0);

    int64_t seq_s = cu_seqlens[doc];
    int64_t seq_e = cu_seqlens[doc + 1];
    if (seq_e <= seq_s && final_state_out == nullptr) return;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t4 = lane & 3;

    size_t off = 0;
    __nv_bfloat16* s_KW   = reinterpret_cast<__nv_bfloat16*>(smem_raw + off); off += 64 * DK_MAX * 2;
    __nv_bfloat16* s_VU   = reinterpret_cast<__nv_bfloat16*>(smem_raw + off); off += 64 * BV * 2;
    __nv_bfloat16* s_S    = reinterpret_cast<__nv_bfloat16*>(smem_raw + off); off += DK_MAX * BV * 2;
    float*         s_G    = reinterpret_cast<float*>(smem_raw + off);
    float*         s_beta = nullptr;
    if constexpr (MODE == 2) {
        s_beta = s_G + 64;
    }

    constexpr int M_PER_W = DK_MAX / 64;
    constexpr int N_BLKS  = BV / 8;
    float frag_S[M_PER_W][N_BLKS][4];

    if (init_state != nullptr) {
        const float* s0 = init_state + ((int64_t)doc * H_v + h_v) * ((int64_t)D_k * D_v);
        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi) {
            int r0 = (wid * M_PER_W + mi) * 16;
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                int c0 = v_off + ni * 8 + 2 * t4;
                int r_lo = r0 + grp, r_hi = r0 + grp + 8;
                frag_S[mi][ni][0] = (r_lo < D_k && c0     < D_v) ? s0[(int64_t)r_lo * D_v + c0    ] : 0.0f;
                frag_S[mi][ni][1] = (r_lo < D_k && c0 + 1 < D_v) ? s0[(int64_t)r_lo * D_v + c0 + 1] : 0.0f;
                frag_S[mi][ni][2] = (r_hi < D_k && c0     < D_v) ? s0[(int64_t)r_hi * D_v + c0    ] : 0.0f;
                frag_S[mi][ni][3] = (r_hi < D_k && c0 + 1 < D_v) ? s0[(int64_t)r_hi * D_v + c0 + 1] : 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi)
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni)
                frag_S[mi][ni][0] = frag_S[mi][ni][1] = frag_S[mi][ni][2] = frag_S[mi][ni][3] = 0.0f;
    }

    int n_chunks = (seq_e > seq_s) ? (int)((seq_e - seq_s + BT - 1) / BT) : 0;
    int chunk_base = doc_chunk_off[doc];
    int d_v_pad32 = (D_v + 31) & ~31;

    for (int ch = 0; ch < n_chunks; ++ch) {
        int64_t t_start = seq_s + (int64_t)ch * BT;
        int c_len = (int)min((int64_t)BT, seq_e - t_start);
        int last_r = c_len - 1;
        int64_t g_ch = (int64_t)(chunk_base + ch) * H_v + h_v;

        // 1. Snapshot frag_S -> s_S + store h_ckpt
        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi) {
            int r0 = (wid * M_PER_W + mi) * 16;
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                int c0 = ni * 8 + 2 * t4;
                *reinterpret_cast<uint32_t*>(s_S + swz_idx<BV>(r0 + grp,     c0)) = f32x2_to_bf16x2(frag_S[mi][ni][0], frag_S[mi][ni][1]);
                *reinterpret_cast<uint32_t*>(s_S + swz_idx<BV>(r0 + grp + 8, c0)) = f32x2_to_bf16x2(frag_S[mi][ni][2], frag_S[mi][ni][3]);
            }
        }
        __syncthreads();
        if (h_ckpt_data != nullptr) {
            uint8_t* dp = ckpt_mxfp8
                ? (h_ckpt_data + g_ch * ((int64_t)D_k * d_v_pad32))
                : (h_ckpt_data + g_ch * ((int64_t)D_k * D_v * 2));
            uint8_t* sp = (h_ckpt_scales != nullptr)
                ? (h_ckpt_scales + g_ch * ((int64_t)D_k * (d_v_pad32 >> 5))) : nullptr;
            store_state_ckpt<DK_MAX, BV>(s_S, dp, sp, D_k, D_v, v_off, ckpt_mxfp8);
        }

        // 2. Load G (or 512B g_last for KDA), U/V (+ optional beta for SSD), and W!
        if constexpr (MODE != 1) {
            load_gate_beta_chunk<MODE, DK_MAX>(g_or_glast, (MODE == 2) ? beta_ssd : nullptr, A_log, dt_bias,
                                               s_G, (MODE == 2 && beta_ssd != nullptr) ? s_beta : nullptr,
                                               t_start, c_len, h_v, H_v, D_k, use_gate_in_kernel, 0, 1.0f, io_flags);
        } else {
            const float* gl_src = reinterpret_cast<const float*>(g_or_glast) + g_ch * D_k;
            for (int d = tid; d < DK_MAX; d += 128) s_G[d] = (d < D_k) ? gl_src[d] : 0.0f;
        }
        if constexpr (MODE == 2) {
            load_v_chunk_smem<BV>(reinterpret_cast<const __nv_bfloat16*>(u_or_v_data), s_VU,
                                  t_start, c_len, h_v, H_v, D_v, v_off, (beta_ssd != nullptr) ? s_beta : nullptr);
        } else {
            load_chunk_compact<BV>(u_or_v_data, u_sc, s_VU, t_start, c_len, h_v, H_v, D_v, v_off);
        }

        if constexpr (MODE != 2) {
            load_chunk_compact<DK_MAX>(w_data, w_sc, s_KW, t_start, c_len, h_v, H_v, D_k, 0);
            __syncthreads();

            // 3. V_new = U - W @ S -> overwrite s_VU + compact store v_new_data/v_new_sc
            int r0 = wid * 16;
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                float ws0 = 0.0f, ws1 = 0.0f, ws2 = 0.0f, ws3 = 0.0f;
                for (int k0 = 0; k0 < DK_MAX; k0 += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_nn<DK_MAX>(a0, a1, a2, a3, s_KW, r0, k0, lane);
                    load_frag_B_nn<BV>(b0, b1, s_S, k0, ni * 8, lane);
                    mma_m16n8k16_bf16(ws0, ws1, ws2, ws3, a0, a1, a2, a3, b0, b1);
                }
                int c0 = ni * 8 + 2 * t4;
                int i0 = r0 + grp, i1 = r0 + grp + 8;
                uint32_t u0 = *reinterpret_cast<const uint32_t*>(s_VU + swz_idx<BV>(i0, c0));
                uint32_t u1 = *reinterpret_cast<const uint32_t*>(s_VU + swz_idx<BV>(i1, c0));
                float a0, a1, b0, b1;
                bf16x2_to_f32x2(u0, a0, a1);
                bf16x2_to_f32x2(u1, b0, b1);
                *reinterpret_cast<uint32_t*>(s_VU + swz_idx<BV>(i0, c0)) = (i0 < c_len) ? f32x2_to_bf16x2(a0 - ws0, a1 - ws1) : 0u;
                *reinterpret_cast<uint32_t*>(s_VU + swz_idx<BV>(i1, c0)) = (i1 < c_len) ? f32x2_to_bf16x2(b0 - ws2, b1 - ws3) : 0u;
            }
            __syncthreads();
            if (v_new_data != nullptr) {
                store_chunk_compact<BV>(s_VU, v_new_data, v_new_sc, t_start, c_len, h_v, H_v, D_v, v_off);
            }
        }

        // 4. Advance FP32 State: frag_S = exp2(G_last) * frag_S + K_dec^T @ V_new
        if constexpr (MODE == 2) {
            const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(k_or_kdec_data);
            load_qk_l2norm_smem<DK_MAX>(k_bf, s_KW, k_rstd_out, t_start, c_len, h_k, H_k, D_k, use_qk_l2norm, 1.0f, is_first_v_and_g);
            __syncthreads();
            for (int idx = tid; idx < 64 * DK_MAX; idx += 128) {
                int r = idx / DK_MAX, d = idx - r * DK_MAX;
                float val = (r < c_len && d < D_k) ? (__bfloat162float(s_KW[swz_idx<DK_MAX>(r, d)]) * fast_ex2_f32(s_G[last_r] - s_G[r])) : 0.0f;
                s_KW[swz_idx<DK_MAX>(r, d)] = __float2bfloat16(val);
            }
        } else if constexpr (MODE == 0) {
            const __nv_bfloat16* k_bf = reinterpret_cast<const __nv_bfloat16*>(k_or_kdec_data);
            load_qk_rstd_smem<DK_MAX>(k_bf, s_KW, k_rstd_in, t_start, c_len, h_k, H_k, D_k, 1.0f, s_G, 2, last_r);
        } else {
            load_chunk_compact<DK_MAX>(k_or_kdec_data, k_dec_sc, s_KW, t_start, c_len, h_v, H_v, D_k, 0);
        }
        if constexpr (MODE != 1) {
            float decay_last = fast_ex2_f32(s_G[last_r]);
            #pragma unroll
            for (int mi = 0; mi < M_PER_W; ++mi)
                #pragma unroll
                for (int ni = 0; ni < N_BLKS; ++ni) {
                    frag_S[mi][ni][0] *= decay_last; frag_S[mi][ni][1] *= decay_last;
                    frag_S[mi][ni][2] *= decay_last; frag_S[mi][ni][3] *= decay_last;
                }
        } else {
            #pragma unroll
            for (int mi = 0; mi < M_PER_W; ++mi) {
                int r0 = (wid * M_PER_W + mi) * 16;
                float d_lo = fast_ex2_f32(s_G[r0 + grp]);
                float d_hi = fast_ex2_f32(s_G[r0 + grp + 8]);
                #pragma unroll
                for (int ni = 0; ni < N_BLKS; ++ni) {
                    frag_S[mi][ni][0] *= d_lo; frag_S[mi][ni][1] *= d_lo;
                    frag_S[mi][ni][2] *= d_hi; frag_S[mi][ni][3] *= d_hi;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi) {
            int m0 = (wid * M_PER_W + mi) * 16;
            for (int k0 = 0; k0 < 64; k0 += 16) {
                uint32_t a0, a1, a2, a3;
                load_frag_A_tn<DK_MAX>(a0, a1, a2, a3, s_KW, m0, k0, lane);
                #pragma unroll
                for (int ni = 0; ni < N_BLKS; ++ni) {
                    uint32_t b0, b1;
                    load_frag_B_nn<BV>(b0, b1, s_VU, k0, ni * 8, lane);
                    mma_m16n8k16_bf16(frag_S[mi][ni][0], frag_S[mi][ni][1], frag_S[mi][ni][2], frag_S[mi][ni][3],
                                      a0, a1, a2, a3, b0, b1);
                }
            }
        }
        __syncthreads();
    }

    if (final_state_out != nullptr) {
        float* sf = final_state_out + ((int64_t)doc * H_v + h_v) * ((int64_t)D_k * D_v);
        #pragma unroll
        for (int mi = 0; mi < M_PER_W; ++mi) {
            int r0 = (wid * M_PER_W + mi) * 16;
            #pragma unroll
            for (int ni = 0; ni < N_BLKS; ++ni) {
                int c0 = v_off + ni * 8 + 2 * t4;
                int r_lo = r0 + grp, r_hi = r0 + grp + 8;
                if (r_lo < D_k && c0     < D_v) sf[(int64_t)r_lo * D_v + c0    ] = frag_S[mi][ni][0];
                if (r_lo < D_k && c0 + 1 < D_v) sf[(int64_t)r_lo * D_v + c0 + 1] = frag_S[mi][ni][1];
                if (r_hi < D_k && c0     < D_v) sf[(int64_t)r_hi * D_v + c0    ] = frag_S[mi][ni][2];
                if (r_hi < D_k && c0 + 1 < D_v) sf[(int64_t)r_hi * D_v + c0 + 1] = frag_S[mi][ni][3];
            }
        }
    }
}

#define DEF_STATE_SCAN(NAME, MODE, DK, BV) \
extern "C" __global__ void NAME( \
    const void* k_d, const uint8_t* kd_s, const void* w_d, const uint8_t* w_s, \
    const void* u_d, const uint8_t* u_s, const void* g_in, const void* b_ssd, \
    const float* A_log, const float* dt_bias, \
    const float* init_s, const float* k_rstd_in, float* k_rstd_out, const int64_t* cu, const int32_t* dco, \
    void* vn_d, uint8_t* vn_s, float* fs_out, uint8_t* hc_d, uint8_t* hc_s, \
    int H_k, int H_v, int D_k, int D_v, int l2n, int gk, int fp8, int iof \
) { chunk_state_scan_impl<MODE, DK, BV>(k_d,kd_s,w_d,w_s,u_d,u_s,g_in,b_ssd,A_log,dt_bias,init_s,k_rstd_in,k_rstd_out,cu,dco,vn_d,vn_s,fs_out,hc_d,hc_s,H_k,H_v,D_k,D_v,l2n,gk,fp8,iof); }

DEF_STATE_SCAN(gdn_scan_dk64_bv32,   0,  64, 32)
DEF_STATE_SCAN(gdn_scan_dk64_bv64,   0,  64, 64)
DEF_STATE_SCAN(gdn_scan_dk128_bv32,  0, 128, 32)
DEF_STATE_SCAN(gdn_scan_dk128_bv64,  0, 128, 64)
DEF_STATE_SCAN(gdn_scan_dk256_bv32,  0, 256, 32)

DEF_STATE_SCAN(kda_scan_dk64_bv32,   1,  64, 32)
DEF_STATE_SCAN(kda_scan_dk64_bv64,   1,  64, 64)
DEF_STATE_SCAN(kda_scan_dk128_bv32,  1, 128, 32)
DEF_STATE_SCAN(kda_scan_dk128_bv64,  1, 128, 64)

DEF_STATE_SCAN(ssd_scan_dk64_bv32,   2,  64, 32)
DEF_STATE_SCAN(ssd_scan_dk64_bv64,   2,  64, 64)
DEF_STATE_SCAN(ssd_scan_dk128_bv32,  2, 128, 32)
DEF_STATE_SCAN(ssd_scan_dk128_bv64,  2, 128, 64)
DEF_STATE_SCAN(ssd_scan_dk256_bv32,  2, 256, 32)
