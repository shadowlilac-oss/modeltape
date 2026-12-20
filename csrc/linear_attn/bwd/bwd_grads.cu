 // SM121A (Blackwell GB10) Stage B3: 16K-CTA Parallel Backward (dq, dk, dv, dbeta, dg + fused L2Norm-Bwd).
 // Composes focused single-responsibility phase helpers across FP8 QMMA.SF and BF16 HMMA paths.

#include "linear_attn/common/la_types.cuh"
#include "linear_attn/common/la_qk_gate_io.cuh"
#include "linear_attn/bwd_detail/la_bwd_vloop_fp8.cuh"
#include "linear_attn/bwd_detail/la_bwd_vloop_bf16.cuh"
#include "linear_attn/bwd_detail/la_bwd_intra_scalar.cuh"
#include "linear_attn/bwd_detail/la_bwd_intra_kda.cuh"
#include "linear_attn/bwd_detail/la_bwd_epilogue.cuh"

template <int MODE, int DK_MAX, int FP8_TC>
__device__ __forceinline__ void chunk_bwd_dqkg_dv_impl(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ dO_in,
    const void* __restrict__ w_data, const uint8_t* __restrict__ w_sc,
    const void* __restrict__ T_data, const uint8_t* __restrict__ T_sc,
    const void* __restrict__ u_data, const uint8_t* __restrict__ u_sc,
    const void* __restrict__ v_new_data, const uint8_t* __restrict__ v_new_sc,
    const void* __restrict__ dv_new_data, const uint8_t* __restrict__ dv_new_sc,
    const void* __restrict__ g_in,
    const float* __restrict__ g_last_in,
    const void* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ q_rstd_in,
    const float* __restrict__ k_rstd_in,
    const uint8_t* __restrict__ h_ckpt_data,
    const uint8_t* __restrict__ h_ckpt_scales,
    const uint8_t* __restrict__ dh_ckpt_data,
    const uint8_t* __restrict__ dh_ckpt_scales,
    const int64_t* __restrict__ chunk_starts,
    const int32_t* __restrict__ chunk_lens,
    __nv_bfloat16* __restrict__ dq_out_bf,
    __nv_bfloat16* __restrict__ dk_out_bf,
    __nv_bfloat16* __restrict__ dv_out_bf,
    void* __restrict__ dbeta_out,
    void* __restrict__ dg_out,
    float* __restrict__ dA_log_out,
    float* __restrict__ ddt_bias_out,
    int H_k, int H_v, int D_k, int D_v,
    float scale, int use_qk_l2norm, int use_gate_in_kernel,
    int use_beta_sigmoid, float beta_scale, int ckpt_mxfp8, int io_flags
) {
    extern __shared__ uint8_t smem_raw[];
    int g_ch_idx = blockIdx.x;
    int h_v = blockIdx.y;
    int c_len = chunk_lens[g_ch_idx];
    if (c_len <= 0) return;

    int h_k = h_v / (H_v / H_k);
    int64_t t_start = chunk_starts[g_ch_idx];
    int last_r = c_len - 1;
    int tid = threadIdx.x;

    constexpr int BV   = (DK_MAX <= 128) ? 64 : 32;
    constexpr int NV_W = (BV / 8) / 2;
    constexpr int NK   = DK_MAX / 8;
    constexpr int NK_W = NK / 2;
    constexpr int NK_DW = (MODE == 2) ? 1 : NK_W;

    size_t off = 0;
    __nv_bfloat16* s_W         = nullptr;
    __nv_bfloat16* s_Tbf       = nullptr;
    float*         s_A         = nullptr;
    float*         s_beta      = nullptr;
    float*         s_dbeta     = nullptr;
    float*         s_dbeta_ssd = nullptr;
    float*         s_dG_last   = nullptr;
    float*         s_G_last    = nullptr;
    uint8_t*       region_x    = nullptr;
    if constexpr (MODE == 2) {
        s_A         = reinterpret_cast<float*>(smem_raw + off);
        off += 64 * 64 * 4;
        if constexpr (DK_MAX > 128) {
            s_Tbf   = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
            off += 64 * 64 * 2;
        } else {
            s_Tbf   = reinterpret_cast<__nv_bfloat16*>(s_A);
        }
        s_dG_last   = reinterpret_cast<float*>(smem_raw + off);
        off += DK_MAX * 4;
        s_G_last    = reinterpret_cast<float*>(smem_raw + off);
        off += 64 * 4;
        s_beta      = reinterpret_cast<float*>(smem_raw + off);
        off += 64 * 4;
        s_dbeta_ssd = reinterpret_cast<float*>(smem_raw + off);
        off += 64 * 4;
        off = (off + 127) & ~size_t(127);
        region_x    = smem_raw + off;
        s_W         = reinterpret_cast<__nv_bfloat16*>(region_x);
        s_dbeta     = reinterpret_cast<float*>(s_A + 2048);
    } else {
        s_W       = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
        off += 64 * DK_MAX * 2;
        s_Tbf     = reinterpret_cast<__nv_bfloat16*>(smem_raw + off);
        off += 64 * 64 * 2;
        s_A       = reinterpret_cast<float*>(smem_raw + off);
        off += 64 * 64 * 4;
        s_beta    = reinterpret_cast<float*>(smem_raw + off);
        off += 64 * 4;
        s_dbeta   = reinterpret_cast<float*>(smem_raw + off);
        off += 64 * 4;
        s_dG_last = reinterpret_cast<float*>(smem_raw + off);
        off += DK_MAX * 4;
        s_G_last  = reinterpret_cast<float*>(smem_raw + off);
        off += ((MODE == 1) ? DK_MAX : 64) * 4;
        off = (off + 127) & ~size_t(127);
        region_x  = smem_raw + off;
    }

    if constexpr (MODE != 2) {
        if (tid < 64) s_dbeta[tid] = 0.0f;
    } else {
        if (tid < 64) s_dbeta_ssd[tid] = 0.0f;
    }
    for (int d = tid; d < DK_MAX; d += 256) s_dG_last[d] = 0.0f;
    for (int i = tid; i < 4096; i += 256) s_A[i] = 0.0f;

    int64_t g_ch_h = (int64_t)g_ch_idx * H_v + h_v;

     // Phase A: Load G_last, beta, compact W & T_bf
    if constexpr (MODE != 1) {
        load_gate_beta_chunk<MODE, DK_MAX>(g_in, beta_in, A_log, dt_bias, s_G_last,
                                           (MODE == 2 && beta_in == nullptr) ? nullptr : s_beta,
                                           t_start, c_len, h_v, H_v, D_k,
                                           use_gate_in_kernel, use_beta_sigmoid, beta_scale, io_flags);
    } else {
        if (g_last_in != nullptr) {
            const float* gl_src = g_last_in + g_ch_h * D_k;
            for (int d = tid; d < DK_MAX; d += 256) s_G_last[d] = (d < D_k) ? gl_src[d] : 0.0f;
        } else {
            for (int d = tid; d < DK_MAX; d += 256) s_G_last[d] = 0.0f;
        }
        if (tid < 64) {
            float bv = 0.0f;
            if (tid < c_len && beta_in != nullptr) {
                bv = read_f32_or_bf16(beta_in, (t_start + tid) * H_v + h_v, io_flags & IO_B_BF16);
                if (use_beta_sigmoid) bv = beta_scale * fast_sigmoid_f32(bv);
            }
            s_beta[tid] = bv;
        }
    }
    if constexpr (MODE != 2) {
        load_chunk_compact<DK_MAX>(w_data, w_sc, s_W, t_start, c_len, h_v, H_v, D_k, 0);
        load_T_compact(T_data, T_sc, s_Tbf, g_ch_h);
    }
    __syncthreads();

     // Phase B: V-tile loop (FP8 QMMA.SF or BF16 HMMA)
    float frag_dQg[NK_W][4], frag_dW[NK_DW][4], frag_dKdec[NK_W][4];
    #pragma unroll
    for (int lk = 0; lk < NK_W; ++lk) {
        frag_dQg[lk][0]   = frag_dQg[lk][1]   = frag_dQg[lk][2]   = frag_dQg[lk][3]   = 0.0f;
        frag_dKdec[lk][0] = frag_dKdec[lk][1] = frag_dKdec[lk][2] = frag_dKdec[lk][3] = 0.0f;
        if constexpr (MODE != 2) {
            frag_dW[lk][0] = frag_dW[lk][1] = frag_dW[lk][2] = frag_dW[lk][3] = 0.0f;
        }
    }

    int d_v_pad32 = (D_v + 31) & ~31;
    int64_t ckpt_off = g_ch_h * (ckpt_mxfp8 ? ((int64_t)D_k * d_v_pad32) : ((int64_t)D_k * D_v * 2));
    int64_t sc_off   = g_ch_h * ((int64_t)D_k * (d_v_pad32 >> 5));

    if constexpr (FP8_TC == 1) {
        bwd_dqkg_vloop_fp8<MODE, DK_MAX, BV, NV_W, NK_W, NK_DW>(
            v, dO_in, u_data, u_sc, v_new_data, v_new_sc, dv_new_data, dv_new_sc, beta_in,
            h_ckpt_data, h_ckpt_scales, dh_ckpt_data, dh_ckpt_scales, dv_out_bf,
            s_Tbf, s_A, s_beta, s_dbeta, s_dbeta_ssd, s_G_last, s_dG_last, region_x,
            frag_dQg, frag_dW, frag_dKdec, t_start, c_len, last_r, h_v, H_v, D_k, D_v, ckpt_off, sc_off);
    } else {
        bwd_dqkg_vloop_bf16<MODE, DK_MAX, BV, NV_W, NK_W, NK_DW>(
            v, dO_in, u_data, u_sc, v_new_data, v_new_sc, dv_new_data, dv_new_sc, beta_in,
            h_ckpt_data, h_ckpt_scales, dh_ckpt_data, dh_ckpt_scales, dv_out_bf,
            s_Tbf, s_A, s_beta, s_dbeta, s_dbeta_ssd, s_G_last, s_dG_last, region_x,
            frag_dQg, frag_dW, frag_dKdec, t_start, c_len, last_r, h_v, H_v, D_k, D_v, ckpt_mxfp8, ckpt_off, sc_off);
    }

     // Phase C1: dK_b = T^T @ (-frag_dW) in-place, dL -= StrictTril(dK_b @ W^T)
    if constexpr (MODE != 2) {
        bwd_dqkg_phase_c1<DK_MAX, NK_W, NK_DW>(s_W, s_Tbf, s_A, region_x, frag_dW, c_len);
    }

     // Phase C2: Load Q, K, KDA s_G, scale fragments & intra-chunk backward
    __nv_bfloat16* s_K = reinterpret_cast<__nv_bfloat16*>(region_x + ((MODE == 2) ? (64 * DK_MAX * 2) : 0));
    float* s_G_c = (MODE == 1) ? reinterpret_cast<float*>(region_x + 64 * DK_MAX * 2) : s_G_last;
    load_qk_rstd_smem<DK_MAX, (MODE == 2 && FP8_TC == 1)>(q, s_W, q_rstd_in, t_start, c_len, h_k, H_k, D_k, 1.0f);
    load_qk_rstd_smem<DK_MAX, (MODE == 2 && FP8_TC == 1)>(k, s_K, k_rstd_in, t_start, c_len, h_k, H_k, D_k, 1.0f);
    if constexpr (MODE == 1) {
        load_gate_beta_chunk<MODE, DK_MAX>(g_in, nullptr, A_log, dt_bias, s_G_c, nullptr,
                                           t_start, c_len, h_v, H_v, D_k, use_gate_in_kernel, 0, 1.0f, io_flags);
    }
    __syncthreads();

    float dg_last_kdec_s = bwd_dqkg_scale_frags<MODE, DK_MAX, NK_W, NK_DW>(
        s_K, s_G_c, s_G_last, s_beta, s_dbeta, s_dG_last,
        frag_dQg, frag_dW, frag_dKdec, c_len, last_r, D_k, scale);

    if constexpr (MODE != 1) {
        bwd_dqkg_intra_scalar<MODE, DK_MAX, NK_W, NK_DW>(
            s_W, s_K, s_Tbf, s_A, s_G_c, s_beta, s_dbeta,
            frag_dQg, frag_dW, frag_dKdec, c_len, D_k, scale);
    } else {
        bwd_dqkg_intra_kda<DK_MAX, NK_W, NK_DW>(
            s_W, s_K, s_Tbf, s_A, s_G_c, s_beta, s_dbeta,
            frag_dQg, frag_dW, frag_dKdec, c_len, D_k, scale);
    }
    __syncthreads();

     // Phase C3: Exact dG + fused L2Norm-Bwd + coalesced outputs
    bwd_dqkg_epilogue<MODE, DK_MAX, NK_W, NK_DW>(
        g_in, beta_in, A_log, dt_bias, q_rstd_in, k_rstd_in,
        dq_out_bf, dk_out_bf, dbeta_out, dg_out, dA_log_out, ddt_bias_out,
        s_W, s_K, s_A, s_G_c, s_dbeta, s_dbeta_ssd, s_dG_last,
        frag_dQg, frag_dW, frag_dKdec, dg_last_kdec_s,
        t_start, c_len, last_r, h_k, h_v, H_k, H_v, D_k,
        use_qk_l2norm, use_gate_in_kernel, use_beta_sigmoid, beta_scale, io_flags);
}

#define DEF_BWD_DQKG_LB(NAME, MODE, DK, FP8TC, MIN_CTA) \
extern "C" __global__ __launch_bounds__(256, MIN_CTA) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* dO, \
    const void* w_d, const uint8_t* w_s, const void* T_d, const uint8_t* T_s, \
    const void* u_d, const uint8_t* u_s, const void* vn_d, const uint8_t* vn_s, \
    const void* dvn_d, const uint8_t* dvn_s, \
    const void* g_in, const float* g_last_in, const void* b_in, const float* A_log, const float* dt_bias, \
    const float* qr_in, const float* kr_in, \
    const uint8_t* hc_d, const uint8_t* hc_s, const uint8_t* dhc_d, const uint8_t* dhc_s, \
    const int64_t* cs, const int32_t* cl, \
    __nv_bfloat16* dq_bf, __nv_bfloat16* dk_bf, __nv_bfloat16* dv_bf, \
    void* db_out, void* dg_out, float* dA_out, float* ddt_out, \
    int H_k, int H_v, int D_k, int D_v, float sc, int l2n, int gk, int bsig, float bsc, int fp8, int iof \
) { \
    chunk_bwd_dqkg_dv_impl<MODE, DK, FP8TC>(q,k,v,dO,w_d,w_s,T_d,T_s,u_d,u_s,vn_d,vn_s,dvn_d,dvn_s,g_in,g_last_in,b_in,A_log,dt_bias,qr_in,kr_in,hc_d,hc_s,dhc_d,dhc_s,cs,cl,dq_bf,dk_bf,dv_bf,db_out,dg_out,dA_out,ddt_out,H_k,H_v,D_k,D_v,sc,l2n,gk,bsig,bsc,fp8,iof); \
}

#define DEF_BWD_DQKG(NAME, MODE, DK, FP8TC) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* dO, \
    const void* w_d, const uint8_t* w_s, const void* T_d, const uint8_t* T_s, \
    const void* u_d, const uint8_t* u_s, const void* vn_d, const uint8_t* vn_s, \
    const void* dvn_d, const uint8_t* dvn_s, \
    const void* g_in, const float* g_last_in, const void* b_in, const float* A_log, const float* dt_bias, \
    const float* qr_in, const float* kr_in, \
    const uint8_t* hc_d, const uint8_t* hc_s, const uint8_t* dhc_d, const uint8_t* dhc_s, \
    const int64_t* cs, const int32_t* cl, \
    __nv_bfloat16* dq_bf, __nv_bfloat16* dk_bf, __nv_bfloat16* dv_bf, \
    void* db_out, void* dg_out, float* dA_out, float* ddt_out, \
    int H_k, int H_v, int D_k, int D_v, float sc, int l2n, int gk, int bsig, float bsc, int fp8, int iof \
) { \
    chunk_bwd_dqkg_dv_impl<MODE, DK, FP8TC>(q,k,v,dO,w_d,w_s,T_d,T_s,u_d,u_s,vn_d,vn_s,dvn_d,dvn_s,g_in,g_last_in,b_in,A_log,dt_bias,qr_in,kr_in,hc_d,hc_s,dhc_d,dhc_s,cs,cl,dq_bf,dk_bf,dv_bf,db_out,dg_out,dA_out,ddt_out,H_k,H_v,D_k,D_v,sc,l2n,gk,bsig,bsc,fp8,iof); \
}

DEF_BWD_DQKG(gdn_bwd_dqkg_dk64,      0,  64, 0)
DEF_BWD_DQKG(gdn_bwd_dqkg_dk64_fp8,  0,  64, 1)
DEF_BWD_DQKG(gdn_bwd_dqkg_dk128,     0, 128, 0)
DEF_BWD_DQKG(gdn_bwd_dqkg_dk128_fp8, 0, 128, 1)
DEF_BWD_DQKG(gdn_bwd_dqkg_dk256,     0, 256, 0)

DEF_BWD_DQKG(kda_bwd_dqkg_dk64,      1,  64, 0)
DEF_BWD_DQKG(kda_bwd_dqkg_dk64_fp8,  1,  64, 1)
DEF_BWD_DQKG(kda_bwd_dqkg_dk128,     1, 128, 0)
DEF_BWD_DQKG(kda_bwd_dqkg_dk128_fp8, 1, 128, 1)

DEF_BWD_DQKG_LB(ssd_bwd_dqkg_dk64,      2,  64, 0, 2)
DEF_BWD_DQKG_LB(ssd_bwd_dqkg_dk64_fp8,  2,  64, 1, 2)
DEF_BWD_DQKG(ssd_bwd_dqkg_dk128,        2, 128, 0)
DEF_BWD_DQKG_LB(ssd_bwd_dqkg_dk128_fp8, 2, 128, 1, 2)
DEF_BWD_DQKG(ssd_bwd_dqkg_dk256,        2, 256, 0)
