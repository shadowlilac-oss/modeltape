#pragma once
 // Stage B3 Phase C2 fragment pre-scaling and Phase C3 epilogue:
 // dbeta output, fused L2Norm-Bwd + 128-bit dq/dk store, exact reverse-cumsum dG, dA_log & ddt_bias.

#include "linear_attn/common/la_quant_tiles.cuh"

template <int MODE, int DK_MAX, int NK_W, int NK_DW>
__device__ __forceinline__ float bwd_dqkg_scale_frags(
    const __nv_bfloat16* s_K,
    const float* s_G_c,
    const float* s_G_last,
    const float* s_beta,
    float* s_dbeta,
    float* s_dG_last,
    float (&frag_dQg)[NK_W][4], float (&frag_dW)[NK_DW][4], float (&frag_dKdec)[NK_W][4],
    int c_len, int last_r, int D_k, float scale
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

    float db0 = 0.0f, db1 = 0.0f;
    float dg_last_kdec_s = 0.0f;
    #pragma unroll
    for (int lk = 0; lk < NK_W; ++lk) {
        int nk = nk_base + lk;
        int d0_c = nk * 8 + 2 * t4, d1_c = d0_c + 1;
        float e0_0, e0_1, e1_0, e1_1, ed0_0, ed0_1, ed1_0, ed1_1;
        if constexpr (MODE != 1) {
            float g0 = s_G_c[i0], g1 = s_G_c[i1], gl = s_G_c[last_r];
            e0_0 = e0_1 = fast_ex2_f32(g0);
            e1_0 = e1_1 = fast_ex2_f32(g1);
            ed0_0 = ed0_1 = fast_ex2_f32(gl - g0);
            ed1_0 = ed1_1 = fast_ex2_f32(gl - g1);
        } else {
            float g00 = s_G_c[kda_g_idx<DK_MAX>(i0, d0_c)], g01 = s_G_c[kda_g_idx<DK_MAX>(i0, d1_c)];
            float g10 = s_G_c[kda_g_idx<DK_MAX>(i1, d0_c)], g11 = s_G_c[kda_g_idx<DK_MAX>(i1, d1_c)];
            float gl0 = s_G_last[d0_c], gl1 = s_G_last[d1_c];
            e0_0 = fast_ex2_f32(g00);
            e0_1 = fast_ex2_f32(g01);
            e1_0 = fast_ex2_f32(g10);
            e1_1 = fast_ex2_f32(g11);
            ed0_0 = fast_ex2_f32(gl0 - g00);
            ed0_1 = fast_ex2_f32(gl1 - g01);
            ed1_0 = fast_ex2_f32(gl0 - g10);
            ed1_1 = fast_ex2_f32(gl1 - g11);
        }
        frag_dQg[lk][0] *= scale * e0_0;
        frag_dQg[lk][1] *= scale * e0_1;
        frag_dQg[lk][2] *= scale * e1_0;
        frag_dQg[lk][3] *= scale * e1_1;

        frag_dKdec[lk][0] *= ed0_0;
        frag_dKdec[lk][1] *= ed0_1;
        frag_dKdec[lk][2] *= ed1_0;
        frag_dKdec[lk][3] *= ed1_1;

        float k00 = (d0_c < D_k && i0 < c_len) ? __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d0_c)]) : 0.0f;
        float k01 = (d1_c < D_k && i0 < c_len) ? __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d1_c)]) : 0.0f;
        float k10 = (d0_c < D_k && i1 < c_len) ? __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d0_c)]) : 0.0f;
        float k11 = (d1_c < D_k && i1 < c_len) ? __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d1_c)]) : 0.0f;
        if constexpr (MODE != 1) {
            dg_last_kdec_s = __fmaf_rn(k00, frag_dKdec[lk][0], __fmaf_rn(k01, frag_dKdec[lk][1], dg_last_kdec_s));
            dg_last_kdec_s = __fmaf_rn(k10, frag_dKdec[lk][2], __fmaf_rn(k11, frag_dKdec[lk][3], dg_last_kdec_s));
        } else {
            if (d0_c < D_k) atomicAdd(&s_dG_last[d0_c], k00 * frag_dKdec[lk][0] + k10 * frag_dKdec[lk][2]);
            if (d1_c < D_k) atomicAdd(&s_dG_last[d1_c], k01 * frag_dKdec[lk][1] + k11 * frag_dKdec[lk][3]);
        }
        if constexpr (MODE != 2) {
            db0 = __fmaf_rn(frag_dW[lk][0], k00 * e0_0, __fmaf_rn(frag_dW[lk][1], k01 * e0_1, db0));
            db1 = __fmaf_rn(frag_dW[lk][2], k10 * e1_0, __fmaf_rn(frag_dW[lk][3], k11 * e1_1, db1));
            float b0 = s_beta[i0], b1 = s_beta[i1];
            frag_dW[lk][0] *= b0 * e0_0;
            frag_dW[lk][1] *= b0 * e0_1;
            frag_dW[lk][2] *= b1 * e1_0;
            frag_dW[lk][3] *= b1 * e1_1;
        }
    }
    if constexpr (MODE != 2) {
        db0 = quad_reduce_sum(db0);
        db1 = quad_reduce_sum(db1);
        if (t4 == 0) {
            if (i0 < c_len) atomicAdd(&s_dbeta[i0], db0);
            if (i1 < c_len) atomicAdd(&s_dbeta[i1], db1);
        }
    }
    return dg_last_kdec_s;
}

template <int MODE, int DK_MAX, int NK_W, int NK_DW>
__device__ __forceinline__ void bwd_dqkg_epilogue(
    const void* __restrict__ g_in,
    const void* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const float* __restrict__ q_rstd_in,
    const float* __restrict__ k_rstd_in,
    __nv_bfloat16* __restrict__ dq_out_bf,
    __nv_bfloat16* __restrict__ dk_out_bf,
    void* __restrict__ dbeta_out,
    void* __restrict__ dg_out,
    float* __restrict__ dA_log_out,
    float* __restrict__ ddt_bias_out,
    __nv_bfloat16* s_W,
    __nv_bfloat16* s_K,
    float* s_A,
    float* s_G_c,
    float* s_dbeta,
    const float* s_dbeta_ssd,
    float* s_dG_last,
    float (&frag_dQg)[NK_W][4], float (&frag_dW)[NK_DW][4], float (&frag_dKdec)[NK_W][4],
    float dg_last_kdec_s,
    int64_t t_start, int c_len, int last_r, int h_k, int h_v, int H_k, int H_v, int D_k,
    int use_qk_l2norm, int use_gate_in_kernel, int use_beta_sigmoid, float beta_scale, int io_flags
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

    if constexpr (MODE != 2) {
        if (dbeta_out != nullptr && tid < c_len) {
            float db = s_dbeta[tid];
            if (use_beta_sigmoid && beta_in != nullptr) {
                float bx = read_f32_or_bf16(beta_in, (t_start + tid) * H_v + h_v, io_flags & IO_B_BF16);
                float br = expf(-fabsf(bx));
                float inv = 1.0f / (1.0f + br);
                db = db * beta_scale * br * inv * inv;
            }
            write_f32_or_bf16(dbeta_out, (t_start + tid) * H_v + h_v, db, io_flags & IO_DB_BF16);
        }
    } else if (beta_in != nullptr && dbeta_out != nullptr && tid < c_len) {
        float db = s_dbeta_ssd[tid];
        if (use_beta_sigmoid) {
            float bx = read_f32_or_bf16(beta_in, (t_start + tid) * H_v + h_v, io_flags & IO_B_BF16);
            float br = expf(-fabsf(bx));
            float inv = 1.0f / (1.0f + br);
            db = db * beta_scale * br * inv * inv;
        }
        write_f32_or_bf16(dbeta_out, (t_start + tid) * H_v + h_v, db, io_flags & IO_DB_BF16);
    }
    __syncthreads();
    if constexpr (MODE != 1) {
        if (tid < 64) s_dbeta[tid] = 0.0f;
    }
    float* s_dot_q = s_A;
    float* s_dot_k = s_A + 64;
    if (tid < 128) s_A[tid] = 0.0f;
    __syncthreads();

    float dg_s0 = 0.0f, dg_s1 = 0.0f;
    float dot_q0 = 0.0f, dot_q1 = 0.0f, dot_k0 = 0.0f, dot_k1 = 0.0f;
    bool fuse_l2_here = (use_qk_l2norm && (H_v == H_k));

    #pragma unroll
    for (int lk = 0; lk < NK_W; ++lk) {
        int nk = nk_base + lk;
        int d0_c = nk * 8 + 2 * t4, d1_c = d0_c + 1;
        if (d0_c < D_k) {
            if (i0 < c_len) {
                float q00 = __bfloat162float(s_W[swz_idx<DK_MAX>(i0, d0_c)]);
                float q01 = __bfloat162float(s_W[swz_idx<DK_MAX>(i0, d1_c)]);
                float k00 = __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d0_c)]);
                float k01 = __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d1_c)]);
                float dq00 = frag_dQg[lk][0], dq01 = frag_dQg[lk][1];
                float dw00 = 0.0f, dw01 = 0.0f;
                if constexpr (MODE != 2) {
                    dw00 = frag_dW[lk][0];
                    dw01 = frag_dW[lk][1];
                }
                float dk00 = dw00 + frag_dKdec[lk][0];
                float dk01 = dw01 + frag_dKdec[lk][1];
                float g00 = q00 * dq00 + k00 * (dw00 - frag_dKdec[lk][0]);
                float g01 = q01 * dq01 + k01 * (dw01 - frag_dKdec[lk][1]);
                if constexpr (MODE != 1) {
                    dg_s0 += g00 + g01;
                } else {
                    s_G_c[kda_g_idx<DK_MAX>(i0, d0_c)] = g00;
                    s_G_c[kda_g_idx<DK_MAX>(i0, d1_c)] = g01;
                }
                frag_dKdec[lk][0] = dk00;
                frag_dKdec[lk][1] = dk01;
                if (fuse_l2_here) {
                    dot_q0 = __fmaf_rn(dq00, q00, __fmaf_rn(dq01, q01, dot_q0));
                    dot_k0 = __fmaf_rn(dk00, k00, __fmaf_rn(dk01, k01, dot_k0));
                }
            } else if constexpr (MODE == 1) {
                s_G_c[kda_g_idx<DK_MAX>(i0, d0_c)] = 0.0f;
                s_G_c[kda_g_idx<DK_MAX>(i0, d1_c)] = 0.0f;
            }
            if (i1 < c_len) {
                float q10 = __bfloat162float(s_W[swz_idx<DK_MAX>(i1, d0_c)]);
                float q11 = __bfloat162float(s_W[swz_idx<DK_MAX>(i1, d1_c)]);
                float k10 = __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d0_c)]);
                float k11 = __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d1_c)]);
                float dq10 = frag_dQg[lk][2], dq11 = frag_dQg[lk][3];
                float dw10 = 0.0f, dw11 = 0.0f;
                if constexpr (MODE != 2) {
                    dw10 = frag_dW[lk][2];
                    dw11 = frag_dW[lk][3];
                }
                float dk10 = dw10 + frag_dKdec[lk][2];
                float dk11 = dw11 + frag_dKdec[lk][3];
                float g10 = q10 * dq10 + k10 * (dw10 - frag_dKdec[lk][2]);
                float g11 = q11 * dq11 + k11 * (dw11 - frag_dKdec[lk][3]);
                if constexpr (MODE != 1) {
                    dg_s1 += g10 + g11;
                } else {
                    s_G_c[kda_g_idx<DK_MAX>(i1, d0_c)] = g10;
                    s_G_c[kda_g_idx<DK_MAX>(i1, d1_c)] = g11;
                }
                frag_dKdec[lk][2] = dk10;
                frag_dKdec[lk][3] = dk11;
                if (fuse_l2_here) {
                    dot_q1 = __fmaf_rn(dq10, q10, __fmaf_rn(dq11, q11, dot_q1));
                    dot_k1 = __fmaf_rn(dk10, k10, __fmaf_rn(dk11, k11, dot_k1));
                }
            } else if constexpr (MODE == 1) {
                s_G_c[kda_g_idx<DK_MAX>(i1, d0_c)] = 0.0f;
                s_G_c[kda_g_idx<DK_MAX>(i1, d1_c)] = 0.0f;
            }
        }
    }

    if (fuse_l2_here) {
        dot_q0 = quad_reduce_sum(dot_q0);
        dot_q1 = quad_reduce_sum(dot_q1);
        dot_k0 = quad_reduce_sum(dot_k0);
        dot_k1 = quad_reduce_sum(dot_k1);
        if (t4 == 0) {
            if (i0 < c_len) {
                atomicAdd(&s_dot_q[i0], dot_q0);
                atomicAdd(&s_dot_k[i0], dot_k0);
            }
            if (i1 < c_len) {
                atomicAdd(&s_dot_q[i1], dot_q1);
                atomicAdd(&s_dot_k[i1], dot_k1);
            }
        }
        __syncthreads();
    }

     // Stage final BF16 dq/dk IN-PLACE into dead s_W & s_K -> coalesced 128-bit STG.128!
    {
        float rq0 = (fuse_l2_here && i0 < c_len && q_rstd_in != nullptr) ? q_rstd_in[(t_start + i0) * H_k + h_k] : 1.0f;
        float rq1 = (fuse_l2_here && i1 < c_len && q_rstd_in != nullptr) ? q_rstd_in[(t_start + i1) * H_k + h_k] : 1.0f;
        float rk0 = (fuse_l2_here && i0 < c_len && k_rstd_in != nullptr) ? k_rstd_in[(t_start + i0) * H_k + h_k] : 1.0f;
        float rk1 = (fuse_l2_here && i1 < c_len && k_rstd_in != nullptr) ? k_rstd_in[(t_start + i1) * H_k + h_k] : 1.0f;
        float dq_dot0 = fuse_l2_here ? s_dot_q[i0] : 0.0f;
        float dq_dot1 = fuse_l2_here ? s_dot_q[i1] : 0.0f;
        float dk_dot0 = fuse_l2_here ? s_dot_k[i0] : 0.0f;
        float dk_dot1 = fuse_l2_here ? s_dot_k[i1] : 0.0f;

        #pragma unroll
        for (int lk = 0; lk < NK_W; ++lk) {
            int nk = nk_base + lk;
            int d0_c = nk * 8 + 2 * t4, d1_c = d0_c + 1;
            if (d0_c < D_k) {
                if (i0 < c_len) {
                    float dq00 = frag_dQg[lk][0], dq01 = frag_dQg[lk][1];
                    float dk00 = frag_dKdec[lk][0], dk01 = frag_dKdec[lk][1];
                    if (fuse_l2_here) {
                        dq00 = (dq00 - dq_dot0 * __bfloat162float(s_W[swz_idx<DK_MAX>(i0, d0_c)])) * rq0;
                        dq01 = (dq01 - dq_dot0 * __bfloat162float(s_W[swz_idx<DK_MAX>(i0, d1_c)])) * rq0;
                        dk00 = (dk00 - dk_dot0 * __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d0_c)])) * rk0;
                        dk01 = (dk01 - dk_dot0 * __bfloat162float(s_K[swz_idx<DK_MAX>(i0, d1_c)])) * rk0;
                    }
                    *reinterpret_cast<uint32_t*>(s_W + swz_idx<DK_MAX>(i0, d0_c)) = f32x2_to_bf16x2(dq00, dq01);
                    *reinterpret_cast<uint32_t*>(s_K + swz_idx<DK_MAX>(i0, d0_c)) = f32x2_to_bf16x2(dk00, dk01);
                }
                if (i1 < c_len) {
                    float dq10 = frag_dQg[lk][2], dq11 = frag_dQg[lk][3];
                    float dk10 = frag_dKdec[lk][2], dk11 = frag_dKdec[lk][3];
                    if (fuse_l2_here) {
                        dq10 = (dq10 - dq_dot1 * __bfloat162float(s_W[swz_idx<DK_MAX>(i1, d0_c)])) * rq1;
                        dq11 = (dq11 - dq_dot1 * __bfloat162float(s_W[swz_idx<DK_MAX>(i1, d1_c)])) * rq1;
                        dk10 = (dk10 - dk_dot1 * __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d0_c)])) * rk1;
                        dk11 = (dk11 - dk_dot1 * __bfloat162float(s_K[swz_idx<DK_MAX>(i1, d1_c)])) * rk1;
                    }
                    *reinterpret_cast<uint32_t*>(s_W + swz_idx<DK_MAX>(i1, d0_c)) = f32x2_to_bf16x2(dq10, dq11);
                    *reinterpret_cast<uint32_t*>(s_K + swz_idx<DK_MAX>(i1, d0_c)) = f32x2_to_bf16x2(dk10, dk11);
                }
            }
        }
        __syncthreads();
        int total_v8 = c_len * (DK_MAX >> 3);
        for (int idx = tid; idx < total_v8; idx += 256) {
            int r = idx / (DK_MAX >> 3);
            int c = (idx % (DK_MAX >> 3)) * 8;
            if (c < D_k) {
                int64_t row_off = ((t_start + r) * H_v + h_v) * D_k;
                if (dq_out_bf != nullptr) store_bf16_vec8_from_smem(dq_out_bf + row_off, c, D_k, s_W + swz_idx<DK_MAX>(r, c));
                if (dk_out_bf != nullptr) store_bf16_vec8_from_smem(dk_out_bf + row_off, c, D_k, s_K + swz_idx<DK_MAX>(r, c));
            }
        }
    }

     // Reverse cumsum exact dG -> dg_out (direct BF16 or FP32!)
    if constexpr (MODE != 1) {
        dg_s0 = quad_reduce_sum(dg_s0);
        dg_s1 = quad_reduce_sum(dg_s1);
        if (t4 == 0) {
            if (i0 < c_len) atomicAdd(&s_dbeta[i0], dg_s0);
            if (i1 < c_len) atomicAdd(&s_dbeta[i1], dg_s1);
        }
        dg_last_kdec_s = warp_reduce_sum(dg_last_kdec_s);
        if (lane == 0) atomicAdd(&s_dG_last[0], dg_last_kdec_s);
        __syncthreads();
        if (tid == 0) {
            float bnd = 0.0f;
            for (int d = 0; d < D_k; ++d) bnd += s_dG_last[d];
            s_dbeta[last_r] += bnd;
            float acc = 0.0f;
            for (int r = last_r; r >= 0; --r) {
                acc += s_dbeta[r];
                s_dbeta[r] = acc;
            }
        }
        __syncthreads();
        if (dg_out != nullptr && tid < c_len) {
            float dg_v = s_dbeta[tid];
            if (use_gate_in_kernel && g_in != nullptr) {
                float gx = read_f32_or_bf16(g_in, (t_start + tid) * H_v + h_v, io_flags & IO_G_BF16);
                float a_neg = (A_log != nullptr) ? -expf(A_log[h_v]) : -1.0f;
                float b_v = (dt_bias != nullptr) ? dt_bias[h_v] : 0.0f;
                float sp = safe_softplus_f32(gx + b_v);
                float sig = fast_sigmoid_f32(gx + b_v);
                float d_raw = dg_v * a_neg * sig;
                write_f32_or_bf16(dg_out, (t_start + tid) * H_v + h_v, d_raw, io_flags & IO_DG_BF16);
                if (dA_log_out != nullptr) atomicAdd(&dA_log_out[h_v], dg_v * a_neg * sp);
                if (ddt_bias_out != nullptr) atomicAdd(&ddt_bias_out[h_v], d_raw);
            } else {
                write_f32_or_bf16(dg_out, (t_start + tid) * H_v + h_v, dg_v, io_flags & IO_DG_BF16);
            }
        }
    } else {
        __syncthreads();
        for (int d = tid; d < D_k; d += 256) {
            int last_id = kda_g_idx<DK_MAX>(last_r, d);
            s_G_c[last_id] += s_dG_last[d];
            float acc = 0.0f;
            for (int r = last_r; r >= 0; --r) {
                int id = kda_g_idx<DK_MAX>(r, d);
                acc += s_G_c[id];
                s_G_c[id] = acc;
            }
        }
        __syncthreads();
        float a_neg = (use_gate_in_kernel && A_log != nullptr) ? -expf(A_log[h_v]) : -1.0f;
        float dA_acc = 0.0f;
        constexpr int VEC4 = DK_MAX >> 2;
        int total_v4 = c_len * VEC4;
        for (int idx = tid; idx < total_v4; idx += 256) {
            int r = idx / VEC4;
            int c = (idx - r * VEC4) * 4;
            if (c < D_k) {
                float* gp = s_G_c + kda_g_idx<DK_MAX>(r, c);
                float o0 = gp[0], o1 = gp[1], o2 = gp[2], o3 = gp[3];
                int64_t g_off = ((t_start + r) * H_v + h_v) * D_k + c;
                if (use_gate_in_kernel && g_in != nullptr) {
                    float gx0 = 0.0f, gx1 = 0.0f, gx2 = 0.0f, gx3 = 0.0f;
                    if (io_flags & IO_G_BF16) {
                        const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(g_in);
                        if (((D_k & 3) == 0) && (((uintptr_t)gb & 7u) == 0u)) {
                            uint2 gpk = *reinterpret_cast<const uint2*>(gb + g_off);
                            bf16x2_to_f32x2(gpk.x, gx0, gx1);
                            bf16x2_to_f32x2(gpk.y, gx2, gx3);
                        } else {
                            gx0 = __bfloat162float(gb[g_off]);
                            gx1 = (c + 1 < D_k) ? __bfloat162float(gb[g_off + 1]) : 0.0f;
                            gx2 = (c + 2 < D_k) ? __bfloat162float(gb[g_off + 2]) : 0.0f;
                            gx3 = (c + 3 < D_k) ? __bfloat162float(gb[g_off + 3]) : 0.0f;
                        }
                    } else {
                        const float* gf = reinterpret_cast<const float*>(g_in);
                        if (((D_k & 3) == 0) && (((uintptr_t)gf & 15u) == 0u)) {
                            u32x4 gpk = ld_global_128_ef(gf + g_off);
                            gx0 = __uint_as_float(gpk.x0);
                            gx1 = __uint_as_float(gpk.x1);
                            gx2 = __uint_as_float(gpk.x2);
                            gx3 = __uint_as_float(gpk.x3);
                        } else {
                            gx0 = gf[g_off];
                            gx1 = (c + 1 < D_k) ? gf[g_off + 1] : 0.0f;
                            gx2 = (c + 2 < D_k) ? gf[g_off + 2] : 0.0f;
                            gx3 = (c + 3 < D_k) ? gf[g_off + 3] : 0.0f;
                        }
                    }
                    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                    if (dt_bias != nullptr) {
                        if (((D_k & 3) == 0) && (((uintptr_t)dt_bias & 15u) == 0u)) {
                            u32x4 bp = ld_global_128_ef(dt_bias + (int64_t)h_v * D_k + c);
                            b0 = __uint_as_float(bp.x0);
                            b1 = __uint_as_float(bp.x1);
                            b2 = __uint_as_float(bp.x2);
                            b3 = __uint_as_float(bp.x3);
                        } else {
                            b0 = dt_bias[(int64_t)h_v * D_k + c];
                            b1 = (c + 1 < D_k) ? dt_bias[(int64_t)h_v * D_k + c + 1] : 0.0f;
                            b2 = (c + 2 < D_k) ? dt_bias[(int64_t)h_v * D_k + c + 2] : 0.0f;
                            b3 = (c + 3 < D_k) ? dt_bias[(int64_t)h_v * D_k + c + 3] : 0.0f;
                        }
                    }
                    float x0 = gx0 + b0, x1 = gx1 + b1, x2 = gx2 + b2, x3 = gx3 + b3;
                    dA_acc += o0 * a_neg * safe_softplus_f32(x0)
                            + ((c + 1 < D_k) ? o1 * a_neg * safe_softplus_f32(x1) : 0.0f)
                            + ((c + 2 < D_k) ? o2 * a_neg * safe_softplus_f32(x2) : 0.0f)
                            + ((c + 3 < D_k) ? o3 * a_neg * safe_softplus_f32(x3) : 0.0f);
                    o0 = o0 * a_neg * fast_sigmoid_f32(x0);
                    o1 = o1 * a_neg * fast_sigmoid_f32(x1);
                    o2 = o2 * a_neg * fast_sigmoid_f32(x2);
                    o3 = o3 * a_neg * fast_sigmoid_f32(x3);
                    gp[0] = o0;
                    gp[1] = o1;
                    gp[2] = o2;
                    gp[3] = o3;
                }
                if (dg_out != nullptr) {
                    if (io_flags & IO_DG_BF16) {
                        __nv_bfloat16* dgb = reinterpret_cast<__nv_bfloat16*>(dg_out);
                        if (((D_k & 3) == 0) && (((uintptr_t)dgb & 7u) == 0u)) {
                            uint2 pk = make_uint2(f32x2_to_bf16x2(o0, o1), f32x2_to_bf16x2(o2, o3));
                            *reinterpret_cast<uint2*>(dgb + g_off) = pk;
                        } else {
                            dgb[g_off] = __float2bfloat16(o0);
                            if (c + 1 < D_k) dgb[g_off + 1] = __float2bfloat16(o1);
                            if (c + 2 < D_k) dgb[g_off + 2] = __float2bfloat16(o2);
                            if (c + 3 < D_k) dgb[g_off + 3] = __float2bfloat16(o3);
                        }
                    } else {
                        float* dgf = reinterpret_cast<float*>(dg_out);
                        if (((D_k & 3) == 0) && (((uintptr_t)dgf & 15u) == 0u)) {
                            u32x4 pack = {__float_as_uint(o0), __float_as_uint(o1), __float_as_uint(o2), __float_as_uint(o3)};
                            st_global_128_ef(dgf + g_off, pack);
                        } else {
                            dgf[g_off] = o0;
                            if (c + 1 < D_k) dgf[g_off + 1] = o1;
                            if (c + 2 < D_k) dgf[g_off + 2] = o2;
                            if (c + 3 < D_k) dgf[g_off + 3] = o3;
                        }
                    }
                }
            }
        }
        if (use_gate_in_kernel && dA_log_out != nullptr) {
            dA_acc = warp_reduce_sum(dA_acc);
            if (lane == 0) atomicAdd(&dA_log_out[h_v], dA_acc);
        }
        if (use_gate_in_kernel && ddt_bias_out != nullptr) {
            __syncthreads();
            for (int d = tid; d < D_k; d += 256) {
                float db_acc = 0.0f;
                for (int r = 0; r < c_len; ++r) db_acc += s_G_c[kda_g_idx<DK_MAX>(r, d)];
                atomicAdd(&ddt_bias_out[(int64_t)h_v * D_k + d], db_acc);
            }
        }
    }
}
