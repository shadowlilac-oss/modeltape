#pragma once
 // Shared SM121A Q/K L2Norm & rstd tile loaders and chunk gate/beta cumsum loaders.

#include "linear_attn/common/la_quant_tiles.cuh"

template <int DK_MAX>
__device__ __forceinline__ void load_qk_l2norm_smem(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* s_dst,
    float* __restrict__ rstd_out,
    int64_t t_start, int c_len, int h_k, int H_k, int D_k,
    int do_l2norm, float mul_scale, int save_rstd
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int sub_r = lane >> 2;
    int sub_l = lane & 3;
    constexpr int VEC8_PER_ROW = DK_MAX >> 3;
    int nwarps = blockDim.x >> 5;

    for (int pass = 0; pass < 2; ++pass) {
        if (nwarps == 8 && pass == 1) break;
        if (nwarps == 4 && wid >= 4) break;
        int r = (nwarps == 8) ? (wid * 8 + sub_r) : (wid * 16 + pass * 8 + sub_r);
        float sq = 0.0f;
        u32x4 regs[VEC8_PER_ROW / 4];
        if (r < c_len) {
            const __nv_bfloat16* row_ptr = src + ((t_start + r) * H_k + h_k) * D_k;
            const bool fast8 = ((D_k & 7) == 0) && (((uintptr_t)src & 15u) == 0u);
            if (fast8) {
                #pragma unroll
                for (int i = 0; i < VEC8_PER_ROW / 4; ++i) {
                    int c = (i * 4 + sub_l) * 8;
                    if (c < D_k) {
                        u32x4 p = ld_global_128_ef(row_ptr + c);
                        regs[i] = p;
                        if (do_l2norm) {
                            float f0, f1;
                            bf16x2_to_f32x2(p.x0, f0, f1);
                            sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
                            bf16x2_to_f32x2(p.x1, f0, f1);
                            sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
                            bf16x2_to_f32x2(p.x2, f0, f1);
                            sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
                            bf16x2_to_f32x2(p.x3, f0, f1);
                            sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
                        }
                    } else {
                        regs[i] = {0, 0, 0, 0};
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < VEC8_PER_ROW / 4; ++i) {
                    int c = (i * 4 + sub_l) * 8;
                    if (c < D_k) {
                        u32x4 p = load_bf16_vec8(row_ptr, c, D_k);
                        regs[i] = p;
                        if (do_l2norm) {
                            float f0, f1;
                            bf16x2_to_f32x2(p.x0, f0, f1);
                            sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
                            bf16x2_to_f32x2(p.x1, f0, f1);
                            sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
                            bf16x2_to_f32x2(p.x2, f0, f1);
                            sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
                            bf16x2_to_f32x2(p.x3, f0, f1);
                            sq = __fmaf_rn(f0, f0, __fmaf_rn(f1, f1, sq));
                        }
                    } else {
                        regs[i] = {0, 0, 0, 0};
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < VEC8_PER_ROW / 4; ++i) regs[i] = {0, 0, 0, 0};
        }
        float sc = mul_scale;
        if (do_l2norm) {
            sq = quad_reduce_sum(sq);
            float rstd = fast_rsqrt_f32(sq + 1e-6f);
            if (r < c_len && save_rstd && rstd_out != nullptr && sub_l == 0) {
                rstd_out[(t_start + r) * H_k + h_k] = rstd;
            }
            sc *= rstd;
        }
        #pragma unroll
        for (int i = 0; i < VEC8_PER_ROW / 4; ++i) {
            int c = (i * 4 + sub_l) * 8;
            uint32_t* dp = reinterpret_cast<uint32_t*>(s_dst + swz_idx<DK_MAX>(r, c));
            if (r < c_len && sc != 1.0f && c < D_k) {
                float a, b;
                bf16x2_to_f32x2(regs[i].x0, a, b);
                dp[0] = f32x2_to_bf16x2(a * sc, b * sc);
                bf16x2_to_f32x2(regs[i].x1, a, b);
                dp[1] = f32x2_to_bf16x2(a * sc, b * sc);
                bf16x2_to_f32x2(regs[i].x2, a, b);
                dp[2] = f32x2_to_bf16x2(a * sc, b * sc);
                bf16x2_to_f32x2(regs[i].x3, a, b);
                dp[3] = f32x2_to_bf16x2(a * sc, b * sc);
            } else {
                dp[0] = regs[i].x0;
                dp[1] = regs[i].x1;
                dp[2] = regs[i].x2;
                dp[3] = regs[i].x3;
            }
        }
    }
}

template <int DK_MAX, bool LEAN = false>
__device__ __forceinline__ void load_qk_rstd_smem(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* s_dst,
    const float* __restrict__ rstd_in,
    int64_t t_start, int c_len, int h_k, int H_k, int D_k,
    float mul_scale, const float* s_G_scalar = nullptr, int g_fuse_mode = 0, int last_r = 0
) {
    int tid = threadIdx.x;
    constexpr int VEC8 = DK_MAX >> 3;
    int total = 64 * VEC8;
    if constexpr (LEAN) {
        #pragma unroll 1
        for (int idx = tid; idx < total; idx += blockDim.x) {
            int r = idx / VEC8;
            int c = (idx - r * VEC8) * 8;
            __nv_bfloat16* dst_s = s_dst + swz_idx<DK_MAX>(r, c);
            uint32_t* dp = reinterpret_cast<uint32_t*>(dst_s);
            if (r < c_len && c < D_k) {
                load_bf16_vec8_to_smem(dst_s, src + ((t_start + r) * H_k + h_k) * D_k, c, D_k);
                float sc = mul_scale * ((rstd_in != nullptr) ? rstd_in[(t_start + r) * H_k + h_k] : 1.0f);
                if (g_fuse_mode == 1) sc *= fast_ex2_f32(s_G_scalar[r]);
                else if (g_fuse_mode == 2) sc *= fast_ex2_f32(s_G_scalar[last_r] - s_G_scalar[r]);
                if (sc != 1.0f) {
                    float a, b;
                    bf16x2_to_f32x2(dp[0], a, b);
                    dp[0] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[1], a, b);
                    dp[1] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[2], a, b);
                    dp[2] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[3], a, b);
                    dp[3] = f32x2_to_bf16x2(a * sc, b * sc);
                }
            } else {
                dp[0] = 0;
                dp[1] = 0;
                dp[2] = 0;
                dp[3] = 0;
            }
        }
        return;
    }
    if (((D_k & 7) == 0) && (((uintptr_t)src & 15u) == 0u)) {
        for (int idx = tid; idx < total; idx += blockDim.x) {
            int r = idx / VEC8;
            int c = (idx - r * VEC8) * 8;
            uint32_t* dp = reinterpret_cast<uint32_t*>(s_dst + swz_idx<DK_MAX>(r, c));
            if (r < c_len && c < D_k) {
                u32x4 p = ld_global_128_ef(src + ((t_start + r) * H_k + h_k) * D_k + c);
                float sc = mul_scale * ((rstd_in != nullptr) ? rstd_in[(t_start + r) * H_k + h_k] : 1.0f);
                if (g_fuse_mode == 1) sc *= fast_ex2_f32(s_G_scalar[r]);
                else if (g_fuse_mode == 2) sc *= fast_ex2_f32(s_G_scalar[last_r] - s_G_scalar[r]);
                if (sc != 1.0f) {
                    float a, b;
                    bf16x2_to_f32x2(p.x0, a, b);
                    dp[0] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(p.x1, a, b);
                    dp[1] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(p.x2, a, b);
                    dp[2] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(p.x3, a, b);
                    dp[3] = f32x2_to_bf16x2(a * sc, b * sc);
                } else {
                    dp[0] = p.x0;
                    dp[1] = p.x1;
                    dp[2] = p.x2;
                    dp[3] = p.x3;
                }
            } else {
                dp[0] = 0;
                dp[1] = 0;
                dp[2] = 0;
                dp[3] = 0;
            }
        }
    } else {
        #pragma unroll 1
        for (int idx = tid; idx < total; idx += blockDim.x) {
            int r = idx / VEC8;
            int c = (idx - r * VEC8) * 8;
            __nv_bfloat16* dst_s = s_dst + swz_idx<DK_MAX>(r, c);
            uint32_t* dp = reinterpret_cast<uint32_t*>(dst_s);
            if (r < c_len && c < D_k) {
                load_bf16_vec8_to_smem(dst_s, src + ((t_start + r) * H_k + h_k) * D_k, c, D_k);
                float sc = mul_scale * ((rstd_in != nullptr) ? rstd_in[(t_start + r) * H_k + h_k] : 1.0f);
                if (g_fuse_mode == 1) sc *= fast_ex2_f32(s_G_scalar[r]);
                else if (g_fuse_mode == 2) sc *= fast_ex2_f32(s_G_scalar[last_r] - s_G_scalar[r]);
                if (sc != 1.0f) {
                    float a, b;
                    bf16x2_to_f32x2(dp[0], a, b);
                    dp[0] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[1], a, b);
                    dp[1] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[2], a, b);
                    dp[2] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[3], a, b);
                    dp[3] = f32x2_to_bf16x2(a * sc, b * sc);
                }
            } else {
                dp[0] = 0;
                dp[1] = 0;
                dp[2] = 0;
                dp[3] = 0;
            }
        }
    }
}

template <int MODE, int DK_MAX>
__device__ __forceinline__ void load_gate_beta_chunk(
    const void* __restrict__ g_in,
    const void* __restrict__ beta_in,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    float* s_G,
    float* s_beta,
    int64_t t_start, int c_len, int h_v, int H_v, int D_k,
    int use_gate_in_kernel, int use_beta_sigmoid, float beta_scale, int io_flags
) {
    int tid = threadIdx.x;
    int g_bf16 = io_flags & IO_G_BF16;
    int b_bf16 = io_flags & IO_B_BF16;

    if (s_beta != nullptr) {
        if (tid < 64) {
            float bv = 0.0f;
            if (tid < c_len) {
                if (beta_in != nullptr) {
                    bv = read_f32_or_bf16(beta_in, (t_start + tid) * H_v + h_v, b_bf16);
                    if (use_beta_sigmoid) bv = beta_scale * fast_sigmoid_f32(bv);
                } else if constexpr (MODE == 2) {
                    bv = 1.0f;
                }
            }
            s_beta[tid] = bv;
        }
    }

    if constexpr (MODE != 1) {
        if (tid < 64) {
            float gv = 0.0f;
            if (tid < c_len && g_in != nullptr) {
                gv = read_f32_or_bf16(g_in, (t_start + tid) * H_v + h_v, g_bf16);
                if (use_gate_in_kernel) {
                    float a = (A_log != nullptr) ? -expf(A_log[h_v]) : -1.0f;
                    float b = (dt_bias != nullptr) ? dt_bias[h_v] : 0.0f;
                    gv = a * safe_softplus_f32(gv + b);
                }
            }
            s_G[tid] = gv * LOG2E_F;
        }
        __syncthreads();
        if (tid == 0) {
            float acc = 0.0f;
            for (int i = 0; i < 64; ++i) {
                acc += s_G[i];
                s_G[i] = acc;
            }
        }
    } else {
        float a = (use_gate_in_kernel && A_log != nullptr) ? -expf(A_log[h_v]) : -1.0f;
        constexpr int VEC4 = DK_MAX >> 2;
        int total_v4 = 64 * VEC4;
        for (int idx = tid; idx < total_v4; idx += blockDim.x) {
            int r = idx / VEC4;
            int c = (idx - r * VEC4) * 4;
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f;
            if (r < c_len && c < D_k && g_in != nullptr) {
                int64_t g_off = ((t_start + r) * H_v + h_v) * D_k + c;
                if (g_bf16) {
                    const __nv_bfloat16* gb = reinterpret_cast<const __nv_bfloat16*>(g_in);
                    if (((D_k & 3) == 0) && (((uintptr_t)gb & 7u) == 0u)) {
                        uint2 gp = *reinterpret_cast<const uint2*>(gb + g_off);
                        bf16x2_to_f32x2(gp.x, g0, g1);
                        bf16x2_to_f32x2(gp.y, g2, g3);
                    } else {
                        g0 = __bfloat162float(gb[g_off]);
                        g1 = (c + 1 < D_k) ? __bfloat162float(gb[g_off + 1]) : 0.0f;
                        g2 = (c + 2 < D_k) ? __bfloat162float(gb[g_off + 2]) : 0.0f;
                        g3 = (c + 3 < D_k) ? __bfloat162float(gb[g_off + 3]) : 0.0f;
                    }
                } else {
                    const float* gf = reinterpret_cast<const float*>(g_in);
                    if (((D_k & 3) == 0) && (((uintptr_t)gf & 15u) == 0u)) {
                        u32x4 gp = ld_global_128_ef(gf + g_off);
                        g0 = __uint_as_float(gp.x0);
                        g1 = __uint_as_float(gp.x1);
                        g2 = __uint_as_float(gp.x2);
                        g3 = __uint_as_float(gp.x3);
                    } else {
                        g0 = gf[g_off];
                        g1 = (c + 1 < D_k) ? gf[g_off + 1] : 0.0f;
                        g2 = (c + 2 < D_k) ? gf[g_off + 2] : 0.0f;
                        g3 = (c + 3 < D_k) ? gf[g_off + 3] : 0.0f;
                    }
                }
                if (use_gate_in_kernel) {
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
                    g0 = a * safe_softplus_f32(g0 + b0);
                    g1 = a * safe_softplus_f32(g1 + b1);
                    g2 = a * safe_softplus_f32(g2 + b2);
                    g3 = a * safe_softplus_f32(g3 + b3);
                }
                g0 *= LOG2E_F;
                g1 *= LOG2E_F;
                g2 *= LOG2E_F;
                g3 *= LOG2E_F;
            }
            float* dp = s_G + kda_g_idx<DK_MAX>(r, c);
            dp[0] = g0;
            dp[1] = g1;
            dp[2] = g2;
            dp[3] = g3;
        }
        __syncthreads();
        for (int d = tid; d < DK_MAX; d += blockDim.x) {
            float acc = 0.0f;
            for (int r = 0; r < 64; ++r) {
                int id = kda_g_idx<DK_MAX>(r, d);
                acc += s_G[id];
                s_G[id] = acc;
            }
        }
    }
    __syncthreads();
}
