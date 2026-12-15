// SM121A (Blackwell GB10) Single-Pass Register-Cached 256-Bit RMSNorm & Residual+RMSNorm (Fwd + TMA UBLKRED Bwd).
// Zero duplicated PTX: reuses csrc/common/{ptx_mem,ptx_math,ptx_quant,reduce}.cuh. Strict 0-spill SM121A.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

__device__ __forceinline__ float mt_sum_sq_packed(const u32x8& v) {
    float a, b, sq = 0.0f;
    bf16x2_to_f32x2(v.x0, a, b); sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x1, a, b); sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x2, a, b); sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x3, a, b); sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x4, a, b); sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x5, a, b); sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x6, a, b); sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    bf16x2_to_f32x2(v.x7, a, b); sq = __fmaf_rn(a, a, __fmaf_rn(b, b, sq));
    return sq;
}

__device__ __forceinline__ u32x8 mt_norm_packed(const u32x8& h_pk, const u32x8& w_pk, float rstd, float w_off) {
    u32x8 out;
    float h0, h1, w0, w1;
    #define _MT_NORM_LANE(F) \
        bf16x2_to_f32x2(h_pk.F, h0, h1); bf16x2_to_f32x2(w_pk.F, w0, w1); \
        out.F = f32x2_to_bf16x2(h0 * rstd * (w0 + w_off), h1 * rstd * (w1 + w_off));
    _MT_NORM_LANE(x0) _MT_NORM_LANE(x1) _MT_NORM_LANE(x2) _MT_NORM_LANE(x3)
    _MT_NORM_LANE(x4) _MT_NORM_LANE(x5) _MT_NORM_LANE(x6) _MT_NORM_LANE(x7)
    #undef _MT_NORM_LANE
    return out;
}

__device__ __forceinline__ float mt_dot_gwh_packed(const u32x8& g_pk, const u32x8& w_pk, const u32x8& h_pk, float w_off) {
    float g0, g1, w0, w1, h0, h1, dot = 0.0f;
    #define _MT_DOT_LANE(F) \
        bf16x2_to_f32x2(g_pk.F, g0, g1); bf16x2_to_f32x2(w_pk.F, w0, w1); bf16x2_to_f32x2(h_pk.F, h0, h1); \
        dot = __fmaf_rn(g0 * (w0 + w_off), h0, __fmaf_rn(g1 * (w1 + w_off), h1, dot));
    _MT_DOT_LANE(x0) _MT_DOT_LANE(x1) _MT_DOT_LANE(x2) _MT_DOT_LANE(x3)
    _MT_DOT_LANE(x4) _MT_DOT_LANE(x5) _MT_DOT_LANE(x6) _MT_DOT_LANE(x7)
    #undef _MT_DOT_LANE
    return dot;
}

template <bool HAS_RES>
__device__ __forceinline__ void mt_rmsnorm_fwd_impl(
    const __nv_bfloat16* __restrict__ a,
    const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ normed_out,
    __nv_bfloat16* __restrict__ sum_out,
    float* __restrict__ inv_rms_out,
    int64_t rows, int D, float eps, float w_offset
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    const __nv_bfloat16* ar = a + r * D;
    const __nv_bfloat16* br = HAS_RES ? (b + r * D) : nullptr;
    __nv_bfloat16* nr = normed_out + r * D;
    __nv_bfloat16* sr = HAS_RES ? (sum_out + r * D) : nullptr;

    int n_blk = D >> 4;
    int rem_start = n_blk << 4;
    float inv_D = 1.0f / (float)D;

    // Fast path: 1-Pass register-cached 256-bit streaming + 1-barrier reduction for ALL D <= 4096 (D % 16 == 0)
    if (n_blk <= bdim && rem_start == D) {
        u32x8 h_pk;
        float sq = 0.0f;
        if (tid < n_blk) {
            if constexpr (!HAS_RES) {
                h_pk = ld_global_256_safe(ar + tid * 16);
                sq = mt_sum_sq_packed(h_pk);
            } else {
                u32x8 a_pk = ld_global_256_safe(ar + tid * 16);
                u32x8 b_pk = ld_global_256_safe(br + tid * 16);
                float a0, a1, b0, b1, s0, s1;
                #define _MT_ADD_PAIR(FIELD) \
                    bf16x2_to_f32x2(a_pk.FIELD, a0, a1); \
                    bf16x2_to_f32x2(b_pk.FIELD, b0, b1); \
                    s0 = a0 + b0; s1 = a1 + b1; \
                    sq = __fmaf_rn(s0, s0, __fmaf_rn(s1, s1, sq)); \
                    h_pk.FIELD = f32x2_to_bf16x2(s0, s1);
                _MT_ADD_PAIR(x0) _MT_ADD_PAIR(x1) _MT_ADD_PAIR(x2) _MT_ADD_PAIR(x3)
                _MT_ADD_PAIR(x4) _MT_ADD_PAIR(x5) _MT_ADD_PAIR(x6) _MT_ADD_PAIR(x7)
                #undef _MT_ADD_PAIR
                st_global_256_safe(sr + tid * 16, h_pk);
            }
        }
        sq = block_reduce_sum_1bar(sq);
        float rstd = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
        if (tid == 0 && inv_rms_out != nullptr) inv_rms_out[r] = rstd;

        if (tid < n_blk) {
            u32x8 w_pk = ld_global_256_nc_safe(w + tid * 16);
            u32x8 y_pk = mt_norm_packed(h_pk, w_pk, rstd, w_offset);
            st_global_256_safe(nr + tid * 16, y_pk);
        }
        return;
    }

    // General path for D > 4096 or non-16-multiple D: 256-bit streaming + predicated tail
    float sq = 0.0f;
    for (int blk = tid; blk < n_blk; blk += bdim) {
        if constexpr (!HAS_RES) {
            sq += mt_sum_sq_packed(ld_global_256_safe(ar + blk * 16));
        } else {
            float av[16], bv[16];
            ptx_load_bf16x16(ar + blk * 16, av);
            ptx_load_bf16x16(br + blk * 16, bv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                av[i] += bv[i];
                sq = __fmaf_rn(av[i], av[i], sq);
            }
            ptx_store_bf16x16(sr + blk * 16, av);
        }
    }
    for (int c = rem_start + tid; c < D; c += bdim) {
        float h = __bfloat162float(ar[c]);
        if constexpr (HAS_RES) {
            h += __bfloat162float(br[c]);
            sr[c] = __float2bfloat16(h);
        }
        sq = __fmaf_rn(h, h, sq);
    }

    sq = block_reduce_sum_1bar(sq);
    float rstd = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
    if (tid == 0 && inv_rms_out != nullptr) inv_rms_out[r] = rstd;

    const __nv_bfloat16* h_src = HAS_RES ? sr : ar;
    for (int blk = tid; blk < n_blk; blk += bdim) {
        u32x8 h_pk = ld_global_256_safe(h_src + blk * 16);
        u32x8 w_pk = ld_global_256_nc_safe(w + blk * 16);
        st_global_256_safe(nr + blk * 16, mt_norm_packed(h_pk, w_pk, rstd, w_offset));
    }
    for (int c = rem_start + tid; c < D; c += bdim) {
        float h = __bfloat162float(h_src[c]);
        float wv = __bfloat162float(w[c]) + w_offset;
        nr[c] = __float2bfloat16(h * rstd * wv);
    }
}

template <bool HAS_RES>
__device__ __forceinline__ void mt_rmsnorm_bwd_impl(
    const __nv_bfloat16* __restrict__ d_norm,
    const __nv_bfloat16* __restrict__ d_sum,
    const __nv_bfloat16* __restrict__ h_in,
    const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms_in,
    __nv_bfloat16* __restrict__ d_a,
    __nv_bfloat16* __restrict__ d_b,
    float* __restrict__ dw_f32,
    int64_t rows, int D, float eps, float w_offset, int use_smem_dw
) {
    extern __shared__ __align__(16) float s_dw[];
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_blk = D >> 4;
    int rem_start = n_blk << 4;
    float inv_D = 1.0f / (float)D;

    if (n_blk <= bdim && rem_start == D) {
        u32x8 w_pk;
        float dw0 = 0.0f, dw1 = 0.0f, dw2 = 0.0f, dw3 = 0.0f;
        float dw4 = 0.0f, dw5 = 0.0f, dw6 = 0.0f, dw7 = 0.0f;
        float dw8 = 0.0f, dw9 = 0.0f, dw10 = 0.0f, dw11 = 0.0f;
        float dw12 = 0.0f, dw13 = 0.0f, dw14 = 0.0f, dw15 = 0.0f;
        if (tid < n_blk) w_pk = ld_global_256_nc_safe(w + tid * 16);

        for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
            const __nv_bfloat16* hr  = h_in + r * D;
            const __nv_bfloat16* dnr = d_norm + r * D;
            u32x8 h_pk, g_pk;
            float sq = 0.0f;
            if (tid < n_blk) {
                h_pk = ld_global_256_safe(hr + tid * 16);
                g_pk = ld_global_256_safe(dnr + tid * 16);
                if (inv_rms_in == nullptr) sq = mt_sum_sq_packed(h_pk);
            }
            float ir;
            if (inv_rms_in != nullptr) {
                ir = inv_rms_in[r];
            } else {
                sq = block_reduce_sum_1bar(sq);
                if (bdim > 32) __syncthreads();
                ir = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
            }

            float dot = (tid < n_blk) ? mt_dot_gwh_packed(g_pk, w_pk, h_pk, w_offset) : 0.0f;
            dot = block_reduce_sum_1bar(dot);
            float cr = dot * (ir * ir * ir) * inv_D;

            if (tid < n_blk) {
                u32x8 ds_pk;
                if constexpr (HAS_RES) ds_pk = ld_global_256_safe(d_sum + r * D + tid * 16);
                u32x8 dx_pk;
                float g0, g1, w0, w1, h0, h1, s0 = 0.0f, s1 = 0.0f;
                #define _MT_BWD_PAIR(FIELD, DW_A, DW_B) \
                    bf16x2_to_f32x2(g_pk.FIELD, g0, g1); \
                    bf16x2_to_f32x2(w_pk.FIELD, w0, w1); \
                    bf16x2_to_f32x2(h_pk.FIELD, h0, h1); \
                    if constexpr (HAS_RES) { bf16x2_to_f32x2(ds_pk.FIELD, s0, s1); } \
                    DW_A = __fmaf_rn(g0, h0 * ir, DW_A); \
                    DW_B = __fmaf_rn(g1, h1 * ir, DW_B); \
                    { \
                        float dx0 = __fmaf_rn(g0 * (w0 + w_offset), ir, -cr * h0) + (HAS_RES ? s0 : 0.0f); \
                        float dx1 = __fmaf_rn(g1 * (w1 + w_offset), ir, -cr * h1) + (HAS_RES ? s1 : 0.0f); \
                        dx_pk.FIELD = f32x2_to_bf16x2(dx0, dx1); \
                    }
                _MT_BWD_PAIR(x0, dw0,  dw1)  _MT_BWD_PAIR(x1, dw2,  dw3)
                _MT_BWD_PAIR(x2, dw4,  dw5)  _MT_BWD_PAIR(x3, dw6,  dw7)
                _MT_BWD_PAIR(x4, dw8,  dw9)  _MT_BWD_PAIR(x5, dw10, dw11)
                _MT_BWD_PAIR(x6, dw12, dw13) _MT_BWD_PAIR(x7, dw14, dw15)
                #undef _MT_BWD_PAIR

                st_global_256_safe(d_a + r * D + tid * 16, dx_pk);
                if constexpr (HAS_RES) {
                    if (d_b != nullptr && d_b != d_a) st_global_256_safe(d_b + r * D + tid * 16, dx_pk);
                }
            }
            if (bdim > 32) __syncthreads();
        }

        if (use_smem_dw) {
            if (tid < n_blk) {
                float* sp = s_dw + tid * 16;
                sp[0] = dw0;   sp[1] = dw1;   sp[2] = dw2;   sp[3] = dw3;
                sp[4] = dw4;   sp[5] = dw5;   sp[6] = dw6;   sp[7] = dw7;
                sp[8] = dw8;   sp[9] = dw9;   sp[10] = dw10; sp[11] = dw11;
                sp[12] = dw12; sp[13] = dw13; sp[14] = dw14; sp[15] = dw15;
            }
            tma_reduce_add_f32_cta_async(dw_f32, s_dw, (uint32_t)D * sizeof(float));
        } else if (tid < n_blk) {
            float* gp = dw_f32 + tid * 16;
            red_global_add_f32x4(gp + 0,  dw0,  dw1,  dw2,  dw3);
            red_global_add_f32x4(gp + 4,  dw4,  dw5,  dw6,  dw7);
            red_global_add_f32x4(gp + 8,  dw8,  dw9,  dw10, dw11);
            red_global_add_f32x4(gp + 12, dw12, dw13, dw14, dw15);
        }
        return;
    }

    if (use_smem_dw) {
        for (int i = tid; i < D; i += bdim) s_dw[i] = 0.0f;
        __syncthreads();
    }

    for (int64_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const __nv_bfloat16* hr  = h_in + r * D;
        const __nv_bfloat16* dnr = d_norm + r * D;
        float ir;
        if (inv_rms_in != nullptr) {
            ir = inv_rms_in[r];
        } else {
            float sq = 0.0f;
            for (int blk = tid; blk < n_blk; blk += bdim) sq += mt_sum_sq_packed(ld_global_256_safe(hr + blk * 16));
            for (int c = rem_start + tid; c < D; c += bdim) {
                float v = __bfloat162float(hr[c]);
                sq = __fmaf_rn(v, v, sq);
            }
            sq = block_reduce_sum_1bar(sq);
            if (bdim > 32) __syncthreads();
            ir = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
        }

        float dot = 0.0f;
        for (int blk = tid; blk < n_blk; blk += bdim) {
            u32x8 g_pk = ld_global_256_safe(dnr + blk * 16);
            u32x8 w_pk = ld_global_256_nc_safe(w + blk * 16);
            u32x8 h_pk = ld_global_256_safe(hr + blk * 16);
            dot += mt_dot_gwh_packed(g_pk, w_pk, h_pk, w_offset);
        }
        for (int c = rem_start + tid; c < D; c += bdim) {
            dot = __fmaf_rn(__bfloat162float(dnr[c]) * (__bfloat162float(w[c]) + w_offset), __bfloat162float(hr[c]), dot);
        }
        dot = block_reduce_sum_1bar(dot);
        float cr = dot * (ir * ir * ir) * inv_D;

        for (int blk = tid; blk < n_blk; blk += bdim) {
            u32x8 g_pk = ld_global_256_safe(dnr + blk * 16);
            u32x8 h_pk = ld_global_256_safe(hr + blk * 16);
            u32x8 w_pk = ld_global_256_nc_safe(w + blk * 16);
            u32x8 ds_pk;
            if constexpr (HAS_RES) ds_pk = ld_global_256_safe(d_sum + r * D + blk * 16);
            u32x8 dx_pk;
            float g0, g1, g2, g3, h0, h1, h2, h3, w0, w1, w2, w3, s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            #define _MT_GEN_QUAD(F0, F1, OFF) \
                bf16x2_to_f32x2(g_pk.F0, g0, g1); bf16x2_to_f32x2(g_pk.F1, g2, g3); \
                bf16x2_to_f32x2(h_pk.F0, h0, h1); bf16x2_to_f32x2(h_pk.F1, h2, h3); \
                bf16x2_to_f32x2(w_pk.F0, w0, w1); bf16x2_to_f32x2(w_pk.F1, w2, w3); \
                if constexpr (HAS_RES) { bf16x2_to_f32x2(ds_pk.F0, s0, s1); bf16x2_to_f32x2(ds_pk.F1, s2, s3); } \
                dx_pk.F0 = f32x2_to_bf16x2( \
                    __fmaf_rn(g0 * (w0 + w_offset), ir, -cr * h0) + (HAS_RES ? s0 : 0.0f), \
                    __fmaf_rn(g1 * (w1 + w_offset), ir, -cr * h1) + (HAS_RES ? s1 : 0.0f)); \
                dx_pk.F1 = f32x2_to_bf16x2( \
                    __fmaf_rn(g2 * (w2 + w_offset), ir, -cr * h2) + (HAS_RES ? s2 : 0.0f), \
                    __fmaf_rn(g3 * (w3 + w_offset), ir, -cr * h3) + (HAS_RES ? s3 : 0.0f)); \
                if (use_smem_dw) { \
                    float* sp = s_dw + blk * 16 + (OFF); \
                    sp[0] += g0 * h0 * ir; sp[1] += g1 * h1 * ir; \
                    sp[2] += g2 * h2 * ir; sp[3] += g3 * h3 * ir; \
                } else { \
                    red_global_add_f32x4(dw_f32 + blk * 16 + (OFF), g0 * h0 * ir, g1 * h1 * ir, g2 * h2 * ir, g3 * h3 * ir); \
                }
            _MT_GEN_QUAD(x0, x1, 0)  _MT_GEN_QUAD(x2, x3, 4)
            _MT_GEN_QUAD(x4, x5, 8)  _MT_GEN_QUAD(x6, x7, 12)
            #undef _MT_GEN_QUAD
            st_global_256_safe(d_a + r * D + blk * 16, dx_pk);
            if constexpr (HAS_RES) {
                if (d_b != nullptr && d_b != d_a) st_global_256_safe(d_b + r * D + blk * 16, dx_pk);
            }
        }
        for (int c = rem_start + tid; c < D; c += bdim) {
            float gy = __bfloat162float(dnr[c]);
            float hv = __bfloat162float(hr[c]);
            float wv = __bfloat162float(w[c]) + w_offset;
            float dn = __fmaf_rn(gy * wv, ir, -cr * hv);
            if constexpr (HAS_RES) dn += __bfloat162float(d_sum[r * D + c]);
            __nv_bfloat16 ob = __float2bfloat16(dn);
            d_a[r * D + c] = ob;
            if constexpr (HAS_RES) {
                if (d_b != nullptr && d_b != d_a) d_b[r * D + c] = ob;
            }
            if (use_smem_dw) s_dw[c] += gy * hv * ir;
            else atomicAdd(dw_f32 + c, gy * hv * ir);
        }
        __syncthreads();
    }

    if (use_smem_dw) tma_reduce_add_f32_cta_async(dw_f32, s_dw, (uint32_t)D * sizeof(float));
}

extern "C" __global__ void mt_rmsnorm_fwd(
    const __nv_bfloat16* __restrict__ x, const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y, float* __restrict__ inv_rms_out,
    int64_t rows, int D, float eps, float w_offset
) {
    mt_rmsnorm_fwd_impl<false>(x, nullptr, w, y, nullptr, inv_rms_out, rows, D, eps, w_offset);
}

extern "C" __global__ void mt_rmsnorm_bwd(
    const __nv_bfloat16* __restrict__ dy, const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, const float* __restrict__ inv_rms_in,
    __nv_bfloat16* __restrict__ dx, float* __restrict__ dw_f32,
    int64_t rows, int D, float eps, float w_offset, int use_smem_dw
) {
    mt_rmsnorm_bwd_impl<false>(dy, nullptr, x, w, inv_rms_in, dx, nullptr, dw_f32, rows, D, eps, w_offset, use_smem_dw);
}

extern "C" __global__ void mt_res_rmsnorm_fwd(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    const __nv_bfloat16* __restrict__ w, __nv_bfloat16* __restrict__ normed_out,
    __nv_bfloat16* __restrict__ sum_out, float* __restrict__ inv_rms_out,
    int64_t rows, int D, float eps, float w_offset
) {
    mt_rmsnorm_fwd_impl<true>(a, b, w, normed_out, sum_out, inv_rms_out, rows, D, eps, w_offset);
}

extern "C" __global__ void mt_res_rmsnorm_bwd(
    const __nv_bfloat16* __restrict__ d_norm, const __nv_bfloat16* __restrict__ d_sum,
    const __nv_bfloat16* __restrict__ sum_in, const __nv_bfloat16* __restrict__ w,
    const float* __restrict__ inv_rms_in, __nv_bfloat16* __restrict__ d_a,
    __nv_bfloat16* __restrict__ d_b, float* __restrict__ dw_f32,
    int64_t rows, int D, float eps, float w_offset, int use_smem_dw
) {
    mt_rmsnorm_bwd_impl<true>(d_norm, d_sum, sum_in, w, inv_rms_in, d_a, d_b, dw_f32, rows, D, eps, w_offset, use_smem_dw);
}
