// SM121A (Blackwell GB10) Register-Tight 256-Bit Streaming Fused Gated Activation (SwiGLU / GeGLU / ReLU^2-GLU).
// Zero duplicated PTX: reuses csrc/common/{ptx_mem,ptx_math,ptx_quant}.cuh. Strict 0-spill SM121A.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_quant.cuh"

#define MT_ACT_SWIGLU 0
#define MT_ACT_GEGLU  1
#define MT_ACT_RELU2  2

template <int ACT>
__device__ __forceinline__ float mt_eval_glu_act(float g) {
    if constexpr (ACT == MT_ACT_SWIGLU) return fast_silu_f32(g);
    if constexpr (ACT == MT_ACT_GEGLU)  return fast_gelu_f32(g);
    float r = fmaxf(g, 0.0f);
    return r * r;
}

template <int ACT>
__device__ __forceinline__ void mt_eval_glu_act_and_grad(float g, float& a, float& da) {
    if constexpr (ACT == MT_ACT_SWIGLU) {
        fast_silu_val_and_bwd_f32(g, a, da);
    } else if constexpr (ACT == MT_ACT_GEGLU) {
        fast_gelu_val_and_bwd_f32(g, a, da);
    } else {
        float r = fmaxf(g, 0.0f);
        a = r * r;
        da = 2.0f * r;
    }
}

template <int ACT>
__device__ __forceinline__ void mt_gated_act_fwd_impl(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ out,
    int64_t N
) {
    int64_t n_blk = N >> 4;
    int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi < n_blk) {
        u32x8 gp = ld_global_256_safe(g + (bi << 4));
        u32x8 up = ld_global_256_safe(u + (bi << 4));
        u32x8 op;
        float g0, g1, u0, u1;
        #define _MT_GLU_FWD_PAIR(FIELD) \
            bf16x2_to_f32x2(gp.FIELD, g0, g1); \
            bf16x2_to_f32x2(up.FIELD, u0, u1); \
            op.FIELD = f32x2_to_bf16x2(mt_eval_glu_act<ACT>(g0) * u0, mt_eval_glu_act<ACT>(g1) * u1);
        _MT_GLU_FWD_PAIR(x0) _MT_GLU_FWD_PAIR(x1) _MT_GLU_FWD_PAIR(x2) _MT_GLU_FWD_PAIR(x3)
        _MT_GLU_FWD_PAIR(x4) _MT_GLU_FWD_PAIR(x5) _MT_GLU_FWD_PAIR(x6) _MT_GLU_FWD_PAIR(x7)
        #undef _MT_GLU_FWD_PAIR
        st_global_256_safe(out + (bi << 4), op);
    } else if (bi == n_blk) {
        for (int64_t p = n_blk << 4; p < N; ++p) {
            out[p] = __float2bfloat16(mt_eval_glu_act<ACT>(__bfloat162float(g[p])) * __bfloat162float(u[p]));
        }
    }
}

template <int ACT>
__device__ __forceinline__ void mt_gated_act_bwd_impl(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ dg,
    __nv_bfloat16* __restrict__ du,
    int64_t N
) {
    int64_t n_blk = N >> 4;
    int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi < n_blk) {
        u32x8 dp = ld_global_256_safe(dy + (bi << 4));
        u32x8 gp = ld_global_256_safe(g  + (bi << 4));
        u32x8 up = ld_global_256_safe(u  + (bi << 4));
        u32x8 dgp, dup;
        float d0, d1, g0, g1, u0, u1, a0, da0, a1, da1;
        #define _MT_GLU_BWD_PAIR(FIELD) \
            bf16x2_to_f32x2(dp.FIELD, d0, d1); \
            bf16x2_to_f32x2(gp.FIELD, g0, g1); \
            bf16x2_to_f32x2(up.FIELD, u0, u1); \
            mt_eval_glu_act_and_grad<ACT>(g0, a0, da0); \
            mt_eval_glu_act_and_grad<ACT>(g1, a1, da1); \
            dgp.FIELD = f32x2_to_bf16x2(d0 * u0 * da0, d1 * u1 * da1); \
            dup.FIELD = f32x2_to_bf16x2(d0 * a0,       d1 * a1);
        _MT_GLU_BWD_PAIR(x0) _MT_GLU_BWD_PAIR(x1) _MT_GLU_BWD_PAIR(x2) _MT_GLU_BWD_PAIR(x3)
        _MT_GLU_BWD_PAIR(x4) _MT_GLU_BWD_PAIR(x5) _MT_GLU_BWD_PAIR(x6) _MT_GLU_BWD_PAIR(x7)
        #undef _MT_GLU_BWD_PAIR
        st_global_256_safe(dg + (bi << 4), dgp);
        st_global_256_safe(du + (bi << 4), dup);
    } else if (bi == n_blk) {
        for (int64_t p = n_blk << 4; p < N; ++p) {
            float dv = __bfloat162float(dy[p]);
            float gv = __bfloat162float(g[p]);
            float uv = __bfloat162float(u[p]);
            float a, da;
            mt_eval_glu_act_and_grad<ACT>(gv, a, da);
            dg[p] = __float2bfloat16(dv * uv * da);
            du[p] = __float2bfloat16(dv * a);
        }
    }
}

extern "C" __global__ void mt_gated_act_fwd(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ out,
    int64_t N, int act_type
) {
    if (act_type == MT_ACT_SWIGLU)     mt_gated_act_fwd_impl<MT_ACT_SWIGLU>(g, u, out, N);
    else if (act_type == MT_ACT_GEGLU) mt_gated_act_fwd_impl<MT_ACT_GEGLU>(g, u, out, N);
    else                               mt_gated_act_fwd_impl<MT_ACT_RELU2>(g, u, out, N);
}

extern "C" __global__ void mt_gated_act_bwd(
    const __nv_bfloat16* __restrict__ dy,
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ dg,
    __nv_bfloat16* __restrict__ du,
    int64_t N, int act_type
) {
    if (act_type == MT_ACT_SWIGLU)     mt_gated_act_bwd_impl<MT_ACT_SWIGLU>(dy, g, u, dg, du, N);
    else if (act_type == MT_ACT_GEGLU) mt_gated_act_bwd_impl<MT_ACT_GEGLU>(dy, g, u, dg, du, N);
    else                               mt_gated_act_bwd_impl<MT_ACT_RELU2>(dy, g, u, dg, du, N);
}
