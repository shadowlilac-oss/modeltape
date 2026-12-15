// Core zero-PyTorch SM121A embedding lookup/scatter-add & last-dim slice/split/concat primitives.
// Strictly 0 register spills, 256-bit streaming LDG/STG, REDG.E.ADD.F32x4 (reuses csrc/common/).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"

// ============================================================================
// Embedding Lookup (256-bit / 128-bit streaming + clean arbitrary-D tail, masked tok < 0 -> 0)
// ============================================================================

extern "C" __global__ void mt_embed_fwd(
    const int32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int64_t T, int D, int V
) {
    int64_t t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = tokens[t];
    __nv_bfloat16* dst = out + t * D;
    int tid = threadIdx.x;
    if (tok < 0 || tok >= V) {
        if ((((uintptr_t)dst) & 31u) == 0u) {
            u32x8 z = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            int d16 = D & ~15;
            for (int c = tid * 16; c < d16; c += blockDim.x * 16) st_global_256_ef(dst + c, z);
            for (int c = d16 + tid; c < D; c += blockDim.x) dst[c] = __float2bfloat16(0.0f);
        } else {
            for (int c = tid; c < D; c += blockDim.x) dst[c] = __float2bfloat16(0.0f);
        }
        return;
    }
    const __nv_bfloat16* src = w + (int64_t)tok * D;
    if ((((uintptr_t)src) & 31u) == 0u && (((uintptr_t)dst) & 31u) == 0u) {
        int d16 = D & ~15;
        for (int c = tid * 16; c < d16; c += blockDim.x * 16) {
            u32x8 pk = ld_global_256_ef(src + c);
            st_global_256_ef(dst + c, pk);
        }
        for (int c = d16 + tid; c < D; c += blockDim.x) dst[c] = src[c];
    } else if ((((uintptr_t)src) & 15u) == 0u && (((uintptr_t)dst) & 15u) == 0u) {
        int d8 = D & ~7;
        for (int c = tid * 8; c < d8; c += blockDim.x * 8) {
            u32x4 pk = ld_global_128_ef(src + c);
            st_global_128_ef(dst + c, pk);
        }
        for (int c = d8 + tid; c < D; c += blockDim.x) dst[c] = src[c];
    } else {
        for (int c = tid; c < D; c += blockDim.x) dst[c] = src[c];
    }
}

extern "C" __global__ void mt_embed_bwd(
    const int32_t* __restrict__ tokens,
    const __nv_bfloat16* __restrict__ dy,
    float* __restrict__ dw_f32,
    int64_t T, int D, int V
) {
    int64_t t = blockIdx.x;
    if (t >= T) return;
    int32_t tok = tokens[t];
    if (tok < 0 || tok >= V) return;
    const __nv_bfloat16* g = dy + t * D;
    float* dst = dw_f32 + (int64_t)tok * D;
    int tid = threadIdx.x;
    if ((((uintptr_t)dst) & 15u) == 0u && (((uintptr_t)g) & 7u) == 0u) {
        int d4 = D & ~3;
        for (int c = tid * 4; c < d4; c += blockDim.x * 4) {
            const uint32_t* gp = reinterpret_cast<const uint32_t*>(g + c);
            float v0, v1, v2, v3;
            bf16x2_to_f32x2(gp[0], v0, v1);
            bf16x2_to_f32x2(gp[1], v2, v3);
            red_global_add_f32x4(dst + c, v0, v1, v2, v3);
        }
        for (int c = d4 + tid; c < D; c += blockDim.x) atomicAdd(dst + c, __bfloat162float(g[c]));
    } else {
        for (int c = tid; c < D; c += blockDim.x) atomicAdd(dst + c, __bfloat162float(g[c]));
    }
}

// ============================================================================
// Last-dim Slice / Split / Concat (256-bit / 128-bit streaming + clean tail)
// Works for BF16, F32, I32 (caller scales widths by elem_bytes / 2).
// ============================================================================

extern "C" __global__ void mt_slice_lastdim_fwd(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int64_t rows, int src_D, int dst_D, int col_off
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* sp = src + r * src_D + col_off;
    __nv_bfloat16* dp = dst + r * dst_D;
    int tid = threadIdx.x;
    if ((((uintptr_t)sp) & 31u) == 0u && (((uintptr_t)dp) & 31u) == 0u) {
        int d16 = dst_D & ~15;
        for (int c = tid * 16; c < d16; c += blockDim.x * 16) st_global_256_ef(dp + c, ld_global_256_ef(sp + c));
        for (int c = d16 + tid; c < dst_D; c += blockDim.x) dp[c] = sp[c];
    } else if ((((uintptr_t)sp) & 15u) == 0u && (((uintptr_t)dp) & 15u) == 0u) {
        int d8 = dst_D & ~7;
        for (int c = tid * 8; c < d8; c += blockDim.x * 8) st_global_128_ef(dp + c, ld_global_128_ef(sp + c));
        for (int c = d8 + tid; c < dst_D; c += blockDim.x) dp[c] = sp[c];
    } else {
        for (int c = tid; c < dst_D; c += blockDim.x) dp[c] = sp[c];
    }
}

extern "C" __global__ void mt_slice_lastdim_scatter(
    const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
    int64_t rows, int src_D, int dst_D, int col_off
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    const __nv_bfloat16* sp = src + r * src_D;
    __nv_bfloat16* dp = dst + r * dst_D + col_off;
    int tid = threadIdx.x;
    if ((((uintptr_t)sp) & 31u) == 0u && (((uintptr_t)dp) & 31u) == 0u) {
        int d16 = src_D & ~15;
        for (int c = tid * 16; c < d16; c += blockDim.x * 16) st_global_256_ef(dp + c, ld_global_256_ef(sp + c));
        for (int c = d16 + tid; c < src_D; c += blockDim.x) dp[c] = sp[c];
    } else if ((((uintptr_t)sp) & 15u) == 0u && (((uintptr_t)dp) & 15u) == 0u) {
        int d8 = src_D & ~7;
        for (int c = tid * 8; c < d8; c += blockDim.x * 8) st_global_128_ef(dp + c, ld_global_128_ef(sp + c));
        for (int c = d8 + tid; c < src_D; c += blockDim.x) dp[c] = sp[c];
    } else {
        for (int c = tid; c < src_D; c += blockDim.x) dp[c] = sp[c];
    }
}
