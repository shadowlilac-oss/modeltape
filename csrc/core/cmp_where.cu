// Core SM121A 256-bit streaming comparisons, min/max, and ternary where (fwd + bwd).
// Strictly 0 register spills, full 256-bit aligned fast paths, CUDA-Graph & @recompute safe.
#include <cuda_bf16.h>
#include <stdint.h>
#include <math.h>
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"

__device__ __forceinline__ int64_t ex_bcast_idx(int64_t i, int64_t div, int64_t mod, int64_t N) {
    if (mod == 1) return 0;
    if (div == 1) return (mod == N) ? i : (i % mod);
    return (i / div) % mod;
}

// ============================================================================
// Elementwise Comparisons (LT/LE/GT/GE/EQ/NE) & MINIMUM / MAXIMUM (256-bit fast path)
// mode: 0=MIN, 1=MAX, 2=LT, 3=LE, 4=GT, 5=GE, 6=EQ, 7=NE
// ============================================================================

__device__ __forceinline__ float eval_cmp_minmax(float av, float bv, int mode) {
    if (mode == 0) return fminf(av, bv);
    if (mode == 1) return fmaxf(av, bv);
    if (mode == 2) return (av < bv) ? 1.0f : 0.0f;
    if (mode == 3) return (av <= bv) ? 1.0f : 0.0f;
    if (mode == 4) return (av > bv) ? 1.0f : 0.0f;
    if (mode == 5) return (av >= bv) ? 1.0f : 0.0f;
    if (mode == 6) return (av == bv) ? 1.0f : 0.0f;
    return (av != bv) ? 1.0f : 0.0f;
}

extern "C" __global__ void mt_cmp_minmax_fwd_bf16(
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ o,
    int64_t N, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod, int mode
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    bool same = (a_div == 1 && a_mod == N && b_div == 1 && b_mod == N);
    if (same && i + 16 <= N
        && ((((uintptr_t)(a + i)) & 31u) == 0u)
        && ((((uintptr_t)(b + i)) & 31u) == 0u)
        && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vb = ld_global_256_ef(b + i);
        u32x8 vo;
        float a0, a1, b0, b1;
        #define _CM_P(F) bf16x2_to_f32x2(va.F, a0, a1); bf16x2_to_f32x2(vb.F, b0, b1); vo.F = f32x2_to_bf16x2(eval_cmp_minmax(a0, b0, mode), eval_cmp_minmax(a1, b1, mode));
        _CM_P(x0) _CM_P(x1) _CM_P(x2) _CM_P(x3) _CM_P(x4) _CM_P(x5) _CM_P(x6) _CM_P(x7)
        #undef _CM_P
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            int64_t p = i + k;
            float av = __bfloat162float(a[ex_bcast_idx(p, a_div, a_mod, N)]);
            float bv = __bfloat162float(b[ex_bcast_idx(p, b_div, b_mod, N)]);
            o[p] = __float2bfloat16(eval_cmp_minmax(av, bv, mode));
        }
    }
}

extern "C" __global__ void mt_cmp_minmax_fwd_f32(
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ o,
    int64_t N, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod, int mode
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    bool same = (a_div == 1 && a_mod == N && b_div == 1 && b_mod == N);
    if (same && i + 8 <= N
        && ((((uintptr_t)(a + i)) & 31u) == 0u)
        && ((((uintptr_t)(b + i)) & 31u) == 0u)
        && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vb = ld_global_256_ef(b + i);
        u32x8 vo = {
            __float_as_uint(eval_cmp_minmax(__uint_as_float(va.x0), __uint_as_float(vb.x0), mode)),
            __float_as_uint(eval_cmp_minmax(__uint_as_float(va.x1), __uint_as_float(vb.x1), mode)),
            __float_as_uint(eval_cmp_minmax(__uint_as_float(va.x2), __uint_as_float(vb.x2), mode)),
            __float_as_uint(eval_cmp_minmax(__uint_as_float(va.x3), __uint_as_float(vb.x3), mode)),
            __float_as_uint(eval_cmp_minmax(__uint_as_float(va.x4), __uint_as_float(vb.x4), mode)),
            __float_as_uint(eval_cmp_minmax(__uint_as_float(va.x5), __uint_as_float(vb.x5), mode)),
            __float_as_uint(eval_cmp_minmax(__uint_as_float(va.x6), __uint_as_float(vb.x6), mode)),
            __float_as_uint(eval_cmp_minmax(__uint_as_float(va.x7), __uint_as_float(vb.x7), mode)),
        };
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) {
            int64_t p = i + k;
            o[p] = eval_cmp_minmax(a[ex_bcast_idx(p, a_div, a_mod, N)], b[ex_bcast_idx(p, b_div, b_mod, N)], mode);
        }
    }
}

__device__ __forceinline__ void mm_bwd_lane(float g, float av, float bv, int is_max, float& ga, float& gb) {
    if (av == bv) {
        ga = 0.5f * g;
        gb = 0.5f * g;
    } else if (is_max ? (av > bv) : (av < bv)) {
        ga = g;
        gb = 0.0f;
    } else {
        ga = 0.0f;
        gb = g;
    }
}

extern "C" __global__ void mt_minmax_bwd_bf16(
    const __nv_bfloat16* __restrict__ dy, const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b,
    __nv_bfloat16* __restrict__ da, __nv_bfloat16* __restrict__ db,
    int64_t N, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod, int is_max
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    bool same = (a_div == 1 && a_mod == N && b_div == 1 && b_mod == N);
    bool aligned = ((((uintptr_t)(dy + i)) & 31u) == 0u) && ((((uintptr_t)(a + i)) & 31u) == 0u)
        && ((((uintptr_t)(b + i)) & 31u) == 0u)
        && (da == nullptr || (((uintptr_t)(da + i)) & 31u) == 0u)
        && (db == nullptr || (((uintptr_t)(db + i)) & 31u) == 0u);
    if (same && i + 16 <= N && aligned) {
        u32x8 vg = ld_global_256_ef(dy + i);
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vb = ld_global_256_ef(b + i);
        u32x8 vda, vdb;
        float g0, g1, a0, a1, b0, b1, da0, da1, db0, db1;
        #define _MMB(F) \
            bf16x2_to_f32x2(vg.F, g0, g1); \
            bf16x2_to_f32x2(va.F, a0, a1); \
            bf16x2_to_f32x2(vb.F, b0, b1); \
            mm_bwd_lane(g0, a0, b0, is_max, da0, db0); \
            mm_bwd_lane(g1, a1, b1, is_max, da1, db1); \
            vda.F = f32x2_to_bf16x2(da0, da1); \
            vdb.F = f32x2_to_bf16x2(db0, db1);
        _MMB(x0) _MMB(x1) _MMB(x2) _MMB(x3) _MMB(x4) _MMB(x5) _MMB(x6) _MMB(x7)
        #undef _MMB
        if (da != nullptr) st_global_256_ef(da + i, vda);
        if (db != nullptr) st_global_256_ef(db + i, vdb);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            int64_t p = i + k;
            float ga, gb;
            mm_bwd_lane(__bfloat162float(dy[p]), __bfloat162float(a[ex_bcast_idx(p, a_div, a_mod, N)]),
                        __bfloat162float(b[ex_bcast_idx(p, b_div, b_mod, N)]), is_max, ga, gb);
            if (da != nullptr) da[p] = __float2bfloat16(ga);
            if (db != nullptr) db[p] = __float2bfloat16(gb);
        }
    }
}

extern "C" __global__ void mt_minmax_bwd_f32(
    const float* __restrict__ dy, const float* __restrict__ a, const float* __restrict__ b,
    float* __restrict__ da, float* __restrict__ db,
    int64_t N, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod, int is_max
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    bool same = (a_div == 1 && a_mod == N && b_div == 1 && b_mod == N);
    bool aligned = ((((uintptr_t)(dy + i)) & 31u) == 0u) && ((((uintptr_t)(a + i)) & 31u) == 0u)
        && ((((uintptr_t)(b + i)) & 31u) == 0u)
        && (da == nullptr || (((uintptr_t)(da + i)) & 31u) == 0u)
        && (db == nullptr || (((uintptr_t)(db + i)) & 31u) == 0u);
    if (same && i + 8 <= N && aligned) {
        u32x8 vg = ld_global_256_ef(dy + i);
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vb = ld_global_256_ef(b + i);
        u32x8 vda, vdb;
        float ga, gb;
        #define _MMBF(F) mm_bwd_lane(__uint_as_float(vg.F), __uint_as_float(va.F), __uint_as_float(vb.F), is_max, ga, gb); vda.F = __float_as_uint(ga); vdb.F = __float_as_uint(gb);
        _MMBF(x0) _MMBF(x1) _MMBF(x2) _MMBF(x3) _MMBF(x4) _MMBF(x5) _MMBF(x6) _MMBF(x7)
        #undef _MMBF
        if (da != nullptr) st_global_256_ef(da + i, vda);
        if (db != nullptr) st_global_256_ef(db + i, vdb);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) {
            int64_t p = i + k;
            float ga, gb;
            mm_bwd_lane(dy[p], a[ex_bcast_idx(p, a_div, a_mod, N)], b[ex_bcast_idx(p, b_div, b_mod, N)], is_max, ga, gb);
            if (da != nullptr) da[p] = ga;
            if (db != nullptr) db[p] = gb;
        }
    }
}

// ============================================================================
// Ternary WHERE(cond, a, b) (256-bit fast path when aligned & same-shape)
// ============================================================================

__device__ __forceinline__ bool ex_load_cond(const void* cond, int64_t idx, int cond_is_f32) {
    if (cond_is_f32) return reinterpret_cast<const float*>(cond)[idx] != 0.0f;
    return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(cond)[idx]) != 0.0f;
}

extern "C" __global__ void mt_where_fwd_bf16(
    const void* __restrict__ cond, int cond_is_f32,
    const __nv_bfloat16* __restrict__ a, const __nv_bfloat16* __restrict__ b, __nv_bfloat16* __restrict__ o,
    int64_t N, int64_t c_div, int64_t c_mod, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    bool same = (!cond_is_f32 && c_div == 1 && c_mod == N && a_div == 1 && a_mod == N && b_div == 1 && b_mod == N);
    if (same && i + 16 <= N
        && ((((uintptr_t)cond + i * 2) & 31u) == 0u)
        && ((((uintptr_t)(a + i)) & 31u) == 0u)
        && ((((uintptr_t)(b + i)) & 31u) == 0u)
        && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 vc = ld_global_256_ef(reinterpret_cast<const __nv_bfloat16*>(cond) + i);
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vb = ld_global_256_ef(b + i);
        u32x8 vo;
        float c0, c1, a0, a1, b0, b1;
        #define _WH_P(F) bf16x2_to_f32x2(vc.F, c0, c1); bf16x2_to_f32x2(va.F, a0, a1); bf16x2_to_f32x2(vb.F, b0, b1); vo.F = f32x2_to_bf16x2((c0 != 0.0f) ? a0 : b0, (c1 != 0.0f) ? a1 : b1);
        _WH_P(x0) _WH_P(x1) _WH_P(x2) _WH_P(x3) _WH_P(x4) _WH_P(x5) _WH_P(x6) _WH_P(x7)
        #undef _WH_P
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            int64_t p = i + k;
            bool c = ex_load_cond(cond, ex_bcast_idx(p, c_div, c_mod, N), cond_is_f32);
            o[p] = c ? a[ex_bcast_idx(p, a_div, a_mod, N)] : b[ex_bcast_idx(p, b_div, b_mod, N)];
        }
    }
}

extern "C" __global__ void mt_where_fwd_f32(
    const void* __restrict__ cond, int cond_is_f32,
    const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ o,
    int64_t N, int64_t c_div, int64_t c_mod, int64_t a_div, int64_t a_mod, int64_t b_div, int64_t b_mod
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    bool same = (cond_is_f32 && c_div == 1 && c_mod == N && a_div == 1 && a_mod == N && b_div == 1 && b_mod == N);
    if (same && i + 8 <= N
        && ((((uintptr_t)cond + i * 4) & 31u) == 0u)
        && ((((uintptr_t)(a + i)) & 31u) == 0u)
        && ((((uintptr_t)(b + i)) & 31u) == 0u)
        && ((((uintptr_t)(o + i)) & 31u) == 0u)) {
        u32x8 vc = ld_global_256_ef(reinterpret_cast<const float*>(cond) + i);
        u32x8 va = ld_global_256_ef(a + i);
        u32x8 vb = ld_global_256_ef(b + i);
        u32x8 vo = {
            (__uint_as_float(vc.x0) != 0.0f) ? va.x0 : vb.x0, (__uint_as_float(vc.x1) != 0.0f) ? va.x1 : vb.x1,
            (__uint_as_float(vc.x2) != 0.0f) ? va.x2 : vb.x2, (__uint_as_float(vc.x3) != 0.0f) ? va.x3 : vb.x3,
            (__uint_as_float(vc.x4) != 0.0f) ? va.x4 : vb.x4, (__uint_as_float(vc.x5) != 0.0f) ? va.x5 : vb.x5,
            (__uint_as_float(vc.x6) != 0.0f) ? va.x6 : vb.x6, (__uint_as_float(vc.x7) != 0.0f) ? va.x7 : vb.x7,
        };
        st_global_256_ef(o + i, vo);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) {
            int64_t p = i + k;
            bool c = ex_load_cond(cond, ex_bcast_idx(p, c_div, c_mod, N), cond_is_f32);
            o[p] = c ? a[ex_bcast_idx(p, a_div, a_mod, N)] : b[ex_bcast_idx(p, b_div, b_mod, N)];
        }
    }
}

extern "C" __global__ void mt_where_bwd_bf16(
    const __nv_bfloat16* __restrict__ dy, const void* __restrict__ cond, int cond_is_f32,
    __nv_bfloat16* __restrict__ da, __nv_bfloat16* __restrict__ db,
    int64_t N, int64_t c_div, int64_t c_mod
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 16;
    if (i >= N) return;
    bool same = (!cond_is_f32 && c_div == 1 && c_mod == N);
    bool aligned = ((((uintptr_t)(dy + i)) & 31u) == 0u) && ((((uintptr_t)cond + i * 2) & 31u) == 0u)
        && (da == nullptr || (((uintptr_t)(da + i)) & 31u) == 0u)
        && (db == nullptr || (((uintptr_t)(db + i)) & 31u) == 0u);
    if (same && i + 16 <= N && aligned) {
        u32x8 vg = ld_global_256_ef(dy + i);
        u32x8 vc = ld_global_256_ef(reinterpret_cast<const __nv_bfloat16*>(cond) + i);
        u32x8 vda, vdb;
        float g0, g1, c0, c1;
        #define _WHB(F) \
            bf16x2_to_f32x2(vg.F, g0, g1); \
            bf16x2_to_f32x2(vc.F, c0, c1); \
            vda.F = f32x2_to_bf16x2((c0 != 0.0f) ? g0 : 0.0f, (c1 != 0.0f) ? g1 : 0.0f); \
            vdb.F = f32x2_to_bf16x2((c0 != 0.0f) ? 0.0f : g0, (c1 != 0.0f) ? 0.0f : g1);
        _WHB(x0) _WHB(x1) _WHB(x2) _WHB(x3) _WHB(x4) _WHB(x5) _WHB(x6) _WHB(x7)
        #undef _WHB
        if (da != nullptr) st_global_256_ef(da + i, vda);
        if (db != nullptr) st_global_256_ef(db + i, vdb);
    } else {
        for (int k = 0; k < 16 && (i + k) < N; ++k) {
            int64_t p = i + k;
            bool c = ex_load_cond(cond, ex_bcast_idx(p, c_div, c_mod, N), cond_is_f32);
            __nv_bfloat16 z = __float2bfloat16(0.0f);
            if (da != nullptr) da[p] = c ? dy[p] : z;
            if (db != nullptr) db[p] = c ? z : dy[p];
        }
    }
}

extern "C" __global__ void mt_where_bwd_f32(
    const float* __restrict__ dy, const void* __restrict__ cond, int cond_is_f32,
    float* __restrict__ da, float* __restrict__ db,
    int64_t N, int64_t c_div, int64_t c_mod
) {
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i >= N) return;
    bool same = (cond_is_f32 && c_div == 1 && c_mod == N);
    bool aligned = ((((uintptr_t)(dy + i)) & 31u) == 0u) && ((((uintptr_t)cond + i * 4) & 31u) == 0u)
        && (da == nullptr || (((uintptr_t)(da + i)) & 31u) == 0u)
        && (db == nullptr || (((uintptr_t)(db + i)) & 31u) == 0u);
    if (same && i + 8 <= N && aligned) {
        u32x8 vg = ld_global_256_ef(dy + i);
        u32x8 vc = ld_global_256_ef(reinterpret_cast<const float*>(cond) + i);
        u32x8 vda, vdb;
        #define _WHBF(F) { bool _c = (__uint_as_float(vc.F) != 0.0f); vda.F = _c ? vg.F : 0u; vdb.F = _c ? 0u : vg.F; }
        _WHBF(x0) _WHBF(x1) _WHBF(x2) _WHBF(x3) _WHBF(x4) _WHBF(x5) _WHBF(x6) _WHBF(x7)
        #undef _WHBF
        if (da != nullptr) st_global_256_ef(da + i, vda);
        if (db != nullptr) st_global_256_ef(db + i, vdb);
    } else {
        for (int k = 0; k < 8 && (i + k) < N; ++k) {
            int64_t p = i + k;
            bool c = ex_load_cond(cond, ex_bcast_idx(p, c_div, c_mod, N), cond_is_f32);
            if (da != nullptr) da[p] = c ? dy[p] : 0.0f;
            if (db != nullptr) db[p] = c ? 0.0f : dy[p];
        }
    }
}
