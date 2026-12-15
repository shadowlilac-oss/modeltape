#pragma once
// Shared SM121A XOR swizzle indexers (zero bank conflicts for BF16/FP8/FP4/FP32 SMEM tiles).

__device__ __forceinline__ int a_idx(int r, int c) {
    return r * 64 + (c ^ (r & 63));
}

template <int COLS>
__device__ __forceinline__ int swz_idx(int r, int c) {
    constexpr int CH_MASK = ((COLS >> 3) - 1) & 7;
    return r * COLS + (c ^ ((r & CH_MASK) << 3));
}

template <int COLS_B>
__device__ __forceinline__ int swz_fp8(int r, int c) {
    if constexpr (COLS_B == 32)       return r * 32     + (c ^ (((r >> 2) & 1) << 4));
    else if constexpr (COLS_B == 64)  return r * 64     + (c ^ (((r >> 1) & 3) << 4));
    else                              return r * COLS_B + (c ^ ((r & 7) << 4));
}

template <int DK_MAX>
__device__ __forceinline__ int kda_g_idx(int r, int c) {
    return r * DK_MAX + (c ^ ((r & 7) << 2));
}
