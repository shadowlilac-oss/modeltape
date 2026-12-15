// SM121A (Blackwell GB10) GPU Layout Transforms (32x32 Tiled Transpose, 2D Slice/Concat Copy, 4D Strided).
// Zero spills, pure csrc/common/ptx_mem.cuh primitives.

#include <stdint.h>
#include "common/ptx/ptx_mem.cuh"

template <typename T>
__device__ __forceinline__ void wq_transpose_2d_impl(
    const T* __restrict__ src, T* __restrict__ dst, int64_t R, int64_t C
) {
    __shared__ T tile[32][33];
    int64_t tiles_c = (C + 31) / 32;
    int64_t tile_id = (int64_t)blockIdx.x;
    int64_t tr = tile_id / tiles_c;
    int64_t tc = tile_id - tr * tiles_c;
    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int64_t c_in = tc * 32 + tx;
    int64_t r_base = tr * 32 + ty;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        int64_t r = r_base + k;
        if (r < R && c_in < C) tile[ty + k][tx] = src[r * C + c_in];
    }
    __syncthreads();
    int64_t r_out = tc * 32 + ty;
    int64_t c_out = tr * 32 + tx;
    #pragma unroll
    for (int k = 0; k < 32; k += 8) {
        int64_t ro = r_out + k;
        if (ro < C && c_out < R) dst[ro * R + c_out] = tile[tx][ty + k];
    }
}

extern "C" __global__ void mt_wq_transpose_2d_u16(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst, int64_t R, int64_t C
) { wq_transpose_2d_impl<uint16_t>(src, dst, R, C); }

extern "C" __global__ void mt_wq_transpose_2d_u32(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst, int64_t R, int64_t C
) { wq_transpose_2d_impl<uint32_t>(src, dst, R, C); }

extern "C" __global__ void mt_wq_transpose_2d_u8(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int64_t R, int64_t C
) { wq_transpose_2d_impl<uint8_t>(src, dst, R, C); }

extern "C" __global__ void mt_wq_copy_2d_u16(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    int64_t rows, int64_t src_stride, int64_t dst_stride,
    int64_t cols, int64_t src_col_off, int64_t dst_col_off
) {
    int64_t col_blks = (cols + 15) / 16;
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= rows * col_blks) return;
    int64_t r = blk / col_blks;
    int64_t c = (blk - r * col_blks) * 16;
    const uint16_t* sp = src + r * src_stride + src_col_off + c;
    uint16_t* dp = dst + r * dst_stride + dst_col_off + c;
    if (c + 16 <= cols && (((uintptr_t)sp & 3u) == 0u) && (((uintptr_t)dp & 3u) == 0u)) {
        st_global_256_safe(dp, ld_global_256_safe(sp));
    } else {
        int64_t lim = (c + 16 <= cols) ? 16 : (cols - c);
        for (int64_t k = 0; k < lim; ++k) dp[k] = sp[k];
    }
}

extern "C" __global__ void mt_wq_copy_2d_u32(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
    int64_t rows, int64_t src_stride, int64_t dst_stride,
    int64_t cols, int64_t src_col_off, int64_t dst_col_off
) {
    int64_t col_blks = (cols + 7) / 8;
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= rows * col_blks) return;
    int64_t r = blk / col_blks;
    int64_t c = (blk - r * col_blks) * 8;
    const uint32_t* sp = src + r * src_stride + src_col_off + c;
    uint32_t* dp = dst + r * dst_stride + dst_col_off + c;
    if (c + 8 <= cols) {
        st_global_256_safe(dp, ld_global_256_safe(sp));
    } else {
        int64_t lim = cols - c;
        for (int64_t k = 0; k < lim; ++k) dp[k] = sp[k];
    }
}

extern "C" __global__ void mt_wq_copy_2d_u8(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int64_t rows, int64_t src_stride, int64_t dst_stride,
    int64_t cols, int64_t src_col_off, int64_t dst_col_off
) {
    int64_t col_blks = (cols + 15) / 16;
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk >= rows * col_blks) return;
    int64_t r = blk / col_blks;
    int64_t c = (blk - r * col_blks) * 16;
    const uint8_t* sp = src + r * src_stride + src_col_off + c;
    uint8_t* dp = dst + r * dst_stride + dst_col_off + c;
    if (c + 16 <= cols && (((uintptr_t)sp & 15u) == 0u) && (((uintptr_t)dp & 15u) == 0u)) {
        st_global_128_ef(dp, ld_global_128_ef(sp));
    } else {
        int64_t lim = (c + 16 <= cols) ? 16 : (cols - c);
        for (int64_t k = 0; k < lim; ++k) dp[k] = sp[k];
    }
}

template <typename T>
__device__ __forceinline__ void wq_strided_copy_4d_impl(
    const T* __restrict__ src, T* __restrict__ dst,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3, int64_t src_base
) {
    int64_t total = d0 * d1 * d2 * d3;
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int64_t tmp = idx;
    int64_t i3 = tmp % d3; tmp /= d3;
    int64_t i2 = tmp % d2; tmp /= d2;
    int64_t i1 = tmp % d1;
    int64_t i0 = tmp / d1;
    dst[idx] = src[src_base + i0 * s0 + i1 * s1 + i2 * s2 + i3 * s3];
}

extern "C" __global__ void mt_wq_strided_copy_4d_u16(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3, int64_t src_base
) { wq_strided_copy_4d_impl<uint16_t>(src, dst, d0, d1, d2, d3, s0, s1, s2, s3, src_base); }

extern "C" __global__ void mt_wq_strided_copy_4d_u32(
    const uint32_t* __restrict__ src, uint32_t* __restrict__ dst,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3, int64_t src_base
) { wq_strided_copy_4d_impl<uint32_t>(src, dst, d0, d1, d2, d3, s0, s1, s2, s3, src_base); }

extern "C" __global__ void mt_wq_strided_copy_4d_u8(
    const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
    int64_t d0, int64_t d1, int64_t d2, int64_t d3,
    int64_t s0, int64_t s1, int64_t s2, int64_t s3, int64_t src_base
) { wq_strided_copy_4d_impl<uint8_t>(src, dst, d0, d1, d2, d3, s0, s1, s2, s3, src_base); }
