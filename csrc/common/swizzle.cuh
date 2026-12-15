#pragma once
// Shared SM121A XOR swizzle indexers (zero bank conflicts for BF16/FP8/FP4/FP32 SMEM tiles),
// 4-op in-register quad transposes, and L2-aware 2D serpentine tile rasterizers.

#include <stdint.h>

// ----------------------------------------------------------------------------
// XOR Shared-Memory Swizzle Indexers
// ----------------------------------------------------------------------------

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

// NVFP4 / MXFP4 byte-addressed XOR swizzle (32B / 64B / 128B row stride).
template <int COLS_B>
__device__ __forceinline__ int swz_fp4(int r, int c_bytes) {
    return swz_fp8<COLS_B>(r, c_bytes);
}

template <int DK_MAX>
__device__ __forceinline__ int kda_g_idx(int r, int c) {
    return r * DK_MAX + (c ^ ((r & 7) << 2));
}

// 64-byte strip swizzle for wide / MLA FP8/FP4 attention SMEM tiles.
__device__ __forceinline__ int swz_strip64_bytes(int r, int cb, int rows) {
    int st = cb >> 6;
    int ci = cb & 63;
    return st * (rows * 64) + swz_fp8<64>(r, ci);
}

// 64-element BF16 strip swizzle for wide / MLA BF16 attention SMEM tiles.
__device__ __forceinline__ int swz_bf16_strip64_idx(int r, int c, int rows) {
    int st = c >> 6;
    int ci = c & 63;
    return st * (rows * 64) + r * 64 + (ci ^ ((r & 7) << 3));
}

// TMA-compatible K_SW64 (64B stride) & K_SW128 (128B stride) byte swizzle offsets.
__device__ __forceinline__ uint32_t swz_k64_byte_off(int r, int c_bytes) {
    uint32_t lin = static_cast<uint32_t>(r * 64 + c_bytes);
    return lin ^ ((lin & 0x180u) >> 3);
}

__device__ __forceinline__ uint32_t swz_k128_byte_off(int r, int c_bytes) {
    uint32_t lin = static_cast<uint32_t>(r * 128 + c_bytes);
    return lin ^ ((lin & 0x380u) >> 3);
}

// ----------------------------------------------------------------------------
// 4-Op In-Register Quad Transposes (Bridges QK^T C-Frag -> PV A-Frag, 0 SMEM)
// ----------------------------------------------------------------------------

__device__ __forceinline__ uint32_t ptx_transpose_4x4_bytes_quad(uint32_t val, int t_lane) {
    uint32_t r;
    asm(
        "{\n"
        "  .reg .u32 p1, s1, p2, m1, m2;\n"
        "  .reg .pred is_odd, is_hi;\n"
        "  and.b32 m1, %2, 1;\n"
        "  setp.ne.u32 is_odd, m1, 0;\n"
        "  shfl.sync.bfly.b32 p1, %1, 1, 0x1f, 0xffffffff;\n"
        "  selp.u32 m1, 0x3715, 0x6240, is_odd;\n"
        "  prmt.b32 s1, %1, p1, m1;\n"
        "  and.b32 m2, %2, 2;\n"
        "  setp.ne.u32 is_hi, m2, 0;\n"
        "  shfl.sync.bfly.b32 p2, s1, 2, 0x1f, 0xffffffff;\n"
        "  selp.u32 m2, 0x3276, 0x5410, is_hi;\n"
        "  prmt.b32 %0, s1, p2, m2;\n"
        "}\n"
        : "=r"(r) : "r"(val), "r"(t_lane)
    );
    return r;
}

__device__ __forceinline__ uint32_t ptx_transpose_2x2_u16_quad(uint32_t val, int lane) {
    int lt = lane & 3;
    uint32_t p1 = __shfl_xor_sync(0xffffffffu, val, 1);
    uint32_t s1;
    if ((lt & 1) == 0) {
        asm("prmt.b32 %0, %1, %2, 0x5410;" : "=r"(s1) : "r"(val), "r"(p1));
    } else {
        asm("prmt.b32 %0, %1, %2, 0x7632;" : "=r"(s1) : "r"(p1), "r"(val));
    }
    int src_lt = (lt == 1) ? 2 : ((lt == 2) ? 1 : lt);
    return __shfl_sync(0xffffffffu, s1, (lane & ~3) | src_lt);
}

// ----------------------------------------------------------------------------
// L2-Aware 2D Serpentine & Striped CTA Tile Rasterizers
// ----------------------------------------------------------------------------

__device__ __forceinline__ void ptx_serpentine_tile_2d(
    int linear_tile, int num_m_tiles, int num_n_tiles, int swz_grp, int sweep_m,
    int& m_tile, int& n_tile
) {
    if (sweep_m != 0) {
        int tpg = swz_grp * num_m_tiles;
        int gid = linear_tile / tpg;
        int first_n = gid * swz_grp;
        int rem_n = num_n_tiles - first_n;
        int gsize = (rem_n < swz_grp) ? rem_n : swz_grp;
        int in_g = linear_tile - gid * tpg;
        int m_raw = in_g / gsize;
        m_tile = (gid & 1) ? (num_m_tiles - 1 - m_raw) : m_raw;
        n_tile = first_n + (in_g - m_raw * gsize);
    } else {
        int tpg = swz_grp * num_n_tiles;
        int gid = linear_tile / tpg;
        int first_m = gid * swz_grp;
        int rem_m = num_m_tiles - first_m;
        int gsize = (rem_m < swz_grp) ? rem_m : swz_grp;
        int in_g = linear_tile - gid * tpg;
        int n_raw = in_g / gsize;
        n_tile = (gid & 1) ? (num_n_tiles - 1 - n_raw) : n_raw;
        m_tile = first_m + (in_g - n_raw * gsize);
    }
}

__device__ __forceinline__ void ptx_rasterize_tile_swz8(
    int tile_id, int total_m_tiles, int num_n_tiles, int& m_tile, int& n_tile
) {
    constexpr int SWZ_M = 8;
    int stripe_tiles = SWZ_M * num_n_tiles;
    int stripe = tile_id / stripe_tiles;
    int m_base = stripe * SWZ_M;
    int m_span = (total_m_tiles - m_base < SWZ_M) ? (total_m_tiles - m_base) : SWZ_M;
    int in_s = tile_id - stripe * stripe_tiles;
    n_tile = in_s / m_span;
    m_tile = m_base + (in_s - n_tile * m_span);
}

__device__ __forceinline__ void ptx_rasterize_tile_2d_swz8(
    int tile_id, int total_m_tiles, int num_n_tiles, int swz_n, int& m_tile, int& n_tile
) {
    constexpr int SWZ_M = 8;
    int n_grp_tiles = total_m_tiles * swz_n;
    int n_grp = tile_id / n_grp_tiles;
    int n_base = n_grp * swz_n;
    int n_span = (num_n_tiles - n_base < swz_n) ? (num_n_tiles - n_base) : swz_n;
    int in_ng = tile_id - n_grp * n_grp_tiles;
    int box_tiles = SWZ_M * n_span;
    int m_grp = in_ng / box_tiles;
    int m_base = m_grp * SWZ_M;
    int m_span = (total_m_tiles - m_base < SWZ_M) ? (total_m_tiles - m_base) : SWZ_M;
    int in_box = in_ng - m_grp * box_tiles;
    int n_loc = in_box / m_span;
    int m_loc = in_box - n_loc * m_span;
    m_tile = m_base + m_loc;
    n_tile = n_base + n_loc;
}
