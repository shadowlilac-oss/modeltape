// SM121A (Blackwell GB10) Online 256-Bit LDG BF16 -> MXFP8 Row & Transposed Col Quantizers
// (Dense SF_BLK=32/64 & 2:4-Sparse SF_BLK=64, UE8M0 scales, optional E4M3 SR, 0 spills).
#include "gemm/gemm_common.cuh"

// 100% Coalesced 256-bit LDG Row-wise BF16 -> MXFP8 (1 thread per 16 logical elements).
// Grid: (cdiv(R_pad * (K_pad / 16), 256),), Block: (256,)
template <int SF_BLK, bool IS_SPARSE, bool USE_SR>
__device__ __forceinline__ void mt_quant_mxfp8_row_impl(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf_tm,
    uint32_t* __restrict__ out_e_tm,
    int R, int K, int R_pad, int K_pad, int tile_rows,
    uint32_t sr_seed,
    const int32_t* __restrict__ rng_state
) {
    int blks16_per_row = K_pad >> 4;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t total = static_cast<int64_t>(R_pad) * blks16_per_row;
    if (tid >= total) return;

    int row = static_cast<int>(tid / blks16_per_row);
    int b16 = static_cast<int>(tid - static_cast<int64_t>(row) * blks16_per_row);
    bool row_val = (row < R);
    const __nv_bfloat16* rptr = src + static_cast<int64_t>(row) * K;
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;
    float f[16];
    gemm_load_16_bf16_pred(rptr, b16 * 16, K, row_val, f);

    int row_tile = row / tile_rows;
    int row_in_t = row - row_tile * tile_rows;

    if constexpr (!IS_SPARSE && SF_BLK == 32) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
        amax = pair_reduce_max(amax);
        float inv_sf;
        uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
        uint32_t p[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = gemm_pack_e4m3x4<USE_SR>(
                f[j * 4], f[j * 4 + 1], f[j * 4 + 2], f[j * 4 + 3], inv_sf,
                sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + j), 0xA5A55A5Au, step_t
            );
        }
        *reinterpret_cast<uint4*>(out_fp8 + static_cast<int64_t>(row) * K_pad + b16 * 16) = make_uint4(p[0], p[1], p[2], p[3]);

        uint32_t s0 = static_cast<uint32_t>(sf_b);
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
        if ((b16 & 3) == 0) {
            int num_kt = K_pad >> 6;
            int k_tile = b16 >> 2;
            int64_t sf_tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
            *reinterpret_cast<uint32_t*>(out_sf_tm + (sf_tile_idx * tile_rows + row_in_t) * 4) = s0 | (s1 << 8);
        }
    } else if constexpr (!IS_SPARSE && SF_BLK == 64) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
        amax = quad_reduce_max(amax);
        float inv_sf;
        uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
        uint32_t p[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            p[j] = gemm_pack_e4m3x4<USE_SR>(
                f[j * 4], f[j * 4 + 1], f[j * 4 + 2], f[j * 4 + 3], inv_sf,
                sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + j), 0x5A5AA5A5u, step_t
            );
        }
        *reinterpret_cast<uint4*>(out_fp8 + static_cast<int64_t>(row) * K_pad + b16 * 16) = make_uint4(p[0], p[1], p[2], p[3]);

        uint32_t s0 = static_cast<uint32_t>(sf_b);
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 4);
        if ((b16 & 7) == 0) {
            int num_kt = K_pad >> 7;
            int k_tile = b16 >> 3;
            int64_t sf_tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
            *reinterpret_cast<uint32_t*>(out_sf_tm + (sf_tile_idx * tile_rows + row_in_t) * 4) = s0 | (s1 << 8);
        }
    } else {
        float kept[8];
        uint32_t e16 = 0u;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t nib = ptx_prune_24_elems_abs(&f[g * 4], &kept[g * 2]);
            e16 |= (nib << (g * 4));
        }
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(kept[i]));
        amax = quad_reduce_max(amax);
        float inv_sf;
        uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
        uint32_t p0 = gemm_pack_e4m3x4<USE_SR>(
            kept[0], kept[1], kept[2], kept[3], inv_sf,
            sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 2), 0x5A5AA5A5u, step_t
        );
        uint32_t p1 = gemm_pack_e4m3x4<USE_SR>(
            kept[4], kept[5], kept[6], kept[7], inv_sf,
            sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 2 + 1), 0x5A5AA5A5u, step_t
        );
        *reinterpret_cast<uint2*>(out_fp8 + static_cast<int64_t>(row) * (K_pad >> 1) + b16 * 8) = make_uint2(p0, p1);

        int num_kt = K_pad >> 7;
        int k_tile = b16 >> 3;
        int64_t tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
        uint32_t e_hi = __shfl_xor_sync(0xffffffffu, e16, 1);
        if ((b16 & 1) == 0) {
            int qtr = (b16 >> 1) & 3;
            out_e_tm[(tile_idx * tile_rows + row_in_t) * 4 + qtr] = e16 | (e_hi << 16);
        }
        uint32_t s0 = static_cast<uint32_t>(sf_b);
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 4);
        if ((b16 & 7) == 0) {
            *reinterpret_cast<uint32_t*>(out_sf_tm + (tile_idx * tile_rows + row_in_t) * 4) = s0 | (s1 << 8);
        }
    }
}

extern "C" __global__ void mt_quant_mxfp8_row_d32(
    const __nv_bfloat16* src, uint8_t* fp8, uint8_t* sf,
    int R, int K, int R_pad, int K_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    if (use_sr) mt_quant_mxfp8_row_impl<32, false, true>(src, fp8, sf, nullptr, R, K, R_pad, K_pad, tile_rows, seed, rng_state);
    else        mt_quant_mxfp8_row_impl<32, false, false>(src, fp8, sf, nullptr, R, K, R_pad, K_pad, tile_rows, seed, rng_state);
}

extern "C" __global__ void mt_quant_mxfp8_row_d64(
    const __nv_bfloat16* src, uint8_t* fp8, uint8_t* sf,
    int R, int K, int R_pad, int K_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    if (use_sr) mt_quant_mxfp8_row_impl<64, false, true>(src, fp8, sf, nullptr, R, K, R_pad, K_pad, tile_rows, seed, rng_state);
    else        mt_quant_mxfp8_row_impl<64, false, false>(src, fp8, sf, nullptr, R, K, R_pad, K_pad, tile_rows, seed, rng_state);
}

extern "C" __global__ void mt_quant_mxfp8_row_sp24(
    const __nv_bfloat16* src, uint8_t* fp8, uint8_t* sf, uint32_t* e,
    int R, int K, int R_pad, int K_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    if (use_sr) mt_quant_mxfp8_row_impl<64, true, true>(src, fp8, sf, e, R, K, R_pad, K_pad, tile_rows, seed, rng_state);
    else        mt_quant_mxfp8_row_impl<64, true, false>(src, fp8, sf, e, R, K, R_pad, K_pad, tile_rows, seed, rng_state);
}

// Transposed Col-wise BF16 -> MXFP8 with SMEM-staged coalesced global stores (0 spills).
//   d32:       64x128 tile, Grid = (C_pad / 128, R_pad / 64),  Block = (256,)
//   d64/sp24: 128x128 tile, Grid = (C_pad / 128, R_pad / 128), Block = (256,) (all 256 threads active!)
template <int SF_BLK, bool IS_SPARSE, bool USE_SR>
__device__ __forceinline__ void mt_quant_mxfp8_col_impl(
    uint16_t* __restrict__ sTile,
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ col_fp8,
    uint8_t* __restrict__ col_sf_tm,
    uint32_t* __restrict__ col_e_tm,
    int R, int C, int R_pad, int C_pad, int col_tile_rows,
    uint32_t sr_seed,
    const int32_t* __restrict__ rng_state
) {
    int tid = threadIdx.x;
    int c_blk = blockIdx.x;
    int r_blk = blockIdx.y;
    int cl = tid >> 1;
    int half_r = tid & 1;
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;

    if constexpr (!IS_SPARSE && SF_BLK == 32) {
        gemm_load_bf16_tile_128c<64>(sTile, src, R, C, r_blk, c_blk);
        int out_row = c_blk * 128 + cl;
        float f[32];
        int rb = half_r * 32;
        #pragma unroll
        for (int i = 0; i < 32; ++i) f[i] = ptx_bf16_u16_to_f32(sTile[(rb + i) * 136 + cl]);
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(f[i]));
        float inv_sf;
        uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
        uint32_t p[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p[j] = gemm_pack_e4m3x4<USE_SR>(
                f[j * 4], f[j * 4 + 1], f[j * 4 + 2], f[j * 4 + 3], inv_sf,
                sr_seed, static_cast<uint32_t>(out_row), static_cast<uint32_t>(r_blk * 16 + half_r * 8 + j), 0x5A5AA5A5u, step_t
            );
        }
        uint32_t sf_other = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sf_b), 1);
        __syncthreads();

        uint4* sOut = reinterpret_cast<uint4*>(sTile);
        uint32_t* sSf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 8192);
        sOut[cl * 4 + ((half_r * 2 + 0) ^ (cl & 3))] = make_uint4(p[0], p[1], p[2], p[3]);
        sOut[cl * 4 + ((half_r * 2 + 1) ^ (cl & 3))] = make_uint4(p[4], p[5], p[6], p[7]);
        if (half_r == 0) sSf[cl] = static_cast<uint32_t>(sf_b) | (sf_other << 8);
        __syncthreads();

        int q = tid & 3;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int row_loc = (tid >> 2) + it * 64;
            int g_row = c_blk * 128 + row_loc;
            uint4 v = sOut[row_loc * 4 + (q ^ (row_loc & 3))];
            u32x4 pk = {v.x, v.y, v.z, v.w};
            st_global_128_ef(col_fp8 + static_cast<int64_t>(g_row) * R_pad + r_blk * 64 + q * 16, pk);
        }
        if (tid < 128) {
            int g_row = c_blk * 128 + tid;
            int out_rt = g_row / col_tile_rows;
            int out_rin = g_row - out_rt * col_tile_rows;
            int num_kt = R_pad >> 6;
            int64_t sf_tile_idx = static_cast<int64_t>(out_rt) * num_kt + r_blk;
            *reinterpret_cast<uint32_t*>(col_sf_tm + (sf_tile_idx * col_tile_rows + out_rin) * 4) = sSf[tid];
        }
    } else if constexpr (!IS_SPARSE && SF_BLK == 64) {
        gemm_load_bf16_tile_128c<128>(sTile, src, R, C, r_blk, c_blk);
        int out_row = c_blk * 128 + cl;
        int rb = half_r * 64;
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 64; ++i) {
            amax = fmaxf(amax, fabsf(ptx_bf16_u16_to_f32(sTile[(rb + i) * 136 + cl])));
        }
        float inv_sf;
        uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
        int r_blk_64 = r_blk * 2 + half_r;
        uint4 out_q[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t p[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int r0 = rb + q * 16 + j * 4;
                float f0 = ptx_bf16_u16_to_f32(sTile[(r0 + 0) * 136 + cl]);
                float f1 = ptx_bf16_u16_to_f32(sTile[(r0 + 1) * 136 + cl]);
                float f2 = ptx_bf16_u16_to_f32(sTile[(r0 + 2) * 136 + cl]);
                float f3 = ptx_bf16_u16_to_f32(sTile[(r0 + 3) * 136 + cl]);
                p[j] = gemm_pack_e4m3x4<USE_SR>(
                    f0, f1, f2, f3, inv_sf,
                    sr_seed, static_cast<uint32_t>(out_row), static_cast<uint32_t>(r_blk_64 * 16 + q * 4 + j), 0x5A5AA5A5u, step_t
                );
            }
            out_q[q] = make_uint4(p[0], p[1], p[2], p[3]);
        }
        uint32_t sf_other = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sf_b), 1);
        __syncthreads();

        uint4* sOut = reinterpret_cast<uint4*>(sTile);
        uint32_t* sSf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 16384);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            sOut[cl * 8 + ((half_r * 4 + q) ^ (cl & 7))] = out_q[q];
        }
        if (half_r == 0) sSf[cl] = static_cast<uint32_t>(sf_b) | (sf_other << 8);
        __syncthreads();

        int q = tid & 7;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int row_loc = (tid >> 3) + it * 32;
            int g_row = c_blk * 128 + row_loc;
            uint4 v = sOut[row_loc * 8 + (q ^ (row_loc & 7))];
            u32x4 pk = {v.x, v.y, v.z, v.w};
            st_global_128_ef(col_fp8 + static_cast<int64_t>(g_row) * R_pad + r_blk * 128 + q * 16, pk);
        }
        if (tid < 128) {
            int g_row = c_blk * 128 + tid;
            int out_rt = g_row / col_tile_rows;
            int out_rin = g_row - out_rt * col_tile_rows;
            int num_kt = R_pad >> 7;
            int64_t sf_tile_idx = static_cast<int64_t>(out_rt) * num_kt + r_blk;
            *reinterpret_cast<uint32_t*>(col_sf_tm + (sf_tile_idx * col_tile_rows + out_rin) * 4) = sSf[tid];
        }
    } else {
        gemm_load_bf16_tile_128c<128>(sTile, src, R, C, r_blk, c_blk);
        int out_row = c_blk * 128 + cl;
        int rb = half_r * 64;
        int r_blk_64 = r_blk * 2 + half_r;
        float kept[32];
        uint32_t e0 = 0u, e1 = 0u;
        #pragma unroll
        for (int g = 0; g < 16; ++g) {
            float v4[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) v4[i] = ptx_bf16_u16_to_f32(sTile[(rb + g * 4 + i) * 136 + cl]);
            uint32_t nib = ptx_prune_24_elems_abs(v4, &kept[g * 2]);
            if (g < 8) e0 |= (nib << (g * 4));
            else       e1 |= (nib << ((g - 8) * 4));
        }
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(kept[i]));
        float inv_sf;
        uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
        uint32_t p[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            p[j] = gemm_pack_e4m3x4<USE_SR>(
                kept[j * 4], kept[j * 4 + 1], kept[j * 4 + 2], kept[j * 4 + 3], inv_sf,
                sr_seed, static_cast<uint32_t>(out_row), static_cast<uint32_t>(r_blk_64 * 8 + j), 0x5A5AA5A5u, step_t
            );
        }
        uint32_t sf_other = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sf_b), 1);
        __syncthreads();

        uint4* sOut = reinterpret_cast<uint4*>(sTile);
        uint32_t* sE = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 8192);
        uint32_t* sSf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 10240);
        sOut[cl * 4 + ((half_r * 2 + 0) ^ (cl & 3))] = make_uint4(p[0], p[1], p[2], p[3]);
        sOut[cl * 4 + ((half_r * 2 + 1) ^ (cl & 3))] = make_uint4(p[4], p[5], p[6], p[7]);
        sE[cl * 4 + half_r * 2 + 0] = e0;
        sE[cl * 4 + half_r * 2 + 1] = e1;
        if (half_r == 0) sSf[cl] = static_cast<uint32_t>(sf_b) | (sf_other << 8);
        __syncthreads();

        int q = tid & 3;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int row_loc = (tid >> 2) + it * 64;
            int g_row = c_blk * 128 + row_loc;
            uint4 v = sOut[row_loc * 4 + (q ^ (row_loc & 3))];
            u32x4 pk = {v.x, v.y, v.z, v.w};
            st_global_128_ef(col_fp8 + static_cast<int64_t>(g_row) * (R_pad >> 1) + r_blk * 64 + q * 16, pk);
        }
        if (tid < 128) {
            int g_row = c_blk * 128 + tid;
            int out_rt = g_row / col_tile_rows;
            int out_rin = g_row - out_rt * col_tile_rows;
            int num_kt = R_pad >> 7;
            int64_t tile_idx = static_cast<int64_t>(out_rt) * num_kt + r_blk;
            *reinterpret_cast<uint32_t*>(col_sf_tm + (tile_idx * col_tile_rows + out_rin) * 4) = sSf[tid];
            u32x4 ev = {sE[tid * 4 + 0], sE[tid * 4 + 1], sE[tid * 4 + 2], sE[tid * 4 + 3]};
            st_global_128_ef(col_e_tm + (tile_idx * col_tile_rows + out_rin) * 4, ev);
        }
    }
}

extern "C" __global__ void mt_quant_mxfp8_col_d32(
    const __nv_bfloat16* src, uint8_t* fp8, uint8_t* sf,
    int R, int C, int R_pad, int C_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    __shared__ __align__(128) uint16_t sTile[64 * 136];
    if (use_sr) mt_quant_mxfp8_col_impl<32, false, true>(sTile, src, fp8, sf, nullptr, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
    else        mt_quant_mxfp8_col_impl<32, false, false>(sTile, src, fp8, sf, nullptr, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
}

extern "C" __global__ void mt_quant_mxfp8_col_d64(
    const __nv_bfloat16* src, uint8_t* fp8, uint8_t* sf,
    int R, int C, int R_pad, int C_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    if (use_sr) mt_quant_mxfp8_col_impl<64, false, true>(sTile, src, fp8, sf, nullptr, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
    else        mt_quant_mxfp8_col_impl<64, false, false>(sTile, src, fp8, sf, nullptr, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
}

extern "C" __global__ void mt_quant_mxfp8_col_sp24(
    const __nv_bfloat16* src, uint8_t* fp8, uint8_t* sf, uint32_t* e,
    int R, int C, int R_pad, int C_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    if (use_sr) mt_quant_mxfp8_col_impl<64, true, true>(sTile, src, fp8, sf, e, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
    else        mt_quant_mxfp8_col_impl<64, true, false>(sTile, src, fp8, sf, e, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
}

// ----------------------------------------------------------------------------
// Per-Tensor FP8 E4M3 Quantizers (MODE == 6, QMMA.16832 — ZERO SF overhead!)
// ----------------------------------------------------------------------------

template <bool USE_SR>
__device__ __forceinline__ void mt_quant_fp8_row_impl(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp8,
    const float* __restrict__ scale_pair,
    int R, int K, int R_pad, int K_pad,
    uint32_t sr_seed,
    const int32_t* __restrict__ rng_state
) {
    int blks16_per_row = K_pad >> 4;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t total = static_cast<int64_t>(R_pad) * blks16_per_row;
    if (tid >= total) return;

    int row = static_cast<int>(tid / blks16_per_row);
    int b16 = static_cast<int>(tid - static_cast<int64_t>(row) * blks16_per_row);
    bool row_val = (row < R);
    const __nv_bfloat16* rptr = src + static_cast<int64_t>(row) * K;
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;
    float inv_outer = scale_pair ? scale_pair[1] : 1.0f;

    float f[16];
    gemm_load_16_bf16_pred(rptr, b16 * 16, K, row_val, f);
    *reinterpret_cast<uint4*>(out_fp8 + static_cast<int64_t>(row) * K_pad + b16 * 16) = make_uint4(
        gemm_pack_e4m3x4<USE_SR>(f[0],  f[1],  f[2],  f[3],  inv_outer, sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 0), 0xA5A55A5Au, step_t),
        gemm_pack_e4m3x4<USE_SR>(f[4],  f[5],  f[6],  f[7],  inv_outer, sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 1), 0xA5A55A5Au, step_t),
        gemm_pack_e4m3x4<USE_SR>(f[8],  f[9],  f[10], f[11], inv_outer, sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 2), 0xA5A55A5Au, step_t),
        gemm_pack_e4m3x4<USE_SR>(f[12], f[13], f[14], f[15], inv_outer, sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 3), 0xA5A55A5Au, step_t)
    );
}

extern "C" __global__ void mt_quant_fp8_row(
    const __nv_bfloat16* src, uint8_t* fp8, const float* scale_pair,
    int R, int K, int R_pad, int K_pad, uint32_t seed, int use_sr, const int32_t* rng_state
) {
    if (use_sr) mt_quant_fp8_row_impl<true>(src, fp8, scale_pair, R, K, R_pad, K_pad, seed, rng_state);
    else        mt_quant_fp8_row_impl<false>(src, fp8, scale_pair, R, K, R_pad, K_pad, seed, rng_state);
}

template <bool USE_SR>
__device__ __forceinline__ void mt_quant_fp8_col_impl(
    uint16_t* __restrict__ sTile,
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ col_fp8,
    const float* __restrict__ scale_pair,
    int R, int C, int R_pad, int C_pad,
    uint32_t sr_seed,
    const int32_t* __restrict__ rng_state
) {
    int tid = threadIdx.x;
    int c_blk = blockIdx.x;
    int r_blk = blockIdx.y;
    int cl = tid >> 1;
    int half_r = tid & 1;
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;
    float inv_outer = scale_pair ? scale_pair[1] : 1.0f;

    gemm_load_bf16_tile_128c<64>(sTile, src, R, C, r_blk, c_blk);
    int out_row = c_blk * 128 + cl;
    int rb = half_r * 32;
    uint32_t p[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        int r0 = rb + j * 4;
        p[j] = gemm_pack_e4m3x4<USE_SR>(
            ptx_bf16_u16_to_f32(sTile[(r0 + 0) * 136 + cl]),
            ptx_bf16_u16_to_f32(sTile[(r0 + 1) * 136 + cl]),
            ptx_bf16_u16_to_f32(sTile[(r0 + 2) * 136 + cl]),
            ptx_bf16_u16_to_f32(sTile[(r0 + 3) * 136 + cl]),
            inv_outer, sr_seed, static_cast<uint32_t>(out_row),
            static_cast<uint32_t>(r_blk * 16 + half_r * 8 + j), 0x5A5AA5A5u, step_t
        );
    }
    __syncthreads();

    uint4* sOut = reinterpret_cast<uint4*>(sTile);
    sOut[cl * 4 + ((half_r * 2 + 0) ^ (cl & 3))] = make_uint4(p[0], p[1], p[2], p[3]);
    sOut[cl * 4 + ((half_r * 2 + 1) ^ (cl & 3))] = make_uint4(p[4], p[5], p[6], p[7]);
    __syncthreads();

    int q = tid & 3;
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        int row_loc = (tid >> 2) + it * 64;
        int g_row = c_blk * 128 + row_loc;
        if (g_row < C_pad) {
            uint4 v = sOut[row_loc * 4 + (q ^ (row_loc & 3))];
            u32x4 pk = {v.x, v.y, v.z, v.w};
            st_global_128_ef(col_fp8 + static_cast<int64_t>(g_row) * R_pad + r_blk * 64 + q * 16, pk);
        }
    }
}

extern "C" __global__ void mt_quant_fp8_col(
    const __nv_bfloat16* src, uint8_t* fp8, const float* scale_pair,
    int R, int C, int R_pad, int C_pad, uint32_t seed, int use_sr, const int32_t* rng_state
) {
    __shared__ __align__(128) uint16_t sTile[64 * 136];
    if (use_sr) mt_quant_fp8_col_impl<true>(sTile, src, fp8, scale_pair, R, C, R_pad, C_pad, seed, rng_state);
    else        mt_quant_fp8_col_impl<false>(sTile, src, fp8, scale_pair, R, C, R_pad, C_pad, seed, rng_state);
}
