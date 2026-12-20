 // SM121A (Blackwell GB10) Online 256-Bit LDG BF16 -> NVFP4 Row & Transposed Col Quantizers
 // (Dense SF_BLK=16/32 & 4:8-Sparse with optional unbiased E2M1 stochastic rounding, 0 spills).
#include "gemm/gemm_common.cuh"

 // 100% Coalesced 256-bit LDG Row-wise BF16 -> NVFP4 (1 thread per 16 logical elements).
 // Grid: (cdiv(R_pad * (K_pad / 16), 256),), Block: (256,)
template <int SF_BLK, bool IS_SPARSE, bool USE_SR, bool USE_UE8M0 = false>
__device__ __forceinline__ void mt_quant_nvfp4_row_impl(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf_tm,
    uint32_t* __restrict__ out_e_tm,
    const float* __restrict__ scale_pair,
    int R, int K, int R_pad, int K_pad, int tile_rows,
    uint32_t sr_seed,
    const int32_t* __restrict__ rng_state,
    const float* __restrict__ col_scale
) {
    int blks16_per_row = K_pad >> 4;
    int64_t tid = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    int64_t total = static_cast<int64_t>(R_pad) * blks16_per_row;
    if (tid >= total) return;

    int row = static_cast<int>(tid / blks16_per_row);
    int b16 = static_cast<int>(tid - static_cast<int64_t>(row) * blks16_per_row);
    bool row_val = (row < R);
    const __nv_bfloat16* rptr = src + static_cast<int64_t>(row) * K;
    float inv_outer = scale_pair ? scale_pair[1] : 1.0f;
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;

    float f[16];
    gemm_load_16_bf16_pred(rptr, b16 * 16, K, row_val, f);
    if (col_scale != nullptr && row_val) {
        const float4* cp = reinterpret_cast<const float4*>(col_scale + b16 * 16);
        float4 c0 = cp[0], c1 = cp[1], c2 = cp[2], c3 = cp[3];
        f[0] *= c0.x;
        f[1] *= c0.y;
        f[2] *= c0.z;
        f[3] *= c0.w;
        f[4] *= c1.x;
        f[5] *= c1.y;
        f[6] *= c1.z;
        f[7] *= c1.w;
        f[8] *= c2.x;
        f[9] *= c2.y;
        f[10] *= c2.z;
        f[11] *= c2.w;
        f[12] *= c3.x;
        f[13] *= c3.y;
        f[14] *= c3.z;
        f[15] *= c3.w;
    }

    int row_tile = row / tile_rows;
    int row_in_t = row - row_tile * tile_rows;

    if constexpr (!IS_SPARSE && SF_BLK == 16) {
        uint32_t p0, p1;
        uint8_t sf_b;
        if constexpr (USE_UE8M0) {
            ptx_quant_16_e2m1_ue8m0<USE_SR>(
                f, sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16), p0, p1, sf_b, step_t
            );
        } else {
            ptx_quant_16_e2m1_dense<USE_SR>(
                f, inv_outer, sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16), p0, p1, sf_b, step_t
            );
        }
        uint8_t* dst_fp4 = out_fp4 + static_cast<int64_t>(row) * (K_pad >> 1) + b16 * 8;
        *reinterpret_cast<uint2*>(dst_fp4) = make_uint2(p0, p1);

        uint32_t s0 = static_cast<uint32_t>(sf_b);
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 1);
        uint32_t s01 = s0 | (s1 << 8);
        uint32_t s23 = __shfl_xor_sync(0xffffffffu, s01, 2);
        if ((b16 & 3) == 0) {
            int num_kt = K_pad >> 7;
            int k_tile = b16 >> 3;
            int half_k = (b16 >> 2) & 1;
            int64_t sf_tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
            *reinterpret_cast<uint32_t*>(out_sf_tm + (sf_tile_idx * tile_rows + row_in_t) * 8 + half_k * 4) =
                s01 | (s23 << 16);
        }
    } else if constexpr (!IS_SPARSE && SF_BLK == 32) {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
        amax = pair_reduce_max(amax);
        float inv_sf;
        uint8_t sf_b = USE_SR
            ? encode_ue4m3_ceil(amax * inv_outer * (1.0f / 6.0f), inv_sf)
            : encode_ue4m3(amax * inv_outer * (1.0f / 6.0f), inv_sf);
        float sc = inv_outer * inv_sf;
        float q[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) q[i] = f[i] * sc;
        if constexpr (USE_SR) {
            uint32_t w = step_t * 0x9e3779b9u;
            uint32_t r0 = ptx_hash_rng_u32(sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16)) + w;
            uint32_t r1 = ptx_hash_rng_u32(sr_seed, static_cast<uint32_t>(row) ^ 0x55555555u, static_cast<uint32_t>(b16) + 1u) + w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i]     = ptx_sr_e2m1_f32(q[i],     r0 + static_cast<uint32_t>(i) * 0x6c8e9cf5u);
                q[i + 8] = ptx_sr_e2m1_f32(q[i + 8], r1 + static_cast<uint32_t>(i) * 0x6c8e9cf5u);
            }
        }
        uint32_t p0 = ptx_cvt_f32x8_to_e2m1x8(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
        uint32_t p1 = ptx_cvt_f32x8_to_e2m1x8(q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]);
        uint8_t* dst_fp4 = out_fp4 + static_cast<int64_t>(row) * (K_pad >> 1) + b16 * 8;
        *reinterpret_cast<uint2*>(dst_fp4) = make_uint2(p0, p1);

        uint32_t s0 = static_cast<uint32_t>(sf_b);
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
        uint32_t s01 = s0 | (s1 << 8);
        uint32_t s23 = __shfl_xor_sync(0xffffffffu, s01, 4);
        if ((b16 & 7) == 0) {
            int num_kt = K_pad >> 8;
            int k_tile = b16 >> 4;
            int half_k = (b16 >> 3) & 1;
            int64_t sf_tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
            *reinterpret_cast<uint32_t*>(out_sf_tm + (sf_tile_idx * tile_rows + row_in_t) * 8 + half_k * 4) =
                s01 | (s23 << 16);
        }
    } else {
        float kept[8];
        uint32_t nib0 = ptx_prune_48_pairs_l2(&f[0], &kept[0]);
        uint32_t nib1 = ptx_prune_48_pairs_l2(&f[8], &kept[4]);
        uint32_t e8 = nib0 | (nib1 << 4);
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(kept[i]));
        amax = pair_reduce_max(amax);
        float inv_sf;
        uint8_t sf_b = USE_SR
            ? encode_ue4m3_ceil(amax * inv_outer * (1.0f / 6.0f), inv_sf)
            : encode_ue4m3(amax * inv_outer * (1.0f / 6.0f), inv_sf);
        float sc = inv_outer * inv_sf;
        float q[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) q[i] = kept[i] * sc;
        if constexpr (USE_SR) {
            uint32_t w = step_t * 0x9e3779b9u;
            uint32_t r0 = ptx_hash_rng_u32(sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(b16)) + w;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                q[i] = ptx_sr_e2m1_f32(q[i], r0 + static_cast<uint32_t>(i) * 0x6c8e9cf5u);
            }
        }
        uint32_t p = ptx_cvt_f32x8_to_e2m1x8(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
        uint8_t* dst_fp4 = out_fp4 + static_cast<int64_t>(row) * (K_pad >> 2) + b16 * 4;
        *reinterpret_cast<uint32_t*>(dst_fp4) = p;

        uint32_t e1 = __shfl_xor_sync(0xffffffffu, e8, 1);
        uint32_t e01 = e8 | (e1 << 8);
        uint32_t e23 = __shfl_xor_sync(0xffffffffu, e01, 2);
        int num_kt = K_pad >> 8;
        int k_tile = b16 >> 4;
        int64_t tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
        if ((b16 & 3) == 0) {
            int qtr_k = (b16 >> 2) & 3;
            out_e_tm[(tile_idx * tile_rows + row_in_t) * 4 + qtr_k] = e01 | (e23 << 16);
        }
        uint32_t s0 = static_cast<uint32_t>(sf_b);
        uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
        uint32_t s01 = s0 | (s1 << 8);
        uint32_t s23 = __shfl_xor_sync(0xffffffffu, s01, 4);
        if ((b16 & 7) == 0) {
            int half_k = (b16 >> 3) & 1;
            *reinterpret_cast<uint32_t*>(out_sf_tm + (tile_idx * tile_rows + row_in_t) * 8 + half_k * 4) =
                s01 | (s23 << 16);
        }
    }
}

extern "C" __global__ void mt_quant_nvfp4_row_d16(
    const __nv_bfloat16* src, uint8_t* fp4, uint8_t* sf, const float* sp,
    int R, int K, int R_pad, int K_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state, const float* col_scale
) {
    if (use_sr) mt_quant_nvfp4_row_impl<16, false, true>(src, fp4, sf, nullptr, sp, R, K, R_pad, K_pad, tile_rows, seed, rng_state, col_scale);
    else        mt_quant_nvfp4_row_impl<16, false, false>(src, fp4, sf, nullptr, sp, R, K, R_pad, K_pad, tile_rows, seed, rng_state, col_scale);
}

extern "C" __global__ void mt_quant_nvfp4_row_d32(
    const __nv_bfloat16* src, uint8_t* fp4, uint8_t* sf, const float* sp,
    int R, int K, int R_pad, int K_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state, const float* col_scale
) {
    if (use_sr) mt_quant_nvfp4_row_impl<32, false, true>(src, fp4, sf, nullptr, sp, R, K, R_pad, K_pad, tile_rows, seed, rng_state, col_scale);
    else        mt_quant_nvfp4_row_impl<32, false, false>(src, fp4, sf, nullptr, sp, R, K, R_pad, K_pad, tile_rows, seed, rng_state, col_scale);
}

extern "C" __global__ void mt_quant_nvfp4_row_sp48(
    const __nv_bfloat16* src, uint8_t* fp4, uint8_t* sf, uint32_t* e, const float* sp,
    int R, int K, int R_pad, int K_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state, const float* col_scale
) {
    if (use_sr) mt_quant_nvfp4_row_impl<32, true, true>(src, fp4, sf, e, sp, R, K, R_pad, K_pad, tile_rows, seed, rng_state, col_scale);
    else        mt_quant_nvfp4_row_impl<32, true, false>(src, fp4, sf, e, sp, R, K, R_pad, K_pad, tile_rows, seed, rng_state, col_scale);
}

extern "C" __global__ void mt_quant_nvfp4_e8_row_d16(
    const __nv_bfloat16* src, uint8_t* fp4, uint8_t* sf,
    int R, int K, int R_pad, int K_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    if (use_sr) mt_quant_nvfp4_row_impl<16, false, true, true>(src, fp4, sf, nullptr, nullptr, R, K, R_pad, K_pad, tile_rows, seed, rng_state, nullptr);
    else        mt_quant_nvfp4_row_impl<16, false, false, true>(src, fp4, sf, nullptr, nullptr, R, K, R_pad, K_pad, tile_rows, seed, rng_state, nullptr);
}

 // Single-pass 128x128 SMEM Transpose + Col-wise NVFP4 Quantizer (for BWD dY, W_col, X_col).
 // Grid: (C_pad / 128, R_pad / 128), Block: (256,)
template <int SF_BLK, bool IS_SPARSE, bool USE_SR, bool USE_UE8M0 = false>
__device__ __forceinline__ void mt_quant_nvfp4_col_impl(
    uint16_t* __restrict__ sTile,
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ col_fp4,
    uint8_t* __restrict__ col_sf_tm,
    uint32_t* __restrict__ col_e_tm,
    const float* __restrict__ scale_pair,
    int R, int C, int R_pad, int C_pad, int col_tile_rows,
    uint32_t sr_seed,
    const int32_t* __restrict__ rng_state
) {
    int tid = threadIdx.x;
    int c_blk = blockIdx.x;
    int r_blk = blockIdx.y;
    float inv_outer = scale_pair ? scale_pair[1] : 1.0f;
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;

    gemm_load_bf16_tile_128c<128>(sTile, src, R, C, r_blk, c_blk);

    int cl = tid >> 1;
    int half_r = tid & 1;
    int out_row = c_blk * 128 + cl;

    if constexpr (!IS_SPARSE && SF_BLK == 16) {
        uint32_t p[8];
        uint32_t sf_pack = 0u;
        #pragma unroll
        for (int b = 0; b < 4; ++b) {
            float f[16];
            int rbase = half_r * 64 + b * 16;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                f[i] = ptx_bf16_u16_to_f32(sTile[(rbase + i) * 136 + cl]);
            }
            uint32_t p0, p1;
            uint8_t sf_b;
            if constexpr (USE_UE8M0) {
                ptx_quant_16_e2m1_ue8m0<USE_SR>(
                    f, sr_seed, static_cast<uint32_t>(out_row),
                    static_cast<uint32_t>(r_blk * 8 + half_r * 4 + b), p0, p1, sf_b, step_t
                );
            } else {
                ptx_quant_16_e2m1_dense<USE_SR>(
                    f, inv_outer, sr_seed, static_cast<uint32_t>(out_row),
                    static_cast<uint32_t>(r_blk * 8 + half_r * 4 + b), p0, p1, sf_b, step_t
                );
            }
            p[b * 2 + 0] = p0;
            p[b * 2 + 1] = p1;
            sf_pack |= (static_cast<uint32_t>(sf_b) << (b * 8));
        }
        __syncthreads();

        uint4* sOut = reinterpret_cast<uint4*>(sTile);
        uint32_t* sSf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 8192);
        sOut[cl * 4 + ((half_r * 2 + 0) ^ (cl & 3))] = make_uint4(p[0], p[1], p[2], p[3]);
        sOut[cl * 4 + ((half_r * 2 + 1) ^ (cl & 3))] = make_uint4(p[4], p[5], p[6], p[7]);
        sSf[cl * 2 + half_r] = sf_pack;
        __syncthreads();

        int q = tid & 3;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int row_loc = (tid >> 2) + it * 64;
            int g_row = c_blk * 128 + row_loc;
            uint4 v = sOut[row_loc * 4 + (q ^ (row_loc & 3))];
            u32x4 pk = {v.x, v.y, v.z, v.w};
            st_global_128_ef(col_fp4 + static_cast<int64_t>(g_row) * (R_pad >> 1) + r_blk * 64 + q * 16, pk);
        }
        if (tid < 128) {
            int g_row = c_blk * 128 + tid;
            int g_rt = g_row / col_tile_rows;
            int g_rin = g_row - g_rt * col_tile_rows;
            int num_kt = R_pad >> 7;
            int64_t sf_tile_idx = static_cast<int64_t>(g_rt) * num_kt + r_blk;
            st_global_64(col_sf_tm + (sf_tile_idx * col_tile_rows + g_rin) * 8, sSf[tid * 2 + 0], sSf[tid * 2 + 1]);
        }
    } else if constexpr (!IS_SPARSE && SF_BLK == 32) {
        uint4 out_q[2];
        uint32_t sf16 = 0u;
        #pragma unroll
        for (int b32 = 0; b32 < 2; ++b32) {
            float f[32];
            int rbase = half_r * 64 + b32 * 32;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                f[i] = ptx_bf16_u16_to_f32(sTile[(rbase + i) * 136 + cl]);
            }
            uint32_t p0, p1, p2, p3;
            uint8_t sf_b;
            ptx_quant_32_e2m1_dense<USE_SR>(
                f, inv_outer, sr_seed, static_cast<uint32_t>(out_row),
                static_cast<uint32_t>(r_blk * 4 + half_r * 2 + b32), p0, p1, p2, p3, sf_b, step_t
            );
            out_q[b32] = make_uint4(p0, p1, p2, p3);
            sf16 |= (static_cast<uint32_t>(sf_b) << (b32 * 8));
        }
        uint32_t sf_other = __shfl_xor_sync(0xffffffffu, sf16, 1);
        __syncthreads();

        uint4* sOut = reinterpret_cast<uint4*>(sTile);
        uint32_t* sSf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 8192);
        sOut[cl * 4 + ((half_r * 2 + 0) ^ (cl & 3))] = out_q[0];
        sOut[cl * 4 + ((half_r * 2 + 1) ^ (cl & 3))] = out_q[1];
        if (half_r == 0) sSf[cl] = sf16 | (sf_other << 16);
        __syncthreads();

        int q = tid & 3;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int row_loc = (tid >> 2) + it * 64;
            int g_row = c_blk * 128 + row_loc;
            uint4 v = sOut[row_loc * 4 + (q ^ (row_loc & 3))];
            u32x4 pk = {v.x, v.y, v.z, v.w};
            st_global_128_ef(col_fp4 + static_cast<int64_t>(g_row) * (R_pad >> 1) + r_blk * 64 + q * 16, pk);
        }
        if (tid < 128) {
            int g_row = c_blk * 128 + tid;
            int g_rt = g_row / col_tile_rows;
            int g_rin = g_row - g_rt * col_tile_rows;
            int num_kt = R_pad >> 8;
            int k_tile = r_blk >> 1;
            int sub_off = (r_blk & 1) * 4;
            int64_t sf_tile_idx = static_cast<int64_t>(g_rt) * num_kt + k_tile;
            *reinterpret_cast<uint32_t*>(col_sf_tm + (sf_tile_idx * col_tile_rows + g_rin) * 8 + sub_off) = sSf[tid];
        }
    } else {
        float f0[32], f1[32];
        int rbase = half_r * 64;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            f0[i] = ptx_bf16_u16_to_f32(sTile[(rbase + i) * 136 + cl]);
            f1[i] = ptx_bf16_u16_to_f32(sTile[(rbase + 32 + i) * 136 + cl]);
        }
        uint32_t p0, p1, p2, p3;
        uint8_t sf0, sf1;
        uint16_t e_lo, e_hi;
        ptx_quant_32_e2m1_sparse48<USE_SR>(
            f0, inv_outer, sr_seed, static_cast<uint32_t>(out_row),
            static_cast<uint32_t>(r_blk * 4 + half_r * 2), p0, p1, sf0, e_lo, step_t
        );
        ptx_quant_32_e2m1_sparse48<USE_SR>(
            f1, inv_outer, sr_seed, static_cast<uint32_t>(out_row),
            static_cast<uint32_t>(r_blk * 4 + half_r * 2 + 1), p2, p3, sf1, e_hi, step_t
        );
        uint32_t sf16 = static_cast<uint32_t>(sf0) | (static_cast<uint32_t>(sf1) << 8);
        uint32_t sf_other = __shfl_xor_sync(0xffffffffu, sf16, 1);
        uint32_t e32 = static_cast<uint32_t>(e_lo) | (static_cast<uint32_t>(e_hi) << 16);
        __syncthreads();

        uint4* sOut = reinterpret_cast<uint4*>(sTile);
        uint32_t* sSf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 4096);
        uint32_t* sE = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 4608);
        sOut[cl * 2 + (half_r ^ (cl & 1))] = make_uint4(p0, p1, p2, p3);
        if (half_r == 0) sSf[cl] = sf16 | (sf_other << 16);
        sE[cl * 2 + half_r] = e32;
        __syncthreads();

        int q = tid & 1;
        int row_loc = tid >> 1;
        int g_row = c_blk * 128 + row_loc;
        uint4 v = sOut[row_loc * 2 + (q ^ (row_loc & 1))];
        u32x4 pk = {v.x, v.y, v.z, v.w};
        st_global_128_ef(col_fp4 + static_cast<int64_t>(g_row) * (R_pad >> 2) + r_blk * 32 + q * 16, pk);

        if (tid < 128) {
            int r_row = c_blk * 128 + tid;
            int g_rt = r_row / col_tile_rows;
            int g_rin = r_row - g_rt * col_tile_rows;
            int num_kt = R_pad >> 8;
            int k_tile = r_blk >> 1;
            int half_k = r_blk & 1;
            int64_t tile_idx = static_cast<int64_t>(g_rt) * num_kt + k_tile;
            *reinterpret_cast<uint32_t*>(col_sf_tm + (tile_idx * col_tile_rows + g_rin) * 8 + half_k * 4) = sSf[tid];
            st_global_64(col_e_tm + (tile_idx * col_tile_rows + g_rin) * 4 + half_k * 2, sE[tid * 2 + 0], sE[tid * 2 + 1]);
        }
    }
}

extern "C" __global__ void mt_quant_nvfp4_col_d16(
    const __nv_bfloat16* src, uint8_t* fp4, uint8_t* sf, const float* sp,
    int R, int C, int R_pad, int C_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    if (use_sr) mt_quant_nvfp4_col_impl<16, false, true>(sTile, src, fp4, sf, nullptr, sp, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
    else        mt_quant_nvfp4_col_impl<16, false, false>(sTile, src, fp4, sf, nullptr, sp, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
}

extern "C" __global__ void mt_quant_nvfp4_col_d32(
    const __nv_bfloat16* src, uint8_t* fp4, uint8_t* sf, const float* sp,
    int R, int C, int R_pad, int C_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    if (use_sr) mt_quant_nvfp4_col_impl<32, false, true>(sTile, src, fp4, sf, nullptr, sp, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
    else        mt_quant_nvfp4_col_impl<32, false, false>(sTile, src, fp4, sf, nullptr, sp, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
}

extern "C" __global__ void mt_quant_nvfp4_col_sp48(
    const __nv_bfloat16* src, uint8_t* fp4, uint8_t* sf, uint32_t* e, const float* sp,
    int R, int C, int R_pad, int C_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    if (use_sr) mt_quant_nvfp4_col_impl<32, true, true>(sTile, src, fp4, sf, e, sp, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
    else        mt_quant_nvfp4_col_impl<32, true, false>(sTile, src, fp4, sf, e, sp, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
}

extern "C" __global__ void mt_quant_nvfp4_e8_col_d16(
    const __nv_bfloat16* src, uint8_t* fp4, uint8_t* sf,
    int R, int C, int R_pad, int C_pad, int tile_rows, uint32_t seed, int use_sr,
    const int32_t* rng_state
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];
    if (use_sr) mt_quant_nvfp4_col_impl<16, false, true, true>(sTile, src, fp4, sf, nullptr, nullptr, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
    else        mt_quant_nvfp4_col_impl<16, false, false, true>(sTile, src, fp4, sf, nullptr, nullptr, R, C, R_pad, C_pad, tile_rows, seed, rng_state);
}
