#pragma once
 // Shared SM121A dual-output backward quantizer helpers (0B register spills).
 // Reused by csrc/gemm/quant/quant_dual_bwd.cu AND csrc/elementwise/gated_act/gated_act_gemm_quant_bwd.cu.
#include "gemm/gemm_common.cuh"

 // Row-wise helper for 128x128 tile in sTile[128 * 136]: emits dX operand A for rows [r_blk*128, +128).
 // Thread mapping: lane_c = tid & 7 (8 blocks of 16 across 128 cols), r_loc = (tid >> 3) + it*32 (4 iters).
template <int DX_MODE, bool USE_SR>
__device__ __forceinline__ void dual_emit_dx_row(
    const uint16_t* __restrict__ sTile,
    uint8_t* __restrict__ dx_q,
    uint8_t* __restrict__ dx_sf,
    uint32_t* __restrict__ dx_e,
    const float* __restrict__ dx_sp,
    int M_pad_dx, int K_pad_dx, int tm_dx,
    int r_blk, int c_blk, uint32_t seed_dx,
    uint32_t step_t = 0u,
    const float* __restrict__ col_scale = nullptr
) {
    int tid = threadIdx.x;
    int lane_c = tid & 7;
    int b16 = c_blk * 8 + lane_c;
    int blks16_dx = K_pad_dx >> 4;
    if (c_blk * 8 >= blks16_dx || r_blk * 128 >= M_pad_dx) return;

    bool col_ok = (b16 < blks16_dx);
    float inv_outer = dx_sp ? dx_sp[1] : 1.0f;

    float cs[16];
    if (col_scale != nullptr && col_ok) {
        const float4* cp = reinterpret_cast<const float4*>(col_scale + b16 * 16);
        float4 c0 = cp[0], c1 = cp[1], c2 = cp[2], c3 = cp[3];
        cs[0]=c0.x;
        cs[1]=c0.y;
        cs[2]=c0.z;
        cs[3]=c0.w;
        cs[4]=c1.x;
        cs[5]=c1.y;
        cs[6]=c1.z;
        cs[7]=c1.w;
        cs[8]=c2.x;
        cs[9]=c2.y;
        cs[10]=c2.z;
        cs[11]=c2.w;
        cs[12]=c3.x;
        cs[13]=c3.y;
        cs[14]=c3.z;
        cs[15]=c3.w;
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int r_loc = (tid >> 3) + it * 32;
        int row = r_blk * 128 + r_loc;
        bool row_ok = (row < M_pad_dx);
        bool valid = row_ok && col_ok;

        float f[16];
        const uint16_t* rp = sTile + r_loc * 136 + lane_c * 16;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float v = valid ? ptx_bf16_u16_to_f32(rp[i]) : 0.0f;
            if (col_scale != nullptr && col_ok) v *= cs[i];
            f[i] = v;
        }

        int row_tile = row / tm_dx;
        int row_in_t = row - row_tile * tm_dx;

        if constexpr (DX_MODE == 0 || DX_MODE == 5) {
            uint32_t p0, p1;
            uint8_t sf_b;
            if constexpr (DX_MODE == 5) {
                ptx_quant_16_e2m1_ue8m0<USE_SR>(
                    f, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16), p0, p1, sf_b, step_t
                );
            } else {
                ptx_quant_16_e2m1_dense<USE_SR>(
                    f, inv_outer, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16), p0, p1, sf_b, step_t
                );
            }
            if (valid) {
                *reinterpret_cast<uint2*>(dx_q + static_cast<int64_t>(row) * (K_pad_dx >> 1) + b16 * 8) = make_uint2(p0, p1);
            }
            uint32_t s0 = static_cast<uint32_t>(sf_b);
            uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 1);
            uint32_t s01 = s0 | (s1 << 8);
            uint32_t s23 = __shfl_xor_sync(0xffffffffu, s01, 2);
            if (valid && (lane_c & 3) == 0) {
                int num_kt = K_pad_dx >> 7;
                int k_tile = b16 >> 3;
                int half_k = (b16 >> 2) & 1;
                int64_t tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
                *reinterpret_cast<uint32_t*>(dx_sf + (tile_idx * tm_dx + row_in_t) * 8 + half_k * 4) = s01 | (s23 << 16);
            }
        } else if constexpr (DX_MODE == 1) {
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
                uint32_t r0 = ptx_hash_rng_u32(seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16));
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint32_t h = ptx_hash_rng_u32(r0, static_cast<uint32_t>(i), static_cast<uint32_t>(b16));
                    q[i] = ptx_sr_e2m1_f32(q[i], h + w);
                }
            }
            uint32_t pk = ptx_cvt_f32x8_to_e2m1x8(q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7]);
            if (valid) {
                *reinterpret_cast<uint32_t*>(dx_q + static_cast<int64_t>(row) * (K_pad_dx >> 2) + b16 * 4) = pk;
            }

            uint32_t e1 = __shfl_xor_sync(0xffffffffu, e8, 1);
            uint32_t e01 = e8 | (e1 << 8);
            uint32_t e23 = __shfl_xor_sync(0xffffffffu, e01, 2);
            int num_kt = K_pad_dx >> 8;
            int k_tile = b16 >> 4;
            int64_t tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
            if (valid && (lane_c & 3) == 0) {
                int qtr_k = (b16 >> 2) & 3;
                dx_e[(tile_idx * tm_dx + row_in_t) * 4 + qtr_k] = e01 | (e23 << 16);
            }
            uint32_t s0 = static_cast<uint32_t>(sf_b);
            uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
            uint32_t s01 = s0 | (s1 << 8);
            uint32_t s23 = __shfl_xor_sync(0xffffffffu, s01, 4);
            if (valid && lane_c == 0) {
                int half_k = (b16 >> 3) & 1;
                *reinterpret_cast<uint32_t*>(dx_sf + (tile_idx * tm_dx + row_in_t) * 8 + half_k * 4) = s01 | (s23 << 16);
            }
        } else if constexpr (DX_MODE == 2) {
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(f[i]));
            amax = pair_reduce_max(amax);
            float inv_sf;
            uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
            uint32_t p0 = gemm_pack_e4m3x4<USE_SR>(f[0],  f[1],  f[2],  f[3],  inv_sf, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 0), 0xA5A55A5Au, step_t);
            uint32_t p1 = gemm_pack_e4m3x4<USE_SR>(f[4],  f[5],  f[6],  f[7],  inv_sf, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 1), 0xA5A55A5Au, step_t);
            uint32_t p2 = gemm_pack_e4m3x4<USE_SR>(f[8],  f[9],  f[10], f[11], inv_sf, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 2), 0xA5A55A5Au, step_t);
            uint32_t p3 = gemm_pack_e4m3x4<USE_SR>(f[12], f[13], f[14], f[15], inv_sf, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 3), 0xA5A55A5Au, step_t);
            if (valid) {
                u32x4 pk = {p0, p1, p2, p3};
                st_global_128_ef(dx_q + static_cast<int64_t>(row) * K_pad_dx + b16 * 16, pk);
            }
            uint32_t s0 = static_cast<uint32_t>(sf_b);
            uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 2);
            if (valid && (lane_c & 3) == 0) {
                int num_kt = K_pad_dx >> 6;
                int k_tile = b16 >> 2;
                int64_t tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
                *reinterpret_cast<uint32_t*>(dx_sf + (tile_idx * tm_dx + row_in_t) * 4) = s0 | (s1 << 8);
            }
        } else if constexpr (DX_MODE == 6) {
            uint32_t p0 = gemm_pack_e4m3x4<USE_SR>(f[0],  f[1],  f[2],  f[3],  inv_outer, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 0), 0xA5A55A5Au, step_t);
            uint32_t p1 = gemm_pack_e4m3x4<USE_SR>(f[4],  f[5],  f[6],  f[7],  inv_outer, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 1), 0xA5A55A5Au, step_t);
            uint32_t p2 = gemm_pack_e4m3x4<USE_SR>(f[8],  f[9],  f[10], f[11], inv_outer, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 2), 0xA5A55A5Au, step_t);
            uint32_t p3 = gemm_pack_e4m3x4<USE_SR>(f[12], f[13], f[14], f[15], inv_outer, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 4 + 3), 0xA5A55A5Au, step_t);
            if (valid) {
                u32x4 pk = {p0, p1, p2, p3};
                st_global_128_ef(dx_q + static_cast<int64_t>(row) * K_pad_dx + b16 * 16, pk);
            }
        } else {
            float kept[8];
            uint32_t n0 = ptx_prune_24_elems_abs(&f[0],  &kept[0]);
            uint32_t n1 = ptx_prune_24_elems_abs(&f[4],  &kept[2]);
            uint32_t n2 = ptx_prune_24_elems_abs(&f[8],  &kept[4]);
            uint32_t n3 = ptx_prune_24_elems_abs(&f[12], &kept[6]);
            uint32_t e16 = n0 | (n1 << 4) | (n2 << 8) | (n3 << 12);
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(kept[i]));
            amax = quad_reduce_max(amax);
            float inv_sf;
            uint8_t sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
            uint32_t p0 = gemm_pack_e4m3x4<USE_SR>(kept[0], kept[1], kept[2], kept[3], inv_sf, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 2 + 0), 0x5A5AA5A5u, step_t);
            uint32_t p1 = gemm_pack_e4m3x4<USE_SR>(kept[4], kept[5], kept[6], kept[7], inv_sf, seed_dx, static_cast<uint32_t>(row), static_cast<uint32_t>(b16 * 2 + 1), 0x5A5AA5A5u, step_t);
            if (valid) {
                *reinterpret_cast<uint2*>(dx_q + static_cast<int64_t>(row) * (K_pad_dx >> 1) + b16 * 8) = make_uint2(p0, p1);
            }
            uint32_t e_hi = __shfl_xor_sync(0xffffffffu, e16, 1);
            int num_kt = K_pad_dx >> 7;
            int k_tile = b16 >> 3;
            int64_t tile_idx = static_cast<int64_t>(row_tile) * num_kt + k_tile;
            if (valid && (lane_c & 1) == 0) {
                int qtr_k = (b16 >> 1) & 3;
                dx_e[(tile_idx * tm_dx + row_in_t) * 4 + qtr_k] = e16 | (e_hi << 16);
            }
            uint32_t s0 = static_cast<uint32_t>(sf_b);
            uint32_t s1 = __shfl_xor_sync(0xffffffffu, s0, 4);
            if (valid && lane_c == 0) {
                *reinterpret_cast<uint32_t*>(dx_sf + (tile_idx * tm_dx + row_in_t) * 4) = s0 | (s1 << 8);
            }
        }
    }
}

 // Col-wise helper reusing sTile[128 * 136] for dW operand A (transposed [N, M]).
template <int DW_MODE, bool USE_SR>
__device__ __forceinline__ void dual_emit_dw_col(
    uint16_t* __restrict__ sTile,
    uint8_t* __restrict__ dw_q,
    uint8_t* __restrict__ dw_sf,
    uint32_t* __restrict__ dw_e,
    const float* __restrict__ dw_sp,
    int M_pad_dw, int K_pad_dw, int tm_dw,
    int r_blk, int c_blk, uint32_t seed_dw,
    uint32_t step_t = 0u
) {
    int tid = threadIdx.x;
    int cl = tid >> 1;
    int half_r = tid & 1;
    int out_row = c_blk * 128 + cl;
    int rb = half_r * 64;
    bool valid_dw = (c_blk * 128 < M_pad_dw) && (r_blk * 128 < K_pad_dw);
    float inv_outer = dw_sp ? dw_sp[1] : 1.0f;

    if constexpr (DW_MODE == 3) {
        uint32_t p[8];
        uint32_t e0 = 0u, e1 = 0u;
        uint8_t sf_b = 0u;
        if (valid_dw) {
            int r_blk_64 = r_blk * 2 + half_r;
            float kept[32];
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
            sf_b = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                p[j] = gemm_pack_e4m3x4<USE_SR>(
                    kept[j * 4], kept[j * 4 + 1], kept[j * 4 + 2], kept[j * 4 + 3], inv_sf,
                    seed_dw, static_cast<uint32_t>(out_row), static_cast<uint32_t>(r_blk_64 * 8 + j), 0x5A5AA5A5u, step_t
                );
            }
        }
        uint32_t sf_other = __shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(sf_b), 1);
        __syncthreads();
        if (!valid_dw) return;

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
            st_global_128_ef(dw_q + static_cast<int64_t>(g_row) * (K_pad_dw >> 1) + r_blk * 64 + q * 16, pk);
        }
        if (tid < 128) {
            int g_row = c_blk * 128 + tid;
            int out_rt = g_row / tm_dw;
            int out_rin = g_row - out_rt * tm_dw;
            int num_kt = K_pad_dw >> 7;
            int64_t tile_idx = static_cast<int64_t>(out_rt) * num_kt + r_blk;
            *reinterpret_cast<uint32_t*>(dw_sf + (tile_idx * tm_dw + out_rin) * 4) = sSf[tid];
            u32x4 ev = {sE[tid * 4 + 0], sE[tid * 4 + 1], sE[tid * 4 + 2], sE[tid * 4 + 3]};
            st_global_128_ef(dw_e + (tile_idx * tm_dw + out_rin) * 4, ev);
        }
    } else if constexpr (DW_MODE == 2) {
        uint4 out_q[4];
        uint32_t sf_pk = 0u;
        if (valid_dw) {
            uint8_t sf_pair[2];
            #pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                int r_base = rb + sub * 32;
                float amax = 0.0f;
                #pragma unroll
                for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(ptx_bf16_u16_to_f32(sTile[(r_base + i) * 136 + cl])));
                float inv_sf;
                sf_pair[sub] = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
                #pragma unroll
                for (int q2 = 0; q2 < 2; ++q2) {
                    uint32_t p4[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int r0 = r_base + q2 * 16 + j * 4;
                        p4[j] = gemm_pack_e4m3x4<USE_SR>(
                            ptx_bf16_u16_to_f32(sTile[(r0 + 0) * 136 + cl]),
                            ptx_bf16_u16_to_f32(sTile[(r0 + 1) * 136 + cl]),
                            ptx_bf16_u16_to_f32(sTile[(r0 + 2) * 136 + cl]),
                            ptx_bf16_u16_to_f32(sTile[(r0 + 3) * 136 + cl]),
                            inv_sf, seed_dw, static_cast<uint32_t>(out_row),
                            static_cast<uint32_t>((r_blk * 2 + half_r) * 16 + sub * 8 + q2 * 4 + j), 0x5A5AA5A5u, step_t
                        );
                    }
                    out_q[sub * 2 + q2] = make_uint4(p4[0], p4[1], p4[2], p4[3]);
                }
            }
            sf_pk = static_cast<uint32_t>(sf_pair[0]) | (static_cast<uint32_t>(sf_pair[1]) << 8);
        }
        __syncthreads();
        if (!valid_dw) return;

        uint4* sOut = reinterpret_cast<uint4*>(sTile);
        uint32_t* sSf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 16384);
        #pragma unroll
        for (int q = 0; q < 4; ++q) sOut[cl * 8 + ((half_r * 4 + q) ^ (cl & 7))] = out_q[q];
        sSf[cl * 2 + half_r] = sf_pk;
        __syncthreads();

        int q = tid & 7;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int row_loc = (tid >> 3) + it * 32;
            int g_row = c_blk * 128 + row_loc;
            int k_sub = r_blk * 128 + q * 16;
            if (k_sub < K_pad_dw) {
                uint4 v = sOut[row_loc * 8 + (q ^ (row_loc & 7))];
                u32x4 pk = {v.x, v.y, v.z, v.w};
                st_global_128_ef(dw_q + static_cast<int64_t>(g_row) * K_pad_dw + k_sub, pk);
            }
        }
        int g_row = c_blk * 128 + cl;
        int k_tile = r_blk * 2 + half_r;
        int num_kt = K_pad_dw >> 6;
        if (k_tile < num_kt) {
            int out_rt = g_row / tm_dw;
            int out_rin = g_row - out_rt * tm_dw;
            int64_t tile_idx = static_cast<int64_t>(out_rt) * num_kt + k_tile;
            *reinterpret_cast<uint32_t*>(dw_sf + (tile_idx * tm_dw + out_rin) * 4) = sSf[cl * 2 + half_r];
        }
    } else if constexpr (DW_MODE == 6) {
        uint4 out_q[4];
        if (valid_dw) {
            #pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                uint32_t p4[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int r0 = rb + q4 * 16 + j * 4;
                    p4[j] = gemm_pack_e4m3x4<USE_SR>(
                        ptx_bf16_u16_to_f32(sTile[(r0 + 0) * 136 + cl]),
                        ptx_bf16_u16_to_f32(sTile[(r0 + 1) * 136 + cl]),
                        ptx_bf16_u16_to_f32(sTile[(r0 + 2) * 136 + cl]),
                        ptx_bf16_u16_to_f32(sTile[(r0 + 3) * 136 + cl]),
                        inv_outer, seed_dw, static_cast<uint32_t>(out_row),
                        static_cast<uint32_t>((r_blk * 2 + half_r) * 16 + q4 * 4 + j), 0x5A5AA5A5u, step_t
                    );
                }
                out_q[q4] = make_uint4(p4[0], p4[1], p4[2], p4[3]);
            }
        }
        __syncthreads();
        if (!valid_dw) return;

        uint4* sOut = reinterpret_cast<uint4*>(sTile);
        #pragma unroll
        for (int q = 0; q < 4; ++q) sOut[cl * 8 + ((half_r * 4 + q) ^ (cl & 7))] = out_q[q];
        __syncthreads();

        int q = tid & 7;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int row_loc = (tid >> 3) + it * 32;
            int g_row = c_blk * 128 + row_loc;
            int k_sub = r_blk * 128 + q * 16;
            if (k_sub < K_pad_dw) {
                uint4 v = sOut[row_loc * 8 + (q ^ (row_loc & 7))];
                u32x4 pk = {v.x, v.y, v.z, v.w};
                st_global_128_ef(dw_q + static_cast<int64_t>(g_row) * K_pad_dw + k_sub, pk);
            }
        }
    } else if constexpr (DW_MODE == 1) {
        uint32_t p0 = 0u, p1 = 0u, p2 = 0u, p3 = 0u;
        uint32_t e32 = 0u;
        uint32_t sf_pk = 0u;
        if (valid_dw) {
            float f0[32], f1[32];
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                f0[i] = ptx_bf16_u16_to_f32(sTile[(rb + i) * 136 + cl]);
                f1[i] = ptx_bf16_u16_to_f32(sTile[(rb + 32 + i) * 136 + cl]);
            }
            uint8_t sf0, sf1;
            uint16_t e_lo, e_hi;
            ptx_quant_32_e2m1_sparse48<USE_SR>(
                f0, inv_outer, seed_dw, static_cast<uint32_t>(out_row),
                static_cast<uint32_t>(r_blk * 4 + half_r * 2), p0, p1, sf0, e_lo, step_t
            );
            ptx_quant_32_e2m1_sparse48<USE_SR>(
                f1, inv_outer, seed_dw, static_cast<uint32_t>(out_row),
                static_cast<uint32_t>(r_blk * 4 + half_r * 2 + 1), p2, p3, sf1, e_hi, step_t
            );
            sf_pk = static_cast<uint32_t>(sf0) | (static_cast<uint32_t>(sf1) << 8);
            e32 = static_cast<uint32_t>(e_lo) | (static_cast<uint32_t>(e_hi) << 16);
        }
        uint32_t sf_other = __shfl_xor_sync(0xffffffffu, sf_pk, 1);
        __syncthreads();
        if (!valid_dw) return;

        uint4* sOut = reinterpret_cast<uint4*>(sTile);
        uint32_t* sE = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 4096);
        uint32_t* sSf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 5120);
        sOut[cl * 2 + (half_r ^ (cl & 1))] = make_uint4(p0, p1, p2, p3);
        sE[cl * 2 + half_r] = e32;
        if (half_r == 0) sSf[cl] = sf_pk | (sf_other << 16);
        __syncthreads();

        int row_loc = tid >> 1;
        int q = tid & 1;
        int g_row = c_blk * 128 + row_loc;
        uint4 v = sOut[row_loc * 2 + (q ^ (row_loc & 1))];
        u32x4 pk = {v.x, v.y, v.z, v.w};
        st_global_128_ef(dw_q + static_cast<int64_t>(g_row) * (K_pad_dw >> 2) + r_blk * 32 + q * 16, pk);
        if (tid < 128) {
            int gr = c_blk * 128 + tid;
            int out_rt = gr / tm_dw;
            int out_rin = gr - out_rt * tm_dw;
            int num_kt = K_pad_dw >> 8;
            int k_tile = r_blk >> 1;
            int half_k = r_blk & 1;
            int64_t tile_idx = static_cast<int64_t>(out_rt) * num_kt + k_tile;
            *reinterpret_cast<uint32_t*>(dw_sf + (tile_idx * tm_dw + out_rin) * 8 + half_k * 4) = sSf[tid];
            *reinterpret_cast<uint2*>(dw_e + (tile_idx * tm_dw + out_rin) * 4 + half_k * 2) =
                make_uint2(sE[tid * 2 + 0], sE[tid * 2 + 1]);
        }
    } else {
        uint4 out_q[2];
        uint32_t sf_pk = 0u;
        if (valid_dw) {
            uint8_t sf_b[4];
            uint32_t p[8];
            int r_blk_64 = r_blk * 2 + half_r;
            #pragma unroll
            for (int b16 = 0; b16 < 4; ++b16) {
                float v16[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) v16[i] = ptx_bf16_u16_to_f32(sTile[(rb + b16 * 16 + i) * 136 + cl]);
                if constexpr (DW_MODE == 5) {
                    ptx_quant_16_e2m1_ue8m0<USE_SR>(
                        v16, seed_dw, static_cast<uint32_t>(out_row),
                        static_cast<uint32_t>(r_blk_64 * 4 + b16), p[b16 * 2 + 0], p[b16 * 2 + 1], sf_b[b16], step_t
                    );
                } else {
                    ptx_quant_16_e2m1_dense<USE_SR>(
                        v16, inv_outer, seed_dw, static_cast<uint32_t>(out_row),
                        static_cast<uint32_t>(r_blk_64 * 4 + b16), p[b16 * 2 + 0], p[b16 * 2 + 1], sf_b[b16], step_t
                    );
                }
            }
            out_q[0] = make_uint4(p[0], p[1], p[2], p[3]);
            out_q[1] = make_uint4(p[4], p[5], p[6], p[7]);
            sf_pk = static_cast<uint32_t>(sf_b[0]) | (static_cast<uint32_t>(sf_b[1]) << 8)
                  | (static_cast<uint32_t>(sf_b[2]) << 16) | (static_cast<uint32_t>(sf_b[3]) << 24);
        }
        __syncthreads();
        if (!valid_dw) return;

        uint4* sOut = reinterpret_cast<uint4*>(sTile);
        uint32_t* sSf = reinterpret_cast<uint32_t*>(reinterpret_cast<uint8_t*>(sTile) + 8192);
        sOut[cl * 4 + ((half_r * 2 + 0) ^ (cl & 3))] = out_q[0];
        sOut[cl * 4 + ((half_r * 2 + 1) ^ (cl & 3))] = out_q[1];
        sSf[cl * 2 + half_r] = sf_pk;
        __syncthreads();

        int q = tid & 3;
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            int row_loc = (tid >> 2) + it * 64;
            int g_row = c_blk * 128 + row_loc;
            uint4 v = sOut[row_loc * 4 + (q ^ (row_loc & 3))];
            u32x4 pk = {v.x, v.y, v.z, v.w};
            st_global_128_ef(dw_q + static_cast<int64_t>(g_row) * (K_pad_dw >> 1) + r_blk * 64 + q * 16, pk);
        }
        if (tid < 128) {
            int gr = c_blk * 128 + tid;
            int out_rt = gr / tm_dw;
            int out_rin = gr - out_rt * tm_dw;
            int num_kt = K_pad_dw >> 7;
            int64_t tile_idx = static_cast<int64_t>(out_rt) * num_kt + r_blk;
            *reinterpret_cast<uint2*>(dw_sf + (tile_idx * tm_dw + out_rin) * 8) =
                make_uint2(sSf[tid * 2 + 0], sSf[tid * 2 + 1]);
        }
    }
}
