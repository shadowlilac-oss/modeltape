#pragma once
// SM121A Tensor-Core 64x64 unit lower-triangular inverse (WY) & 8-warp KDA sub-block-16 UT-transform.

#include "linear_attn/common/la_types.cuh"

// ============================================================================
// SM121A HMMA TENSOR CORE 64x64 UNIT LOWER-TRIANGULAR INVERSE
// ============================================================================
// Input : s_L[64 * 64] FP32 strictly lower +L (a_idx swizzled)
// Output: s_Tbf[64 * 64] swizzled BF16 T = (I + L)^{-1} (1 on diag, 0 on upper)
__device__ __forceinline__ void invert_unit_lower_64x64_tc(const float* s_L, __nv_bfloat16* s_Tbf) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t4 = lane & 3;

    // 1. Copy strictly lower off-diag 16x16 blocks of L -> s_Tbf, zero strictly upper
    for (int idx = tid; idx < 4096; idx += blockDim.x) {
        int r = idx >> 6, c = idx & 63;
        int br = r >> 4, bc = c >> 4;
        if (br != bc) {
            float v = (br > bc) ? s_L[a_idx(r, c)] : 0.0f;
            s_Tbf[swz_idx<64>(r, c)] = __float2bfloat16(v);
        }
    }

    // 2. Exact FP32 register-only 16x16 diagonal inverse (4 warps in parallel, 0 B stack!)
    if (wid < 4 && lane < 16) {
        int r0 = wid * 16;
        int j = lane;
        float tv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) tv[i] = (i == j) ? 1.0f : 0.0f;
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
            float acc = 0.0f;
            #pragma unroll
            for (int m = 0; m < i; ++m) {
                acc = __fmaf_rn(-s_L[a_idx(r0 + i, r0 + m)], tv[m], acc);
            }
            if (j < i) tv[i] = acc;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            s_Tbf[swz_idx<64>(r0 + i, r0 + j)] = __float2bfloat16(tv[i]);
        }
    }
    __syncthreads();

    // 3A. M_10 = -T_11 @ L_10 -> upper block (0,1); M_32 = -T_33 @ L_32 -> upper block (0,2)
    if (wid < 4) {
        int bp = wid >> 1;
        int n0 = (wid & 1) * 8;
        int rA = bp ? 48 : 16;
        int cB = bp ? 32 : 0;
        int dst_c = (bp ? 32 : 16) + n0;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_A_nn<64>(a0, a1, a2, a3, s_Tbf, rA, rA, lane);
        load_frag_B_nn<64>(b0, b1, s_Tbf, rA, cB + n0, lane);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        *reinterpret_cast<uint32_t*>(s_Tbf + swz_idx<64>(grp,     dst_c + 2 * t4)) = f32x2_to_bf16x2(-d0, -d1);
        *reinterpret_cast<uint32_t*>(s_Tbf + swz_idx<64>(grp + 8, dst_c + 2 * t4)) = f32x2_to_bf16x2(-d2, -d3);
    }
    __syncthreads();

    // 3B. T_10 = M_10 @ T_00 -> (1,0); T_32 = M_32 @ T_22 -> (3,2)
    if (wid < 4) {
        int bp = wid >> 1;
        int n0 = (wid & 1) * 8;
        int src_c = bp ? 32 : 16;
        int rT = bp ? 32 : 0;
        int dst_r = bp ? 48 : 16;
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        uint32_t a0, a1, a2, a3, b0, b1;
        load_frag_A_nn<64>(a0, a1, a2, a3, s_Tbf, 0, src_c, lane);
        load_frag_B_nn<64>(b0, b1, s_Tbf, rT, rT + n0, lane);
        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        *reinterpret_cast<uint32_t*>(s_Tbf + swz_idx<64>(dst_r + grp,     rT + n0 + 2 * t4)) = f32x2_to_bf16x2(d0, d1);
        *reinterpret_cast<uint32_t*>(s_Tbf + swz_idx<64>(dst_r + grp + 8, rT + n0 + 2 * t4)) = f32x2_to_bf16x2(d2, d3);
    }
    __syncthreads();

    // 3C. M_bot[32,32] = L_bot_left[32,32] @ T_top[32,32] -> upper right s_Tbf[0..31, 32..63]
    if (wid < 4) {
        int bm = wid >> 1;
        int bn = wid & 1;
        int rL = 32 + bm * 16;
        int cT = bn * 16;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                load_frag_A_nn<64>(a0, a1, a2, a3, s_Tbf, rL, k0, lane);
                load_frag_B_nn<64>(b0, b1, s_Tbf, k0, cT + nt * 8, lane);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int dc = 32 + cT + nt * 8 + 2 * t4;
            *reinterpret_cast<uint32_t*>(s_Tbf + swz_idx<64>(bm * 16 + grp,     dc)) = f32x2_to_bf16x2(d0, d1);
            *reinterpret_cast<uint32_t*>(s_Tbf + swz_idx<64>(bm * 16 + grp + 8, dc)) = f32x2_to_bf16x2(d2, d3);
        }
    }
    __syncthreads();

    // 3D. T_bot_left[32,32] = -T_bot[32,32] @ M_bot[32,32] -> lower left s_Tbf[32..63, 0..31]
    if (wid < 4) {
        int bm = wid >> 1;
        int bn = wid & 1;
        int rB = 32 + bm * 16;
        int cM = 32 + bn * 16;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (int k0 = 0; k0 < 32; k0 += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                load_frag_A_nn<64>(a0, a1, a2, a3, s_Tbf, rB, 32 + k0, lane);
                load_frag_B_nn<64>(b0, b1, s_Tbf, k0, cM + nt * 8, lane);
                mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
            int dc = bn * 16 + nt * 8 + 2 * t4;
            *reinterpret_cast<uint32_t*>(s_Tbf + swz_idx<64>(rB + grp,     dc)) = f32x2_to_bf16x2(-d0, -d1);
            *reinterpret_cast<uint32_t*>(s_Tbf + swz_idx<64>(rB + grp + 8, dc)) = f32x2_to_bf16x2(-d2, -d3);
        }
    }
    __syncthreads();

    // 3E. Zero all 6 strictly upper 16x16 blocks of s_Tbf
    for (int idx = tid; idx < 4096; idx += blockDim.x) {
        int r = idx >> 6, c = idx & 63;
        if ((r >> 4) < (c >> 4)) s_Tbf[swz_idx<64>(r, c)] = __float2bfloat16(0.0f);
    }
    __syncthreads();
}

// ============================================================================
// 8-WARP ULTRA-FAST KDA SUB-BLOCK-16 UT-TRANSFORM (ZERO OVERFLOW!)
// ============================================================================
template <int DK_MAX>
__device__ __forceinline__ void kda_tril_64x64_tc_v2(
    const __nv_bfloat16* s_A,
    const __nv_bfloat16* s_B,
    const float* s_G,
    const float* s_row_mul,
    float* s_out,
    void* s_scratch,
    int c_len, int D_k, bool strict_lower, int use_qmma
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int grp = lane >> 2;
    int t4 = lane & 3;

    for (int i = tid; i < 4096; i += 256) s_out[i] = 0.0f;
    __syncthreads();

    // 1. All 4 diagonal 16x16 blocks balanced across 64 4-lane groups (9 uniform steps!)
    {
        int sub_id = tid >> 2;
        int sub_l  = tid & 3;
        int bi     = sub_id >> 4;
        int p_idx  = sub_id & 15;
        int pair   = p_idx >> 1;
        int side   = p_idx & 1;
        int r0     = bi * 16;

        for (int step = 0; step < 9; ++step) {
            int k_idx = side * 9 + step;
            bool valid = (k_idx < 17);
            int li = (k_idx <= pair) ? pair : (15 - pair);
            int lj = (k_idx <= pair) ? k_idx : (k_idx - pair - 1);
            int gi = r0 + li;
            int gj = r0 + lj;
            valid = valid && (gi < c_len) && (strict_lower ? (li > lj) : (li >= lj));

            float acc = 0.0f;
            if (valid) {
                for (int d = sub_l * 2; d < D_k; d += 8) {
                    uint32_t pa = *reinterpret_cast<const uint32_t*>(s_A + swz_idx<DK_MAX>(gi, d));
                    uint32_t pb = *reinterpret_cast<const uint32_t*>(s_B + swz_idx<DK_MAX>(gj, d));
                    float a0, a1, b0, b1;
                    bf16x2_to_f32x2(pa, a0, a1);
                    bf16x2_to_f32x2(pb, b0, b1);
                    float dg0 = s_G[kda_g_idx<DK_MAX>(gi, d)] - s_G[kda_g_idx<DK_MAX>(gj, d)];
                    acc = __fmaf_rn(a0 * b0, fast_ex2_f32(dg0), acc);
                    if (d + 1 < D_k) {
                        float dg1 = s_G[kda_g_idx<DK_MAX>(gi, d + 1)] - s_G[kda_g_idx<DK_MAX>(gj, d + 1)];
                        acc = __fmaf_rn(a1 * b1, fast_ex2_f32(dg1), acc);
                    }
                }
            }
            acc = quad_reduce_sum(acc);
            if (valid && sub_l == 0) {
                float rm = (s_row_mul != nullptr) ? s_row_mul[gi] : 1.0f;
                s_out[a_idx(gi, gj)] = acc * rm;
            }
        }
    }
    __syncthreads();

    // 2. Strictly lower off-diagonal 16x16 blocks (bi > bj)
    if (use_qmma) {
        constexpr int N_BLK32 = DK_MAX >> 5;
        uint8_t* s_fA   = reinterpret_cast<uint8_t*>(s_scratch);
        uint8_t* s_fB0  = s_fA + 16 * DK_MAX;
        uint8_t* s_scA  = s_fB0 + 3 * 16 * DK_MAX;
        uint8_t* s_scB0 = s_scA + 16 * N_BLK32;

        for (int bi = 1; bi < 4; ++bi) {
            int r0 = bi * 16;
            if (r0 >= c_len) break;
            int total_blks = (1 + bi) * 16 * N_BLK32;
            for (int idx = tid; idx < total_blks; idx += 256) {
                int strip = idx / (16 * N_BLK32);
                int rem   = idx - strip * (16 * N_BLK32);
                int r     = rem / N_BLK32;
                int b     = rem - r * N_BLK32;
                int c     = b * 32;
                float vals[32];
                float amax = 0.0f;
                if (strip == 0) {
                    int gi = r0 + r;
                    float rm = (gi < c_len && s_row_mul != nullptr) ? s_row_mul[gi] : 1.0f;
                    #pragma unroll
                    for (int k = 0; k < 32; k += 2) {
                        int d = c + k;
                        if (gi < c_len && d < D_k) {
                            uint32_t pa = *reinterpret_cast<const uint32_t*>(s_A + swz_idx<DK_MAX>(gi, d));
                            float a0, a1; bf16x2_to_f32x2(pa, a0, a1);
                            float v0 = a0 * fast_ex2_f32(s_G[kda_g_idx<DK_MAX>(gi, d)] - s_G[kda_g_idx<DK_MAX>(r0, d)]) * rm;
                            float v1 = (d + 1 < D_k)
                                ? (a1 * fast_ex2_f32(s_G[kda_g_idx<DK_MAX>(gi, d + 1)] - s_G[kda_g_idx<DK_MAX>(r0, d + 1)]) * rm)
                                : 0.0f;
                            vals[k] = v0; vals[k + 1] = v1;
                            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
                        } else { vals[k] = 0.0f; vals[k + 1] = 0.0f; }
                    }
                } else {
                    int bj = strip - 1;
                    int gj = bj * 16 + r;
                    #pragma unroll
                    for (int k = 0; k < 32; k += 2) {
                        int d = c + k;
                        if (gj < c_len && d < D_k) {
                            uint32_t pb = *reinterpret_cast<const uint32_t*>(s_B + swz_idx<DK_MAX>(gj, d));
                            float b0, b1; bf16x2_to_f32x2(pb, b0, b1);
                            float v0 = b0 * fast_ex2_f32(s_G[kda_g_idx<DK_MAX>(r0, d)] - s_G[kda_g_idx<DK_MAX>(gj, d)]);
                            float v1 = (d + 1 < D_k)
                                ? (b1 * fast_ex2_f32(s_G[kda_g_idx<DK_MAX>(r0, d + 1)] - s_G[kda_g_idx<DK_MAX>(gj, d + 1)]))
                                : 0.0f;
                            vals[k] = v0; vals[k + 1] = v1;
                            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
                        } else { vals[k] = 0.0f; vals[k + 1] = 0.0f; }
                    }
                }
                float inv_sf;
                uint8_t sc = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
                auto pack16 = [&](int base) -> u32x4 {
                    u32x4 o;
                    o.x0 = (uint32_t)quant_f32x2_to_e4m3x2(vals[base+0]*inv_sf,  vals[base+1]*inv_sf)  | ((uint32_t)quant_f32x2_to_e4m3x2(vals[base+2]*inv_sf,  vals[base+3]*inv_sf)  << 16);
                    o.x1 = (uint32_t)quant_f32x2_to_e4m3x2(vals[base+4]*inv_sf,  vals[base+5]*inv_sf)  | ((uint32_t)quant_f32x2_to_e4m3x2(vals[base+6]*inv_sf,  vals[base+7]*inv_sf)  << 16);
                    o.x2 = (uint32_t)quant_f32x2_to_e4m3x2(vals[base+8]*inv_sf,  vals[base+9]*inv_sf)  | ((uint32_t)quant_f32x2_to_e4m3x2(vals[base+10]*inv_sf, vals[base+11]*inv_sf) << 16);
                    o.x3 = (uint32_t)quant_f32x2_to_e4m3x2(vals[base+12]*inv_sf, vals[base+13]*inv_sf) | ((uint32_t)quant_f32x2_to_e4m3x2(vals[base+14]*inv_sf, vals[base+15]*inv_sf) << 16);
                    return o;
                };
                uint8_t* dst_f  = (strip == 0) ? s_fA  : (s_fB0  + (strip - 1) * 16 * DK_MAX);
                uint8_t* dst_sc = (strip == 0) ? s_scA : (s_scB0 + (strip - 1) * 16 * N_BLK32);
                dst_sc[r * N_BLK32 + b] = sc;
                *reinterpret_cast<u32x4*>(dst_f + swz_fp8<DK_MAX>(r, c))      = pack16(0);
                *reinterpret_cast<u32x4*>(dst_f + swz_fp8<DK_MAX>(r, c + 16)) = pack16(16);
            }
            __syncthreads();

            if (wid < 2 * bi) {
                int bj = wid >> 1;
                int n0 = (wid & 1) * 8;
                int c0 = bj * 16;
                const uint8_t* fB  = s_fB0  + bj * 16 * DK_MAX;
                const uint8_t* scB = s_scB0 + bj * 16 * N_BLK32;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                #pragma unroll
                for (int ks = 0; ks < N_BLK32; ++ks) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    load_frag_A_fp8_nn<DK_MAX>(a0, a1, a2, a3, s_fA, 0, ks * 32, lane);
                    load_frag_B_fp8_nt<DK_MAX>(b0, b1, fB, n0, ks * 32, lane);
                    uint32_t sfa = (t4 < 2) ? (uint32_t)s_scA[(grp + t4 * 8) * N_BLK32 + ks] : 0u;
                    uint32_t sfb = (t4 == 0) ? (uint32_t)scB[(n0 + grp) * N_BLK32 + ks] : 0u;
                    qmma_sf_16832(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1, sfa, sfb);
                }
                s_out[a_idx(r0 + grp,     c0 + n0 + 2 * t4 + 0)] = d0;
                s_out[a_idx(r0 + grp,     c0 + n0 + 2 * t4 + 1)] = d1;
                s_out[a_idx(r0 + grp + 8, c0 + n0 + 2 * t4 + 0)] = d2;
                s_out[a_idx(r0 + grp + 8, c0 + n0 + 2 * t4 + 1)] = d3;
            }
            __syncthreads();
        }
    } else {
        __nv_bfloat16* s_stripA = reinterpret_cast<__nv_bfloat16*>(s_scratch);
        __nv_bfloat16* s_stripB = s_stripA + 16 * DK_MAX;
        for (int bi = 1; bi < 4; ++bi) {
            int r0 = bi * 16;
            if (r0 >= c_len) break;
            for (int idx = tid; idx < 16 * DK_MAX; idx += 256) {
                int r = idx / DK_MAX, d = idx - r * DK_MAX;
                int gi = r0 + r;
                float val = 0.0f;
                if (gi < c_len && d < D_k) {
                    float rm = (s_row_mul != nullptr) ? s_row_mul[gi] : 1.0f;
                    float dg = s_G[kda_g_idx<DK_MAX>(gi, d)] - s_G[kda_g_idx<DK_MAX>(r0, d)];
                    val = __bfloat162float(s_A[swz_idx<DK_MAX>(gi, d)]) * fast_ex2_f32(dg) * rm;
                }
                s_stripA[swz_idx<DK_MAX>(r, d)] = __float2bfloat16(val);
            }
            __syncthreads();

            for (int bj = 0; bj < bi; ++bj) {
                int c0 = bj * 16;
                for (int idx = tid; idx < 16 * DK_MAX; idx += 256) {
                    int c = idx / DK_MAX, d = idx - c * DK_MAX;
                    int gj = c0 + c;
                    float val = 0.0f;
                    if (gj < c_len && d < D_k) {
                        float dg = s_G[kda_g_idx<DK_MAX>(r0, d)] - s_G[kda_g_idx<DK_MAX>(gj, d)];
                        val = __bfloat162float(s_B[swz_idx<DK_MAX>(gj, d)]) * fast_ex2_f32(dg);
                    }
                    s_stripB[swz_idx<DK_MAX>(c, d)] = __float2bfloat16(val);
                }
                __syncthreads();

                if (wid < 2) {
                    int n0 = wid * 8;
                    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                    for (int k0 = 0; k0 < DK_MAX; k0 += 16) {
                        uint32_t a0, a1, a2, a3, b0, b1;
                        load_frag_A_nn<DK_MAX>(a0, a1, a2, a3, s_stripA, 0, k0, lane);
                        load_frag_B_nt<DK_MAX>(b0, b1, s_stripB, n0, k0, lane);
                        mma_m16n8k16_bf16(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                    }
                    s_out[a_idx(r0 + grp,     c0 + n0 + 2 * t4 + 0)] = d0;
                    s_out[a_idx(r0 + grp,     c0 + n0 + 2 * t4 + 1)] = d1;
                    s_out[a_idx(r0 + grp + 8, c0 + n0 + 2 * t4 + 0)] = d2;
                    s_out[a_idx(r0 + grp + 8, c0 + n0 + 2 * t4 + 1)] = d3;
                }
                __syncthreads();
            }
        }
    }
}
