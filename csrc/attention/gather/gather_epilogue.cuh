#pragma once
// Canonical cross-precision SM121A Gather-Sparse epilogue, UBLKRED BF16 scatter,
// cross-warp reduction, and p_teacher distillation score helpers.

#include "attention/gather/gather_common.cuh"

// ----------------------------------------------------------------------------
// 1. Odd-D Safe Pair Store & Warp 16xD 256-Bit Epilogue Store
// ----------------------------------------------------------------------------

__device__ __forceinline__ void gs_store_bf16_pair_safe(
    __nv_bfloat16* dst, int col, int D_real, float v0, float v1
) {
    if (col + 1 < D_real && ((reinterpret_cast<uintptr_t>(dst + col) & 3u) == 0u)) {
        *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(v0, v1);
    } else {
        if (col < D_real) {
            dst[col] = __float2bfloat16(v0);
        }
        if (col + 1 < D_real) {
            dst[col + 1] = __float2bfloat16(v1);
        }
    }
}

template <int D_PER_W, bool HAS_SCALE = true>
__device__ __forceinline__ void gs_store_warp_16xD(
    __nv_bfloat16* __restrict__ out_base,
    uint16_t* __restrict__ sStage,
    const float (&acc)[4][D_PER_W / 8],
    float sc_hi, float sc_lo,
    int q_tok, int H_q, int head0, int w_hlen, int col0, int D_real, int lane, int max_cols = D_PER_W
) {
    static_assert(D_PER_W <= 576 && (D_PER_W % 16) == 0, "gs_store_warp_16xD expects D_PER_W multiple of 16 <= 576");
    constexpr int NT = D_PER_W / 8;
    uint32_t sStage_saddr = ptx_smem_u32(sStage);
    int sr = lane & 15;
    int sc = ((lane >> 4) & 1) * 8;
    #pragma unroll
    for (int dn = 0; dn < NT; dn += 2) {
        uint32_t r0, r1, r2, r3;
        if constexpr (HAS_SCALE) {
            r0 = f32x2_to_bf16x2(acc[0][dn]     * sc_hi, acc[1][dn]     * sc_hi);
            r1 = f32x2_to_bf16x2(acc[2][dn]     * sc_lo, acc[3][dn]     * sc_lo);
            r2 = f32x2_to_bf16x2(acc[0][dn + 1] * sc_hi, acc[1][dn + 1] * sc_hi);
            r3 = f32x2_to_bf16x2(acc[2][dn + 1] * sc_lo, acc[3][dn + 1] * sc_lo);
        } else {
            r0 = f32x2_to_bf16x2(acc[0][dn],     acc[1][dn]);
            r1 = f32x2_to_bf16x2(acc[2][dn],     acc[3][dn]);
            r2 = f32x2_to_bf16x2(acc[0][dn + 1], acc[1][dn + 1]);
            r3 = f32x2_to_bf16x2(acc[2][dn + 1], acc[3][dn + 1]);
        }
        ptx_stmatrix_x4_saddr(
            sStage_saddr + static_cast<uint32_t>(swz_bf16_strip64(sr, dn * 8 + sc, 16) * 2),
            r0, r1, r2, r3
        );
    }
    ptx_bar_warp_sync();
    int rem_d = D_real - col0;
    if (rem_d <= 0 || w_hlen <= 0) {
        return;
    }
    int cap_d = (max_cols < D_PER_W) ? max_cols : D_PER_W;
    int valid_d = (rem_d > cap_d) ? cap_d : rem_d;
    bool fast256 = ((D_real & 15) == 0) && ((col0 & 15) == 0) && ((valid_d & 15) == 0) &&
                   ((reinterpret_cast<uintptr_t>(out_base) & 31u) == 0u);
    if (fast256) {
        int n16 = valid_d >> 4;
        if constexpr (D_PER_W <= 64) {
            int sub_r = lane >> 2;
            int sub_c16 = lane & 3;
            for (int r0 = 0; r0 < w_hlen; r0 += 8) {
                int r = r0 + sub_r;
                if (r < w_hlen && sub_c16 < n16) {
                    int c = sub_c16 << 4;
                    uint4 lo = *reinterpret_cast<const uint4*>(&sStage[swz_bf16_strip64(r, c, 16)]);
                    uint4 hi = *reinterpret_cast<const uint4*>(&sStage[swz_bf16_strip64(r, c + 8, 16)]);
                    u32x8 v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    st_global_256_na_efl2(
                        out_base + (static_cast<int64_t>(q_tok) * H_q + head0 + r) * D_real + col0 + c, v
                    );
                }
            }
        } else if constexpr (D_PER_W <= 128) {
            int sub_r = lane >> 3;
            int sub_c16 = lane & 7;
            for (int r0 = 0; r0 < w_hlen; r0 += 4) {
                int r = r0 + sub_r;
                if (r < w_hlen && sub_c16 < n16) {
                    int c = sub_c16 << 4;
                    uint4 lo = *reinterpret_cast<const uint4*>(&sStage[swz_bf16_strip64(r, c, 16)]);
                    uint4 hi = *reinterpret_cast<const uint4*>(&sStage[swz_bf16_strip64(r, c + 8, 16)]);
                    u32x8 v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    st_global_256_na_efl2(
                        out_base + (static_cast<int64_t>(q_tok) * H_q + head0 + r) * D_real + col0 + c, v
                    );
                }
            }
        } else {
            for (int r = 0; r < w_hlen; ++r) {
                __nv_bfloat16* dst = out_base + (static_cast<int64_t>(q_tok) * H_q + head0 + r) * D_real + col0;
                for (int c16 = lane; c16 < n16; c16 += 32) {
                    int c = c16 << 4;
                    uint4 lo = *reinterpret_cast<const uint4*>(&sStage[swz_bf16_strip64(r, c, 16)]);
                    uint4 hi = *reinterpret_cast<const uint4*>(&sStage[swz_bf16_strip64(r, c + 8, 16)]);
                    u32x8 v{lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
                    st_global_256_na_efl2(dst + c, v);
                }
            }
        }
    } else {
        for (int r = 0; r < w_hlen; ++r) {
            __nv_bfloat16* dst = out_base + (static_cast<int64_t>(q_tok) * H_q + head0 + r) * D_real + col0;
            for (int c = lane; c < valid_d; c += 32) {
                dst[c] = __ushort_as_bfloat16(sStage[swz_bf16_strip64(r, c, 16)]);
            }
        }
    }
    ptx_bar_warp_sync();
}

// Atomic UBLKRED BF16 reduce-add epilogue for multi-bucket L2-windowed Gather backward dQ.
template <int D_PER_W>
__device__ __forceinline__ void gs_reduce_add_warp_16xD(
    __nv_bfloat16* __restrict__ out_base,
    uint16_t* __restrict__ sStage,
    const float (&acc)[4][D_PER_W / 8],
    int q_tok, int H_q, int head0, int w_hlen, int col0, int D_real, uint64_t pol_el, int lane,
    int max_cols = D_PER_W
) {
    static_assert(D_PER_W <= 576 && (D_PER_W % 16) == 0, "gs_reduce_add_warp_16xD expects D_PER_W multiple of 16 <= 576");
    constexpr int NT = D_PER_W / 8;
    int rem_d = D_real - col0;
    if (rem_d <= 0 || w_hlen <= 0) {
        return;
    }
    int cap_d = (max_cols < D_PER_W) ? max_cols : D_PER_W;
    int valid_d = (rem_d > cap_d) ? cap_d : rem_d;
    int g = lane >> 2;
    int lt = lane & 3;
    uint32_t nz_hi = 0u;
    uint32_t nz_lo = 0u;
    #pragma unroll
    for (int dn = 0; dn < NT; ++dn) {
        if (dn * 8 >= valid_d) {
            break;
        }
        int c0 = dn * 8 + lt * 2;
        uint32_t b_hi = f32x2_to_bf16x2(acc[0][dn], acc[1][dn]);
        uint32_t b_lo = f32x2_to_bf16x2(acc[2][dn], acc[3][dn]);
        nz_hi |= (b_hi & 0x7fff7fffu);
        nz_lo |= (b_lo & 0x7fff7fffu);
        *reinterpret_cast<uint32_t*>(&sStage[g * D_PER_W + c0]) = b_hi;
        *reinterpret_cast<uint32_t*>(&sStage[(g + 8) * D_PER_W + c0]) = b_lo;
    }
    nz_hi |= __shfl_xor_sync(0xffffffffu, nz_hi, 1);
    nz_hi |= __shfl_xor_sync(0xffffffffu, nz_hi, 2);
    nz_lo |= __shfl_xor_sync(0xffffffffu, nz_lo, 1);
    nz_lo |= __shfl_xor_sync(0xffffffffu, nz_lo, 2);
    uint32_t hi_bal = __ballot_sync(0xffffffffu, (lt == 0) && (nz_hi != 0u));
    uint32_t lo_bal = __ballot_sync(0xffffffffu, (lt == 0) && (nz_lo != 0u));
    if ((hi_bal | lo_bal) == 0u) {
        return;
    }
    bool fast_ublk = ((valid_d & 7) == 0) && ((D_real & 7) == 0) && ((col0 & 7) == 0) &&
                     ((reinterpret_cast<uintptr_t>(out_base) & 15u) == 0u);
    if (fast_ublk) {
        uint32_t sStage_saddr = ptx_smem_u32(sStage);
        uint32_t nbytes = static_cast<uint32_t>(valid_d * 2);
        ptx_fence_proxy_async_cta();
        ptx_bar_warp_sync();
        if (ptx_elect_sync()) {
            for (int r = 0; r < w_hlen; ++r) {
                uint32_t bit = (r < 8) ? ((hi_bal >> (r * 4)) & 1u) : ((lo_bal >> ((r - 8) * 4)) & 1u);
                if (bit != 0u) {
                    __nv_bfloat16* dst = out_base + (static_cast<int64_t>(q_tok) * H_q + head0 + r) * D_real + col0;
                    ptx_tma_reduce_add_bf16_hint(
                        dst, sStage_saddr + static_cast<uint32_t>(r * (D_PER_W * 2)), nbytes, pol_el
                    );
                }
            }
            ptx_tma_bulk_commit();
            ptx_tma_bulk_wait_read<0>();
        }
        ptx_bar_warp_sync();
    } else {
        ptx_bar_warp_sync();
        for (int r = 0; r < w_hlen; ++r) {
            uint32_t bit = (r < 8) ? ((hi_bal >> (r * 4)) & 1u) : ((lo_bal >> ((r - 8) * 4)) & 1u);
            if (bit == 0u) {
                continue;
            }
            __nv_bfloat16* dst = out_base + (static_cast<int64_t>(q_tok) * H_q + head0 + r) * D_real + col0;
            for (int c = lane; c < valid_d; c += 32) {
                atomicAdd(dst + c, __ushort_as_bfloat16(sStage[r * D_PER_W + c]));
            }
        }
        ptx_bar_warp_sync();
    }
}

// ----------------------------------------------------------------------------
// 2. UBLKRED BF16 Scatter Helper (dK / dV) — Bank-Free Stride + Pipelined Wait + Zero-Row Skip
// ----------------------------------------------------------------------------

__device__ __forceinline__ void gs_scatter_bulk_drain() {
    if (ptx_elect_sync()) {
        ptx_tma_bulk_wait_read<0>();
    }
    ptx_bar_warp_sync();
}

template <int COLS, int ROW_STRIDE_ELEMS = COLS, bool PIPELINED_WAIT = false, int WAIT_DEPTH = 0>
__device__ __forceinline__ void gs_scatter_bf16_16xN(
    const float (&acc)[4][COLS / 8],
    uint16_t* sOut_w, uint32_t sOut_w_saddr,
    __nv_bfloat16* out_base, const int32_t* sIdx_base,
    int H_k, int hk, int D_real, int col_blk, uint64_t pol_el, int lane
) {
    static_assert(COLS <= 64 && (COLS % 8) == 0, "COLS must be <= 64 and a multiple of 8");
    static_assert(ROW_STRIDE_ELEMS >= COLS && (ROW_STRIDE_ELEMS % 8) == 0, "ROW_STRIDE_ELEMS must be >= COLS and 16B-aligned");
    constexpr int NT = COLS / 8;
    int rem_cols = D_real - col_blk;
    if (rem_cols <= 0) {
        return;
    }
    int n_valid = (rem_cols > COLS) ? COLS : rem_cols;
    if constexpr (PIPELINED_WAIT) {
        if (ptx_elect_sync()) {
            ptx_tma_bulk_wait_read<WAIT_DEPTH>();
        }
        ptx_bar_warp_sync();
    }
    int g = lane >> 2;
    int lt = lane & 3;
    #pragma unroll
    for (int dn = 0; dn < NT; ++dn) {
        int c0 = dn * 8 + lt * 2;
        *reinterpret_cast<uint32_t*>(&sOut_w[g * ROW_STRIDE_ELEMS + c0]) =
            f32x2_to_bf16x2(acc[0][dn], acc[1][dn]);
        *reinterpret_cast<uint32_t*>(&sOut_w[(g + 8) * ROW_STRIDE_ELEMS + c0]) =
            f32x2_to_bf16x2(acc[2][dn], acc[3][dn]);
    }
    bool fast_ublk = ((n_valid & 7) == 0) && ((D_real & 7) == 0) && ((col_blk & 7) == 0) &&
                     ((reinterpret_cast<uintptr_t>(out_base) & 15u) == 0u);
    if (fast_ublk) {
        uint32_t nbytes = static_cast<uint32_t>(n_valid * 2);
        ptx_fence_proxy_async_cta();
        ptx_bar_warp_sync();
        if (ptx_elect_sync()) {
            #pragma unroll
            for (int r = 0; r < 16; ++r) {
                int tok = sIdx_base[r];
                if (tok >= 0) {
                    __nv_bfloat16* dst = out_base + (static_cast<int64_t>(tok) * H_k + hk) * D_real + col_blk;
                    ptx_tma_reduce_add_bf16_hint(
                        dst, sOut_w_saddr + static_cast<uint32_t>(r * (ROW_STRIDE_ELEMS * 2)), nbytes, pol_el
                    );
                }
            }
            ptx_tma_bulk_commit();
            if constexpr (!PIPELINED_WAIT) {
                ptx_tma_bulk_wait_read<0>();
            }
        }
        if constexpr (!PIPELINED_WAIT) {
            ptx_bar_warp_sync();
        }
    } else {
        ptx_bar_warp_sync();
        int sub_r = lane >> 3;
        int sub_c = (lane & 7) * 8;
        #pragma unroll
        for (int rb = 0; rb < 16; rb += 4) {
            int r = rb + sub_r;
            int tok = sIdx_base[r];
            if (tok >= 0 && sub_c < n_valid) {
                __nv_bfloat16* dst = out_base + (static_cast<int64_t>(tok) * H_k + hk) * D_real + col_blk + sub_c;
                if (sub_c + 8 <= n_valid && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    uint4 v4 = *reinterpret_cast<const uint4*>(&sOut_w[r * ROW_STRIDE_ELEMS + sub_c]);
                    red_global_add_bf16x8_hint(dst, v4.x, v4.y, v4.z, v4.w, pol_el);
                } else {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (sub_c + j < n_valid) {
                            atomicAdd(dst + j, __ushort_as_bfloat16(sOut_w[r * ROW_STRIDE_ELEMS + sub_c + j]));
                        }
                    }
                }
            }
        }
        ptx_bar_warp_sync();
    }
}

// ----------------------------------------------------------------------------
// 3. Cross-Warp Reductions (sRed wd-pair, Split-K Epilogue, & p_teacher)
// ----------------------------------------------------------------------------

template <int N_WN, int BATCH, bool TRAILING_BAR>
__device__ __forceinline__ void gs_reduce_wd2_sred(
    float (&acc)[4][N_WN], float* sRed,
    int pair_id, int wd, int bar_id, int lane
) {
    int r_id = pair_id * 2 + wd;
    int p_id = pair_id * 2 + (wd ^ 1);
    #pragma unroll
    for (int b0 = 0; b0 < N_WN; b0 += BATCH) {
        #pragma unroll
        for (int k = 0; k < BATCH; ++k) {
            *reinterpret_cast<float4*>(sRed + ((r_id * BATCH + k) * 32 + lane) * 4) =
                make_float4(acc[0][b0 + k], acc[1][b0 + k], acc[2][b0 + k], acc[3][b0 + k]);
        }
        ptx_bar_sync(bar_id, 64);
        #pragma unroll
        for (int k = 0; k < BATCH; ++k) {
            float4 pv = *reinterpret_cast<const float4*>(sRed + ((p_id * BATCH + k) * 32 + lane) * 4);
            acc[0][b0 + k] += pv.x;
            acc[1][b0 + k] += pv.y;
            acc[2][b0 + k] += pv.z;
            acc[3][b0 + k] += pv.w;
        }
        if constexpr (TRAILING_BAR) {
            ptx_bar_sync(bar_id, 64);
        }
    }
}

template <int N_WN, int BATCH, bool TRAILING_BAR>
__device__ __forceinline__ void gs_reduce_wd4_sred(
    float (&acc)[4][N_WN], float* sRed,
    int grp_id, int wd, int bar_id, int lane
) {
    int base_w = grp_id * 4;
    #pragma unroll
    for (int b0 = 0; b0 < N_WN; b0 += BATCH) {
        #pragma unroll
        for (int k = 0; k < BATCH; ++k) {
            *reinterpret_cast<float4*>(sRed + (((base_w + wd) * BATCH + k) * 32 + lane) * 4) =
                make_float4(acc[0][b0 + k], acc[1][b0 + k], acc[2][b0 + k], acc[3][b0 + k]);
        }
        ptx_bar_sync(bar_id, 128);
        #pragma unroll
        for (int k = 0; k < BATCH; ++k) {
            float4 v0 = *reinterpret_cast<const float4*>(sRed + (((base_w + 0) * BATCH + k) * 32 + lane) * 4);
            float4 v1 = *reinterpret_cast<const float4*>(sRed + (((base_w + 1) * BATCH + k) * 32 + lane) * 4);
            float4 v2 = *reinterpret_cast<const float4*>(sRed + (((base_w + 2) * BATCH + k) * 32 + lane) * 4);
            float4 v3 = *reinterpret_cast<const float4*>(sRed + (((base_w + 3) * BATCH + k) * 32 + lane) * 4);
            acc[0][b0 + k] = (v0.x + v1.x) + (v2.x + v3.x);
            acc[1][b0 + k] = (v0.y + v1.y) + (v2.y + v3.y);
            acc[2][b0 + k] = (v0.z + v1.z) + (v2.z + v3.z);
            acc[3][b0 + k] = (v0.w + v1.w) + (v2.w + v3.w);
        }
        if constexpr (TRAILING_BAR) {
            ptx_bar_sync(bar_id, 128);
        }
    }
}

template <int BATCH, bool TRAILING_BAR>
__device__ __forceinline__ void gs_bwd_rs_wd2(
    const float (&src)[4][4], float (&dst)[4][2],
    float* __restrict__ sBuf, int pid, int wd, int bar_id, int lane
) {
    int r_id = pid * 2 + wd;
    int p_id = pid * 2 + (wd ^ 1);
    int own0 = wd * 2;
    int oth0 = (wd ^ 1) * 2;
    if constexpr (BATCH == 2) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            *reinterpret_cast<float4*>(sBuf + ((r_id * 2 + k) * 32 + lane) * 4) =
                make_float4(src[0][oth0 + k], src[1][oth0 + k], src[2][oth0 + k], src[3][oth0 + k]);
        }
        ptx_bar_sync(bar_id, 64);
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float4 pv = *reinterpret_cast<const float4*>(sBuf + ((p_id * 2 + k) * 32 + lane) * 4);
            dst[0][k] = src[0][own0 + k] + pv.x;
            dst[1][k] = src[1][own0 + k] + pv.y;
            dst[2][k] = src[2][own0 + k] + pv.z;
            dst[3][k] = src[3][own0 + k] + pv.w;
        }
        if constexpr (TRAILING_BAR) {
            ptx_bar_sync(bar_id, 64);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            *reinterpret_cast<float4*>(sBuf + (r_id * 32 + lane) * 4) =
                make_float4(src[0][oth0 + k], src[1][oth0 + k], src[2][oth0 + k], src[3][oth0 + k]);
            ptx_bar_sync(bar_id, 64);
            float4 pv = *reinterpret_cast<const float4*>(sBuf + (p_id * 32 + lane) * 4);
            dst[0][k] = src[0][own0 + k] + pv.x;
            dst[1][k] = src[1][own0 + k] + pv.y;
            dst[2][k] = src[2][own0 + k] + pv.z;
            dst[3][k] = src[3][own0 + k] + pv.w;
            if (k == 0 || TRAILING_BAR) {
                ptx_bar_sync(bar_id, 64);
            }
        }
    }
}

template <bool TRAILING_BAR>
__device__ __forceinline__ void gs_bwd_rs_wd4(
    const float (&src)[4][4], float (&dst)[4][2],
    float* __restrict__ sBuf, int gid, int wd, int bar_id, int lane
) {
    int base_w = gid * 4;
    if (wd != 0) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            *reinterpret_cast<float4*>(sBuf + (((base_w + wd) * 2 + k) * 32 + lane) * 4) =
                make_float4(src[0][k], src[1][k], src[2][k], src[3][k]);
        }
    }
    ptx_bar_sync(bar_id, 128);
    if (wd == 0) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float a0 = src[0][k];
            float a1 = src[1][k];
            float a2 = src[2][k];
            float a3 = src[3][k];
            #pragma unroll
            for (int w = 1; w < 4; ++w) {
                float4 vw = *reinterpret_cast<const float4*>(sBuf + (((base_w + w) * 2 + k) * 32 + lane) * 4);
                a0 += vw.x;
                a1 += vw.y;
                a2 += vw.z;
                a3 += vw.w;
            }
            dst[0][k] = a0;
            dst[1][k] = a1;
            dst[2][k] = a2;
            dst[3][k] = a3;
        }
    }
    ptx_bar_sync(bar_id, 128);
    if (wd != 1) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            *reinterpret_cast<float4*>(sBuf + (((base_w + wd) * 2 + k) * 32 + lane) * 4) =
                make_float4(src[0][2 + k], src[1][2 + k], src[2][2 + k], src[3][2 + k]);
        }
    }
    ptx_bar_sync(bar_id, 128);
    if (wd == 1) {
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            float a0 = src[0][2 + k];
            float a1 = src[1][2 + k];
            float a2 = src[2][2 + k];
            float a3 = src[3][2 + k];
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                if (w != 1) {
                    float4 vw = *reinterpret_cast<const float4*>(sBuf + (((base_w + w) * 2 + k) * 32 + lane) * 4);
                    a0 += vw.x;
                    a1 += vw.y;
                    a2 += vw.z;
                    a3 += vw.w;
                }
            }
            dst[0][k] = a0;
            dst[1][k] = a1;
            dst[2][k] = a2;
            dst[3][k] = a3;
        }
    }
    if constexpr (TRAILING_BAR) {
        ptx_bar_sync(bar_id, 128);
    }
}

__device__ __forceinline__ void gs_unpack_f4_pair(float4 v, float* dst) {
    dst[0] = v.x;
    dst[1] = v.y;
    dst[2] = v.z;
    dst[3] = v.w;
}

template <bool PRE_BAR>
__device__ __forceinline__ void gs_bwd_exch_dhdl_wd2(
    const float (&dh_h)[4], const float (&dl_h)[4],
    float (&dh)[8], float (&dl)[8],
    float* __restrict__ sBuf, int pid, int wd, int bar_id, int lane
) {
    if constexpr (PRE_BAR) {
        ptx_bar_sync(bar_id, 64);
    }
    int r_id = pid * 2 + wd;
    int p_id = pid * 2 + (wd ^ 1);
    *reinterpret_cast<float4*>(sBuf + ((r_id * 2 + 0) * 32 + lane) * 4) =
        make_float4(dh_h[0], dh_h[1], dh_h[2], dh_h[3]);
    *reinterpret_cast<float4*>(sBuf + ((r_id * 2 + 1) * 32 + lane) * 4) =
        make_float4(dl_h[0], dl_h[1], dl_h[2], dl_h[3]);
    ptx_bar_sync(bar_id, 64);
    float4 ph = *reinterpret_cast<const float4*>(sBuf + ((p_id * 2 + 0) * 32 + lane) * 4);
    float4 pl = *reinterpret_cast<const float4*>(sBuf + ((p_id * 2 + 1) * 32 + lane) * 4);
    int own_off = wd * 4;
    int oth_off = (wd ^ 1) * 4;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dh[own_off + i] = dh_h[i];
        dl[own_off + i] = dl_h[i];
    }
    gs_unpack_f4_pair(ph, dh + oth_off);
    gs_unpack_f4_pair(pl, dl + oth_off);
}

template <bool PRE_BAR>
__device__ __forceinline__ void gs_bwd_exch_dhdl_wd4(
    const float (&dh_h)[4], const float (&dl_h)[4],
    float (&dh)[8], float (&dl)[8],
    float* __restrict__ sBuf, int gid, int wd, int bar_id, int lane
) {
    if constexpr (PRE_BAR) {
        ptx_bar_sync(bar_id, 128);
    }
    int base_w = gid * 4;
    if (wd < 2) {
        *reinterpret_cast<float4*>(sBuf + (((base_w + wd) * 2 + 0) * 32 + lane) * 4) =
            make_float4(dh_h[0], dh_h[1], dh_h[2], dh_h[3]);
        *reinterpret_cast<float4*>(sBuf + (((base_w + wd) * 2 + 1) * 32 + lane) * 4) =
            make_float4(dl_h[0], dl_h[1], dl_h[2], dl_h[3]);
    }
    ptx_bar_sync(bar_id, 128);
    gs_unpack_f4_pair(*reinterpret_cast<const float4*>(sBuf + (((base_w + 0) * 2 + 0) * 32 + lane) * 4), dh);
    gs_unpack_f4_pair(*reinterpret_cast<const float4*>(sBuf + (((base_w + 0) * 2 + 1) * 32 + lane) * 4), dl);
    gs_unpack_f4_pair(*reinterpret_cast<const float4*>(sBuf + (((base_w + 1) * 2 + 0) * 32 + lane) * 4), dh + 4);
    gs_unpack_f4_pair(*reinterpret_cast<const float4*>(sBuf + (((base_w + 1) * 2 + 1) * 32 + lane) * 4), dl + 4);
}

template <int NT, int N_WARP_K, int N_WARP_D, bool HAS_SCALE>
__device__ __forceinline__ void gs_epilogue_reduce_store_pairs(
    __nv_bfloat16* __restrict__ out_base,
    float* __restrict__ sRed_buf,
    const float (&acc)[4][NT],
    float sc_hi, float sc_lo,
    int q_tok, int H_q, int q_head_base, int w_h0, int w_hlen,
    int d_w0, int D_real, int wid, int wm, int wk, int wd, int lane
) {
    int g = lane >> 2;
    int lt = lane & 3;
    #pragma unroll
    for (int grp = 0; grp < NT; grp += 4) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            *reinterpret_cast<float4*>(sRed_buf + ((wid * 4 + k) * 32 + lane) * 4) =
                make_float4(acc[0][grp + k], acc[1][grp + k], acc[2][grp + k], acc[3][grp + k]);
        }
        __syncthreads();
        if (wk == 0) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float a0 = 0.0f;
                float a1 = 0.0f;
                float a2 = 0.0f;
                float a3 = 0.0f;
                #pragma unroll
                for (int k_w = 0; k_w < N_WARP_K; ++k_w) {
                    int w_src = (N_WARP_D == 1) ? (wm * N_WARP_K + k_w) : (wm * (N_WARP_K * 2) + k_w * 2 + wd);
                    float4 v = *reinterpret_cast<const float4*>(sRed_buf + ((w_src * 4 + k) * 32 + lane) * 4);
                    a0 += v.x;
                    a1 += v.y;
                    a2 += v.z;
                    a3 += v.w;
                }
                int col = d_w0 + (grp + k) * 8 + lt * 2;
                if (g < w_hlen) {
                    __nv_bfloat16* dst = out_base + (static_cast<int64_t>(q_tok) * H_q + q_head_base + w_h0 + g) * D_real;
                    if constexpr (HAS_SCALE) {
                        gs_store_bf16_pair_safe(dst, col, D_real, a0 * sc_hi, a1 * sc_hi);
                    } else {
                        gs_store_bf16_pair_safe(dst, col, D_real, a0, a1);
                    }
                }
                if (g + 8 < w_hlen) {
                    __nv_bfloat16* dst = out_base + (static_cast<int64_t>(q_tok) * H_q + q_head_base + w_h0 + g + 8) * D_real;
                    if constexpr (HAS_SCALE) {
                        gs_store_bf16_pair_safe(dst, col, D_real, a2 * sc_lo, a3 * sc_lo);
                    } else {
                        gs_store_bf16_pair_safe(dst, col, D_real, a2, a3);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int NT, int N_WARP_K, int STRIDE_W, int GRP = 4>
__device__ __forceinline__ void gs_reduce_acc_splitk_inplace(
    float (&acc)[4][NT], float* __restrict__ sQred,
    int wid, int base_w, int wk, int lane
) {
    #pragma unroll
    for (int grp = 0; grp < NT; grp += GRP) {
        #pragma unroll
        for (int k = 0; k < GRP; ++k) {
            *reinterpret_cast<float4*>(sQred + ((wid * GRP + k) * 32 + lane) * 4) =
                make_float4(acc[0][grp + k], acc[1][grp + k], acc[2][grp + k], acc[3][grp + k]);
        }
        __syncthreads();
        if (wk == 0) {
            #pragma unroll
            for (int k = 0; k < GRP; ++k) {
                float4 v0 = *reinterpret_cast<const float4*>(sQred + (((base_w + 0 * STRIDE_W) * GRP + k) * 32 + lane) * 4);
                float4 v1 = *reinterpret_cast<const float4*>(sQred + (((base_w + 1 * STRIDE_W) * GRP + k) * 32 + lane) * 4);
                if constexpr (N_WARP_K == 4) {
                    float4 v2 = *reinterpret_cast<const float4*>(sQred + (((base_w + 2 * STRIDE_W) * GRP + k) * 32 + lane) * 4);
                    float4 v3 = *reinterpret_cast<const float4*>(sQred + (((base_w + 3 * STRIDE_W) * GRP + k) * 32 + lane) * 4);
                    acc[0][grp + k] = (v0.x + v1.x) + (v2.x + v3.x);
                    acc[1][grp + k] = (v0.y + v1.y) + (v2.y + v3.y);
                    acc[2][grp + k] = (v0.z + v1.z) + (v2.z + v3.z);
                    acc[3][grp + k] = (v0.w + v1.w) + (v2.w + v3.w);
                } else {
                    acc[0][grp + k] = v0.x + v1.x;
                    acc[1][grp + k] = v0.y + v1.y;
                    acc[2][grp + k] = v0.z + v1.z;
                    acc[3][grp + k] = v0.w + v1.w;
                }
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ float gs_pt_reduce_group8(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 16);
    v += __shfl_xor_sync(0xffffffffu, v, 8);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v;
}

__device__ __forceinline__ void gs_pt_emit_sum(
    float* __restrict__ p_teacher, int q_tok, int K_sp, int gk,
    float sum_p, bool direct_store, uint64_t pol_el
) {
    if (direct_store) {
        p_teacher[static_cast<int64_t>(q_tok) * K_sp + gk] = sum_p;
    } else if (sum_p > 0.0f) {
        red_global_add_f32_noftz_hint(&p_teacher[static_cast<int64_t>(q_tok) * K_sp + gk], sum_p, pol_el);
    }
}

__device__ __forceinline__ void gs_pt_cache_f16_pair(
    uint16_t* __restrict__ sSpt,
    int w_h0, int g, int w_hlen, int gk0, int K_sp,
    bool v0, bool v1, float s0, float s1, float s2, float s3
) {
    if (gk0 >= K_sp) {
        return;
    }
    float c0 = v0 ? fminf(fmaxf(s0, -64000.0f), 64000.0f) : -65000.0f;
    float c1 = v1 ? fminf(fmaxf(s1, -64000.0f), 64000.0f) : -65000.0f;
    float c2 = v0 ? fminf(fmaxf(s2, -64000.0f), 64000.0f) : -65000.0f;
    float c3 = v1 ? fminf(fmaxf(s3, -64000.0f), 64000.0f) : -65000.0f;
    uint32_t pk_hi = pack_f32x2_to_f16x2_u32(c0, c1);
    uint32_t pk_lo = pack_f32x2_to_f16x2_u32(c2, c3);
    if (g < w_hlen) {
        uint16_t* dst_pt = sSpt + (w_h0 + g) * K_sp + gk0;
        dst_pt[0] = static_cast<uint16_t>(pk_hi & 0xffffu);
        if (gk0 + 1 < K_sp) {
            dst_pt[1] = static_cast<uint16_t>(pk_hi >> 16);
        }
    }
    if (g + 8 < w_hlen) {
        uint16_t* dst_pt = sSpt + (w_h0 + g + 8) * K_sp + gk0;
        dst_pt[0] = static_cast<uint16_t>(pk_lo & 0xffffu);
        if (gk0 + 1 < K_sp) {
            dst_pt[1] = static_cast<uint16_t>(pk_lo >> 16);
        }
    }
}

template <int NTHR>
__device__ __forceinline__ void gs_pt_flush_cached(
    float* __restrict__ p_teacher,
    const float* __restrict__ sM,
    const uint16_t* __restrict__ sSpt,
    int q_tok, int hm_len, int K_sp, int tid, bool direct_store, uint64_t pol_el
) {
    for (int gk = tid; gk < K_sp; gk += NTHR) {
        float sum_p = 0.0f;
        for (int h = 0; h < hm_len; ++h) {
            float lv = sM[h];
            if (lv > -1e20f) {
                float sv;
                float dummy;
                unpack_f16x2_to_f32x2(static_cast<uint32_t>(sSpt[h * K_sp + gk]), sv, dummy);
                if (sv > -64500.0f) {
                    float df = sv - lv;
                    if (df > -24.0f) {
                        sum_p += fast_ex2_f32(df);
                    }
                }
            }
        }
        gs_pt_emit_sum(p_teacher, q_tok, K_sp, gk, sum_p, direct_store, pol_el);
    }
}

__device__ __forceinline__ void gs_pt_flush_cached_256(
    float* __restrict__ p_teacher,
    const float* __restrict__ sM,
    const uint16_t* __restrict__ sSpt,
    int q_tok, int hm_len, int K_sp, int tid, bool direct_store, uint64_t pol_el
) {
    gs_pt_flush_cached<256>(p_teacher, sM, sSpt, q_tok, hm_len, K_sp, tid, direct_store, pol_el);
}
