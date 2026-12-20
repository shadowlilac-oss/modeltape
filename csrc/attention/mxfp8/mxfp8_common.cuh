#pragma once
// Shared SM121A (Blackwell GB10) 3D-TMA Warp-Specialized CLC MXFP8 (QMMA.SF.16832) Flex-Attention helpers.
// Zero duplicated inline PTX: delegates 100% to csrc/common/ptx/* via attn_common.cuh.

#include "attention/attn_common.cuh"

// 3D-TMA swizzled FP8 (1B/elem) byte offset inside a strip-tiled [ROWS, D_PAD] buffer:
//   STRIP=128 -> CU_TENSOR_MAP_SWIZZLE_128B (128B/row per strip)
//   STRIP=64  -> CU_TENSOR_MAP_SWIZZLE_64B  (64B/row per strip)
//   STRIP=32  -> CU_TENSOR_MAP_SWIZZLE_32B  (32B/row per strip, native Dh=96!)
template <int STRIP>
__device__ __forceinline__ uint32_t fp8_tma_strip_off(int r, int cb, int rows) {
    if constexpr (STRIP == 128) {
        int st = cb >> 7;
        int ci = cb & 127;
        return static_cast<uint32_t>(st * (rows * 128) + r * 128 + (ci ^ ((r & 7) << 4)));
    } else if constexpr (STRIP == 64) {
        int st = cb >> 6;
        int ci = cb & 63;
        return static_cast<uint32_t>(st * (rows * 64) + r * 64 + (ci ^ (((r >> 1) & 3) << 4)));
    } else {
        int st = cb >> 5;
        int ci = cb & 31;
        return static_cast<uint32_t>(st * (rows * 32) + r * 32 + (ci ^ (((r >> 2) & 1) << 4)));
    }
}

template <int N_STRIPS, int STRIP, int STRIP_B>
__device__ __forceinline__ void mxfp8_tma_load_strips(
    uint32_t smem_base, const PtxTensorMap* tmap, int head, int row0, uint32_t mbar, uint64_t l2_hint
) {
    #pragma unroll 1
    for (int st = 0; st < N_STRIPS; ++st) {
        ptx_tma_load_3d_hint(smem_base + st * STRIP_B, tmap, st * STRIP, head, row0, mbar, l2_hint);
    }
}

// Asynchronous cp.async.ca (LDGSTS) scale-factor loader tracked on the same TMA mbarrier (zero producer LDG stall!).
template <int N_K32, int SF_U32_R>
__device__ __forceinline__ void mxfp8_prod_copy_sf_async(
    uint32_t* sSF_dst, const uint32_t* SF_src, int head, int row0, int n_t32, uint64_t l2_hint
) {
    #pragma unroll
    for (int kb = 0; kb < N_K32; ++kb) {
        int t32 = (row0 >> 5) + kb;
        if (t32 >= n_t32) t32 = n_t32 - 1;
        const uint32_t* src = SF_src + (static_cast<int64_t>(head) * n_t32 + t32) * SF_U32_R;
        uint32_t* dst = sSF_dst + kb * SF_U32_R;
        if constexpr (SF_U32_R == 4) {
            ptx_cp_async_ca_16_hint(dst, src, l2_hint);
        } else if constexpr (SF_U32_R == 2) {
            ptx_cp_async_ca_8_hint(dst, src, l2_hint);
        } else if constexpr (SF_U32_R == 1) {
            ptx_cp_async_ca_4_hint(dst, src, l2_hint);
        } else {
            #pragma unroll 1
            for (int u = 0; u < SF_U32_R; ++u) {
                ptx_cp_async_ca_4_hint(dst + u, src + u, l2_hint);
            }
        }
    }
}

// Cross-WARP_D score/dP accumulator reduction via sRed:
//   BATCH_WN >= 1: batches BATCH_WN columns (float4/col) per 2 barriers (8x fewer barriers on d256!).
//   BATCH_WN == 0: ultra-compact float2 (2,048 B for 8 warps, keeps d512 <= 101,376 B SMEM).
template <int WARP_D, int N_WN, int BATCH_WN>
__device__ __forceinline__ void fp8_reduce_wd(float (&arr)[4][N_WN], float* sRed, int wm, int wd, int lane) {
    if constexpr (WARP_D == 1) return;
    constexpr int BAR_THR = WARP_D * 32;
    if constexpr (BATCH_WN >= 1) {
        #pragma unroll
        for (int b0 = 0; b0 < N_WN; b0 += BATCH_WN) {
            constexpr int CNT = BATCH_WN;
            #pragma unroll
            for (int k = 0; k < CNT; ++k) {
                int wn = b0 + k;
                if (wn < N_WN) {
                    *reinterpret_cast<float4*>(sRed + (((wm * WARP_D + wd) * CNT + k) * 32 + lane) * 4) =
                        make_float4(arr[0][wn], arr[1][wn], arr[2][wn], arr[3][wn]);
                }
            }
            attn_bar_sync(wm + 1, BAR_THR);
            #pragma unroll
            for (int k = 0; k < CNT; ++k) {
                int wn = b0 + k;
                if (wn < N_WN) {
                    if constexpr (WARP_D == 2) {
                        float4 p = *reinterpret_cast<const float4*>(
                            sRed + (((wm * 2 + (wd ^ 1)) * CNT + k) * 32 + lane) * 4
                        );
                        arr[0][wn] += p.x;
                        arr[1][wn] += p.y;
                        arr[2][wn] += p.z;
                        arr[3][wn] += p.w;
                    } else {
                        float s0 = arr[0][wn];
                        float s1 = arr[1][wn];
                        float s2 = arr[2][wn];
                        float s3 = arr[3][wn];
                        #pragma unroll
                        for (int d = 0; d < WARP_D; ++d) {
                            if (d != wd) {
                                float4 p = *reinterpret_cast<const float4*>(
                                    sRed + (((wm * WARP_D + d) * CNT + k) * 32 + lane) * 4
                                );
                                s0 += p.x;
                                s1 += p.y;
                                s2 += p.z;
                                s3 += p.w;
                            }
                        }
                        arr[0][wn] = s0;
                        arr[1][wn] = s1;
                        arr[2][wn] = s2;
                        arr[3][wn] = s3;
                    }
                }
            }
            attn_bar_sync(wm + 1, BAR_THR);
        }
    } else {
        #pragma unroll
        for (int wn = 0; wn < N_WN; ++wn) {
            *reinterpret_cast<float2*>(sRed + ((wm * WARP_D + wd) * 32 + lane) * 2) =
                make_float2(arr[0][wn], arr[1][wn]);
            attn_bar_sync(wm + 1, BAR_THR);
            float s0 = arr[0][wn];
            float s1 = arr[1][wn];
            #pragma unroll
            for (int d = 0; d < WARP_D; ++d) {
                if (d != wd) {
                    float2 p = *reinterpret_cast<const float2*>(sRed + ((wm * WARP_D + d) * 32 + lane) * 2);
                    s0 += p.x;
                    s1 += p.y;
                }
            }
            arr[0][wn] = s0;
            arr[1][wn] = s1;
            attn_bar_sync(wm + 1, BAR_THR);
            *reinterpret_cast<float2*>(sRed + ((wm * WARP_D + wd) * 32 + lane) * 2) =
                make_float2(arr[2][wn], arr[3][wn]);
            attn_bar_sync(wm + 1, BAR_THR);
            float s2 = arr[2][wn];
            float s3 = arr[3][wn];
            #pragma unroll
            for (int d = 0; d < WARP_D; ++d) {
                if (d != wd) {
                    float2 p = *reinterpret_cast<const float2*>(sRed + ((wm * WARP_D + d) * 32 + lane) * 2);
                    s2 += p.x;
                    s3 += p.y;
                }
            }
            arr[2][wn] = s2;
            arr[3][wn] = s3;
            attn_bar_sync(wm + 1, BAR_THR);
        }
    }
}

// Compile-time SMEM-budgeted cross-WARP_D reduction plan:
//   MODE 3: WARP_D==2 asymmetric batched float4 (2*(N_WN/RED_WN) barriers in HALF the SMEM of ping-pong!)
//   MODE 2: general WARP_D 2-slot ping-pong batched float4 (1 barrier per RED_WN chunk!)
//   MODE 1: general WARP_D 1-slot batched float4 (2 barriers per RED_WN chunk)
//   MODE 0: fallback float2 (4*N_WN barriers in 2 KB)
template <int WARP_M, int WARP_D, int N_WN, int AVAIL_B>
struct Mxfp8RedPlan {
    static constexpr int UNIT2_B = WARP_M * 32 * 16;
    static constexpr int SLOT1_B = WARP_M * WARP_D * 32 * 16;
    static constexpr int F2_B    = WARP_M * WARP_D * 32 * 8;
    static constexpr int ASYM_WN = (WARP_D != 2) ? 0 : (
        (N_WN * UNIT2_B <= AVAIL_B) ? N_WN : (
        (N_WN >= 2 && (N_WN % 2 == 0) && (N_WN / 2) * UNIT2_B <= AVAIL_B) ? (N_WN / 2) : (
        (N_WN >= 4 && (N_WN % 4 == 0) && (N_WN / 4) * UNIT2_B <= AVAIL_B) ? (N_WN / 4) : (
        (UNIT2_B <= AVAIL_B) ? 1 : 0))));
    static constexpr int PP_WN   = (WARP_D <= 2) ? 0 : (
        (2 * N_WN * SLOT1_B <= AVAIL_B) ? N_WN : (
        (N_WN >= 2 && (N_WN % 2 == 0) && 2 * (N_WN / 2) * SLOT1_B <= AVAIL_B) ? (N_WN / 2) : (
        (N_WN >= 4 && (N_WN % 4 == 0) && 2 * (N_WN / 4) * SLOT1_B <= AVAIL_B) ? (N_WN / 4) : (
        (2 * SLOT1_B <= AVAIL_B) ? 1 : 0))));
    static constexpr int S1_WN   = (WARP_D <= 2 || PP_WN > 0) ? 0 : (
        (N_WN * SLOT1_B <= AVAIL_B) ? N_WN : (
        (N_WN >= 2 && (N_WN % 2 == 0) && (N_WN / 2) * SLOT1_B <= AVAIL_B) ? (N_WN / 2) : (
        (SLOT1_B <= AVAIL_B) ? 1 : 0)));
    static constexpr int MODE    = (WARP_D == 1) ? 0 : (
        (ASYM_WN > 0) ? 3 : ((PP_WN > 0) ? 2 : ((S1_WN > 0) ? 1 : 0)));
    static constexpr int RED_WN  = (MODE == 3) ? ASYM_WN : ((MODE == 2) ? PP_WN : ((MODE == 1) ? S1_WN : 1));
    static constexpr int RED_B   = (WARP_D == 1) ? 0 : (
        (MODE == 3) ? (ASYM_WN * UNIT2_B) : (
        (MODE == 2) ? (2 * PP_WN * SLOT1_B) : (
        (MODE == 1) ? (S1_WN * SLOT1_B) : F2_B)));
};

template <int WARP_M, int WARP_D, int N_WN, int MODE, int RED_WN>
__device__ __forceinline__ void mxfp8_reduce_wd_plan(
    float (&arr)[4][N_WN], float* sRed, int wm, int wd, int lane, int& red_slot
) {
    if constexpr (WARP_D == 1) {
        return;
    } else if constexpr (MODE == 3 && WARP_D == 2) {
        float4* base_ptr = reinterpret_cast<float4*>(sRed) + (wm * RED_WN) * 32 + lane;
        #pragma unroll
        for (int b0 = 0; b0 < N_WN; b0 += RED_WN) {
            if (wd == 0) {
                #pragma unroll
                for (int k = 0; k < RED_WN; ++k) {
                    base_ptr[k * 32] = make_float4(arr[0][b0 + k], arr[1][b0 + k], arr[2][b0 + k], arr[3][b0 + k]);
                }
            }
            attn_bar_sync(wm + 1, 64);
            if (wd == 1) {
                #pragma unroll
                for (int k = 0; k < RED_WN; ++k) {
                    float4 p = base_ptr[k * 32];
                    float4 sum = make_float4(
                        arr[0][b0 + k] + p.x, arr[1][b0 + k] + p.y, arr[2][b0 + k] + p.z, arr[3][b0 + k] + p.w
                    );
                    arr[0][b0 + k] = sum.x;
                    arr[1][b0 + k] = sum.y;
                    arr[2][b0 + k] = sum.z;
                    arr[3][b0 + k] = sum.w;
                    base_ptr[k * 32] = sum;
                }
            }
            attn_bar_sync(wm + 1, 64);
            if (wd == 0) {
                #pragma unroll
                for (int k = 0; k < RED_WN; ++k) {
                    float4 sum = base_ptr[k * 32];
                    arr[0][b0 + k] = sum.x;
                    arr[1][b0 + k] = sum.y;
                    arr[2][b0 + k] = sum.z;
                    arr[3][b0 + k] = sum.w;
                }
            }
        }
    } else if constexpr (MODE == 2) {
        constexpr int SLOT_V4 = WARP_M * WARP_D * RED_WN * 32;
        constexpr int W_STR   = RED_WN * 32;
        constexpr int N_THR   = WARP_D * 32;
        #pragma unroll
        for (int b0 = 0; b0 < N_WN; b0 += RED_WN) {
            float4* buf = reinterpret_cast<float4*>(sRed) + red_slot * SLOT_V4;
            float4* wp  = buf + (wm * WARP_D + wd) * W_STR + lane;
            #pragma unroll
            for (int k = 0; k < RED_WN; ++k) {
                wp[k * 32] = make_float4(arr[0][b0 + k], arr[1][b0 + k], arr[2][b0 + k], arr[3][b0 + k]);
            }
            attn_bar_sync(wm + 1, N_THR);
            const float4* gp = buf + (wm * WARP_D) * W_STR + lane;
            #pragma unroll
            for (int k = 0; k < RED_WN; ++k) {
                float4 s = gp[k * 32];
                #pragma unroll
                for (int d = 1; d < WARP_D; ++d) {
                    float4 v = gp[d * W_STR + k * 32];
                    s.x += v.x;
                    s.y += v.y;
                    s.z += v.z;
                    s.w += v.w;
                }
                arr[0][b0 + k] = s.x;
                arr[1][b0 + k] = s.y;
                arr[2][b0 + k] = s.z;
                arr[3][b0 + k] = s.w;
            }
            red_slot ^= 1;
        }
    } else if constexpr (MODE == 1) {
        fp8_reduce_wd<WARP_D, N_WN, RED_WN>(arr, sRed, wm, wd, lane);
    } else {
        fp8_reduce_wd<WARP_D, N_WN, 0>(arr, sRed, wm, wd, lane);
    }
}

// Warp-D column partition helper (exact for all D_PAD % 32 == 0 and any WARP_D, incl. 576 / 4 = 160+160+128+128).
template <int D_PAD, int WARP_D>
struct Mxfp8WarpDim {
    static constexpr int D32_TOT  = D_PAD / 32;
    static constexpr int K32_LO   = D32_TOT / WARP_D;
    static constexpr int K32_REM  = D32_TOT - K32_LO * WARP_D;
    static constexpr int K32_MAX  = K32_LO + (K32_REM > 0 ? 1 : 0);
    static constexpr int WARP_MAX = K32_MAX * 32;
    static constexpr int NT_MAX   = WARP_MAX / 8;
    static constexpr int NT2_MAX  = WARP_MAX / 16;
    static constexpr int N_SF     = (K32_MAX + 3) / 4;
    static constexpr int SF_U32_R = (D32_TOT + 3) / 4;
    static constexpr bool ALIGNED_4 = (WARP_D == 1) || ((K32_REM == 0) && ((K32_LO & 3) == 0));

    __device__ __forceinline__ static int my_k32(int wd) {
        if constexpr (K32_REM == 0) return K32_LO;
        return (wd < K32_REM) ? K32_MAX : K32_LO;
    }

    __device__ __forceinline__ static int d32_off(int wd) {
        if constexpr (WARP_D == 1) return 0;
        if constexpr (K32_REM == 0) return wd * K32_LO;
        return (wd < K32_REM)
            ? (wd * K32_MAX)
            : (K32_REM * K32_MAX + (wd - K32_REM) * K32_LO);
    }

    __device__ __forceinline__ static int col_off(int wd) {
        return d32_off(wd) * 32;
    }
};

// Load one packed UE8M0 u32 word at byte offset d32_off + u * 4 (0 shifts when ALIGNED_4).
template <int D_PAD, int WARP_D>
__device__ __forceinline__ uint32_t mxfp8_load_sf_one(
    const uint32_t* sf_row, int d32_off, int u
) {
    using WD = Mxfp8WarpDim<D_PAD, WARP_D>;
    int idx = (d32_off >> 2) + u;
    if constexpr (WD::ALIGNED_4) {
        return sf_row[idx];
    } else {
        uint32_t lo = (idx < WD::SF_U32_R) ? sf_row[idx] : 0x7f7f7f7fu;
        uint32_t hi = (idx + 1 < WD::SF_U32_R) ? sf_row[idx + 1] : 0x7f7f7f7fu;
        return __funnelshift_r(lo, hi, static_cast<uint32_t>((d32_off & 3) << 3));
    }
}

// Load N_SF packed UE8M0 u32 words starting at byte index d32_off (0 shifts when ALIGNED_4).
template <int D_PAD, int WARP_D, int N_SF_WARP>
__device__ __forceinline__ void mxfp8_load_sf_u32(
    uint32_t (&dst)[N_SF_WARP], const uint32_t* sf_row, int d32_off
) {
    #pragma unroll
    for (int u = 0; u < N_SF_WARP; ++u) {
        dst[u] = mxfp8_load_sf_one<D_PAD, WARP_D>(sf_row, d32_off, u);
    }
}

// Verbatim QMMA.SF.16832 loop: U-outer SFB reload (4x fewer scale LDS) + double-buffered LDSM->QMMA (PIPE_B).
template <
    int D_PAD, int WARP_D, int N_NT, int N_NT2, int N_SF_WARP,
    int STRIP, int A_ROWS, int B_ROWS, bool A_IN_REG, int A_REG_DIM,
    bool NO_LICM = false, bool PIPE_B = true
>
__device__ __forceinline__ void mxfp8_qmma_qk_smem_sf(
    float (&acc)[4][N_NT],
    const uint32_t (&a_reg)[A_REG_DIM][4],
    uint32_t sa_base, uint32_t sb_base,
    const uint32_t (&sfa_p)[N_SF_WARP],
    const uint32_t* sfb_base,
    int d32_off, int my_k32, int a_lr, int ldm4_cb, int b_lr, int b_cb
) {
    static_assert((N_NT2 & 1) == 0, "N_NT2 must be even (tile dim multiple of 32)");
    using WD = Mxfp8WarpDim<D_PAD, WARP_D>;
    constexpr int N_KB = N_NT2 / 2;
    int d_off = (NO_LICM || (WARP_D > 1 && !WD::ALIGNED_4))
        ? static_cast<int>(ptx_smem_epoch_u32(static_cast<uint32_t>(d32_off * 32)))
        : (d32_off * 32);
    ptx_static_for<WD::N_SF>([&](auto u_c) {
        constexpr int U = decltype(u_c)::value;
        auto run_u = [&]() {
            uint32_t sfa = sfa_p[U];
            uint32_t sfb_u[N_KB];
            #pragma unroll
            for (int kb = 0; kb < N_KB; ++kb) {
                sfb_u[kb] = mxfp8_load_sf_one<D_PAD, WARP_D>(sfb_base + kb * WD::SF_U32_R, d32_off, U);
            }
            ptx_static_for<4>([&](auto b_c) {
                constexpr int B  = decltype(b_c)::value;
                constexpr int DK = U * 4 + B;
                if constexpr (DK < WD::K32_MAX) {
                    auto run_dk = [&]() {
                        int cb = d_off + DK * 32 + b_cb;
                        uint32_t a0;
                        uint32_t a1;
                        uint32_t a2;
                        uint32_t a3;
                        if constexpr (A_IN_REG) {
                            a0 = a_reg[DK][0];
                            a1 = a_reg[DK][1];
                            a2 = a_reg[DK][2];
                            a3 = a_reg[DK][3];
                        } else {
                            ptx_ldmatrix_x4_saddr(
                                a0, a1, a2, a3,
                                sa_base + fp8_tma_strip_off<STRIP>(a_lr, d_off + DK * 32 + ldm4_cb, A_ROWS)
                            );
                        }
                        if constexpr (PIPE_B && N_NT2 >= 2) {
                            uint32_t bb[4][2];
                            ptx_ldmatrix_x4_saddr(
                                bb[0][0], bb[1][0], bb[2][0], bb[3][0],
                                sb_base + fp8_tma_strip_off<STRIP>(b_lr, cb, B_ROWS)
                            );
                            #pragma unroll
                            for (int w2 = 0; w2 < N_NT2; ++w2) {
                                int cur = w2 & 1;
                                int nxt = cur ^ 1;
                                if (w2 + 1 < N_NT2) {
                                    ptx_ldmatrix_x4_saddr(
                                        bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt],
                                        sb_base + fp8_tma_strip_off<STRIP>((w2 + 1) * 16 + b_lr, cb, B_ROWS)
                                    );
                                }
                                uint32_t sfb = sfb_u[w2 >> 1];
                                int wn0 = w2 * 2;
                                qmma_sf_16832_bt<B, 0, B, 0>(acc[0][wn0],     acc[1][wn0],     acc[2][wn0],     acc[3][wn0],     a0, a1, a2, a3, bb[0][cur], bb[1][cur], sfa, sfb);
                                qmma_sf_16832_bt<B, 0, B, 0>(acc[0][wn0 + 1], acc[1][wn0 + 1], acc[2][wn0 + 1], acc[3][wn0 + 1], a0, a1, a2, a3, bb[2][cur], bb[3][cur], sfa, sfb);
                            }
                        } else {
                            #pragma unroll
                            for (int w2 = 0; w2 < N_NT2; ++w2) {
                                uint32_t b0;
                                uint32_t b1;
                                uint32_t b2;
                                uint32_t b3;
                                ptx_ldmatrix_x4_saddr(
                                    b0, b1, b2, b3,
                                    sb_base + fp8_tma_strip_off<STRIP>(w2 * 16 + b_lr, cb, B_ROWS)
                                );
                                uint32_t sfb = sfb_u[w2 >> 1];
                                int wn0 = w2 * 2;
                                qmma_sf_16832_bt<B, 0, B, 0>(acc[0][wn0],     acc[1][wn0],     acc[2][wn0],     acc[3][wn0],     a0, a1, a2, a3, b0, b1, sfa, sfb);
                                qmma_sf_16832_bt<B, 0, B, 0>(acc[0][wn0 + 1], acc[1][wn0 + 1], acc[2][wn0 + 1], acc[3][wn0 + 1], a0, a1, a2, a3, b2, b3, sfa, sfb);
                            }
                        }
                    };
                    if constexpr (DK < WD::K32_LO) {
                        run_dk();
                    } else {
                        if (DK < my_k32) run_dk();
                    }
                }
            });
        };
        if constexpr (U * 4 < WD::K32_LO) {
            run_u();
        } else {
            if (U * 4 < my_k32) run_u();
        }
    });
}

// Verbatim QMMA.SF.16832 transposed-B k32 step using LDSM.8.MT1616.2 (4x fewer scale LDS + PIPE_B double-buffer).
template <int D_PAD, int WARP_D, int N_NT, int STRIP, int B_ROWS, bool NO_LICM = false, bool PIPE_B = true>
__device__ __forceinline__ void mxfp8_qmma_trans_kstep(
    float (&acc)[4][N_NT],
    uint32_t pa0, uint32_t pa1, uint32_t pa2, uint32_t pa3, uint32_t sfa_reg,
    uint32_t sb_base, const uint32_t* sfb_row, int d32_off, int my_k32, int b_row
) {
    using WD = Mxfp8WarpDim<D_PAD, WARP_D>;
    int d_off = (NO_LICM || (WARP_D > 1 && !WD::ALIGNED_4))
        ? static_cast<int>(ptx_smem_epoch_u32(static_cast<uint32_t>(d32_off * 32)))
        : (d32_off * 32);
    if constexpr (PIPE_B && WD::K32_LO >= 1) {
        constexpr int MAIN_D2 = WD::K32_LO * 2;
        uint32_t bb[4][2];
        ptx_ldmatrix_m16n16_x2_trans_b8_saddr(
            bb[0][0], bb[1][0], bb[2][0], bb[3][0],
            sb_base + fp8_tma_strip_off<STRIP>(b_row, d_off, B_ROWS)
        );
        uint32_t sfb = 0x7f7f7f7fu;
        ptx_static_for<MAIN_D2>([&](auto d2_c) {
            constexpr int D2  = decltype(d2_c)::value;
            constexpr int D32 = D2 >> 1;
            constexpr int U   = D32 >> 2;
            constexpr int B   = D32 & 3;
            constexpr int CUR = D2 & 1;
            constexpr int NXT = CUR ^ 1;
            constexpr int DN0 = D2 * 2;
            if constexpr ((D2 & 7) == 0) {
                sfb = mxfp8_load_sf_one<D_PAD, WARP_D>(sfb_row, d32_off, U);
            }
            if constexpr (D2 + 1 < MAIN_D2) {
                ptx_ldmatrix_m16n16_x2_trans_b8_saddr(
                    bb[0][NXT], bb[1][NXT], bb[2][NXT], bb[3][NXT],
                    sb_base + fp8_tma_strip_off<STRIP>(b_row, d_off + (D2 + 1) * 16, B_ROWS)
                );
            }
            qmma_sf_16832_bt<0, 0, B, 0>(acc[0][DN0],     acc[1][DN0],     acc[2][DN0],     acc[3][DN0],     pa0, pa1, pa2, pa3, bb[0][CUR], bb[2][CUR], sfa_reg, sfb);
            qmma_sf_16832_bt<0, 0, B, 0>(acc[0][DN0 + 1], acc[1][DN0 + 1], acc[2][DN0 + 1], acc[3][DN0 + 1], pa0, pa1, pa2, pa3, bb[1][CUR], bb[3][CUR], sfa_reg, sfb);
        });
        if constexpr (WD::K32_REM > 0) {
            constexpr int D32 = WD::K32_LO;
            if (D32 < my_k32) {
                constexpr int U = D32 >> 2;
                constexpr int B = D32 & 3;
                uint32_t sfb_r = mxfp8_load_sf_one<D_PAD, WARP_D>(sfb_row, d32_off, U);
                ptx_static_for<2>([&](auto sub_c) {
                    constexpr int SUB = decltype(sub_c)::value;
                    constexpr int D2  = D32 * 2 + SUB;
                    constexpr int DN0 = D2 * 2;
                    uint32_t b0;
                    uint32_t b1;
                    uint32_t b2;
                    uint32_t b3;
                    ptx_ldmatrix_m16n16_x2_trans_b8_saddr(
                        b0, b1, b2, b3, sb_base + fp8_tma_strip_off<STRIP>(b_row, d_off + D2 * 16, B_ROWS)
                    );
                    qmma_sf_16832_bt<0, 0, B, 0>(acc[0][DN0],     acc[1][DN0],     acc[2][DN0],     acc[3][DN0],     pa0, pa1, pa2, pa3, b0, b2, sfa_reg, sfb_r);
                    qmma_sf_16832_bt<0, 0, B, 0>(acc[0][DN0 + 1], acc[1][DN0 + 1], acc[2][DN0 + 1], acc[3][DN0 + 1], pa0, pa1, pa2, pa3, b1, b3, sfa_reg, sfb_r);
                });
            }
        }
    } else {
        ptx_static_for<WD::N_SF>([&](auto u_c) {
            constexpr int U = decltype(u_c)::value;
            auto run_u = [&]() {
                uint32_t sfb = mxfp8_load_sf_one<D_PAD, WARP_D>(sfb_row, d32_off, U);
                ptx_static_for<4>([&](auto b_c) {
                    constexpr int B   = decltype(b_c)::value;
                    constexpr int D32 = U * 4 + B;
                    if constexpr (D32 < WD::K32_MAX) {
                        auto run_d32 = [&]() {
                            ptx_static_for<2>([&](auto sub_c) {
                                constexpr int SUB = decltype(sub_c)::value;
                                constexpr int D2  = D32 * 2 + SUB;
                                constexpr int DN0 = D2 * 2;
                                uint32_t b0;
                                uint32_t b1;
                                uint32_t b2;
                                uint32_t b3;
                                ptx_ldmatrix_m16n16_x2_trans_b8_saddr(
                                    b0, b1, b2, b3, sb_base + fp8_tma_strip_off<STRIP>(b_row, d_off + D2 * 16, B_ROWS)
                                );
                                qmma_sf_16832_bt<0, 0, B, 0>(acc[0][DN0],     acc[1][DN0],     acc[2][DN0],     acc[3][DN0],     pa0, pa1, pa2, pa3, b0, b2, sfa_reg, sfb);
                                qmma_sf_16832_bt<0, 0, B, 0>(acc[0][DN0 + 1], acc[1][DN0 + 1], acc[2][DN0 + 1], acc[3][DN0 + 1], pa0, pa1, pa2, pa3, b1, b3, sfa_reg, sfb);
                            });
                        };
                        if constexpr (D32 < WD::K32_LO) {
                            run_d32();
                        } else {
                            if (D32 < my_k32) run_d32();
                        }
                    }
                });
            };
            if constexpr (U * 4 < WD::K32_LO) {
                run_u();
            } else {
                if (U * 4 < my_k32) run_u();
            }
        });
    }
}

// Epilogues & row quantizers split cleanly into mxfp8_epilogue.cuh.
#include "attention/mxfp8/mxfp8_epilogue.cuh"
