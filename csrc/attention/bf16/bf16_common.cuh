#pragma once
// Shared SM121A (Blackwell GB10) 3D-TMA BF16 Flex-Attention helpers.
// Zero duplicated inline PTX: delegates 100% to csrc/common/ptx/* via attn_common.cuh.

#include "attention/attn_common.cuh"
#include "attention/bf16/bf16_epilogue.cuh"

// 3D-TMA swizzled BF16 byte offset inside a strip-tiled [ROWS, D_PAD] buffer:
//   STRIP=64 -> CU_TENSOR_MAP_SWIZZLE_128B (128B/row per strip)
//   STRIP=32 -> CU_TENSOR_MAP_SWIZZLE_64B  (64B/row per strip, native Dh=96!)
template <int STRIP>
__device__ __forceinline__ uint32_t bf16_tma_strip_off(int r, int c, int rows) {
    if constexpr (STRIP == 64) {
        int st = c >> 6;
        int ci = c & 63;
        return static_cast<uint32_t>(st * (rows * 128) + r * 128 + ((ci ^ ((r & 7) << 3)) << 1));
    } else {
        int st = c >> 5;
        int ci = c & 31;
        return static_cast<uint32_t>(st * (rows * 64) + r * 64 + ((ci ^ (((r >> 1) & 3) << 3)) << 1));
    }
}

template <int N_STRIPS, int STRIP, int STRIP_B>
__device__ __forceinline__ void bf16_tma_load_strips(
    uint32_t smem_base, const PtxTensorMap* tmap, int head, int row0, uint32_t mbar, uint64_t l2_hint
) {
    #pragma unroll 1
    for (int st = 0; st < N_STRIPS; ++st) {
        ptx_tma_load_3d_hint(smem_base + st * STRIP_B, tmap, st * STRIP, head, row0, mbar, l2_hint);
    }
}

__device__ __forceinline__ bool bf16_is_masked_q(
    int q_pos, int k_pos, const int32_t* doc_start, const int32_t* doc_end, int T, int causal, int window_size
) {
    int ds = (doc_start != nullptr && q_pos < T) ? doc_start[q_pos] : 0;
    int de = (doc_end   != nullptr && q_pos < T) ? doc_end[q_pos]   : T;
    bool m = (k_pos >= de) || (k_pos < ds) || (k_pos >= T) || (q_pos >= T);
    if (causal) m = m || (k_pos > q_pos);
    if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
    return m;
}

__device__ __forceinline__ bool bf16_is_masked_dkv(
    int q_pos, int k_pos, const int32_t* doc_start, const int32_t* doc_end, int T, int causal, int window_size
) {
    int ds = (doc_start != nullptr && k_pos < T) ? doc_start[k_pos] : 0;
    int de = (doc_end   != nullptr && k_pos < T) ? doc_end[k_pos]   : T;
    bool m = (q_pos >= de) || (q_pos < ds) || (q_pos >= T) || (k_pos >= T);
    if (causal) m = m || (k_pos > q_pos);
    if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
    return m;
}

// Cross-WARP_D score/dP accumulator reduction via sRed (float4 when SMEM budget allows, else float2).
template <int WARP_D, int N_WN, bool USE_F4>
__device__ __forceinline__ void bf16_reduce_wd(float (&arr)[4][N_WN], float* sRed, int wm, int wd, int lane) {
    if constexpr (WARP_D == 2) {
        if constexpr (USE_F4) {
            #pragma unroll
            for (int wn = 0; wn < N_WN; ++wn) {
                *reinterpret_cast<float4*>(sRed + ((wm * 2 + wd) * 32 + lane) * 4) =
                    make_float4(arr[0][wn], arr[1][wn], arr[2][wn], arr[3][wn]);
                attn_bar_sync(wm + 1, 64);
                float4 p = *reinterpret_cast<const float4*>(sRed + ((wm * 2 + (wd ^ 1)) * 32 + lane) * 4);
                arr[0][wn] += p.x;
                arr[1][wn] += p.y;
                arr[2][wn] += p.z;
                arr[3][wn] += p.w;
                attn_bar_sync(wm + 1, 64);
            }
        } else {
            #pragma unroll
            for (int wn = 0; wn < N_WN; ++wn) {
                *reinterpret_cast<float2*>(sRed + ((wm * 2 + wd) * 32 + lane) * 2) =
                    make_float2(arr[0][wn], arr[1][wn]);
                attn_bar_sync(wm + 1, 64);
                float2 p0 = *reinterpret_cast<const float2*>(sRed + ((wm * 2 + (wd ^ 1)) * 32 + lane) * 2);
                arr[0][wn] += p0.x;
                arr[1][wn] += p0.y;
                attn_bar_sync(wm + 1, 64);
                *reinterpret_cast<float2*>(sRed + ((wm * 2 + wd) * 32 + lane) * 2) =
                    make_float2(arr[2][wn], arr[3][wn]);
                attn_bar_sync(wm + 1, 64);
                float2 p1 = *reinterpret_cast<const float2*>(sRed + ((wm * 2 + (wd ^ 1)) * 32 + lane) * 2);
                arr[2][wn] += p1.x;
                arr[3][wn] += p1.y;
                attn_bar_sync(wm + 1, 64);
            }
        }
    } else if constexpr (WARP_D == 4) {
        if constexpr (USE_F4) {
            #pragma unroll
            for (int wn = 0; wn < N_WN; ++wn) {
                *reinterpret_cast<float4*>(sRed + ((wm * 4 + wd) * 32 + lane) * 4) =
                    make_float4(arr[0][wn], arr[1][wn], arr[2][wn], arr[3][wn]);
                attn_bar_sync(wm + 1, 128);
                float4 sum = *reinterpret_cast<const float4*>(sRed + ((wm * 4 + 0) * 32 + lane) * 4);
                #pragma unroll
                for (int r = 1; r < 4; ++r) {
                    float4 vr = *reinterpret_cast<const float4*>(sRed + ((wm * 4 + r) * 32 + lane) * 4);
                    sum.x += vr.x;
                    sum.y += vr.y;
                    sum.z += vr.z;
                    sum.w += vr.w;
                }
                arr[0][wn] = sum.x;
                arr[1][wn] = sum.y;
                arr[2][wn] = sum.z;
                arr[3][wn] = sum.w;
                attn_bar_sync(wm + 1, 128);
            }
        } else {
            #pragma unroll
            for (int wn = 0; wn < N_WN; ++wn) {
                *reinterpret_cast<float2*>(sRed + ((wm * 4 + wd) * 32 + lane) * 2) =
                    make_float2(arr[0][wn], arr[1][wn]);
                attn_bar_sync(wm + 1, 128);
                float2 s0 = *reinterpret_cast<const float2*>(sRed + ((wm * 4 + 0) * 32 + lane) * 2);
                #pragma unroll
                for (int r = 1; r < 4; ++r) {
                    float2 vr = *reinterpret_cast<const float2*>(sRed + ((wm * 4 + r) * 32 + lane) * 2);
                    s0.x += vr.x;
                    s0.y += vr.y;
                }
                arr[0][wn] = s0.x;
                arr[1][wn] = s0.y;
                attn_bar_sync(wm + 1, 128);
                *reinterpret_cast<float2*>(sRed + ((wm * 4 + wd) * 32 + lane) * 2) =
                    make_float2(arr[2][wn], arr[3][wn]);
                attn_bar_sync(wm + 1, 128);
                float2 s1 = *reinterpret_cast<const float2*>(sRed + ((wm * 4 + 0) * 32 + lane) * 2);
                #pragma unroll
                for (int r = 1; r < 4; ++r) {
                    float2 vr = *reinterpret_cast<const float2*>(sRed + ((wm * 4 + r) * 32 + lane) * 2);
                    s1.x += vr.x;
                    s1.y += vr.y;
                }
                arr[2][wn] = s1.x;
                arr[3][wn] = s1.y;
                attn_bar_sync(wm + 1, 128);
            }
        }
    }
}

// Compile-time SMEM-budgeted cross-WARP_D reduction plan:
//   MODE 2: 2-slot ping-pong batched float4 (1 barrier per RED_WN chunk -> down to 1 barrier/reduce!)
//   MODE 1: WARP_D==2 asymmetric 1-slot-per-wm float4 in 2 KB (2*N_WN barriers, half of float2!)
//   MODE 0: fallback float2 (4*N_WN barriers in 2 KB)
template <int WARP_M, int WARP_D, int N_WN, int AVAIL_B>
struct Bf16RedPlan {
    static constexpr int SLOT1_B = WARP_M * WARP_D * 32 * 16;
    static constexpr int ASYM_B  = WARP_M * 32 * 16;
    static constexpr int F2_B    = WARP_M * WARP_D * 32 * 8;
    static constexpr int RED_WN  = (WARP_D == 1) ? 1 : (
        (2 * N_WN * SLOT1_B <= AVAIL_B) ? N_WN : (
        (N_WN >= 2 && (N_WN % 2 == 0) && 2 * (N_WN / 2) * SLOT1_B <= AVAIL_B) ? (N_WN / 2) : (
        (N_WN >= 4 && (N_WN % 4 == 0) && 2 * (N_WN / 4) * SLOT1_B <= AVAIL_B) ? (N_WN / 4) : (
        (2 * SLOT1_B <= AVAIL_B) ? 1 : 0))));
    static constexpr int MODE    = (WARP_D == 1) ? 0 : (
        (RED_WN > 0) ? 2 : ((WARP_D == 2 && ASYM_B <= AVAIL_B) ? 1 : 0));
    static constexpr int RED_B   = (WARP_D == 1) ? 0 : (
        (MODE == 2) ? (2 * RED_WN * SLOT1_B) : ((MODE == 1) ? ASYM_B : F2_B));
};

template <int WARP_M, int WARP_D, int N_WN, int MODE, int RED_WN>
__device__ __forceinline__ void bf16_reduce_wd_plan(
    float (&arr)[4][N_WN], float* sRed, int wm, int wd, int lane, int& red_slot
) {
    if constexpr (WARP_D == 1) {
        return;
    } else if constexpr (MODE == 2) {
        constexpr int SLOT_F = WARP_M * WARP_D * 32 * RED_WN * 4;
        constexpr int W_STR  = RED_WN * 32 * 4;
        constexpr int N_THR  = WARP_D * 32;
        #pragma unroll
        for (int base = 0; base < N_WN; base += RED_WN) {
            float* buf = sRed + red_slot * SLOT_F;
            float* w_ptr = buf + (wm * WARP_D + wd) * W_STR + lane * 4;
            #pragma unroll
            for (int k = 0; k < RED_WN; ++k) {
                *reinterpret_cast<float4*>(w_ptr + k * 128) =
                    make_float4(arr[0][base + k], arr[1][base + k], arr[2][base + k], arr[3][base + k]);
            }
            attn_bar_sync(wm + 1, N_THR);
            if constexpr (WARP_D == 2) {
                const float* p_ptr = buf + (wm * 2 + (wd ^ 1)) * W_STR + lane * 4;
                #pragma unroll
                for (int k = 0; k < RED_WN; ++k) {
                    float4 p = *reinterpret_cast<const float4*>(p_ptr + k * 128);
                    arr[0][base + k] += p.x;
                    arr[1][base + k] += p.y;
                    arr[2][base + k] += p.z;
                    arr[3][base + k] += p.w;
                }
            } else {
                const float* g_ptr = buf + (wm * WARP_D) * W_STR + lane * 4;
                #pragma unroll
                for (int k = 0; k < RED_WN; ++k) {
                    float4 sum = *reinterpret_cast<const float4*>(g_ptr + k * 128);
                    #pragma unroll
                    for (int r = 1; r < WARP_D; ++r) {
                        float4 vr = *reinterpret_cast<const float4*>(g_ptr + r * W_STR + k * 128);
                        sum.x += vr.x;
                        sum.y += vr.y;
                        sum.z += vr.z;
                        sum.w += vr.w;
                    }
                    arr[0][base + k] = sum.x;
                    arr[1][base + k] = sum.y;
                    arr[2][base + k] = sum.z;
                    arr[3][base + k] = sum.w;
                }
            }
            red_slot ^= 1;
        }
    } else if constexpr (MODE == 1 && WARP_D == 2) {
        // Asymmetric 1-slot-per-wm float4 in 2 KB: 2*N_WN barriers total (no trailing barrier!).
        float4* slot = reinterpret_cast<float4*>(sRed) + wm * 32 + lane;
        #pragma unroll
        for (int wn = 0; wn < N_WN; ++wn) {
            if (wd == 0) {
                *slot = make_float4(arr[0][wn], arr[1][wn], arr[2][wn], arr[3][wn]);
            }
            attn_bar_sync(wm + 1, 64);
            if (wd == 1) {
                float4 p = *slot;
                float4 sum = make_float4(arr[0][wn] + p.x, arr[1][wn] + p.y, arr[2][wn] + p.z, arr[3][wn] + p.w);
                arr[0][wn] = sum.x;
                arr[1][wn] = sum.y;
                arr[2][wn] = sum.z;
                arr[3][wn] = sum.w;
                *slot = sum;
            }
            attn_bar_sync(wm + 1, 64);
            if (wd == 0) {
                float4 sum = *slot;
                arr[0][wn] = sum.x;
                arr[1][wn] = sum.y;
                arr[2][wn] = sum.z;
                arr[3][wn] = sum.w;
            }
        }
    } else {
        bf16_reduce_wd<WARP_D, N_WN, false>(arr, sRed, wm, wd, lane);
    }
}

// Hoisted per-row [kmin, kmax) bounds for Q-stationary kernels (Fwd / Bwd dQ).
__device__ __forceinline__ void bf16_hoist_q_kbounds(
    int r, const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int T, int causal, int window_size, int& kmin, int& kmax, uint32_t& klen
) {
    if (r >= T) {
        kmin = 0;
        kmax = 0;
        klen = 0u;
        return;
    }
    int lo = (doc_start != nullptr) ? __ldg(&doc_start[r]) : 0;
    int hi = (doc_end   != nullptr) ? __ldg(&doc_end[r])   : T;
    if (hi > T) hi = T;
    if (causal && r + 1 < hi) hi = r + 1;
    if (window_size > 0) {
        int wl = r - window_size + 1;
        if (wl > lo) lo = wl;
    }
    if (hi < lo) hi = lo;
    kmin = lo;
    kmax = hi;
    klen = static_cast<uint32_t>(hi - lo);
}

// Hoisted per-row [qmin, qmax) bounds for KV-stationary kernels (Bwd dKV).
__device__ __forceinline__ void bf16_hoist_k_qbounds(
    int rk, const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    int T, int causal, int window_size, int& qmin, int& qmax, uint32_t& qlen
) {
    if (rk >= T) {
        qmin = 0;
        qmax = 0;
        qlen = 0u;
        return;
    }
    int lo = (doc_start != nullptr) ? __ldg(&doc_start[rk]) : 0;
    int hi = (doc_end   != nullptr) ? __ldg(&doc_end[rk])   : T;
    if (hi > T) hi = T;
    if (causal && rk > lo) lo = rk;
    if (window_size > 0) {
        int wh = rk + window_size;
        if (wh < hi) hi = wh;
    }
    if (hi < lo) hi = lo;
    qmin = lo;
    qmax = hi;
    qlen = static_cast<uint32_t>(hi - lo);
}

// Compute L2-resident KV-head group width once before tile loop (0 divisions inside tile loop).
__device__ __forceinline__ int bf16_l2_h_grp(int H_k, int T, int bytes_per_tok_hk, int window_size, int budget_bytes) {
    int eff_t = (window_size > 0 && window_size < T) ? window_size : T;
    int64_t bytes_hk = static_cast<int64_t>(eff_t) * bytes_per_tok_hk;
    int h_grp = (bytes_hk > 0) ? static_cast<int>(static_cast<int64_t>(budget_bytes) / bytes_hk) : H_k;
    if (h_grp < 1) h_grp = 1;
    if (h_grp > H_k) h_grp = H_k;
    return h_grp;
}

// L2-grouped qt_rev-outer causal LPT decoder (<= 16 MB KV footprint per h_grp).
__device__ __forceinline__ void bf16_decode_q_tile_l2(
    int tile_id, int n_qt, int H_k, int G, int h_grp, int causal,
    int& hq, int& hk, int& qt
) {
    if (h_grp >= H_k) {
        attn_decode_q_tile_lpt(tile_id, n_qt, G, causal, hq, hk, qt);
        return;
    }
    int tiles_per_grp = h_grp * n_qt * G;
    int grp = tile_id / tiles_per_grp;
    int hk_base = grp * h_grp;
    int rem_hk = H_k - hk_base;
    int g_hk = (rem_hk < h_grp) ? rem_hk : h_grp;
    int in_grp = tile_id - grp * tiles_per_grp;
    int qt_stride = g_hk * G;
    int qt_rev = in_grp / qt_stride;
    int rem = in_grp - qt_rev * qt_stride;
    int hk_loc = rem / G;
    int gi = rem - hk_loc * G;
    hk = hk_base + hk_loc;
    hq = hk * G + gi;
    qt = causal ? (n_qt - 1 - qt_rev) : qt_rev;
}

// L2-grouped reverse-hk swizzle (<= 18 MB Q+dO per group, warm-starting from bwd_dq's final hk wave) + kt-outer LJF.
__device__ __forceinline__ void bf16_decode_dkv_tile_l2(
    int tile_id, int n_kt, int H_k, int h_grp,
    int& hk, int& kt
) {
    int tiles_per_grp = h_grp * n_kt;
    int grp = tile_id / tiles_per_grp;
    int hk_base = grp * h_grp;
    int rem_hk = H_k - hk_base;
    int g_hk = (rem_hk < h_grp) ? rem_hk : h_grp;
    int in_grp = tile_id - grp * tiles_per_grp;
    kt = in_grp / g_hk;
    int hk_loc = in_grp - kt * g_hk;
    // Reverse hk order to warm-start on bwd_dq's final hk wave still hot in L2.
    hk = H_k - 1 - (hk_base + hk_loc);
}

// Verbatim BF16 TMA MMA loop: C[16, N] += A[16, D] @ B[N, D]^T (Q@K^T, dO@V^T, K@Q^T, V@dO^T).
template <int D_K16, int N_NT, int N_NT2, int STRIP, int A_ROWS, int B_ROWS, bool A_IN_REG, int A_REG_DIM, bool PIPE_B = false, bool UNROLL_K = true>
__device__ __forceinline__ void bf16_mma_nt2_loop(
    float (&acc)[4][N_NT],
    const uint32_t (&a_reg)[A_REG_DIM][4],
    uint32_t sa_base, uint32_t sb_base,
    int a_lr, int d_off, int ldm4_r, int ldm4_c
) {
    #pragma unroll (UNROLL_K ? D_K16 : 1)
    for (int k16 = 0; k16 < D_K16; ++k16) {
        int d = d_off + k16 * 16 + ldm4_c;
        uint32_t a0;
        uint32_t a1;
        uint32_t a2;
        uint32_t a3;
        if constexpr (A_IN_REG) {
            a0 = a_reg[k16][0];
            a1 = a_reg[k16][1];
            a2 = a_reg[k16][2];
            a3 = a_reg[k16][3];
        } else {
            ptx_ldmatrix_x4_saddr(a0, a1, a2, a3, sa_base + bf16_tma_strip_off<STRIP>(a_lr, d, A_ROWS));
        }
        if constexpr (PIPE_B && N_NT2 >= 2) {
            uint32_t bb[4][2];
            ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], sb_base + bf16_tma_strip_off<STRIP>(ldm4_r, d, B_ROWS));
            #pragma unroll
            for (int w2 = 0; w2 < N_NT2; ++w2) {
                int cur = w2 & 1;
                int nxt = cur ^ 1;
                if (w2 + 1 < N_NT2) {
                    ptx_ldmatrix_x4_saddr(
                        bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt],
                        sb_base + bf16_tma_strip_off<STRIP>((w2 + 1) * 16 + ldm4_r, d, B_ROWS)
                    );
                }
                int wn0 = w2 * 2;
                mma_m16n8k16_bf16(acc[0][wn0],     acc[1][wn0],     acc[2][wn0],     acc[3][wn0],     a0, a1, a2, a3, bb[0][cur], bb[2][cur]);
                mma_m16n8k16_bf16(acc[0][wn0 + 1], acc[1][wn0 + 1], acc[2][wn0 + 1], acc[3][wn0 + 1], a0, a1, a2, a3, bb[1][cur], bb[3][cur]);
            }
        } else {
            #pragma unroll
            for (int w2 = 0; w2 < N_NT2; ++w2) {
                uint32_t b0;
                uint32_t b1;
                uint32_t b2;
                uint32_t b3;
                ptx_ldmatrix_x4_saddr(b0, b1, b2, b3, sb_base + bf16_tma_strip_off<STRIP>(w2 * 16 + ldm4_r, d, B_ROWS));
                int wn0 = w2 * 2;
                mma_m16n8k16_bf16(acc[0][wn0],     acc[1][wn0],     acc[2][wn0],     acc[3][wn0],     a0, a1, a2, a3, b0, b2);
                mma_m16n8k16_bf16(acc[0][wn0 + 1], acc[1][wn0 + 1], acc[2][wn0 + 1], acc[3][wn0 + 1], a0, a1, a2, a3, b1, b3);
            }
        }
    }
}

// Verbatim BF16 TMA transposed-B single-k16 MMA step: C[16, D] += A[16, 16] @ B[16, D].
template <int N_NT, int N_NT2, int STRIP, int B_ROWS, bool PIPE_B = false>
__device__ __forceinline__ void bf16_mma_trans_kstep(
    float (&acc)[4][N_NT],
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t sb_base, int b_row, int d_off, int ldm4_c
) {
    if constexpr (PIPE_B && N_NT2 >= 2) {
        uint32_t bb[4][2];
        ptx_ldmatrix_x4_trans_saddr(
            bb[0][0], bb[1][0], bb[2][0], bb[3][0],
            sb_base + bf16_tma_strip_off<STRIP>(b_row, d_off + ldm4_c, B_ROWS)
        );
        #pragma unroll
        for (int d2 = 0; d2 < N_NT2; ++d2) {
            int cur = d2 & 1;
            int nxt = cur ^ 1;
            if (d2 + 1 < N_NT2) {
                ptx_ldmatrix_x4_trans_saddr(
                    bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt],
                    sb_base + bf16_tma_strip_off<STRIP>(b_row, d_off + (d2 + 1) * 16 + ldm4_c, B_ROWS)
                );
            }
            int dn0 = d2 * 2;
            mma_m16n8k16_bf16(acc[0][dn0],     acc[1][dn0],     acc[2][dn0],     acc[3][dn0],     a0, a1, a2, a3, bb[0][cur], bb[1][cur]);
            mma_m16n8k16_bf16(acc[0][dn0 + 1], acc[1][dn0 + 1], acc[2][dn0 + 1], acc[3][dn0 + 1], a0, a1, a2, a3, bb[2][cur], bb[3][cur]);
        }
    } else {
        #pragma unroll
        for (int d2 = 0; d2 < N_NT2; ++d2) {
            uint32_t b0;
            uint32_t b1;
            uint32_t b2;
            uint32_t b3;
            ptx_ldmatrix_x4_trans_saddr(
                b0, b1, b2, b3, sb_base + bf16_tma_strip_off<STRIP>(b_row, d_off + d2 * 16 + ldm4_c, B_ROWS)
            );
            int dn0 = d2 * 2;
            mma_m16n8k16_bf16(acc[0][dn0],     acc[1][dn0],     acc[2][dn0],     acc[3][dn0],     a0, a1, a2, a3, b0, b1);
            mma_m16n8k16_bf16(acc[0][dn0 + 1], acc[1][dn0 + 1], acc[2][dn0 + 1], acc[3][dn0 + 1], a0, a1, a2, a3, b2, b3);
        }
    }
}

template <int K_K16, int N_NT, int N_NT2, int STRIP, int B_ROWS, bool PIPE_B = false>
__device__ __forceinline__ void bf16_mma_trans_loop(
    float (&acc)[4][N_NT], const uint32_t (&pa)[4][K_K16],
    uint32_t sb_base, int d_off, int ldm4_r, int ldm4_c
) {
    #pragma unroll
    for (int k16 = 0; k16 < K_K16; ++k16) {
        bf16_mma_trans_kstep<N_NT, N_NT2, STRIP, B_ROWS, PIPE_B>(
            acc, pa[0][k16], pa[1][k16], pa[2][k16], pa[3][k16], sb_base, k16 * 16 + ldm4_r, d_off, ldm4_c
        );
    }
}

template <int N_DN, bool APPLY_SCALE>
__device__ __forceinline__ void bf16_store_pair(
    __nv_bfloat16* out, const float (&acc)[4][N_DN], float sc_hi, float sc_lo,
    int r_hi, int r_lo, int T, int H, int h, int d_off, int D_lim, int lt
) {
    if (r_hi < T) {
        __nv_bfloat16* dst = out + (static_cast<int64_t>(r_hi) * H + h) * D_lim;
        attn_store_bf16_row<N_DN, false, APPLY_SCALE>(dst, acc[0], acc[1], sc_hi, d_off, D_lim, lt);
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = out + (static_cast<int64_t>(r_lo) * H + h) * D_lim;
        attn_store_bf16_row<N_DN, false, APPLY_SCALE>(dst, acc[2], acc[3], sc_lo, d_off, D_lim, lt);
    }
}

// Fused Delta[r, hq] = dot(dO, O) + coalesced LD_ht[hq, r] = {LSE_log2, Delta} + 1-per-CTA d_sink.
// Reads dO straight from TMA-loaded swizzled SMEM (sdO_ptr) and streams O with 256-bit evict_first.
template <int DV_PAD, int BQ, int STRIP, int N_CWARPS>
__device__ __forceinline__ void bf16_bwd_dq_fused_delta_dsink(
    const uint8_t* __restrict__ sdO_ptr,
    const __nv_bfloat16* __restrict__ O_fwd,
    const float* __restrict__ LSE_log2,
    const __nv_bfloat16* __restrict__ sink,
    float2* __restrict__ LD_ht,
    float* __restrict__ d_sink_f32,
    float* __restrict__ sDelta,
    float* __restrict__ sDsink,
    int q0, int hq, int T, int T_pad, int H_q, int D_v, int tid, int wid, int lane
) {
    constexpr int TPR = (DV_PAD >= 512) ? 32 : ((DV_PAD >= 256) ? 16 : ((DV_PAD >= 96) ? 8 : 4));
    constexpr int N16 = DV_PAD / 16;
    constexpr int ROWS_PER_STEP = (N_CWARPS * 32) / TPR;
    int grp_id = tid / TPR;
    int grp_lane = tid & (TPR - 1);
    int c0 = grp_lane * 16;
    bool has_sink = (sink != nullptr && d_sink_f32 != nullptr);
    float sv_log2 = has_sink ? (__bfloat162float(sink[hq]) * LOG2E_F) : 0.0f;
    float w_dsink = 0.0f;
    bool o_aligned32 = ((D_v & 15) == 0) && ((reinterpret_cast<uintptr_t>(O_fwd) & 31u) == 0u);
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();

    #pragma unroll
    for (int r_in = grp_id; r_in < BQ; r_in += ROWS_PER_STEP) {
        int tr = q0 + r_in;
        float acc = 0.0f;
        if (tr < T && grp_lane < N16 && c0 < D_v) {
            const __nv_bfloat16* op = O_fwd + (static_cast<int64_t>(tr) * H_q + hq) * D_v + c0;
            uint4 d0 = *reinterpret_cast<const uint4*>(sdO_ptr + bf16_tma_strip_off<STRIP>(r_in, c0, BQ));
            if (c0 + 16 <= D_v) {
                uint4 d1 = *reinterpret_cast<const uint4*>(sdO_ptr + bf16_tma_strip_off<STRIP>(r_in, c0 + 8, BQ));
                u32x8 ov;
                if (o_aligned32) {
                    ov = ld_global_256_ef_efl2(op);
                } else {
                    u32x4 o0 = ld_global_128_ef_efl2(op);
                    u32x4 o1 = ld_global_128_ef_efl2(op + 8);
                    ov = u32x8{o0.x0, o0.x1, o0.x2, o0.x3, o1.x0, o1.x1, o1.x2, o1.x3};
                }
                acc = ptx_bf16x2_dot_acc_f32(d0.x, ov.x0, acc);
                acc = ptx_bf16x2_dot_acc_f32(d0.y, ov.x1, acc);
                acc = ptx_bf16x2_dot_acc_f32(d0.z, ov.x2, acc);
                acc = ptx_bf16x2_dot_acc_f32(d0.w, ov.x3, acc);
                acc = ptx_bf16x2_dot_acc_f32(d1.x, ov.x4, acc);
                acc = ptx_bf16x2_dot_acc_f32(d1.y, ov.x5, acc);
                acc = ptx_bf16x2_dot_acc_f32(d1.z, ov.x6, acc);
                acc = ptx_bf16x2_dot_acc_f32(d1.w, ov.x7, acc);
            } else {
                u32x4 o0 = ld_global_128_ef_efl2(op);
                acc = ptx_bf16x2_dot_acc_f32(d0.x, o0.x0, acc);
                acc = ptx_bf16x2_dot_acc_f32(d0.y, o0.x1, acc);
                acc = ptx_bf16x2_dot_acc_f32(d0.z, o0.x2, acc);
                acc = ptx_bf16x2_dot_acc_f32(d0.w, o0.x3, acc);
            }
        }
        #pragma unroll
        for (int off = TPR >> 1; off >= 1; off >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, off);
        }
        if (grp_lane == 0) {
            if (tr < T) {
                float lse_v = LSE_log2[static_cast<int64_t>(tr) * H_q + hq];
                sDelta[r_in] = acc;
                st_global_64_na_hint(
                    LD_ht + static_cast<int64_t>(hq) * T_pad + tr,
                    make_uint2(__float_as_uint(lse_v), __float_as_uint(acc)),
                    pol_el
                );
                if (has_sink && lse_v > -1e20f) {
                    float p_sink = fast_ex2_f32(sv_log2 - lse_v);
                    w_dsink = __fmaf_rn(-p_sink, acc, w_dsink);
                }
            } else {
                sDelta[r_in] = 0.0f;
                if (tr < T_pad) {
                    st_global_64_na_hint(
                        LD_ht + static_cast<int64_t>(hq) * T_pad + tr,
                        make_uint2(__float_as_uint(1e30f), 0u),
                        pol_el
                    );
                }
            }
        }
    }
    if (has_sink) {
        w_dsink = warp_reduce_sum(w_dsink);
        if (lane == 0) {
            sDsink[wid] = w_dsink;
        }
    }
    ptx_bar_sync(5, N_CWARPS * 32);
    if (has_sink && tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < N_CWARPS; ++w) {
            tot += sDsink[w];
        }
        red_global_add_f32_noftz_hint(&d_sink_f32[hq], tot, pol_el);
    }
}
