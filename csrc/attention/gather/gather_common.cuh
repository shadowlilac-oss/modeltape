#pragma once
// Canonical cross-precision SM121A (Blackwell GB10) Gather-Sparse Flex-Attention helpers.
// Consolidates grid decoding, index clamping, sink init, softcap math, 256-bit safe loads,
// and cp.async strip-64 row gathers.
// Epilogue/scatter/reduction/p_teacher live in gather_epilogue.cuh; shared FP8 QMMA helpers
// live in gather_fp8_qmma.cuh. Zero duplicated inline PTX: delegates 100% to csrc/common/*.

#include "attention/attn_common.cuh"

// ----------------------------------------------------------------------------
// 1. CTA Coordinate Decoding & Index Validation / Scale Loading
// ----------------------------------------------------------------------------

struct GsBlockCoord {
    int G;
    int num_hm;
    int hk;
    int q_tok;
    int hm_start;
    int hm_len;
    int q_head_base;
};

template <int HM>
__device__ __forceinline__ GsBlockCoord gs_decode_block_coord(
    int bid, int T, int H_q, int H_k, int causal
) {
    GsBlockCoord c;
    c.G = H_q / H_k;
    c.num_hm = (c.G + HM - 1) / HM;
    int per_hk = T * c.num_hm;
    c.hk = bid / per_hk;
    int rem_b = bid - c.hk * per_hk;
    int q_raw = rem_b / c.num_hm;
    int hm = rem_b - q_raw * c.num_hm;
    c.q_tok = causal ? (T - 1 - q_raw) : q_raw;
    c.hm_start = hm * HM;
    int len = c.G - c.hm_start;
    if (len > HM) {
        len = HM;
    }
    c.hm_len = len;
    c.q_head_base = c.hk * c.G + c.hm_start;
    return c;
}

template <int HM>
__device__ __forceinline__ GsBlockCoord gs_decode_bwd_block_coord(
    int bid, int T, int H_q, int H_k, int causal, int q_start, int q_count, int bkt_id
) {
    GsBlockCoord c;
    c.G = H_q / H_k;
    c.num_hm = (c.G + HM - 1) / HM;
    int per_hk = q_count * c.num_hm;
    c.hk = bid / per_hk;
    int rem_b = bid - c.hk * per_hk;
    int q_raw = rem_b / c.num_hm;
    int hm = rem_b - q_raw * c.num_hm;
    bool rev_q = (bkt_id & 1) ? (causal == 0) : (causal != 0);
    c.q_tok = q_start + (rev_q ? (q_count - 1 - q_raw) : q_raw);
    c.hm_start = hm * HM;
    int len = c.G - c.hm_start;
    if (len > HM) {
        len = HM;
    }
    c.hm_len = len;
    c.q_head_base = c.hk * c.G + c.hm_start;
    return c;
}

__device__ __forceinline__ int gs_clamp_warp_hlen(int hm_len, int w_h0) {
    int w_hlen = hm_len - w_h0;
    if (w_hlen < 0) {
        w_hlen = 0;
    }
    if (w_hlen > 16) {
        w_hlen = 16;
    }
    return w_hlen;
}

__device__ __forceinline__ const int32_t* gs_idx_row_ptr(
    const int32_t* __restrict__ indices,
    int idx_has_head, int q_tok, int H_k, int hk, int K_sp
) {
    int64_t row = static_cast<int64_t>(idx_has_head ? (q_tok * H_k + hk) : q_tok);
    return indices + row * K_sp;
}

__device__ __forceinline__ int gs_load_valid_tok(
    const int32_t* __restrict__ idx_row,
    int gk, int K_sp, int T, int ds_q, int de_q,
    int causal, int q_tok, int window_size, int min_win
) {
    int tok = (gk < K_sp) ? idx_row[gk] : -1;
    if (tok < 0 || tok >= T || tok < ds_q || tok >= de_q) {
        tok = -1;
    } else if (causal && tok > q_tok) {
        tok = -1;
    } else if (window_size > 0 && tok < min_win) {
        tok = -1;
    }
    return tok;
}

template <int BK>
__device__ __forceinline__ void gs_load_idx_slot(
    int32_t* __restrict__ sIdx,
    const int32_t* __restrict__ idx_row,
    int slot, int k0, int tid, int K_sp, int T,
    int ds_q, int de_q, int causal, int q_tok, int window_size, int min_win
) {
    if (tid < BK) {
        sIdx[slot * BK + tid] = gs_load_valid_tok(
            idx_row, k0 + tid, K_sp, T, ds_q, de_q, causal, q_tok, window_size, min_win
        );
    }
}

template <int BK>
__device__ __forceinline__ void gs_load_idx_and_kscale(
    int32_t* __restrict__ sIdx,
    float* __restrict__ sScK,
    const int32_t* __restrict__ idx_row,
    const float* __restrict__ K_sc,
    int slot, int k0, int tid, int K_sp, int T, int H_k, int hk,
    int ds_q, int de_q, int causal, int q_tok, int window_size, int min_win
) {
    if (tid < BK) {
        int tok = gs_load_valid_tok(
            idx_row, k0 + tid, K_sp, T, ds_q, de_q, causal, q_tok, window_size, min_win
        );
        sIdx[slot * BK + tid] = tok;
        int64_t kr = (tok >= 0) ? (static_cast<int64_t>(tok) * H_k + hk) : 0;
        sScK[slot * BK + tid] = (tok >= 0) ? K_sc[kr] : 0.0f;
    }
}

template <int BK>
__device__ __forceinline__ void gs_load_idx_and_scales(
    int32_t* __restrict__ sIdx,
    float* __restrict__ sScK,
    float* __restrict__ sScV,
    const int32_t* __restrict__ idx_row,
    const float* __restrict__ K_sc,
    const float* __restrict__ V_sc,
    int slot, int k0, int tid, int K_sp, int T, int H_k, int hk,
    int ds_q, int de_q, int causal, int q_tok, int window_size, int min_win
) {
    if (tid < BK) {
        int tok = gs_load_valid_tok(
            idx_row, k0 + tid, K_sp, T, ds_q, de_q, causal, q_tok, window_size, min_win
        );
        sIdx[slot * BK + tid] = tok;
        int64_t kr = (tok >= 0) ? (static_cast<int64_t>(tok) * H_k + hk) : 0;
        sScK[slot * BK + tid] = (tok >= 0) ? K_sc[kr] : 0.0f;
        sScV[slot * BK + tid] = (tok >= 0) ? V_sc[kr] : 0.0f;
    }
}

// Parallel order-agnostic index compactor: packs valid keys tok in [tok_lo, tok_hi) into a
// dense BK-sized tile in sIdx_slot/sScK_slot/sScV_slot without overflow or backtracking.
// sScan must have >= 9 int32 entries: [0..NWARP-1] warp counts, [8] cursor advance (volatile
// prevents NVCC from CSE-forwarding stale sScan loads across __syncthreads()).
template <int BK, int NTHR>
__device__ __forceinline__ int gs_nv4_fill_bucket_slot(
    int32_t* __restrict__ sIdx_slot,
    float* __restrict__ sScK_slot,
    float* __restrict__ sScV_slot,
    const int32_t* __restrict__ idx_row,
    const float* __restrict__ K_sc8,
    const float* __restrict__ V_sc8,
    int& k_cursor, int K_sp, int T, int H_k, int hk,
    int ds_q, int de_q, int causal, int q_tok, int window_size, int min_win,
    int tok_lo, int tok_hi, volatile int32_t* sScan, int tid
) {
    constexpr int NWARP = NTHR / 32;
    static_assert(NWARP <= 8, "gs_nv4_fill_bucket_slot supports NWARP <= 8");
    int wid = tid >> 5;
    int lane = tid & 31;
    int filled = 0;
    while (filled < BK && k_cursor < K_sp) {
        int rem = K_sp - k_cursor;
        int chunk = (rem < NTHR) ? rem : NTHR;
        int tok = -1;
        if (tid < chunk) {
            tok = gs_load_valid_tok(
                idx_row, k_cursor + tid, K_sp, T, ds_q, de_q, causal, q_tok, window_size, min_win
            );
            if (tok < tok_lo || tok >= tok_hi) {
                tok = -1;
            }
        }
        bool match = (tok >= 0);
        uint32_t mask = __ballot_sync(0xffffffffu, match);
        int w_cnt = __popc(mask);
        int w_pos = __popc(mask & ((1u << lane) - 1u));
        if (lane == 0) {
            sScan[wid] = w_cnt;
        }
        __syncthreads();
        int w_off = 0;
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < NWARP; ++w) {
            int c = sScan[w];
            if (w < wid) {
                w_off += c;
            }
            tot += c;
        }
        int need = BK - filled;
        int pos = w_off + w_pos;
        if (match && pos < need) {
            int dst_i = filled + pos;
            sIdx_slot[dst_i] = tok;
            int64_t kr = static_cast<int64_t>(tok) * H_k + hk;
            sScK_slot[dst_i] = K_sc8[kr];
            sScV_slot[dst_i] = V_sc8[kr];
        }
        if (tot >= need) {
            if (match && pos == need - 1) {
                sScan[8] = tid + 1;
            }
            __syncthreads();
            int adv = sScan[8];
            __syncthreads();
            k_cursor += adv;
            filled = BK;
            break;
        }
        k_cursor += chunk;
        filled += tot;
        __syncthreads();
    }
    if (filled > 0 && filled < BK) {
        for (int i = tid + filled; i < BK; i += NTHR) {
            sIdx_slot[i] = -1;
            sScK_slot[i] = 0.0f;
            sScV_slot[i] = 0.0f;
        }
        __syncthreads();
    }
    return filled;
}

template <int HM>
__device__ __forceinline__ void gs_load_lse_delta_smem(
    float* __restrict__ sL,
    float* __restrict__ sD,
    const float* __restrict__ LSE_log2,
    const float* __restrict__ Delta,
    int q_tok, int H_q, int q_head_base, int hm_len, int tid, float pad_lse
) {
    if (tid < HM) {
        if (tid < hm_len) {
            int64_t th = static_cast<int64_t>(q_tok) * H_q + q_head_base + tid;
            sL[tid] = LSE_log2[th];
            sD[tid] = Delta[th];
        } else {
            sL[tid] = pad_lse;
            sD[tid] = 0.0f;
        }
    }
}

// ----------------------------------------------------------------------------
// 2. Sink Initialization, Softcap, Deadlock-Free Quad Max & Online Rescale
// ----------------------------------------------------------------------------

__device__ __forceinline__ void gs_init_sink_online(
    const __nv_bfloat16* __restrict__ sink,
    int q_head_base, int w_h0, int w_hlen, int g, int wk,
    float& m_hi, float& m_lo, float& l_hi, float& l_lo
) {
    m_hi = -1e30f;
    m_lo = -1e30f;
    l_hi = 0.0f;
    l_lo = 0.0f;
    if (sink == nullptr) {
        return;
    }
    if (wk == 0) {
        if (g < w_hlen) {
            m_hi = __bfloat162float(sink[q_head_base + w_h0 + g]) * LOG2E_F;
            l_hi = 1.0f;
        }
        if (g + 8 < w_hlen) {
            m_lo = __bfloat162float(sink[q_head_base + w_h0 + g + 8]) * LOG2E_F;
            l_lo = 1.0f;
        }
    } else {
        if (g < w_hlen) {
            m_hi = __bfloat162float(sink[q_head_base + w_h0 + g]) * LOG2E_F;
        }
        if (g + 8 < w_hlen) {
            m_lo = __bfloat162float(sink[q_head_base + w_h0 + g + 8]) * LOG2E_F;
        }
    }
}

// Unconditional 32-lane quad-max followed by inactive-lane clamp (prevents SM121A deadlock
// whenever G % 16 not in {0, 8}, e.g. G = 4, 6, 12).
__device__ __forceinline__ void gs_quad_max_clamped(
    float& tmax_hi, float& tmax_lo, int g, int w_hlen
) {
    tmax_hi = attn_quad_max_f32(tmax_hi);
    tmax_lo = attn_quad_max_f32(tmax_lo);
    if (g >= w_hlen) {
        tmax_hi = -1e30f;
    }
    if (g + 8 >= w_hlen) {
        tmax_lo = -1e30f;
    }
}

template <int DV_NT>
__device__ __forceinline__ void gs_online_rescale_o(
    float (&o_acc)[4][DV_NT],
    float& m_hi, float& m_lo, float& l_hi, float& l_lo,
    float blk_m_hi, float blk_m_lo
) {
    if (blk_m_hi > m_hi && blk_m_hi > -1e20f) {
        float ah = (m_hi > -1e20f) ? fast_ex2_f32(m_hi - blk_m_hi) : 0.0f;
        l_hi *= ah;
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            o_acc[0][dn] *= ah;
            o_acc[1][dn] *= ah;
        }
        m_hi = blk_m_hi;
    }
    if (blk_m_lo > m_lo && blk_m_lo > -1e20f) {
        float al = (m_lo > -1e20f) ? fast_ex2_f32(m_lo - blk_m_lo) : 0.0f;
        l_lo *= al;
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            o_acc[2][dn] *= al;
            o_acc[3][dn] *= al;
        }
        m_lo = blk_m_lo;
    }
}

__device__ __forceinline__ float gs_softcap_tanh_log2_deriv(
    float arg, float softcap_log2, float& cap_deriv
) {
    float th = fast_tanh_f32(arg);
    cap_deriv = 1.0f - th * th;
    return softcap_log2 * th;
}

// ----------------------------------------------------------------------------
// 3. Alignment-Safe 256-Bit BF16 Load & cp.async Strip-64 Row Gather
// ----------------------------------------------------------------------------

__device__ __forceinline__ u32x8 gs_load_bf16x16(
    const __nv_bfloat16* rp, int c0, int D_in
) {
    if (c0 + 16 <= D_in && ((reinterpret_cast<uintptr_t>(rp) & 31u) == 0u)) {
        return ld_global_256_ef_efl2(rp);
    }
    u32x8 v{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (c0 < D_in) {
        uint16_t tmp[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            tmp[i] = (c0 + i < D_in) ? __bfloat16_as_ushort(rp[i]) : 0u;
        }
        v.x0 = static_cast<uint32_t>(tmp[0])  | (static_cast<uint32_t>(tmp[1])  << 16);
        v.x1 = static_cast<uint32_t>(tmp[2])  | (static_cast<uint32_t>(tmp[3])  << 16);
        v.x2 = static_cast<uint32_t>(tmp[4])  | (static_cast<uint32_t>(tmp[5])  << 16);
        v.x3 = static_cast<uint32_t>(tmp[6])  | (static_cast<uint32_t>(tmp[7])  << 16);
        v.x4 = static_cast<uint32_t>(tmp[8])  | (static_cast<uint32_t>(tmp[9])  << 16);
        v.x5 = static_cast<uint32_t>(tmp[10]) | (static_cast<uint32_t>(tmp[11]) << 16);
        v.x6 = static_cast<uint32_t>(tmp[12]) | (static_cast<uint32_t>(tmp[13]) << 16);
        v.x7 = static_cast<uint32_t>(tmp[14]) | (static_cast<uint32_t>(tmp[15]) << 16);
    }
    return v;
}

// Conflict-free swizzle for transposed BF16 P^T / dS^T [BK x HM] SMEM tiles.
// Eliminates 2-way bank conflicts in swz_idx<32> and swz_idx<16> on STSM.16.MT88 / LDSM.16.
template <int HM, int BK_SWZ>
__device__ __forceinline__ int gs_swz_bf16_pt(int r, int c) {
    if constexpr (HM == 16) {
        return r * 16 + (c ^ (((r >> 2) & 1) << 3));
    } else if constexpr (HM == 32) {
        return r * 32 + (c ^ (((r >> 1) & 3) << 3));
    } else if constexpr (HM == 64) {
        return r * 64 + (c ^ ((r & 7) << 3));
    } else {
        return swz_bf16_strip64(r, c, BK_SWZ);
    }
}

template <int ROWS, int D_PAD, int NTHR, bool FORCE_L2_256B = false>
__device__ __forceinline__ void gs_gather_strip64_async(
    uint8_t* __restrict__ s_dst,
    const uint8_t* __restrict__ g_src,
    const int32_t* __restrict__ sIdx_slot,
    int H_k, int hk, int tid, int D_lim = D_PAD
) {
    constexpr int V16 = D_PAD / 16;
    constexpr int TOT = ROWS * V16;
    auto do_full = [&](int i) {
        int r = i / V16;
        int c = (i - r * V16) * 16;
        int tok = sIdx_slot[r];
        void* dp = s_dst + swz_strip64(r, c, ROWS);
        const void* sp = (tok >= 0) ? (g_src + (static_cast<int64_t>(tok) * H_k + hk) * D_PAD + c) : g_src;
        int sb = (tok >= 0) ? 16 : 0;
        if constexpr (FORCE_L2_256B || D_PAD >= 256) {
            uint64_t pol_el = ptx_createpolicy_l2_evict_last();
            ptx_cp_async_cg_16_l2_256b_hint_pred(dp, sp, sb, pol_el);
        } else {
            ptx_cp_async_cg_16_pred(dp, sp, sb);
        }
    };
    auto do_tail = [&](int i) {
        int r = i / V16;
        int c = (i - r * V16) * 16;
        int tok = sIdx_slot[r];
        void* dp = s_dst + swz_strip64(r, c, ROWS);
        bool ok = (tok >= 0) && (c < D_lim);
        const void* sp = ok ? (g_src + (static_cast<int64_t>(tok) * H_k + hk) * D_PAD + c) : g_src;
        int sb = ok ? 16 : 0;
        if constexpr (FORCE_L2_256B || D_PAD >= 256) {
            uint64_t pol_el = ptx_createpolicy_l2_evict_last();
            ptx_cp_async_cg_16_l2_256b_hint_pred(dp, sp, sb, pol_el);
        } else {
            ptx_cp_async_cg_16_pred(dp, sp, sb);
        }
    };
    if (D_lim >= D_PAD) {
        if constexpr (TOT > ((D_PAD <= 256) ? 6 : 4) * NTHR) {
            #pragma unroll 1
            for (int i = tid; i < TOT; i += NTHR) {
                do_full(i);
            }
        } else {
            #pragma unroll
            for (int i = tid; i < TOT; i += NTHR) {
                do_full(i);
            }
        }
    } else if constexpr (TOT <= 4 * NTHR) {
        #pragma unroll
        for (int i = tid; i < TOT; i += NTHR) {
            do_tail(i);
        }
    } else {
        #pragma unroll 1
        for (int i = tid; i < TOT; i += NTHR) {
            do_tail(i);
        }
    }
}
