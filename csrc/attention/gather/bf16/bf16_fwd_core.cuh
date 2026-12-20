#pragma once
// Core SM121A (Blackwell GB10) Tensor Core BF16 Gather-Sparse Forward template
// supporting general HM in {16, 32, 64}, BK in {32, 64}, N_WARP_D in {1, 2, 4},
// and general decoupled MLA dims up to (DK_PAD=576, DV_PAD=512).

#include "attention/gather/bf16/bf16_gather_common.cuh"

template <int DK_PAD, int BK, int HM, int DK_PER_W, int N_WARP_D, int N_WARP_K, int NTHR>
__device__ __forceinline__ void gs_bf16_fwd_pt_fallback(
    __nv_bfloat16* __restrict__ sQ,
    __nv_bfloat16* __restrict__ sK,
    float* __restrict__ sRed,
    int32_t* __restrict__ sIdx,
    const __nv_bfloat16* __restrict__ K,
    const int32_t* __restrict__ idx_row,
    float* __restrict__ p_teacher,
    int num_kb, int T, int H_k, int hk, int D_k, int K_sp,
    int ds_q, int de_q, int causal, int q_tok, int window_size, int min_win,
    bool fast_k, int tid, int lane, int wm, int wk, int wd, int dk_w0,
    int w_h0, int w_hlen, float sm_scale, float sm_scale_log2,
    bool has_softcap, float inv_softcap, float softcap_log2,
    float lse_hi, float lse_lo, uint64_t pol_el
) {
    int g = lane >> 2;
    int lt = lane & 3;
    for (int kb = 0; kb < num_kb; ++kb) {
        int k0 = kb * BK;
        gs_load_idx_slot<BK>(sIdx, idx_row, 0, k0, tid, K_sp, T, ds_q, de_q, causal, q_tok, window_size, min_win);
        bool any_v = ptx_bar_cta_red_or_pred((tid < BK) && (sIdx[tid] >= 0));
        if (!any_v) {
            continue;
        }
        gs_bf16_gather_rows_async<BK, DK_PAD, NTHR>(sK, K, sIdx, H_k, hk, D_k, fast_k, tid);
        ptx_cp_async_wait_all();
        __syncthreads();

        float s_acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        gs_bf16_hmma_qk_tile<HM, BK, DK_PER_W, N_WARP_D, N_WARP_K>(
            s_acc, sQ, sK, sRed, w_h0, w_hlen, wm, wk, wd, dk_w0, lane
        );

        if (wd == 0 && w_hlen > 0) {
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                int kc0 = wk * 16 + wn * 8 + (lt << 1);
                bool v0 = (sIdx[kc0] >= 0);
                bool v1 = (sIdx[kc0 + 1] >= 0);
                float s0, s1, s2, s3;
                if (has_softcap) {
                    s0 = softcap_log2 * fast_tanh_f32((s_acc[0][wn] * sm_scale) * inv_softcap);
                    s1 = softcap_log2 * fast_tanh_f32((s_acc[1][wn] * sm_scale) * inv_softcap);
                    s2 = softcap_log2 * fast_tanh_f32((s_acc[2][wn] * sm_scale) * inv_softcap);
                    s3 = softcap_log2 * fast_tanh_f32((s_acc[3][wn] * sm_scale) * inv_softcap);
                } else {
                    s0 = s_acc[0][wn] * sm_scale_log2;
                    s1 = s_acc[1][wn] * sm_scale_log2;
                    s2 = s_acc[2][wn] * sm_scale_log2;
                    s3 = s_acc[3][wn] * sm_scale_log2;
                }
                float pe = ((v0 && g < w_hlen && lse_hi > -1e20f)     ? fast_ex2_f32(s0 - lse_hi) : 0.0f)
                         + ((v0 && g + 8 < w_hlen && lse_lo > -1e20f) ? fast_ex2_f32(s2 - lse_lo) : 0.0f);
                float po = ((v1 && g < w_hlen && lse_hi > -1e20f)     ? fast_ex2_f32(s1 - lse_hi) : 0.0f)
                         + ((v1 && g + 8 < w_hlen && lse_lo > -1e20f) ? fast_ex2_f32(s3 - lse_lo) : 0.0f);
                pe = gs_pt_reduce_group8(pe);
                po = gs_pt_reduce_group8(po);
                if (g == 0) {
                    int gk0 = k0 + kc0;
                    int gk1 = gk0 + 1;
                    if (gk0 < K_sp && pe > 0.0f) {
                        red_global_add_f32_noftz_hint(&p_teacher[static_cast<int64_t>(q_tok) * K_sp + gk0], pe, pol_el);
                    }
                    if (gk1 < K_sp && po > 0.0f) {
                        red_global_add_f32_noftz_hint(&p_teacher[static_cast<int64_t>(q_tok) * K_sp + gk1], po, pol_el);
                    }
                }
            }
        }
        __syncthreads();
    }
}

template <int DK_PAD, int DV_PAD, int HM, int BK, int NTHR, int N_WARP_D>
__device__ __forceinline__ void attn_gs_bf16_fwd_core(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const int32_t* __restrict__ indices,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ LSE_log2,
    float* __restrict__ p_teacher,
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap,
    int cache_pt_flag
) {
    ptx_pragma_mma_throughput();
    constexpr int NWARP    = NTHR / 32;
    constexpr int N_WARP_M = HM / 16;
    constexpr int N_WARP_K = NWARP / (N_WARP_M * N_WARP_D);
    static_assert(N_WARP_K * 16 == BK, "BK must match N_WARP_K * 16");
    constexpr int DK_PER_W = DK_PAD / N_WARP_D;
    constexpr int DV_PER_W = DV_PAD / N_WARP_D;
    constexpr int DV_NT    = DV_PER_W / 8;
    constexpr int SKV_B    = BK * (DK_PAD + DV_PAD) * 2;
    constexpr int EPI_GRP  = ((DV_NT % 4) == 0 && SKV_B >= NWARP * 2048) ? 4 : 2;
    constexpr int DV_STG_W = ((DV_PER_W + 63) / 64) * 64;
    static_assert(NWARP * EPI_GRP * 512 <= SKV_B, "Epilogue reduction scratch exceeds sK+sV");
    static_assert((N_WARP_M * N_WARP_D) * (16 * DV_STG_W * 2) <= SKV_B, "Epilogue staging exceeds sK+sV");

    constexpr int OFF_SQ   = 0;
    constexpr int OFF_SK   = OFF_SQ   + HM * DK_PAD * 2;
    constexpr int OFF_SV   = OFF_SK   + BK * DK_PAD * 2;
    constexpr int OFF_SRED = OFF_SV   + BK * DV_PAD * 2;
    constexpr int SRED_B   = (N_WARP_D == 1) ? 0 : (NWARP * 512);
    constexpr int OFF_SIDX = OFF_SRED + SRED_B;
    constexpr int OFF_SM   = OFF_SIDX + 2 * BK * 4;
    constexpr int OFF_SPT  = OFF_SM   + N_WARP_M * N_WARP_K * 16 * 4;
    static_assert(OFF_SPT <= 99328, "Gather BF16 Fwd base SMEM exceeded 97 KB");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ   = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SQ);
    __nv_bfloat16* sK   = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SK);
    __nv_bfloat16* sV   = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SV);
    float*         sRed = reinterpret_cast<float*>(smem_raw + OFF_SRED);
    int32_t*       sIdx = reinterpret_cast<int32_t*>(smem_raw + OFF_SIDX);
    float*         sM   = reinterpret_cast<float*>(smem_raw + OFF_SM);
    uint16_t*      sSpt = reinterpret_cast<uint16_t*>(smem_raw + OFF_SPT);

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int lt   = lane & 3;
    constexpr int GRP_M = N_WARP_K * N_WARP_D;
    int wm   = wid / GRP_M;
    int remw = wid - wm * GRP_M;
    int wk   = remw / N_WARP_D;
    int wd   = remw - wk * N_WARP_D;

    GsBlockCoord bc = gs_decode_block_coord<HM>(blockIdx.x, T, H_q, H_k, causal);
    int w_h0   = wm * 16;
    int w_hlen = gs_clamp_warp_hlen(bc.hm_len, w_h0);
    bool fast_k = ((D_k & 7) == 0) && ((reinterpret_cast<uintptr_t>(K) & 15u) == 0u);
    bool fast_v = ((D_v & 7) == 0) && ((reinterpret_cast<uintptr_t>(V) & 15u) == 0u);
    int num_kb = (K_sp + BK - 1) / BK;
    bool cache_pt = (p_teacher != nullptr && cache_pt_flag != 0);

    ptx_pdl_wait();

    int ds_q = (doc_start != nullptr) ? doc_start[bc.q_tok] : 0;
    int de_q = (doc_end   != nullptr) ? doc_end[bc.q_tok]   : T;
    int min_win = (window_size > 0) ? (bc.q_tok - window_size + 1) : -1;
    const int32_t* idx_row = gs_idx_row_ptr(indices, idx_has_head, bc.q_tok, H_k, bc.hk, K_sp);

    // Prologue: load sIdx[0] + sQ[HM, DK_PAD] via LDG.256.EF.EFL2 + all-masked check in 1 barrier!
    gs_load_idx_slot<BK>(sIdx, idx_row, 0, 0, tid, K_sp, T, ds_q, de_q, causal, bc.q_tok, window_size, min_win);
    gs_bf16_load_heads_smem<HM, DK_PAD, NTHR>(sQ, Q, bc.q_tok, H_q, bc.q_head_base, bc.hm_len, D_k, tid);
    bool cur_valid = ptx_bar_cta_red_or_pred((num_kb > 0) && (tid < BK) && (sIdx[tid] >= 0));
    if (cur_valid) {
        gs_bf16_gather_rows_async<BK, DK_PAD, NTHR>(sK, K, sIdx, H_k, bc.hk, D_k, fast_k, tid);
        ptx_cp_async_wait_all();
        __syncthreads();
    }

    float m_hi, m_lo, l_hi, l_lo;
    gs_init_sink_online(sink, bc.q_head_base, w_h0, w_hlen, g, wk, m_hi, m_lo, l_hi, l_lo);

    float o_acc[4][DV_NT];
    #pragma unroll
    for (int dn = 0; dn < DV_NT; ++dn) {
        o_acc[0][dn] = 0.0f;
        o_acc[1][dn] = 0.0f;
        o_acc[2][dn] = 0.0f;
        o_acc[3][dn] = 0.0f;
    }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap   = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
    bool  has_softcap   = (softcap > 0.0f);
    int vt_lr = lane & 15;
    int dk_w0 = wd * DK_PER_W;
    int dv_w0 = wd * DV_PER_W;

    for (int kb = 0; kb < num_kb; ++kb) {
        int cur = kb & 1;
        int nxt = cur ^ 1;
        int k0  = kb * BK;

        if (!cur_valid) {
            if (cache_pt && wd == 0 && w_hlen > 0) {
                #pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    int kc0 = wk * 16 + wn * 8 + (lt << 1);
                    gs_pt_cache_f16_pair(sSpt, w_h0, g, w_hlen, k0 + kc0, K_sp, false, false, 0.f, 0.f, 0.f, 0.f);
                }
            }
            bool nxt_valid = false;
            if (kb + 1 < num_kb) {
                gs_load_idx_slot<BK>(
                    sIdx, idx_row, nxt, k0 + BK, tid, K_sp, T, ds_q, de_q, causal, bc.q_tok, window_size, min_win
                );
                nxt_valid = ptx_bar_cta_red_or_pred((tid < BK) && (sIdx[nxt * BK + tid] >= 0));
                if (nxt_valid) {
                    gs_bf16_gather_rows_async<BK, DK_PAD, NTHR>(sK, K, sIdx + nxt * BK, H_k, bc.hk, D_k, fast_k, tid);
                    ptx_cp_async_wait_all();
                    __syncthreads();
                }
            }
            cur_valid = nxt_valid;
            continue;
        }

        // Overlap sV(kb) gather + sIdx[nxt](kb+1) load with Q @ K^T!
        gs_bf16_gather_rows_async<BK, DV_PAD, NTHR>(sV, V, sIdx + cur * BK, H_k, bc.hk, D_v, fast_v, tid);
        if (kb + 1 < num_kb) {
            gs_load_idx_slot<BK>(
                sIdx, idx_row, nxt, k0 + BK, tid, K_sp, T, ds_q, de_q, causal, bc.q_tok, window_size, min_win
            );
        }

        float s_acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        gs_bf16_hmma_qk_tile<HM, BK, DK_PER_W, N_WARP_D, N_WARP_K>(
            s_acc, sQ, sK, sRed, w_h0, w_hlen, wm, wk, wd, dk_w0, lane
        );

        float tmax_hi = -1e30f;
        float tmax_lo = -1e30f;
        if (!has_softcap) {
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                int kc0 = wk * 16 + wn * 8 + (lt << 1);
                bool v0 = (sIdx[cur * BK + kc0] >= 0);
                bool v1 = (sIdx[cur * BK + kc0 + 1] >= 0);
                float s0 = s_acc[0][wn] * sm_scale_log2;
                float s1 = s_acc[1][wn] * sm_scale_log2;
                float s2 = s_acc[2][wn] * sm_scale_log2;
                float s3 = s_acc[3][wn] * sm_scale_log2;
                s_acc[0][wn] = v0 ? s0 : -1e30f;
                s_acc[1][wn] = v1 ? s1 : -1e30f;
                s_acc[2][wn] = v0 ? s2 : -1e30f;
                s_acc[3][wn] = v1 ? s3 : -1e30f;
                tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
                tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
                if (cache_pt && wd == 0) {
                    gs_pt_cache_f16_pair(sSpt, w_h0, g, w_hlen, k0 + kc0, K_sp, v0, v1, s0, s1, s2, s3);
                }
            }
        } else {
            ptx_bar_warp_sync();
            float cap_scale = sm_scale * inv_softcap;
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                int kc0 = wk * 16 + wn * 8 + (lt << 1);
                bool v0 = (sIdx[cur * BK + kc0] >= 0);
                bool v1 = (sIdx[cur * BK + kc0 + 1] >= 0);
                float s0 = softcap_log2 * fast_tanh_f32(s_acc[0][wn] * cap_scale);
                float s1 = softcap_log2 * fast_tanh_f32(s_acc[1][wn] * cap_scale);
                float s2 = softcap_log2 * fast_tanh_f32(s_acc[2][wn] * cap_scale);
                float s3 = softcap_log2 * fast_tanh_f32(s_acc[3][wn] * cap_scale);
                s_acc[0][wn] = v0 ? s0 : -1e30f;
                s_acc[1][wn] = v1 ? s1 : -1e30f;
                s_acc[2][wn] = v0 ? s2 : -1e30f;
                s_acc[3][wn] = v1 ? s3 : -1e30f;
                tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
                tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
                if (cache_pt && wd == 0) {
                    gs_pt_cache_f16_pair(sSpt, w_h0, g, w_hlen, k0 + kc0, K_sp, v0, v1, s0, s1, s2, s3);
                }
            }
        }
        gs_quad_max_clamped(tmax_hi, tmax_lo, g, w_hlen);
        if (lt == 0 && wd == 0) {
            sM[(wm * N_WARP_K + wk) * 16 + g]     = tmax_hi;
            sM[(wm * N_WARP_K + wk) * 16 + g + 8] = tmax_lo;
        }

        // Wait sV(kb) + sync sM + sync sIdx[nxt] + test nxt_valid in ONE hardware barrier!
        ptx_cp_async_wait_all();
        bool nxt_valid = ptx_bar_cta_red_or_pred((kb + 1 < num_kb) && (tid < BK) && (sIdx[nxt * BK + tid] >= 0));

        if (nxt_valid) {
            gs_bf16_gather_rows_async<BK, DK_PAD, NTHR>(sK, K, sIdx + nxt * BK, H_k, bc.hk, D_k, fast_k, tid);
        }

        float blk_m_hi = m_hi;
        float blk_m_lo = m_lo;
        #pragma unroll
        for (int k_w = 0; k_w < N_WARP_K; ++k_w) {
            blk_m_hi = fmaxf(blk_m_hi, sM[(wm * N_WARP_K + k_w) * 16 + g]);
            blk_m_lo = fmaxf(blk_m_lo, sM[(wm * N_WARP_K + k_w) * 16 + g + 8]);
        }
        gs_online_rescale_o<DV_NT>(o_acc, m_hi, m_lo, l_hi, l_lo, blk_m_hi, blk_m_lo);

        bool hi_act = (g < w_hlen)     && (tmax_hi > -1e20f) && (m_hi > -1e20f) && ((tmax_hi - m_hi) >= -24.0f);
        bool lo_act = (g + 8 < w_hlen) && (tmax_lo > -1e20f) && (m_lo > -1e20f) && ((tmax_lo - m_lo) >= -24.0f);
        if (w_hlen > 0 && __any_sync(0xffffffffu, hi_act || lo_act)) {
            bool vh = (g < w_hlen && m_hi > -1e20f);
            bool vl = (g + 8 < w_hlen && m_lo > -1e20f);
            float p0 = (vh && s_acc[0][0] > -1e20f) ? fast_ex2_f32(s_acc[0][0] - m_hi) : 0.0f;
            float p1 = (vh && s_acc[1][0] > -1e20f) ? fast_ex2_f32(s_acc[1][0] - m_hi) : 0.0f;
            float p2 = (vl && s_acc[2][0] > -1e20f) ? fast_ex2_f32(s_acc[2][0] - m_lo) : 0.0f;
            float p3 = (vl && s_acc[3][0] > -1e20f) ? fast_ex2_f32(s_acc[3][0] - m_lo) : 0.0f;
            float p4 = (vh && s_acc[0][1] > -1e20f) ? fast_ex2_f32(s_acc[0][1] - m_hi) : 0.0f;
            float p5 = (vh && s_acc[1][1] > -1e20f) ? fast_ex2_f32(s_acc[1][1] - m_hi) : 0.0f;
            float p6 = (vl && s_acc[2][1] > -1e20f) ? fast_ex2_f32(s_acc[2][1] - m_lo) : 0.0f;
            float p7 = (vl && s_acc[3][1] > -1e20f) ? fast_ex2_f32(s_acc[3][1] - m_lo) : 0.0f;
            l_hi += attn_quad_sum_f32((p0 + p1) + (p4 + p5));
            l_lo += attn_quad_sum_f32((p2 + p3) + (p6 + p7));
            uint32_t pa0 = f32x2_to_bf16x2(p0, p1);
            uint32_t pa1 = f32x2_to_bf16x2(p2, p3);
            uint32_t pa2 = f32x2_to_bf16x2(p4, p5);
            uint32_t pa3 = f32x2_to_bf16x2(p6, p7);

            int v_row = wk * 16 + vt_lr;
            #pragma unroll
            for (int dn = 0; dn < DV_NT; ++dn) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, sV + swz_bf16_strip64(v_row, dv_w0 + dn * 8, BK));
                mma_m16n8k16_bf16(o_acc[0][dn], o_acc[1][dn], o_acc[2][dn], o_acc[3][dn], pa0, pa1, pa2, pa3, b0, b1);
            }
        }
        if (kb + 1 < num_kb) {
            if (nxt_valid) {
                ptx_cp_async_wait_all();
            }
            __syncthreads();
        }
        cur_valid = nxt_valid;
    }

    // Parallel wk epilogue -> STSM.16 + STG.E.NA.EFL2.256 via dead sK+sV (leaves sQ intact for p_teacher!)
    __syncthreads();
    if (lt == 0 && wd == 0) {
        sM[(wm * N_WARP_K + wk) * 16 + g]     = l_hi;
        sM[(wm * N_WARP_K + wk) * 16 + g + 8] = l_lo;
    }
    __syncthreads();
    float l_tot_hi = 0.0f;
    float l_tot_lo = 0.0f;
    #pragma unroll
    for (int k_w = 0; k_w < N_WARP_K; ++k_w) {
        l_tot_hi += sM[(wm * N_WARP_K + k_w) * 16 + g];
        l_tot_lo += sM[(wm * N_WARP_K + k_w) * 16 + g + 8];
    }
    float inv_l_hi = (l_tot_hi > 1e-20f && m_hi > -1e20f) ? attn_rcp_f32(l_tot_hi) : 0.0f;
    float inv_l_lo = (l_tot_lo > 1e-20f && m_lo > -1e20f) ? attn_rcp_f32(l_tot_lo) : 0.0f;
    float lse_hi   = (l_tot_hi > 1e-20f && m_hi > -1e20f) ? (m_hi + attn_lg2_f32(l_tot_hi)) : -1e30f;
    float lse_lo   = (l_tot_lo > 1e-20f && m_lo > -1e20f) ? (m_lo + attn_lg2_f32(l_tot_lo)) : -1e30f;

    if constexpr (N_WARP_K > 1) {
        gs_reduce_acc_splitk_inplace<DV_NT, N_WARP_K, N_WARP_D, EPI_GRP>(
            o_acc, reinterpret_cast<float*>(sK), wid, wm * GRP_M + wd, wk, lane
        );
    }
    if (wk == 0) {
        int stg_id = wm * N_WARP_D + wd;
        uint16_t* sOut = reinterpret_cast<uint16_t*>(sK) + stg_id * (16 * DV_STG_W);
        gs_store_warp_16xD<DV_PER_W, true>(
            O_out, sOut, o_acc, inv_l_hi, inv_l_lo,
            bc.q_tok, H_q, bc.q_head_base + w_h0, w_hlen, dv_w0, D_v, lane
        );
        if (wd == 0 && lt == 0) {
            if (g < w_hlen) {
                st_global_f32_na_ef(&LSE_log2[static_cast<int64_t>(bc.q_tok) * H_q + bc.q_head_base + w_h0 + g], lse_hi);
            }
            if (g + 8 < w_hlen) {
                st_global_f32_na_ef(&LSE_log2[static_cast<int64_t>(bc.q_tok) * H_q + bc.q_head_base + w_h0 + g + 8], lse_lo);
            }
        }
    }

    if (p_teacher != nullptr) {
        if (wk == 0 && wd == 0 && lt == 0) {
            sM[w_h0 + g]     = lse_hi;
            sM[w_h0 + g + 8] = lse_lo;
        }
        __syncthreads();
        bool direct_store = (H_k == 1 && bc.num_hm == 1);
        uint64_t pol_el = ptx_createpolicy_l2_evict_last();
        if (cache_pt) {
            gs_pt_flush_cached<NTHR>(p_teacher, sM, sSpt, bc.q_tok, bc.hm_len, K_sp, tid, direct_store, pol_el);
        } else {
            gs_bf16_fwd_pt_fallback<DK_PAD, BK, HM, DK_PER_W, N_WARP_D, N_WARP_K, NTHR>(
                sQ, sK, sRed, sIdx, K, idx_row, p_teacher,
                num_kb, T, H_k, bc.hk, D_k, K_sp,
                ds_q, de_q, causal, bc.q_tok, window_size, min_win,
                fast_k, tid, lane, wm, wk, wd, dk_w0,
                w_h0, w_hlen, sm_scale, sm_scale_log2,
                has_softcap, inv_softcap, softcap_log2, lse_hi, lse_lo, pol_el
            );
        }
    }
    ptx_pdl_launch_dependents();
}
