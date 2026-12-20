#pragma once
// Core SM121A (Blackwell GB10) High-Occupancy q_reg Gather-Sparse MXFP8 Forward V2 template.
// Unified across ALL 9 decoupled MLA buckets from d64 to (576, 512), HM in {16, 32, 64},
// N_WARP_D in {1, 2, 4}, overlapped sK(0) + Q quant prologue, all-masked kb skip,
// STSM.16 + STG.E.NA.EFL2.256 epilogue, and 0 B spills.

#include "attention/gather/mxfp8/mxfp8_gather_common.cuh"

template <int DK_PAD, int DV_PAD, int BK, int N_WARP_M, int N_WARP_D, int MAX_K32>
__device__ __forceinline__ void gs_mxfp8_fwd_load_qreg(
    uint32_t (&q_reg)[MAX_K32][4],
    uint8_t* __restrict__ sStage, uint32_t sStage_saddr,
    float* __restrict__ sScQ,
    const __nv_bfloat16* __restrict__ Q_bf16,
    int q_tok, int H_q, int q_head_base, int hm_len, int D_k,
    int wm, int wd, int w_h0, int dk_w0, int n_k32, int lane
) {
    int a_lr = lane & 15;
    int a_lc = ((lane >> 4) & 1) << 4;
    constexpr bool TWO_WM_STAGE = (N_WARP_M >= 2) && (32 * DK_PAD <= BK * DV_PAD);
    if constexpr (TWO_WM_STAGE) {
        #pragma unroll
        for (int grp = 0; grp < (N_WARP_M / 2); ++grp) {
            if ((wm >> 1) == grp) {
                int local_h0 = (wm & 1) * 16;
                for (int it = wd; it < 16; it += N_WARP_D) {
                    gs_mxfp8_quant_head_row_to_smem<DK_PAD, 32>(
                        Q_bf16, sStage, sScQ, q_tok, H_q, q_head_base, w_h0 + it, local_h0 + it, hm_len, D_k, lane
                    );
                }
            }
            __syncthreads();
            if ((wm >> 1) == grp) {
                int local_h0 = (wm & 1) * 16;
                #pragma unroll
                for (int dk = 0; dk < MAX_K32; ++dk) {
                    if (dk < n_k32) {
                        ptx_ldmatrix_x4_saddr(
                            q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3],
                            sStage_saddr + swz_strip64(local_h0 + a_lr, dk_w0 + dk * 32 + a_lc, 32)
                        );
                    }
                }
            }
            __syncthreads();
        }
    } else {
        #pragma unroll 1
        for (int m_g = 0; m_g < N_WARP_M; ++m_g) {
            if (wm == m_g) {
                for (int it = wd; it < 16; it += N_WARP_D) {
                    gs_mxfp8_quant_head_row_to_smem<DK_PAD, 16>(
                        Q_bf16, sStage, sScQ, q_tok, H_q, q_head_base, w_h0 + it, it, hm_len, D_k, lane
                    );
                }
            }
            if constexpr (N_WARP_D > 1 || N_WARP_M > 1) {
                __syncthreads();
            } else {
                ptx_bar_warp_sync();
            }
            if (wm == m_g) {
                #pragma unroll
                for (int dk = 0; dk < MAX_K32; ++dk) {
                    if (dk < n_k32) {
                        ptx_ldmatrix_x4_saddr(
                            q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3],
                            sStage_saddr + swz_strip64(a_lr, dk_w0 + dk * 32 + a_lc, 16)
                        );
                    }
                }
            }
            if constexpr (N_WARP_D > 1 || N_WARP_M > 1) {
                __syncthreads();
            } else {
                ptx_bar_warp_sync();
            }
        }
    }
}

template <int DK_PAD, int DV_PAD, int HM, int BK, int N_WARP_M, int N_WARP_D, int NTHR, int MAX_K32>
__device__ __forceinline__ void gs_mxfp8_fwd_qreg_pt_pass(
    uint8_t* __restrict__ sK, uint32_t sK_saddr,
    uint8_t* __restrict__ sV, uint32_t sV_saddr,
    float* __restrict__ sRed,
    int32_t* __restrict__ sIdx, float* __restrict__ sScK, float* __restrict__ sScQ,
    const __nv_bfloat16* __restrict__ Q_bf16,
    const uint8_t* __restrict__ K_fp8, const float* __restrict__ K_sc,
    const int32_t* __restrict__ idx_row, float* __restrict__ p_teacher,
    int num_kb, int T, int H_q, int H_k, int hk, int q_head_base, int hm_len, int D_k, int K_sp,
    int ds_q, int de_q, int causal, int q_tok, int window_size, int min_win,
    int tid, int wm, int wd, int w_h0, int dk_w0, int n_k32, int lane, int w_hlen,
    float sc_q_hi, float sc_q_lo, float sm_scale, float sm_scale_log2,
    bool has_softcap, float inv_softcap, float softcap_log2,
    float lse_hi, float lse_lo, bool direct_store, uint64_t pol_el
) {
    uint32_t q_reg[MAX_K32][4];
    gs_mxfp8_fwd_load_qreg<DK_PAD, DV_PAD, BK, N_WARP_M, N_WARP_D, MAX_K32>(
        q_reg, sV, sV_saddr, sScQ, Q_bf16, q_tok, H_q, q_head_base, hm_len, D_k,
        wm, wd, w_h0, dk_w0, n_k32, lane
    );
    float* sPt = reinterpret_cast<float*>(sV);
    int g = lane >> 2;
    int lt = lane & 3;
    bool cur_valid = false;
    if (num_kb > 0) {
        gs_load_idx_and_kscale<BK>(
            sIdx, sScK, idx_row, K_sc, 0, 0, tid, K_sp, T, H_k, hk,
            ds_q, de_q, causal, q_tok, window_size, min_win
        );
        cur_valid = ptx_bar_cta_red_or_pred((tid < BK) && (sIdx[tid] >= 0));
        if (cur_valid) {
            gs_gather_strip64_async<BK, DK_PAD, NTHR>(sK, K_fp8, sIdx, H_k, hk, tid);
            ptx_cp_async_commit();
            ptx_cp_async_wait_all();
            __syncthreads();
        }
    }
    for (int kb = 0; kb < num_kb; ++kb) {
        int cur = kb & 1;
        int nxt = cur ^ 1;
        int k0  = kb * BK;
        if (kb + 1 < num_kb) {
            gs_load_idx_and_kscale<BK>(
                sIdx, sScK, idx_row, K_sc, nxt, k0 + BK, tid, K_sp, T, H_k, hk,
                ds_q, de_q, causal, q_tok, window_size, min_win
            );
        }
        float s_acc[4][4] = {{0}};
        if (cur_valid) {
            gs_mxfp8_qmma_qreg_sk<BK, MAX_K32>(s_acc, q_reg, sK_saddr, dk_w0, n_k32, w_hlen, lane);
            if constexpr (N_WARP_D == 2) {
                gs_reduce_wd2_sred<4, 2, true>(s_acc, sRed, wm, wd, wm + 1, lane);
            } else if constexpr (N_WARP_D == 4) {
                gs_reduce_wd4_sred<4, 2, true>(s_acc, sRed, wm, wd, wm + 1, lane);
            }
        }
        bool nxt_valid = ptx_bar_cta_red_or_pred((kb + 1 < num_kb) && (tid < BK) && (sIdx[nxt * BK + tid] >= 0));
        if (nxt_valid) {
            gs_gather_strip64_async<BK, DK_PAD, NTHR>(sK, K_fp8, sIdx + nxt * BK, H_k, hk, tid);
            ptx_cp_async_commit();
        }
        if (cur_valid) {
            if (wd == 0) {
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    int kc0 = wn * 8 + (lt << 1);
                    bool v0 = (sIdx[cur * BK + kc0] >= 0);
                    bool v1 = (sIdx[cur * BK + kc0 + 1] >= 0);
                    float sk0 = sScK[cur * BK + kc0];
                    float sk1 = sScK[cur * BK + kc0 + 1];
                    float r0 = s_acc[0][wn] * (sc_q_hi * sk0);
                    float r1 = s_acc[1][wn] * (sc_q_hi * sk1);
                    float r2 = s_acc[2][wn] * (sc_q_lo * sk0);
                    float r3 = s_acc[3][wn] * (sc_q_lo * sk1);
                    float s0, s1, s2, s3;
                    if (has_softcap) {
                        s0 = softcap_log2 * fast_tanh_f32((r0 * sm_scale) * inv_softcap);
                        s1 = softcap_log2 * fast_tanh_f32((r1 * sm_scale) * inv_softcap);
                        s2 = softcap_log2 * fast_tanh_f32((r2 * sm_scale) * inv_softcap);
                        s3 = softcap_log2 * fast_tanh_f32((r3 * sm_scale) * inv_softcap);
                    } else {
                        s0 = r0 * sm_scale_log2;
                        s1 = r1 * sm_scale_log2;
                        s2 = r2 * sm_scale_log2;
                        s3 = r3 * sm_scale_log2;
                    }
                    float pe = ((v0 && g < w_hlen && lse_hi > -1e20f)     ? fast_ex2_f32(s0 - lse_hi) : 0.0f)
                             + ((v0 && g + 8 < w_hlen && lse_lo > -1e20f) ? fast_ex2_f32(s2 - lse_lo) : 0.0f);
                    float po = ((v1 && g < w_hlen && lse_hi > -1e20f)     ? fast_ex2_f32(s1 - lse_hi) : 0.0f)
                             + ((v1 && g + 8 < w_hlen && lse_lo > -1e20f) ? fast_ex2_f32(s3 - lse_lo) : 0.0f);
                    pe = gs_pt_reduce_group8(pe);
                    po = gs_pt_reduce_group8(po);
                    if (g == 0) {
                        sPt[wm * BK + kc0]     = pe;
                        sPt[wm * BK + kc0 + 1] = po;
                    }
                }
            }
            __syncthreads();
            if (tid < BK) {
                int gk = k0 + tid;
                if (gk < K_sp) {
                    float sum_p = 0.0f;
                    #pragma unroll
                    for (int w = 0; w < N_WARP_M; ++w) {
                        sum_p += sPt[w * BK + tid];
                    }
                    gs_pt_emit_sum(p_teacher, q_tok, K_sp, gk, sum_p, direct_store, pol_el);
                }
            }
        } else if (direct_store && tid < BK) {
            int gk = k0 + tid;
            if (gk < K_sp) p_teacher[static_cast<int64_t>(q_tok) * K_sp + gk] = 0.0f;
        }
        if (kb + 1 < num_kb) {
            if (nxt_valid) ptx_cp_async_wait_all();
            __syncthreads();
        }
        cur_valid = nxt_valid;
    }
}

template <int DK_PAD, int DV_PAD, int HM, int N_WARP_D>
__device__ __forceinline__ void attn_gs_mxfp8_fwd_qreg_core(
    const __nv_bfloat16* __restrict__ Q_bf16,
    const uint8_t* __restrict__ K_fp8, const float* __restrict__ K_sc,
    const uint8_t* __restrict__ V_fp8, const float* __restrict__ V_sc,
    const int32_t* __restrict__ indices,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ LSE_log2,
    float* __restrict__ p_teacher,
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BK       = 32;
    constexpr int N_WARP_M = HM / 16;
    constexpr int NWARP    = N_WARP_M * N_WARP_D;
    constexpr int NTHR     = NWARP * 32;
    constexpr bool ASYM_576 = (DK_PAD == 576 && N_WARP_D == 4);
    constexpr int MAX_K32  = ASYM_576 ? 5 : (DK_PAD / (N_WARP_D * 32));
    constexpr int DV_PER_W = DV_PAD / N_WARP_D;
    constexpr int DV_NT    = DV_PER_W / 8;
    constexpr int DV_NT2   = DV_NT / 2;

    constexpr int OFF_SK   = 0;
    constexpr int OFF_SV   = OFF_SK   + BK * DK_PAD;
    constexpr int OFF_SRED = OFF_SV   + BK * DV_PAD;
    constexpr int SRED_B   = (N_WARP_D == 1) ? 0 : (NWARP * 1024);
    constexpr int OFF_SIDX = OFF_SRED + SRED_B;
    constexpr int OFF_SSCK = OFF_SIDX + 2 * BK * 4;
    constexpr int OFF_SSCV = OFF_SSCK + 2 * BK * 4;
    constexpr int OFF_SSCQ = OFF_SSCV + 2 * BK * 4;
    constexpr int TOT_SMEM = OFF_SSCQ + HM * 4;
    static_assert(TOT_SMEM <= 50176, "Gather MXFP8 Fwd V2 SMEM exceeded 49 KB (2 CTAs/SM)");
    static_assert(16 * DK_PAD <= BK * DV_PAD, "16 rows of Q FP8 must fit in sV staging");
    static_assert(DV_PAD <= DK_PAD, "Epilogue assumes DV_PAD <= DK_PAD");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    uint8_t* sK   = smem_raw + OFF_SK;
    uint8_t* sV   = smem_raw + OFF_SV;
    float*   sRed = reinterpret_cast<float*>(smem_raw + OFF_SRED);
    int32_t* sIdx = reinterpret_cast<int32_t*>(smem_raw + OFF_SIDX);
    float*   sScK = reinterpret_cast<float*>(smem_raw + OFF_SSCK);
    float*   sScV = reinterpret_cast<float*>(smem_raw + OFF_SSCV);
    float*   sScQ = reinterpret_cast<float*>(smem_raw + OFF_SSCQ);

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int lt   = lane & 3;
    int wm   = wid / N_WARP_D;
    int wd   = wid - wm * N_WARP_D;
    int w_h0 = wm * 16;

    GsBlockCoord bc = gs_decode_block_coord<HM>(blockIdx.x, T, H_q, H_k, causal);
    int w_hlen = gs_clamp_warp_hlen(bc.hm_len, w_h0);
    int num_kb = (K_sp + BK - 1) / BK;
    int dk_w0  = ASYM_576 ? ((wd < 2) ? (wd * 160) : (320 + (wd - 2) * 128)) : (wd * (DK_PAD / N_WARP_D));
    int n_k32  = ASYM_576 ? ((wd < 2) ? 5 : 4) : (DK_PAD / (N_WARP_D * 32));
    int dv_w0  = wd * DV_PER_W;

    ptx_pdl_wait();

    int ds_q = (doc_start != nullptr) ? doc_start[bc.q_tok] : 0;
    int de_q = (doc_end   != nullptr) ? doc_end[bc.q_tok]   : T;
    int min_win = (window_size > 0) ? (bc.q_tok - window_size + 1) : -1;
    const int32_t* idx_row = gs_idx_row_ptr(indices, idx_has_head, bc.q_tok, H_k, bc.hk, K_sp);

    if (num_kb > 0) {
        gs_load_idx_and_scales<BK>(
            sIdx, sScK, sScV, idx_row, K_sc, V_sc, 0, 0, tid, K_sp, T, H_k, bc.hk,
            ds_q, de_q, causal, bc.q_tok, window_size, min_win
        );
    }
    bool cur_valid = ptx_bar_cta_red_or_pred((num_kb > 0) && (tid < BK) && (sIdx[tid] >= 0));
    if (cur_valid) {
        gs_gather_strip64_async<BK, DK_PAD, NTHR>(sK, K_fp8, sIdx, H_k, bc.hk, tid);
        ptx_cp_async_commit();
    }

    float m_hi, m_lo, l_hi, l_lo;
    float o_acc[4][DV_NT];
    float sc_q_hi, sc_q_lo;
    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap   = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
    bool  has_softcap   = (softcap > 0.0f);

    {
        uint32_t q_reg[MAX_K32][4];
        gs_mxfp8_fwd_load_qreg<DK_PAD, DV_PAD, BK, N_WARP_M, N_WARP_D, MAX_K32>(
            q_reg, sV, sbase + OFF_SV, sScQ, Q_bf16, bc.q_tok, H_q, bc.q_head_base, bc.hm_len, D_k,
            wm, wd, w_h0, dk_w0, n_k32, lane
        );
        if (cur_valid) {
            ptx_cp_async_wait_all();
            __syncthreads();
        }
        sc_q_hi = sScQ[w_h0 + g];
        sc_q_lo = sScQ[w_h0 + g + 8];
        float sc_q_hi_log2 = sc_q_hi * sm_scale_log2;
        float sc_q_lo_log2 = sc_q_lo * sm_scale_log2;
        gs_init_sink_online(sink, bc.q_head_base, w_h0, w_hlen, g, 0, m_hi, m_lo, l_hi, l_lo);
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            o_acc[0][dn] = 0.0f;
            o_acc[1][dn] = 0.0f;
            o_acc[2][dn] = 0.0f;
            o_acc[3][dn] = 0.0f;
        }

        for (int kb = 0; kb < num_kb; ++kb) {
            int cur = kb & 1;
            int nxt = cur ^ 1;
            if (cur_valid) {
                gs_gather_strip64_async<BK, DV_PAD, NTHR>(sV, V_fp8, sIdx + cur * BK, H_k, bc.hk, tid);
                ptx_cp_async_commit();
            }
            if (kb + 1 < num_kb) {
                gs_load_idx_and_scales<BK>(
                    sIdx, sScK, sScV, idx_row, K_sc, V_sc, nxt, (kb + 1) * BK, tid, K_sp, T, H_k, bc.hk,
                    ds_q, de_q, causal, bc.q_tok, window_size, min_win
                );
            }
            float s_acc[4][4] = {{0}};
            float tmax_hi = -1e30f;
            float tmax_lo = -1e30f;
            if (cur_valid) {
                gs_mxfp8_qmma_qreg_sk<BK, MAX_K32>(s_acc, q_reg, sbase + OFF_SK, dk_w0, n_k32, w_hlen, lane);
                if constexpr (N_WARP_D == 2) {
                    gs_reduce_wd2_sred<4, 2, true>(s_acc, sRed, wm, wd, wm + 1, lane);
                } else if constexpr (N_WARP_D == 4) {
                    gs_reduce_wd4_sred<4, 2, true>(s_acc, sRed, wm, wd, wm + 1, lane);
                }
                if (!has_softcap) {
                    #pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        int kc0 = wn * 8 + (lt << 1);
                        bool v0 = (sIdx[cur * BK + kc0] >= 0);
                        bool v1 = (sIdx[cur * BK + kc0 + 1] >= 0);
                        float sk0 = sScK[cur * BK + kc0];
                        float sk1 = sScK[cur * BK + kc0 + 1];
                        float s0 = s_acc[0][wn] * (sc_q_hi_log2 * sk0);
                        float s1 = s_acc[1][wn] * (sc_q_hi_log2 * sk1);
                        float s2 = s_acc[2][wn] * (sc_q_lo_log2 * sk0);
                        float s3 = s_acc[3][wn] * (sc_q_lo_log2 * sk1);
                        s_acc[0][wn] = (v0 && g < w_hlen)     ? s0 : -1e30f;
                        s_acc[1][wn] = (v1 && g < w_hlen)     ? s1 : -1e30f;
                        s_acc[2][wn] = (v0 && g + 8 < w_hlen) ? s2 : -1e30f;
                        s_acc[3][wn] = (v1 && g + 8 < w_hlen) ? s3 : -1e30f;
                        tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
                        tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
                    }
                } else {
                    ptx_bar_warp_sync();
                    float sc_q_hi_cap = sc_q_hi * (sm_scale * inv_softcap);
                    float sc_q_lo_cap = sc_q_lo * (sm_scale * inv_softcap);
                    #pragma unroll
                    for (int wn = 0; wn < 4; ++wn) {
                        int kc0 = wn * 8 + (lt << 1);
                        bool v0 = (sIdx[cur * BK + kc0] >= 0);
                        bool v1 = (sIdx[cur * BK + kc0 + 1] >= 0);
                        float sk0 = sScK[cur * BK + kc0];
                        float sk1 = sScK[cur * BK + kc0 + 1];
                        float s0 = softcap_log2 * fast_tanh_f32(s_acc[0][wn] * (sc_q_hi_cap * sk0));
                        float s1 = softcap_log2 * fast_tanh_f32(s_acc[1][wn] * (sc_q_hi_cap * sk1));
                        float s2 = softcap_log2 * fast_tanh_f32(s_acc[2][wn] * (sc_q_lo_cap * sk0));
                        float s3 = softcap_log2 * fast_tanh_f32(s_acc[3][wn] * (sc_q_lo_cap * sk1));
                        s_acc[0][wn] = (v0 && g < w_hlen)     ? s0 : -1e30f;
                        s_acc[1][wn] = (v1 && g < w_hlen)     ? s1 : -1e30f;
                        s_acc[2][wn] = (v0 && g + 8 < w_hlen) ? s2 : -1e30f;
                        s_acc[3][wn] = (v1 && g + 8 < w_hlen) ? s3 : -1e30f;
                        tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
                        tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
                    }
                }
                gs_quad_max_clamped(tmax_hi, tmax_lo, g, w_hlen);
                ptx_cp_async_wait_all();
            }
            bool nxt_valid = ptx_bar_cta_red_or_pred((kb + 1 < num_kb) && (tid < BK) && (sIdx[nxt * BK + tid] >= 0));
            if (nxt_valid) {
                gs_gather_strip64_async<BK, DK_PAD, NTHR>(sK, K_fp8, sIdx + nxt * BK, H_k, bc.hk, tid);
                ptx_cp_async_commit();
            }
            if (cur_valid) {
                gs_online_rescale_o<DV_NT>(o_acc, m_hi, m_lo, l_hi, l_lo, tmax_hi, tmax_lo);
                bool hi_act = (g < w_hlen)     && (tmax_hi > -1e20f) && (m_hi > -1e20f) && ((tmax_hi - m_hi) >= -18.0f);
                bool lo_act = (g + 8 < w_hlen) && (tmax_lo > -1e20f) && (m_lo > -1e20f) && ((tmax_lo - m_lo) >= -18.0f);
                if (w_hlen > 0 && __any_sync(0xffffffffu, hi_act || lo_act)) {
                    gs_mxfp8_fwd_pv_step<DV_NT2, BK>(
                        o_acc, s_acc, sScV + cur * BK, sbase + OFF_SV, l_hi, l_lo, m_hi, m_lo, 0, dv_w0, w_hlen, lane
                    );
                }
            }
            if (kb + 1 < num_kb) {
                if (nxt_valid) ptx_cp_async_wait_all();
                __syncthreads();
            }
            cur_valid = nxt_valid;
        }
    }

    float inv_l_hi = (l_hi > 1e-20f && m_hi > -1e20f) ? attn_rcp_f32(l_hi) : 0.0f;
    float inv_l_lo = (l_lo > 1e-20f && m_lo > -1e20f) ? attn_rcp_f32(l_lo) : 0.0f;
    float lse_hi   = (l_hi > 1e-20f && m_hi > -1e20f) ? (m_hi + attn_lg2_f32(l_hi)) : -1e30f;
    float lse_lo   = (l_lo > 1e-20f && m_lo > -1e20f) ? (m_lo + attn_lg2_f32(l_lo)) : -1e30f;

    __syncthreads();
    uint16_t* sOut = reinterpret_cast<uint16_t*>(sK);
    constexpr int WM_WAVES = (N_WARP_M + 1) / 2;
    #pragma unroll
    for (int grp = 0; grp < WM_WAVES; ++grp) {
        if ((wm >> 1) == grp) {
            int stg_id = (wm & 1) * N_WARP_D + wd;
            gs_store_warp_16xD<DV_PER_W, true>(
                O_out, sOut + stg_id * (16 * DV_PER_W), o_acc, inv_l_hi, inv_l_lo,
                bc.q_tok, H_q, bc.q_head_base + w_h0, w_hlen, dv_w0, D_v, lane
            );
        }
        if constexpr (WM_WAVES > 1) {
            __syncthreads();
        }
    }
    if (wd == 0 && lt == 0) {
        if (g < w_hlen) {
            st_global_f32_na_ef(&LSE_log2[static_cast<int64_t>(bc.q_tok) * H_q + bc.q_head_base + w_h0 + g], lse_hi);
        }
        if (g + 8 < w_hlen) {
            st_global_f32_na_ef(&LSE_log2[static_cast<int64_t>(bc.q_tok) * H_q + bc.q_head_base + w_h0 + g + 8], lse_lo);
        }
    }

    if (p_teacher != nullptr) {
        __syncthreads();
        gs_mxfp8_fwd_qreg_pt_pass<DK_PAD, DV_PAD, HM, BK, N_WARP_M, N_WARP_D, NTHR, MAX_K32>(
            sK, sbase + OFF_SK, sV, sbase + OFF_SV, sRed, sIdx, sScK, sScQ,
            Q_bf16, K_fp8, K_sc, idx_row, p_teacher,
            num_kb, T, H_q, H_k, bc.hk, bc.q_head_base, bc.hm_len, D_k, K_sp,
            ds_q, de_q, causal, bc.q_tok, window_size, min_win,
            tid, wm, wd, w_h0, dk_w0, n_k32, lane, w_hlen, sc_q_hi, sc_q_lo, sm_scale, sm_scale_log2,
            has_softcap, inv_softcap, softcap_log2, lse_hi, lse_lo,
            (H_k == 1 && bc.num_hm == 1), ptx_createpolicy_l2_evict_last()
        );
    }
    ptx_pdl_launch_dependents();
}
