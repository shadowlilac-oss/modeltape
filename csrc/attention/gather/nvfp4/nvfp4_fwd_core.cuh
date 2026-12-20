#pragma once
// Core SM121A (Blackwell GB10) Gather-Sparse NVFP4 Forward V3 template.
// Unified across ALL 10 decoupled MLA buckets from (64, 64) to (576, 512),
// HM in {16, 32, 64, 128}, N_WARP_D in {1, 2, 4}, double-buffered 4-lane TID_B=0..3
// OMMA.SF.16864, L2::256B hinted async FP4+SF/FP8 gathers with runtime D_real tail-skip,
// BAR.RED.OR all-masked kb skip, deferred PDL wait past Q prologue, 2-slot CLC, 0 B spills.

#include "attention/gather/nvfp4/nvfp4_gather_common.cuh"

template <int N8>
__device__ __forceinline__ void gs_nv4_fwd_score_block(
    float (&s_acc)[4][N8],
    const int32_t* __restrict__ sIdx_slot,
    const float* __restrict__ sScK_slot,
    float& tmax_hi, float& tmax_lo,
    bool has_softcap, float softcap_log2,
    float q_mul_hi, float q_mul_lo,
    int w_hlen, int lane
) {
    int g = lane >> 2;
    int lt = lane & 3;
    tmax_hi = -1e30f;
    tmax_lo = -1e30f;
    if (!has_softcap) {
        #pragma unroll
        for (int wn = 0; wn < N8; ++wn) {
            int kc0 = wn * 8 + (lt << 1);
            bool v0 = (sIdx_slot[kc0] >= 0);
            bool v1 = (sIdx_slot[kc0 + 1] >= 0);
            float sk0 = sScK_slot[kc0];
            float sk1 = sScK_slot[kc0 + 1];
            float s0 = s_acc[0][wn] * (q_mul_hi * sk0);
            float s1 = s_acc[1][wn] * (q_mul_hi * sk1);
            float s2 = s_acc[2][wn] * (q_mul_lo * sk0);
            float s3 = s_acc[3][wn] * (q_mul_lo * sk1);
            s_acc[0][wn] = (v0 && g < w_hlen)     ? s0 : -1e30f;
            s_acc[1][wn] = (v1 && g < w_hlen)     ? s1 : -1e30f;
            s_acc[2][wn] = (v0 && g + 8 < w_hlen) ? s2 : -1e30f;
            s_acc[3][wn] = (v1 && g + 8 < w_hlen) ? s3 : -1e30f;
            tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
            tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
        }
    } else {
        ptx_bar_warp_sync();
        #pragma unroll
        for (int wn = 0; wn < N8; ++wn) {
            int kc0 = wn * 8 + (lt << 1);
            bool v0 = (sIdx_slot[kc0] >= 0);
            bool v1 = (sIdx_slot[kc0 + 1] >= 0);
            float sk0 = sScK_slot[kc0];
            float sk1 = sScK_slot[kc0 + 1];
            float s0 = softcap_log2 * fast_tanh_f32(s_acc[0][wn] * (q_mul_hi * sk0));
            float s1 = softcap_log2 * fast_tanh_f32(s_acc[1][wn] * (q_mul_hi * sk1));
            float s2 = softcap_log2 * fast_tanh_f32(s_acc[2][wn] * (q_mul_lo * sk0));
            float s3 = softcap_log2 * fast_tanh_f32(s_acc[3][wn] * (q_mul_lo * sk1));
            s_acc[0][wn] = (v0 && g < w_hlen)     ? s0 : -1e30f;
            s_acc[1][wn] = (v1 && g < w_hlen)     ? s1 : -1e30f;
            s_acc[2][wn] = (v0 && g + 8 < w_hlen) ? s2 : -1e30f;
            s_acc[3][wn] = (v1 && g + 8 < w_hlen) ? s3 : -1e30f;
            tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
            tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
        }
    }
    gs_quad_max_clamped(tmax_hi, tmax_lo, g, w_hlen);
}

template <int DV_NT2, int BK, int K32_STEPS>
__device__ __forceinline__ void gs_nv4_fwd_pv_step(
    float (&o_acc)[4][DV_NT2 * 2],
    const float (&s_acc)[4][K32_STEPS * 4],
    const float* __restrict__ sScV_slot,
    uint32_t sV_saddr,
    float& l_hi, float& l_lo,
    float m_hi, float m_lo,
    int dv_w0, int dv_lim, int w_hlen, int lane
) {
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    bool vh = (g < w_hlen && m_hi > -1e20f);
    bool vl = (g + 8 < w_hlen && m_lo > -1e20f);
    #pragma unroll
    for (int k32 = 0; k32 < K32_STEPS; ++k32) {
        float ph[8];
        float pl[8];
        float sh = 0.0f;
        float sl = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int wn = k32 * 4 + j;
            int kc0 = wn * 8 + (lt << 1);
            float sv0 = sScV_slot[kc0];
            float sv1 = sScV_slot[kc0 + 1];
            float p0 = (vh && s_acc[0][wn] > -1e20f) ? fast_ex2_f32(s_acc[0][wn] - m_hi) : 0.0f;
            float p1 = (vh && s_acc[1][wn] > -1e20f) ? fast_ex2_f32(s_acc[1][wn] - m_hi) : 0.0f;
            float p2 = (vl && s_acc[2][wn] > -1e20f) ? fast_ex2_f32(s_acc[2][wn] - m_lo) : 0.0f;
            float p3 = (vl && s_acc[3][wn] > -1e20f) ? fast_ex2_f32(s_acc[3][wn] - m_lo) : 0.0f;
            sh += p0 + p1;
            sl += p2 + p3;
            ph[2 * j]     = p0 * sv0;
            ph[2 * j + 1] = p1 * sv1;
            pl[2 * j]     = p2 * sv0;
            pl[2 * j + 1] = p3 * sv1;
        }
        l_hi += attn_quad_sum_f32(sh);
        l_lo += attn_quad_sum_f32(sl);
        uint32_t pa0, pa1, pa2, pa3, sfp;
        gs_quant_f32_row8_to_fp8_frag(ph, pl, lane, t0, pa0, pa1, pa2, pa3, sfp);
        gs_nv4_qmma_acc_from_fp8_smem<DV_NT2, BK>(
            o_acc, sV_saddr, k32 * 32 + lane, dv_w0, dv_lim, pa0, pa1, pa2, pa3, sfp
        );
    }
}

template <int N8>
__device__ __forceinline__ void gs_nv4_fwd_pt_accum_row(
    const float (&s_acc)[4][N8],
    const int32_t* __restrict__ sIdx_slot,
    const float* __restrict__ sScK_slot,
    float* __restrict__ sPt_row,
    bool has_softcap, float softcap_log2,
    float q_mul_hi, float q_mul_lo,
    float lse_hi, float lse_lo,
    int w_hlen, int lane
) {
    int g = lane >> 2;
    int lt = lane & 3;
    if (!has_softcap) {
        #pragma unroll
        for (int wn = 0; wn < N8; ++wn) {
            int kc0 = wn * 8 + (lt << 1);
            bool v0 = (sIdx_slot[kc0] >= 0);
            bool v1 = (sIdx_slot[kc0 + 1] >= 0);
            float sk0 = sScK_slot[kc0];
            float sk1 = sScK_slot[kc0 + 1];
            float s0 = s_acc[0][wn] * (q_mul_hi * sk0);
            float s1 = s_acc[1][wn] * (q_mul_hi * sk1);
            float s2 = s_acc[2][wn] * (q_mul_lo * sk0);
            float s3 = s_acc[3][wn] * (q_mul_lo * sk1);
            float pe = ((v0 && g < w_hlen && lse_hi > -1e20f)     ? fast_ex2_f32(s0 - lse_hi) : 0.0f)
                     + ((v0 && g + 8 < w_hlen && lse_lo > -1e20f) ? fast_ex2_f32(s2 - lse_lo) : 0.0f);
            float po = ((v1 && g < w_hlen && lse_hi > -1e20f)     ? fast_ex2_f32(s1 - lse_hi) : 0.0f)
                     + ((v1 && g + 8 < w_hlen && lse_lo > -1e20f) ? fast_ex2_f32(s3 - lse_lo) : 0.0f);
            pe = gs_pt_reduce_group8(pe);
            po = gs_pt_reduce_group8(po);
            if (g == 0) {
                sPt_row[kc0]     = pe;
                sPt_row[kc0 + 1] = po;
            }
        }
    } else {
        ptx_bar_warp_sync();
        #pragma unroll
        for (int wn = 0; wn < N8; ++wn) {
            int kc0 = wn * 8 + (lt << 1);
            bool v0 = (sIdx_slot[kc0] >= 0);
            bool v1 = (sIdx_slot[kc0 + 1] >= 0);
            float sk0 = sScK_slot[kc0];
            float sk1 = sScK_slot[kc0 + 1];
            float s0 = softcap_log2 * fast_tanh_f32(s_acc[0][wn] * (q_mul_hi * sk0));
            float s1 = softcap_log2 * fast_tanh_f32(s_acc[1][wn] * (q_mul_hi * sk1));
            float s2 = softcap_log2 * fast_tanh_f32(s_acc[2][wn] * (q_mul_lo * sk0));
            float s3 = softcap_log2 * fast_tanh_f32(s_acc[3][wn] * (q_mul_lo * sk1));
            float pe = ((v0 && g < w_hlen && lse_hi > -1e20f)     ? fast_ex2_f32(s0 - lse_hi) : 0.0f)
                     + ((v0 && g + 8 < w_hlen && lse_lo > -1e20f) ? fast_ex2_f32(s2 - lse_lo) : 0.0f);
            float po = ((v1 && g < w_hlen && lse_hi > -1e20f)     ? fast_ex2_f32(s1 - lse_hi) : 0.0f)
                     + ((v1 && g + 8 < w_hlen && lse_lo > -1e20f) ? fast_ex2_f32(s3 - lse_lo) : 0.0f);
            pe = gs_pt_reduce_group8(pe);
            po = gs_pt_reduce_group8(po);
            if (g == 0) {
                sPt_row[kc0]     = pe;
                sPt_row[kc0 + 1] = po;
            }
        }
    }
}

template <int DK_PAD, int DV_PAD, int BK, int N_WARP_M, int N_WARP_D, int NTHR, int MAX_K64>
__device__ __forceinline__ void gs_nv4_fwd_load_qreg(
    uint32_t (&q_reg)[MAX_K64][4],
    uint32_t (&sfq_reg)[MAX_K64],
    uint8_t* __restrict__ sStage, uint32_t sStage_saddr,
    float* __restrict__ sScQ,
    const __nv_bfloat16* __restrict__ Q_bf16,
    int q_tok, int H_q, int q_head_base, int hm_len, int D_k,
    int wm, int wd, int w_h0, int k64_base, int n_k64, int lane
) {
    constexpr int DK_B  = DK_PAD / 2;
    constexpr int DK_SF = DK_PAD / 16;
    constexpr int PER_WM_B = 16 * (DK_B + DK_SF);
    constexpr int Q_STG_WM = (N_WARP_M >= 4 && 4 * PER_WM_B <= BK * DV_PAD) ? 4
                           : ((N_WARP_M >= 2 && 2 * PER_WM_B <= BK * DV_PAD) ? 2 : 1);
    constexpr int Q_STG_ROWS = Q_STG_WM * 16;
    constexpr int SFQ_OFF = Q_STG_ROWS * DK_B;
    static_assert(SFQ_OFF + Q_STG_ROWS * DK_SF <= BK * DV_PAD, "Q NVFP4+SF stage must fit in sV");

    uint8_t* sSFQ = sStage + SFQ_OFF;
    int a_lr = lane & 15;
    int a_lc = ((lane >> 4) & 1) << 4;
    int g    = lane >> 2;
    int t0   = lane & 1;

    constexpr int N_WAVES = (N_WARP_M + Q_STG_WM - 1) / Q_STG_WM;
    #pragma unroll
    for (int grp = 0; grp < N_WAVES; ++grp) {
        if ((wm / Q_STG_WM) == grp) {
            int loc_h0 = (wm - grp * Q_STG_WM) * 16;
            for (int it = wd; it < 16; it += N_WARP_D) {
                gs_nv4_quant_q_row<DK_PAD, Q_STG_ROWS>(
                    Q_bf16, sStage, sSFQ, sScQ, q_tok, H_q, q_head_base,
                    w_h0 + it, loc_h0 + it, hm_len, D_k, lane
                );
            }
        }
        gs_cta_sync<NTHR>();
        if ((wm / Q_STG_WM) == grp) {
            int loc_h0 = (wm - grp * Q_STG_WM) * 16;
            int sf_qrow = loc_h0 + g + t0 * 8;
            #pragma unroll
            for (int k64 = 0; k64 < MAX_K64; ++k64) {
                if (k64 < n_k64) {
                    int kk = k64_base + k64;
                    ptx_ldmatrix_x4_saddr(
                        q_reg[k64][0], q_reg[k64][1], q_reg[k64][2], q_reg[k64][3],
                        sStage_saddr + gs_nv4_swz32(loc_h0 + a_lr, kk * 32 + a_lc, Q_STG_ROWS)
                    );
                    sfq_reg[k64] = *reinterpret_cast<const uint32_t*>(sSFQ + sf_qrow * DK_SF + kk * 4);
                } else {
                    q_reg[k64][0] = q_reg[k64][1] = q_reg[k64][2] = q_reg[k64][3] = 0u;
                    sfq_reg[k64] = 0u;
                }
            }
        }
        if constexpr (N_WAVES > 1 || N_WARP_D > 1 || N_WARP_M > 1) {
            gs_cta_sync<NTHR>();
        }
    }
}

template <int DK_PAD, int DV_PAD, int BK, int N_WARP_M, int N_WARP_D, int NTHR, int MAX_K64>
__device__ __forceinline__ void gs_nv4_fwd_pt_pass(
    uint8_t* __restrict__ sK, uint32_t sK_saddr,
    uint8_t* __restrict__ sV, uint32_t sV_saddr,
    uint8_t* __restrict__ sSFK,
    float* __restrict__ sRed,
    int32_t* __restrict__ sIdx, float* __restrict__ sScK, float* __restrict__ sScQ,
    const __nv_bfloat16* __restrict__ Q_bf16,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK, const float* __restrict__ K_sc8,
    const int32_t* __restrict__ idx_row, float* __restrict__ p_teacher,
    int num_kb, int T, int H_q, int H_k, int hk, int q_head_base, int hm_len, int D_k, int K_sp,
    int ds_q, int de_q, int causal, int q_tok, int window_size, int min_win,
    int tid, int wm, int wd, int w_h0, int k64_base, int n_k64, int w_hlen, int lane,
    bool has_softcap, float softcap_log2, float q_mul_hi, float q_mul_lo,
    float lse_hi, float lse_lo, bool direct_store
) {
    constexpr int DK_B      = DK_PAD / 2;
    constexpr int DK_SF     = DK_PAD / 16;
    constexpr int K16_PER_W = BK / 16;
    constexpr int N8        = BK / 8;

    uint32_t q_reg[MAX_K64][4];
    uint32_t sfq_reg[MAX_K64];
    gs_nv4_fwd_load_qreg<DK_PAD, DV_PAD, BK, N_WARP_M, N_WARP_D, NTHR, MAX_K64>(
        q_reg, sfq_reg, sV, sV_saddr, sScQ, Q_bf16, q_tok, H_q, q_head_base,
        hm_len, D_k, wm, wd, w_h0, k64_base, n_k64, lane
    );
    float* sPt = reinterpret_cast<float*>(sV);
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();
    bool cur_valid = false;
    if (num_kb > 0) {
        gs_load_idx_and_kscale<BK>(
            sIdx, sScK, idx_row, K_sc8, 0, 0, tid, K_sp, T, H_k, hk,
            ds_q, de_q, causal, q_tok, window_size, min_win
        );
        cur_valid = gs_cta_any<NTHR>((tid < BK) && (sIdx[tid] >= 0));
        if (cur_valid) {
            gs_nv4_gather_fp4_sf_async<BK, DK_B, DK_SF, NTHR>(sK, sSFK, K_fp4, SFK, sIdx, H_k, hk, tid, D_k);
            ptx_cp_async_commit();
            ptx_cp_async_wait_all();
            gs_cta_sync<NTHR>();
        }
    }
    for (int kb = 0; kb < num_kb; ++kb) {
        int cur = kb & 1;
        int nxt = cur ^ 1;
        int k0 = kb * BK;
        if (kb + 1 < num_kb) {
            gs_load_idx_and_kscale<BK>(
                sIdx, sScK, idx_row, K_sc8, nxt, k0 + BK, tid, K_sp, T, H_k, hk,
                ds_q, de_q, causal, q_tok, window_size, min_win
            );
        }
        float s_acc[4][N8] = {{0}};
        if (cur_valid) {
            gs_nv4_omma_tile_dyn<BK, MAX_K64, DK_SF, K16_PER_W>(
                s_acc, q_reg, sfq_reg, sK_saddr, sSFK, 0, k64_base, n_k64, D_k, w_hlen, lane
            );
            if constexpr (N_WARP_D == 2) {
                gs_reduce_wd2_sred<N8, 2, true>(s_acc, sRed, wm, wd, wm + 1, lane);
            } else if constexpr (N_WARP_D == 4) {
                gs_reduce_wd4_sred<N8, 2, true>(s_acc, sRed, wm, wd, wm + 1, lane);
            }
        }
        bool nxt_valid = gs_cta_any<NTHR>((kb + 1 < num_kb) && (tid < BK) && (sIdx[nxt * BK + tid] >= 0));
        if (nxt_valid) {
            gs_nv4_gather_fp4_sf_async<BK, DK_B, DK_SF, NTHR>(sK, sSFK, K_fp4, SFK, sIdx + nxt * BK, H_k, hk, tid, D_k);
            ptx_cp_async_commit();
        }
        if (cur_valid) {
            if (wd == 0) {
                gs_nv4_fwd_pt_accum_row<N8>(
                    s_acc, sIdx + cur * BK, sScK + cur * BK, sPt + wm * BK,
                    has_softcap, softcap_log2, q_mul_hi, q_mul_lo, lse_hi, lse_lo, w_hlen, lane
                );
            }
            gs_cta_sync<NTHR>();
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
        }
        if (kb + 1 < num_kb) {
            if (nxt_valid) {
                ptx_cp_async_wait_all();
            }
            gs_cta_sync<NTHR>();
        }
        cur_valid = nxt_valid;
    }
}

template <int DK_PAD, int DV_PAD, int HM, int BK, int N_WARP_D>
__device__ __forceinline__ void attn_gs_nvfp4_fwd_tile(
    int cur_bid, bool first_tile,
    uint8_t* __restrict__ smem_raw, uint32_t sbase,
    uint8_t* __restrict__ sK, uint8_t* __restrict__ sV,
    float* __restrict__ sRed, uint8_t* __restrict__ sSFK,
    int32_t* __restrict__ sIdx, float* __restrict__ sScV,
    float* __restrict__ sScK, float* __restrict__ sScQ,
    const __nv_bfloat16* __restrict__ Q_bf16,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK, const float* __restrict__ K_sc8,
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
    constexpr int N_WARP_M  = HM / 16;
    constexpr int NWARP     = N_WARP_M * N_WARP_D;
    constexpr int NTHR      = NWARP * 32;
    constexpr int DK_B      = DK_PAD / 2;
    constexpr int DK_SF     = DK_PAD / 16;
    constexpr int DK_K64    = DK_PAD / 64;
    constexpr bool ASYM_320 = (DK_PAD == 320 && N_WARP_D == 2);
    constexpr bool ASYM_576 = (DK_PAD == 576 && N_WARP_D == 4);
    constexpr int MAX_K64   = (ASYM_320 || ASYM_576) ? 3 : (DK_K64 / N_WARP_D);
    constexpr int DV_PER_W  = DV_PAD / N_WARP_D;
    constexpr int DV_NT     = DV_PER_W / 8;
    constexpr int DV_NT2    = DV_NT / 2;
    constexpr int K16_PER_W = BK / 16;
    constexpr int N8        = BK / 8;
    constexpr int K32_STEPS = BK / 32;
    constexpr int OFF_SK    = 0;
    constexpr int OFF_SV    = BK * DK_B;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int lt   = lane & 3;
    int wm   = wid / N_WARP_D;
    int wd   = wid - wm * N_WARP_D;
    int w_h0 = wm * 16;

    GsBlockCoord bc = gs_decode_block_coord<HM>(cur_bid, T, H_q, H_k, causal);
    int w_hlen   = gs_clamp_warp_hlen(bc.hm_len, w_h0);
    int k64_base = (ASYM_320 || ASYM_576) ? ((wd == 0) ? 0 : (3 + (wd - 1) * 2)) : (wd * MAX_K64);
    int n_k64    = (ASYM_320 || ASYM_576) ? ((wd == 0) ? 3 : 2) : MAX_K64;
    int dv_w0    = wd * DV_PER_W;

    int ds_q    = (doc_start != nullptr) ? doc_start[bc.q_tok] : 0;
    int de_q    = (doc_end   != nullptr) ? doc_end[bc.q_tok]   : T;
    int min_win = (window_size > 0) ? (bc.q_tok - window_size + 1) : -1;
    const int32_t* idx_row = gs_idx_row_ptr(indices, idx_has_head, bc.q_tok, H_k, bc.hk, K_sp);
    int num_kb = (K_sp + BK - 1) / BK;
    int q_raw  = causal ? (T - 1 - bc.q_tok) : bc.q_tok;
    bool rev_kb = (((q_raw >> 7) & 1) != 0);
    auto step_k0 = [&](int step) { return (rev_kb ? (num_kb - 1 - step) : step) * BK; };

    float m_hi, m_lo, l_hi, l_lo;
    float o_acc[4][DV_NT];
    float q_mul_hi, q_mul_lo;
    float sm_scale_eff  = sm_scale * GS_NV4_INV_PS2;
    float sm_scale_log2 = sm_scale_eff * LOG2E_F;
    float inv_softcap   = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
    bool  has_softcap   = (softcap > 0.0f);

    {
        uint32_t q_reg[MAX_K64][4];
        uint32_t sfq_reg[MAX_K64];
        if (num_kb > 0) {
            gs_load_idx_slot<BK>(
                sIdx, idx_row, 0, step_k0(0), tid, K_sp, T,
                ds_q, de_q, causal, bc.q_tok, window_size, min_win
            );
        }
        gs_nv4_fwd_load_qreg<DK_PAD, DV_PAD, BK, N_WARP_M, N_WARP_D, NTHR, MAX_K64>(
            q_reg, sfq_reg, sV, sbase + OFF_SV, sScQ, Q_bf16, bc.q_tok, H_q, bc.q_head_base,
            bc.hm_len, D_k, wm, wd, w_h0, k64_base, n_k64, lane
        );
        if (first_tile) {
            ptx_pdl_wait();
        }
        if (num_kb > 0 && tid < BK) {
            int tok = sIdx[tid];
            int64_t kr = (tok >= 0) ? (static_cast<int64_t>(tok) * H_k + bc.hk) : 0;
            sScK[tid] = (tok >= 0) ? K_sc8[kr] : 0.0f;
            sScV[tid] = (tok >= 0) ? V_sc[kr]  : 0.0f;
        }
        bool cur_valid = gs_cta_any<NTHR>((num_kb > 0) && (tid < BK) && (sIdx[tid] >= 0));
        if (cur_valid) {
            gs_nv4_gather_fp4_sf_async<BK, DK_B, DK_SF, NTHR>(sK, sSFK, K_fp4, SFK, sIdx, H_k, bc.hk, tid, D_k);
            ptx_cp_async_commit();
            ptx_cp_async_wait_all();
            gs_cta_sync<NTHR>();
        }

        gs_init_sink_online(sink, bc.q_head_base, w_h0, w_hlen, g, 0, m_hi, m_lo, l_hi, l_lo);
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            o_acc[0][dn] = 0.0f;
            o_acc[1][dn] = 0.0f;
            o_acc[2][dn] = 0.0f;
            o_acc[3][dn] = 0.0f;
        }

        float sc_q_hi = sScQ[w_h0 + g];
        float sc_q_lo = sScQ[w_h0 + g + 8];
        float mul_base = has_softcap ? (sm_scale_eff * inv_softcap) : sm_scale_log2;
        q_mul_hi = sc_q_hi * mul_base;
        q_mul_lo = sc_q_lo * mul_base;

        for (int kb = 0; kb < num_kb; ++kb) {
            int cur = kb & 1;
            int nxt = cur ^ 1;
            if (!cur_valid) {
                bool nxt_valid = false;
                if (kb + 1 < num_kb) {
                    gs_load_idx_and_scales<BK>(
                        sIdx, sScK, sScV, idx_row, K_sc8, V_sc, nxt, step_k0(kb + 1), tid, K_sp, T, H_k, bc.hk,
                        ds_q, de_q, causal, bc.q_tok, window_size, min_win
                    );
                    nxt_valid = gs_cta_any<NTHR>((tid < BK) && (sIdx[nxt * BK + tid] >= 0));
                    if (nxt_valid) {
                        gs_nv4_gather_fp4_sf_async<BK, DK_B, DK_SF, NTHR>(sK, sSFK, K_fp4, SFK, sIdx + nxt * BK, H_k, bc.hk, tid, D_k);
                        ptx_cp_async_commit();
                        ptx_cp_async_wait_all();
                        gs_cta_sync<NTHR>();
                    }
                }
                cur_valid = nxt_valid;
                continue;
            }

            gs_gather_strip64_async<BK, DV_PAD, NTHR, true>(sV, V_fp8, sIdx + cur * BK, H_k, bc.hk, tid, D_v);
            ptx_cp_async_commit();
            if (kb + 1 < num_kb) {
                gs_load_idx_and_scales<BK>(
                    sIdx, sScK, sScV, idx_row, K_sc8, V_sc, nxt, step_k0(kb + 1), tid, K_sp, T, H_k, bc.hk,
                    ds_q, de_q, causal, bc.q_tok, window_size, min_win
                );
            }

            float s_acc[4][N8] = {{0}};
            gs_nv4_omma_tile_dyn<BK, MAX_K64, DK_SF, K16_PER_W>(
                s_acc, q_reg, sfq_reg, sbase + OFF_SK, sSFK, 0, k64_base, n_k64, D_k, w_hlen, lane
            );
            if constexpr (N_WARP_D == 2) {
                gs_reduce_wd2_sred<N8, 2, true>(s_acc, sRed, wm, wd, wm + 1, lane);
            } else if constexpr (N_WARP_D == 4) {
                gs_reduce_wd4_sred<N8, 2, true>(s_acc, sRed, wm, wd, wm + 1, lane);
            }

            float tmax_hi, tmax_lo;
            gs_nv4_fwd_score_block<N8>(
                s_acc, sIdx + cur * BK, sScK + cur * BK, tmax_hi, tmax_lo,
                has_softcap, softcap_log2, q_mul_hi, q_mul_lo, w_hlen, lane
            );
            ptx_cp_async_wait_all();
            bool nxt_valid = gs_cta_any<NTHR>((kb + 1 < num_kb) && (tid < BK) && (sIdx[nxt * BK + tid] >= 0));
            if (nxt_valid) {
                gs_nv4_gather_fp4_sf_async<BK, DK_B, DK_SF, NTHR>(sK, sSFK, K_fp4, SFK, sIdx + nxt * BK, H_k, bc.hk, tid, D_k);
                ptx_cp_async_commit();
            }

            gs_online_rescale_o<DV_NT>(o_acc, m_hi, m_lo, l_hi, l_lo, tmax_hi, tmax_lo);
            bool hi_act = (g < w_hlen)     && (tmax_hi > -1e20f) && (m_hi > -1e20f) && ((tmax_hi - m_hi) >= -18.0f);
            bool lo_act = (g + 8 < w_hlen) && (tmax_lo > -1e20f) && (m_lo > -1e20f) && ((tmax_lo - m_lo) >= -18.0f);
            if (w_hlen > 0 && __any_sync(0xffffffffu, hi_act || lo_act)) {
                gs_nv4_fwd_pv_step<DV_NT2, BK, K32_STEPS>(
                    o_acc, s_acc, sScV + cur * BK, sbase + OFF_SV, l_hi, l_lo, m_hi, m_lo, dv_w0, D_v, w_hlen, lane
                );
            }
            if (kb + 1 < num_kb) {
                if (nxt_valid) {
                    ptx_cp_async_wait_all();
                }
                gs_cta_sync<NTHR>();
            }
            cur_valid = nxt_valid;
        }
    }

    float inv_l_hi = (l_hi > 1e-20f && m_hi > -1e20f) ? attn_rcp_f32(l_hi) : 0.0f;
    float inv_l_lo = (l_lo > 1e-20f && m_lo > -1e20f) ? attn_rcp_f32(l_lo) : 0.0f;
    float lse_hi   = (l_hi > 1e-20f && m_hi > -1e20f) ? (m_hi + attn_lg2_f32(l_hi)) : -1e30f;
    float lse_lo   = (l_lo > 1e-20f && m_lo > -1e20f) ? (m_lo + attn_lg2_f32(l_lo)) : -1e30f;

    gs_cta_sync<NTHR>();
    constexpr int STG_CAP_B  = BK * DK_B + BK * DV_PAD;
    constexpr int PER_WM_O_B = 16 * DV_PAD * 2;
    constexpr int O_STG_WM   = (N_WARP_M >= 4 && 4 * PER_WM_O_B <= STG_CAP_B) ? 4
                             : ((N_WARP_M >= 2 && 2 * PER_WM_O_B <= STG_CAP_B) ? 2 : 1);
    constexpr int O_WAVES    = (N_WARP_M + O_STG_WM - 1) / O_STG_WM;
    static_assert(O_STG_WM * PER_WM_O_B <= STG_CAP_B, "sOut epilogue stage exceeds sK+sV");
    uint16_t* sOut = reinterpret_cast<uint16_t*>(smem_raw);
    #pragma unroll
    for (int grp = 0; grp < O_WAVES; ++grp) {
        if ((wm / O_STG_WM) == grp) {
            int stg_id = (wm - grp * O_STG_WM) * N_WARP_D + wd;
            gs_store_warp_16xD<DV_PER_W, true>(
                O_out, sOut + stg_id * (16 * DV_PER_W), o_acc, inv_l_hi, inv_l_lo,
                bc.q_tok, H_q, bc.q_head_base + w_h0, w_hlen, dv_w0, D_v, lane
            );
        }
        if constexpr (O_WAVES > 1) {
            gs_cta_sync<NTHR>();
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
        gs_cta_sync<NTHR>();
        gs_nv4_fwd_pt_pass<DK_PAD, DV_PAD, BK, N_WARP_M, N_WARP_D, NTHR, MAX_K64>(
            sK, sbase + OFF_SK, sV, sbase + OFF_SV, sSFK, sRed, sIdx, sScK, sScQ,
            Q_bf16, K_fp4, SFK, K_sc8, idx_row, p_teacher,
            num_kb, T, H_q, H_k, bc.hk, bc.q_head_base, bc.hm_len, D_k, K_sp,
            ds_q, de_q, causal, bc.q_tok, window_size, min_win,
            tid, wm, wd, w_h0, k64_base, n_k64, w_hlen, lane,
            has_softcap, softcap_log2, q_mul_hi, q_mul_lo, lse_hi, lse_lo, (H_k == 1 && bc.num_hm == 1)
        );
    }
}

template <int DK_PAD, int DV_PAD, int HM, int BK, int N_WARP_D, bool USE_CLC = true>
__device__ __forceinline__ void attn_gs_nvfp4_fwd_core(
    const __nv_bfloat16* __restrict__ Q_bf16,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK, const float* __restrict__ K_sc8,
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
    constexpr int N_WARP_M = HM / 16;
    constexpr int NWARP    = N_WARP_M * N_WARP_D;
    constexpr int NTHR     = NWARP * 32;
    constexpr int DK_B     = DK_PAD / 2;
    constexpr int DK_SF    = DK_PAD / 16;
    static_assert(BK <= NTHR, "BK must be <= NTHR");
    static_assert(BK == 32 || BK == 64, "BK must be 32 or 64");

    constexpr int OFF_SK   = 0;
    constexpr int OFF_SV   = OFF_SK   + BK * DK_B;
    constexpr int OFF_SRED = OFF_SV   + BK * DV_PAD;
    constexpr int SRED_B   = (N_WARP_D == 1) ? 0 : (NWARP * 1024);
    constexpr int OFF_SSFK = OFF_SRED + SRED_B;
    constexpr int OFF_SIDX = OFF_SSFK + BK * DK_SF;
    constexpr int OFF_SSCV = OFF_SIDX + 2 * BK * 4;
    constexpr int OFF_SSCK = OFF_SSCV + 2 * BK * 4;
    constexpr int OFF_SSCQ = OFF_SSCK + 2 * BK * 4;
    constexpr int OFF_CLC  = (OFF_SSCQ + HM * 4 + 15) & ~15;
    constexpr int TOT_SMEM = OFF_CLC + (USE_CLC ? GS_NV4_CLC_SMEM_B : 0);
    static_assert(TOT_SMEM <= 50176, "Gather NVFP4 Fwd V3 SMEM must stay <= 49 KB");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    uint8_t* sK   = smem_raw + OFF_SK;
    uint8_t* sV   = smem_raw + OFF_SV;
    float*   sRed = reinterpret_cast<float*>(smem_raw + OFF_SRED);
    uint8_t* sSFK = smem_raw + OFF_SSFK;
    int32_t* sIdx = reinterpret_cast<int32_t*>(smem_raw + OFF_SIDX);
    float*   sScV = reinterpret_cast<float*>(smem_raw + OFF_SSCV);
    float*   sScK = reinterpret_cast<float*>(smem_raw + OFF_SSCK);
    float*   sScQ = reinterpret_cast<float*>(smem_raw + OFF_SSCQ);

    int cur_bid = static_cast<int>(blockIdx.x);
    if constexpr (USE_CLC) {
        uint32_t clc_base = sbase + static_cast<uint32_t>(OFF_CLC);
        uint32_t* clc_meta = reinterpret_cast<uint32_t*>(smem_raw + OFF_CLC + 48);
        gs_nv4_clc_init<NTHR>(clc_base, clc_meta, threadIdx.x);
        bool first_tile = true;
        do {
            attn_gs_nvfp4_fwd_tile<DK_PAD, DV_PAD, HM, BK, N_WARP_D>(
                cur_bid, first_tile, smem_raw, sbase, sK, sV, sRed, sSFK, sIdx, sScV, sScK, sScQ,
                Q_bf16, K_fp4, SFK, K_sc8, V_fp8, V_sc, indices, sink, doc_start, doc_end,
                O_out, LSE_log2, p_teacher, T, H_q, H_k, D_k, D_v, K_sp,
                idx_has_head, causal, window_size, sm_scale, softcap
            );
            first_tile = false;
            gs_cta_sync<NTHR>();
            cur_bid = gs_nv4_clc_next<NTHR>(clc_base, clc_meta, threadIdx.x);
        } while (cur_bid >= 0);
    } else {
        attn_gs_nvfp4_fwd_tile<DK_PAD, DV_PAD, HM, BK, N_WARP_D>(
            cur_bid, true, smem_raw, sbase, sK, sV, sRed, sSFK, sIdx, sScV, sScK, sScQ,
            Q_bf16, K_fp4, SFK, K_sc8, V_fp8, V_sc, indices, sink, doc_start, doc_end,
            O_out, LSE_log2, p_teacher, T, H_q, H_k, D_k, D_v, K_sp,
            idx_has_head, causal, window_size, sm_scale, softcap
        );
    }
    ptx_pdl_launch_dependents();
}
