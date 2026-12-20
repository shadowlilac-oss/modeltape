#pragma once
// Core SM121A (Blackwell GB10) Tensor Core BF16 Gather-Sparse Backward template
// with fused Delta + d_sink prologue, serpentine kb traversal, conflict-free sPT/sdST,
// bank-free 144B/112B/80B pipelined UBLKRED.G.S.ADD.BF16 direct into dK_out/dV_out,
// STSM.16 + STG.E.NA.EFL2.256 dQ epilogue, and general decoupled MLA <= (576, 512).

#include "attention/gather/bf16/bf16_gather_common.cuh"

template <int HM, int BK, int TILE_C, int ROW_STRIDE_E>
__device__ __forceinline__ void gs_bf16_bwd_dkv_tile(
    const uint32_t (&a_reg)[HM / 16][4],
    const __nv_bfloat16* __restrict__ sB,
    uint16_t* __restrict__ sOut_w, uint32_t sOut_w_saddr,
    __nv_bfloat16* __restrict__ out_base, const int32_t* __restrict__ sIdx_base,
    int H_k, int hk, int D_real, int hm_len, int col_blk, uint64_t pol_el, int lane
) {
    constexpr int N_H16 = HM / 16;
    constexpr int NT = TILE_C / 8;
    int kt_lr = lane & 15;
    float t_acc[4][NT];
    #pragma unroll
    for (int dn = 0; dn < NT; ++dn) {
        t_acc[0][dn] = 0.0f;
        t_acc[1][dn] = 0.0f;
        t_acc[2][dn] = 0.0f;
        t_acc[3][dn] = 0.0f;
    }
    #pragma unroll
    for (int h16 = 0; h16 < N_H16; ++h16) {
        if (h16 * 16 < hm_len) {
            #pragma unroll
            for (int dn = 0; dn < NT; ++dn) {
                uint32_t b0, b1;
                ldmatrix_x2_trans(b0, b1, sB + swz_bf16_strip64(h16 * 16 + kt_lr, col_blk + dn * 8, HM));
                mma_m16n8k16_bf16(
                    t_acc[0][dn], t_acc[1][dn], t_acc[2][dn], t_acc[3][dn],
                    a_reg[h16][0], a_reg[h16][1], a_reg[h16][2], a_reg[h16][3], b0, b1
                );
            }
        }
    }
    gs_scatter_bf16_16xN<TILE_C, ROW_STRIDE_E, true, 0>(
        t_acc, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, col_blk, pol_el, lane
    );
}

template <int HM, int BK, int COLS_W>
__device__ __forceinline__ void gs_bf16_bwd_dkv_mat(
    const __nv_bfloat16* __restrict__ sA_mat,
    const __nv_bfloat16* __restrict__ sB,
    uint16_t* __restrict__ sOut_w, uint32_t sOut_w_saddr,
    __nv_bfloat16* __restrict__ out_base, const int32_t* __restrict__ sIdx_base,
    int H_k, int hk, int D_real, int hm_len, int kw, int dw, uint64_t pol_el, int lane
) {
    constexpr int N_H16 = HM / 16;
    int a_lr = lane & 15;
    int a_lc = ((lane >> 4) & 1) * 8;
    int ka_r = kw * 16 + a_lr;

    uint32_t a_reg[N_H16][4];
    #pragma unroll
    for (int h16 = 0; h16 < N_H16; ++h16) {
        if (h16 * 16 < hm_len) {
            ldmatrix_x4(
                a_reg[h16][0], a_reg[h16][1], a_reg[h16][2], a_reg[h16][3],
                sA_mat + gs_swz_bf16_pt<HM, BK>(ka_r, h16 * 16 + a_lc)
            );
        }
    }

    int c0 = dw * COLS_W;
    if constexpr ((COLS_W % 64) == 0) {
        #pragma unroll 1
        for (int cb = 0; cb < COLS_W; cb += 64) {
            int col_blk = c0 + cb;
            if (col_blk >= D_real) return;
            gs_bf16_bwd_dkv_tile<HM, BK, 64, 72>(
                a_reg, sB, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, hm_len, col_blk, pol_el, lane
            );
        }
    } else if constexpr ((COLS_W % 48) == 0) {
        #pragma unroll 1
        for (int cb = 0; cb < COLS_W; cb += 48) {
            int col_blk = c0 + cb;
            if (col_blk >= D_real) return;
            gs_bf16_bwd_dkv_tile<HM, BK, 48, 56>(
                a_reg, sB, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, hm_len, col_blk, pol_el, lane
            );
        }
    } else if constexpr (COLS_W == 80) {
        if (c0 < D_real) {
            gs_bf16_bwd_dkv_tile<HM, BK, 48, 56>(
                a_reg, sB, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, hm_len, c0, pol_el, lane
            );
        }
        if (c0 + 48 < D_real) {
            gs_bf16_bwd_dkv_tile<HM, BK, 32, 40>(
                a_reg, sB, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, hm_len, c0 + 48, pol_el, lane
            );
        }
    } else if constexpr (COLS_W == 32) {
        if (c0 < D_real) {
            gs_bf16_bwd_dkv_tile<HM, BK, 32, 40>(
                a_reg, sB, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, hm_len, c0, pol_el, lane
            );
        }
    } else {
        static_assert(COLS_W == 16, "Unsupported COLS_W in gs_bf16_bwd_dkv_mat");
        if (c0 < D_real) {
            gs_bf16_bwd_dkv_tile<HM, BK, 16, 24>(
                a_reg, sB, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, hm_len, c0, pol_el, lane
            );
        }
    }
}

template <int DK_PAD, int DV_PAD, int HM, int BK, int NTHR, int N_WARP_D>
__device__ __forceinline__ void attn_gs_bf16_bwd_core(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const int32_t* __restrict__ indices,
    const float* __restrict__ LSE_log2,
    const __nv_bfloat16* __restrict__ O_fwd,
    const __nv_bfloat16* __restrict__ sink,
    float* __restrict__ d_sink_f32,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    __nv_bfloat16* __restrict__ dK_out,
    __nv_bfloat16* __restrict__ dV_out,
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int NWARP     = NTHR / 32;
    constexpr int N_WARP_M  = HM / 16;
    constexpr int N_WARP_K  = NWARP / (N_WARP_M * N_WARP_D);
    static_assert(N_WARP_K * 16 == BK, "BK must match N_WARP_K * 16");
    constexpr int DK_PER_W  = DK_PAD / N_WARP_D;
    constexpr int DV_PER_W  = DV_PAD / N_WARP_D;
    constexpr int DQ_NT     = DK_PER_W / 8;

    constexpr int DKV_KW    = BK / 16;
    constexpr int DKV_DW    = NWARP / DKV_KW;
    static_assert(DKV_KW * DKV_DW == NWARP, "dK/dV warp partition mismatch");
    constexpr int DK_COLS_W = DK_PAD / DKV_DW;
    constexpr int DV_COLS_W = DV_PAD / DKV_DW;
    constexpr int MAX_CW    = (DK_COLS_W > DV_COLS_W) ? DK_COLS_W : DV_COLS_W;
    constexpr int SOUT_W_B  = (MAX_CW >= 64 && ((DK_COLS_W % 64) == 0 || (DV_COLS_W % 64) == 0))
        ? 2304 : ((MAX_CW >= 48) ? 1792 : ((MAX_CW >= 32) ? 1280 : 768));
    constexpr int SV_BYTES  = BK * DV_PAD * 2;
    constexpr int SV_OR_OUT = (SV_BYTES > NWARP * SOUT_W_B) ? SV_BYTES : (NWARP * SOUT_W_B);

    constexpr int OFF_SQ   = 0;
    constexpr int OFF_SDO  = OFF_SQ   + HM * DK_PAD * 2;
    constexpr int OFF_SK   = OFF_SDO  + HM * DV_PAD * 2;
    constexpr int OFF_SV   = OFF_SK   + BK * DK_PAD * 2;
    constexpr int OFF_SPT  = OFF_SV   + SV_OR_OUT;
    constexpr int OFF_SDST = OFF_SPT  + BK * HM * 2;
    constexpr int OFF_SRED = OFF_SDST + BK * HM * 2;
    constexpr int SRED_B   = (N_WARP_D == 1) ? 0 : (NWARP * 512);
    constexpr int OFF_SIDX = OFF_SRED + SRED_B;
    constexpr int OFF_SL   = OFF_SIDX + 2 * BK * 4;
    constexpr int OFF_SD   = OFF_SL   + HM * 4;
    constexpr int TOT_SMEM = OFF_SD   + HM * 4;
    static_assert(TOT_SMEM <= 101376, "Gather BF16 Bwd SMEM exceeded 99 KB");
    constexpr int DK_STG_W = ((DK_PER_W + 63) / 64) * 64;
    static_assert((N_WARP_M * N_WARP_D) * (16 * DK_STG_W * 2) <= TOT_SMEM, "dQ staging exceeds TOT_SMEM");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    __nv_bfloat16* sQ   = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SQ);
    __nv_bfloat16* sdO  = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SDO);
    __nv_bfloat16* sK   = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SK);
    __nv_bfloat16* sV   = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SV);
    __nv_bfloat16* sPT  = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SPT);
    __nv_bfloat16* sdST = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SDST);
    float*         sRed = reinterpret_cast<float*>(smem_raw + OFF_SRED);
    int32_t*       sIdx = reinterpret_cast<int32_t*>(smem_raw + OFF_SIDX);
    float*         sL   = reinterpret_cast<float*>(smem_raw + OFF_SL);
    float*         sD   = reinterpret_cast<float*>(smem_raw + OFF_SD);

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
    int kw   = wid / DKV_DW;
    int dw   = wid - kw * DKV_DW;

    GsBlockCoord bc = gs_decode_block_coord<HM>(blockIdx.x, T, H_q, H_k, causal);
    int w_h0   = wm * 16;
    int w_hlen = gs_clamp_warp_hlen(bc.hm_len, w_h0);
    bool fast_k = ((D_k & 7) == 0) && ((reinterpret_cast<uintptr_t>(K) & 15u) == 0u);
    bool fast_v = ((D_v & 7) == 0) && ((reinterpret_cast<uintptr_t>(V) & 15u) == 0u);
    int num_kb = (K_sp + BK - 1) / BK;
    int q_raw  = causal ? (T - 1 - bc.q_tok) : bc.q_tok;
    bool rev_kb = (((q_raw >> 7) & 1) != 0);
    auto step_k0 = [&](int step) { return (rev_kb ? (num_kb - 1 - step) : step) * BK; };

    ptx_pdl_wait();

    int ds_q = (doc_start != nullptr) ? doc_start[bc.q_tok] : 0;
    int de_q = (doc_end   != nullptr) ? doc_end[bc.q_tok]   : T;
    int min_win = (window_size > 0) ? (bc.q_tok - window_size + 1) : -1;
    const int32_t* idx_row = gs_idx_row_ptr(indices, idx_has_head, bc.q_tok, H_k, bc.hk, K_sp);

    // Prologue: sIdx[0], sQ (LDG.256.EF.EFL2), fused sdO + Delta + LSE + d_sink!
    if (num_kb > 0) {
        gs_load_idx_slot<BK>(sIdx, idx_row, 0, step_k0(0), tid, K_sp, T, ds_q, de_q, causal, bc.q_tok, window_size, min_win);
    }
    gs_bf16_load_heads_smem<HM, DK_PAD, NTHR>(sQ, Q, bc.q_tok, H_q, bc.q_head_base, bc.hm_len, D_k, tid);
    gs_bf16_load_do_delta_dsink<HM, DV_PAD, NWARP>(
        dO, O_fwd, LSE_log2, sink, d_sink_f32, sdO, sL, sD,
        bc.q_tok, H_q, bc.q_head_base, bc.hm_len, D_v, wid, lane
    );
    bool cur_valid = ptx_bar_cta_red_or_pred((num_kb > 0) && (tid < BK) && (sIdx[tid] >= 0));
    if (cur_valid) {
        gs_bf16_gather_rows_async<BK, DK_PAD, NTHR>(sK, K, sIdx, H_k, bc.hk, D_k, fast_k, tid);
        ptx_cp_async_wait_all();
        __syncthreads();
    }

    float L_hi = sL[w_h0 + g];
    float L_lo = sL[w_h0 + g + 8];
    float D_hi = sD[w_h0 + g];
    float D_lo = sD[w_h0 + g + 8];
    float dq_acc[4][DQ_NT];
    #pragma unroll
    for (int dn = 0; dn < DQ_NT; ++dn) {
        dq_acc[0][dn] = 0.0f;
        dq_acc[1][dn] = 0.0f;
        dq_acc[2][dn] = 0.0f;
        dq_acc[3][dn] = 0.0f;
    }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap   = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
    bool  has_softcap   = (softcap > 0.0f);

    int kt_lr = lane & 15;
    int st_r = wk * 16 + (lane & 7) + ((lane >> 4) & 1) * 8;
    int st_c = w_h0 + ((lane >> 3) & 1) * 8;
    uint32_t st_pt_saddr  = sbase + OFF_SPT  + static_cast<uint32_t>(gs_swz_bf16_pt<HM, BK>(st_r, st_c) * 2);
    uint32_t st_dst_saddr = sbase + OFF_SDST + static_cast<uint32_t>(gs_swz_bf16_pt<HM, BK>(st_r, st_c) * 2);
    int dk_w0 = wd * DK_PER_W;
    int dv_w0 = wd * DV_PER_W;
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();
    uint16_t* sOut_w = reinterpret_cast<uint16_t*>(smem_raw + OFF_SV) + wid * (SOUT_W_B / 2);
    uint32_t sOut_w_saddr = sbase + OFF_SV + static_cast<uint32_t>(wid * SOUT_W_B);

    for (int kb = 0; kb < num_kb; ++kb) {
        int cur = kb & 1;
        int nxt = cur ^ 1;

        if (!cur_valid) {
            bool nxt_valid = false;
            if (kb + 1 < num_kb) {
                gs_load_idx_slot<BK>(
                    sIdx, idx_row, nxt, step_k0(kb + 1), tid, K_sp, T, ds_q, de_q, causal, bc.q_tok, window_size, min_win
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

        // Overlap sV(kb) gather + sIdx[nxt](kb+1) load with S = Q @ K^T!
        gs_bf16_gather_rows_async<BK, DV_PAD, NTHR>(sV, V, sIdx + cur * BK, H_k, bc.hk, D_v, fast_v, tid);
        if (kb + 1 < num_kb) {
            gs_load_idx_slot<BK>(
                sIdx, idx_row, nxt, step_k0(kb + 1), tid, K_sp, T, ds_q, de_q, causal, bc.q_tok, window_size, min_win
            );
        }

        // 1. S = Q @ K^T (HMMA.16816.F32)
        float s_acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        gs_bf16_hmma_qk_tile<HM, BK, DK_PER_W, N_WARP_D, N_WARP_K>(
            s_acc, sQ, sK, sRed, w_h0, w_hlen, wm, wk, wd, dk_w0, lane
        );

        float p_eff[4][2];
        float tmax_hi = -1e30f;
        float tmax_lo = -1e30f;
        uint32_t pa[4];
        if (!has_softcap) {
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                int kc0 = wk * 16 + wn * 8 + (lt << 1);
                bool v0 = (sIdx[cur * BK + kc0] >= 0);
                bool v1 = (sIdx[cur * BK + kc0 + 1] >= 0);
                float s0 = v0 ? (s_acc[0][wn] * sm_scale_log2) : -1e30f;
                float s1 = v1 ? (s_acc[1][wn] * sm_scale_log2) : -1e30f;
                float s2 = v0 ? (s_acc[2][wn] * sm_scale_log2) : -1e30f;
                float s3 = v1 ? (s_acc[3][wn] * sm_scale_log2) : -1e30f;
                tmax_hi = fmaxf(tmax_hi, fmaxf(s0, s1));
                tmax_lo = fmaxf(tmax_lo, fmaxf(s2, s3));
                float p0 = (v0 && g < w_hlen && L_hi > -1e20f)     ? fast_ex2_f32(s0 - L_hi) : 0.0f;
                float p1 = (v1 && g < w_hlen && L_hi > -1e20f)     ? fast_ex2_f32(s1 - L_hi) : 0.0f;
                float p2 = (v0 && g + 8 < w_hlen && L_lo > -1e20f) ? fast_ex2_f32(s2 - L_lo) : 0.0f;
                float p3 = (v1 && g + 8 < w_hlen && L_lo > -1e20f) ? fast_ex2_f32(s3 - L_lo) : 0.0f;
                pa[wn * 2 + 0] = f32x2_to_bf16x2(p0, p1);
                pa[wn * 2 + 1] = f32x2_to_bf16x2(p2, p3);
                p_eff[0][wn] = p0;
                p_eff[1][wn] = p1;
                p_eff[2][wn] = p2;
                p_eff[3][wn] = p3;
            }
        } else {
            ptx_bar_warp_sync();
            float cap_scale = sm_scale * inv_softcap;
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                int kc0 = wk * 16 + wn * 8 + (lt << 1);
                bool v0 = (sIdx[cur * BK + kc0] >= 0);
                bool v1 = (sIdx[cur * BK + kc0 + 1] >= 0);
                float cd0, cd1, cd2, cd3;
                float r0 = gs_softcap_tanh_log2_deriv(s_acc[0][wn] * cap_scale, softcap_log2, cd0);
                float r1 = gs_softcap_tanh_log2_deriv(s_acc[1][wn] * cap_scale, softcap_log2, cd1);
                float r2 = gs_softcap_tanh_log2_deriv(s_acc[2][wn] * cap_scale, softcap_log2, cd2);
                float r3 = gs_softcap_tanh_log2_deriv(s_acc[3][wn] * cap_scale, softcap_log2, cd3);
                float s0 = v0 ? r0 : -1e30f;
                float s1 = v1 ? r1 : -1e30f;
                float s2 = v0 ? r2 : -1e30f;
                float s3 = v1 ? r3 : -1e30f;
                tmax_hi = fmaxf(tmax_hi, fmaxf(s0, s1));
                tmax_lo = fmaxf(tmax_lo, fmaxf(s2, s3));
                float p0 = (v0 && g < w_hlen && L_hi > -1e20f)     ? fast_ex2_f32(s0 - L_hi) : 0.0f;
                float p1 = (v1 && g < w_hlen && L_hi > -1e20f)     ? fast_ex2_f32(s1 - L_hi) : 0.0f;
                float p2 = (v0 && g + 8 < w_hlen && L_lo > -1e20f) ? fast_ex2_f32(s2 - L_lo) : 0.0f;
                float p3 = (v1 && g + 8 < w_hlen && L_lo > -1e20f) ? fast_ex2_f32(s3 - L_lo) : 0.0f;
                pa[wn * 2 + 0] = f32x2_to_bf16x2(p0, p1);
                pa[wn * 2 + 1] = f32x2_to_bf16x2(p2, p3);
                p_eff[0][wn] = p0 * cd0;
                p_eff[1][wn] = p1 * cd1;
                p_eff[2][wn] = p2 * cd2;
                p_eff[3][wn] = p3 * cd3;
            }
        }
        if (wd == 0) {
            ptx_stmatrix_x4_trans_saddr(st_pt_saddr, pa[0], pa[1], pa[2], pa[3]);
        }

        gs_quad_max_clamped(tmax_hi, tmax_lo, g, w_hlen);
        bool hi_act = (g < w_hlen)     && (tmax_hi > -1e20f) && (L_hi > -1e20f) && ((tmax_hi - L_hi) >= -24.0f);
        bool lo_act = (g + 8 < w_hlen) && (tmax_lo > -1e20f) && (L_lo > -1e20f) && ((tmax_lo - L_lo) >= -24.0f);
        bool w_act  = (w_hlen > 0) && (hi_act || lo_act);

        ptx_cp_async_wait_all();
        bool cta_act = ptx_bar_cta_red_or_pred(w_act);
        bool nxt_valid = false;

        if (cta_act) {
            // 2. dP = dO @ V^T (HMMA.16816.F32)
            float dp_acc[4][2] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            gs_bf16_hmma_qk_tile<HM, BK, DV_PER_W, N_WARP_D, N_WARP_K>(
                dp_acc, sdO, sV, sRed, w_h0, w_hlen, wm, wk, wd, dv_w0, lane
            );

            uint32_t da[4];
            #pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                float ds0 = p_eff[0][wn] * (dp_acc[0][wn] - D_hi) * sm_scale;
                float ds1 = p_eff[1][wn] * (dp_acc[1][wn] - D_hi) * sm_scale;
                float ds2 = p_eff[2][wn] * (dp_acc[2][wn] - D_lo) * sm_scale;
                float ds3 = p_eff[3][wn] * (dp_acc[3][wn] - D_lo) * sm_scale;
                da[wn * 2 + 0] = f32x2_to_bf16x2(ds0, ds1);
                da[wn * 2 + 1] = f32x2_to_bf16x2(ds2, ds3);
            }
            if (wd == 0) {
                ptx_stmatrix_x4_trans_saddr(st_dst_saddr, da[0], da[1], da[2], da[3]);
            }

            // 3. dQ += dS @ K (HMMA.16816.F32)
            if (w_hlen > 0) {
                int k_row = wk * 16 + kt_lr;
                #pragma unroll
                for (int dn = 0; dn < DQ_NT; ++dn) {
                    uint32_t b0, b1;
                    ldmatrix_x2_trans(b0, b1, sK + swz_bf16_strip64(k_row, dk_w0 + dn * 8, BK));
                    mma_m16n8k16_bf16(
                        dq_acc[0][dn], dq_acc[1][dn], dq_acc[2][dn], dq_acc[3][dn],
                        da[0], da[1], da[2], da[3], b0, b1
                    );
                }
            }

            // Sync sPT/sdST + test nxt_valid + finish sK(kb) reads in ONE barrier!
            nxt_valid = ptx_bar_cta_red_or_pred((kb + 1 < num_kb) && (tid < BK) && (sIdx[nxt * BK + tid] >= 0));
            if (nxt_valid) {
                gs_bf16_gather_rows_async<BK, DK_PAD, NTHR>(sK, K, sIdx + nxt * BK, H_k, bc.hk, D_k, fast_k, tid);
            }

            // 4 & 5. Tensor Core dK = dS^T @ Q & dV = P^T @ dO + pipelined UBLKRED.G.S.ADD.BF16!
            uint32_t valid_kw = __ballot_sync(0xffffffffu, (lane < 16) && (sIdx[cur * BK + kw * 16 + lane] >= 0));
            if (valid_kw != 0u) {
                const int32_t* sIdx_kw = &sIdx[cur * BK + kw * 16];
                gs_bf16_bwd_dkv_mat<HM, BK, DK_COLS_W>(
                    sdST, sQ, sOut_w, sOut_w_saddr, dK_out, sIdx_kw,
                    H_k, bc.hk, D_k, bc.hm_len, kw, dw, pol_el, lane
                );
                gs_bf16_bwd_dkv_mat<HM, BK, DV_COLS_W>(
                    sPT, sdO, sOut_w, sOut_w_saddr, dV_out, sIdx_kw,
                    H_k, bc.hk, D_v, bc.hm_len, kw, dw, pol_el, lane
                );
                gs_scatter_bulk_drain();
            }
        } else {
            nxt_valid = ptx_bar_cta_red_or_pred((kb + 1 < num_kb) && (tid < BK) && (sIdx[nxt * BK + tid] >= 0));
            if (nxt_valid) {
                gs_bf16_gather_rows_async<BK, DK_PAD, NTHR>(sK, K, sIdx + nxt * BK, H_k, bc.hk, D_k, fast_k, tid);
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

    ptx_pdl_launch_dependents();

    __syncthreads();
    if constexpr (N_WARP_K > 1) {
        constexpr int EPI_GRP = ((DQ_NT % 4) == 0 && TOT_SMEM >= NWARP * 2048) ? 4 : 2;
        gs_reduce_acc_splitk_inplace<DQ_NT, N_WARP_K, N_WARP_D, EPI_GRP>(
            dq_acc, reinterpret_cast<float*>(smem_raw), wid, wm * GRP_M + wd, wk, lane
        );
    }
    if (wk == 0) {
        int stg_id = wm * N_WARP_D + wd;
        uint16_t* sDQ = reinterpret_cast<uint16_t*>(smem_raw) + stg_id * (16 * DK_STG_W);
        gs_store_warp_16xD<DK_PER_W, false>(
            dQ_out, sDQ, dq_acc, 1.0f, 1.0f,
            bc.q_tok, H_q, bc.q_head_base + w_h0, w_hlen, dk_w0, D_k, lane
        );
    }
}
