#pragma once
// Core SM121A (Blackwell GB10) Gather-Sparse MXFP8 Backward V2 template (QMMA.16832 / QMMA.SF.16832).
// Unified across ALL 9 decoupled MLA buckets from d64 to (576, 512), HM in {16, 32, 64, 128},
// N_WARP_D in {1, 2, 4}, deferred EX2 + STSM(sPT) past cta_act, native p_bf16, conflict-free sPT/sdST,
// bank-free 144B/112B/80B pipelined UBLKRED.G.S.ADD.BF16, serpentine kb traversal, 0 B spills.

#include "attention/gather/mxfp8/mxfp8_gather_common.cuh"

template <int HM, int BK, int COLS_W>
__device__ __forceinline__ void gs_mxfp8_bwd_dkv_mat(
    const __nv_bfloat16* __restrict__ sA_mat,
    uint32_t sB_saddr,
    uint16_t* __restrict__ sOut_w, uint32_t sOut_w_saddr,
    __nv_bfloat16* __restrict__ out_base, const int32_t* __restrict__ sIdx_base,
    int H_k, int hk, int D_real, int kw, int dw, uint64_t pol_el, int lane
) {
    int c0 = dw * COLS_W;
    constexpr int TILE_C = ((COLS_W % 64) == 0) ? 64 : (((COLS_W % 48) == 0) ? 48 : 32);
    constexpr int STRIDE_E = (TILE_C == 64) ? 72 : ((TILE_C == 48) ? 56 : 40);
    constexpr int NT2 = TILE_C / 16;

    if constexpr (HM == 16) {
        uint32_t qa0, qa1, sfa;
        gs_quant_bf16_16x16_to_fp8<true>(sA_mat, kw * 16, lane, qa0, qa1, sfa);
        #pragma unroll 1
        for (int cb = 0; cb < COLS_W; cb += TILE_C) {
            int col_blk = c0 + cb;
            if (col_blk >= D_real) return;
            float t_acc[4][NT2 * 2] = {{0}};
            gs_qmma_acc_from_fp8_smem<NT2, 16, true>(t_acc, sB_saddr, lane & 15, col_blk, qa0, qa1, 0u, 0u, sfa);
            gs_scatter_bf16_16xN<TILE_C, STRIDE_E, true, 0>(
                t_acc, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, col_blk, pol_el, lane
            );
        }
    } else if constexpr (HM == 32) {
        uint32_t qa0, qa1, qa2, qa3, sfa;
        gs_quant_bf16_16x32_to_fp8<32, BK, true>(sA_mat, kw * 16, 0, lane, qa0, qa1, qa2, qa3, sfa);
        #pragma unroll 1
        for (int cb = 0; cb < COLS_W; cb += TILE_C) {
            int col_blk = c0 + cb;
            if (col_blk >= D_real) return;
            float t_acc[4][NT2 * 2] = {{0}};
            gs_qmma_acc_from_fp8_smem<NT2, 32>(t_acc, sB_saddr, lane, col_blk, qa0, qa1, qa2, qa3, sfa);
            gs_scatter_bf16_16xN<TILE_C, STRIDE_E, true, 0>(
                t_acc, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, col_blk, pol_el, lane
            );
        }
    } else {
        constexpr int NH32 = HM / 32;
        uint32_t qa0[NH32], qa1[NH32], qa2[NH32], qa3[NH32], sfa[NH32];
        #pragma unroll
        for (int h32 = 0; h32 < NH32; ++h32) {
            gs_quant_bf16_16x32_to_fp8<HM, BK, true>(
                sA_mat, kw * 16, h32 * 32, lane, qa0[h32], qa1[h32], qa2[h32], qa3[h32], sfa[h32]
            );
        }
        #pragma unroll 1
        for (int cb = 0; cb < COLS_W; cb += TILE_C) {
            int col_blk = c0 + cb;
            if (col_blk >= D_real) return;
            float t_acc[4][NT2 * 2] = {{0}};
            #pragma unroll
            for (int h32 = 0; h32 < NH32; ++h32) {
                gs_qmma_acc_from_fp8_smem<NT2, HM>(
                    t_acc, sB_saddr, h32 * 32 + lane, col_blk, qa0[h32], qa1[h32], qa2[h32], qa3[h32], sfa[h32]
                );
            }
            gs_scatter_bf16_16xN<TILE_C, STRIDE_E, true, 0>(
                t_acc, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, col_blk, pol_el, lane
            );
        }
    }
}

template <int DK_PAD, int DV_PAD, int HM, int BK, int NWARP>
__device__ __forceinline__ void gs_mxfp8_bwd_v2_dkv_phase(
    const __nv_bfloat16* __restrict__ sdST,
    const __nv_bfloat16* __restrict__ sPT,
    uint32_t sQ_saddr, uint32_t sdO_saddr,
    uint16_t* __restrict__ sOut_w, uint32_t sOut_w_saddr,
    __nv_bfloat16* __restrict__ dK_out,
    __nv_bfloat16* __restrict__ dV_out,
    const int32_t* __restrict__ sIdx_slot,
    int H_k, int hk, int D_k, int D_v,
    int wid, int lane, uint64_t pol_el
) {
    if constexpr (HM == 128) {
        int is_dv = wid >> 2;
        int sub_w = wid & 3;
        int kw = sub_w >> 1;
        int dw = sub_w & 1;
        uint32_t valid_kw = __ballot_sync(0xffffffffu, (lane < 16) && (sIdx_slot[kw * 16 + lane] >= 0));
        if (valid_kw == 0u) return;
        if (is_dv == 0) {
            constexpr int DK_CW = DK_PAD / 2;
            constexpr int DK_TILE = ((DK_CW % 48) == 0) ? 48 : 32;
            constexpr int DK_STR  = (DK_TILE == 48) ? 56 : 40;
            constexpr int DK_NT2  = DK_TILE / 16;
            uint32_t qa0[4], qa1[4], qa2[4], qa3[4], sfa[4];
            #pragma unroll
            for (int h32 = 0; h32 < 4; ++h32) {
                gs_quant_bf16_16x32_to_fp8<128, BK, true>(sdST, kw * 16, h32 * 32, lane, qa0[h32], qa1[h32], qa2[h32], qa3[h32], sfa[h32]);
            }
            #pragma unroll 1
            for (int sub_c = 0; sub_c < DK_CW; sub_c += DK_TILE) {
                int cb = dw * DK_CW + sub_c;
                if (cb >= D_k) break;
                float dk_t[4][DK_NT2 * 2] = {{0}};
                #pragma unroll
                for (int h32 = 0; h32 < 4; ++h32) {
                    gs_qmma_acc_from_fp8_smem<DK_NT2, 128>(dk_t, sQ_saddr, h32 * 32 + lane, cb, qa0[h32], qa1[h32], qa2[h32], qa3[h32], sfa[h32]);
                }
                gs_scatter_bf16_16xN<DK_TILE, DK_STR, true, 0>(dk_t, sOut_w, sOut_w_saddr, dK_out, &sIdx_slot[kw * 16], H_k, hk, D_k, cb, pol_el, lane);
            }
        } else {
            constexpr int DV_CW = DV_PAD / 2;
            uint32_t qa0[4], qa1[4], qa2[4], qa3[4], sfa[4];
            #pragma unroll
            for (int h32 = 0; h32 < 4; ++h32) {
                gs_quant_bf16_16x32_to_fp8<128, BK, true>(sPT, kw * 16, h32 * 32, lane, qa0[h32], qa1[h32], qa2[h32], qa3[h32], sfa[h32]);
            }
            #pragma unroll 1
            for (int sub_c = 0; sub_c < DV_CW; sub_c += 32) {
                int cb = dw * DV_CW + sub_c;
                if (cb >= D_v) break;
                float dv_t[4][4] = {{0}};
                #pragma unroll
                for (int h32 = 0; h32 < 4; ++h32) {
                    gs_qmma_acc_from_fp8_smem<2, 128>(dv_t, sdO_saddr, h32 * 32 + lane, cb, qa0[h32], qa1[h32], qa2[h32], qa3[h32], sfa[h32]);
                }
                gs_scatter_bf16_16xN<32, 40, true, 0>(dv_t, sOut_w, sOut_w_saddr, dV_out, &sIdx_slot[kw * 16], H_k, hk, D_v, cb, pol_el, lane);
            }
        }
        gs_scatter_bulk_drain();
    } else {
        constexpr int TOT_K16 = BK / 16;
        constexpr int DKV_DW  = (NWARP > TOT_K16) ? (NWARP / TOT_K16) : 1;
        constexpr int K16_PW  = (TOT_K16 > NWARP) ? (TOT_K16 / NWARP) : 1;
        constexpr int DK_CW   = DK_PAD / DKV_DW;
        constexpr int DV_CW   = DV_PAD / DKV_DW;
        int kw_base = (wid / DKV_DW) * K16_PW;
        int dw = wid - (wid / DKV_DW) * DKV_DW;
        bool any_done = false;
        #pragma unroll
        for (int sk = 0; sk < K16_PW; ++sk) {
            int kw = kw_base + sk;
            uint32_t valid_kw = __ballot_sync(0xffffffffu, (lane < 16) && (sIdx_slot[kw * 16 + lane] >= 0));
            if (valid_kw != 0u) {
                any_done = true;
                gs_mxfp8_bwd_dkv_mat<HM, BK, DK_CW>(
                    sdST, sQ_saddr, sOut_w, sOut_w_saddr, dK_out, &sIdx_slot[kw * 16], H_k, hk, D_k, kw, dw, pol_el, lane
                );
                gs_mxfp8_bwd_dkv_mat<HM, BK, DV_CW>(
                    sPT, sdO_saddr, sOut_w, sOut_w_saddr, dV_out, &sIdx_slot[kw * 16], H_k, hk, D_v, kw, dw, pol_el, lane
                );
            }
        }
        if (any_done) {
            gs_scatter_bulk_drain();
        }
    }
}

template <int DK_PAD, int DV_PAD, int HM, int BK, int NTHR, int N_WARP_D>
__device__ __forceinline__ void attn_gs_mxfp8_bwd_v2_core(
    const __nv_bfloat16* __restrict__ Q_bf16,
    const __nv_bfloat16* __restrict__ dO_bf16,
    const uint8_t* __restrict__ K_fp8, const float* __restrict__ K_sc,
    const uint8_t* __restrict__ V_fp8, const float* __restrict__ V_sc,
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
    static_assert(N_WARP_K * 32 == BK, "BK must match N_WARP_K * 32");
    constexpr bool ASYM_576 = (DK_PAD == 576 && N_WARP_D == 4);
    constexpr int MAX_DK_K32 = ASYM_576 ? 5 : (DK_PAD / (N_WARP_D * 32));
    constexpr int DV_K32     = DV_PAD / (N_WARP_D * 32);
    constexpr int MAX_DK_W   = MAX_DK_K32 * 32;
    constexpr int MAX_DQ_NT2 = MAX_DK_W / 16;
    constexpr int MAX_DQ_NT  = MAX_DQ_NT2 * 2;

    constexpr int TOT_K16   = BK / 16;
    constexpr int DKV_DW    = (HM == 128) ? 2 : ((NWARP > TOT_K16) ? (NWARP / TOT_K16) : 1);
    constexpr int DK_CW     = DK_PAD / DKV_DW;
    constexpr int DV_CW     = DV_PAD / DKV_DW;
    constexpr int SOUT_W_B  = (HM == 128)
        ? (((DK_CW % 48) == 0) ? 1792 : 1280)
        : (((DK_CW % 64) == 0 || (DV_CW % 64) == 0) ? 2304 : (((DK_CW % 48) == 0 || (DV_CW % 48) == 0) ? 1792 : 1280));
    constexpr int SV_BYTES  = BK * DV_PAD;
    constexpr int SV_OR_OUT = (SV_BYTES > NWARP * SOUT_W_B) ? SV_BYTES : (NWARP * SOUT_W_B);

    constexpr int OFF_SQ   = 0;
    constexpr int OFF_SDO  = OFF_SQ   + HM * DK_PAD;
    constexpr int OFF_SK   = OFF_SDO  + HM * DV_PAD;
    constexpr int OFF_SV   = OFF_SK   + BK * DK_PAD;
    constexpr int OFF_SPT  = OFF_SV   + SV_OR_OUT;
    constexpr int OFF_SDST = OFF_SPT  + BK * HM * 2;
    constexpr int OFF_SRED = OFF_SDST + BK * HM * 2;
    constexpr int BASE_NO_SRED = OFF_SRED + 2 * BK * 12 + HM * 16;
    constexpr int SRED_BATCH = (N_WARP_D > 1 && (BASE_NO_SRED + NWARP * 1024 > 50176) &&
                                (BASE_NO_SRED + NWARP * 512 <= 50176)) ? 1 : 2;
    constexpr int SRED_B   = (N_WARP_D == 1) ? 0 : (NWARP * SRED_BATCH * 512);
    constexpr int OFF_SIDX = OFF_SRED + SRED_B;
    constexpr int OFF_SSCK = OFF_SIDX + 2 * BK * 4;
    constexpr int OFF_SSCV = OFF_SSCK + 2 * BK * 4;
    constexpr int OFF_SSCQ = OFF_SSCV + 2 * BK * 4;
    constexpr int OFF_SSCO = OFF_SSCQ + HM * 4;
    constexpr int OFF_SL   = OFF_SSCO + HM * 4;
    constexpr int OFF_SD   = OFF_SL   + HM * 4;
    constexpr int TOT_SMEM = OFF_SD   + HM * 4;
    static_assert(TOT_SMEM <= 98304, "Gather MXFP8 Bwd V2 SMEM exceeded");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    uint8_t*       sQ   = smem_raw + OFF_SQ;
    uint8_t*       sdO  = smem_raw + OFF_SDO;
    uint8_t*       sK   = smem_raw + OFF_SK;
    uint8_t*       sV   = smem_raw + OFF_SV;
    __nv_bfloat16* sPT  = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SPT);
    __nv_bfloat16* sdST = reinterpret_cast<__nv_bfloat16*>(smem_raw + OFF_SDST);
    float*         sRed = reinterpret_cast<float*>(smem_raw + OFF_SRED);
    int32_t*       sIdx = reinterpret_cast<int32_t*>(smem_raw + OFF_SIDX);
    float*         sScK = reinterpret_cast<float*>(smem_raw + OFF_SSCK);
    float*         sScV = reinterpret_cast<float*>(smem_raw + OFF_SSCV);
    float*         sScQ = reinterpret_cast<float*>(smem_raw + OFF_SSCQ);
    float*         sScO = reinterpret_cast<float*>(smem_raw + OFF_SSCO);
    float*         sL   = reinterpret_cast<float*>(smem_raw + OFF_SL);
    float*         sD   = reinterpret_cast<float*>(smem_raw + OFF_SD);

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    constexpr int GRP_M = N_WARP_K * N_WARP_D;
    int wm   = wid / GRP_M;
    int remw = wid - wm * GRP_M;
    int wk   = remw / N_WARP_D;
    int wd   = remw - wk * N_WARP_D;

    uint16_t* sOut_w      = reinterpret_cast<uint16_t*>(smem_raw + OFF_SV) + wid * (SOUT_W_B / 2);
    uint32_t  sOut_w_saddr = sbase + OFF_SV + static_cast<uint32_t>(wid * SOUT_W_B);

    GsBlockCoord bc = gs_decode_block_coord<HM>(blockIdx.x, T, H_q, H_k, causal);
    int w_h0   = wm * 16;
    int w_hlen = gs_clamp_warp_hlen(bc.hm_len, w_h0);
    int num_kb = (K_sp + BK - 1) / BK;
    int q_raw  = causal ? (T - 1 - bc.q_tok) : bc.q_tok;
    bool rev_kb = (((q_raw >> 7) & 1) != 0);
    auto step_k0 = [&](int step) { return (rev_kb ? (num_kb - 1 - step) : step) * BK; };
    int dk_w0  = ASYM_576 ? ((wd < 2) ? (wd * 160) : (320 + (wd - 2) * 128)) : (wd * MAX_DK_W);
    int dk_k32 = ASYM_576 ? ((wd < 2) ? 5 : 4) : MAX_DK_K32;
    int dq_nt2 = dk_k32 * 2;
    int dv_w0  = wd * (DV_PAD / N_WARP_D);

    ptx_pdl_wait();

    int ds_q = (doc_start != nullptr) ? doc_start[bc.q_tok] : 0;
    int de_q = (doc_end   != nullptr) ? doc_end[bc.q_tok]   : T;
    int min_win = (window_size > 0) ? (bc.q_tok - window_size + 1) : -1;
    const int32_t* idx_row = gs_idx_row_ptr(indices, idx_has_head, bc.q_tok, H_k, bc.hk, K_sp);

    if (num_kb > 0) {
        gs_load_idx_and_scales<BK>(
            sIdx, sScK, sScV, idx_row, K_sc, V_sc, 0, step_k0(0), tid, K_sp, T, H_k, bc.hk,
            ds_q, de_q, causal, bc.q_tok, window_size, min_win
        );
    }
    gs_mxfp8_quant_heads_to_smem<DK_PAD, HM, NWARP>(Q_bf16, sQ, sScQ, bc.q_tok, H_q, bc.q_head_base, bc.hm_len, D_k, wid, lane);
    gs_mxfp8_quant_do_delta_dsink<DV_PAD, HM, NWARP>(
        dO_bf16, O_fwd, LSE_log2, sink, d_sink_f32, sdO, sScO, sL, sD,
        bc.q_tok, H_q, bc.q_head_base, bc.hm_len, D_v, wid, lane
    );
    bool cur_valid = ptx_bar_cta_red_or_pred((num_kb > 0) && (tid < BK) && (sIdx[tid] >= 0));
    if (cur_valid) {
        gs_gather_strip64_async<BK, DK_PAD, NTHR>(sK, K_fp8, sIdx, H_k, bc.hk, tid);
        ptx_cp_async_commit();
        ptx_cp_async_wait_all();
        __syncthreads();
    }

    float sc_q_hi = sScQ[w_h0 + g];
    float sc_q_lo = sScQ[w_h0 + g + 8];
    float sc_o_hi = sScO[w_h0 + g];
    float sc_o_lo = sScO[w_h0 + g + 8];
    float L_hi = sL[w_h0 + g];
    float L_lo = sL[w_h0 + g + 8];
    float D_hi = sD[w_h0 + g];
    float D_lo = sD[w_h0 + g + 8];

    float dq_acc[4][MAX_DQ_NT];
    #pragma unroll
    for (int dn = 0; dn < MAX_DQ_NT; ++dn) {
        dq_acc[0][dn] = 0.0f;
        dq_acc[1][dn] = 0.0f;
        dq_acc[2][dn] = 0.0f;
        dq_acc[3][dn] = 0.0f;
    }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap   = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
    bool  has_softcap   = (softcap > 0.0f);
    float sc_q_hi_log2  = sc_q_hi * sm_scale_log2;
    float sc_q_lo_log2  = sc_q_lo * sm_scale_log2;
    float sc_q_hi_cap   = sc_q_hi * (sm_scale * inv_softcap);
    float sc_q_lo_cap   = sc_q_lo * (sm_scale * inv_softcap);

    int st_r0 = wk * 32 + (lane & 7) + ((lane >> 4) & 1) * 8;
    int st_c  = w_h0 + ((lane >> 3) & 1) * 8;
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();

    for (int kb = 0; kb < num_kb; ++kb) {
        int cur = kb & 1;
        int nxt = cur ^ 1;
        if (!cur_valid) {
            bool nxt_valid = false;
            if (kb + 1 < num_kb) {
                gs_load_idx_and_scales<BK>(
                    sIdx, sScK, sScV, idx_row, K_sc, V_sc, nxt, step_k0(kb + 1), tid, K_sp, T, H_k, bc.hk,
                    ds_q, de_q, causal, bc.q_tok, window_size, min_win
                );
                nxt_valid = ptx_bar_cta_red_or_pred((tid < BK) && (sIdx[nxt * BK + tid] >= 0));
                if (nxt_valid) {
                    gs_gather_strip64_async<BK, DK_PAD, NTHR>(sK, K_fp8, sIdx + nxt * BK, H_k, bc.hk, tid);
                    ptx_cp_async_commit();
                    ptx_cp_async_wait_all();
                    __syncthreads();
                }
            }
            cur_valid = nxt_valid;
            continue;
        }

        gs_gather_strip64_async<BK, DV_PAD, NTHR>(sV, V_fp8, sIdx + cur * BK, H_k, bc.hk, tid);
        ptx_cp_async_commit();
        if (kb + 1 < num_kb) {
            gs_load_idx_and_scales<BK>(
                sIdx, sScK, sScV, idx_row, K_sc, V_sc, nxt, step_k0(kb + 1), tid, K_sp, T, H_k, bc.hk,
                ds_q, de_q, causal, bc.q_tok, window_size, min_win
            );
        }

        float s_acc[4][4] = {{0}};
        gs_mxfp8_qmma_qk_smem_dyn<HM, BK, MAX_DK_K32>(
            s_acc, sbase + OFF_SQ, sbase + OFF_SK, w_h0, w_hlen, wk, dk_w0, dk_k32, lane
        );
        if constexpr (N_WARP_D == 2) {
            int pid = wm * N_WARP_K + wk;
            gs_reduce_wd2_sred<4, SRED_BATCH, true>(s_acc, sRed, pid, wd, pid + 1, lane);
        } else if constexpr (N_WARP_D == 4) {
            int gid = wm * N_WARP_K + wk;
            gs_reduce_wd4_sred<4, SRED_BATCH, true>(s_acc, sRed, gid, wd, gid + 1, lane);
        }

        uint32_t p_bf16[2][4];
        float tmax_hi, tmax_lo;
        gs_mxfp8_bwd_score_and_pt<HM, BK>(
            s_acc, sIdx + cur * BK, sScK + cur * BK, sbase + OFF_SPT, p_bf16, tmax_hi, tmax_lo,
            sc_q_hi_log2, sc_q_lo_log2, sc_q_hi_cap, sc_q_lo_cap, sc_o_hi, sc_o_lo,
            L_hi, L_lo, has_softcap, softcap_log2, wk, st_r0, st_c, w_hlen, lane, (wd == 0)
        );
        bool hi_act = (g < w_hlen)     && (tmax_hi > -1e20f) && (L_hi > -1e20f) && ((tmax_hi - L_hi) >= -18.0f);
        bool lo_act = (g + 8 < w_hlen) && (tmax_lo > -1e20f) && (L_lo > -1e20f) && ((tmax_lo - L_lo) >= -18.0f);
        bool w_act  = (w_hlen > 0) && (hi_act || lo_act);

        ptx_cp_async_wait_all();
        bool cta_act = ptx_bar_cta_red_or_pred(w_act);
        bool nxt_valid = false;

        if (cta_act) {
            float dp_acc[4][4] = {{0}};
            gs_mxfp8_qmma_qk_smem_dyn<HM, BK, DV_K32>(
                dp_acc, sbase + OFF_SDO, sbase + OFF_SV, w_h0, w_hlen, wk, dv_w0, DV_K32, lane
            );
            if constexpr (N_WARP_D == 2) {
                int pid = wm * N_WARP_K + wk;
                gs_reduce_wd2_sred<4, SRED_BATCH, true>(dp_acc, sRed, pid, wd, pid + 1, lane);
            } else if constexpr (N_WARP_D == 4) {
                int gid = wm * N_WARP_K + wk;
                gs_reduce_wd4_sred<4, SRED_BATCH, true>(dp_acc, sRed, gid, wd, gid + 1, lane);
            }
            gs_mxfp8_bwd_ds_dq_block<HM, BK, MAX_DQ_NT2>(
                dq_acc, dp_acc, p_bf16, sScK + cur * BK, sScV + cur * BK,
                sbase + OFF_SDST, sbase + OFF_SK,
                sc_q_hi, sc_q_lo, sc_o_hi, sc_o_lo, D_hi, D_lo, sm_scale,
                wk, dk_w0, dq_nt2, st_r0, st_c, w_hlen, lane, (wd == 0)
            );
            nxt_valid = ptx_bar_cta_red_or_pred((kb + 1 < num_kb) && (tid < BK) && (sIdx[nxt * BK + tid] >= 0));
            if (nxt_valid) {
                gs_gather_strip64_async<BK, DK_PAD, NTHR>(sK, K_fp8, sIdx + nxt * BK, H_k, bc.hk, tid);
                ptx_cp_async_commit();
            }
            gs_mxfp8_bwd_v2_dkv_phase<DK_PAD, DV_PAD, HM, BK, NWARP>(
                sdST, sPT, sbase + OFF_SQ, sbase + OFF_SDO, sOut_w, sOut_w_saddr,
                dK_out, dV_out, sIdx + cur * BK, H_k, bc.hk, D_k, D_v, wid, lane, pol_el
            );
        } else {
            nxt_valid = ptx_bar_cta_red_or_pred((kb + 1 < num_kb) && (tid < BK) && (sIdx[nxt * BK + tid] >= 0));
            if (nxt_valid) {
                gs_gather_strip64_async<BK, DK_PAD, NTHR>(sK, K_fp8, sIdx + nxt * BK, H_k, bc.hk, tid);
                ptx_cp_async_commit();
            }
        }
        if (kb + 1 < num_kb) {
            if (nxt_valid) ptx_cp_async_wait_all();
            __syncthreads();
        }
        cur_valid = nxt_valid;
    }

    ptx_pdl_launch_dependents();

    __syncthreads();
    if constexpr (N_WARP_K > 1) {
        constexpr int EPI_GRP = ((MAX_DQ_NT % 4) == 0 && TOT_SMEM >= NWARP * 2048) ? 4 : 2;
        gs_reduce_acc_splitk_inplace<MAX_DQ_NT, N_WARP_K, N_WARP_D, EPI_GRP>(
            dq_acc, reinterpret_cast<float*>(smem_raw), wid, wm * GRP_M + wd, wk, lane
        );
    }
    constexpr int DK_STG_W = ((MAX_DK_W + 63) / 64) * 64;
    constexpr int MAX_STG_WARPS = TOT_SMEM / (16 * DK_STG_W * 2);
    constexpr int STG_BATCH = (MAX_STG_WARPS >= N_WARP_M * N_WARP_D) ? (N_WARP_M * N_WARP_D) : MAX_STG_WARPS;
    static_assert(STG_BATCH >= 1, "TOT_SMEM must hold at least 1 warp dQ stage");
    if (wk == 0) {
        int stg_id = wm * N_WARP_D + wd;
        int my_grp = stg_id / STG_BATCH;
        int my_loc = stg_id - my_grp * STG_BATCH;
        uint16_t* sDQ = reinterpret_cast<uint16_t*>(smem_raw) + my_loc * (16 * DK_STG_W);
        constexpr int N_BATCHES = (N_WARP_M * N_WARP_D + STG_BATCH - 1) / STG_BATCH;
        #pragma unroll
        for (int b = 0; b < N_BATCHES; ++b) {
            if (my_grp == b) {
                if constexpr (ASYM_576) {
                    int w_valid_d = (wd < 2) ? 160 : 128;
                    gs_store_warp_16xD<MAX_DK_W, false>(
                        dQ_out, sDQ, dq_acc, 1.0f, 1.0f,
                        bc.q_tok, H_q, bc.q_head_base + w_h0, w_hlen, dk_w0, D_k, lane, w_valid_d
                    );
                } else {
                    gs_store_warp_16xD<MAX_DK_W, false>(
                        dQ_out, sDQ, dq_acc, 1.0f, 1.0f,
                        bc.q_tok, H_q, bc.q_head_base + w_h0, w_hlen, dk_w0, D_k, lane
                    );
                }
            }
            if constexpr (N_BATCHES > 1) {
                __syncthreads();
            }
        }
    } else if constexpr (((N_WARP_M * N_WARP_D + STG_BATCH - 1) / STG_BATCH) > 1) {
        constexpr int N_BATCHES = (N_WARP_M * N_WARP_D + STG_BATCH - 1) / STG_BATCH;
        #pragma unroll
        for (int b = 0; b < N_BATCHES; ++b) {
            __syncthreads();
        }
    }
}
