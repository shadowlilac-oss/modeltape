#pragma once
// Unified SM121A (Blackwell GB10) Gather-Sparse NVFP4 Backward V3 Core.
// Covers all 10 decoupled MLA buckets up to (DK_PAD=576, DV_PAD=512), HM in {16, 32, 64, 128},
// N_WARP_D in {1, 2, 4} with K_PER_W=32 everywhere (zero K16_ONLY dQ waste):
// - Sequential Q4/dO4 prologue staging (zero extra SMEM), deferred ptx_pdl_wait()
// - 4-lane TID_B=0..3 double-buffered OMMA.SF.16864, hoisted !has_softcap, BAR.RED.OR skip
// - Half-split reduce-scatter + sK4 dh/dl exchange for N_WARP_D in {2, 4} (50% less SFU/p_bf16)
// - Native p_bf16, conflict-free gs_swz_bf16_pt, bank-free pipelined UBLKRED.BF16 w/ zero-row skip
// - Runtime D_real gather & QMMA tail-skip, HM=128 4w dK || 4w dV, 2-slot CLC
// - L2-windowed token-bucketed backward (Delta_in != nullptr) with early zero-match exit & pol_ef dQ.

#include "attention/gather/nvfp4/nvfp4_gather_common.cuh"

// ----------------------------------------------------------------------------
// 1. Compile-Time SMEM Layout Descriptor (Single Source of Truth)
// ----------------------------------------------------------------------------

template <int DK_PAD, int DV_PAD, int HM, int BK, int NTHR, int N_WARP_D, bool USE_CLC>
struct GsNv4BwdLayout {
    static constexpr int NWARP      = NTHR / 32;
    static constexpr int N_WARP_M   = HM / 16;
    static constexpr int N_WARP_K   = NWARP / (N_WARP_M * N_WARP_D);
    static constexpr int GRP_M      = N_WARP_K * N_WARP_D;
    static constexpr int K_PER_W    = BK / N_WARP_K;
    static constexpr int K16_PER_W  = K_PER_W / 16;
    static constexpr int N8_PER_W   = K_PER_W / 8;
    static constexpr int DK_B       = DK_PAD / 2;
    static constexpr int DV_B       = DV_PAD / 2;
    static constexpr int DK_SF      = DK_PAD / 16;
    static constexpr int DV_SF      = DV_PAD / 16;
    static constexpr bool ASYM_320  = (DK_PAD == 320 && N_WARP_D == 2);
    static constexpr bool ASYM_576  = (DK_PAD == 576 && N_WARP_D == 4);
    static constexpr int MAX_DK_K64 = (ASYM_320 || ASYM_576) ? 3 : (DK_PAD / (N_WARP_D * 64));
    static constexpr int DV_K64_W   = DV_PAD / (N_WARP_D * 64);
    static constexpr int MAX_DK_W   = (ASYM_320 || ASYM_576) ? 160 : (MAX_DK_K64 * 64);
    static constexpr int MAX_DQ_NT2 = MAX_DK_W / 16;
    static constexpr int MAX_DQ_NT  = MAX_DQ_NT2 * 2;
    static constexpr bool SMALL_DKV_TILE = (N_WARP_D == 4 && MAX_DQ_NT >= 20);

    static constexpr int TOT_K16    = BK / 16;
    static constexpr int DKV_DW     = (HM == 128) ? 2 : ((NWARP > TOT_K16) ? (NWARP / TOT_K16) : 1);
    static constexpr int DK_TILE    = SMALL_DKV_TILE ? 32 : 64;
    static constexpr int DV_TILE    = SMALL_DKV_TILE ? 32 : 64;
    static constexpr int SOUT_W_B   = SMALL_DKV_TILE ? 1280 : 2304;
    static constexpr int SV4_SK8_B  = BK * DV_B + BK * DK_PAD;
    static constexpr int SV4_SK8_OR_OUT = (SV4_SK8_B > NWARP * SOUT_W_B) ? SV4_SK8_B : (NWARP * SOUT_W_B);

    static constexpr int OFF_SQ8    = 0;
    static constexpr int OFF_SDO8   = OFF_SQ8  + HM * DK_PAD;
    static constexpr int OFF_SK4    = OFF_SDO8 + HM * DV_PAD;
    static constexpr int OFF_SV4    = OFF_SK4  + BK * DK_B;
    static constexpr int OFF_SK8    = OFF_SV4  + BK * DV_B;
    static constexpr int OFF_SPT    = OFF_SV4  + SV4_SK8_OR_OUT;
    static constexpr int OFF_SDST   = OFF_SPT  + BK * HM * 2;
    static constexpr int OFF_SRED   = OFF_SDST + BK * HM * 2;
    static constexpr int TAIL_B     = BK * DK_SF + BK * DV_SF + 2 * BK * 12 + HM * 16 + 48;
    static constexpr int BASE_NO_SRED = ((OFF_SRED + TAIL_B + 15) & ~15) + (USE_CLC ? GS_NV4_CLC_SMEM_B : 0);
    static constexpr bool ALIAS_SRED = (N_WARP_D == 2) &&
        (((BASE_NO_SRED + NWARP * 1024 > 50176) && (BASE_NO_SRED <= 50176)) ||
         ((NTHR == 64) && (BASE_NO_SRED + NWARP * 1024 > 33792) && (BASE_NO_SRED <= 33792))) &&
        (BK * HM * 2 >= NWARP * 512) && (BK * DK_B >= NWARP * 1024);
    static constexpr bool SEPARATE_DHDL = (!ALIAS_SRED && BK * DK_B >= NWARP * 1024) ||
                                          (ALIAS_SRED && BK * DK_B >= NWARP * 2048);
    static constexpr int SRED_B     = (N_WARP_D == 1 || ALIAS_SRED) ? 0 : (NWARP * 1024);
    static constexpr int OFF_SSFK   = OFF_SRED + SRED_B;
    static constexpr int OFF_SSFV   = OFF_SSFK + BK * DK_SF;
    static constexpr int OFF_SIDX   = OFF_SSFV + BK * DV_SF;
    static constexpr int OFF_SSCK   = OFF_SIDX + 2 * BK * 4;
    static constexpr int OFF_SSCV   = OFF_SSCK + 2 * BK * 4;
    static constexpr int OFF_SSCQ   = OFF_SSCV + 2 * BK * 4;
    static constexpr int OFF_SSCO   = OFF_SSCQ + HM * 4;
    static constexpr int OFF_SL     = OFF_SSCO + HM * 4;
    static constexpr int OFF_SD     = OFF_SL   + HM * 4;
    static constexpr int OFF_SSCAN  = OFF_SD   + HM * 4;
    static constexpr int OFF_CLC    = (OFF_SSCAN + 48 + 15) & ~15;
    static constexpr int TOT_SMEM   = OFF_CLC + (USE_CLC ? GS_NV4_CLC_SMEM_B : 0);

    static_assert((K_PER_W == 16 && N_WARP_D == 1) || (K_PER_W == 32), "K_PER_W must be 32 (or 16 when N_WARP_D==1)");
    static_assert(N_WARP_K * K_PER_W == BK, "BK must equal N_WARP_K * K_PER_W");
    static_assert(NTHR >= BK, "NTHR must be >= BK");
    static_assert((DK_SF % 4) == 0 && (DV_SF % 4) == 0, "DK_SF and DV_SF must be multiples of 4");
    static_assert(DV_K64_W >= 1 && (DV_PAD % (N_WARP_D * 64)) == 0, "DV_PAD must divide cleanly by N_WARP_D*64");
    static_assert(OFF_SIDX - OFF_SK4 >= HM * DK_B + HM * DK_SF, "Sequential Q4+SFQ staging exceeds scratch");
    static_assert(OFF_SIDX - OFF_SK4 >= HM * DV_B + HM * DV_SF, "Sequential dO4+SFdO staging exceeds scratch");
    static_assert(TOT_SMEM <= 99328, "Gather NVFP4 Bwd V3 SMEM > 97 KB");
};

// ----------------------------------------------------------------------------
// 2. Score -> P_bf16 + Conflict-Free STSM(sPT) & dP -> dS + Conflict-Free STSM(sdST)
// ----------------------------------------------------------------------------

template <int HM, int BK, int K16_CNT, bool SOFTCAP>
__device__ __forceinline__ void gs_nv4_bwd_score_pt_body(
    const float (&s_acc)[4][K16_CNT * 2],
    const int32_t* __restrict__ sIdx_slot,
    const float* __restrict__ sScK_slot,
    uint32_t sPT_saddr,
    uint32_t (&p_bf16)[2][K16_CNT * 2],
    float& tmax_hi, float& tmax_lo,
    float q_mul_hi, float q_mul_lo,
    float sc_o_hi, float sc_o_lo,
    float L_hi, float L_lo, float softcap_log2,
    int k_row_base, int k16_off, int st_r0, int st_c, bool vh, bool vl, int lt
) {
    #pragma unroll
    for (int k16 = 0; k16 < K16_CNT; ++k16) {
        uint32_t pa[4];
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int wn = k16 * 2 + sub;
            int kc0 = k_row_base + ((k16_off + k16) * 2 + sub) * 8 + (lt << 1);
            bool v0 = (sIdx_slot[kc0] >= 0);
            bool v1 = (sIdx_slot[kc0 + 1] >= 0);
            float sk0 = sScK_slot[kc0];
            float sk1 = sScK_slot[kc0 + 1];
            float r0 = s_acc[0][wn] * (q_mul_hi * sk0);
            float r1 = s_acc[1][wn] * (q_mul_hi * sk1);
            float r2 = s_acc[2][wn] * (q_mul_lo * sk0);
            float r3 = s_acc[3][wn] * (q_mul_lo * sk1);
            float cd0 = 1.0f, cd1 = 1.0f, cd2 = 1.0f, cd3 = 1.0f;
            if constexpr (SOFTCAP) {
                r0 = gs_softcap_tanh_log2_deriv(r0, softcap_log2, cd0);
                r1 = gs_softcap_tanh_log2_deriv(r1, softcap_log2, cd1);
                r2 = gs_softcap_tanh_log2_deriv(r2, softcap_log2, cd2);
                r3 = gs_softcap_tanh_log2_deriv(r3, softcap_log2, cd3);
            }
            float s0 = v0 ? r0 : -1e30f;
            float s1 = v1 ? r1 : -1e30f;
            float s2 = v0 ? r2 : -1e30f;
            float s3 = v1 ? r3 : -1e30f;
            tmax_hi = fmaxf(tmax_hi, fmaxf(s0, s1));
            tmax_lo = fmaxf(tmax_lo, fmaxf(s2, s3));
            float p0 = (vh && v0) ? fast_ex2_f32(s0 - L_hi) : 0.0f;
            float p1 = (vh && v1) ? fast_ex2_f32(s1 - L_hi) : 0.0f;
            float p2 = (vl && v0) ? fast_ex2_f32(s2 - L_lo) : 0.0f;
            float p3 = (vl && v1) ? fast_ex2_f32(s3 - L_lo) : 0.0f;
            pa[sub * 2 + 0] = f32x2_to_bf16x2(p0 * sc_o_hi, p1 * sc_o_hi);
            pa[sub * 2 + 1] = f32x2_to_bf16x2(p2 * sc_o_lo, p3 * sc_o_lo);
            if constexpr (SOFTCAP) {
                p_bf16[0][wn] = f32x2_to_bf16x2(p0 * cd0, p1 * cd1);
                p_bf16[1][wn] = f32x2_to_bf16x2(p2 * cd2, p3 * cd3);
            } else {
                p_bf16[0][wn] = f32x2_to_bf16x2(p0, p1);
                p_bf16[1][wn] = f32x2_to_bf16x2(p2, p3);
            }
        }
        uint32_t pt_off = static_cast<uint32_t>(gs_swz_bf16_pt<HM, BK>(st_r0 + (k16_off + k16) * 16, st_c) * 2);
        ptx_stmatrix_x4_trans_saddr(sPT_saddr + pt_off, pa[0], pa[1], pa[2], pa[3]);
    }
}

template <int HM, int BK, int K16_CNT>
__device__ __forceinline__ void gs_nv4_bwd_score_pt_half(
    const float (&s_acc)[4][K16_CNT * 2],
    const int32_t* __restrict__ sIdx_slot,
    const float* __restrict__ sScK_slot,
    uint32_t sPT_saddr,
    uint32_t (&p_bf16)[2][K16_CNT * 2],
    float& tmax_hi, float& tmax_lo,
    float q_mul_hi, float q_mul_lo,
    float sc_o_hi, float sc_o_lo,
    float L_hi, float L_lo,
    bool has_softcap, float softcap_log2,
    int k_row_base, int k16_off, int st_r0, int st_c, int w_hlen, int lane
) {
    int g = lane >> 2;
    int lt = lane & 3;
    bool vh = (g < w_hlen && L_hi > -1e20f);
    bool vl = (g + 8 < w_hlen && L_lo > -1e20f);
    tmax_hi = -1e30f;
    tmax_lo = -1e30f;
    if (!has_softcap) {
        gs_nv4_bwd_score_pt_body<HM, BK, K16_CNT, false>(
            s_acc, sIdx_slot, sScK_slot, sPT_saddr, p_bf16, tmax_hi, tmax_lo,
            q_mul_hi, q_mul_lo, sc_o_hi, sc_o_lo, L_hi, L_lo, softcap_log2,
            k_row_base, k16_off, st_r0, st_c, vh, vl, lt
        );
    } else {
        ptx_bar_warp_sync();
        gs_nv4_bwd_score_pt_body<HM, BK, K16_CNT, true>(
            s_acc, sIdx_slot, sScK_slot, sPT_saddr, p_bf16, tmax_hi, tmax_lo,
            q_mul_hi, q_mul_lo, sc_o_hi, sc_o_lo, L_hi, L_lo, softcap_log2,
            k_row_base, k16_off, st_r0, st_c, vh, vl, lt
        );
    }
    gs_quad_max_clamped(tmax_hi, tmax_lo, g, w_hlen);
}

// ----------------------------------------------------------------------------
// 3. Bank-Free Pipelined dK / dV Phase (D_real QMMA Tail-Skip + HM=128 4w||4w)
// ----------------------------------------------------------------------------

template <int HM, int BK, int D_PAD, int DKV_DW, bool SMALL_TILE = false>
__device__ __forceinline__ void gs_nv4_bwd_dkv_mat(
    const __nv_bfloat16* __restrict__ sA_mat,
    uint32_t sB_saddr,
    uint16_t* __restrict__ sOut_w, uint32_t sOut_w_saddr,
    __nv_bfloat16* __restrict__ out_base, const int32_t* __restrict__ sIdx_base,
    int H_k, int hk, int D_real, int kw, int dw, uint64_t pol_el, int lane
) {
    constexpr int TILE_C = SMALL_TILE ? 32 : 64;
    constexpr int STRIDE_E = SMALL_TILE ? 40 : 72;
    constexpr int NT2 = TILE_C / 16;
    constexpr int NH32 = (HM >= 32) ? (HM / 32) : 1;
    static_assert((D_PAD % TILE_C) == 0, "D_PAD must be a multiple of TILE_C");

    uint32_t qa0[NH32], qa1[NH32], qa2[NH32], qa3[NH32], sfa[NH32];
    if constexpr (HM == 16) {
        gs_quant_bf16_16x16_to_fp8<true>(sA_mat, kw * 16, lane, qa0[0], qa1[0], sfa[0]);
        qa2[0] = 0u;
        qa3[0] = 0u;
    } else {
        #pragma unroll
        for (int h32 = 0; h32 < NH32; ++h32) {
            gs_quant_bf16_16x32_to_fp8<HM, BK, true>(
                sA_mat, kw * 16, h32 * 32, lane, qa0[h32], qa1[h32], qa2[h32], qa3[h32], sfa[h32]
            );
        }
    }
    #pragma unroll 1
    for (int col_blk = dw * TILE_C; col_blk < D_PAD; col_blk += DKV_DW * TILE_C) {
        if (col_blk >= D_real) {
            return;
        }
        float t_acc[4][NT2 * 2] = {{0}};
        if constexpr (HM == 16) {
            gs_nv4_qmma_acc_from_fp8_smem<NT2, 16, true>(
                t_acc, sB_saddr, lane & 15, col_blk, D_real, qa0[0], qa1[0], 0u, 0u, sfa[0]
            );
        } else {
            #pragma unroll
            for (int h32 = 0; h32 < NH32; ++h32) {
                gs_nv4_qmma_acc_from_fp8_smem<NT2, HM>(
                    t_acc, sB_saddr, h32 * 32 + lane, col_blk, D_real, qa0[h32], qa1[h32], qa2[h32], qa3[h32], sfa[h32]
                );
            }
        }
        gs_scatter_bf16_16xN<TILE_C, STRIDE_E, true, 0>(
            t_acc, sOut_w, sOut_w_saddr, out_base, sIdx_base, H_k, hk, D_real, col_blk, pol_el, lane
        );
    }
}

template <int DK_PAD, int DV_PAD, int HM, int BK, int NWARP, bool SMALL_TILE = false>
__device__ __forceinline__ void gs_nv4_bwd_dkv_phase(
    const __nv_bfloat16* __restrict__ sdST,
    const __nv_bfloat16* __restrict__ sPT,
    uint32_t sQ8_saddr, uint32_t sdO8_saddr,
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
        if (valid_kw == 0u) {
            return;
        }
        if (is_dv == 0) {
            gs_nv4_bwd_dkv_mat<128, BK, DK_PAD, 2, SMALL_TILE>(
                sdST, sQ8_saddr, sOut_w, sOut_w_saddr, dK_out, &sIdx_slot[kw * 16], H_k, hk, D_k, kw, dw, pol_el, lane
            );
        } else {
            gs_nv4_bwd_dkv_mat<128, BK, DV_PAD, 2, SMALL_TILE>(
                sPT, sdO8_saddr, sOut_w, sOut_w_saddr, dV_out, &sIdx_slot[kw * 16], H_k, hk, D_v, kw, dw, pol_el, lane
            );
        }
        gs_scatter_bulk_drain();
    } else {
        constexpr int TOT_K16 = BK / 16;
        constexpr int DKV_DW  = (NWARP > TOT_K16) ? (NWARP / TOT_K16) : 1;
        constexpr int K16_PW  = (TOT_K16 > NWARP) ? (TOT_K16 / NWARP) : 1;
        int kw_base = (wid / DKV_DW) * K16_PW;
        int dw = wid - (wid / DKV_DW) * DKV_DW;
        bool any_done = false;
        #pragma unroll 1
        for (int sk = 0; sk < K16_PW; ++sk) {
            int kw = kw_base + sk;
            uint32_t valid_kw = __ballot_sync(0xffffffffu, (lane < 16) && (sIdx_slot[kw * 16 + lane] >= 0));
            if (valid_kw != 0u) {
                any_done = true;
                gs_nv4_bwd_dkv_mat<HM, BK, DK_PAD, DKV_DW, SMALL_TILE>(
                    sdST, sQ8_saddr, sOut_w, sOut_w_saddr, dK_out, &sIdx_slot[kw * 16], H_k, hk, D_k, kw, dw, pol_el, lane
                );
                gs_nv4_bwd_dkv_mat<HM, BK, DV_PAD, DKV_DW, SMALL_TILE>(
                    sPT, sdO8_saddr, sOut_w, sOut_w_saddr, dV_out, &sIdx_slot[kw * 16], H_k, hk, D_v, kw, dw, pol_el, lane
                );
            }
        }
        if (any_done) {
            gs_scatter_bulk_drain();
        }
    }
}

// ----------------------------------------------------------------------------
// 4. Unified Backward V3 Tile & CLC Driver (All 10 Buckets, Single-Pass & Bucketed)
// ----------------------------------------------------------------------------

template <int DK_PAD, int DV_PAD, int HM, int BK, int NTHR, int N_WARP_D, bool USE_CLC, bool BUCKETED>
__device__ __forceinline__ void attn_gs_nvfp4_bwd_tile(
    uint8_t* __restrict__ smem_raw, uint32_t sbase, int bid,
    const __nv_bfloat16* __restrict__ Q_bf16,
    const __nv_bfloat16* __restrict__ dO_bf16,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK4,
    const uint8_t* __restrict__ K_fp8, const float* __restrict__ K_sc8,
    const uint8_t* __restrict__ V_fp4, const uint8_t* __restrict__ SFV4, const float* __restrict__ V_sc8,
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
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap,
    int tok_lo, int tok_hi, int q_start, int q_count, int bkt_id, const float* __restrict__ Delta_in
) {
    using L = GsNv4BwdLayout<DK_PAD, DV_PAD, HM, BK, NTHR, N_WARP_D, USE_CLC>;
    uint8_t*       sQ8   = smem_raw + L::OFF_SQ8;
    uint8_t*       sdO8  = smem_raw + L::OFF_SDO8;
    uint8_t*       sK4   = smem_raw + L::OFF_SK4;
    uint8_t*       sV4   = smem_raw + L::OFF_SV4;
    uint8_t*       sK8   = smem_raw + L::OFF_SK8;
    __nv_bfloat16* sPT   = reinterpret_cast<__nv_bfloat16*>(smem_raw + L::OFF_SPT);
    __nv_bfloat16* sdST  = reinterpret_cast<__nv_bfloat16*>(smem_raw + L::OFF_SDST);
    float*         sRed  = reinterpret_cast<float*>(smem_raw + L::OFF_SRED);
    uint8_t*       sSFK  = smem_raw + L::OFF_SSFK;
    uint8_t*       sSFV  = smem_raw + L::OFF_SSFV;
    int32_t*       sIdx  = reinterpret_cast<int32_t*>(smem_raw + L::OFF_SIDX);
    float*         sScK  = reinterpret_cast<float*>(smem_raw + L::OFF_SSCK);
    float*         sScV  = reinterpret_cast<float*>(smem_raw + L::OFF_SSCV);
    float*         sScQ  = reinterpret_cast<float*>(smem_raw + L::OFF_SSCQ);
    float*         sScO  = reinterpret_cast<float*>(smem_raw + L::OFF_SSCO);
    float*         sL    = reinterpret_cast<float*>(smem_raw + L::OFF_SL);
    float*         sD    = reinterpret_cast<float*>(smem_raw + L::OFF_SD);
    volatile int32_t* sScan = reinterpret_cast<volatile int32_t*>(smem_raw + L::OFF_SSCAN);

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int t0   = lane & 1;
    int wm   = wid / L::GRP_M;
    int remw = wid - wm * L::GRP_M;
    int wk   = remw / N_WARP_D;
    int wd   = remw - wk * N_WARP_D;
    int w_h0 = wm * 16;

    GsBlockCoord bc = gs_decode_bwd_block_coord<HM>(bid, T, H_q, H_k, causal, q_start, q_count, bkt_id);
    int w_hlen  = gs_clamp_warp_hlen(bc.hm_len, w_h0);
    int ds_q    = (doc_start != nullptr) ? doc_start[bc.q_tok] : 0;
    int de_q    = (doc_end   != nullptr) ? doc_end[bc.q_tok]   : T;
    int min_win = (window_size > 0) ? (bc.q_tok - window_size + 1) : -1;
    const int32_t* idx_row = gs_idx_row_ptr(indices, idx_has_head, bc.q_tok, H_k, bc.hk, K_sp);

    int k_cursor = 0;
    int num_kb = (K_sp + BK - 1) / BK;

    if constexpr (BUCKETED) {
        int bkt_filled = gs_nv4_fill_bucket_slot<BK, NTHR>(
            sIdx, sScK, sScV, idx_row, K_sc8, V_sc8, k_cursor, K_sp, T, H_k, bc.hk,
            ds_q, de_q, causal, bc.q_tok, window_size, min_win, tok_lo, tok_hi, sScan, tid
        );
        if (bkt_filled == 0) {
            return;
        }
    } else if (num_kb > 0) {
        gs_load_idx_and_scales<BK>(
            sIdx, sScK, sScV, idx_row, K_sc8, V_sc8, 0, 0, tid, K_sp, T, H_k, bc.hk,
            ds_q, de_q, causal, bc.q_tok, window_size, min_win
        );
    }

    int dk_k64_base = (L::ASYM_320 || L::ASYM_576) ? ((wd == 0) ? 0 : (3 + (wd - 1) * 2)) : (wd * L::MAX_DK_K64);
    int dk_k64_cnt  = (L::ASYM_320 || L::ASYM_576) ? ((wd == 0) ? 3 : 2) : L::MAX_DK_K64;
    int dk_w0       = L::ASYM_320 ? (wd * 160) : (L::ASYM_576 ? ((wd < 2) ? (wd * 160) : (320 + (wd - 2) * 128)) : (wd * L::MAX_DK_W));
    int dk_cols_w   = L::ASYM_320 ? 160 : (L::ASYM_576 ? ((wd < 2) ? 160 : 128) : L::MAX_DK_W);
    int dq_col_lim  = (D_k < (dk_w0 + dk_cols_w)) ? D_k : (dk_w0 + dk_cols_w);
    int dv_k64_base = wd * L::DV_K64_W;

    float dq_acc[4][L::MAX_DQ_NT];
    bool any_act = false;

    {
        uint8_t* tmp_sfq  = sK4 + HM * L::DK_B;
        uint8_t* tmp_sfdo = sK4 + HM * L::DV_B;
        gs_nv4_quant_heads_dual<DK_PAD, HM, L::NWARP>(
            Q_bf16, sQ8, sScQ, sK4, tmp_sfq, bc.q_tok, H_q, bc.q_head_base, bc.hm_len, D_k, wid, lane
        );
        __syncthreads();

        int a_lr = lane & 15;
        int a_lc = ((lane >> 4) & 1) << 4;
        int sf_qrow = w_h0 + g + t0 * 8;
        uint32_t q_reg[L::MAX_DK_K64][4];
        uint32_t sfq_reg[L::MAX_DK_K64];
        #pragma unroll
        for (int k64 = 0; k64 < L::MAX_DK_K64; ++k64) {
            if (k64 < dk_k64_cnt) {
                int kk = dk_k64_base + k64;
                ptx_ldmatrix_x4_saddr(
                    q_reg[k64][0], q_reg[k64][1], q_reg[k64][2], q_reg[k64][3],
                    sbase + L::OFF_SK4 + gs_nv4_swz32(w_h0 + a_lr, kk * 32 + a_lc, HM)
                );
                sfq_reg[k64] = *reinterpret_cast<const uint32_t*>(tmp_sfq + sf_qrow * L::DK_SF + kk * 4);
            }
        }
        ptx_pdl_wait();
        __syncthreads();

        gs_nv4_quant_do_delta_dsink<DV_PAD, HM, L::NWARP>(
            dO_bf16, O_fwd, LSE_log2, sink, d_sink_f32, sdO8, sScO, sK4, tmp_sfdo, sL, sD,
            bc.q_tok, H_q, bc.q_head_base, bc.hm_len, D_v, wid, lane, BUCKETED ? Delta_in : nullptr
        );
        __syncthreads();

        uint32_t do_reg[L::DV_K64_W][4];
        uint32_t sfdo_reg[L::DV_K64_W];
        #pragma unroll
        for (int k64 = 0; k64 < L::DV_K64_W; ++k64) {
            int kk = dv_k64_base + k64;
            ptx_ldmatrix_x4_saddr(
                do_reg[k64][0], do_reg[k64][1], do_reg[k64][2], do_reg[k64][3],
                sbase + L::OFF_SK4 + gs_nv4_swz32(w_h0 + a_lr, kk * 32 + a_lc, HM)
            );
            sfdo_reg[k64] = *reinterpret_cast<const uint32_t*>(tmp_sfdo + sf_qrow * L::DV_SF + kk * 4);
        }
        __syncthreads();
        if (BUCKETED || num_kb > 0) {
            gs_nv4_gather_fp4_sf_async<BK, L::DK_B, L::DK_SF, NTHR>(sK4, sSFK, K_fp4, SFK4, sIdx, H_k, bc.hk, tid, D_k);
            ptx_cp_async_commit();
            ptx_cp_async_wait_all();
            __syncthreads();
        }

        #pragma unroll
        for (int dn = 0; dn < L::MAX_DQ_NT; ++dn) {
            dq_acc[0][dn] = 0.0f;
            dq_acc[1][dn] = 0.0f;
            dq_acc[2][dn] = 0.0f;
            dq_acc[3][dn] = 0.0f;
        }

        float sm_scale_eff  = sm_scale * GS_NV4_INV_PS2;
        float sm_scale_log2 = sm_scale_eff * LOG2E_F;
        float inv_softcap   = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
        float softcap_log2  = softcap * LOG2E_F;
        bool  has_softcap   = (softcap > 0.0f);
        float q_base_mul    = has_softcap ? (sm_scale_eff * inv_softcap) : sm_scale_log2;

        constexpr bool HOIST_ROW = (N_WARP_D <= 2);
        float h_sc_q_hi = 0.0f, h_sc_q_lo = 0.0f, h_sc_o_hi = 0.0f, h_sc_o_lo = 0.0f;
        float h_q_mul_hi = 0.0f, h_q_mul_lo = 0.0f, h_o_mul_hi = 0.0f, h_o_mul_lo = 0.0f;
        float h_L_hi = 0.0f, h_L_lo = 0.0f, h_D_hi = 0.0f, h_D_lo = 0.0f;
        if constexpr (HOIST_ROW) {
            h_sc_q_hi  = sScQ[w_h0 + g];
            h_sc_q_lo  = sScQ[w_h0 + g + 8];
            h_sc_o_hi  = sScO[w_h0 + g];
            h_sc_o_lo  = sScO[w_h0 + g + 8];
            h_q_mul_hi = h_sc_q_hi * q_base_mul;
            h_q_mul_lo = h_sc_q_lo * q_base_mul;
            h_o_mul_hi = h_sc_o_hi * GS_NV4_INV_PS2;
            h_o_mul_lo = h_sc_o_lo * GS_NV4_INV_PS2;
            h_L_hi     = sL[w_h0 + g];
            h_L_lo     = sL[w_h0 + g + 8];
            h_D_hi     = sD[w_h0 + g];
            h_D_lo     = sD[w_h0 + g + 8];
        }

        int st_r0 = wk * L::K_PER_W + (lane & 7) + ((lane >> 4) & 1) * 8;
        int st_c  = w_h0 + ((lane >> 3) & 1) * 8;
        uint64_t pol_el = ptx_createpolicy_l2_evict_last();
        uint16_t* sOut_w = reinterpret_cast<uint16_t*>(smem_raw + L::OFF_SV4) + wid * (L::SOUT_W_B / 2);
        uint32_t  sOut_w_saddr = sbase + L::OFF_SV4 + static_cast<uint32_t>(wid * L::SOUT_W_B);

        float* sRed_s  = L::ALIAS_SRED ? reinterpret_cast<float*>(sdST) : sRed;
        float* sRed_dp = L::ALIAS_SRED ? reinterpret_cast<float*>(sK4)  : sRed;
        float* sRed_dh = L::ALIAS_SRED
            ? (L::SEPARATE_DHDL ? reinterpret_cast<float*>(sK4 + L::NWARP * 1024) : reinterpret_cast<float*>(sK4))
            : (L::SEPARATE_DHDL ? reinterpret_cast<float*>(sK4) : sRed);
        int grp_id = wm * L::N_WARP_K + wk;
        int bar_id = grp_id + 1;

        for (int kb = 0; BUCKETED || (kb < num_kb); ++kb) {
            int cur = kb & 1;
            int nxt = cur ^ 1;
            gs_nv4_gather_fp4_sf_async<BK, L::DV_B, L::DV_SF, NTHR>(sV4, sSFV, V_fp4, SFV4, sIdx + cur * BK, H_k, bc.hk, tid, D_v);
            gs_gather_strip64_async<BK, DK_PAD, NTHR, true>(sK8, K_fp8, sIdx + cur * BK, H_k, bc.hk, tid, D_k);
            ptx_cp_async_commit();

            int bkt_nxt_filled = 0;
            if constexpr (BUCKETED) {
                if (k_cursor < K_sp) {
                    bkt_nxt_filled = gs_nv4_fill_bucket_slot<BK, NTHR>(
                        sIdx + nxt * BK, sScK + nxt * BK, sScV + nxt * BK,
                        idx_row, K_sc8, V_sc8, k_cursor, K_sp, T, H_k, bc.hk,
                        ds_q, de_q, causal, bc.q_tok, window_size, min_win, tok_lo, tok_hi, sScan, tid
                    );
                }
            } else if (kb + 1 < num_kb) {
                gs_load_idx_and_scales<BK>(
                    sIdx, sScK, sScV, idx_row, K_sc8, V_sc8, nxt, (kb + 1) * BK, tid, K_sp, T, H_k, bc.hk,
                    ds_q, de_q, causal, bc.q_tok, window_size, min_win
                );
            }

            float s_acc[4][L::N8_PER_W] = {{0}};
            gs_nv4_omma_tile_dyn<BK, L::MAX_DK_K64, L::DK_SF, L::K16_PER_W>(
                s_acc, q_reg, sfq_reg, sbase + L::OFF_SK4, sSFK, wk * L::K_PER_W, dk_k64_base, dk_k64_cnt, D_k, w_hlen, lane
            );

            float q_mul_hi = HOIST_ROW ? h_q_mul_hi : (sScQ[w_h0 + g] * q_base_mul);
            float q_mul_lo = HOIST_ROW ? h_q_mul_lo : (sScQ[w_h0 + g + 8] * q_base_mul);
            float sc_o_hi  = HOIST_ROW ? h_sc_o_hi  : sScO[w_h0 + g];
            float sc_o_lo  = HOIST_ROW ? h_sc_o_lo  : sScO[w_h0 + g + 8];
            float L_hi     = HOIST_ROW ? h_L_hi     : sL[w_h0 + g];
            float L_lo     = HOIST_ROW ? h_L_lo     : sL[w_h0 + g + 8];

            constexpr int P_K16 = (N_WARP_D == 1) ? L::K16_PER_W : 1;
            uint32_t p_bf16[2][P_K16 * 2];
            float tmax_hi = -1e30f;
            float tmax_lo = -1e30f;
            if constexpr (N_WARP_D == 1) {
                gs_nv4_bwd_score_pt_half<HM, BK, L::K16_PER_W>(
                    s_acc, sIdx + cur * BK, sScK + cur * BK, sbase + L::OFF_SPT, p_bf16, tmax_hi, tmax_lo,
                    q_mul_hi, q_mul_lo, sc_o_hi, sc_o_lo, L_hi, L_lo, has_softcap, softcap_log2,
                    wk * L::K_PER_W, 0, st_r0, st_c, w_hlen, lane
                );
            } else if constexpr (N_WARP_D == 2) {
                float s_half[4][2];
                gs_bwd_rs_wd2<L::ALIAS_SRED ? 1 : 2, false>(s_acc, s_half, sRed_s, grp_id, wd, bar_id, lane);
                gs_nv4_bwd_score_pt_half<HM, BK, 1>(
                    s_half, sIdx + cur * BK, sScK + cur * BK, sbase + L::OFF_SPT, p_bf16, tmax_hi, tmax_lo,
                    q_mul_hi, q_mul_lo, sc_o_hi, sc_o_lo, L_hi, L_lo, has_softcap, softcap_log2,
                    wk * 32, wd, st_r0, st_c, w_hlen, lane
                );
            } else {
                float s_half[4][2];
                gs_bwd_rs_wd4<false>(s_acc, s_half, sRed_s, grp_id, wd, bar_id, lane);
                if (wd < 2) {
                    gs_nv4_bwd_score_pt_half<HM, BK, 1>(
                        s_half, sIdx + cur * BK, sScK + cur * BK, sbase + L::OFF_SPT, p_bf16, tmax_hi, tmax_lo,
                        q_mul_hi, q_mul_lo, sc_o_hi, sc_o_lo, L_hi, L_lo, has_softcap, softcap_log2,
                        wk * 32, wd, st_r0, st_c, w_hlen, lane
                    );
                }
            }

            bool hi_act = (g < w_hlen)     && (tmax_hi > -1e20f) && (L_hi > -1e20f) && ((tmax_hi - L_hi) >= -18.0f);
            bool lo_act = (g + 8 < w_hlen) && (tmax_lo > -1e20f) && (L_lo > -1e20f) && ((tmax_lo - L_lo) >= -18.0f);
            bool w_act  = (w_hlen > 0) && (hi_act || lo_act);

            ptx_cp_async_wait_all();
            bool cta_act = ptx_bar_cta_red_or_pred(w_act);
            bool has_nxt = BUCKETED ? (bkt_nxt_filled > 0) : (kb + 1 < num_kb);

            if (cta_act) {
                any_act = true;
                float dp_acc[4][L::N8_PER_W] = {{0}};
                gs_nv4_omma_tile_dyn<BK, L::DV_K64_W, L::DV_SF, L::K16_PER_W>(
                    dp_acc, do_reg, sfdo_reg, sbase + L::OFF_SV4, sSFV, wk * L::K_PER_W, dv_k64_base, L::DV_K64_W, D_v, w_hlen, lane
                );
                float sc_q_hi  = HOIST_ROW ? h_sc_q_hi  : sScQ[w_h0 + g];
                float sc_q_lo  = HOIST_ROW ? h_sc_q_lo  : sScQ[w_h0 + g + 8];
                float o_mul_hi = HOIST_ROW ? h_o_mul_hi : (sScO[w_h0 + g] * GS_NV4_INV_PS2);
                float o_mul_lo = HOIST_ROW ? h_o_mul_lo : (sScO[w_h0 + g + 8] * GS_NV4_INV_PS2);
                float D_hi     = HOIST_ROW ? h_D_hi     : sD[w_h0 + g];
                float D_lo     = HOIST_ROW ? h_D_lo     : sD[w_h0 + g + 8];
                if constexpr (N_WARP_D == 1 && L::K16_PER_W == 1) {
                    float dh[4];
                    float dl[4];
                    gs_nv4_bwd_ds_half<HM, BK, 1>(
                        dp_acc, p_bf16, sScK + cur * BK, sScV + cur * BK, sbase + L::OFF_SDST, dh, dl,
                        sc_q_hi, sc_q_lo, o_mul_hi, o_mul_lo, D_hi, D_lo, sm_scale, wk * 16, 0, st_r0, st_c, lane
                    );
                    if (w_hlen > 0) {
                        uint32_t da0, da1, sfds;
                        gs_quant_f32_row4_to_fp8_frag(dh, dl, lane, t0, da0, da1, sfds);
                        gs_nv4_qmma_acc_from_fp8_smem<L::MAX_DQ_NT2, BK, true>(
                            dq_acc, sbase + L::OFF_SK8, wk * 16 + (lane & 15), dk_w0, dq_col_lim, da0, da1, 0u, 0u, sfds
                        );
                    }
                } else {
                    float dh[8];
                    float dl[8];
                    if constexpr (N_WARP_D == 1) {
                        gs_nv4_bwd_ds_half<HM, BK, 2>(
                            dp_acc, p_bf16, sScK + cur * BK, sScV + cur * BK, sbase + L::OFF_SDST, dh, dl,
                            sc_q_hi, sc_q_lo, o_mul_hi, o_mul_lo, D_hi, D_lo, sm_scale, wk * 32, 0, st_r0, st_c, lane
                        );
                    } else if constexpr (N_WARP_D == 2) {
                        float dp_half[4][2];
                        gs_bwd_rs_wd2<2, false>(dp_acc, dp_half, sRed_dp, grp_id, wd, bar_id, lane);
                        float dh_h[4], dl_h[4];
                        gs_nv4_bwd_ds_half<HM, BK, 1>(
                            dp_half, p_bf16, sScK + cur * BK, sScV + cur * BK, sbase + L::OFF_SDST, dh_h, dl_h,
                            sc_q_hi, sc_q_lo, o_mul_hi, o_mul_lo, D_hi, D_lo, sm_scale, wk * 32, wd, st_r0, st_c, lane
                        );
                        gs_bwd_exch_dhdl_wd2<!L::SEPARATE_DHDL>(dh_h, dl_h, dh, dl, sRed_dh, grp_id, wd, bar_id, lane);
                    } else {
                        float dp_half[4][2];
                        gs_bwd_rs_wd4<false>(dp_acc, dp_half, sRed_dp, grp_id, wd, bar_id, lane);
                        float dh_h[4], dl_h[4];
                        if (wd < 2) {
                            gs_nv4_bwd_ds_half<HM, BK, 1>(
                                dp_half, p_bf16, sScK + cur * BK, sScV + cur * BK, sbase + L::OFF_SDST, dh_h, dl_h,
                                sc_q_hi, sc_q_lo, o_mul_hi, o_mul_lo, D_hi, D_lo, sm_scale, wk * 32, wd, st_r0, st_c, lane
                            );
                        }
                        gs_bwd_exch_dhdl_wd4<!L::SEPARATE_DHDL>(dh_h, dl_h, dh, dl, sRed_dh, grp_id, wd, bar_id, lane);
                    }
                    if (w_hlen > 0) {
                        uint32_t da0, da1, da2, da3, sfds;
                        gs_quant_f32_row8_to_fp8_frag(dh, dl, lane, t0, da0, da1, da2, da3, sfds);
                        gs_nv4_qmma_acc_from_fp8_smem<L::MAX_DQ_NT2, BK>(
                            dq_acc, sbase + L::OFF_SK8, wk * 32 + lane, dk_w0, dq_col_lim, da0, da1, da2, da3, sfds
                        );
                    }
                }
                __syncthreads();
                if (has_nxt) {
                    gs_nv4_gather_fp4_sf_async<BK, L::DK_B, L::DK_SF, NTHR>(sK4, sSFK, K_fp4, SFK4, sIdx + nxt * BK, H_k, bc.hk, tid, D_k);
                    ptx_cp_async_commit();
                }
                gs_nv4_bwd_dkv_phase<DK_PAD, DV_PAD, HM, BK, L::NWARP, L::SMALL_DKV_TILE>(
                    sdST, sPT, sbase + L::OFF_SQ8, sbase + L::OFF_SDO8, sOut_w, sOut_w_saddr,
                    dK_out, dV_out, sIdx + cur * BK, H_k, bc.hk, D_k, D_v, wid, lane, pol_el
                );
            } else if (has_nxt) {
                gs_nv4_gather_fp4_sf_async<BK, L::DK_B, L::DK_SF, NTHR>(sK4, sSFK, K_fp4, SFK4, sIdx + nxt * BK, H_k, bc.hk, tid, D_k);
                ptx_cp_async_commit();
            }
            if (!has_nxt) {
                if constexpr (BUCKETED) {
                    break;
                }
            } else {
                ptx_cp_async_wait_all();
                __syncthreads();
            }
        }
    }

    gs_nv4_bwd_dq_epilogue<L::MAX_DK_W, L::N_WARP_M, L::N_WARP_K, N_WARP_D, L::OFF_CLC, BUCKETED>(
        smem_raw, dQ_out, dq_acc, bc.q_tok, H_q, bc.q_head_base, w_h0, w_hlen,
        dk_w0, dk_cols_w, D_k, wid, wm, wk, wd, lane, any_act
    );
}

template <int DK_PAD, int DV_PAD, int HM, int BK, int NTHR, int N_WARP_D, bool USE_CLC = false>
__device__ __forceinline__ void attn_gs_nvfp4_bwd_core(
    const __nv_bfloat16* __restrict__ Q_bf16,
    const __nv_bfloat16* __restrict__ dO_bf16,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK4,
    const uint8_t* __restrict__ K_fp8, const float* __restrict__ K_sc8,
    const uint8_t* __restrict__ V_fp4, const uint8_t* __restrict__ SFV4, const float* __restrict__ V_sc8,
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
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap,
    int tok_lo, int tok_hi, int q_start, int q_count, int bkt_id, const float* __restrict__ Delta_in
) {
    ptx_pragma_mma_throughput();
    using L = GsNv4BwdLayout<DK_PAD, DV_PAD, HM, BK, NTHR, N_WARP_D, USE_CLC>;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    uint32_t clc_base = sbase + static_cast<uint32_t>(L::OFF_CLC);
    uint32_t* clc_meta = reinterpret_cast<uint32_t*>(smem_raw + L::OFF_CLC + 48);
    if constexpr (USE_CLC) {
        gs_nv4_clc_init<NTHR>(clc_base, clc_meta, threadIdx.x);
    }
    int bid = static_cast<int>(blockIdx.x);
    if (Delta_in == nullptr) {
        while (bid >= 0) {
            attn_gs_nvfp4_bwd_tile<DK_PAD, DV_PAD, HM, BK, NTHR, N_WARP_D, USE_CLC, false>(
                smem_raw, sbase, bid,
                Q_bf16, dO_bf16, K_fp4, SFK4, K_fp8, K_sc8, V_fp4, SFV4, V_sc8,
                indices, LSE_log2, O_fwd, sink, d_sink_f32, doc_start, doc_end, dQ_out, dK_out, dV_out,
                T, H_q, H_k, D_k, D_v, K_sp, idx_has_head, causal, window_size, sm_scale, softcap,
                tok_lo, tok_hi, q_start, q_count, bkt_id, Delta_in
            );
            if constexpr (!USE_CLC) {
                break;
            }
            __syncthreads();
            bid = gs_nv4_clc_next<NTHR>(clc_base, clc_meta, threadIdx.x);
        }
    } else {
        while (bid >= 0) {
            attn_gs_nvfp4_bwd_tile<DK_PAD, DV_PAD, HM, BK, NTHR, N_WARP_D, USE_CLC, true>(
                smem_raw, sbase, bid,
                Q_bf16, dO_bf16, K_fp4, SFK4, K_fp8, K_sc8, V_fp4, SFV4, V_sc8,
                indices, LSE_log2, O_fwd, sink, d_sink_f32, doc_start, doc_end, dQ_out, dK_out, dV_out,
                T, H_q, H_k, D_k, D_v, K_sp, idx_has_head, causal, window_size, sm_scale, softcap,
                tok_lo, tok_hi, q_start, q_count, bkt_id, Delta_in
            );
            if constexpr (!USE_CLC) {
                break;
            }
            __syncthreads();
            bid = gs_nv4_clc_next<NTHR>(clc_base, clc_meta, threadIdx.x);
        }
    }
    ptx_pdl_wait();
    ptx_pdl_launch_dependents();
}
