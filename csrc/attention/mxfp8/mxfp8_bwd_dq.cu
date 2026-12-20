// SM121A (Blackwell GB10) Zero-Transpose 3D-TMA Warp-Specialized CLC MXFP8 Flex-Attention Backward dQ.
// Reuses forward-packed 2D-32x32 Q, K, V plus single-packed dO (ZERO transposed buffers!).
// Uses QMMA.SF.16832 + LDSM.8.MT1616.2 + producer-preloaded sSFK/sSFV + coalesced float2 LD_ht + CLC + PDL.
// Supports ALL 13 general decoupled MLA buckets (DK_PAD<=576, DV_PAD<=512).

#include "attention/mxfp8/mxfp8_common.cuh"

// Fused single-pass score masking/softcap + P (bf16x2) + unified log2 max-delta (0 SHFLs, FFMA + SFU interleaved!).
template <int BK_NT>
__device__ __forceinline__ float mxfp8_bwd_dq_softmax_p(
    const float (&s_acc)[4][BK_NT], uint32_t (&p_bf16)[2][BK_NT],
    bool fast_fma, bool is_full, bool has_softcap,
    int k0, int r_hi, int r_lo, int T, int causal, int window_size,
    float sm_scale, float sm_scale_log2, float softcap, float L_hi, float L_lo,
    const int32_t* doc_start, const int32_t* doc_end, int lt
) {
    float tmax_d = -1e30f;
    float nL_hi = -L_hi;
    float nL_lo = -L_lo;
    if (__builtin_expect(fast_fma, 1)) {
        #pragma unroll
        for (int wn = 0; wn < BK_NT; ++wn) {
            float d0 = __fmaf_rn(s_acc[0][wn], sm_scale_log2, nL_hi);
            float d1 = __fmaf_rn(s_acc[1][wn], sm_scale_log2, nL_hi);
            float d2 = __fmaf_rn(s_acc[2][wn], sm_scale_log2, nL_lo);
            float d3 = __fmaf_rn(s_acc[3][wn], sm_scale_log2, nL_lo);
            tmax_d = fmaxf(tmax_d, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
            p_bf16[0][wn] = f32x2_to_bf16x2(fast_ex2_f32(d0), fast_ex2_f32(d1));
            p_bf16[1][wn] = f32x2_to_bf16x2(fast_ex2_f32(d2), fast_ex2_f32(d3));
        }
        return tmax_d;
    }
    ptx_compiler_barrier();
    int ds_h = (doc_start != nullptr && r_hi < T) ? doc_start[r_hi] : 0;
    int de_h = (doc_end   != nullptr && r_hi < T) ? doc_end[r_hi]   : T;
    int ds_l = (doc_start != nullptr && r_lo < T) ? doc_start[r_lo] : 0;
    int de_l = (doc_end   != nullptr && r_lo < T) ? doc_end[r_lo]   : T;
    float sc_cap       = has_softcap ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float softcap_log2 = has_softcap ? (softcap * LOG2E_F) : 0.0f;
    #pragma unroll
    for (int wn = 0; wn < BK_NT; ++wn) {
        float s0;
        float s1;
        float s2;
        float s3;
        float cd0 = 1.0f;
        float cd1 = 1.0f;
        float cd2 = 1.0f;
        float cd3 = 1.0f;
        if (has_softcap) {
            float th0 = fast_tanh_f32(s_acc[0][wn] * sc_cap);
            float th1 = fast_tanh_f32(s_acc[1][wn] * sc_cap);
            float th2 = fast_tanh_f32(s_acc[2][wn] * sc_cap);
            float th3 = fast_tanh_f32(s_acc[3][wn] * sc_cap);
            s0 = softcap_log2 * th0;
            s1 = softcap_log2 * th1;
            s2 = softcap_log2 * th2;
            s3 = softcap_log2 * th3;
            cd0 = fmaf(-th0, th0, 1.0f);
            cd1 = fmaf(-th1, th1, 1.0f);
            cd2 = fmaf(-th2, th2, 1.0f);
            cd3 = fmaf(-th3, th3, 1.0f);
        } else {
            s0 = s_acc[0][wn] * sm_scale_log2;
            s1 = s_acc[1][wn] * sm_scale_log2;
            s2 = s_acc[2][wn] * sm_scale_log2;
            s3 = s_acc[3][wn] * sm_scale_log2;
        }
        if (!is_full) {
            int kc0 = k0 + wn * 8 + (lt << 1);
            s0 = attn_apply_mask_fwd(s0, r_hi, kc0,     ds_h, de_h, T, causal, window_size, -1e30f);
            s1 = attn_apply_mask_fwd(s1, r_hi, kc0 + 1, ds_h, de_h, T, causal, window_size, -1e30f);
            s2 = attn_apply_mask_fwd(s2, r_lo, kc0,     ds_l, de_l, T, causal, window_size, -1e30f);
            s3 = attn_apply_mask_fwd(s3, r_lo, kc0 + 1, ds_l, de_l, T, causal, window_size, -1e30f);
        }
        float d0 = s0 + nL_hi;
        float d1 = s1 + nL_hi;
        float d2 = s2 + nL_lo;
        float d3 = s3 + nL_lo;
        tmax_d = fmaxf(tmax_d, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
        p_bf16[0][wn] = f32x2_to_bf16x2(fast_ex2_f32(d0) * cd0, fast_ex2_f32(d1) * cd1);
        p_bf16[1][wn] = f32x2_to_bf16x2(fast_ex2_f32(d2) * cd2, fast_ex2_f32(d3) * cd3);
    }
    return tmax_d;
}

// Low-register producer loop (bit-packed state + async cp.async.ca scales + QDO_MODE aliasing + PREEXIT).
template <
    int DK_PAD, int DV_PAD, int BQ, int BK, int N_K, int N_V,
    int STRIP_K, int STRIP_V, int QDO_MODE,
    uint32_t SK_OFF, uint32_t SV_OFF, uint32_t SF_OFF, uint32_t SFK_SMEM_U32, uint32_t MB_OFF
>
__device__ __forceinline__ void mxfp8_bwd_dq_producer_loop(
    const PtxTensorMap* tmap_q, const PtxTensorMap* tmap_do,
    const PtxTensorMap* tmap_k, const PtxTensorMap* tmap_v,
    const uint32_t* __restrict__ SFK32, const uint32_t* __restrict__ SFV32,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    uint8_t* smem_raw, uint32_t smem_base,
    int T, int H_q, int H_k, int causal, int window_size
) {
    constexpr int BK_K32       = BK / 32;
    constexpr int Q_TILE_B     = BQ * DK_PAD;
    constexpr int DO_TILE_B    = BQ * DV_PAD;
    constexpr int K_TILE_B     = BK * DK_PAD;
    constexpr int V_TILE_B     = BK * DV_PAD;
    constexpr int DK_STRIPS    = DK_PAD / STRIP_K;
    constexpr int DV_STRIPS    = DV_PAD / STRIP_V;
    constexpr int Q_STRIP_B    = BQ * STRIP_K;
    constexpr int DO_STRIP_B   = BQ * STRIP_V;
    constexpr int K_STRIP_B    = BK * STRIP_K;
    constexpr int V_STRIP_B    = BK * STRIP_V;
    constexpr int SFK_U32_R        = (DK_PAD / 32 + 3) / 4;
    constexpr int SFV_U32_R        = (DV_PAD / 32 + 3) / 4;
    constexpr uint32_t MB_K_F_OFF  = MB_OFF + 32u;
    constexpr uint32_t MB_K_E_OFF  = MB_K_F_OFF + N_K * 8u;
    constexpr uint32_t MB_V_F_OFF  = MB_K_E_OFF + N_K * 8u;
    constexpr uint32_t MB_V_E_OFF  = MB_V_F_OFF + N_V * 8u;
    constexpr uint32_t CLC_OFF     = ((MB_V_E_OFF + N_V * 8u) + 15u) & ~15u;
    constexpr bool ALIAS_Q         = (QDO_MODE == 1 || QDO_MODE == 3);

    uint32_t clc_base    = smem_base + CLC_OFF;
    int* clc_tid_ptr     = reinterpret_cast<int*>(smem_raw + CLC_OFF + 80u);

    int G = H_q / H_k;
    ptx_pdl_wait();
    int tile_id = static_cast<int>(blockIdx.x);
    if (ptx_elect_sync()) {
        attn_clc_producer_start(clc_base, clc_tid_ptr, tile_id);
    }
    ptx_bar_warp_sync();

    // Bit-packed producer state: [0..3] k_ep_mask, [4..7] v_ep_mask, [8] q_ep, [9] do_ep,
    // [10] not_first, [12..15] clc_p0/p1/done_p0/p1, [16] seq_bit, [17] seq_gt0, [18..19] k_st, [20..21] v_st
    uint32_t ep_bits = 0u;
    int kv_issued = 0;
    while (tile_id >= 0) {
        int hq;
        int hk;
        int qt;
        attn_decode_q_tile_lpt(tile_id, (T + BQ - 1) / BQ, G, causal, hq, hk, qt);
        int q0 = qt * BQ;
        int kt_start;
        int kt_end;
        attn_compute_k_range<BQ, BK>(q0, T, (T + BK - 1) / BK, causal, window_size, doc_start, doc_end, kt_start, kt_end);
        if (ptx_elect_sync()) {
            {
                uint64_t l2_ef = ptx_createpolicy_l2_evict_first();
                if constexpr (ALIAS_Q) {
                    if constexpr (QDO_MODE == 3) {
                        if (ep_bits & (1u << 10)) {
                            ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 24u, (ep_bits >> 9) & 1u);
                            ep_bits ^= (1u << 9);
                        }
                    }
                    #pragma unroll
                    for (int s = 0; s < N_K; ++s) {
                        if (kv_issued > s) {
                            ptx_mbar_wait_parity_acquire_cta(smem_base + MB_K_E_OFF + s * 8u, (ep_bits >> s) & 1u);
                            ep_bits ^= (1u << s);
                        }
                    }
                    #pragma unroll
                    for (int s = 0; s < N_V; ++s) {
                        if (kv_issued > s) {
                            ptx_mbar_wait_parity_acquire_cta(smem_base + MB_V_E_OFF + s * 8u, (ep_bits >> (4 + s)) & 1u);
                            ep_bits ^= (1u << (4 + s));
                        }
                    }
                    kv_issued = 0;
                    ep_bits &= ~(0xFu << 18);
                    ptx_mbar_arrive_expect_tx_release_cta(smem_base + MB_OFF, Q_TILE_B);
                    mxfp8_tma_load_strips<DK_STRIPS, STRIP_K, Q_STRIP_B>(smem_base + DO_TILE_B, tmap_q, hq, q0, smem_base + MB_OFF, l2_ef);
                    ptx_mbar_arrive_expect_tx_release_cta(smem_base + MB_OFF + 16u, DO_TILE_B);
                    mxfp8_tma_load_strips<DV_STRIPS, STRIP_V, DO_STRIP_B>(smem_base, tmap_do, hq, q0, smem_base + MB_OFF + 16u, l2_ef);
                    ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 8u, (ep_bits >> 8) & 1u);
                    ep_bits ^= (1u << 8);
                    if constexpr (QDO_MODE == 1) {
                        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 24u, (ep_bits >> 9) & 1u);
                        ep_bits ^= (1u << 9);
                    }
                } else {
                    if (ep_bits & (1u << 10)) {
                        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 8u,  (ep_bits >> 8) & 1u);
                        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 24u, (ep_bits >> 9) & 1u);
                        ep_bits ^= (3u << 8);
                    }
                    ptx_mbar_arrive_expect_tx_release_cta(smem_base + MB_OFF, Q_TILE_B);
                    mxfp8_tma_load_strips<DK_STRIPS, STRIP_K, Q_STRIP_B>(smem_base + DO_TILE_B, tmap_q, hq, q0, smem_base + MB_OFF, l2_ef);
                    ptx_mbar_arrive_expect_tx_release_cta(smem_base + MB_OFF + 16u, DO_TILE_B);
                    mxfp8_tma_load_strips<DV_STRIPS, STRIP_V, DO_STRIP_B>(smem_base, tmap_do, hq, q0, smem_base + MB_OFF + 16u, l2_ef);
                }
            }

            uint64_t l2_hot = ptx_createpolicy_l2_evict_last();
            int n_t32 = (T + 31) >> 5;
            for (int kt = kt_start; kt < kt_end; ++kt) {
                int k0 = kt * BK;
                int ks = (N_K == 1) ? 0 : ((N_K == 2) ? (kv_issued & 1) : static_cast<int>((ep_bits >> 18) & 3u));
                if (kv_issued >= N_K) {
                    ptx_mbar_wait_parity_acquire_cta(smem_base + MB_K_E_OFF + ks * 8u, (ep_bits >> ks) & 1u);
                    ep_bits ^= (1u << ks);
                }
                mxfp8_prod_copy_sf_async<BK_K32, SFK_U32_R>(
                    reinterpret_cast<uint32_t*>(smem_raw + SF_OFF) + ks * BK_K32 * SFK_U32_R, SFK32, hk, k0, n_t32, l2_hot
                );
                uint32_t mb_kf = smem_base + MB_K_F_OFF + ks * 8u;
                ptx_cp_async_mbar_arrive_noinc(mb_kf);
                ptx_mbar_arrive_expect_tx_release_cta(mb_kf, K_TILE_B);
                mxfp8_tma_load_strips<DK_STRIPS, STRIP_K, K_STRIP_B>(
                    smem_base + SK_OFF + ks * K_TILE_B, tmap_k, hk, k0, mb_kf, l2_hot
                );
                if constexpr (N_K == 3) {
                    uint32_t nk = static_cast<uint32_t>((ks + 1 == N_K) ? 0 : (ks + 1));
                    ep_bits = (ep_bits & ~(3u << 18)) | (nk << 18);
                }

                int vs = (N_V == 1) ? 0 : ((N_V == 2) ? (kv_issued & 1) : static_cast<int>((ep_bits >> 20) & 3u));
                if (kv_issued >= N_V) {
                    ptx_mbar_wait_parity_acquire_cta(smem_base + MB_V_E_OFF + vs * 8u, (ep_bits >> (4 + vs)) & 1u);
                    ep_bits ^= (1u << (4 + vs));
                }
                mxfp8_prod_copy_sf_async<BK_K32, SFV_U32_R>(
                    reinterpret_cast<uint32_t*>(smem_raw + SF_OFF) + SFK_SMEM_U32 + vs * BK_K32 * SFV_U32_R,
                    SFV32, hk, k0, n_t32, l2_hot
                );
                uint32_t mb_vf = smem_base + MB_V_F_OFF + vs * 8u;
                ptx_cp_async_mbar_arrive_noinc(mb_vf);
                ptx_mbar_arrive_expect_tx_release_cta(mb_vf, V_TILE_B);
                mxfp8_tma_load_strips<DV_STRIPS, STRIP_V, V_STRIP_B>(
                    smem_base + SV_OFF + vs * V_TILE_B, tmap_v, hk, k0, mb_vf, l2_hot
                );
                if constexpr (N_V == 3) {
                    uint32_t nv = static_cast<uint32_t>((vs + 1 == N_V) ? 0 : (vs + 1));
                    ep_bits = (ep_bits & ~(3u << 20)) | (nv << 20);
                }
                ++kv_issued;
            }
            ep_bits |= (1u << 10);
        }
        ptx_bar_warp_sync();
        int seq_t = static_cast<int>(((ep_bits >> 16) & 1u) | (((ep_bits >> 17) & 1u) << 1));
        uint32_t cp0 = (ep_bits >> 12) & 1u;
        uint32_t cp1 = (ep_bits >> 13) & 1u;
        uint32_t dp0 = (ep_bits >> 14) & 1u;
        uint32_t dp1 = (ep_bits >> 15) & 1u;
        tile_id = attn_clc_producer_next(clc_base, clc_tid_ptr, seq_t, cp0, cp1, dp0, dp1);
        ep_bits = (ep_bits & ~0x0003F000u)
            | (cp0 << 12) | (cp1 << 13) | (dp0 << 14) | (dp1 << 15)
            | (static_cast<uint32_t>(seq_t & 1) << 16) | (1u << 17);
    }
    ptx_pdl_launch_dependents();
}

// QDO_MODE == 0: dedicated sdO + sQ (Q_IN_REG=0, DO_IN_REG=0).
// QDO_MODE == 1: sdO + sQ aliased onto sK+sV (0B dedicated Q/dO SMEM, Q_IN_REG=1, DO_IN_REG=1).
// QDO_MODE == 2: dedicated sdO + sQ loaded into q_reg & do_reg immediately (0 tile drain!).
// QDO_MODE == 3: dedicated sdO (DO_IN_REG=0), sQ aliased onto sK+sV (Q_IN_REG=1).
// QDO_MODE == 4: dedicated sdO + sQ (Q_IN_REG=1, DO_IN_REG=0, 0 tile drain!).
template <
    int DK_PAD, int DV_PAD, int BQ, int BK, int N_K, int N_V,
    int WARP_M, int WARP_D, int STRIP_K, int STRIP_V, int QDO_MODE,
    int NTHR, int MINCTA, int REGP, int REGC
>
__device__ __forceinline__ void mxfp8_bwd_dq_tma_impl(
    const PtxTensorMap* tmap_q,
    const PtxTensorMap* tmap_do,
    const PtxTensorMap* tmap_k,
    const PtxTensorMap* tmap_v,
    const uint32_t* __restrict__ SFQ32,
    const uint32_t* __restrict__ SFdO32,
    const uint32_t* __restrict__ SFK32,
    const uint32_t* __restrict__ SFV32,
    const float2* __restrict__ LD_ht,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    int T, int T_pad, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    static_assert(AttnRegPoolGuard<NTHR, MINCTA, WARP_M * WARP_D, REGP, REGC>::ok, "Reg pool guard");
    ptx_pragma_mma_throughput();

    using WDK = Mxfp8WarpDim<DK_PAD, WARP_D>;
    using WDV = Mxfp8WarpDim<DV_PAD, WARP_D>;
    constexpr bool Q_IN_REG    = (QDO_MODE >= 1);
    constexpr bool DO_IN_REG   = (QDO_MODE == 1 || QDO_MODE == 2);
    constexpr bool ALIAS_Q     = (QDO_MODE == 1 || QDO_MODE == 3);
    constexpr int N_CWARPS     = WARP_M * WARP_D;
    constexpr int DK_K32       = WDK::K32_MAX;
    constexpr int DV_K32       = WDV::K32_MAX;
    constexpr int DK_NT        = WDK::NT_MAX;
    constexpr int BK_NT        = BK / 8;
    constexpr int BK_NT2       = BK / 16;
    constexpr int BK_K32       = BK / 32;
    constexpr int Q_TILE_B     = BQ * DK_PAD;
    constexpr int DO_TILE_B    = BQ * DV_PAD;
    constexpr int K_TILE_B     = BK * DK_PAD;
    constexpr int V_TILE_B     = BK * DV_PAD;
    constexpr int QDO_SMEM_B   = (QDO_MODE == 1) ? 0 : ((QDO_MODE == 3) ? DO_TILE_B : (DO_TILE_B + Q_TILE_B));
    constexpr int KV_SMEM_B    = N_K * K_TILE_B + N_V * V_TILE_B;
    static_assert(QDO_MODE != 1 || (DO_TILE_B + Q_TILE_B) <= KV_SMEM_B, "sQ+sdO alias exceeds sK+sV");
    static_assert(QDO_MODE != 3 || Q_TILE_B <= KV_SMEM_B, "sQ alias exceeds sK+sV");
    constexpr int SFK_U32_R    = WDK::SF_U32_R;
    constexpr int SFV_U32_R    = WDV::SF_U32_R;
    constexpr int N_SFK_WARP   = WDK::N_SF;
    constexpr int N_SFV_WARP   = WDV::N_SF;
    constexpr int SFK_SMEM_U32 = ((N_K * BK_K32 * SFK_U32_R + 3) & ~3);
    constexpr int SFV_SMEM_U32 = ((N_V * BK_K32 * SFV_U32_R + 3) & ~3);
    constexpr int SF_SMEM_B    = (SFK_SMEM_U32 + SFV_SMEM_U32) * 4;
    constexpr int SMEM_LIM     = (MINCTA == 2) ? 50176 : 101376;
    constexpr uint32_t SK_OFF  = static_cast<uint32_t>(QDO_SMEM_B);
    constexpr uint32_t SV_OFF  = SK_OFF + static_cast<uint32_t>(N_K * K_TILE_B);
    constexpr uint32_t SF_OFF  = SV_OFF + static_cast<uint32_t>(N_V * V_TILE_B);
    constexpr uint32_t RED_OFF = SF_OFF + static_cast<uint32_t>(SF_SMEM_B);
    constexpr int AVAIL_RED    = SMEM_LIM - static_cast<int>((RED_OFF + 127u) & ~127u) - 256;
    using RedPlan = Mxfp8RedPlan<WARP_M, WARP_D, BK_NT, AVAIL_RED>;
    constexpr int RED_B        = RedPlan::RED_B;
    constexpr uint32_t MB_OFF  = (RED_OFF + static_cast<uint32_t>(RED_B) + 127u) & ~127u;
    constexpr uint32_t CLC_OFF = ((MB_OFF + 32u + (N_K + N_V) * 16u) + 15u) & ~15u;
    static_assert(static_cast<int>(MB_OFF) + 256 <= SMEM_LIM, "SMEM exceeds SM121A limit");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t smem_base = ptx_smem_u32(smem_raw);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    if (tid == 0) {
        uint32_t mb_q_full  = smem_base + MB_OFF;
        uint32_t mb_k_full  = mb_q_full + 32u;
        uint32_t mb_k_empty = mb_k_full + N_K * 8u;
        uint32_t mb_v_full  = mb_k_empty + N_K * 8u;
        uint32_t mb_v_empty = mb_v_full + N_V * 8u;
        ptx_mbar_init(mb_q_full, 1u);
        ptx_mbar_init(mb_q_full + 8u, N_CWARPS);
        ptx_mbar_init(mb_q_full + 16u, 1u);
        ptx_mbar_init(mb_q_full + 24u, N_CWARPS);
        #pragma unroll
        for (int s = 0; s < N_K; ++s) {
            ptx_mbar_init(mb_k_full + s * 8u, 2u);
            ptx_mbar_init(mb_k_empty + s * 8u, N_CWARPS);
        }
        #pragma unroll
        for (int s = 0; s < N_V; ++s) {
            ptx_mbar_init(mb_v_full + s * 8u, 2u);
            ptx_mbar_init(mb_v_empty + s * 8u, N_CWARPS);
        }
        attn_clc_init(smem_base + CLC_OFF, N_CWARPS);
        ptx_fence_mbarrier_init_cluster();
    }
    __syncthreads();

    if (wid >= N_CWARPS) {
        ptx_setmaxnreg_dec<REGP>();
        if (wid == N_CWARPS) {
            mxfp8_bwd_dq_producer_loop<
                DK_PAD, DV_PAD, BQ, BK, N_K, N_V, STRIP_K, STRIP_V, QDO_MODE,
                SK_OFF, SV_OFF, SF_OFF, SFK_SMEM_U32, MB_OFF
            >(
                tmap_q, tmap_do, tmap_k, tmap_v, SFK32, SFV32, doc_start, doc_end,
                smem_raw, smem_base, T, H_q, H_k, causal, window_size
            );
        }
        return;
    }

    ptx_setmaxnreg_inc<REGC>();
    constexpr uint32_t MB_K_F_OFF = MB_OFF + 32u;
    constexpr uint32_t MB_K_E_OFF = MB_K_F_OFF + N_K * 8u;
    constexpr uint32_t MB_V_F_OFF = MB_K_E_OFF + N_K * 8u;
    constexpr uint32_t MB_V_E_OFF = MB_V_F_OFF + N_V * 8u;
    uint32_t clc_base    = smem_base + CLC_OFF;
    int* clc_tid_ptr     = reinterpret_cast<int*>(smem_raw + CLC_OFF + 80u);

    int lane = tid & 31;
    int n_qt = (T + BQ - 1) / BQ;
    int n_kt = (T + BK - 1) / BK;
    int n_t32 = (T + 31) >> 5;
    int G = H_q / H_k;
    int wm = (WARP_D == 1) ? wid : (wid / WARP_D);
    int wd = (WARP_D == 1) ? 0   : (wid - wm * WARP_D);
    int dk_d32_off = WDK::d32_off(wd);
    int dv_d32_off = WDV::d32_off(wd);
    int my_dk_k32 = WDK::my_k32(wd);
    int my_dv_k32 = WDV::my_k32(wd);
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int ldm4_cb = ((lane >> 4) & 1) * 16;
    int b_lr = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_cb = ((lane >> 3) & 1) * 16;
    int a_lr = wm * 16 + (lane & 15);
    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_softcap    = (softcap > 0.0f);

    uint32_t q_fp = 0u;
    uint32_t do_fp = 0u;
    uint32_t k_fp_mask = 0u;
    uint32_t v_fp_mask = 0u;
    int k_stage = 0;
    int v_stage = 0;
    int red_slot = 0;
    int c_seq = 0;
    int tile_id = attn_clc_consumer_next(clc_base, clc_tid_ptr, c_seq);
    ptx_pdl_wait();

    while (tile_id >= 0) {
        int hq;
        int hk;
        int qt;
        attn_decode_q_tile_lpt(tile_id, n_qt, G, causal, hq, hk, qt);
        int q0 = qt * BQ;
        int r_hi = q0 + wm * 16 + g;
        int r_lo = r_hi + 8;
        int kt_start;
        int kt_end;
        attn_compute_k_range<BQ, BK>(q0, T, n_kt, causal, window_size, doc_start, doc_end, kt_start, kt_end);

        int q0_m = (q0 < T) ? q0 : (T - 1);
        int ql_m = (q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1);
        int cta_ds = (doc_start != nullptr) ? doc_start[q0_m] : 0;
        int cta_de = (doc_start != nullptr)
            ? ((cta_ds == doc_start[ql_m] && doc_end[q0_m] == doc_end[ql_m]) ? doc_end[q0_m] : -1)
            : T;

        uint32_t sfq_p[N_SFK_WARP];
        uint32_t sfdo_p[N_SFV_WARP];
        {
            int q_t32 = (q0 + wm * 16) >> 5;
            if (q_t32 >= n_t32) q_t32 = n_t32 - 1;
            const uint32_t* sfq_row  = SFQ32  + (static_cast<int64_t>(hq) * n_t32 + q_t32) * SFK_U32_R;
            const uint32_t* sfdo_row = SFdO32 + (static_cast<int64_t>(hq) * n_t32 + q_t32) * SFV_U32_R;
            mxfp8_load_sf_u32<DK_PAD, WARP_D, N_SFK_WARP>(sfq_p,  sfq_row,  dk_d32_off);
            mxfp8_load_sf_u32<DV_PAD, WARP_D, N_SFV_WARP>(sfdo_p, sfdo_row, dv_d32_off);
        }

        float2 ld_hi = (r_hi < T) ? LD_ht[static_cast<int64_t>(hq) * T_pad + r_hi] : make_float2(0.0f, 0.0f);
        float2 ld_lo = (r_lo < T) ? LD_ht[static_cast<int64_t>(hq) * T_pad + r_lo] : make_float2(0.0f, 0.0f);
        float L_hi = ld_hi.x;
        float D_hi = ld_hi.y;
        float L_lo = ld_lo.x;
        float D_lo = ld_lo.y;

        if constexpr (ALIAS_Q) {
            k_stage = 0;
            v_stage = 0;
        }
        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF, q_fp);
        q_fp ^= 1u;
        uint32_t q_reg[Q_IN_REG ? DK_K32 : 1][4];
        if constexpr (Q_IN_REG) {
            #pragma unroll
            for (int dk = 0; dk < DK_K32; ++dk) {
                if constexpr (WDK::K32_REM > 0) {
                    if (dk >= my_dk_k32) continue;
                }
                ptx_ldmatrix_x4_saddr(
                    q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3],
                    smem_base + DO_TILE_B + fp8_tma_strip_off<STRIP_K>(a_lr, (dk_d32_off + dk) * 32 + ldm4_cb, BQ)
                );
            }
            attn_release_smem(smem_base + MB_OFF + 8u);
        }
        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 16u, do_fp);
        do_fp ^= 1u;
        uint32_t do_reg[DO_IN_REG ? DV_K32 : 1][4];
        if constexpr (DO_IN_REG) {
            #pragma unroll
            for (int dv = 0; dv < DV_K32; ++dv) {
                if constexpr (WDV::K32_REM > 0) {
                    if (dv >= my_dv_k32) continue;
                }
                ptx_ldmatrix_x4_saddr(
                    do_reg[dv][0], do_reg[dv][1], do_reg[dv][2], do_reg[dv][3],
                    smem_base + fp8_tma_strip_off<STRIP_V>(a_lr, (dv_d32_off + dv) * 32 + ldm4_cb, BQ)
                );
            }
            attn_release_smem(smem_base + MB_OFF + 24u);
        }

        float dq_acc[4][DK_NT];
        attn_zero_acc4(dq_acc);

        for (int kt = kt_start; kt < kt_end; ++kt) {
            int k0 = kt * BK;
            int k1 = k0 + BK;
            int ks = k_stage;
            ptx_mbar_wait_parity_acquire_cta(smem_base + MB_K_F_OFF + ks * 8u, (k_fp_mask >> ks) & 1u);
            k_fp_mask ^= (1u << ks);
            uint32_t sk_addr = smem_base + SK_OFF + ks * K_TILE_B;
            k_stage = (N_K == 2) ? (ks ^ 1) : ((ks + 1 == N_K) ? 0 : (ks + 1));

            float s_acc[4][BK_NT];
            attn_zero_acc4(s_acc);
            mxfp8_qmma_qk_smem_sf<DK_PAD, WARP_D, BK_NT, BK_NT2, N_SFK_WARP, STRIP_K, BQ, BK, Q_IN_REG>(
                s_acc, q_reg, smem_base + DO_TILE_B, sk_addr, sfq_p,
                reinterpret_cast<const uint32_t*>(smem_raw + SF_OFF) + ks * BK_K32 * SFK_U32_R,
                dk_d32_off, my_dk_k32, a_lr, ldm4_cb, b_lr, b_cb
            );
            mxfp8_reduce_wd_plan<WARP_M, WARP_D, BK_NT, RedPlan::MODE, RedPlan::RED_WN>(
                s_acc, reinterpret_cast<float*>(smem_raw + RED_OFF), wm, wd, lane, red_slot
            );

            bool is_full = (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                        && (!causal || (k1 - 1) <= q0)
                        && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);
            bool fast_fma = (is_full && !has_softcap);

            uint32_t p_bf16[2][BK_NT];
            float tmax_d = mxfp8_bwd_dq_softmax_p<BK_NT>(
                s_acc, p_bf16, fast_fma, is_full, has_softcap,
                k0, r_hi, r_lo, T, causal, window_size,
                sm_scale, sm_scale_log2, softcap, L_hi, L_lo, doc_start, doc_end, lt
            );

            int vs = v_stage;
            ptx_mbar_wait_parity_acquire_cta(smem_base + MB_V_F_OFF + vs * 8u, (v_fp_mask >> vs) & 1u);
            v_fp_mask ^= (1u << vs);
            uint32_t sv_addr = smem_base + SV_OFF + vs * V_TILE_B;
            v_stage = (N_V == 2) ? (vs ^ 1) : ((vs + 1 == N_V) ? 0 : (vs + 1));

            if (!__all_sync(0xffffffffu, tmax_d < -18.0f)) {
                attn_zero_acc4(s_acc);
                mxfp8_qmma_qk_smem_sf<DV_PAD, WARP_D, BK_NT, BK_NT2, N_SFV_WARP, STRIP_V, BQ, BK, DO_IN_REG>(
                    s_acc, do_reg, smem_base, sv_addr, sfdo_p,
                    reinterpret_cast<const uint32_t*>(smem_raw + SF_OFF) + SFK_SMEM_U32 + vs * BK_K32 * SFV_U32_R,
                    dv_d32_off, my_dv_k32, a_lr, ldm4_cb, b_lr, b_cb
                );
                attn_release_smem(smem_base + MB_V_E_OFF + vs * 8u);
                mxfp8_reduce_wd_plan<WARP_M, WARP_D, BK_NT, RedPlan::MODE, RedPlan::RED_WN>(
                    s_acc, reinterpret_cast<float*>(smem_raw + RED_OFF), wm, wd, lane, red_slot
                );

                #pragma unroll
                for (int kc = 0; kc < BK_K32; ++kc) {
                    int wb = kc * 4;
                    uint32_t dh[4];
                    uint32_t dl[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        dh[j] = ptx_mul_bf16x2(p_bf16[0][wb + j], f32x2_to_bf16x2(s_acc[0][wb + j] - D_hi, s_acc[1][wb + j] - D_hi));
                        dl[j] = ptx_mul_bf16x2(p_bf16[1][wb + j], f32x2_to_bf16x2(s_acc[2][wb + j] - D_lo, s_acc[3][wb + j] - D_lo));
                    }
                    uint32_t sbh;
                    uint32_t sbl;
                    uint32_t da0;
                    uint32_t da1;
                    uint32_t da2;
                    uint32_t da3;
                    mxfp8_quant_row8_bf16x4_e4m3(dh[0], dh[1], dh[2], dh[3], da0, da2, sbh, lane);
                    mxfp8_quant_row8_bf16x4_e4m3(dl[0], dl[1], dl[2], dl[3], da1, da3, sbl, lane);
                    uint32_t sfds_reg = (t0 == 0) ? sbh : sbl;

                    mxfp8_qmma_trans_kstep<DK_PAD, WARP_D, DK_NT, STRIP_K, BK>(
                        dq_acc, da0, da1, da2, da3, sfds_reg, sk_addr,
                        reinterpret_cast<const uint32_t*>(smem_raw + SF_OFF) + (ks * BK_K32 + kc) * SFK_U32_R,
                        dk_d32_off, my_dk_k32, kc * 32 + lane
                    );
                }
            } else {
                attn_release_smem(smem_base + MB_V_E_OFF + vs * 8u);
            }
            attn_release_smem(smem_base + MB_K_E_OFF + ks * 8u);
        }
        if constexpr (!Q_IN_REG)  attn_release_smem(smem_base + MB_OFF + 8u);
        if constexpr (!DO_IN_REG) attn_release_smem(smem_base + MB_OFF + 24u);

        int dk_off = dk_d32_off * 32;
        int D_k_eff = (WDK::K32_REM == 0) ? D_k : min(D_k, dk_off + my_dk_k32 * 32);
        mxfp8_store_pair_256<DK_NT, true>(
            dQ_out, dq_acc, sm_scale, sm_scale, r_hi, r_lo, T, H_q, hq, dk_off, D_k, D_k_eff, lt
        );
        tile_id = attn_clc_consumer_next(clc_base, clc_tid_ptr, c_seq);
    }
    ptx_pdl_launch_dependents();
}

#define DEF_MXFP8_DQ(NAME, DKP, DVP, BQ, BK, NK, NV, WM, WD, SK, SV, QDM, NTHR, MINCTA, RP, RC) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __grid_constant__ PtxTensorMap tq, \
    const __grid_constant__ PtxTensorMap tdo, \
    const __grid_constant__ PtxTensorMap tk, \
    const __grid_constant__ PtxTensorMap tv, \
    const uint32_t* sfq, const uint32_t* sfdo, const uint32_t* sfk, const uint32_t* sfv, \
    const float2* ld_ht, const int32_t* doc_start, const int32_t* doc_end, \
    __nv_bfloat16* dq, \
    int T, int T_pad, int H_q, int H_k, int D_k, int D_v, int causal, int window_size, float scale, float softcap \
) { \
    mxfp8_bwd_dq_tma_impl<DKP, DVP, BQ, BK, NK, NV, WM, WD, SK, SV, QDM, NTHR, MINCTA, RP, RC>( \
        &tq, &tdo, &tk, &tv, sfq, sfdo, sfk, sfv, ld_ht, doc_start, doc_end, dq, \
        T, T_pad, H_q, H_k, D_k, D_v, causal, window_size, scale, softcap \
    ); \
}

// 13 General Decoupled SM121A MXFP8 Backward dQ Buckets (DK_PAD<=576, DV_PAD<=512, 0 B spills):
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_64_64,     64,  64,  64,  64, 3, 3, 4, 1,  64,  64, 2, 256, 2, 40, 216)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_96_64,     96,  64, 128,  64, 3, 3, 8, 1,  32,  64, 2, 384, 1, 24, 240)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_96_96,     96,  96, 128,  64, 3, 3, 8, 1,  32,  32, 2, 384, 1, 24, 240)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_128_64,   128,  64, 128,  64, 3, 3, 8, 1, 128,  64, 2, 384, 1, 24, 240)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_128_128,  128, 128, 128,  64, 2, 2, 8, 1, 128, 128, 2, 384, 1, 40, 232)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_192_128,  192, 128, 128,  64, 2, 2, 8, 1,  64, 128, 4, 384, 1, 24, 240)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_256_128,  256, 128, 128,  32, 3, 3, 8, 1, 128, 128, 0, 384, 1, 24, 240)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_256_256,  256, 256, 128,  32, 2, 2, 8, 1, 128, 128, 0, 384, 1, 24, 240)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_320_256,  320, 256,  64,  64, 2, 2, 4, 2,  64, 128, 1, 384, 1, 24, 240)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_512_256,  512, 256,  64,  32, 2, 2, 4, 2, 128, 128, 0, 384, 1, 24, 240)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_512_512,  512, 512,  32,  32, 2, 2, 2, 4, 128, 128, 1, 384, 1, 24, 240)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_576_256,  576, 256,  32,  32, 3, 2, 2, 4,  64, 128, 3, 384, 1, 24, 240)
DEF_MXFP8_DQ(mt_attn_mxfp8_bwd_dq_576_512,  576, 512,  32,  32, 2, 2, 2, 4,  64, 128, 1, 384, 1, 24, 240)
