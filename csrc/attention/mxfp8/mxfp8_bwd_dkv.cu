// SM121A (Blackwell GB10) Zero-Transpose 3D-TMA Warp-Specialized CLC MXFP8 Flex-Attention Backward dK/dV.
// Reuses forward-packed 2D-32x32 Q, K, V plus single-packed dO (ZERO transposed buffers!).
// Uses QMMA.SF.16832 + LDSM.8.MT1616.2 + async cp.async.ca scales + 1D UBLKCP LD_ht +
// native SM121A BF16x2 P^T/dS^T quant + Mxfp8RedPlan + Split-G (REDG.BF16x8 / STG.E.NA.EFL2.256) + CLC + PDL.
// Supports ALL 13 general decoupled MLA buckets (DK_PAD<=576, DV_PAD<=512).

#include "attention/mxfp8/mxfp8_common.cuh"

// Low-register producer loop (bit-packed state + Split-G + KV_MODE aliasing + async cp.async.ca scales + PREEXIT).
template <
    int DK_PAD, int DV_PAD, int BK, int BQ, int N_Q, int N_DO,
    int STRIP_K, int STRIP_V, int KV_MODE,
    uint32_t SQ_OFF, uint32_t SDO_OFF, uint32_t SF_OFF, uint32_t SFQ_SMEM_U32, uint32_t LD_OFF, uint32_t MB_OFF
>
__device__ __forceinline__ void mxfp8_bwd_dkv_producer_loop(
    const PtxTensorMap* tmap_q, const PtxTensorMap* tmap_do,
    const PtxTensorMap* tmap_k, const PtxTensorMap* tmap_v,
    const uint32_t* __restrict__ SFQ32, const uint32_t* __restrict__ SFdO32,
    const float2* __restrict__ LD_ht,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    uint8_t* smem_raw, uint32_t smem_base,
    int T, int T_pad, int H_q, int H_k, int causal, int window_size, int split_g
) {
    constexpr int BQ_K32        = BQ / 32;
    constexpr int K_TILE_B      = BK * DK_PAD;
    constexpr int V_TILE_B      = BK * DV_PAD;
    constexpr int Q_TILE_B      = BQ * DK_PAD;
    constexpr int DO_TILE_B     = BQ * DV_PAD;
    constexpr int LD_STG_B      = BQ * 8;
    constexpr int DK_STRIPS     = DK_PAD / STRIP_K;
    constexpr int DV_STRIPS     = DV_PAD / STRIP_V;
    constexpr int K_STRIP_B     = BK * STRIP_K;
    constexpr int V_STRIP_B     = BK * STRIP_V;
    constexpr int Q_STRIP_B     = BQ * STRIP_K;
    constexpr int DO_STRIP_B    = BQ * STRIP_V;
    constexpr int SFK_U32_R     = (DK_PAD / 32 + 3) / 4;
    constexpr int SFV_U32_R     = (DV_PAD / 32 + 3) / 4;
    constexpr bool ALIAS_KV     = (KV_MODE == 1 || KV_MODE == 2);
    constexpr uint32_t SK_OFF   = (KV_MODE == 2) ? static_cast<uint32_t>(V_TILE_B) : 0u;
    constexpr uint32_t SV_OFF   = (KV_MODE == 2) ? 0u : static_cast<uint32_t>(K_TILE_B);
    constexpr uint32_t MB_Q_F   = MB_OFF + 32u;
    constexpr uint32_t MB_Q_E   = MB_Q_F + N_Q * 8u;
    constexpr uint32_t MB_DO_F  = MB_Q_E + N_Q * 8u;
    constexpr uint32_t MB_DO_E  = MB_DO_F + N_DO * 8u;
    constexpr uint32_t CLC_OFF  = ((MB_DO_E + N_DO * 8u) + 15u) & ~15u;

    uint32_t clc_base = smem_base + CLC_OFF;
    int* clc_tid_ptr  = reinterpret_cast<int*>(smem_raw + CLC_OFF + 80u);
    int G = H_q / H_k;
    int n_kt = (T + BK - 1) / BK;

    constexpr bool ALLOW_SPLIT_G = (BK >= 32);
    int tile_id = static_cast<int>(blockIdx.x);
    if (ptx_elect_sync()) {
        attn_clc_producer_start(clc_base, clc_tid_ptr, tile_id);
    }
    ptx_bar_warp_sync();

    // Bit-packed producer state: [0..3] q_ep_mask, [4..7] do_ep_mask, [8] k_ep, [9] v_ep,
    // [10] pdl_waited, [11] not_first, [12..15] clc_p0/p1/done_p0/p1, [16] seq_bit, [17] seq_gt0,
    // [18..19] q_st, [20..21] do_st
    uint32_t ep_bits = 0u;
    int qdo_issued = 0;
    while (tile_id >= 0) {
        int base_tid = tile_id;
        int gi_start = 0;
        int gi_end = G;
        if constexpr (ALLOW_SPLIT_G) {
            if (split_g > 1) {
                base_tid = tile_id / split_g;
                int sg = tile_id - base_tid * split_g;
                gi_start = (sg * G) / split_g;
                gi_end = ((sg + 1) * G) / split_g;
            }
        }
        int hk;
        int kt;
        attn_decode_dkv_tile_lpt(base_tid, n_kt, H_k, G, causal, hk, kt);
        int k0 = kt * BK;
        int qt_start;
        int qt_end;
        attn_compute_q_range<BK, BQ>(k0, T, (T + BQ - 1) / BQ, causal, window_size, doc_start, doc_end, qt_start, qt_end);
        if (ptx_elect_sync()) {
            {
                uint64_t l2_ef = ptx_createpolicy_l2_evict_first();
                if constexpr (ALIAS_KV) {
                    if constexpr (KV_MODE == 2) {
                        if (ep_bits & (1u << 11)) {
                            ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 24u, (ep_bits >> 9) & 1u);
                            ep_bits ^= (1u << 9);
                        }
                    }
                    #pragma unroll
                    for (int s = 0; s < N_Q; ++s) {
                        if (qdo_issued > s) {
                            ptx_mbar_wait_parity_acquire_cta(smem_base + MB_Q_E + s * 8u, (ep_bits >> s) & 1u);
                            ep_bits ^= (1u << s);
                        }
                    }
                    #pragma unroll
                    for (int s = 0; s < N_DO; ++s) {
                        if (qdo_issued > s) {
                            ptx_mbar_wait_parity_acquire_cta(smem_base + MB_DO_E + s * 8u, (ep_bits >> (4 + s)) & 1u);
                            ep_bits ^= (1u << (4 + s));
                        }
                    }
                    qdo_issued = 0;
                    ep_bits &= ~(0xFu << 18);
                    ptx_mbar_arrive_expect_tx_release_cta(smem_base + MB_OFF, K_TILE_B);
                    mxfp8_tma_load_strips<DK_STRIPS, STRIP_K, K_STRIP_B>(smem_base + SK_OFF, tmap_k, hk, k0, smem_base + MB_OFF, l2_ef);
                    ptx_mbar_arrive_expect_tx_release_cta(smem_base + MB_OFF + 16u, V_TILE_B);
                    mxfp8_tma_load_strips<DV_STRIPS, STRIP_V, V_STRIP_B>(smem_base + SV_OFF, tmap_v, hk, k0, smem_base + MB_OFF + 16u, l2_ef);
                    ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 8u, (ep_bits >> 8) & 1u);
                    ep_bits ^= (1u << 8);
                    if constexpr (KV_MODE == 1) {
                        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 24u, (ep_bits >> 9) & 1u);
                        ep_bits ^= (1u << 9);
                    }
                } else {
                    if (ep_bits & (1u << 11)) {
                        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 8u,  (ep_bits >> 8) & 1u);
                        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 24u, (ep_bits >> 9) & 1u);
                        ep_bits ^= (3u << 8);
                    }
                    ptx_mbar_arrive_expect_tx_release_cta(smem_base + MB_OFF, K_TILE_B);
                    mxfp8_tma_load_strips<DK_STRIPS, STRIP_K, K_STRIP_B>(smem_base + SK_OFF, tmap_k, hk, k0, smem_base + MB_OFF, l2_ef);
                    ptx_mbar_arrive_expect_tx_release_cta(smem_base + MB_OFF + 16u, V_TILE_B);
                    mxfp8_tma_load_strips<DV_STRIPS, STRIP_V, V_STRIP_B>(smem_base + SV_OFF, tmap_v, hk, k0, smem_base + MB_OFF + 16u, l2_ef);
                }
            }

            // Defer ACQBULK until right before first Q/dO/LD_ht read (overlaps K[0], V[0] TMA with bwd_dq tail!).
            if ((ep_bits & (1u << 10)) == 0u) {
                ptx_pdl_wait();
                ep_bits |= (1u << 10);
            }
            uint64_t l2_hot = ptx_createpolicy_l2_evict_last();
            int n_t32 = (T + 31) >> 5;
            for (int g_i = gi_start; g_i < gi_end; ++g_i) {
                int hq = hk * G + g_i;
                for (int qt = qt_start; qt < qt_end; ++qt) {
                    int q0 = qt * BQ;
                    int qs = (N_Q == 1) ? 0 : ((N_Q == 2) ? (qdo_issued & 1) : static_cast<int>((ep_bits >> 18) & 3u));
                    if (qdo_issued >= N_Q) {
                        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_Q_E + qs * 8u, (ep_bits >> qs) & 1u);
                        ep_bits ^= (1u << qs);
                    }
                    mxfp8_prod_copy_sf_async<BQ_K32, SFK_U32_R>(
                        reinterpret_cast<uint32_t*>(smem_raw + SF_OFF) + qs * BQ_K32 * SFK_U32_R,
                        SFQ32, hq, q0, n_t32, l2_hot
                    );
                    uint32_t mb_qf = smem_base + MB_Q_F + qs * 8u;
                    ptx_cp_async_mbar_arrive_noinc(mb_qf);
                    ptx_mbar_arrive_expect_tx_release_cta(mb_qf, Q_TILE_B + LD_STG_B);
                    mxfp8_tma_load_strips<DK_STRIPS, STRIP_K, Q_STRIP_B>(
                        smem_base + SQ_OFF + qs * Q_TILE_B, tmap_q, hq, q0, mb_qf, l2_hot
                    );
                    ptx_cp_async_bulk_g2s_oob_hint(
                        smem_base + LD_OFF + qs * LD_STG_B,
                        LD_ht + static_cast<int64_t>(hq) * T_pad + q0, LD_STG_B, mb_qf, l2_hot
                    );
                    if constexpr (N_Q == 3) {
                        uint32_t nq = static_cast<uint32_t>((qs + 1 == N_Q) ? 0 : (qs + 1));
                        ep_bits = (ep_bits & ~(3u << 18)) | (nq << 18);
                    }

                    int ds = (N_DO == 1) ? 0 : ((N_DO == 2) ? (qdo_issued & 1) : static_cast<int>((ep_bits >> 20) & 3u));
                    if (qdo_issued >= N_DO) {
                        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_DO_E + ds * 8u, (ep_bits >> (4 + ds)) & 1u);
                        ep_bits ^= (1u << (4 + ds));
                    }
                    mxfp8_prod_copy_sf_async<BQ_K32, SFV_U32_R>(
                        reinterpret_cast<uint32_t*>(smem_raw + SF_OFF) + SFQ_SMEM_U32 + ds * BQ_K32 * SFV_U32_R,
                        SFdO32, hq, q0, n_t32, l2_hot
                    );
                    uint32_t mb_df = smem_base + MB_DO_F + ds * 8u;
                    ptx_cp_async_mbar_arrive_noinc(mb_df);
                    ptx_mbar_arrive_expect_tx_release_cta(mb_df, DO_TILE_B);
                    mxfp8_tma_load_strips<DV_STRIPS, STRIP_V, DO_STRIP_B>(
                        smem_base + SDO_OFF + ds * DO_TILE_B, tmap_do, hq, q0, mb_df, l2_hot
                    );
                    if constexpr (N_DO == 3) {
                        uint32_t nd = static_cast<uint32_t>((ds + 1 == N_DO) ? 0 : (ds + 1));
                        ep_bits = (ep_bits & ~(3u << 20)) | (nd << 20);
                    }
                    ++qdo_issued;
                }
            }
            ep_bits |= (1u << 11);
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

// KV_MODE == 0: dedicated sK + sV (K_IN_REG=0, V_IN_REG=0).
// KV_MODE == 1: sK + sV aliased onto sQ+sdO (0B dedicated K/V SMEM, K_IN_REG=1, V_IN_REG=1).
// KV_MODE == 2: dedicated sV (V_IN_REG=0), sK aliased onto sQ+sdO (K_IN_REG=1).
// KV_MODE == 3: dedicated sK + sV loaded immediately into k_reg & v_reg (0 tile drain!).
// KV_MODE == 4: dedicated sK + sV (K_IN_REG=1, V_IN_REG=0, 0 tile drain!).
template <
    int DK_PAD, int DV_PAD, int BK, int BQ, int N_Q, int N_DO,
    int WARP_M, int WARP_D, int STRIP_K, int STRIP_V, int KV_MODE,
    int NTHR, int MINCTA, int REGP, int REGC
>
__device__ __forceinline__ void mxfp8_bwd_dkv_tma_impl(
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
    __nv_bfloat16* __restrict__ dK_out,
    __nv_bfloat16* __restrict__ dV_out,
    int T, int T_pad, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap, int split_g
) {
    static_assert(AttnRegPoolGuard<NTHR, MINCTA, WARP_M * WARP_D, REGP, REGC>::ok, "Reg pool guard");
    ptx_pragma_mma_throughput();

    using WDK = Mxfp8WarpDim<DK_PAD, WARP_D>;
    using WDV = Mxfp8WarpDim<DV_PAD, WARP_D>;
    constexpr bool K_IN_REG     = (KV_MODE >= 1);
    constexpr bool V_IN_REG     = (KV_MODE == 1 || KV_MODE == 3);
    constexpr bool ALIAS_KV     = (KV_MODE == 1 || KV_MODE == 2);
    constexpr int N_CWARPS      = WARP_M * WARP_D;
    constexpr int DK_K32        = WDK::K32_MAX;
    constexpr int DV_K32        = WDV::K32_MAX;
    constexpr int DK_NT         = WDK::NT_MAX;
    constexpr int DV_NT         = WDV::NT_MAX;
    constexpr int BQ_NT         = BQ / 8;
    constexpr int BQ_NT2        = BQ / 16;
    constexpr int BQ_K32        = BQ / 32;
    constexpr int K_TILE_B      = BK * DK_PAD;
    constexpr int V_TILE_B      = BK * DV_PAD;
    constexpr int Q_TILE_B      = BQ * DK_PAD;
    constexpr int DO_TILE_B     = BQ * DV_PAD;
    constexpr int KV_SMEM_B     = (KV_MODE == 1) ? 0 : ((KV_MODE == 2) ? V_TILE_B : (K_TILE_B + V_TILE_B));
    constexpr int QDO_SMEM_B    = N_Q * Q_TILE_B + N_DO * DO_TILE_B;
    static_assert(KV_MODE != 1 || (K_TILE_B + V_TILE_B) <= QDO_SMEM_B, "sK+sV alias exceeds sQ+sdO");
    static_assert(KV_MODE != 2 || K_TILE_B <= QDO_SMEM_B, "sK alias exceeds sQ+sdO");
    constexpr uint32_t SK_OFF   = (KV_MODE == 2) ? static_cast<uint32_t>(V_TILE_B) : 0u;
    constexpr uint32_t SV_OFF   = (KV_MODE == 2) ? 0u : static_cast<uint32_t>(K_TILE_B);
    constexpr uint32_t SQ_OFF   = static_cast<uint32_t>(KV_SMEM_B);
    constexpr uint32_t SDO_OFF  = SQ_OFF + static_cast<uint32_t>(N_Q * Q_TILE_B);
    constexpr int SFK_U32_R     = WDK::SF_U32_R;
    constexpr int SFV_U32_R     = WDV::SF_U32_R;
    constexpr int N_SFK_WARP    = WDK::N_SF;
    constexpr int N_SFV_WARP    = WDV::N_SF;
    constexpr int SFQ_SMEM_U32  = ((N_Q * BQ_K32 * SFK_U32_R + 3) & ~3);
    constexpr int SFDO_SMEM_U32 = ((N_DO * BQ_K32 * SFV_U32_R + 3) & ~3);
    constexpr int SF_SMEM_B     = (SFQ_SMEM_U32 + SFDO_SMEM_U32) * 4;
    constexpr int LD_STG_B      = BQ * 8;
    constexpr int LD_SMEM_B     = ((N_Q * LD_STG_B + 15) & ~15);
    constexpr uint32_t SF_OFF   = SDO_OFF + static_cast<uint32_t>(N_DO * DO_TILE_B);
    constexpr uint32_t LD_OFF   = SF_OFF + static_cast<uint32_t>(SF_SMEM_B);
    constexpr uint32_t RED_OFF  = LD_OFF + static_cast<uint32_t>(LD_SMEM_B);
    constexpr int SMEM_LIM      = (MINCTA == 2) ? 50176 : 101376;
    constexpr int AVAIL_RED     = SMEM_LIM - static_cast<int>((RED_OFF + 127u) & ~127u) - 256;
    using RedPlan = Mxfp8RedPlan<WARP_M, WARP_D, BQ_NT, AVAIL_RED>;
    constexpr int RED_B         = RedPlan::RED_B;
    constexpr uint32_t MB_OFF   = (RED_OFF + static_cast<uint32_t>(RED_B) + 127u) & ~127u;
    constexpr uint32_t MB_Q_F   = MB_OFF + 32u;
    constexpr uint32_t MB_Q_E   = MB_Q_F + N_Q * 8u;
    constexpr uint32_t MB_DO_F  = MB_Q_E + N_Q * 8u;
    constexpr uint32_t MB_DO_E  = MB_DO_F + N_DO * 8u;
    constexpr uint32_t CLC_OFF  = ((MB_DO_E + N_DO * 8u) + 15u) & ~15u;
    static_assert(static_cast<int>(MB_OFF) + 256 <= SMEM_LIM, "SMEM exceeds SM121A limit");
    static_assert(static_cast<int>(CLC_OFF + ATTN_CLC_SMEM_BYTES + 20u) <= SMEM_LIM, "CLC/TileInfo exceeds SMEM");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t smem_base = ptx_smem_u32(smem_raw);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    if (tid == 0) {
        ptx_mbar_init(smem_base + MB_OFF, 1u);
        ptx_mbar_init(smem_base + MB_OFF + 8u, N_CWARPS);
        ptx_mbar_init(smem_base + MB_OFF + 16u, 1u);
        ptx_mbar_init(smem_base + MB_OFF + 24u, N_CWARPS);
        #pragma unroll
        for (int s = 0; s < N_Q; ++s) {
            ptx_mbar_init(smem_base + MB_Q_F + s * 8u, 2u);
            ptx_mbar_init(smem_base + MB_Q_E + s * 8u, N_CWARPS);
        }
        #pragma unroll
        for (int s = 0; s < N_DO; ++s) {
            ptx_mbar_init(smem_base + MB_DO_F + s * 8u, 2u);
            ptx_mbar_init(smem_base + MB_DO_E + s * 8u, N_CWARPS);
        }
        attn_clc_init(smem_base + CLC_OFF, N_CWARPS);
        ptx_fence_mbarrier_init_cluster();
    }
    __syncthreads();

    if (wid >= N_CWARPS) {
        if constexpr (REGC < 255) ptx_setmaxnreg_dec<REGP>();
        if (wid == N_CWARPS) {
            mxfp8_bwd_dkv_producer_loop<
                DK_PAD, DV_PAD, BK, BQ, N_Q, N_DO, STRIP_K, STRIP_V, KV_MODE,
                SQ_OFF, SDO_OFF, SF_OFF, SFQ_SMEM_U32, LD_OFF, MB_OFF
            >(
                tmap_q, tmap_do, tmap_k, tmap_v, SFQ32, SFdO32, LD_ht, doc_start, doc_end,
                smem_raw, smem_base, T, T_pad, H_q, H_k, causal, window_size, split_g
            );
        }
        return;
    }

    if constexpr (REGC < 255) ptx_setmaxnreg_inc<REGC>();

    int lane = tid & 31;
    int G = H_q / H_k;
    int wm = (WARP_M == 1) ? 0 : ((WARP_D == 1) ? wid : (wid / WARP_D));
    int wd = (WARP_D == 1) ? 0 : ((WARP_M == 1) ? wid : (wid - wm * WARP_D));
    int a_lr = wm * 16 + (lane & 15);

    // Bit-packed consumer parity/stage state: [0..3] q_fp, [4..7] do_fp, [8] k_fp, [9] v_fp,
    // [10..11] q_st, [12..13] do_st, [14] red_slot, [15..31] c_seq
    uint32_t c_bits = 0u;
    int c_seq_tmp = 0;
    int tile_id = attn_clc_consumer_next(smem_base + CLC_OFF, reinterpret_cast<int*>(smem_raw + CLC_OFF + 80u), c_seq_tmp);
    c_bits |= static_cast<uint32_t>(c_seq_tmp) << 15;

    constexpr bool ALLOW_SPLIT_G = (BK >= 32);
    while (tile_id >= 0) {
        if constexpr (ALIAS_KV) {
            c_bits &= ~(0xFu << 10);
        }
        int base_tid = tile_id;
        int n_gi = G;
        if constexpr (ALLOW_SPLIT_G) {
            if (split_g > 1) {
                base_tid = tile_id / split_g;
                int sg = tile_id - base_tid * split_g;
                n_gi = ((sg + 1) * G) / split_g - (sg * G) / split_g;
            }
        }
        constexpr bool ULTRA_REG = (WARP_D == 4 && DK_NT + DV_NT >= 36);
        int T_tile = ULTRA_REG ? static_cast<int>(ptx_smem_epoch_u32(static_cast<uint32_t>(T))) : T;
        int hk;
        int kt;
        attn_decode_dkv_tile_lpt(base_tid, (T_tile + BK - 1) / BK, H_k, G, causal, hk, kt);
        int k0 = kt * BK;
        int kr_hi = k0 + wm * 16 + (lane >> 2);
        int qt_start;
        int qt_end;
        attn_compute_q_range<BK, BQ>(k0, T_tile, (T_tile + BQ - 1) / BQ, causal, window_size, doc_start, doc_end, qt_start, qt_end);
        int dk_d32_off = WDK::d32_off(wd);
        int dv_d32_off = WDV::d32_off(wd);
        int my_dk_k32 = WDK::my_k32(wd);
        int my_dv_k32 = WDV::my_k32(wd);

        uint32_t sfk_reg[N_SFK_WARP];
        uint32_t sfv_reg[N_SFV_WARP];
        {
            int n_t32 = (T_tile + 31) >> 5;
            int k_t32 = (k0 + wm * 16) >> 5;
            if (k_t32 >= n_t32) k_t32 = n_t32 - 1;
            const uint32_t* pk = SFK32 + (static_cast<int64_t>(hk) * n_t32 + k_t32) * SFK_U32_R;
            const uint32_t* pv = SFV32 + (static_cast<int64_t>(hk) * n_t32 + k_t32) * SFV_U32_R;
            mxfp8_load_sf_u32<DK_PAD, WARP_D, N_SFK_WARP>(sfk_reg, pk, dk_d32_off);
            mxfp8_load_sf_u32<DV_PAD, WARP_D, N_SFV_WARP>(sfv_reg, pv, dv_d32_off);
        }

        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF, (c_bits >> 8) & 1u);
        c_bits ^= (1u << 8);

        uint32_t k_reg[K_IN_REG ? DK_K32 : 1][4];
        if constexpr (K_IN_REG) {
            int ldm4_cb = ((lane >> 4) & 1) * 16;
            #pragma unroll
            for (int dk = 0; dk < DK_K32; ++dk) {
                if constexpr (WDK::K32_REM > 0) {
                    if (dk >= my_dk_k32) continue;
                }
                ptx_ldmatrix_x4_saddr(
                    k_reg[dk][0], k_reg[dk][1], k_reg[dk][2], k_reg[dk][3],
                    smem_base + SK_OFF + fp8_tma_strip_off<STRIP_K>(a_lr, (dk_d32_off + dk) * 32 + ldm4_cb, BK)
                );
            }
            attn_release_smem(smem_base + MB_OFF + 8u);
        }
        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_OFF + 16u, (c_bits >> 9) & 1u);
        c_bits ^= (1u << 9);
        uint32_t v_reg[V_IN_REG ? DV_K32 : 1][4];
        if constexpr (V_IN_REG) {
            int ldm4_cb = ((lane >> 4) & 1) * 16;
            #pragma unroll
            for (int dv = 0; dv < DV_K32; ++dv) {
                if constexpr (WDV::K32_REM > 0) {
                    if (dv >= my_dv_k32) continue;
                }
                ptx_ldmatrix_x4_saddr(
                    v_reg[dv][0], v_reg[dv][1], v_reg[dv][2], v_reg[dv][3],
                    smem_base + SV_OFF + fp8_tma_strip_off<STRIP_V>(a_lr, (dv_d32_off + dv) * 32 + ldm4_cb, BK)
                );
            }
            attn_release_smem(smem_base + MB_OFF + 24u);
        }

        float dk_acc[4][DK_NT];
        float dv_acc[4][DV_NT];
        attn_zero_acc4(dk_acc);
        attn_zero_acc4(dv_acc);

        int n_qt_act = (qt_end > qt_start) ? (qt_end - qt_start) : 0;
        uint32_t qt_bounds = (static_cast<uint32_t>(qt_start) << 16) | static_cast<uint32_t>(qt_end);
        uint32_t hk_kt = (static_cast<uint32_t>(kt) << 16) | static_cast<uint32_t>(hk);
        int qt = qt_start;
        for (int step = n_gi * n_qt_act; step > 0; --step) {
                int q0 = qt * BQ;
                int q1 = q0 + BQ;
                int qs = static_cast<int>((c_bits >> 10) & 3u);
                ptx_mbar_wait_parity_acquire_cta(smem_base + MB_Q_F + qs * 8u, (c_bits >> qs) & 1u);
                c_bits ^= (1u << qs);
                uint32_t sq_addr = smem_base + SQ_OFF + qs * Q_TILE_B;
                const float2* sLD_qs = reinterpret_cast<const float2*>(smem_raw + LD_OFF) + qs * BQ;
                uint32_t nq_st = static_cast<uint32_t>((N_Q == 2) ? (qs ^ 1) : ((qs + 1 == N_Q) ? 0 : (qs + 1)));
                c_bits = (c_bits & ~(3u << 10)) | (nq_st << 10);

                constexpr bool USE_PIPE = (WARP_D < 4) || (DK_NT + DV_NT < 28) || (DK_NT + DV_NT < 32 && REGC >= 240);
                float st_acc[4][BQ_NT];
                attn_zero_acc4(st_acc);
                mxfp8_qmma_qk_smem_sf<DK_PAD, WARP_D, BQ_NT, BQ_NT2, N_SFK_WARP, STRIP_K, BK, BQ, K_IN_REG, (K_IN_REG ? DK_K32 : 1), false, USE_PIPE>(
                    st_acc, k_reg, smem_base + SK_OFF, sq_addr, sfk_reg,
                    reinterpret_cast<const uint32_t*>(smem_raw + SF_OFF) + qs * BQ_K32 * SFK_U32_R,
                    dk_d32_off, my_dk_k32, a_lr, ((lane >> 4) & 1) * 16,
                    (lane & 7) + ((lane >> 4) & 1) * 8, ((lane >> 3) & 1) * 16
                );
                if constexpr (ULTRA_REG) {
                    fp8_reduce_wd<WARP_D, BQ_NT, 0>(st_acc, reinterpret_cast<float*>(smem_raw + RED_OFF), wm, wd, lane);
                } else {
                    int rs = static_cast<int>((c_bits >> 14) & 1u);
                    mxfp8_reduce_wd_plan<WARP_M, WARP_D, BQ_NT, RedPlan::MODE, RedPlan::RED_WN>(
                        st_acc, reinterpret_cast<float*>(smem_raw + RED_OFF), wm, wd, lane, rs
                    );
                    c_bits = (c_bits & ~(1u << 14)) | (static_cast<uint32_t>(rs & 1) << 14);
                }

                int k0_cur = ULTRA_REG ? (static_cast<int>(ptx_smem_epoch_u32(hk_kt) >> 16) * BK) : k0;
                bool is_full = (q1 <= T) && (k0_cur + BK <= T)
                            && (!causal || (k0_cur + BK - 1) <= q0)
                            && (window_size <= 0 || (q1 - 1) <= k0_cur + window_size - 1);
                if (doc_start != nullptr && is_full) {
                    if constexpr (ULTRA_REG) {
                        is_full = false;
                    } else {
                        int k_last = (k0_cur + BK - 1 < T) ? (k0_cur + BK - 1) : (T - 1);
                        int ds0 = doc_start[k0_cur < T ? k0_cur : (T - 1)];
                        int de0 = doc_end[k0_cur < T ? k0_cur : (T - 1)];
                        is_full = (ds0 == doc_start[k_last]) && (de0 == doc_end[k_last]) && (q0 >= ds0) && (q1 <= de0);
                    }
                }
                bool has_softcap = (softcap > 0.0f);
                bool fast_fma = (is_full && !has_softcap);

                int ds = (N_Q == N_DO) ? qs : static_cast<int>((c_bits >> 12) & 3u);
                ptx_mbar_wait_parity_acquire_cta(smem_base + MB_DO_F + ds * 8u, (c_bits >> (4 + ds)) & 1u);
                c_bits ^= (1u << (4 + ds));
                uint32_t sdo_addr = smem_base + SDO_OFF + ds * DO_TILE_B;
                if constexpr (DK_NT + DV_NT >= 36) sdo_addr = ptx_smem_epoch_u32(sdo_addr);
                if constexpr (N_Q != N_DO) {
                    uint32_t nd_st = static_cast<uint32_t>((N_DO == 2) ? (ds ^ 1) : ((ds + 1 == N_DO) ? 0 : (ds + 1)));
                    c_bits = (c_bits & ~(3u << 12)) | (nd_st << 12);
                }

                // Fused P^T + GEMM 2 (dV += P^T @ dO) with per-qc skip mask!
                uint32_t pt_bf16[2][BQ_NT];
                uint32_t qc_active = 0u;
                bool has_nz = false;
                int lt = lane & 3;
                int t0 = lane & 1;
                #pragma unroll
                for (int qc = 0; qc < BQ_K32; ++qc) {
                    uint32_t pa0;
                    uint32_t pa1;
                    uint32_t pa2;
                    uint32_t pa3;
                    uint32_t sfpt_reg;
                    float qc_max_d = mxfp8_bwd_dkv_quant_pt_kc<BQ_NT, ULTRA_REG, ULTRA_REG>(
                        st_acc, pt_bf16, sLD_qs, qc * 4, fast_fma, is_full, has_softcap,
                        q0, kr_hi, kr_hi + 8, T, causal, window_size,
                        sm_scale, sm_scale * LOG2E_F, softcap, doc_start, doc_end,
                        pa0, pa1, pa2, pa3, sfpt_reg, lane, lt, t0
                    );
                    if (!__all_sync(0xffffffffu, qc_max_d < -18.0f)) {
                        if constexpr (BQ_K32 > 1) qc_active |= (1u << qc);
                        else has_nz = true;
                        mxfp8_qmma_trans_kstep<DV_PAD, WARP_D, DV_NT, STRIP_V, BQ, (DK_NT + DV_NT >= 36), USE_PIPE>(
                            dv_acc, pa0, pa1, pa2, pa3, sfpt_reg, sdo_addr,
                            reinterpret_cast<const uint32_t*>(smem_raw + SF_OFF) + SFQ_SMEM_U32 + (ds * BQ_K32 + qc) * SFV_U32_R,
                            dv_d32_off, my_dv_k32, qc * 32 + lane
                        );
                    }
                }

                if ((BQ_K32 > 1) ? (qc_active != 0u) : has_nz) {
                    attn_zero_acc4(st_acc);
                    mxfp8_qmma_qk_smem_sf<DV_PAD, WARP_D, BQ_NT, BQ_NT2, N_SFV_WARP, STRIP_V, BK, BQ, V_IN_REG, (V_IN_REG ? DV_K32 : 1), (DK_NT + DV_NT >= 36), USE_PIPE>(
                        st_acc, v_reg, smem_base + SV_OFF, sdo_addr, sfv_reg,
                        reinterpret_cast<const uint32_t*>(smem_raw + SF_OFF) + SFQ_SMEM_U32 + ds * BQ_K32 * SFV_U32_R,
                        dv_d32_off, my_dv_k32, a_lr, ((lane >> 4) & 1) * 16,
                        (lane & 7) + ((lane >> 4) & 1) * 8, ((lane >> 3) & 1) * 16
                    );
                    attn_release_smem(smem_base + MB_DO_E + ds * 8u);
                    if constexpr (ULTRA_REG) {
                        fp8_reduce_wd<WARP_D, BQ_NT, 0>(st_acc, reinterpret_cast<float*>(smem_raw + RED_OFF), wm, wd, lane);
                    } else {
                        int rs2 = static_cast<int>((c_bits >> 14) & 1u);
                        mxfp8_reduce_wd_plan<WARP_M, WARP_D, BQ_NT, RedPlan::MODE, RedPlan::RED_WN>(
                            st_acc, reinterpret_cast<float*>(smem_raw + RED_OFF), wm, wd, lane, rs2
                        );
                        c_bits = (c_bits & ~(1u << 14)) | (static_cast<uint32_t>(rs2 & 1) << 14);
                    }

                    #pragma unroll
                    for (int qc = 0; qc < BQ_K32; ++qc) {
                        if constexpr (BQ_K32 > 1) {
                            if ((qc_active & (1u << qc)) == 0u) continue;
                        }
                        int wb = qc * 4;
                        uint32_t sbh;
                        uint32_t sbl;
                        uint32_t da0;
                        uint32_t da1;
                        uint32_t da2;
                        uint32_t da3;
                        if constexpr (ULTRA_REG) {
                            float ds_row[8];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int q_in = (wb + j) * 8 + (lt << 1);
                                float ph0;
                                float ph1;
                                unpack_f16x2_to_f32x2(pt_bf16[0][wb + j], ph0, ph1);
                                ds_row[2 * j]     = ph0 * (st_acc[0][wb + j] - sLD_qs[q_in].y);
                                ds_row[2 * j + 1] = ph1 * (st_acc[1][wb + j] - sLD_qs[q_in + 1].y);
                            }
                            mxfp8_quant_row8_e4m3(ds_row, da0, da2, sbh, lane);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int q_in = (wb + j) * 8 + (lt << 1);
                                float pl0;
                                float pl1;
                                unpack_f16x2_to_f32x2(pt_bf16[1][wb + j], pl0, pl1);
                                ds_row[2 * j]     = pl0 * (st_acc[2][wb + j] - sLD_qs[q_in].y);
                                ds_row[2 * j + 1] = pl1 * (st_acc[3][wb + j] - sLD_qs[q_in + 1].y);
                            }
                            mxfp8_quant_row8_e4m3(ds_row, da1, da3, sbl, lane);
                        } else {
                            uint32_t d_row[4];
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int q_in = (wb + j) * 8 + (lt << 1);
                                d_row[j] = ptx_mul_bf16x2(
                                    pt_bf16[0][wb + j],
                                    f32x2_to_bf16x2(st_acc[0][wb + j] - sLD_qs[q_in].y, st_acc[1][wb + j] - sLD_qs[q_in + 1].y)
                                );
                            }
                            mxfp8_quant_row8_bf16x4_e4m3(d_row[0], d_row[1], d_row[2], d_row[3], da0, da2, sbh, lane);
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                int q_in = (wb + j) * 8 + (lt << 1);
                                d_row[j] = ptx_mul_bf16x2(
                                    pt_bf16[1][wb + j],
                                    f32x2_to_bf16x2(st_acc[2][wb + j] - sLD_qs[q_in].y, st_acc[3][wb + j] - sLD_qs[q_in + 1].y)
                                );
                            }
                            mxfp8_quant_row8_bf16x4_e4m3(d_row[0], d_row[1], d_row[2], d_row[3], da1, da3, sbl, lane);
                        }
                        uint32_t sfdst_reg = (t0 == 0) ? sbh : sbl;

                        mxfp8_qmma_trans_kstep<DK_PAD, WARP_D, DK_NT, STRIP_K, BQ, false, USE_PIPE>(
                            dk_acc, da0, da1, da2, da3, sfdst_reg, sq_addr,
                            reinterpret_cast<const uint32_t*>(smem_raw + SF_OFF) + (qs * BQ_K32 + qc) * SFK_U32_R,
                            dk_d32_off, my_dk_k32, qc * 32 + lane
                        );
                    }
                } else {
                    attn_release_smem(smem_base + MB_DO_E + ds * 8u);
                }
                attn_release_smem(smem_base + MB_Q_E + qs * 8u);
                ++qt;
                if (qt == static_cast<int>(qt_bounds & 0xffffu)) qt = static_cast<int>(qt_bounds >> 16);
        }
        if constexpr (!K_IN_REG) attn_release_smem(smem_base + MB_OFF + 8u);
        if constexpr (!V_IN_REG) attn_release_smem(smem_base + MB_OFF + 24u);

        int hk_epi = ULTRA_REG ? static_cast<int>(hk_kt & 0xffffu) : hk;
        int wd_epi = ULTRA_REG ? static_cast<int>(ptx_smem_epoch_u32(static_cast<uint32_t>(wd))) : wd;
        int dk_off = WDK::d32_off(wd_epi) * 32;
        int dv_off = WDV::d32_off(wd_epi) * 32;
        int D_k_e  = ULTRA_REG ? static_cast<int>(ptx_smem_epoch_u32(static_cast<uint32_t>(D_k))) : D_k;
        int D_k_eff = (WDK::K32_REM == 0) ? D_k_e : min(D_k_e, dk_off + WDK::my_k32(wd_epi) * 32);
        int D_v_eff = (WDV::K32_REM == 0) ? D_v : min(D_v, dv_off + WDV::my_k32(wd_epi) * 32);
        float sc_epi = ULTRA_REG ? __uint_as_float(ptx_smem_epoch_u32(__float_as_uint(sm_scale))) : sm_scale;
        int lt_epi = (ULTRA_REG ? static_cast<int>(ptx_smem_epoch_u32(static_cast<uint32_t>(lane))) : lane) & 3;
        if constexpr (ALLOW_SPLIT_G) {
            bool use_red = (split_g > 1);
            mxfp8_store_pair_256<DK_NT, true, true>(
                dK_out, dk_acc, sc_epi, sc_epi, kr_hi, kr_hi + 8, T, H_k, hk_epi, dk_off, D_k_e, D_k_eff, lt_epi, use_red
            );
            mxfp8_store_pair_256<DV_NT, false, true>(
                dV_out, dv_acc, 1.0f, 1.0f, kr_hi, kr_hi + 8, T, H_k, hk_epi, dv_off, D_v, D_v_eff, lt_epi, use_red
            );
        } else {
            mxfp8_store_pair<DK_NT, true>(
                dK_out, dk_acc, sc_epi, sc_epi, kr_hi, kr_hi + 8, T, H_k, hk_epi, dk_off, D_k_e, D_k_eff, lt_epi
            );
            mxfp8_store_pair<DV_NT, false>(
                dV_out, dv_acc, 1.0f, 1.0f, kr_hi, kr_hi + 8, T, H_k, hk_epi, dv_off, D_v, D_v_eff, lt_epi
            );
        }
        int c_seq_n = static_cast<int>(c_bits >> 15);
        tile_id = attn_clc_consumer_next(smem_base + CLC_OFF, reinterpret_cast<int*>(smem_raw + CLC_OFF + 80u), c_seq_n);
        c_bits = (c_bits & 0x7fffu) | (static_cast<uint32_t>(c_seq_n) << 15);
    }
    ptx_pdl_launch_dependents();
}

#define DEF_MXFP8_DKV(NAME, DKP, DVP, BK, BQ, NQ, NDO, WM, WD, SK, SV, KVM, NTHR, MINCTA, RP, RC) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __grid_constant__ PtxTensorMap tq, \
    const __grid_constant__ PtxTensorMap tdo, \
    const __grid_constant__ PtxTensorMap tk, \
    const __grid_constant__ PtxTensorMap tv, \
    const uint32_t* sfq, const uint32_t* sfdo, const uint32_t* sfk, const uint32_t* sfv, \
    const float2* ld_ht, const int32_t* doc_start, const int32_t* doc_end, \
    __nv_bfloat16* dk, __nv_bfloat16* dv, \
    int T, int T_pad, int H_q, int H_k, int D_k, int D_v, int causal, int window_size, float scale, float softcap, int split_g \
) { \
    mxfp8_bwd_dkv_tma_impl<DKP, DVP, BK, BQ, NQ, NDO, WM, WD, SK, SV, KVM, NTHR, MINCTA, RP, RC>( \
        &tq, &tdo, &tk, &tv, sfq, sfdo, sfk, sfv, ld_ht, doc_start, doc_end, dk, dv, \
        T, T_pad, H_q, H_k, D_k, D_v, causal, window_size, scale, softcap, split_g \
    ); \
}

// 13 General Decoupled SM121A MXFP8 Backward dK/dV Buckets (DK_PAD<=576, DV_PAD<=512, 0 B spills):
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_64_64,     64,  64, 128, 64, 3, 3, 8, 1,  64,  64, 3, 384, 1, 40, 232)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_96_64,     96,  64, 128, 64, 3, 3, 8, 1,  32,  64, 3, 384, 1, 24, 240)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_96_96,     96,  96, 128, 64, 3, 3, 8, 1,  32,  32, 3, 384, 1, 24, 240)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_128_64,   128,  64, 128, 64, 3, 3, 8, 1, 128,  64, 3, 384, 1, 40, 232)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_128_128,  128, 128, 128, 64, 3, 3, 8, 1, 128, 128, 0, 384, 1, 40, 232)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_192_128,  192, 128, 128, 32, 3, 3, 8, 1,  64, 128, 0, 384, 1, 24, 240)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_256_128,  256, 128,  64, 64, 2, 2, 4, 2, 128, 128, 0, 384, 1, 40, 232)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_256_256,  256, 256,  64, 32, 3, 3, 4, 2, 128, 128, 2, 384, 1, 40, 232)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_320_256,  320, 256,  64, 32, 2, 2, 4, 2,  64, 128, 0, 384, 1, 24, 240)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_512_256,  512, 256,  32, 32, 3, 3, 2, 4, 128, 128, 1, 384, 1, 40, 232)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_512_512,  512, 512,  32, 32, 2, 1, 2, 4, 128, 128, 0, 384, 1, 40, 232)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_576_256,  576, 256,  32, 32, 2, 2, 2, 4,  64, 128, 0, 384, 1, 24, 240)
DEF_MXFP8_DKV(mt_attn_mxfp8_bwd_dkv_576_512,  576, 512,  16, 32, 2, 2, 1, 4,  64, 128, 0, 256, 1, 255, 255)
