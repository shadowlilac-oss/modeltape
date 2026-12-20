// SM121A (Blackwell GB10) 3D-TMA Warp-Specialized CLC BF16 Flex-Attention Backward dK/dV.
// Zero pack/transpose kernels: streams K, V, Q, dO directly via UTMALDG.3D.
// Supports causal, bidirectional, GQA, sliding window, softcap, ragged cu_seqlens,
// general decoupled MLA (DK_PAD<=576, DV_PAD<=512), KV_MODE=0/1/2, 256b epilogue, and PDL.

#include "attention/bf16/bf16_common.cuh"

template <
    int DK_PAD, int DV_PAD, int BK, int BQ, int N_Q, int N_DO, int STRIP, int KV_MODE, int MINCTA, int REGP, uint32_t MB_OFF
>
__device__ __forceinline__ void bf16_bwd_dkv_producer_loop(
    const PtxTensorMap* tmap_q, const PtxTensorMap* tmap_do,
    const PtxTensorMap* tmap_k, const PtxTensorMap* tmap_v,
    const float2* __restrict__ LD_ht,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    uint8_t* smem_raw, uint32_t smem_base,
    int T, int T_pad, int H_q, int H_k, int D_k, int D_v, int causal, int window_size, int split_g
) {
    int n_kt = (T + BK - 1) / BK;
    int n_qt = (T + BQ - 1) / BQ;
    int G = H_q / H_k;
    int h_grp = H_k;
    if constexpr (REGP >= 40) {
        int lg = bf16_l2_h_grp(H_k, T, G * (D_k + D_v) * 2, window_size, 18 * 1024 * 1024);
        if (!causal || window_size > 0 || (n_kt * lg >= 192 * MINCTA)) {
            h_grp = lg;
        }
    }
    constexpr int K_TILE_B   = BK * DK_PAD * 2;
    constexpr int V_TILE_B   = BK * DV_PAD * 2;
    constexpr int Q_TILE_B   = BQ * DK_PAD * 2;
    constexpr int DO_TILE_B  = BQ * DV_PAD * 2;
    constexpr int LD_TILE_B  = BQ * 8;
    constexpr int KV_SMEM_B  = (KV_MODE == 0) ? (K_TILE_B + V_TILE_B) : ((KV_MODE == 2) ? V_TILE_B : 0);
    constexpr int DK_STRIPS  = DK_PAD / STRIP;
    constexpr int DV_STRIPS  = DV_PAD / STRIP;
    constexpr int K_STRIP_B  = BK * STRIP * 2;
    constexpr int Q_STRIP_B  = BQ * STRIP * 2;
    constexpr uint32_t CLC_OFF = ((MB_OFF + 32u + (N_Q + N_DO) * 16u) + 15u) & ~15u;

    uint32_t sK_base     = (KV_MODE == 2) ? (smem_base + V_TILE_B) : smem_base;
    uint32_t sV_base     = (KV_MODE == 2) ? smem_base : (smem_base + K_TILE_B);
    uint32_t sQ_base     = smem_base + KV_SMEM_B;
    uint32_t sdO_base    = sQ_base + N_Q * Q_TILE_B;
    uint32_t sLD_base    = sdO_base + N_DO * DO_TILE_B;
    uint32_t mb_kv_full  = smem_base + MB_OFF;
    uint32_t mb_kv_empty = smem_base + MB_OFF + 8u;
    uint32_t mb_v_full   = smem_base + MB_OFF + 16u;
    uint32_t mb_v_empty  = smem_base + MB_OFF + 24u;
    uint32_t mb_q_full   = smem_base + MB_OFF + 32u;
    uint32_t mb_q_empty  = mb_q_full + N_Q * 8u;
    uint32_t mb_do_full  = mb_q_empty + N_Q * 8u;
    uint32_t mb_do_empty = mb_do_full + N_DO * 8u;
    uint32_t clc_base    = smem_base + CLC_OFF;
    int* clc_tid_ptr     = reinterpret_cast<int*>(smem_raw + CLC_OFF + 80u);
    int4* sTileInfo      = reinterpret_cast<int4*>(smem_raw + CLC_OFF + ATTN_CLC_SMEM_BYTES);
    int* sGiCnt          = reinterpret_cast<int*>(smem_raw + CLC_OFF + ATTN_CLC_SMEM_BYTES + 16u);

    int tile_id = static_cast<int>(blockIdx.x);
    if (ptx_elect_sync()) {
        attn_clc_producer_start(clc_base, clc_tid_ptr, tile_id);
    }
    ptx_bar_warp_sync();

    // Bit-packed producer state to keep REGP=24 zero-spill:
    //   [0..3] q_ep_mask, [4..7] do_ep_mask (if N_Q!=N_DO), [8] kv_ep, [9] v_ep,
    //   [10] pdl_waited, [11] not_first, [12] clc_p0, [13] clc_p1, [14] done_p0, [15] done_p1,
    //   [16] seq_bit, [17] seq_gt0, [18..19] q_stage (N_Q==3), [20..21] do_stage (N_DO==3)
    uint32_t ep_bits = 0u;
    int qdo_issued = 0;
    while (tile_id >= 0) {
        int base_tid = tile_id;
        int gi_start = 0;
        int gi_end = G;
        if (split_g > 1) {
            base_tid = tile_id / split_g;
            int sg = tile_id - base_tid * split_g;
            gi_start = (sg * G) / split_g;
            gi_end = ((sg + 1) * G) / split_g;
        }
        int hk;
        int kt;
        if constexpr (REGP >= 40) {
            bf16_decode_dkv_tile_l2(base_tid, n_kt, H_k, h_grp, hk, kt);
        } else {
            attn_decode_dkv_tile_lpt(base_tid, n_kt, H_k, G, causal, hk, kt);
        }
        int k0 = kt * BK;
        int qt_start;
        int qt_end;
        attn_compute_q_range<BK, BQ>(k0, T, n_qt, causal, window_size, doc_start, doc_end, qt_start, qt_end);
        if (ptx_elect_sync()) {
            uint64_t l2_ef = ptx_createpolicy_l2_evict_first();
            if constexpr (KV_MODE == 0) {
                if (ep_bits & (1u << 11)) {
                    ptx_mbar_wait_parity_acquire_cta(mb_kv_empty, (ep_bits >> 8) & 1u);
                    ep_bits ^= (1u << 8);
                }
                *sTileInfo = make_int4(hk, kt, qt_start, qt_end);
                *sGiCnt = gi_end - gi_start;
                ptx_mbar_arrive_expect_tx_release_cta(mb_kv_full, K_TILE_B + V_TILE_B);
                bf16_tma_load_strips<DK_STRIPS, STRIP, K_STRIP_B>(sK_base, tmap_k, hk, k0, mb_kv_full, l2_ef);
                bf16_tma_load_strips<DV_STRIPS, STRIP, K_STRIP_B>(sV_base, tmap_v, hk, k0, mb_kv_full, l2_ef);
            } else {
                if constexpr (N_Q == N_DO) {
                    #pragma unroll
                    for (int s = 0; s < N_Q; ++s) {
                        if (qdo_issued > s) {
                            uint32_t p = (ep_bits >> s) & 1u;
                            ptx_mbar_wait_parity_acquire_cta(mb_q_empty + s * 8u, p);
                            ptx_mbar_wait_parity_acquire_cta(mb_do_empty + s * 8u, p);
                            ep_bits ^= (1u << s);
                        }
                    }
                } else {
                    #pragma unroll
                    for (int s = 0; s < N_Q; ++s) {
                        if (qdo_issued > s) {
                            ptx_mbar_wait_parity_acquire_cta(mb_q_empty + s * 8u, (ep_bits >> s) & 1u);
                            ep_bits ^= (1u << s);
                        }
                    }
                    #pragma unroll
                    for (int s = 0; s < N_DO; ++s) {
                        if (qdo_issued > s) {
                            ptx_mbar_wait_parity_acquire_cta(mb_do_empty + s * 8u, (ep_bits >> (4 + s)) & 1u);
                            ep_bits ^= (1u << (4 + s));
                        }
                    }
                    ep_bits &= ~(3u << 20);
                }
                ep_bits &= ~(3u << 18);
                qdo_issued = 0;
                if constexpr (KV_MODE == 1) {
                    *sTileInfo = make_int4(hk, kt, qt_start, qt_end);
                    *sGiCnt = gi_end - gi_start;
                    ptx_mbar_arrive_expect_tx_release_cta(mb_kv_full, K_TILE_B + V_TILE_B);
                    bf16_tma_load_strips<DK_STRIPS, STRIP, K_STRIP_B>(sK_base, tmap_k, hk, k0, mb_kv_full, l2_ef);
                    bf16_tma_load_strips<DV_STRIPS, STRIP, K_STRIP_B>(sV_base, tmap_v, hk, k0, mb_kv_full, l2_ef);
                    ptx_mbar_wait_parity_acquire_cta(mb_kv_empty, (ep_bits >> 8) & 1u);
                    ep_bits ^= (1u << 8);
                } else {
                    if (ep_bits & (1u << 11)) {
                        ptx_mbar_wait_parity_acquire_cta(mb_v_empty, (ep_bits >> 9) & 1u);
                        ep_bits ^= (1u << 9);
                    }
                    *sTileInfo = make_int4(hk, kt, qt_start, qt_end);
                    *sGiCnt = gi_end - gi_start;
                    ptx_mbar_arrive_expect_tx_release_cta(mb_kv_full, K_TILE_B);
                    ptx_mbar_arrive_expect_tx_release_cta(mb_v_full, V_TILE_B);
                    bf16_tma_load_strips<DK_STRIPS, STRIP, K_STRIP_B>(sK_base, tmap_k, hk, k0, mb_kv_full, l2_ef);
                    bf16_tma_load_strips<DV_STRIPS, STRIP, K_STRIP_B>(sV_base, tmap_v, hk, k0, mb_v_full, l2_ef);
                    ptx_mbar_wait_parity_acquire_cta(mb_kv_empty, (ep_bits >> 8) & 1u);
                    ep_bits ^= (1u << 8);
                }
            }

            // Defer ACQBULK until right before first LD_ht read (overlaps K[0], V[0] TMA with bwd_dq tail!).
            if (((ep_bits & (1u << 10)) == 0u) && qt_start < qt_end && gi_start < gi_end) {
                ptx_pdl_wait();
                ep_bits |= (1u << 10);
            }
            uint64_t l2_hot = ptx_createpolicy_l2_evict_last();
            for (int gi = gi_start; gi < gi_end; ++gi) {
                int hq = hk * G + gi;
                for (int qt = qt_start; qt < qt_end; ++qt) {
                    int q0 = qt * BQ;
                    int qs = (N_Q == 1) ? 0 : ((N_Q == 2) ? (qdo_issued & 1) : ((N_Q == 4) ? (qdo_issued & 3) : static_cast<int>((ep_bits >> 18) & 3u)));
                    if constexpr (N_Q == N_DO) {
                        uint32_t p = (ep_bits >> qs) & 1u;
                        if (qdo_issued >= N_Q) {
                            ptx_mbar_wait_parity_acquire_cta(mb_q_empty + qs * 8u, p);
                        }
                        ptx_mbar_arrive_expect_tx_release_cta(mb_q_full + qs * 8u, Q_TILE_B + LD_TILE_B);
                        bf16_tma_load_strips<DK_STRIPS, STRIP, Q_STRIP_B>(
                            sQ_base + qs * Q_TILE_B, tmap_q, hq, q0, mb_q_full + qs * 8u, l2_hot
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sLD_base + qs * LD_TILE_B,
                            LD_ht + static_cast<int64_t>(hq) * T_pad + q0,
                            LD_TILE_B, mb_q_full + qs * 8u, l2_hot
                        );
                        if (qdo_issued >= N_Q) {
                            ptx_mbar_wait_parity_acquire_cta(mb_do_empty + qs * 8u, p);
                            ep_bits ^= (1u << qs);
                        }
                        ptx_mbar_arrive_expect_tx_release_cta(mb_do_full + qs * 8u, DO_TILE_B);
                        bf16_tma_load_strips<DV_STRIPS, STRIP, Q_STRIP_B>(
                            sdO_base + qs * DO_TILE_B, tmap_do, hq, q0, mb_do_full + qs * 8u, l2_hot
                        );
                    } else {
                        if (qdo_issued >= N_Q) {
                            ptx_mbar_wait_parity_acquire_cta(mb_q_empty + qs * 8u, (ep_bits >> qs) & 1u);
                            ep_bits ^= (1u << qs);
                        }
                        ptx_mbar_arrive_expect_tx_release_cta(mb_q_full + qs * 8u, Q_TILE_B + LD_TILE_B);
                        bf16_tma_load_strips<DK_STRIPS, STRIP, Q_STRIP_B>(
                            sQ_base + qs * Q_TILE_B, tmap_q, hq, q0, mb_q_full + qs * 8u, l2_hot
                        );
                        ptx_cp_async_bulk_g2s_oob_hint(
                            sLD_base + qs * LD_TILE_B,
                            LD_ht + static_cast<int64_t>(hq) * T_pad + q0,
                            LD_TILE_B, mb_q_full + qs * 8u, l2_hot
                        );
                        int ds = (N_DO == 1) ? 0 : ((N_DO == 2) ? (qdo_issued & 1) : ((N_DO == 4) ? (qdo_issued & 3) : static_cast<int>((ep_bits >> 20) & 3u)));
                        if (qdo_issued >= N_DO) {
                            ptx_mbar_wait_parity_acquire_cta(mb_do_empty + ds * 8u, (ep_bits >> (4 + ds)) & 1u);
                            ep_bits ^= (1u << (4 + ds));
                        }
                        ptx_mbar_arrive_expect_tx_release_cta(mb_do_full + ds * 8u, DO_TILE_B);
                        bf16_tma_load_strips<DV_STRIPS, STRIP, Q_STRIP_B>(
                            sdO_base + ds * DO_TILE_B, tmap_do, hq, q0, mb_do_full + ds * 8u, l2_hot
                        );
                        if constexpr (N_DO == 3) {
                            uint32_t nd = static_cast<uint32_t>((ds + 1 == N_DO) ? 0 : (ds + 1));
                            ep_bits = (ep_bits & ~(3u << 20)) | (nd << 20);
                        }
                    }
                    if constexpr (N_Q == 3) {
                        uint32_t nq = static_cast<uint32_t>((qs + 1 == N_Q) ? 0 : (qs + 1));
                        ep_bits = (ep_bits & ~(3u << 18)) | (nq << 18);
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

// KV_MODE == 0: dedicated sK + sV in SMEM.
// KV_MODE == 1: stage K + V in sQ+sdO and hold both in registers (0 dedicated sK/sV SMEM!).
// KV_MODE == 2: dedicated sV in SMEM, stage K in sQ+sdO into k_reg.
template <
    int DK_PAD, int DV_PAD, int BK, int BQ, int N_Q, int N_DO,
    int WARP_M, int WARP_D, int STRIP, int KV_MODE,
    int NTHR, int MINCTA, int REGP, int REGC
>
__device__ __forceinline__ void bf16_bwd_dkv_tma_impl(
    const PtxTensorMap* tmap_q,
    const PtxTensorMap* tmap_do,
    const PtxTensorMap* tmap_k,
    const PtxTensorMap* tmap_v,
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

    constexpr int N_CWARPS  = WARP_M * WARP_D;
    constexpr int DK_WARP   = DK_PAD / WARP_D;
    constexpr int DV_WARP   = DV_PAD / WARP_D;
    constexpr int DK_K16    = DK_WARP / 16;
    constexpr int DV_K16    = DV_WARP / 16;
    constexpr int DK_NT     = DK_WARP / 8;
    constexpr int DV_NT     = DV_WARP / 8;
    constexpr int DK_NT2    = DK_WARP / 16;
    constexpr int DV_NT2    = DV_WARP / 16;
    constexpr int BQ_NT     = BQ / 8;
    constexpr int BQ_NT2    = BQ / 16;
    constexpr int BQ_K16    = BQ / 16;
    constexpr int K_TILE_B  = BK * DK_PAD * 2;
    constexpr int V_TILE_B  = BK * DV_PAD * 2;
    constexpr int Q_TILE_B  = BQ * DK_PAD * 2;
    constexpr int DO_TILE_B = BQ * DV_PAD * 2;

    constexpr int KV_SMEM_B  = (KV_MODE == 0) ? (K_TILE_B + V_TILE_B) : ((KV_MODE == 2) ? V_TILE_B : 0);
    constexpr int QDO_SMEM_B = N_Q * Q_TILE_B + N_DO * DO_TILE_B;
    static_assert(KV_MODE != 1 || (K_TILE_B + V_TILE_B) <= QDO_SMEM_B, "K+V staging exceeds sQ+sdO");
    static_assert(KV_MODE != 2 || K_TILE_B <= QDO_SMEM_B, "K staging exceeds sQ+sdO");
    constexpr int LD_B      = ((N_Q * BQ * 8 + 127) & ~127);
    constexpr int DATA_B    = KV_SMEM_B + QDO_SMEM_B + LD_B;
    constexpr int SMEM_LIM  = (MINCTA == 2) ? 50176 : 101376;
    constexpr int AVAIL_RED = SMEM_LIM - DATA_B - 512;
    using RedPlan = Bf16RedPlan<WARP_M, WARP_D, BQ_NT, AVAIL_RED>;
    constexpr int RED_B     = RedPlan::RED_B;
    static_assert(((DATA_B + RED_B + 127) & ~127) + 512 <= SMEM_LIM, "SMEM exceeds SM121A limit");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    constexpr uint32_t LD_OFF   = static_cast<uint32_t>(KV_SMEM_B + QDO_SMEM_B);
    constexpr uint32_t RED_OFF  = LD_OFF + static_cast<uint32_t>(LD_B);
    constexpr uint32_t MB_OFF   = (RED_OFF + static_cast<uint32_t>(RED_B) + 127u) & ~127u;
    constexpr uint32_t CLC_OFF  = ((MB_OFF + 32u + (N_Q + N_DO) * 16u) + 15u) & ~15u;

    uint32_t smem_base   = ptx_smem_u32(smem_raw);
    uint32_t sK_base     = (KV_MODE == 2) ? (smem_base + V_TILE_B) : smem_base;
    uint32_t sV_base     = (KV_MODE == 2) ? smem_base : (smem_base + K_TILE_B);
    uint32_t sQ_base     = smem_base + KV_SMEM_B;
    uint32_t sdO_base    = sQ_base + N_Q * Q_TILE_B;
    float2* sLD          = reinterpret_cast<float2*>(smem_raw + LD_OFF);
    float* sRed          = reinterpret_cast<float*>(smem_raw + RED_OFF);
    uint32_t mb_kv_full  = smem_base + MB_OFF;
    uint32_t mb_kv_empty = smem_base + MB_OFF + 8u;
    uint32_t mb_v_full   = smem_base + MB_OFF + 16u;
    uint32_t mb_v_empty  = smem_base + MB_OFF + 24u;
    uint32_t mb_q_full   = smem_base + MB_OFF + 32u;
    uint32_t mb_q_empty  = mb_q_full + N_Q * 8u;
    uint32_t mb_do_full  = mb_q_empty + N_Q * 8u;
    uint32_t mb_do_empty = mb_do_full + N_DO * 8u;
    uint32_t clc_base    = smem_base + CLC_OFF;
    int* clc_tid_ptr     = reinterpret_cast<int*>(smem_raw + CLC_OFF + 80u);
    int4* sTileInfo      = reinterpret_cast<int4*>(smem_raw + CLC_OFF + ATTN_CLC_SMEM_BYTES);
    int* sGiCnt          = reinterpret_cast<int*>(smem_raw + CLC_OFF + ATTN_CLC_SMEM_BYTES + 16u);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (tid == 0) {
        ptx_mbar_init(mb_kv_full, 1u);
        ptx_mbar_init(mb_kv_empty, N_CWARPS);
        ptx_mbar_init(mb_v_full, 1u);
        ptx_mbar_init(mb_v_empty, N_CWARPS);
        #pragma unroll
        for (int s = 0; s < N_Q; ++s) {
            ptx_mbar_init(mb_q_full + s * 8u, 1u);
            ptx_mbar_init(mb_q_empty + s * 8u, N_CWARPS);
        }
        #pragma unroll
        for (int s = 0; s < N_DO; ++s) {
            ptx_mbar_init(mb_do_full + s * 8u, 1u);
            ptx_mbar_init(mb_do_empty + s * 8u, N_CWARPS);
        }
        attn_clc_init(clc_base, N_CWARPS);
        ptx_fence_mbarrier_init_cluster();
    }
    __syncthreads();

    if (wid >= N_CWARPS) {
        if constexpr (NTHR * MINCTA > 256) {
            ptx_setmaxnreg_dec<REGP>();
        }
        if (wid == N_CWARPS) {
            bf16_bwd_dkv_producer_loop<DK_PAD, DV_PAD, BK, BQ, N_Q, N_DO, STRIP, KV_MODE, MINCTA, REGP, MB_OFF>(
                tmap_q, tmap_do, tmap_k, tmap_v, LD_ht, doc_start, doc_end,
                smem_raw, smem_base, T, T_pad, H_q, H_k, D_k, D_v, causal, window_size, split_g
            );
        }
        return;
    }

    if constexpr (NTHR * MINCTA > 256) {
        ptx_setmaxnreg_inc<REGC>();
    }
    int wm = (WARP_D == 1) ? wid : (wid / WARP_D);
    int wd = (WARP_D == 1) ? 0   : (wid - wm * WARP_D);
    int dk_off = wd * DK_WARP;
    int dv_off = wd * DV_WARP;
    int g = lane >> 2;
    int lt = lane & 3;
    int ldm4_r = lane & 15;
    int ldm4_c = ((lane >> 4) & 1) * 8;
    int a_lr = wm * 16 + ldm4_r;

    float sm_scale_log2 = sm_scale * LOG2E_F;

    uint32_t fp_bits = 0u;  // [0..3] q_fp_mask, [4] kv_fp, [8..11] do_fp_mask (if N_Q != N_DO)
    int q_stage = 0;
    int do_stage = 0;
    int red_slot = 0;
    int c_seq = 0;
    int tile_id = attn_clc_consumer_next(clc_base, clc_tid_ptr, c_seq);

    while (tile_id >= 0) {
        ptx_mbar_wait_parity_acquire_cta(mb_kv_full, (fp_bits >> 4) & 1u);
        int4 ti = *sTileInfo;
        int n_gi = *sGiCnt;
        int hk = ti.x;
        int kt = ti.y;
        int qt_start = ti.z;
        int qt_end = ti.w;

        uint32_t k_reg[(KV_MODE >= 1) ? DK_K16 : 1][4];
        uint32_t v_reg[(KV_MODE == 1) ? DV_K16 : 1][4];
        if constexpr (KV_MODE >= 1) {
            if constexpr (N_Q > 1) q_stage = 0;
            if constexpr (N_DO > 1 && N_Q != N_DO) do_stage = 0;
            #pragma unroll
            for (int k16 = 0; k16 < DK_K16; ++k16) {
                ptx_ldmatrix_x4_saddr(
                    k_reg[k16][0], k_reg[k16][1], k_reg[k16][2], k_reg[k16][3],
                    sK_base + bf16_tma_strip_off<STRIP>(a_lr, dk_off + k16 * 16 + ldm4_c, BK)
                );
            }
            if constexpr (KV_MODE == 1) {
                #pragma unroll
                for (int k16 = 0; k16 < DV_K16; ++k16) {
                    ptx_ldmatrix_x4_saddr(
                        v_reg[k16][0], v_reg[k16][1], v_reg[k16][2], v_reg[k16][3],
                        sV_base + bf16_tma_strip_off<STRIP>(a_lr, dv_off + k16 * 16 + ldm4_c, BK)
                    );
                }
            }
            attn_release_smem(mb_kv_empty);
            if constexpr (KV_MODE == 2) {
                ptx_mbar_wait_parity_acquire_cta(mb_v_full, (fp_bits >> 4) & 1u);
            }
        }
        fp_bits ^= (1u << 4);

        int rk_hi = kt * BK + wm * 16 + g;
        int qmin_hi;
        uint32_t qlen_hi;
        int qmin_lo;
        uint32_t qlen_lo;
        {
            int qmax_tmp;
            bf16_hoist_k_qbounds(rk_hi, doc_start, doc_end, T, causal, window_size, qmin_hi, qmax_tmp, qlen_hi);
            bf16_hoist_k_qbounds(rk_hi + 8, doc_start, doc_end, T, causal, window_size, qmin_lo, qmax_tmp, qlen_lo);
        }

        float dk_acc[4][DK_NT];
        float dv_acc[4][DV_NT];
        attn_zero_acc4(dk_acc);
        attn_zero_acc4(dv_acc);

        for (int gi = 0; gi < n_gi; ++gi) {
            for (int qt = qt_start; qt < qt_end; ++qt) {
                int q0 = qt * BQ;
                int q1 = q0 + BQ;
                int qs = q_stage;
                ptx_mbar_wait_parity_acquire_cta(mb_q_full + qs * 8u, (fp_bits >> qs) & 1u);
                if constexpr (N_Q != N_DO) fp_bits ^= (1u << qs);
                uint32_t sq_addr = sQ_base + qs * Q_TILE_B;
                const float2* sLD_b = sLD + qs * BQ;
                q_stage = (qs + 1 == N_Q) ? 0 : (qs + 1);

                // 1. S^T = K @ Q^T
                float st_acc[4][BQ_NT];
                attn_zero_acc4(st_acc);
                constexpr bool UNROLL_SK = !(DK_PAD >= 512 && KV_MODE == 0);
                bf16_mma_nt2_loop<DK_K16, BQ_NT, BQ_NT2, STRIP, BK, BQ, (KV_MODE >= 1), (KV_MODE >= 1) ? DK_K16 : 1, false, UNROLL_SK>(
                    st_acc, k_reg, sK_base, sq_addr, a_lr, dk_off, ldm4_r, ldm4_c
                );
                bf16_reduce_wd_plan<WARP_M, WARP_D, BQ_NT, RedPlan::MODE, RedPlan::RED_WN>(
                    st_acc, sRed, wm, wd, lane, red_slot
                );

                int ds = (N_Q == N_DO) ? qs : do_stage;
                if constexpr (N_Q == N_DO) {
                    ptx_mbar_wait_parity_acquire_cta(mb_do_full + ds * 8u, (fp_bits >> ds) & 1u);
                    fp_bits ^= (1u << ds);
                } else {
                    ptx_mbar_wait_parity_acquire_cta(mb_do_full + ds * 8u, (fp_bits >> (8 + ds)) & 1u);
                    fp_bits ^= (1u << (8 + ds));
                    do_stage = (ds + 1 == N_DO) ? 0 : (ds + 1);
                }
                uint32_t sdo_addr = sdO_base + ds * DO_TILE_B;

                bool warp_is_full = __all_sync(
                    0xffffffffu,
                    (q0 >= qmin_hi) && (q1 <= qmin_hi + static_cast<int>(qlen_hi))
                        && (q0 >= qmin_lo) && (q1 <= qmin_lo + static_cast<int>(qlen_lo))
                );
                // 2. Softmax P^T + dV += P^T @ dO (single-pass: st_acc dies progressively)
                uint32_t pe_b16[2][BQ_NT];
                float tmax_p = -1e30f;
                #pragma unroll
                for (int k16 = 0; k16 < BQ_K16; ++k16) {
                    uint32_t pa[4];
                    if (warp_is_full && !(softcap > 0.0f)) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            int wn = k16 * 2 + h;
                            int qo0 = wn * 8 + (lt << 1);
                            float l0 = sLD_b[qo0].x;
                            float l1 = sLD_b[qo0 + 1].x;
                            float d0 = __fmaf_rn(st_acc[0][wn], sm_scale_log2, -l0);
                            float d1 = __fmaf_rn(st_acc[1][wn], sm_scale_log2, -l1);
                            float d2 = __fmaf_rn(st_acc[2][wn], sm_scale_log2, -l0);
                            float d3 = __fmaf_rn(st_acc[3][wn], sm_scale_log2, -l1);
                            tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                            uint32_t p01 = f32x2_to_bf16x2(fast_ex2_f32(d0), fast_ex2_f32(d1));
                            uint32_t p23 = f32x2_to_bf16x2(fast_ex2_f32(d2), fast_ex2_f32(d3));
                            pa[h * 2 + 0] = p01;
                            pa[h * 2 + 1] = p23;
                            pe_b16[0][wn] = p01;
                            pe_b16[1][wn] = p23;
                        }
                    } else {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            int wn = k16 * 2 + h;
                            int qo0 = wn * 8 + (lt << 1);
                            float l0 = sLD_b[qo0].x;
                            float l1 = sLD_b[qo0 + 1].x;
                            float s0;
                            float s1;
                            float s2;
                            float s3;
                            float cd0 = 1.0f;
                            float cd1 = 1.0f;
                            float cd2 = 1.0f;
                            float cd3 = 1.0f;
                            if (softcap > 0.0f) {
                                float sc_cap = sm_scale * attn_rcp_f32(softcap);
                                float softcap_log2 = softcap * LOG2E_F;
                                float th0 = fast_tanh_f32(st_acc[0][wn] * sc_cap);
                                float th1 = fast_tanh_f32(st_acc[1][wn] * sc_cap);
                                float th2 = fast_tanh_f32(st_acc[2][wn] * sc_cap);
                                float th3 = fast_tanh_f32(st_acc[3][wn] * sc_cap);
                                s0 = softcap_log2 * th0;
                                s1 = softcap_log2 * th1;
                                s2 = softcap_log2 * th2;
                                s3 = softcap_log2 * th3;
                                cd0 = fmaf(-th0, th0, 1.0f);
                                cd1 = fmaf(-th1, th1, 1.0f);
                                cd2 = fmaf(-th2, th2, 1.0f);
                                cd3 = fmaf(-th3, th3, 1.0f);
                            } else {
                                s0 = st_acc[0][wn] * sm_scale_log2;
                                s1 = st_acc[1][wn] * sm_scale_log2;
                                s2 = st_acc[2][wn] * sm_scale_log2;
                                s3 = st_acc[3][wn] * sm_scale_log2;
                            }
                            if (!warp_is_full) {
                                int qc0 = q0 + qo0;
                                if (static_cast<uint32_t>(qc0 - qmin_hi) >= qlen_hi) s0 = -1e30f;
                                if (static_cast<uint32_t>(qc0 + 1 - qmin_hi) >= qlen_hi) s1 = -1e30f;
                                if (static_cast<uint32_t>(qc0 - qmin_lo) >= qlen_lo) s2 = -1e30f;
                                if (static_cast<uint32_t>(qc0 + 1 - qmin_lo) >= qlen_lo) s3 = -1e30f;
                            }
                            float d0 = s0 - l0;
                            float d1 = s1 - l1;
                            float d2 = s2 - l0;
                            float d3 = s3 - l1;
                            tmax_p = fmaxf(tmax_p, fmaxf(fmaxf(d0, d1), fmaxf(d2, d3)));
                            float p0 = fast_ex2_f32(d0);
                            float p1 = fast_ex2_f32(d1);
                            float p2 = fast_ex2_f32(d2);
                            float p3 = fast_ex2_f32(d3);
                            pa[h * 2 + 0] = f32x2_to_bf16x2(p0, p1);
                            pa[h * 2 + 1] = f32x2_to_bf16x2(p2, p3);
                            pe_b16[0][wn] = f32x2_to_bf16x2(p0 * cd0, p1 * cd1);
                            pe_b16[1][wn] = f32x2_to_bf16x2(p2 * cd2, p3 * cd3);
                        }
                    }
                    bf16_mma_trans_kstep<DV_NT, DV_NT2, STRIP, BQ>(
                        dv_acc, pa[0], pa[1], pa[2], pa[3], sdo_addr, k16 * 16 + ldm4_r, dv_off, ldm4_c
                    );
                }

                // 3. Reuse st_acc for dP^T = V @ dO^T -> dS^T (HMUL2) -> dK += dS^T @ Q
                // Identical across all WARP_D warps in wm (st_acc already reduced; qmin/qlen independent of wd).
                bool skip_dk = __all_sync(0xffffffffu, tmax_p < -24.0f);
                if (!skip_dk) {
                    attn_zero_acc4(st_acc);
                    constexpr bool UNROLL_DP = !(DV_PAD >= 512 && KV_MODE != 1);
                    bf16_mma_nt2_loop<DV_K16, BQ_NT, BQ_NT2, STRIP, BK, BQ, (KV_MODE == 1), (KV_MODE == 1) ? DV_K16 : 1, false, UNROLL_DP>(
                        st_acc, v_reg, sV_base, sdo_addr, a_lr, dv_off, ldm4_r, ldm4_c
                    );
                    attn_release_smem(mb_do_empty + ds * 8u);
                    bf16_reduce_wd_plan<WARP_M, WARP_D, BQ_NT, RedPlan::MODE, RedPlan::RED_WN>(
                        st_acc, sRed, wm, wd, lane, red_slot
                    );

                    #pragma unroll
                    for (int k16 = 0; k16 < BQ_K16; ++k16) {
                        int w0 = k16 * 2;
                        int w1 = w0 + 1;
                        int qo0 = w0 * 8 + (lt << 1);
                        int qo1 = w1 * 8 + (lt << 1);
                        float dl0 = sLD_b[qo0].y;
                        float dl1 = sLD_b[qo0 + 1].y;
                        float dl2 = sLD_b[qo1].y;
                        float dl3 = sLD_b[qo1 + 1].y;
                        uint32_t dsa0 = ptx_bf16x2_mul(pe_b16[0][w0], f32x2_to_bf16x2(st_acc[0][w0] - dl0, st_acc[1][w0] - dl1));
                        uint32_t dsa1 = ptx_bf16x2_mul(pe_b16[1][w0], f32x2_to_bf16x2(st_acc[2][w0] - dl0, st_acc[3][w0] - dl1));
                        uint32_t dsa2 = ptx_bf16x2_mul(pe_b16[0][w1], f32x2_to_bf16x2(st_acc[0][w1] - dl2, st_acc[1][w1] - dl3));
                        uint32_t dsa3 = ptx_bf16x2_mul(pe_b16[1][w1], f32x2_to_bf16x2(st_acc[2][w1] - dl2, st_acc[3][w1] - dl3));
                        bf16_mma_trans_kstep<DK_NT, DK_NT2, STRIP, BQ>(
                            dk_acc, dsa0, dsa1, dsa2, dsa3, sq_addr, k16 * 16 + ldm4_r, dk_off, ldm4_c
                        );
                    }
                } else {
                    attn_release_smem(mb_do_empty + ds * 8u);
                }
                attn_release_smem(mb_q_empty + qs * 8u);
            }
        }
        if constexpr (KV_MODE == 0) {
            attn_release_smem(mb_kv_empty);
        } else if constexpr (KV_MODE == 2) {
            attn_release_smem(mb_v_empty);
        }

        bool use_red = (split_g > 1);
        bf16_store_pair_256<DK_NT, true, true>(dK_out, dk_acc, sm_scale, sm_scale, rk_hi, rk_hi + 8, T, H_k, hk, dk_off, D_k, lt, use_red);
        bf16_store_pair_256<DV_NT, false, true>(dV_out, dv_acc, 1.0f, 1.0f, rk_hi, rk_hi + 8, T, H_k, hk, dv_off, D_v, lt, use_red);
        tile_id = attn_clc_consumer_next(clc_base, clc_tid_ptr, c_seq);
    }
    ptx_pdl_launch_dependents();
}

#define DEF_BF16_BWD_DKV_TMA(NAME, DKP, DVP, BK, BQ, NQ, NDO, WM, WD, STRIP, KVM, NTHR, MINCTA, RP, RC) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __grid_constant__ PtxTensorMap tq, const __grid_constant__ PtxTensorMap tdo, \
    const __grid_constant__ PtxTensorMap tk, const __grid_constant__ PtxTensorMap tv, \
    const float2* ld_ht, const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* dk, __nv_bfloat16* dv, \
    int T, int T_pad, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap, int split_g \
) { \
    bf16_bwd_dkv_tma_impl<DKP, DVP, BK, BQ, NQ, NDO, WM, WD, STRIP, KVM, NTHR, MINCTA, RP, RC>( \
        &tq, &tdo, &tk, &tv, ld_ht, ds, de, dk, dv, T, T_pad, Hq, Hk, Dk, Dv, causal, win, scale, cap, split_g \
    ); \
}

// 13 General Decoupled SM121A BF16 Backward dKV Buckets (DK_PAD<=576, DV_PAD<=512, 0 B spills)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_64_64,    64,  64,  64, 64, 3, 2, 4, 1, 64, 1, 256, 2, 40, 216)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_96_64,    96,  64, 128, 64, 3, 3, 8, 1, 32, 1, 384, 1, 40, 232)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_96_96,    96,  96, 128, 64, 3, 3, 8, 1, 32, 1, 384, 1, 24, 240)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_128_64,  128,  64, 128, 64, 2, 2, 8, 1, 64, 0, 384, 1, 40, 232)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_128_128, 128, 128, 128, 32, 2, 2, 8, 1, 64, 0, 384, 1, 40, 232)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_192_128, 192, 128,  64, 32, 2, 2, 4, 2, 64, 1, 384, 1, 24, 240)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_256_128, 256, 128,  64, 32, 2, 2, 4, 2, 64, 1, 384, 1, 40, 232)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_256_256, 256, 256,  64, 16, 3, 3, 4, 2, 64, 2, 384, 1, 24, 240)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_320_256, 320, 256,  32, 32, 2, 2, 2, 4, 64, 1, 384, 1, 40, 232)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_512_256, 512, 256,  32, 16, 2, 2, 2, 4, 64, 2, 384, 1, 40, 232)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_512_512, 512, 512,  16, 16, 2, 1, 1, 4, 64, 0, 256, 1, 40, 248)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_576_256, 576, 256,  32, 16, 2, 2, 2, 4, 64, 2, 384, 1, 24, 240)
DEF_BF16_BWD_DKV_TMA(mt_attn_bf16_bwd_dkv_576_512, 576, 512,  16, 16, 2, 1, 1, 4, 64, 0, 256, 1, 40, 248)
