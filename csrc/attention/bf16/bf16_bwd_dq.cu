// SM121A (Blackwell GB10) 3D-TMA Warp-Specialized CLC BF16 Flex-Attention Backward dQ.
// Zero pack/transpose kernels: streams Q, dO, K, V directly via UTMALDG.3D.
// Supports causal, bidirectional, GQA, sliding window, softcap, ragged cu_seqlens,
// general decoupled MLA (DK_PAD<=576, DV_PAD<=512), native Dh=96 (64B swizzle), 256b epilogue, and PDL.

#include "attention/bf16/bf16_common.cuh"

// QDO_MODE == 0: dedicated sQ + sdO in SMEM.
// QDO_MODE == 1: stage Q + dO in sK+sV and hold both in registers.
// QDO_MODE == 2: dedicated sdO in SMEM, stage Q in sK+sV into q_reg.
template <
    int DK_PAD, int DV_PAD, int BQ, int BK, int N_K, int N_V,
    int WARP_M, int WARP_D, int STRIP, int QDO_MODE,
    int NTHR, int MINCTA, int REGP, int REGC
>
__device__ __forceinline__ void bf16_bwd_dq_tma_impl(
    const PtxTensorMap* tmap_q,
    const PtxTensorMap* tmap_do,
    const PtxTensorMap* tmap_k,
    const PtxTensorMap* tmap_v,
    const __nv_bfloat16* __restrict__ O_fwd,
    const float* __restrict__ LSE_log2,
    const __nv_bfloat16* __restrict__ sink,
    float2* __restrict__ LD_ht,
    float* __restrict__ d_sink_f32,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    int T, int T_pad, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    static_assert(AttnRegPoolGuard<NTHR, MINCTA, WARP_M * WARP_D, REGP, REGC>::ok, "Reg pool guard");
    ptx_pragma_mma_throughput();

    constexpr int N_CWARPS  = WARP_M * WARP_D;
    constexpr int DK_WARP   = DK_PAD / WARP_D;
    constexpr int DV_WARP   = DV_PAD / WARP_D;
    constexpr int DK_K16    = DK_WARP / 16;
    constexpr int DV_K16    = DV_WARP / 16;
    constexpr int DK_NT     = DK_WARP / 8;
    constexpr int DK_NT2    = DK_WARP / 16;
    constexpr int BK_NT     = BK / 8;
    constexpr int BK_NT2    = BK / 16;
    constexpr int BK_K16    = BK / 16;
    constexpr int Q_TILE_B  = BQ * DK_PAD * 2;
    constexpr int DO_TILE_B = BQ * DV_PAD * 2;
    constexpr int K_TILE_B  = BK * DK_PAD * 2;
    constexpr int V_TILE_B  = BK * DV_PAD * 2;
    constexpr int DK_STRIPS = DK_PAD / STRIP;
    constexpr int DV_STRIPS = DV_PAD / STRIP;
    constexpr int Q_STRIP_B = BQ * STRIP * 2;
    constexpr int K_STRIP_B = BK * STRIP * 2;

    constexpr int QDO_SMEM_B = (QDO_MODE == 0) ? (Q_TILE_B + DO_TILE_B) : ((QDO_MODE == 2) ? DO_TILE_B : 0);
    constexpr int KV_SMEM_B  = N_K * K_TILE_B + N_V * V_TILE_B;
    static_assert(QDO_MODE != 1 || (Q_TILE_B + DO_TILE_B) <= KV_SMEM_B, "Q+dO staging exceeds sK+sV");
    static_assert(QDO_MODE != 2 || Q_TILE_B <= KV_SMEM_B, "Q staging exceeds sK+sV");
    constexpr int DATA_B    = QDO_SMEM_B + KV_SMEM_B;
    constexpr int SMEM_LIM  = (MINCTA == 2) ? 50176 : 101376;
    constexpr int META_B    = ((32 + (N_K + N_V) * 16 + 15) & ~15) + ATTN_CLC_SMEM_BYTES + BQ * 4 + N_CWARPS * 4;
    constexpr int META_ALN  = (META_B + 127) & ~127;
    constexpr int AVAIL_RED = SMEM_LIM - DATA_B - META_ALN;
    using RedPlan = Bf16RedPlan<WARP_M, WARP_D, BK_NT, AVAIL_RED>;
    constexpr int RED_B     = RedPlan::RED_B;
    static_assert(((DATA_B + RED_B + 127) & ~127) + META_ALN <= SMEM_LIM, "SMEM exceeds SM121A limit");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t smem_base = ptx_smem_u32(smem_raw);
    uint32_t sQ_base   = (QDO_MODE == 0) ? smem_base : ((QDO_MODE == 1) ? smem_base : (smem_base + DO_TILE_B));
    uint32_t sdO_base  = (QDO_MODE == 0) ? (smem_base + Q_TILE_B) : ((QDO_MODE == 1) ? (smem_base + Q_TILE_B) : smem_base);
    const uint8_t* sdO_ptr = smem_raw + (sdO_base - smem_base);
    uint32_t sK_base   = smem_base + QDO_SMEM_B;
    uint32_t sV_base   = sK_base + N_K * K_TILE_B;
    uint32_t red_off   = (sV_base - smem_base) + N_V * V_TILE_B;
    float* sRed        = reinterpret_cast<float*>(smem_raw + red_off);
    uint32_t mb_base   = (smem_base + red_off + RED_B + 127u) & ~127u;

    uint32_t mb_q_full   = mb_base;
    uint32_t mb_q_empty  = mb_base + 8u;
    uint32_t mb_do_full  = mb_base + 16u;
    uint32_t mb_do_empty = mb_base + 24u;
    uint32_t mb_k_full   = mb_base + 32u;
    uint32_t mb_k_empty  = mb_k_full + N_K * 8u;
    uint32_t mb_v_full   = mb_k_empty + N_K * 8u;
    uint32_t mb_v_empty  = mb_v_full + N_V * 8u;
    uint32_t clc_base    = (mb_v_empty + N_V * 8u + 15u) & ~15u;
    int* clc_tid_ptr     = reinterpret_cast<int*>(smem_raw + (clc_base - smem_base) + 80u);
    float* sDelta        = reinterpret_cast<float*>(smem_raw + (clc_base - smem_base) + ATTN_CLC_SMEM_BYTES);
    float* sDsink        = sDelta + BQ;

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (tid == 0) {
        ptx_mbar_init(mb_q_full, 1u);
        ptx_mbar_init(mb_q_empty, N_CWARPS);
        ptx_mbar_init(mb_do_full, 1u);
        ptx_mbar_init(mb_do_empty, N_CWARPS);
        #pragma unroll
        for (int s = 0; s < N_K; ++s) {
            ptx_mbar_init(mb_k_full + s * 8u, 1u);
            ptx_mbar_init(mb_k_empty + s * 8u, N_CWARPS);
        }
        #pragma unroll
        for (int s = 0; s < N_V; ++s) {
            ptx_mbar_init(mb_v_full + s * 8u, 1u);
            ptx_mbar_init(mb_v_empty + s * 8u, N_CWARPS);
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
            int n_qt = (T + BQ - 1) / BQ;
            int n_kt = (T + BK - 1) / BK;
            int G = H_q / H_k;
            int h_grp = (REGP >= 40) ? bf16_l2_h_grp(H_k, T, (D_k + D_v) * 2, window_size, 16 * 1024 * 1024) : H_k;
            ptx_pdl_wait();
            uint64_t l2_hot = ptx_createpolicy_l2_evict_last();
            int tile_id = static_cast<int>(blockIdx.x);
            int seq = 0;
            uint32_t clc_p0 = 0u;
            uint32_t clc_p1 = 0u;
            uint32_t done_p0 = 0u;
            uint32_t done_p1 = 0u;
            if (ptx_elect_sync()) {
                attn_clc_producer_start(clc_base, clc_tid_ptr, tile_id);
            }
            ptx_bar_warp_sync();

            uint32_t q_ep = 0u;
            uint32_t do_ep = 0u;
            uint32_t k_ep_mask = 0u;
            uint32_t v_ep_mask = 0u;
            int k_stage = 0;
            int v_stage = 0;
            int kv_issued = 0;
            int tile_idx = 0;
            while (tile_id >= 0) {
                int hq;
                int hk;
                int qt;
                if constexpr (REGP >= 40) {
                    bf16_decode_q_tile_l2(tile_id, n_qt, H_k, G, h_grp, causal, hq, hk, qt);
                } else {
                    attn_decode_q_tile_lpt(tile_id, n_qt, G, causal, hq, hk, qt);
                }
                int q0 = qt * BQ;
                int kt_start;
                int kt_end;
                attn_compute_k_range<BQ, BK>(q0, T, n_kt, causal, window_size, doc_start, doc_end, kt_start, kt_end);
                if (ptx_elect_sync()) {
                    if constexpr (QDO_MODE == 0) {
                        if (tile_idx > 0) {
                            ptx_mbar_wait_parity_acquire_cta(mb_q_empty, q_ep);
                            q_ep ^= 1u;
                        }
                        ptx_mbar_arrive_expect_tx_release_cta(mb_q_full, Q_TILE_B + DO_TILE_B);
                        uint64_t l2_ef = ptx_createpolicy_l2_evict_first();
                        bf16_tma_load_strips<DK_STRIPS, STRIP, Q_STRIP_B>(sQ_base, tmap_q, hq, q0, mb_q_full, l2_ef);
                        bf16_tma_load_strips<DV_STRIPS, STRIP, Q_STRIP_B>(sdO_base, tmap_do, hq, q0, mb_q_full, l2_ef);
                    } else {
                        #pragma unroll
                        for (int s = 0; s < N_K; ++s) {
                            if (kv_issued > s) {
                                ptx_mbar_wait_parity_acquire_cta(mb_k_empty + s * 8u, (k_ep_mask >> s) & 1u);
                                k_ep_mask ^= (1u << s);
                            }
                        }
                        #pragma unroll
                        for (int s = 0; s < N_V; ++s) {
                            if (kv_issued > s) {
                                ptx_mbar_wait_parity_acquire_cta(mb_v_empty + s * 8u, (v_ep_mask >> s) & 1u);
                                v_ep_mask ^= (1u << s);
                            }
                        }
                        k_stage = 0;
                        v_stage = 0;
                        kv_issued = 0;
                        if constexpr (QDO_MODE == 1) {
                            uint64_t l2_ef = ptx_createpolicy_l2_evict_first();
                            ptx_mbar_arrive_expect_tx_release_cta(mb_q_full, Q_TILE_B + DO_TILE_B);
                            bf16_tma_load_strips<DK_STRIPS, STRIP, Q_STRIP_B>(sQ_base, tmap_q, hq, q0, mb_q_full, l2_ef);
                            bf16_tma_load_strips<DV_STRIPS, STRIP, Q_STRIP_B>(sdO_base, tmap_do, hq, q0, mb_q_full, l2_ef);
                            ptx_mbar_wait_parity_acquire_cta(mb_q_empty, q_ep);
                            q_ep ^= 1u;
                        } else {
                            if (tile_idx > 0) {
                                ptx_mbar_wait_parity_acquire_cta(mb_do_empty, do_ep);
                                do_ep ^= 1u;
                            }
                            uint64_t l2_ef = ptx_createpolicy_l2_evict_first();
                            ptx_mbar_arrive_expect_tx_release_cta(mb_q_full, Q_TILE_B);
                            ptx_mbar_arrive_expect_tx_release_cta(mb_do_full, DO_TILE_B);
                            bf16_tma_load_strips<DK_STRIPS, STRIP, Q_STRIP_B>(sQ_base, tmap_q, hq, q0, mb_q_full, l2_ef);
                            bf16_tma_load_strips<DV_STRIPS, STRIP, Q_STRIP_B>(sdO_base, tmap_do, hq, q0, mb_do_full, l2_ef);
                            ptx_mbar_wait_parity_acquire_cta(mb_q_empty, q_ep);
                            q_ep ^= 1u;
                        }
                    }

                    for (int kt = kt_start; kt < kt_end; ++kt) {
                        int k0 = kt * BK;
                        int ks = k_stage;
                        if (kv_issued >= N_K) {
                            ptx_mbar_wait_parity_acquire_cta(mb_k_empty + ks * 8u, (k_ep_mask >> ks) & 1u);
                            k_ep_mask ^= (1u << ks);
                        }
                        ptx_mbar_arrive_expect_tx_release_cta(mb_k_full + ks * 8u, K_TILE_B);
                        bf16_tma_load_strips<DK_STRIPS, STRIP, K_STRIP_B>(
                            sK_base + ks * K_TILE_B, tmap_k, hk, k0, mb_k_full + ks * 8u, l2_hot
                        );
                        k_stage = (ks + 1 == N_K) ? 0 : (ks + 1);

                        int vs = (N_K == N_V) ? ks : v_stage;
                        if (kv_issued >= N_V) {
                            ptx_mbar_wait_parity_acquire_cta(mb_v_empty + vs * 8u, (v_ep_mask >> vs) & 1u);
                            v_ep_mask ^= (1u << vs);
                        }
                        ptx_mbar_arrive_expect_tx_release_cta(mb_v_full + vs * 8u, V_TILE_B);
                        bf16_tma_load_strips<DV_STRIPS, STRIP, K_STRIP_B>(
                            sV_base + vs * V_TILE_B, tmap_v, hk, k0, mb_v_full + vs * 8u, l2_hot
                        );
                        if constexpr (N_K != N_V) {
                            v_stage = (vs + 1 == N_V) ? 0 : (vs + 1);
                        }
                        ++kv_issued;
                    }
                }
                ++tile_idx;
                ptx_bar_warp_sync();
                tile_id = attn_clc_producer_next(clc_base, clc_tid_ptr, seq, clc_p0, clc_p1, done_p0, done_p1);
            }
            ptx_pdl_launch_dependents();
        }
        return;
    }

    if constexpr (NTHR * MINCTA > 256) {
        ptx_setmaxnreg_inc<REGC>();
    }
    int n_qt = (T + BQ - 1) / BQ;
    int n_kt = (T + BK - 1) / BK;
    int G = H_q / H_k;
    int h_grp = (REGP >= 40) ? bf16_l2_h_grp(H_k, T, (D_k + D_v) * 2, window_size, 16 * 1024 * 1024) : H_k;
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
    float sc_cap        = (softcap > 0.0f) ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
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
        if constexpr (REGP >= 40) {
            bf16_decode_q_tile_l2(tile_id, n_qt, H_k, G, h_grp, causal, hq, hk, qt);
        } else {
            attn_decode_q_tile_lpt(tile_id, n_qt, G, causal, hq, hk, qt);
        }
        int q0 = qt * BQ;
        int r_hi = q0 + wm * 16 + g;
        int r_lo = r_hi + 8;
        int kt_start;
        int kt_end;
        attn_compute_k_range<BQ, BK>(q0, T, n_kt, causal, window_size, doc_start, doc_end, kt_start, kt_end);

        float lse_hi = (r_hi < T) ? LSE_log2[static_cast<int64_t>(r_hi) * H_q + hq] : 1e30f;
        float lse_lo = (r_lo < T) ? LSE_log2[static_cast<int64_t>(r_lo) * H_q + hq] : 1e30f;

        int kmin_hi;
        int kmax_hi_tmp;
        uint32_t klen_hi;
        int kmin_lo;
        int kmax_lo_tmp;
        uint32_t klen_lo;
        bf16_hoist_q_kbounds(r_hi, doc_start, doc_end, T, causal, window_size, kmin_hi, kmax_hi_tmp, klen_hi);
        bf16_hoist_q_kbounds(r_lo, doc_start, doc_end, T, causal, window_size, kmin_lo, kmax_lo_tmp, klen_lo);

        ptx_mbar_wait_parity_acquire_cta(mb_q_full, q_fp);
        q_fp ^= 1u;
        uint32_t q_reg [(QDO_MODE >= 1) ? DK_K16 : 1][4];
        uint32_t do_reg[(QDO_MODE == 1) ? DV_K16 : 1][4];
        if constexpr (QDO_MODE == 0) {
            bf16_bwd_dq_fused_delta_dsink<DV_PAD, BQ, STRIP, N_CWARPS>(
                sdO_ptr, O_fwd, LSE_log2, sink, LD_ht, d_sink_f32, sDelta, sDsink,
                q0, hq, T, T_pad, H_q, D_v, tid, wid, lane
            );
        } else {
            k_stage = 0;
            v_stage = 0;
            #pragma unroll
            for (int k16 = 0; k16 < DK_K16; ++k16) {
                ptx_ldmatrix_x4_saddr(
                    q_reg[k16][0], q_reg[k16][1], q_reg[k16][2], q_reg[k16][3],
                    sQ_base + bf16_tma_strip_off<STRIP>(a_lr, dk_off + k16 * 16 + ldm4_c, BQ)
                );
            }
            if constexpr (QDO_MODE == 1) {
                #pragma unroll
                for (int k16 = 0; k16 < DV_K16; ++k16) {
                    ptx_ldmatrix_x4_saddr(
                        do_reg[k16][0], do_reg[k16][1], do_reg[k16][2], do_reg[k16][3],
                        sdO_base + bf16_tma_strip_off<STRIP>(a_lr, dv_off + k16 * 16 + ldm4_c, BQ)
                    );
                }
                bf16_bwd_dq_fused_delta_dsink<DV_PAD, BQ, STRIP, N_CWARPS>(
                    sdO_ptr, O_fwd, LSE_log2, sink, LD_ht, d_sink_f32, sDelta, sDsink,
                    q0, hq, T, T_pad, H_q, D_v, tid, wid, lane
                );
            }
            attn_release_smem(mb_q_empty);
            if constexpr (QDO_MODE == 2) {
                ptx_mbar_wait_parity_acquire_cta(mb_do_full, do_fp);
                do_fp ^= 1u;
                bf16_bwd_dq_fused_delta_dsink<DV_PAD, BQ, STRIP, N_CWARPS>(
                    sdO_ptr, O_fwd, LSE_log2, sink, LD_ht, d_sink_f32, sDelta, sDsink,
                    q0, hq, T, T_pad, H_q, D_v, tid, wid, lane
                );
            }
        }
        float dlt_hi = sDelta[wm * 16 + g];
        float dlt_lo = sDelta[wm * 16 + g + 8];

        float dq_acc[4][DK_NT];
        attn_zero_acc4(dq_acc);

        for (int kt = kt_start; kt < kt_end; ++kt) {
            int k0 = kt * BK;
            int k1 = k0 + BK;
            int ks = k_stage;
            ptx_mbar_wait_parity_acquire_cta(mb_k_full + ks * 8u, (k_fp_mask >> ks) & 1u);
            k_fp_mask ^= (1u << ks);
            uint32_t sk_addr = sK_base + ks * K_TILE_B;
            k_stage = (ks + 1 == N_K) ? 0 : (ks + 1);

            int kmax_hi = kmin_hi + static_cast<int>(klen_hi);
            int kmax_lo = kmin_lo + static_cast<int>(klen_lo);

            float s_acc[4][BK_NT];
            attn_zero_acc4(s_acc);
            bf16_mma_nt2_loop<DK_K16, BK_NT, BK_NT2, STRIP, BQ, BK, QDO_MODE >= 1>(
                s_acc, q_reg, sQ_base, sk_addr, a_lr, dk_off, ldm4_r, ldm4_c
            );
            bf16_reduce_wd_plan<WARP_M, WARP_D, BK_NT, RedPlan::MODE, RedPlan::RED_WN>(
                s_acc, sRed, wm, wd, lane, red_slot
            );

            // Overlap MUFU.EX2 + masking + softcap derivative with V[vs] TMA arrival (in-place s_acc -> p_eff).
            bool warp_is_full = __all_sync(
                0xffffffffu,
                (k0 >= kmin_hi) && (k1 <= kmax_hi) && (k0 >= kmin_lo) && (k1 <= kmax_lo)
            );
            if (warp_is_full && !has_softcap) {
                #pragma unroll
                for (int wn = 0; wn < BK_NT; ++wn) {
                    s_acc[0][wn] = fast_ex2_f32(__fmaf_rn(s_acc[0][wn], sm_scale_log2, -lse_hi));
                    s_acc[1][wn] = fast_ex2_f32(__fmaf_rn(s_acc[1][wn], sm_scale_log2, -lse_hi));
                    s_acc[2][wn] = fast_ex2_f32(__fmaf_rn(s_acc[2][wn], sm_scale_log2, -lse_lo));
                    s_acc[3][wn] = fast_ex2_f32(__fmaf_rn(s_acc[3][wn], sm_scale_log2, -lse_lo));
                }
            } else {
                #pragma unroll
                for (int wn = 0; wn < BK_NT; ++wn) {
                    int kc0 = k0 + wn * 8 + (lt << 1);
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        int kc = kc0 + (e & 1);
                        int km = (e < 2) ? kmin_hi : kmin_lo;
                        uint32_t kl = (e < 2) ? klen_hi : klen_lo;
                        float lse_r = (e < 2) ? lse_hi : lse_lo;
                        bool m = (!warp_is_full) && (static_cast<uint32_t>(kc - km) >= kl);
                        float s_log2;
                        float cap_d = 1.0f;
                        if (has_softcap) {
                            float tv = fast_tanh_f32(s_acc[e][wn] * sc_cap);
                            s_log2 = softcap_log2 * tv;
                            cap_d = fmaf(-tv, tv, 1.0f);
                        } else {
                            s_log2 = s_acc[e][wn] * sm_scale_log2;
                        }
                        s_acc[e][wn] = m ? 0.0f : (fast_ex2_f32(s_log2 - lse_r) * cap_d);
                    }
                }
            }

            int vs = v_stage;
            ptx_mbar_wait_parity_acquire_cta(mb_v_full + vs * 8u, (v_fp_mask >> vs) & 1u);
            v_fp_mask ^= (1u << vs);
            uint32_t sv_addr = sV_base + vs * V_TILE_B;
            v_stage = (vs + 1 == N_V) ? 0 : (vs + 1);

            float dp_acc[4][BK_NT];
            attn_zero_acc4(dp_acc);
            bf16_mma_nt2_loop<DV_K16, BK_NT, BK_NT2, STRIP, BQ, BK, QDO_MODE == 1>(
                dp_acc, do_reg, sdO_base, sv_addr, a_lr, dv_off, ldm4_r, ldm4_c
            );
            attn_release_smem(mb_v_empty + vs * 8u);
            bf16_reduce_wd_plan<WARP_M, WARP_D, BK_NT, RedPlan::MODE, RedPlan::RED_WN>(
                dp_acc, sRed, wm, wd, lane, red_slot
            );
            #pragma unroll
            for (int k16 = 0; k16 < BK_K16; ++k16) {
                int w0 = k16 * 2;
                int w1 = w0 + 1;
                uint32_t a0 = f32x2_to_bf16x2(s_acc[0][w0] * (dp_acc[0][w0] - dlt_hi), s_acc[1][w0] * (dp_acc[1][w0] - dlt_hi));
                uint32_t a1 = f32x2_to_bf16x2(s_acc[2][w0] * (dp_acc[2][w0] - dlt_lo), s_acc[3][w0] * (dp_acc[3][w0] - dlt_lo));
                uint32_t a2 = f32x2_to_bf16x2(s_acc[0][w1] * (dp_acc[0][w1] - dlt_hi), s_acc[1][w1] * (dp_acc[1][w1] - dlt_hi));
                uint32_t a3 = f32x2_to_bf16x2(s_acc[2][w1] * (dp_acc[2][w1] - dlt_lo), s_acc[3][w1] * (dp_acc[3][w1] - dlt_lo));
                bf16_mma_trans_kstep<DK_NT, DK_NT2, STRIP, BK>(
                    dq_acc, a0, a1, a2, a3, sk_addr, k16 * 16 + ldm4_r, dk_off, ldm4_c
                );
            }
            attn_release_smem(mb_k_empty + ks * 8u);
        }
        if constexpr (QDO_MODE == 0) {
            attn_release_smem(mb_q_empty);
        } else if constexpr (QDO_MODE == 2) {
            attn_release_smem(mb_do_empty);
        }

        bf16_store_pair_256<DK_NT, true>(dQ_out, dq_acc, sm_scale, sm_scale, r_hi, r_lo, T, H_q, hq, dk_off, D_k, lt);
        tile_id = attn_clc_consumer_next(clc_base, clc_tid_ptr, c_seq);
    }
    ptx_pdl_launch_dependents();
}

#define DEF_BF16_BWD_DQ_TMA(NAME, DKP, DVP, BQ, BK, NK, NV, WM, WD, STRIP, QM, NTHR, MINCTA, RP, RC) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __grid_constant__ PtxTensorMap tq, const __grid_constant__ PtxTensorMap tdo, \
    const __grid_constant__ PtxTensorMap tk, const __grid_constant__ PtxTensorMap tv, \
    const __nv_bfloat16* o_fwd, const float* lse, const __nv_bfloat16* sink, \
    float2* ld_ht, float* d_sink_f32, const int32_t* ds, const int32_t* de, __nv_bfloat16* dq, \
    int T, int T_pad, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap \
) { \
    bf16_bwd_dq_tma_impl<DKP, DVP, BQ, BK, NK, NV, WM, WD, STRIP, QM, NTHR, MINCTA, RP, RC>( \
        &tq, &tdo, &tk, &tv, o_fwd, lse, sink, ld_ht, d_sink_f32, ds, de, dq, \
        T, T_pad, Hq, Hk, Dk, Dv, causal, win, scale, cap \
    ); \
}

// 13 General Decoupled SM121A BF16 Backward dQ Buckets (DK_PAD<=576, DV_PAD<=512, 0 B spills)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_64_64,    64,  64,  64, 64, 3, 3, 4, 1, 64, 1, 256, 2, 40, 216)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_96_64,    96,  64, 128, 64, 3, 3, 8, 1, 32, 1, 384, 1, 40, 232)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_96_96,    96,  96, 128, 64, 3, 3, 8, 1, 32, 1, 384, 1, 40, 232)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_128_64,  128,  64, 128, 64, 3, 3, 8, 1, 64, 2, 384, 1, 40, 232)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_128_128, 128, 128, 128, 64, 2, 2, 8, 1, 64, 2, 384, 1, 24, 240)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_192_128, 192, 128, 128, 32, 3, 3, 8, 1, 64, 2, 384, 1, 40, 232)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_256_128, 256, 128,  64, 32, 2, 2, 4, 2, 64, 1, 384, 1, 40, 232)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_256_256, 256, 256,  64, 32, 2, 2, 4, 2, 64, 1, 384, 1, 40, 232)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_320_256, 320, 256,  32, 32, 2, 2, 2, 4, 64, 1, 384, 1, 40, 232)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_512_256, 512, 256,  32, 16, 2, 2, 2, 4, 64, 1, 384, 1, 40, 232)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_512_512, 512, 512,  32, 16, 2, 2, 2, 4, 64, 1, 384, 1, 40, 232)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_576_256, 576, 256,  32, 16, 2, 2, 2, 4, 64, 2, 384, 1, 40, 232)
DEF_BF16_BWD_DQ_TMA(mt_attn_bf16_bwd_dq_576_512, 576, 512,  32, 16, 2, 2, 2, 4, 64, 1, 384, 1, 40, 232)
