// SM121A (Blackwell GB10) 3D-TMA Warp-Specialized CLC BF16 Flex-Attention Forward.
// Zero pack/transpose kernels: streams directly from contiguous [T, H, D] BF16 via UTMALDG.3D.
// Supports causal, bidirectional, GQA, sliding window, softcap, learned sinks, ragged cu_seqlens,
// general decoupled MLA (DK_PAD<=576, DV_PAD<=512), native Dh=96 (64B swizzle), 256b epilogue, and PDL.

#include "attention/bf16/bf16_common.cuh"

template <int DK_PAD, int DV_PAD, int BQ, int BK, int N_K, int N_V, int STRIP, int Q_MODE, int REGP>
__device__ __forceinline__ void bf16_fwd_producer_loop(
    const PtxTensorMap* tmap_q, const PtxTensorMap* tmap_k, const PtxTensorMap* tmap_v,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    uint32_t sQ_base, uint32_t sK_base, uint32_t sV_base,
    uint32_t mb_q_full, uint32_t mb_q_empty,
    uint32_t mb_k_full, uint32_t mb_k_empty, uint32_t mb_v_full, uint32_t mb_v_empty,
    uint32_t clc_base, int* clc_tid_ptr,
    int T, int H_q, int H_k, int D_k, int D_v, int causal, int window_size
) {
    constexpr int Q_TILE_B  = BQ * DK_PAD * 2;
    constexpr int K_TILE_B  = BK * DK_PAD * 2;
    constexpr int V_TILE_B  = BK * DV_PAD * 2;
    constexpr int DK_STRIPS = DK_PAD / STRIP;
    constexpr int DV_STRIPS = DV_PAD / STRIP;
    constexpr int Q_STRIP_B = BQ * STRIP * 2;
    constexpr int K_STRIP_B = BK * STRIP * 2;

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
            if constexpr (Q_MODE == 1) {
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
                ptx_mbar_arrive_expect_tx_release_cta(mb_q_full, Q_TILE_B);
                bf16_tma_load_strips<DK_STRIPS, STRIP, Q_STRIP_B>(
                    sQ_base, tmap_q, hq, q0, mb_q_full, ptx_createpolicy_l2_evict_first()
                );
                ptx_mbar_wait_parity_acquire_cta(mb_q_empty, q_ep);
                q_ep ^= 1u;
            } else {
                if (tile_idx > 0) {
                    ptx_mbar_wait_parity_acquire_cta(mb_q_empty, q_ep);
                    q_ep ^= 1u;
                }
                ptx_mbar_arrive_expect_tx_release_cta(mb_q_full, Q_TILE_B);
                bf16_tma_load_strips<DK_STRIPS, STRIP, Q_STRIP_B>(
                    sQ_base, tmap_q, hq, q0, mb_q_full, ptx_createpolicy_l2_evict_first()
                );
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

// Q_MODE == 0: dedicated sQ in SMEM (no q_reg).
// Q_MODE == 1: stage Q inside sK+sV and hold in q_reg (zero dedicated sQ SMEM!).
// Q_MODE == 2: dedicated sQ in SMEM, loaded once into q_reg and released immediately (zero tile drain).
template <
    int DK_PAD, int DV_PAD, int BQ, int BK, int N_K, int N_V,
    int WARP_M, int WARP_D, int STRIP, int Q_MODE,
    int NTHR, int MINCTA, int REGP, int REGC
>
__device__ __forceinline__ void bf16_fwd_tma_impl(
    const PtxTensorMap* tmap_q,
    const PtxTensorMap* tmap_k,
    const PtxTensorMap* tmap_v,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ LSE_log2,
    int T, int H_q, int H_k, int D_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    static_assert(AttnRegPoolGuard<NTHR, MINCTA, WARP_M * WARP_D, REGP, REGC>::ok, "Reg pool guard");
    ptx_pragma_mma_throughput();

    constexpr int N_CWARPS  = WARP_M * WARP_D;
    constexpr int DK_WARP   = DK_PAD / WARP_D;
    constexpr int DV_WARP   = DV_PAD / WARP_D;
    constexpr int DK_K16    = DK_WARP / 16;
    constexpr int DV_NT     = DV_WARP / 8;
    constexpr int DV_NT2    = DV_WARP / 16;
    constexpr int BK_NT     = BK / 8;
    constexpr int BK_NT2    = BK / 16;
    constexpr int BK_K16    = BK / 16;
    constexpr int Q_TILE_B  = BQ * DK_PAD * 2;
    constexpr int K_TILE_B  = BK * DK_PAD * 2;
    constexpr int V_TILE_B  = BK * DV_PAD * 2;
    constexpr int DK_STRIPS = DK_PAD / STRIP;
    constexpr int DV_STRIPS = DV_PAD / STRIP;
    constexpr int Q_STRIP_B = BQ * STRIP * 2;
    constexpr int K_STRIP_B = BK * STRIP * 2;
    constexpr int Q_SMEM_B  = (Q_MODE == 1) ? 0 : Q_TILE_B;
    constexpr int KV_SMEM_B = N_K * K_TILE_B + N_V * V_TILE_B;
    static_assert(Q_MODE != 1 || Q_TILE_B <= KV_SMEM_B, "Q staging exceeds sK+sV");
    constexpr int DATA_B    = Q_SMEM_B + KV_SMEM_B;
    constexpr int SMEM_LIM  = (MINCTA == 2) ? 50176 : 101376;
    constexpr int AVAIL_RED = SMEM_LIM - DATA_B - 512;
    using RedPlan = Bf16RedPlan<WARP_M, WARP_D, BK_NT, AVAIL_RED>;
    constexpr int RED_B     = RedPlan::RED_B;
    static_assert(((DATA_B + RED_B + 127) & ~127) + 512 <= SMEM_LIM, "SMEM exceeds SM121A limit");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t smem_base = ptx_smem_u32(smem_raw);
    uint32_t sQ_base   = smem_base;
    uint32_t sK_base   = smem_base + Q_SMEM_B;
    uint32_t sV_base   = sK_base + N_K * K_TILE_B;
    uint32_t red_off   = (sV_base - smem_base) + N_V * V_TILE_B;
    float* sRed        = reinterpret_cast<float*>(smem_raw + red_off);
    uint32_t mb_base   = (smem_base + red_off + RED_B + 127u) & ~127u;

    uint32_t mb_q_full  = mb_base;
    uint32_t mb_q_empty = mb_base + 8u;
    uint32_t mb_k_full  = mb_base + 16u;
    uint32_t mb_k_empty = mb_k_full + N_K * 8u;
    uint32_t mb_v_full  = mb_k_empty + N_K * 8u;
    uint32_t mb_v_empty = mb_v_full + N_V * 8u;
    uint32_t clc_base   = (mb_v_empty + N_V * 8u + 15u) & ~15u;
    int* clc_tid_ptr    = reinterpret_cast<int*>(smem_raw + (clc_base - smem_base) + 80u);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (tid == 0) {
        ptx_mbar_init(mb_q_full, 1u);
        ptx_mbar_init(mb_q_empty, N_CWARPS);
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
        ptx_setmaxnreg_dec<REGP>();
        if (wid == N_CWARPS) {
            bf16_fwd_producer_loop<DK_PAD, DV_PAD, BQ, BK, N_K, N_V, STRIP, Q_MODE, REGP>(
                tmap_q, tmap_k, tmap_v, doc_start, doc_end, sQ_base, sK_base, sV_base,
                mb_q_full, mb_q_empty, mb_k_full, mb_k_empty, mb_v_full, mb_v_empty,
                clc_base, clc_tid_ptr, T, H_q, H_k, D_k, D_v, causal, window_size
            );
        }
        return;
    }

    ptx_setmaxnreg_inc<REGC>();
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
        uint32_t q_reg[(Q_MODE >= 1) ? DK_K16 : 1][4];
        if constexpr (Q_MODE >= 1) {
            if constexpr (Q_MODE == 1) {
                k_stage = 0;
                v_stage = 0;
            }
            #pragma unroll
            for (int k16 = 0; k16 < DK_K16; ++k16) {
                ptx_ldmatrix_x4_saddr(
                    q_reg[k16][0], q_reg[k16][1], q_reg[k16][2], q_reg[k16][3],
                    sQ_base + bf16_tma_strip_off<STRIP>(a_lr, dk_off + k16 * 16 + ldm4_c, BQ)
                );
            }
            attn_release_smem(mb_q_empty);
        }

        float m_hi = -1e20f;
        float m_lo = -1e20f;
        float l_hi = 0.0f;
        float l_lo = 0.0f;
        if (sink != nullptr) {
            float sv = __bfloat162float(sink[hq]) * LOG2E_F;
            m_hi = sv;
            m_lo = sv;
            l_hi = 1.0f;
            l_lo = 1.0f;
        }
        float o_acc[4][DV_NT];
        attn_zero_acc4(o_acc);

        for (int kt = kt_start; kt < kt_end; ++kt) {
            int ks = k_stage;
            ptx_mbar_wait_parity_acquire_cta(mb_k_full + ks * 8u, (k_fp_mask >> ks) & 1u);
            k_fp_mask ^= (1u << ks);
            uint32_t sk_addr = sK_base + ks * K_TILE_B;
            k_stage = (ks + 1 == N_K) ? 0 : (ks + 1);

            float s_acc[4][BK_NT];
            attn_zero_acc4(s_acc);
            bf16_mma_nt2_loop<DK_K16, BK_NT, BK_NT2, STRIP, BQ, BK, Q_MODE >= 1>(
                s_acc, q_reg, sQ_base, sk_addr, a_lr, dk_off, ldm4_r, ldm4_c
            );
            attn_release_smem(mb_k_empty + ks * 8u);
            bf16_reduce_wd_plan<WARP_M, WARP_D, BK_NT, RedPlan::MODE, RedPlan::RED_WN>(
                s_acc, sRed, wm, wd, lane, red_slot
            );

            int k0 = kt * BK;
            int k1 = k0 + BK;
            bool warp_is_full = __all_sync(
                0xffffffffu,
                (k0 >= kmin_hi) && (k1 <= kmin_hi + static_cast<int>(klen_hi))
                    && (k0 >= kmin_lo) && (k1 <= kmin_lo + static_cast<int>(klen_lo))
            );

            float tmax_hi = -1e30f;
            float tmax_lo = -1e30f;
            bool fast_fma = (warp_is_full && !has_softcap);
            if (fast_fma) {
                #pragma unroll
                for (int wn = 0; wn < BK_NT; ++wn) {
                    tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
                    tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
                }
                tmax_hi = attn_quad_max_f32(tmax_hi) * sm_scale_log2;
                tmax_lo = attn_quad_max_f32(tmax_lo) * sm_scale_log2;
            } else {
                #pragma unroll
                for (int wn = 0; wn < BK_NT; ++wn) {
                    if (has_softcap) {
                        s_acc[0][wn] = softcap_log2 * fast_tanh_f32(s_acc[0][wn] * sc_cap);
                        s_acc[1][wn] = softcap_log2 * fast_tanh_f32(s_acc[1][wn] * sc_cap);
                        s_acc[2][wn] = softcap_log2 * fast_tanh_f32(s_acc[2][wn] * sc_cap);
                        s_acc[3][wn] = softcap_log2 * fast_tanh_f32(s_acc[3][wn] * sc_cap);
                    } else {
                        s_acc[0][wn] *= sm_scale_log2;
                        s_acc[1][wn] *= sm_scale_log2;
                        s_acc[2][wn] *= sm_scale_log2;
                        s_acc[3][wn] *= sm_scale_log2;
                    }
                    if (!warp_is_full) {
                        int kc0 = k0 + wn * 8 + (lt << 1);
                        if (static_cast<uint32_t>(kc0 - kmin_hi) >= klen_hi) s_acc[0][wn] = -1e30f;
                        if (static_cast<uint32_t>(kc0 + 1 - kmin_hi) >= klen_hi) s_acc[1][wn] = -1e30f;
                        if (static_cast<uint32_t>(kc0 - kmin_lo) >= klen_lo) s_acc[2][wn] = -1e30f;
                        if (static_cast<uint32_t>(kc0 + 1 - kmin_lo) >= klen_lo) s_acc[3][wn] = -1e30f;
                    }
                    tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
                    tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
                }
                tmax_hi = attn_quad_max_f32(tmax_hi);
                tmax_lo = attn_quad_max_f32(tmax_lo);
            }
            float m_new_hi = fmaxf(m_hi, tmax_hi);
            float m_new_lo = fmaxf(m_lo, tmax_lo);

            int vs = v_stage;
            ptx_mbar_wait_parity_acquire_cta(mb_v_full + vs * 8u, (v_fp_mask >> vs) & 1u);
            v_fp_mask ^= (1u << vs);
            uint32_t sv_addr = sV_base + vs * V_TILE_B;
            v_stage = (vs + 1 == N_V) ? 0 : (vs + 1);

            bool active = __any_sync(
                0xffffffffu,
                ((tmax_hi > -1e20f) && ((tmax_hi - m_new_hi) >= -24.0f))
                    || ((tmax_lo > -1e20f) && ((tmax_lo - m_new_lo) >= -24.0f))
            );
            if (active) {
                if (__any_sync(0xffffffffu, m_new_hi > m_hi)) {
                    if (m_new_hi > m_hi) {
                        if (m_hi > -1e20f) {
                            float ah = fast_ex2_f32(m_hi - m_new_hi);
                            l_hi *= ah;
                            #pragma unroll
                            for (int dn = 0; dn < DV_NT; ++dn) {
                                o_acc[0][dn] *= ah;
                                o_acc[1][dn] *= ah;
                            }
                        }
                        m_hi = m_new_hi;
                    }
                }
                if (__any_sync(0xffffffffu, m_new_lo > m_lo)) {
                    if (m_new_lo > m_lo) {
                        if (m_lo > -1e20f) {
                            float al = fast_ex2_f32(m_lo - m_new_lo);
                            l_lo *= al;
                            #pragma unroll
                            for (int dn = 0; dn < DV_NT; ++dn) {
                                o_acc[2][dn] *= al;
                                o_acc[3][dn] *= al;
                            }
                        }
                        m_lo = m_new_lo;
                    }
                }
                float sh = 0.0f;
                float sl = 0.0f;
                uint32_t pa[4][BK_K16];
                #pragma unroll
                for (int k16 = 0; k16 < BK_K16; ++k16) {
                    int w0 = k16 * 2;
                    int w1 = w0 + 1;
                    float p0;
                    float p1;
                    float p2;
                    float p3;
                    float p4;
                    float p5;
                    float p6;
                    float p7;
                    if (fast_fma) {
                        p0 = fast_ex2_f32(__fmaf_rn(s_acc[0][w0], sm_scale_log2, -m_hi));
                        p1 = fast_ex2_f32(__fmaf_rn(s_acc[1][w0], sm_scale_log2, -m_hi));
                        p2 = fast_ex2_f32(__fmaf_rn(s_acc[2][w0], sm_scale_log2, -m_lo));
                        p3 = fast_ex2_f32(__fmaf_rn(s_acc[3][w0], sm_scale_log2, -m_lo));
                        p4 = fast_ex2_f32(__fmaf_rn(s_acc[0][w1], sm_scale_log2, -m_hi));
                        p5 = fast_ex2_f32(__fmaf_rn(s_acc[1][w1], sm_scale_log2, -m_hi));
                        p6 = fast_ex2_f32(__fmaf_rn(s_acc[2][w1], sm_scale_log2, -m_lo));
                        p7 = fast_ex2_f32(__fmaf_rn(s_acc[3][w1], sm_scale_log2, -m_lo));
                    } else {
                        p0 = fast_ex2_f32(s_acc[0][w0] - m_hi);
                        p1 = fast_ex2_f32(s_acc[1][w0] - m_hi);
                        p2 = fast_ex2_f32(s_acc[2][w0] - m_lo);
                        p3 = fast_ex2_f32(s_acc[3][w0] - m_lo);
                        p4 = fast_ex2_f32(s_acc[0][w1] - m_hi);
                        p5 = fast_ex2_f32(s_acc[1][w1] - m_hi);
                        p6 = fast_ex2_f32(s_acc[2][w1] - m_lo);
                        p7 = fast_ex2_f32(s_acc[3][w1] - m_lo);
                    }
                    sh += (p0 + p1) + (p4 + p5);
                    sl += (p2 + p3) + (p6 + p7);
                    pa[0][k16] = f32x2_to_bf16x2(p0, p1);
                    pa[1][k16] = f32x2_to_bf16x2(p2, p3);
                    pa[2][k16] = f32x2_to_bf16x2(p4, p5);
                    pa[3][k16] = f32x2_to_bf16x2(p6, p7);
                }
                l_hi += attn_quad_sum_f32(sh);
                l_lo += attn_quad_sum_f32(sl);
                bf16_mma_trans_loop<BK_K16, DV_NT, DV_NT2, STRIP, BK>(o_acc, pa, sv_addr, dv_off, ldm4_r, ldm4_c);
            }
            attn_release_smem(mb_v_empty + vs * 8u);
        }
        if constexpr (Q_MODE == 0) {
            attn_release_smem(mb_q_empty);
        }

        float inv_l_hi = (l_hi > 1e-20f) ? attn_rcp_f32(l_hi) : 0.0f;
        float inv_l_lo = (l_lo > 1e-20f) ? attn_rcp_f32(l_lo) : 0.0f;
        bf16_store_pair_256<DV_NT, true>(O_out, o_acc, inv_l_hi, inv_l_lo, r_hi, r_lo, T, H_q, hq, dv_off, D_v, lt);
        if (wd == 0 && lt == 0) {
            if (r_hi < T) {
                float v_hi = (l_hi > 1e-20f) ? (m_hi + attn_lg2_f32(l_hi)) : 1e30f;
                st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(r_hi) * H_q + hq, v_hi);
            }
            if (r_lo < T) {
                float v_lo = (l_lo > 1e-20f) ? (m_lo + attn_lg2_f32(l_lo)) : 1e30f;
                st_global_f32_na_ef(LSE_log2 + static_cast<int64_t>(r_lo) * H_q + hq, v_lo);
            }
        }
        tile_id = attn_clc_consumer_next(clc_base, clc_tid_ptr, c_seq);
    }
    ptx_pdl_launch_dependents();
}

#define DEF_BF16_FWD_TMA(NAME, DKP, DVP, BQ, BK, NK, NV, WM, WD, STRIP, QM, NTHR, MINCTA, RP, RC) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __grid_constant__ PtxTensorMap tq, const __grid_constant__ PtxTensorMap tk, const __grid_constant__ PtxTensorMap tv, \
    const __nv_bfloat16* sink, const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse, \
    int T, int Hq, int Hk, int Dk, int Dv, int causal, int win, float scale, float cap \
) { \
    bf16_fwd_tma_impl<DKP, DVP, BQ, BK, NK, NV, WM, WD, STRIP, QM, NTHR, MINCTA, RP, RC>( \
        &tq, &tk, &tv, sink, ds, de, o, lse, T, Hq, Hk, Dk, Dv, causal, win, scale, cap \
    ); \
}

// 13 General Decoupled SM121A BF16 Forward Buckets (DK_PAD<=576, DV_PAD<=512, 0 B spills)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_64_64,    64,  64, 128, 64, 3, 3, 8, 1, 64, 2, 384, 1, 40, 232)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_96_64,    96,  64, 128, 64, 3, 3, 8, 1, 32, 2, 384, 1, 40, 232)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_96_96,    96,  96, 128, 64, 3, 3, 8, 1, 32, 2, 384, 1, 40, 232)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_128_64,  128,  64, 128, 64, 3, 2, 8, 1, 64, 2, 384, 1, 40, 232)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_128_128, 128, 128, 128, 64, 2, 2, 8, 1, 64, 2, 384, 1, 40, 232)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_192_128, 192, 128, 128, 64, 2, 2, 8, 1, 64, 1, 384, 1, 40, 232)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_256_128, 256, 128, 128, 32, 3, 3, 8, 1, 64, 1, 384, 1, 40, 232)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_256_256, 256, 256, 128, 32, 2, 2, 8, 1, 64, 1, 384, 1, 24, 240)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_320_256, 320, 256,  64, 32, 2, 2, 4, 2, 64, 1, 384, 1, 24, 240)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_512_256, 512, 256,  64, 16, 3, 3, 4, 2, 64, 1, 384, 1, 40, 232)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_512_512, 512, 512,  64, 16, 1, 1, 4, 2, 64, 0, 384, 1, 40, 232)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_576_256, 576, 256,  64, 16, 3, 3, 4, 2, 64, 1, 384, 1, 40, 232)
DEF_BF16_FWD_TMA(mt_attn_bf16_fwd_576_512, 576, 512,  64, 16, 2, 3, 4, 2, 64, 1, 384, 1, 24, 240)
