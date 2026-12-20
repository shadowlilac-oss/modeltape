// SM121A (Blackwell GB10) Zero-Transpose Fused-Q 3D-TMA Warp-Specialized CLC MXFP8 Flex-Attention Forward.
// - Fused on-the-fly Q BF16 -> 2D-32x32 MXFP8 prologue using native HMNMX2.BF16_V2.XORSIGN + HMUL2 + F2FP.E4M3.BF16:
//   ZERO separate pack(Q) kernel, ZERO tmap_q, ZERO mb_q_full/empty, streams Q_fp8 + SFQ to aux for Backward!
// - Producer immediately starts 3D-TMA K[0], V[0] on cycle 0 overlapped with Q quantization!
// - Native QMMA.SF.16832 + LDSM.8.MT1616.2 (zero V transpose!) + producer-preloaded sSFK/sSFV + 2-slot CLC + PDL.
// - Supports ALL 13 general decoupled MLA buckets (DK_PAD<=576, DV_PAD<=512),
//   plus causal/bidir, GQA, sliding window, softcap, learned sinks, and ragged cu_seqlens.

#include "attention/mxfp8/mxfp8_common.cuh"

// Fused on-the-fly Q BF16 -> 2D-32x32 MXFP8 prologue (2 CTA barriers, 0 consumer PDL wait, 256b Q_fp8 STG).
template <
    int DK_PAD, int BQ, int N_CTHR, int STRIP_K,
    int SFK_STR_B, int QAM_SLOT_U32, int N_SFK_WARP
>
__device__ __forceinline__ void mxfp8_fwd_fused_q_pack(
    const __nv_bfloat16* __restrict__ Q_bf16,
    uint8_t* __restrict__ Q_fp8_out,
    uint8_t* __restrict__ SFQ_out,
    uint32_t sQ_base,
    uint32_t* sQ_am,
    int& am_slot,
    uint32_t (&sfq_p)[N_SFK_WARP],
    int q0, int hq, int T, int H_q, int D_k, int n_t32,
    int tid, int lane, int wm, int dk_d32_off
) {
    constexpr int BQ_B32   = BQ / 32;
    constexpr int DK_D32   = DK_PAD / 32;
    constexpr int DK_C16   = DK_PAD / 16;
    constexpr int Q_CHUNKS = BQ * DK_C16;
    constexpr int CPT      = Q_CHUNKS / N_CTHR;
    static_assert(CPT * N_CTHR == Q_CHUNKS, "Q_CHUNKS must divide N_CTHR");
    constexpr bool POW2_ROW = (DK_C16 == 4 || DK_C16 == 8 || DK_C16 == 16);
    constexpr int C_GROUP   = (DK_C16 == 32 && N_CTHR == 256) ? 4 : ((DK_C16 == 16 && N_CTHR == 256) ? 2 : 1);

    uint32_t* sQ_am_cur = sQ_am + am_slot * QAM_SLOT_U32;
    uint32_t* sQ_am_nxt = sQ_am + (am_slot ^ 1) * QAM_SLOT_U32;
    am_slot ^= 1;

    u32x8 qraw[CPT];
    float am_grp = 0.0f;
    #pragma unroll
    for (int c = 0; c < CPT; ++c) {
        int idx = tid + c * N_CTHR;
        int r_in = idx / DK_C16;
        int c16 = idx - r_in * DK_C16;
        int row = q0 + r_in;
        int c0 = c16 * 16;
        u32x8 v{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        if (row < T) {
            const __nv_bfloat16* rp = Q_bf16 + (static_cast<int64_t>(row) * H_q + hq) * D_k + c0;
            if (c0 + 16 <= D_k && ((reinterpret_cast<uintptr_t>(rp) & 31u) == 0u)) {
                v = ld_global_256_ef_efl2(rp);
            } else {
                uint16_t tmp[16];
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    tmp[i] = (c0 + i < D_k) ? __bfloat16_as_ushort(rp[i]) : 0u;
                }
                v.x0 = static_cast<uint32_t>(tmp[0])  | (static_cast<uint32_t>(tmp[1])  << 16);
                v.x1 = static_cast<uint32_t>(tmp[2])  | (static_cast<uint32_t>(tmp[3])  << 16);
                v.x2 = static_cast<uint32_t>(tmp[4])  | (static_cast<uint32_t>(tmp[5])  << 16);
                v.x3 = static_cast<uint32_t>(tmp[6])  | (static_cast<uint32_t>(tmp[7])  << 16);
                v.x4 = static_cast<uint32_t>(tmp[8])  | (static_cast<uint32_t>(tmp[9])  << 16);
                v.x5 = static_cast<uint32_t>(tmp[10]) | (static_cast<uint32_t>(tmp[11]) << 16);
                v.x6 = static_cast<uint32_t>(tmp[12]) | (static_cast<uint32_t>(tmp[13]) << 16);
                v.x7 = static_cast<uint32_t>(tmp[14]) | (static_cast<uint32_t>(tmp[15]) << 16);
            }
        }
        qraw[c] = v;
        float am = ptx_bf16x16_absmax_f32(v);
        float am2 = pair_reduce_max(am);
        if constexpr (POW2_ROW) {
            #pragma unroll
            for (int off = 16; off >= DK_C16; off >>= 1) {
                am2 = fmaxf(am2, __shfl_xor_sync(0xffffffffu, am2, off));
            }
            if constexpr (C_GROUP > 1) {
                am_grp = ((c % C_GROUP) == 0) ? am2 : fmaxf(am_grp, am2);
                if ((c % C_GROUP) == (C_GROUP - 1) && lane < DK_C16 && (lane & 1) == 0 && am_grp > 0.0f) {
                    atomicMax(&sQ_am_cur[(r_in >> 5) * SFK_STR_B + (c16 >> 1)], __float_as_uint(am_grp) & 0x7fffffffu);
                }
            } else {
                if (lane < DK_C16 && (lane & 1) == 0 && am2 > 0.0f) {
                    atomicMax(&sQ_am_cur[(r_in >> 5) * SFK_STR_B + (c16 >> 1)], __float_as_uint(am2) & 0x7fffffffu);
                }
            }
        } else if constexpr (C_GROUP > 1) {
            am_grp = ((c % C_GROUP) == 0) ? am2 : fmaxf(am_grp, am2);
            if ((c % C_GROUP) == (C_GROUP - 1) && (c16 & 1) == 0 && am_grp > 0.0f) {
                atomicMax(&sQ_am_cur[(r_in >> 5) * SFK_STR_B + (c16 >> 1)], __float_as_uint(am_grp) & 0x7fffffffu);
            }
        } else {
            if ((c16 & 1) == 0 && am2 > 0.0f) {
                atomicMax(&sQ_am_cur[(r_in >> 5) * SFK_STR_B + (c16 >> 1)], __float_as_uint(am2) & 0x7fffffffu);
            }
        }
    }
    if (tid < BQ_B32 * SFK_STR_B) sQ_am_nxt[tid] = 0u;
    attn_bar_sync(10, N_CTHR);

    if (tid < BQ_B32 * SFK_STR_B) {
        int b32 = tid / SFK_STR_B;
        int d32 = tid - b32 * SFK_STR_B;
        int t32 = (q0 >> 5) + b32;
        if (d32 < DK_D32) {
            uint32_t sbu;
            float inv_s;
            ptx_hw_ue8m0_scale_fp8(__uint_as_float(sQ_am_cur[tid]), sbu, inv_s);
            if (SFQ_out != nullptr && t32 < n_t32) {
                SFQ_out[(static_cast<int64_t>(hq) * n_t32 + t32) * SFK_STR_B + d32] = static_cast<uint8_t>(sbu);
            }
            sQ_am_cur[tid] = (inv_s == 0.0f) ? (sbu | 0x100u) : sbu;
        } else if (SFQ_out != nullptr && t32 < n_t32) {
            SFQ_out[(static_cast<int64_t>(hq) * n_t32 + t32) * SFK_STR_B + d32] = 127u;
        }
    }
    attn_bar_sync(10, N_CTHR);

    #pragma unroll
    for (int c = 0; c < CPT; ++c) {
        int idx = tid + c * N_CTHR;
        int r_in = idx / DK_C16;
        int c16 = idx - r_in * DK_C16;
        int row = q0 + r_in;
        int c0 = c16 * 16;
        uint32_t enc = sQ_am_cur[(r_in >> 5) * SFK_STR_B + (c16 >> 1)];
        uint4 out4 = make_uint4(0u, 0u, 0u, 0u);
        if (row < T) {
            uint32_t inv_bf2 = ptx_inv_ue8m0_to_bf16x2(enc, (enc & 0x100u) != 0u);
            out4 = ptx_cvt_bf16x16_scaled_to_e4m3x16(qraw[c], inv_bf2);
        }
        ptx_sts_v4_u32(sQ_base + fp8_tma_strip_off<STRIP_K>(r_in, c0, BQ), out4.x, out4.y, out4.z, out4.w);
        if (Q_fp8_out != nullptr) {
            uint32_t p0 = __shfl_xor_sync(0xffffffffu, out4.x, 1);
            uint32_t p1 = __shfl_xor_sync(0xffffffffu, out4.y, 1);
            uint32_t p2 = __shfl_xor_sync(0xffffffffu, out4.z, 1);
            uint32_t p3 = __shfl_xor_sync(0xffffffffu, out4.w, 1);
            if (((lane & 1) == 0) && row < T) {
                st_global_256_na_efl2(
                    Q_fp8_out + (static_cast<int64_t>(row) * H_q + hq) * DK_PAD + c0,
                    u32x8{out4.x, out4.y, out4.z, out4.w, p0, p1, p2, p3}
                );
            }
        }
    }
    int my_b32 = (wm * 16) >> 5;
    #pragma unroll
    for (int u = 0; u < N_SFK_WARP; ++u) {
        int d0 = dk_d32_off + u * 4;
        uint32_t b0 = (d0     < DK_D32) ? (sQ_am_cur[my_b32 * SFK_STR_B + d0]     & 0xffu) : 127u;
        uint32_t b1 = (d0 + 1 < DK_D32) ? (sQ_am_cur[my_b32 * SFK_STR_B + d0 + 1] & 0xffu) : 127u;
        uint32_t b2 = (d0 + 2 < DK_D32) ? (sQ_am_cur[my_b32 * SFK_STR_B + d0 + 2] & 0xffu) : 127u;
        uint32_t b3 = (d0 + 3 < DK_D32) ? (sQ_am_cur[my_b32 * SFK_STR_B + d0 + 3] & 0xffu) : 127u;
        sfq_p[u] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
    attn_bar_sync(10, N_CTHR);
}

template <
    int DK_PAD, int DV_PAD, int BQ, int BK, int N_K, int N_V,
    int STRIP_K, int STRIP_V, int Q_MODE, int SFK_U32_ROW, int SFV_U32_ROW,
    uint32_t SK_OFF, uint32_t SV_OFF, uint32_t SF_OFF, int SFK_SMEM_U32,
    uint32_t MB_OFF, uint32_t MB_QL_OFF, uint32_t CLC_OFF
>
__device__ __forceinline__ void mxfp8_fwd_producer_loop(
    const PtxTensorMap* tmap_k, const PtxTensorMap* tmap_v,
    const uint32_t* __restrict__ SFK32, const uint32_t* __restrict__ SFV32,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    uint8_t* smem_raw, uint32_t smem_base,
    int T, int H_q, int H_k, int causal, int window_size
) {
    constexpr int BK_K32        = BK / 32;
    constexpr int K_TILE_B      = BK * DK_PAD;
    constexpr int V_TILE_B      = BK * DV_PAD;
    constexpr int DK_STRIPS     = DK_PAD / STRIP_K;
    constexpr int DV_STRIPS     = DV_PAD / STRIP_V;
    constexpr int K_STRIP_B     = BK * STRIP_K;
    constexpr int V_STRIP_B     = BK * STRIP_V;
    constexpr uint32_t MB_KE    = MB_OFF + N_K * 8u;
    constexpr uint32_t MB_VF    = MB_KE + N_K * 8u;
    constexpr uint32_t MB_VE    = MB_VF + N_V * 8u;

    int n_qt  = (T + BQ - 1) / BQ;
    int n_kt  = (T + BK - 1) / BK;
    int n_t32 = (T + 31) >> 5;
    int G     = H_q / H_k;
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + CLC_OFF + 80u);

    ptx_pdl_wait();
    uint64_t l2_hot = ptx_createpolicy_l2_evict_last();
    int tile_id = static_cast<int>(blockIdx.x);
    uint32_t clc_bits = 0u; // [0] clc_p0, [1] clc_p1, [2] done_p0, [3] done_p1, [4..31] seq
    if (ptx_elect_sync()) {
        attn_clc_producer_start(smem_base + CLC_OFF, clc_tid_ptr, tile_id);
    }
    ptx_bar_warp_sync();

    // Bit-packed producer state: [0..3] k_ep, [4..7] v_ep, [8..9] k_st, [10..11] v_st, [12..30] kv_iss, [31] q_lp
    uint32_t p_bits = 0u;
    while (tile_id >= 0) {
        int hq;
        int hk;
        int qt;
        attn_decode_q_tile_lpt(tile_id, n_qt, G, causal, hq, hk, qt);
        int q0 = qt * BQ;
        int kt_start;
        int kt_end;
        attn_compute_k_range<BQ, BK>(q0, T, n_kt, causal, window_size, doc_start, doc_end, kt_start, kt_end);
        if (ptx_elect_sync()) {
            if constexpr (Q_MODE == 1) {
                int prev_iss = static_cast<int>((p_bits >> 12) & 0x7ffffu);
                #pragma unroll
                for (int s = 0; s < N_K; ++s) {
                    if (prev_iss > s) {
                        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_KE + s * 8u, (p_bits >> s) & 1u);
                        p_bits ^= (1u << s);
                    }
                }
                #pragma unroll
                for (int s = 0; s < N_V; ++s) {
                    if (prev_iss > s) {
                        ptx_mbar_wait_parity_acquire_cta(smem_base + MB_VE + s * 8u, (p_bits >> (4 + s)) & 1u);
                        p_bits ^= (1u << (4 + s));
                    }
                }
                p_bits &= 0x800000ffu;
                ptx_mbar_wait_parity_acquire_cta(smem_base + MB_QL_OFF, p_bits >> 31);
                p_bits ^= 0x80000000u;
            }
            uint32_t* sSFK = reinterpret_cast<uint32_t*>(smem_raw + SF_OFF);
            uint32_t* sSFV = sSFK + SFK_SMEM_U32;
            for (int kt = kt_start; kt < kt_end; ++kt) {
                int k0 = kt * BK;
                int kv_iss = static_cast<int>((p_bits >> 12) & 0x7ffffu);
                int ks = static_cast<int>((p_bits >> 8) & 3u);
                if (kv_iss >= N_K) {
                    ptx_mbar_wait_parity_acquire_cta(smem_base + MB_KE + ks * 8u, (p_bits >> ks) & 1u);
                    p_bits ^= (1u << ks);
                }
                mxfp8_prod_copy_sf_async<BK_K32, SFK_U32_ROW>(
                    sSFK + ks * BK_K32 * SFK_U32_ROW, SFK32, hk, k0, n_t32, l2_hot
                );
                ptx_cp_async_mbar_arrive_noinc(smem_base + MB_OFF + ks * 8u);
                ptx_mbar_arrive_expect_tx_release_cta(smem_base + MB_OFF + ks * 8u, K_TILE_B);
                mxfp8_tma_load_strips<DK_STRIPS, STRIP_K, K_STRIP_B>(
                    smem_base + SK_OFF + ks * K_TILE_B, tmap_k, hk, k0, smem_base + MB_OFF + ks * 8u, l2_hot
                );
                uint32_t nk_st = static_cast<uint32_t>((ks + 1 == N_K) ? 0 : (ks + 1));

                int vs = (N_K == N_V) ? ks : static_cast<int>((p_bits >> 10) & 3u);
                if (kv_iss >= N_V) {
                    ptx_mbar_wait_parity_acquire_cta(smem_base + MB_VE + vs * 8u, (p_bits >> (4 + vs)) & 1u);
                    p_bits ^= (1u << (4 + vs));
                }
                mxfp8_prod_copy_sf_async<BK_K32, SFV_U32_ROW>(
                    sSFV + vs * BK_K32 * SFV_U32_ROW, SFV32, hk, k0, n_t32, l2_hot
                );
                ptx_cp_async_mbar_arrive_noinc(smem_base + MB_VF + vs * 8u);
                ptx_mbar_arrive_expect_tx_release_cta(smem_base + MB_VF + vs * 8u, V_TILE_B);
                mxfp8_tma_load_strips<DV_STRIPS, STRIP_V, V_STRIP_B>(
                    smem_base + SV_OFF + vs * V_TILE_B, tmap_v, hk, k0, smem_base + MB_VF + vs * 8u, l2_hot
                );
                uint32_t nv_st = (N_K == N_V) ? nk_st : static_cast<uint32_t>((vs + 1 == N_V) ? 0 : (vs + 1));
                uint32_t n_iss = static_cast<uint32_t>(kv_iss + 1);
                p_bits = (p_bits & 0x800000ffu) | (nk_st << 8) | (nv_st << 10) | (n_iss << 12);
            }
        }
        ptx_bar_warp_sync();
        int seq = static_cast<int>(clc_bits >> 4);
        uint32_t c0 = clc_bits & 1u;
        uint32_t c1 = (clc_bits >> 1) & 1u;
        uint32_t d0 = (clc_bits >> 2) & 1u;
        uint32_t d1 = (clc_bits >> 3) & 1u;
        tile_id = attn_clc_producer_next(smem_base + CLC_OFF, clc_tid_ptr, seq, c0, c1, d0, d1);
        clc_bits = c0 | (c1 << 1) | (d0 << 2) | (d1 << 3) | (static_cast<uint32_t>(seq) << 4);
    }
    ptx_pdl_launch_dependents();
}

// Q_MODE == 0: dedicated sQ in SMEM (no q_reg).
// Q_MODE == 1: sQ aliased onto sK+sV (0B dedicated sQ!) and held in q_reg.
// Q_MODE == 2: dedicated sQ in SMEM, loaded once into q_reg (0 tile drain, overlapped K[0]/V[0] TMA!).
template <
    int DK_PAD, int DV_PAD, int BQ, int BK, int N_K, int N_V,
    int WARP_M, int WARP_D, int STRIP_K, int STRIP_V, int Q_MODE,
    int NTHR, int MINCTA, int REGP, int REGC
>
__device__ __forceinline__ void mxfp8_fwd_tma_impl(
    const __nv_bfloat16* __restrict__ Q_bf16,
    uint8_t* __restrict__ Q_fp8_out,
    uint8_t* __restrict__ SFQ_out,
    const PtxTensorMap* tmap_k,
    const PtxTensorMap* tmap_v,
    const uint32_t* __restrict__ SFK32,
    const uint32_t* __restrict__ SFV32,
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

    using WDK = Mxfp8WarpDim<DK_PAD, WARP_D>;
    using WDV = Mxfp8WarpDim<DV_PAD, WARP_D>;
    constexpr int N_CWARPS     = WARP_M * WARP_D;
    constexpr int N_CTHR       = N_CWARPS * 32;
    constexpr int DK_K32       = WDK::K32_MAX;
    constexpr int DV_NT        = WDV::NT_MAX;
    constexpr int BK_NT        = BK / 8;
    constexpr int BK_NT2       = BK / 16;
    constexpr int BK_K32       = BK / 32;
    constexpr int BQ_B32       = BQ / 32;
    constexpr bool Q_IN_REG    = (Q_MODE >= 1);
    constexpr int Q_TILE_B     = BQ * DK_PAD;
    constexpr int Q_SMEM_B     = (Q_MODE == 1) ? 0 : Q_TILE_B;
    constexpr int K_TILE_B     = BK * DK_PAD;
    constexpr int V_TILE_B     = BK * DV_PAD;
    static_assert(Q_MODE != 1 || Q_TILE_B <= N_K * K_TILE_B + N_V * V_TILE_B, "sQ alias exceeds sK+sV");
    constexpr int SFK_U32_ROW  = WDK::SF_U32_R;
    constexpr int SFK_STR_B    = SFK_U32_ROW * 4;
    constexpr int SFV_U32_ROW  = WDV::SF_U32_R;
    constexpr int N_SFK_WARP   = WDK::N_SF;
    constexpr int SFK_SMEM_U32 = ((N_K * BK_K32 * SFK_U32_ROW + 3) & ~3);
    constexpr int SFV_SMEM_U32 = ((N_V * BK_K32 * SFV_U32_ROW + 3) & ~3);
    constexpr int QAM_SLOT_U32 = ((BQ_B32 * SFK_STR_B + 3) & ~3);
    constexpr int QAM_SMEM_U32 = 2 * QAM_SLOT_U32;
    constexpr int SF_SMEM_B    = (SFK_SMEM_U32 + SFV_SMEM_U32 + QAM_SMEM_U32) * 4;
    constexpr int SMEM_LIM     = (MINCTA == 2) ? 50176 : 101376;
    constexpr int BASE_DATA_B  = Q_SMEM_B + N_K * K_TILE_B + N_V * V_TILE_B + SF_SMEM_B;
    constexpr int AVAIL_RED    = SMEM_LIM - ((BASE_DATA_B + 127) & ~127) - 256;
    using RedPlan = Mxfp8RedPlan<WARP_M, WARP_D, BK_NT, AVAIL_RED>;
    constexpr int RED_B        = RedPlan::RED_B;
    constexpr int DATA_B       = BASE_DATA_B + RED_B;
    static_assert(((DATA_B + 127) & ~127) + 256 <= SMEM_LIM, "SMEM exceeds SM121A limit");

    constexpr uint32_t SK_OFF    = static_cast<uint32_t>(Q_SMEM_B);
    constexpr uint32_t SV_OFF    = SK_OFF + static_cast<uint32_t>(N_K * K_TILE_B);
    constexpr uint32_t SF_OFF    = SV_OFF + static_cast<uint32_t>(N_V * V_TILE_B);
    constexpr uint32_t RED_OFF   = SF_OFF + static_cast<uint32_t>(SF_SMEM_B);
    constexpr uint32_t MB_OFF    = (RED_OFF + static_cast<uint32_t>(RED_B) + 127u) & ~127u;
    constexpr uint32_t MB_QL_OFF = MB_OFF + static_cast<uint32_t>((N_K + N_V) * 16);
    constexpr uint32_t CLC_OFF   = (MB_QL_OFF + (Q_MODE == 1 ? 8u : 0u) + 15u) & ~15u;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t smem_base = ptx_smem_u32(smem_raw);
    uint32_t sQ_base   = smem_base;
    uint32_t sK_base   = smem_base + SK_OFF;
    uint32_t sV_base   = smem_base + SV_OFF;
    uint32_t* sSFK     = reinterpret_cast<uint32_t*>(smem_raw + SF_OFF);
    uint32_t* sSFV     = sSFK + SFK_SMEM_U32;
    uint32_t* sQ_am    = sSFV + SFV_SMEM_U32;
    float* sRed        = reinterpret_cast<float*>(smem_raw + RED_OFF);
    uint32_t mb_base   = smem_base + MB_OFF;

    uint32_t mb_k_full   = mb_base;
    uint32_t mb_k_empty  = mb_k_full + N_K * 8u;
    uint32_t mb_v_full   = mb_k_empty + N_K * 8u;
    uint32_t mb_v_empty  = mb_v_full + N_V * 8u;
    uint32_t mb_q_loaded = smem_base + MB_QL_OFF;
    uint32_t clc_base    = smem_base + CLC_OFF;
    int* clc_tid_ptr     = reinterpret_cast<int*>(smem_raw + CLC_OFF + 80u);

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    if (tid == 0) {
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
        if constexpr (Q_MODE == 1) {
            ptx_mbar_init(mb_q_loaded, N_CWARPS);
        }
        attn_clc_init(clc_base, N_CWARPS);
        ptx_fence_mbarrier_init_cluster();
    }
    if (tid < BQ_B32 * SFK_STR_B) sQ_am[tid] = 0u;
    __syncthreads();

    if (wid >= N_CWARPS) {
        ptx_setmaxnreg_dec<REGP>();
        if (wid == N_CWARPS) {
            mxfp8_fwd_producer_loop<
                DK_PAD, DV_PAD, BQ, BK, N_K, N_V, STRIP_K, STRIP_V, Q_MODE, SFK_U32_ROW, SFV_U32_ROW,
                SK_OFF, SV_OFF, SF_OFF, SFK_SMEM_U32, MB_OFF, MB_QL_OFF, CLC_OFF
            >(
                tmap_k, tmap_v, SFK32, SFV32, doc_start, doc_end, smem_raw, smem_base,
                T, H_q, H_k, causal, window_size
            );
        }
        return;
    }

    ptx_setmaxnreg_inc<REGC>();
    int n_qt  = (T + BQ - 1) / BQ;
    int n_kt  = (T + BK - 1) / BK;
    int n_t32 = (T + 31) >> 5;
    int G     = H_q / H_k;

    int wm = (WARP_D == 1) ? wid : (wid / WARP_D);
    int wd = (WARP_D == 1) ? 0   : (wid - wm * WARP_D);
    int dk_d32_off = WDK::d32_off(wd);
    int dv_d32_off = WDV::d32_off(wd);
    int dk_off = dk_d32_off * 32;
    int dv_off = dv_d32_off * 32;
    int my_dk_k32 = WDK::my_k32(wd);
    int my_dv_k32 = WDV::my_k32(wd);
    int D_v_eff = (WDV::K32_REM == 0) ? D_v : min(D_v, dv_off + my_dv_k32 * 32);
    int g = lane >> 2;
    int lt = lane & 3;
    int ldm4_r = lane & 15;
    int ldm4_cb = ((lane >> 4) & 1) * 16;
    int b_lr = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_cb = ((lane >> 3) & 1) * 16;
    int a_lr = wm * 16 + ldm4_r;

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float sc_cap        = (softcap > 0.0f) ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
    bool has_softcap    = (softcap > 0.0f);
    constexpr uint32_t SFP_CONST = 0x77777777u;

    uint32_t k_fp_mask = 0u;
    uint32_t v_fp_mask = 0u;
    int k_stage = 0;
    int v_stage = 0;
    int red_slot = 0;
    int am_slot = 0;
    int c_seq = 0;
    int tile_id = attn_clc_consumer_next(clc_base, clc_tid_ptr, c_seq);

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

        uint32_t sfq_p[N_SFK_WARP];
        mxfp8_fwd_fused_q_pack<DK_PAD, BQ, N_CTHR, STRIP_K, SFK_STR_B, QAM_SLOT_U32, N_SFK_WARP>(
            Q_bf16, Q_fp8_out, SFQ_out, sQ_base, sQ_am, am_slot, sfq_p,
            q0, hq, T, H_q, D_k, n_t32, tid, lane, wm, dk_d32_off
        );

        uint32_t q_reg[Q_IN_REG ? DK_K32 : 1][4];
        if constexpr (Q_IN_REG) {
            if constexpr (Q_MODE == 1) {
                k_stage = 0;
                v_stage = 0;
            }
            #pragma unroll
            for (int dk = 0; dk < DK_K32; ++dk) {
                if constexpr (WDK::K32_REM > 0) {
                    if (dk >= my_dk_k32) continue;
                }
                ptx_ldmatrix_x4_saddr(
                    q_reg[dk][0], q_reg[dk][1], q_reg[dk][2], q_reg[dk][3],
                    sQ_base + fp8_tma_strip_off<STRIP_K>(a_lr, dk_off + dk * 32 + ldm4_cb, BQ)
                );
            }
            if constexpr (Q_MODE == 1) {
                ptx_fence_proxy_async_cta();
                ptx_bar_warp_sync();
                if (ptx_elect_sync()) {
                    ptx_mbar_arrive_release_cta(mb_q_loaded);
                }
            }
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
            int k0 = kt * BK;
            int k1 = k0 + BK;
            int ks = k_stage;
            ptx_mbar_wait_parity_acquire_cta(mb_k_full + ks * 8u, (k_fp_mask >> ks) & 1u);
            k_fp_mask ^= (1u << ks);
            uint32_t sk_addr = sK_base + ks * K_TILE_B;
            k_stage = (ks + 1 == N_K) ? 0 : (ks + 1);

            float s_acc[4][BK_NT];
            attn_zero_acc4(s_acc);
            mxfp8_qmma_qk_smem_sf<DK_PAD, WARP_D, BK_NT, BK_NT2, N_SFK_WARP, STRIP_K, BQ, BK, Q_IN_REG>(
                s_acc, q_reg, sQ_base, sk_addr, sfq_p, sSFK + ks * BK_K32 * SFK_U32_ROW,
                dk_d32_off, my_dk_k32, a_lr, ldm4_cb, b_lr, b_cb
            );
            attn_release_smem(mb_k_empty + ks * 8u);
            mxfp8_reduce_wd_plan<WARP_M, WARP_D, BK_NT, RedPlan::MODE, RedPlan::RED_WN>(
                s_acc, sRed, wm, wd, lane, red_slot
            );

            bool is_full = (k1 <= T) && (!causal || (k1 - 1) <= q0)
                        && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);
            if (doc_start != nullptr && is_full) {
                int q_last = (q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1);
                int ds0 = doc_start[q0 < T ? q0 : (T - 1)];
                int de0 = doc_end[q0 < T ? q0 : (T - 1)];
                is_full = (ds0 == doc_start[q_last]) && (de0 == doc_end[q_last]) && (k0 >= ds0) && (k1 <= de0);
            }
            bool fast_fma = (is_full && !has_softcap);

            float tmax_hi = -1e30f;
            float tmax_lo = -1e30f;
            if (__builtin_expect(fast_fma, 1)) {
                #pragma unroll
                for (int wn = 0; wn < BK_NT; ++wn) {
                    tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
                    tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
                }
                tmax_hi = attn_quad_max_f32(tmax_hi) * sm_scale_log2;
                tmax_lo = attn_quad_max_f32(tmax_lo) * sm_scale_log2;
            } else {
                ptx_compiler_barrier();
                if (has_softcap) {
                    #pragma unroll
                    for (int wn = 0; wn < BK_NT; ++wn) {
                        s_acc[0][wn] = softcap_log2 * fast_tanh_f32(s_acc[0][wn] * sc_cap);
                        s_acc[1][wn] = softcap_log2 * fast_tanh_f32(s_acc[1][wn] * sc_cap);
                        s_acc[2][wn] = softcap_log2 * fast_tanh_f32(s_acc[2][wn] * sc_cap);
                        s_acc[3][wn] = softcap_log2 * fast_tanh_f32(s_acc[3][wn] * sc_cap);
                    }
                } else {
                    #pragma unroll
                    for (int wn = 0; wn < BK_NT; ++wn) {
                        s_acc[0][wn] *= sm_scale_log2;
                        s_acc[1][wn] *= sm_scale_log2;
                        s_acc[2][wn] *= sm_scale_log2;
                        s_acc[3][wn] *= sm_scale_log2;
                    }
                }
                if (!is_full) {
                    int ds_h = (doc_start != nullptr && r_hi < T) ? doc_start[r_hi] : 0;
                    int de_h = (doc_end   != nullptr && r_hi < T) ? doc_end[r_hi]   : T;
                    int ds_l = (doc_start != nullptr && r_lo < T) ? doc_start[r_lo] : 0;
                    int de_l = (doc_end   != nullptr && r_lo < T) ? doc_end[r_lo]   : T;
                    #pragma unroll
                    for (int wn = 0; wn < BK_NT; ++wn) {
                        int kc0 = k0 + wn * 8 + (lt << 1);
                        s_acc[0][wn] = attn_apply_mask_fwd(s_acc[0][wn], r_hi, kc0,     ds_h, de_h, T, causal, window_size, -1e30f);
                        s_acc[1][wn] = attn_apply_mask_fwd(s_acc[1][wn], r_hi, kc0 + 1, ds_h, de_h, T, causal, window_size, -1e30f);
                        s_acc[2][wn] = attn_apply_mask_fwd(s_acc[2][wn], r_lo, kc0,     ds_l, de_l, T, causal, window_size, -1e30f);
                        s_acc[3][wn] = attn_apply_mask_fwd(s_acc[3][wn], r_lo, kc0 + 1, ds_l, de_l, T, causal, window_size, -1e30f);
                    }
                }
                #pragma unroll
                for (int wn = 0; wn < BK_NT; ++wn) {
                    tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
                    tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
                }
                tmax_hi = attn_quad_max_f32(tmax_hi);
                tmax_lo = attn_quad_max_f32(tmax_lo);
            }
            float m_new_hi = fmaxf(m_hi, tmax_hi);
            float m_new_lo = fmaxf(m_lo, tmax_lo);

            int vs = v_stage;
            uint32_t v_par = (v_fp_mask >> vs) & 1u;
            v_fp_mask ^= (1u << vs);
            uint32_t sv_addr = sV_base + vs * V_TILE_B;
            v_stage = (vs + 1 == N_V) ? 0 : (vs + 1);

            if (!__all_sync(0xffffffffu, ((tmax_hi - m_new_hi) < -18.0f) && ((tmax_lo - m_new_lo) < -18.0f))) {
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
                float off_hi = 8.0f - m_hi;
                float off_lo = 8.0f - m_lo;
                float sc_ex2 = fast_fma ? sm_scale_log2 : 1.0f;
                float sh = 0.0f;
                float sl = 0.0f;

                #pragma unroll
                for (int kc = 0; kc < BK_K32; ++kc) {
                    int wb = kc * 4;
                    float ph[8];
                    float pl[8];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        ph[2 * j]     = fast_ex2_f32(__fmaf_rn(s_acc[0][wb + j], sc_ex2, off_hi));
                        ph[2 * j + 1] = fast_ex2_f32(__fmaf_rn(s_acc[1][wb + j], sc_ex2, off_hi));
                        pl[2 * j]     = fast_ex2_f32(__fmaf_rn(s_acc[2][wb + j], sc_ex2, off_lo));
                        pl[2 * j + 1] = fast_ex2_f32(__fmaf_rn(s_acc[3][wb + j], sc_ex2, off_lo));
                    }
                    sh += (ph[0] + ph[1] + ph[2] + ph[3]) + (ph[4] + ph[5] + ph[6] + ph[7]);
                    sl += (pl[0] + pl[1] + pl[2] + pl[3]) + (pl[4] + pl[5] + pl[6] + pl[7]);
                    uint32_t pa0 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(ph[0], ph[1], ph[2], ph[3]), lane);
                    uint32_t pa1 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(pl[0], pl[1], pl[2], pl[3]), lane);
                    uint32_t pa2 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(ph[4], ph[5], ph[6], ph[7]), lane);
                    uint32_t pa3 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(pl[4], pl[5], pl[6], pl[7]), lane);
                    if (kc == 0) {
                        ptx_mbar_wait_parity_acquire_cta(mb_v_full + vs * 8u, v_par);
                    }
                    mxfp8_qmma_trans_kstep<DV_PAD, WARP_D, DV_NT, STRIP_V, BK>(
                        o_acc, pa0, pa1, pa2, pa3, SFP_CONST, sv_addr,
                        sSFV + (vs * BK_K32 + kc) * SFV_U32_ROW, dv_d32_off, my_dv_k32, kc * 32 + lane
                    );
                }
                l_hi += attn_quad_sum_f32(sh * (1.0f / 256.0f));
                l_lo += attn_quad_sum_f32(sl * (1.0f / 256.0f));
            } else {
                ptx_mbar_wait_parity_acquire_cta(mb_v_full + vs * 8u, v_par);
            }
            attn_release_smem(mb_v_empty + vs * 8u);
        }

        float inv_l_hi = (l_hi > 1e-20f) ? attn_rcp_f32(l_hi) : 0.0f;
        float inv_l_lo = (l_lo > 1e-20f) ? attn_rcp_f32(l_lo) : 0.0f;
        mxfp8_store_stsm256<DV_PAD, WARP_D, DV_NT, N_CTHR, true>(
            O_out, o_acc, inv_l_hi, inv_l_lo, smem_base,
            q0 + wm * 16, T, H_q, hq, dv_off, my_dv_k32, D_v, D_v_eff, wid, lane
        );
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

#define DEF_MXFP8_FWD(NAME, DKP, DVP, BQ, BK, NK, NV, WM, WD, SK, SV, QREG, NTHR, MINCTA, RP, RC) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __nv_bfloat16* q_bf16, uint8_t* q_fp8, uint8_t* sfq_out, \
    const __grid_constant__ PtxTensorMap tk, \
    const __grid_constant__ PtxTensorMap tv, \
    const uint32_t* sfk, const uint32_t* sfv, \
    const __nv_bfloat16* sink, const int32_t* doc_start, const int32_t* doc_end, \
    __nv_bfloat16* out, float* lse, \
    int T, int H_q, int H_k, int D_k, int D_v, int causal, int window_size, float scale, float softcap \
) { \
    mxfp8_fwd_tma_impl<DKP, DVP, BQ, BK, NK, NV, WM, WD, SK, SV, QREG, NTHR, MINCTA, RP, RC>( \
        q_bf16, q_fp8, sfq_out, &tk, &tv, sfk, sfv, sink, doc_start, doc_end, out, lse, \
        T, H_q, H_k, D_k, D_v, causal, window_size, scale, softcap \
    ); \
}

// 13 General Decoupled SM121A MXFP8 Forward Buckets (DK_PAD<=576, DV_PAD<=512, 0 B spills):
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_64_64,     64,  64,  64, 128, 2, 2, 4, 1,  64,  64, 2, 256, 2, 24, 232)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_96_64,     96,  64, 128, 128, 3, 3, 8, 1,  32,  64, 2, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_96_96,     96,  96, 128, 128, 3, 3, 8, 1,  32,  32, 2, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_128_64,   128,  64, 128, 128, 3, 3, 8, 1, 128,  64, 2, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_128_128,  128, 128, 128, 128, 2, 2, 8, 1, 128, 128, 2, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_192_128,  192, 128, 128, 128, 1, 2, 8, 1,  64, 128, 2, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_256_128,  256, 128, 128, 128, 2, 2, 8, 1, 128, 128, 1, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_256_256,  256, 256, 128,  64, 3, 3, 8, 1, 128, 128, 1, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_320_256,  320, 256,  64,  64, 2, 2, 4, 2,  64, 128, 1, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_512_256,  512, 256,  64,  64, 2, 1, 4, 2, 128, 128, 1, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_512_512,  512, 512,  64,  32, 2, 2, 4, 2, 128, 128, 1, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_576_256,  576, 256,  64,  64, 2, 1, 4, 2,  64, 128, 1, 384, 1, 24, 240)
DEF_MXFP8_FWD(mt_attn_mxfp8_fwd_576_512,  576, 512,  64,  32, 3, 2, 4, 2,  64, 128, 1, 384, 1, 24, 240)
