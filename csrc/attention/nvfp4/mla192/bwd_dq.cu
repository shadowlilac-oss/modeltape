// SM121A (Blackwell GB10) MLA 192/128 Backward dQ (BQ=128, BK=128, WARP_M=8, WARP_D=1, ZERO sRed!).
// - 2-slot AoS unified ring buffer (90,320 B <= 99 KB; Q+dO streams through ring -> 0 drain, 0 q_done stall!)
// - 2-slot CLC, wave-capped <=16 MB L2 causal-LPT scheduler, producer-exit PDL PREEXIT, 24/240 regs
// - Continuous 16-step QK^T & 8-step dO@V^T db LDSM + 2x LDS.64 SF, hybrid reg+SMEM p_bf16, db-SF dS@K^T
// - Warp-private 1 KB STSM.16.x4 + STG.E.NA.EFL2.256 epilogue reusing OFF_SPTL, 0 B spills

#include "attention/nvfp4/nvfp4_bwd_common.cuh"
#include "attention/nvfp4/nvfp4_midwide.cuh"

static __device__ __forceinline__ void nvfp4_d128_ab_db(
    float (&s_acc)[4][8],
    const uint32_t (&a_reg)[4][2], const uint32_t (&sfa_reg)[2],
    uint32_t b_kc, uint32_t sfb_kc
) {
    uint32_t sfb0_0 = ptx_lds_u32(sfb_kc);
    uint32_t sfb0_1 = ptx_lds_u32(sfb_kc + 4u);
    uint32_t sfb1_0 = ptx_lds_u32(sfb_kc + 32u * 8u);
    uint32_t sfb1_1 = ptx_lds_u32(sfb_kc + 32u * 8u + 4u);
    uint32_t bb[4][2];
    ptx_ldmatrix_x4_saddr(bb[0][0], bb[1][0], bb[2][0], bb[3][0], b_kc);
    #pragma unroll
    for (int step = 0; step < 8; ++step) {
        int cur = step & 1;
        int nxt = cur ^ 1;
        int dv = step >> 2;
        int wp = step & 3;
        if (step + 1 < 8) {
            int ndv = (step + 1) >> 2;
            int nwp = (step + 1) & 3;
            uint32_t addr = (b_kc ^ static_cast<uint32_t>(ndv * 32)) + static_cast<uint32_t>(nwp * 1024);
            ptx_ldmatrix_x4_saddr(bb[0][nxt], bb[1][nxt], bb[2][nxt], bb[3][nxt], addr);
        }
        uint32_t sfb = (dv == 0) ? ((wp < 2) ? sfb0_0 : sfb1_0) : ((wp < 2) ? sfb0_1 : sfb1_1);
        nvfp4_omma_wp_pair(
            s_acc, wp, a_reg[0][dv], a_reg[1][dv], a_reg[2][dv], a_reg[3][dv],
            bb[0][cur], bb[1][cur], bb[2][cur], bb[3][cur], sfa_reg[dv], sfb
        );
    }
}

__device__ __forceinline__ void attn_nvfp4_bwd_dq_mla192_opt_impl(
    const uint8_t* __restrict__ Q_fp4, const uint8_t* __restrict__ SFQ,
    const uint8_t* __restrict__ Q_fp8, const uint8_t* __restrict__ SFQ8,
    const uint8_t* __restrict__ dO_fp4, const uint8_t* __restrict__ SFdO,
    const uint8_t* __restrict__ K_fp4, const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ K_fp8, const uint8_t* __restrict__ SFK8,
    const uint8_t* __restrict__ V_fp4, const uint8_t* __restrict__ SFV,
    const uint8_t* __restrict__ KT_fp4, const uint8_t* __restrict__ SFKT,
    float2*        __restrict__ LD_ht,
    const uint8_t* __restrict__ do_exp_tile,
    const int32_t* __restrict__ doc_start, const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    int T, int T_pad, int H_q, int H_k, int D_k,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 128;
    constexpr int BK = 128;
    constexpr int N_STG = 2;
    constexpr int N_COMP_W = 8;

    constexpr int SQ_B = BQ * 64;
    constexpr int SQ8_B = BQ * 64;
    constexpr int SDO_B = BQ * 64;
    constexpr int SSFQ_B = BQ * 8;
    constexpr int SSFQ8_B = BQ * 4;
    constexpr int SSFDO_B = BQ * 8;
    constexpr int Q_TX_B = SQ_B + SQ8_B + SDO_B + SSFQ_B + SSFQ8_B + SSFDO_B; // 27,136 B

    constexpr int SK_STG = BK * 64;
    constexpr int SK8_STG = BK * 64;
    constexpr int SV_STG = BK * 64;
    constexpr int SKT_STG = 192 * 64;
    constexpr int SFK_STG = BK * 8;
    constexpr int SFK8_STG = BK * 4;
    constexpr int SFV_STG = BK * 8;
    constexpr int SFKT_STG = 192 * 8;
    constexpr int KV_TX_B = SK_STG + SK8_STG + SV_STG + SKT_STG + SFK_STG + SFK8_STG + SFV_STG + SFKT_STG; // 40,960 B
    constexpr uint32_t SLOT_B = static_cast<uint32_t>(KV_TX_B);

    // Intra-slot offsets for Q+dO (27,136 B <= 40,960 B)
    constexpr uint32_t SLOT_Q_SQ   = 0u;
    constexpr uint32_t SLOT_Q_SQ8  = SLOT_Q_SQ   + SQ_B;
    constexpr uint32_t SLOT_Q_SDO  = SLOT_Q_SQ8  + SQ8_B;
    constexpr uint32_t SLOT_Q_SFQ  = SLOT_Q_SDO  + SDO_B;
    constexpr uint32_t SLOT_Q_SFQ8 = SLOT_Q_SFQ  + SSFQ_B;
    constexpr uint32_t SLOT_Q_SFDO = SLOT_Q_SFQ8 + SSFQ8_B;

    // Intra-slot offsets for KV (40,960 B, 128B aligned)
    constexpr uint32_t SLOT_SK    = 0u;
    constexpr uint32_t SLOT_SK8   = SLOT_SK    + SK_STG;
    constexpr uint32_t SLOT_SV    = SLOT_SK8   + SK8_STG;
    constexpr uint32_t SLOT_SKT   = SLOT_SV    + SV_STG;
    constexpr uint32_t SLOT_SSFK  = SLOT_SKT   + SKT_STG;
    constexpr uint32_t SLOT_SSFK8 = SLOT_SSFK  + SFK_STG;
    constexpr uint32_t SLOT_SSFV  = SLOT_SSFK8 + SFK8_STG;
    constexpr uint32_t SLOT_SSFKT = SLOT_SSFV  + SFV_STG;

    constexpr uint32_t OFF_RING = 0u;
    constexpr uint32_t OFF_SPTL = N_STG * SLOT_B;              // 81,920 (8 warps x 1 KB: p_bf16_l + STSM epilogue!)
    constexpr uint32_t OFF_MBAR = OFF_SPTL + N_COMP_W * 1024u; // 90,112
    constexpr uint32_t OFF_PROD = OFF_MBAR + 48u;              // 90,160 (32 B producer scratch -> <=24 regs!)
    constexpr uint32_t OFF_CLC  = OFF_PROD + 32u;              // 90,192 -> +128 = 90,320 B
    static_assert(SLOT_Q_SFDO + SSFDO_B <= SLOT_B, "MLA192 dQ Q-slot overflow");
    static_assert(SLOT_SSFKT + SFKT_STG == SLOT_B, "MLA192 dQ KV-slot size mismatch");
    static_assert(OFF_CLC + ATTN_CLC_SMEM_BYTES <= 101376, "MLA192 dQ SMEM exceeded");

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;

    if (tid == 0) {
        int n_t0 = (T + BQ - 1) >> 7;
        uint32_t g0 = static_cast<uint32_t>(H_q) / static_cast<uint32_t>(H_k);
        uint32_t s_hk0 = static_cast<uint32_t>(
            nvfp4_calc_l2_shk<BQ, BK, KV_TX_B, true>(n_t0, n_t0, H_k, static_cast<int>(g0), causal, window_size)
        );
        reinterpret_cast<uint32_t*>(smem_raw + OFF_PROD)[7] = (g0 << 16) | (s_hk0 & 0xFFFFu);
    }
    nvfp4_init_stage_mbars<N_STG>(sbase, OFF_MBAR, OFF_CLC, N_COMP_W, tid);

    if (wid >= N_COMP_W) {
        ptx_setmaxnreg_dec<24>();
        if (wid == N_COMP_W) {
            if (ptx_elect_sync()) {
                #pragma unroll
                for (int i = 0; i < 7; ++i) {
                    ptx_sts_u32(sbase + OFF_PROD + static_cast<uint32_t>(i * 4), 0u);
                }
                attn_clc_producer_start(
                    sbase + OFF_CLC, reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u), static_cast<int>(blockIdx.x)
                );
            }
            ptx_bar_warp_sync();
            ptx_pdl_wait();
            auto acquire_slot = [&]() -> uint32_t {
                uint32_t st = ptx_lds_u32(sbase + OFF_PROD);
                uint32_t p_st = st & 1u;
                uint32_t inf = (st >> 1) & 3u;
                uint32_t ep = (st >> 3) & 3u;
                uint32_t bit = 1u << p_st;
                if (inf & bit) {
                    ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + (4u + p_st) * 8u, (ep >> p_st) & 1u);
                    ep ^= bit;
                }
                ptx_sts_u32(sbase + OFF_PROD, (p_st ^ 1u) | ((inf | bit) << 1) | (ep << 3));
                return p_st;
            };
            int w = static_cast<int>(blockIdx.x);
            while (w >= 0) {
                int qt, hq, hk, ks, ke, sd_, ds_, de_;
                {
                    int n_t = (T + BQ - 1) >> 7;
                    uint32_t sg = ptx_lds_u32(sbase + OFF_PROD + 28u);
                    nvfp4_decode_q_tile_l2_shk<BQ, BK>(
                        w, static_cast<int>(sg & 0xFFFFu), n_t, n_t, H_k, static_cast<int>(sg >> 16),
                        T, causal, window_size, doc_start, doc_end,
                        qt, hq, hk, ks, ke, sd_, ds_, de_
                    );
                }
                if (ks < ke) {
                    int n_t = (T + BQ - 1) >> 7;
                    if (ptx_elect_sync()) {
                        uint32_t p_st = acquire_slot();
                        uint32_t sb = sbase + OFF_RING + p_st * SLOT_B;
                        uint32_t mb_f = sbase + OFF_MBAR + (2u + p_st) * 8u;
                        uint64_t pol_ef = ptx_createpolicy_l2_evict_first();
                        int64_t qid = static_cast<int64_t>(hq) * n_t + qt;
                        ptx_mbar_arrive_expect_tx_release_cta(mb_f, Q_TX_B);
                        ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_Q_SQ,   Q_fp4  + qid * SQ_B,    SQ_B,    mb_f, pol_ef);
                        ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_Q_SQ8,  Q_fp8  + qid * SQ8_B,   SQ8_B,   mb_f, pol_ef);
                        ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_Q_SDO,  dO_fp4 + qid * SDO_B,   SDO_B,   mb_f, pol_ef);
                        ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_Q_SFQ,  SFQ    + qid * SSFQ_B,  SSFQ_B,  mb_f, pol_ef);
                        ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_Q_SFQ8, SFQ8   + qid * SSFQ8_B, SSFQ8_B, mb_f, pol_ef);
                        ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_Q_SFDO, SFdO   + qid * SSFDO_B, SSFDO_B, mb_f, pol_ef);
                    }
                    ptx_bar_warp_sync();
                    int64_t kv_hb = static_cast<int64_t>(hk) * n_t;
                    for (int kt = ks; kt < ke; ++kt) {
                        if (ptx_elect_sync()) {
                            uint32_t p_st = acquire_slot();
                            uint32_t sb = sbase + OFF_RING + p_st * SLOT_B;
                            uint32_t mb_f = sbase + OFF_MBAR + (2u + p_st) * 8u;
                            uint64_t pol = ptx_createpolicy_l2_evict_last();
                            int64_t kvid = kv_hb + kt;
                            ptx_mbar_arrive_expect_tx_release_cta(mb_f, KV_TX_B);
                            ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_SK,    K_fp4  + kvid * SK_STG,   SK_STG,   mb_f, pol);
                            ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_SK8,   K_fp8  + kvid * SK8_STG,  SK8_STG,  mb_f, pol);
                            ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_SV,    V_fp4  + kvid * SV_STG,   SV_STG,   mb_f, pol);
                            ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_SKT,   KT_fp4 + kvid * SKT_STG,  SKT_STG,  mb_f, pol);
                            ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_SSFK,  SFK    + kvid * SFK_STG,  SFK_STG,  mb_f, pol);
                            ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_SSFK8, SFK8   + kvid * SFK8_STG, SFK8_STG, mb_f, pol);
                            ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_SSFV,  SFV    + kvid * SFV_STG,  SFV_STG,  mb_f, pol);
                            ptx_cp_async_bulk_g2s_oob_hint(sb + SLOT_SSFKT, SFKT   + kvid * SFKT_STG, SFKT_STG, mb_f, pol);
                        }
                        ptx_bar_warp_sync();
                    }
                }
                w = nvfp4_prod_clc_next_sp(
                    sbase, OFF_CLC, reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u),
                    reinterpret_cast<uint32_t*>(smem_raw + OFF_PROD), 4, 5, 6
                );
            }
            ptx_pdl_launch_dependents();
        }
        return;
    }

    ptx_setmaxnreg_inc<240>();
    int* clc_tid_ptr = reinterpret_cast<int*>(smem_raw + OFF_CLC + 80u);
    int n_t = (T + BQ - 1) >> 7;
    int g = lane >> 2;
    int lt = lane & 3;
    int t0 = lane & 1;
    int q_row_off = wid * 16;
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    uint32_t b_swz = static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
    uint32_t sf8_off = static_cast<uint32_t>((lt * 8 + g) * 8);
    uint32_t sf4_off = static_cast<uint32_t>((lt * 8 + g) * 4);
    uint32_t q_swz = static_cast<uint32_t>(swz_fp8<64>(q_row_off + (lane & 15), ((lane >> 4) & 1) << 4));
    uint32_t sfq_off = static_cast<uint32_t>((q_row_off + g + 8 * t0) * 8);
    uint32_t sfq8_off = static_cast<uint32_t>((q_row_off + g + 8 * t0) * 4);
    uint32_t s_ep_warp = sbase + OFF_SPTL + static_cast<uint32_t>(wid * 1024);
    uint32_t sptl_base = s_ep_warp + static_cast<uint32_t>(lane * 4);

    bool has_sc = (softcap > 0.0f);
    float sm_scale_l2 = sm_scale * LOG2E_F;
    float sc_inv = has_sc ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
    float cap_l2 = softcap * LOG2E_F;
    float inv_cl2 = has_sc ? attn_rcp_f32(cap_l2) : 0.0f;
    float sm_scale_pre = sm_scale * 128.0f;
    float sm_scale_pre_div6 = sm_scale_pre * (1.0f / 6.0f);

    uint32_t buf = 0u;
    uint32_t c_par = 0u;
    int c_seq = 0;
    int w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    ptx_pdl_wait();

    while (w >= 0) {
        int qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de;
        uint32_t sg = reinterpret_cast<const volatile uint32_t*>(smem_raw + OFF_PROD)[7];
        nvfp4_decode_q_tile_l2_shk<BQ, BK>(
            w, static_cast<int>(sg & 0xFFFFu), n_t, n_t, H_k, static_cast<int>(sg >> 16),
            T, causal, window_size, doc_start, doc_end,
            qt, hq, hk, kt_start, kt_end, single_doc, cta_ds, cta_de
        );
        int q0 = qt * BQ;
        int r_hi = q0 + q_row_off + g;
        int r_lo = r_hi + 8;
        int k_lo_hi, k_lo_lo;
        uint32_t k_span_hi, k_span_lo;
        nvfp4_hoist_q_bounds(r_hi, T, causal, window_size, single_doc, cta_ds, cta_de, doc_start, doc_end, k_lo_hi, k_span_hi);
        nvfp4_hoist_q_bounds(r_lo, T, causal, window_size, single_doc, cta_ds, cta_de, doc_start, doc_end, k_lo_lo, k_span_lo);

        float2 ld_hi = (r_hi < T) ? LD_ht[static_cast<int64_t>(hq) * T_pad + r_hi] : make_float2(0.0f, 0.0f);
        float2 ld_lo = (r_lo < T) ? LD_ht[static_cast<int64_t>(hq) * T_pad + r_lo] : make_float2(0.0f, 0.0f);
        float L_hi = ld_hi.x;
        float D_hi = ld_hi.y;
        float L_lo = ld_lo.x;
        float D_lo = ld_lo.y;
        float d_sc_hi = 0.0f;
        float d_sc_lo = 0.0f;
        float dq_acc[4][24];
        attn_zero_acc4<24>(dq_acc);

        if (kt_start < kt_end) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + (2u + buf) * 8u, (c_par >> buf) & 1u);
            uint32_t q_reg[4][2];
            uint32_t q8_reg[4][2];
            uint32_t do_reg[4][2];
            uint32_t sfq_reg[2];
            uint32_t sfdo_reg[2];
            uint32_t sfq8_reg;
            {
                uint32_t sb = sbase + OFF_RING + buf * SLOT_B;
                uint32_t q_s0 = sb + SLOT_Q_SQ + q_swz;
                uint32_t q8_s0 = sb + SLOT_Q_SQ8 + q_swz;
                uint32_t do_s0 = sb + SLOT_Q_SDO + q_swz;
                uint32_t sfq_s = sb + SLOT_Q_SFQ + sfq_off;
                uint32_t sfdo_s = sb + SLOT_Q_SFDO + sfq_off;
                uint32_t sfq8_s = sb + SLOT_Q_SFQ8 + sfq8_off;
                ptx_ldmatrix_x4_saddr(q_reg[0][0], q_reg[1][0], q_reg[2][0], q_reg[3][0], q_s0);
                ptx_ldmatrix_x4_saddr(q_reg[0][1], q_reg[1][1], q_reg[2][1], q_reg[3][1], q_s0 ^ 32u);
                ptx_ldmatrix_x4_saddr(q8_reg[0][0], q8_reg[1][0], q8_reg[2][0], q8_reg[3][0], q8_s0);
                ptx_ldmatrix_x4_saddr(q8_reg[0][1], q8_reg[1][1], q8_reg[2][1], q8_reg[3][1], q8_s0 ^ 32u);
                ptx_ldmatrix_x4_saddr(do_reg[0][0], do_reg[1][0], do_reg[2][0], do_reg[3][0], do_s0);
                ptx_ldmatrix_x4_saddr(do_reg[0][1], do_reg[1][1], do_reg[2][1], do_reg[3][1], do_s0 ^ 32u);
                sfq_reg[0] = ptx_lds_u32(sfq_s);
                sfq_reg[1] = ptx_lds_u32(sfq_s + 4u);
                sfdo_reg[0] = ptx_lds_u32(sfdo_s);
                sfdo_reg[1] = ptx_lds_u32(sfdo_s + 4u);
                sfq8_reg = ptx_lds_u32(sfq8_s);
            }
            attn_release_smem(sbase + OFF_MBAR + (4u + buf) * 8u);
            c_par ^= (1u << buf);
            buf ^= 1u;

            for (int kt = kt_start; kt < kt_end; ++kt) {
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + (2u + buf) * 8u, (c_par >> buf) & 1u);
                int k0 = kt * BK;
                int k1 = k0 + BK;
                bool is_full = (single_doc != 0) && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                            && (!causal || (k1 - 1) <= q0)
                            && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);
                uint32_t sb = sbase + OFF_RING + buf * SLOT_B;
                uint32_t k_stg = sb + SLOT_SK + b_swz;
                uint32_t k8_stg = sb + SLOT_SK8 + b_swz;
                uint32_t v_stg = sb + SLOT_SV + b_swz;
                uint32_t kt_stg = sb + SLOT_SKT + b_swz;
                uint32_t sfk_s = sb + SLOT_SSFK + sf8_off;
                uint32_t sfk8_s = sb + SLOT_SSFK8 + sf4_off;
                uint32_t sfv_s = sb + SLOT_SSFV + sf8_off;
                uint32_t sfkt_s = sb + SLOT_SSFKT + sf8_off;

                #pragma unroll
                for (int kc = 0; kc < 2; ++kc) {
                    int k_base = k0 + kc * 64;
                    if (!nvfp4_kc_warp_live(is_full, k_base, k_lo_hi, k_span_hi, k_lo_lo, k_span_lo)) {
                        continue;
                    }
                    float s_acc[4][8];
                    attn_zero_acc4<8>(s_acc);
                    uint32_t kc_b = static_cast<uint32_t>(kc * 64 * 64);
                    nvfp4_mla192_qk_db(
                        s_acc, q_reg, q8_reg, sfq_reg, sfq8_reg,
                        k_stg + kc_b, sfk_s + static_cast<uint32_t>(kc * 64 * 8),
                        k8_stg + kc_b, sfk8_s + static_cast<uint32_t>(kc * 64 * 4)
                    );

                    uint32_t p_bf16_h[8];
                    bool active = nvfp4_dq_scores_to_pbf16_hybrid(
                        s_acc, p_bf16_h, sptl_base, L_hi, L_lo,
                        is_full, k_base, k_lo_hi, k_span_hi, k_lo_lo, k_span_lo,
                        sm_scale_l2, sc_inv, cap_l2, has_sc, lt
                    );
                    if (active) {
                        attn_zero_acc4<8>(s_acc);
                        nvfp4_d128_ab_db(
                            s_acc, do_reg, sfdo_reg,
                            v_stg + kc_b, sfv_s + static_cast<uint32_t>(kc * 64 * 8)
                        );

                        uint32_t da0, da1, da2, da3, sfds_reg;
                        nvfp4_dq_quant_ds_hybrid(
                            s_acc, p_bf16_h, sptl_base, L_hi, L_lo, D_hi, D_lo,
                            sm_scale_pre, sm_scale_pre_div6, inv_cl2, has_sc,
                            d_sc_hi, d_sc_lo, da0, da1, da2, da3, sfds_reg, lt, t0
                        );

                        uint32_t kt_kc = kt_stg ^ static_cast<uint32_t>(kc * 32);
                        uint32_t sfkt_kc = sfkt_s + static_cast<uint32_t>(kc * 4);
                        nvfp4_omma_dp_loop_db_sf<12, 24, 16 * 64, 32 * 8, false>(
                            dq_acc, da0, da1, da2, da3, sfds_reg, kt_kc, sfkt_kc
                        );
                    }
                }
                attn_release_smem(sbase + OFF_MBAR + (4u + buf) * 8u);
                c_par ^= (1u << buf);
                buf ^= 1u;
            }
        }

        d_sc_hi = attn_quad_sum_f32(d_sc_hi);
        d_sc_lo = attn_quad_sum_f32(d_sc_lo);
        if (lt == 0) {
            if (r_hi < T) LD_ht[static_cast<int64_t>(hq) * T_pad + r_hi].y = d_sc_hi;
            if (r_lo < T) LD_ht[static_cast<int64_t>(hq) * T_pad + r_lo].y = d_sc_lo;
        }
        uint8_t eb = do_exp_tile[static_cast<int64_t>(hq) * n_t + qt];
        float out_sc = ATTN_PRESCALE_INV * ((eb != 0u) ? __uint_as_float(static_cast<uint32_t>(eb) << 23) : 0.0f);
        nvfp4_stsm_store_bf16_pair_256<24, true>(
            dQ_out, dq_acc, out_sc, out_sc, s_ep_warp, q0 + q_row_off, T, H_q, hq, 0, D_k, lane
        );
        w = attn_clc_consumer_next(sbase + OFF_CLC, clc_tid_ptr, c_seq);
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_bwd_dq_mla192(
    const uint8_t* q, const uint8_t* sfq, const uint8_t* q8, const uint8_t* sfq8,
    const uint8_t* d_o, const uint8_t* sfdo, const uint8_t* k, const uint8_t* sfk,
    const uint8_t* k8, const uint8_t* sfk8, const uint8_t* v, const uint8_t* sfv,
    const uint8_t* kt, const uint8_t* sfkt, float2* ld_ht, const uint8_t* do_exp,
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dq,
    int T, int T_pad, int Hq, int Hk, int Dk, int causal, int win, float scale, float cap
) {
    attn_nvfp4_bwd_dq_mla192_opt_impl(
        q, sfq, q8, sfq8, d_o, sfdo, k, sfk, k8, sfk8, v, sfv, kt, sfkt, ld_ht, do_exp, ds, de, dq,
        T, T_pad, Hq, Hk, Dk, causal, win, scale, cap
    );
}
