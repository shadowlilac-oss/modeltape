// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

__device__ __forceinline__ void attn_nvfp4_sp_fwd_d128_impl(
    const uint8_t* __restrict__ Q_fp4,       // [H_q * n_qt * 128, 64]
    const uint8_t* __restrict__ SFQ,         // [H_q * n_qt * 128, 8]
    const uint8_t* __restrict__ K_fp4,       // [H_k * n_kt * 128, 64]
    const uint8_t* __restrict__ SFK,         // [H_k * n_kt * 128, 8]
    const uint8_t* __restrict__ VT_fp4,      // [H_k * n_kt * 128, 64]
    const uint8_t* __restrict__ SFVT,        // [H_k * n_kt * 128, SPARSE_PV ? 4 : 8]
    const __nv_bfloat16* __restrict__ sink,  // optional [H_q]
    const int32_t* __restrict__ doc_start,   // optional [T]
    const int32_t* __restrict__ doc_end,     // optional [T]
    __nv_bfloat16* __restrict__ O_out,       // [T, H_q, D_v]
    float* __restrict__ LSE_log2,            // [T, H_q]
    int T, int H_q, int H_k, int D_v,
    int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BQ = 128, BK = 128, D_PAD = 128, N_STG = 3;
    constexpr int SFVT_B = 4;
    constexpr int SQ_B     = BQ * 64;
    constexpr int SSFQ_B   = BQ * 8;
    constexpr int Q_TX_B   = SQ_B + SSFQ_B;
    constexpr int SK_STG   = BK * 64;
    constexpr int SVT_STG  = D_PAD * 64;
    constexpr int SFK_STG  = BK * 8;
    constexpr int SFVT_STG = D_PAD * SFVT_B;
    constexpr int KV_TX_B  = SK_STG + SVT_STG + SFK_STG + SFVT_STG;
    constexpr int OFF_SQ    = 0;
    constexpr int OFF_SSFQ  = OFF_SQ    + SQ_B;
    constexpr int OFF_SK    = OFF_SSFQ  + SSFQ_B;
    constexpr int OFF_SVT   = OFF_SK    + N_STG * SK_STG;
    constexpr int OFF_SSFK  = OFF_SVT   + N_STG * SVT_STG;
    constexpr int OFF_SSFVT = OFF_SSFK  + N_STG * SFK_STG;
    constexpr int OFF_MBAR  = OFF_SSFVT + N_STG * SFVT_STG;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);

    int tid  = threadIdx.x; // 0..383 (0..255 compute, 256..383 TMA producer WG)
    int wid  = tid >> 5;
    int lane = tid & 31;

    int n_qt = (T + BQ - 1) >> 7;
    int n_kt = (T + BK - 1) >> 7;
    int total_work = n_qt * H_q;
    int G = H_q / H_k;

    if (tid == 0) {
        ptx_mbar_init(sbase + OFF_MBAR + 0u, 1u);
        ptx_mbar_init(sbase + OFF_MBAR + 8u, 8u);
        #pragma unroll
        for (int s = 0; s < N_STG; ++s) {
            ptx_mbar_init(sbase + OFF_MBAR + static_cast<uint32_t>(2 + s) * 8u, 1u);
            ptx_mbar_init(sbase + OFF_MBAR + static_cast<uint32_t>(5 + s) * 8u, 8u);
        }
    }
    ptx_fence_mbarrier_init_cluster();
    __syncthreads();

    auto decode_work = [&](int w, int& qt_o, int& hq_o, int& hk_o, int& ks_o, int& ke_o) {
        int qt_rev = w / H_q;
        hq_o = w - qt_rev * H_q;
        qt_o = causal ? (n_qt - 1 - qt_rev) : qt_rev;
        hk_o = hq_o / G;
        int q0_ = qt_o * BQ;
        int k_min_cta = 0, k_max_cta = T;
        if (causal) { int q_last = q0_ + BQ; if (q_last < k_max_cta) k_max_cta = q_last; }
        if (window_size > 0) { int wm = q0_ - window_size + 1; if (wm > k_min_cta) k_min_cta = wm; }
        if (doc_start != nullptr) {
            int ds0 = doc_start[q0_ < T ? q0_ : (T - 1)];
            int ql_idx = (q0_ + BQ - 1 < T) ? (q0_ + BQ - 1) : (T - 1);
            int de1 = doc_end[ql_idx];
            if (ds0 > k_min_cta) k_min_cta = ds0;
            if (de1 < k_max_cta) k_max_cta = de1;
        }
        ks_o = k_min_cta >> 7;
        ke_o = (k_max_cta + BK - 1) >> 7;
        if (ks_o < 0) ks_o = 0;
        if (ke_o > n_kt) ke_o = n_kt;
    };

    // ==================== WARP 8..11: PERSISTENT TMA 1D BULK PRODUCER WG ====================
    if (wid >= 8) {
        ptx_setmaxnreg_dec<40>();
        if (wid == 8 && lane == 0) {
            uint64_t pol = ptx_createpolicy_l2_evict_last();
            int p_st = 0, p_epar = 0, p_total = 0;
            int q_seq = 0, q_dpar = 0;
            for (int w = blockIdx.x; w < total_work; w += gridDim.x) {
                int qt, hq, hk, kt_start, kt_end;
                decode_work(w, qt, hq, hk, kt_start, kt_end);
                if (kt_start >= kt_end) continue;
                if (q_seq > 0) {
                    ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + 8u, static_cast<uint32_t>(q_dpar));
                    q_dpar ^= 1;
                }
                int64_t q_tile_id = (int64_t)hq * n_qt + qt;
                uint32_t mb0 = sbase + OFF_MBAR;
                ptx_mbar_arrive_expect_tx_release_cta(mb0, Q_TX_B);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SQ,   Q_fp4 + q_tile_id * SQ_B,   SQ_B,   mb0, pol);
                ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFQ, SFQ   + q_tile_id * SSFQ_B, SSFQ_B, mb0, pol);
                ++q_seq;

                int64_t kv_head_base = (int64_t)hk * n_kt;
                for (int kt = kt_start; kt < kt_end; ++kt) {
                    if (p_total >= N_STG) {
                        ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(5 + p_st) * 8u, static_cast<uint32_t>(p_epar));
                    }
                    int64_t kvid = kv_head_base + kt;
                    uint32_t mb_f = sbase + OFF_MBAR + static_cast<uint32_t>(2 + p_st) * 8u;
                    ptx_mbar_arrive_expect_tx_release_cta(mb_f, KV_TX_B);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SK    + p_st * SK_STG,   K_fp4  + kvid * SK_STG,   SK_STG,   mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SVT   + p_st * SVT_STG,  VT_fp4 + kvid * SVT_STG,  SVT_STG,  mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFK  + p_st * SFK_STG,  SFK    + kvid * SFK_STG,  SFK_STG,  mb_f, pol);
                    ptx_cp_async_bulk_g2s_oob_hint(sbase + OFF_SSFVT + p_st * SFVT_STG, SFVT   + kvid * SFVT_STG, SFVT_STG, mb_f, pol);
                    if (++p_st == N_STG) { p_st = 0; if (p_total >= N_STG) p_epar ^= 1; }
                    ++p_total;
                }
            }
        }
        return;
    }

    // ==================== WARP 0..7: PERSISTENT COMPUTE WGs ====================
    ptx_setmaxnreg_inc<232>();
    int g    = lane >> 2;
    int lt   = lane & 3;
    int t0   = lane & 1;

    int q_row_off = wid * 16;
    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_softcap    = (softcap > 0.0f);

    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    int sp_lrow = lane & 7;
    int sp_lcol = ((lane >> 3) & 3) << 4;

    uint32_t q_s0        = sbase + OFF_SQ    + static_cast<uint32_t>(swz_fp8<64>(q_row_off + (lane & 15), ((lane >> 4) & 1) << 4));
    uint32_t sfq_s       = sbase + OFF_SSFQ  + static_cast<uint32_t>((q_row_off + g + 8 * t0) * 8);
    uint32_t k_base_s    = sbase + OFF_SK    + static_cast<uint32_t>(swz_fp8<64>(b_lrow, b_lcol));
    uint32_t vt_sp_s     = sbase + OFF_SVT   + static_cast<uint32_t>(swz_fp8<64>(sp_lrow, sp_lcol));
    uint32_t sfk_base_s  = sbase + OFF_SSFK  + static_cast<uint32_t>((lt * 8 + g) * 8);
    uint32_t sfvt_base_s = sbase + OFF_SSFVT + static_cast<uint32_t>((lt * 8 + g) * SFVT_B);

    auto apply_mask = [&](float v, int q_pos, int k_pos, int ds, int de) -> float {
        bool m = (k_pos >= de) || (k_pos < ds);
        if (causal) m = m || (k_pos > q_pos);
        if (window_size > 0) m = m || (k_pos < q_pos - window_size + 1);
        return m ? -1e30f : v;
    };

    int buf = 0, c_par = 0, q_par = 0;
    for (int w = blockIdx.x; w < total_work; w += gridDim.x) {
        int qt, hq, hk, kt_start, kt_end;
        decode_work(w, qt, hq, hk, kt_start, kt_end);
        int q0 = qt * BQ;
        int r_hi = q0 + q_row_off + g;
        int r_lo = r_hi + 8;

        bool cta_single_doc = (doc_start == nullptr) || (doc_start[q0 < T ? q0 : (T - 1)] == doc_start[(q0 + BQ - 1 < T) ? (q0 + BQ - 1) : (T - 1)]);
        int cta_ds = (doc_start != nullptr) ? doc_start[q0 < T ? q0 : (T - 1)] : 0;
        int cta_de = (doc_end   != nullptr) ? doc_end[q0 < T ? q0 : (T - 1)]   : T;

        float m_hi = -1e30f, m_lo = -1e30f;
        float l_hi = 0.0f,   l_lo = 0.0f;
        if (sink != nullptr) {
            float sv = __bfloat162float(sink[hq]) * LOG2E_F;
            m_hi = sv; m_lo = sv;
            l_hi = 1.0f; l_lo = 1.0f;
        }

        float o_acc[4][16];
        #pragma unroll
        for (int dn = 0; dn < 16; ++dn) { o_acc[0][dn] = 0.0f; o_acc[1][dn] = 0.0f; o_acc[2][dn] = 0.0f; o_acc[3][dn] = 0.0f; }

        if (kt_start < kt_end) {
            ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR, static_cast<uint32_t>(q_par));
            q_par ^= 1;
            uint32_t q_reg[4][2];
            uint32_t sfq_reg[2];
            ptx_ldmatrix_x4_saddr(q_reg[0][0], q_reg[1][0], q_reg[2][0], q_reg[3][0], q_s0);
            ptx_ldmatrix_x4_saddr(q_reg[0][1], q_reg[1][1], q_reg[2][1], q_reg[3][1], q_s0 ^ 32u);
            sfq_reg[0] = ptx_lds_u32(sfq_s);
            sfq_reg[1] = ptx_lds_u32(sfq_s + 4u);
            __syncwarp();
            if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + 8u);

            for (int kt = kt_start; kt < kt_end; ++kt) {
                ptx_mbar_wait_parity_acquire_cta(sbase + OFF_MBAR + static_cast<uint32_t>(2 + buf) * 8u, static_cast<uint32_t>(c_par));

            int k0 = kt * BK;
            int k1 = k0 + BK;
            bool is_full = cta_single_doc && (k0 >= cta_ds) && (k1 <= cta_de) && (k1 <= T)
                        && (!causal || (k1 - 1) <= q0)
                        && (window_size <= 0 || k0 >= (q0 + BQ - 1) - window_size + 1);

            uint32_t k_stg_s    = k_base_s    + static_cast<uint32_t>(buf * SK_STG);
            uint32_t sfk_stg_s  = sfk_base_s  + static_cast<uint32_t>(buf * SFK_STG);
            uint32_t sfvt_stg_s = sfvt_base_s + static_cast<uint32_t>(buf * SFVT_STG);

                // ---- 4:8-SPARSE PV NVFP4 (973 TF OMMA.SF.SP.168128 + 50% fewer EX2!) ----

                float s_acc[4][16];
                #pragma unroll
                for (int wn = 0; wn < 16; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }

                uint32_t b_buf[4][2];
                #pragma unroll
                for (int dk = 0; dk < 2; ++dk) {
                    uint32_t q0r = q_reg[0][dk], q1r = q_reg[1][dk], q2r = q_reg[2][dk], q3r = q_reg[3][dk];
                    uint32_t sfq_u = sfq_reg[dk];
                    uint32_t sfk_r[4];
                    #pragma unroll
                    for (int g32 = 0; g32 < 4; ++g32)
                        sfk_r[g32] = ptx_lds_u32(sfk_stg_s + static_cast<uint32_t>(g32 * 32 * 8 + dk * 4));
                    uint32_t k_dk_s = (dk == 0) ? k_stg_s : (k_stg_s ^ 32u);
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], k_dk_s);
                    #pragma unroll
                    for (int wp = 0; wp < 8; ++wp) {
                        int cur = wp & 1, nxt = cur ^ 1;
                        if (wp + 1 < 8) {
                            ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt],
                                                  k_dk_s + static_cast<uint32_t>((wp + 1) * 16 * 64));
                        }
                        int w0 = wp * 2, w1 = w0 + 1;
                        uint32_t sfk_u = sfk_r[wp >> 1];
                        if ((wp & 1) == 0) {
                            omma_sf_16864_bt<0,0,0,0>(s_acc[0][w0],s_acc[1][w0],s_acc[2][w0],s_acc[3][w0], q0r,q1r,q2r,q3r, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk_u);
                            omma_sf_16864_bt<0,0,0,1>(s_acc[0][w1],s_acc[1][w1],s_acc[2][w1],s_acc[3][w1], q0r,q1r,q2r,q3r, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk_u);
                        } else {
                            omma_sf_16864_bt<0,0,0,2>(s_acc[0][w0],s_acc[1][w0],s_acc[2][w0],s_acc[3][w0], q0r,q1r,q2r,q3r, b_buf[0][cur],b_buf[1][cur], sfq_u, sfk_u);
                            omma_sf_16864_bt<0,0,0,3>(s_acc[0][w1],s_acc[1][w1],s_acc[2][w1],s_acc[3][w1], q0r,q1r,q2r,q3r, b_buf[2][cur],b_buf[3][cur], sfq_u, sfk_u);
                        }
                    }
                }

                if (has_softcap) {
                    float sc_inv = sm_scale * attn_rcp_f32(softcap);
                    float cap_l2 = softcap * LOG2E_F;
                    #pragma unroll
                    for (int wn = 0; wn < 16; ++wn) {
                        s_acc[0][wn] = cap_l2 * fast_tanh_f32(s_acc[0][wn] * sc_inv);
                        s_acc[1][wn] = cap_l2 * fast_tanh_f32(s_acc[1][wn] * sc_inv);
                        s_acc[2][wn] = cap_l2 * fast_tanh_f32(s_acc[2][wn] * sc_inv);
                        s_acc[3][wn] = cap_l2 * fast_tanh_f32(s_acc[3][wn] * sc_inv);
                    }
                } else {
                    #pragma unroll
                    for (int wn = 0; wn < 16; ++wn) {
                        s_acc[0][wn] *= sm_scale_log2;
                        s_acc[1][wn] *= sm_scale_log2;
                        s_acc[2][wn] *= sm_scale_log2;
                        s_acc[3][wn] *= sm_scale_log2;
                    }
                }
                if (!is_full) {
                    int ds_hi = (doc_start != nullptr && r_hi < T) ? doc_start[r_hi] : 0;
                    int de_hi = (doc_end   != nullptr && r_hi < T) ? doc_end[r_hi]   : T;
                    int ds_lo = (doc_start != nullptr && r_lo < T) ? doc_start[r_lo] : 0;
                    int de_lo = (doc_end   != nullptr && r_lo < T) ? doc_end[r_lo]   : T;
                    #pragma unroll
                    for (int wn = 0; wn < 16; ++wn) {
                        int kc0 = k0 + wn * 8 + (lt << 1);
                        int kc1 = kc0 + 1;
                        s_acc[0][wn] = apply_mask(s_acc[0][wn], r_hi, kc0, ds_hi, de_hi);
                        s_acc[1][wn] = apply_mask(s_acc[1][wn], r_hi, kc1, ds_hi, de_hi);
                        s_acc[2][wn] = apply_mask(s_acc[2][wn], r_lo, kc0, ds_lo, de_lo);
                        s_acc[3][wn] = apply_mask(s_acc[3][wn], r_lo, kc1, ds_lo, de_lo);
                    }
                }

                // Zero-SHFL Stride-16 4:8 Tournament Selector BEFORE MUFU.EX2!
                float k_hi[4][4], k_lo[4][4];
                uint32_t nib_hi[4], nib_lo[4];
                float bm_h16[2], bm_l16[2];
                #pragma unroll
                for (int half = 0; half < 2; ++half) {
                    int bw = half * 8, ga = half * 2, gb = ga + 1;
                    float mha, mhb, mla, mlb;
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[0][bw+0],s_acc[1][bw+0],s_acc[0][bw+2],s_acc[1][bw+2],
                        s_acc[0][bw+4],s_acc[1][bw+4],s_acc[0][bw+6],s_acc[1][bw+6],
                        k_hi[0][ga],k_hi[1][ga],k_hi[2][ga],k_hi[3][ga], nib_hi[ga], mha);
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[2][bw+0],s_acc[3][bw+0],s_acc[2][bw+2],s_acc[3][bw+2],
                        s_acc[2][bw+4],s_acc[3][bw+4],s_acc[2][bw+6],s_acc[3][bw+6],
                        k_lo[0][ga],k_lo[1][ga],k_lo[2][ga],k_lo[3][ga], nib_lo[ga], mla);
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[0][bw+1],s_acc[1][bw+1],s_acc[0][bw+3],s_acc[1][bw+3],
                        s_acc[0][bw+5],s_acc[1][bw+5],s_acc[0][bw+7],s_acc[1][bw+7],
                        k_hi[0][gb],k_hi[1][gb],k_hi[2][gb],k_hi[3][gb], nib_hi[gb], mhb);
                    select_top2_of_4_pairs_f32_fast(
                        s_acc[2][bw+1],s_acc[3][bw+1],s_acc[2][bw+3],s_acc[3][bw+3],
                        s_acc[2][bw+5],s_acc[3][bw+5],s_acc[2][bw+7],s_acc[3][bw+7],
                        k_lo[0][gb],k_lo[1][gb],k_lo[2][gb],k_lo[3][gb], nib_lo[gb], mlb);
                    bm_h16[half] = fmaxf(mha, mhb);
                    bm_l16[half] = fmaxf(mla, mlb);
                }
                float bmh0 = attn_bfly_max_1_f32(bm_h16[0]);
                float bmh1 = attn_bfly_max_1_f32(bm_h16[1]);
                float bml0 = attn_bfly_max_1_f32(bm_l16[0]);
                float bml1 = attn_bfly_max_1_f32(bm_l16[1]);
                float tmax_hi = attn_quad_max_f32(fmaxf(bmh0, bmh1));
                float tmax_lo = attn_quad_max_f32(fmaxf(bml0, bml1));
                float m_new_hi = fmaxf(m_hi, tmax_hi);
                float m_new_lo = fmaxf(m_lo, tmax_lo);
                bool dead = ((tmax_hi - m_new_hi) < -11.5f) && ((tmax_lo - m_new_lo) < -11.5f);
                bool active = !__all_sync(0xffffffffu, dead);

                uint32_t pa0 = 0u, pa1 = 0u, pa2 = 0u, pa3 = 0u, sfp_reg = 0u, ep_reg = 0x44444444u;
                if (active) {
                    if (m_new_hi > m_hi) {
                        float ah = fast_ex2_f32(m_hi - m_new_hi);
                        l_hi *= ah;
                        #pragma unroll
                        for (int dn = 0; dn < 16; ++dn) { o_acc[0][dn] *= ah; o_acc[1][dn] *= ah; }
                        m_hi = m_new_hi;
                    }
                    if (m_new_lo > m_lo) {
                        float al = fast_ex2_f32(m_lo - m_new_lo);
                        l_lo *= al;
                        #pragma unroll
                        for (int dn = 0; dn < 16; ++dn) { o_acc[2][dn] *= al; o_acc[3][dn] *= al; }
                        m_lo = m_new_lo;
                    }
                    float eh0, p2h0, el0, p2l0, eh1, p2h1, el1, p2l1;
                    uint32_t sbh0, sbl0, sbh1, sbl1; int ah0, al0, ah1, al1;
                    pow2_scale_for_p_block_ue4m3(bmh0 - m_hi, eh0, sbh0, p2h0, ah0);
                    pow2_scale_for_p_block_ue4m3(bml0 - m_lo, el0, sbl0, p2l0, al0);
                    pow2_scale_for_p_block_ue4m3(bmh1 - m_hi, eh1, sbh1, p2h1, ah1);
                    pow2_scale_for_p_block_ue4m3(bml1 - m_lo, el1, sbl1, p2l1, al1);

                    float oh0 = ah0 ? (m_hi + eh0) : 1e20f;
                    float x0=fast_ex2_f32(k_hi[0][0]-oh0), x1=fast_ex2_f32(k_hi[1][0]-oh0), x2=fast_ex2_f32(k_hi[2][0]-oh0), x3=fast_ex2_f32(k_hi[3][0]-oh0);
                    float x4=fast_ex2_f32(k_hi[0][1]-oh0), x5=fast_ex2_f32(k_hi[1][1]-oh0), x6=fast_ex2_f32(k_hi[2][1]-oh0), x7=fast_ex2_f32(k_hi[3][1]-oh0);
                    float sh0 = p2h0 * ((x0+x1+x2+x3) + (x4+x5+x6+x7));
                    pa0 = cvt_f32x8_to_e2m1x8_u32(x0,x1,x2,x3,x4,x5,x6,x7);

                    float ol0 = al0 ? (m_lo + el0) : 1e20f;
                    x0=fast_ex2_f32(k_lo[0][0]-ol0); x1=fast_ex2_f32(k_lo[1][0]-ol0); x2=fast_ex2_f32(k_lo[2][0]-ol0); x3=fast_ex2_f32(k_lo[3][0]-ol0);
                    x4=fast_ex2_f32(k_lo[0][1]-ol0); x5=fast_ex2_f32(k_lo[1][1]-ol0); x6=fast_ex2_f32(k_lo[2][1]-ol0); x7=fast_ex2_f32(k_lo[3][1]-ol0);
                    float sl0 = p2l0 * ((x0+x1+x2+x3) + (x4+x5+x6+x7));
                    pa1 = cvt_f32x8_to_e2m1x8_u32(x0,x1,x2,x3,x4,x5,x6,x7);

                    float oh1 = ah1 ? (m_hi + eh1) : 1e20f;
                    x0=fast_ex2_f32(k_hi[0][2]-oh1); x1=fast_ex2_f32(k_hi[1][2]-oh1); x2=fast_ex2_f32(k_hi[2][2]-oh1); x3=fast_ex2_f32(k_hi[3][2]-oh1);
                    x4=fast_ex2_f32(k_hi[0][3]-oh1); x5=fast_ex2_f32(k_hi[1][3]-oh1); x6=fast_ex2_f32(k_hi[2][3]-oh1); x7=fast_ex2_f32(k_hi[3][3]-oh1);
                    float sh1 = p2h1 * ((x0+x1+x2+x3) + (x4+x5+x6+x7));
                    pa2 = cvt_f32x8_to_e2m1x8_u32(x0,x1,x2,x3,x4,x5,x6,x7);

                    float ol1 = al1 ? (m_lo + el1) : 1e20f;
                    x0=fast_ex2_f32(k_lo[0][2]-ol1); x1=fast_ex2_f32(k_lo[1][2]-ol1); x2=fast_ex2_f32(k_lo[2][2]-ol1); x3=fast_ex2_f32(k_lo[3][2]-ol1);
                    x4=fast_ex2_f32(k_lo[0][3]-ol1); x5=fast_ex2_f32(k_lo[1][3]-ol1); x6=fast_ex2_f32(k_lo[2][3]-ol1); x7=fast_ex2_f32(k_lo[3][3]-ol1);
                    float sl1 = p2l1 * ((x0+x1+x2+x3) + (x4+x5+x6+x7));
                    pa3 = cvt_f32x8_to_e2m1x8_u32(x0,x1,x2,x3,x4,x5,x6,x7);

                    l_hi += attn_quad_sum_f32(sh0 + sh1);
                    l_lo += attn_quad_sum_f32(sl0 + sl1);

                    uint32_t sbh0_hi = __shfl_xor_sync(0xffffffffu, sbh0, 2);
                    uint32_t sbh1_hi = __shfl_xor_sync(0xffffffffu, sbh1, 2);
                    uint32_t sbl0_hi = __shfl_xor_sync(0xffffffffu, sbl0, 2);
                    uint32_t sbl1_hi = __shfl_xor_sync(0xffffffffu, sbl1, 2);
                    uint32_t sf_h = sbh0 | (sbh0_hi << 8) | (sbh1 << 16) | (sbh1_hi << 24);
                    uint32_t sf_l = sbl0 | (sbl0_hi << 8) | (sbl1 << 16) | (sbl1_hi << 24);
                    sfp_reg = (t0 == 0) ? sf_h : sf_l;

                    uint32_t bh0 = nib_hi[0] | (nib_hi[1] << 4);
                    uint32_t bl0 = nib_lo[0] | (nib_lo[1] << 4);
                    uint32_t bh1 = nib_hi[2] | (nib_hi[3] << 4);
                    uint32_t bl1 = nib_lo[2] | (nib_lo[3] << 4);
                    ep_reg = transpose_4x4_bytes_quad(bh0 | (bl0 << 8) | (bh1 << 16) | (bl1 << 24), lt);
                }

                if (active) {
                    uint32_t sfvt[4];
                    #pragma unroll
                    for (int g32 = 0; g32 < 4; ++g32)
                        sfvt[g32] = ptx_lds_u32(sfvt_stg_s + static_cast<uint32_t>(g32 * 32 * 4));
                    uint32_t vt_sp_stg_s = vt_sp_s + static_cast<uint32_t>(buf * SVT_STG);
                    ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], vt_sp_stg_s);
                    #pragma unroll
                    for (int dn = 0; dn < 16; ++dn) {
                        int cur = dn & 1, nxt = cur ^ 1;
                        if (dn + 1 < 16) {
                            ptx_ldmatrix_x4_saddr(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt],
                                                  vt_sp_stg_s + static_cast<uint32_t>((dn + 1) * 8 * 64));
                        }
                        uint32_t sfv_u = sfvt[dn >> 2];
                        if ((dn & 3) == 0)
                            omma_sf_sp_168128_bt<0,0,0,0>(o_acc[0][dn],o_acc[1][dn],o_acc[2][dn],o_acc[3][dn], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur],b_buf[2][cur],b_buf[3][cur], ep_reg, sfp_reg, sfv_u);
                        else if ((dn & 3) == 1)
                            omma_sf_sp_168128_bt<0,0,0,1>(o_acc[0][dn],o_acc[1][dn],o_acc[2][dn],o_acc[3][dn], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur],b_buf[2][cur],b_buf[3][cur], ep_reg, sfp_reg, sfv_u);
                        else if ((dn & 3) == 2)
                            omma_sf_sp_168128_bt<0,0,0,2>(o_acc[0][dn],o_acc[1][dn],o_acc[2][dn],o_acc[3][dn], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur],b_buf[2][cur],b_buf[3][cur], ep_reg, sfp_reg, sfv_u);
                        else
                            omma_sf_sp_168128_bt<0,0,0,3>(o_acc[0][dn],o_acc[1][dn],o_acc[2][dn],o_acc[3][dn], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur],b_buf[2][cur],b_buf[3][cur], ep_reg, sfp_reg, sfv_u);
                    }
                }

            __syncwarp();
            if (lane == 0) ptx_mbar_arrive_release_cta(sbase + OFF_MBAR + static_cast<uint32_t>(5 + buf) * 8u);
            if (++buf == N_STG) { buf = 0; c_par ^= 1; }
        }
    }

        // Epilogue: normalize O (cancelling 128x prescale!) & store BF16 + LSE_log2
        float inv_l_hi = (l_hi > 1e-20f) ? (attn_rcp_f32(l_hi) * ATTN_PRESCALE_INV) : 0.0f;
        float inv_l_lo = (l_lo > 1e-20f) ? (attn_rcp_f32(l_lo) * ATTN_PRESCALE_INV) : 0.0f;
        float lse_hi   = (l_hi > 1e-20f) ? (m_hi + attn_lg2_f32(l_hi)) : -1e30f;
        float lse_lo   = (l_lo > 1e-20f) ? (m_lo + attn_lg2_f32(l_lo)) : -1e30f;

        if (r_hi < T) {
            __nv_bfloat16* dst = O_out + ((int64_t)r_hi * H_q + hq) * D_v;
            if (D_v == 128) {
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    *reinterpret_cast<uint32_t*>(dst + dn * 8 + lt * 2) = f32x2_to_bf16x2(o_acc[0][dn] * inv_l_hi, o_acc[1][dn] * inv_l_hi);
                }
            } else {
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    int col = dn * 8 + lt * 2;
                    if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[0][dn] * inv_l_hi, o_acc[1][dn] * inv_l_hi);
                    else if (col < D_v)     dst[col] = __float2bfloat16(o_acc[0][dn] * inv_l_hi);
                }
            }
            if (lt == 0) LSE_log2[(int64_t)r_hi * H_q + hq] = lse_hi;
        }
        if (r_lo < T) {
            __nv_bfloat16* dst = O_out + ((int64_t)r_lo * H_q + hq) * D_v;
            if (D_v == 128) {
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    *reinterpret_cast<uint32_t*>(dst + dn * 8 + lt * 2) = f32x2_to_bf16x2(o_acc[2][dn] * inv_l_lo, o_acc[3][dn] * inv_l_lo);
                }
            } else {
                #pragma unroll
                for (int dn = 0; dn < 16; ++dn) {
                    int col = dn * 8 + lt * 2;
                    if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[2][dn] * inv_l_lo, o_acc[3][dn] * inv_l_lo);
                    else if (col < D_v)     dst[col] = __float2bfloat16(o_acc[2][dn] * inv_l_lo);
                }
            }
            if (lt == 0) LSE_log2[(int64_t)r_lo * H_q + hq] = lse_lo;
        }
    }
}

extern "C" __global__ __launch_bounds__(384, 1) void mt_attn_nvfp4_sp_fwd_d128(
    const uint8_t* q, const uint8_t* sfq, const uint8_t* k, const uint8_t* sfk,
    const uint8_t* vt, const uint8_t* sfvt, const __nv_bfloat16* sink,
    const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse,
    int T, int Hq, int Hk, int Dv, int causal, int win, float scale, float cap
) { attn_nvfp4_sp_fwd_d128_impl(q,sfq,k,sfk,vt,sfvt,sink,ds,de,o,lse,T,Hq,Hk,Dv,causal,win,scale,cap); }
