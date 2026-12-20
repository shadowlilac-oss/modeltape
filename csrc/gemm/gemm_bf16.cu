// SM121A (Blackwell GB10) Persistent Warp-Specialized BF16 HMMA.16816.F32 GEMM Engine
//   OP_MODE 0 (NT): C[M,N] = A[M,K]   @ B[N,K]^T
//   OP_MODE 1 (NN): C[M,N] = A[M,K]   @ B[K,N]
//   OP_MODE 2 (TN): C[M,N] = A[K,M]^T @ B[K,N]
//   TILE_M in {128, 256}, TILE_N = 128, TILE_K = 32 (3 stages for 256, 4 for 128).
// Zero spills, <= 99 KB SMEM, 2D TMA / predicated general loader + 2-slot CLC Work Stealing.
#include "gemm_common.cuh"

template <int OP_MODE, int TILE_M, bool USE_TMA>
__device__ __forceinline__ void mt_gemm_hmma_pers_impl(
    const PtxTensorMap* tmap_a,
    const PtxTensorMap* tmap_b,
    const __nv_bfloat16* __restrict__ gA,
    const __nv_bfloat16* __restrict__ gB,
    __nv_bfloat16* __restrict__ gC,
    int M, int N, int K,
    int num_m_tiles, int num_n_tiles, int total_tiles,
    int swz_grp, int sweep_m, int accum_c
) {
    (void)total_tiles;
    ptx_pragma_mma_throughput();

    constexpr int TILE_N    = 128;
    constexpr int TILE_K    = 32;
    constexpr int AB_STAGES = (TILE_M == 256) ? 3 : 4;
    constexpr int NUM_WM    = (TILE_M / 4) / 16;
    constexpr int WARP_M_ST = TILE_M / 4;
    constexpr int A_STG_B   = TILE_M * TILE_K * 2;
    constexpr int B_STG_B   = TILE_N * TILE_K * 2;
    constexpr int SC_BYTES  = 8192;
    constexpr bool A_TRANS  = (OP_MODE == 2);
    constexpr bool B_TRANS  = (OP_MODE != 0);

    extern __shared__ __align__(1024) uint8_t smem_raw[];
    uint32_t sbase = ptx_smem_u32(smem_raw);
    uint32_t a_sbase  = sbase;
    uint32_t b_sbase  = a_sbase + AB_STAGES * A_STG_B;
    uint32_t sc_sbase = b_sbase + AB_STAGES * B_STG_B;
    uint32_t meta_off = (sc_sbase + SC_BYTES + 127u) & ~127u;

    uint32_t full_mbar_base  = meta_off;
    uint32_t empty_mbar_base = full_mbar_base + AB_STAGES * 8u;
    uint32_t clc_mbar_base   = empty_mbar_base + AB_STAGES * 8u;
    uint32_t clc_tile_mbar_b = clc_mbar_base + 16u;
    uint32_t clc_done_mbar_b = clc_tile_mbar_b + 16u;
    uint32_t clc_resp_base   = (clc_done_mbar_b + 16u + 15u) & ~15u;
    uint32_t clc_tid_sbase   = clc_resp_base + 32u;
    int* clc_tile_id_ptr = reinterpret_cast<int*>(smem_raw + (clc_tid_sbase - sbase));

    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int num_k_tiles = (K + TILE_K - 1) / TILE_K;

    if (tid == 0) {
        gemm_clc_init_mbars<AB_STAGES>(
            full_mbar_base, empty_mbar_base,
            clc_mbar_base, clc_tile_mbar_b, clc_done_mbar_b,
            USE_TMA ? 1u : 4u, USE_TMA ? 8u : 11u
        );
    }
    __syncthreads();

    if (wid >= 8) {
        if constexpr (USE_TMA) ptx_setmaxnreg_dec<24>();
        else ptx_setmaxnreg_dec<40>();
        int pw = wid - 8;
        if (USE_TMA && pw > 0) return;

        uint64_t pol_last = ptx_createpolicy_l2_evict_last();
        int p_idx = 0, p_par = 0, p_cnt = 0;
        int tile_id = static_cast<int>(blockIdx.x);
        int seq = 0;
        uint32_t clc_par0 = 0u, clc_par1 = 0u, done_par0 = 0u, done_par1 = 0u;

        if (pw == 0) {
            if (ptx_elect_sync()) {
                gemm_clc_producer_start(clc_mbar_base, clc_tile_mbar_b, clc_resp_base, clc_tile_id_ptr, tile_id);
            }
            ptx_bar_warp_sync();
        } else {
            tile_id = gemm_clc_consumer_next(clc_tile_mbar_b, clc_done_mbar_b, clc_tile_id_ptr, seq);
        }
        ptx_pdl_wait();

        while (tile_id >= 0) {
            int m_tile, n_tile;
            ptx_serpentine_tile_2d(tile_id, num_m_tiles, num_n_tiles, swz_grp, sweep_m, m_tile, n_tile);

            for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
                uint32_t bar = full_mbar_base + static_cast<uint32_t>(p_idx) * 8u;
                if constexpr (USE_TMA) {
                    if (ptx_elect_sync()) {
                        if (p_cnt >= AB_STAGES) {
                            ptx_mbar_wait_parity_acquire_cta(
                                empty_mbar_base + static_cast<uint32_t>(p_idx) * 8u,
                                static_cast<uint32_t>(p_par ^ 1)
                            );
                        }
                        ptx_mbar_arrive_expect_tx_release_cta(bar, static_cast<uint32_t>(A_STG_B + B_STG_B));
                        uint32_t sa = a_sbase + p_idx * A_STG_B;
                        uint32_t sb = b_sbase + p_idx * B_STG_B;
                        if constexpr (!A_TRANS) {
                            ptx_tma_load_2d_hint(sa, tmap_a, k_tile * 64, m_tile * TILE_M, bar, pol_last);
                        } else {
                            #pragma unroll
                            for (int s = 0; s < TILE_M / 64; ++s) {
                                ptx_tma_load_2d_hint(sa + s * 4096u, tmap_a, (m_tile * TILE_M + s * 64) * 2, k_tile * 32, bar, pol_last);
                            }
                        }
                        if constexpr (!B_TRANS) {
                            ptx_tma_load_2d_hint(sb, tmap_b, k_tile * 64, n_tile * TILE_N, bar, pol_last);
                        } else {
                            ptx_tma_load_2d_hint(sb,         tmap_b, (n_tile * 128) * 2,      k_tile * 32, bar, pol_last);
                            ptx_tma_load_2d_hint(sb + 4096u, tmap_b, (n_tile * 128 + 64) * 2, k_tile * 32, bar, pol_last);
                        }
                    }
                    ptx_bar_warp_sync();
                } else {
                    if (p_cnt >= AB_STAGES) {
                        if (ptx_elect_sync()) {
                            ptx_mbar_wait_parity_acquire_cta(
                                empty_mbar_base + static_cast<uint32_t>(p_idx) * 8u,
                                static_cast<uint32_t>(p_par ^ 1)
                            );
                        }
                        ptx_bar_warp_sync();
                    }
                    int ptid = pw * 32 + lane;
                    uint32_t sa = a_sbase + p_idx * A_STG_B;
                    uint32_t sb = b_sbase + p_idx * B_STG_B;
                    int k0 = k_tile * 32;
                    for (int idx = ptid; idx < TILE_M * 32; idx += 128) {
                        int r = idx >> 5, c = idx & 31;
                        int gm = m_tile * TILE_M + r, gk = k0 + c;
                        uint16_t v = 0u;
                        if (gm < M && gk < K) {
                            v = __bfloat16_as_ushort(A_TRANS ? gA[static_cast<int64_t>(gk) * M + gm] : gA[static_cast<int64_t>(gm) * K + gk]);
                        }
                        if constexpr (!A_TRANS) {
                            *reinterpret_cast<uint16_t*>(smem_raw + (sa - sbase) + swz_k64_byte_off(r, c * 2)) = v;
                        } else {
                            int slab = r >> 6, rl = r & 63;
                            *reinterpret_cast<uint16_t*>(smem_raw + (sa - sbase) + slab * 4096u + swz_k128_byte_off(c, rl * 2)) = v;
                        }
                    }
                    for (int idx = ptid; idx < 128 * 32; idx += 128) {
                        int r = idx >> 5, c = idx & 31;
                        int gn = n_tile * 128 + r, gk = k0 + c;
                        uint16_t v = 0u;
                        if (gn < N && gk < K) {
                            v = __bfloat16_as_ushort(B_TRANS ? gB[static_cast<int64_t>(gk) * N + gn] : gB[static_cast<int64_t>(gn) * K + gk]);
                        }
                        if constexpr (!B_TRANS) {
                            *reinterpret_cast<uint16_t*>(smem_raw + (sb - sbase) + swz_k64_byte_off(r, c * 2)) = v;
                        } else {
                            int slab = r >> 6, rl = r & 63;
                            *reinterpret_cast<uint16_t*>(smem_raw + (sb - sbase) + slab * 4096u + swz_k128_byte_off(c, rl * 2)) = v;
                        }
                    }
                    ptx_bar_warp_sync();
                    if (ptx_elect_sync()) ptx_mbar_arrive_release_cta(bar);
                }

                ++p_cnt;
                ++p_idx;
                if (p_idx == AB_STAGES) { p_idx = 0; p_par ^= 1; }
            }

            if (pw == 0) {
                tile_id = gemm_clc_producer_next(
                    clc_mbar_base, clc_tile_mbar_b, clc_done_mbar_b, clc_resp_base,
                    clc_tile_id_ptr, lane, seq, clc_par0, clc_par1, done_par0, done_par1
                );
            } else {
                tile_id = gemm_clc_consumer_next(clc_tile_mbar_b, clc_done_mbar_b, clc_tile_id_ptr, seq);
            }
        }
        ptx_pdl_launch_dependents();
        return;
    }

    // --- HMMA Consumer Warps 0..7 ---
    if constexpr (USE_TMA) ptx_setmaxnreg_inc<240>();
    else ptx_setmaxnreg_inc<232>();

    int warp_m = wid >> 1;
    int warp_n = wid & 1;
    int g_lane = lane >> 2;
    int t_lane = lane & 3;
    int rm0 = warp_m * WARP_M_ST;
    int cn0 = warp_n * 64;

    uint32_t a_base = 0u, b_base = 0u;
    int a_mat = lane >> 3, a_rin = lane & 7;
    if constexpr (!A_TRANS) {
        a_base = a_sbase + swz_k64_byte_off(rm0 + (lane & 15), ((lane >> 4) & 1) * 16);
    }
    if constexpr (!B_TRANS) {
        b_base = b_sbase + swz_k64_byte_off(cn0 + (lane & 7), ((lane >> 3) & 1) * 16);
    }

    uint64_t pol_first = ptx_createpolicy_l2_evict_first();

    int c_idx = 0;
    uint32_t c_par = 0u;
    int c_seq = 0;
    int tile_idx = gemm_clc_consumer_next(clc_tile_mbar_b, clc_done_mbar_b, clc_tile_id_ptr, c_seq);
    ptx_pdl_wait();

    float acc[NUM_WM][8][4];
    uint32_t a_frg[NUM_WM][4];
    uint32_t b_buf[2][2];

    while (tile_idx >= 0) {
        int m_t, n_t;
        ptx_serpentine_tile_2d(tile_idx, num_m_tiles, num_n_tiles, swz_grp, sweep_m, m_t, n_t);

        #pragma unroll
        for (int wm = 0; wm < NUM_WM; ++wm)
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn)
                acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;

        for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
            ptx_mbar_wait_parity_acquire_cta(full_mbar_base + static_cast<uint32_t>(c_idx) * 8u, c_par);
            uint32_t u_a = ptx_smem_epoch_u32(static_cast<uint32_t>(c_idx * A_STG_B));
            uint32_t u_b = ptx_smem_epoch_u32(static_cast<uint32_t>(c_idx * B_STG_B));

            ptx_static_for<2>([&](auto kb_c) {
                constexpr int kb = kb_c.value;
                #pragma unroll
                for (int wm = 0; wm < NUM_WM; ++wm) {
                    if constexpr (!A_TRANS) {
                        uint32_t a_kb = ((kb == 0) ? a_base : (a_base ^ 32u)) + u_a;
                        ptx_ldmatrix_x4_saddr(a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3], a_kb + wm * 1024u);
                    } else {
                        int m_abs = rm0 + wm * 16 + (a_mat & 1) * 8;
                        int slab = m_abs >> 6;
                        int ml   = m_abs & 63;
                        int k_row = kb * 16 + (a_mat >> 1) * 8 + a_rin;
                        uint32_t addr = a_sbase + u_a + static_cast<uint32_t>(slab * 4096) + swz_k128_byte_off(k_row, ml * 2);
                        ptx_ldmatrix_x4_trans_saddr(a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3], addr);
                    }
                }

                if constexpr (!B_TRANS) {
                    uint32_t b_kb = ((kb == 0) ? b_base : (b_base ^ 32u)) + u_b;
                    ptx_ldmatrix_x2_saddr(b_buf[0][0], b_buf[0][1], b_kb);
                } else {
                    int b_mat = (lane >> 3) & 1;
                    int k_row = kb * 16 + b_mat * 8 + a_rin;
                    uint32_t addr = b_sbase + u_b + static_cast<uint32_t>(warp_n * 4096) + swz_k128_byte_off(k_row, 0);
                    ptx_ldmatrix_x2_trans_saddr(b_buf[0][0], b_buf[0][1], addr);
                }

                ptx_static_for<8>([&](auto wn_c) {
                    constexpr int wn = wn_c.value;
                    constexpr int cur = wn & 1;
                    constexpr int nxt = cur ^ 1;
                    if constexpr (wn + 1 < 8) {
                        if constexpr (!B_TRANS) {
                            uint32_t b_kb = ((kb == 0) ? b_base : (b_base ^ 32u)) + u_b;
                            ptx_ldmatrix_x2_saddr(b_buf[nxt][0], b_buf[nxt][1], b_kb + (wn + 1) * 512u);
                        } else {
                            int b_mat = (lane >> 3) & 1;
                            int k_row = kb * 16 + b_mat * 8 + a_rin;
                            uint32_t addr = b_sbase + u_b + static_cast<uint32_t>(warp_n * 4096) + swz_k128_byte_off(k_row, (wn + 1) * 16);
                            ptx_ldmatrix_x2_trans_saddr(b_buf[nxt][0], b_buf[nxt][1], addr);
                        }
                    }
                    ptx_static_for<NUM_WM>([&](auto wm_c) {
                        constexpr int wm = wm_c.value;
                        mma_m16n8k16_bf16(
                            acc[wm][wn][0], acc[wm][wn][1], acc[wm][wn][2], acc[wm][wn][3],
                            a_frg[wm][0], a_frg[wm][1], a_frg[wm][2], a_frg[wm][3],
                            b_buf[cur][0], b_buf[cur][1]
                        );
                        if constexpr (kb == 1 && wn == 7 && wm == 0) {
                            ptx_bar_warp_sync();
                            if (ptx_elect_sync()) {
                                ptx_mbar_arrive_release_cta(empty_mbar_base + static_cast<uint32_t>(c_idx) * 8u);
                            }
                            ++c_idx;
                            if (c_idx == AB_STAGES) { c_idx = 0; c_par ^= 1u; }
                        }
                    });
                });
            });
        }

        gemm_epilogue_stg_bf16<NUM_WM, false>(
            acc, 1.0f, sc_sbase + static_cast<uint32_t>(wid * 1024),
            gC, M, N, m_t * TILE_M + rm0, n_t * TILE_N + cn0,
            g_lane, t_lane, lane, pol_first, accum_c
        );

        tile_idx = gemm_clc_consumer_next(clc_tile_mbar_b, clc_done_mbar_b, clc_tile_id_ptr, c_seq);
    }
    ptx_pdl_launch_dependents();
}

#define DEFINE_HMMA_GEMM(NAME, OP_MODE, TM, USE_TMA) \
extern "C" __global__ __launch_bounds__(384, 1) void NAME( \
    const __grid_constant__ PtxTensorMap tmap_a, \
    const __grid_constant__ PtxTensorMap tmap_b, \
    const __nv_bfloat16* __restrict__ gA, \
    const __nv_bfloat16* __restrict__ gB, \
    __nv_bfloat16* __restrict__ gC, \
    int M, int N, int K, \
    int num_m_tiles, int num_n_tiles, int total_tiles, \
    int swz_grp, int sweep_m, int accum_c \
) { \
    mt_gemm_hmma_pers_impl<OP_MODE, TM, USE_TMA>( \
        &tmap_a, &tmap_b, gA, gB, gC, M, N, K, num_m_tiles, num_n_tiles, total_tiles, swz_grp, sweep_m, accum_c); \
}

DEFINE_HMMA_GEMM(mt_gemm_nt_bf16_256_tma, 0, 256, true)
DEFINE_HMMA_GEMM(mt_gemm_nt_bf16_128_tma, 0, 128, true)
DEFINE_HMMA_GEMM(mt_gemm_nt_bf16_128_gen, 0, 128, false)
DEFINE_HMMA_GEMM(mt_gemm_nn_bf16_256_tma, 1, 256, true)
DEFINE_HMMA_GEMM(mt_gemm_nn_bf16_128_tma, 1, 128, true)
DEFINE_HMMA_GEMM(mt_gemm_nn_bf16_128_gen, 1, 128, false)
DEFINE_HMMA_GEMM(mt_gemm_tn_bf16_256_tma, 2, 256, true)
DEFINE_HMMA_GEMM(mt_gemm_tn_bf16_128_tma, 2, 128, true)
DEFINE_HMMA_GEMM(mt_gemm_tn_bf16_128_gen, 2, 128, false)
