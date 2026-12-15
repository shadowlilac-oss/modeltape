#pragma once
// Shared SM121A (Blackwell GB10) MoE SMEM layout, OMMA.SF K-loop, 2-slot CLC scheduler,
// 4-warp coalesced gather producer, GLU math, and NVFP4 quant wrappers.
// All raw SM121A PTX instructions live strictly in csrc/common/*.cuh.

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_barrier.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_mma.cuh"
#include "common/ptx/ptx_prune.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/ptx/ptx_tma.cuh"
#include "common/reduce.cuh"
#include "common/swizzle.cuh"

// ----------------------------------------------------------------------------
// Runtime-SR Dense NVFP4 Quantizer Dispatchers (delegating to csrc/common/ptx_sr.cuh)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void moe_quant_16_e2m1(
    const float v[16], float inv_outer, bool use_sr, uint32_t seed, uint32_t k0, uint32_t k1,
    uint32_t& p0, uint32_t& p1, uint32_t& sf_u8
) {
    uint8_t sf_b;
    if (use_sr) ptx_quant_16_e2m1_dense<true>(v, inv_outer, seed, k0, k1, p0, p1, sf_b);
    else        ptx_quant_16_e2m1_dense<false>(v, inv_outer, seed, k0, k1, p0, p1, sf_b);
    sf_u8 = static_cast<uint32_t>(sf_b);
}

__device__ __forceinline__ void moe_quant_32_e2m1_dense(
    const float v[32], float inv_outer, bool use_sr, uint32_t seed, uint32_t k0, uint32_t k1,
    uint32_t& p0, uint32_t& p1, uint32_t& p2, uint32_t& p3, uint32_t& sf_u8
) {
    uint8_t sf_b;
    if (use_sr) ptx_quant_32_e2m1_dense<true>(v, inv_outer, seed, k0, k1, p0, p1, p2, p3, sf_b);
    else        ptx_quant_32_e2m1_dense<false>(v, inv_outer, seed, k0, k1, p0, p1, p2, p3, sf_b);
    sf_u8 = static_cast<uint32_t>(sf_b);
}

// ----------------------------------------------------------------------------
// GLU Activations (SwiGLU & GeGLU) in FP32 Registers
// ----------------------------------------------------------------------------

__device__ __forceinline__ float moe_eval_glu_fwd(float gate, float up, int is_gelu) {
    if (is_gelu) {
        return fast_gelu_f32(gate) * up;
    }
    float sig = ptx_rcp_f32(1.0f + fast_ex2_f32(gate * -LOG2E_F));
    return (gate * sig) * up;
}

__device__ __forceinline__ void moe_eval_glu_bwd(
    float dy, float gate, float up, int is_gelu,
    float& a_out, float& dg_out, float& du_out
) {
    if (is_gelu) {
        float gelu_g, d_gelu;
        fast_gelu_val_and_bwd_f32(gate, gelu_g, d_gelu);
        a_out = gelu_g * up;
        dg_out = dy * up * d_gelu;
        du_out = dy * gelu_g;
    } else {
        float sig = ptx_rcp_f32(1.0f + fast_ex2_f32(gate * -LOG2E_F));
        float silu_g = gate * sig;
        float d_silu = sig * (1.0f + gate * (1.0f - sig));
        a_out = silu_g * up;
        dg_out = dy * up * d_silu;
        du_out = dy * silu_g;
    }
}

// ----------------------------------------------------------------------------
// SMEM Layout, MBarrier Init & Consumer Offset Calculation
// ----------------------------------------------------------------------------

template <bool IS_SPARSE, int AB_STAGE, bool HAS_EPI_34K>
struct MoeSmemLayout {
    static constexpr uint32_t FULL_MBAR_OFF     = 0u;
    static constexpr uint32_t EMPTY_MBAR_OFF    = 64u;
    static constexpr uint32_t CLC_RESP_OFF      = 128u;
    static constexpr uint32_t CLC_MBAR_OFF      = 160u;
    static constexpr uint32_t CLC_TILE_MBAR_OFF = 176u;
    static constexpr uint32_t CLC_DONE_MBAR_OFF = 192u;
    static constexpr uint32_t CLC_TILE_ID_OFF   = 208u;

    static constexpr uint32_t A_STG_B  = 128u * 64u;
    static constexpr uint32_t B_K_B    = IS_SPARSE ? 128u : 64u;
    static constexpr uint32_t B_STG_B  = 128u * B_K_B;
    static constexpr uint32_t SF_STG_B = 1024u;
    static constexpr uint32_t E_STG_B  = IS_SPARSE ? 2048u : 0u;

    static constexpr uint32_t SA_OFF   = 1024u;
    static constexpr uint32_t SB_OFF   = SA_OFF + AB_STAGE * A_STG_B;
    static constexpr uint32_t SSFA_OFF = SB_OFF + AB_STAGE * B_STG_B;
    static constexpr uint32_t SSFB_OFF = SSFA_OFF + AB_STAGE * SF_STG_B;
    static constexpr uint32_t SE_OFF   = SSFB_OFF + AB_STAGE * SF_STG_B;
    static constexpr uint32_t SC_OFF   = SE_OFF + AB_STAGE * E_STG_B;
    static constexpr uint32_t TOTAL_BYTES = SC_OFF + (HAS_EPI_34K ? (128u * 136u * 2u) : 8192u);
};

template <bool IS_SPARSE, int AB_STAGE, bool HAS_EPI_34K>
__device__ __forceinline__ void moe_init_cta_mbars(
    uint32_t sb, uint32_t full_cnt, uint32_t clcd_cnt
) {
    using L = MoeSmemLayout<IS_SPARSE, AB_STAGE, HAS_EPI_34K>;
    #pragma unroll
    for (int st = 0; st < AB_STAGE; ++st) {
        ptx_mbar_init(sb + L::FULL_MBAR_OFF + static_cast<uint32_t>(st * 8), full_cnt);
        ptx_mbar_init(sb + L::EMPTY_MBAR_OFF + static_cast<uint32_t>(st * 8), 256u);
    }
    ptx_mbar_init(sb + L::CLC_MBAR_OFF, 1u);
    ptx_mbar_init(sb + L::CLC_MBAR_OFF + 8u, 1u);
    ptx_mbar_init(sb + L::CLC_TILE_MBAR_OFF, 1u);
    ptx_mbar_init(sb + L::CLC_TILE_MBAR_OFF + 8u, 1u);
    ptx_mbar_init(sb + L::CLC_DONE_MBAR_OFF, clcd_cnt);
    ptx_mbar_init(sb + L::CLC_DONE_MBAR_OFF + 8u, clcd_cnt);
}

template <bool IS_SPARSE, int AB_STAGE, bool HAS_EPI_34K>
__device__ __forceinline__ void moe_consumer_init_offs(
    int warp_idx, int lane_idx,
    uint32_t& a_off0, uint32_t& b_off0,
    uint32_t& sfa_off0, uint32_t& sfb_off0, uint32_t& e_off0
) {
    using L = MoeSmemLayout<IS_SPARSE, AB_STAGE, HAS_EPI_34K>;
    int rm0 = (warp_idx >> 1) * 32;
    int cn0 = (warp_idx & 1) * 64;
    int g_lane = lane_idx >> 2;
    int t_lane = lane_idx & 3;
    int t0 = lane_idx & 1;
    int t1 = (lane_idx >> 1) & 1;

    int alin0 = (rm0 + (lane_idx & 15)) * 64 + ((lane_idx >> 4) & 1) * 16;
    a_off0 = static_cast<uint32_t>(alin0 ^ ((alin0 & 0x180) >> 3));
    constexpr int B_SWZ = IS_SPARSE ? 0x380 : 0x180;
    int blin0 = (cn0 + (lane_idx & 7)) * static_cast<int>(L::B_K_B) + ((lane_idx >> 3) & (IS_SPARSE ? 3 : 1)) * 16;
    b_off0 = static_cast<uint32_t>(blin0 ^ ((blin0 & B_SWZ) >> 3));
    sfa_off0 = static_cast<uint32_t>((rm0 + t1 * 16 + g_lane + 8 * t0) * 8);
    sfb_off0 = static_cast<uint32_t>((cn0 + t_lane * 8 + g_lane) * 8);
    e_off0   = static_cast<uint32_t>(((rm0 + g_lane + 8 * t0) * 4 + t1) * 4);
}

// ----------------------------------------------------------------------------
// Reusable OMMA.SF K-Loop Step (Shared across Up-Proj, Down/dX, Bwd-dH, Wgrad)
// ----------------------------------------------------------------------------

template <bool IS_SPARSE, int AB_STAGE, bool HAS_EPI_34K>
__device__ __forceinline__ void moe_mma_k_step(
    uint32_t smem_base, uint32_t a_off0, uint32_t b_off0,
    uint32_t sfa_off0, uint32_t sfb_off0, uint32_t e_off0,
    int& c_idx, int& c_par,
    float (&acc)[4][2][8]
) {
    using L = MoeSmemLayout<IS_SPARSE, AB_STAGE, HAS_EPI_34K>;
    ptx_mbar_wait_parity(smem_base + L::FULL_MBAR_OFF + static_cast<uint32_t>(c_idx) * 8u, static_cast<uint32_t>(c_par));
    uint32_t stg   = ptx_smem_epoch_u32(static_cast<uint32_t>(c_idx));
    uint32_t u_a   = smem_base + L::SA_OFF   + stg * L::A_STG_B;
    uint32_t u_b   = smem_base + L::SB_OFF   + stg * L::B_STG_B;
    uint32_t u_sfa = smem_base + L::SSFA_OFF + stg * L::SF_STG_B;
    uint32_t u_sfb = smem_base + L::SSFB_OFF + stg * L::SF_STG_B;
    uint32_t u_e   = smem_base + L::SE_OFF   + stg * L::E_STG_B;

    constexpr uint32_t B_KB_XOR = L::B_K_B >> 1;
    uint32_t a_frg[4][2];
    uint32_t b_buf[IS_SPARSE ? 4 : 2][2];
    uint32_t sfb_r[2];
    uint32_t e_r[2];

    ptx_static_for<2>([&](auto KB) {
        constexpr int kb = KB.value;
        uint32_t a_kb = u_a + ((kb == 0) ? a_off0 : (a_off0 ^ 32u));
        uint32_t b_kb = u_b + ((kb == 0) ? b_off0 : (b_off0 ^ B_KB_XOR));
        uint32_t sfa_v = ptx_lds_u32(u_sfa + sfa_off0 + static_cast<uint32_t>(kb * 4));
        sfb_r[0] = ptx_lds_u32(u_sfb + sfb_off0 + static_cast<uint32_t>(kb * 4));
        sfb_r[1] = ptx_lds_u32(u_sfb + sfb_off0 + static_cast<uint32_t>(kb * 4 + 256));

        ptx_static_for<2>([&](auto WM) {
            constexpr int wm = WM.value;
            ptx_ldmatrix_x4_saddr(
                a_frg[0][wm], a_frg[1][wm], a_frg[2][wm], a_frg[3][wm],
                a_kb + static_cast<uint32_t>(wm * 1024)
            );
            if constexpr (IS_SPARSE) {
                e_r[wm] = ptx_lds_u32(u_e + e_off0 + static_cast<uint32_t>(kb * 8 + wm * 256));
            }
        });

        if constexpr (!IS_SPARSE) {
            ptx_ldmatrix_x2_saddr(b_buf[0][0], b_buf[1][0], b_kb);
        } else {
            ptx_ldmatrix_x4_saddr(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], b_kb);
        }

        ptx_static_for<8>([&](auto WN) {
            constexpr int wn = WN.value;
            constexpr int cur = wn & 1;
            constexpr int nxt = cur ^ 1;
            if constexpr (wn + 1 < 8) {
                if constexpr (!IS_SPARSE) {
                    ptx_ldmatrix_x2_saddr(b_buf[0][nxt], b_buf[1][nxt], b_kb + static_cast<uint32_t>((wn + 1) * 512));
                } else {
                    ptx_ldmatrix_x4_saddr(
                        b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt],
                        b_kb + static_cast<uint32_t>((wn + 1) * 1024)
                    );
                }
            }
            uint32_t sfb_reg = sfb_r[wn >> 2];
            ptx_static_for<2>([&](auto WM) {
                constexpr int wm = WM.value;
                if constexpr (!IS_SPARSE) {
                    ptx_omma_sf_16864<0, wm, 0, wn & 3>(
                        acc[0][wm][wn], acc[1][wm][wn], acc[2][wm][wn], acc[3][wm][wn],
                        a_frg[0][wm], a_frg[1][wm], a_frg[2][wm], a_frg[3][wm],
                        b_buf[0][cur], b_buf[1][cur], sfa_v, sfb_reg
                    );
                } else {
                    ptx_omma_sf_sp_168128<0, wm, 0, wn & 3>(
                        acc[0][wm][wn], acc[1][wm][wn], acc[2][wm][wn], acc[3][wm][wn],
                        a_frg[0][wm], a_frg[1][wm], a_frg[2][wm], a_frg[3][wm],
                        b_buf[0][cur], b_buf[1][cur], b_buf[2][cur], b_buf[3][cur],
                        e_r[wm], sfa_v, sfb_reg
                    );
                }
                if constexpr (kb == 1 && wn == 7 && wm == 0) {
                    ptx_mbar_arrive(smem_base + L::EMPTY_MBAR_OFF + static_cast<uint32_t>(c_idx) * 8u);
                    c_idx++;
                    if (c_idx == AB_STAGE) { c_idx = 0; c_par ^= 1; }
                }
            });
        });
    });
}

// ----------------------------------------------------------------------------
// 2-Slot Pipelined CLC Work-Stealing Scheduler (Dynamic total_tiles-safe)
// ----------------------------------------------------------------------------

__device__ __forceinline__ int moe_clc_producer_next(
    uint32_t smem_base, uint32_t clc_resp_off, uint32_t clc_mbar_off,
    uint32_t clc_tile_mbar_off, uint32_t clc_done_mbar_off, uint32_t clc_tile_id_off,
    int lane_idx, int total_tiles, int& seq,
    int& clc_par_0, int& clc_par_1, int& done_par_0, int& done_par_1
) {
    int cur_slot = seq & 1;
    int next_slot = cur_slot ^ 1;
    int next_tid = -1;
    if (lane_idx == 0) {
        while (true) {
            if (next_slot == 1) {
                ptx_mbar_wait_parity(smem_base + clc_mbar_off + 8u, static_cast<uint32_t>(clc_par_1));
                clc_par_1 ^= 1;
            } else {
                ptx_mbar_wait_parity(smem_base + clc_mbar_off, static_cast<uint32_t>(clc_par_0));
                clc_par_0 ^= 1;
            }
            ptx_fence_proxy_async_cta();
            int32_t nid = 0;
            bool ok = ptx_clc_query_ctaid_x(smem_base + clc_resp_off + static_cast<uint32_t>(next_slot * 16), nid);
            if (!ok) {
                next_tid = -1;
                break;
            }
            if (nid < total_tiles) {
                next_tid = nid;
                break;
            }
            ptx_mbar_arrive_expect_tx(smem_base + clc_mbar_off + static_cast<uint32_t>(next_slot * 8), 16u);
            ptx_clc_try_cancel_selfcast(
                smem_base + clc_resp_off + static_cast<uint32_t>(next_slot * 16),
                smem_base + clc_mbar_off + static_cast<uint32_t>(next_slot * 8)
            );
        }
        if (seq > 0) {
            if (next_slot == 0) {
                ptx_mbar_wait_parity(smem_base + clc_done_mbar_off, static_cast<uint32_t>(done_par_0));
                done_par_0 ^= 1;
            } else {
                ptx_mbar_wait_parity(smem_base + clc_done_mbar_off + 8u, static_cast<uint32_t>(done_par_1));
                done_par_1 ^= 1;
            }
        }
        ptx_sts_u32(smem_base + clc_tile_id_off + static_cast<uint32_t>(next_slot * 4), static_cast<uint32_t>(next_tid));
        ptx_mbar_arrive(smem_base + clc_tile_mbar_off + static_cast<uint32_t>(next_slot * 8));
        if (next_tid >= 0) {
            ptx_mbar_arrive_expect_tx(smem_base + clc_mbar_off + static_cast<uint32_t>(cur_slot * 8), 16u);
            ptx_clc_try_cancel_selfcast(
                smem_base + clc_resp_off + static_cast<uint32_t>(cur_slot * 16),
                smem_base + clc_mbar_off + static_cast<uint32_t>(cur_slot * 8)
            );
        }
    }
    int tid_out = __shfl_sync(0xffffffffu, next_tid, 0);
    seq++;
    return tid_out;
}

__device__ __forceinline__ int moe_clc_follower_next(
    uint32_t smem_base, uint32_t clc_tile_mbar_off, uint32_t clc_done_mbar_off, uint32_t clc_tile_id_off,
    int& seq
) {
    int slot = seq & 1;
    int par = (seq >> 1) & 1;
    ptx_mbar_wait_parity(smem_base + clc_tile_mbar_off + static_cast<uint32_t>(slot * 8), static_cast<uint32_t>(par));
    int tid_out = static_cast<int>(ptx_lds_u32(smem_base + clc_tile_id_off + static_cast<uint32_t>(slot * 4)));
    ptx_mbar_arrive(smem_base + clc_done_mbar_off + static_cast<uint32_t>(slot * 8));
    seq++;
    return tid_out;
}

// ----------------------------------------------------------------------------
// Shared 4-Warp Coalesced K_SW64 Gather Producer (Up-Proj X & Bwd-dH dO)
// ----------------------------------------------------------------------------

template <bool IS_SPARSE, int AB_STAGE, bool HAS_EPI_34K>
__device__ __forceinline__ void moe_gather_producer_run(
    uint32_t smem_base,
    const uint8_t* __restrict__ a_fp4,
    const uint8_t* __restrict__ a_sfa,
    const uint32_t* __restrict__ a_e,
    const PtxTensorMap* tmap_b,
    const uint8_t* __restrict__ b_sfb,
    const int32_t* __restrict__ sorted_tok,
    const int32_t* __restrict__ tile_expert,
    const int32_t* __restrict__ tile_tok_start,
    const int32_t* __restrict__ tile_valid,
    int total_m_tiles, int num_n_tiles, int H_pad
) {
    using L = MoeSmemLayout<IS_SPARSE, AB_STAGE, HAS_EPI_34K>;
    ptx_setmaxnreg_dec<88>();
    int tidx = threadIdx.x;
    int pw = (tidx >> 5) - 8;
    int lane_idx = tidx & 31;
    int total_tiles = total_m_tiles * num_n_tiles;
    int num_k_tiles = H_pad >> (IS_SPARSE ? 8 : 7);
    uint64_t pol_last = ptx_createpolicy_l2_evict_last();
    constexpr uint32_t TOTAL_TX = L::B_STG_B + 1024u;
    int a_row_stride = H_pad >> (IS_SPARSE ? 2 : 1);
    int sfa_row_stride = H_pad >> (IS_SPARSE ? 5 : 4);
    int e_row_stride_u32 = H_pad >> 6;

    int v4_col = lane_idx & 3;
    int r_sub = lane_idx >> 2;
    int r_b0 = pw * 32 + r_sub;
    int r_b1 = r_b0 + 8;
    int r_b2 = r_b0 + 16;
    int r_b3 = r_b0 + 24;
    uint32_t sw0 = swz_k64_byte_off(r_b0, v4_col * 16);
    uint32_t sw1 = swz_k64_byte_off(r_b1, v4_col * 16);
    uint32_t sw2 = swz_k64_byte_off(r_b2, v4_col * 16);
    uint32_t sw3 = swz_k64_byte_off(r_b3, v4_col * 16);
    int r_me = pw * 32 + lane_idx;

    int p_idx = 0, p_par = 0, p_cnt = 0;
    int tile_id = static_cast<int>(blockIdx.x);
    int seq = 0, clc_p0 = 0, clc_p1 = 0, done_p0 = 0, done_p1 = 0;

    if (pw == 0) {
        if (tile_id >= total_tiles) tile_id = -1;
        if (lane_idx == 0) {
            ptx_sts_u32(smem_base + L::CLC_TILE_ID_OFF, static_cast<uint32_t>(tile_id));
            ptx_mbar_arrive(smem_base + L::CLC_TILE_MBAR_OFF);
            if (tile_id >= 0) {
                ptx_mbar_arrive_expect_tx(smem_base + L::CLC_MBAR_OFF + 8u, 16u);
                ptx_clc_try_cancel_selfcast(smem_base + L::CLC_RESP_OFF + 16u, smem_base + L::CLC_MBAR_OFF + 8u);
            }
        }
    } else {
        tile_id = moe_clc_follower_next(smem_base, L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF, seq);
    }

    while (tile_id >= 0) {
        int m_tile, n_tile;
        ptx_rasterize_tile_swz8(tile_id, total_m_tiles, num_n_tiles, m_tile, n_tile);
        int e = tile_expert[m_tile];
        int tok_start = tile_tok_start[m_tile];
        int valid_rows = tile_valid[m_tile];

        int t0 = (r_b0 < valid_rows) ? sorted_tok[tok_start + r_b0] : -1;
        int t1 = (r_b1 < valid_rows) ? sorted_tok[tok_start + r_b1] : -1;
        int t2 = (r_b2 < valid_rows) ? sorted_tok[tok_start + r_b2] : -1;
        int t3 = (r_b3 < valid_rows) ? sorted_tok[tok_start + r_b3] : -1;
        int t_me = (r_me < valid_rows) ? sorted_tok[tok_start + r_me] : -1;

        int b_row_tile = e * num_n_tiles + n_tile;
        for (int k_tile = 0; k_tile < num_k_tiles; ++k_tile) {
            if (p_cnt >= AB_STAGE) {
                if (lane_idx == 0) {
                    ptx_mbar_wait_parity(smem_base + L::EMPTY_MBAR_OFF + static_cast<uint32_t>(p_idx * 8), static_cast<uint32_t>(p_par ^ 1));
                }
                __syncwarp();
            }
            uint32_t bar_u32 = smem_base + L::FULL_MBAR_OFF + static_cast<uint32_t>(p_idx * 8);
            if (pw == 0 && lane_idx == 0) {
                ptx_mbar_arrive_expect_tx(bar_u32, TOTAL_TX);
                int64_t sfb_tile = static_cast<int64_t>(b_row_tile) * num_k_tiles + k_tile;
                ptx_cp_async_bulk_g2s_oob_hint(
                    smem_base + L::SSFB_OFF + static_cast<uint32_t>(p_idx * 1024),
                    b_sfb + sfb_tile * 1024, 1024u, bar_u32, pol_last
                );
                ptx_tma_load_2d_hint(
                    smem_base + L::SB_OFF + static_cast<uint32_t>(p_idx) * L::B_STG_B,
                    tmap_b, k_tile * static_cast<int>(L::B_K_B), b_row_tile * 128, bar_u32, pol_last
                );
            }

            int64_t kb_off = static_cast<int64_t>(k_tile) * 64 + v4_col * 16;
            uint32_t sa_stg = smem_base + L::SA_OFF + static_cast<uint32_t>(p_idx * 8192);
            auto load_store_row = [&](int t_row, uint32_t sw_off) {
                u32x4 a = {0u, 0u, 0u, 0u};
                if (t_row >= 0) a = ld_global_128(a_fp4 + static_cast<int64_t>(t_row) * a_row_stride + kb_off);
                ptx_sts_v4_u32(sa_stg + sw_off, a.x0, a.x1, a.x2, a.x3);
            };
            load_store_row(t0, sw0);
            load_store_row(t1, sw1);
            load_store_row(t2, sw2);
            load_store_row(t3, sw3);

            uint32_t sf0 = 0u, sf1 = 0u;
            if (t_me >= 0) ld_global_64(a_sfa + static_cast<int64_t>(t_me) * sfa_row_stride + k_tile * 8, sf0, sf1);
            ptx_sts_v2_u32(smem_base + L::SSFA_OFF + static_cast<uint32_t>(p_idx * 1024 + r_me * 8), sf0, sf1);

            if constexpr (IS_SPARSE) {
                u32x4 ev = {0x44444444u, 0x44444444u, 0x44444444u, 0x44444444u};
                if (t_me >= 0) ev = ld_global_128(a_e + static_cast<int64_t>(t_me) * e_row_stride_u32 + k_tile * 4);
                ptx_sts_v4_u32(smem_base + L::SE_OFF + static_cast<uint32_t>(p_idx * 2048 + r_me * 16), ev.x0, ev.x1, ev.x2, ev.x3);
            }
            ptx_mbar_arrive(bar_u32);

            p_cnt++;
            p_idx++;
            if (p_idx == AB_STAGE) { p_idx = 0; p_par ^= 1; }
        }

        if (pw == 0) {
            tile_id = moe_clc_producer_next(
                smem_base, L::CLC_RESP_OFF, L::CLC_MBAR_OFF,
                L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF,
                lane_idx, total_tiles, seq, clc_p0, clc_p1, done_p0, done_p1
            );
        } else {
            tile_id = moe_clc_follower_next(smem_base, L::CLC_TILE_MBAR_OFF, L::CLC_DONE_MBAR_OFF, L::CLC_TILE_ID_OFF, seq);
        }
    }
}
