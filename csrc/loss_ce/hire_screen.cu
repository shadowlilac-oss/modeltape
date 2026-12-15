// SM121A (Blackwell GB10) HiRE Stage-1: Pilot LSE + 4:8-SP/Dense NVFP4 Quant + Fused OMMA.SF.SP ColMass Screen.
// Zero duplicated PTX: reuses csrc/common/{ptx_mem,ptx_math,ptx_quant,ptx_mma,ptx_barrier,ptx_prune,reduce,swizzle}.cuh.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "common/ptx/ptx_barrier.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_mma.cuh"
#include "common/ptx/ptx_prune.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"
#include "common/swizzle.cuh"
#include "loss_ce/hire_feistel.cuh"

// Generate n_pilot distinct random vocab IDs on GPU (0 CPU sync)
extern "C" __global__ void mt_hire_gen_pilot_idx(
    int32_t* __restrict__ pilot_idx,
    const uint32_t* __restrict__ step_rng,
    int n_pilot, int V, uint32_t half_bits, uint32_t half_mask
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_pilot) return;
    uint32_t seed = step_rng[0] * 0x9e3779b1u + 0x13579bdfu;
    pilot_idx[i] = (int32_t)mt_feistel_perm((uint32_t)i, (uint32_t)V, half_bits, half_mask, seed);
}

// Compute pilot LSE estimate [T_tile] from pilot logits [T_tile, n_pilot] via 256-bit streaming
extern "C" __global__ void mt_hire_pilot_lse_kernel(
    const __nv_bfloat16* __restrict__ pilot_logits,
    float* __restrict__ lse_est,
    int T_tile, int n_pilot, float softcap, float log_pilot_scale
) {
    int t = blockIdx.x;
    if (t >= T_tile) return;
    int tid = threadIdx.x, bdim = blockDim.x;
    int wid = tid >> 5, lane = tid & 31, nw = bdim >> 5;
    const __nv_bfloat16* row = pilot_logits + (int64_t)t * n_pilot;
    bool has_cap = (softcap > 0.0f);
    float inv_cap = has_cap ? ptx_rcp_f32(softcap) : 0.0f;

    __shared__ float s_wm[8], s_wd[8];
    float loc_m = -1e30f, loc_d = 0.0f;
    int n_blk = n_pilot >> 4;
    int rem_start = n_blk << 4;
    if (((uintptr_t)row & 31u) == 0u) {
        for (int blk = tid; blk < n_blk; blk += bdim) {
            float v[16];
            ptx_load_bf16x16(row + blk * 16, v);
            float bm = -1e30f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float z = has_cap ? (softcap * fast_tanh_f32(v[i] * inv_cap)) : v[i];
                v[i] = z;
                bm = fmaxf(bm, z);
            }
            float nm = fmaxf(loc_m, bm);
            float bd = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) bd += fast_ex2_f32((v[i] - nm) * LOG2E_F);
            loc_d = (loc_d > 0.0f) ? __fmaf_rn(loc_d, fast_ex2_f32((loc_m - nm) * LOG2E_F), bd) : bd;
            loc_m = nm;
        }
    } else {
        for (int j = tid; j < rem_start; j += bdim) {
            float fv = __bfloat162float(row[j]);
            float z = has_cap ? (softcap * fast_tanh_f32(fv * inv_cap)) : fv;
            float nm = fmaxf(loc_m, z);
            loc_d = (loc_d > 0.0f)
                ? __fmaf_rn(loc_d, fast_ex2_f32((loc_m - nm) * LOG2E_F), fast_ex2_f32((z - nm) * LOG2E_F))
                : 1.0f;
            loc_m = nm;
        }
    }
    for (int j = rem_start + tid; j < n_pilot; j += bdim) {
        float fv = __bfloat162float(row[j]);
        float z = has_cap ? (softcap * fast_tanh_f32(fv * inv_cap)) : fv;
        float nm = fmaxf(loc_m, z);
        loc_d = (loc_d > 0.0f)
            ? __fmaf_rn(loc_d, fast_ex2_f32((loc_m - nm) * LOG2E_F), fast_ex2_f32((z - nm) * LOG2E_F))
            : 1.0f;
        loc_m = nm;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float om = __shfl_xor_sync(0xffffffffu, loc_m, off);
        float od = __shfl_xor_sync(0xffffffffu, loc_d, off);
        float nm = fmaxf(loc_m, om);
        float s1 = (loc_d > 0.0f) ? (loc_d * fast_ex2_f32((loc_m - nm) * LOG2E_F)) : 0.0f;
        float s2 = (od > 0.0f)    ? (od    * fast_ex2_f32((om    - nm) * LOG2E_F)) : 0.0f;
        loc_m = nm; loc_d = s1 + s2;
    }
    if (lane == 0) { s_wm[wid] = loc_m; s_wd[wid] = loc_d; }
    __syncthreads();
    if (tid == 0) {
        float m = -1e30f;
        for (int w = 0; w < nw; ++w) m = fmaxf(m, s_wm[w]);
        float d = 0.0f;
        for (int w = 0; w < nw; ++w) if (s_wd[w] > 0.0f) d += s_wd[w] * fast_ex2_f32((s_wm[w] - m) * LOG2E_F);
        lse_est[t] = m + ptx_lg2_f32(fmaxf(d, 1e-30f)) * LN2_F + log_pilot_scale;
    }
}

// Kernel H1: 1-Pass 256-bit BF16 [M, K] -> 4:8-Sparse NVFP4 (zero-pads arbitrary K -> K_pad % 128 == 0)
extern "C" __global__ void mt_hire_quant_prune_48_nvfp4(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_a,
    uint8_t* __restrict__ dst_sfa,
    uint32_t* __restrict__ dst_meta,
    int M, int K, int K_pad
) {
    int n_blk64 = K_pad >> 6;
    int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)M * n_blk64;
    if (bi >= total) return;

    int row = (int)(bi / n_blk64);
    int b64 = (int)(bi - (int64_t)row * n_blk64);
    int c0 = b64 << 6;
    const __nv_bfloat16* row_ptr = src + (int64_t)row * K;

    uint32_t meta_u32 = 0u;
    uint64_t pack64[2];
    uint16_t sc_pair = 0u;

    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float x[32];
        int hc = c0 + (h << 5);
        if (hc + 32 <= K) {
            ptx_load_bf16x16(row_ptr + hc, x);
            ptx_load_bf16x16(row_ptr + hc + 16, x + 16);
        } else {
            #pragma unroll
            for (int i = 0; i < 32; ++i) x[i] = (hc + i < K) ? __bfloat162float(row_ptr[hc + i]) : 0.0f;
        }

        float kept[16];
        float amax = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            uint32_t nib = ptx_prune_48_pairs_l2(x + g * 8, kept + g * 4);
            meta_u32 |= (nib << (4 * (h * 4 + g)));
            amax = fmaxf(amax, fast_amax4_f32(kept[4*g], kept[4*g + 1], kept[4*g + 2], kept[4*g + 3]));
        }

        float inv_sf = 0.0f;
        uint8_t sc = encode_ue4m3(amax * ptx_rcp_f32(6.0f), inv_sf);
        sc_pair |= (static_cast<uint16_t>(sc) << (8 * h));

        uint64_t pk = 0ull;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t b = quant_f32x2_to_e2m1x2(kept[2*i] * inv_sf, kept[2*i + 1] * inv_sf);
            pk |= (static_cast<uint64_t>(b) << (8 * i));
        }
        pack64[h] = pk;
    }

    u32x4 out128 = {
        static_cast<uint32_t>(pack64[0] & 0xffffffffull), static_cast<uint32_t>(pack64[0] >> 32),
        static_cast<uint32_t>(pack64[1] & 0xffffffffull), static_cast<uint32_t>(pack64[1] >> 32)
    };
    st_global_128_ef(dst_a + bi * 16, out128);
    reinterpret_cast<uint16_t*>(dst_sfa)[bi] = sc_pair;
    dst_meta[bi] = meta_u32;
}

// Kernel H2: 1-Pass 256-bit BF16 [N, K] -> Dense NVFP4 blk-32 (zero-pads arbitrary K -> K_pad % 128 == 0)
extern "C" __global__ void mt_hire_quant_dense_nvfp4_blk32(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ dst_b,
    uint8_t* __restrict__ dst_sfb,
    int N, int K, int K_pad
) {
    int n_blk32 = K_pad >> 5;
    int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * n_blk32;
    if (bi >= total) return;

    int row = (int)(bi / n_blk32);
    int b32 = (int)(bi - (int64_t)row * n_blk32);
    int c0 = b32 << 5;
    const __nv_bfloat16* row_ptr = src + (int64_t)row * K;

    float v[32];
    if (c0 + 32 <= K) {
        ptx_load_bf16x16(row_ptr + c0, v);
        ptx_load_bf16x16(row_ptr + c0 + 16, v + 16);
    } else {
        #pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = (c0 + i < K) ? __bfloat162float(row_ptr[c0 + i]) : 0.0f;
    }

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float inv_sf = 0.0f;
    dst_sfb[bi] = encode_ue4m3(amax * ptx_rcp_f32(6.0f), inv_sf);

    uint64_t pk0 = 0ull, pk1 = 0ull;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        pk0 |= (static_cast<uint64_t>(quant_f32x2_to_e2m1x2(v[2*i] * inv_sf, v[2*i+1] * inv_sf)) << (8 * i));
        pk1 |= (static_cast<uint64_t>(quant_f32x2_to_e2m1x2(v[16 + 2*i] * inv_sf, v[16 + 2*i+1] * inv_sf)) << (8 * i));
    }
    u32x4 out128 = {
        static_cast<uint32_t>(pk0 & 0xffffffffull), static_cast<uint32_t>(pk0 >> 32),
        static_cast<uint32_t>(pk1 & 0xffffffffull), static_cast<uint32_t>(pk1 >> 32)
    };
    st_global_128_ef(dst_b + bi * 16, out128);
}

template <int TID_B>
__device__ __forceinline__ void hire_omma_4m_step(
    float acc[4][8][4], int wn,
    const uint32_t a0[4], const uint32_t a1[4], const uint32_t a2[4], const uint32_t a3[4],
    uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3,
    const uint32_t e_reg[4], uint32_t sfa_r0, uint32_t sfa_r1, uint32_t sfb_c
) {
    ptx_omma_sf_sp_168128<0, 0, 0, TID_B>(acc[0][wn][0], acc[0][wn][1], acc[0][wn][2], acc[0][wn][3], a0[0], a1[0], a2[0], a3[0], b0, b1, b2, b3, e_reg[0], sfa_r0, sfb_c);
    ptx_omma_sf_sp_168128<0, 1, 0, TID_B>(acc[1][wn][0], acc[1][wn][1], acc[1][wn][2], acc[1][wn][3], a0[1], a1[1], a2[1], a3[1], b0, b1, b2, b3, e_reg[1], sfa_r0, sfb_c);
    ptx_omma_sf_sp_168128<0, 0, 0, TID_B>(acc[2][wn][0], acc[2][wn][1], acc[2][wn][2], acc[2][wn][3], a0[2], a1[2], a2[2], a3[2], b0, b1, b2, b3, e_reg[2], sfa_r1, sfb_c);
    ptx_omma_sf_sp_168128<0, 1, 0, TID_B>(acc[3][wn][0], acc[3][wn][1], acc[3][wn][2], acc[3][wn][3], a0[3], a1[3], a2[3], a3[3], b0, b1, b2, b3, e_reg[3], sfa_r1, sfb_c);
}

// Kernel H3: MAX-MFU 256x128x256 SINGLE-LAUNCH FUSED OMMA.SF.SP.168128 + ZERO-DRAM `col_mass[V]`
extern "C" __global__ __launch_bounds__(256, 1) void mt_hire_sp4_screen_colmass(
    const uint8_t* __restrict__ A_sp,
    const uint8_t* __restrict__ SFA,
    const uint32_t* __restrict__ E_meta,
    const uint8_t* __restrict__ B_q,
    const uint8_t* __restrict__ SFB,
    const float* __restrict__ lse_est,
    float* __restrict__ col_mass,
    int V, int T, int D_pad, float softcap
) {
    ptx_pragma_mma_throughput();

    extern __shared__ uint8_t smem_raw[];
    uint8_t (*sA)[256][64]   = reinterpret_cast<uint8_t (*)[256][64]>(smem_raw);           // 32,768 B
    uint8_t (*sB)[128][128]  = reinterpret_cast<uint8_t (*)[128][128]>(smem_raw + 32768);  // 32,768 B
    uint32_t (*sSFA)[256][2] = reinterpret_cast<uint32_t (*)[256][2]>(smem_raw + 65536);   //  4,096 B
    uint32_t (*sSFB)[128][2] = reinterpret_cast<uint32_t (*)[128][2]>(smem_raw + 69632);   //  2,048 B
    uint32_t (*sE)[256][4]   = reinterpret_cast<uint32_t (*)[256][4]>(smem_raw + 71680);   //  8,192 B
    float* s_lse             = reinterpret_cast<float*>(smem_raw + 79872);                 //    512 B

    int num_m = (V + 255) >> 8;
    int num_n = (T + 127) >> 7;
    int lin = (int)blockIdx.x;
    if (lin >= num_m * num_n) return;

    int m_tile, n_tile;
    ptx_serpentine_tile_2d(lin, num_m, num_n, 32, 1, m_tile, n_tile);

    int m0 = m_tile << 8, n0 = n_tile << 7;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    if (tid < 128) {
        int tg = n0 + tid;
        s_lse[tid] = (tg < T && lse_est != nullptr) ? lse_est[tg] : 0.0f;
    }

    int k_tiles = (D_pad + 255) >> 8;
    int a_row_bytes = D_pad >> 2, b_row_bytes = D_pad >> 1;
    int sf_row_u32  = D_pad >> 7, e_row_u32   = D_pad >> 6;
    bool aligned256 = ((sf_row_u32 & 1) == 0);
    bool full_mn    = (m0 + 256 <= V) && (n0 + 128 <= T) && aligned256;

    const uint32_t* sfa32 = reinterpret_cast<const uint32_t*>(SFA);
    const uint32_t* sfb32 = reinterpret_cast<const uint32_t*>(SFB);

    int a_r_p[4], a_off_p[4], b_r_p[4], b_off_p[4];
    const uint8_t* gA_base[4];
    const uint8_t* gB_base[4];
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        int idxA = tid + p * 256;
        int rA = idxA >> 2, cA = idxA & 3;
        a_r_p[p]   = rA;
        a_off_p[p] = (rA << 6) + ((cA ^ ((rA >> 1) & 3)) << 4);
        gA_base[p] = A_sp + (int64_t)(m0 + rA) * a_row_bytes + (cA << 4);

        int idxB = tid + p * 256;
        int rB = idxB >> 3, cB = idxB & 7;
        b_r_p[p]   = rB;
        b_off_p[p] = (rB << 7) + ((cB ^ (rB & 7)) << 4);
        gB_base[p] = B_q + (int64_t)(n0 + rB) * b_row_bytes + (cB << 4);
    }
    const uint32_t* gSFA_base = sfa32 + (int64_t)(m0 + tid) * sf_row_u32;
    const uint32_t* gE_base   = E_meta + (int64_t)(m0 + tid) * e_row_u32;
    const uint32_t* gSFB_base = sfb32 + (int64_t)(n0 + (tid & 127)) * sf_row_u32;

    auto issue_stage = [&](int stg, int kt) {
        uint8_t* sA_stg = &sA[stg][0][0];
        uint8_t* sB_stg = &sB[stg][0][0];
        int k_off_128 = kt << 1;

        if (full_mn) {
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                ptx_cp_async_cg_16(sA_stg + a_off_p[p], gA_base[p] + (kt << 6));
                ptx_cp_async_cg_16(sB_stg + b_off_p[p], gB_base[p] + (kt << 7));
            }
            ptx_cp_async_ca_8(&sSFA[stg][tid][0], gSFA_base + k_off_128);
            ptx_cp_async_cg_16(&sE[stg][tid][0],  gE_base   + (k_off_128 << 1));
            if (tid < 128) ptx_cp_async_ca_8(&sSFB[stg][tid][0], gSFB_base + k_off_128);
        } else {
            bool has_kb1 = ((k_off_128 + 1) < sf_row_u32);
            #pragma unroll
            for (int p = 0; p < 4; ++p) {
                int cA = (tid + p * 256) & 3;
                void* dstA = sA_stg + a_off_p[p];
                if ((m0 + a_r_p[p]) < V && (cA < 2 || has_kb1)) ptx_cp_async_cg_16(dstA, gA_base[p] + (kt << 6));
                else *reinterpret_cast<uint4*>(dstA) = make_uint4(0u, 0u, 0u, 0u);

                int cB = (tid + p * 256) & 7;
                void* dstB = sB_stg + b_off_p[p];
                if ((n0 + b_r_p[p]) < T && (cB < 4 || has_kb1)) ptx_cp_async_cg_16(dstB, gB_base[p] + (kt << 7));
                else *reinterpret_cast<uint4*>(dstB) = make_uint4(0u, 0u, 0u, 0u);
            }
            if ((m0 + tid) < V) {
                const uint32_t* sp = gSFA_base + k_off_128;
                const uint32_t* ep = gE_base   + (k_off_128 << 1);
                if (has_kb1 && aligned256) {
                    ptx_cp_async_ca_8(&sSFA[stg][tid][0], sp);
                    ptx_cp_async_cg_16(&sE[stg][tid][0], ep);
                } else if (has_kb1) {
                    ptx_cp_async_ca_4(&sSFA[stg][tid][0], sp);
                    ptx_cp_async_ca_4(&sSFA[stg][tid][1], sp + 1);
                    ptx_cp_async_ca_8(&sE[stg][tid][0], ep);
                    ptx_cp_async_ca_8(&sE[stg][tid][2], ep + 2);
                } else {
                    ptx_cp_async_ca_4(&sSFA[stg][tid][0], sp);
                    sSFA[stg][tid][1] = 0u;
                    ptx_cp_async_ca_8(&sE[stg][tid][0], ep);
                    sE[stg][tid][2] = 0x44444444u;
                    sE[stg][tid][3] = 0x44444444u;
                }
            } else {
                sSFA[stg][tid][0] = 0u; sSFA[stg][tid][1] = 0u;
                *reinterpret_cast<uint4*>(&sE[stg][tid][0]) = make_uint4(0x44444444u, 0x44444444u, 0x44444444u, 0x44444444u);
            }
            if (tid < 128) {
                if ((n0 + tid) < T) {
                    const uint32_t* sp = gSFB_base + k_off_128;
                    if (has_kb1 && aligned256) {
                        ptx_cp_async_ca_8(&sSFB[stg][tid][0], sp);
                    } else if (has_kb1) {
                        ptx_cp_async_ca_4(&sSFB[stg][tid][0], sp);
                        ptx_cp_async_ca_4(&sSFB[stg][tid][1], sp + 1);
                    } else {
                        ptx_cp_async_ca_4(&sSFB[stg][tid][0], sp);
                        sSFB[stg][tid][1] = 0u;
                    }
                } else {
                    sSFB[stg][tid][0] = 0u; sSFB[stg][tid][1] = 0u;
                }
            }
        }
        ptx_cp_async_commit();
    };

    issue_stage(0, 0);
    ptx_cp_async_wait_all();
    __syncthreads();

    int warp_m = wid >> 1, warp_n = wid & 1;
    int rm0 = warp_m << 6, cn0 = warp_n << 6;
    int g = lane >> 2, lt = lane & 3, t0 = lane & 1, t1 = (lane >> 1) & 1;
    int a_lrow = lane & 15, a_c4_0 = (lane >> 4) & 1;
    int b_lrow = lane & 7,  b_c4_0 = (lane >> 3) & 3;

    uint32_t a_smem_base = ptx_smem_u32(&sA[0][rm0 + a_lrow][(a_c4_0 ^ (((rm0 + a_lrow) >> 1) & 3)) << 4]);
    uint32_t b_smem_base = ptx_smem_u32(&sB[0][cn0 + b_lrow][(b_c4_0 ^ ((cn0 + b_lrow) & 7)) << 4]);
    int sfa_r0_row = rm0 +      (t1 << 4) + g + (t0 << 3);
    int sfa_r1_row = rm0 + 32 + (t1 << 4) + g + (t0 << 3);
    int sfb_r0_row = cn0 +      (lt << 3) + g;
    int sfb_r1_row = cn0 + 32 + (lt << 3) + g;
    int e_row_base = rm0 + g + (t0 << 3);

    float acc[4][8][4];
    #pragma unroll
    for (int wm = 0; wm < 4; ++wm)
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn)
            acc[wm][wn][0] = acc[wm][wn][1] = acc[wm][wn][2] = acc[wm][wn][3] = 0.0f;

    #pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        int cur_stg = kt & 1;
        if (kt + 1 < k_tiles) issue_stage(cur_stg ^ 1, kt + 1);
        uint32_t stg_off = cur_stg ? 16384u : 0u;

        #pragma unroll
        for (int kb = 0; kb < 2; ++kb) {
            uint32_t a_kb = (kb == 0 ? a_smem_base : (a_smem_base ^ 32u)) + stg_off;
            uint32_t b_kb = (kb == 0 ? b_smem_base : (b_smem_base ^ 64u)) + stg_off;

            uint32_t a0[4], a1[4], a2[4], a3[4], e_reg[4];
            #pragma unroll
            for (int wm = 0; wm < 4; ++wm) {
                ptx_ldmatrix_x4_saddr(a0[wm], a1[wm], a2[wm], a3[wm], a_kb + (wm << 10));
                e_reg[wm] = sE[cur_stg][e_row_base + (wm << 4)][(kb << 1) + t1];
            }
            uint32_t sfa_r0 = sSFA[cur_stg][sfa_r0_row][kb], sfa_r1 = sSFA[cur_stg][sfa_r1_row][kb];
            uint32_t sfb_r0 = sSFB[cur_stg][sfb_r0_row][kb], sfb_r1 = sSFB[cur_stg][sfb_r1_row][kb];

            uint32_t b0[2], b1[2], b2[2], b3[2];
            ptx_ldmatrix_x4_saddr(b0[0], b1[0], b2[0], b3[0], b_kb);

            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) {
                int c = wn & 1, n = c ^ 1;
                if (wn + 1 < 8) ptx_ldmatrix_x4_saddr(b0[n], b1[n], b2[n], b3[n], b_kb + ((wn + 1) << 10));
                uint32_t sfb_c = (wn < 4) ? sfb_r0 : sfb_r1;
                if (wn == 0 || wn == 4)      hire_omma_4m_step<0>(acc, wn, a0, a1, a2, a3, b0[c], b1[c], b2[c], b3[c], e_reg, sfa_r0, sfa_r1, sfb_c);
                else if (wn == 1 || wn == 5) hire_omma_4m_step<1>(acc, wn, a0, a1, a2, a3, b0[c], b1[c], b2[c], b3[c], e_reg, sfa_r0, sfa_r1, sfb_c);
                else if (wn == 2 || wn == 6) hire_omma_4m_step<2>(acc, wn, a0, a1, a2, a3, b0[c], b1[c], b2[c], b3[c], e_reg, sfa_r0, sfa_r1, sfb_c);
                else                         hire_omma_4m_step<3>(acc, wn, a0, a1, a2, a3, b0[c], b1[c], b2[c], b3[c], e_reg, sfa_r0, sfa_r1, sfb_c);
            }
        }

        if (kt + 1 < k_tiles) {
            ptx_cp_async_wait_all();
            __syncthreads();
        }
    }

    bool has_cap = (softcap > 0.0f);
    float inv_cap = has_cap ? ptx_rcp_f32(softcap) : 0.0f;

    #pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        int r0 = m0 + rm0 + (wm << 4) + g;
        int r1 = r0 + 8;
        float sum0 = 0.0f, sum1 = 0.0f;
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
            int c_rel0 = cn0 + (wn << 3) + (lt << 1);
            int c_rel1 = c_rel0 + 1;
            int tg0 = n0 + c_rel0, tg1 = n0 + c_rel1;
            float z00 = acc[wm][wn][0], z01 = acc[wm][wn][1];
            float z10 = acc[wm][wn][2], z11 = acc[wm][wn][3];
            if (has_cap) {
                z00 = softcap * fast_tanh_f32(z00 * inv_cap);
                z01 = softcap * fast_tanh_f32(z01 * inv_cap);
                z10 = softcap * fast_tanh_f32(z10 * inv_cap);
                z11 = softcap * fast_tanh_f32(z11 * inv_cap);
            }
            float l0 = s_lse[c_rel0], l1 = s_lse[c_rel1];
            if (tg0 < T) {
                sum0 += fast_ex2_f32(fminf(z00 - l0, 18.0f) * LOG2E_F);
                sum1 += fast_ex2_f32(fminf(z10 - l0, 18.0f) * LOG2E_F);
            }
            if (tg1 < T) {
                sum0 += fast_ex2_f32(fminf(z01 - l1, 18.0f) * LOG2E_F);
                sum1 += fast_ex2_f32(fminf(z11 - l1, 18.0f) * LOG2E_F);
            }
        }
        sum0 = quad_reduce_sum(sum0);
        sum1 = quad_reduce_sum(sum1);
        if (lt == 0) {
            if (r0 < V) atomicAdd(&col_mass[r0], sum0);
            if (r1 < V) atomicAdd(&col_mass[r1], sum1);
        }
    }
}
