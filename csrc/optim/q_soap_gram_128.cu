 // SM121A (Blackwell GB10) 128x128 Symmetric Upper-Triangle Batched Gram EMA for Q-SOAP.
 //   - 2x fewer G reads than 64x64 tiles (128x128 output tile per CTA).
 //   - Single-load diagonal path (tr == tc, 66.7% of CTAs at B=256) halves cp.async loads & SMEM writes.
 //   - Coalesced 128-bit lower-triangle mirror via dead HMMA SMEM for off-diagonal tiles.
 // Reuses csrc/common/hmma_gemm.cuh. 100% exact math, strict 0B register spills.
#include "common/hmma_gemm.cuh"

__device__ __forceinline__ void soap_gram128_tri_tile(int tri_idx, int nt, int& tr, int& tc) {
    tr = 0;
    tc = 0;
    int rem = tri_idx;
    for (int r = 0; r < nt; ++r) {
        int span = nt - r;
        if (rem < span) {
            tr = r;
            tc = r + rem;
            return;
        }
        rem -= span;
    }
}

 // Single-load symmetric diagonal K-loop (tr == tc): loads A tile ONCE into sA[2] and feeds both A and B fragments.
template <int MODE>
__device__ __forceinline__ void soap_gram_diag_128_k_loop(
    float acc[2][8][4],
    __nv_bfloat16* sA0, __nv_bfloat16* sA1,
    const __nv_bfloat16* __restrict__ G,
    int tile_off, int B, int K, int ldg
) {
    static_assert(MODE == HMMA_MODE_NT || MODE == HMMA_MODE_TN, "Gram diagonal supports NT or TN");
    ptx_pragma_mma_throughput();
    int k_tiles = (K + 31) >> 5;
    if (k_tiles <= 0) return;

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int wr = wid >> 1, wc = wid & 1;
    bool fast_G = ((ldg & 7) == 0) && ((reinterpret_cast<uintptr_t>(G) & 15u) == 0u);

    auto issue_stage = [&](__nv_bfloat16* s_cur, int kt) {
        int k0 = kt << 5;
        if constexpr (MODE == HMMA_MODE_TN) {
            hmma_load_tile_cpasync<32, 128, 256>(s_cur, G, k0, tile_off, K, B, ldg, tid, fast_G);
        } else {
            hmma_load_tile_cpasync<128, 32, 256>(s_cur, G, tile_off, k0, B, K, ldg, tid, fast_G);
        }
        ptx_cp_async_commit();
    };

    issue_stage(sA0, 0);
    ptx_cp_async_wait_all();
    __syncthreads();

    #pragma unroll 1
    for (int kt = 0; kt < k_tiles; ++kt) {
        __nv_bfloat16* s_cur = ((kt & 1) == 0) ? sA0 : sA1;
        __nv_bfloat16* s_nxt = ((kt & 1) == 0) ? sA1 : sA0;
        if (kt + 1 < k_tiles) issue_stage(s_nxt, kt + 1);

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            uint32_t a0[2], a1[2], a2[2], a3[2];
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                if constexpr (MODE == HMMA_MODE_TN) {
                    load_frag_A_tn<128>(a0[mi], a1[mi], a2[mi], a3[mi], s_cur, wr * 32 + mi * 16, ks, lane);
                } else {
                    load_frag_A_nn<32>(a0[mi], a1[mi], a2[mi], a3[mi], s_cur, wr * 32 + mi * 16, ks, lane);
                }
            }
            uint32_t b0[2], b1[2];
            if constexpr (MODE == HMMA_MODE_NT) {
                load_frag_B_nt<32>(b0[0], b1[0], s_cur, wc * 64, ks, lane);
            } else {
                load_frag_B_nn<128>(b0[0], b1[0], s_cur, ks, wc * 64, lane);
            }
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int c = ni & 1, nx = c ^ 1;
                if (ni + 1 < 8) {
                    if constexpr (MODE == HMMA_MODE_NT) {
                        load_frag_B_nt<32>(b0[nx], b1[nx], s_cur, wc * 64 + (ni + 1) * 8, ks, lane);
                    } else {
                        load_frag_B_nn<128>(b0[nx], b1[nx], s_cur, ks, wc * 64 + (ni + 1) * 8, lane);
                    }
                }
                mma_m16n8k16_bf16(acc[0][ni][0], acc[0][ni][1], acc[0][ni][2], acc[0][ni][3], a0[0], a1[0], a2[0], a3[0], b0[c], b1[c]);
                mma_m16n8k16_bf16(acc[1][ni][0], acc[1][ni][1], acc[1][ni][2], acc[1][ni][3], a0[1], a1[1], a2[1], a3[1], b0[c], b1[c]);
            }
        }
        if (kt + 1 < k_tiles) {
            ptx_cp_async_wait_all();
            __syncthreads();
        }
    }
    __syncthreads();
}

__device__ __forceinline__ void soap_gram_sym_128_epilogue(
    float acc[2][8][4], __nv_bfloat16* __restrict__ smem_dead, __nv_bfloat16* __restrict__ S_blk,
    int tr, int tc, int B, float sb
) {
    int r_tile = tr * 128, c_tile = tc * 128;
    float one_m_sb = 1.0f - sb;
    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int wr = wid >> 1, wc = wid & 1, grp = lane >> 2, t4 = lane & 3;

    if (tr == tc) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = r_tile + wr * 32 + mi * 16 + grp, r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                int c0 = c_tile + wc * 64 + ni * 8 + (t4 << 1);
                hmma_store_pair_bf16_alpha_beta(S_blk, r0, c0, B, B, B, acc[mi][ni][0], acc[mi][ni][1], one_m_sb, sb, true);
                hmma_store_pair_bf16_alpha_beta(S_blk, r1, c0, B, B, B, acc[mi][ni][2], acc[mi][ni][3], one_m_sb, sb, true);
            }
        }
        return;
    }

     // Off-diagonal 128x128: stage in two 64x128 halves inside dead 32 KB HMMA SMEM (64*130*2 = 16,640 B).
    uint16_t* sT = reinterpret_cast<uint16_t*>(smem_dead);
    for (int r_half = 0; r_half < 2; ++r_half) {
        if ((wr >> 1) == r_half) {
            int wr_l = wr & 1;
            #pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                int r0_l = wr_l * 32 + mi * 16 + grp, r1_l = r0_l + 8;
                int gr0 = r_tile + r_half * 64 + r0_l, gr1 = r_tile + r_half * 64 + r1_l;
                #pragma unroll
                for (int ni = 0; ni < 8; ++ni) {
                    int c0_l = wc * 64 + ni * 8 + (t4 << 1);
                    int gc = c_tile + c0_l;
                    auto do_pair = [&](int gr, int rl, float a0, float a1) {
                        if (gr >= B || gc + 1 >= B) return;
                        __nv_bfloat16* p = S_blk + static_cast<int64_t>(gr) * B + gc;
                        float e0, e1;
                        bf16x2_to_f32x2(*reinterpret_cast<const uint32_t*>(p), e0, e1);
                        uint32_t pk = f32x2_to_bf16x2(__fmaf_rn(sb, e0, one_m_sb * a0), __fmaf_rn(sb, e1, one_m_sb * a1));
                        *reinterpret_cast<uint32_t*>(p) = pk;
                        sT[rl * 130 + c0_l]     = static_cast<uint16_t>(pk & 0xffffu);
                        sT[rl * 130 + c0_l + 1] = static_cast<uint16_t>(pk >> 16);
                    };
                    do_pair(gr0, r0_l, acc[mi][ni][0], acc[mi][ni][1]);
                    do_pair(gr1, r1_l, acc[mi][ni][2], acc[mi][ni][3]);
                }
            }
        }
        __syncthreads();

        int c_l8 = (tid & 7) << 3;
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            int r_m = (tid >> 3) + it * 32;
            int gr = c_tile + r_m;
            int gc = r_tile + r_half * 64 + c_l8;
            if (gr < B && gc + 8 <= B) {
                uint32_t w[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t lo = sT[(c_l8 + k * 2)     * 130 + r_m];
                    uint32_t hi = sT[(c_l8 + k * 2 + 1) * 130 + r_m];
                    w[k] = lo | (hi << 16);
                }
                *reinterpret_cast<uint4*>(S_blk + static_cast<int64_t>(gr) * B + gc) = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
        if (r_half == 0) __syncthreads();
    }
}

extern "C" __global__ void mt_soap_gram_left_ema_128_hmma(
    const uint64_t* __restrict__ G_ptrs, const uint64_t* __restrict__ L_ptrs,
    int M, int N, int bm, int nb_l, float sb
) {
    __shared__ __align__(16) __nv_bfloat16 smem[4 * 128 * 32]; // 32,768 B (3 CTAs/SM)
    int nt = bm >> 7;
    int tr, tc;
    soap_gram128_tri_tile(static_cast<int>(blockIdx.x), nt, tr, tc);
    (void)M;
    int z = static_cast<int>(blockIdx.z);
    int p = z / nb_l, b = z - p * nb_l;
    const __nv_bfloat16* Gb = reinterpret_cast<const __nv_bfloat16*>(G_ptrs[p]) + static_cast<int64_t>(b) * bm * N;
    __nv_bfloat16* Lb = reinterpret_cast<__nv_bfloat16*>(L_ptrs[p]) + static_cast<int64_t>(b) * bm * bm;

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    if (tr == tc) {
        soap_gram_diag_128_k_loop<HMMA_MODE_NT>(acc, smem, smem + 4096, Gb, tr * 128, bm, N, N);
    } else {
        hmma_gemm_accum_k_loop<HMMA_MODE_NT, 128, 128, 256>(
            acc, smem, smem + 4096, smem + 8192, smem + 12288, Gb, Gb, tr * 128, tc * 128, bm, bm, N, N, N
        );
    }
    soap_gram_sym_128_epilogue(acc, smem, Lb, tr, tc, bm, sb);
}

extern "C" __global__ void mt_soap_gram_right_ema_128_hmma(
    const uint64_t* __restrict__ G_ptrs, const uint64_t* __restrict__ R_ptrs,
    int M, int N, int bn, int nb_r, float sb
) {
    __shared__ __align__(16) __nv_bfloat16 smem[4 * 32 * 128]; // 32,768 B (3 CTAs/SM)
    int nt = bn >> 7;
    int tr, tc;
    soap_gram128_tri_tile(static_cast<int>(blockIdx.x), nt, tr, tc);
    int z = static_cast<int>(blockIdx.z);
    int p = z / nb_r, b = z - p * nb_r;
    const __nv_bfloat16* Gb = reinterpret_cast<const __nv_bfloat16*>(G_ptrs[p]) + b * bn;
    __nv_bfloat16* Rb = reinterpret_cast<__nv_bfloat16*>(R_ptrs[p]) + static_cast<int64_t>(b) * bn * bn;

    float acc[2][8][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 8; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    if (tr == tc) {
        soap_gram_diag_128_k_loop<HMMA_MODE_TN>(acc, smem, smem + 4096, Gb, tr * 128, bn, M, N);
    } else {
        hmma_gemm_accum_k_loop<HMMA_MODE_TN, 128, 128, 256>(
            acc, smem, smem + 4096, smem + 8192, smem + 12288, Gb, Gb, tr * 128, tc * 128, bn, bn, M, N, N
        );
    }
    soap_gram_sym_128_epilogue(acc, smem, Rb, tr, tc, bn, sb);
}
