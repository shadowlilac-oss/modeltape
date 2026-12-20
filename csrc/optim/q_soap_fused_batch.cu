// SM121A (Blackwell GB10) Q-SOAP-ECO Batched Symmetric Gram EMA + Fused Rotation Epilogues.
//   1. Symmetric upper-triangle Gram EMA (-37.5% FLOPs & G reads at B=256) with coalesced SMEM mirror.
//   2. Same-shape layer-batched left Kronecker rotations (eliminates small-matrix launch tails).
//   3. Fused right rotation #1 + BL4-SR LaProp step (eliminates intermediate DRAM write+read, 0 extra SMEM).
//   4. Fused right rotation #2 + LaProp-SOAP-ECO step (eliminates final workspace write+read, 0 extra SMEM).
// Reuses csrc/optim/eco_common.cuh & csrc/common/hmma_gemm.cuh. Strict 0B register spills.
#include "eco_common.cuh"
#include "common/hmma_gemm.cuh"

// Shared helper: map linear upper-triangle CTA index to (tr, tc) with 0 <= tr <= tc < nt.
__device__ __forceinline__ void soap_upper_tri_tile(int tri_idx, int nt, int& tr, int& tc) {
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

// Shared symmetric Gram EMA epilogue: writes upper tile (r_tile, c_tile), and when tr < tc
// stages exact updated BF16 values in dead HMMA SMEM for a coalesced 128-bit lower-triangle mirror store.
__device__ __forceinline__ void soap_gram_sym_epilogue(
    float acc[2][4][4],
    __nv_bfloat16* __restrict__ smem_dead,
    __nv_bfloat16* __restrict__ S_blk,
    int tr, int tc, int B, float sb
) {
    int r_tile = tr * 64;
    int c_tile = tc * 64;
    float one_m_sb = 1.0f - sb;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int wr = wid >> 1;
    int wc = wid & 1;
    int grp = lane >> 2;
    int t4 = lane & 3;

    if (tr == tc) {
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            int r0 = r_tile + wr * 32 + mi * 16 + grp;
            int r1 = r0 + 8;
            #pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                int c0 = c_tile + wc * 32 + ni * 8 + (t4 << 1);
                hmma_store_pair_bf16_alpha_beta(S_blk, r0, c0, B, B, B, acc[mi][ni][0], acc[mi][ni][1], one_m_sb, sb, true);
                hmma_store_pair_bf16_alpha_beta(S_blk, r1, c0, B, B, B, acc[mi][ni][2], acc[mi][ni][3], one_m_sb, sb, true);
            }
        }
        return;
    }

    // Off-diagonal upper tile: update upper tile + mirror exact BF16 to lower tile via 64x66 SMEM (8448 B <= 16384 B).
    uint16_t* sT = reinterpret_cast<uint16_t*>(smem_dead);
    auto ema_store_stage = [&](int r_l, int c_l, float a0, float a1) {
        int gr = r_tile + r_l;
        int gc = c_tile + c_l;
        if (gr >= B) return;
        __nv_bfloat16* p = S_blk + static_cast<int64_t>(gr) * B + gc;
        uint16_t u0 = 0u, u1 = 0u;
        if (gc + 1 < B && ((reinterpret_cast<uintptr_t>(p) & 3u) == 0u)) {
            float e0, e1;
            bf16x2_to_f32x2(*reinterpret_cast<const uint32_t*>(p), e0, e1);
            uint32_t pk = f32x2_to_bf16x2(__fmaf_rn(sb, e0, one_m_sb * a0), __fmaf_rn(sb, e1, one_m_sb * a1));
            *reinterpret_cast<uint32_t*>(p) = pk;
            u0 = static_cast<uint16_t>(pk & 0xffffu);
            u1 = static_cast<uint16_t>(pk >> 16);
        } else {
            if (gc < B) {
                __nv_bfloat16 b0 = __float2bfloat16(__fmaf_rn(sb, __bfloat162float(p[0]), one_m_sb * a0));
                p[0] = b0;
                u0 = __bfloat16_as_ushort(b0);
            }
            if (gc + 1 < B) {
                __nv_bfloat16 b1 = __float2bfloat16(__fmaf_rn(sb, __bfloat162float(p[1]), one_m_sb * a1));
                p[1] = b1;
                u1 = __bfloat16_as_ushort(b1);
            }
        }
        sT[r_l * 66 + c_l]     = u0;
        sT[r_l * 66 + c_l + 1] = u1;
    };

    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0_l = wr * 32 + mi * 16 + grp;
        int r1_l = r0_l + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0_l = wc * 32 + ni * 8 + (t4 << 1);
            ema_store_stage(r0_l, c0_l, acc[mi][ni][0], acc[mi][ni][1]);
            ema_store_stage(r1_l, c0_l, acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
    __syncthreads();

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        int idx = tid + it * 128;
        int row_l = idx >> 3;
        int col_l = (idx & 7) << 3;
        int gr = c_tile + row_l;
        int gc = r_tile + col_l;
        if (gr < B && gc < B) {
            __nv_bfloat16* dst = S_blk + static_cast<int64_t>(gr) * B + gc;
            if (gc + 8 <= B && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                uint32_t w[4];
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t lo = sT[(col_l + k * 2)     * 66 + row_l];
                    uint32_t hi = sT[(col_l + k * 2 + 1) * 66 + row_l];
                    w[k] = lo | (hi << 16);
                }
                *reinterpret_cast<uint4*>(dst) = make_uint4(w[0], w[1], w[2], w[3]);
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (gc + j < B) dst[j] = __ushort_as_bfloat16(sT[(col_l + j) * 66 + row_l]);
                }
            }
        }
    }
}

// 1. Batched Symmetric Left Gram EMA: L_p[b] = sb * L_p[b] + (1-sb) * G_p[b] @ G_p[b]^T
//    Grid = (nt*(nt+1)/2, 1, P * nb_l), Block = (128, 1, 1)
extern "C" __global__ void mt_soap_gram_left_ema_batched_hmma(
    const uint64_t* __restrict__ G_ptrs,
    const uint64_t* __restrict__ L_ptrs,
    int M, int N, int bm, int nb_l, float sb
) {
    __shared__ __align__(16) __nv_bfloat16 smem[4 * 64 * 32];
    int nt = (bm + 63) >> 6;
    int tr, tc;
    soap_upper_tri_tile(static_cast<int>(blockIdx.x), nt, tr, tc);
    int r_tile = tr * 64;
    int c_tile = tc * 64;
    if (r_tile >= bm || c_tile >= bm) return;
    (void)M;

    int z = static_cast<int>(blockIdx.z);
    int p = z / nb_l;
    int b = z - p * nb_l;
    const __nv_bfloat16* Gb = reinterpret_cast<const __nv_bfloat16*>(G_ptrs[p]) + static_cast<int64_t>(b) * bm * N;
    __nv_bfloat16* Lb = reinterpret_cast<__nv_bfloat16*>(L_ptrs[p]) + static_cast<int64_t>(b) * bm * bm;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<HMMA_MODE_NT, 64, 64, 128>(
        acc, smem, smem + 2048, smem + 4096, smem + 6144, Gb, Gb, r_tile, c_tile, bm, bm, N, N, N
    );
    soap_gram_sym_epilogue(acc, smem, Lb, tr, tc, bm, sb);
}

// 2. Batched Symmetric Right Gram EMA: R_p[b] = sb * R_p[b] + (1-sb) * G_p[:, b]^T @ G_p[:, b]
//    Grid = (nt*(nt+1)/2, 1, P * nb_r), Block = (128, 1, 1)
extern "C" __global__ void mt_soap_gram_right_ema_batched_hmma(
    const uint64_t* __restrict__ G_ptrs,
    const uint64_t* __restrict__ R_ptrs,
    int M, int N, int bn, int nb_r, float sb
) {
    __shared__ __align__(16) __nv_bfloat16 smem[4 * 32 * 64];
    int nt = (bn + 63) >> 6;
    int tr, tc;
    soap_upper_tri_tile(static_cast<int>(blockIdx.x), nt, tr, tc);
    int r_tile = tr * 64;
    int c_tile = tc * 64;
    if (r_tile >= bn || c_tile >= bn) return;

    int z = static_cast<int>(blockIdx.z);
    int p = z / nb_r;
    int b = z - p * nb_r;
    const __nv_bfloat16* Gb = reinterpret_cast<const __nv_bfloat16*>(G_ptrs[p]) + b * bn;
    __nv_bfloat16* Rb = reinterpret_cast<__nv_bfloat16*>(R_ptrs[p]) + static_cast<int64_t>(b) * bn * bn;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<HMMA_MODE_TN, 64, 64, 128>(
        acc, smem, smem + 2048, smem + 4096, smem + 6144, Gb, Gb, r_tile, c_tile, bn, bn, M, N, N
    );
    soap_gram_sym_epilogue(acc, smem, Rb, tr, tc, bn, sb);
}

// 3. Batched Left Kronecker Rotation (2-Stage 64x128x32 HMMA): Y_ws[p] = op(Q_L[p]) @ X[p]
//    Grid = (cdiv(N, 128), cdiv(bm, 64), P * nb_l), Block = (256, 1, 1)
template <bool TRANS_Q, bool X_IS_PTR_ARR>
__device__ __forceinline__ void mt_soap_rot_left_batched_impl(
    const uint64_t* __restrict__ Q_L_ptrs,
    const uint64_t* __restrict__ X_ptrs,
    const __nv_bfloat16* __restrict__ X_ws,
    __nv_bfloat16* __restrict__ Y_ws,
    int M_slab, int N, int bm, int nb_slab, int b_off
) {
    __shared__ __align__(16) __nv_bfloat16 sA[2][64 * 32];
    __shared__ __align__(16) __nv_bfloat16 sB[2][32 * 128];

    int r_tile = static_cast<int>(blockIdx.y) * 64;
    int c_tile = static_cast<int>(blockIdx.x) * 128;
    if (r_tile >= bm || c_tile >= N) return;

    int z = static_cast<int>(blockIdx.z);
    int p = z / nb_slab;
    int b = z - p * nb_slab;
    int b_glob = b_off + b;
    int64_t p_off = static_cast<int64_t>(p) * M_slab * N;
    const __nv_bfloat16* Qb = reinterpret_cast<const __nv_bfloat16*>(Q_L_ptrs[p]) + static_cast<int64_t>(b_glob) * bm * bm;
    const __nv_bfloat16* Xb = X_IS_PTR_ARR
        ? (reinterpret_cast<const __nv_bfloat16*>(X_ptrs[p]) + static_cast<int64_t>(b_glob) * bm * N)
        : (X_ws + p_off + static_cast<int64_t>(b) * bm * N);
    __nv_bfloat16* Yb = Y_ws + p_off + static_cast<int64_t>(b) * bm * N;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    constexpr int MODE = TRANS_Q ? HMMA_MODE_TN : HMMA_MODE_NN;
    hmma_gemm_accum_k_loop<MODE, 64, 128, 256>(
        acc, sA[0], sA[1], sB[0], sB[1], Qb, Xb, r_tile, c_tile, bm, N, bm, bm, N
    );

    bool vec2_ok = ((N & 1) == 0);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wr = wid >> 2, wc = wid & 3, grp = lane >> 2, t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = r_tile + wr * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = c_tile + wc * 32 + ni * 8 + (t4 << 1);
            hmma_store_pair_bf16(Yb, r0, c0, bm, N, N, acc[mi][ni][0], acc[mi][ni][1], vec2_ok);
            hmma_store_pair_bf16(Yb, r1, c0, bm, N, N, acc[mi][ni][2], acc[mi][ni][3], vec2_ok);
        }
    }
}

extern "C" __global__ void mt_soap_rot_left_batched_t_hmma(
    const uint64_t* Q_L_ptrs, const uint64_t* X_ptrs, __nv_bfloat16* Y_ws, int M_slab, int N, int bm, int nb_slab, int b_off
) {
    mt_soap_rot_left_batched_impl<true, true>(Q_L_ptrs, X_ptrs, nullptr, Y_ws, M_slab, N, bm, nb_slab, b_off);
}

extern "C" __global__ void mt_soap_rot_left_batched_n_hmma(
    const uint64_t* Q_L_ptrs, const __nv_bfloat16* X_ws, __nv_bfloat16* Y_ws, int M_slab, int N, int bm, int nb_slab, int b_off
) {
    mt_soap_rot_left_batched_impl<false, false>(Q_L_ptrs, nullptr, X_ws, Y_ws, M_slab, N, bm, nb_slab, b_off);
}

// 4. Batched Fused Right Rotation #1 + BL4-SR Eigenbasis LaProp Step (0 extra SMEM, 0 intermediate DRAM!).
//    Row-major CTA order: Grid = (cdiv(bn, 64), nb_r, P * cdiv(M_slab, 128)), Block = (256, 1, 1)
//    keeps all 7 DRAM streams (X, Y, v_data/scale) contiguous row-by-row while Q_R stays L2-pinned!
extern "C" __global__ void mt_soap_rot_right_n_bl4_batched_hmma(
    const uint64_t* __restrict__ X_ptrs,       // non-null for right-only, else reads X_ws
    const __nv_bfloat16* __restrict__ X_ws,
    const uint64_t* __restrict__ Q_R_ptrs,
    const uint64_t* __restrict__ v_data_ptrs,
    const uint64_t* __restrict__ v_scale_ptrs,
    const int32_t* __restrict__ p_idx_arr,
    __nv_bfloat16* __restrict__ Y_ws,
    int M_slab, int N, int bn, int nb_r,
    float beta2, float eps, float bc2, uint32_t base_seed, uint32_t step_t, int row_off
) {
    __shared__ __align__(16) __nv_bfloat16 smem[2 * 128 * 32 + 2 * 64 * 32]; // 24576 B

    int n_rt = (M_slab + 127) >> 7;
    int z = static_cast<int>(blockIdx.z);
    int p = z / n_rt;
    int r_tile = (z - p * n_rt) * 128;
    int b = static_cast<int>(blockIdx.y);
    int c_tile = static_cast<int>(blockIdx.x) * 64;
    if (r_tile >= M_slab || c_tile >= bn || b >= nb_r) return;

    int col_off = b * bn;
    int64_t p_off = static_cast<int64_t>(p) * M_slab * N;

    const __nv_bfloat16* X_base = (X_ptrs != nullptr)
        ? (reinterpret_cast<const __nv_bfloat16*>(X_ptrs[p]) + static_cast<int64_t>(row_off) * N)
        : (X_ws + p_off);
    const __nv_bfloat16* Qb = reinterpret_cast<const __nv_bfloat16*>(Q_R_ptrs[p]) + static_cast<int64_t>(b) * bn * bn;
    __nv_bfloat16* Y_base = Y_ws + p_off;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<HMMA_MODE_NN, 128, 64, 256>(
        acc, smem, smem + 4096, smem + 8192, smem + 10240, X_base + col_off, Qb, r_tile, c_tile, M_slab, bn, bn, N, bn
    );

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int wr = wid >> 1, wc = wid & 1, grp = lane >> 2, t4 = lane & 3;
    // Stage full 128x64 tile in dead HMMA SMEM as BF16 (128*68*2 = 17408 B <= 24576 B) so acc[32] dies immediately!
    uint16_t* sBF = reinterpret_cast<uint16_t*>(smem);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0_l = wr * 32 + mi * 16 + grp;
        int r1_l = r0_l + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0_l = wc * 32 + ni * 8 + (t4 << 1);
            *reinterpret_cast<uint32_t*>(&sBF[r0_l * 68 + c0_l]) = f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<uint32_t*>(&sBF[r1_l * 68 + c0_l]) = f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
    __syncthreads();

    uint8_t* v_data = reinterpret_cast<uint8_t*>(v_data_ptrs[p]);
    uint8_t* v_scale = reinterpret_cast<uint8_t*>(v_scale_ptrs[p]);
    uint32_t v_coord_seed = (base_seed ^ (static_cast<uint32_t>(p_idx_arr[p]) * 0x85EBCA6Bu)) ^ 0x55555555u;
    float inv_bc2 = ptx_rcp_f32(bc2);
    float one_m_b2 = 1.0f - beta2;
    int r_l = tid >> 2;
    int c_b16 = tid & 3;

    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        int gr = r_tile + half * 64 + r_l;
        int c_in_b = c_tile + c_b16 * 16;
        if (gr < M_slab && c_in_b < bn) {
            const uint32_t* gp2 = reinterpret_cast<const uint32_t*>(sBF + (half * 64 + r_l) * 68 + c_b16 * 16);
            int64_t loc_base = static_cast<int64_t>(gr) * N + col_off + c_in_b;
            int64_t base = static_cast<int64_t>(row_off + gr) * N + col_off + c_in_b;
            int64_t blk = base >> 4;
            uint8_t old_s = v_scale[blk];
            uint64_t old_pk = *reinterpret_cast<const uint64_t*>(v_data + blk * 8);
            float base2 = (static_cast<float>(old_s) - 133.0f) * 2.0f;

            float vn[16];
            float vmax = 1e-24f;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float g0, g1;
                bf16x2_to_f32x2(gp2[k], g0, g1);
                float vo0 = bl4_decode_v(static_cast<uint32_t>((old_pk >> (8 * k))     & 0xfu), base2, old_s);
                float vo1 = bl4_decode_v(static_cast<uint32_t>((old_pk >> (8 * k + 4)) & 0xfu), base2, old_s);
                float v0 = beta2 * vo0 + one_m_b2 * (g0 * g0);
                float v1 = beta2 * vo1 + one_m_b2 * (g1 * g1);
                vn[2 * k]     = v0;
                vn[2 * k + 1] = v1;
                vmax = fmaxf(vmax, fmaxf(v0, v1));
            }
            float dummy_inv = 0.0f;
            uint8_t new_s = encode_ue8m0_rp(fmaxf(ptx_sqrt_f32(vmax), 1e-12f), dummy_inv);
            v_scale[blk] = new_s;
            float l_lo_base = static_cast<float>(new_s) - 133.0f;

            uint64_t new_pk = 0ULL;
            uint32_t r_v = ptx_hash_rng_u32(v_coord_seed, static_cast<uint32_t>(blk), 301u) + step_t * 0x9e3779b9u;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float g0, g1;
                bf16x2_to_f32x2(gp2[k], g0, g1);
                uint32_t c0 = bl4_encode_v_sr(vn[2 * k],     l_lo_base, r_v + static_cast<uint32_t>(2 * k)     * 0x6c8e9cf5u);
                uint32_t c1 = bl4_encode_v_sr(vn[2 * k + 1], l_lo_base, r_v + static_cast<uint32_t>(2 * k + 1) * 0x6c8e9cf5u);
                new_pk |= (static_cast<uint64_t>(c0 & 0xfu) << (8 * k)) | (static_cast<uint64_t>(c1 & 0xfu) << (8 * k + 4));
                vn[2 * k]     = g0 * ptx_rcp_f32(ptx_sqrt_f32(fmaxf(vn[2 * k]     * inv_bc2, 0.0f)) + eps);
                vn[2 * k + 1] = g1 * ptx_rcp_f32(ptx_sqrt_f32(fmaxf(vn[2 * k + 1] * inv_bc2, 0.0f)) + eps);
            }
            *reinterpret_cast<uint64_t*>(v_data + blk * 8) = new_pk;
            ptx_store_bf16x16(Y_base + loc_base, vn);
        }
    }
}

// 5. Batched Fused Right Rotation #2 + LaProp-SOAP-ECO Master Weight + Momentum Step (0 workspace write!).
//    Row-major CTA order: Grid = (cdiv(bn, 64), nb_r, P * cdiv(M_slab, 128)), Block = (256, 1, 1)
template <int MASTER_MODE>
__device__ __forceinline__ void mt_soap_rot_right_t_eco_batched_impl(
    const __nv_bfloat16* __restrict__ X_ws,
    const uint64_t* __restrict__ Q_R_ptrs,
    const uint64_t* __restrict__ w_ptrs,
    const uint64_t* __restrict__ m_data_ptrs,
    const uint64_t* __restrict__ m_scale_ptrs,
    const uint64_t* __restrict__ q_data_ptrs,
    const uint64_t* __restrict__ q_scale_ptrs,
    const float* __restrict__ ts_arr,
    const float* __restrict__ inv_ts_arr,
    const int32_t* __restrict__ p_idx_arr,
    int M_slab, int N, int bn, int nb_r,
    float lr, float beta1, float wd, float bc1, float eco_alpha,
    int mom_mode, int use_sr, int use_hyst, int use_nesterov, int use_cautious,
    uint32_t base_seed, uint32_t step_t, int row_off
) {
    __shared__ __align__(16) __nv_bfloat16 smem[2 * 128 * 32 + 2 * 64 * 32]; // 24576 B

    int n_rt = (M_slab + 127) >> 7;
    int z = static_cast<int>(blockIdx.z);
    int p = z / n_rt;
    int r_tile = (z - p * n_rt) * 128;
    int b = static_cast<int>(blockIdx.y);
    int c_tile = static_cast<int>(blockIdx.x) * 64;
    if (r_tile >= M_slab || c_tile >= bn || b >= nb_r) return;

    int col_off = b * bn;
    int64_t p_off = static_cast<int64_t>(p) * M_slab * N;

    const __nv_bfloat16* Xb = X_ws + p_off + col_off;
    const __nv_bfloat16* Qb = reinterpret_cast<const __nv_bfloat16*>(Q_R_ptrs[p]) + static_cast<int64_t>(b) * bn * bn;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<HMMA_MODE_NT, 128, 64, 256>(
        acc, smem, smem + 4096, smem + 8192, smem + 10240, Xb, Qb, r_tile, c_tile, M_slab, bn, bn, N, bn
    );

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int wr = wid >> 1, wc = wid & 1, grp = lane >> 2, t4 = lane & 3;
    // Stage full 128x64 tile in dead HMMA SMEM as BF16 (17408 B <= 24576 B) so acc[32] dies before ECO!
    uint16_t* sBF = reinterpret_cast<uint16_t*>(smem);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0_l = wr * 32 + mi * 16 + grp;
        int r1_l = r0_l + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0_l = wc * 32 + ni * 8 + (t4 << 1);
            *reinterpret_cast<uint32_t*>(&sBF[r0_l * 68 + c0_l]) = f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<uint32_t*>(&sBF[r1_l * 68 + c0_l]) = f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
    __syncthreads();

    __nv_bfloat16* w_bf16 = reinterpret_cast<__nv_bfloat16*>(w_ptrs[p]);
    uint8_t* m_data = reinterpret_cast<uint8_t*>(m_data_ptrs[p]);
    uint8_t* m_scale = reinterpret_cast<uint8_t*>(m_scale_ptrs[p]);
    uint8_t* q_data = reinterpret_cast<uint8_t*>(q_data_ptrs[p]);
    uint8_t* q_scale = reinterpret_cast<uint8_t*>(q_scale_ptrs[p]);
    float tensor_scale = ts_arr[p];
    float inv_tensor_scale = inv_ts_arr[p];
    uint32_t coord_seed = base_seed ^ (static_cast<uint32_t>(p_idx_arr[p]) * 0x85EBCA6Bu);

    float inv_bc1 = ptx_rcp_f32(bc1);
    float wd_factor = 1.0f - lr * wd;
    float one_m_b1 = 1.0f - beta1;
    float eco_gain = (eco_alpha * one_m_b1) * ptx_rcp_f32(fmaxf(beta1 * lr * inv_bc1, 1e-6f));
    int r_l = tid >> 2;
    int c_b16 = tid & 3;

    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        if (r_tile + half * 64 >= M_slab) break;
        int gr = r_tile + half * 64 + r_l;
        int c_in_b = c_tile + c_b16 * 16;
        bool active = (gr < M_slab) && (c_in_b < bn);
        uint32_t active_mask = __ballot_sync(0xffffffffu, active);
        if (active_mask != 0u) {
            float inv_active_elems = ptx_rcp_f32(static_cast<float>(__popc(active_mask) * 16));
            const uint32_t* gp2 = reinterpret_cast<const uint32_t*>(sBF + (half * 64 + r_l) * 68 + c_b16 * 16);
            int64_t base = static_cast<int64_t>(row_off + gr) * N + col_off + c_in_b;
            int64_t blk = base >> 4;

            float m[16];
            float step_u[16];
            if (mom_mode != MT_MOM_NONE) {
                float ps = 0.0f;
                if (active) {
                    load_mom_blk16(mom_mode, m_data, m_scale, blk, m);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float g0, g1;
                        bf16x2_to_f32x2(gp2[k], g0, g1);
                        float mp0 = beta1 * m[2 * k]     + one_m_b1 * g0;
                        float mp1 = beta1 * m[2 * k + 1] + one_m_b1 * g1;
                        m[2 * k]     = mp0;
                        m[2 * k + 1] = mp1;
                        float su0 = (use_nesterov ? (beta1 * mp0 + one_m_b1 * g0) : mp0) * inv_bc1;
                        float su1 = (use_nesterov ? (beta1 * mp1 + one_m_b1 * g1) : mp1) * inv_bc1;
                        step_u[2 * k]     = su0;
                        step_u[2 * k + 1] = su1;
                        if (use_cautious) ps += cautious_phi_f32(su0, g0) + cautious_phi_f32(su1, g1);
                    }
                } else {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) { m[i] = 0.0f; step_u[i] = 0.0f; }
                }
                if (use_cautious) {
                    float w_ps = warp_reduce_sum(ps);
                    float inv_pm = ptx_rcp_f32(fmaxf(w_ps * inv_active_elems, 0.25f));
                    if (active) {
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float g0, g1;
                            bf16x2_to_f32x2(gp2[k], g0, g1);
                            step_u[2 * k]     *= cautious_phi_f32(step_u[2 * k],     g0) * inv_pm;
                            step_u[2 * k + 1] *= cautious_phi_f32(step_u[2 * k + 1], g1) * inv_pm;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float g0 = 0.0f, g1 = 0.0f;
                    if (active) bf16x2_to_f32x2(gp2[k], g0, g1);
                    m[2 * k] = m[2 * k + 1] = 0.0f;
                    step_u[2 * k] = g0; step_u[2 * k + 1] = g1;
                }
            }
            if (active) {
                eco_update_master_and_mom_blk16<MASTER_MODE>(
                    w_bf16, m_data, m_scale, q_data, q_scale, blk, base, true, 16,
                    wd_factor, lr, eco_alpha, eco_gain, tensor_scale, inv_tensor_scale,
                    mom_mode, use_sr, use_hyst, coord_seed, coord_seed ^ 0xaa55aa55u, step_t, step_u, m
                );
            }
        }
    }
}

#define DEFINE_SOAP_ROT_ECO_BATCH(SUFFIX, MODE_CONST) \
extern "C" __global__ void mt_soap_rot_right_t_eco_batched_hmma_##SUFFIX( \
    const __nv_bfloat16* X_ws, const uint64_t* Q_R_ptrs, const uint64_t* w_ptrs, \
    const uint64_t* m_data_ptrs, const uint64_t* m_scale_ptrs, \
    const uint64_t* q_data_ptrs, const uint64_t* q_scale_ptrs, \
    const float* ts_arr, const float* inv_ts_arr, const int32_t* p_idx_arr, \
    int M_slab, int N, int bn, int nb_r, \
    float lr, float beta1, float wd, float bc1, float eco_alpha, \
    int mom_mode, int use_sr, int use_hyst, int use_nesterov, int use_cautious, \
    uint32_t base_seed, uint32_t step_t, int row_off \
) { \
    mt_soap_rot_right_t_eco_batched_impl<MODE_CONST>( \
        X_ws, Q_R_ptrs, w_ptrs, m_data_ptrs, m_scale_ptrs, q_data_ptrs, q_scale_ptrs, \
        ts_arr, inv_ts_arr, p_idx_arr, M_slab, N, bn, nb_r, \
        lr, beta1, wd, bc1, eco_alpha, \
        mom_mode, use_sr, use_hyst, use_nesterov, use_cautious, base_seed, step_t, row_off \
    ); \
}

DEFINE_SOAP_ROT_ECO_BATCH(bf16, MT_MASTER_BF16)
DEFINE_SOAP_ROT_ECO_BATCH(fp8,  MT_MASTER_FP8)
DEFINE_SOAP_ROT_ECO_BATCH(fp4,  MT_MASTER_FP4)
DEFINE_SOAP_ROT_ECO_BATCH(fp6,  MT_MASTER_FP6)
