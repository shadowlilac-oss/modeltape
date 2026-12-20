 // SM121A (Blackwell GB10) Tensor Core Sparse Attention Indexer.
#include "indexer/idx_common.cuh"

template <int D_I, int BK_TILE, bool RELU_ONLY, int S_PAD, int K_STEPS>
__device__ __forceinline__ void flash_dsa_sp4_multipass_tile(
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ q_sc,
    const uint32_t* __restrict__ q_meta,
    const __nv_bfloat16* __restrict__ w_I,
    const uint32_t s_K[2][BK_TILE][S_PAD],
    const uint32_t s_Ksc[2][BK_TILE][K_STEPS],
    uint32_t s_out_u[8][RELU_ONLY ? (BK_TILE / 2) : BK_TILE],
    int buf, int t_glob, int H_I, int H_real, int w_stride, int w_off,
    bool q_valid, int h_passes, int wpt, int hw_idx,
    int wid, int lane, int g, int lt, int t0, int t1, int ldm_r, int ldm_c, int act_mode
) {
    constexpr int Q_U32    = D_I / 16;
    constexpr int MAX_MPIN = (D_I <= 128) ? 4 : 2;
    constexpr int MAX_HW   = MAX_MPIN * 16;
    const uint32_t* q32  = reinterpret_cast<const uint32_t*>(q_data);
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(q_sc);
    constexpr int OUT_WORDS = RELU_ONLY ? (BK_TILE / 2) : BK_TILE;
    for (int j = lane; j < OUT_WORDS; j += 32) s_out_u[wid][j] = 0u;
    __syncwarp();
    for (int hp = 0; hp < h_passes; ++hp) {
        for (int m = 0; m < MAX_MPIN; ++m) {
            int h0 = (hp * wpt + hw_idx) * MAX_HW + m * 16;
            if (!q_valid || h0 >= H_I) continue;
            int64_t r0 = (int64_t)t_glob * H_I + h0 + g;
            int64_t r1 = r0 + 8;
            int64_t re = (int64_t)t_glob * H_I + h0 + g + (t0 << 3);
            int h_sf   = h0 + g + (t0 << 3);
            int64_t rs = (int64_t)t_glob * H_I + h_sf;
            uint32_t u0 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, h0 + g,     H_real, w_stride, w_off));
            uint32_t u1 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, h0 + g + 8, H_real, w_stride, w_off));
            float pw0, pw1;
            bf16x2_to_f32x2(u0 | (u1 << 16), pw0, pw1);
            uint32_t wb0 = u0 | (u0 << 16);
            uint32_t wb1 = u1 | (u1 << 16);

            #pragma unroll 1
            for (int nt = 0; nt < BK_TILE / 8; ++nt) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                for (int ks = 0; ks < K_STEPS; ++ks) {
                    uint32_t a0 = q32[r0 * Q_U32 + ks * 8 + lt];
                    uint32_t a1 = q32[r1 * Q_U32 + ks * 8 + lt];
                    uint32_t a2 = q32[r0 * Q_U32 + ks * 8 + 4 + lt];
                    uint32_t a3 = q32[r1 * Q_U32 + ks * 8 + 4 + lt];
                    uint32_t em = q_meta[re * (K_STEPS * 2) + ks * 2 + t1];
                    uint32_t sfa = (t1 == 0) ? qs32[rs * K_STEPS + ks] : 0u;
                    uint32_t b0, b1, b2, b3;
                    ldmatrix_x4(b0, b1, b2, b3, &s_K[buf][nt * 8 + ldm_r][ks * 16 + ldm_c]);
                    uint32_t sfb = (lt == 0) ? s_Ksc[buf][nt * 8 + g][ks] : 0u;
                    omma_sf_sp_168128<0, 0>(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, b2, b3, em, sfa, sfb);
                }
                if constexpr (RELU_ONLY) {
                    uint32_t acc = bf16x2_mul(f32x2_to_bf16x2_relu(c0, c1), wb0);
                    acc = bf16x2_fma(f32x2_to_bf16x2_relu(c2, c3), wb1, acc);
                    acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
                    acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
                    acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
                    if (g == 0) s_out_u[wid][nt * 4 + lt] = bf16x2_add(s_out_u[wid][nt * 4 + lt], acc);
                } else {
                    float ae = __fmaf_rn(pw0, eval_idx_act(c0, act_mode), pw1 * eval_idx_act(c2, act_mode));
                    float ao = __fmaf_rn(pw0, eval_idx_act(c1, act_mode), pw1 * eval_idx_act(c3, act_mode));
                    ae += __shfl_xor_sync(0xffffffffu, ae, 16);
                    ao += __shfl_xor_sync(0xffffffffu, ao, 16);
                    ae += __shfl_xor_sync(0xffffffffu, ae, 8);
                    ao += __shfl_xor_sync(0xffffffffu, ao, 8);
                    ae += __shfl_xor_sync(0xffffffffu, ae, 4);
                    ao += __shfl_xor_sync(0xffffffffu, ao, 4);
                    if (g == 0) {
                        float* so = reinterpret_cast<float*>(s_out_u[wid]);
                        so[nt * 8 + 2 * lt]     += ae;
                        so[nt * 8 + 2 * lt + 1] += ao;
                    }
                }
            }
        }
    }
}

template <int BK_TILE, bool RELU_ONLY>
__device__ __forceinline__ void flash_dsa_sp4_write_tile_scores(
    uint32_t s_out_u[8][RELU_ONLY ? (BK_TILE / 2) : BK_TILE],
    const int32_t* __restrict__ q_doc_ids,
    const int32_t* __restrict__ k_doc_ids,
    const int32_t* __restrict__ k_beg_tok,
    __half* __restrict__ scores_out,
    int q_rel, int k_rel, int B_k_chunk,
    int tok_in_cta, int wpt, int lane,
    int k_glob_base, int k_valid_cnt,
    int is_causal, int q_doc, int q_lim
) {
    __half* out_row = scores_out + (int64_t)q_rel * B_k_chunk + k_rel;
    int w_base = tok_in_cta * wpt;
    bool fast_unmasked = (k_valid_cnt == BK_TILE)
        && (q_doc_ids == nullptr || k_doc_ids == nullptr)
        && (!is_causal || (k_beg_tok == nullptr && (k_glob_base + BK_TILE - 1) <= q_lim))
        && ((((uintptr_t)out_row) & ((BK_TILE == 128) ? 7u : 3u)) == 0u);
    if (fast_unmasked) {
        if constexpr (RELU_ONLY) {
            if constexpr (BK_TILE == 128) {
                uint32_t b0 = s_out_u[w_base][lane * 2];
                uint32_t b1 = s_out_u[w_base][lane * 2 + 1];
                if (wpt > 1) {
                    for (int w = 1; w < wpt; ++w) {
                        b0 = bf16x2_add(b0, s_out_u[w_base + w][lane * 2]);
                        b1 = bf16x2_add(b1, s_out_u[w_base + w][lane * 2 + 1]);
                    }
                }
                __half2 h0 = bf16x2_to_half2_clamped(b0);
                __half2 h1 = bf16x2_to_half2_clamped(b1);
                uint2 out64;
                out64.x = *reinterpret_cast<uint32_t*>(&h0);
                out64.y = *reinterpret_cast<uint32_t*>(&h1);
                reinterpret_cast<uint2*>(out_row)[lane] = out64;
            } else {
                uint32_t b0 = s_out_u[w_base][lane];
                if (wpt > 1) {
                    for (int w = 1; w < wpt; ++w) b0 = bf16x2_add(b0, s_out_u[w_base + w][lane]);
                }
                reinterpret_cast<__half2*>(out_row)[lane] = bf16x2_to_half2_clamped(b0);
            }
        } else {
            for (int j0 = lane * 2; j0 < BK_TILE; j0 += 64) {
                float v0 = reinterpret_cast<float*>(s_out_u[w_base])[j0];
                float v1 = reinterpret_cast<float*>(s_out_u[w_base])[j0 + 1];
                if (wpt > 1) {
                    for (int w = 1; w < wpt; ++w) {
                        v0 += reinterpret_cast<float*>(s_out_u[w_base + w])[j0];
                        v1 += reinterpret_cast<float*>(s_out_u[w_base + w])[j0 + 1];
                    }
                }
                reinterpret_cast<__half2*>(out_row)[j0 >> 1] = __floats2half2_rn(v0, v1);
            }
        }
    } else {
        for (int j = lane; j < k_valid_cnt; j += 32) {
            int s_glob = k_glob_base + j;
            bool masked = false;
            if (k_beg_tok != nullptr && k_beg_tok[s_glob] < 0) masked = true;
            if (!masked && q_doc_ids != nullptr && k_doc_ids != nullptr) {
                if (k_doc_ids[s_glob] != q_doc) masked = true;
            }
            if (!masked && is_causal) {
                int s_beg = (k_beg_tok != nullptr) ? k_beg_tok[s_glob] : s_glob;
                if (s_beg > q_lim) masked = true;
            }
            if (masked) {
                out_row[j] = __float2half(-65504.0f);
            } else if constexpr (RELU_ONLY) {
                uint32_t b = s_out_u[w_base][j >> 1];
                for (int w = 1; w < wpt; ++w) b = bf16x2_add(b, s_out_u[w_base + w][j >> 1]);
                float f0, f1;
                bf16x2_to_f32x2(b, f0, f1);
                float fv = (j & 1) ? f1 : f0;
                out_row[j] = __float2half(fminf(fmaxf(fv, -65504.0f), 65504.0f));
            } else {
                float tot = reinterpret_cast<float*>(s_out_u[w_base])[j];
                for (int w = 1; w < wpt; ++w) tot += reinterpret_cast<float*>(s_out_u[w_base + w])[j];
                out_row[j] = __float2half(tot);
            }
        }
    }
}

template <int BK_TILE, bool RELU_ONLY, int S_PAD, int K_STEPS, int MAX_MPIN>
__device__ __forceinline__ void flash_dsa_sp4_d256_tile(
    const uint32_t s_K[2][BK_TILE][S_PAD],
    const uint32_t s_Ksc[2][BK_TILE][K_STEPS],
    uint32_t s_out_u[8][RELU_ONLY ? (BK_TILE / 2) : BK_TILE],
    const uint32_t q_a0[MAX_MPIN][K_STEPS],
    const uint32_t q_a1[MAX_MPIN][K_STEPS],
    const uint32_t q_a2[MAX_MPIN][K_STEPS],
    const uint32_t q_a3[MAX_MPIN][K_STEPS],
    const uint32_t q_e[MAX_MPIN][K_STEPS],
    const uint32_t q_sf[MAX_MPIN / 2][K_STEPS],
    const uint32_t w0_b2[MAX_MPIN],
    const uint32_t w1_b2[MAX_MPIN],
    int buf, int wid, int g, int lt, int ldm_r, int ldm_c, int act_mode
) {
    // D_I == 256 (BK_TILE == 64, K_STEPS == 2, MAX_MPIN == 2)
    uint32_t sfb_lo0 = s_Ksc[buf][(lt << 3) + g][0];
    uint32_t sfb_lo1 = s_Ksc[buf][(lt << 3) + g][1];
    uint32_t sfb_hi0 = s_Ksc[buf][32 + (lt << 3) + g][0];
    uint32_t sfb_hi1 = s_Ksc[buf][32 + (lt << 3) + g][1];
    #pragma unroll
    for (int ng = 0; ng < 4; ++ng) {
        int nt0 = ng * 2;
        int nt1 = nt0 + 1;
        uint32_t ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3;
        float c0[2][2] = {{0,0},{0,0}}, c1[2][2] = {{0,0},{0,0}};
        float c2[2][2] = {{0,0},{0,0}}, c3[2][2] = {{0,0},{0,0}};
        uint32_t sf0 = (ng < 2) ? sfb_lo0 : sfb_hi0;
        uint32_t sf1 = (ng < 2) ? sfb_lo1 : sfb_hi1;

        ldmatrix_x4(ba0, ba1, ba2, ba3, &s_K[buf][nt0 * 8 + ldm_r][ldm_c]);
        ldmatrix_x4(bb0, bb1, bb2, bb3, &s_K[buf][nt1 * 8 + ldm_r][ldm_c]);
        if ((ng & 1) == 0) {
            omma_sf_sp_168128<0, 0>(
                c0[0][0], c1[0][0], c2[0][0], c3[0][0], q_a0[0][0], q_a1[0][0], q_a2[0][0], q_a3[0][0], ba0, ba1,
                ba2, ba3, q_e[0][0], q_sf[0][0], sf0);
            omma_sf_sp_168128<0, 1>(
                c0[0][1], c1[0][1], c2[0][1], c3[0][1], q_a0[0][0], q_a1[0][0], q_a2[0][0], q_a3[0][0], bb0, bb1,
                bb2, bb3, q_e[0][0], q_sf[0][0], sf0);
            omma_sf_sp_168128<1, 0>(
                c0[1][0], c1[1][0], c2[1][0], c3[1][0], q_a0[1][0], q_a1[1][0], q_a2[1][0], q_a3[1][0], ba0, ba1,
                ba2, ba3, q_e[1][0], q_sf[0][0], sf0);
            omma_sf_sp_168128<1, 1>(
                c0[1][1], c1[1][1], c2[1][1], c3[1][1], q_a0[1][0], q_a1[1][0], q_a2[1][0], q_a3[1][0], bb0, bb1,
                bb2, bb3, q_e[1][0], q_sf[0][0], sf0);
        } else {
            omma_sf_sp_168128<0, 2>(
                c0[0][0], c1[0][0], c2[0][0], c3[0][0], q_a0[0][0], q_a1[0][0], q_a2[0][0], q_a3[0][0], ba0, ba1,
                ba2, ba3, q_e[0][0], q_sf[0][0], sf0);
            omma_sf_sp_168128<0, 3>(
                c0[0][1], c1[0][1], c2[0][1], c3[0][1], q_a0[0][0], q_a1[0][0], q_a2[0][0], q_a3[0][0], bb0, bb1,
                bb2, bb3, q_e[0][0], q_sf[0][0], sf0);
            omma_sf_sp_168128<1, 2>(
                c0[1][0], c1[1][0], c2[1][0], c3[1][0], q_a0[1][0], q_a1[1][0], q_a2[1][0], q_a3[1][0], ba0, ba1,
                ba2, ba3, q_e[1][0], q_sf[0][0], sf0);
            omma_sf_sp_168128<1, 3>(
                c0[1][1], c1[1][1], c2[1][1], c3[1][1], q_a0[1][0], q_a1[1][0], q_a2[1][0], q_a3[1][0], bb0, bb1,
                bb2, bb3, q_e[1][0], q_sf[0][0], sf0);
        }

        ldmatrix_x4(ba0, ba1, ba2, ba3, &s_K[buf][nt0 * 8 + ldm_r][16 + ldm_c]);
        ldmatrix_x4(bb0, bb1, bb2, bb3, &s_K[buf][nt1 * 8 + ldm_r][16 + ldm_c]);
        if ((ng & 1) == 0) {
            omma_sf_sp_168128<0, 0>(
                c0[0][0], c1[0][0], c2[0][0], c3[0][0], q_a0[0][1], q_a1[0][1], q_a2[0][1], q_a3[0][1], ba0, ba1,
                ba2, ba3, q_e[0][1], q_sf[0][1], sf1);
            omma_sf_sp_168128<0, 1>(
                c0[0][1], c1[0][1], c2[0][1], c3[0][1], q_a0[0][1], q_a1[0][1], q_a2[0][1], q_a3[0][1], bb0, bb1,
                bb2, bb3, q_e[0][1], q_sf[0][1], sf1);
            omma_sf_sp_168128<1, 0>(
                c0[1][0], c1[1][0], c2[1][0], c3[1][0], q_a0[1][1], q_a1[1][1], q_a2[1][1], q_a3[1][1], ba0, ba1,
                ba2, ba3, q_e[1][1], q_sf[0][1], sf1);
            omma_sf_sp_168128<1, 1>(
                c0[1][1], c1[1][1], c2[1][1], c3[1][1], q_a0[1][1], q_a1[1][1], q_a2[1][1], q_a3[1][1], bb0, bb1,
                bb2, bb3, q_e[1][1], q_sf[0][1], sf1);
        } else {
            omma_sf_sp_168128<0, 2>(
                c0[0][0], c1[0][0], c2[0][0], c3[0][0], q_a0[0][1], q_a1[0][1], q_a2[0][1], q_a3[0][1], ba0, ba1,
                ba2, ba3, q_e[0][1], q_sf[0][1], sf1);
            omma_sf_sp_168128<0, 3>(
                c0[0][1], c1[0][1], c2[0][1], c3[0][1], q_a0[0][1], q_a1[0][1], q_a2[0][1], q_a3[0][1], bb0, bb1,
                bb2, bb3, q_e[0][1], q_sf[0][1], sf1);
            omma_sf_sp_168128<1, 2>(
                c0[1][0], c1[1][0], c2[1][0], c3[1][0], q_a0[1][1], q_a1[1][1], q_a2[1][1], q_a3[1][1], ba0, ba1,
                ba2, ba3, q_e[1][1], q_sf[0][1], sf1);
            omma_sf_sp_168128<1, 3>(
                c0[1][1], c1[1][1], c2[1][1], c3[1][1], q_a0[1][1], q_a1[1][1], q_a2[1][1], q_a3[1][1], bb0, bb1,
                bb2, bb3, q_e[1][1], q_sf[0][1], sf1);
        }

        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            if constexpr (RELU_ONLY) {
                uint32_t acc = bf16x2_mul(f32x2_to_bf16x2_relu(c0[0][s], c1[0][s]), w0_b2[0]);
                acc = bf16x2_fma(f32x2_to_bf16x2_relu(c2[0][s], c3[0][s]), w1_b2[0], acc);
                acc = bf16x2_fma(f32x2_to_bf16x2_relu(c0[1][s], c1[1][s]), w0_b2[1], acc);
                acc = bf16x2_fma(f32x2_to_bf16x2_relu(c2[1][s], c3[1][s]), w1_b2[1], acc);
                acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
                acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
                acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
                if (g == 0) s_out_u[wid][(nt0 + s) * 4 + lt] = acc;
            } else {
                float ae = 0.0f, ao = 0.0f;
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    float fw0 = __uint_as_float(w0_b2[m]);
                    float fw1 = __uint_as_float(w1_b2[m]);
                    ae = __fmaf_rn(
                        fw0, eval_idx_act(c0[m][s], act_mode),
                        __fmaf_rn(fw1, eval_idx_act(c2[m][s], act_mode), ae));
                    ao = __fmaf_rn(
                        fw0, eval_idx_act(c1[m][s], act_mode),
                        __fmaf_rn(fw1, eval_idx_act(c3[m][s], act_mode), ao));
                }
                ae += __shfl_xor_sync(0xffffffffu, ae, 16);
                ao += __shfl_xor_sync(0xffffffffu, ao, 16);
                ae += __shfl_xor_sync(0xffffffffu, ae, 8);
                ao += __shfl_xor_sync(0xffffffffu, ao, 8);
                ae += __shfl_xor_sync(0xffffffffu, ae, 4);
                ao += __shfl_xor_sync(0xffffffffu, ao, 4);
                if (g == 0) {
                    float* so = reinterpret_cast<float*>(s_out_u[wid]);
                    so[(nt0 + s) * 8 + 2 * lt]     = ae;
                    so[(nt0 + s) * 8 + 2 * lt + 1] = ao;
                }
            }
        }
    }
}

template <int D_I, bool RELU_ONLY>
__device__ __forceinline__ void flash_dsa_scores_sp4_nvfp4_impl(
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ q_sc,
    const uint32_t* __restrict__ q_meta,
    const uint8_t* __restrict__ k_data,
    const uint8_t* __restrict__ k_sc,
    const __nv_bfloat16* __restrict__ w_I,
    const int32_t* __restrict__ q_doc_ids,
    const int32_t* __restrict__ k_doc_ids,
    const int32_t* __restrict__ k_end_tok,
    const int32_t* __restrict__ k_beg_tok,
    const int32_t* __restrict__ prefix_end,
    __half* __restrict__ scores_out,
    int T, int H_I, int H_real, int w_stride, int w_off, int N_k,
    int q_off, int B_q_chunk,
    int k_off, int B_k_chunk,
    int is_causal, int act_mode
) {
    ptx_pragma_mma_throughput();

    constexpr int BK_TILE  = (D_I == 128) ? 128 : 64;
    constexpr int K_STEPS  = D_I / 128;
    constexpr int Q_U32    = D_I / 16;
    constexpr int K_U32    = D_I / 8;
    constexpr int K_U4     = K_U32 / 4;
    constexpr int S_PAD    = K_U32 + 4;
    constexpr int MAX_MPIN = (D_I <= 128) ? 4 : 2;
    constexpr int MAX_HW   = MAX_MPIN * 16;

    __shared__ __align__(16) uint32_t s_K[2][BK_TILE][S_PAD];
    __shared__ __align__(16) uint32_t s_Ksc[2][BK_TILE][K_STEPS];
    __shared__ __align__(16) uint32_t s_out_u[8][RELU_ONLY ? (BK_TILE / 2) : BK_TILE];

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int lt   = lane & 3;
    int t0   = lane & 1;
    int t1   = (lane >> 1) & 1;
    int ldm_r = lane & 7;
    int ldm_c = (lane >> 3) * 4;

    int wpt = (H_I + MAX_HW - 1) / MAX_HW;
    if (wpt < 1) wpt = 1;
    else if (wpt == 3) wpt = 4;
    else if (wpt > 4) wpt = 8;
    int tpc = 8 / wpt;

    int q_tile_base = blockIdx.x * tpc;
    int tok_in_cta  = wid / wpt;
    int hw_idx      = wid - tok_in_cta * wpt;
    int q_rel       = q_tile_base + tok_in_cta;
    int t_glob      = q_off + q_rel;
    bool q_valid    = (q_rel < B_q_chunk) && (t_glob < T);

    int k_per_blk = (B_k_chunk + gridDim.y - 1) / gridDim.y;
    k_per_blk = ((k_per_blk + BK_TILE - 1) / BK_TILE) * BK_TILE;
    int kb_start = blockIdx.y * k_per_blk;
    int kb_end   = kb_start + k_per_blk;
    if (kb_end > B_k_chunk) kb_end = B_k_chunk;
    if (kb_start >= B_k_chunk) return;

    int max_t_cta = q_off + q_tile_base + tpc - 1;
    if (max_t_cta >= T) max_t_cta = T - 1;
    int max_pref_cta = max_t_cta;
    if (prefix_end != nullptr) {
        for (int dt = 0; dt < tpc; ++dt) {
            int tg = q_off + q_tile_base + dt;
            if (tg < T) {
                int pe = prefix_end[tg];
                if (pe > max_pref_cta) max_pref_cta = pe;
            }
        }
    }

    int kb_active_end = kb_end;
    if (is_causal && k_beg_tok == nullptr) {
        int max_rel = max_pref_cta - k_off + 1;
        int act_end = (max_rel <= 0) ? 0 : (((max_rel + BK_TILE - 1) / BK_TILE) * BK_TILE);
        if (act_end < kb_active_end) kb_active_end = act_end;
    }

    int q_doc  = (q_valid && q_doc_ids != nullptr) ? q_doc_ids[t_glob] : 0;
    int q_pref = (q_valid && prefix_end != nullptr) ? prefix_end[t_glob] : -1;
    int q_lim  = (q_pref > t_glob) ? q_pref : t_glob;

    int h_passes = (H_I + (wpt * MAX_HW) - 1) / (wpt * MAX_HW);
    int h0_base  = hw_idx * MAX_HW;
    int m_active = (q_valid && h0_base < H_I) ? ((H_I - h0_base + 15) >> 4) : 0;
    if (m_active > MAX_MPIN) m_active = MAX_MPIN;

    uint32_t q_a0[MAX_MPIN][K_STEPS], q_a1[MAX_MPIN][K_STEPS];
    uint32_t q_a2[MAX_MPIN][K_STEPS], q_a3[MAX_MPIN][K_STEPS];
    uint32_t q_e[MAX_MPIN][K_STEPS];
    uint32_t q_sf[MAX_MPIN / 2][K_STEPS];
    uint32_t w0_b2[MAX_MPIN], w1_b2[MAX_MPIN];

    if (h_passes == 1) {
        const uint32_t* q32  = reinterpret_cast<const uint32_t*>(q_data);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(q_sc);
        #pragma unroll
        for (int m = 0; m < MAX_MPIN; ++m) {
            int h0 = h0_base + m * 16;
            if (q_valid && h0 < H_I) {
                int64_t r0 = (int64_t)t_glob * H_I + h0 + g;
                int64_t r1 = r0 + 8;
                int64_t re = (int64_t)t_glob * H_I + h0 + g + (t0 << 3);
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) {
                    q_a0[m][ks] = q32[r0 * Q_U32 + ks * 8 + lt];
                    q_a1[m][ks] = q32[r1 * Q_U32 + ks * 8 + lt];
                    q_a2[m][ks] = q32[r0 * Q_U32 + ks * 8 + 4 + lt];
                    q_a3[m][ks] = q32[r1 * Q_U32 + ks * 8 + 4 + lt];
                    q_e[m][ks]  = q_meta[re * (K_STEPS * 2) + ks * 2 + t1];
                }
                uint32_t u0 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, h0 + g,     H_real, w_stride, w_off));
                uint32_t u1 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, h0 + g + 8, H_real, w_stride, w_off));
                if constexpr (RELU_ONLY) {
                    w0_b2[m] = u0 | (u0 << 16);
                    w1_b2[m] = u1 | (u1 << 16);
                } else {
                    float f0, f1;
                    bf16x2_to_f32x2(u0 | (u1 << 16), f0, f1);
                    w0_b2[m] = __float_as_uint(f0);
                    w1_b2[m] = __float_as_uint(f1);
                }
            } else {
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) {
                    q_a0[m][ks] = 0u;
                    q_a1[m][ks] = 0u;
                    q_a2[m][ks] = 0u;
                    q_a3[m][ks] = 0u;
                    q_e[m][ks]  = 0x44444444u;
                }
                w0_b2[m] = 0u;
                w1_b2[m] = 0u;
            }
        }
        #pragma unroll
        for (int wp = 0; wp < MAX_MPIN / 2; ++wp) {
            int h_sf = h0_base + wp * 32 + (t1 << 4) + g + (t0 << 3);
            if (q_valid && h_sf < H_I) {
                int64_t rs = (int64_t)t_glob * H_I + h_sf;
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) q_sf[wp][ks] = qs32[rs * K_STEPS + ks];
            } else {
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) q_sf[wp][ks] = 0u;
            }
        }
    }

    const uint32_t* k32  = reinterpret_cast<const uint32_t*>(k_data);
    const uint32_t* ks32 = reinterpret_cast<const uint32_t*>(k_sc);

    auto issue_k_tile = [&](int b_idx, int kr_off) {
        int kg = k_off + kr_off;
        int kv = B_k_chunk - kr_off;
        if (kv > BK_TILE) kv = BK_TILE;
        if (kg + kv > N_k) kv = N_k - kg;
        if (kv <= 0) {
            idx_cp_async_commit();
            return;
        }
        if (is_causal && k_beg_tok != nullptr && k_beg_tok[kg] > max_pref_cta) {
            idx_cp_async_commit();
            return;
        }
        constexpr int TOT_U4 = BK_TILE * K_U4;
        #pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 256) {
            int kr  = idx / K_U4;
            int kc4 = idx - kr * K_U4;
            uint32_t* dst = &s_K[b_idx][kr][kc4 * 4];
            if (kr < kv) idx_cp_async_cg_16(dst, k32 + (int64_t)(kg + kr) * K_U32 + kc4 * 4);
            else {
                dst[0] = 0u;
                dst[1] = 0u;
                dst[2] = 0u;
                dst[3] = 0u;
            }
        }
        if (tid < BK_TILE) {
            uint32_t* sdst = &s_Ksc[b_idx][tid][0];
            if (tid < kv) {
                const uint32_t* ssrc = ks32 + (int64_t)(kg + tid) * K_STEPS;
                if constexpr (K_STEPS == 1) idx_cp_async_ca_4(sdst, ssrc);
                else                        idx_cp_async_ca_8(sdst, ssrc);
            } else {
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) sdst[ks] = 0u;
            }
        }
        idx_cp_async_commit();
    };

    if (kb_start < kb_active_end) {
        int buf = 0;
        issue_k_tile(0, kb_start);
        idx_cp_async_wait_all();
        __syncthreads();

        for (int k_rel = kb_start; k_rel < kb_active_end; k_rel += BK_TILE) {
            int next_k = k_rel + BK_TILE;
            if (next_k < kb_active_end) issue_k_tile(buf ^ 1, next_k);

            int k_glob_base = k_off + k_rel;
            int k_valid_cnt = B_k_chunk - k_rel;
            if (k_valid_cnt > BK_TILE) k_valid_cnt = BK_TILE;
            if (k_glob_base + k_valid_cnt > N_k) k_valid_cnt = N_k - k_glob_base;

            bool tile_skip = (k_valid_cnt <= 0) ||
                (is_causal && k_beg_tok != nullptr && k_beg_tok[k_glob_base] > max_pref_cta);

            if (tile_skip) {
                if (hw_idx == 0 && q_valid && k_valid_cnt > 0) {
                    __half* out_row = scores_out + (int64_t)q_rel * B_k_chunk + k_rel;
                    __half neg_inf = __float2half(-65504.0f);
                    for (int j = lane; j < k_valid_cnt; j += 32) out_row[j] = neg_inf;
                }
            } else {
                if (h_passes == 1) {
                    if constexpr (D_I == 128) {
                        #pragma unroll 1
                        for (int q32 = 0; q32 < 4; ++q32) {
                            uint32_t sfb_c = s_Ksc[buf][q32 * 32 + (lt << 3) + g][0];
                            #pragma unroll
                            for (int p2 = 0; p2 < 2; ++p2) {
                                int nt0 = q32 * 4 + p2 * 2;
                                int nt1 = nt0 + 1;
                                uint32_t ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3;
                                ldmatrix_x4(ba0, ba1, ba2, ba3, &s_K[buf][nt0 * 8 + ldm_r][ldm_c]);
                                ldmatrix_x4(bb0, bb1, bb2, bb3, &s_K[buf][nt1 * 8 + ldm_r][ldm_c]);

                                float c0[4][2], c1[4][2], c2[4][2], c3[4][2];
                                #pragma unroll
                                for (int m = 0; m < 4; ++m) {
                                    c0[m][0]=0;
                                    c1[m][0]=0;
                                    c2[m][0]=0;
                                    c3[m][0]=0;
                                    c0[m][1]=0;
                                    c1[m][1]=0;
                                    c2[m][1]=0;
                                    c3[m][1]=0;
                                }
                                if (p2 == 0) {
                                    omma_sf_sp_168128<0, 0>(
                                        c0[0][0], c1[0][0], c2[0][0], c3[0][0], q_a0[0][0], q_a1[0][0], q_a2[0][0], q_a3[0][0], ba0,
                                        ba1, ba2, ba3, q_e[0][0], q_sf[0][0], sfb_c);
                                    omma_sf_sp_168128<0, 1>(
                                        c0[0][1], c1[0][1], c2[0][1], c3[0][1], q_a0[0][0], q_a1[0][0], q_a2[0][0], q_a3[0][0], bb0,
                                        bb1, bb2, bb3, q_e[0][0], q_sf[0][0], sfb_c);
                                    omma_sf_sp_168128<1, 0>(
                                        c0[1][0], c1[1][0], c2[1][0], c3[1][0], q_a0[1][0], q_a1[1][0], q_a2[1][0], q_a3[1][0], ba0,
                                        ba1, ba2, ba3, q_e[1][0], q_sf[0][0], sfb_c);
                                    omma_sf_sp_168128<1, 1>(
                                        c0[1][1], c1[1][1], c2[1][1], c3[1][1], q_a0[1][0], q_a1[1][0], q_a2[1][0], q_a3[1][0], bb0,
                                        bb1, bb2, bb3, q_e[1][0], q_sf[0][0], sfb_c);
                                    omma_sf_sp_168128<0, 0>(
                                        c0[2][0], c1[2][0], c2[2][0], c3[2][0], q_a0[2][0], q_a1[2][0], q_a2[2][0], q_a3[2][0], ba0,
                                        ba1, ba2, ba3, q_e[2][0], q_sf[1][0], sfb_c);
                                    omma_sf_sp_168128<0, 1>(
                                        c0[2][1], c1[2][1], c2[2][1], c3[2][1], q_a0[2][0], q_a1[2][0], q_a2[2][0], q_a3[2][0], bb0,
                                        bb1, bb2, bb3, q_e[2][0], q_sf[1][0], sfb_c);
                                    omma_sf_sp_168128<1, 0>(
                                        c0[3][0], c1[3][0], c2[3][0], c3[3][0], q_a0[3][0], q_a1[3][0], q_a2[3][0], q_a3[3][0], ba0,
                                        ba1, ba2, ba3, q_e[3][0], q_sf[1][0], sfb_c);
                                    omma_sf_sp_168128<1, 1>(
                                        c0[3][1], c1[3][1], c2[3][1], c3[3][1], q_a0[3][0], q_a1[3][0], q_a2[3][0], q_a3[3][0], bb0,
                                        bb1, bb2, bb3, q_e[3][0], q_sf[1][0], sfb_c);
                                } else {
                                    omma_sf_sp_168128<0, 2>(
                                        c0[0][0], c1[0][0], c2[0][0], c3[0][0], q_a0[0][0], q_a1[0][0], q_a2[0][0], q_a3[0][0], ba0,
                                        ba1, ba2, ba3, q_e[0][0], q_sf[0][0], sfb_c);
                                    omma_sf_sp_168128<0, 3>(
                                        c0[0][1], c1[0][1], c2[0][1], c3[0][1], q_a0[0][0], q_a1[0][0], q_a2[0][0], q_a3[0][0], bb0,
                                        bb1, bb2, bb3, q_e[0][0], q_sf[0][0], sfb_c);
                                    omma_sf_sp_168128<1, 2>(
                                        c0[1][0], c1[1][0], c2[1][0], c3[1][0], q_a0[1][0], q_a1[1][0], q_a2[1][0], q_a3[1][0], ba0,
                                        ba1, ba2, ba3, q_e[1][0], q_sf[0][0], sfb_c);
                                    omma_sf_sp_168128<1, 3>(
                                        c0[1][1], c1[1][1], c2[1][1], c3[1][1], q_a0[1][0], q_a1[1][0], q_a2[1][0], q_a3[1][0], bb0,
                                        bb1, bb2, bb3, q_e[1][0], q_sf[0][0], sfb_c);
                                    omma_sf_sp_168128<0, 2>(
                                        c0[2][0], c1[2][0], c2[2][0], c3[2][0], q_a0[2][0], q_a1[2][0], q_a2[2][0], q_a3[2][0], ba0,
                                        ba1, ba2, ba3, q_e[2][0], q_sf[1][0], sfb_c);
                                    omma_sf_sp_168128<0, 3>(
                                        c0[2][1], c1[2][1], c2[2][1], c3[2][1], q_a0[2][0], q_a1[2][0], q_a2[2][0], q_a3[2][0], bb0,
                                        bb1, bb2, bb3, q_e[2][0], q_sf[1][0], sfb_c);
                                    omma_sf_sp_168128<1, 2>(
                                        c0[3][0], c1[3][0], c2[3][0], c3[3][0], q_a0[3][0], q_a1[3][0], q_a2[3][0], q_a3[3][0], ba0,
                                        ba1, ba2, ba3, q_e[3][0], q_sf[1][0], sfb_c);
                                    omma_sf_sp_168128<1, 3>(
                                        c0[3][1], c1[3][1], c2[3][1], c3[3][1], q_a0[3][0], q_a1[3][0], q_a2[3][0], q_a3[3][0], bb0,
                                        bb1, bb2, bb3, q_e[3][0], q_sf[1][0], sfb_c);
                                }
                                #pragma unroll
                                for (int s = 0; s < 2; ++s) {
                                    if constexpr (RELU_ONLY) {
                                        uint32_t acc = bf16x2_mul(f32x2_to_bf16x2_relu(c0[0][s], c1[0][s]), w0_b2[0]);
                                        acc = bf16x2_fma(f32x2_to_bf16x2_relu(c2[0][s], c3[0][s]), w1_b2[0], acc);
                                        #pragma unroll
                                        for (int m = 1; m < 4; ++m) {
                                            acc = bf16x2_fma(f32x2_to_bf16x2_relu(c0[m][s], c1[m][s]), w0_b2[m], acc);
                                            acc = bf16x2_fma(f32x2_to_bf16x2_relu(c2[m][s], c3[m][s]), w1_b2[m], acc);
                                        }
                                        acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
                                        acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
                                        acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
                                        if (g == 0) s_out_u[wid][(nt0 + s) * 4 + lt] = acc;
                                    } else {
                                        float ae = 0.0f, ao = 0.0f;
                                        #pragma unroll
                                        for (int m = 0; m < 4; ++m) {
                                            float fw0 = __uint_as_float(w0_b2[m]);
                                            float fw1 = __uint_as_float(w1_b2[m]);
                                            ae = __fmaf_rn(
                                                fw0, eval_idx_act(c0[m][s], act_mode),
                                                __fmaf_rn(fw1, eval_idx_act(c2[m][s], act_mode), ae));
                                            ao = __fmaf_rn(
                                                fw0, eval_idx_act(c1[m][s], act_mode),
                                                __fmaf_rn(fw1, eval_idx_act(c3[m][s], act_mode), ao));
                                        }
                                        ae += __shfl_xor_sync(0xffffffffu, ae, 16);
                                        ao += __shfl_xor_sync(0xffffffffu, ao, 16);
                                        ae += __shfl_xor_sync(0xffffffffu, ae, 8);
                                        ao += __shfl_xor_sync(0xffffffffu, ao, 8);
                                        ae += __shfl_xor_sync(0xffffffffu, ae, 4);
                                        ao += __shfl_xor_sync(0xffffffffu, ao, 4);
                                        if (g == 0) {
                                            float* so = reinterpret_cast<float*>(s_out_u[wid]);
                                            so[(nt0 + s) * 8 + 2 * lt]     = ae;
                                            so[(nt0 + s) * 8 + 2 * lt + 1] = ao;
                                        }
                                    }
                                }
                            }
                        }
                    } else {
                        flash_dsa_sp4_d256_tile<BK_TILE, RELU_ONLY, S_PAD, K_STEPS, MAX_MPIN>(
                            s_K, s_Ksc, s_out_u, q_a0, q_a1, q_a2, q_a3, q_e, q_sf, w0_b2, w1_b2,
                            buf, wid, g, lt, ldm_r, ldm_c, act_mode
                        );
                    }
                } else {
                    flash_dsa_sp4_multipass_tile<D_I, BK_TILE, RELU_ONLY, S_PAD, K_STEPS>(
                        q_data, q_sc, q_meta, w_I, s_K, s_Ksc, s_out_u,
                        buf, t_glob, H_I, H_real, w_stride, w_off,
                        q_valid, h_passes, wpt, hw_idx,
                        wid, lane, g, lt, t0, t1, ldm_r, ldm_c, act_mode
                    );
                }

                if (wpt > 1) __syncthreads();
                else __syncwarp();

                if (hw_idx == 0 && q_valid) {
                    flash_dsa_sp4_write_tile_scores<BK_TILE, RELU_ONLY>(
                        s_out_u, q_doc_ids, k_doc_ids, k_beg_tok, scores_out,
                        q_rel, k_rel, B_k_chunk, tok_in_cta, wpt, lane,
                        k_glob_base, k_valid_cnt, is_causal, q_doc, q_lim
                    );
                }
            }

            if (next_k < kb_active_end) {
                idx_cp_async_wait_all();
                __syncthreads();
                buf ^= 1;
            }
        }
    }

    int tail_start = (kb_active_end > kb_start) ? kb_active_end : kb_start;
    if (tail_start < kb_end && hw_idx == 0 && q_valid) {
        __half* base_row = scores_out + (int64_t)q_rel * B_k_chunk;
        __half neg_h = __float2half(-65504.0f);
        __half2 neg_h2 = __halves2half2(neg_h, neg_h);
        int len = kb_end - tail_start;
        __half* dst = base_row + tail_start;
        if ((((uintptr_t)dst) & 3u) == 0u) {
            int len2 = len >> 1;
            __half2* dst2 = reinterpret_cast<__half2*>(dst);
            for (int j = lane; j < len2; j += 32) dst2[j] = neg_h2;
            if ((len & 1) && lane == 0) dst[len - 1] = neg_h;
        } else {
            for (int j = lane; j < len; j += 32) dst[j] = neg_h;
        }
    }
}

#define DEFINE_SP4_IDX_KERNEL(NAME, DI, RELU_B) \
extern "C" __global__ __launch_bounds__(256, 2) void NAME( \
    const uint8_t* qd, const uint8_t* qs, const uint32_t* qm, const uint8_t* kd, const uint8_t* ks, \
    const __nv_bfloat16* w, const int32_t* qdoc, const int32_t* kdoc, \
    const int32_t* kend, const int32_t* kbeg, const int32_t* pref, \
    __half* out, int T, int H_I, int H_real, int w_stride, int w_off, int N_k, \
    int q_off, int Bq, int k_off, int Bk, int causal, int act_mode \
) { \
    flash_dsa_scores_sp4_nvfp4_impl<DI, RELU_B>(qd,qs,qm,kd,ks,w,qdoc,kdoc,kend,kbeg,pref,out,T,H_I,H_real,w_stride,w_off,N_k,q_off,Bq,k_off,Bk,causal,act_mode); \
}

DEFINE_SP4_IDX_KERNEL(flash_dsa_scores_sp4_nvfp4_d128_relu, 128, true)
DEFINE_SP4_IDX_KERNEL(flash_dsa_scores_sp4_nvfp4_d128,      128, false)
DEFINE_SP4_IDX_KERNEL(flash_dsa_scores_sp4_nvfp4_d256_relu, 256, true)
DEFINE_SP4_IDX_KERNEL(flash_dsa_scores_sp4_nvfp4_d256,      256, false)
