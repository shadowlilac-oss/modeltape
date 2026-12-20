// SM121A (Blackwell GB10) Tensor Core Sparse Attention Indexer.
#include "indexer/idx_common.cuh"

template <int D_I, bool RELU_ONLY, int S_PAD, int SC_U32, int MAX_MPIN, int K_STEPS>
__device__ __forceinline__ void flash_dsa_nvfp4_d64_d256_tile(
    const uint32_t s_K[2][64][S_PAD],
    const uint32_t s_Ksc[2][64][SC_U32],
    float s_out[8][64],
    const uint32_t q_a0[MAX_MPIN][K_STEPS],
    const uint32_t q_a1[MAX_MPIN][K_STEPS],
    const uint32_t q_a2[MAX_MPIN][K_STEPS],
    const uint32_t q_a3[MAX_MPIN][K_STEPS],
    const uint32_t q_sf[MAX_MPIN][K_STEPS],
    const uint32_t w01[MAX_MPIN],
    int buf, int wid, int lane, int g, int lt, int ldm_r, int ldm_c,
    int m_active, int act_mode
) {
    auto eval_a = [&](float x) -> float {
        if constexpr (RELU_ONLY) return fmaxf(0.0f, x);
        else return eval_idx_act(x, act_mode);
    };

    #pragma unroll 1
    for (int nt = 0; nt < 8; ++nt) {
        int kr = nt * 8 + g;
        float ae = 0.0f, ao = 0.0f;

        if constexpr (D_I == 64) {
            uint32_t b0_0, b1_0;
            ldmatrix_x2(b0_0, b1_0, &s_K[buf][nt * 8 + ldm_r][((lane >> 3) & 1) * 4]);
            uint32_t sfb0 = (lt == 0) ? s_Ksc[buf][kr][0] : 0u;
            if (m_active == 4) {
                float c0[4]={0,0,0,0}, c1[4]={0,0,0,0}, c2[4]={0,0,0,0}, c3[4]={0,0,0,0};
                #pragma unroll
                for (int m = 0; m < 4; ++m)
                    omma_sf_16864(c0[m], c1[m], c2[m], c3[m], q_a0[m][0], q_a1[m][0], q_a2[m][0], q_a3[m][0], b0_0, b1_0, q_sf[m][0], sfb0);
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float fw0, fw1;
                    bf16x2_to_f32x2(w01[m], fw0, fw1);
                    ae = __fmaf_rn(fw0, eval_a(c0[m]), __fmaf_rn(fw1, eval_a(c2[m]), ae));
                    ao = __fmaf_rn(fw0, eval_a(c1[m]), __fmaf_rn(fw1, eval_a(c3[m]), ao));
                }
            } else {
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    if (m < m_active) {
                        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                        omma_sf_16864(c0, c1, c2, c3, q_a0[m][0], q_a1[m][0], q_a2[m][0], q_a3[m][0], b0_0, b1_0, q_sf[m][0], sfb0);
                        float fw0, fw1;
                        bf16x2_to_f32x2(w01[m], fw0, fw1);
                        ae = __fmaf_rn(fw0, eval_a(c0), __fmaf_rn(fw1, eval_a(c2), ae));
                        ao = __fmaf_rn(fw0, eval_a(c1), __fmaf_rn(fw1, eval_a(c3), ao));
                    }
                }
            }
        } else {
            uint32_t b0_0, b1_0, b0_1, b1_1, b0_2, b1_2, b0_3, b1_3;
            ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_K[buf][nt * 8 + ldm_r][ldm_c]);
            ldmatrix_x4(b0_2, b1_2, b0_3, b1_3, &s_K[buf][nt * 8 + ldm_r][16 + ldm_c]);
            uint4 sfb4 = *reinterpret_cast<const uint4*>(&s_Ksc[buf][kr][0]);
            uint32_t sf0 = (lt == 0) ? sfb4.x : 0u;
            uint32_t sf1 = (lt == 0) ? sfb4.y : 0u;
            uint32_t sf2 = (lt == 0) ? sfb4.z : 0u;
            uint32_t sf3 = (lt == 0) ? sfb4.w : 0u;
            float c0[2]={0,0}, c1[2]={0,0}, c2[2]={0,0}, c3[2]={0,0};
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                if (m < m_active) {
                    omma_sf_16864(c0[m], c1[m], c2[m], c3[m], q_a0[m][0], q_a1[m][0], q_a2[m][0], q_a3[m][0], b0_0, b1_0, q_sf[m][0], sf0);
                    omma_sf_16864(c0[m], c1[m], c2[m], c3[m], q_a0[m][1], q_a1[m][1], q_a2[m][1], q_a3[m][1], b0_1, b1_1, q_sf[m][1], sf1);
                    omma_sf_16864(c0[m], c1[m], c2[m], c3[m], q_a0[m][2], q_a1[m][2], q_a2[m][2], q_a3[m][2], b0_2, b1_2, q_sf[m][2], sf2);
                    omma_sf_16864(c0[m], c1[m], c2[m], c3[m], q_a0[m][3], q_a1[m][3], q_a2[m][3], q_a3[m][3], b0_3, b1_3, q_sf[m][3], sf3);
                    float fw0, fw1;
                    bf16x2_to_f32x2(w01[m], fw0, fw1);
                    ae = __fmaf_rn(fw0, eval_a(c0[m]), __fmaf_rn(fw1, eval_a(c2[m]), ae));
                    ao = __fmaf_rn(fw0, eval_a(c1[m]), __fmaf_rn(fw1, eval_a(c3[m]), ao));
                }
            }
        }

        ae += __shfl_xor_sync(0xffffffffu, ae, 16);
        ao += __shfl_xor_sync(0xffffffffu, ao, 16);
        ae += __shfl_xor_sync(0xffffffffu, ae, 8);
        ao += __shfl_xor_sync(0xffffffffu, ao, 8);
        ae += __shfl_xor_sync(0xffffffffu, ae, 4);
        ao += __shfl_xor_sync(0xffffffffu, ao, 4);
        if (g == 0) {
            s_out[wid][nt * 8 + 2 * lt]     = ae;
            s_out[wid][nt * 8 + 2 * lt + 1] = ao;
        }
    }
}

__device__ __forceinline__ void flash_dsa_nvfp4_fill_tail(
    __half* __restrict__ scores_out,
    int q_rel, int B_k_chunk, int tail_start, int kb_end, int lane
) {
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

template <int D_I, bool RELU_ONLY>
__device__ __forceinline__ void flash_dsa_scores_nvfp4_impl(
    const uint8_t* __restrict__ q_data, // [T, H_pad, D_I/2]
    const uint8_t* __restrict__ q_sc, // [T, H_pad, D_I/16]
    const uint8_t* __restrict__ k_data, // [N_k, D_I/2]
    const uint8_t* __restrict__ k_sc, // [N_k, D_I/16]
    const __nv_bfloat16* __restrict__ w_I, // [T, w_stride] (nullable -> 1.0!)
    const int32_t* __restrict__ q_doc_ids, // [T] (opt)
    const int32_t* __restrict__ k_doc_ids, // [N_k] (opt)
    const int32_t* __restrict__ k_end_tok, // [N_k] (opt)
    const int32_t* __restrict__ k_beg_tok, // [N_k] (opt)
    const int32_t* __restrict__ prefix_end, // [T] (opt)
    __half* __restrict__ scores_out, // [B_q_chunk, B_k_chunk] FP16
    int T, int H_I, int H_real, int w_stride, int w_off, int N_k,
    int q_off, int B_q_chunk,
    int k_off, int B_k_chunk,
    int is_causal, int act_mode
) {
    ptx_pragma_mma_throughput();

    constexpr int K_STEPS  = D_I / 64;
    constexpr int K_U32    = D_I / 8;
    constexpr int K_U4     = K_U32 / 4;
    constexpr int S_PAD    = K_U32 + 4;
    constexpr int SC_U32   = K_STEPS;
    constexpr int MAX_MPIN = (D_I <= 128) ? 4 : 2;
    constexpr int MAX_HW   = MAX_MPIN * 16;

    __shared__ __align__(16) uint32_t s_K[2][64][S_PAD];
    __shared__ __align__(16) uint32_t s_Ksc[2][64][SC_U32];
    __shared__ float s_out[8][64];

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int lt   = lane & 3;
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
    k_per_blk = ((k_per_blk + 63) / 64) * 64;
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
        int act_end = (max_rel <= 0) ? 0 : (((max_rel + 63) / 64) * 64);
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
    uint32_t q_sf[MAX_MPIN][K_STEPS];
    uint32_t w01[MAX_MPIN];

    if (h_passes == 1) {
        const uint32_t* q32  = reinterpret_cast<const uint32_t*>(q_data);
        const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(q_sc);
        #pragma unroll
        for (int m = 0; m < MAX_MPIN; ++m) {
            int h0 = h0_base + m * 16;
            if (q_valid && h0 < H_I) {
                int64_t r0 = (int64_t)t_glob * H_I + h0 + g;
                int64_t r1 = r0 + 8;
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) {
                    q_a0[m][ks] = q32[r0 * K_U32 + ks * 8 + lt];
                    q_a1[m][ks] = q32[r1 * K_U32 + ks * 8 + lt];
                    q_a2[m][ks] = q32[r0 * K_U32 + ks * 8 + 4 + lt];
                    q_a3[m][ks] = q32[r1 * K_U32 + ks * 8 + 4 + lt];
                    q_sf[m][ks] = (lt < 2) ? qs32[((lt == 0) ? r0 : r1) * SC_U32 + ks] : 0u;
                }
                uint32_t u0 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, h0 + g,     H_real, w_stride, w_off));
                uint32_t u1 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, h0 + g + 8, H_real, w_stride, w_off));
                w01[m] = u0 | (u1 << 16);
            } else {
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) {
                    q_a0[m][ks] = 0u;
                    q_a1[m][ks] = 0u;
                    q_a2[m][ks] = 0u;
                    q_a3[m][ks] = 0u;
                    q_sf[m][ks] = 0u;
                }
                w01[m] = 0u;
            }
        }
    }

    const uint32_t* k32  = reinterpret_cast<const uint32_t*>(k_data);
    const uint32_t* ks32 = reinterpret_cast<const uint32_t*>(k_sc);

    auto eval_a = [&](float x) -> float {
        if constexpr (RELU_ONLY) return fmaxf(0.0f, x);
        else return eval_idx_act(x, act_mode);
    };

    auto issue_k_tile = [&](int b_idx, int kr_off) {
        int kg = k_off + kr_off;
        int kv = B_k_chunk - kr_off;
        if (kv > 64) kv = 64;
        if (kg + kv > N_k) kv = N_k - kg;
        if (kv <= 0) {
            idx_cp_async_commit();
            return;
        }
        if (is_causal && k_beg_tok != nullptr && k_beg_tok[kg] > max_pref_cta) {
            idx_cp_async_commit();
            return;
        }
        constexpr int TOT_U4 = 64 * K_U4;
        #pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 256) {
            int kr  = idx / K_U4;
            int kc4 = idx - kr * K_U4;
            uint32_t* dst = &s_K[b_idx][kr][kc4 * 4];
            if (kr < kv) {
                idx_cp_async_cg_16(dst, k32 + (int64_t)(kg + kr) * K_U32 + kc4 * 4);
            } else {
                dst[0] = 0u;
                dst[1] = 0u;
                dst[2] = 0u;
                dst[3] = 0u;
            }
        }
        if (tid < 64) {
            uint32_t* sdst = &s_Ksc[b_idx][tid][0];
            if (tid < kv) {
                const uint32_t* ssrc = ks32 + (int64_t)(kg + tid) * SC_U32;
                if constexpr (SC_U32 == 1)      idx_cp_async_ca_4(sdst, ssrc);
                else if constexpr (SC_U32 == 2) idx_cp_async_ca_8(sdst, ssrc);
                else                            idx_cp_async_cg_16(sdst, ssrc);
            } else {
                #pragma unroll
                for (int kc = 0; kc < SC_U32; ++kc) sdst[kc] = 0u;
            }
        }
        idx_cp_async_commit();
    };

    if (kb_start < kb_active_end) {
        int buf = 0;
        issue_k_tile(0, kb_start);
        idx_cp_async_wait_all();
        __syncthreads();

        for (int k_rel = kb_start; k_rel < kb_active_end; k_rel += 64) {
            int next_k = k_rel + 64;
            if (next_k < kb_active_end) issue_k_tile(buf ^ 1, next_k);

            int k_glob_base = k_off + k_rel;
            int k_valid_cnt = B_k_chunk - k_rel;
            if (k_valid_cnt > 64) k_valid_cnt = 64;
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
                        if (m_active == 4) {
                            #pragma unroll 1
                            for (int ng = 0; ng < 4; ++ng) {
                                int nt0 = ng * 2;
                                int nt1 = nt0 + 1;
                                uint32_t ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3;
                                ldmatrix_x4(ba0, ba1, ba2, ba3, &s_K[buf][nt0 * 8 + ldm_r][ldm_c]);
                                ldmatrix_x4(bb0, bb1, bb2, bb3, &s_K[buf][nt1 * 8 + ldm_r][ldm_c]);
                                uint2 sfa2 = *reinterpret_cast<const uint2*>(&s_Ksc[buf][nt0 * 8 + g][0]);
                                uint2 sfb2 = *reinterpret_cast<const uint2*>(&s_Ksc[buf][nt1 * 8 + g][0]);
                                uint32_t sf_a0 = (lt == 0) ? sfa2.x : 0u;
                                uint32_t sf_a1 = (lt == 0) ? sfa2.y : 0u;
                                uint32_t sf_b0 = (lt == 0) ? sfb2.x : 0u;
                                uint32_t sf_b1 = (lt == 0) ? sfb2.y : 0u;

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
                                #pragma unroll
                                for (int m = 0; m < 4; ++m) {
                                    omma_sf_16864(c0[m][0], c1[m][0], c2[m][0], c3[m][0], q_a0[m][0], q_a1[m][0], q_a2[m][0], q_a3[m][0], ba0, ba1, q_sf[m][0], sf_a0);
                                    omma_sf_16864(c0[m][1], c1[m][1], c2[m][1], c3[m][1], q_a0[m][0], q_a1[m][0], q_a2[m][0], q_a3[m][0], bb0, bb1, q_sf[m][0], sf_b0);
                                }
                                #pragma unroll
                                for (int m = 0; m < 4; ++m) {
                                    omma_sf_16864(c0[m][0], c1[m][0], c2[m][0], c3[m][0], q_a0[m][1], q_a1[m][1], q_a2[m][1], q_a3[m][1], ba2, ba3, q_sf[m][1], sf_a1);
                                    omma_sf_16864(c0[m][1], c1[m][1], c2[m][1], c3[m][1], q_a0[m][1], q_a1[m][1], q_a2[m][1], q_a3[m][1], bb2, bb3, q_sf[m][1], sf_b1);
                                }
                                #pragma unroll
                                for (int s = 0; s < 2; ++s) {
                                    float ae = 0.0f, ao = 0.0f;
                                    #pragma unroll
                                    for (int m = 0; m < 4; ++m) {
                                        float fw0, fw1;
                                        bf16x2_to_f32x2(w01[m], fw0, fw1);
                                        ae = __fmaf_rn(fw0, eval_a(c0[m][s]), __fmaf_rn(fw1, eval_a(c2[m][s]), ae));
                                        ao = __fmaf_rn(fw0, eval_a(c1[m][s]), __fmaf_rn(fw1, eval_a(c3[m][s]), ao));
                                    }
                                    ae += __shfl_xor_sync(0xffffffffu, ae, 16);
                                    ao += __shfl_xor_sync(0xffffffffu, ao, 16);
                                    ae += __shfl_xor_sync(0xffffffffu, ae, 8);
                                    ao += __shfl_xor_sync(0xffffffffu, ao, 8);
                                    ae += __shfl_xor_sync(0xffffffffu, ae, 4);
                                    ao += __shfl_xor_sync(0xffffffffu, ao, 4);
                                    if (g == 0) {
                                        s_out[wid][(nt0 + s) * 8 + 2 * lt]     = ae;
                                        s_out[wid][(nt0 + s) * 8 + 2 * lt + 1] = ao;
                                    }
                                }
                            }
                        } else {
                            #pragma unroll 1
                            for (int nt = 0; nt < 8; ++nt) {
                                int kr = nt * 8 + g;
                                float ae = 0.0f, ao = 0.0f;
                                uint32_t b0_0, b1_0, b0_1, b1_1;
                                ldmatrix_x4(b0_0, b1_0, b0_1, b1_1, &s_K[buf][nt * 8 + ldm_r][ldm_c]);
                                uint2 sfb2 = *reinterpret_cast<const uint2*>(&s_Ksc[buf][kr][0]);
                                uint32_t sfb0 = (lt == 0) ? sfb2.x : 0u;
                                uint32_t sfb1 = (lt == 0) ? sfb2.y : 0u;
                                #pragma unroll
                                for (int m = 0; m < 4; ++m) {
                                    if (m < m_active) {
                                        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                                        omma_sf_16864(c0, c1, c2, c3, q_a0[m][0], q_a1[m][0], q_a2[m][0], q_a3[m][0], b0_0, b1_0, q_sf[m][0], sfb0);
                                        omma_sf_16864(c0, c1, c2, c3, q_a0[m][1], q_a1[m][1], q_a2[m][1], q_a3[m][1], b0_1, b1_1, q_sf[m][1], sfb1);
                                        float fw0, fw1;
                                        bf16x2_to_f32x2(w01[m], fw0, fw1);
                                        ae = __fmaf_rn(fw0, eval_a(c0), __fmaf_rn(fw1, eval_a(c2), ae));
                                        ao = __fmaf_rn(fw0, eval_a(c1), __fmaf_rn(fw1, eval_a(c3), ao));
                                    }
                                }
                                ae += __shfl_xor_sync(0xffffffffu, ae, 16);
                                ao += __shfl_xor_sync(0xffffffffu, ao, 16);
                                ae += __shfl_xor_sync(0xffffffffu, ae, 8);
                                ao += __shfl_xor_sync(0xffffffffu, ao, 8);
                                ae += __shfl_xor_sync(0xffffffffu, ae, 4);
                                ao += __shfl_xor_sync(0xffffffffu, ao, 4);
                                if (g == 0) {
                                    s_out[wid][nt * 8 + 2 * lt]     = ae;
                                    s_out[wid][nt * 8 + 2 * lt + 1] = ao;
                                }
                            }
                        }
                    } else {
                        flash_dsa_nvfp4_d64_d256_tile<D_I, RELU_ONLY, S_PAD, SC_U32, MAX_MPIN, K_STEPS>(
                            s_K, s_Ksc, s_out, q_a0, q_a1, q_a2, q_a3, q_sf, w01,
                            buf, wid, lane, g, lt, ldm_r, ldm_c, m_active, act_mode
                        );
                    }
                } else {
                    const uint32_t* q32  = reinterpret_cast<const uint32_t*>(q_data);
                    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(q_sc);
                    for (int j = lane; j < 64; j += 32) s_out[wid][j] = 0.0f;
                    __syncwarp();
                    for (int hp = 0; hp < h_passes; ++hp) {
                        for (int m = 0; m < MAX_MPIN; ++m) {
                            int h0 = (hp * wpt + hw_idx) * MAX_HW + m * 16;
                            if (!q_valid || h0 >= H_I) continue;
                            int64_t r0 = (int64_t)t_glob * H_I + h0 + g;
                            int64_t r1 = r0 + 8;
                            float pw0, pw1;
                            uint32_t u0 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, h0 + g,     H_real, w_stride, w_off));
                            uint32_t u1 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, h0 + g + 8, H_real, w_stride, w_off));
                            bf16x2_to_f32x2(u0 | (u1 << 16), pw0, pw1);
                            #pragma unroll 1
                            for (int nt = 0; nt < 8; ++nt) {
                                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                                int kr = nt * 8 + g;
                                for (int ks = 0; ks < K_STEPS; ++ks) {
                                    uint32_t a0 = q32[r0 * K_U32 + ks * 8 + lt];
                                    uint32_t a1 = q32[r1 * K_U32 + ks * 8 + lt];
                                    uint32_t a2 = q32[r0 * K_U32 + ks * 8 + 4 + lt];
                                    uint32_t a3 = q32[r1 * K_U32 + ks * 8 + 4 + lt];
                                    uint32_t sfa = (lt < 2) ? qs32[((lt == 0) ? r0 : r1) * SC_U32 + ks] : 0u;
                                    uint32_t b0 = s_K[buf][kr][ks * 8 + lt];
                                    uint32_t b1 = s_K[buf][kr][ks * 8 + 4 + lt];
                                    uint32_t sfb = (lt == 0) ? s_Ksc[buf][kr][ks] : 0u;
                                    omma_sf_16864(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, sfb);
                                }
                                float ae = __fmaf_rn(pw0, eval_a(c0), pw1 * eval_a(c2));
                                float ao = __fmaf_rn(pw0, eval_a(c1), pw1 * eval_a(c3));
                                ae += __shfl_xor_sync(0xffffffffu, ae, 16);
                                ao += __shfl_xor_sync(0xffffffffu, ao, 16);
                                ae += __shfl_xor_sync(0xffffffffu, ae, 8);
                                ao += __shfl_xor_sync(0xffffffffu, ao, 8);
                                ae += __shfl_xor_sync(0xffffffffu, ae, 4);
                                ao += __shfl_xor_sync(0xffffffffu, ao, 4);
                                if (g == 0) {
                                    s_out[wid][nt * 8 + 2 * lt]     += ae;
                                    s_out[wid][nt * 8 + 2 * lt + 1] += ao;
                                }
                            }
                        }
                    }
                }

                if (wpt > 1) __syncthreads();
                else __syncwarp();

                if (hw_idx == 0 && q_valid) {
                    __half* out_row = scores_out + (int64_t)q_rel * B_k_chunk + k_rel;
                    int w_base = tok_in_cta * wpt;
                    bool fast_unmasked = (k_valid_cnt == 64)
                        && (q_doc_ids == nullptr || k_doc_ids == nullptr)
                        && (!is_causal || (k_beg_tok == nullptr && (k_glob_base + 63) <= q_lim))
                        && ((((uintptr_t)out_row) & 3u) == 0u);
                    if (fast_unmasked) {
                        int j0 = lane * 2;
                        float v0 = s_out[w_base][j0];
                        float v1 = s_out[w_base][j0 + 1];
                        if (wpt > 1) {
                            for (int w = 1; w < wpt; ++w) {
                                v0 += s_out[w_base + w][j0];
                                v1 += s_out[w_base + w][j0 + 1];
                            }
                        }
                        reinterpret_cast<__half2*>(out_row)[lane] = __floats2half2_rn(v0, v1);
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
                            } else {
                                float tot = s_out[w_base][j];
                                for (int w = 1; w < wpt; ++w) tot += s_out[w_base + w][j];
                                out_row[j] = __float2half(tot);
                            }
                        }
                    }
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
        flash_dsa_nvfp4_fill_tail(scores_out, q_rel, B_k_chunk, tail_start, kb_end, lane);
    }
}

#define DEFINE_NVFP4_IDX_KERNEL(NAME, DI, RELU_B) \
extern "C" __global__ __launch_bounds__(256, 2) void NAME( \
    const uint8_t* qd, const uint8_t* qs, const uint8_t* kd, const uint8_t* ks, \
    const __nv_bfloat16* w, const int32_t* qdoc, const int32_t* kdoc, \
    const int32_t* kend, const int32_t* kbeg, const int32_t* pref, \
    __half* out, int T, int H_I, int H_real, int w_stride, int w_off, int N_k, \
    int q_off, int Bq, int k_off, int Bk, int causal, int act_mode \
) { \
    flash_dsa_scores_nvfp4_impl<DI, RELU_B>(qd,qs,kd,ks,w,qdoc,kdoc,kend,kbeg,pref,out,T,H_I,H_real,w_stride,w_off,N_k,q_off,Bq,k_off,Bk,causal,act_mode); \
}

DEFINE_NVFP4_IDX_KERNEL(flash_dsa_scores_nvfp4_d64_relu,   64, true)
DEFINE_NVFP4_IDX_KERNEL(flash_dsa_scores_nvfp4_d128_relu, 128, true)
DEFINE_NVFP4_IDX_KERNEL(flash_dsa_scores_nvfp4_d256_relu, 256, true)
DEFINE_NVFP4_IDX_KERNEL(flash_dsa_scores_nvfp4_d64,        64, false)
DEFINE_NVFP4_IDX_KERNEL(flash_dsa_scores_nvfp4_d128,      128, false)
DEFINE_NVFP4_IDX_KERNEL(flash_dsa_scores_nvfp4_d256,      256, false)
