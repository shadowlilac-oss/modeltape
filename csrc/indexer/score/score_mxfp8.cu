 // SM121A (Blackwell GB10) Tensor Core Sparse Attention Indexer.
#include "indexer/idx_common.cuh"

template <int D_I, bool RELU_ONLY>
__device__ __forceinline__ void flash_dsa_scores_mxfp8_impl(
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ q_sc,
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

    constexpr int K_STEPS  = D_I / 32;
    constexpr int K_U32    = D_I / 4;
    constexpr int K_U4     = K_U32 / 4;
    constexpr int S_PAD    = K_U32 + 4;
    constexpr int MAX_MPIN = (D_I <= 128) ? 2 : 1;
    constexpr int MAX_HW   = MAX_MPIN * 16;

    __shared__ __align__(16) uint32_t s_K[2][64][S_PAD];
    __shared__ __align__(8)  uint32_t s_Ksc32[2][64][2];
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
    uint32_t q_sf_p0[MAX_MPIN], q_sf_p1[MAX_MPIN];
    uint32_t w01[MAX_MPIN];

    if (h_passes == 1) {
        const uint32_t* q32 = reinterpret_cast<const uint32_t*>(q_data);
        #pragma unroll
        for (int m = 0; m < MAX_MPIN; ++m) {
            int h0 = h0_base + m * 16;
            q_sf_p0[m] = 0u;
            q_sf_p1[m] = 0u;
            if (q_valid && h0 < H_I) {
                int64_t r0 = (int64_t)t_glob * H_I + h0 + g;
                int64_t r1 = r0 + 8;
                #pragma unroll
                for (int ks = 0; ks < K_STEPS; ++ks) {
                    q_a0[m][ks] = q32[r0 * K_U32 + ks * 8 + lt];
                    q_a1[m][ks] = q32[r1 * K_U32 + ks * 8 + lt];
                    q_a2[m][ks] = q32[r0 * K_U32 + ks * 8 + 4 + lt];
                    q_a3[m][ks] = q32[r1 * K_U32 + ks * 8 + 4 + lt];
                }
                if (lt < 2) {
                    const uint8_t* ps = q_sc + ((lt == 0) ? r0 : r1) * K_STEPS;
                    #pragma unroll
                    for (int ks = 0; ks < (K_STEPS < 4 ? K_STEPS : 4); ++ks)
                        q_sf_p0[m] |= (static_cast<uint32_t>(ps[ks]) << (8 * ks));
                    if constexpr (K_STEPS > 4) {
                        #pragma unroll
                        for (int ks = 4; ks < K_STEPS; ++ks)
                            q_sf_p1[m] |= (static_cast<uint32_t>(ps[ks]) << (8 * (ks - 4)));
                    }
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
                }
                w01[m] = 0u;
            }
        }
    }

    const uint32_t* k32 = reinterpret_cast<const uint32_t*>(k_data);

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
            if (kr < kv) idx_cp_async_cg_16(dst, k32 + (int64_t)(kg + kr) * K_U32 + kc4 * 4);
            else {
                dst[0] = 0u;
                dst[1] = 0u;
                dst[2] = 0u;
                dst[3] = 0u;
            }
        }
        if (tid < 64) {
            uint32_t* sdst = &s_Ksc32[b_idx][tid][0];
            if (tid < kv) {
                const uint8_t* ssrc = k_sc + (int64_t)(kg + tid) * K_STEPS;
                if constexpr (K_STEPS == 2)      sdst[0] = static_cast<uint32_t>(ssrc[0]) | (static_cast<uint32_t>(ssrc[1]) << 8);
                else if constexpr (K_STEPS == 4) idx_cp_async_ca_4(sdst, ssrc);
                else                             idx_cp_async_ca_8(sdst, ssrc);
            } else {
                sdst[0] = 0u;
                sdst[1] = 0u;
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
                    #pragma unroll 1
                    for (int ng = 0; ng < 4; ++ng) {
                        int nt0 = ng * 2;
                        int nt1 = nt0 + 1;
                        int kr0 = nt0 * 8 + g;
                        int kr1 = nt1 * 8 + g;

                        uint32_t sfb0_p0 = (lt == 0) ? s_Ksc32[buf][kr0][0] : 0u;
                        uint32_t sfb1_p0 = (lt == 0) ? s_Ksc32[buf][kr1][0] : 0u;
                        uint32_t sfb0_p1 = 0u, sfb1_p1 = 0u;
                        if constexpr (K_STEPS > 4) {
                            sfb0_p1 = (lt == 0) ? s_Ksc32[buf][kr0][1] : 0u;
                            sfb1_p1 = (lt == 0) ? s_Ksc32[buf][kr1][1] : 0u;
                        }

                        float c0[MAX_MPIN][2], c1[MAX_MPIN][2], c2[MAX_MPIN][2], c3[MAX_MPIN][2];
                        #pragma unroll
                        for (int m = 0; m < MAX_MPIN; ++m) {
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
                        for (int kpair = 0; kpair < K_STEPS; kpair += 2) {
                            uint32_t ba0, ba1, ba2, ba3;
                            uint32_t bb0, bb1, bb2, bb3;
                            ldmatrix_x4(ba0, ba1, ba2, ba3, &s_K[buf][nt0 * 8 + ldm_r][kpair * 8 + ldm_c]);
                            ldmatrix_x4(bb0, bb1, bb2, bb3, &s_K[buf][nt1 * 8 + ldm_r][kpair * 8 + ldm_c]);

                            uint32_t sfb_a0 = ((kpair < 4 ? sfb0_p0 : sfb0_p1) >> (8 * (kpair & 3))) & 0xffu;
                            uint32_t sfb_a1 = ((kpair < 4 ? sfb0_p0 : sfb0_p1) >> (8 * ((kpair + 1) & 3))) & 0xffu;
                            uint32_t sfb_b0 = ((kpair < 4 ? sfb1_p0 : sfb1_p1) >> (8 * (kpair & 3))) & 0xffu;
                            uint32_t sfb_b1 = ((kpair < 4 ? sfb1_p0 : sfb1_p1) >> (8 * ((kpair + 1) & 3))) & 0xffu;

                            #pragma unroll
                            for (int m = 0; m < MAX_MPIN; ++m) {
                                uint32_t sfa0 = ((kpair < 4 ? q_sf_p0[m] : q_sf_p1[m]) >> (8 * (kpair & 3))) & 0xffu;
                                qmma_sf_16832(c0[m][0], c1[m][0], c2[m][0], c3[m][0], q_a0[m][kpair], q_a1[m][kpair], q_a2[m][kpair], q_a3[m][kpair], ba0, ba1, sfa0, sfb_a0);
                                qmma_sf_16832(c0[m][1], c1[m][1], c2[m][1], c3[m][1], q_a0[m][kpair], q_a1[m][kpair], q_a2[m][kpair], q_a3[m][kpair], bb0, bb1, sfa0, sfb_b0);
                            }
                            #pragma unroll
                            for (int m = 0; m < MAX_MPIN; ++m) {
                                uint32_t sfa1 = ((kpair < 4 ? q_sf_p0[m] : q_sf_p1[m]) >> (8 * ((kpair + 1) & 3))) & 0xffu;
                                qmma_sf_16832(c0[m][0], c1[m][0], c2[m][0], c3[m][0], q_a0[m][kpair+1], q_a1[m][kpair+1], q_a2[m][kpair+1], q_a3[m][kpair+1], ba2, ba3, sfa1, sfb_a1);
                                qmma_sf_16832(c0[m][1], c1[m][1], c2[m][1], c3[m][1], q_a0[m][kpair+1], q_a1[m][kpair+1], q_a2[m][kpair+1], q_a3[m][kpair+1], bb2, bb3, sfa1, sfb_b1);
                            }
                        }

                        #pragma unroll
                        for (int s = 0; s < 2; ++s) {
                            float ae = 0.0f, ao = 0.0f;
                            #pragma unroll
                            for (int m = 0; m < MAX_MPIN; ++m) {
                                if (m < m_active) {
                                    float fw0, fw1;
                                    bf16x2_to_f32x2(w01[m], fw0, fw1);
                                    ae = __fmaf_rn(fw0, eval_a(c0[m][s]), __fmaf_rn(fw1, eval_a(c2[m][s]), ae));
                                    ao = __fmaf_rn(fw0, eval_a(c1[m][s]), __fmaf_rn(fw1, eval_a(c3[m][s]), ao));
                                }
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
                    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(q_data);
                    for (int j = lane; j < 64; j += 32) s_out[wid][j] = 0.0f;
                    __syncwarp();
                    for (int hp = 0; hp < h_passes; ++hp) {
                        for (int m = 0; m < MAX_MPIN; ++m) {
                            int h0 = (hp * wpt + hw_idx) * MAX_HW + m * 16;
                            if (!q_valid || h0 >= H_I) continue;
                            int64_t r0 = (int64_t)t_glob * H_I + h0 + g;
                            int64_t r1 = r0 + 8;
                            uint32_t u0 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, h0 + g,     H_real, w_stride, w_off));
                            uint32_t u1 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, h0 + g + 8, H_real, w_stride, w_off));
                            float pw0, pw1;
                            bf16x2_to_f32x2(u0 | (u1 << 16), pw0, pw1);
                            const uint8_t* ps = q_sc + ((lt == 0) ? r0 : r1) * K_STEPS;
                            #pragma unroll 1
                            for (int nt = 0; nt < 8; ++nt) {
                                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                                int kr = nt * 8 + g;
                                uint32_t sfb_p0 = (lt == 0) ? s_Ksc32[buf][kr][0] : 0u;
                                uint32_t sfb_p1 = (lt == 0 && K_STEPS > 4) ? s_Ksc32[buf][kr][1] : 0u;
                                for (int ks = 0; ks < K_STEPS; ++ks) {
                                    uint32_t a0 = q32[r0 * K_U32 + ks * 8 + lt];
                                    uint32_t a1 = q32[r1 * K_U32 + ks * 8 + lt];
                                    uint32_t a2 = q32[r0 * K_U32 + ks * 8 + 4 + lt];
                                    uint32_t a3 = q32[r1 * K_U32 + ks * 8 + 4 + lt];
                                    uint32_t b0 = s_K[buf][kr][ks * 8 + lt];
                                    uint32_t b1 = s_K[buf][kr][ks * 8 + 4 + lt];
                                    uint32_t sfa = (lt < 2) ? static_cast<uint32_t>(ps[ks]) : 0u;
                                    uint32_t sfb = ((ks < 4 ? sfb_p0 : sfb_p1) >> (8 * (ks & 3))) & 0xffu;
                                    qmma_sf_16832(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, sfa, sfb);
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

#define DEFINE_MXFP8_IDX_KERNEL(NAME, DI, RELU_B, LB) \
extern "C" __global__ LB void NAME( \
    const uint8_t* qd, const uint8_t* qs, const uint8_t* kd, const uint8_t* ks, \
    const __nv_bfloat16* w, const int32_t* qdoc, const int32_t* kdoc, \
    const int32_t* kend, const int32_t* kbeg, const int32_t* pref, \
    __half* out, int T, int H_I, int H_real, int w_stride, int w_off, int N_k, \
    int q_off, int Bq, int k_off, int Bk, int causal, int act_mode \
) { \
    flash_dsa_scores_mxfp8_impl<DI, RELU_B>(qd,qs,kd,ks,w,qdoc,kdoc,kend,kbeg,pref,out,T,H_I,H_real,w_stride,w_off,N_k,q_off,Bq,k_off,Bk,causal,act_mode); \
}

DEFINE_MXFP8_IDX_KERNEL(flash_dsa_scores_mxfp8_d64_relu,   64, true,  __launch_bounds__(256, 2))
DEFINE_MXFP8_IDX_KERNEL(flash_dsa_scores_mxfp8_d128_relu, 128, true,  __launch_bounds__(256, 2))
DEFINE_MXFP8_IDX_KERNEL(flash_dsa_scores_mxfp8_d256_relu, 256, true, )
DEFINE_MXFP8_IDX_KERNEL(flash_dsa_scores_mxfp8_d64,        64, false, __launch_bounds__(256, 2))
DEFINE_MXFP8_IDX_KERNEL(flash_dsa_scores_mxfp8_d128,      128, false, __launch_bounds__(256, 2))
DEFINE_MXFP8_IDX_KERNEL(flash_dsa_scores_mxfp8_d256,      256, false, )
