// SM121A (Blackwell GB10) Tensor Core Sparse Attention Indexer.
#include "indexer/idx_common.cuh"

extern "C" __global__ void dsa_sparse_kl_fwd_kernel(
    const __nv_bfloat16* __restrict__ q_I,
    const __nv_bfloat16* __restrict__ k_I,
    const __nv_bfloat16* __restrict__ w_I,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ p_teacher,
    float* __restrict__ scores_sel,       // nullable [T, K]
    float* __restrict__ g_I_out,          // [T, K]
    float* __restrict__ loss_per_tok,     // nullable [T]
    float* __restrict__ loss_scalar_out,  // nullable [1] (zeroed before launch; receives mean KL!)
    int T, int H_I, int D_I, int N_k, int K, float inv_T, float score_scale, int act_mode
) {
    int t = blockIdx.x;
    if (t >= T) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int lt   = lane & 3;
    int nw   = blockDim.x >> 5;

    int D_pad = ((D_I + 15) / 16) * 16;
    int S_STR = D_pad + 8;
    int H_tile_pad = ((H_I < 64 ? H_I : 64) + 15) / 16 * 16;

    extern __shared__ __align__(16) uint8_t s_raw[];
    size_t q_bytes = (size_t)H_tile_pad * S_STR * 2;
    size_t k_bytes = (size_t)32 * S_STR * 2;
    size_t w_bytes = (size_t)((H_I + 3) / 4) * 16;
    uint16_t* s_Q = reinterpret_cast<uint16_t*>(s_raw);
    uint16_t* s_K = reinterpret_cast<uint16_t*>(s_raw + q_bytes);
    float* s_w    = reinterpret_cast<float*>(s_raw + q_bytes + k_bytes);
    float* s_sc   = reinterpret_cast<float*>(s_raw + q_bytes + k_bytes + w_bytes);

    __shared__ int32_t s_idx_t[32];
    __shared__ float s_wr[16];
    __shared__ float s_lse;

    for (int j = tid; j < H_I; j += 128) s_w[j] = (w_I != nullptr) ? __bfloat162float(w_I[(int64_t)t * H_I + j]) : 1.0f;
    for (int m = tid; m < K; m += 128) s_sc[m] = 0.0f;
    __syncthreads();

    const int32_t* idx_row = topk_idx + (int64_t)t * K;
    const uint16_t* q_tok  = reinterpret_cast<const uint16_t*>(q_I + (int64_t)t * H_I * D_I);
    const uint16_t* k_base = reinterpret_cast<const uint16_t*>(k_I);

    bool vec8_q = ((D_I & 7) == 0) && (D_I == D_pad) && ((((uintptr_t)q_tok) & 15u) == 0u);
    bool vec8_k = ((D_I & 7) == 0) && (D_I == D_pad) && ((((uintptr_t)k_base) & 15u) == 0u);
    int d_v8 = D_pad >> 3;

    for (int h_blk = 0; h_blk < H_I; h_blk += 64) {
        int h_cnt = H_I - h_blk;
        if (h_cnt > 64) h_cnt = 64;
        int h_pad = ((h_cnt + 15) / 16) * 16;

        if (vec8_q) {
            int tot_v = h_pad * d_v8;
            for (int i = tid; i < tot_v; i += 128) {
                int r = i / d_v8;
                int c8 = i - r * d_v8;
                uint4* dst = reinterpret_cast<uint4*>(s_Q + r * S_STR + c8 * 8);
                if (r < h_cnt) *dst = *reinterpret_cast<const uint4*>(q_tok + (int64_t)(h_blk + r) * D_I + c8 * 8);
                else *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            int tot = h_pad * D_pad;
            for (int i = tid; i < tot; i += 128) {
                int r = i / D_pad;
                int c = i - r * D_pad;
                s_Q[r * S_STR + c] = (r < h_cnt && c < D_I) ? q_tok[(int64_t)(h_blk + r) * D_I + c] : 0u;
            }
        }
        __syncthreads();

        for (int m0 = 0; m0 < K; m0 += 32) {
            if (tid < 32) {
                int m = m0 + tid;
                int s = (m < K) ? idx_row[m] : -1;
                s_idx_t[tid] = (s >= 0 && s < N_k) ? s : -1;
            }
            __syncthreads();

            if (vec8_k) {
                int tot_v = 32 * d_v8;
                for (int i = tid; i < tot_v; i += 128) {
                    int r = i / d_v8;
                    int c8 = i - r * d_v8;
                    int s = s_idx_t[r];
                    uint4* dst = reinterpret_cast<uint4*>(s_K + r * S_STR + c8 * 8);
                    if (s >= 0) *dst = *reinterpret_cast<const uint4*>(k_base + (int64_t)s * D_I + c8 * 8);
                    else *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                int tot = 32 * D_pad;
                for (int i = tid; i < tot; i += 128) {
                    int r = i / D_pad;
                    int c = i - r * D_pad;
                    int s = s_idx_t[r];
                    s_K[r * S_STR + c] = (s >= 0 && c < D_I) ? k_base[(int64_t)s * D_I + c] : 0u;
                }
            }
            __syncthreads();

            int m_base = wid * 8;
            float ae = 0.0f, ao = 0.0f;
            int ldm_ar = (lane & 7) + ((lane & 8) ? 8 : 0);
            int ldm_ac = (lane & 16) ? 8 : 0;
            int ldm_br = lane & 7;
            int ldm_bc = ((lane >> 3) & 1) * 8;

            for (int hr = 0; hr < h_pad; hr += 16) {
                float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                for (int ks = 0; ks < D_pad; ks += 16) {
                    uint32_t a0, a1, a2, a3, b0, b1;
                    ldmatrix_x4(a0, a1, a2, a3, s_Q + (hr + ldm_ar) * S_STR + ks + ldm_ac);
                    ldmatrix_x2(b0, b1, s_K + (m_base + ldm_br) * S_STR + ks + ldm_bc);
                    mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
                }
                float w0 = (h_blk + hr + g < H_I) ? s_w[h_blk + hr + g] : 0.0f;
                float w1 = (h_blk + hr + g + 8 < H_I) ? s_w[h_blk + hr + g + 8] : 0.0f;
                ae = __fmaf_rn(w0, eval_idx_act(c0, act_mode), __fmaf_rn(w1, eval_idx_act(c2, act_mode), ae));
                ao = __fmaf_rn(w0, eval_idx_act(c1, act_mode), __fmaf_rn(w1, eval_idx_act(c3, act_mode), ao));
            }

            ae += __shfl_xor_sync(0xffffffffu, ae, 16); ao += __shfl_xor_sync(0xffffffffu, ao, 16);
            ae += __shfl_xor_sync(0xffffffffu, ae, 8);  ao += __shfl_xor_sync(0xffffffffu, ao, 8);
            ae += __shfl_xor_sync(0xffffffffu, ae, 4);  ao += __shfl_xor_sync(0xffffffffu, ao, 4);

            if (g == 0) {
                int le = m_base + 2 * lt;
                int lo = le + 1;
                if (m0 + le < K) {
                    if (s_idx_t[le] >= 0) s_sc[m0 + le] += ae;
                    else if (h_blk == 0)  s_sc[m0 + le] = -1e30f;
                }
                if (m0 + lo < K) {
                    if (s_idx_t[lo] >= 0) s_sc[m0 + lo] += ao;
                    else if (h_blk == 0)  s_sc[m0 + lo] = -1e30f;
                }
            }
            __syncthreads();
        }
    }

    float loc_max = -1e30f;
    for (int m = tid; m < K; m += 128) {
        float sc = s_sc[m];
        if (sc > -1e20f) {
            sc *= score_scale;
            s_sc[m] = sc;
            loc_max = fmaxf(loc_max, sc);
        }
    }
    float wm = warp_reduce_max(loc_max);
    if (lane == 0) s_wr[wid] = wm;
    __syncthreads();
    if (tid == 0) {
        float mx = -1e30f;
        for (int w = 0; w < nw; ++w) mx = fmaxf(mx, s_wr[w]);
        s_wr[0] = mx;
    }
    __syncthreads();
    float mx = s_wr[0];

    float loc_se = 0.0f;
    for (int m = tid; m < K; m += 128) {
        float sc = s_sc[m];
        if (sc > -1e20f) loc_se += fast_ex2_f32((sc - mx) * LOG2E_F);
    }
    float wse = warp_reduce_sum(loc_se);
    if (lane == 0) s_wr[wid] = wse;
    __syncthreads();
    if (tid == 0) {
        float se = 0.0f;
        for (int w = 0; w < nw; ++w) se += s_wr[w];
        s_lse = mx + idx_fast_lg2_f32(fmaxf(se, 1e-30f)) * IDX_LN2_F;
    }
    __syncthreads();

    float lse = s_lse;
    float loc_kl = 0.0f;
    const float* pt_row = p_teacher + (int64_t)t * K;
    float* sc_out = (scores_sel != nullptr) ? (scores_sel + (int64_t)t * K) : nullptr;
    float* gi_out = g_I_out + (int64_t)t * K;
    for (int m = tid; m < K; m += 128) {
        float sc = s_sc[m];
        if (sc_out != nullptr) sc_out[m] = sc;
        if (sc > -1e20f) {
            float log_q = sc - lse;
            float q_prob = fast_ex2_f32(log_q * LOG2E_F);
            float pt = pt_row[m];
            if (pt > 1e-12f) loc_kl += pt * (logf(pt) - log_q);
            gi_out[m] = (q_prob - pt) * inv_T * score_scale;
        } else {
            gi_out[m] = 0.0f;
        }
    }
    float wkl = warp_reduce_sum(loc_kl);
    if (lane == 0) s_wr[wid] = wkl;
    __syncthreads();
    if (tid == 0) {
        float tot_kl = 0.0f;
        for (int w = 0; w < nw; ++w) tot_kl += s_wr[w];
        if (loss_per_tok != nullptr) loss_per_tok[t] = tot_kl;
        if (loss_scalar_out != nullptr) atomicAdd(loss_scalar_out, tot_kl * inv_T);
    }
}

extern "C" __global__ void dsa_sparse_kl_bwd_kernel(
    const __nv_bfloat16* __restrict__ q_I,
    const __nv_bfloat16* __restrict__ k_I,
    const __nv_bfloat16* __restrict__ w_I,
    const int32_t* __restrict__ topk_idx,
    const float* __restrict__ g_I,
    const float* __restrict__ d_loss_ptr,   // GPU scalar f32[1] (100% CUDA-Graph safe!)
    __nv_bfloat16* __restrict__ dq_I,       // nullable [T, H_I, D_I]
    float* __restrict__ dk_I_f32,           // nullable [N_k, D_I] (zeroed before launch)
    __nv_bfloat16* __restrict__ dw_I,       // nullable [T, H_I]
    int T, int H_I, int D_I, int N_k, int K, int act_mode
) {
    int t = blockIdx.x;
    if (t >= T) return;
    float d_loss = (d_loss_ptr != nullptr) ? d_loss_ptr[0] : 1.0f;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int g    = lane >> 2;
    int lt   = lane & 3;

    int D_pad = ((D_I + 15) / 16) * 16;
    int S_STR = D_pad + 8;

    extern __shared__ __align__(16) uint8_t s_raw[];
    size_t q_bytes = (size_t)16 * S_STR * 2;
    uint16_t* s_Q = reinterpret_cast<uint16_t*>(s_raw);
    uint16_t* s_K = reinterpret_cast<uint16_t*>(s_raw + q_bytes);

    __shared__ __align__(16) uint16_t s_G[16][40];
    __shared__ __align__(16) uint16_t s_GT[32][24];
    __shared__ int32_t s_idx_t[32];
    __shared__ float   s_gm_t[32];
    __shared__ float   s_w16[16];
    __shared__ float   s_dw_red[4][16];

    const int32_t* idx_row = topk_idx + (int64_t)t * K;
    const float* g_row     = g_I + (int64_t)t * K;
    const uint16_t* q_tok  = reinterpret_cast<const uint16_t*>(q_I + (int64_t)t * H_I * D_I);
    const uint16_t* k_base = reinterpret_cast<const uint16_t*>(k_I);

    bool vec8_q = ((D_I & 7) == 0) && (D_I == D_pad) && ((((uintptr_t)q_tok) & 15u) == 0u);
    bool vec8_k = ((D_I & 7) == 0) && (D_I == D_pad) && ((((uintptr_t)k_base) & 15u) == 0u);
    int d_v8    = D_pad >> 3;
    int nt_tot  = D_pad >> 3;
    int nt_warp = (nt_tot + 3) >> 2;

    int ldm_ar  = (lane & 7) + ((lane & 8) ? 8 : 0);
    int ldm_ac  = (lane & 16) ? 8 : 0;
    int ldm_br  = lane & 7;
    int ldm_bc  = ((lane >> 3) & 1) * 8;
    int ldm_tr  = (lane & 7) + ((lane & 8) ? 8 : 0);

    for (int h0 = 0; h0 < H_I; h0 += 16) {
        int h_cnt = H_I - h0;
        if (h_cnt > 16) h_cnt = 16;

        if (tid < 16) s_w16[tid] = (tid < h_cnt) ? ((w_I != nullptr) ? __bfloat162float(w_I[(int64_t)t * H_I + h0 + tid]) : 1.0f) : 0.0f;

        if (vec8_q) {
            int tot_v = 16 * d_v8;
            for (int i = tid; i < tot_v; i += 128) {
                int r = i / d_v8;
                int c8 = i - r * d_v8;
                uint4* dst = reinterpret_cast<uint4*>(s_Q + r * S_STR + c8 * 8);
                if (r < h_cnt) *dst = *reinterpret_cast<const uint4*>(q_tok + (int64_t)(h0 + r) * D_I + c8 * 8);
                else *dst = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            int tot = 16 * D_pad;
            for (int i = tid; i < tot; i += 128) {
                int r = i / D_pad;
                int c = i - r * D_pad;
                s_Q[r * S_STR + c] = (r < h_cnt && c < D_I) ? q_tok[(int64_t)(h0 + r) * D_I + c] : 0u;
            }
        }
        __syncthreads();

        float dq0[8] = {0,0,0,0,0,0,0,0};
        float dq1[8] = {0,0,0,0,0,0,0,0};
        float dq2[8] = {0,0,0,0,0,0,0,0};
        float dq3[8] = {0,0,0,0,0,0,0,0};
        float dw0 = 0.0f, dw1 = 0.0f;

        float w_r0 = s_w16[g];
        float w_r1 = s_w16[g + 8];

        for (int m0 = 0; m0 < K; m0 += 32) {
            if (tid < 32) {
                int m = m0 + tid;
                if (m < K) {
                    int s = idx_row[m];
                    if (s >= 0 && s < N_k) { s_idx_t[tid] = s; s_gm_t[tid] = g_row[m] * d_loss; }
                    else { s_idx_t[tid] = -1; s_gm_t[tid] = 0.0f; }
                } else {
                    s_idx_t[tid] = -1; s_gm_t[tid] = 0.0f;
                }
            }
            __syncthreads();

            if (vec8_k) {
                int tot_v = 32 * d_v8;
                for (int i = tid; i < tot_v; i += 128) {
                    int r = i / d_v8;
                    int c8 = i - r * d_v8;
                    int s = s_idx_t[r];
                    uint4* dst = reinterpret_cast<uint4*>(s_K + r * S_STR + c8 * 8);
                    if (s >= 0) *dst = *reinterpret_cast<const uint4*>(k_base + (int64_t)s * D_I + c8 * 8);
                    else *dst = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                int tot = 32 * D_pad;
                for (int i = tid; i < tot; i += 128) {
                    int r = i / D_pad;
                    int c = i - r * D_pad;
                    int s = s_idx_t[r];
                    s_K[r * S_STR + c] = (s >= 0 && c < D_I) ? k_base[(int64_t)s * D_I + c] : 0u;
                }
            }
            __syncthreads();

            int m_base = wid * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            for (int ks = 0; ks < D_pad; ks += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, s_Q + ldm_ar * S_STR + ks + ldm_ac);
                ldmatrix_x2(b0, b1, s_K + (m_base + ldm_br) * S_STR + ks + ldm_bc);
                mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int me = m_base + 2 * lt;
            int mo = me + 1;
            float gme = s_gm_t[me];
            float gmo = s_gm_t[mo];
            float av0, ag0, av1, ag1, av2, ag2, av3, ag3;
            eval_idx_act_grad(c0, act_mode, av0, ag0);
            eval_idx_act_grad(c1, act_mode, av1, ag1);
            eval_idx_act_grad(c2, act_mode, av2, ag2);
            eval_idx_act_grad(c3, act_mode, av3, ag3);
            dw0 = __fmaf_rn(gme, av0, __fmaf_rn(gmo, av1, dw0));
            dw1 = __fmaf_rn(gme, av2, __fmaf_rn(gmo, av3, dw1));

            uint16_t ge0 = __bfloat16_as_ushort(__float2bfloat16(gme * w_r0 * ag0));
            uint16_t go0 = __bfloat16_as_ushort(__float2bfloat16(gmo * w_r0 * ag1));
            uint16_t ge1 = __bfloat16_as_ushort(__float2bfloat16(gme * w_r1 * ag2));
            uint16_t go1 = __bfloat16_as_ushort(__float2bfloat16(gmo * w_r1 * ag3));
            s_G[g][me]      = ge0; s_G[g][mo]      = go0;
            s_G[g + 8][me]  = ge1; s_G[g + 8][mo]  = go1;
            s_GT[me][g]     = ge0; s_GT[mo][g]     = go0;
            s_GT[me][g + 8] = ge1; s_GT[mo][g + 8] = go1;
            __syncthreads();

            uint32_t ga0_0, ga1_0, ga2_0, ga3_0;
            uint32_t ga0_1, ga1_1, ga2_1, ga3_1;
            ldmatrix_x4(ga0_0, ga1_0, ga2_0, ga3_0, &s_G[ldm_ar][ldm_ac]);
            ldmatrix_x4(ga0_1, ga1_1, ga2_1, ga3_1, &s_G[ldm_ar][16 + ldm_ac]);

            #pragma unroll
            for (int nl = 0; nl < 8; ++nl) {
                if (nl < nt_warp) {
                    int n_base = (wid * nt_warp + nl) * 8;
                    if (n_base < D_pad) {
                        uint32_t b0, b1;
                        ldmatrix_x2_trans(b0, b1, s_K + ldm_tr * S_STR + n_base);
                        mma_m16n8k16_bf16(dq0[nl], dq1[nl], dq2[nl], dq3[nl], ga0_0, ga1_0, ga2_0, ga3_0, b0, b1);
                        ldmatrix_x2_trans(b0, b1, s_K + (16 + ldm_tr) * S_STR + n_base);
                        mma_m16n8k16_bf16(dq0[nl], dq1[nl], dq2[nl], dq3[nl], ga0_1, ga1_1, ga2_1, ga3_1, b0, b1);
                    }
                }
            }

            #pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                uint32_t ta0, ta1, ta2, ta3;
                ldmatrix_x4(ta0, ta1, ta2, ta3, &s_GT[mt * 16 + ldm_ar][ldm_ac]);
                int s0 = s_idx_t[mt * 16 + g];
                int s1 = s_idx_t[mt * 16 + g + 8];
                for (int nl = 0; nl < nt_warp; ++nl) {
                    int n_base = (wid * nt_warp + nl) * 8;
                    if (n_base < D_pad) {
                        uint32_t b0, b1;
                        ldmatrix_x2_trans(b0, b1, s_Q + ldm_tr * S_STR + n_base);
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        mma_m16n8k16_bf16(d0, d1, d2, d3, ta0, ta1, ta2, ta3, b0, b1);

                        float r0_2 = __shfl_xor_sync(0xffffffffu, d0, 1);
                        float r0_3 = __shfl_xor_sync(0xffffffffu, d1, 1);
                        float r1_2 = __shfl_xor_sync(0xffffffffu, d2, 1);
                        float r1_3 = __shfl_xor_sync(0xffffffffu, d3, 1);
                        if ((lt & 1) == 0 && dk_I_f32 != nullptr) {
                            int col = n_base + 2 * lt;
                            if (s0 >= 0 && col < D_I) {
                                float* dst0 = dk_I_f32 + (int64_t)s0 * D_I + col;
                                if (col + 3 < D_I && ((((uintptr_t)dst0) & 15u) == 0u)) {
                                    red_global_add_f32x4(dst0, d0, d1, r0_2, r0_3);
                                } else {
                                    if (col + 0 < D_I) atomicAdd(dst0 + 0, d0);
                                    if (col + 1 < D_I) atomicAdd(dst0 + 1, d1);
                                    if (col + 2 < D_I) atomicAdd(dst0 + 2, r0_2);
                                    if (col + 3 < D_I) atomicAdd(dst0 + 3, r0_3);
                                }
                            }
                            if (s1 >= 0 && col < D_I) {
                                float* dst1 = dk_I_f32 + (int64_t)s1 * D_I + col;
                                if (col + 3 < D_I && ((((uintptr_t)dst1) & 15u) == 0u)) {
                                    red_global_add_f32x4(dst1, d2, d3, r1_2, r1_3);
                                } else {
                                    if (col + 0 < D_I) atomicAdd(dst1 + 0, d2);
                                    if (col + 1 < D_I) atomicAdd(dst1 + 1, d3);
                                    if (col + 2 < D_I) atomicAdd(dst1 + 2, r1_2);
                                    if (col + 3 < D_I) atomicAdd(dst1 + 3, r1_3);
                                }
                            }
                        }
                    }
                }
            }
            __syncthreads();
        }

        if (dq_I != nullptr) {
            #pragma unroll
            for (int nl = 0; nl < 8; ++nl) {
                if (nl < nt_warp) {
                    int n_base = (wid * nt_warp + nl) * 8;
                    int col = n_base + 2 * lt;
                    if (col < D_I) {
                        if (h0 + g < H_I) {
                            __nv_bfloat16* p0 = dq_I + ((int64_t)t * H_I + h0 + g) * D_I + col;
                            p0[0] = __float2bfloat16(dq0[nl]);
                            if (col + 1 < D_I) p0[1] = __float2bfloat16(dq1[nl]);
                        }
                        if (h0 + g + 8 < H_I) {
                            __nv_bfloat16* p1 = dq_I + ((int64_t)t * H_I + h0 + g + 8) * D_I + col;
                            p1[0] = __float2bfloat16(dq2[nl]);
                            if (col + 1 < D_I) p1[1] = __float2bfloat16(dq3[nl]);
                        }
                    }
                }
            }
        }

        dw0 += __shfl_xor_sync(0xffffffffu, dw0, 2); dw0 += __shfl_xor_sync(0xffffffffu, dw0, 1);
        dw1 += __shfl_xor_sync(0xffffffffu, dw1, 2); dw1 += __shfl_xor_sync(0xffffffffu, dw1, 1);
        if (lt == 0) { s_dw_red[wid][g] = dw0; s_dw_red[wid][g + 8] = dw1; }
        __syncthreads();
        if (tid < 16 && (h0 + tid) < H_I && dw_I != nullptr) {
            float tot_dw = s_dw_red[0][tid] + s_dw_red[1][tid] + s_dw_red[2][tid] + s_dw_red[3][tid];
            dw_I[(int64_t)t * H_I + h0 + tid] = __float2bfloat16(tot_dw);
        }
        __syncthreads();
    }
}
