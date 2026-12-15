// SM121A (Blackwell GB10) Tensor Core Sparse Attention Indexer.
#include "indexer/idx_common.cuh"

extern "C" __global__ __launch_bounds__(256, 2) void hire_block_rerank_nvfp4_d128_kernel(
    const uint8_t* __restrict__ q_data,     // [T, H_pad, 64]
    const uint8_t* __restrict__ q_sc,       // [T, H_pad, 8]
    const uint8_t* __restrict__ k_data,     // [T, 64]
    const uint8_t* __restrict__ k_sc,       // [T, 8]
    const __nv_bfloat16* __restrict__ w_I,  // [T, H_real] (nullable)
    const int32_t* __restrict__ pool_idx,   // [T, B_cand]
    const int32_t* __restrict__ pool_beg,   // [N_p]
    const int32_t* __restrict__ pool_end,   // [N_p]
    const int32_t* __restrict__ q_doc_ids,  // [T] (opt)
    const int32_t* __restrict__ k_doc_ids,  // [T] (opt)
    const int32_t* __restrict__ prefix_end, // [T] (opt)
    __half* __restrict__ scores_out,        // [B_q, B_cand * P] FP16
    int32_t* __restrict__ tok_ids_out,      // [B_q, B_cand * P] int32
    int T, int H_I, int H_real, int N_k, int N_p, int B_cand, int P, int q_off, int is_causal, int act_mode
) {
    ptx_pragma_mma_throughput();
    __shared__ __align__(16) uint32_t s_Kw[8][16][20];
    __shared__ __align__(16) uint32_t s_Ksw[8][16][2];
    __shared__ float s_outw[8][16];

    int q_rel = blockIdx.x;
    int t_glob = q_off + q_rel;
    if (t_glob >= T) return;

    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g    = lane >> 2;
    int lt   = lane & 3;
    int ldm_r = lane & 7;
    int ldm_c = (lane >> 3) * 4;

    int q_doc  = (q_doc_ids != nullptr) ? q_doc_ids[t_glob] : 0;
    int q_pref = (prefix_end != nullptr) ? prefix_end[t_glob] : -1;
    int q_lim  = (q_pref > t_glob) ? q_pref : t_glob;

    const uint32_t* q32  = reinterpret_cast<const uint32_t*>(q_data);
    const uint32_t* qs32 = reinterpret_cast<const uint32_t*>(q_sc);
    const uint32_t* k32  = reinterpret_cast<const uint32_t*>(k_data);
    const uint32_t* ks32 = reinterpret_cast<const uint32_t*>(k_sc);

    int m_tot = (H_I + 15) >> 4;
    int m_pin = (m_tot <= 4) ? m_tot : 4;

    uint32_t qa0[4][2], qa1[4][2], qa2[4][2], qa3[4][2], qsf[4][2];
    uint32_t wb0[4], wb1[4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        if (m < m_pin) {
            int64_t r0 = (int64_t)t_glob * H_I + m * 16 + g;
            int64_t r1 = r0 + 8;
            #pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                qa0[m][ks] = q32[r0 * 16 + ks * 8 + lt];
                qa1[m][ks] = q32[r1 * 16 + ks * 8 + lt];
                qa2[m][ks] = q32[r0 * 16 + ks * 8 + 4 + lt];
                qa3[m][ks] = q32[r1 * 16 + ks * 8 + 4 + lt];
                qsf[m][ks] = (lt < 2) ? qs32[((lt == 0) ? r0 : r1) * 2 + ks] : 0u;
            }
            uint32_t u0 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, m * 16 + g,     H_real, H_real, 0));
            uint32_t u1 = static_cast<uint32_t>(load_head_weight_bf16(w_I, t_glob, m * 16 + g + 8, H_real, H_real, 0));
            wb0[m] = u0 | (u0 << 16);
            wb1[m] = u1 | (u1 << 16);
        } else {
            qa0[m][0]=qa1[m][0]=qa2[m][0]=qa3[m][0]=qsf[m][0]=0u;
            qa0[m][1]=qa1[m][1]=qa2[m][1]=qa3[m][1]=qsf[m][1]=0u;
            wb0[m]=0u; wb1[m]=0u;
        }
    }

    const int32_t* prow = pool_idx + (int64_t)t_glob * B_cand;
    int K_tot = B_cand * P;
    __half* orow  = scores_out  + (int64_t)q_rel * K_tot;
    int32_t* irow = tok_ids_out + (int64_t)q_rel * K_tot;

    bool pack2 = (P <= 8);
    int b_step = pack2 ? 16 : 8;
    int b_start = pack2 ? (wid * 2) : wid;

    for (int bi = b_start; bi < B_cand; bi += b_step) {
        int pid0 = prow[bi];
        int pb0 = (pid0 >= 0 && pid0 < N_p) ? pool_beg[pid0] : -1;
        int pe0 = (pid0 >= 0 && pid0 < N_p) ? pool_end[pid0] : -2;
        int cnt0 = (pb0 >= 0) ? (pe0 - pb0 + 1) : 0;
        if (cnt0 > P) cnt0 = P;

        int pb1 = -1, cnt1 = 0;
        if (pack2 && (bi + 1) < B_cand) {
            int pid1 = prow[bi + 1];
            pb1 = (pid1 >= 0 && pid1 < N_p) ? pool_beg[pid1] : -1;
            int pe1 = (pid1 >= 0 && pid1 < N_p) ? pool_end[pid1] : -2;
            cnt1 = (pb1 >= 0) ? (pe1 - pb1 + 1) : 0;
            if (cnt1 > P) cnt1 = P;
        }

        int ki = lane >> 1;
        int kh = lane & 1;
        int tid_k;
        bool valid_k;
        if (pack2) {
            int sub = ki >> 3;
            int loc = ki & 7;
            tid_k = (sub == 0) ? (pb0 + loc) : (pb1 + loc);
            int cc = (sub == 0) ? cnt0 : cnt1;
            valid_k = (loc < cc) && (tid_k >= 0) && (tid_k < N_k);
        } else {
            tid_k = pb0 + ki;
            valid_k = (ki < cnt0) && (tid_k >= 0) && (tid_k < N_k);
        }

        if (valid_k) {
            const uint4* src4 = reinterpret_cast<const uint4*>(k32 + (int64_t)tid_k * 16 + kh * 8);
            uint4* dst4 = reinterpret_cast<uint4*>(&s_Kw[wid][ki][kh * 8]);
            dst4[0] = src4[0];
            dst4[1] = src4[1];
            if (kh == 0) *reinterpret_cast<uint2*>(&s_Ksw[wid][ki][0]) = *reinterpret_cast<const uint2*>(ks32 + (int64_t)tid_k * 2);
        } else {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_Kw[wid][ki][kh * 8]);
            dst4[0] = make_uint4(0u, 0u, 0u, 0u); dst4[1] = make_uint4(0u, 0u, 0u, 0u);
            if (kh == 0) { s_Ksw[wid][ki][0] = 0u; s_Ksw[wid][ki][1] = 0u; }
        }
        __syncwarp();

        uint32_t ba0, ba1, ba2, ba3, bb0, bb1, bb2, bb3;
        ldmatrix_x4(ba0, ba1, ba2, ba3, &s_Kw[wid][ldm_r][ldm_c]);
        ldmatrix_x4(bb0, bb1, bb2, bb3, &s_Kw[wid][8 + ldm_r][ldm_c]);
        uint2 sfa2 = *reinterpret_cast<const uint2*>(&s_Ksw[wid][g][0]);
        uint2 sfb2 = *reinterpret_cast<const uint2*>(&s_Ksw[wid][8 + g][0]);
        uint32_t sf_a0 = (lt == 0) ? sfa2.x : 0u, sf_a1 = (lt == 0) ? sfa2.y : 0u;
        uint32_t sf_b0 = (lt == 0) ? sfb2.x : 0u, sf_b1 = (lt == 0) ? sfb2.y : 0u;

        float c0_r[4][2], c1_r[4][2], c2_r[4][2], c3_r[4][2];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            c0_r[m][0]=c1_r[m][0]=c2_r[m][0]=c3_r[m][0]=0.0f;
            c0_r[m][1]=c1_r[m][1]=c2_r[m][1]=c3_r[m][1]=0.0f;
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            omma_sf_16864(c0_r[m][0],c1_r[m][0],c2_r[m][0],c3_r[m][0], qa0[m][0],qa1[m][0],qa2[m][0],qa3[m][0], ba0,ba1, qsf[m][0], sf_a0);
            omma_sf_16864(c0_r[m][1],c1_r[m][1],c2_r[m][1],c3_r[m][1], qa0[m][0],qa1[m][0],qa2[m][0],qa3[m][0], bb0,bb1, qsf[m][0], sf_b0);
        }
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            omma_sf_16864(c0_r[m][0],c1_r[m][0],c2_r[m][0],c3_r[m][0], qa0[m][1],qa1[m][1],qa2[m][1],qa3[m][1], ba2,ba3, qsf[m][1], sf_a1);
            omma_sf_16864(c0_r[m][1],c1_r[m][1],c2_r[m][1],c3_r[m][1], qa0[m][1],qa1[m][1],qa2[m][1],qa3[m][1], bb2,bb3, qsf[m][1], sf_b1);
        }
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            if (act_mode == 0) {
                uint32_t acc = bf16x2_mul(f32x2_to_bf16x2_relu(c0_r[0][s], c1_r[0][s]), wb0[0]);
                acc = bf16x2_fma(f32x2_to_bf16x2_relu(c2_r[0][s], c3_r[0][s]), wb1[0], acc);
                #pragma unroll
                for (int m = 1; m < 4; ++m) {
                    acc = bf16x2_fma(f32x2_to_bf16x2_relu(c0_r[m][s], c1_r[m][s]), wb0[m], acc);
                    acc = bf16x2_fma(f32x2_to_bf16x2_relu(c2_r[m][s], c3_r[m][s]), wb1[m], acc);
                }
                acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 16));
                acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 8));
                acc = bf16x2_add(acc, __shfl_xor_sync(0xffffffffu, acc, 4));
                if (g == 0) {
                    float f0, f1; bf16x2_to_f32x2(acc, f0, f1);
                    s_outw[wid][s * 8 + 2 * lt]     = f0;
                    s_outw[wid][s * 8 + 2 * lt + 1] = f1;
                }
            } else {
                float ae = 0.0f, ao = 0.0f;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float fw0, fw1; bf16x2_to_f32x2((wb0[m] & 0xffffu) | (wb1[m] & 0xffff0000u), fw0, fw1);
                    ae = __fmaf_rn(fw0, eval_idx_act(c0_r[m][s], act_mode), __fmaf_rn(fw1, eval_idx_act(c2_r[m][s], act_mode), ae));
                    ao = __fmaf_rn(fw0, eval_idx_act(c1_r[m][s], act_mode), __fmaf_rn(fw1, eval_idx_act(c3_r[m][s], act_mode), ao));
                }
                ae += __shfl_xor_sync(0xffffffffu, ae, 16); ao += __shfl_xor_sync(0xffffffffu, ao, 16);
                ae += __shfl_xor_sync(0xffffffffu, ae, 8);  ao += __shfl_xor_sync(0xffffffffu, ao, 8);
                ae += __shfl_xor_sync(0xffffffffu, ae, 4);  ao += __shfl_xor_sync(0xffffffffu, ao, 4);
                if (g == 0) {
                    s_outw[wid][s * 8 + 2 * lt]     = ae;
                    s_outw[wid][s * 8 + 2 * lt + 1] = ao;
                }
            }
        }
        __syncwarp();
        if (pack2) {
            if (lane < P) {
                int out_c = bi * P + lane;
                int tk = pb0 + lane;
                bool ok = (lane < cnt0) && (tk >= 0) && (tk < N_k);
                if (ok && is_causal && tk > q_lim) ok = false;
                if (ok && q_doc_ids != nullptr && k_doc_ids != nullptr && k_doc_ids[tk] != q_doc) ok = false;
                orow[out_c] = ok ? __float2half(fminf(fmaxf(s_outw[wid][lane], -65504.0f), 65504.0f)) : __float2half(-65504.0f);
                irow[out_c] = ok ? tk : -1;
            } else if (lane >= 8 && lane < 8 + P && (bi + 1) < B_cand) {
                int loc = lane - 8;
                int out_c = (bi + 1) * P + loc;
                int tk = pb1 + loc;
                bool ok = (loc < cnt1) && (tk >= 0) && (tk < N_k);
                if (ok && is_causal && tk > q_lim) ok = false;
                if (ok && q_doc_ids != nullptr && k_doc_ids != nullptr && k_doc_ids[tk] != q_doc) ok = false;
                orow[out_c] = ok ? __float2half(fminf(fmaxf(s_outw[wid][lane], -65504.0f), 65504.0f)) : __float2half(-65504.0f);
                irow[out_c] = ok ? tk : -1;
            }
        } else if (lane < P) {
            int out_c = bi * P + lane;
            int tk = pb0 + lane;
            bool ok = (lane < cnt0) && (tk >= 0) && (tk < N_k);
            if (ok && is_causal && tk > q_lim) ok = false;
            if (ok && q_doc_ids != nullptr && k_doc_ids != nullptr && k_doc_ids[tk] != q_doc) ok = false;
            orow[out_c] = ok ? __float2half(fminf(fmaxf(s_outw[wid][lane], -65504.0f), 65504.0f)) : __float2half(-65504.0f);
            irow[out_c] = ok ? tk : -1;
        }
    }
}

extern "C" __global__ void gather_topk_from_cands_kernel(
    const int32_t* __restrict__ cand_idx,
    const int32_t* __restrict__ local_pos,
    int32_t* __restrict__ out_idx,
    int B_q, int K_cand, int K_out, int q_off
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)B_q * K_out;
    if (i >= tot) return;
    int q = (int)(i / K_out);
    int pos = local_pos[i];
    out_idx[i] = (pos >= 0 && pos < K_cand) ? cand_idx[(int64_t)(q_off + q) * K_cand + pos] : -1;
}
