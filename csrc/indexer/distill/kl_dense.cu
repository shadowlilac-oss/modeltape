// SM121A (Blackwell GB10) Tensor Core Sparse Attention Indexer.
#include "indexer/idx_common.cuh"

__device__ __forceinline__ void dense_kl_load_tile_bf16(
    const uint16_t* base, int64_t row_off, int64_t row_stride_elems,
    int n_rows, int valid_rows, int D_in, int D_pad, int S_STR,
    uint16_t* smem_dst, int tid
) {
    int tot = n_rows * D_pad;
    bool vec8 = ((D_in & 7) == 0) && (D_in == D_pad) && ((row_stride_elems & 7) == 0) && ((((uintptr_t)base) & 15u) == 0u);
    if (vec8) {
        int d_v8 = D_pad >> 3;
        int tot_v = n_rows * d_v8;
        for (int i = tid; i < tot_v; i += 128) {
            int r = i / d_v8;
            int c8 = i - r * d_v8;
            uint4* dst = reinterpret_cast<uint4*>(smem_dst + r * S_STR + c8 * 8);
            if (r < valid_rows) *dst = *reinterpret_cast<const uint4*>(base + (row_off + (int64_t)r * row_stride_elems) + c8 * 8);
            else *dst = make_uint4(0u, 0u, 0u, 0u);
        }
    } else {
        for (int i = tid; i < tot; i += 128) {
            int r = i / D_pad;
            int c = i - r * D_pad;
            smem_dst[r * S_STR + c] = (r < valid_rows && c < D_in)
                ? base[row_off + (int64_t)r * row_stride_elems + c]
                : 0u;
        }
    }
}

__device__ __forceinline__ void dense_kl_compute_teacher_and_student_tile(
    const uint16_t* q_main_u16, const uint16_t* k_main_u16, const float* lse_main,
    const uint16_t* q_I_u16, const uint16_t* k_I_u16, const __nv_bfloat16* w_I,
    uint16_t* s_Q, uint16_t* s_K, float* s_lse16, float* s_w16,
    float* s_p_raw, float* s_I_sc,
    int t, int s0, int n_valid, int H_q, int H_k, int D_k, int Dk_pad,
    int H_I, int D_I, int Di_pad, int S_STR,
    float sm_scale, float softcap, int act_mode,
    int tid, int wid, int lane, int g, int lt
) {
    int ldm_ar = (lane & 7) + ((lane & 8) ? 8 : 0);
    int ldm_ac = (lane & 16) ? 8 : 0;
    int ldm_br = lane & 7;
    int ldm_bc = ((lane >> 3) & 1) * 8;
    int m_base = wid * 8;
    int me = m_base + 2 * lt, mo = me + 1;

    if (tid < 32) { s_p_raw[tid] = 0.0f; s_I_sc[tid] = 0.0f; }
    __syncthreads();

    // 1) Main-attention teacher mass p_raw[0..31] = sum_{h=0..H_q-1} exp2(S_main - lse_main)
    int G_main = H_q / H_k;
    float sm_scale_log2 = sm_scale * LOG2E_F;
    bool has_cap = (softcap > 0.0f);
    float inv_cap = has_cap ? idx_fast_rcp_f32(softcap) : 0.0f;
    float cap_log2 = softcap * LOG2E_F;

    for (int hk = 0; hk < H_k; ++hk) {
        // Load K_main[s0 .. s0+n_valid-1, hk, 0..D_k-1]
        dense_kl_load_tile_bf16(
            k_main_u16, ((int64_t)s0 * H_k + hk) * D_k, (int64_t)H_k * D_k,
            32, n_valid, D_k, Dk_pad, S_STR, s_K, tid
        );
        __syncthreads();

        for (int hm = 0; hm < G_main; hm += 16) {
            int h_cnt = G_main - hm;
            if (h_cnt > 16) h_cnt = 16;
            int h_base = hk * G_main + hm;
            if (tid < 16) {
                s_lse16[tid] = (tid < h_cnt) ? lse_main[(int64_t)t * H_q + h_base + tid] : 1e30f;
            }
            dense_kl_load_tile_bf16(
                q_main_u16, ((int64_t)t * H_q + h_base) * D_k, (int64_t)D_k,
                16, h_cnt, D_k, Dk_pad, S_STR, s_Q, tid
            );
            __syncthreads();

            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            for (int ks = 0; ks < Dk_pad; ks += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, s_Q + ldm_ar * S_STR + ks + ldm_ac);
                ldmatrix_x2(b0, b1, s_K + (m_base + ldm_br) * S_STR + ks + ldm_bc);
                mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            float l0 = s_lse16[g], l1 = s_lse16[g + 8];
            float s0f, s1f, s2f, s3f;
            if (has_cap) {
                s0f = cap_log2 * fast_tanh_f32((c0 * sm_scale) * inv_cap);
                s1f = cap_log2 * fast_tanh_f32((c1 * sm_scale) * inv_cap);
                s2f = cap_log2 * fast_tanh_f32((c2 * sm_scale) * inv_cap);
                s3f = cap_log2 * fast_tanh_f32((c3 * sm_scale) * inv_cap);
            } else {
                s0f = c0 * sm_scale_log2; s1f = c1 * sm_scale_log2;
                s2f = c2 * sm_scale_log2; s3f = c3 * sm_scale_log2;
            }
            float pe = ((g < h_cnt && me < n_valid) ? fast_ex2_f32(s0f - l0) : 0.0f)
                     + ((g + 8 < h_cnt && me < n_valid) ? fast_ex2_f32(s2f - l1) : 0.0f);
            float po = ((g < h_cnt && mo < n_valid) ? fast_ex2_f32(s1f - l0) : 0.0f)
                     + ((g + 8 < h_cnt && mo < n_valid) ? fast_ex2_f32(s3f - l1) : 0.0f);
            pe += __shfl_xor_sync(0xffffffffu, pe, 16);
            pe += __shfl_xor_sync(0xffffffffu, pe, 8);
            pe += __shfl_xor_sync(0xffffffffu, pe, 4);
            po += __shfl_xor_sync(0xffffffffu, po, 16);
            po += __shfl_xor_sync(0xffffffffu, po, 8);
            po += __shfl_xor_sync(0xffffffffu, po, 4);
            if (g == 0) {
                s_p_raw[me] += pe;
                s_p_raw[mo] += po;
            }
            __syncthreads();
        }
    }

    // 2) Student indexer score I_sc[0..31] = sum_{h=0..H_I-1} w_I[t, h] * act(q_I[t, h] . k_I[s])
    dense_kl_load_tile_bf16(
        k_I_u16, (int64_t)s0 * D_I, (int64_t)D_I,
        32, n_valid, D_I, Di_pad, S_STR, s_K, tid
    );
    __syncthreads();

    for (int h0 = 0; h0 < H_I; h0 += 16) {
        int h_cnt = H_I - h0;
        if (h_cnt > 16) h_cnt = 16;
        if (tid < 16) {
            s_w16[tid] = (tid < h_cnt) ? ((w_I != nullptr) ? __bfloat162float(w_I[(int64_t)t * H_I + h0 + tid]) : 1.0f) : 0.0f;
        }
        dense_kl_load_tile_bf16(
            q_I_u16, ((int64_t)t * H_I + h0) * D_I, (int64_t)D_I,
            16, h_cnt, D_I, Di_pad, S_STR, s_Q, tid
        );
        __syncthreads();

        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        for (int ks = 0; ks < Di_pad; ks += 16) {
            uint32_t a0, a1, a2, a3, b0, b1;
            ldmatrix_x4(a0, a1, a2, a3, s_Q + ldm_ar * S_STR + ks + ldm_ac);
            ldmatrix_x2(b0, b1, s_K + (m_base + ldm_br) * S_STR + ks + ldm_bc);
            mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
        }
        float w0 = s_w16[g], w1 = s_w16[g + 8];
        float ae = __fmaf_rn(w0, eval_idx_act(c0, act_mode), w1 * eval_idx_act(c2, act_mode));
        float ao = __fmaf_rn(w0, eval_idx_act(c1, act_mode), w1 * eval_idx_act(c3, act_mode));
        ae += __shfl_xor_sync(0xffffffffu, ae, 16);
        ae += __shfl_xor_sync(0xffffffffu, ae, 8);
        ae += __shfl_xor_sync(0xffffffffu, ae, 4);
        ao += __shfl_xor_sync(0xffffffffu, ao, 16);
        ao += __shfl_xor_sync(0xffffffffu, ao, 8);
        ao += __shfl_xor_sync(0xffffffffu, ao, 4);
        if (g == 0) {
            s_I_sc[me] += ae;
            s_I_sc[mo] += ao;
        }
        __syncthreads();
    }
}

extern "C" __global__ void mt_dsa_dense_kl_fwd_kernel(
    const __nv_bfloat16* __restrict__ q_I,       // [T, H_I, D_I]
    const __nv_bfloat16* __restrict__ k_I,       // [T, D_I]
    const __nv_bfloat16* __restrict__ w_I,       // nullable [T, H_I]
    const __nv_bfloat16* __restrict__ q_main,    // [T, H_q, D_k]
    const __nv_bfloat16* __restrict__ k_main,    // [T, H_k, D_k]
    const float* __restrict__ lse_main,          // [T, H_q] log2 LSE from dense ATTN
    const int32_t* __restrict__ doc_start,       // nullable [T]
    const int32_t* __restrict__ doc_end,         // nullable [T]
    float* __restrict__ aux_z_out,               // [T]
    float* __restrict__ aux_lse_out,             // [T]
    float* __restrict__ loss_scalar_out,         // [1] (zeroed before launch)
    int T, int H_I, int D_I, int H_q, int H_k, int D_k,
    int causal, int window_size, float sm_scale, float softcap,
    float inv_T, float score_scale, int act_mode
) {
    int t = blockIdx.x;
    if (t >= T) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, lt = lane & 3;

    int s_beg = (doc_start != nullptr) ? doc_start[t] : 0;
    if (window_size > 0 && t - window_size + 1 > s_beg) s_beg = t - window_size + 1;
    int s_end = (doc_end != nullptr) ? doc_end[t] : T;
    if (causal && t + 1 < s_end) s_end = t + 1;
    if (s_beg >= s_end) {
        if (tid == 0) { aux_z_out[t] = 0.0f; aux_lse_out[t] = 0.0f; }
        return;
    }

    int Di_pad = ((D_I + 15) / 16) * 16;
    int Dk_pad = ((D_k + 15) / 16) * 16;
    int D_max  = (Di_pad > Dk_pad) ? Di_pad : Dk_pad;
    int S_STR  = D_max + 8;

    extern __shared__ __align__(16) uint8_t s_raw[];
    uint16_t* s_Q = reinterpret_cast<uint16_t*>(s_raw);
    uint16_t* s_K = s_Q + 16 * S_STR;

    __shared__ float s_lse16[16];
    __shared__ float s_w16[16];
    __shared__ float s_p_raw[32];
    __shared__ float s_I_sc[32];

    const uint16_t* qm_u16 = reinterpret_cast<const uint16_t*>(q_main);
    const uint16_t* km_u16 = reinterpret_cast<const uint16_t*>(k_main);
    const uint16_t* qi_u16 = reinterpret_cast<const uint16_t*>(q_I);
    const uint16_t* ki_u16 = reinterpret_cast<const uint16_t*>(k_I);

    // Online single-pass exact KL accumulators (maintained in warp 0)
    float m_I = -1e30f;
    float se_I = 0.0f;
    float Z_t = 0.0f;
    float sum_p_log_p = 0.0f;
    float sum_p_I = 0.0f;

    for (int s0 = s_beg; s0 < s_end; s0 += 32) {
        int n_valid = s_end - s0;
        if (n_valid > 32) n_valid = 32;

        dense_kl_compute_teacher_and_student_tile(
            qm_u16, km_u16, lse_main, qi_u16, ki_u16, w_I,
            s_Q, s_K, s_lse16, s_w16, s_p_raw, s_I_sc,
            t, s0, n_valid, H_q, H_k, D_k, Dk_pad, H_I, D_I, Di_pad, S_STR,
            sm_scale, softcap, act_mode, tid, wid, lane, g, lt
        );

        if (wid == 0) {
            bool v = (lane < n_valid);
            float pr = v ? s_p_raw[lane] : 0.0f;
            float sc = v ? (s_I_sc[lane] * score_scale) : -1e30f;
            float tile_mx = warp_reduce_max(sc);
            float m_new = fmaxf(m_I, tile_mx);
            float alpha = (m_I > -1e20f) ? fast_ex2_f32((m_I - m_new) * LOG2E_F) : 0.0f;
            float tile_se = warp_reduce_sum(v ? fast_ex2_f32((sc - m_new) * LOG2E_F) : 0.0f);
            se_I = se_I * alpha + tile_se;
            m_I  = m_new;
            Z_t += warp_reduce_sum(pr);
            sum_p_log_p += warp_reduce_sum((pr > 1e-12f) ? (pr * logf(pr)) : 0.0f);
            sum_p_I     += warp_reduce_sum(v ? (pr * sc) : 0.0f);
        }
        __syncthreads();
    }

    if (tid == 0) {
        float lse_I = m_I + idx_fast_lg2_f32(fmaxf(se_I, 1e-30f)) * IDX_LN2_F;
        aux_z_out[t] = Z_t;
        aux_lse_out[t] = lse_I;
        if (Z_t > 1e-20f) {
            float inv_Z = idx_fast_rcp_f32(Z_t);
            float kl = sum_p_log_p * inv_Z - logf(Z_t) - sum_p_I * inv_Z + lse_I;
            if (loss_scalar_out != nullptr) atomicAdd(loss_scalar_out, kl * inv_T);
        }
    }
}

extern "C" __global__ void mt_dsa_dense_kl_bwd_kernel(
    const __nv_bfloat16* __restrict__ q_I,       // [T, H_I, D_I]
    const __nv_bfloat16* __restrict__ k_I,       // [T, D_I]
    const __nv_bfloat16* __restrict__ w_I,       // nullable [T, H_I]
    const __nv_bfloat16* __restrict__ q_main,    // [T, H_q, D_k]
    const __nv_bfloat16* __restrict__ k_main,    // [T, H_k, D_k]
    const float* __restrict__ lse_main,          // [T, H_q]
    const int32_t* __restrict__ doc_start,       // nullable [T]
    const int32_t* __restrict__ doc_end,         // nullable [T]
    const float* __restrict__ aux_z,             // [T]
    const float* __restrict__ aux_lse_I,         // [T]
    const float* __restrict__ d_loss_ptr,        // GPU scalar f32[1]
    float* __restrict__ dq_I_f32,                // nullable [T, H_I, D_I] (zeroed before launch)
    float* __restrict__ dk_I_f32,                // nullable [T, D_I] (zeroed before launch)
    float* __restrict__ dw_I_f32,                // nullable [T, H_I] (zeroed before launch)
    int T, int H_I, int D_I, int H_q, int H_k, int D_k,
    int causal, int window_size, float sm_scale, float softcap,
    float inv_T, float score_scale, int act_mode
) {
    int t = blockIdx.x;
    if (t >= T) return;

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, lt = lane & 3;

    int s_beg = (doc_start != nullptr) ? doc_start[t] : 0;
    if (window_size > 0 && t - window_size + 1 > s_beg) s_beg = t - window_size + 1;
    int s_end = (doc_end != nullptr) ? doc_end[t] : T;
    if (causal && t + 1 < s_end) s_end = t + 1;
    float Z_t = aux_z[t];
    if (s_beg >= s_end || Z_t <= 1e-20f) return;

    float inv_Z = idx_fast_rcp_f32(Z_t);
    float lse_I = aux_lse_I[t];
    float d_loss = (d_loss_ptr != nullptr) ? d_loss_ptr[0] : 1.0f;
    float g_scale = inv_T * score_scale * d_loss;

    int Di_pad = ((D_I + 15) / 16) * 16;
    int Dk_pad = ((D_k + 15) / 16) * 16;
    int D_max  = (Di_pad > Dk_pad) ? Di_pad : Dk_pad;
    int S_STR  = D_max + 8;

    extern __shared__ __align__(16) uint8_t s_raw[];
    uint16_t* s_Q = reinterpret_cast<uint16_t*>(s_raw);
    uint16_t* s_K = s_Q + 16 * S_STR;

    __shared__ __align__(16) uint16_t s_G[16][40];
    __shared__ __align__(16) uint16_t s_GT[32][24];
    __shared__ float s_lse16[16];
    __shared__ float s_w16[16];
    __shared__ float s_p_raw[32];
    __shared__ float s_I_sc[32];
    __shared__ float s_gm_t[32];
    __shared__ float s_dw_red[4][16];

    const uint16_t* qm_u16 = reinterpret_cast<const uint16_t*>(q_main);
    const uint16_t* km_u16 = reinterpret_cast<const uint16_t*>(k_main);
    const uint16_t* qi_u16 = reinterpret_cast<const uint16_t*>(q_I);
    const uint16_t* ki_u16 = reinterpret_cast<const uint16_t*>(k_I);

    int nt_tot  = Di_pad >> 3;
    int nt_warp = (nt_tot + 3) >> 2;
    int ldm_ar  = (lane & 7) + ((lane & 8) ? 8 : 0);
    int ldm_ac  = (lane & 16) ? 8 : 0;
    int ldm_br  = lane & 7;
    int ldm_bc  = ((lane >> 3) & 1) * 8;
    int ldm_tr  = (lane & 7) + ((lane & 8) ? 8 : 0);

    for (int s0 = s_beg; s0 < s_end; s0 += 32) {
        int n_valid = s_end - s0;
        if (n_valid > 32) n_valid = 32;

        // Computes s_p_raw[0..31], s_I_sc[0..31], and leaves k_I[s0..s0+n_valid-1] resident in s_K!
        dense_kl_compute_teacher_and_student_tile(
            qm_u16, km_u16, lse_main, qi_u16, ki_u16, w_I,
            s_Q, s_K, s_lse16, s_w16, s_p_raw, s_I_sc,
            t, s0, n_valid, H_q, H_k, D_k, Dk_pad, H_I, D_I, Di_pad, S_STR,
            sm_scale, softcap, act_mode, tid, wid, lane, g, lt
        );

        if (tid < 32) {
            if (tid < n_valid) {
                float sc = s_I_sc[tid] * score_scale;
                float q_prob = fast_ex2_f32((sc - lse_I) * LOG2E_F);
                float p_t = s_p_raw[tid] * inv_Z;
                s_gm_t[tid] = (q_prob - p_t) * g_scale;
            } else {
                s_gm_t[tid] = 0.0f;
            }
        }
        __syncthreads();

        // Accumulate dQ_I, dK_I, dW_I across head blocks of 16 using s_K (already resident!)
        for (int h0 = 0; h0 < H_I; h0 += 16) {
            int h_cnt = H_I - h0;
            if (h_cnt > 16) h_cnt = 16;
            if (tid < 16) {
                s_w16[tid] = (tid < h_cnt) ? ((w_I != nullptr) ? __bfloat162float(w_I[(int64_t)t * H_I + h0 + tid]) : 1.0f) : 0.0f;
            }
            dense_kl_load_tile_bf16(
                qi_u16, ((int64_t)t * H_I + h0) * D_I, (int64_t)D_I,
                16, h_cnt, D_I, Di_pad, S_STR, s_Q, tid
            );
            __syncthreads();

            int m_base = wid * 8;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            for (int ks = 0; ks < Di_pad; ks += 16) {
                uint32_t a0, a1, a2, a3, b0, b1;
                ldmatrix_x4(a0, a1, a2, a3, s_Q + ldm_ar * S_STR + ks + ldm_ac);
                ldmatrix_x2(b0, b1, s_K + (m_base + ldm_br) * S_STR + ks + ldm_bc);
                mma_m16n8k16_bf16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1);
            }
            int me = m_base + 2 * lt, mo = me + 1;
            float gme = s_gm_t[me], gmo = s_gm_t[mo];
            float av0, ag0, av1, ag1, av2, ag2, av3, ag3;
            eval_idx_act_grad(c0, act_mode, av0, ag0);
            eval_idx_act_grad(c1, act_mode, av1, ag1);
            eval_idx_act_grad(c2, act_mode, av2, ag2);
            eval_idx_act_grad(c3, act_mode, av3, ag3);

            float dw0 = __fmaf_rn(gme, av0, gmo * av1);
            float dw1 = __fmaf_rn(gme, av2, gmo * av3);
            dw0 += __shfl_xor_sync(0xffffffffu, dw0, 2); dw0 += __shfl_xor_sync(0xffffffffu, dw0, 1);
            dw1 += __shfl_xor_sync(0xffffffffu, dw1, 2); dw1 += __shfl_xor_sync(0xffffffffu, dw1, 1);
            if (lt == 0) { s_dw_red[wid][g] = dw0; s_dw_red[wid][g + 8] = dw1; }

            float w_r0 = s_w16[g], w_r1 = s_w16[g + 8];
            uint16_t ge0 = __bfloat16_as_ushort(__float2bfloat16(gme * w_r0 * ag0));
            uint16_t go0 = __bfloat16_as_ushort(__float2bfloat16(gmo * w_r0 * ag1));
            uint16_t ge1 = __bfloat16_as_ushort(__float2bfloat16(gme * w_r1 * ag2));
            uint16_t go1 = __bfloat16_as_ushort(__float2bfloat16(gmo * w_r1 * ag3));
            s_G[g][me]      = ge0; s_G[g][mo]      = go0;
            s_G[g + 8][me]  = ge1; s_G[g + 8][mo]  = go1;
            s_GT[me][g]     = ge0; s_GT[mo][g]     = go0;
            s_GT[me][g + 8] = ge1; s_GT[mo][g + 8] = go1;
            __syncthreads();

            if (tid < 16 && (h0 + tid) < H_I && dw_I_f32 != nullptr) {
                dw_I_f32[(int64_t)t * H_I + h0 + tid] += s_dw_red[0][tid] + s_dw_red[1][tid] + s_dw_red[2][tid] + s_dw_red[3][tid];
            }

            // dQ_I += s_G @ s_K (non-atomic RMW owned by CTA t!)
            if (dq_I_f32 != nullptr) {
                uint32_t ga0_0, ga1_0, ga2_0, ga3_0;
                uint32_t ga0_1, ga1_1, ga2_1, ga3_1;
                ldmatrix_x4(ga0_0, ga1_0, ga2_0, ga3_0, &s_G[ldm_ar][ldm_ac]);
                ldmatrix_x4(ga0_1, ga1_1, ga2_1, ga3_1, &s_G[ldm_ar][16 + ldm_ac]);
                for (int nl = 0; nl < nt_warp; ++nl) {
                    int n_base = (wid * nt_warp + nl) * 8;
                    if (n_base < Di_pad) {
                        uint32_t b0, b1;
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        ldmatrix_x2_trans(b0, b1, s_K + ldm_tr * S_STR + n_base);
                        mma_m16n8k16_bf16(d0, d1, d2, d3, ga0_0, ga1_0, ga2_0, ga3_0, b0, b1);
                        ldmatrix_x2_trans(b0, b1, s_K + (16 + ldm_tr) * S_STR + n_base);
                        mma_m16n8k16_bf16(d0, d1, d2, d3, ga0_1, ga1_1, ga2_1, ga3_1, b0, b1);
                        int col = n_base + 2 * lt;
                        if (col < D_I) {
                            if (h0 + g < H_I) {
                                float* p0 = dq_I_f32 + ((int64_t)t * H_I + h0 + g) * D_I + col;
                                p0[0] += d0;
                                if (col + 1 < D_I) p0[1] += d1;
                            }
                            if (h0 + g + 8 < H_I) {
                                float* p1 = dq_I_f32 + ((int64_t)t * H_I + h0 + g + 8) * D_I + col;
                                p1[0] += d2;
                                if (col + 1 < D_I) p1[1] += d3;
                            }
                        }
                    }
                }
            }

            // dK_I += s_GT @ s_Q via 128-bit red.global.v4.f32.add!
            if (dk_I_f32 != nullptr) {
                #pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    uint32_t ta0, ta1, ta2, ta3;
                    ldmatrix_x4(ta0, ta1, ta2, ta3, &s_GT[mt * 16 + ldm_ar][ldm_ac]);
                    int r0_loc = mt * 16 + g, r1_loc = mt * 16 + g + 8;
                    int s_tok0 = (r0_loc < n_valid) ? (s0 + r0_loc) : -1;
                    int s_tok1 = (r1_loc < n_valid) ? (s0 + r1_loc) : -1;
                    for (int nl = 0; nl < nt_warp; ++nl) {
                        int n_base = (wid * nt_warp + nl) * 8;
                        if (n_base < Di_pad) {
                            uint32_t b0, b1;
                            ldmatrix_x2_trans(b0, b1, s_Q + ldm_tr * S_STR + n_base);
                            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                            mma_m16n8k16_bf16(d0, d1, d2, d3, ta0, ta1, ta2, ta3, b0, b1);

                            float r0_2 = __shfl_xor_sync(0xffffffffu, d0, 1);
                            float r0_3 = __shfl_xor_sync(0xffffffffu, d1, 1);
                            float r1_2 = __shfl_xor_sync(0xffffffffu, d2, 1);
                            float r1_3 = __shfl_xor_sync(0xffffffffu, d3, 1);
                            if ((lt & 1) == 0) {
                                int col = n_base + 2 * lt;
                                if (s_tok0 >= 0 && col < D_I) {
                                    float* dst0 = dk_I_f32 + (int64_t)s_tok0 * D_I + col;
                                    if (col + 3 < D_I && ((((uintptr_t)dst0) & 15u) == 0u)) {
                                        red_global_add_f32x4(dst0, d0, d1, r0_2, r0_3);
                                    } else {
                                        if (col + 0 < D_I) atomicAdd(dst0 + 0, d0);
                                        if (col + 1 < D_I) atomicAdd(dst0 + 1, d1);
                                        if (col + 2 < D_I) atomicAdd(dst0 + 2, r0_2);
                                        if (col + 3 < D_I) atomicAdd(dst0 + 3, r0_3);
                                    }
                                }
                                if (s_tok1 >= 0 && col < D_I) {
                                    float* dst1 = dk_I_f32 + (int64_t)s_tok1 * D_I + col;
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
            }
            __syncthreads();
        }
    }
}

// ============================================================================
// PART F: ENGINE 4 — FLEX-ATTENTION BLOCK-SPARSE MASK BRIDGE (1-OP ATOMIC OR)
// ============================================================================
extern "C" __global__ void topk_to_flex_blockmask_kernel(
    const int32_t* __restrict__ topk_idx,
    const int32_t* __restrict__ pool_beg,
    const int32_t* __restrict__ pool_end,
    uint32_t* __restrict__ block_bitmask,
    int T, int K, int block_m, int block_n, int num_kv_words
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)T * K;
    if (idx >= total) return;
    int t = (int)(idx / K);
    int s = topk_idx[idx];
    if (s < 0) return;

    int qb = t / block_m;
    uint32_t* row = block_bitmask + (int64_t)qb * num_kv_words;
    if (pool_beg == nullptr) {
        int kb = s / block_n;
        int w = kb >> 5;
        if (w < num_kv_words) atomicOr(row + w, 1u << (kb & 31));
    } else {
        int pb = pool_beg[s];
        int pe = pool_end[s];
        if (pb < 0 || pe < pb) return;
        int kb0 = pb / block_n;
        int kb1 = pe / block_n;
        for (int kb = kb0; kb <= kb1; ++kb) {
            int w = kb >> 5;
            if (w < num_kv_words) atomicOr(row + w, 1u << (kb & 31));
        }
    }
}
