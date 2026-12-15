// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// Grid: (T * H_k * ceil(G/16), 1, 1), Block: (128, 1, 1), dynamic SMEM <= 49 KB!
extern "C" __global__ __launch_bounds__(128, 1) void mt_attn_gs_bf16_fwd(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const int32_t* __restrict__ indices,
    const __nv_bfloat16* __restrict__ sink,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ O_out,
    float* __restrict__ LSE_log2,
    float* __restrict__ p_teacher,  // optional [T, K_sp] (zeroed before launch; summed over H_q)
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BK = 32;
    int dk_pad = ((D_k + 63) >> 6) << 6; if (dk_pad < 64) dk_pad = 64;
    int dv_pad = ((D_v + 63) >> 6) << 6; if (dv_pad < 64) dv_pad = 64;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ = reinterpret_cast<__nv_bfloat16*>(smem_raw);       // 16 * dk_pad * 2
    __nv_bfloat16* sK = sQ + 16 * dk_pad;                                 // 32 * dk_pad * 2
    __nv_bfloat16* sV = sK + BK * dk_pad;                                 // 32 * dv_pad * 2
    int32_t* sIdx     = reinterpret_cast<int32_t*>(sV + BK * dv_pad);     // 32 * 4 = 128 B
    float*   sRed     = reinterpret_cast<float*>(sIdx + 32);              // 4 * 4 * 32 * 4 * 4 = 8192 B

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, lt = lane & 3;

    int G = H_q / H_k;
    int num_hm = (G + 15) >> 4;
    int bid = blockIdx.x;
    int hm = bid % num_hm, tmp = bid / num_hm, hk = tmp % H_k, q_tok = tmp / H_k;
    int hm_start = hm * 16;
    int hm_len = G - hm_start; if (hm_len > 16) hm_len = 16;
    int q_head_base = hk * G + hm_start;
    int ds_q = (doc_start != nullptr) ? doc_start[q_tok] : 0;
    int de_q = (doc_end   != nullptr) ? doc_end[q_tok]   : T;

    // Load <=16 query heads into swizzled sQ
    int q_v8_pr = dk_pad >> 3;
    for (int i = tid; i < 16 * q_v8_pr; i += 128) {
        int r = i / q_v8_pr, c = (i - r * q_v8_pr) * 8;
        __nv_bfloat16* dp = sQ + swz_bf16_strip64(r, c, 16);
        if (r < hm_len) {
            const __nv_bfloat16* qp = Q + ((int64_t)q_tok * H_q + q_head_base + r) * D_k;
            uint32_t u[4] = {0u,0u,0u,0u};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint16_t lo = (c + 2*j < D_k) ? __bfloat16_as_ushort(qp[c + 2*j]) : 0u;
                uint16_t hi = (c + 2*j + 1 < D_k) ? __bfloat16_as_ushort(qp[c + 2*j + 1]) : 0u;
                u[j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            }
            *reinterpret_cast<uint4*>(dp) = make_uint4(u[0],u[1],u[2],u[3]);
        } else {
            *reinterpret_cast<uint4*>(dp) = make_uint4(0u,0u,0u,0u);
        }
    }
    __syncthreads();

    float m_hi = -1e30f, m_lo = -1e30f, l_hi = 0.0f, l_lo = 0.0f;
    if (sink != nullptr) {
        if (g < hm_len)     { m_hi = __bfloat162float(sink[q_head_base + g]) * LOG2E_F;     l_hi = 1.0f; }
        if (g + 8 < hm_len) { m_lo = __bfloat162float(sink[q_head_base + g + 8]) * LOG2E_F; l_lo = 1.0f; }
    }
    // Each warp owns 64 dims of D_v (up to 4*64 = 256!)
    int dv_off = wid * 64;
    float o_acc[4][8];
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) { o_acc[0][dn]=0; o_acc[1][dn]=0; o_acc[2][dn]=0; o_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    bool has_softcap = (softcap > 0.0f);

    int a_lr = lane & 15, a_lc = ((lane >> 4) & 1) * 8;
    int b_lr = lane & 7,  b_lc = ((lane >> 3) & 1) * 8;
    int vt_lr = lane & 15;
    const int32_t* idx_row = indices + (int64_t)(idx_has_head ? (q_tok * H_k + hk) : q_tok) * K_sp;
    int num_kb = (K_sp + BK - 1) / BK;
    int v_v8_pr = dv_pad >> 3;

    for (int kb = 0; kb < num_kb; ++kb) {
        int k0 = kb * BK;
        if (tid < BK) {
            int gk = k0 + tid;
            int tok = (gk < K_sp) ? idx_row[gk] : -1;
            if (tok < 0 || tok >= T || tok < ds_q || tok >= de_q) tok = -1;
            else if (causal && tok > q_tok) tok = -1;
            else if (window_size > 0 && tok < q_tok - window_size + 1) tok = -1;
            sIdx[tid] = tok;
        }
        __syncthreads();

        for (int i = tid; i < BK * q_v8_pr; i += 128) {
            int r = i / q_v8_pr, c = (i - r * q_v8_pr) * 8, tok = sIdx[r];
            __nv_bfloat16* dp = sK + swz_bf16_strip64(r, c, BK);
            if (tok >= 0) {
                const __nv_bfloat16* kp = K + ((int64_t)tok * H_k + hk) * D_k;
                uint32_t u[4] = {0u,0u,0u,0u};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint16_t lo = (c + 2*j < D_k) ? __bfloat16_as_ushort(kp[c + 2*j]) : 0u;
                    uint16_t hi = (c + 2*j + 1 < D_k) ? __bfloat16_as_ushort(kp[c + 2*j + 1]) : 0u;
                    u[j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
                *reinterpret_cast<uint4*>(dp) = make_uint4(u[0],u[1],u[2],u[3]);
            } else *reinterpret_cast<uint4*>(dp) = make_uint4(0u,0u,0u,0u);
        }
        for (int i = tid; i < BK * v_v8_pr; i += 128) {
            int r = i / v_v8_pr, c = (i - r * v_v8_pr) * 8, tok = sIdx[r];
            __nv_bfloat16* dp = sV + swz_bf16_strip64(r, c, BK);
            if (tok >= 0) {
                const __nv_bfloat16* vp = V + ((int64_t)tok * H_k + hk) * D_v;
                uint32_t u[4] = {0u,0u,0u,0u};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint16_t lo = (c + 2*j < D_v) ? __bfloat16_as_ushort(vp[c + 2*j]) : 0u;
                    uint16_t hi = (c + 2*j + 1 < D_v) ? __bfloat16_as_ushort(vp[c + 2*j + 1]) : 0u;
                    u[j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
                *reinterpret_cast<uint4*>(dp) = make_uint4(u[0],u[1],u[2],u[3]);
            } else *reinterpret_cast<uint4*>(dp) = make_uint4(0u,0u,0u,0u);
        }
        __syncthreads();

        float s_acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
        for (int dk = wid * 16; dk < dk_pad; dk += 64) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, sQ + swz_bf16_strip64(a_lr, dk + a_lc, 16));
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                uint32_t b0, b1;
                ldmatrix_x2(b0, b1, sK + swz_bf16_strip64(wn * 8 + b_lr, dk + b_lc, BK));
                mma_m16n8k16_bf16(s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn], a0, a1, a2, a3, b0, b1);
            }
        }
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn)
            *reinterpret_cast<float4*>(sRed + ((wid * 4 + wn) * 32 + lane) * 4) = make_float4(s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn]);
        __syncthreads();
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            float4 a0 = *reinterpret_cast<const float4*>(sRed + ((0 * 4 + wn) * 32 + lane) * 4);
            float4 a1 = *reinterpret_cast<const float4*>(sRed + ((1 * 4 + wn) * 32 + lane) * 4);
            float4 a2 = *reinterpret_cast<const float4*>(sRed + ((2 * 4 + wn) * 32 + lane) * 4);
            float4 a3 = *reinterpret_cast<const float4*>(sRed + ((3 * 4 + wn) * 32 + lane) * 4);
            s_acc[0][wn] = (a0.x+a1.x)+(a2.x+a3.x); s_acc[1][wn] = (a0.y+a1.y)+(a2.y+a3.y);
            s_acc[2][wn] = (a0.z+a1.z)+(a2.z+a3.z); s_acc[3][wn] = (a0.w+a1.w)+(a2.w+a3.w);
        }

        float tmax_hi = -1e30f, tmax_lo = -1e30f;
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            int c0 = wn * 8 + (lt << 1);
            bool v0 = (sIdx[c0] >= 0), v1 = (sIdx[c0 + 1] >= 0);
            float s0, s1, s2, s3;
            if (has_softcap) {
                s0 = softcap_log2 * fast_tanh_f32((s_acc[0][wn] * sm_scale) * inv_softcap);
                s1 = softcap_log2 * fast_tanh_f32((s_acc[1][wn] * sm_scale) * inv_softcap);
                s2 = softcap_log2 * fast_tanh_f32((s_acc[2][wn] * sm_scale) * inv_softcap);
                s3 = softcap_log2 * fast_tanh_f32((s_acc[3][wn] * sm_scale) * inv_softcap);
            } else {
                s0 = s_acc[0][wn] * sm_scale_log2; s1 = s_acc[1][wn] * sm_scale_log2;
                s2 = s_acc[2][wn] * sm_scale_log2; s3 = s_acc[3][wn] * sm_scale_log2;
            }
            s_acc[0][wn] = v0 ? s0 : -1e30f; s_acc[1][wn] = v1 ? s1 : -1e30f;
            s_acc[2][wn] = v0 ? s2 : -1e30f; s_acc[3][wn] = v1 ? s3 : -1e30f;
            tmax_hi = fmaxf(tmax_hi, fmaxf(s_acc[0][wn], s_acc[1][wn]));
            tmax_lo = fmaxf(tmax_lo, fmaxf(s_acc[2][wn], s_acc[3][wn]));
        }
        tmax_hi = attn_quad_max_f32(tmax_hi); tmax_lo = attn_quad_max_f32(tmax_lo);
        float m_new_hi = fmaxf(m_hi, tmax_hi), m_new_lo = fmaxf(m_lo, tmax_lo);
        if (!__all_sync(0xffffffffu, ((tmax_hi - m_new_hi) < -24.0f) && ((tmax_lo - m_new_lo) < -24.0f))) {
            if (m_new_hi > m_hi) {
                float ah = fast_ex2_f32(m_hi - m_new_hi); l_hi *= ah;
                #pragma unroll
                for (int dn = 0; dn < 8; ++dn) { o_acc[0][dn] *= ah; o_acc[1][dn] *= ah; }
                m_hi = m_new_hi;
            }
            if (m_new_lo > m_lo) {
                float al = fast_ex2_f32(m_lo - m_new_lo); l_lo *= al;
                #pragma unroll
                for (int dn = 0; dn < 8; ++dn) { o_acc[2][dn] *= al; o_acc[3][dn] *= al; }
                m_lo = m_new_lo;
            }
            float sh = 0.0f, sl = 0.0f;
            uint32_t pa[4][2];
            #pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                int w0 = k16 * 2, w1 = w0 + 1;
                float p0=fast_ex2_f32(s_acc[0][w0]-m_hi), p1=fast_ex2_f32(s_acc[1][w0]-m_hi);
                float p2=fast_ex2_f32(s_acc[2][w0]-m_lo), p3=fast_ex2_f32(s_acc[3][w0]-m_lo);
                float p4=fast_ex2_f32(s_acc[0][w1]-m_hi), p5=fast_ex2_f32(s_acc[1][w1]-m_hi);
                float p6=fast_ex2_f32(s_acc[2][w1]-m_lo), p7=fast_ex2_f32(s_acc[3][w1]-m_lo);
                sh += (p0+p1)+(p4+p5); sl += (p2+p3)+(p6+p7);
                pa[0][k16]=f32x2_to_bf16x2(p0,p1); pa[1][k16]=f32x2_to_bf16x2(p2,p3);
                pa[2][k16]=f32x2_to_bf16x2(p4,p5); pa[3][k16]=f32x2_to_bf16x2(p6,p7);
            }
            l_hi += attn_quad_sum_f32(sh); l_lo += attn_quad_sum_f32(sl);

            if (dv_off < dv_pad) {
                #pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    int v_row = k16 * 16 + vt_lr;
                    #pragma unroll
                    for (int dn = 0; dn < 8; ++dn) {
                        uint32_t b0, b1;
                        ldmatrix_x2_trans(b0, b1, sV + swz_bf16_strip64(v_row, dv_off + dn * 8, BK));
                        mma_m16n8k16_bf16(o_acc[0][dn], o_acc[1][dn], o_acc[2][dn], o_acc[3][dn], pa[0][k16], pa[1][k16], pa[2][k16], pa[3][k16], b0, b1);
                    }
                }
            }
        }
        __syncthreads();
    }

    float inv_l_hi = (l_hi > 1e-20f) ? attn_rcp_f32(l_hi) : 0.0f;
    float inv_l_lo = (l_lo > 1e-20f) ? attn_rcp_f32(l_lo) : 0.0f;
    float lse_hi   = (l_hi > 1e-20f) ? (m_hi + attn_lg2_f32(l_hi)) : -1e30f;
    float lse_lo   = (l_lo > 1e-20f) ? (m_lo + attn_lg2_f32(l_lo)) : -1e30f;
    if (g < hm_len) {
        int hq = q_head_base + g;
        __nv_bfloat16* dst = O_out + ((int64_t)q_tok * H_q + hq) * D_v;
        if (dv_off < D_v) {
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                int col = dv_off + dn * 8 + lt * 2;
                if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[0][dn] * inv_l_hi, o_acc[1][dn] * inv_l_hi);
                else if (col < D_v)     dst[col] = __float2bfloat16(o_acc[0][dn] * inv_l_hi);
            }
        }
        if (wid == 0 && lt == 0) LSE_log2[(int64_t)q_tok * H_q + hq] = lse_hi;
    }
    if (g + 8 < hm_len) {
        int hq = q_head_base + g + 8;
        __nv_bfloat16* dst = O_out + ((int64_t)q_tok * H_q + hq) * D_v;
        if (dv_off < D_v) {
            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                int col = dv_off + dn * 8 + lt * 2;
                if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[2][dn] * inv_l_lo, o_acc[3][dn] * inv_l_lo);
                else if (col < D_v)     dst[col] = __float2bfloat16(o_acc[2][dn] * inv_l_lo);
            }
        }
        if (wid == 0 && lt == 0) LSE_log2[(int64_t)q_tok * H_q + hq] = lse_lo;
    }

    // Optional detached teacher probability mass p_teacher[q_tok, gk] = sum_h exp2(S - LSE_log2)
    // ZERO overhead when p_teacher == nullptr! Reuses sQ & finalized lse_hi/lse_lo!
    if (p_teacher != nullptr) {
        __syncthreads();
        for (int kb = 0; kb < num_kb; ++kb) {
            int k0 = kb * BK;
            if (tid < BK) {
                int gk = k0 + tid;
                int tok = (gk < K_sp) ? idx_row[gk] : -1;
                if (tok < 0 || tok >= T || tok < ds_q || tok >= de_q) tok = -1;
                else if (causal && tok > q_tok) tok = -1;
                else if (window_size > 0 && tok < q_tok - window_size + 1) tok = -1;
                sIdx[tid] = tok;
            }
            __syncthreads();

            for (int i = tid; i < BK * q_v8_pr; i += 128) {
                int r = i / q_v8_pr, c = (i - r * q_v8_pr) * 8, tok = sIdx[r];
                __nv_bfloat16* dp = sK + swz_bf16_strip64(r, c, BK);
                if (tok >= 0) {
                    const __nv_bfloat16* kp = K + ((int64_t)tok * H_k + hk) * D_k;
                    uint32_t u[4] = {0u,0u,0u,0u};
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        uint16_t lo = (c + 2*j < D_k) ? __bfloat16_as_ushort(kp[c + 2*j]) : 0u;
                        uint16_t hi = (c + 2*j + 1 < D_k) ? __bfloat16_as_ushort(kp[c + 2*j + 1]) : 0u;
                        u[j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                    }
                    *reinterpret_cast<uint4*>(dp) = make_uint4(u[0],u[1],u[2],u[3]);
                } else *reinterpret_cast<uint4*>(dp) = make_uint4(0u,0u,0u,0u);
            }
            __syncthreads();

            float s_acc[4][4] = {{0,0,0,0},{0,0,0,0},{0,0,0,0},{0,0,0,0}};
            for (int dk = wid * 16; dk < dk_pad; dk += 64) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, sQ + swz_bf16_strip64(a_lr, dk + a_lc, 16));
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, sK + swz_bf16_strip64(wn * 8 + b_lr, dk + b_lc, BK));
                    mma_m16n8k16_bf16(s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn], a0, a1, a2, a3, b0, b1);
                }
            }
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn)
                *reinterpret_cast<float4*>(sRed + ((wid * 4 + wn) * 32 + lane) * 4) = make_float4(s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn]);
            __syncthreads();
            if (wid == 0) {
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    float4 a0 = *reinterpret_cast<const float4*>(sRed + ((0 * 4 + wn) * 32 + lane) * 4);
                    float4 a1 = *reinterpret_cast<const float4*>(sRed + ((1 * 4 + wn) * 32 + lane) * 4);
                    float4 a2 = *reinterpret_cast<const float4*>(sRed + ((2 * 4 + wn) * 32 + lane) * 4);
                    float4 a3 = *reinterpret_cast<const float4*>(sRed + ((3 * 4 + wn) * 32 + lane) * 4);
                    int c0 = wn * 8 + (lt << 1), c1 = c0 + 1;
                    bool v0 = (sIdx[c0] >= 0), v1 = (sIdx[c1] >= 0);
                    float r0 = (a0.x + a1.x) + (a2.x + a3.x);
                    float r1 = (a0.y + a1.y) + (a2.y + a3.y);
                    float r2 = (a0.z + a1.z) + (a2.z + a3.z);
                    float r3 = (a0.w + a1.w) + (a2.w + a3.w);
                    float s0, s1, s2, s3;
                    if (has_softcap) {
                        s0 = softcap_log2 * fast_tanh_f32((r0 * sm_scale) * inv_softcap);
                        s1 = softcap_log2 * fast_tanh_f32((r1 * sm_scale) * inv_softcap);
                        s2 = softcap_log2 * fast_tanh_f32((r2 * sm_scale) * inv_softcap);
                        s3 = softcap_log2 * fast_tanh_f32((r3 * sm_scale) * inv_softcap);
                    } else {
                        s0 = r0 * sm_scale_log2; s1 = r1 * sm_scale_log2;
                        s2 = r2 * sm_scale_log2; s3 = r3 * sm_scale_log2;
                    }
                    float pe = ((v0 && g < hm_len)     ? fast_ex2_f32(s0 - lse_hi) : 0.0f)
                             + ((v0 && g + 8 < hm_len) ? fast_ex2_f32(s2 - lse_lo) : 0.0f);
                    float po = ((v1 && g < hm_len)     ? fast_ex2_f32(s1 - lse_hi) : 0.0f)
                             + ((v1 && g + 8 < hm_len) ? fast_ex2_f32(s3 - lse_lo) : 0.0f);
                    pe += __shfl_xor_sync(0xffffffffu, pe, 16);
                    pe += __shfl_xor_sync(0xffffffffu, pe, 8);
                    pe += __shfl_xor_sync(0xffffffffu, pe, 4);
                    po += __shfl_xor_sync(0xffffffffu, po, 16);
                    po += __shfl_xor_sync(0xffffffffu, po, 8);
                    po += __shfl_xor_sync(0xffffffffu, po, 4);
                    if (g == 0) {
                        int gk0 = k0 + c0, gk1 = k0 + c1;
                        if (gk0 < K_sp && pe > 0.0f) atomicAdd(&p_teacher[(int64_t)q_tok * K_sp + gk0], pe);
                        if (gk1 < K_sp && po > 0.0f) atomicAdd(&p_teacher[(int64_t)q_tok * K_sp + gk1], po);
                    }
                }
            }
            __syncthreads();
        }
    }
}
