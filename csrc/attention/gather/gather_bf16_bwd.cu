// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// 8B-2: Head-Packed BF16 (`HMMA.16816.F32`) Gather-Sparse Backward — ANY D_k, D_v in [1..256]!
// Grid: (T * H_k * ceil(G/16), 1, 1), Block: (128, 1, 1), dynamic SMEM <= 62 KB!
extern "C" __global__ __launch_bounds__(128, 1) void mt_attn_gs_bf16_bwd(
    const __nv_bfloat16* __restrict__ Q,
    const __nv_bfloat16* __restrict__ K,
    const __nv_bfloat16* __restrict__ V,
    const __nv_bfloat16* __restrict__ dO,
    const int32_t* __restrict__ indices,
    const float*   __restrict__ LSE_log2,
    const float*   __restrict__ Delta,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    float* __restrict__ dK_f32,  // [T, H_k, D_k] zeroed
    float* __restrict__ dV_f32,  // [T, H_k, D_v] zeroed
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int BK = 32;
    int dk_pad = ((D_k + 63) >> 6) << 6; if (dk_pad < 64) dk_pad = 64;
    int dv_pad = ((D_v + 63) >> 6) << 6; if (dv_pad < 64) dv_pad = 64;

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ  = reinterpret_cast<__nv_bfloat16*>(smem_raw);       // 16 * dk_pad * 2
    __nv_bfloat16* sdO = sQ  + 16 * dk_pad;                                // 16 * dv_pad * 2
    __nv_bfloat16* sK  = sdO + 16 * dv_pad;                                // 32 * dk_pad * 2
    __nv_bfloat16* sV  = sK  + BK * dk_pad;                                // 32 * dv_pad * 2
    int32_t* sIdx      = reinterpret_cast<int32_t*>(sV + BK * dv_pad);     // 32 * 4 = 128 B
    float*   sL        = reinterpret_cast<float*>(sIdx + 32);              // 16 floats
    float*   sD        = sL + 16;                                          // 16 floats
    float*   sP        = sD + 16;                                          // 32 * 16 floats = 2 KB
    float*   sdS       = sP + 512;                                         // 32 * 16 floats = 2 KB
    float*   sRed      = sdS + 512;                                        // 4 * 4 * 32 * 4 * 4 = 8 KB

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

    if (tid < 16) {
        if (tid < hm_len) {
            int64_t th = (int64_t)q_tok * H_q + q_head_base + tid;
            sL[tid] = LSE_log2[th]; sD[tid] = Delta[th];
        } else { sL[tid] = 0.0f; sD[tid] = 0.0f; }
    }

    int q_v8_pr = dk_pad >> 3, v_v8_pr = dv_pad >> 3;
    for (int i = tid; i < 16 * q_v8_pr; i += 128) {
        int r = i / q_v8_pr, c = (i - r * q_v8_pr) * 8;
        __nv_bfloat16* dp = sQ + swz_bf16_strip64(r, c, 16);
        if (r < hm_len) {
            const __nv_bfloat16* qp = Q + ((int64_t)q_tok * H_q + q_head_base + r) * D_k;
            uint32_t u[4] = {0u,0u,0u,0u};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint16_t lo = (c+2*j < D_k) ? __bfloat16_as_ushort(qp[c+2*j]) : 0u;
                uint16_t hi = (c+2*j+1 < D_k) ? __bfloat16_as_ushort(qp[c+2*j+1]) : 0u;
                u[j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            }
            *reinterpret_cast<uint4*>(dp) = make_uint4(u[0],u[1],u[2],u[3]);
        } else *reinterpret_cast<uint4*>(dp) = make_uint4(0u,0u,0u,0u);
    }
    for (int i = tid; i < 16 * v_v8_pr; i += 128) {
        int r = i / v_v8_pr, c = (i - r * v_v8_pr) * 8;
        __nv_bfloat16* dp = sdO + swz_bf16_strip64(r, c, 16);
        if (r < hm_len) {
            const __nv_bfloat16* op = dO + ((int64_t)q_tok * H_q + q_head_base + r) * D_v;
            uint32_t u[4] = {0u,0u,0u,0u};
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint16_t lo = (c+2*j < D_v) ? __bfloat16_as_ushort(op[c+2*j]) : 0u;
                uint16_t hi = (c+2*j+1 < D_v) ? __bfloat16_as_ushort(op[c+2*j+1]) : 0u;
                u[j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            }
            *reinterpret_cast<uint4*>(dp) = make_uint4(u[0],u[1],u[2],u[3]);
        } else *reinterpret_cast<uint4*>(dp) = make_uint4(0u,0u,0u,0u);
    }
    __syncthreads();

    float L_hi = sL[g], L_lo = sL[g + 8], D_hi = sD[g], D_lo = sD[g + 8];
    int dq_off = wid * 64;
    float dq_acc[4][8];
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) { dq_acc[0][dn]=0; dq_acc[1][dn]=0; dq_acc[2][dn]=0; dq_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2 = softcap * LOG2E_F;
    bool has_softcap = (softcap > 0.0f);
    int a_lr = lane & 15, a_lc = ((lane >> 4) & 1) * 8;
    int b_lr = lane & 7,  b_lc = ((lane >> 3) & 1) * 8;
    int kt_lr = lane & 15;
    const int32_t* idx_row = indices + (int64_t)(idx_has_head ? (q_tok * H_k + hk) : q_tok) * K_sp;
    int num_kb = (K_sp + BK - 1) / BK;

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
                    uint16_t lo = (c+2*j < D_k) ? __bfloat16_as_ushort(kp[c+2*j]) : 0u;
                    uint16_t hi = (c+2*j+1 < D_k) ? __bfloat16_as_ushort(kp[c+2*j+1]) : 0u;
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
                    uint16_t lo = (c+2*j < D_v) ? __bfloat16_as_ushort(vp[c+2*j]) : 0u;
                    uint16_t hi = (c+2*j+1 < D_v) ? __bfloat16_as_ushort(vp[c+2*j+1]) : 0u;
                    u[j] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
                *reinterpret_cast<uint4*>(dp) = make_uint4(u[0],u[1],u[2],u[3]);
            } else *reinterpret_cast<uint4*>(dp) = make_uint4(0u,0u,0u,0u);
        }
        __syncthreads();

        // S = Q @ K^T (HMMA.16816.F32)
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

        float p_eff[4][4];
        float tmax_hi = -1e30f, tmax_lo = -1e30f;
        #pragma unroll
        for (int wn = 0; wn < 4; ++wn) {
            int c0 = wn * 8 + (lt << 1), c1 = c0 + 1;
            bool v0 = (sIdx[c0] >= 0), v1 = (sIdx[c1] >= 0);
            float s0, s1, s2, s3, cd0=1.0f, cd1=1.0f, cd2=1.0f, cd3=1.0f;
            if (has_softcap) {
                float th0=fast_tanh_f32((s_acc[0][wn]*sm_scale)*inv_softcap), th1=fast_tanh_f32((s_acc[1][wn]*sm_scale)*inv_softcap);
                float th2=fast_tanh_f32((s_acc[2][wn]*sm_scale)*inv_softcap), th3=fast_tanh_f32((s_acc[3][wn]*sm_scale)*inv_softcap);
                s0 = v0 ? (softcap_log2*th0) : -1e30f; s1 = v1 ? (softcap_log2*th1) : -1e30f;
                s2 = v0 ? (softcap_log2*th2) : -1e30f; s3 = v1 ? (softcap_log2*th3) : -1e30f;
                cd0=1.0f-th0*th0; cd1=1.0f-th1*th1; cd2=1.0f-th2*th2; cd3=1.0f-th3*th3;
            } else {
                s0 = v0 ? (s_acc[0][wn]*sm_scale_log2) : -1e30f; s1 = v1 ? (s_acc[1][wn]*sm_scale_log2) : -1e30f;
                s2 = v0 ? (s_acc[2][wn]*sm_scale_log2) : -1e30f; s3 = v1 ? (s_acc[3][wn]*sm_scale_log2) : -1e30f;
            }
            tmax_hi = fmaxf(tmax_hi, fmaxf(s0, s1)); tmax_lo = fmaxf(tmax_lo, fmaxf(s2, s3));
            float p0 = (g < hm_len)     ? fast_ex2_f32(s0 - L_hi) : 0.0f;
            float p1 = (g < hm_len)     ? fast_ex2_f32(s1 - L_hi) : 0.0f;
            float p2 = (g + 8 < hm_len) ? fast_ex2_f32(s2 - L_lo) : 0.0f;
            float p3 = (g + 8 < hm_len) ? fast_ex2_f32(s3 - L_lo) : 0.0f;
            if (wid == 0) {
                sP[c0*16+g]=p0; sP[c1*16+g]=p1; sP[c0*16+g+8]=p2; sP[c1*16+g+8]=p3;
            }
            p_eff[0][wn] = p0*cd0; p_eff[1][wn] = p1*cd1;
            p_eff[2][wn] = p2*cd2; p_eff[3][wn] = p3*cd3;
        }
        __syncthreads();

        tmax_hi = attn_quad_max_f32(tmax_hi);
        tmax_lo = attn_quad_max_f32(tmax_lo);
        bool active = !__all_sync(0xffffffffu, ((tmax_hi - L_hi) < -24.0f) && ((tmax_lo - L_lo) < -24.0f));
        if (active) {
            // dP = dO @ V^T (HMMA.16816.F32)
            #pragma unroll
            for (int wn = 0; wn < 4; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
            for (int dv = wid * 16; dv < dv_pad; dv += 64) {
                uint32_t a0, a1, a2, a3;
                ldmatrix_x4(a0, a1, a2, a3, sdO + swz_bf16_strip64(a_lr, dv + a_lc, 16));
                #pragma unroll
                for (int wn = 0; wn < 4; ++wn) {
                    uint32_t b0, b1;
                    ldmatrix_x2(b0, b1, sV + swz_bf16_strip64(wn * 8 + b_lr, dv + b_lc, BK));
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

            uint32_t da[4][2];
            #pragma unroll
            for (int k16 = 0; k16 < 2; ++k16) {
                int w0 = k16 * 2, w1 = w0 + 1;
                float ds0=p_eff[0][w0]*(s_acc[0][w0]-D_hi)*sm_scale, ds1=p_eff[1][w0]*(s_acc[1][w0]-D_hi)*sm_scale;
                float ds2=p_eff[2][w0]*(s_acc[2][w0]-D_lo)*sm_scale, ds3=p_eff[3][w0]*(s_acc[3][w0]-D_lo)*sm_scale;
                float ds4=p_eff[0][w1]*(s_acc[0][w1]-D_hi)*sm_scale, ds5=p_eff[1][w1]*(s_acc[1][w1]-D_hi)*sm_scale;
                float ds6=p_eff[2][w1]*(s_acc[2][w1]-D_lo)*sm_scale, ds7=p_eff[3][w1]*(s_acc[3][w1]-D_lo)*sm_scale;
                if (wid == 0) {
                    int c00 = w0 * 8 + (lt << 1), c10 = w1 * 8 + (lt << 1);
                    sdS[c00*16+g]=ds0; sdS[(c00+1)*16+g]=ds1; sdS[c00*16+g+8]=ds2; sdS[(c00+1)*16+g+8]=ds3;
                    sdS[c10*16+g]=ds4; sdS[(c10+1)*16+g]=ds5; sdS[c10*16+g+8]=ds6; sdS[(c10+1)*16+g+8]=ds7;
                }
                da[0][k16]=f32x2_to_bf16x2(ds0,ds1); da[1][k16]=f32x2_to_bf16x2(ds2,ds3);
                da[2][k16]=f32x2_to_bf16x2(ds4,ds5); da[3][k16]=f32x2_to_bf16x2(ds6,ds7);
            }

            // dQ += dS @ K (HMMA.16816.F32)
            if (dq_off < dk_pad) {
                #pragma unroll
                for (int k16 = 0; k16 < 2; ++k16) {
                    int k_row = k16 * 16 + kt_lr;
                    #pragma unroll
                    for (int dn = 0; dn < 8; ++dn) {
                        uint32_t b0, b1;
                        ldmatrix_x2_trans(b0, b1, sK + swz_bf16_strip64(k_row, dq_off + dn * 8, BK));
                        mma_m16n8k16_bf16(dq_acc[0][dn], dq_acc[1][dn], dq_acc[2][dn], dq_acc[3][dn], da[0][k16], da[1][k16], da[2][k16], da[3][k16], b0, b1);
                    }
                }
            }
            __syncthreads();

            // Scatter-add dK & dV (4 threads per key across 32 keys = 128 threads!)
            int k_j = tid >> 2, tid_k = tid & 3;
            int tok_j = sIdx[k_j];
            if (tok_j >= 0) {
                float p_col[16], ds_col[16];
                #pragma unroll
                for (int h = 0; h < 16; ++h) {
                    p_col[h]  = (h < hm_len) ? sP[k_j * 16 + h]  : 0.0f;
                    ds_col[h] = (h < hm_len) ? sdS[k_j * 16 + h] : 0.0f;
                }
                float* dk_row = dK_f32 + ((int64_t)tok_j * H_k + hk) * D_k;
                float* dv_row = dV_f32 + ((int64_t)tok_j * H_k + hk) * D_v;
                for (int d = tid_k; d < D_k; d += 4) {
                    float acc = 0.0f;
                    for (int h = 0; h < hm_len; ++h) {
                        float qv = __bfloat162float(Q[((int64_t)q_tok * H_q + q_head_base + h) * D_k + d]);
                        acc = __fmaf_rn(ds_col[h], qv, acc);
                    }
                    if (acc != 0.0f) atomicAdd(&dk_row[d], acc);
                }
                for (int d = tid_k; d < D_v; d += 4) {
                    float acc = 0.0f;
                    for (int h = 0; h < hm_len; ++h) {
                        float dov = __bfloat162float(dO[((int64_t)q_tok * H_q + q_head_base + h) * D_v + d]);
                        acc = __fmaf_rn(p_col[h], dov, acc);
                    }
                    if (acc != 0.0f) atomicAdd(&dv_row[d], acc);
                }
            }
        }
        __syncthreads();
    }

    if (g < hm_len && dq_off < D_k) {
        __nv_bfloat16* dst = dQ_out + ((int64_t)q_tok * H_q + q_head_base + g) * D_k;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            int col = dq_off + dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[0][dn], dq_acc[1][dn]);
            else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[0][dn]);
        }
    }
    if (g + 8 < hm_len && dq_off < D_k) {
        __nv_bfloat16* dst = dQ_out + ((int64_t)q_tok * H_q + q_head_base + g + 8) * D_k;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            int col = dq_off + dn * 8 + lt * 2;
            if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[2][dn], dq_acc[3][dn]);
            else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[2][dn]);
        }
    }
}
