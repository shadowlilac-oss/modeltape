// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// 8A-1: Head-Packed NVFP4 (+ optional MXFP8-64 tail) Gather-Sparse Forward (`OMMA.SF.16864`)
// Grid: (T * H_k * ceil(G/16), 1, 1), Block: (128, 1, 1), dynamic SMEM <= 42 KB!
template <int D_FP4, int TAIL_FP8, int D_V_PAD>
__device__ __forceinline__ void attn_gs_nvfp4_fwd_impl(
    const __nv_bfloat16* __restrict__ Q_bf16,  // [T, H_q, D_k]
    const uint8_t* __restrict__ K_fp4,         // [T * H_k, D_FP4/2]
    const uint8_t* __restrict__ SFK,           // [T * H_k, D_FP4/16]
    const uint8_t* __restrict__ K_fp8,         // optional [T * H_k, TAIL_FP8]
    const uint8_t* __restrict__ SFK8,          // optional [T * H_k, 4]
    const uint8_t* __restrict__ V_fp4,         // [T * H_k, D_V_PAD/2]
    const uint8_t* __restrict__ SFV,           // [T * H_k, D_V_PAD/16]
    const int32_t* __restrict__ indices,       // [T, K_sp] or [T, H_k, K_sp]
    const __nv_bfloat16* __restrict__ sink,    // optional [H_q]
    const int32_t* __restrict__ doc_start,     // optional [T]
    const int32_t* __restrict__ doc_end,       // optional [T]
    __nv_bfloat16* __restrict__ O_out,         // [T, H_q, D_v]
    float* __restrict__ LSE_log2,              // [T, H_q]
    float* __restrict__ p_teacher,             // optional [T, K_sp] (zeroed before launch; summed over H_q)
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap
) {
    ptx_pragma_mma_throughput();
    constexpr int D_QK_PAD   = D_FP4 + TAIL_FP8;
    constexpr int Q_ROW_B    = D_FP4 / 2;       // 64 or 128
    constexpr int SFQ_B      = D_FP4 / 16;      // 8 or 16
    constexpr int V_ROW_B    = D_V_PAD / 2;     // 64 or 128
    constexpr int V_SMEM_STR = V_ROW_B + 16;    // +16B pad -> 0 bank conflicts on V transpose!
    constexpr int SFV_B      = D_V_PAD / 16;    // 8 or 16
    constexpr int N_FP4_CH   = D_FP4 / 64;      // 2 or 4
    constexpr int DV_WARP    = D_V_PAD / 4;     // 32 or 64
    constexpr int DV_NT      = DV_WARP / 8;     // 4 or 8
    constexpr int N_G32_V    = (DV_NT + 3) / 4; // 1 or 2

    extern __shared__ __align__(128) uint8_t smem_raw[];
    uint8_t* sQ    = smem_raw;                                        // 16 * Q_ROW_B
    uint8_t* sQ8   = sQ    + 16 * Q_ROW_B;                            // TAIL_FP8 ? 16 * 64 : 0
    uint8_t* sK    = sQ8   + (TAIL_FP8 > 0 ? 16 * TAIL_FP8 : 0);      // 64 * Q_ROW_B
    uint8_t* sK8   = sK    + 64 * Q_ROW_B;                            // TAIL_FP8 ? 64 * 64 : 0
    uint8_t* sV    = sK8   + (TAIL_FP8 > 0 ? 64 * TAIL_FP8 : 0);      // 64 * V_SMEM_STR
    uint8_t* sVT   = sV    + 64 * V_SMEM_STR;                         // D_V_PAD * 32
    uint8_t* sSFQ  = sVT   + D_V_PAD * 32;                            // 16 * SFQ_B
    uint8_t* sSFQ8 = sSFQ  + 16 * SFQ_B;                              // TAIL_FP8 ? 16 * 4 : 0
    uint8_t* sSFK  = sSFQ8 + (TAIL_FP8 > 0 ? 64 : 0);                 // 64 * SFQ_B
    uint8_t* sSFK8 = sSFK  + 64 * SFQ_B;                              // TAIL_FP8 ? 64 * 4 : 0
    uint8_t* sSFV  = sSFK8 + (TAIL_FP8 > 0 ? 256 : 0);                // 64 * SFV_B
    uint8_t* sSFVT = sSFV  + 64 * SFV_B;                              // D_V_PAD * 4
    int32_t* sIdx  = reinterpret_cast<int32_t*>(sSFVT + D_V_PAD * 4); // 64 * 4 = 256 B
    float*   sRed  = reinterpret_cast<float*>(sIdx + 64);             // 4 * 4 * 32 * 4 * 4 = 8192 B

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, lt = lane & 3, t0 = lane & 1;

    int G = H_q / H_k;
    int num_hm = (G + 15) >> 4;
    int bid = blockIdx.x;
    int hm = bid % num_hm;
    int tmp = bid / num_hm;
    int hk = tmp % H_k;
    int q_tok = tmp / H_k;
    int hm_start = hm * 16;
    int hm_len = G - hm_start;
    if (hm_len > 16) hm_len = 16;
    int q_head_base = hk * G + hm_start;

    int ds_q = (doc_start != nullptr) ? doc_start[q_tok] : 0;
    int de_q = (doc_end   != nullptr) ? doc_end[q_tok]   : T;

    // Step A: On-the-fly quantize <=16 packed query heads into swizzled sQ (+ sQ8)!
    constexpr int N_BLK16 = D_QK_PAD / 16;
    constexpr int FP4_B16 = D_FP4 / 16;
    constexpr int TOT_QB  = 16 * N_BLK16;
    for (int idx = tid; idx < TOT_QB; idx += 128) {
        int r  = idx / N_BLK16;
        int db = idx - r * N_BLK16;
        int c0 = db * 16;
        uint32_t u[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
        if (r < hm_len) {
            const __nv_bfloat16* qp = Q_bf16 + ((int64_t)q_tok * H_q + q_head_base + r) * D_k;
            if (c0 + 16 <= D_k && ((((uintptr_t)(qp + c0)) & 15u) == 0u)) {
                uint4 v0 = *reinterpret_cast<const uint4*>(qp + c0);
                uint4 v1 = *reinterpret_cast<const uint4*>(qp + c0 + 8);
                u[0]=v0.x; u[1]=v0.y; u[2]=v0.z; u[3]=v0.w;
                u[4]=v1.x; u[5]=v1.y; u[6]=v1.z; u[7]=v1.w;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint16_t lo = (c0 + 2*i < D_k)     ? __bfloat16_as_ushort(qp[c0 + 2*i])     : 0u;
                    uint16_t hi = (c0 + 2*i + 1 < D_k) ? __bfloat16_as_ushort(qp[c0 + 2*i + 1]) : 0u;
                    u[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
            }
        }
        float f[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) bf16x2_to_f32x2(u[i], f[2*i], f[2*i+1]);
        float am16 = fmaxf(attn_amax8_f32(f[0],f[1],f[2],f[3],f[4],f[5],f[6],f[7]), attn_amax8_f32(f[8],f[9],f[10],f[11],f[12],f[13],f[14],f[15]));
        float am32 = (TAIL_FP8 > 0) ? attn_bfly_max_1_f32(am16) : am16;
        if constexpr (TAIL_FP8 > 0) {
            if (db >= FP4_B16) {
                uint32_t sfb8; float inv8;
                ue8m0_scale_from_amax_fp8(am32, sfb8, inv8);
                uint32_t q0=cvt_f32x4_to_e4m3x4_u32(f[0]*inv8,f[1]*inv8,f[2]*inv8,f[3]*inv8);
                uint32_t q1=cvt_f32x4_to_e4m3x4_u32(f[4]*inv8,f[5]*inv8,f[6]*inv8,f[7]*inv8);
                uint32_t q2=cvt_f32x4_to_e4m3x4_u32(f[8]*inv8,f[9]*inv8,f[10]*inv8,f[11]*inv8);
                uint32_t q3=cvt_f32x4_to_e4m3x4_u32(f[12]*inv8,f[13]*inv8,f[14]*inv8,f[15]*inv8);
                int db8 = db - FP4_B16;
                *reinterpret_cast<uint4*>(sQ8 + swz_fp8<64>(r, db8 * 16)) = make_uint4(q0,q1,q2,q3);
                if ((db8 & 1) == 0) sSFQ8[r * 4 + (db8 >> 1)] = static_cast<uint8_t>(sfb8);
                continue;
            }
        }
        uint32_t sfb; float inv_s;
        ue4m3_scale_from_amax(am16, sfb, inv_s);
        uint32_t p0 = cvt_f32x8_to_e2m1x8_u32(f[0]*inv_s,f[1]*inv_s,f[2]*inv_s,f[3]*inv_s,f[4]*inv_s,f[5]*inv_s,f[6]*inv_s,f[7]*inv_s);
        uint32_t p1 = cvt_f32x8_to_e2m1x8_u32(f[8]*inv_s,f[9]*inv_s,f[10]*inv_s,f[11]*inv_s,f[12]*inv_s,f[13]*inv_s,f[14]*inv_s,f[15]*inv_s);
        *reinterpret_cast<uint2*>(sQ + swz_strip64(r, db * 8, 16)) = make_uint2(p0, p1);
        sSFQ[r * SFQ_B + db] = static_cast<uint8_t>(sfb);
    }
    __syncthreads();

    uint32_t q_reg[4] = {0u,0u,0u,0u}, sfq_reg = 0u;
    {
        int qlr = lane & 15, qlc = ((lane >> 4) & 1) << 4;
        int sf_r = g + 8 * t0;
        if (wid < N_FP4_CH) {
            ldmatrix_x4(q_reg[0], q_reg[1], q_reg[2], q_reg[3], sQ + swz_strip64(qlr, wid * 32 + qlc, 16));
            sfq_reg = *reinterpret_cast<const uint32_t*>(sSFQ + sf_r * SFQ_B + wid * 4);
        } else if constexpr (TAIL_FP8 > 0) {
            int df8 = wid - N_FP4_CH;
            if (df8 < 2) {
                ldmatrix_x4(q_reg[0], q_reg[1], q_reg[2], q_reg[3], sQ8 + swz_fp8<64>(qlr, df8 * 32 + qlc));
                sfq_reg = *reinterpret_cast<const uint32_t*>(sSFQ8 + sf_r * 4);
            }
        }
    }

    float m_hi = -1e30f, m_lo = -1e30f, l_hi = 0.0f, l_lo = 0.0f;
    if (sink != nullptr) {
        if (g < hm_len)     { m_hi = __bfloat162float(sink[q_head_base + g]) * LOG2E_F;     l_hi = 1.0f; }
        if (g + 8 < hm_len) { m_lo = __bfloat162float(sink[q_head_base + g + 8]) * LOG2E_F; l_lo = 1.0f; }
    }
    float o_acc[4][DV_NT];
    #pragma unroll
    for (int dn = 0; dn < DV_NT; ++dn) { o_acc[0][dn]=0; o_acc[1][dn]=0; o_acc[2][dn]=0; o_acc[3][dn]=0; }

    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap   = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
    bool has_softcap    = (softcap > 0.0f);

    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8;
    int b_lcol = ((lane >> 3) & 1) << 4;
    int dv_off = wid * DV_WARP;
    const int32_t* idx_row = indices + (int64_t)(idx_has_head ? (q_tok * H_k + hk) : q_tok) * K_sp;
    int num_kb = (K_sp + 63) >> 6;

    for (int kb = 0; kb < num_kb; ++kb) {
        int k0 = kb * 64;
        if (tid < 64) {
            int gk = k0 + tid;
            int tok = (gk < K_sp) ? idx_row[gk] : -1;
            if (tok < 0 || tok >= T || tok < ds_q || tok >= de_q) tok = -1;
            else if (causal && tok > q_tok) tok = -1;
            else if (window_size > 0 && tok < q_tok - window_size + 1) tok = -1;
            sIdx[tid] = tok;
        }
        __syncthreads();

        // 1. Coalesced LDG.128 gather of 64 K (+ K8) and V rows
        constexpr int K_V4_PR = Q_ROW_B / 16;
        for (int i = tid; i < 64 * K_V4_PR; i += 128) {
            int r = i / K_V4_PR, vc = i - r * K_V4_PR;
            int tok = sIdx[r];
            uint4 v = make_uint4(0u,0u,0u,0u);
            if (tok >= 0) v = *reinterpret_cast<const uint4*>(K_fp4 + ((int64_t)tok * H_k + hk) * Q_ROW_B + vc * 16);
            *reinterpret_cast<uint4*>(sK + swz_strip64(r, vc * 16, 64)) = v;
        }
        constexpr int SFK_U32_PR = SFQ_B / 4;
        for (int i = tid; i < 64 * SFK_U32_PR; i += 128) {
            int r = i / SFK_U32_PR, sc = i - r * SFK_U32_PR;
            int tok = sIdx[r];
            uint32_t sv = (tok >= 0) ? *reinterpret_cast<const uint32_t*>(SFK + ((int64_t)tok * H_k + hk) * SFQ_B + sc * 4) : 0u;
            *reinterpret_cast<uint32_t*>(sSFK + i * 4) = sv;
        }
        if constexpr (TAIL_FP8 > 0) {
            for (int i = tid; i < 256; i += 128) {
                int r = i >> 2, vc = i & 3;
                int tok = sIdx[r];
                uint4 v = (tok >= 0) ? *reinterpret_cast<const uint4*>(K_fp8 + ((int64_t)tok * H_k + hk) * TAIL_FP8 + vc * 16) : make_uint4(0u,0u,0u,0u);
                *reinterpret_cast<uint4*>(sK8 + swz_fp8<64>(r, vc * 16)) = v;
            }
            if (tid < 64) {
                int tok = sIdx[tid];
                *reinterpret_cast<uint32_t*>(sSFK8 + tid * 4) = (tok >= 0) ? *reinterpret_cast<const uint32_t*>(SFK8 + ((int64_t)tok * H_k + hk) * 4) : 0u;
            }
        }
        constexpr int V_V4_PR = V_ROW_B / 16;
        for (int i = tid; i < 64 * V_V4_PR; i += 128) {
            int r = i / V_V4_PR, vc = i - r * V_V4_PR;
            int tok = sIdx[r];
            uint4 v = (tok >= 0) ? *reinterpret_cast<const uint4*>(V_fp4 + ((int64_t)tok * H_k + hk) * V_ROW_B + vc * 16) : make_uint4(0u,0u,0u,0u);
            *reinterpret_cast<uint4*>(sV + r * V_SMEM_STR + vc * 16) = v;
        }
        constexpr int SFV_U32_PR = SFV_B / 4;
        for (int i = tid; i < 64 * SFV_U32_PR; i += 128) {
            int r = i / SFV_U32_PR, sc = i - r * SFV_U32_PR;
            int tok = sIdx[r];
            uint32_t sv = (tok >= 0) ? *reinterpret_cast<const uint32_t*>(SFV + ((int64_t)tok * H_k + hk) * SFV_B + sc * 4) : 0u;
            *reinterpret_cast<uint32_t*>(sSFV + i * 4) = sv;
        }
        __syncthreads();

        // 2. SMEM transpose 64 x D_v -> swizzled K_SW32 sVT [D_V_PAD, 32] + sSFVT [D_V_PAD, 4]!
        constexpr int TR_PAIRS = (D_V_PAD / 2) * 4;
        for (int idx = tid; idx < TR_PAIRS; idx += 128) {
            int dp = idx >> 2, tb = idx & 3, d0 = dp << 1, sfc = d0 >> 4;
            float fe[16], fo[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int rk = (tb << 4) + j;
                decode_e2m1x2_byte_scaled(sV[rk * V_SMEM_STR + dp], sSFV[rk * SFV_B + sfc], fe[j], fo[j]);
            }
            uint32_t sfe, sfo; float inve, invo;
            ue4m3_scale_from_amax(fmaxf(attn_amax8_f32(fe[0],fe[1],fe[2],fe[3],fe[4],fe[5],fe[6],fe[7]), attn_amax8_f32(fe[8],fe[9],fe[10],fe[11],fe[12],fe[13],fe[14],fe[15])), sfe, inve);
            uint32_t pe0 = cvt_f32x8_to_e2m1x8_u32(fe[0]*inve,fe[1]*inve,fe[2]*inve,fe[3]*inve,fe[4]*inve,fe[5]*inve,fe[6]*inve,fe[7]*inve);
            uint32_t pe1 = cvt_f32x8_to_e2m1x8_u32(fe[8]*inve,fe[9]*inve,fe[10]*inve,fe[11]*inve,fe[12]*inve,fe[13]*inve,fe[14]*inve,fe[15]*inve);
            *reinterpret_cast<uint2*>(sVT + swz_fp8<32>(d0, tb * 8)) = make_uint2(pe0, pe1);
            sSFVT[d0 * 4 + tb] = static_cast<uint8_t>(sfe);

            ue4m3_scale_from_amax(fmaxf(attn_amax8_f32(fo[0],fo[1],fo[2],fo[3],fo[4],fo[5],fo[6],fo[7]), attn_amax8_f32(fo[8],fo[9],fo[10],fo[11],fo[12],fo[13],fo[14],fo[15])), sfo, invo);
            uint32_t po0 = cvt_f32x8_to_e2m1x8_u32(fo[0]*invo,fo[1]*invo,fo[2]*invo,fo[3]*invo,fo[4]*invo,fo[5]*invo,fo[6]*invo,fo[7]*invo);
            uint32_t po1 = cvt_f32x8_to_e2m1x8_u32(fo[8]*invo,fo[9]*invo,fo[10]*invo,fo[11]*invo,fo[12]*invo,fo[13]*invo,fo[14]*invo,fo[15]*invo);
            *reinterpret_cast<uint2*>(sVT + swz_fp8<32>(d0 + 1, tb * 8)) = make_uint2(po0, po1);
            sSFVT[(d0 + 1) * 4 + tb] = static_cast<uint8_t>(sfo);
        }
        __syncthreads();

        // 3. Q @ K^T (OMMA.SF.16864 + optional QMMA.SF.16832) + 4-warp sRed + Softmax + PV!
        float s_acc[4][8];
        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
        uint32_t b_buf[4][2];
        if (wid < N_FP4_CH) {
            uint32_t sfk0 = *reinterpret_cast<const uint32_t*>(sSFK + (lt * 8 + g) * SFQ_B + wid * 4);
            uint32_t sfk1 = *reinterpret_cast<const uint32_t*>(sSFK + (32 + lt * 8 + g) * SFQ_B + wid * 4);
            int col_dk = wid * 32 + b_lcol;
            ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sK + swz_strip64(b_lrow, col_dk, 64));
            #pragma unroll
            for (int wp = 0; wp < 4; ++wp) {
                int cur = wp & 1, nxt = cur ^ 1;
                if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sK + swz_strip64((wp + 1) * 16 + b_lrow, col_dk, 64));
                if (wp == 0) { omma_sf_16864_bt<0,0,0,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk0); omma_sf_16864_bt<0,0,0,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk0); }
                else if (wp == 1) { omma_sf_16864_bt<0,0,0,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk0); omma_sf_16864_bt<0,0,0,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk0); }
                else if (wp == 2) { omma_sf_16864_bt<0,0,0,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk1); omma_sf_16864_bt<0,0,0,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk1); }
                else { omma_sf_16864_bt<0,0,0,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk1); omma_sf_16864_bt<0,0,0,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk1); }
            }
        } else if constexpr (TAIL_FP8 > 0) {
            int df8 = wid - N_FP4_CH;
            uint32_t sfk8_0 = *reinterpret_cast<const uint32_t*>(sSFK8 + (lt * 8 + g) * 4);
            uint32_t sfk8_1 = *reinterpret_cast<const uint32_t*>(sSFK8 + (32 + lt * 8 + g) * 4);
            int col8 = df8 * 32 + b_lcol;
            ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sK8 + swz_fp8<64>(b_lrow, col8));
            #pragma unroll
            for (int wp = 0; wp < 4; ++wp) {
                int cur = wp & 1, nxt = cur ^ 1;
                if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sK8 + swz_fp8<64>((wp + 1) * 16 + b_lrow, col8));
                if (df8 == 0) {
                    if (wp == 0) { qmma_sf_16832_bt<0,0,0,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_0); qmma_sf_16832_bt<0,0,0,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_0); }
                    else if (wp == 1) { qmma_sf_16832_bt<0,0,0,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_0); qmma_sf_16832_bt<0,0,0,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_0); }
                    else if (wp == 2) { qmma_sf_16832_bt<0,0,0,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_1); qmma_sf_16832_bt<0,0,0,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_1); }
                    else { qmma_sf_16832_bt<0,0,0,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_1); qmma_sf_16832_bt<0,0,0,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_1); }
                } else {
                    if (wp == 0) { qmma_sf_16832_bt<1,0,1,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_0); qmma_sf_16832_bt<1,0,1,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_0); }
                    else if (wp == 1) { qmma_sf_16832_bt<1,0,1,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_0); qmma_sf_16832_bt<1,0,1,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_0); }
                    else if (wp == 2) { qmma_sf_16832_bt<1,0,1,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_1); qmma_sf_16832_bt<1,0,1,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_1); }
                    else { qmma_sf_16832_bt<1,0,1,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_1); qmma_sf_16832_bt<1,0,1,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_1); }
                }
            }
        }

        // Reduce s_acc across 4 warps via 8KB sRed[4][4][32][4]
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int wn = grp * 4 + k;
                *reinterpret_cast<float4*>(sRed + ((wid * 4 + k) * 32 + lane) * 4) = make_float4(s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn]);
            }
            __syncthreads();
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int wn = grp * 4 + k;
                float4 a0 = *reinterpret_cast<const float4*>(sRed + ((0 * 4 + k) * 32 + lane) * 4);
                float4 a1 = *reinterpret_cast<const float4*>(sRed + ((1 * 4 + k) * 32 + lane) * 4);
                float4 a2 = *reinterpret_cast<const float4*>(sRed + ((2 * 4 + k) * 32 + lane) * 4);
                float4 a3 = *reinterpret_cast<const float4*>(sRed + ((3 * 4 + k) * 32 + lane) * 4);
                s_acc[0][wn] = (a0.x + a1.x) + (a2.x + a3.x);
                s_acc[1][wn] = (a0.y + a1.y) + (a2.y + a3.y);
                s_acc[2][wn] = (a0.z + a1.z) + (a2.z + a3.z);
                s_acc[3][wn] = (a0.w + a1.w) + (a2.w + a3.w);
            }
            __syncthreads();
        }

        #pragma unroll
        for (int wn = 0; wn < 8; ++wn) {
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
        }

        float bmax_hi[4], bmax_lo[4];
        float tmax_hi = -1e30f, tmax_lo = -1e30f;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            int w0 = blk * 2, w1 = w0 + 1;
            float mh = attn_quad_max_f32(fmaxf(fmaxf(s_acc[0][w0], s_acc[1][w0]), fmaxf(s_acc[0][w1], s_acc[1][w1])));
            float ml = attn_quad_max_f32(fmaxf(fmaxf(s_acc[2][w0], s_acc[3][w0]), fmaxf(s_acc[2][w1], s_acc[3][w1])));
            bmax_hi[blk] = mh; bmax_lo[blk] = ml;
            tmax_hi = fmaxf(tmax_hi, mh); tmax_lo = fmaxf(tmax_lo, ml);
        }
        float m_new_hi = fmaxf(m_hi, tmax_hi), m_new_lo = fmaxf(m_lo, tmax_lo);
        if (!__all_sync(0xffffffffu, ((tmax_hi - m_new_hi) < -11.5f) && ((tmax_lo - m_new_lo) < -11.5f))) {
            if (m_new_hi > m_hi) {
                float ah = fast_ex2_f32(m_hi - m_new_hi); l_hi *= ah;
                #pragma unroll
                for (int dn = 0; dn < DV_NT; ++dn) { o_acc[0][dn] *= ah; o_acc[1][dn] *= ah; }
                m_hi = m_new_hi;
            }
            if (m_new_lo > m_lo) {
                float al = fast_ex2_f32(m_lo - m_new_lo); l_lo *= al;
                #pragma unroll
                for (int dn = 0; dn < DV_NT; ++dn) { o_acc[2][dn] *= al; o_acc[3][dn] *= al; }
                m_lo = m_new_lo;
            }
            uint32_t sf_hi_p = 0u, sf_lo_p = 0u, sf_hi_r = 0u, sf_lo_r = 0u;
            #pragma unroll
            for (int blk = 0; blk < 4; ++blk) {
                int w0 = blk * 2, w1 = w0 + 1;
                float eh, p2h, el, p2l; uint32_t sbh, sbl; int ah, al;
                pow2_scale_for_p_block_ue4m3(bmax_hi[blk] - m_hi, eh, sbh, p2h, ah);
                pow2_scale_for_p_block_ue4m3(bmax_lo[blk] - m_lo, el, sbl, p2l, al);
                sf_hi_p |= (sbh << (blk * 8)); sf_lo_p |= (sbl << (blk * 8));
                sf_hi_r |= (((sbh > 24u) ? (sbh - 24u) : 0u) << (blk * 8));
                sf_lo_r |= (((sbl > 24u) ? (sbl - 24u) : 0u) << (blk * 8));
                float oh = ah ? (m_hi + eh) : 1e20f, ol = al ? (m_lo + el) : 1e20f;
                float p0=fast_ex2_f32(s_acc[0][w0]-oh), p1=fast_ex2_f32(s_acc[1][w0]-oh), p2=fast_ex2_f32(s_acc[0][w1]-oh), p3=fast_ex2_f32(s_acc[1][w1]-oh);
                s_acc[0][w0]=p0; s_acc[1][w0]=p1; s_acc[0][w1]=p2; s_acc[1][w1]=p3;
                l_hi += attn_quad_sum_f32(p2h * ((p0+p1)+(p2+p3)));
                p0=fast_ex2_f32(s_acc[2][w0]-ol); p1=fast_ex2_f32(s_acc[3][w0]-ol); p2=fast_ex2_f32(s_acc[2][w1]-ol); p3=fast_ex2_f32(s_acc[3][w1]-ol);
                s_acc[2][w0]=p0; s_acc[3][w0]=p1; s_acc[2][w1]=p2; s_acc[3][w1]=p3;
                l_lo += attn_quad_sum_f32(p2l * ((p0+p1)+(p2+p3)));
            }
            uint32_t raw_a0 = cvt_f32x8_to_e2m1x8_u32(s_acc[0][0],s_acc[1][0],s_acc[0][1],s_acc[1][1],s_acc[0][2],s_acc[1][2],s_acc[0][3],s_acc[1][3]);
            uint32_t raw_a1 = cvt_f32x8_to_e2m1x8_u32(s_acc[2][0],s_acc[3][0],s_acc[2][1],s_acc[3][1],s_acc[2][2],s_acc[3][2],s_acc[2][3],s_acc[3][3]);
            uint32_t raw_a2 = cvt_f32x8_to_e2m1x8_u32(s_acc[0][4],s_acc[1][4],s_acc[0][5],s_acc[1][5],s_acc[0][6],s_acc[1][6],s_acc[0][7],s_acc[1][7]);
            uint32_t raw_a3 = cvt_f32x8_to_e2m1x8_u32(s_acc[2][4],s_acc[3][4],s_acc[2][5],s_acc[3][5],s_acc[2][6],s_acc[3][6],s_acc[2][7],s_acc[3][7]);
            uint32_t pa0 = transpose_4x4_bytes_quad(raw_a0, lt);
            uint32_t pa1 = transpose_4x4_bytes_quad(raw_a1, lt);
            uint32_t pa2 = transpose_4x4_bytes_quad(raw_a2, lt);
            uint32_t pa3 = transpose_4x4_bytes_quad(raw_a3, lt);
            uint32_t sfp_reg = (t0 == 0) ? sf_hi_p : sf_lo_p;

            // O' 2-pass NVFP4 residual P@V correction on hot tiles (matches godfile attn_qat_o_prime=True!)
            int do_res = 0;
            uint32_t ra0 = 0u, ra1 = 0u, ra2 = 0u, ra3 = 0u, sfp_res = 0u;
            if (!__all_sync(0xffffffffu, ((tmax_hi - m_hi) <= -2.0f) && ((tmax_lo - m_lo) <= -2.0f))) {
                do_res = 1;
                float r0, r1, r2, r3, r4, r5, r6, r7;
                cvt_e2m1x8_u32_to_f32x8(raw_a0, r0, r1, r2, r3, r4, r5, r6, r7);
                ra0 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32((s_acc[0][0]-r0)*8.0f,(s_acc[1][0]-r1)*8.0f,(s_acc[0][1]-r2)*8.0f,(s_acc[1][1]-r3)*8.0f,(s_acc[0][2]-r4)*8.0f,(s_acc[1][2]-r5)*8.0f,(s_acc[0][3]-r6)*8.0f,(s_acc[1][3]-r7)*8.0f), lt);
                cvt_e2m1x8_u32_to_f32x8(raw_a1, r0, r1, r2, r3, r4, r5, r6, r7);
                ra1 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32((s_acc[2][0]-r0)*8.0f,(s_acc[3][0]-r1)*8.0f,(s_acc[2][1]-r2)*8.0f,(s_acc[3][1]-r3)*8.0f,(s_acc[2][2]-r4)*8.0f,(s_acc[3][2]-r5)*8.0f,(s_acc[2][3]-r6)*8.0f,(s_acc[3][3]-r7)*8.0f), lt);
                cvt_e2m1x8_u32_to_f32x8(raw_a2, r0, r1, r2, r3, r4, r5, r6, r7);
                ra2 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32((s_acc[0][4]-r0)*8.0f,(s_acc[1][4]-r1)*8.0f,(s_acc[0][5]-r2)*8.0f,(s_acc[1][5]-r3)*8.0f,(s_acc[0][6]-r4)*8.0f,(s_acc[1][6]-r5)*8.0f,(s_acc[0][7]-r6)*8.0f,(s_acc[1][7]-r7)*8.0f), lt);
                cvt_e2m1x8_u32_to_f32x8(raw_a3, r0, r1, r2, r3, r4, r5, r6, r7);
                ra3 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_u32((s_acc[2][4]-r0)*8.0f,(s_acc[3][4]-r1)*8.0f,(s_acc[2][5]-r2)*8.0f,(s_acc[3][5]-r3)*8.0f,(s_acc[2][6]-r4)*8.0f,(s_acc[3][6]-r5)*8.0f,(s_acc[2][7]-r6)*8.0f,(s_acc[3][7]-r7)*8.0f), lt);
                sfp_res = (t0 == 0) ? sf_hi_r : sf_lo_r;
            }

            uint32_t sfvt[N_G32_V];
            #pragma unroll
            for (int g32 = 0; g32 < N_G32_V; ++g32)
                sfvt[g32] = *reinterpret_cast<const uint32_t*>(sSFVT + (dv_off + g32 * 32 + lt * 8 + g) * 4);
            ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sVT + swz_fp8<32>(dv_off + b_lrow, b_lcol));
            #pragma unroll
            for (int dp = 0; dp < DV_NT / 2; ++dp) {
                int cur = dp & 1, nxt = cur ^ 1;
                if (dp + 1 < DV_NT / 2) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sVT + swz_fp8<32>(dv_off + (dp + 1) * 16 + b_lrow, b_lcol));
                int d0 = dp * 2, d1 = d0 + 1;
                uint32_t sfu = sfvt[dp >> 1];
                if ((dp & 1) == 0) {
                    omma_sf_16864_bt<0,0,0,0>(o_acc[0][d0],o_acc[1][d0],o_acc[2][d0],o_acc[3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfu);
                    omma_sf_16864_bt<0,0,0,1>(o_acc[0][d1],o_acc[1][d1],o_acc[2][d1],o_acc[3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfu);
                    if (do_res) {
                        omma_sf_16864_bt<0,0,0,0>(o_acc[0][d0],o_acc[1][d0],o_acc[2][d0],o_acc[3][d0], ra0,ra1,ra2,ra3, b_buf[0][cur],b_buf[1][cur], sfp_res, sfu);
                        omma_sf_16864_bt<0,0,0,1>(o_acc[0][d1],o_acc[1][d1],o_acc[2][d1],o_acc[3][d1], ra0,ra1,ra2,ra3, b_buf[2][cur],b_buf[3][cur], sfp_res, sfu);
                    }
                } else {
                    omma_sf_16864_bt<0,0,0,2>(o_acc[0][d0],o_acc[1][d0],o_acc[2][d0],o_acc[3][d0], pa0,pa1,pa2,pa3, b_buf[0][cur],b_buf[1][cur], sfp_reg, sfu);
                    omma_sf_16864_bt<0,0,0,3>(o_acc[0][d1],o_acc[1][d1],o_acc[2][d1],o_acc[3][d1], pa0,pa1,pa2,pa3, b_buf[2][cur],b_buf[3][cur], sfp_reg, sfu);
                    if (do_res) {
                        omma_sf_16864_bt<0,0,0,2>(o_acc[0][d0],o_acc[1][d0],o_acc[2][d0],o_acc[3][d0], ra0,ra1,ra2,ra3, b_buf[0][cur],b_buf[1][cur], sfp_res, sfu);
                        omma_sf_16864_bt<0,0,0,3>(o_acc[0][d1],o_acc[1][d1],o_acc[2][d1],o_acc[3][d1], ra0,ra1,ra2,ra3, b_buf[2][cur],b_buf[3][cur], sfp_res, sfu);
                    }
                }
            }
        }
        __syncthreads();
    }

    float inv_l_hi = (l_hi > 1e-20f) ? (attn_rcp_f32(l_hi) * ATTN_PRESCALE_INV) : 0.0f;
    float inv_l_lo = (l_lo > 1e-20f) ? (attn_rcp_f32(l_lo) * ATTN_PRESCALE_INV) : 0.0f;
    float lse_hi   = (l_hi > 1e-20f) ? (m_hi + attn_lg2_f32(l_hi)) : -1e30f;
    float lse_lo   = (l_lo > 1e-20f) ? (m_lo + attn_lg2_f32(l_lo)) : -1e30f;
    if (g < hm_len) {
        int hq = q_head_base + g;
        __nv_bfloat16* dst = O_out + ((int64_t)q_tok * H_q + hq) * D_v;
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            int col = dv_off + dn * 8 + lt * 2;
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[0][dn] * inv_l_hi, o_acc[1][dn] * inv_l_hi);
            else if (col < D_v)     dst[col] = __float2bfloat16(o_acc[0][dn] * inv_l_hi);
        }
        if (wid == 0 && lt == 0) LSE_log2[(int64_t)q_tok * H_q + hq] = lse_hi;
    }
    if (g + 8 < hm_len) {
        int hq = q_head_base + g + 8;
        __nv_bfloat16* dst = O_out + ((int64_t)q_tok * H_q + hq) * D_v;
        #pragma unroll
        for (int dn = 0; dn < DV_NT; ++dn) {
            int col = dv_off + dn * 8 + lt * 2;
            if (col + 1 < D_v)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(o_acc[2][dn] * inv_l_lo, o_acc[3][dn] * inv_l_lo);
            else if (col < D_v)     dst[col] = __float2bfloat16(o_acc[2][dn] * inv_l_lo);
        }
        if (wid == 0 && lt == 0) LSE_log2[(int64_t)q_tok * H_q + hq] = lse_lo;
    }

    // Optional detached teacher probability mass p_teacher[q_tok, gk] = sum_h exp2(S - LSE_log2)
    // ZERO overhead when p_teacher == nullptr! Reuses q_reg/sfq_reg & finalized lse_hi/lse_lo!
    if (p_teacher != nullptr) {
        __syncthreads();
        for (int kb = 0; kb < num_kb; ++kb) {
            int k0 = kb * 64;
            if (tid < 64) {
                int gk = k0 + tid;
                int tok = (gk < K_sp) ? idx_row[gk] : -1;
                if (tok < 0 || tok >= T || tok < ds_q || tok >= de_q) tok = -1;
                else if (causal && tok > q_tok) tok = -1;
                else if (window_size > 0 && tok < q_tok - window_size + 1) tok = -1;
                sIdx[tid] = tok;
            }
            __syncthreads();

            constexpr int K_V4_PR = Q_ROW_B / 16;
            for (int i = tid; i < 64 * K_V4_PR; i += 128) {
                int r = i / K_V4_PR, vc = i - r * K_V4_PR, tok = sIdx[r];
                uint4 v = (tok >= 0) ? *reinterpret_cast<const uint4*>(K_fp4 + ((int64_t)tok * H_k + hk) * Q_ROW_B + vc * 16) : make_uint4(0u,0u,0u,0u);
                *reinterpret_cast<uint4*>(sK + swz_strip64(r, vc * 16, 64)) = v;
            }
            constexpr int SFK_U32_PR = SFQ_B / 4;
            for (int i = tid; i < 64 * SFK_U32_PR; i += 128) {
                int r = i / SFK_U32_PR, sc = i - r * SFK_U32_PR, tok = sIdx[r];
                *reinterpret_cast<uint32_t*>(sSFK + i * 4) = (tok >= 0) ? *reinterpret_cast<const uint32_t*>(SFK + ((int64_t)tok * H_k + hk) * SFQ_B + sc * 4) : 0u;
            }
            if constexpr (TAIL_FP8 > 0) {
                for (int i = tid; i < 256; i += 128) {
                    int r = i >> 2, vc = i & 3, tok = sIdx[r];
                    uint4 v = (tok >= 0) ? *reinterpret_cast<const uint4*>(K_fp8 + ((int64_t)tok * H_k + hk) * TAIL_FP8 + vc * 16) : make_uint4(0u,0u,0u,0u);
                    *reinterpret_cast<uint4*>(sK8 + swz_fp8<64>(r, vc * 16)) = v;
                }
                if (tid < 64) {
                    int tok = sIdx[tid];
                    *reinterpret_cast<uint32_t*>(sSFK8 + tid * 4) = (tok >= 0) ? *reinterpret_cast<const uint32_t*>(SFK8 + ((int64_t)tok * H_k + hk) * 4) : 0u;
                }
            }
            __syncthreads();

            float s_acc[4][8];
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
            uint32_t b_buf[4][2];
            if (wid < N_FP4_CH) {
                uint32_t sfk0 = *reinterpret_cast<const uint32_t*>(sSFK + (lt * 8 + g) * SFQ_B + wid * 4);
                uint32_t sfk1 = *reinterpret_cast<const uint32_t*>(sSFK + (32 + lt * 8 + g) * SFQ_B + wid * 4);
                int col_dk = wid * 32 + b_lcol;
                ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sK + swz_strip64(b_lrow, col_dk, 64));
                #pragma unroll
                for (int wp = 0; wp < 4; ++wp) {
                    int cur = wp & 1, nxt = cur ^ 1;
                    if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sK + swz_strip64((wp + 1) * 16 + b_lrow, col_dk, 64));
                    if (wp == 0) { omma_sf_16864_bt<0,0,0,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk0); omma_sf_16864_bt<0,0,0,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk0); }
                    else if (wp == 1) { omma_sf_16864_bt<0,0,0,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk0); omma_sf_16864_bt<0,0,0,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk0); }
                    else if (wp == 2) { omma_sf_16864_bt<0,0,0,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk1); omma_sf_16864_bt<0,0,0,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk1); }
                    else { omma_sf_16864_bt<0,0,0,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk1); omma_sf_16864_bt<0,0,0,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk1); }
                }
            } else if constexpr (TAIL_FP8 > 0) {
                int df8 = wid - N_FP4_CH;
                uint32_t sfk8_0 = *reinterpret_cast<const uint32_t*>(sSFK8 + (lt * 8 + g) * 4);
                uint32_t sfk8_1 = *reinterpret_cast<const uint32_t*>(sSFK8 + (32 + lt * 8 + g) * 4);
                int col8 = df8 * 32 + b_lcol;
                ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sK8 + swz_fp8<64>(b_lrow, col8));
                #pragma unroll
                for (int wp = 0; wp < 4; ++wp) {
                    int cur = wp & 1, nxt = cur ^ 1;
                    if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sK8 + swz_fp8<64>((wp + 1) * 16 + b_lrow, col8));
                    if (df8 == 0) {
                        if (wp == 0) { qmma_sf_16832_bt<0,0,0,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_0); qmma_sf_16832_bt<0,0,0,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_0); }
                        else if (wp == 1) { qmma_sf_16832_bt<0,0,0,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_0); qmma_sf_16832_bt<0,0,0,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_0); }
                        else if (wp == 2) { qmma_sf_16832_bt<0,0,0,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_1); qmma_sf_16832_bt<0,0,0,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_1); }
                        else { qmma_sf_16832_bt<0,0,0,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_1); qmma_sf_16832_bt<0,0,0,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_1); }
                    } else {
                        if (wp == 0) { qmma_sf_16832_bt<1,0,1,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_0); qmma_sf_16832_bt<1,0,1,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_0); }
                        else if (wp == 1) { qmma_sf_16832_bt<1,0,1,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_0); qmma_sf_16832_bt<1,0,1,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_0); }
                        else if (wp == 2) { qmma_sf_16832_bt<1,0,1,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_1); qmma_sf_16832_bt<1,0,1,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_1); }
                        else { qmma_sf_16832_bt<1,0,1,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[0][cur],b_buf[1][cur], sfq_reg, sfk8_1); qmma_sf_16832_bt<1,0,1,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], q_reg[0],q_reg[1],q_reg[2],q_reg[3], b_buf[2][cur],b_buf[3][cur], sfq_reg, sfk8_1); }
                    }
                }
            }
            #pragma unroll
            for (int grp = 0; grp < 2; ++grp) {
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    int wn = grp * 4 + k;
                    *reinterpret_cast<float4*>(sRed + ((wid * 4 + k) * 32 + lane) * 4) = make_float4(s_acc[0][wn], s_acc[1][wn], s_acc[2][wn], s_acc[3][wn]);
                }
                __syncthreads();
                if (wid == 0) {
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        int wn = grp * 4 + k;
                        float4 a0 = *reinterpret_cast<const float4*>(sRed + ((0 * 4 + k) * 32 + lane) * 4);
                        float4 a1 = *reinterpret_cast<const float4*>(sRed + ((1 * 4 + k) * 32 + lane) * 4);
                        float4 a2 = *reinterpret_cast<const float4*>(sRed + ((2 * 4 + k) * 32 + lane) * 4);
                        float4 a3 = *reinterpret_cast<const float4*>(sRed + ((3 * 4 + k) * 32 + lane) * 4);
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
}

#define DEF_GS_NVFP4_FWD(NAME, DFP4, TAIL, DVP) \
extern "C" __global__ __launch_bounds__(128, 1) void NAME( \
    const __nv_bfloat16* q, const uint8_t* k4, const uint8_t* sfk, const uint8_t* k8, const uint8_t* sfk8, \
    const uint8_t* v4, const uint8_t* sfv, const int32_t* idx, const __nv_bfloat16* sink, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* o, float* lse, float* p_teacher, \
    int T, int Hq, int Hk, int Dk, int Dv, int Ksp, int idx_h, int causal, int win, float scale, float cap \
) { attn_gs_nvfp4_fwd_impl<DFP4, TAIL, DVP>(q,k4,sfk,k8,sfk8,v4,sfv,idx,sink,ds,de,o,lse,p_teacher,T,Hq,Hk,Dk,Dv,Ksp,idx_h,causal,win,scale,cap); }

DEF_GS_NVFP4_FWD(mt_attn_gs_nvfp4_fwd_128,    128,  0, 128)
DEF_GS_NVFP4_FWD(mt_attn_gs_nvfp4_fwd_mla192, 128, 64, 128)
DEF_GS_NVFP4_FWD(mt_attn_gs_nvfp4_fwd_256,    256,  0, 256)
