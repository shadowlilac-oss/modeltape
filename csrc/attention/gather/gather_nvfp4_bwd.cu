// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// Grid: (T * H_k * ceil(G/16), 1, 1), Block: (256, 1, 1), dynamic SMEM <= 60 KB!
template <int D_FP4, int TAIL_FP8, int D_V_PAD>
__device__ __forceinline__ void attn_gs_nvfp4_bwd_impl(
    const __nv_bfloat16* __restrict__ Q_bf16,
    const __nv_bfloat16* __restrict__ dO_bf16,
    const uint8_t* __restrict__ K_fp4,   const uint8_t* __restrict__ SFK,
    const uint8_t* __restrict__ K_fp8,   const uint8_t* __restrict__ SFK8,
    const uint8_t* __restrict__ V_fp4,   const uint8_t* __restrict__ SFV,
    const int32_t* __restrict__ indices,
    const float*   __restrict__ LSE_log2,
    const float*   __restrict__ Delta,
    const int32_t* __restrict__ doc_start,
    const int32_t* __restrict__ doc_end,
    __nv_bfloat16* __restrict__ dQ_out,
    uint16_t*      __restrict__ dK_f16,  // [T * H_k, D_QK_PAD] zeroed, scaled by 16.0f!
    uint16_t*      __restrict__ dV_f16,  // [T * H_k, D_V_PAD]  zeroed, scaled by 16.0f!
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp,
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap,
    const float* __restrict__ do_scale_pair
) {
    ptx_pragma_mma_throughput();
    constexpr int D_QK_PAD = D_FP4 + TAIL_FP8;
    constexpr int Q_ROW_B  = D_FP4 / 2;
    constexpr int V_ROW_B  = D_V_PAD / 2;
    constexpr int SFQ_B    = D_FP4 / 16;
    constexpr int SFV_B    = D_V_PAD / 16;
    constexpr int N_FP4_CH = D_FP4 / 64;
    constexpr int N_DV_CH  = D_V_PAD / 64;
    constexpr int DQ_WARP  = D_QK_PAD / 4; // 32 (D=128), 48 (MLA192), 64 (D=256)
    constexpr int DQ_NT    = DQ_WARP / 8;  // 4, 6, 8
    constexpr int N_G32_Q  = (DQ_NT + 3) / 4; // 1 or 2

    constexpr int V_KT_B = (64 * V_ROW_B > D_QK_PAD * 32) ? (64 * V_ROW_B) : (D_QK_PAD * 32);

    extern __shared__ __align__(128) uint8_t smem_raw[];
    __nv_bfloat16* sQ_bf  = reinterpret_cast<__nv_bfloat16*>(smem_raw);       // 16 * D_QK_PAD * 2
    __nv_bfloat16* sdO_bf = sQ_bf + 16 * D_QK_PAD;                             // 16 * D_V_PAD * 2
    uint8_t* sK     = reinterpret_cast<uint8_t*>(sdO_bf + 16 * D_V_PAD);       // 64 * Q_ROW_B (also temp sQ/sdO!)
    uint8_t* sQ8    = sK    + 64 * Q_ROW_B;                                    // TAIL_FP8 ? 16 * 64 : 0
    uint8_t* sK8    = sQ8   + (TAIL_FP8 > 0 ? 16 * TAIL_FP8 : 0);              // TAIL_FP8 ? 64 * 64 : 0
    uint8_t* sV_KT  = sK8   + (TAIL_FP8 > 0 ? 64 * TAIL_FP8 : 0);              // max(64*V_ROW_B, D_QK_PAD*32)
    uint8_t* sSFtmp = sV_KT + V_KT_B;                                          // 16 * max(SFQ_B, SFV_B)
    uint8_t* sSFQ8  = sSFtmp + 16 * (SFQ_B > SFV_B ? SFQ_B : SFV_B);           // TAIL_FP8 ? 64 : 0
    uint8_t* sSFK   = sSFQ8 + (TAIL_FP8 > 0 ? 64 : 0);                         // 64 * SFQ_B
    uint8_t* sSFK8  = sSFK  + 64 * SFQ_B;                                      // TAIL_FP8 ? 256 : 0
    uint8_t* sSFV   = sSFK8 + (TAIL_FP8 > 0 ? 256 : 0);                        // 64 * SFV_B
    uint8_t* sSFKT  = sSFV  + 64 * SFV_B;                                      // (D_QK_PAD + 32) * 4 (pad for g32 reads!)
    int32_t* sIdx   = reinterpret_cast<int32_t*>(sSFKT + (D_QK_PAD + 32) * 4); // 64 * 4 = 256 B
    float*   sL     = reinterpret_cast<float*>(sIdx + 64);                     // 16 floats
    float*   sD     = sL + 16;                                                 // 16 floats
    float*   sP     = sD + 16;                                                 // 64 * 16 floats = 4 KB
    float*   sdS    = sP + 1024;                                               // 64 * 16 floats = 4 KB
    float*   sRed   = sdS + 1024;                                              // 4 * 4 * 32 * 4 floats = 8 KB

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    int g = lane >> 2, lt = lane & 3, t0 = lane & 1;

    int G = H_q / H_k;
    int num_hm = (G + 15) >> 4;
    int bid = blockIdx.x;
    int hm = bid % num_hm, tmp = bid / num_hm, hk = tmp % H_k, q_tok = tmp / H_k;
    int hm_start = hm * 16;
    int hm_len = G - hm_start; if (hm_len > 16) hm_len = 16;
    int q_head_base = hk * G + hm_start;

    int ds_q = (doc_start != nullptr) ? doc_start[q_tok] : 0;
    int de_q = (doc_end   != nullptr) ? doc_end[q_tok]   : T;

    float g_sc = (do_scale_pair != nullptr) ? do_scale_pair[0] : 1.0f;
    if (tid < 16) {
        if (tid < hm_len) {
            int64_t th = (int64_t)q_tok * H_q + q_head_base + tid;
            sL[tid] = LSE_log2[th];
            sD[tid] = Delta[th] * g_sc;
        } else {
            sL[tid] = 0.0f; sD[tid] = 0.0f;
        }
    }

    // Step A1: Load Q -> sQ_bf & swizzled NVFP4 into temp sK -> RF
    constexpr int N_BLK_Q = D_QK_PAD / 16, FP4_B16 = D_FP4 / 16;
    for (int idx = tid; idx < 16 * N_BLK_Q; idx += 256) {
        int r = idx / N_BLK_Q, db = idx - r * N_BLK_Q, c0 = db * 16;
        uint32_t u[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
        if (r < hm_len) {
            const __nv_bfloat16* qp = Q_bf16 + ((int64_t)q_tok * H_q + q_head_base + r) * D_k;
            if (c0 + 16 <= D_k && ((((uintptr_t)(qp + c0)) & 15u) == 0u)) {
                uint4 v0 = *reinterpret_cast<const uint4*>(qp + c0);
                uint4 v1 = *reinterpret_cast<const uint4*>(qp + c0 + 8);
                u[0]=v0.x; u[1]=v0.y; u[2]=v0.z; u[3]=v0.w; u[4]=v1.x; u[5]=v1.y; u[6]=v1.z; u[7]=v1.w;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint16_t lo = (c0 + 2*i < D_k) ? __bfloat16_as_ushort(qp[c0 + 2*i]) : 0u;
                    uint16_t hi = (c0 + 2*i + 1 < D_k) ? __bfloat16_as_ushort(qp[c0 + 2*i + 1]) : 0u;
                    u[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
            }
        }
        uint4* bf_d = reinterpret_cast<uint4*>(sQ_bf + r * D_QK_PAD + c0);
        bf_d[0] = make_uint4(u[0],u[1],u[2],u[3]); bf_d[1] = make_uint4(u[4],u[5],u[6],u[7]);
        float f[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) bf16x2_to_f32x2(u[i], f[2*i], f[2*i+1]);
        float am16 = fmaxf(attn_amax8_f32(f[0],f[1],f[2],f[3],f[4],f[5],f[6],f[7]), attn_amax8_f32(f[8],f[9],f[10],f[11],f[12],f[13],f[14],f[15]));
        float am32 = (TAIL_FP8 > 0) ? attn_bfly_max_1_f32(am16) : am16;
        if constexpr (TAIL_FP8 > 0) {
            if (db >= FP4_B16) {
                uint32_t sfb8; float inv8; ue8m0_scale_from_amax_fp8(am32, sfb8, inv8);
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
        uint32_t sfb; float inv_s; ue4m3_scale_from_amax(am16, sfb, inv_s);
        uint32_t p0=cvt_f32x8_to_e2m1x8_u32(f[0]*inv_s,f[1]*inv_s,f[2]*inv_s,f[3]*inv_s,f[4]*inv_s,f[5]*inv_s,f[6]*inv_s,f[7]*inv_s);
        uint32_t p1=cvt_f32x8_to_e2m1x8_u32(f[8]*inv_s,f[9]*inv_s,f[10]*inv_s,f[11]*inv_s,f[12]*inv_s,f[13]*inv_s,f[14]*inv_s,f[15]*inv_s);
        *reinterpret_cast<uint2*>(sK + swz_strip64(r, db * 8, 16)) = make_uint2(p0, p1);
        sSFtmp[r * SFQ_B + db] = static_cast<uint8_t>(sfb);
    }
    __syncthreads();

    uint32_t q_reg[4] = {0u,0u,0u,0u}, sfq_reg = 0u;
    uint32_t do_reg[4] = {0u,0u,0u,0u}, sfdo_reg = 0u;
    int qlr = lane & 15, qlc = ((lane >> 4) & 1) << 4, sf_r = g + 8 * t0;
    if (wid < 4) {
        if (wid < N_FP4_CH) {
            ldmatrix_x4(q_reg[0], q_reg[1], q_reg[2], q_reg[3], sK + swz_strip64(qlr, wid * 32 + qlc, 16));
            sfq_reg = *reinterpret_cast<const uint32_t*>(sSFtmp + sf_r * SFQ_B + wid * 4);
        } else if constexpr (TAIL_FP8 > 0) {
            int df8 = wid - N_FP4_CH;
            ldmatrix_x4(q_reg[0], q_reg[1], q_reg[2], q_reg[3], sQ8 + swz_fp8<64>(qlr, df8 * 32 + qlc));
            sfq_reg = *reinterpret_cast<const uint32_t*>(sSFQ8 + sf_r * 4);
        }
    }
    __syncthreads();

    // Step A2: Load dO -> sdO_bf & swizzled NVFP4 into temp sK -> RF
    constexpr int N_BLK_V = D_V_PAD / 16;
    for (int idx = tid; idx < 16 * N_BLK_V; idx += 256) {
        int r = idx / N_BLK_V, db = idx - r * N_BLK_V, c0 = db * 16;
        uint32_t u[8] = {0u,0u,0u,0u,0u,0u,0u,0u};
        if (r < hm_len) {
            const __nv_bfloat16* dp = dO_bf16 + ((int64_t)q_tok * H_q + q_head_base + r) * D_v;
            if (c0 + 16 <= D_v && ((((uintptr_t)(dp + c0)) & 15u) == 0u)) {
                uint4 v0 = *reinterpret_cast<const uint4*>(dp + c0);
                uint4 v1 = *reinterpret_cast<const uint4*>(dp + c0 + 8);
                u[0]=v0.x; u[1]=v0.y; u[2]=v0.z; u[3]=v0.w; u[4]=v1.x; u[5]=v1.y; u[6]=v1.z; u[7]=v1.w;
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint16_t lo = (c0 + 2*i < D_v) ? __bfloat16_as_ushort(dp[c0 + 2*i]) : 0u;
                    uint16_t hi = (c0 + 2*i + 1 < D_v) ? __bfloat16_as_ushort(dp[c0 + 2*i + 1]) : 0u;
                    u[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
            }
        }
        float f[16];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            bf16x2_to_f32x2(u[i], f[2*i], f[2*i+1]);
            f[2*i] *= g_sc; f[2*i+1] *= g_sc;
            u[i] = f32x2_to_bf16x2(f[2*i], f[2*i+1]);
        }
        uint4* bf_d = reinterpret_cast<uint4*>(sdO_bf + r * D_V_PAD + c0);
        bf_d[0] = make_uint4(u[0],u[1],u[2],u[3]); bf_d[1] = make_uint4(u[4],u[5],u[6],u[7]);
        uint32_t sfb; float inv_s;
        ue4m3_scale_from_amax(fmaxf(attn_amax8_f32(f[0],f[1],f[2],f[3],f[4],f[5],f[6],f[7]), attn_amax8_f32(f[8],f[9],f[10],f[11],f[12],f[13],f[14],f[15])), sfb, inv_s);
        uint32_t p0=cvt_f32x8_to_e2m1x8_u32(f[0]*inv_s,f[1]*inv_s,f[2]*inv_s,f[3]*inv_s,f[4]*inv_s,f[5]*inv_s,f[6]*inv_s,f[7]*inv_s);
        uint32_t p1=cvt_f32x8_to_e2m1x8_u32(f[8]*inv_s,f[9]*inv_s,f[10]*inv_s,f[11]*inv_s,f[12]*inv_s,f[13]*inv_s,f[14]*inv_s,f[15]*inv_s);
        *reinterpret_cast<uint2*>(sK + swz_strip64(r, db * 8, 16)) = make_uint2(p0, p1);
        sSFtmp[r * SFV_B + db] = static_cast<uint8_t>(sfb);
    }
    __syncthreads();

    if (wid < N_DV_CH) {
        ldmatrix_x4(do_reg[0], do_reg[1], do_reg[2], do_reg[3], sK + swz_strip64(qlr, wid * 32 + qlc, 16));
        sfdo_reg = *reinterpret_cast<const uint32_t*>(sSFtmp + sf_r * SFV_B + wid * 4);
    }
    __syncthreads();

    float L_hi = sL[g], L_lo = sL[g + 8], D_hi = sD[g], D_lo = sD[g + 8];
    float sm_scale_log2 = sm_scale * LOG2E_F;
    float inv_softcap   = (softcap > 0.0f) ? attn_rcp_f32(softcap) : 0.0f;
    float softcap_log2  = softcap * LOG2E_F;
    bool has_softcap    = (softcap > 0.0f);
    int b_lrow = (lane & 7) + ((lane >> 4) & 1) * 8, b_lcol = ((lane >> 3) & 1) << 4;
    int dq_off = wid * DQ_WARP;
    uint32_t rng_w = (uint32_t)bid * 2654435761u ^ (uint32_t)lane * 2246822519u;

    float dq_acc[4][DQ_NT];
    #pragma unroll
    for (int dn = 0; dn < DQ_NT; ++dn) { dq_acc[0][dn]=0; dq_acc[1][dn]=0; dq_acc[2][dn]=0; dq_acc[3][dn]=0; }

    const int32_t* idx_row = indices + (int64_t)(idx_has_head ? (q_tok * H_k + hk) : q_tok) * K_sp;
    int num_kb = (K_sp + 63) >> 6;

    auto reduce_s8_4w = [&](float (&arr)[4][8]) {
        #pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int wn = grp * 4 + k;
                *reinterpret_cast<float4*>(sRed + ((wid * 4 + k) * 32 + lane) * 4) = make_float4(arr[0][wn], arr[1][wn], arr[2][wn], arr[3][wn]);
            }
            attn_bar_sync(1, 128);
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int wn = grp * 4 + k;
                float4 a0 = *reinterpret_cast<const float4*>(sRed + ((0 * 4 + k) * 32 + lane) * 4);
                float4 a1 = *reinterpret_cast<const float4*>(sRed + ((1 * 4 + k) * 32 + lane) * 4);
                float4 a2 = *reinterpret_cast<const float4*>(sRed + ((2 * 4 + k) * 32 + lane) * 4);
                float4 a3 = *reinterpret_cast<const float4*>(sRed + ((3 * 4 + k) * 32 + lane) * 4);
                arr[0][wn] = (a0.x+a1.x)+(a2.x+a3.x); arr[1][wn] = (a0.y+a1.y)+(a2.y+a3.y);
                arr[2][wn] = (a0.z+a1.z)+(a2.z+a3.z); arr[3][wn] = (a0.w+a1.w)+(a2.w+a3.w);
            }
            attn_bar_sync(1, 128);
        }
    };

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

        // 1. Gather 64 rows of K (+ K8) into sK (+ sK8) and V into sV_KT
        constexpr int K_V4_PR = Q_ROW_B / 16, V_V4_PR = V_ROW_B / 16;
        for (int i = tid; i < 64 * K_V4_PR; i += 256) {
            int r = i / K_V4_PR, vc = i - r * K_V4_PR, tok = sIdx[r];
            uint4 v = (tok >= 0) ? *reinterpret_cast<const uint4*>(K_fp4 + ((int64_t)tok * H_k + hk) * Q_ROW_B + vc * 16) : make_uint4(0u,0u,0u,0u);
            *reinterpret_cast<uint4*>(sK + swz_strip64(r, vc * 16, 64)) = v;
        }
        constexpr int SFK_U32_PR = SFQ_B / 4;
        for (int i = tid; i < 64 * SFK_U32_PR; i += 256) {
            int r = i / SFK_U32_PR, sc = i - r * SFK_U32_PR, tok = sIdx[r];
            *reinterpret_cast<uint32_t*>(sSFK + i * 4) = (tok >= 0) ? *reinterpret_cast<const uint32_t*>(SFK + ((int64_t)tok * H_k + hk) * SFQ_B + sc * 4) : 0u;
        }
        if constexpr (TAIL_FP8 > 0) {
            int r = tid >> 2, vc = tid & 3, tok = sIdx[r];
            uint4 v = (tok >= 0) ? *reinterpret_cast<const uint4*>(K_fp8 + ((int64_t)tok * H_k + hk) * TAIL_FP8 + vc * 16) : make_uint4(0u,0u,0u,0u);
            *reinterpret_cast<uint4*>(sK8 + swz_fp8<64>(r, vc * 16)) = v;
            if (tid < 64) {
                int tk = sIdx[tid];
                *reinterpret_cast<uint32_t*>(sSFK8 + tid * 4) = (tk >= 0) ? *reinterpret_cast<const uint32_t*>(SFK8 + ((int64_t)tk * H_k + hk) * 4) : 0u;
            }
        }
        for (int i = tid; i < 64 * V_V4_PR; i += 256) {
            int r = i / V_V4_PR, vc = i - r * V_V4_PR, tok = sIdx[r];
            uint4 v = (tok >= 0) ? *reinterpret_cast<const uint4*>(V_fp4 + ((int64_t)tok * H_k + hk) * V_ROW_B + vc * 16) : make_uint4(0u,0u,0u,0u);
            *reinterpret_cast<uint4*>(sV_KT + swz_strip64(r, vc * 16, 64)) = v;
        }
        constexpr int SFV_U32_PR = SFV_B / 4;
        for (int i = tid; i < 64 * SFV_U32_PR; i += 256) {
            int r = i / SFV_U32_PR, sc = i - r * SFV_U32_PR, tok = sIdx[r];
            *reinterpret_cast<uint32_t*>(sSFV + i * 4) = (tok >= 0) ? *reinterpret_cast<const uint32_t*>(SFV + ((int64_t)tok * H_k + hk) * SFV_B + sc * 4) : 0u;
        }
        __syncthreads();

        // 2. Compute S, P, dP, dS (warps 0..3)
        uint32_t da0 = 0u, da1 = 0u, da2 = 0u, da3 = 0u, sfds_reg = 0u;
        bool chunk_act = false;
        if (wid < 4) {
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
            reduce_s8_4w(s_acc);

            uint32_t p_f16[2][8];
            float tmax_hi = -1e30f, tmax_lo = -1e30f;
            #pragma unroll
            for (int wn = 0; wn < 8; ++wn) {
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
                    sP[c0 * 16 + g] = p0; sP[c1 * 16 + g] = p1;
                    sP[c0 * 16 + g + 8] = p2; sP[c1 * 16 + g + 8] = p3;
                }
                p_f16[0][wn] = pack_f32x2_to_f16x2_u32(p0 * cd0, p1 * cd1);
                p_f16[1][wn] = pack_f32x2_to_f16x2_u32(p2 * cd2, p3 * cd3);
            }
            tmax_hi = attn_quad_max_f32(tmax_hi);
            tmax_lo = attn_quad_max_f32(tmax_lo);
            if (!__all_sync(0xffffffffu, ((tmax_hi - L_hi) < -13.0f) && ((tmax_lo - L_lo) < -13.0f))) {
                chunk_act = true;
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) { s_acc[0][wn]=0; s_acc[1][wn]=0; s_acc[2][wn]=0; s_acc[3][wn]=0; }
                if (wid < N_DV_CH) {
                    uint32_t sfv0 = *reinterpret_cast<const uint32_t*>(sSFV + (lt * 8 + g) * SFV_B + wid * 4);
                    uint32_t sfv1 = *reinterpret_cast<const uint32_t*>(sSFV + (32 + lt * 8 + g) * SFV_B + wid * 4);
                    int col_dv = wid * 32 + b_lcol;
                    ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sV_KT + swz_strip64(b_lrow, col_dv, 64));
                    #pragma unroll
                    for (int wp = 0; wp < 4; ++wp) {
                        int cur = wp & 1, nxt = cur ^ 1;
                        if (wp + 1 < 4) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sV_KT + swz_strip64((wp + 1) * 16 + b_lrow, col_dv, 64));
                        if (wp == 0) { omma_sf_16864_bt<0,0,0,0>(s_acc[0][0],s_acc[1][0],s_acc[2][0],s_acc[3][0], do_reg[0],do_reg[1],do_reg[2],do_reg[3], b_buf[0][cur],b_buf[1][cur], sfdo_reg, sfv0); omma_sf_16864_bt<0,0,0,1>(s_acc[0][1],s_acc[1][1],s_acc[2][1],s_acc[3][1], do_reg[0],do_reg[1],do_reg[2],do_reg[3], b_buf[2][cur],b_buf[3][cur], sfdo_reg, sfv0); }
                        else if (wp == 1) { omma_sf_16864_bt<0,0,0,2>(s_acc[0][2],s_acc[1][2],s_acc[2][2],s_acc[3][2], do_reg[0],do_reg[1],do_reg[2],do_reg[3], b_buf[0][cur],b_buf[1][cur], sfdo_reg, sfv0); omma_sf_16864_bt<0,0,0,3>(s_acc[0][3],s_acc[1][3],s_acc[2][3],s_acc[3][3], do_reg[0],do_reg[1],do_reg[2],do_reg[3], b_buf[2][cur],b_buf[3][cur], sfdo_reg, sfv0); }
                        else if (wp == 2) { omma_sf_16864_bt<0,0,0,0>(s_acc[0][4],s_acc[1][4],s_acc[2][4],s_acc[3][4], do_reg[0],do_reg[1],do_reg[2],do_reg[3], b_buf[0][cur],b_buf[1][cur], sfdo_reg, sfv1); omma_sf_16864_bt<0,0,0,1>(s_acc[0][5],s_acc[1][5],s_acc[2][5],s_acc[3][5], do_reg[0],do_reg[1],do_reg[2],do_reg[3], b_buf[2][cur],b_buf[3][cur], sfdo_reg, sfv1); }
                        else { omma_sf_16864_bt<0,0,0,2>(s_acc[0][6],s_acc[1][6],s_acc[2][6],s_acc[3][6], do_reg[0],do_reg[1],do_reg[2],do_reg[3], b_buf[0][cur],b_buf[1][cur], sfdo_reg, sfv1); omma_sf_16864_bt<0,0,0,3>(s_acc[0][7],s_acc[1][7],s_acc[2][7],s_acc[3][7], do_reg[0],do_reg[1],do_reg[2],do_reg[3], b_buf[2][cur],b_buf[3][cur], sfdo_reg, sfv1); }
                    }
                }
                reduce_s8_4w(s_acc);

                uint32_t sf_hi_p = 0u, sf_lo_p = 0u;
                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    int w0 = blk * 2, w1 = w0 + 1;
                    float ph0,ph1,ph2,ph3, pl0,pl1,pl2,pl3;
                    unpack_f16x2_to_f32x2(p_f16[0][w0], ph0, ph1); unpack_f16x2_to_f32x2(p_f16[0][w1], ph2, ph3);
                    unpack_f16x2_to_f32x2(p_f16[1][w0], pl0, pl1); unpack_f16x2_to_f32x2(p_f16[1][w1], pl2, pl3);
                    float rh0=ph0*(s_acc[0][w0]-D_hi)*sm_scale, rh1=ph1*(s_acc[1][w0]-D_hi)*sm_scale;
                    float rh2=ph2*(s_acc[0][w1]-D_hi)*sm_scale, rh3=ph3*(s_acc[1][w1]-D_hi)*sm_scale;
                    float rl0=pl0*(s_acc[2][w0]-D_lo)*sm_scale, rl1=pl1*(s_acc[3][w0]-D_lo)*sm_scale;
                    float rl2=pl2*(s_acc[2][w1]-D_lo)*sm_scale, rl3=pl3*(s_acc[3][w1]-D_lo)*sm_scale;
                    if (wid == 0) {
                        int c00 = w0 * 8 + (lt << 1), c10 = w1 * 8 + (lt << 1);
                        sdS[c00*16+g]=rh0; sdS[(c00+1)*16+g]=rh1; sdS[c10*16+g]=rh2; sdS[(c10+1)*16+g]=rh3;
                        sdS[c00*16+g+8]=rl0; sdS[(c00+1)*16+g+8]=rl1; sdS[c10*16+g+8]=rl2; sdS[(c10+1)*16+g+8]=rl3;
                    }
                    float dh0=rh0*128.f, dh1=rh1*128.f, dh2=rh2*128.f, dh3=rh3*128.f;
                    float dl0=rl0*128.f, dl1=rl1*128.f, dl2=rl2*128.f, dl3=rl3*128.f;
                    uint32_t sbh, sbl; float inv_h, inv_l;
                    ue4m3_scale_from_amax(attn_quad_max_f32(attn_amax4_f32(dh0,dh1,dh2,dh3)), sbh, inv_h);
                    ue4m3_scale_from_amax(attn_quad_max_f32(attn_amax4_f32(dl0,dl1,dl2,dl3)), sbl, inv_l);
                    sf_hi_p |= (sbh << (blk * 8)); sf_lo_p |= (sbl << (blk * 8));
                    s_acc[0][w0]=dh0*inv_h; s_acc[1][w0]=dh1*inv_h; s_acc[0][w1]=dh2*inv_h; s_acc[1][w1]=dh3*inv_h;
                    s_acc[2][w0]=dl0*inv_l; s_acc[3][w0]=dl1*inv_l; s_acc[2][w1]=dl2*inv_l; s_acc[3][w1]=dl3*inv_l;
                }
                uint32_t seed_k = rng_w ^ ((uint32_t)kb * 0x9E3779B9u);
                da0 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(s_acc[0][0],s_acc[1][0],s_acc[0][1],s_acc[1][1],s_acc[0][2],s_acc[1][2],s_acc[0][3],s_acc[1][3], seed_k), lt);
                da1 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(s_acc[2][0],s_acc[3][0],s_acc[2][1],s_acc[3][1],s_acc[2][2],s_acc[3][2],s_acc[2][3],s_acc[3][3], seed_k ^ 0x517CC1B7u), lt);
                da2 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(s_acc[0][4],s_acc[1][4],s_acc[0][5],s_acc[1][5],s_acc[0][6],s_acc[1][6],s_acc[0][7],s_acc[1][7], seed_k ^ 0x85EBCA6Bu), lt);
                da3 = transpose_4x4_bytes_quad(cvt_f32x8_to_e2m1x8_sr_u32(s_acc[2][4],s_acc[3][4],s_acc[2][5],s_acc[3][5],s_acc[2][6],s_acc[3][6],s_acc[2][7],s_acc[3][7], seed_k ^ 0xC2B2AE35u), lt);
                sfds_reg = (t0 == 0) ? sf_hi_p : sf_lo_p;
            } else if (wid == 0) {
                #pragma unroll
                for (int wn = 0; wn < 8; ++wn) {
                    int c0 = wn * 8 + (lt << 1);
                    sdS[c0*16+g]=0.f; sdS[(c0+1)*16+g]=0.f; sdS[c0*16+g+8]=0.f; sdS[(c0+1)*16+g+8]=0.f;
                }
            }
        }
        __syncthreads();

        // 3. Transpose K (+ K8) -> swizzled K_SW32 sKT (reusing sV_KT!) + sSFKT
        constexpr int TR_K_PAIRS = (D_QK_PAD / 2) * 4;
        for (int idx = tid; idx < TR_K_PAIRS; idx += 256) {
            int dp = idx >> 2, tb = idx & 3, d0 = dp << 1;
            float fe[16], fo[16];
            if constexpr (TAIL_FP8 > 0) {
                if (d0 >= D_FP4) {
                    int c8 = d0 - D_FP4, sf8c = c8 >> 5;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int rk = (tb << 4) + j;
                        uint16_t u16 = *reinterpret_cast<const uint16_t*>(sK8 + swz_fp8<64>(rk, c8));
                        decode_e4m3x2_u16_scaled(u16, sSFK8[rk * 4 + sf8c], fe[j], fo[j]);
                    }
                } else {
                    int sfc = d0 >> 4;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        int rk = (tb << 4) + j;
                        decode_e2m1x2_byte_scaled(sK[swz_strip64(rk, dp, 64)], sSFK[rk * SFQ_B + sfc], fe[j], fo[j]);
                    }
                }
            } else {
                int sfc = d0 >> 4;
                #pragma unroll
                for (int j = 0; j < 16; ++j) {
                    int rk = (tb << 4) + j;
                    decode_e2m1x2_byte_scaled(sK[swz_strip64(rk, dp, 64)], sSFK[rk * SFQ_B + sfc], fe[j], fo[j]);
                }
            }
            uint32_t sfe, sfo; float inve, invo;
            ue4m3_scale_from_amax(fmaxf(attn_amax8_f32(fe[0],fe[1],fe[2],fe[3],fe[4],fe[5],fe[6],fe[7]), attn_amax8_f32(fe[8],fe[9],fe[10],fe[11],fe[12],fe[13],fe[14],fe[15])), sfe, inve);
            uint32_t pe0=cvt_f32x8_to_e2m1x8_u32(fe[0]*inve,fe[1]*inve,fe[2]*inve,fe[3]*inve,fe[4]*inve,fe[5]*inve,fe[6]*inve,fe[7]*inve);
            uint32_t pe1=cvt_f32x8_to_e2m1x8_u32(fe[8]*inve,fe[9]*inve,fe[10]*inve,fe[11]*inve,fe[12]*inve,fe[13]*inve,fe[14]*inve,fe[15]*inve);
            *reinterpret_cast<uint2*>(sV_KT + swz_fp8<32>(d0, tb * 8)) = make_uint2(pe0, pe1);
            sSFKT[d0 * 4 + tb] = static_cast<uint8_t>(sfe);

            ue4m3_scale_from_amax(fmaxf(attn_amax8_f32(fo[0],fo[1],fo[2],fo[3],fo[4],fo[5],fo[6],fo[7]), attn_amax8_f32(fo[8],fo[9],fo[10],fo[11],fo[12],fo[13],fo[14],fo[15])), sfo, invo);
            uint32_t po0=cvt_f32x8_to_e2m1x8_u32(fo[0]*invo,fo[1]*invo,fo[2]*invo,fo[3]*invo,fo[4]*invo,fo[5]*invo,fo[6]*invo,fo[7]*invo);
            uint32_t po1=cvt_f32x8_to_e2m1x8_u32(fo[8]*invo,fo[9]*invo,fo[10]*invo,fo[11]*invo,fo[12]*invo,fo[13]*invo,fo[14]*invo,fo[15]*invo);
            *reinterpret_cast<uint2*>(sV_KT + swz_fp8<32>(d0 + 1, tb * 8)) = make_uint2(po0, po1);
            sSFKT[(d0 + 1) * 4 + tb] = static_cast<uint8_t>(sfo);
        }
        __syncthreads();

        // 4. Zero-Atomic dQ += dS_fp4 @ KT_fp4 (`OMMA.SF.16864`, warps 0..3)
        if (wid < 4 && chunk_act) {
            uint32_t sfkt[N_G32_Q];
            #pragma unroll
            for (int g32 = 0; g32 < N_G32_Q; ++g32)
                sfkt[g32] = *reinterpret_cast<const uint32_t*>(sSFKT + (dq_off + g32 * 32 + lt * 8 + g) * 4);
            uint32_t b_buf[4][2];
            ldmatrix_x4(b_buf[0][0], b_buf[1][0], b_buf[2][0], b_buf[3][0], sV_KT + swz_fp8<32>(dq_off + b_lrow, b_lcol));
            #pragma unroll
            for (int dp = 0; dp < DQ_NT / 2; ++dp) {
                int cur = dp & 1, nxt = cur ^ 1;
                if (dp + 1 < DQ_NT / 2) ldmatrix_x4(b_buf[0][nxt], b_buf[1][nxt], b_buf[2][nxt], b_buf[3][nxt], sV_KT + swz_fp8<32>(dq_off + (dp + 1) * 16 + b_lrow, b_lcol));
                int d0 = dp * 2, d1 = d0 + 1;
                uint32_t sfu = sfkt[dp >> 1];
                if ((dp & 1) == 0) {
                    omma_sf_16864_bt<0,0,0,0>(dq_acc[0][d0],dq_acc[1][d0],dq_acc[2][d0],dq_acc[3][d0], da0,da1,da2,da3, b_buf[0][cur],b_buf[1][cur], sfds_reg, sfu);
                    omma_sf_16864_bt<0,0,0,1>(dq_acc[0][d1],dq_acc[1][d1],dq_acc[2][d1],dq_acc[3][d1], da0,da1,da2,da3, b_buf[2][cur],b_buf[3][cur], sfds_reg, sfu);
                } else {
                    omma_sf_16864_bt<0,0,0,2>(dq_acc[0][d0],dq_acc[1][d0],dq_acc[2][d0],dq_acc[3][d0], da0,da1,da2,da3, b_buf[0][cur],b_buf[1][cur], sfds_reg, sfu);
                    omma_sf_16864_bt<0,0,0,3>(dq_acc[0][d1],dq_acc[1][d1],dq_acc[2][d1],dq_acc[3][d1], da0,da1,da2,da3, b_buf[2][cur],b_buf[3][cur], sfds_reg, sfu);
                }
            }
        }

        // 5. 128-bit Vectorized FP16x2 Scatter-Add dK & dV (`red.global.v4.f16x2.add.noftz`, g_sc=16.0f!)
        int k_j = tid >> 2, tid_in_k = tid & 3;
        int tok_j = sIdx[k_j];
        if (tok_j >= 0) {
            float p_col[16], ds_col[16], w_sum = 0.0f;
            #pragma unroll
            for (int h = 0; h < 16; ++h) {
                if (h < hm_len) {
                    float pv = sP[k_j * 16 + h], dsv = sdS[k_j * 16 + h];
                    p_col[h] = pv; ds_col[h] = dsv;
                    w_sum += pv + fabsf(dsv);
                } else { p_col[h] = 0.0f; ds_col[h] = 0.0f; }
            }
            if (w_sum > 1e-7f) {
                uint16_t* dk_row = dK_f16 + ((int64_t)tok_j * H_k + hk) * D_QK_PAD;
                uint16_t* dv_row = dV_f16 + ((int64_t)tok_j * H_k + hk) * D_V_PAD;
                constexpr float G_SC = 16.0f;
                for (int d_step = 0; d_step < D_QK_PAD / 32; ++d_step) {
                    int d_oct = (d_step * 4 + tid_in_k) * 8;
                    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
                    for (int h = 0; h < hm_len; ++h) {
                        uint4 qu = *reinterpret_cast<const uint4*>(sQ_bf + h * D_QK_PAD + d_oct);
                        float q0,q1,q2,q3,q4,q5,q6,q7;
                        bf16x2_to_f32x2(qu.x,q0,q1); bf16x2_to_f32x2(qu.y,q2,q3);
                        bf16x2_to_f32x2(qu.z,q4,q5); bf16x2_to_f32x2(qu.w,q6,q7);
                        float dsv = ds_col[h];
                        a0+=dsv*q0; a1+=dsv*q1; a2+=dsv*q2; a3+=dsv*q3;
                        a4+=dsv*q4; a5+=dsv*q5; a6+=dsv*q6; a7+=dsv*q7;
                    }
                    red_global_add_v4_f16x2(dk_row + d_oct,
                        pack_f32x2_to_f16x2_u32(a0*G_SC, a1*G_SC), pack_f32x2_to_f16x2_u32(a2*G_SC, a3*G_SC),
                        pack_f32x2_to_f16x2_u32(a4*G_SC, a5*G_SC), pack_f32x2_to_f16x2_u32(a6*G_SC, a7*G_SC));
                }
                for (int d_step = 0; d_step < D_V_PAD / 32; ++d_step) {
                    int d_oct = (d_step * 4 + tid_in_k) * 8;
                    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
                    for (int h = 0; h < hm_len; ++h) {
                        uint4 du = *reinterpret_cast<const uint4*>(sdO_bf + h * D_V_PAD + d_oct);
                        float d0,d1,d2,d3,d4,d5,d6,d7;
                        bf16x2_to_f32x2(du.x,d0,d1); bf16x2_to_f32x2(du.y,d2,d3);
                        bf16x2_to_f32x2(du.z,d4,d5); bf16x2_to_f32x2(du.w,d6,d7);
                        float pv = p_col[h];
                        a0+=pv*d0; a1+=pv*d1; a2+=pv*d2; a3+=pv*d3;
                        a4+=pv*d4; a5+=pv*d5; a6+=pv*d6; a7+=pv*d7;
                    }
                    red_global_add_v4_f16x2(dv_row + d_oct,
                        pack_f32x2_to_f16x2_u32(a0*G_SC, a1*G_SC), pack_f32x2_to_f16x2_u32(a2*G_SC, a3*G_SC),
                        pack_f32x2_to_f16x2_u32(a4*G_SC, a5*G_SC), pack_f32x2_to_f16x2_u32(a6*G_SC, a7*G_SC));
                }
            }
        }
        __syncthreads();
    }

    if (wid < 4) {
        float out_sc = (do_scale_pair != nullptr) ? (ATTN_PRESCALE_INV * do_scale_pair[1]) : ATTN_PRESCALE_INV;
        if (g < hm_len) {
            __nv_bfloat16* dst = dQ_out + ((int64_t)q_tok * H_q + q_head_base + g) * D_k;
            #pragma unroll
            for (int dn = 0; dn < DQ_NT; ++dn) {
                int col = dq_off + dn * 8 + lt * 2;
                if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[0][dn] * out_sc, dq_acc[1][dn] * out_sc);
                else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[0][dn] * out_sc);
            }
        }
        if (g + 8 < hm_len) {
            __nv_bfloat16* dst = dQ_out + ((int64_t)q_tok * H_q + q_head_base + g + 8) * D_k;
            #pragma unroll
            for (int dn = 0; dn < DQ_NT; ++dn) {
                int col = dq_off + dn * 8 + lt * 2;
                if (col + 1 < D_k)      *reinterpret_cast<uint32_t*>(dst + col) = f32x2_to_bf16x2(dq_acc[2][dn] * out_sc, dq_acc[3][dn] * out_sc);
                else if (col < D_k)     dst[col] = __float2bfloat16(dq_acc[2][dn] * out_sc);
            }
        }
    }
}

#define DEF_GS_NVFP4_BWD(NAME, DFP4, TAIL, DVP) \
extern "C" __global__ __launch_bounds__(256, 1) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* d_o, \
    const uint8_t* k4, const uint8_t* sfk, const uint8_t* k8, const uint8_t* sfk8, \
    const uint8_t* v4, const uint8_t* sfv, const int32_t* idx, const float* lse, const float* delta, \
    const int32_t* ds, const int32_t* de, __nv_bfloat16* dq, uint16_t* dk16, uint16_t* dv16, \
    int T, int Hq, int Hk, int Dk, int Dv, int Ksp, int idx_h, int causal, int win, float scale, float cap, \
    const float* do_scale_pair \
) { attn_gs_nvfp4_bwd_impl<DFP4, TAIL, DVP>(q,d_o,k4,sfk,k8,sfk8,v4,sfv,idx,lse,delta,ds,de,dq,dk16,dv16,T,Hq,Hk,Dk,Dv,Ksp,idx_h,causal,win,scale,cap,do_scale_pair); }

DEF_GS_NVFP4_BWD(mt_attn_gs_nvfp4_bwd_128,    128,  0, 128)
DEF_GS_NVFP4_BWD(mt_attn_gs_nvfp4_bwd_mla192, 128, 64, 128)
DEF_GS_NVFP4_BWD(mt_attn_gs_nvfp4_bwd_256,    256,  0, 256)
