// SM121A (Blackwell GB10) Q-SOAP-ECO Kronecker Rotations, BL4-SR Eigenbasis Step & LaProp-SOAP-ECO Step.
// Reuses csrc/common/hmma_gemm.cuh & eco_common.cuh (0 register spills, ZERO duplicated HMMA/PTX).
#include "eco_common.cuh"
#include "common/hmma_gemm.cuh"

// Block-16 4-Bit Log-Domain Variance (BL4-SR, 0.5625 B/p): exact E[Q(V)] == V.
__device__ __forceinline__ uint32_t bl4_encode_v_sr(float v, float l_lo_base, uint32_t rng) {
    float vc = fmaxf(v, 1e-24f);
    float lsv = 0.5f * ptx_lg2_noftz_f32(vc);
    float pos = fminf(fmaxf((lsv - l_lo_base) * 2.5f, 0.0f), 15.0f);
    float clo = fminf(floorf(pos), 14.0f);
    float vlo = ptx_ex2_noftz_f32(__fmaf_rn(clo, 0.8f, 2.0f * l_lo_base));
    float prob = fminf(fmaxf((vc * ptx_rcp_f32(vlo) - 1.0f) * 1.3493435f, 0.0f), 1.0f);
    float u01 = __uint_as_float((rng & 0x007fffffu) | 0x3f800000u) - 1.0f;
    float code_f = (u01 < prob) ? (clo + 1.0f) : clo;
    if (pos >= 15.0f) code_f = 15.0f;
    if (pos <= 0.0f)  code_f = 0.0f;
    return static_cast<uint32_t>(__float2uint_rn(code_f));
}

__device__ __forceinline__ float bl4_decode_v(uint32_t code, float base2, uint8_t s_u8) {
    if (s_u8 == 0u) return 0.0f;
    return ptx_ex2_noftz_f32(__fmaf_rn(static_cast<float>(code), 0.8f, base2));
}

// 1. Batched Left Kronecker Rotation on 2-Stage 64x128x32 Coalesced HMMA: Y_b = op(Q_L[b]) @ X_b
//    Grid = (cdiv(N, 128), cdiv(bm, 64), nb_l), Block = (256, 1, 1)
template <bool TRANS_Q>
__device__ __forceinline__ void mt_soap_rot_left_impl(
    const __nv_bfloat16* __restrict__ Q_L,
    const __nv_bfloat16* __restrict__ X,
    __nv_bfloat16* __restrict__ Y,
    int bm, int N
) {
    __shared__ __align__(16) __nv_bfloat16 sA[2][64 * 32];
    __shared__ __align__(16) __nv_bfloat16 sB[2][32 * 128];

    int b = blockIdx.z;
    int r_tile = static_cast<int>(blockIdx.y) * 64;
    int c_tile = static_cast<int>(blockIdx.x) * 128;
    if (r_tile >= bm || c_tile >= N) return;

    const __nv_bfloat16* Qb = Q_L + static_cast<int64_t>(b) * bm * bm;
    const __nv_bfloat16* Xb = X   + static_cast<int64_t>(b) * bm * N;
    __nv_bfloat16* Yb       = Y   + static_cast<int64_t>(b) * bm * N;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    constexpr int MODE = TRANS_Q ? HMMA_MODE_TN : HMMA_MODE_NN;
    hmma_gemm_accum_k_loop<MODE, 64, 128, 256>(
        acc, sA[0], sA[1], sB[0], sB[1], Qb, Xb, r_tile, c_tile, bm, N, bm, bm, N
    );

    bool vec2_ok = ((N & 1) == 0);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wr = wid >> 2;
    int wc = wid & 3;
    int grp = lane >> 2;
    int t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = r_tile + wr * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = c_tile + wc * 32 + ni * 8 + (t4 << 1);
            hmma_store_pair_bf16(Yb, r0, c0, bm, N, N, acc[mi][ni][0], acc[mi][ni][1], vec2_ok);
            hmma_store_pair_bf16(Yb, r1, c0, bm, N, N, acc[mi][ni][2], acc[mi][ni][3], vec2_ok);
        }
    }
}

extern "C" __global__ void mt_soap_rot_left_t_hmma(
    const __nv_bfloat16* Q_L, const __nv_bfloat16* X, __nv_bfloat16* Y, int bm, int N
) {
    mt_soap_rot_left_impl<true>(Q_L, X, Y, bm, N);
}

extern "C" __global__ void mt_soap_rot_left_n_hmma(
    const __nv_bfloat16* Q_L, const __nv_bfloat16* X, __nv_bfloat16* Y, int bm, int N
) {
    mt_soap_rot_left_impl<false>(Q_L, X, Y, bm, N);
}

// 2. Batched Right Kronecker Rotation on 2-Stage 128x64x32 Coalesced HMMA: Y[:, b*bn:] = X[:, b*bn:] @ op(Q_R[b])
//    Grid = (cdiv(bn, 64), cdiv(M, 128), nb_r), Block = (256, 1, 1)
template <bool TRANS_Q>
__device__ __forceinline__ void mt_soap_rot_right_impl(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ Q_R,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int bn
) {
    __shared__ __align__(16) __nv_bfloat16 sA[2][128 * 32];
    __shared__ __align__(16) __nv_bfloat16 sB[2][64 * 32];

    int b = blockIdx.z;
    int r_tile = static_cast<int>(blockIdx.y) * 128;
    int c_tile = static_cast<int>(blockIdx.x) * 64;
    if (r_tile >= M || c_tile >= bn) return;

    int col_off = b * bn;
    const __nv_bfloat16* Xb = X + col_off;
    const __nv_bfloat16* Qb = Q_R + static_cast<int64_t>(b) * bn * bn;
    __nv_bfloat16* Yb       = Y + col_off;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    constexpr int MODE = TRANS_Q ? HMMA_MODE_NT : HMMA_MODE_NN;
    hmma_gemm_accum_k_loop<MODE, 128, 64, 256>(
        acc, sA[0], sA[1], sB[0], sB[1], Xb, Qb, r_tile, c_tile, M, bn, bn, N, bn
    );

    bool vec2_ok = ((N & 1) == 0) && ((col_off & 1) == 0);
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int wr = wid >> 1;
    int wc = wid & 1;
    int grp = lane >> 2;
    int t4 = lane & 3;
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0 = r_tile + wr * 32 + mi * 16 + grp;
        int r1 = r0 + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0 = c_tile + wc * 32 + ni * 8 + (t4 << 1);
            hmma_store_pair_bf16(Yb, r0, c0, M, bn, N, acc[mi][ni][0], acc[mi][ni][1], vec2_ok);
            hmma_store_pair_bf16(Yb, r1, c0, M, bn, N, acc[mi][ni][2], acc[mi][ni][3], vec2_ok);
        }
    }
}

extern "C" __global__ void mt_soap_rot_right_n_hmma(
    const __nv_bfloat16* X, const __nv_bfloat16* Q_R, __nv_bfloat16* Y, int M, int N, int bn
) {
    mt_soap_rot_right_impl<false>(X, Q_R, Y, M, N, bn);
}

extern "C" __global__ void mt_soap_rot_right_t_hmma(
    const __nv_bfloat16* X, const __nv_bfloat16* Q_R, __nv_bfloat16* Y, int M, int N, int bn
) {
    mt_soap_rot_right_impl<true>(X, Q_R, Y, M, N, bn);
}

// 3. Single-Pass 256-bit Eigenbasis BL4-SR Variance Update + LaProp Normalization (0.5625 B/p V', 0 SPILLS).
extern "C" __global__ void mt_q_soap_bl4_laprop_step(
    const __nv_bfloat16* __restrict__ g_rot,  // [N] BF16
    uint8_t* __restrict__ v_data,             // [ceil(N/16) * 8] BL4-SR packed 4-bit log codes
    uint8_t* __restrict__ v_scale,            // [ceil(N/16)] UE8M0 ceiling scales
    __nv_bfloat16* __restrict__ g_norm_out,   // [N] BF16
    int64_t N, float beta2, float eps, float bc2, uint32_t rng_seed
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base >= N) return;

    bool full = (base + 16 <= N);
    int cnt = full ? 16 : static_cast<int>(N - base);
    float inv_bc2 = ptx_rcp_f32(bc2);
    float one_m_b2 = 1.0f - beta2;

    float g[16];
    if (full) {
        ptx_load_bf16x16(g_rot + base, g);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) g[i] = (i < cnt) ? __bfloat162float(g_rot[base + i]) : 0.0f;
    }

    uint8_t old_s = v_scale[blk];
    uint64_t old_pk = *reinterpret_cast<const uint64_t*>(v_data + blk * 8);
    float base2 = (static_cast<float>(old_s) - 133.0f) * 2.0f;

    float vn[16];
    float vmax = 1e-24f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t code = static_cast<uint32_t>((old_pk >> (4 * i)) & 0xfu);
        float vo = bl4_decode_v(code, base2, old_s);
        float gi = g[i];
        float v_i = beta2 * vo + one_m_b2 * (gi * gi);
        vn[i] = v_i;
        vmax = fmaxf(vmax, v_i);
    }

    float smax = ptx_sqrt_f32(vmax);
    float dummy_inv = 0.0f;
    uint8_t new_s = encode_ue8m0_rp(fmaxf(smax, 1e-12f), dummy_inv);
    v_scale[blk] = new_s;
    float l_lo_base = static_cast<float>(new_s) - 133.0f;

    uint64_t new_pk = 0ULL;
    uint32_t eb = static_cast<uint32_t>(blk * 16);
    float gn[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t c = bl4_encode_v_sr(vn[i], l_lo_base, ptx_hash_rng_u32(rng_seed, eb + i, 301u + i));
        new_pk |= (static_cast<uint64_t>(c & 0xfu) << (4 * i));
        float denom = ptx_sqrt_f32(fmaxf(vn[i] * inv_bc2, 0.0f)) + eps;
        gn[i] = g[i] * ptx_rcp_f32(denom);
    }
    *reinterpret_cast<uint64_t*>(v_data + blk * 8) = new_pk;

    if (full) {
        ptx_store_bf16x16(g_norm_out + base, gn);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) { if (i < cnt) g_norm_out[base + i] = __float2bfloat16(gn[i]); }
    }
}

// 4. Single-Pass 256-bit Weight-Space LaProp-SOAP-ECO Master Weight + Momentum Step (0 SMEM, 0 SPILLS).
template <int MASTER_MODE>
__device__ __forceinline__ void mt_laprop_soap_eco_step_impl(
    __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ g_precond,
    uint8_t* __restrict__ m_data,
    uint8_t* __restrict__ m_scale,
    uint8_t* __restrict__ q_data,
    uint8_t* __restrict__ q_scale,
    int64_t N, float lr, float beta1, float wd, float bc1, float eco_alpha,
    float tensor_scale, float inv_tensor_scale,
    int mom_mode, int use_sr, int use_hyst, int use_nesterov, int use_cautious, uint32_t rng_seed
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    bool active = (base < N);
    uint32_t active_mask = __ballot_sync(0xffffffffu, active);
    if (active_mask == 0u) return;
    float inv_active_elems = ptx_rcp_f32(static_cast<float>(__popc(active_mask) * 16));

    bool full = active && (base + 16 <= N);
    int cnt = full ? 16 : (active ? static_cast<int>(N - base) : 0);
    float inv_bc1 = ptx_rcp_f32(bc1);
    float wd_factor = 1.0f - lr * wd;
    float one_m_b1 = 1.0f - beta1;
    float eco_gain = (eco_alpha * one_m_b1) * ptx_rcp_f32(fmaxf(beta1 * lr * inv_bc1, 1e-6f));

    float g[16];
    if (full) {
        ptx_load_bf16x16(g_precond + base, g);
    } else if (active) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) g[i] = (i < cnt) ? __bfloat162float(g_precond[base + i]) : 0.0f;
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) g[i] = 0.0f;
    }

    float m[16];
    float step_u[16];
    if (mom_mode != MT_MOM_NONE) {
        float ps = 0.0f;
        if (active) {
            load_mom_blk16(mom_mode, m_data, m_scale, blk, m);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float mp = beta1 * m[i] + one_m_b1 * g[i];
                m[i] = mp;
                float me = use_nesterov ? (beta1 * mp + one_m_b1 * g[i]) : mp;
                float su = me * inv_bc1;
                step_u[i] = su;
                if (use_cautious) ps += cautious_phi_f32(su, g[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) { m[i] = 0.0f; step_u[i] = 0.0f; }
        }
        if (use_cautious) {
            float w_ps = warp_reduce_sum(ps);
            float inv_pm = ptx_rcp_f32(fmaxf(w_ps * inv_active_elems, 0.25f));
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                step_u[i] *= cautious_phi_f32(step_u[i], g[i]) * inv_pm;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) { m[i] = 0.0f; step_u[i] = g[i]; }
    }
    if (!active) return;

    eco_update_master_and_mom_blk16<MASTER_MODE>(
        w_bf16, m_data, m_scale, q_data, q_scale, blk, base, full, cnt,
        wd_factor, lr, eco_alpha, eco_gain, tensor_scale, inv_tensor_scale,
        mom_mode, use_sr, use_hyst, rng_seed, rng_seed ^ 0xaa55aa55u, step_u, m
    );
}

#define DEFINE_SOAP_ECO_KERNEL(SUFFIX, MODE_CONST) \
extern "C" __global__ void mt_laprop_soap_eco_step_##SUFFIX( \
    __nv_bfloat16* __restrict__ w_bf16, const __nv_bfloat16* __restrict__ g_precond, \
    uint8_t* __restrict__ m_data, uint8_t* __restrict__ m_scale, \
    uint8_t* __restrict__ q_data, uint8_t* __restrict__ q_scale, \
    int64_t N, float lr, float beta1, float wd, float bc1, float eco_alpha, \
    float tensor_scale, float inv_tensor_scale, \
    int mom_mode, int use_sr, int use_hyst, int use_nesterov, int use_cautious, uint32_t rng_seed \
) { \
    mt_laprop_soap_eco_step_impl<MODE_CONST>( \
        w_bf16, g_precond, m_data, m_scale, q_data, q_scale, \
        N, lr, beta1, wd, bc1, eco_alpha, tensor_scale, inv_tensor_scale, \
        mom_mode, use_sr, use_hyst, use_nesterov, use_cautious, rng_seed \
    ); \
}

DEFINE_SOAP_ECO_KERNEL(bf16, MT_MASTER_BF16)
DEFINE_SOAP_ECO_KERNEL(fp8,  MT_MASTER_FP8)
DEFINE_SOAP_ECO_KERNEL(fp4,  MT_MASTER_FP4)
DEFINE_SOAP_ECO_KERNEL(fp6,  MT_MASTER_FP6)

// 5. Fused Single-Pass 256-bit Diagonal BL4-SR + LaProp Momentum + ECO Master Step (0 workspace, 0 spills!).
//    Used for unrotated 2D lookup/embedding tables and non-blockable 2D tensors (zero Kronecker overhead!).
template <int MASTER_MODE>
__device__ __forceinline__ void mt_q_soap_diag_bl4_eco_step_impl(
    __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ g_raw,
    uint8_t* __restrict__ v_data,
    uint8_t* __restrict__ v_scale,
    uint8_t* __restrict__ m_data,
    uint8_t* __restrict__ m_scale,
    uint8_t* __restrict__ q_data,
    uint8_t* __restrict__ q_scale,
    int64_t N, float lr, float beta1, float beta2, float eps, float wd,
    float bc1, float bc2, float eco_alpha,
    float tensor_scale, float inv_tensor_scale,
    int mom_mode, int use_sr, int use_hyst, int use_nesterov, int use_cautious, uint32_t rng_seed
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    bool active = (base < N);
    uint32_t active_mask = __ballot_sync(0xffffffffu, active);
    if (active_mask == 0u) return;
    float inv_active_elems = ptx_rcp_f32(static_cast<float>(__popc(active_mask) * 16));

    bool full = active && (base + 16 <= N);
    int cnt = full ? 16 : (active ? static_cast<int>(N - base) : 0);
    float inv_bc1 = ptx_rcp_f32(bc1);
    float inv_bc2 = ptx_rcp_f32(bc2);
    float one_m_b1 = 1.0f - beta1;
    float one_m_b2 = 1.0f - beta2;
    float wd_factor = 1.0f - lr * wd;
    float eco_gain = (eco_alpha * one_m_b1) * ptx_rcp_f32(fmaxf(beta1 * lr * inv_bc1, 1e-6f));

    float g[16];
    if (active) {
        if (full) {
            ptx_load_bf16x16(g_raw + base, g);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) g[i] = (i < cnt) ? __bfloat162float(g_raw[base + i]) : 0.0f;
        }
        uint8_t old_s = v_scale[blk];
        uint64_t old_pk = *reinterpret_cast<const uint64_t*>(v_data + blk * 8);
        float base2 = (static_cast<float>(old_s) - 133.0f) * 2.0f;

        float vn[16];
        float vmax = 1e-24f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t code = static_cast<uint32_t>((old_pk >> (4 * i)) & 0xfu);
            float vo = bl4_decode_v(code, base2, old_s);
            float gi = g[i];
            float v_i = beta2 * vo + one_m_b2 * (gi * gi);
            vn[i] = v_i;
            vmax = fmaxf(vmax, v_i);
        }
        float smax = ptx_sqrt_f32(vmax);
        float dummy_inv = 0.0f;
        uint8_t new_s = encode_ue8m0_rp(fmaxf(smax, 1e-12f), dummy_inv);
        v_scale[blk] = new_s;
        float l_lo_base = static_cast<float>(new_s) - 133.0f;

        uint64_t new_pk = 0ULL;
        uint32_t eb = static_cast<uint32_t>(blk * 16);
        uint32_t v_seed = rng_seed ^ 0x55555555u;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uint32_t c = bl4_encode_v_sr(vn[i], l_lo_base, ptx_hash_rng_u32(v_seed, eb + i, 301u + i));
            new_pk |= (static_cast<uint64_t>(c & 0xfu) << (4 * i));
            float denom = ptx_sqrt_f32(fmaxf(vn[i] * inv_bc2, 0.0f)) + eps;
            g[i] = g[i] * ptx_rcp_f32(denom);
        }
        *reinterpret_cast<uint64_t*>(v_data + blk * 8) = new_pk;
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) g[i] = 0.0f;
    }

    float m[16];
    float step_u[16];
    if (mom_mode != MT_MOM_NONE) {
        float ps = 0.0f;
        if (active) {
            load_mom_blk16(mom_mode, m_data, m_scale, blk, m);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float mp = beta1 * m[i] + one_m_b1 * g[i];
                m[i] = mp;
                float me = use_nesterov ? (beta1 * mp + one_m_b1 * g[i]) : mp;
                float su = me * inv_bc1;
                step_u[i] = su;
                if (use_cautious) ps += cautious_phi_f32(su, g[i]);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) { m[i] = 0.0f; step_u[i] = 0.0f; }
        }
        if (use_cautious) {
            float w_ps = warp_reduce_sum(ps);
            float inv_pm = ptx_rcp_f32(fmaxf(w_ps * inv_active_elems, 0.25f));
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                step_u[i] *= cautious_phi_f32(step_u[i], g[i]) * inv_pm;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) { m[i] = 0.0f; step_u[i] = g[i]; }
    }
    if (!active) return;

    eco_update_master_and_mom_blk16<MASTER_MODE>(
        w_bf16, m_data, m_scale, q_data, q_scale, blk, base, full, cnt,
        wd_factor, lr, eco_alpha, eco_gain, tensor_scale, inv_tensor_scale,
        mom_mode, use_sr, use_hyst, rng_seed, rng_seed ^ 0xaa55aa55u, step_u, m
    );
}

#define DEFINE_SOAP_DIAG_ECO_KERNEL(SUFFIX, MODE_CONST) \
extern "C" __global__ void mt_q_soap_diag_bl4_eco_step_##SUFFIX( \
    __nv_bfloat16* __restrict__ w_bf16, const __nv_bfloat16* __restrict__ g_raw, \
    uint8_t* __restrict__ v_data, uint8_t* __restrict__ v_scale, \
    uint8_t* __restrict__ m_data, uint8_t* __restrict__ m_scale, \
    uint8_t* __restrict__ q_data, uint8_t* __restrict__ q_scale, \
    int64_t N, float lr, float beta1, float beta2, float eps, float wd, \
    float bc1, float bc2, float eco_alpha, \
    float tensor_scale, float inv_tensor_scale, \
    int mom_mode, int use_sr, int use_hyst, int use_nesterov, int use_cautious, uint32_t rng_seed \
) { \
    mt_q_soap_diag_bl4_eco_step_impl<MODE_CONST>( \
        w_bf16, g_raw, v_data, v_scale, m_data, m_scale, q_data, q_scale, \
        N, lr, beta1, beta2, eps, wd, bc1, bc2, eco_alpha, \
        tensor_scale, inv_tensor_scale, \
        mom_mode, use_sr, use_hyst, use_nesterov, use_cautious, rng_seed \
    ); \
}

DEFINE_SOAP_DIAG_ECO_KERNEL(bf16, MT_MASTER_BF16)
DEFINE_SOAP_DIAG_ECO_KERNEL(fp8,  MT_MASTER_FP8)
DEFINE_SOAP_DIAG_ECO_KERNEL(fp4,  MT_MASTER_FP4)
DEFINE_SOAP_DIAG_ECO_KERNEL(fp6,  MT_MASTER_FP6)
