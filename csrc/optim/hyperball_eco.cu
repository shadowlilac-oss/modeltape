// SM121A (Blackwell GB10) Hyperball Optimization (-H, arXiv:2606.16899) for QSOAP & QAdafactor.
// Constrains 2D trunk weight matrices to fixed initial Frobenius radius R = ||W_0||_F:
//   W_{t+1} = R * Normalize(W_t - lr * R * Normalize(u_t))
// Zero host syncs: Pass A emits u_t + updates m + reduces (||u_t||^2, ||W_t||^2, <W_t, u_t>),
// Pass B computes exact closed-form (proj, proj*alpha, eco_gain) on GPU and applies ECO master update.
// Strict 0B register spills; reuses eco_common.cuh & hmma_gemm.cuh.
#include "eco_common.cuh"
#include "common/hmma_gemm.cuh"

// 1. Initial Frobenius Norm Squared ||W_0||_F^2 (256-bit vectorized, 100% on-GPU).
extern "C" __global__ void mt_opt_frob_sq_bf16(
    const __nv_bfloat16* __restrict__ w_bf16,
    float* __restrict__ out_sq,
    int64_t N
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t n_full = N >> 4;
    float sq = 0.0f;
    for (int64_t b = blk; b < n_full; b += stride) {
        float vals[16];
        ptx_load_bf16x16(w_bf16 + b * 16, vals);
        #pragma unroll
        for (int i = 0; i < 16; ++i) sq = __fmaf_rn(vals[i], vals[i], sq);
    }
    if (blk == 0) {
        for (int64_t i = n_full << 4; i < N; ++i) {
            float v = __bfloat162float(w_bf16[i]);
            sq = __fmaf_rn(v, v, sq);
        }
    }
    sq = block_reduce_sum_256(sq);
    if (threadIdx.x == 0 && sq > 0.0f) atomicAdd(out_sq, sq);
}

// Single-barrier 256-thread block reduction for Hyperball (s_uu, s_ww, s_wu) into stats3[0..2].
__device__ __forceinline__ void hb_block_reduce_add_stats3(
    float uu, float ww, float wu, float* __restrict__ stats3
) {
    __shared__ float s_hb[3][8];
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    uu = warp_reduce_sum(uu);
    ww = warp_reduce_sum(ww);
    wu = warp_reduce_sum(wu);
    if (lane == 0) {
        s_hb[0][wid] = uu;
        s_hb[1][wid] = ww;
        s_hb[2][wid] = wu;
    }
    __syncthreads();
    if (wid == 0) {
        float v0 = (lane < 8) ? s_hb[0][lane] : 0.0f;
        float v1 = (lane < 8) ? s_hb[1][lane] : 0.0f;
        float v2 = (lane < 8) ? s_hb[2][lane] : 0.0f;
        v0 = warp_reduce_sum(v0);
        v1 = warp_reduce_sum(v1);
        v2 = warp_reduce_sum(v2);
        if (lane == 0) {
            if (v0 != 0.0f) atomicAdd(stats3 + 0, v0);
            if (v1 != 0.0f) atomicAdd(stats3 + 1, v1);
            if (v2 != 0.0f) atomicAdd(stats3 + 2, v2);
        }
    }
}

// Closed-form Hyperball scalars: W_{t+1} = proj * W_t - (proj * alpha) * u_t with ||W_{t+1}||_F = R.
__device__ __forceinline__ void hb_compute_step_scalars(
    const float* __restrict__ stats3,
    float R, float lr, float beta1, float inv_bc1, float eco_alpha,
    float& eff_wd_factor, float& eff_lr, float& eco_gain
) {
    if (lr <= 0.0f || R <= 0.0f) {
        eff_wd_factor = 1.0f;
        eff_lr = 0.0f;
        eco_gain = 0.0f;
        return;
    }
    float s_uu = stats3[0];
    float s_ww = stats3[1];
    float s_wu = stats3[2];
    float u_norm = ptx_sqrt_f32(fmaxf(s_uu, 0.0f));
    float alpha = (u_norm > 1e-12f) ? (lr * R * ptx_rcp_f32(u_norm + 1e-12f)) : 0.0f;
    float prop_sq = fmaxf(s_ww - 2.0f * alpha * s_wu + alpha * alpha * s_uu, 1e-24f);
    float proj = R * ptx_rcp_f32(ptx_sqrt_f32(prop_sq));
    if (!isfinite(proj) || proj <= 0.0f) {
        proj = 1.0f;
        alpha = 0.0f;
    }
    eff_wd_factor = proj;
    eff_lr = proj * alpha;
    eco_gain = (eco_alpha * (1.0f - beta1)) * ptx_rcp_f32(fmaxf(beta1 * eff_lr * inv_bc1, 1e-6f));
}

// Shared helper: store step_u[16] to BF16 buffer and accumulate exact (s_uu, s_ww, s_wu) against w_bf16.
__device__ __forceinline__ void hb_store_u_and_accum_blk16(
    const __nv_bfloat16* __restrict__ w_bf16,
    __nv_bfloat16* __restrict__ u_out,
    int64_t base, bool full, int cnt,
    const float step_u[16],
    float& uu, float& ww, float& wu
) {
    if (full) {
        u32x8 upk = ptx_pack_bf16x16(step_u);
        st_global_256_safe(u_out + base, upk);
        float uq[16], wv[16];
        ptx_unpack_bf16x16(upk, uq);
        ptx_load_bf16x16(w_bf16 + base, wv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            uu = __fmaf_rn(uq[i], uq[i], uu);
            ww = __fmaf_rn(wv[i], wv[i], ww);
            wu = __fmaf_rn(wv[i], uq[i], wu);
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < cnt) {
                __nv_bfloat16 ub = __float2bfloat16(step_u[i]);
                u_out[base + i] = ub;
                float uq = __bfloat162float(ub);
                float wv = __bfloat162float(w_bf16[base + i]);
                uu = __fmaf_rn(uq, uq, uu);
                ww = __fmaf_rn(wv, wv, ww);
                wu = __fmaf_rn(wv, uq, wu);
            }
        }
    }
}

// 2. Shared 1D Coalesced Hyperball Master Weight + ECO Momentum Apply (QAdafactor & QSOAP unfused/diag).
template <int MASTER_MODE>
__device__ __forceinline__ void mt_hb_eco_apply_impl(
    __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ u_buf,
    const float* __restrict__ stats3,
    uint8_t* __restrict__ m_data,
    uint8_t* __restrict__ m_scale,
    uint8_t* __restrict__ q_data,
    uint8_t* __restrict__ q_scale,
    int64_t N, float R, float lr, float beta1, float bc1, float eco_alpha,
    float tensor_scale, float inv_tensor_scale,
    int mom_mode, int use_sr, int use_hyst, uint32_t coord_seed, uint32_t mom_coord_seed, uint32_t step_t
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base >= N) return;
    bool full = (base + 16 <= N);
    int cnt = full ? 16 : static_cast<int>(N - base);

    float eff_wd = 1.0f, eff_lr = 0.0f, eco_gain = 0.0f;
    hb_compute_step_scalars(stats3, R, lr, beta1, ptx_rcp_f32(bc1), eco_alpha, eff_wd, eff_lr, eco_gain);

    float step_u[16];
    if (full) {
        ptx_load_bf16x16(u_buf + base, step_u);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) step_u[i] = (i < cnt) ? __bfloat162float(u_buf[base + i]) : 0.0f;
    }

    int eff_mom_mode = (mom_mode != MT_MOM_NONE && eco_alpha > 0.0f && lr > 0.0f) ? mom_mode : MT_MOM_NONE;
    float m[16];
    if (eff_mom_mode != MT_MOM_NONE) {
        load_mom_blk16(eff_mom_mode, m_data, m_scale, blk, m);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) m[i] = 0.0f;
    }

    eco_update_master_and_mom_blk16<MASTER_MODE>(
        w_bf16, m_data, m_scale, q_data, q_scale, blk, base, full, cnt,
        eff_wd, eff_lr, eco_alpha, eco_gain, tensor_scale, inv_tensor_scale,
        eff_mom_mode, use_sr, use_hyst, coord_seed, mom_coord_seed, step_t, step_u, m
    );
}

#define DEFINE_HB_ECO_APPLY(SUFFIX, MODE_CONST) \
extern "C" __global__ void mt_hb_eco_apply_##SUFFIX( \
    __nv_bfloat16* w_bf16, const __nv_bfloat16* u_buf, const float* stats3, \
    uint8_t* m_data, uint8_t* m_scale, uint8_t* q_data, uint8_t* q_scale, \
    int64_t N, float R, float lr, float beta1, float bc1, float eco_alpha, \
    float tensor_scale, float inv_tensor_scale, \
    int mom_mode, int use_sr, int use_hyst, uint32_t coord_seed, uint32_t mom_coord_seed, uint32_t step_t \
) { \
    mt_hb_eco_apply_impl<MODE_CONST>( \
        w_bf16, u_buf, stats3, m_data, m_scale, q_data, q_scale, \
        N, R, lr, beta1, bc1, eco_alpha, tensor_scale, inv_tensor_scale, \
        mom_mode, use_sr, use_hyst, coord_seed, mom_coord_seed, step_t \
    ); \
}

DEFINE_HB_ECO_APPLY(bf16, MT_MASTER_BF16)
DEFINE_HB_ECO_APPLY(fp8,  MT_MASTER_FP8)
DEFINE_HB_ECO_APPLY(fp4,  MT_MASTER_FP4)
DEFINE_HB_ECO_APPLY(fp6,  MT_MASTER_FP6)

// 3. Batched 1D Coalesced Hyperball Master Weight + ECO Momentum Apply for QSOAP same-shape batches.
//    Grid = (cdiv(ceil(M*N/16), 256), P, 1), Block = (256, 1, 1)
template <int MASTER_MODE>
__device__ __forceinline__ void mt_hb_eco_apply_batched_impl(
    const __nv_bfloat16* __restrict__ u_ws,
    const float* __restrict__ stats_arr,
    const uint64_t* __restrict__ w_ptrs,
    const uint64_t* __restrict__ m_data_ptrs,
    const uint64_t* __restrict__ m_scale_ptrs,
    const uint64_t* __restrict__ q_data_ptrs,
    const uint64_t* __restrict__ q_scale_ptrs,
    const float* __restrict__ ts_arr,
    const float* __restrict__ inv_ts_arr,
    const float* __restrict__ hb_radius_arr,
    const int32_t* __restrict__ p_idx_arr,
    int64_t numel, float lr, float beta1, float bc1, float eco_alpha,
    int mom_mode, int use_sr, int use_hyst, uint32_t base_seed, uint32_t step_t
) {
    int p = static_cast<int>(blockIdx.y);
    uint32_t coord_seed = base_seed ^ (static_cast<uint32_t>(p_idx_arr[p]) * 0x85EBCA6Bu);
    mt_hb_eco_apply_impl<MASTER_MODE>(
        reinterpret_cast<__nv_bfloat16*>(w_ptrs[p]),
        u_ws + static_cast<int64_t>(p) * numel,
        stats_arr + static_cast<int64_t>(p) * 3,
        reinterpret_cast<uint8_t*>(m_data_ptrs[p]),
        reinterpret_cast<uint8_t*>(m_scale_ptrs[p]),
        reinterpret_cast<uint8_t*>(q_data_ptrs[p]),
        reinterpret_cast<uint8_t*>(q_scale_ptrs[p]),
        numel, hb_radius_arr[p], lr, beta1, bc1, eco_alpha,
        ts_arr[p], inv_ts_arr[p], mom_mode, use_sr, use_hyst,
        coord_seed, coord_seed ^ 0xaa55aa55u, step_t
    );
}

#define DEFINE_HB_ECO_APPLY_BATCH(SUFFIX, MODE_CONST) \
extern "C" __global__ void mt_hb_eco_apply_batched_##SUFFIX( \
    const __nv_bfloat16* u_ws, const float* stats_arr, \
    const uint64_t* w_ptrs, const uint64_t* m_data_ptrs, const uint64_t* m_scale_ptrs, \
    const uint64_t* q_data_ptrs, const uint64_t* q_scale_ptrs, \
    const float* ts_arr, const float* inv_ts_arr, const float* hb_radius_arr, const int32_t* p_idx_arr, \
    int64_t numel, float lr, float beta1, float bc1, float eco_alpha, \
    int mom_mode, int use_sr, int use_hyst, uint32_t base_seed, uint32_t step_t \
) { \
    mt_hb_eco_apply_batched_impl<MODE_CONST>( \
        u_ws, stats_arr, w_ptrs, m_data_ptrs, m_scale_ptrs, q_data_ptrs, q_scale_ptrs, \
        ts_arr, inv_ts_arr, hb_radius_arr, p_idx_arr, numel, lr, beta1, bc1, eco_alpha, \
        mom_mode, use_sr, use_hyst, base_seed, step_t \
    ); \
}

DEFINE_HB_ECO_APPLY_BATCH(bf16, MT_MASTER_BF16)
DEFINE_HB_ECO_APPLY_BATCH(fp8,  MT_MASTER_FP8)
DEFINE_HB_ECO_APPLY_BATCH(fp4,  MT_MASTER_FP4)
DEFINE_HB_ECO_APPLY_BATCH(fp6,  MT_MASTER_FP6)

// 4. Batched QSOAP Right Rotation #2 + Momentum/Nesterov/Cautious + Hyperball Stats Reduction.
//    Grid = (cdiv(bn, 64), nb_r, P * cdiv(M, 128)), Block = (256, 1, 1)
extern "C" __global__ void mt_soap_rot_right_t_hb_prep_batched_hmma(
    const __nv_bfloat16* __restrict__ X_ws,
    const uint64_t* __restrict__ Q_R_ptrs,
    const uint64_t* __restrict__ w_ptrs,
    const uint64_t* __restrict__ m_data_ptrs,
    const uint64_t* __restrict__ m_scale_ptrs,
    const int32_t* __restrict__ p_idx_arr,
    __nv_bfloat16* __restrict__ u_ws,
    float* __restrict__ stats_arr,
    int M, int N, int bn, int nb_r,
    float beta1, float bc1, int mom_mode, int use_nesterov, int use_cautious,
    uint32_t base_seed, uint32_t step_t
) {
    __shared__ __align__(16) __nv_bfloat16 smem[2 * 128 * 32 + 2 * 64 * 32]; // 24576 B

    int n_rt = (M + 127) >> 7;
    int z = static_cast<int>(blockIdx.z);
    int p = z / n_rt;
    int r_tile = (z - p * n_rt) * 128;
    int b = static_cast<int>(blockIdx.y);
    int c_tile = static_cast<int>(blockIdx.x) * 64;
    if (r_tile >= M || c_tile >= bn || b >= nb_r) return;

    int col_off = b * bn;
    int64_t p_off = static_cast<int64_t>(p) * M * N;
    const __nv_bfloat16* Xb = X_ws + p_off + col_off;
    const __nv_bfloat16* Qb = reinterpret_cast<const __nv_bfloat16*>(Q_R_ptrs[p]) + static_cast<int64_t>(b) * bn * bn;

    float acc[2][4][4];
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi)
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni)
            acc[mi][ni][0] = acc[mi][ni][1] = acc[mi][ni][2] = acc[mi][ni][3] = 0.0f;

    hmma_gemm_accum_k_loop<HMMA_MODE_NT, 128, 64, 256>(
        acc, smem, smem + 4096, smem + 8192, smem + 10240, Xb, Qb, r_tile, c_tile, M, bn, bn, N, bn
    );

    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int wr = wid >> 1, wc = wid & 1, grp = lane >> 2, t4 = lane & 3;
    uint16_t* sBF = reinterpret_cast<uint16_t*>(smem);
    #pragma unroll
    for (int mi = 0; mi < 2; ++mi) {
        int r0_l = wr * 32 + mi * 16 + grp;
        int r1_l = r0_l + 8;
        #pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            int c0_l = wc * 32 + ni * 8 + (t4 << 1);
            *reinterpret_cast<uint32_t*>(&sBF[r0_l * 68 + c0_l]) = f32x2_to_bf16x2(acc[mi][ni][0], acc[mi][ni][1]);
            *reinterpret_cast<uint32_t*>(&sBF[r1_l * 68 + c0_l]) = f32x2_to_bf16x2(acc[mi][ni][2], acc[mi][ni][3]);
        }
    }
    __syncthreads();

    const __nv_bfloat16* w_bf16 = reinterpret_cast<const __nv_bfloat16*>(w_ptrs[p]);
    uint8_t* m_data = reinterpret_cast<uint8_t*>(m_data_ptrs[p]);
    uint8_t* m_scale = reinterpret_cast<uint8_t*>(m_scale_ptrs[p]);
    __nv_bfloat16* u_out = u_ws + p_off;
    uint32_t coord_seed = base_seed ^ (static_cast<uint32_t>(p_idx_arr[p]) * 0x85EBCA6Bu);
    float inv_bc1 = ptx_rcp_f32(bc1);
    float one_m_b1 = 1.0f - beta1;
    int r_l = tid >> 2;
    int c_b16 = tid & 3;
    float uu = 0.0f, ww = 0.0f, wu = 0.0f;

    #pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        if (r_tile + half * 64 >= M) break;
        int gr = r_tile + half * 64 + r_l;
        int c_in_b = c_tile + c_b16 * 16;
        bool active = (gr < M) && (c_in_b < bn);
        uint32_t active_mask = __ballot_sync(0xffffffffu, active);
        if (active_mask != 0u) {
            float inv_active_elems = ptx_rcp_f32(static_cast<float>(__popc(active_mask) * 16));
            const uint32_t* gp2 = reinterpret_cast<const uint32_t*>(sBF + (half * 64 + r_l) * 68 + c_b16 * 16);
            int64_t base = static_cast<int64_t>(gr) * N + col_off + c_in_b;
            int64_t blk = base >> 4;

            float m[16];
            float step_u[16];
            if (mom_mode != MT_MOM_NONE) {
                float ps = 0.0f;
                if (active) {
                    load_mom_blk16(mom_mode, m_data, m_scale, blk, m);
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        float g0, g1;
                        bf16x2_to_f32x2(gp2[k], g0, g1);
                        float mp0 = beta1 * m[2 * k]     + one_m_b1 * g0;
                        float mp1 = beta1 * m[2 * k + 1] + one_m_b1 * g1;
                        m[2 * k] = mp0;
                        m[2 * k + 1] = mp1;
                        float su0 = (use_nesterov ? (beta1 * mp0 + one_m_b1 * g0) : mp0) * inv_bc1;
                        float su1 = (use_nesterov ? (beta1 * mp1 + one_m_b1 * g1) : mp1) * inv_bc1;
                        step_u[2 * k] = su0;
                        step_u[2 * k + 1] = su1;
                        if (use_cautious) ps += cautious_phi_f32(su0, g0) + cautious_phi_f32(su1, g1);
                    }
                    store_mom_blk16(mom_mode, m_data, m_scale, blk, m, coord_seed ^ 0xaa55aa55u, step_t);
                } else {
                    #pragma unroll
                    for (int i = 0; i < 16; ++i) step_u[i] = 0.0f;
                }
                if (use_cautious) {
                    float w_ps = warp_reduce_sum(ps);
                    float inv_pm = ptx_rcp_f32(fmaxf(w_ps * inv_active_elems, 0.25f));
                    if (active) {
                        #pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            float g0, g1;
                            bf16x2_to_f32x2(gp2[k], g0, g1);
                            step_u[2 * k]     *= cautious_phi_f32(step_u[2 * k],     g0) * inv_pm;
                            step_u[2 * k + 1] *= cautious_phi_f32(step_u[2 * k + 1], g1) * inv_pm;
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    float g0 = 0.0f, g1 = 0.0f;
                    if (active) bf16x2_to_f32x2(gp2[k], g0, g1);
                    step_u[2 * k] = g0;
                    step_u[2 * k + 1] = g1;
                }
            }
            if (active) {
                hb_store_u_and_accum_blk16(w_bf16, u_out, base, true, 16, step_u, uu, ww, wu);
            }
        }
    }
    __syncthreads();
    hb_block_reduce_add_stats3(uu, ww, wu, stats_arr + static_cast<int64_t>(p) * 3);
}

// 5. Unfused QSOAP Momentum/Nesterov/Cautious + Hyperball Stats Reduction.
extern "C" __global__ void mt_soap_hb_prep(
    const __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ g_precond,
    uint8_t* __restrict__ m_data,
    uint8_t* __restrict__ m_scale,
    __nv_bfloat16* __restrict__ u_out,
    float* __restrict__ stats3,
    int64_t N, float beta1, float bc1,
    int mom_mode, int use_nesterov, int use_cautious, uint32_t coord_seed, uint32_t step_t
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    bool active = (base < N);
    uint32_t active_mask = __ballot_sync(0xffffffffu, active);
    float uu = 0.0f, ww = 0.0f, wu = 0.0f;

    if (active_mask != 0u) {
        float inv_active_elems = ptx_rcp_f32(static_cast<float>(__popc(active_mask) * 16));
        bool full = active && (base + 16 <= N);
        int cnt = full ? 16 : (active ? static_cast<int>(N - base) : 0);
        float inv_bc1 = ptx_rcp_f32(bc1);
        float one_m_b1 = 1.0f - beta1;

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

        float m[16], step_u[16];
        if (mom_mode != MT_MOM_NONE) {
            float ps = 0.0f;
            if (active) {
                load_mom_blk16(mom_mode, m_data, m_scale, blk, m);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float mp = beta1 * m[i] + one_m_b1 * g[i];
                    m[i] = mp;
                    float su = (use_nesterov ? (beta1 * mp + one_m_b1 * g[i]) : mp) * inv_bc1;
                    step_u[i] = su;
                    if (use_cautious) ps += cautious_phi_f32(su, g[i]);
                }
                store_mom_blk16(mom_mode, m_data, m_scale, blk, m, coord_seed ^ 0xaa55aa55u, step_t);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) step_u[i] = 0.0f;
            }
            if (use_cautious) {
                float w_ps = warp_reduce_sum(ps);
                float inv_pm = ptx_rcp_f32(fmaxf(w_ps * inv_active_elems, 0.25f));
                #pragma unroll
                for (int i = 0; i < 16; ++i) step_u[i] *= cautious_phi_f32(step_u[i], g[i]) * inv_pm;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) step_u[i] = g[i];
        }
        if (active) {
            hb_store_u_and_accum_blk16(w_bf16, u_out, base, full, cnt, step_u, uu, ww, wu);
        }
    }
    hb_block_reduce_add_stats3(uu, ww, wu, stats3);
}

// 6. Unrotated 2D Diag BL4-SR QSOAP Prep + Hyperball Stats Reduction.
extern "C" __global__ void mt_q_soap_diag_bl4_hb_prep(
    const __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ g_raw,
    uint8_t* __restrict__ v_data,
    uint8_t* __restrict__ v_scale,
    uint8_t* __restrict__ m_data,
    uint8_t* __restrict__ m_scale,
    __nv_bfloat16* __restrict__ u_out,
    float* __restrict__ stats3,
    int64_t N, float beta1, float beta2, float eps, float bc1, float bc2,
    int mom_mode, int use_nesterov, int use_cautious, uint32_t coord_seed, uint32_t step_t
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    bool active = (base < N);
    uint32_t active_mask = __ballot_sync(0xffffffffu, active);
    float uu = 0.0f, ww = 0.0f, wu = 0.0f;

    if (active_mask != 0u) {
        float inv_active_elems = ptx_rcp_f32(static_cast<float>(__popc(active_mask) * 16));
        bool full = active && (base + 16 <= N);
        int cnt = full ? 16 : (active ? static_cast<int>(N - base) : 0);
        float inv_bc1 = ptx_rcp_f32(bc1);
        float inv_bc2 = ptx_rcp_f32(bc2);
        float one_m_b1 = 1.0f - beta1;
        float one_m_b2 = 1.0f - beta2;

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
            float vn[16], vmax = 1e-24f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float vo = bl4_decode_v(static_cast<uint32_t>((old_pk >> (4 * i)) & 0xfu), base2, old_s);
                float v_i = beta2 * vo + one_m_b2 * (g[i] * g[i]);
                vn[i] = v_i;
                vmax = fmaxf(vmax, v_i);
            }
            float dummy_inv = 0.0f;
            uint8_t new_s = encode_ue8m0_rp(fmaxf(ptx_sqrt_f32(vmax), 1e-12f), dummy_inv);
            v_scale[blk] = new_s;
            float l_lo_base = static_cast<float>(new_s) - 133.0f;
            uint64_t new_pk = 0ULL;
            uint32_t eb = static_cast<uint32_t>(blk * 16);
            uint32_t v_seed = coord_seed ^ 0x55555555u;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                uint32_t c = bl4_encode_v_sr(vn[i], l_lo_base, ptx_weyl_rng_u32(v_seed, step_t, eb + i, 301u + i));
                new_pk |= (static_cast<uint64_t>(c & 0xfu) << (4 * i));
                g[i] = g[i] * ptx_rcp_f32(ptx_sqrt_f32(fmaxf(vn[i] * inv_bc2, 0.0f)) + eps);
            }
            *reinterpret_cast<uint64_t*>(v_data + blk * 8) = new_pk;
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) g[i] = 0.0f;
        }

        float m[16], step_u[16];
        if (mom_mode != MT_MOM_NONE) {
            float ps = 0.0f;
            if (active) {
                load_mom_blk16(mom_mode, m_data, m_scale, blk, m);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float mp = beta1 * m[i] + one_m_b1 * g[i];
                    m[i] = mp;
                    float su = (use_nesterov ? (beta1 * mp + one_m_b1 * g[i]) : mp) * inv_bc1;
                    step_u[i] = su;
                    if (use_cautious) ps += cautious_phi_f32(su, g[i]);
                }
                store_mom_blk16(mom_mode, m_data, m_scale, blk, m, coord_seed ^ 0xaa55aa55u, step_t);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) step_u[i] = 0.0f;
            }
            if (use_cautious) {
                float w_ps = warp_reduce_sum(ps);
                float inv_pm = ptx_rcp_f32(fmaxf(w_ps * inv_active_elems, 0.25f));
                #pragma unroll
                for (int i = 0; i < 16; ++i) step_u[i] *= cautious_phi_f32(step_u[i], g[i]) * inv_pm;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) step_u[i] = g[i];
        }
        if (active) {
            hb_store_u_and_accum_blk16(w_bf16, u_out, base, full, cnt, step_u, uu, ww, wu);
        }
    }
    hb_block_reduce_add_stats3(uu, ww, wu, stats3);
}

// 7. QAdafactor Factored v_hat + Warp RMS Clip + Momentum/Nesterov/Cautious + Hyperball Stats Reduction.
extern "C" __global__ void mt_q_adafactor_hb_prep(
    const __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ grad_bf16,
    const float* __restrict__ v_row,
    const float* __restrict__ v_col,
    const float* __restrict__ v_row_mean,
    uint8_t* __restrict__ m_data,
    uint8_t* __restrict__ m_scale,
    __nv_bfloat16* __restrict__ u_out,
    float* __restrict__ stats3,
    int M, int N, int G, int rb, int cb,
    float beta1, float eps, float bc1, float bc2,
    int mom_mode, int use_nesterov, int use_cautious, uint32_t coord_seed, uint32_t step_t
) {
    int64_t total = static_cast<int64_t>(M) * N;
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    bool active = (base < total);
    uint32_t active_mask = __ballot_sync(0xffffffffu, active);
    float uu = 0.0f, ww = 0.0f, wu = 0.0f;

    if (active_mask != 0u) {
        float inv_active_elems = ptx_rcp_f32(static_cast<float>(__popc(active_mask) * 16));
        bool full = active && (base + 16 <= total);
        int cnt = full ? 16 : (active ? static_cast<int>(total - base) : 0);
        int N_pad = (N + 3) & ~3;
        float inv_bc1 = ptx_rcp_f32(bc1);
        float inv_bc2 = ptx_rcp_f32(bc2);
        float one_m_b1 = 1.0f - beta1;

        float u[16];
        if (full) {
            ptx_load_bf16x16(grad_bf16 + base, u);
        } else if (active) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) u[i] = (i < cnt) ? __bfloat162float(grad_bf16[base + i]) : 0.0f;
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) u[i] = 0.0f;
        }

        float u_sq = 0.0f;
        if (full && (N & 15) == 0) {
            int r = static_cast<int>(base / N);
            int c0 = static_cast<int>(base - static_cast<int64_t>(r) * N);
            int rg = (G > 1) ? min(G - 1, r / rb) : 0;
            int cg = (G > 1) ? min(G - 1, c0 / cb) : 0;
            float r_norm = v_row[r * G + cg] * ptx_rcp_f32(v_row_mean[rg * G + cg]) * inv_bc2;
            const float4* vc4 = reinterpret_cast<const float4*>(v_col + static_cast<int64_t>(rg) * N_pad + c0);
            float4 c_a = vc4[0], c_b = vc4[1], c_c = vc4[2], c_d = vc4[3];
            float cv[16] = {
                c_a.x, c_a.y, c_a.z, c_a.w, c_b.x, c_b.y, c_b.z, c_b.w,
                c_c.x, c_c.y, c_c.z, c_c.w, c_d.x, c_d.y, c_d.z, c_d.w
            };
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float ui = u[i] * ptx_rcp_f32(ptx_sqrt_f32(fmaxf(r_norm * cv[i], 0.0f)) + eps);
                u[i] = ui;
                u_sq = __fmaf_rn(ui, ui, u_sq);
            }
        } else if (active) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (full || i < cnt) {
                    int64_t idx = base + i;
                    int r = static_cast<int>(idx / N);
                    int c = static_cast<int>(idx - static_cast<int64_t>(r) * N);
                    int rg = (G > 1) ? min(G - 1, r / rb) : 0;
                    int cg = (G > 1) ? min(G - 1, c / cb) : 0;
                    float vh = v_row[r * G + cg] * ptx_rcp_f32(v_row_mean[rg * G + cg]) * v_col[rg * N_pad + c] * inv_bc2;
                    float ui = u[i] * ptx_rcp_f32(ptx_sqrt_f32(fmaxf(vh, 0.0f)) + eps);
                    u[i] = ui;
                    u_sq = __fmaf_rn(ui, ui, u_sq);
                } else {
                    u[i] = 0.0f;
                }
            }
        }

        float w_usq = warp_reduce_sum(u_sq);
        float u_rms = ptx_sqrt_f32(w_usq * inv_active_elems);
        float clip_inv = (u_rms > 1.0f) ? ptx_rcp_f32(u_rms) : 1.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) u[i] *= clip_inv;

        float m[16], step_u[16];
        if (mom_mode != MT_MOM_NONE) {
            float ps = 0.0f;
            if (active) {
                load_mom_blk16(mom_mode, m_data, m_scale, blk, m);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float mp = beta1 * m[i] + one_m_b1 * u[i];
                    m[i] = mp;
                    float su = (use_nesterov ? (beta1 * mp + one_m_b1 * u[i]) : mp) * inv_bc1;
                    step_u[i] = su;
                    if (use_cautious) ps += cautious_phi_f32(su, u[i]);
                }
                store_mom_blk16(mom_mode, m_data, m_scale, blk, m, coord_seed ^ 0x55aa55aau, step_t);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) step_u[i] = 0.0f;
            }
            if (use_cautious) {
                float w_ps = warp_reduce_sum(ps);
                float inv_pm = ptx_rcp_f32(fmaxf(w_ps * inv_active_elems, 0.25f));
                #pragma unroll
                for (int i = 0; i < 16; ++i) step_u[i] *= cautious_phi_f32(step_u[i], u[i]) * inv_pm;
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) step_u[i] = u[i];
        }
        if (active) {
            hb_store_u_and_accum_blk16(w_bf16, u_out, base, full, cnt, step_u, uu, ww, wu);
        }
    }
    hb_block_reduce_add_stats3(uu, ww, wu, stats3);
}
