// SM121A (Blackwell GB10) Q-Adafactor-ECO & Q-Adafactor-ZeroMem (Single-Pass 256-bit + TMA UBLKRED, 0 spills).
#include "eco_common.cuh"

// Single-pass 2D tiled 64x256 reduction of grad^2 into g2_row[M, G] and g2_col[G, N].
// Reads grad_bf16 ONCE via 256-bit LDG.256, flushes g2_col via TMA UBLKRED.
extern "C" __global__ void mt_adafactor_v_rowcol_singlepass(
    const __nv_bfloat16* __restrict__ grad_bf16, // [M, N]
    float* __restrict__ g2_row,                  // [M * G] (zeroed)
    float* __restrict__ g2_col,                  // [G * N_pad] (zeroed, N_pad mult of 4)
    int M, int N, int G, int rb, int cb
) {
    // 256 threads: tx = 0..15 (16 x 16 = 256 cols), ty = 0..15 (4 rows each -> 64 rows)
    int tid = threadIdx.x;
    int tx = tid & 15;
    int ty = tid >> 4;
    int bx = blockIdx.x;
    int by = blockIdx.y;
    int c_tile = bx * 256;
    int r_tile = by * 64;
    int c0 = c_tile + tx * 16;
    int rg = (G > 1) ? min(G - 1, r_tile / rb) : 0;

    __shared__ __align__(16) float s_col[256];
    s_col[tid] = 0.0f;
    __syncthreads();

    float col_acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    bool full_c = ((N & 15) == 0) && (c0 + 16 <= N);

    #pragma unroll
    for (int iter = 0; iter < 4; ++iter) {
        int r = r_tile + iter * 16 + ty;
        float rsq = 0.0f;
        if (r < M) {
            if (full_c) {
                float gv[16];
                ptx_load_bf16x16(grad_bf16 + static_cast<int64_t>(r) * N + c0, gv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    float g2 = gv[i] * gv[i];
                    rsq += g2;
                    col_acc[i] += g2;
                }
            } else if (c0 < N) {
                int cnt = N - c0;
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    if (i < cnt) {
                        float g = __bfloat162float(grad_bf16[static_cast<int64_t>(r) * N + c0 + i]);
                        float g2 = g * g;
                        rsq += g2;
                        col_acc[i] += g2;
                    }
                }
            }
        }
        // Half-warp reduction across tx = 0..15 via SHFL.BFLY.
        rsq += __shfl_xor_sync(0xffffffffu, rsq, 8);
        rsq += __shfl_xor_sync(0xffffffffu, rsq, 4);
        rsq += __shfl_xor_sync(0xffffffffu, rsq, 2);
        rsq += __shfl_xor_sync(0xffffffffu, rsq, 1);
        if (tx == 0 && r < M) {
            int row_cg = (G > 1) ? min(G - 1, c_tile / cb) : 0;
            atomicAdd(&g2_row[static_cast<int64_t>(r) * G + row_cg], rsq);
        }
    }

    // Reduce col_acc across ty = 0..15 in SMEM -> single TMA UBLKRED flush per tile.
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (c0 + i < N) atomicAdd(&s_col[tx * 16 + i], col_acc[i]);
    }
    int n_valid = min(256, max(0, N - c_tile));
    int n_pad = (n_valid + 3) & ~3;
    int N_pad = (N + 3) & ~3;
    if (n_pad > 0 && ((c_tile & 3) == 0)) {
        tma_reduce_add_f32_cta(g2_col + static_cast<int64_t>(rg) * N_pad + c_tile, s_col, static_cast<uint32_t>(n_pad * sizeof(float)));
    }
}

// Updates v_row EMA, v_col EMA, and computes v_row_mean [G * G] 100% on GPU (ZERO D2H sync).
extern "C" __global__ void mt_adafactor_v_ema_finalize(
    const float* __restrict__ g2_row, // [M * G]
    const float* __restrict__ g2_col, // [G * N_pad]
    float* __restrict__ v_row,        // [M * G]
    float* __restrict__ v_col,        // [G * N_pad]
    float* __restrict__ v_row_mean,   // [G * G]
    int M, int N, int G, int rb, int cb, float beta2
) {
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int N_pad = (N + 3) & ~3;
    float inv_cb = ptx_rcp_f32(static_cast<float>(cb));
    float inv_rb = ptx_rcp_f32(static_cast<float>(rb));

    if (blockIdx.x == 0) {
        for (int rg = 0; rg < G; ++rg) {
            for (int cg = 0; cg < G; ++cg) {
                float sum = 0.0f;
                int r_start = rg * rb;
                int r_end = min(M, r_start + rb);
                for (int r = r_start + tid; r < r_end; r += bdim) {
                    int idx = r * G + cg;
                    float vn = beta2 * v_row[idx] + (1.0f - beta2) * (g2_row[idx] * inv_cb);
                    v_row[idx] = vn;
                    sum += vn;
                }
                sum = block_reduce_sum_256(sum);
                if (tid == 0) {
                    v_row_mean[rg * G + cg] = fmaxf(sum * ptx_rcp_f32(static_cast<float>(max(1, r_end - r_start))), 1e-12f);
                }
            }
        }
    } else if (blockIdx.x == 1) {
        int tot_c = G * N_pad;
        for (int i = tid; i < tot_c; i += bdim) {
            int rg = i / N_pad;
            int c  = i - rg * N_pad;
            if (c < N) {
                v_col[i] = beta2 * v_col[i] + (1.0f - beta2) * (g2_col[i] * inv_rb);
            }
        }
    }
}

// Single-Pass 256-bit Vectorized Q-Adafactor-ECO & Q-Adafactor-ZeroMem Step (0 SMEM, 0 SPILLS).
template <int MASTER_MODE>
__device__ __forceinline__ void mt_q_adafactor_eco_step_impl(
    __nv_bfloat16* __restrict__ w_bf16,
    const __nv_bfloat16* __restrict__ grad_bf16,
    const float* __restrict__ v_row,
    const float* __restrict__ v_col,
    const float* __restrict__ v_row_mean,
    uint8_t* __restrict__ m_data,
    uint8_t* __restrict__ m_scale,
    uint8_t* __restrict__ q_data,
    uint8_t* __restrict__ q_scale,
    int M, int N, int G, int rb, int cb,
    float lr, float beta1, float eps, float wd,
    float bc1, float bc2, float eco_alpha,
    float tensor_scale, float inv_tensor_scale,
    int mom_mode, int use_sr, int use_hyst, int use_nesterov, int use_cautious,
    uint32_t coord_seed, uint32_t step_t
) {
    int64_t total = static_cast<int64_t>(M) * N;
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    bool active = (base < total);
    uint32_t active_mask = __ballot_sync(0xffffffffu, active);
    if (active_mask == 0u) return;
    float inv_active_elems = ptx_rcp_f32(static_cast<float>(__popc(active_mask) * 16));

    bool full = active && (base + 16 <= total);
    int cnt = full ? 16 : (active ? static_cast<int>(total - base) : 0);
    int N_pad = (N + 3) & ~3;
    float inv_bc1 = ptx_rcp_f32(bc1);
    float inv_bc2 = ptx_rcp_f32(bc2);
    float wd_factor = 1.0f - lr * wd;
    float one_minus_b1 = 1.0f - beta1;
    float eco_gain = (eco_alpha * one_minus_b1) * ptx_rcp_f32(fmaxf(beta1 * lr * inv_bc1, 1e-6f));

    // 1. Load 16 gradients (256-bit LDG.256 when full) & apply tiled factored v_hat.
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
            float vh = fmaxf(r_norm * cv[i], 0.0f);
            float ui = u[i] * ptx_rcp_f32(ptx_sqrt_f32(vh) + eps);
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

    // Fast warp RMS clip (threshold = 1.0, 100% warp-convergent).
    float w_usq = warp_reduce_sum(u_sq);
    float u_rms = ptx_sqrt_f32(w_usq * inv_active_elems);
    float clip_inv = (u_rms > 1.0f) ? ptx_rcp_f32(u_rms) : 1.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) u[i] *= clip_inv;

    // 2. Unit-Scale Momentum (MXFP8/6/4/BF16) + Nesterov + Soft-Cautious.
    float m[16];
    float step_u[16];
    if (mom_mode != MT_MOM_NONE) {
        float ps = 0.0f;
        if (active) {
            load_mom_blk16(mom_mode, m_data, m_scale, blk, m);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float mp = beta1 * m[i] + one_minus_b1 * u[i];
                m[i] = mp;
                float me = use_nesterov ? (beta1 * mp + one_minus_b1 * u[i]) : mp;
                float su = me * inv_bc1;
                step_u[i] = su;
                if (use_cautious) ps += cautious_phi_f32(su, u[i]);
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
                step_u[i] *= cautious_phi_f32(step_u[i], u[i]) * inv_pm;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) { m[i] = 0.0f; step_u[i] = u[i]; }
    }
    if (!active) return;

    // 3-4. Master weight update + Lyapunov ECO error-feedback injection into momentum.
    eco_update_master_and_mom_blk16<MASTER_MODE>(
        w_bf16, m_data, m_scale, q_data, q_scale, blk, base, full, cnt,
        wd_factor, lr, eco_alpha, eco_gain, tensor_scale, inv_tensor_scale,
        mom_mode, use_sr, use_hyst, coord_seed, coord_seed ^ 0x55aa55aau, step_t, step_u, m
    );
}

#define DEFINE_ADAFACTOR_KERNEL(SUFFIX, MODE_CONST) \
extern "C" __global__ void mt_q_adafactor_eco_step_##SUFFIX( \
    __nv_bfloat16* __restrict__ w_bf16, const __nv_bfloat16* __restrict__ grad_bf16, \
    const float* __restrict__ v_row, const float* __restrict__ v_col, const float* __restrict__ v_row_mean, \
    uint8_t* __restrict__ m_data, uint8_t* __restrict__ m_scale, \
    uint8_t* __restrict__ q_data, uint8_t* __restrict__ q_scale, \
    int M, int N, int G, int rb, int cb, \
    float lr, float beta1, float eps, float wd, float bc1, float bc2, float eco_alpha, \
    float tensor_scale, float inv_tensor_scale, \
    int mom_mode, int use_sr, int use_hyst, int use_nesterov, int use_cautious, uint32_t coord_seed, uint32_t step_t \
) { \
    mt_q_adafactor_eco_step_impl<MODE_CONST>( \
        w_bf16, grad_bf16, v_row, v_col, v_row_mean, m_data, m_scale, q_data, q_scale, \
        M, N, G, rb, cb, lr, beta1, eps, wd, bc1, bc2, eco_alpha, \
        tensor_scale, inv_tensor_scale, mom_mode, use_sr, use_hyst, use_nesterov, use_cautious, coord_seed, step_t \
    ); \
}

DEFINE_ADAFACTOR_KERNEL(bf16, MT_MASTER_BF16)
DEFINE_ADAFACTOR_KERNEL(fp8,  MT_MASTER_FP8)
DEFINE_ADAFACTOR_KERNEL(fp4,  MT_MASTER_FP4)
DEFINE_ADAFACTOR_KERNEL(fp6,  MT_MASTER_FP6)
