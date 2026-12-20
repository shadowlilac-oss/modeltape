// SM121A (Blackwell GB10) Master Weight Initialization & 1D 256-bit LaProp-AdamW-ECO (0 spills).
#include "eco_common.cuh"

extern "C" __global__ void mt_opt_amax_bf16(
    const __nv_bfloat16* __restrict__ w_bf16,
    uint32_t* __restrict__ amax_bits,  // single uint32 zeroed (positive float bits preserve order)
    int64_t N
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t n_full = N >> 4;
    float mx = 0.0f;
    for (int64_t b = blk; b < n_full; b += stride) {
        float vals[16];
        ptx_load_bf16x16(w_bf16 + b * 16, vals);
        #pragma unroll
        for (int i = 0; i < 16; ++i) mx = fmaxf(mx, fabsf(vals[i]));
    }
    if (blk == 0) {
        for (int64_t i = n_full << 4; i < N; ++i) mx = fmaxf(mx, fabsf(__bfloat162float(w_bf16[i])));
    }
    mx = block_reduce_max_256(mx);
    if (threadIdx.x == 0 && mx > 0.0f) {
        atomicMax(amax_bits, __float_as_uint(mx));
    }
}

extern "C" __global__ void mt_opt_quant_master_init(
    __nv_bfloat16* __restrict__ w_bf16,
    uint8_t* __restrict__ q_data,
    uint8_t* __restrict__ q_scale,
    int64_t N,
    float tensor_scale,
    float inv_tensor_scale,
    int master_mode
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base >= N) return;
    float wt[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    float wh[16];
    if (base + 16 <= N) {
        ptx_load_bf16x16(w_bf16 + base, wt);
        quant_store_master_blk16(
            master_mode, w_bf16, q_data, q_scale, blk, wt, wh,
            0, 0.0f, tensor_scale, inv_tensor_scale, 0, 0, 0
        );
    } else {
        int cnt = static_cast<int>(N - base);
        #pragma unroll
        for (int i = 0; i < 16; ++i) wt[i] = (i < cnt) ? __bfloat162float(w_bf16[base + i]) : 0.0f;
        quant_store_master_blk16(
            master_mode, nullptr, q_data, q_scale, blk, wt, wh,
            0, 0.0f, tensor_scale, inv_tensor_scale, 0, 0, 0
        );
        #pragma unroll
        for (int i = 0; i < 16; ++i) { if (i < cnt) w_bf16[base + i] = __float2bfloat16(wh[i]); }
    }
}

// 256-bit Vectorized 1D/Small-Param LaProp-AdamW-ECO with 8-bit MXFP8/6/4/BF16 Momentum.
extern "C" __global__ void mt_laprop_adamw_step(
    __nv_bfloat16* __restrict__ w_bf16,          // [N]
    const __nv_bfloat16* __restrict__ grad_bf16, // [N]
    uint8_t* __restrict__ m_data,                // [padded_N] quantized momentum data
    uint8_t* __restrict__ m_scale,               // [ceil(N/16)] UE8M0 scales
    float* __restrict__ v_f32,                   // [N]
    int64_t N,
    float lr, float beta1, float beta2, float eps, float wd,
    float bc1, float bc2, float eco_alpha, int mom_mode, uint32_t coord_seed, uint32_t step_t
) {
    int64_t blk = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base >= N) return;

    float inv_bc1 = ptx_rcp_f32(bc1);
    float inv_bc2 = ptx_rcp_f32(bc2);
    float wd_factor = 1.0f - lr * wd;
    float eco_gain = (eco_alpha * (1.0f - beta1)) * ptx_rcp_f32(fmaxf(beta1 * lr * inv_bc1, 1e-6f));

    float g[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    float w[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    float m[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    bool full = (base + 16 <= N);
    int cnt = full ? 16 : static_cast<int>(N - base);

    if (full) {
        ptx_load_bf16x16(grad_bf16 + base, g);
        ptx_load_bf16x16(w_bf16 + base, w);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < cnt) {
                g[i] = __bfloat162float(grad_bf16[base + i]);
                w[i] = __bfloat162float(w_bf16[base + i]);
            }
        }
    }
    if (mom_mode != MT_MOM_NONE) load_mom_blk16(mom_mode, m_data, m_scale, blk, m);

    float wt[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (full || i < cnt) {
            float gv = g[i];
            float vn = beta2 * v_f32[base + i] + (1.0f - beta2) * (gv * gv);
            v_f32[base + i] = vn;
            float u = gv * ptx_rcp_f32(ptx_sqrt_f32(fmaxf(vn * inv_bc2, 0.0f)) + eps);
            float mp = (mom_mode != MT_MOM_NONE) ? (beta1 * m[i] + (1.0f - beta1) * u) : u;
            m[i] = mp;
            wt[i] = wd_factor * w[i] - lr * (mp * inv_bc1);
        } else {
            wt[i] = 0.0f;
        }
    }

    u32x8 wpk = ptx_pack_bf16x16(wt);
    float wh[16];
    ptx_unpack_bf16x16(wpk, wh);
    if (full) {
        st_global_256_safe(w_bf16 + base, wpk);
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) { if (i < cnt) w_bf16[base + i] = __float2bfloat16(wh[i]); }
    }

    if (mom_mode != MT_MOM_NONE) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (full || i < cnt) {
                float corr = fminf(fmaxf(eco_gain * (wt[i] - wh[i]), -2.0f), 2.0f);
                m[i] -= corr;
            }
        }
        store_mom_blk16(mom_mode, m_data, m_scale, blk, m, coord_seed, step_t);
    }
}
