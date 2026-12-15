// SM121A (Blackwell GB10) Fused Gated Activation (SwiGLU/GeGLU/ReLU^2) with:
//   1. Direct NVFP4 / MXFP8 / MXFP4 / BF16 block-16 output quantization (zero BF16 round-trip)
//   2. On-the-fly MXFP6 (0.8125 B/elem, 2.46x smaller than BF16) or MXFP8 checkpoint compression
//      with hardware F2FP (`cvt.rn.bf16x2.e2m3x2`) in-register dequantization during backward!
//   3. Pair-Routed 4:8 Gated FFN (`mt_pair_glu_fwd` / `mt_pair_glu_bwd`): exact 4:8 pair-wise
//      hardware routing achieving 0.000% pruning error in downstream 4:8 sparse NVFP4 w_down!
// Zero duplicated PTX, strict 0-spill SM121A.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_prune.cuh"
#include "common/ptx/ptx_quant_blk.cuh"

#define MT_QACT_SWIGLU 0
#define MT_QACT_GEGLU  1
#define MT_QACT_RELU2  2

__device__ __forceinline__ float mt_qglu_act(float g, int act_type) {
    if (act_type == MT_QACT_SWIGLU) return fast_silu_f32(g);
    if (act_type == MT_QACT_GEGLU)  return fast_gelu_f32(g);
    float r = fmaxf(g, 0.0f);
    return r * r;
}

__device__ __forceinline__ void mt_qglu_act_grad(float g, int act_type, float& a, float& da) {
    if (act_type == MT_QACT_SWIGLU) {
        fast_silu_val_and_bwd_f32(g, a, da);
    } else if (act_type == MT_QACT_GEGLU) {
        fast_gelu_val_and_bwd_f32(g, a, da);
    } else {
        float r = fmaxf(g, 0.0f);
        a = r * r;
        da = 2.0f * r;
    }
}

// 1-pass 256-bit Fused Gated Act -> Direct NVFP4/MXFP8/BF16 Out + Optional MXFP6/MXFP8 (gate, up) Checkpoint.
// Grid: (cdiv(T * (D_ff / 16), 256),), Block: (256,)
extern "C" __global__ void mt_gated_act_quant_fwd(
    const __nv_bfloat16* __restrict__ g_in,      // [T, D_ff]
    const __nv_bfloat16* __restrict__ u_in,      // [T, D_ff]
    uint8_t* __restrict__ out_data,              // [T, D_ff] in out_fmt
    uint8_t* __restrict__ out_scales,            // [T, D_ff/16] (nullptr if BF16)
    uint8_t* __restrict__ ckpt_g_data,           // optional compressed gate (MXFP6/MXFP8)
    uint8_t* __restrict__ ckpt_g_scales,
    uint8_t* __restrict__ ckpt_u_data,           // optional compressed up (MXFP6/MXFP8)
    uint8_t* __restrict__ ckpt_u_scales,
    int64_t n_blocks, int act_type, int out_fmt, int ckpt_fmt
) {
    int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (bi >= n_blocks) return;

    float gv[16], uv[16], ov[16];
    ptx_load_bf16x16(g_in + bi * 16, gv);
    ptx_load_bf16x16(u_in + bi * 16, uv);

    #pragma unroll
    for (int i = 0; i < 16; ++i) ov[i] = mt_qglu_act(gv[i], act_type) * uv[i];

    ptx_store_quant_blk16(out_data, out_scales, bi, out_fmt, ov);

    if (ckpt_g_data != nullptr && ckpt_fmt != MT_QFMT_BF16) {
        ptx_store_quant_blk16(ckpt_g_data, ckpt_g_scales, bi, ckpt_fmt, gv);
        ptx_store_quant_blk16(ckpt_u_data, ckpt_u_scales, bi, ckpt_fmt, uv);
    }
}

// 1-pass 256-bit Fused Gated Act Backward with On-the-Fly Hardware F2FP MXFP6 / MXFP8 Dequantization.
// Grid: (cdiv(n_blocks, 256),), Block: (256,)
extern "C" __global__ void mt_gated_act_quant_bwd(
    const __nv_bfloat16* __restrict__ dy_in,     // [T, D_ff]
    const uint8_t* __restrict__ g_data,          // compressed MXFP6/MXFP8 or BF16
    const uint8_t* __restrict__ g_scales,        // nullptr if BF16
    const uint8_t* __restrict__ u_data,
    const uint8_t* __restrict__ u_scales,
    __nv_bfloat16* __restrict__ dg_out,          // [T, D_ff]
    __nv_bfloat16* __restrict__ du_out,          // [T, D_ff]
    int64_t n_blocks, int act_type, int ckpt_fmt
) {
    int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (bi >= n_blocks) return;

    float dv[16], gv[16], uv[16], dg[16], du[16];
    ptx_load_bf16x16(dy_in + bi * 16, dv);
    ptx_load_quant_blk16(g_data, g_scales, bi, ckpt_fmt, gv);
    ptx_load_quant_blk16(u_data, u_scales, bi, ckpt_fmt, uv);

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float a, da;
        mt_qglu_act_grad(gv[i], act_type, a, da);
        dg[i] = dv[i] * uv[i] * da;
        du[i] = dv[i] * a;
    }

    ptx_store_bf16x16(dg_out + bi * 16, dg);
    ptx_store_bf16x16(du_out + bi * 16, du);
}

// Helper: keep exact Top-2 pairs in an 8-element group (setting Bottom-2 pairs to exact 0.0f).
// Returns 4-bit active pair mask bitset (bit p set iff pair p in 0..3 is active).
__device__ __forceinline__ uint32_t mt_pair_route_mask_8(const float y[8]) {
    float s0 = y[0] * y[0] + y[1] * y[1];
    float s1 = y[2] * y[2] + y[3] * y[3];
    float s2 = y[4] * y[4] + y[5] * y[5];
    float s3 = y[6] * y[6] + y[7] * y[7];

    int i0 = 0, i1 = 1;
    float b0 = s0, b1 = s1;
    if (s1 > s0) { i0 = 1; i1 = 0; b0 = s1; b1 = s0; }
    if (s2 > b0)      { i1 = i0; b1 = b0; i0 = 2; b0 = s2; }
    else if (s2 > b1) { i1 = 2;  b1 = s2; }
    if (s3 > b0)      { i1 = i0; b1 = b0; i0 = 3; b0 = s3; }
    else if (s3 > b1) { i1 = 3;  b1 = s3; }
    return (1u << i0) | (1u << i1);
}

// Pair-Routed 4:8 Gated FFN Forward: enforces exact hardware 4:8 pair-wise sparsity on y = act(g) * u
// so downstream 4:8-sparse NVFP4 `w_down` incurs 0.000% pruning error! Supports optional MXFP6 ckpt.
// Grid: (cdiv(n_blocks, 256),), Block: (256,)
extern "C" __global__ void mt_pair_glu_fwd(
    const __nv_bfloat16* __restrict__ g_in,
    const __nv_bfloat16* __restrict__ u_in,
    __nv_bfloat16* __restrict__ out_bf16,
    uint8_t* __restrict__ mask_out,              // [n_blocks] 8-bit mask (low 4 bits = blk0, high 4 bits = blk1)
    uint8_t* __restrict__ ckpt_g_data,
    uint8_t* __restrict__ ckpt_g_scales,
    uint8_t* __restrict__ ckpt_u_data,
    uint8_t* __restrict__ ckpt_u_scales,
    int64_t n_blocks, int act_type, int ckpt_fmt
) {
    int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (bi >= n_blocks) return;

    float gv[16], uv[16], ov[16];
    ptx_load_bf16x16(g_in + bi * 16, gv);
    ptx_load_bf16x16(u_in + bi * 16, uv);

    #pragma unroll
    for (int i = 0; i < 16; ++i) ov[i] = mt_qglu_act(gv[i], act_type) * uv[i];

    uint32_t m0 = mt_pair_route_mask_8(&ov[0]);
    uint32_t m1 = mt_pair_route_mask_8(&ov[8]);

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        if (!((m0 >> p) & 1u)) { ov[2 * p] = 0.0f;     ov[2 * p + 1] = 0.0f; }
        if (!((m1 >> p) & 1u)) { ov[8 + 2 * p] = 0.0f; ov[8 + 2 * p + 1] = 0.0f; }
    }

    ptx_store_bf16x16(out_bf16 + bi * 16, ov);
    if (mask_out != nullptr) mask_out[bi] = static_cast<uint8_t>(m0 | (m1 << 4));

    if (ckpt_g_data != nullptr && ckpt_fmt != MT_QFMT_BF16) {
        ptx_store_quant_blk16(ckpt_g_data, ckpt_g_scales, bi, ckpt_fmt, gv);
        ptx_store_quant_blk16(ckpt_u_data, ckpt_u_scales, bi, ckpt_fmt, uv);
    }
}

// Pair-Routed 4:8 Gated FFN Backward: exact VJP through active top-2 pairs (0 grad on masked pairs),
// supporting both raw BF16 and compressed MXFP6 / MXFP8 (gate, up) checkpoints!
// Grid: (cdiv(n_blocks, 256),), Block: (256,)
extern "C" __global__ void mt_pair_glu_bwd(
    const __nv_bfloat16* __restrict__ dy_in,
    const uint8_t* __restrict__ g_data,
    const uint8_t* __restrict__ g_scales,
    const uint8_t* __restrict__ u_data,
    const uint8_t* __restrict__ u_scales,
    const uint8_t* __restrict__ mask_in,
    __nv_bfloat16* __restrict__ dg_out,
    __nv_bfloat16* __restrict__ du_out,
    int64_t n_blocks, int act_type, int ckpt_fmt
) {
    int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (bi >= n_blocks) return;

    float dv[16], gv[16], uv[16], dg[16], du[16];
    ptx_load_bf16x16(dy_in + bi * 16, dv);
    ptx_load_quant_blk16(g_data, g_scales, bi, ckpt_fmt, gv);
    ptx_load_quant_blk16(u_data, u_scales, bi, ckpt_fmt, uv);

    uint32_t m0, m1;
    if (mask_in != nullptr) {
        uint8_t mb = mask_in[bi];
        m0 = mb & 0xfu;
        m1 = (mb >> 4) & 0xfu;
    } else {
        float ov[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) ov[i] = mt_qglu_act(gv[i], act_type) * uv[i];
        m0 = mt_pair_route_mask_8(&ov[0]);
        m1 = mt_pair_route_mask_8(&ov[8]);
    }

    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float k0 = ((m0 >> p) & 1u) ? 1.0f : 0.0f;
        float k1 = ((m1 >> p) & 1u) ? 1.0f : 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            int i0 = 2 * p + j;
            int i1 = 8 + 2 * p + j;
            float a0, da0, a1, da1;
            mt_qglu_act_grad(gv[i0], act_type, a0, da0);
            mt_qglu_act_grad(gv[i1], act_type, a1, da1);
            dg[i0] = k0 * dv[i0] * uv[i0] * da0;
            du[i0] = k0 * dv[i0] * a0;
            dg[i1] = k1 * dv[i1] * uv[i1] * da1;
            du[i1] = k1 * dv[i1] * a1;
        }
    }

    ptx_store_bf16x16(dg_out + bi * 16, dg);
    ptx_store_bf16x16(du_out + bi * 16, du);
}
