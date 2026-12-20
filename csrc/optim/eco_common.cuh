#pragma once
 // Shared SM121A block-16 master-weight (BF16/FP8/FP6/FP4), momentum (MXFP8/6/4/BF16),
 // and Lyapunov ECO error-feedback primitives for csrc/optim/*.cu (0 register spills).

#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

 // Master weight format IDs (compatible with modeltape.optim.base.MASTER_MODE_MAP + fp6=3)
#define MT_MASTER_BF16 0
#define MT_MASTER_FP8  1
#define MT_MASTER_FP4  2
#define MT_MASTER_FP6  3

 // Momentum format IDs
#define MT_MOM_NONE    0
#define MT_MOM_MXFP8   1
#define MT_MOM_MXFP6   2
#define MT_MOM_MXFP4   3
#define MT_MOM_BF16    4

__device__ __forceinline__ float cautious_phi_f32(float u, float g) {
    return (u * g > 0.0f) ? 1.0f : 0.25f;
}

__device__ __forceinline__ void eco_decode_fp8_blk16(const uint8_t* ptr16, float sc, float out[16]) {
    u32x4 pk = ld_global_128_ef(ptr16);
    dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(pk.x0 & 0xffffu), sc, out[0],  out[1]);
    dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(pk.x0 >> 16),     sc, out[2],  out[3]);
    dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(pk.x1 & 0xffffu), sc, out[4],  out[5]);
    dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(pk.x1 >> 16),     sc, out[6],  out[7]);
    dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(pk.x2 & 0xffffu), sc, out[8],  out[9]);
    dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(pk.x2 >> 16),     sc, out[10], out[11]);
    dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(pk.x3 & 0xffffu), sc, out[12], out[13]);
    dequant_e4m3x2_to_f32x2(static_cast<uint16_t>(pk.x3 >> 16),     sc, out[14], out[15]);
}

__device__ __forceinline__ void eco_decode_fp6_blk16(const uint8_t* ptr12, float sc, float out[16]) {
    const uint32_t* p = reinterpret_cast<const uint32_t*>(ptr12);
    uint32_t w0 = p[0], w1 = p[1], w2 = p[2];
    uint32_t p24[4] = {
        w0 & 0x00ffffffu,
        (w0 >> 24) | ((w1 & 0x0000ffffu) << 8),
        (w1 >> 16) | ((w2 & 0x000000ffu) << 16),
        w2 >> 8,
    };
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint16_t h0 = static_cast<uint16_t>((p24[g] & 0x3fu) | (((p24[g] >> 6) & 0x3fu) << 8));
        uint16_t h1 = static_cast<uint16_t>(((p24[g] >> 12) & 0x3fu) | (((p24[g] >> 18) & 0x3fu) << 8));
        ptx_dequant_e2m3x2(h0, sc, out[4 * g + 0], out[4 * g + 1]);
        ptx_dequant_e2m3x2(h1, sc, out[4 * g + 2], out[4 * g + 3]);
    }
}

__device__ __forceinline__ void eco_decode_fp4_blk16(const uint8_t* ptr8, float sc, float out[16]) {
    uint64_t pk = *reinterpret_cast<const uint64_t*>(ptr8);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        ptx_dequant_e2m1x2(static_cast<uint8_t>(pk >> (8 * i)), sc, out[2 * i], out[2 * i + 1]);
    }
}

__device__ __forceinline__ void eco_encode_fp6_blk16(
    uint8_t* ptr12, const float sv[16], float sc_f, float* wh_opt
) {
    uint32_t p24[4];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        uint16_t h0 = ptx_quant_f32x2_to_e2m3x2(sv[4 * g + 0], sv[4 * g + 1]);
        uint16_t h1 = ptx_quant_f32x2_to_e2m3x2(sv[4 * g + 2], sv[4 * g + 3]);
        if (wh_opt != nullptr) {
            ptx_dequant_e2m3x2(h0, sc_f, wh_opt[4 * g + 0], wh_opt[4 * g + 1]);
            ptx_dequant_e2m3x2(h1, sc_f, wh_opt[4 * g + 2], wh_opt[4 * g + 3]);
        }
        p24[g] = (h0 & 0x3fu) | (((h0 >> 8) & 0x3fu) << 6) | ((h1 & 0x3fu) << 12) | (((h1 >> 8) & 0x3fu) << 18);
    }
    uint32_t* p = reinterpret_cast<uint32_t*>(ptr12);
    p[0] = p24[0] | (p24[1] << 24);
    p[1] = (p24[1] >> 8) | (p24[2] << 16);
    p[2] = (p24[2] >> 16) | (p24[3] << 8);
}

__device__ __forceinline__ void load_master_blk16(
    int master_mode,
    const __nv_bfloat16* w_bf16,
    const uint8_t* q_data,
    const uint8_t* q_scale,
    int64_t blk,
    float tensor_scale,
    float w[16],
    uint8_t& old_s_u8,
    float& old_s
) {
    if (master_mode == MT_MASTER_BF16 || q_data == nullptr) {
        ptx_load_bf16x16(w_bf16 + blk * 16, w);
        old_s_u8 = 0;
        old_s = 1.0f;
        return;
    }
    old_s_u8 = q_scale[blk];
    if (master_mode == MT_MASTER_FP8) {
        old_s = decode_ue8m0(old_s_u8);
        eco_decode_fp8_blk16(q_data + blk * 16, old_s, w);
    } else if (master_mode == MT_MASTER_FP6) {
        old_s = ptx_decode_ue4m3(old_s_u8) * tensor_scale;
        eco_decode_fp6_blk16(q_data + blk * 12, old_s, w);
    } else {
        old_s = ptx_decode_ue4m3(old_s_u8) * tensor_scale;
        eco_decode_fp4_blk16(q_data + blk * 8, old_s, w);
    }
}

 // Quantizes wt[16] with 2-level scaling + Block-Scale Hysteresis + optional no-clip Weyl SR
 // (or Akyol-Rose Thm. 1 optimal block scale when RTN), stores master (q_data, q_scale) AND shadow
 // compute weight w_bf16 (256-bit STG), and writes exact dequantized wh[16] for Lyapunov ECO.
__device__ __forceinline__ void quant_store_master_blk16(
    int master_mode,
    __nv_bfloat16* w_bf16,
    uint8_t* q_data,
    uint8_t* q_scale,
    int64_t blk,
    const float wt[16],
    float wh[16],
    uint8_t old_s_u8,
    float old_s,
    float tensor_scale,
    float inv_tensor_scale,
    int use_sr,
    int use_hyst,
    uint32_t coord_seed,
    uint32_t step_t = 0u
) {
    uint32_t b32 = static_cast<uint32_t>(blk);
    uint32_t r_blk = use_sr ? (ptx_hash_rng_u32(coord_seed, b32, 0x9e3779b1u) + step_t * 0x9e3779b9u) : 0u;
    if (master_mode == MT_MASTER_BF16 || q_data == nullptr) {
        float qv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            qv[i] = use_sr
                ? ptx_sr_bf16_f32(wt[i], r_blk + static_cast<uint32_t>(i) * 0x6c8e9cf5u)
                : wt[i];
        }
        u32x8 pk = ptx_pack_bf16x16(qv);
        ptx_unpack_bf16x16(pk, wh);
        st_global_256_safe(w_bf16 + blk * 16, pk);
        return;
    }

    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(wt[i]));

    if (master_mode == MT_MASTER_FP8) {
        float inv_s = 0.0f;
        uint8_t sc_u8 = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_s);
        float sc_f = decode_ue8m0(sc_u8);
        if (use_hyst && old_s_u8 != 0u && amax <= old_s * 448.0f && amax >= old_s * 224.0f) {
            sc_u8 = old_s_u8;
            sc_f = old_s;
            inv_s = ptx_rcp_f32(old_s);
        }
        q_scale[blk] = sc_u8;
        uint16_t h[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x0 = wt[2 * i] * inv_s;
            float x1 = wt[2 * i + 1] * inv_s;
            float s0 = use_sr ? ptx_sr_e4m3_f32(x0, r_blk + static_cast<uint32_t>(2 * i)     * 0x6c8e9cf5u) : x0;
            float s1 = use_sr ? ptx_sr_e4m3_f32(x1, r_blk + static_cast<uint32_t>(2 * i + 1) * 0x6c8e9cf5u) : x1;
            h[i] = quant_f32x2_to_e4m3x2(s0, s1);
            dequant_e4m3x2_to_f32x2(h[i], sc_f, wh[2 * i], wh[2 * i + 1]);
        }
        u32x4 pk;
        pk.x0 = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
        pk.x1 = static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16);
        pk.x2 = static_cast<uint32_t>(h[4]) | (static_cast<uint32_t>(h[5]) << 16);
        pk.x3 = static_cast<uint32_t>(h[6]) | (static_cast<uint32_t>(h[7]) << 16);
        st_global_128_ef(q_data + blk * 16, pk);
        if (w_bf16 != nullptr) ptx_store_bf16x16(w_bf16 + blk * 16, wh);
        return;
    }

     // 2-level scaled UE4M3 for FP6 (max=7.5) & FP4 (max=6.0).
     // Iterative master weights use balanced UE4M3 rounding (not ceil) to prevent an upward
     // scale-inflation ratchet when SR rounds the block max up to 6*s on consecutive steps.
    float fmt_max = (master_mode == MT_MASTER_FP6) ? 7.5f : 6.0f;
    float inv_denom = (master_mode == MT_MASTER_FP6)
        ? (use_hyst ? (1.0f / (7.5f * 0.92f)) : (1.0f / 7.5f))
        : (use_hyst ? (1.0f / (6.0f * 0.92f)) : (1.0f / 6.0f));
    float local_s = 0.0f, local_inv = 0.0f;
    uint8_t sc_u8 = ptx_encode_ue4m3_full((amax * inv_tensor_scale) * inv_denom, local_s, local_inv);
    float sc_f = local_s * tensor_scale;
    float inv_s = local_inv * inv_tensor_scale;
    bool kept_hyst = false;
    if (use_hyst && old_s_u8 != 0u && amax <= old_s * fmt_max * 1.05f && amax >= old_s * fmt_max * 0.55f) {
        sc_u8 = old_s_u8;
        sc_f = old_s;
        inv_s = ptx_rcp_f32(old_s);
        kept_hyst = true;
    }

    if (master_mode == MT_MASTER_FP6) {
        q_scale[blk] = sc_u8;
        float sv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float x = wt[i] * inv_s;
            sv[i] = use_sr ? ptx_sr_e2m3_f32(x, r_blk + static_cast<uint32_t>(i) * 0x6c8e9cf5u) : x;
        }
        eco_encode_fp6_blk16(q_data + blk * 12, sv, sc_f, wh);
    } else {
        uint64_t pk = 0ULL;
        float qq = 0.0f, qd = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x0 = wt[2 * i] * inv_s;
            float x1 = wt[2 * i + 1] * inv_s;
            float s0 = use_sr ? ptx_sr_e2m1_f32(x0, r_blk + static_cast<uint32_t>(2 * i)     * 0x6c8e9cf5u) : x0;
            float s1 = use_sr ? ptx_sr_e2m1_f32(x1, r_blk + static_cast<uint32_t>(2 * i + 1) * 0x6c8e9cf5u) : x1;
            uint8_t byte_v = quant_f32x2_to_e2m1x2(s0, s1);
            if (!use_sr && !kept_hyst) {
                float d0, d1;
                ptx_dequant_e2m1x2(byte_v, 1.0f, d0, d1);
                qq = __fmaf_rn(x0, x0, __fmaf_rn(x1, x1, qq));
                qd = __fmaf_rn(x0, d0, __fmaf_rn(x1, d1, qd));
            } else {
                ptx_dequant_e2m1x2(byte_v, sc_f, wh[2 * i], wh[2 * i + 1]);
            }
            pk |= (static_cast<uint64_t>(byte_v) << (8 * i));
        }
        if (!use_sr && !kept_hyst) {
            if (local_s > 0.0f && qd > 0.0f) {
                float ar_local_s, ar_local_inv;
                sc_u8 = ptx_encode_ue4m3_full(local_s * (qq * ptx_rcp_f32(qd)), ar_local_s, ar_local_inv);
                sc_f = ar_local_s * tensor_scale;
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                ptx_dequant_e2m1x2(static_cast<uint8_t>(pk >> (8 * i)), sc_f, wh[2 * i], wh[2 * i + 1]);
            }
        }
        q_scale[blk] = sc_u8;
        *reinterpret_cast<uint64_t*>(q_data + blk * 8) = pk;
    }
    if (w_bf16 != nullptr) ptx_store_bf16x16(w_bf16 + blk * 16, wh);
}

 // Unified 8-bit/6-bit/4-bit/BF16 Block-Scaled Momentum Load & Store (UE8M0 full FP32 exponent range).
__device__ __forceinline__ void load_mom_blk16(
    int mom_mode, const uint8_t* m_data, const uint8_t* m_scale, int64_t blk, float m[16]
) {
    if (mom_mode == MT_MOM_BF16) {
        ptx_load_bf16x16(reinterpret_cast<const __nv_bfloat16*>(m_data) + blk * 16, m);
        return;
    }
    float sc = decode_ue8m0(m_scale[blk]);
    if (mom_mode == MT_MOM_MXFP8)      eco_decode_fp8_blk16(m_data + blk * 16, sc, m);
    else if (mom_mode == MT_MOM_MXFP6) eco_decode_fp6_blk16(m_data + blk * 12, sc, m);
    else                               eco_decode_fp4_blk16(m_data + blk * 8,  sc, m);
}

__device__ __forceinline__ void store_mom_blk16(
    int mom_mode, uint8_t* m_data, uint8_t* m_scale, int64_t blk, const float m[16],
    uint32_t coord_seed, uint32_t step_t = 0u
) {
    if (mom_mode == MT_MOM_BF16) {
        ptx_store_bf16x16(reinterpret_cast<__nv_bfloat16*>(m_data) + blk * 16, m);
        return;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(m[i]));
    uint32_t r_blk = ptx_hash_rng_u32(coord_seed, static_cast<uint32_t>(blk), 501u) + step_t * 0x9e3779b9u;

    if (mom_mode == MT_MOM_MXFP8) {
         // Branchless exact 20-bit R2 Kronecker Weyl SR into MXFP8 momentum (eliminates RTN deadzone stalling).
        float inv_s = 0.0f;
        m_scale[blk] = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_s);
        uint16_t h[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float s0 = ptx_sr_e4m3_f32(m[2 * i]     * inv_s, r_blk + static_cast<uint32_t>(2 * i)     * 0x6c8e9cf5u);
            float s1 = ptx_sr_e4m3_f32(m[2 * i + 1] * inv_s, r_blk + static_cast<uint32_t>(2 * i + 1) * 0x6c8e9cf5u);
            h[i] = quant_f32x2_to_e4m3x2(s0, s1);
        }
        u32x4 pk;
        pk.x0 = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
        pk.x1 = static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16);
        pk.x2 = static_cast<uint32_t>(h[4]) | (static_cast<uint32_t>(h[5]) << 16);
        pk.x3 = static_cast<uint32_t>(h[6]) | (static_cast<uint32_t>(h[7]) << 16);
        st_global_128_ef(m_data + blk * 16, pk);
    } else if (mom_mode == MT_MOM_MXFP6) {
        float inv_s = 0.0f;
        m_scale[blk] = encode_ue8m0_rp(amax * (1.0f / 7.5f), inv_s);
        float sv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i)
            sv[i] = ptx_sr_e2m3_f32(m[i] * inv_s, r_blk + static_cast<uint32_t>(i) * 0x6c8e9cf5u);
        eco_encode_fp6_blk16(m_data + blk * 12, sv, 0.0f, nullptr);
    } else {
        float inv_s = 0.0f;
        m_scale[blk] = encode_ue8m0_rp(amax * (1.0f / 6.0f), inv_s);
        uint64_t pk = 0ULL;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = ptx_sr_e2m1_f32(m[2 * i]     * inv_s, r_blk + static_cast<uint32_t>(2 * i)     * 0x6c8e9cf5u);
            float b = ptx_sr_e2m1_f32(m[2 * i + 1] * inv_s, r_blk + static_cast<uint32_t>(2 * i + 1) * 0x6c8e9cf5u);
            pk |= (static_cast<uint64_t>(quant_f32x2_to_e2m1x2(a, b)) << (8 * i));
        }
        *reinterpret_cast<uint64_t*>(m_data + blk * 8) = pk;
    }
}

 // Shared master weight step + exact Lyapunov ECO error-feedback injection into momentum.
template <int MASTER_MODE>
__device__ __forceinline__ void eco_update_master_and_mom_blk16(
    __nv_bfloat16* w_bf16, uint8_t* m_data, uint8_t* m_scale, uint8_t* q_data, uint8_t* q_scale,
    int64_t blk, int64_t base, bool full, int cnt,
    float wd_factor, float lr, float eco_alpha, float eco_gain,
    float tensor_scale, float inv_tensor_scale,
    int mom_mode, int use_sr, int use_hyst, uint32_t coord_seed, uint32_t mom_coord_seed, uint32_t step_t,
    const float step_u[16], float m[16]
) {
    float wt[16], wh[16];
    uint8_t old_s_u8 = 0;
    float old_s = 1.0f;
    if (full) {
        load_master_blk16(MASTER_MODE, w_bf16, q_data, q_scale, blk, tensor_scale, wt, old_s_u8, old_s);
        #pragma unroll
        for (int i = 0; i < 16; ++i) wt[i] = wd_factor * wt[i] - lr * step_u[i];
        quant_store_master_blk16(
            MASTER_MODE, w_bf16, q_data, q_scale, blk, wt, wh,
            old_s_u8, old_s, tensor_scale, inv_tensor_scale, use_sr, use_hyst, coord_seed, step_t
        );
    } else if constexpr (MASTER_MODE == MT_MASTER_BF16) {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < cnt) {
                wt[i] = wd_factor * __bfloat162float(w_bf16[base + i]) - lr * step_u[i];
                __nv_bfloat16 bf = __float2bfloat16(wt[i]);
                wh[i] = __bfloat162float(bf);
                w_bf16[base + i] = bf;
            } else {
                wt[i] = 0.0f;
                wh[i] = 0.0f;
            }
        }
    } else {
        load_master_blk16(MASTER_MODE, nullptr, q_data, q_scale, blk, tensor_scale, wt, old_s_u8, old_s);
        #pragma unroll
        for (int i = 0; i < 16; ++i) wt[i] = (i < cnt) ? (wd_factor * wt[i] - lr * step_u[i]) : 0.0f;
        quant_store_master_blk16(
            MASTER_MODE, nullptr, q_data, q_scale, blk, wt, wh,
            old_s_u8, old_s, tensor_scale, inv_tensor_scale, use_sr, use_hyst, coord_seed, step_t
        );
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            if (i < cnt) w_bf16[base + i] = __float2bfloat16(wh[i]);
        }
    }

    if (mom_mode != MT_MOM_NONE) {
        if (eco_alpha > 0.0f) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if (full || i < cnt) {
                    float corr = fminf(fmaxf(eco_gain * (wt[i] - wh[i]), -2.0f), 2.0f);
                    m[i] -= corr;
                }
            }
        }
        store_mom_blk16(mom_mode, m_data, m_scale, blk, m, mom_coord_seed, step_t);
    }
}

 // Block-16 4-Bit Log-Domain Variance (BL4-SR, 0.5625 B/p): exact E[Q(V)] == V (top 23 bits for Weyl SR).
__device__ __forceinline__ uint32_t bl4_encode_v_sr(float v, float l_lo_base, uint32_t rng) {
    float vc = fmaxf(v, 1e-24f);
    float lsv = 0.5f * ptx_lg2_noftz_f32(vc);
    float pos = fminf(fmaxf((lsv - l_lo_base) * 2.5f, 0.0f), 15.0f);
    float clo = fminf(floorf(pos), 14.0f);
    float vlo = ptx_ex2_noftz_f32(__fmaf_rn(clo, 0.8f, 2.0f * l_lo_base));
    float prob = fminf(fmaxf((vc * ptx_rcp_f32(vlo) - 1.0f) * 1.3493435f, 0.0f), 1.0f);
    float u01 = __uint_as_float((rng >> 9) | 0x3f800000u) - 1.0f;
    float code_f = (u01 < prob) ? (clo + 1.0f) : clo;
    if (pos >= 15.0f) code_f = 15.0f;
    if (pos <= 0.0f)  code_f = 0.0f;
    return static_cast<uint32_t>(__float2uint_rn(code_f));
}

__device__ __forceinline__ float bl4_decode_v(uint32_t code, float base2, uint8_t s_u8) {
    if (s_u8 == 0u) return 0.0f;
    return ptx_ex2_noftz_f32(__fmaf_rn(static_cast<float>(code), 0.8f, base2));
}
