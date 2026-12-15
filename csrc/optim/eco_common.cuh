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

// Quantizes wt[16] with 2-level scaling + Block-Scale Hysteresis + optional SR,
// stores master (q_data, q_scale) AND shadow compute weight w_bf16 (256-bit STG),
// and writes exact dequantized wh[16] for Lyapunov ECO.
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
    uint32_t rng_seed
) {
    uint32_t eb = static_cast<uint32_t>(blk * 16);
    if (master_mode == MT_MASTER_BF16 || q_data == nullptr) {
        float qv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            qv[i] = use_sr ? ptx_sr_bf16_f32(wt[i], ptx_hash_rng_u32(rng_seed, eb + i, static_cast<uint32_t>(i))) : wt[i];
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
            sc_u8 = old_s_u8; sc_f = old_s; inv_s = ptx_rcp_f32(old_s);
        }
        q_scale[blk] = sc_u8;
        uint16_t h[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x0 = wt[2 * i] * inv_s;
            float x1 = wt[2 * i + 1] * inv_s;
            float s0 = use_sr ? ptx_sr_e4m3_f32(x0, ptx_hash_rng_u32(rng_seed, eb + 2 * i,     static_cast<uint32_t>(2 * i)))     : x0;
            float s1 = use_sr ? ptx_sr_e4m3_f32(x1, ptx_hash_rng_u32(rng_seed, eb + 2 * i + 1, static_cast<uint32_t>(2 * i + 1))) : x1;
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

    // 2-level scaled UE4M3 for FP6 (max=7.5) & FP4 (max=6.0)
    float fmt_max = (master_mode == MT_MASTER_FP6) ? 7.5f : 6.0f;
    float denom = use_hyst ? (fmt_max * 0.92f) : fmt_max;
    float local_s = 0.0f, local_inv = 0.0f;
    uint8_t sc_u8 = ptx_encode_ue4m3_full((amax * inv_tensor_scale) * ptx_rcp_f32(denom), local_s, local_inv);
    float sc_f = local_s * tensor_scale;
    float inv_s = local_inv * inv_tensor_scale;
    if (use_hyst && old_s_u8 != 0u && amax <= old_s * fmt_max * 1.05f && amax >= old_s * fmt_max * 0.55f) {
        sc_u8 = old_s_u8; sc_f = old_s; inv_s = ptx_rcp_f32(old_s);
    }
    q_scale[blk] = sc_u8;

    if (master_mode == MT_MASTER_FP6) {
        float sv[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float x = wt[i] * inv_s;
            sv[i] = use_sr ? ptx_sr_e2m3_f32(x, ptx_hash_rng_u32(rng_seed, eb + i, static_cast<uint32_t>(i))) : x;
        }
        eco_encode_fp6_blk16(q_data + blk * 12, sv, sc_f, wh);
    } else {
        uint64_t pk = 0ULL;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float x0 = wt[2 * i] * inv_s;
            float x1 = wt[2 * i + 1] * inv_s;
            float s0 = use_sr ? ptx_sr_e2m1_f32(x0, ptx_hash_rng_u32(rng_seed, eb + 2 * i,     static_cast<uint32_t>(2 * i)))     : x0;
            float s1 = use_sr ? ptx_sr_e2m1_f32(x1, ptx_hash_rng_u32(rng_seed, eb + 2 * i + 1, static_cast<uint32_t>(2 * i + 1))) : x1;
            uint8_t byte_v = quant_f32x2_to_e2m1x2(s0, s1);
            ptx_dequant_e2m1x2(byte_v, sc_f, wh[2 * i], wh[2 * i + 1]);
            pk |= (static_cast<uint64_t>(byte_v) << (8 * i));
        }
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
    int mom_mode, uint8_t* m_data, uint8_t* m_scale, int64_t blk, const float m[16], uint32_t rng_seed
) {
    if (mom_mode == MT_MOM_BF16) {
        ptx_store_bf16x16(reinterpret_cast<__nv_bfloat16*>(m_data) + blk * 16, m);
        return;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(m[i]));
    uint32_t eb = static_cast<uint32_t>(blk * 16);

    if (mom_mode == MT_MOM_MXFP8) {
        float inv_s = 0.0f;
        m_scale[blk] = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_s);
        uint16_t h[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) h[i] = quant_f32x2_to_e4m3x2(m[2 * i] * inv_s, m[2 * i + 1] * inv_s);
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
            sv[i] = ptx_sr_e2m3_f32(m[i] * inv_s, ptx_hash_rng_u32(rng_seed, eb + i, 101u + i));
        eco_encode_fp6_blk16(m_data + blk * 12, sv, 0.0f, nullptr);
    } else {
        float inv_s = 0.0f;
        m_scale[blk] = encode_ue8m0_rp(amax * (1.0f / 6.0f), inv_s);
        uint64_t pk = 0ULL;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = ptx_sr_e2m1_f32(m[2 * i]     * inv_s, ptx_hash_rng_u32(rng_seed, eb + 2 * i,     201u + 2 * i));
            float b = ptx_sr_e2m1_f32(m[2 * i + 1] * inv_s, ptx_hash_rng_u32(rng_seed, eb + 2 * i + 1, 202u + 2 * i));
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
    int mom_mode, int use_sr, int use_hyst, uint32_t rng_seed, uint32_t mom_rng_seed,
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
            old_s_u8, old_s, tensor_scale, inv_tensor_scale, use_sr, use_hyst, rng_seed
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
                wt[i] = 0.0f; wh[i] = 0.0f;
            }
        }
    } else {
        load_master_blk16(MASTER_MODE, nullptr, q_data, q_scale, blk, tensor_scale, wt, old_s_u8, old_s);
        #pragma unroll
        for (int i = 0; i < 16; ++i) wt[i] = (i < cnt) ? (wd_factor * wt[i] - lr * step_u[i]) : 0.0f;
        quant_store_master_blk16(
            MASTER_MODE, nullptr, q_data, q_scale, blk, wt, wh,
            old_s_u8, old_s, tensor_scale, inv_tensor_scale, use_sr, use_hyst, rng_seed
        );
        #pragma unroll
        for (int i = 0; i < 16; ++i) { if (i < cnt) w_bf16[base + i] = __float2bfloat16(wh[i]); }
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
        store_mom_blk16(mom_mode, m_data, m_scale, blk, m, mom_rng_seed);
    }
}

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
