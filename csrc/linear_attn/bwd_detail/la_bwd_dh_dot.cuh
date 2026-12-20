#pragma once
 // Shared SM121A fused dh_ckpt load + <S_c, dS_{c+1}> boundary gate gradient dot-product helpers
 // (both BF16/dequantized and native OCP MXFP8 SMEM paths).

#include "linear_attn/common/la_quant_tiles.cuh"

template <int MODE, int DK_MAX, int BV>
__device__ __forceinline__ void load_dh_ckpt_and_dot(
    __nv_bfloat16* s_S,
    const uint8_t* dh_dp,
    const uint8_t* dh_sp,
    const float* s_G_last,
    float* s_dG_last,
    int D_k, int D_v, int v_off, int last_r, int ckpt_mxfp8
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;

    if (!ckpt_mxfp8) {
        const __nv_bfloat16* src_bf = reinterpret_cast<const __nv_bfloat16*>(dh_dp);
        constexpr int N_V8 = BV >> 3;
        constexpr int RPW  = 32 / N_V8;
        int sub_r = lane / N_V8;
        int sub_l = lane - sub_r * N_V8;
        int vc = sub_l * 8;
        #pragma unroll 1
        for (int k_base = wid * RPW; k_base < DK_MAX; k_base += nwarps * RPW) {
            int k_r = k_base + sub_r;
            float prod = 0.0f;
            if (k_r < DK_MAX) {
                uint32_t* sp = reinterpret_cast<uint32_t*>(s_S + swz_idx<BV>(k_r, vc));
                if (k_r < D_k && v_off + vc < D_v) {
                    u32x4 pack = load_bf16_vec8(src_bf + (int64_t)k_r * D_v, v_off + vc, D_v);
                    uint32_t o0 = sp[0], o1 = sp[1], o2 = sp[2], o3 = sp[3];
                    sp[0] = pack.x0;
                    sp[1] = pack.x1;
                    sp[2] = pack.x2;
                    sp[3] = pack.x3;
                    float a0, a1, b0, b1;
                    bf16x2_to_f32x2(o0, a0, a1);
                    bf16x2_to_f32x2(pack.x0, b0, b1);
                    prod = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, prod));
                    bf16x2_to_f32x2(o1, a0, a1);
                    bf16x2_to_f32x2(pack.x1, b0, b1);
                    prod = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, prod));
                    bf16x2_to_f32x2(o2, a0, a1);
                    bf16x2_to_f32x2(pack.x2, b0, b1);
                    prod = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, prod));
                    bf16x2_to_f32x2(o3, a0, a1);
                    bf16x2_to_f32x2(pack.x3, b0, b1);
                    prod = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, prod));
                } else {
                    sp[0] = 0;
                    sp[1] = 0;
                    sp[2] = 0;
                    sp[3] = 0;
                }
            }
            prod = quad_reduce_sum(prod);
            if constexpr (N_V8 == 8) prod += __shfl_xor_sync(0xffffffffu, prod, 4);
            if (sub_l == 0 && k_r < D_k) {
                float gl = (MODE != 1) ? s_G_last[last_r] : s_G_last[k_r];
                s_dG_last[k_r] += prod * fast_ex2_f32(gl);
            }
        }
    } else {
        constexpr int N_V16 = BV >> 4;
        constexpr int RPW   = 32 / N_V16;
        int sub_r = lane / N_V16;
        int sub_l = lane - sub_r * N_V16;
        int vc = sub_l * 16;
        int d_v_pad32 = (D_v + 31) & ~31;
        int d_v_blks = d_v_pad32 >> 5;
        #pragma unroll 1
        for (int k_base = wid * RPW; k_base < DK_MAX; k_base += nwarps * RPW) {
            int k_r = k_base + sub_r;
            float prod = 0.0f;
            if (k_r < DK_MAX) {
                uint32_t* p0 = reinterpret_cast<uint32_t*>(s_S + swz_idx<BV>(k_r, vc));
                uint32_t* p1 = reinterpret_cast<uint32_t*>(s_S + swz_idx<BV>(k_r, vc + 8));
                if (k_r < D_k && v_off + vc < D_v) {
                    float sc = decode_ue8m0(dh_sp[(int64_t)k_r * d_v_blks + ((v_off + vc) >> 5)]);
                    u32x4 pack = ld_global_128_ef(dh_dp + (int64_t)k_r * d_v_pad32 + v_off + vc);
                    auto proc_u32 = [&](uint32_t w, uint32_t* dst, int idx0) {
                        float a0, a1, b0, b1;
                        uint32_t o0 = dst[idx0], o1 = dst[idx0 + 1];
                        dequant_e4m3x2_to_f32x2((uint16_t)(w & 0xffffu), sc, b0, b1);
                        dst[idx0] = f32x2_to_bf16x2(b0, b1);
                        bf16x2_to_f32x2(o0, a0, a1);
                        prod = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, prod));
                        dequant_e4m3x2_to_f32x2((uint16_t)(w >> 16), sc, b0, b1);
                        dst[idx0 + 1] = f32x2_to_bf16x2(b0, b1);
                        bf16x2_to_f32x2(o1, a0, a1);
                        prod = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, prod));
                    };
                    proc_u32(pack.x0, p0, 0);
                    proc_u32(pack.x1, p0, 2);
                    proc_u32(pack.x2, p1, 0);
                    proc_u32(pack.x3, p1, 2);
                } else {
                    p0[0]=0;
                    p0[1]=0;
                    p0[2]=0;
                    p0[3]=0;
                    p1[0]=0;
                    p1[1]=0;
                    p1[2]=0;
                    p1[3]=0;
                }
            }
            prod = pair_reduce_sum(prod);
            if constexpr (N_V16 == 4) prod += __shfl_xor_sync(0xffffffffu, prod, 2);
            if (sub_l == 0 && k_r < D_k) {
                float gl = (MODE != 1) ? s_G_last[last_r] : s_G_last[k_r];
                s_dG_last[k_r] += prod * fast_ex2_f32(gl);
            }
        }
    }
}

template <int MODE, int DK_MAX, int BV>
__device__ __forceinline__ void load_dh_ckpt_fp8_and_dot(
    uint8_t* s_S_fp8, uint8_t* s_S_sc,
    const uint8_t* dh_dp, const uint8_t* dh_sp,
    const float* s_G_last, float* s_dG_last,
    int D_k, int D_v, int v_off, int last_r
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int nwarps = blockDim.x >> 5;
    constexpr int N_V16 = BV >> 4;
    constexpr int N_V32 = BV >> 5;
    constexpr int RPW   = 32 / N_V16;
    int sub_r = lane / N_V16;
    int sub_l = lane - sub_r * N_V16;
    int vc = sub_l * 16;
    int b32 = sub_l >> 1;
    int d_v_pad32 = (D_v + 31) & ~31;
    int d_v_blks = d_v_pad32 >> 5;

    for (int k_base = wid * RPW; k_base < DK_MAX; k_base += nwarps * RPW) {
        int k_r = k_base + sub_r;
        float prod = 0.0f;
        bool in_k = (k_r < DK_MAX);
        bool valid_v = (k_r < D_k) && (v_off + vc < d_v_pad32);
        float sc_o = valid_v ? decode_ue8m0(s_S_sc[k_r * N_V32 + b32]) : 0.0f;
        uint8_t sc_nb = valid_v ? dh_sp[(int64_t)k_r * d_v_blks + ((v_off + vc) >> 5)] : 0u;
        __syncwarp();
        if (in_k) {
            if ((sub_l & 1) == 0) s_S_sc[k_r * N_V32 + b32] = sc_nb;
            u32x4* sp = reinterpret_cast<u32x4*>(s_S_fp8 + swz_fp8<BV>(k_r, vc));
            if (valid_v) {
                u32x4 old_p = *sp;
                u32x4 new_p = ld_global_128_ef(dh_dp + (int64_t)k_r * d_v_pad32 + v_off + vc);
                *sp = new_p;
                float sc_prod = sc_o * decode_ue8m0(sc_nb);
                float sub = 0.0f;
                auto dot_u32 = [&](uint32_t wo, uint32_t wn) {
                    float a0, a1, b0, b1;
                    dequant_e4m3x2_to_f32x2((uint16_t)(wo & 0xffffu), 1.0f, a0, a1);
                    dequant_e4m3x2_to_f32x2((uint16_t)(wn & 0xffffu), 1.0f, b0, b1);
                    sub = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, sub));
                    dequant_e4m3x2_to_f32x2((uint16_t)(wo >> 16), 1.0f, a0, a1);
                    dequant_e4m3x2_to_f32x2((uint16_t)(wn >> 16), 1.0f, b0, b1);
                    sub = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, sub));
                };
                dot_u32(old_p.x0, new_p.x0);
                dot_u32(old_p.x1, new_p.x1);
                dot_u32(old_p.x2, new_p.x2);
                dot_u32(old_p.x3, new_p.x3);
                prod = sub * sc_prod;
            } else {
                *sp = {0, 0, 0, 0};
            }
        }
        prod = pair_reduce_sum(prod);
        if constexpr (N_V16 == 4) prod += __shfl_xor_sync(0xffffffffu, prod, 2);
        if (sub_l == 0 && k_r < D_k) {
            float gl = (MODE != 1) ? s_G_last[last_r] : s_G_last[k_r];
            s_dG_last[k_r] += prod * fast_ex2_f32(gl);
        }
    }
}
