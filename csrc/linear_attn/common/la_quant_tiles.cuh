#pragma once
 // Shared SM121A BF16 vec8 I/O, MXFP8/NVFP4 SMEM tile quantization, and state checkpoint I/O.

#include "linear_attn/common/la_types.cuh"

template <int COLS>
__device__ __forceinline__ uint8_t quant_smem_bf16_row32_to_e4m3(
    const __nv_bfloat16* s_src, int r, int c, int valid_cols, u32x4& out0, u32x4& out1
) {
    uint32_t w0[4] = {0, 0, 0, 0};
    uint32_t w1[4] = {0, 0, 0, 0};
    uint32_t w2[4] = {0, 0, 0, 0};
    uint32_t w3[4] = {0, 0, 0, 0};
    if (c < valid_cols) {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s_src + swz_idx<COLS>(r, c));
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s_src + swz_idx<COLS>(r, c + 8));
        w0[0] = p0[0];
        w0[1] = p0[1];
        w0[2] = p0[2];
        w0[3] = p0[3];
        w1[0] = p1[0];
        w1[1] = p1[1];
        w1[2] = p1[2];
        w1[3] = p1[3];
    }
    if (c + 16 < valid_cols) {
        const uint32_t* p2 = reinterpret_cast<const uint32_t*>(s_src + swz_idx<COLS>(r, c + 16));
        const uint32_t* p3 = reinterpret_cast<const uint32_t*>(s_src + swz_idx<COLS>(r, c + 24));
        w2[0] = p2[0];
        w2[1] = p2[1];
        w2[2] = p2[2];
        w2[3] = p2[3];
        w3[0] = p3[0];
        w3[1] = p3[1];
        w3[2] = p3[2];
        w3[3] = p3[3];
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        float a, b;
        bf16x2_to_f32x2(w0[i], a, b);
        amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(w1[i], a, b);
        amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(w2[i], a, b);
        amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(w3[i], a, b);
        amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b)));
    }
    float inv_sf;
    uint8_t sc = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
    auto pack4 = [&](const uint32_t wa[4], const uint32_t wb[4]) -> u32x4 {
        u32x4 pk;
        float a, b, c_, d_;
        bf16x2_to_f32x2(wa[0], a, b);
        bf16x2_to_f32x2(wa[1], c_, d_);
        pk.x0 = (uint32_t)quant_f32x2_to_e4m3x2(a*inv_sf, b*inv_sf) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*inv_sf, d_*inv_sf) << 16);
        bf16x2_to_f32x2(wa[2], a, b);
        bf16x2_to_f32x2(wa[3], c_, d_);
        pk.x1 = (uint32_t)quant_f32x2_to_e4m3x2(a*inv_sf, b*inv_sf) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*inv_sf, d_*inv_sf) << 16);
        bf16x2_to_f32x2(wb[0], a, b);
        bf16x2_to_f32x2(wb[1], c_, d_);
        pk.x2 = (uint32_t)quant_f32x2_to_e4m3x2(a*inv_sf, b*inv_sf) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*inv_sf, d_*inv_sf) << 16);
        bf16x2_to_f32x2(wb[2], a, b);
        bf16x2_to_f32x2(wb[3], c_, d_);
        pk.x3 = (uint32_t)quant_f32x2_to_e4m3x2(a*inv_sf, b*inv_sf) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*inv_sf, d_*inv_sf) << 16);
        return pk;
    };
    out0 = pack4(w0, w1);
    out1 = pack4(w2, w3);
    return sc;
}

template <int COLS>
__device__ __forceinline__ void dequant_e4m3_16_to_smem(
    const u32x4& pack, float sc, __nv_bfloat16* s_dst, int r, int c
) {
    uint32_t* p0 = reinterpret_cast<uint32_t*>(s_dst + swz_idx<COLS>(r, c));
    uint32_t* p1 = reinterpret_cast<uint32_t*>(s_dst + swz_idx<COLS>(r, c + 8));
    float a, b;
    dequant_e4m3x2_to_f32x2((uint16_t)(pack.x0 & 0xffffu), sc, a, b);
    p0[0] = f32x2_to_bf16x2(a, b);
    dequant_e4m3x2_to_f32x2((uint16_t)(pack.x0 >> 16),     sc, a, b);
    p0[1] = f32x2_to_bf16x2(a, b);
    dequant_e4m3x2_to_f32x2((uint16_t)(pack.x1 & 0xffffu), sc, a, b);
    p0[2] = f32x2_to_bf16x2(a, b);
    dequant_e4m3x2_to_f32x2((uint16_t)(pack.x1 >> 16),     sc, a, b);
    p0[3] = f32x2_to_bf16x2(a, b);
    dequant_e4m3x2_to_f32x2((uint16_t)(pack.x2 & 0xffffu), sc, a, b);
    p1[0] = f32x2_to_bf16x2(a, b);
    dequant_e4m3x2_to_f32x2((uint16_t)(pack.x2 >> 16),     sc, a, b);
    p1[1] = f32x2_to_bf16x2(a, b);
    dequant_e4m3x2_to_f32x2((uint16_t)(pack.x3 & 0xffffu), sc, a, b);
    p1[2] = f32x2_to_bf16x2(a, b);
    dequant_e4m3x2_to_f32x2((uint16_t)(pack.x3 >> 16),     sc, a, b);
    p1[3] = f32x2_to_bf16x2(a, b);
}

template <int ROWS, int COLS>
__device__ __forceinline__ void quant_bf16_smem_to_fp8(
    const __nv_bfloat16* s_src, uint8_t* s_dst_fp8, uint8_t* s_dst_sc, int valid_cols
) {
    int tid = threadIdx.x;
    constexpr int N_BLK32 = COLS >> 5;
    constexpr int TOTAL = ROWS * N_BLK32;
    for (int idx = tid; idx < TOTAL; idx += blockDim.x) {
        int r = idx / N_BLK32;
        int b = idx - r * N_BLK32;
        int c = b * 32;
        u32x4 pk0, pk1;
        uint8_t sc = quant_smem_bf16_row32_to_e4m3<COLS>(s_src, r, c, valid_cols, pk0, pk1);
        s_dst_sc[r * N_BLK32 + b] = sc;
        *reinterpret_cast<u32x4*>(s_dst_fp8 + swz_fp8<COLS>(r, c))      = pk0;
        *reinterpret_cast<u32x4*>(s_dst_fp8 + swz_fp8<COLS>(r, c + 16)) = pk1;
    }
}

template <int ROWS, int COLS>
__device__ __forceinline__ void quant_bf16_smem_to_nvfp4(
    const __nv_bfloat16* s_src, uint8_t* s_dst_fp4, uint8_t* s_dst_sc, int valid_cols
) {
    int tid = threadIdx.x;
    constexpr int N_BLK16 = COLS >> 4;
    constexpr int TOTAL = ROWS * N_BLK16;
    constexpr int COLS_B = COLS >> 1;
    for (int idx = tid; idx < TOTAL; idx += blockDim.x) {
        int r = idx / N_BLK16;
        int b = idx - r * N_BLK16;
        int c = b * 16;
        uint32_t w0[4] = {0,0,0,0}, w1[4] = {0,0,0,0};
        if (c < valid_cols) {
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s_src + swz_idx<COLS>(r, c));
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s_src + swz_idx<COLS>(r, c + 8));
            w0[0] = p0[0];
            w0[1] = p0[1];
            w0[2] = p0[2];
            w0[3] = p0[3];
            w1[0] = p1[0];
            w1[1] = p1[1];
            w1[2] = p1[2];
            w1[3] = p1[3];
        }
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a, b_;
            bf16x2_to_f32x2(w0[i], a, b_);
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b_)));
            bf16x2_to_f32x2(w1[i], a, b_);
            amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b_)));
        }
        float inv_sf;
        uint8_t sc = encode_ue4m3(amax * (1.0f / 6.0f), inv_sf);
        s_dst_sc[r * N_BLK16 + b] = sc;
        auto pack8 = [&](const uint32_t wa[4]) -> uint32_t {
            float a, b_;
            bf16x2_to_f32x2(wa[0], a, b_);
            uint32_t q0 = quant_f32x2_to_e2m1x2(a*inv_sf, b_*inv_sf);
            bf16x2_to_f32x2(wa[1], a, b_);
            uint32_t q1 = quant_f32x2_to_e2m1x2(a*inv_sf, b_*inv_sf);
            bf16x2_to_f32x2(wa[2], a, b_);
            uint32_t q2 = quant_f32x2_to_e2m1x2(a*inv_sf, b_*inv_sf);
            bf16x2_to_f32x2(wa[3], a, b_);
            uint32_t q3 = quant_f32x2_to_e2m1x2(a*inv_sf, b_*inv_sf);
            return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        };
        uint2 out8 = make_uint2(pack8(w0), pack8(w1));
        *reinterpret_cast<uint2*>(s_dst_fp4 + swz_fp8<COLS_B>(r, b * 8)) = out8;
    }
}

 // Safe 8-BF16 load/store helpers (128-bit fast path + ultra-lean #pragma unroll 1 tail)
__device__ __forceinline__ u32x4 load_bf16_vec8(const __nv_bfloat16* row_ptr, int c, int D) {
    if (((D & 7) == 0) && (((uintptr_t)row_ptr & 15u) == 0u)) {
        return ld_global_128_ef(row_ptr + c);
    }
    u32x4 r = {0, 0, 0, 0};
    #pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        int ci = c + i * 2;
        uint32_t lo = (ci     < D) ? (uint32_t)__bfloat16_as_ushort(row_ptr[ci    ]) : 0u;
        uint32_t hi = (ci + 1 < D) ? (uint32_t)__bfloat16_as_ushort(row_ptr[ci + 1]) : 0u;
        uint32_t pk = lo | (hi << 16);
        if (i == 0) r.x0 = pk;
        else if (i == 1) r.x1 = pk;
        else if (i == 2) r.x2 = pk;
        else r.x3 = pk;
    }
    return r;
}

__device__ __forceinline__ void load_bf16_vec8_to_smem(
    __nv_bfloat16* dst_smem, const __nv_bfloat16* row_ptr, int c, int D
) {
    if (((D & 7) == 0) && (((uintptr_t)row_ptr & 15u) == 0u)) {
        u32x4 pack = ld_global_128_ef(row_ptr + c);
        uint32_t* dp = reinterpret_cast<uint32_t*>(dst_smem);
        dp[0] = pack.x0;
        dp[1] = pack.x1;
        dp[2] = pack.x2;
        dp[3] = pack.x3;
    } else {
        #pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            dst_smem[i] = (c + i < D) ? row_ptr[c + i] : __float2bfloat16(0.0f);
        }
    }
}

__device__ __forceinline__ void store_bf16_vec8_from_smem(
    __nv_bfloat16* row_ptr, int c, int D, const __nv_bfloat16* src_smem
) {
    if (((D & 7) == 0) && (((uintptr_t)row_ptr & 15u) == 0u)) {
        const uint32_t* sp = reinterpret_cast<const uint32_t*>(src_smem);
        u32x4 pack = {sp[0], sp[1], sp[2], sp[3]};
        st_global_128_ef(row_ptr + c, pack);
    } else {
        #pragma unroll 1
        for (int i = 0; i < 8; ++i) {
            if (c + i < D) row_ptr[c + i] = src_smem[i];
        }
    }
}

__device__ __forceinline__ void store_bf16_vec8(__nv_bfloat16* row_ptr, int c, int D, const u32x4& pack) {
    if (((D & 7) == 0) && (((uintptr_t)row_ptr & 15u) == 0u)) {
        st_global_128_ef(row_ptr + c, pack);
        return;
    }
    #pragma unroll 1
    for (int i = 0; i < 4; ++i) {
        uint32_t w = (i == 0) ? pack.x0 : ((i == 1) ? pack.x1 : ((i == 2) ? pack.x2 : pack.x3));
        int ci = c + i * 2;
        if (ci     < D) row_ptr[ci    ] = __ushort_as_bfloat16((uint16_t)(w & 0xffffu));
        if (ci + 1 < D) row_ptr[ci + 1] = __ushort_as_bfloat16((uint16_t)(w >> 16));
    }
}

template <int DK_MAX, int BV>
__device__ __forceinline__ void store_state_ckpt(
    const __nv_bfloat16* s_S,
    uint8_t* ckpt_data_base,
    uint8_t* ckpt_scale_base,
    int D_k, int D_v, int v_off, int ckpt_mxfp8
) {
    int tid = threadIdx.x;
    if (!ckpt_mxfp8) {
        __nv_bfloat16* dst_bf = reinterpret_cast<__nv_bfloat16*>(ckpt_data_base);
        int total_v8 = D_k * (BV >> 3);
        if (((D_v & 7) == 0) && (((uintptr_t)dst_bf & 15u) == 0u)) {
            for (int idx = tid; idx < total_v8; idx += blockDim.x) {
                int k = idx / (BV >> 3);
                int vc = (idx % (BV >> 3)) * 8;
                if (v_off + vc < D_v) {
                    const uint32_t* sp = reinterpret_cast<const uint32_t*>(s_S + swz_idx<BV>(k, vc));
                    u32x4 pack = {sp[0], sp[1], sp[2], sp[3]};
                    st_global_128_ef(dst_bf + (int64_t)k * D_v + v_off + vc, pack);
                }
            }
        } else {
            #pragma unroll 1
            for (int idx = tid; idx < total_v8; idx += blockDim.x) {
                int k = idx / (BV >> 3);
                int vc = (idx % (BV >> 3)) * 8;
                if (v_off + vc < D_v) {
                    store_bf16_vec8_from_smem(dst_bf + (int64_t)k * D_v, v_off + vc, D_v, s_S + swz_idx<BV>(k, vc));
                }
            }
        }
    } else {
        int n_vblk = BV >> 5;
        int total_blks = D_k * n_vblk;
        int d_v_pad32 = (D_v + 31) & ~31;
        int d_v_blks = d_v_pad32 >> 5;
        for (int idx = tid; idx < total_blks; idx += blockDim.x) {
            int k = idx / n_vblk;
            int vb = idx - k * n_vblk;
            int vc = vb * 32;
            if (v_off + vc < d_v_pad32) {
                u32x4 pk0, pk1;
                int rem = D_v - v_off;
                uint8_t sc = quant_smem_bf16_row32_to_e4m3<BV>(s_S, k, vc, rem, pk0, pk1);
                ckpt_scale_base[(int64_t)k * d_v_blks + ((v_off + vc) >> 5)] = sc;
                uint8_t* dp = ckpt_data_base + (int64_t)k * d_v_pad32 + v_off + vc;
                st_global_128_ef(dp,      pk0);
                st_global_128_ef(dp + 16, pk1);
            }
        }
    }
}

template <int DK_MAX, int BV>
__device__ __forceinline__ void load_state_ckpt(
    __nv_bfloat16* s_S,
    const uint8_t* ckpt_data_base,
    const uint8_t* ckpt_scale_base,
    int D_k, int D_v, int v_off, int ckpt_mxfp8
) {
    int tid = threadIdx.x;
    if (!ckpt_mxfp8) {
        const __nv_bfloat16* src_bf = reinterpret_cast<const __nv_bfloat16*>(ckpt_data_base);
        int total_v8 = DK_MAX * (BV >> 3);
        if (((D_v & 7) == 0) && (((uintptr_t)src_bf & 15u) == 0u)) {
            for (int idx = tid; idx < total_v8; idx += blockDim.x) {
                int k = idx / (BV >> 3);
                int vc = (idx % (BV >> 3)) * 8;
                uint32_t* dp = reinterpret_cast<uint32_t*>(s_S + swz_idx<BV>(k, vc));
                if (k < D_k && v_off + vc < D_v) {
                    u32x4 pack = ld_global_128_ef(src_bf + (int64_t)k * D_v + v_off + vc);
                    dp[0] = pack.x0;
                    dp[1] = pack.x1;
                    dp[2] = pack.x2;
                    dp[3] = pack.x3;
                } else {
                    dp[0] = 0;
                    dp[1] = 0;
                    dp[2] = 0;
                    dp[3] = 0;
                }
            }
        } else {
            #pragma unroll 1
            for (int idx = tid; idx < total_v8; idx += blockDim.x) {
                int k = idx / (BV >> 3);
                int vc = (idx % (BV >> 3)) * 8;
                __nv_bfloat16* dst_s = s_S + swz_idx<BV>(k, vc);
                if (k < D_k && v_off + vc < D_v) {
                    load_bf16_vec8_to_smem(dst_s, src_bf + (int64_t)k * D_v, v_off + vc, D_v);
                } else {
                    uint32_t* dp = reinterpret_cast<uint32_t*>(dst_s);
                    dp[0] = 0;
                    dp[1] = 0;
                    dp[2] = 0;
                    dp[3] = 0;
                }
            }
        }
    } else {
        int n_v16 = BV >> 4;
        int total_blks = DK_MAX * n_v16;
        int d_v_pad32 = (D_v + 31) & ~31;
        int d_v_blks = d_v_pad32 >> 5;
        for (int idx = tid; idx < total_blks; idx += blockDim.x) {
            int k = idx / n_v16;
            int vb = idx - k * n_v16;
            int vc = vb * 16;
            if (k < D_k && v_off + vc < D_v) {
                float sc = decode_ue8m0(ckpt_scale_base[(int64_t)k * d_v_blks + ((v_off + vc) >> 5)]);
                u32x4 pack = ld_global_128_ef(ckpt_data_base + (int64_t)k * d_v_pad32 + v_off + vc);
                dequant_e4m3_16_to_smem<BV>(pack, sc, s_S, k, vc);
            } else {
                uint32_t* p0 = reinterpret_cast<uint32_t*>(s_S + swz_idx<BV>(k, vc));
                uint32_t* p1 = reinterpret_cast<uint32_t*>(s_S + swz_idx<BV>(k, vc + 8));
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
    }
}

template <int DK_MAX, int BV>
__device__ __forceinline__ void load_state_ckpt_fp8_smem(
    uint8_t* s_S_fp8, uint8_t* s_S_sc,
    const uint8_t* ckpt_data_base, const uint8_t* ckpt_scale_base,
    int D_k, int D_v, int v_off
) {
    int tid = threadIdx.x;
    int d_v_pad32 = (D_v + 31) & ~31;
    int d_v_blks = d_v_pad32 >> 5;
    constexpr int N_V16 = BV >> 4;
    constexpr int N_V32 = BV >> 5;
    int total_v16 = DK_MAX * N_V16;
    for (int idx = tid; idx < total_v16; idx += blockDim.x) {
        int k = idx / N_V16;
        int vb = idx - k * N_V16;
        int vc = vb * 16;
        u32x4* dp = reinterpret_cast<u32x4*>(s_S_fp8 + swz_fp8<BV>(k, vc));
        if (k < D_k && v_off + vc < d_v_pad32) {
            *dp = ld_global_128_ef(ckpt_data_base + (int64_t)k * d_v_pad32 + v_off + vc);
        } else {
            *dp = {0, 0, 0, 0};
        }
        if ((vb & 1) == 0) {
            int b32 = vb >> 1;
            s_S_sc[k * N_V32 + b32] = (k < D_k && v_off + vc < d_v_pad32)
                ? ckpt_scale_base[(int64_t)k * d_v_blks + ((v_off + vc) >> 5)] : 0u;
        }
    }
}
