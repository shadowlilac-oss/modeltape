#pragma once
 // Shared SM121A V-chunk BF16 / compact OCP-MXFP8 tile loaders, stores, and compact T I/O.

#include "linear_attn/common/la_quant_tiles.cuh"

template <int BV, bool LEAN = false>
__device__ __forceinline__ void load_v_chunk_smem(
    const __nv_bfloat16* __restrict__ src,
    __nv_bfloat16* s_dst,
    int64_t t_start, int c_len, int h_v, int H_v, int D_v, int v_off,
    const float* s_row_scale
) {
    int tid = threadIdx.x;
    int total_v8 = 64 * (BV >> 3);
    if constexpr (LEAN) {
        #pragma unroll 1
        for (int idx = tid; idx < total_v8; idx += blockDim.x) {
            int r = idx / (BV >> 3);
            int vc = (idx % (BV >> 3)) * 8;
            __nv_bfloat16* dst_s = s_dst + swz_idx<BV>(r, vc);
            uint32_t* dp = reinterpret_cast<uint32_t*>(dst_s);
            if (r < c_len && v_off + vc < D_v) {
                load_bf16_vec8_to_smem(dst_s, src + ((t_start + r) * H_v + h_v) * D_v, v_off + vc, D_v);
                if (s_row_scale != nullptr) {
                    float sc = s_row_scale[r];
                    float a, b;
                    bf16x2_to_f32x2(dp[0], a, b);
                    dp[0] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[1], a, b);
                    dp[1] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[2], a, b);
                    dp[2] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[3], a, b);
                    dp[3] = f32x2_to_bf16x2(a * sc, b * sc);
                }
            } else {
                dp[0] = 0;
                dp[1] = 0;
                dp[2] = 0;
                dp[3] = 0;
            }
        }
        return;
    }
    if (((D_v & 7) == 0) && (((uintptr_t)src & 15u) == 0u)) {
        for (int idx = tid; idx < total_v8; idx += blockDim.x) {
            int r = idx / (BV >> 3);
            int vc = (idx % (BV >> 3)) * 8;
            uint32_t* dp = reinterpret_cast<uint32_t*>(s_dst + swz_idx<BV>(r, vc));
            if (r < c_len && v_off + vc < D_v) {
                u32x4 p = ld_global_128_ef(src + ((t_start + r) * H_v + h_v) * D_v + v_off + vc);
                if (s_row_scale != nullptr) {
                    float sc = s_row_scale[r];
                    float a, b;
                    bf16x2_to_f32x2(p.x0, a, b);
                    dp[0] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(p.x1, a, b);
                    dp[1] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(p.x2, a, b);
                    dp[2] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(p.x3, a, b);
                    dp[3] = f32x2_to_bf16x2(a * sc, b * sc);
                } else {
                    dp[0] = p.x0;
                    dp[1] = p.x1;
                    dp[2] = p.x2;
                    dp[3] = p.x3;
                }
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
            int r = idx / (BV >> 3);
            int vc = (idx % (BV >> 3)) * 8;
            __nv_bfloat16* dst_s = s_dst + swz_idx<BV>(r, vc);
            uint32_t* dp = reinterpret_cast<uint32_t*>(dst_s);
            if (r < c_len && v_off + vc < D_v) {
                load_bf16_vec8_to_smem(dst_s, src + ((t_start + r) * H_v + h_v) * D_v, v_off + vc, D_v);
                if (s_row_scale != nullptr) {
                    float sc = s_row_scale[r];
                    float a, b;
                    bf16x2_to_f32x2(dp[0], a, b);
                    dp[0] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[1], a, b);
                    dp[1] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[2], a, b);
                    dp[2] = f32x2_to_bf16x2(a * sc, b * sc);
                    bf16x2_to_f32x2(dp[3], a, b);
                    dp[3] = f32x2_to_bf16x2(a * sc, b * sc);
                }
            } else {
                dp[0] = 0;
                dp[1] = 0;
                dp[2] = 0;
                dp[3] = 0;
            }
        }
    }
}

template <int BV, bool LEAN = false>
__device__ __forceinline__ void store_v_chunk_gmem(
    const __nv_bfloat16* s_src,
    __nv_bfloat16* __restrict__ dst,
    int64_t t_start, int c_len, int h_v, int H_v, int D_v, int v_off
) {
    int tid = threadIdx.x;
    int total_v8 = c_len * (BV >> 3);
    if constexpr (LEAN) {
        #pragma unroll 1
        for (int idx = tid; idx < total_v8; idx += blockDim.x) {
            int r = idx / (BV >> 3);
            int vc = (idx % (BV >> 3)) * 8;
            if (v_off + vc < D_v) {
                store_bf16_vec8_from_smem(dst + ((t_start + r) * H_v + h_v) * D_v, v_off + vc, D_v, s_src + swz_idx<BV>(r, vc));
            }
        }
        return;
    }
    if (((D_v & 7) == 0) && (((uintptr_t)dst & 15u) == 0u)) {
        for (int idx = tid; idx < total_v8; idx += blockDim.x) {
            int r = idx / (BV >> 3);
            int vc = (idx % (BV >> 3)) * 8;
            if (v_off + vc < D_v) {
                const uint32_t* sp = reinterpret_cast<const uint32_t*>(s_src + swz_idx<BV>(r, vc));
                u32x4 pack = {sp[0], sp[1], sp[2], sp[3]};
                st_global_128_ef(dst + ((t_start + r) * H_v + h_v) * D_v + v_off + vc, pack);
            }
        }
    } else {
        #pragma unroll 1
        for (int idx = tid; idx < total_v8; idx += blockDim.x) {
            int r = idx / (BV >> 3);
            int vc = (idx % (BV >> 3)) * 8;
            if (v_off + vc < D_v) {
                store_bf16_vec8_from_smem(dst + ((t_start + r) * H_v + h_v) * D_v, v_off + vc, D_v, s_src + swz_idx<BV>(r, vc));
            }
        }
    }
}

template <int COLS>
__device__ __forceinline__ void store_chunk_compact(
    const __nv_bfloat16* s_src,
    void* __restrict__ dst_data,
    uint8_t* __restrict__ dst_scale,
    int64_t t_start, int c_len, int h_v, int H_v, int D, int d_off
) {
    if (dst_scale == nullptr) {
        store_v_chunk_gmem<COLS>(s_src, reinterpret_cast<__nv_bfloat16*>(dst_data), t_start, c_len, h_v, H_v, D, d_off);
    } else {
        int tid = threadIdx.x;
        int d_pad32 = (D + 31) & ~31;
        int d_blks = d_pad32 >> 5;
        constexpr int N_B32 = COLS >> 5;
        int total = c_len * N_B32;
        uint8_t* dp_base = reinterpret_cast<uint8_t*>(dst_data);
        for (int idx = tid; idx < total; idx += blockDim.x) {
            int r = idx / N_B32;
            int b = idx - r * N_B32;
            int c = b * 32;
            if (d_off + c < d_pad32) {
                u32x4 pk0, pk1;
                uint8_t sc = quant_smem_bf16_row32_to_e4m3<COLS>(s_src, r, c, D - d_off, pk0, pk1);
                int64_t row_id = (t_start + r) * H_v + h_v;
                dst_scale[row_id * d_blks + ((d_off + c) >> 5)] = sc;
                uint8_t* dp = dp_base + row_id * d_pad32 + d_off + c;
                st_global_128_ef(dp,      pk0);
                st_global_128_ef(dp + 16, pk1);
            }
        }
    }
}

template <int COLS>
__device__ __forceinline__ void load_chunk_compact(
    const void* __restrict__ src_data,
    const uint8_t* __restrict__ src_scale,
    __nv_bfloat16* s_dst,
    int64_t t_start, int c_len, int h_v, int H_v, int D, int d_off
) {
    if (src_scale == nullptr) {
        load_v_chunk_smem<COLS>(reinterpret_cast<const __nv_bfloat16*>(src_data), s_dst, t_start, c_len, h_v, H_v, D, d_off, nullptr);
    } else {
        int tid = threadIdx.x;
        int d_pad32 = (D + 31) & ~31;
        int d_blks = d_pad32 >> 5;
        constexpr int N_B16 = COLS >> 4;
        int total = 64 * N_B16;
        const uint8_t* sp_base = reinterpret_cast<const uint8_t*>(src_data);
        for (int idx = tid; idx < total; idx += blockDim.x) {
            int r = idx / N_B16;
            int b = idx - r * N_B16;
            int c = b * 16;
            if (r < c_len && d_off + c < D) {
                int64_t row_id = (t_start + r) * H_v + h_v;
                float sc = decode_ue8m0(src_scale[row_id * d_blks + ((d_off + c) >> 5)]);
                u32x4 pk = ld_global_128_ef(sp_base + row_id * d_pad32 + d_off + c);
                dequant_e4m3_16_to_smem<COLS>(pk, sc, s_dst, r, c);
            } else {
                uint32_t* p0 = reinterpret_cast<uint32_t*>(s_dst + swz_idx<COLS>(r, c));
                uint32_t* p1 = reinterpret_cast<uint32_t*>(s_dst + swz_idx<COLS>(r, c + 8));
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

template <int COLS>
__device__ __forceinline__ void load_chunk_fp8_smem(
    const uint8_t* __restrict__ src_data,
    const uint8_t* __restrict__ src_scale,
    uint8_t* s_dst_fp8, uint8_t* s_dst_sc,
    int64_t t_start, int c_len, int h_v, int H_v, int D, int d_off
) {
    int tid = threadIdx.x;
    int d_pad32 = (D + 31) & ~31;
    int d_blks = d_pad32 >> 5;
    constexpr int N_B16 = COLS >> 4;
    constexpr int N_B32 = COLS >> 5;
    int total = 64 * N_B16;
    for (int idx = tid; idx < total; idx += blockDim.x) {
        int r = idx / N_B16;
        int b = idx - r * N_B16;
        int c = b * 16;
        u32x4* dp = reinterpret_cast<u32x4*>(s_dst_fp8 + swz_fp8<COLS>(r, c));
        if (r < c_len && d_off + c < d_pad32) {
            int64_t row_id = (t_start + r) * H_v + h_v;
            *dp = ld_global_128_ef(src_data + row_id * d_pad32 + d_off + c);
        } else {
            *dp = {0, 0, 0, 0};
        }
        if ((b & 1) == 0) {
            int b32 = b >> 1;
            s_dst_sc[r * N_B32 + b32] = (r < c_len && d_off + c < d_pad32)
                ? src_scale[((t_start + r) * H_v + h_v) * d_blks + ((d_off + c) >> 5)] : 0u;
        }
    }
}

template <int BV>
__device__ __forceinline__ void load_bf16_chunk_to_fp8_smem(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* s_dst_fp8, uint8_t* s_dst_sc,
    int64_t t_start, int c_len, int h_v, int H_v, int D_v, int v_off,
    const float* s_row_scale = nullptr
) {
    int tid = threadIdx.x;
    constexpr int N_B32 = BV >> 5;
    int total = 64 * N_B32;
    for (int idx = tid; idx < total; idx += blockDim.x) {
        int r = idx / N_B32;
        int b = idx - r * N_B32;
        int vc = b * 32;
        if (r < c_len && v_off + vc < D_v) {
            const __nv_bfloat16* rp = src + ((t_start + r) * H_v + h_v) * D_v;
            int c_g = v_off + vc;
            u32x4 p0 = load_bf16_vec8(rp, c_g, D_v);
            u32x4 p1 = (c_g + 8  < D_v) ? load_bf16_vec8(rp, c_g + 8,  D_v) : u32x4{0,0,0,0};
            u32x4 p2 = (c_g + 16 < D_v) ? load_bf16_vec8(rp, c_g + 16, D_v) : u32x4{0,0,0,0};
            u32x4 p3 = (c_g + 24 < D_v) ? load_bf16_vec8(rp, c_g + 24, D_v) : u32x4{0,0,0,0};
            uint32_t ws[16] = {p0.x0,p0.x1,p0.x2,p0.x3, p1.x0,p1.x1,p1.x2,p1.x3,
                               p2.x0,p2.x1,p2.x2,p2.x3, p3.x0,p3.x1,p3.x2,p3.x3};
            float rsc = (s_row_scale != nullptr) ? s_row_scale[r] : 1.0f;
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float a, b_;
                bf16x2_to_f32x2(ws[i], a, b_);
                amax = fmaxf(amax, fmaxf(fabsf(a * rsc), fabsf(b_ * rsc)));
            }
            float inv_sf;
            s_dst_sc[r * N_B32 + b] = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
            float qsc = inv_sf * rsc;
            auto pk = [&](int base) -> u32x4 {
                u32x4 o;
                float a, b_, c_, d_;
                bf16x2_to_f32x2(ws[base+0], a, b_);
                bf16x2_to_f32x2(ws[base+1], c_, d_);
                o.x0 = (uint32_t)quant_f32x2_to_e4m3x2(a*qsc, b_*qsc) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*qsc, d_*qsc) << 16);
                bf16x2_to_f32x2(ws[base+2], a, b_);
                bf16x2_to_f32x2(ws[base+3], c_, d_);
                o.x1 = (uint32_t)quant_f32x2_to_e4m3x2(a*qsc, b_*qsc) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*qsc, d_*qsc) << 16);
                bf16x2_to_f32x2(ws[base+4], a, b_);
                bf16x2_to_f32x2(ws[base+5], c_, d_);
                o.x2 = (uint32_t)quant_f32x2_to_e4m3x2(a*qsc, b_*qsc) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*qsc, d_*qsc) << 16);
                bf16x2_to_f32x2(ws[base+6], a, b_);
                bf16x2_to_f32x2(ws[base+7], c_, d_);
                o.x3 = (uint32_t)quant_f32x2_to_e4m3x2(a*qsc, b_*qsc) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*qsc, d_*qsc) << 16);
                return o;
            };
            *reinterpret_cast<u32x4*>(s_dst_fp8 + swz_fp8<BV>(r, vc))      = pk(0);
            *reinterpret_cast<u32x4*>(s_dst_fp8 + swz_fp8<BV>(r, vc + 16)) = pk(8);
        } else {
            s_dst_sc[r * N_B32 + b] = 0u;
            *reinterpret_cast<u32x4*>(s_dst_fp8 + swz_fp8<BV>(r, vc))      = {0,0,0,0};
            *reinterpret_cast<u32x4*>(s_dst_fp8 + swz_fp8<BV>(r, vc + 16)) = {0,0,0,0};
        }
    }
}

__device__ __forceinline__ void store_T_compact(
    const __nv_bfloat16* s_Tbf, void* __restrict__ T_data, uint8_t* __restrict__ T_sc, int64_t ch_h
) {
    int tid = threadIdx.x;
    if (T_sc == nullptr) {
        __nv_bfloat16* t_dst = reinterpret_cast<__nv_bfloat16*>(T_data) + ch_h * 4096;
        const u32x4* src_v = reinterpret_cast<const u32x4*>(s_Tbf);
        for (int idx = tid; idx < 512; idx += blockDim.x) st_global_128_ef(t_dst + idx * 8, src_v[idx]);
    } else {
        uint8_t* t_dst = reinterpret_cast<uint8_t*>(T_data) + ch_h * 4096;
        uint8_t* s_dst = T_sc + ch_h * 128;
        for (int idx = tid; idx < 128; idx += blockDim.x) {
            int r = idx >> 1;
            int b = idx & 1;
            int c = b * 32;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(s_Tbf + swz_idx<64>(r, c));
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(s_Tbf + swz_idx<64>(r, c + 8));
            const uint32_t* p2 = reinterpret_cast<const uint32_t*>(s_Tbf + swz_idx<64>(r, c + 16));
            const uint32_t* p3 = reinterpret_cast<const uint32_t*>(s_Tbf + swz_idx<64>(r, c + 24));
            uint32_t ws[16] = {p0[0],p0[1],p0[2],p0[3], p1[0],p1[1],p1[2],p1[3],
                               p2[0],p2[1],p2[2],p2[3], p3[0],p3[1],p3[2],p3[3]};
            if (r >= c && r < c + 32) {
                int rel = r - c;
                int wi = rel >> 1;
                if (rel & 1) ws[wi] &= 0x0000ffffu;
                else         ws[wi] &= 0xffff0000u;
            }
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float a, b_;
                bf16x2_to_f32x2(ws[i], a, b_);
                amax = fmaxf(amax, fmaxf(fabsf(a), fabsf(b_)));
            }
            float inv_sf;
            s_dst[idx] = encode_ue8m0_rp(amax * (1.0f / 448.0f), inv_sf);
            auto pk = [&](int base) -> u32x4 {
                u32x4 o;
                float a, b_, c_, d_;
                bf16x2_to_f32x2(ws[base+0], a, b_);
                bf16x2_to_f32x2(ws[base+1], c_, d_);
                o.x0 = (uint32_t)quant_f32x2_to_e4m3x2(a*inv_sf, b_*inv_sf) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*inv_sf, d_*inv_sf) << 16);
                bf16x2_to_f32x2(ws[base+2], a, b_);
                bf16x2_to_f32x2(ws[base+3], c_, d_);
                o.x1 = (uint32_t)quant_f32x2_to_e4m3x2(a*inv_sf, b_*inv_sf) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*inv_sf, d_*inv_sf) << 16);
                bf16x2_to_f32x2(ws[base+4], a, b_);
                bf16x2_to_f32x2(ws[base+5], c_, d_);
                o.x2 = (uint32_t)quant_f32x2_to_e4m3x2(a*inv_sf, b_*inv_sf) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*inv_sf, d_*inv_sf) << 16);
                bf16x2_to_f32x2(ws[base+6], a, b_);
                bf16x2_to_f32x2(ws[base+7], c_, d_);
                o.x3 = (uint32_t)quant_f32x2_to_e4m3x2(a*inv_sf, b_*inv_sf) | ((uint32_t)quant_f32x2_to_e4m3x2(c_*inv_sf, d_*inv_sf) << 16);
                return o;
            };
            st_global_128_ef(t_dst + r * 64 + c,      pk(0));
            st_global_128_ef(t_dst + r * 64 + c + 16, pk(8));
        }
    }
}

__device__ __forceinline__ void load_T_compact(
    const void* __restrict__ T_data, const uint8_t* __restrict__ T_sc,
    __nv_bfloat16* s_Tbf, int64_t ch_h
) {
    int tid = threadIdx.x;
    if (T_sc == nullptr) {
        const __nv_bfloat16* t_src = reinterpret_cast<const __nv_bfloat16*>(T_data) + ch_h * 4096;
        u32x4* dst_v = reinterpret_cast<u32x4*>(s_Tbf);
        for (int idx = tid; idx < 512; idx += blockDim.x) dst_v[idx] = ld_global_128_ef(t_src + idx * 8);
    } else {
        const uint8_t* t_src = reinterpret_cast<const uint8_t*>(T_data) + ch_h * 4096;
        const uint8_t* s_src = T_sc + ch_h * 128;
        for (int idx = tid; idx < 256; idx += blockDim.x) {
            int r = idx >> 2;
            int b16 = idx & 3;
            int c = b16 * 16;
            float sc = decode_ue8m0(s_src[r * 2 + (b16 >> 1)]);
            u32x4 pk = ld_global_128_ef(t_src + r * 64 + c);
            dequant_e4m3_16_to_smem<64>(pk, sc, s_Tbf, r, c);
            if (r >= c && r < c + 16) s_Tbf[swz_idx<64>(r, r)] = __float2bfloat16(1.0f);
        }
    }
}
