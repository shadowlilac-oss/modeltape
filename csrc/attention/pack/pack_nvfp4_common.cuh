#pragma once
#include "attention/attn_common.cuh"

// Packs flat [T, H, D_in] BF16 -> tile-major [n_tiles * H, TILE_R, D_pad/2] NVFP4
// (and optional transposed [n_tiles * H, D_pad, TILE_R/2], optional stride-16 perm for SP4,
//  optional trailing 64-dim MXFP8 RoPE tail for MLA 192/128!).
// Grid: (H, n_tiles, 1) [contiguous DRAM across heads!], Block: (192 if D_PAD==192 else 256, 1, 1).
// Optional fused Delta + d_sink when O_in != nullptr (eliminates separate delta_dsink pass for dO!).
template <int TILE_R, int D_PAD, int HIGH_PREC_TAIL, bool EMIT_ROW, bool EMIT_TRANS, bool TRANS_SP4>
__device__ __forceinline__ void attn_pack_nvfp4_impl(
    const __nv_bfloat16* __restrict__ src,   // [T, H, D_in]
    uint8_t* __restrict__ row_fp4,           // [n_tiles * H * TILE_R, D_FP4/2]
    uint8_t* __restrict__ sf_row,            // [n_tiles * H * TILE_R, D_FP4/16]
    uint8_t* __restrict__ row_fp8,           // optional [n_tiles * H * TILE_R, HIGH_PREC_TAIL]
    uint8_t* __restrict__ sf_fp8,            // optional [n_tiles * H * TILE_R, 4]
    uint8_t* __restrict__ tr_fp4,            // optional [n_tiles * H * D_PAD, TILE_R/2]
    uint8_t* __restrict__ sf_tr,             // optional [n_tiles * H * D_PAD, TRANS_SP4 ? (TILE_R/32) : (TILE_R/16)]
    const __nv_bfloat16* __restrict__ O_in,  // optional [T, H, D_in] for fused Delta = sum(dO * O)
    const float* __restrict__ LSE_log2,      // optional [T, H] for fused d_sink
    const __nv_bfloat16* __restrict__ sink,  // optional [H]
    float* __restrict__ Delta_out,           // optional [T, H]
    float* __restrict__ d_sink_f32,          // optional [H]
    const float* __restrict__ do_scale_pair, // optional [2] = {G, 1/G} for dO dynamic scaling
    int T, int H, int D_in
) {
    constexpr int D_FP4    = D_PAD - HIGH_PREC_TAIL;
    constexpr int N_BLK16  = D_PAD / 16;
    constexpr int FP4_B16  = D_FP4 / 16;
    constexpr int SBUF_STR = D_PAD + 8;
    constexpr int NTHR     = (D_PAD == 192) ? 192 : 256;
    constexpr int ROW_STEP = NTHR / N_BLK16; // 64 (D=64), 32 (D=128), 16 (D=192), 16 (D=256)
    const float g_sc = (do_scale_pair != nullptr) ? do_scale_pair[0] : 1.0f;

    extern __shared__ __align__(16) uint16_t s_buf[];

    int h       = blockIdx.x;
    int tile    = blockIdx.y;
    int n_tiles = gridDim.y;
    int tid     = threadIdx.x;
    int64_t tile_id = (int64_t)h * n_tiles + tile;
    int tok0 = tile * TILE_R;
    int tok_len = T - tok0;
    if (tok_len > TILE_R) tok_len = TILE_R;
    if (tok_len < 0) tok_len = 0;

    int r0 = (N_BLK16 == 4) ? (tid >> 2) : ((N_BLK16 == 8) ? (tid >> 3) : ((N_BLK16 == 16) ? (tid >> 4) : (tid / 12)));
    int db = (N_BLK16 == 4) ? (tid & 3)  : ((N_BLK16 == 8) ? (tid & 7)  : ((N_BLK16 == 16) ? (tid & 15) : (tid - r0 * 12)));
    int c0 = db * 16;

    float dsink_acc = 0.0f;
    float sv_log2 = (EMIT_ROW && HIGH_PREC_TAIL == 0 && sink != nullptr && d_sink_f32 != nullptr)
                  ? (__bfloat162float(sink[h]) * LOG2E_F) : 0.0f;

    #pragma unroll
    for (int r = r0; r < TILE_R; r += ROW_STEP) {
        uint32_t u[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        int64_t th_off = (int64_t)(tok0 + r) * H + h;
        if (r < tok_len) {
            const __nv_bfloat16* rp = src + th_off * D_in + c0;
            if (c0 + 16 <= D_in && (((uintptr_t)rp & 31u) == 0u)) {
                u32x8 v = ld_global_256_ef(rp);
                u[0] = v.x0; u[1] = v.x1; u[2] = v.x2; u[3] = v.x3;
                u[4] = v.x4; u[5] = v.x5; u[6] = v.x6; u[7] = v.x7;
            } else if (c0 + 16 <= D_in && (((uintptr_t)rp & 15u) == 0u)) {
                uint4 v0 = *reinterpret_cast<const uint4*>(rp);
                uint4 v1 = *reinterpret_cast<const uint4*>(rp + 8);
                u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
                u[4] = v1.x; u[5] = v1.y; u[6] = v1.z; u[7] = v1.w;
            } else {
                const __nv_bfloat16* rp0 = src + th_off * D_in;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    uint16_t lo = (c0 + 2 * i < D_in)     ? __bfloat16_as_ushort(rp0[c0 + 2 * i])     : 0u;
                    uint16_t hi = (c0 + 2 * i + 1 < D_in) ? __bfloat16_as_ushort(rp0[c0 + 2 * i + 1]) : 0u;
                    u[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                }
            }
        }

        if constexpr (EMIT_TRANS) {
            uint4* dst4 = reinterpret_cast<uint4*>(&s_buf[r * SBUF_STR + c0]);
            dst4[0] = make_uint4(u[0], u[1], u[2], u[3]);
            dst4[1] = make_uint4(u[4], u[5], u[6], u[7]);
        }

        if constexpr (EMIT_ROW) {
            float f[16];
            #pragma unroll
            for (int i = 0; i < 8; ++i) bf16x2_to_f32x2(u[i], f[2 * i], f[2 * i + 1]);

            if constexpr (EMIT_TRANS && HIGH_PREC_TAIL == 0) {
                if (O_in != nullptr) {
                    float dot = 0.0f;
                    if (r < tok_len) {
                        const __nv_bfloat16* op = O_in + th_off * D_in + c0;
                        uint32_t ou[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                        if (c0 + 16 <= D_in && (((uintptr_t)op & 31u) == 0u)) {
                            u32x8 ov = ld_global_256_ef(op);
                            ou[0]=ov.x0; ou[1]=ov.x1; ou[2]=ov.x2; ou[3]=ov.x3;
                            ou[4]=ov.x4; ou[5]=ov.x5; ou[6]=ov.x6; ou[7]=ov.x7;
                        } else if (c0 + 16 <= D_in && (((uintptr_t)op & 15u) == 0u)) {
                            uint4 v0 = *reinterpret_cast<const uint4*>(op);
                            uint4 v1 = *reinterpret_cast<const uint4*>(op + 8);
                            ou[0]=v0.x; ou[1]=v0.y; ou[2]=v0.z; ou[3]=v0.w;
                            ou[4]=v1.x; ou[5]=v1.y; ou[6]=v1.z; ou[7]=v1.w;
                        } else {
                            const __nv_bfloat16* op0 = O_in + th_off * D_in;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                uint16_t lo = (c0 + 2 * i < D_in)     ? __bfloat16_as_ushort(op0[c0 + 2 * i])     : 0u;
                                uint16_t hi = (c0 + 2 * i + 1 < D_in) ? __bfloat16_as_ushort(op0[c0 + 2 * i + 1]) : 0u;
                                ou[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
                            }
                        }
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            float o0, o1;
                            bf16x2_to_f32x2(ou[i], o0, o1);
                            dot = __fmaf_rn(f[2 * i], o0, __fmaf_rn(f[2 * i + 1], o1, dot));
                        }
                    }
                    dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                    dot += __shfl_xor_sync(0xffffffffu, dot, 2);
                    if constexpr (N_BLK16 >= 8)  dot += __shfl_xor_sync(0xffffffffu, dot, 4);
                    if constexpr (N_BLK16 == 16) dot += __shfl_xor_sync(0xffffffffu, dot, 8);
                    if (db == 0 && r < tok_len) {
                        Delta_out[th_off] = dot * g_sc;
                        if (sink != nullptr && d_sink_f32 != nullptr) {
                            dsink_acc -= fast_ex2_f32(sv_log2 - LSE_log2[th_off]) * dot;
                        }
                    }
                }
            }

            float am16 = fmaxf(
                attn_amax8_f32(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]),
                attn_amax8_f32(f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15])
            );
            float am32 = (HIGH_PREC_TAIL > 0) ? attn_bfly_max_1_f32(am16) : am16;
            int64_t out_r = tile_id * TILE_R + r;

            if constexpr (HIGH_PREC_TAIL > 0) {
                if (db >= FP4_B16) {
                    uint32_t sfb8; float inv8;
                    ue8m0_scale_from_amax_fp8(am32, sfb8, inv8);
                    uint32_t q0 = cvt_f32x4_to_e4m3x4_u32(f[0]*inv8,  f[1]*inv8,  f[2]*inv8,  f[3]*inv8);
                    uint32_t q1 = cvt_f32x4_to_e4m3x4_u32(f[4]*inv8,  f[5]*inv8,  f[6]*inv8,  f[7]*inv8);
                    uint32_t q2 = cvt_f32x4_to_e4m3x4_u32(f[8]*inv8,  f[9]*inv8,  f[10]*inv8, f[11]*inv8);
                    uint32_t q3 = cvt_f32x4_to_e4m3x4_u32(f[12]*inv8, f[13]*inv8, f[14]*inv8, f[15]*inv8);
                    int db8 = db - FP4_B16;
                    *reinterpret_cast<uint4*>(row_fp8 + tile_id * (TILE_R * HIGH_PREC_TAIL) + swz_fp8<64>(r, db8 * 16)) = make_uint4(q0, q1, q2, q3);
                    if ((db8 & 1) == 0) sf_fp8[out_r * 4 + (db8 >> 1)] = static_cast<uint8_t>(sfb8);
                } else {
                    uint32_t sfb; float inv_s;
                    ue4m3_scale_from_amax(am16, sfb, inv_s);
                    uint32_t p0 = cvt_f32x8_to_e2m1x8_u32(f[0]*inv_s, f[1]*inv_s, f[2]*inv_s, f[3]*inv_s, f[4]*inv_s, f[5]*inv_s, f[6]*inv_s, f[7]*inv_s);
                    uint32_t p1 = cvt_f32x8_to_e2m1x8_u32(f[8]*inv_s, f[9]*inv_s, f[10]*inv_s, f[11]*inv_s, f[12]*inv_s, f[13]*inv_s, f[14]*inv_s, f[15]*inv_s);
                    int64_t r_off = (D_FP4 == 128) ? (int64_t)swz_fp8<64>(r, db * 8)
                                                   : (int64_t)(((db * 8) >> 6) * (TILE_R * 64) + swz_fp8<64>(r, (db * 8) & 63));
                    *reinterpret_cast<uint2*>(row_fp4 + tile_id * (TILE_R * (D_FP4 / 2)) + r_off) = make_uint2(p0, p1);
                    sf_row[out_r * FP4_B16 + db] = static_cast<uint8_t>(sfb);
                }
            } else {
                uint32_t sfb; float inv_s;
                ue4m3_scale_from_amax(am16 * g_sc, sfb, inv_s);
                float mul_s = inv_s * g_sc;
                uint32_t p0 = cvt_f32x8_to_e2m1x8_u32(f[0]*mul_s, f[1]*mul_s, f[2]*mul_s, f[3]*mul_s, f[4]*mul_s, f[5]*mul_s, f[6]*mul_s, f[7]*mul_s);
                uint32_t p1 = cvt_f32x8_to_e2m1x8_u32(f[8]*mul_s, f[9]*mul_s, f[10]*mul_s, f[11]*mul_s, f[12]*mul_s, f[13]*mul_s, f[14]*mul_s, f[15]*mul_s);
                int64_t r_off = (D_FP4 == 64)  ? (int64_t)swz_fp8<32>(r, db * 8)
                              : (D_FP4 == 128) ? (int64_t)swz_fp8<64>(r, db * 8)
                                               : (int64_t)(((db * 8) >> 6) * (TILE_R * 64) + swz_fp8<64>(r, (db * 8) & 63));
                *reinterpret_cast<uint2*>(row_fp4 + tile_id * (TILE_R * (D_FP4 / 2)) + r_off) = make_uint2(p0, p1);
                sf_row[out_r * FP4_B16 + db] = static_cast<uint8_t>(sfb);
            }
        }
    }

    if constexpr (EMIT_ROW && EMIT_TRANS && HIGH_PREC_TAIL == 0) {
        if (O_in != nullptr && sink != nullptr && d_sink_f32 != nullptr) {
            float ws = warp_reduce_sum(dsink_acc);
            if ((tid & 31) == 0 && ws != 0.0f) atomicAdd(&d_sink_f32[h], ws);
        }
    }

    if constexpr (EMIT_TRANS) {
        __syncthreads();
        constexpr int N_TB = TILE_R / 16;
        constexpr int TR_ROW_B = TILE_R / 2;
        constexpr int TOT_TR = D_PAD * N_TB;
        for (int idx = tid; idx < TOT_TR; idx += NTHR) {
            int d  = (N_TB == 4) ? (idx >> 2) : (idx >> 3);
            int tb = (N_TB == 4) ? (idx & 3)  : (idx & 7);
            float f[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                int p_idx = tb * 16 + j;
                int t_idx = p_idx;
                if constexpr (TRANS_SP4 && TILE_R == 128) {
                    // Stride-16 pair permutation matching OMMA.SF.SP.168128!
                    t_idx = (p_idx & 0x49) | ((p_idx & 0x30) >> 3) | ((p_idx & 0x06) << 3);
                }
                uint16_t bits = s_buf[t_idx * SBUF_STR + d];
                f[j] = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            }
            float am = fmaxf(
                attn_amax8_f32(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]),
                attn_amax8_f32(f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15])
            );
            if constexpr (TRANS_SP4) am = attn_bfly_max_1_f32(am);
            uint32_t sfb; float inv_s;
            ue4m3_scale_from_amax(am * g_sc, sfb, inv_s);
            float mul_s = inv_s * g_sc;
            uint32_t p0 = cvt_f32x8_to_e2m1x8_u32(f[0]*mul_s, f[1]*mul_s, f[2]*mul_s, f[3]*mul_s, f[4]*mul_s, f[5]*mul_s, f[6]*mul_s, f[7]*mul_s);
            uint32_t p1 = cvt_f32x8_to_e2m1x8_u32(f[8]*mul_s, f[9]*mul_s, f[10]*mul_s, f[11]*mul_s, f[12]*mul_s, f[13]*mul_s, f[14]*mul_s, f[15]*mul_s);
            int64_t out_d = tile_id * D_PAD + d;
            *reinterpret_cast<uint2*>(tr_fp4 + tile_id * (D_PAD * TR_ROW_B) + swz_fp8<TR_ROW_B>(d, tb * 8)) = make_uint2(p0, p1);
            if constexpr (TRANS_SP4) {
                if ((tb & 1) == 0) sf_tr[out_d * (N_TB / 2) + (tb >> 1)] = static_cast<uint8_t>(sfb);
            } else {
                sf_tr[out_d * N_TB + tb] = static_cast<uint8_t>(sfb);
            }
        }
    }
}

#define DEF_PACK_NVFP4(NAME, TR, DP, TAIL, ER, ET, SP4) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* src, uint8_t* rfp4, uint8_t* sfr, uint8_t* rfp8, uint8_t* sf8, \
    uint8_t* tfp4, uint8_t* sft, \
    const __nv_bfloat16* O_in, const float* LSE_log2, const __nv_bfloat16* sink, \
    float* Delta_out, float* d_sink_f32, const float* do_scale_pair, \
    int T, int H, int D_in \
) { attn_pack_nvfp4_impl<TR, DP, TAIL, ER, ET, SP4>(src, rfp4, sfr, rfp8, sf8, tfp4, sft, O_in, LSE_log2, sink, Delta_out, d_sink_f32, do_scale_pair, T, H, D_in); }

// Flat Row-Major Quantizer for Gather-Sparse KV: [N_rows, D_in] BF16 -> NVFP4 (+ optional MXFP8-64 tail)
// Grid: (cdiv(N_rows * (D_PAD/16), 256), 1, 1), Block: (256, 1, 1)
template <int D_PAD, int HIGH_PREC_TAIL>
__device__ __forceinline__ void attn_flat_quant_nvfp4_impl(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sf4,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sf8,
    int N_rows, int D_in
) {
    constexpr int D_FP4 = D_PAD - HIGH_PREC_TAIL;
    constexpr int N_BLK16 = D_PAD / 16;
    constexpr int FP4_B16 = D_FP4 / 16;
    int64_t idx = (int64_t)blockIdx.x * 256 + threadIdx.x;
    int64_t tot = (int64_t)N_rows * N_BLK16;
    bool in_b = (idx < tot);
    int64_t r  = in_b ? (idx / N_BLK16) : 0;
    int db     = in_b ? (int)(idx - r * N_BLK16) : 0;
    int c0     = db * 16;

    uint32_t u[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (in_b) {
        const __nv_bfloat16* rp = src + r * D_in;
        if (c0 + 16 <= D_in && ((((uintptr_t)(rp + c0)) & 15u) == 0u)) {
            uint4 v0 = *reinterpret_cast<const uint4*>(rp + c0);
            uint4 v1 = *reinterpret_cast<const uint4*>(rp + c0 + 8);
            u[0] = v0.x; u[1] = v0.y; u[2] = v0.z; u[3] = v0.w;
            u[4] = v1.x; u[5] = v1.y; u[6] = v1.z; u[7] = v1.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint16_t lo = (c0 + 2 * i < D_in)     ? __bfloat16_as_ushort(rp[c0 + 2 * i])     : 0u;
                uint16_t hi = (c0 + 2 * i + 1 < D_in) ? __bfloat16_as_ushort(rp[c0 + 2 * i + 1]) : 0u;
                u[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
            }
        }
    }
    float f[16];
    #pragma unroll
    for (int i = 0; i < 8; ++i) bf16x2_to_f32x2(u[i], f[2 * i], f[2 * i + 1]);
    float am16 = fmaxf(
        attn_amax8_f32(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]),
        attn_amax8_f32(f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15])
    );
    float am32 = (HIGH_PREC_TAIL > 0) ? attn_bfly_max_1_f32(am16) : am16;
    if (!in_b) return;
    if constexpr (HIGH_PREC_TAIL > 0) {
        if (db >= FP4_B16) {
            uint32_t sfb8; float inv8;
            ue8m0_scale_from_amax_fp8(am32, sfb8, inv8);
            uint32_t q0 = cvt_f32x4_to_e4m3x4_u32(f[0]*inv8,  f[1]*inv8,  f[2]*inv8,  f[3]*inv8);
            uint32_t q1 = cvt_f32x4_to_e4m3x4_u32(f[4]*inv8,  f[5]*inv8,  f[6]*inv8,  f[7]*inv8);
            uint32_t q2 = cvt_f32x4_to_e4m3x4_u32(f[8]*inv8,  f[9]*inv8,  f[10]*inv8, f[11]*inv8);
            uint32_t q3 = cvt_f32x4_to_e4m3x4_u32(f[12]*inv8, f[13]*inv8, f[14]*inv8, f[15]*inv8);
            int db8 = db - FP4_B16;
            *reinterpret_cast<uint4*>(out_fp8 + r * HIGH_PREC_TAIL + db8 * 16) = make_uint4(q0, q1, q2, q3);
            if ((db8 & 1) == 0) out_sf8[r * 4 + (db8 >> 1)] = static_cast<uint8_t>(sfb8);
            return;
        }
    }
    uint32_t sfb; float inv_s;
    ue4m3_scale_from_amax(am16, sfb, inv_s);
    uint32_t p0 = cvt_f32x8_to_e2m1x8_u32(f[0]*inv_s, f[1]*inv_s, f[2]*inv_s, f[3]*inv_s, f[4]*inv_s, f[5]*inv_s, f[6]*inv_s, f[7]*inv_s);
    uint32_t p1 = cvt_f32x8_to_e2m1x8_u32(f[8]*inv_s, f[9]*inv_s, f[10]*inv_s, f[11]*inv_s, f[12]*inv_s, f[13]*inv_s, f[14]*inv_s, f[15]*inv_s);
    *reinterpret_cast<uint2*>(out_fp4 + r * (D_FP4 / 2) + db * 8) = make_uint2(p0, p1);
    out_sf4[r * FP4_B16 + db] = static_cast<uint8_t>(sfb);
}
