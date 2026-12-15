// SM121A (Blackwell GB10) Fused Dual Q/K RMSNorm + `.2pi` NeoX RoPE -> ATTN NVFP4 Pack (Row + Optional Transposed).
// Eliminates BF16 Q_r/K_r DRAM write + re-read (and arena allocation when outputs are dead) for dense d64/d128 NVFP4 ATTN.
// Zero duplicated PTX: reuses csrc/attention/attn_common.cuh, csrc/common/ptx/ptx_math.cuh, csrc/common/reduce.cuh.
// Bit-exact with unfused mt_qk_norm_rope_fwd + mt_attn_pack_nvfp4_{r,rt}_128x{64,128}. Strict 0B register spills.
#include <cuda_bf16.h>
#include <math.h>
#include <stdint.h>
#include "attention/attn_common.cuh"
#include "common/ptx/ptx_math.cuh"
#include "common/reduce.cuh"

// Grid: (Hq + Hkv, cdiv(T, 128), 1), Block: (256, 1, 1)
template <int D_PAD, bool EMIT_TRANS>
__device__ __forceinline__ void qk_norm_rope_pack_nvfp4_impl(
    const __nv_bfloat16* __restrict__ q_in,
    const __nv_bfloat16* __restrict__ k_in,
    const __nv_bfloat16* __restrict__ qw,
    const __nv_bfloat16* __restrict__ kw,
    const int32_t* __restrict__ pos_ids,
    const double* __restrict__ inv_freq_over_2pi,
    __nv_bfloat16* __restrict__ q_bf16_out,   // optional (nullptr if dead!)
    __nv_bfloat16* __restrict__ k_bf16_out,   // optional (nullptr if dead!)
    float* __restrict__ q_inv_rms,
    float* __restrict__ k_inv_rms,
    uint8_t* __restrict__ q_fp4,
    uint8_t* __restrict__ sfq,
    uint8_t* __restrict__ qt_fp4,
    uint8_t* __restrict__ sfqt,
    uint8_t* __restrict__ k_fp4,
    uint8_t* __restrict__ sfk,
    uint8_t* __restrict__ kt_fp4,
    uint8_t* __restrict__ sfkt,
    int T, int Hq, int Hkv, float eps, float w_offset
) {
    static_assert(D_PAD == 64 || D_PAD == 128, "Fused QK-Norm-RoPE NVFP4 pack supports d64 and d128");
    constexpr int TILE_R   = 128;
    constexpr int SBUF_STR = D_PAD + 8;
    constexpr int N_BLK16  = D_PAD / 16;
    constexpr int ROW_STEP = 256 / N_BLK16; // 64 (d64) or 32 (d128)

    __shared__ __align__(16) uint16_t s_buf[TILE_R * SBUF_STR];
    __shared__ int32_t s_pos[TILE_R];

    int h_glob  = static_cast<int>(blockIdx.x);
    int tile    = static_cast<int>(blockIdx.y);
    int n_tiles = static_cast<int>(gridDim.y);
    int tid     = static_cast<int>(threadIdx.x);
    int wid     = tid >> 5;
    int lane    = tid & 31;

    bool is_q = (h_glob < Hq);
    int h     = is_q ? h_glob : (h_glob - Hq);
    int H_cur = is_q ? Hq : Hkv;
    if (h >= H_cur) return;

    int tok0    = tile * TILE_R;
    int tok_len = T - tok0;
    if (tok_len > TILE_R) tok_len = TILE_R;
    if (tok_len < 0) tok_len = 0;

    if (tid < TILE_R) {
        int t = tok0 + tid;
        s_pos[tid] = (t < T) ? ((pos_ids != nullptr) ? pos_ids[t] : t) : 0;
    }
    __syncthreads();

    const __nv_bfloat16* src_base  = is_q ? q_in : k_in;
    const __nv_bfloat16* nw_ptr    = is_q ? qw : kw;
    __nv_bfloat16* bf16_base       = is_q ? q_bf16_out : k_bf16_out;
    float* ir_base                 = is_q ? q_inv_rms : k_inv_rms;
    uint8_t* row_fp4               = is_q ? q_fp4 : k_fp4;
    uint8_t* sf_row                = is_q ? sfq : sfk;
    uint8_t* tr_fp4                = is_q ? qt_fp4 : kt_fp4;
    uint8_t* sf_tr                 = is_q ? sfqt : sfkt;
    int64_t tile_id                = static_cast<int64_t>(h) * n_tiles + tile;

    // Phase 1: Dual QK-RMSNorm + `.2pi` NeoX RoPE in registers -> stage exact BF16 bits into s_buf (+ optional BF16 DRAM)
    if constexpr (D_PAD == 128) {
        int p0 = lane << 1;
        int p1 = p0 + 1;
        double if0 = inv_freq_over_2pi[p0];
        double if1 = inv_freq_over_2pi[p1];
        float nw0 = 0.0f, nw1 = 0.0f, nw2 = 0.0f, nw3 = 0.0f;
        if (nw_ptr != nullptr) {
            nw0 = __bfloat162float(nw_ptr[p0])      + w_offset;
            nw1 = __bfloat162float(nw_ptr[p1])      + w_offset;
            nw2 = __bfloat162float(nw_ptr[64 + p0]) + w_offset;
            nw3 = __bfloat162float(nw_ptr[64 + p1]) + w_offset;
        }
        bool aligned_src = (((reinterpret_cast<uintptr_t>(src_base) & 3u) == 0u));
        bool aligned_dst = (bf16_base != nullptr) && (((reinterpret_cast<uintptr_t>(bf16_base) & 3u) == 0u));

        #pragma unroll 1
        for (int r = wid; r < TILE_R; r += 8) {
            uint32_t u0 = 0u, u1 = 0u;
            if (r < tok_len) {
                int64_t th_off = static_cast<int64_t>(tok0 + r) * H_cur + h;
                const __nv_bfloat16* sp = src_base + th_off * 128;
                float x0, x1, y0, y1;
                if (aligned_src) {
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(sp);
                    bf16x2_to_f32x2(s32[lane],      x0, x1);
                    bf16x2_to_f32x2(s32[32 + lane], y0, y1);
                } else {
                    x0 = __bfloat162float(sp[p0]);      x1 = __bfloat162float(sp[p1]);
                    y0 = __bfloat162float(sp[64 + p0]); y1 = __bfloat162float(sp[64 + p1]);
                }
                if (nw_ptr != nullptr) {
                    float sq = warp_reduce_sum(__fmaf_rn(x0, x0, __fmaf_rn(x1, x1, __fmaf_rn(y0, y0, y1 * y1))));
                    float ir = fast_rsqrt_f32(sq * (1.0f / 128.0f) + eps);
                    if (lane == 0 && ir_base != nullptr) ir_base[th_off] = ir;
                    x0 *= ir * nw0; x1 *= ir * nw1;
                    y0 *= ir * nw2; y1 *= ir * nw3;
                }
                double dpos = static_cast<double>(s_pos[r]);
                double cyc0 = dpos * if0; cyc0 -= floor(cyc0);
                double cyc1 = dpos * if1; cyc1 -= floor(cyc1);
                float c0 = fast_cos_2pi_f32(static_cast<float>(cyc0));
                float s0 = fast_sin_2pi_f32(static_cast<float>(cyc0));
                float c1 = fast_cos_2pi_f32(static_cast<float>(cyc1));
                float s1 = fast_sin_2pi_f32(static_cast<float>(cyc1));
                u0 = f32x2_to_bf16x2(__fmaf_rn(x0, c0, -y0 * s0), __fmaf_rn(x1, c1, -y1 * s1));
                u1 = f32x2_to_bf16x2(__fmaf_rn(x0, s0,  y0 * c0), __fmaf_rn(x1, s1,  y1 * c1));
                if (bf16_base != nullptr) {
                    __nv_bfloat16* dp = bf16_base + th_off * 128;
                    if (aligned_dst) {
                        uint32_t* d32 = reinterpret_cast<uint32_t*>(dp);
                        d32[lane] = u0;
                        d32[32 + lane] = u1;
                    } else {
                        dp[p0]      = __ushort_as_bfloat16(static_cast<uint16_t>(u0 & 0xffffu));
                        dp[p1]      = __ushort_as_bfloat16(static_cast<uint16_t>(u0 >> 16));
                        dp[64 + p0] = __ushort_as_bfloat16(static_cast<uint16_t>(u1 & 0xffffu));
                        dp[64 + p1] = __ushort_as_bfloat16(static_cast<uint16_t>(u1 >> 16));
                    }
                }
            }
            *reinterpret_cast<uint32_t*>(&s_buf[r * SBUF_STR + p0])      = u0;
            *reinterpret_cast<uint32_t*>(&s_buf[r * SBUF_STR + 64 + p0]) = u1;
        }
    } else {
        double if0 = inv_freq_over_2pi[lane];
        float nw0 = 0.0f, nw1 = 0.0f;
        if (nw_ptr != nullptr) {
            nw0 = __bfloat162float(nw_ptr[lane])      + w_offset;
            nw1 = __bfloat162float(nw_ptr[32 + lane]) + w_offset;
        }
        #pragma unroll 1
        for (int r = wid; r < TILE_R; r += 8) {
            uint16_t b0 = 0u, b1 = 0u;
            if (r < tok_len) {
                int64_t th_off = static_cast<int64_t>(tok0 + r) * H_cur + h;
                const __nv_bfloat16* sp = src_base + th_off * 64;
                float x0 = __bfloat162float(sp[lane]);
                float y0 = __bfloat162float(sp[32 + lane]);
                if (nw_ptr != nullptr) {
                    float sq = warp_reduce_sum(__fmaf_rn(x0, x0, y0 * y0));
                    float ir = fast_rsqrt_f32(sq * (1.0f / 64.0f) + eps);
                    if (lane == 0 && ir_base != nullptr) ir_base[th_off] = ir;
                    x0 *= ir * nw0;
                    y0 *= ir * nw1;
                }
                double cyc0 = static_cast<double>(s_pos[r]) * if0;
                cyc0 -= floor(cyc0);
                float c0 = fast_cos_2pi_f32(static_cast<float>(cyc0));
                float s0 = fast_sin_2pi_f32(static_cast<float>(cyc0));
                __nv_bfloat16 o0 = __float2bfloat16(__fmaf_rn(x0, c0, -y0 * s0));
                __nv_bfloat16 o1 = __float2bfloat16(__fmaf_rn(x0, s0,  y0 * c0));
                b0 = __bfloat16_as_ushort(o0);
                b1 = __bfloat16_as_ushort(o1);
                if (bf16_base != nullptr) {
                    __nv_bfloat16* dp = bf16_base + th_off * 64;
                    dp[lane]      = o0;
                    dp[32 + lane] = o1;
                }
            }
            s_buf[r * SBUF_STR + lane]      = b0;
            s_buf[r * SBUF_STR + 32 + lane] = b1;
        }
    }
    __syncthreads();

    // Phase 2: Row-major NVFP4 pack straight from SMEM s_buf (exact pack_nvfp4_common.cuh math & swz_fp8 layout)
    int r0 = (N_BLK16 == 4) ? (tid >> 2) : (tid >> 3);
    int db = (N_BLK16 == 4) ? (tid & 3)  : (tid & 7);
    int c0 = db * 16;

    #pragma unroll
    for (int r = r0; r < TILE_R; r += ROW_STEP) {
        const uint4* src4 = reinterpret_cast<const uint4*>(&s_buf[r * SBUF_STR + c0]);
        uint4 v0 = src4[0];
        uint4 v1 = src4[1];
        float f[16];
        bf16x2_to_f32x2(v0.x, f[0],  f[1]);  bf16x2_to_f32x2(v0.y, f[2],  f[3]);
        bf16x2_to_f32x2(v0.z, f[4],  f[5]);  bf16x2_to_f32x2(v0.w, f[6],  f[7]);
        bf16x2_to_f32x2(v1.x, f[8],  f[9]);  bf16x2_to_f32x2(v1.y, f[10], f[11]);
        bf16x2_to_f32x2(v1.z, f[12], f[13]); bf16x2_to_f32x2(v1.w, f[14], f[15]);

        float am16 = fmaxf(
            attn_amax8_f32(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]),
            attn_amax8_f32(f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15])
        );
        uint32_t sfb; float inv_s;
        ue4m3_scale_from_amax(am16, sfb, inv_s);
        uint32_t p0 = cvt_f32x8_to_e2m1x8_u32(f[0]*inv_s, f[1]*inv_s, f[2]*inv_s, f[3]*inv_s, f[4]*inv_s, f[5]*inv_s, f[6]*inv_s, f[7]*inv_s);
        uint32_t p1 = cvt_f32x8_to_e2m1x8_u32(f[8]*inv_s, f[9]*inv_s, f[10]*inv_s, f[11]*inv_s, f[12]*inv_s, f[13]*inv_s, f[14]*inv_s, f[15]*inv_s);
        int64_t r_off = (D_PAD == 64) ? static_cast<int64_t>(swz_fp8<32>(r, db * 8))
                                      : static_cast<int64_t>(swz_fp8<64>(r, db * 8));
        *reinterpret_cast<uint2*>(row_fp4 + tile_id * (TILE_R * (D_PAD / 2)) + r_off) = make_uint2(p0, p1);
        sf_row[(tile_id * TILE_R + r) * N_BLK16 + db] = static_cast<uint8_t>(sfb);
    }

    // Phase 3: Optional transposed NVFP4 pack straight from SMEM s_buf (for BWD_ATTN)
    if constexpr (EMIT_TRANS) {
        constexpr int N_TB     = TILE_R / 16; // 8
        constexpr int TR_ROW_B = TILE_R / 2;  // 64
        constexpr int TOT_TR   = D_PAD * N_TB;
        for (int idx = tid; idx < TOT_TR; idx += 256) {
            int d  = idx >> 3;
            int tb = idx & 7;
            float f[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                uint16_t bits = s_buf[(tb * 16 + j) * SBUF_STR + d];
                f[j] = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            }
            float am = fmaxf(
                attn_amax8_f32(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7]),
                attn_amax8_f32(f[8], f[9], f[10], f[11], f[12], f[13], f[14], f[15])
            );
            uint32_t sfb; float inv_s;
            ue4m3_scale_from_amax(am, sfb, inv_s);
            uint32_t p0 = cvt_f32x8_to_e2m1x8_u32(f[0]*inv_s, f[1]*inv_s, f[2]*inv_s, f[3]*inv_s, f[4]*inv_s, f[5]*inv_s, f[6]*inv_s, f[7]*inv_s);
            uint32_t p1 = cvt_f32x8_to_e2m1x8_u32(f[8]*inv_s, f[9]*inv_s, f[10]*inv_s, f[11]*inv_s, f[12]*inv_s, f[13]*inv_s, f[14]*inv_s, f[15]*inv_s);
            int64_t out_d = tile_id * D_PAD + d;
            *reinterpret_cast<uint2*>(tr_fp4 + tile_id * (D_PAD * TR_ROW_B) + swz_fp8<TR_ROW_B>(d, tb * 8)) = make_uint2(p0, p1);
            sf_tr[out_d * N_TB + tb] = static_cast<uint8_t>(sfb);
        }
    }
}

#define DEF_QK_ROPE_PACK(NAME, DP, ET) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* q_in, const __nv_bfloat16* k_in, \
    const __nv_bfloat16* qw, const __nv_bfloat16* kw, \
    const int32_t* pos_ids, const double* inv_freq_over_2pi, \
    __nv_bfloat16* q_bf16_out, __nv_bfloat16* k_bf16_out, \
    float* q_inv_rms, float* k_inv_rms, \
    uint8_t* q_fp4, uint8_t* sfq, uint8_t* qt_fp4, uint8_t* sfqt, \
    uint8_t* k_fp4, uint8_t* sfk, uint8_t* kt_fp4, uint8_t* sfkt, \
    int T, int Hq, int Hkv, float eps, float w_offset \
) { \
    qk_norm_rope_pack_nvfp4_impl<DP, ET>( \
        q_in, k_in, qw, kw, pos_ids, inv_freq_over_2pi, \
        q_bf16_out, k_bf16_out, q_inv_rms, k_inv_rms, \
        q_fp4, sfq, qt_fp4, sfqt, k_fp4, sfk, kt_fp4, sfkt, \
        T, Hq, Hkv, eps, w_offset \
    ); \
}

DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_r_d64,   64,  false)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_rt_d64,  64,  true)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_r_d128,  128, false)
DEF_QK_ROPE_PACK(mt_qk_norm_rope_pack_nvfp4_rt_d128, 128, true)
