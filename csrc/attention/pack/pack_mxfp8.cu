// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

// MXFP8 Tile-Pack + Quant + Transpose (TILE_R=64, D_PAD=128; E4M3 + UE8M0 block-32)
template <int TILE_R, int D_PAD, bool EMIT_ROW, bool EMIT_TRANS>
__device__ __forceinline__ void attn_pack_mxfp8_impl(
    const __nv_bfloat16* __restrict__ src,   // [T, H, D_in]
    uint8_t* __restrict__ row_fp8,           // [n_tiles * H * TILE_R, D_PAD]
    uint8_t* __restrict__ sf_row,            // [n_tiles * H * TILE_R, D_PAD/32]
    uint8_t* __restrict__ tr_fp8,            // [n_tiles * H * D_PAD, TILE_R]
    uint8_t* __restrict__ sf_tr,             // [n_tiles * H * D_PAD, TILE_R/32]
    int T, int H, int D_in
) {
    constexpr int N_BLK32 = D_PAD / 32;
    constexpr int SBUF_STR = D_PAD + 8;
    __shared__ __align__(16) uint16_t s_buf[EMIT_TRANS ? (TILE_R * SBUF_STR) : 16];

    int tile = blockIdx.x;
    int h    = blockIdx.y;
    int tid  = threadIdx.x;
    int64_t tile_id = (int64_t)h * gridDim.x + tile;
    int tok0 = tile * TILE_R;
    int tok_len = T - tok0;
    if (tok_len > TILE_R) tok_len = TILE_R;
    if (tok_len < 0) tok_len = 0;

    int tot_b32 = TILE_R * N_BLK32;
    for (int idx = tid; idx < tot_b32; idx += 256) {
        int r  = idx / N_BLK32;
        int b  = idx - r * N_BLK32;
        int c0 = b * 32;
        float f[32];
        if (r < tok_len) {
            const __nv_bfloat16* rp = src + ((int64_t)(tok0 + r) * H + h) * D_in;
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                uint16_t bits = (c0 + i < D_in) ? __bfloat16_as_ushort(rp[c0 + i]) : 0u;
                if constexpr (EMIT_TRANS) s_buf[r * SBUF_STR + c0 + i] = bits;
                f[i] = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 32; ++i) {
                if constexpr (EMIT_TRANS) s_buf[r * SBUF_STR + c0 + i] = 0u;
                f[i] = 0.0f;
            }
        }
        if constexpr (EMIT_ROW) {
            float am0 = attn_amax8_f32(f[0],  f[1],  f[2],  f[3],  f[4],  f[5],  f[6],  f[7]);
            float am1 = attn_amax8_f32(f[8],  f[9],  f[10], f[11], f[12], f[13], f[14], f[15]);
            float am2 = attn_amax8_f32(f[16], f[17], f[18], f[19], f[20], f[21], f[22], f[23]);
            float am3 = attn_amax8_f32(f[24], f[25], f[26], f[27], f[28], f[29], f[30], f[31]);
            float am = fmaxf(fmaxf(am0, am1), fmaxf(am2, am3));
            uint32_t sfb; float inv_s;
            ue8m0_scale_from_amax_fp8(am, sfb, inv_s);
            u32x8 out8;
            out8.x0 = cvt_f32x4_to_e4m3x4_u32(f[0]*inv_s,  f[1]*inv_s,  f[2]*inv_s,  f[3]*inv_s);
            out8.x1 = cvt_f32x4_to_e4m3x4_u32(f[4]*inv_s,  f[5]*inv_s,  f[6]*inv_s,  f[7]*inv_s);
            out8.x2 = cvt_f32x4_to_e4m3x4_u32(f[8]*inv_s,  f[9]*inv_s,  f[10]*inv_s, f[11]*inv_s);
            out8.x3 = cvt_f32x4_to_e4m3x4_u32(f[12]*inv_s, f[13]*inv_s, f[14]*inv_s, f[15]*inv_s);
            out8.x4 = cvt_f32x4_to_e4m3x4_u32(f[16]*inv_s, f[17]*inv_s, f[18]*inv_s, f[19]*inv_s);
            out8.x5 = cvt_f32x4_to_e4m3x4_u32(f[20]*inv_s, f[21]*inv_s, f[22]*inv_s, f[23]*inv_s);
            out8.x6 = cvt_f32x4_to_e4m3x4_u32(f[24]*inv_s, f[25]*inv_s, f[26]*inv_s, f[27]*inv_s);
            out8.x7 = cvt_f32x4_to_e4m3x4_u32(f[28]*inv_s, f[29]*inv_s, f[30]*inv_s, f[31]*inv_s);
            int64_t out_r = tile_id * TILE_R + r;
            st_global_256_ef(row_fp8 + out_r * D_PAD + c0, out8);
            sf_row[out_r * N_BLK32 + b] = static_cast<uint8_t>(sfb);
        }
    }

    if constexpr (EMIT_TRANS) {
        __syncthreads();
        constexpr int N_TB = TILE_R / 32;
        int tot_tr = D_PAD * N_TB;
        for (int idx = tid; idx < tot_tr; idx += 256) {
            int d  = idx / N_TB;
            int tb = idx - d * N_TB;
            float f[32];
            #pragma unroll
            for (int j = 0; j < 32; ++j) {
                uint16_t bits = s_buf[(tb * 32 + j) * SBUF_STR + d];
                f[j] = __uint_as_float(static_cast<uint32_t>(bits) << 16);
            }
            float am0 = attn_amax8_f32(f[0],  f[1],  f[2],  f[3],  f[4],  f[5],  f[6],  f[7]);
            float am1 = attn_amax8_f32(f[8],  f[9],  f[10], f[11], f[12], f[13], f[14], f[15]);
            float am2 = attn_amax8_f32(f[16], f[17], f[18], f[19], f[20], f[21], f[22], f[23]);
            float am3 = attn_amax8_f32(f[24], f[25], f[26], f[27], f[28], f[29], f[30], f[31]);
            float am = fmaxf(fmaxf(am0, am1), fmaxf(am2, am3));
            uint32_t sfb; float inv_s;
            ue8m0_scale_from_amax_fp8(am, sfb, inv_s);
            u32x8 out8;
            out8.x0 = cvt_f32x4_to_e4m3x4_u32(f[0]*inv_s,  f[1]*inv_s,  f[2]*inv_s,  f[3]*inv_s);
            out8.x1 = cvt_f32x4_to_e4m3x4_u32(f[4]*inv_s,  f[5]*inv_s,  f[6]*inv_s,  f[7]*inv_s);
            out8.x2 = cvt_f32x4_to_e4m3x4_u32(f[8]*inv_s,  f[9]*inv_s,  f[10]*inv_s, f[11]*inv_s);
            out8.x3 = cvt_f32x4_to_e4m3x4_u32(f[12]*inv_s, f[13]*inv_s, f[14]*inv_s, f[15]*inv_s);
            out8.x4 = cvt_f32x4_to_e4m3x4_u32(f[16]*inv_s, f[17]*inv_s, f[18]*inv_s, f[19]*inv_s);
            out8.x5 = cvt_f32x4_to_e4m3x4_u32(f[20]*inv_s, f[21]*inv_s, f[22]*inv_s, f[23]*inv_s);
            out8.x6 = cvt_f32x4_to_e4m3x4_u32(f[24]*inv_s, f[25]*inv_s, f[26]*inv_s, f[27]*inv_s);
            out8.x7 = cvt_f32x4_to_e4m3x4_u32(f[28]*inv_s, f[29]*inv_s, f[30]*inv_s, f[31]*inv_s);
            int64_t out_d = tile_id * D_PAD + d;
            st_global_256_ef(tr_fp8 + out_d * TILE_R + tb * 32, out8);
            sf_tr[out_d * N_TB + tb] = static_cast<uint8_t>(sfb);
        }
    }
}

extern "C" __global__ void mt_attn_pack_mxfp8_r_64x128(
    const __nv_bfloat16* s, uint8_t* r, uint8_t* sr, uint8_t* t, uint8_t* st, int T, int H, int D_in
) { attn_pack_mxfp8_impl<64, 128, true, false>(s, r, sr, t, st, T, H, D_in); }

extern "C" __global__ void mt_attn_pack_mxfp8_t_64x128(
    const __nv_bfloat16* s, uint8_t* r, uint8_t* sr, uint8_t* t, uint8_t* st, int T, int H, int D_in
) { attn_pack_mxfp8_impl<64, 128, false, true>(s, r, sr, t, st, T, H, D_in); }

extern "C" __global__ void mt_attn_pack_mxfp8_rt_64x128(
    const __nv_bfloat16* s, uint8_t* r, uint8_t* sr, uint8_t* t, uint8_t* st, int T, int H, int D_in
) { attn_pack_mxfp8_impl<64, 128, true, true>(s, r, sr, t, st, T, H, D_in); }
