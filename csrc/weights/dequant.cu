 // SM121A (Blackwell GB10) Native HF Source Dequantizers -> BF16 (FP8, NVFP4, MXFP4, FP6, MXFP8).
 // Zero spills, pure csrc/common/*.cuh primitives via weights_common.cuh.

#include "weights_common.cuh"

__device__ __forceinline__ float wq_read_scale(const void* ptr, int64_t idx, int mode) {
    if (mode == 0) return reinterpret_cast<const float*>(ptr)[idx];
    if (mode == 1) return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(ptr)[idx]);
    return __half2float(reinterpret_cast<const __half*>(ptr)[idx]);
}

extern "C" __global__ void mt_wq_dequant_fp8_to_bf16(
    const uint8_t* __restrict__ w_e4m3,
    const void* __restrict__ scale_inv,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t total_rows, int64_t K, int64_t s_cols,
    int64_t bm, int64_t bk, int64_t row_off, int64_t col_off,
    int64_t batch_rows, int64_t batch_s_rows, int scale_dtype_mode
) {
    int64_t row_blks = (K + 15) / 16;
    int64_t blk_idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (blk_idx >= total_rows * row_blks) return;

    int64_t r = blk_idx / row_blks;
    int64_t c = (blk_idx - r * row_blks) * 16;
    int64_t b = r / batch_rows;
    int64_t r_in_b = r - b * batch_rows;
    int64_t sr = (r_in_b + row_off) / bm;
    int64_t s_row_base = (b * batch_s_rows + sr) * s_cols;

    const uint8_t* w_row = w_e4m3 + r * K + c;
    __nv_bfloat16* d_row = dst_bf16 + r * K + c;

    if (c + 16 <= K) {
        int64_t sc0 = (c + col_off) / bk;
        int64_t sc1 = (c + 15 + col_off) / bk;
        if (sc0 == sc1) {
            float sc = wq_read_scale(scale_inv, s_row_base + sc0, scale_dtype_mode);
            u32x4 pk = ld_global_128_safe(w_row);
            u32x8 out;
            float f0, f1;
            dequant_e4m3x2_to_f32x2((uint16_t)(pk.x0 & 0xffffu), sc, f0, f1);
            out.x0 = f32x2_to_bf16x2(f0, f1);
            dequant_e4m3x2_to_f32x2((uint16_t)(pk.x0 >> 16),     sc, f0, f1);
            out.x1 = f32x2_to_bf16x2(f0, f1);
            dequant_e4m3x2_to_f32x2((uint16_t)(pk.x1 & 0xffffu), sc, f0, f1);
            out.x2 = f32x2_to_bf16x2(f0, f1);
            dequant_e4m3x2_to_f32x2((uint16_t)(pk.x1 >> 16),     sc, f0, f1);
            out.x3 = f32x2_to_bf16x2(f0, f1);
            dequant_e4m3x2_to_f32x2((uint16_t)(pk.x2 & 0xffffu), sc, f0, f1);
            out.x4 = f32x2_to_bf16x2(f0, f1);
            dequant_e4m3x2_to_f32x2((uint16_t)(pk.x2 >> 16),     sc, f0, f1);
            out.x5 = f32x2_to_bf16x2(f0, f1);
            dequant_e4m3x2_to_f32x2((uint16_t)(pk.x3 & 0xffffu), sc, f0, f1);
            out.x6 = f32x2_to_bf16x2(f0, f1);
            dequant_e4m3x2_to_f32x2((uint16_t)(pk.x3 >> 16),     sc, f0, f1);
            out.x7 = f32x2_to_bf16x2(f0, f1);
            st_global_256_safe(d_row, out);
            return;
        }
    }

    int64_t lim = (c + 16 <= K) ? 16 : (K - c);
    for (int64_t k = 0; k < lim; ++k) {
        int64_t sc_col = (c + k + col_off) / bk;
        float sc = wq_read_scale(scale_inv, s_row_base + sc_col, scale_dtype_mode);
        d_row[k] = __float2bfloat16(ptx_dequant_e4m3_one(w_row[k]) * sc);
    }
}

extern "C" __global__ void mt_wq_dequant_nvfp4_to_bf16(
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t N, float tensor_scale
) {
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base >= N) return;
    float sc = ptx_decode_ue4m3(q_scale[blk]) * tensor_scale;
    if (base + 16 <= N) {
        wq_store_e2m1_bf16_shadow(dst_bf16, base, N, ld_global_64_safe(q_data + blk * 8), sc);
    } else {
        const uint8_t* qp = q_data + blk * 8;
        int64_t rem = N - base;
        for (int64_t j = 0; j < rem; j += 2) {
            float f0, f1;
            ptx_dequant_e2m1x2(qp[j >> 1], sc, f0, f1);
            dst_bf16[base + j] = __float2bfloat16(f0);
            if (j + 1 < rem) dst_bf16[base + j + 1] = __float2bfloat16(f1);
        }
    }
}

extern "C" __global__ void mt_wq_dequant_mxfp4_to_bf16(
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t N, int block_size
) {
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (block_size == 32) {
        int64_t base = blk * 32;
        if (base >= N) return;
        float sc = ptx_decode_ue8m0_ocp(q_scale[blk]);
        const uint8_t* qp = q_data + blk * 16;
        if (base + 32 <= N) {
            u32x4 pk = ld_global_128_safe(qp);
            uint64_t lo = (uint64_t)pk.x0 | ((uint64_t)pk.x1 << 32);
            uint64_t hi = (uint64_t)pk.x2 | ((uint64_t)pk.x3 << 32);
            wq_store_e2m1_bf16_shadow(dst_bf16, base, N, lo, sc);
            wq_store_e2m1_bf16_shadow(dst_bf16, base + 16, N, hi, sc);
        } else {
            int64_t rem = N - base;
            for (int64_t j = 0; j < rem; j += 2) {
                float f0, f1;
                ptx_dequant_e2m1x2(qp[j >> 1], sc, f0, f1);
                dst_bf16[base + j] = __float2bfloat16(f0);
                if (j + 1 < rem) dst_bf16[base + j + 1] = __float2bfloat16(f1);
            }
        }
    } else {
        int64_t base = blk * 16;
        if (base >= N) return;
        float sc = ptx_decode_ue8m0_ocp(q_scale[blk]);
        const uint8_t* qp = q_data + blk * 8;
        if (base + 16 <= N) {
            wq_store_e2m1_bf16_shadow(dst_bf16, base, N, ld_global_64_safe(qp), sc);
        } else {
            int64_t rem = N - base;
            for (int64_t j = 0; j < rem; j += 2) {
                float f0, f1;
                ptx_dequant_e2m1x2(qp[j >> 1], sc, f0, f1);
                dst_bf16[base + j] = __float2bfloat16(f0);
                if (j + 1 < rem) dst_bf16[base + j + 1] = __float2bfloat16(f1);
            }
        }
    }
}

extern "C" __global__ void mt_wq_dequant_fp6_e2m3_to_bf16(
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t N, float tensor_scale
) {
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base >= N) return;
    float sc = ptx_decode_ue4m3(q_scale[blk]) * tensor_scale;
    const uint8_t* pb = q_data + blk * 12;
    uint32_t w0 = (uint32_t)pb[0] | ((uint32_t)pb[1] << 8) | ((uint32_t)pb[2] << 16) | ((uint32_t)pb[3] << 24);
    uint32_t w1 = (uint32_t)pb[4] | ((uint32_t)pb[5] << 8) | ((uint32_t)pb[6] << 16) | ((uint32_t)pb[7] << 24);
    uint32_t w2 = (uint32_t)pb[8] | ((uint32_t)pb[9] << 8) | ((uint32_t)pb[10] << 16) | ((uint32_t)pb[11] << 24);
    uint32_t p0 = w0 & 0x00ffffffu;
    uint32_t p1 = (w0 >> 24) | ((w1 & 0x0000ffffu) << 8);
    uint32_t p2 = (w1 >> 16) | ((w2 & 0x000000ffu) << 16);
    uint32_t p3 = (w2 >> 8);

    auto dec2 = [&](uint32_t p24, int shift, float& a, float& b) {
        uint16_t h = (uint16_t)(((p24 >> shift) & 0x3fu) | (((p24 >> (shift + 6)) & 0x3fu) << 8));
        ptx_dequant_e2m3x2(h, sc, a, b);
    };
    float f0, f1;
    if (base + 16 <= N) {
        u32x8 out;
        dec2(p0, 0,  f0, f1);
        out.x0 = f32x2_to_bf16x2(f0, f1);
        dec2(p0, 12, f0, f1);
        out.x1 = f32x2_to_bf16x2(f0, f1);
        dec2(p1, 0,  f0, f1);
        out.x2 = f32x2_to_bf16x2(f0, f1);
        dec2(p1, 12, f0, f1);
        out.x3 = f32x2_to_bf16x2(f0, f1);
        dec2(p2, 0,  f0, f1);
        out.x4 = f32x2_to_bf16x2(f0, f1);
        dec2(p2, 12, f0, f1);
        out.x5 = f32x2_to_bf16x2(f0, f1);
        dec2(p3, 0,  f0, f1);
        out.x6 = f32x2_to_bf16x2(f0, f1);
        dec2(p3, 12, f0, f1);
        out.x7 = f32x2_to_bf16x2(f0, f1);
        st_global_256_safe(dst_bf16 + base, out);
    } else {
        int64_t rem = N - base;
        float tmp0, tmp1;
        dec2(p0, 0,  tmp0, tmp1);
        if (rem > 0) dst_bf16[base+0] = __float2bfloat16(tmp0);
        if (rem > 1) dst_bf16[base+1] = __float2bfloat16(tmp1);
        dec2(p0, 12, tmp0, tmp1);
        if (rem > 2) dst_bf16[base+2] = __float2bfloat16(tmp0);
        if (rem > 3) dst_bf16[base+3] = __float2bfloat16(tmp1);
        dec2(p1, 0,  tmp0, tmp1);
        if (rem > 4) dst_bf16[base+4] = __float2bfloat16(tmp0);
        if (rem > 5) dst_bf16[base+5] = __float2bfloat16(tmp1);
        dec2(p1, 12, tmp0, tmp1);
        if (rem > 6) dst_bf16[base+6] = __float2bfloat16(tmp0);
        if (rem > 7) dst_bf16[base+7] = __float2bfloat16(tmp1);
        dec2(p2, 0,  tmp0, tmp1);
        if (rem > 8) dst_bf16[base+8] = __float2bfloat16(tmp0);
        if (rem > 9) dst_bf16[base+9] = __float2bfloat16(tmp1);
        dec2(p2, 12, tmp0, tmp1);
        if (rem > 10) dst_bf16[base+10] = __float2bfloat16(tmp0);
        if (rem > 11) dst_bf16[base+11] = __float2bfloat16(tmp1);
        dec2(p3, 0,  tmp0, tmp1);
        if (rem > 12) dst_bf16[base+12] = __float2bfloat16(tmp0);
        if (rem > 13) dst_bf16[base+13] = __float2bfloat16(tmp1);
        dec2(p3, 12, tmp0, tmp1);
        if (rem > 14) dst_bf16[base+14] = __float2bfloat16(tmp0);
        if (rem > 15) dst_bf16[base+15] = __float2bfloat16(tmp1);
    }
}

extern "C" __global__ void mt_wq_dequant_mxfp8_to_bf16(
    const uint8_t* __restrict__ q_data,
    const uint8_t* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t N, int block_size
) {
    int64_t g16 = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = g16 * 16;
    if (base >= N) return;
    int64_t s_idx = (block_size == 32) ? (g16 >> 1) : g16;
    float sc = decode_ue8m0(q_scale[s_idx]);
    const uint8_t* qp = q_data + base;
    if (base + 16 <= N) {
        u32x4 pk = ld_global_128_safe(qp);
        u32x8 out;
        float f0, f1;
        dequant_e4m3x2_to_f32x2((uint16_t)(pk.x0 & 0xffffu), sc, f0, f1);
        out.x0 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(pk.x0 >> 16),     sc, f0, f1);
        out.x1 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(pk.x1 & 0xffffu), sc, f0, f1);
        out.x2 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(pk.x1 >> 16),     sc, f0, f1);
        out.x3 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(pk.x2 & 0xffffu), sc, f0, f1);
        out.x4 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(pk.x2 >> 16),     sc, f0, f1);
        out.x5 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(pk.x3 & 0xffffu), sc, f0, f1);
        out.x6 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(pk.x3 >> 16),     sc, f0, f1);
        out.x7 = f32x2_to_bf16x2(f0, f1);
        st_global_256_safe(dst_bf16 + base, out);
    } else {
        int64_t rem = N - base;
        for (int64_t j = 0; j < rem; ++j) {
            dst_bf16[base + j] = __float2bfloat16(ptx_dequant_e4m3_one(qp[j]) * sc);
        }
    }
}
