// SM121A (Blackwell GB10) Fused Residual-Add + RMSNorm + Direct Block-16 Quantization (NVFP4/MXFP8/MXFP6/MXFP4/BF16).
// Eliminates the intermediate BF16 activation round-trip before linear projections. Strict 0-spill SM121A.
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant_blk.cuh"
#include "common/reduce.cuh"

// Single-pass register-cached (for D <= 4096) or 2-pass L2-streaming Fused Res+RMSNorm -> Direct Quant Output.
// Grid: (rows,), Block: (tpb,) where tpb in {32, 128, 256}
extern "C" __global__ void mt_res_rmsnorm_quant_fwd(
    const __nv_bfloat16* __restrict__ x,          // [rows, D]
    const __nv_bfloat16* __restrict__ residual,   // [rows, D] or nullptr
    const __nv_bfloat16* __restrict__ norm_w,     // [D]
    __nv_bfloat16* __restrict__ res_out,          // [rows, D] (written when residual != nullptr)
    uint8_t* __restrict__ y_data,                 // packed quantized output (or BF16 if out_fmt == 0)
    uint8_t* __restrict__ y_scales,               // [rows, D/16] (nullptr if out_fmt == 0)
    float* __restrict__ inv_rms_out,              // [rows] (optional)
    int64_t rows, int D, int out_fmt, float eps, float w_offset
) {
    int64_t r = blockIdx.x;
    if (r >= rows) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_blk = D >> 4;
    int rem_start = n_blk << 4;
    float inv_D = 1.0f / static_cast<float>(D);

    const __nv_bfloat16* xr = x + r * D;
    const __nv_bfloat16* rr = (residual != nullptr) ? (residual + r * D) : nullptr;
    __nv_bfloat16* ro = (res_out != nullptr) ? (res_out + r * D) : nullptr;

    // Fast 1-pass register-cached path when D <= bdim * 16 and D % 16 == 0
    if (n_blk <= bdim && rem_start == D) {
        float hv[16];
        float sq = 0.0f;
        if (tid < n_blk) {
            ptx_load_bf16x16(xr + tid * 16, hv);
            if (rr != nullptr) {
                float rv[16];
                ptx_load_bf16x16(rr + tid * 16, rv);
                #pragma unroll
                for (int i = 0; i < 16; ++i) hv[i] += rv[i];
                if (ro != nullptr) ptx_store_bf16x16(ro + tid * 16, hv);
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) sq = __fmaf_rn(hv[i], hv[i], sq);
        }
        sq = block_reduce_sum_1bar(sq);
        float ir = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
        if (tid == 0 && inv_rms_out != nullptr) inv_rms_out[r] = ir;

        if (tid < n_blk) {
            float wv[16], yv[16];
            ptx_unpack_bf16x16(ld_global_256_nc_safe(norm_w + tid * 16), wv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) yv[i] = hv[i] * ir * (wv[i] + w_offset);
            int64_t bi = r * n_blk + tid;
            ptx_store_quant_blk16(y_data, y_scales, bi, out_fmt, yv);
        }
        return;
    }

    // General L2-hot 2-pass path for large D > 4096 or non-16-multiple D
    float sq = 0.0f;
    for (int blk = tid; blk < n_blk; blk += bdim) {
        float hv[16];
        ptx_load_bf16x16(xr + blk * 16, hv);
        if (rr != nullptr) {
            float rv[16];
            ptx_load_bf16x16(rr + blk * 16, rv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) hv[i] += rv[i];
            if (ro != nullptr) ptx_store_bf16x16(ro + blk * 16, hv);
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) sq = __fmaf_rn(hv[i], hv[i], sq);
    }
    for (int c = rem_start + tid; c < D; c += bdim) {
        float h = __bfloat162float(xr[c]);
        if (rr != nullptr) {
            h += __bfloat162float(rr[c]);
            if (ro != nullptr) ro[c] = __float2bfloat16(h);
        }
        sq = __fmaf_rn(h, h, sq);
    }

    sq = block_reduce_sum_1bar(sq);
    float ir = fast_rsqrt_f32(__fmaf_rn(sq, inv_D, eps));
    if (tid == 0 && inv_rms_out != nullptr) inv_rms_out[r] = ir;

    const __nv_bfloat16* h_src = (ro != nullptr) ? ro : xr;
    for (int blk = tid; blk < n_blk; blk += bdim) {
        float hv[16], wv[16], yv[16];
        ptx_load_bf16x16(h_src + blk * 16, hv);
        ptx_unpack_bf16x16(ld_global_256_nc_safe(norm_w + blk * 16), wv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) yv[i] = hv[i] * ir * (wv[i] + w_offset);
        int64_t bi = r * n_blk + blk;
        ptx_store_quant_blk16(y_data, y_scales, bi, out_fmt, yv);
    }
    if (out_fmt == MT_QFMT_BF16) {
        __nv_bfloat16* yr = reinterpret_cast<__nv_bfloat16*>(y_data) + r * D;
        for (int c = rem_start + tid; c < D; c += bdim) {
            float h = __bfloat162float(h_src[c]);
            float wv = __bfloat162float(norm_w[c]) + w_offset;
            yr[c] = __float2bfloat16(h * ir * wv);
        }
    }
}

// Fast 256-bit block-16 dequantizer (MXFP8 / MXFP6 / NVFP4 / MXFP4 / BF16 -> BF16).
// Grid: (cdiv(n_blocks, 256),), Block: (256,)
extern "C" __global__ void mt_dequant_blk16_to_bf16(
    const uint8_t* __restrict__ data_ptr,
    const uint8_t* __restrict__ scale_ptr,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t n_blocks, int fmt
) {
    int64_t bi = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (bi >= n_blocks) return;
    float v[16];
    ptx_load_quant_blk16(data_ptr, scale_ptr, bi, fmt, v);
    ptx_store_bf16x16(dst_bf16 + bi * 16, v);
}
