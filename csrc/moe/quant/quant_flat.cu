// SM121A (Blackwell GB10) Zero-Sync On-GPU MoE Outer Scale Estimators &
// Coalesced 256-Bit LDG Flat Row Quantizers (Dense & 4:8-Sparse NVFP4).
#include "moe/moe_common.cuh"

__device__ __forceinline__ float moe_cta_amax_bf16(const __nv_bfloat16* ptr, int64_t n) {
    int tid = threadIdx.x;
    float mx = 0.0f;
    int64_t n2 = n >> 1;
    const uint32_t* p2 = reinterpret_cast<const uint32_t*>(ptr);
    if (n <= 262144) {
        for (int64_t i = tid; i < n2; i += 256) {
            float f0, f1;
            bf16x2_to_f32x2(p2[i], f0, f1);
            mx = fmaxf(mx, fmaxf(fabsf(f0), fabsf(f1)));
        }
        if (tid == 0 && (n & 1)) mx = fmaxf(mx, fabsf(__bfloat162float(ptr[n - 1])));
        return block_reduce_max_256(mx);
    }
    // 64 evenly-spaced coalesced 2 KB bursts (256 threads x 4 BF16 = 1024 BF16/burst = 65536 samples)
    int64_t n4 = n >> 2;
    int64_t chunk_stride = (n4 >= 64 * 256) ? (n4 / 64) : 256;
    #pragma unroll
    for (int s = 0; s < 64; ++s) {
        int64_t idx4 = static_cast<int64_t>(s) * chunk_stride + tid;
        if (idx4 < n4) {
            uint32_t v0, v1;
            ld_global_64(ptr + (idx4 << 2), v0, v1);
            float f0, f1, f2, f3;
            bf16x2_to_f32x2(v0, f0, f1);
            bf16x2_to_f32x2(v1, f2, f3);
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))));
        }
    }
    float best = block_reduce_max_256(mx);
    if (best > 0.0f) return best * 1.5f;
    mx = 0.0f;
    for (int64_t i = tid; i < n2; i += 256) {
        float f0, f1;
        bf16x2_to_f32x2(p2[i], f0, f1);
        mx = fmaxf(mx, fmaxf(fabsf(f0), fabsf(f1)));
    }
    if (tid == 0 && (n & 1)) mx = fmaxf(mx, fabsf(__bfloat162float(ptr[n - 1])));
    return block_reduce_max_256(mx);
}

// scales[0..5]: amax_W1, sW1, inv_sW1, amax_W2, sW2, inv_sW2
extern "C" __global__ void mt_moe_compute_scales_w(
    const __nv_bfloat16* __restrict__ w_gate,
    const __nv_bfloat16* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ w_down,
    float* __restrict__ scales,
    int64_t n_w1_half, int64_t n_w2
) {
    float am_g = moe_cta_amax_bf16(w_gate, n_w1_half);
    float am_u = moe_cta_amax_bf16(w_up, n_w1_half);
    float am_w2 = moe_cta_amax_bf16(w_down, n_w2);
    if (threadIdx.x == 0) {
        float am_w1 = fmaxf(am_g, am_u);
        float sW1 = fmaxf(am_w1 * (1.0f / 384.0f), 1e-12f);
        float sW2 = fmaxf(am_w2 * (1.0f / 384.0f), 1e-12f);
        scales[0] = am_w1;
        scales[1] = sW1;
        scales[2] = 1.0f / sW1;
        scales[3] = am_w2;
        scales[4] = sW2;
        scales[5] = 1.0f / sW2;
    }
}

// scales[6..12]: amax_X, sX, inv_sX, sA, inv_sA, up_outer(sX*sW1), down_outer(sA*sW2)
extern "C" __global__ void mt_moe_compute_scales_x(
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ scales,
    int64_t n_x
) {
    float am_x = moe_cta_amax_bf16(x, n_x);
    if (threadIdx.x == 0) {
        float am_w1 = scales[0];
        float sW1 = scales[1];
        float sW2 = scales[4];
        float sX = fmaxf(am_x * (1.0f / 384.0f), 1e-12f);
        float h_est = fmaxf(am_x * am_w1, 1e-12f);
        float sA = fmaxf((h_est * h_est) * 0.25f, 1e-12f);
        scales[6] = am_x;
        scales[7] = sX;
        scales[8] = 1.0f / sX;
        scales[9] = sA;
        scales[10] = 1.0f / sA;
        scales[11] = sX * sW1;
        scales[12] = sA * sW2;
    }
}

// bwd_scales[0..9]: sDO, inv_sDO, sDH, inv_sDH, sAp, inv_sAp, bdh_outer, dx_outer, dw2_outer, dw1_outer
extern "C" __global__ void mt_moe_compute_scales_bwd(
    const __nv_bfloat16* __restrict__ dO,
    const float* __restrict__ fwd_scales,
    float* __restrict__ bwd_scales,
    int64_t n_do, int K
) {
    float am_do = moe_cta_amax_bf16(dO, n_do);
    if (threadIdx.x == 0) {
        float am_w1 = fwd_scales[0];
        float sW1 = fwd_scales[1];
        float am_w2 = fwd_scales[3];
        float sW2 = fwd_scales[4];
        float am_x = fwd_scales[6];
        float sX = fwd_scales[7];
        float sA = fwd_scales[9];

        float sDO = fmaxf(am_do * (1.0f / 384.0f), 1e-12f);
        float h_est = fmaxf(am_x * am_w1, 1e-12f);
        float sDH = fmaxf(am_do * am_w2 * h_est * 0.125f, 1e-12f);
        float sAp = fmaxf(sA / fmaxf(static_cast<float>(K), 1.0f), 1e-12f);

        bwd_scales[0] = sDO;
        bwd_scales[1] = 1.0f / sDO;
        bwd_scales[2] = sDH;
        bwd_scales[3] = 1.0f / sDH;
        bwd_scales[4] = sAp;
        bwd_scales[5] = 1.0f / sAp;
        bwd_scales[6] = sDO * sW2;
        bwd_scales[7] = sDH * sW1;
        bwd_scales[8] = sAp * sDO;
        bwd_scales[9] = sDH * sX;
    }
}

// Coalesced 16-elem/thread (LDG.256) flat row quantizer for X & dO -> L2-resident NVFP4 / 4:8-Sparse.
template <bool IS_SPARSE>
__device__ __forceinline__ void mt_moe_flat_quant_impl(
    const __nv_bfloat16* __restrict__ x,
    uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sfa,
    uint32_t* __restrict__ out_e,
    const float* __restrict__ scale_ptr,
    int scale_idx,
    int T, int H_orig, int H_pad,
    int use_sr, uint32_t sr_seed
) {
    int tid = blockIdx.x * 256 + threadIdx.x;
    int chunks16 = H_pad >> 4;
    int total16 = T * chunks16;
    if ((tid & ~31) >= total16) return;
    bool valid = (tid < total16);

    int row = valid ? (tid / chunks16) : 0;
    int c16 = valid ? (tid - row * chunks16) : 0;
    int col = c16 * 16;
    float inv_outer = scale_ptr[scale_idx];

    float f[16];
    if (valid) {
        const __nv_bfloat16* src = x + static_cast<int64_t>(row) * H_orig + col;
        if (col + 16 <= H_orig && ((reinterpret_cast<uintptr_t>(src) & 31u) == 0u)) {
            ptx_unpack_bf16x16(ld_global_256_ef_en(src), f);
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                f[i] = (col + i < H_orig) ? __bfloat162float(src[i]) : 0.0f;
            }
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = 0.0f;
    }

    if constexpr (!IS_SPARSE) {
        if (valid) {
            uint32_t p0, p1, sf;
            moe_quant_16_e2m1(
                f, inv_outer, use_sr != 0, sr_seed,
                static_cast<uint32_t>(row), static_cast<uint32_t>(c16), p0, p1, sf
            );
            uint8_t* dst = out_fp4 + static_cast<int64_t>(row) * (H_pad >> 1) + c16 * 8;
            st_global_64(dst, p0, p1);
            out_sfa[static_cast<int64_t>(row) * (H_pad >> 4) + c16] = static_cast<uint8_t>(sf);
        }
    } else {
        // 2 adjacent lanes share 32 elements (1 sparse block = 16 kept FP4 = 8B + 1B SF + 2B E)
        float k[8];
        uint32_t n0 = ptx_prune_48_pairs_l2(&f[0], &k[0]);
        uint32_t n1 = ptx_prune_48_pairs_l2(&f[8], &k[4]);
        float am = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) am = fmaxf(am, fabsf(k[i]));
        am = pair_reduce_max(am);
        float inv_sf;
        uint8_t sf = encode_ue4m3(am * inv_outer * (1.0f / 6.0f), inv_sf);
        float sc = inv_outer * inv_sf;
        #pragma unroll
        for (int i = 0; i < 8; ++i) k[i] *= sc;
        if (use_sr) {
            uint32_t r = ptx_hash_rng_u32(sr_seed, static_cast<uint32_t>(row), static_cast<uint32_t>(c16));
            #pragma unroll
            for (int i = 0; i < 8; ++i) k[i] = ptx_sr_e2m1_f32(k[i], r + static_cast<uint32_t>(i) * 0x9e3779b9u);
        }
        uint32_t pk = ptx_cvt_f32x8_to_e2m1x8(k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]);
        uint32_t e_u8 = n0 | (n1 << 4);
        uint32_t e_u16 = e_u8 | (__shfl_xor_sync(0xffffffffu, e_u8, 1) << 8);
        uint32_t pk_hi = __shfl_xor_sync(0xffffffffu, pk, 1);

        uint32_t e_u32 = e_u16 | (__shfl_xor_sync(0xffffffffu, e_u16, 2) << 16);
        int sub = c16 & 1;
        if (valid && sub == 0) {
            uint8_t* dst = out_fp4 + static_cast<int64_t>(row) * (H_pad >> 2) + (c16 >> 1) * 8;
            st_global_64(dst, pk, pk_hi);
            out_sfa[static_cast<int64_t>(row) * (H_pad >> 5) + (c16 >> 1)] = sf;
            if ((c16 & 3) == 0) {
                out_e[static_cast<int64_t>(row) * (H_pad >> 6) + (c16 >> 2)] = e_u32;
            }
        }
    }
}

extern "C" __global__ void mt_moe_flat_quant_dense(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sfa, uint32_t* __restrict__ out_e,
    const float* __restrict__ scale_ptr, int scale_idx,
    int T, int H_orig, int H_pad, int use_sr, uint32_t sr_seed
) {
    mt_moe_flat_quant_impl<false>(x, out_fp4, out_sfa, out_e, scale_ptr, scale_idx, T, H_orig, H_pad, use_sr, sr_seed);
}

extern "C" __global__ void mt_moe_flat_quant_sp48(
    const __nv_bfloat16* __restrict__ x, uint8_t* __restrict__ out_fp4,
    uint8_t* __restrict__ out_sfa, uint32_t* __restrict__ out_e,
    const float* __restrict__ scale_ptr, int scale_idx,
    int T, int H_orig, int H_pad, int use_sr, uint32_t sr_seed
) {
    mt_moe_flat_quant_impl<true>(x, out_fp4, out_sfa, out_e, scale_ptr, scale_idx, T, H_orig, H_pad, use_sr, sr_seed);
}
