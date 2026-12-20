 // SM121A (Blackwell GB10) Tensor Core Sparse Attention Indexer.
#include "indexer/idx_common.cuh"

extern "C" __global__ void mt_cu_seqlens_to_doc_ids(
    const int32_t* __restrict__ cu_seqlens, // [n_docs + 1]
    int32_t* __restrict__ doc_ids, // [T]
    int T, int n_docs
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T) return;
    if (cu_seqlens == nullptr || n_docs <= 0) {
        doc_ids[t] = 0;
        return;
    }
    int lo = 0, hi = n_docs - 1;
    while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (cu_seqlens[mid + 1] <= t) lo = mid + 1;
        else hi = mid;
    }
    doc_ids[t] = lo;
}

 // Build ragged same-document KPool spans on GPU (100% CUDA Graph safe!).
 // Unused trailing slots up to max_pools are marked (beg=-1, end=-2, doc=-1).
extern "C" __global__ void mt_build_kpool_spans_kernel(
    const int32_t* __restrict__ cu_seqlens, // optional [n_docs + 1]
    int32_t* __restrict__ pool_beg, // [max_pools]
    int32_t* __restrict__ pool_end, // [max_pools]
    int32_t* __restrict__ pool_doc, // [max_pools]
    int T, int pool_size, int n_docs, int max_pools
) {
    if (cu_seqlens == nullptr || n_docs <= 0) {
        int b = blockIdx.x * blockDim.x + threadIdx.x;
        if (b >= max_pools) return;
        int beg = b * pool_size;
        if (beg < T) {
            int end = beg + pool_size - 1;
            if (end >= T) end = T - 1;
            pool_beg[b] = beg;
            pool_end[b] = end;
            pool_doc[b] = 0;
        } else {
            pool_beg[b] = -1;
            pool_end[b] = -2;
            pool_doc[b] = -1;
        }
        return;
    }
     // Single-thread deterministic ragged document span scan (n_docs is small; O(max_pools))
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int out_b = 0;
    for (int d = 0; d < n_docs && out_b < max_pools; ++d) {
        int ds = cu_seqlens[d];
        int de = cu_seqlens[d + 1];
        for (int pos = ds; pos < de && out_b < max_pools; pos += pool_size) {
            int pe = pos + pool_size - 1;
            if (pe >= de) pe = de - 1;
            pool_beg[out_b] = pos;
            pool_end[out_b] = pe;
            pool_doc[out_b] = d;
            ++out_b;
        }
    }
    while (out_b < max_pools) {
        pool_beg[out_b] = -1;
        pool_end[out_b] = -2;
        pool_doc[out_b] = -1;
        ++out_b;
    }
}

extern "C" __global__ void mt_gqa_accum_fp16_to_f32_kernel(
    const __half* __restrict__ src_fp16,
    float* __restrict__ acc_f32,
    int64_t n, int is_first
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = __half2float(src_fp16[i]);
    if (is_first) {
        acc_f32[i] = v;
    } else {
        float cur = acc_f32[i];
        acc_f32[i] = (cur <= -60000.0f || v <= -60000.0f) ? -65504.0f : (cur + v);
    }
}

extern "C" __global__ void mt_f32_clamp_to_fp16_kernel(
    const float* __restrict__ src_f32,
    __half* __restrict__ dst_fp16,
    int64_t n
) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = fminf(fmaxf(src_f32[i], -65504.0f), 65504.0f);
    dst_fp16[i] = __float2half(v);
}

 // ============================================================================
 // PART A: 1-PASS 256-BIT FLAT ROW-MAJOR QUANTIZERS (ZERO-COPY H & D PADDING!)
 // ============================================================================
 // Handles ANY H_in <= H_pad, ANY D_in <= D_pad in {64, 128, 256}, and GQA head slices!
extern "C" __global__ void quant_bf16_flat_kernel(
    const __nv_bfloat16* __restrict__ src, // [N_tok, H_src_stride, D_in]
    uint8_t* __restrict__ dst_data, // [N_tok * H_pad, D_pad/2] if is_nvfp4 else [N_tok * H_pad, D_pad]
    uint8_t* __restrict__ dst_scales, // [N_tok * H_pad, D_pad/16] if is_nvfp4 else [N_tok * H_pad, D_pad/32]
    int N_tok, int H_in, int H_pad, int H_src_stride, int H_src_off,
    int D_in, int D_pad, int is_nvfp4
) {
    int n_blk32 = D_pad >> 5;
    int64_t N_rows = (int64_t)N_tok * H_pad;
    int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = N_rows * n_blk32;
    if (bi >= total) return;

    int64_t row = bi / n_blk32;
    int b = (int)(bi - row * n_blk32);
    int t = (int)(row / H_pad);
    int h = (int)(row - (int64_t)t * H_pad);
    int c0 = b * 32;

    if (h >= H_in) {
        if (is_nvfp4) {
            u32x4 z4 = {0u, 0u, 0u, 0u};
            st_global_128_ef(dst_data + bi * 16, z4);
            dst_scales[bi * 2 + 0] = 0u;
            dst_scales[bi * 2 + 1] = 0u;
        } else {
            u32x8 z8 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            st_global_256_ef(dst_data + bi * 32, z8);
            dst_scales[bi] = 0u;
        }
        return;
    }

    int64_t src_row = (int64_t)t * H_src_stride + H_src_off + h;
    float v[32];
    if (c0 + 32 <= D_in) {
        const __nv_bfloat16* rp = src + src_row * D_in + c0;
        idx_load_bf16_16(rp, v);
        idx_load_bf16_16(rp + 16, v + 16);
    } else {
        const __nv_bfloat16* rp = src + src_row * D_in;
        #pragma unroll
        for (int i = 0; i < 32; ++i) {
            v[i] = (c0 + i < D_in) ? __bfloat162float(rp[c0 + i]) : 0.0f;
        }
    }

    if (is_nvfp4) {
        uint64_t w64[2];
        #pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const float* vh = v + hh * 16;
            float amax = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(vh[i]));
            float inv_sf = 0.0f;
            dst_scales[bi * 2 + hh] = encode_ue4m3(amax * idx_fast_rcp_f32(6.0f), inv_sf);
            uint64_t pack = 0ull;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                uint8_t q = quant_f32x2_to_e2m1x2(vh[2 * i] * inv_sf, vh[2 * i + 1] * inv_sf);
                pack |= (static_cast<uint64_t>(q) << (8 * i));
            }
            w64[hh] = pack;
        }
        u32x4 out128;
        out128.x0 = static_cast<uint32_t>(w64[0] & 0xffffffffull);
        out128.x1 = static_cast<uint32_t>(w64[0] >> 32);
        out128.x2 = static_cast<uint32_t>(w64[1] & 0xffffffffull);
        out128.x3 = static_cast<uint32_t>(w64[1] >> 32);
        st_global_128_ef(dst_data + bi * 16, out128);
    } else {
        float amax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
        float inv_sf = 0.0f;
        dst_scales[bi] = encode_ue8m0_rp(amax * idx_fast_rcp_f32(448.0f), inv_sf);
        u32x8 out256;
        uint32_t* o = &out256.x0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint16_t h0 = quant_f32x2_to_e4m3x2(v[4 * i + 0] * inv_sf, v[4 * i + 1] * inv_sf);
            uint16_t h1 = quant_f32x2_to_e4m3x2(v[4 * i + 2] * inv_sf, v[4 * i + 3] * inv_sf);
            o[i] = static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16);
        }
        st_global_256_ef(dst_data + bi * 32, out256);
    }
}

 // 1-Pass Coalesced SMEM-Staged 4:8-Sparse NVFP4 Quantizer for Q_I (ANY H_in<=H_pad, ANY D_in<=D_pad in {128,256})
extern "C" __global__ __launch_bounds__(256, 2) void quant_prune_48_flat_kernel(
    const __nv_bfloat16* __restrict__ src, // [N_tok, H_src_stride, D_in]
    uint8_t* __restrict__ dst_a, // [N_tok * H_pad, D_pad/4]
    uint8_t* __restrict__ dst_sfa, // [N_tok * H_pad, D_pad/32]
    uint32_t* __restrict__ dst_meta, // [N_tok * H_pad, D_pad/64]
    int N_tok, int H_in, int H_pad, int H_src_stride, int H_src_off,
    int D_in, int D_pad
) {
    __shared__ uint32_t s_in[256][33];

    int n_blk64 = D_pad >> 6;
    int64_t N_rows   = (int64_t)N_tok * H_pad;
    int64_t blk_base = (int64_t)blockIdx.x * 256;
    int64_t total    = N_rows * n_blk64;
    int tid          = threadIdx.x;
    int64_t bi       = blk_base + tid;

    bool fast_coalesced = (H_in == H_pad) && (H_src_stride == H_in) && (H_src_off == 0)
                       && (D_in == D_pad) && ((((uintptr_t)src) & 15u) == 0u);
    if (fast_coalesced) {
        int rem_blks = (int)((total - blk_base) < 256 ? (total - blk_base) : 256);
        int tot_u4   = rem_blks * 8;
        const uint4* src4 = reinterpret_cast<const uint4*>(src) + blk_base * 8;
        for (int idx = tid; idx < tot_u4; idx += 256) {
            uint4 v = src4[idx];
            int b_loc = idx >> 3;
            int q4    = idx & 7;
            s_in[b_loc][q4 * 4 + 0] = v.x;
            s_in[b_loc][q4 * 4 + 1] = v.y;
            s_in[b_loc][q4 * 4 + 2] = v.z;
            s_in[b_loc][q4 * 4 + 3] = v.w;
        }
        __syncthreads();
    }

    if (bi >= total) return;

    int64_t row = bi / n_blk64;
    int b64     = (int)(bi - row * n_blk64);
    int t       = (int)(row / H_pad);
    int h_loc   = (int)(row - (int64_t)t * H_pad);

    if (h_loc >= H_in) {
        u32x4 z4 = {0u, 0u, 0u, 0u};
        st_global_128_ef(dst_a + bi * 16, z4);
        reinterpret_cast<uint16_t*>(dst_sfa)[bi] = 0u;
        dst_meta[bi] = 0x44444444u;
        return;
    }

    int c0 = b64 * 64;
    const __nv_bfloat16* rp = src + ((int64_t)t * H_src_stride + H_src_off + h_loc) * D_in;

    uint32_t meta_u32 = 0u;
    uint64_t pack64[2];
    uint16_t sc_pair = 0u;

    #pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
        float x[32];
        if (fast_coalesced) {
            const uint32_t* sp = &s_in[tid][hh * 16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) bf16x2_to_f32x2(sp[i], x[2 * i], x[2 * i + 1]);
        } else {
            int ch = c0 + hh * 32;
            if (ch + 32 <= D_in) {
                idx_load_bf16_16(rp + ch, x);
                idx_load_bf16_16(rp + ch + 16, x + 16);
            } else {
                #pragma unroll
                for (int i = 0; i < 32; ++i) x[i] = (ch + i < D_in) ? __bfloat162float(rp[ch + i]) : 0.0f;
            }
        }
        float kept[16];
        float amax = 0.0f;
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float* xg = x + g * 8;
            float e0 = xg[0] * xg[0] + xg[1] * xg[1];
            float e1 = xg[2] * xg[2] + xg[3] * xg[3];
            float e2 = xg[4] * xg[4] + xg[5] * xg[5];
            float e3 = xg[6] * xg[6] + xg[7] * xg[7];
            int a = (e0 >= e1) ? 0 : 1, al = 1 - a;
            float ea = (a == 0) ? e0 : e1, eal = (al == 0) ? e0 : e1;
            int b = (e2 >= e3) ? 2 : 3, bl = 5 - b;
            float eb = (b == 2) ? e2 : e3, ebl = (bl == 2) ? e2 : e3;
            int p0, p1;
            if (ea >= eb) {
                p0 = a;
                p1 = (eb >= eal) ? b : al;
            }
            else {
                p0 = b;
                p1 = (ea >= ebl) ? a : bl;
            }
            int i0 = (p0 < p1) ? p0 : p1, i1 = (p0 < p1) ? p1 : p0;
            meta_u32 |= (static_cast<uint32_t>((i1 << 2) | i0) << (4 * (hh * 4 + g)));

            float k0 = (i0 == 0) ? xg[0] : ((i0 == 1) ? xg[2] : ((i0 == 2) ? xg[4] : xg[6]));
            float k1 = (i0 == 0) ? xg[1] : ((i0 == 1) ? xg[3] : ((i0 == 2) ? xg[5] : xg[7]));
            float k2 = (i1 == 1) ? xg[2] : ((i1 == 2) ? xg[4] : xg[6]);
            float k3 = (i1 == 1) ? xg[3] : ((i1 == 2) ? xg[5] : xg[7]);
            kept[4 * g + 0] = k0;
            kept[4 * g + 1] = k1;
            kept[4 * g + 2] = k2;
            kept[4 * g + 3] = k3;
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(k0), fabsf(k1)), fmaxf(fabsf(k2), fabsf(k3))));
        }
        float inv_sf = 0.0f;
        uint8_t sc = encode_ue4m3(amax * idx_fast_rcp_f32(6.0f), inv_sf);
        sc_pair |= (static_cast<uint16_t>(sc) << (8 * hh));
        uint64_t pk = 0ull;
        #pragma unroll
        for (int i = 0; i < 8; ++i)
            pk |= (static_cast<uint64_t>(quant_f32x2_to_e2m1x2(kept[2 * i] * inv_sf, kept[2 * i + 1] * inv_sf)) << (8 * i));
        pack64[hh] = pk;
    }
    u32x4 out128;
    out128.x0 = static_cast<uint32_t>(pack64[0] & 0xffffffffull);
    out128.x1 = static_cast<uint32_t>(pack64[0] >> 32);
    out128.x2 = static_cast<uint32_t>(pack64[1] & 0xffffffffull);
    out128.x3 = static_cast<uint32_t>(pack64[1] >> 32);
    st_global_128_ef(dst_a + bi * 16, out128);
    reinterpret_cast<uint16_t*>(dst_sfa)[bi] = sc_pair;
    dst_meta[bi] = meta_u32;
}

 // 1-Pass 256-bit Flat Dense NVFP4 (Block-32 UE4M3) Quantizer for K_I paired with OMMA.SF.SP.168128!
extern "C" __global__ void quant_dense_blk32_flat_kernel(
    const __nv_bfloat16* __restrict__ src, // [N, H_k, D_in]
    uint8_t* __restrict__ dst_b, // [N, D_pad/2]
    uint8_t* __restrict__ dst_sfb, // [N, D_pad/32]
    int N, int H_k, int hk_idx, int D_in, int D_pad
) {
    int n_blk32 = D_pad >> 5;
    int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t total = (int64_t)N * n_blk32;
    if (bi >= total) return;

    int r = (int)(bi / n_blk32);
    int b32 = (int)(bi - (int64_t)r * n_blk32);
    int c0 = b32 * 32;
    const __nv_bfloat16* rp = src + ((int64_t)r * H_k + hk_idx) * D_in;

    float v[32];
    if (c0 + 32 <= D_in) {
        idx_load_bf16_16(rp + c0, v);
        idx_load_bf16_16(rp + c0 + 16, v + 16);
    } else {
        #pragma unroll
        for (int i = 0; i < 32; ++i) v[i] = (c0 + i < D_in) ? __bfloat162float(rp[c0 + i]) : 0.0f;
    }
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    float inv_sf = 0.0f;
    dst_sfb[bi] = encode_ue4m3(amax * idx_fast_rcp_f32(6.0f), inv_sf);
    uint64_t pk0 = 0ull, pk1 = 0ull;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        pk0 |= (static_cast<uint64_t>(quant_f32x2_to_e2m1x2(v[2 * i] * inv_sf, v[2 * i + 1] * inv_sf)) << (8 * i));
        pk1 |= (static_cast<uint64_t>(quant_f32x2_to_e2m1x2(v[16 + 2 * i] * inv_sf, v[16 + 2 * i + 1] * inv_sf)) << (8 * i));
    }
    u32x4 out128;
    out128.x0 = static_cast<uint32_t>(pk0 & 0xffffffffull);
    out128.x1 = static_cast<uint32_t>(pk0 >> 32);
    out128.x2 = static_cast<uint32_t>(pk1 & 0xffffffffull);
    out128.x3 = static_cast<uint32_t>(pk1 >> 32);
    st_global_128_ef(dst_b + bi * 16, out128);
}
