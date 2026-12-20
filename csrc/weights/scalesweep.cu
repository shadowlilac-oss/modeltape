 // SM121A (Blackwell GB10) Exact AMAX & Hardware-Legal Discrete ScaleSweep Quantizers (0 spills).
 // Supports NVFP4 (E2M1+UE4M3), OCP MXFP4 (E2M1+UE8M0), FP6 (E2M3+UE4M3), and FP8/MXFP8 (E4M3+UE8M0).

#include "weights_common.cuh"

extern "C" __global__ void mt_wq_amax_bf16(
    const __nv_bfloat16* __restrict__ src, uint32_t* __restrict__ out_amax_u32, int64_t N
) {
    float local_max = 0.0f;
    int64_t n_blks = N / 16;
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t blk = tid; blk < n_blks; blk += stride) {
        u32x8 v = ld_global_256_safe(src + blk * 16);
        float a, b;
        bf16x2_to_f32x2(v.x0, a, b);
        local_max = fmaxf(local_max, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(v.x1, a, b);
        local_max = fmaxf(local_max, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(v.x2, a, b);
        local_max = fmaxf(local_max, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(v.x3, a, b);
        local_max = fmaxf(local_max, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(v.x4, a, b);
        local_max = fmaxf(local_max, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(v.x5, a, b);
        local_max = fmaxf(local_max, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(v.x6, a, b);
        local_max = fmaxf(local_max, fmaxf(fabsf(a), fabsf(b)));
        bf16x2_to_f32x2(v.x7, a, b);
        local_max = fmaxf(local_max, fmaxf(fabsf(a), fabsf(b)));
    }
    if (tid == 0) {
        for (int64_t i = n_blks * 16; i < N; ++i) {
            local_max = fmaxf(local_max, fabsf(__bfloat162float(src[i])));
        }
    }
    float blk_max = block_reduce_max_256(local_max);
    if (threadIdx.x == 0 && blk_max > 0.0f) {
        atomicMax(out_amax_u32, __float_as_uint(blk_max));
    }
}

 // NVFP4 (E2M1 + UE4M3 + F32 tensor_scale, blk=16) Discrete ScaleSweep
extern "C" __global__ void mt_wq_quant_nvfp4_scalesweep(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ col_w,
    uint8_t* __restrict__ q_data,
    uint8_t* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ dst_bf16_shadow,
    int64_t N, int64_t K,
    float tensor_scale, float inv_tensor_scale,
    int sweep_lo, int sweep_hi
) {
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base >= N) return;

    float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
    wq_load_bf16x16_safe(src, base, N, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);

    float amax = wq_amax16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
    if (amax == 0.0f) {
        q_scale[blk] = 0u;
        st_global_64_safe(q_data + blk * 8, 0ull);
        if (dst_bf16_shadow != nullptr) wq_store_e2m1_bf16_shadow(dst_bf16_shadow, base, N, 0ull, 0.0f);
        return;
    }

    float dummy_inv = 0.0f;
    int c0 = (int)encode_ue4m3((amax * inv_tensor_scale) * (1.0f / 6.0f), dummy_inv);
    if (c0 < 1) c0 = 1;
    if (c0 > 126) c0 = 126;

    int c_lo = max(1, c0 + sweep_lo);
    int c_hi = min(126, c0 + sweep_hi);
    int64_t col0 = (col_w != nullptr && K > 0) ? (base % K) : 0;

    float best_err = 3.402823466e38f;
    int best_c = c0;
    uint64_t best_pk = 0ull;

    for (int c = c_lo; c <= c_hi; ++c) {
        float s_blk = ptx_decode_ue4m3((uint8_t)c) * tensor_scale;
        float inv_s = ptx_rcp_f32(s_blk);
        float err = 0.0f;
        uint64_t pk = 0ull;
        pk |= (uint64_t)wq_eval_e2m1_pair(v0,  v1,  s_blk, inv_s, col_w, col0 + 0,  col0 + 1,  err) << 0;
        pk |= (uint64_t)wq_eval_e2m1_pair(v2,  v3,  s_blk, inv_s, col_w, col0 + 2,  col0 + 3,  err) << 8;
        pk |= (uint64_t)wq_eval_e2m1_pair(v4,  v5,  s_blk, inv_s, col_w, col0 + 4,  col0 + 5,  err) << 16;
        pk |= (uint64_t)wq_eval_e2m1_pair(v6,  v7,  s_blk, inv_s, col_w, col0 + 6,  col0 + 7,  err) << 24;
        pk |= (uint64_t)wq_eval_e2m1_pair(v8,  v9,  s_blk, inv_s, col_w, col0 + 8,  col0 + 9,  err) << 32;
        pk |= (uint64_t)wq_eval_e2m1_pair(v10, v11, s_blk, inv_s, col_w, col0 + 10, col0 + 11, err) << 40;
        pk |= (uint64_t)wq_eval_e2m1_pair(v12, v13, s_blk, inv_s, col_w, col0 + 12, col0 + 13, err) << 48;
        pk |= (uint64_t)wq_eval_e2m1_pair(v14, v15, s_blk, inv_s, col_w, col0 + 14, col0 + 15, err) << 56;
        if (err < best_err) {
            best_err = err;
            best_c = c;
            best_pk = pk;
        }
    }

    q_scale[blk] = (uint8_t)best_c;
    st_global_64_safe(q_data + blk * 8, best_pk);
    if (dst_bf16_shadow != nullptr) {
        float sc_best = ptx_decode_ue4m3((uint8_t)best_c) * tensor_scale;
        wq_store_e2m1_bf16_shadow(dst_bf16_shadow, base, N, best_pk, sc_best);
    }
}

 // OCP MXFP4 (E2M1 + UE8M0, blk=32): 2 cooperating threads per 32-elem block via pair_reduce
extern "C" __global__ void mt_wq_quant_mxfp4_scalesweep(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ col_w,
    uint8_t* __restrict__ q_data,
    uint8_t* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ dst_bf16_shadow,
    int64_t N, int64_t K,
    int sweep_lo, int sweep_hi
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t blk = tid >> 1;
    int half_id = (int)(tid & 1);
    int64_t blk_base = blk * 32;
    if (blk_base >= N) return;

    int64_t base = blk_base + half_id * 16;
    float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
    wq_load_bf16x16_safe(src, base, N, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);

    float my_amax = wq_amax16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
    float amax = pair_reduce_max(my_amax);
    if (amax == 0.0f) {
        if (half_id == 0) q_scale[blk] = 0u;
        st_global_64_safe(q_data + blk * 16 + half_id * 8, 0ull);
        if (dst_bf16_shadow != nullptr) wq_store_e2m1_bf16_shadow(dst_bf16_shadow, base, N, 0ull, 0.0f);
        return;
    }

    float dummy_inv = 0.0f;
    int e0 = (int)encode_ue8m0_rp(amax * (1.0f / 6.0f), dummy_inv);
    int e_lo = max(1, e0 + sweep_lo);
    int e_hi = min(254, e0 + sweep_hi);
    int64_t col0 = (col_w != nullptr && K > 0) ? (base % K) : 0;

    float best_err = 3.402823466e38f;
    int best_e = e0;
    uint64_t best_pk = 0ull;

    for (int e = e_lo; e <= e_hi; ++e) {
        float sc = decode_ue8m0((uint8_t)e);
        float inv_s = ptx_rcp_f32(sc);
        float err = 0.0f;
        uint64_t pk = 0ull;
        pk |= (uint64_t)wq_eval_e2m1_pair(v0,  v1,  sc, inv_s, col_w, col0 + 0,  col0 + 1,  err) << 0;
        pk |= (uint64_t)wq_eval_e2m1_pair(v2,  v3,  sc, inv_s, col_w, col0 + 2,  col0 + 3,  err) << 8;
        pk |= (uint64_t)wq_eval_e2m1_pair(v4,  v5,  sc, inv_s, col_w, col0 + 4,  col0 + 5,  err) << 16;
        pk |= (uint64_t)wq_eval_e2m1_pair(v6,  v7,  sc, inv_s, col_w, col0 + 6,  col0 + 7,  err) << 24;
        pk |= (uint64_t)wq_eval_e2m1_pair(v8,  v9,  sc, inv_s, col_w, col0 + 8,  col0 + 9,  err) << 32;
        pk |= (uint64_t)wq_eval_e2m1_pair(v10, v11, sc, inv_s, col_w, col0 + 10, col0 + 11, err) << 40;
        pk |= (uint64_t)wq_eval_e2m1_pair(v12, v13, sc, inv_s, col_w, col0 + 12, col0 + 13, err) << 48;
        pk |= (uint64_t)wq_eval_e2m1_pair(v14, v15, sc, inv_s, col_w, col0 + 14, col0 + 15, err) << 56;
        float tot_err = pair_reduce_sum(err);
        if (tot_err < best_err) {
            best_err = tot_err;
            best_e = e;
            best_pk = pk;
        }
    }

    if (half_id == 0) q_scale[blk] = (uint8_t)best_e;
    st_global_64_safe(q_data + blk * 16 + half_id * 8, best_pk);
    if (dst_bf16_shadow != nullptr) {
        wq_store_e2m1_bf16_shadow(dst_bf16_shadow, base, N, best_pk, decode_ue8m0((uint8_t)best_e));
    }
}

 // FP6 (E2M3 + UE4M3 + F32 tensor_scale, blk=16, 12B packed matching MT_MASTER_FP6)
extern "C" __global__ void mt_wq_quant_fp6_e2m3_scalesweep(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ col_w,
    uint8_t* __restrict__ q_data,
    uint8_t* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ dst_bf16_shadow,
    int64_t N, int64_t K,
    float tensor_scale, float inv_tensor_scale,
    int sweep_lo, int sweep_hi
) {
    int64_t blk = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = blk * 16;
    if (base >= N) return;

    float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
    wq_load_bf16x16_safe(src, base, N, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);

    float amax = wq_amax16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
    if (amax == 0.0f) {
        q_scale[blk] = 0u;
        uint8_t* pb = q_data + blk * 12;
        #pragma unroll
        for (int i = 0; i < 12; ++i) pb[i] = 0u;
        if (dst_bf16_shadow != nullptr) wq_store_e2m1_bf16_shadow(dst_bf16_shadow, base, N, 0ull, 0.0f);
        return;
    }

    float dummy_inv = 0.0f;
    int c0 = (int)encode_ue4m3((amax * inv_tensor_scale) * (1.0f / 7.5f), dummy_inv);
    if (c0 < 1) c0 = 1;
    if (c0 > 126) c0 = 126;

    int c_lo = max(1, c0 + sweep_lo);
    int c_hi = min(126, c0 + sweep_hi);
    int64_t col0 = (col_w != nullptr && K > 0) ? (base % K) : 0;

    float best_err = 3.402823466e38f;
    int best_c = c0;
    uint32_t best_w0 = 0u, best_w1 = 0u, best_w2 = 0u;

    for (int c = c_lo; c <= c_hi; ++c) {
        float sc = ptx_decode_ue4m3((uint8_t)c) * tensor_scale;
        float inv_s = ptx_rcp_f32(sc);
        float err = 0.0f;
        uint16_t h0 = wq_eval_e2m3_pair(v0,  v1,  sc, inv_s, col_w, col0 + 0,  col0 + 1,  err);
        uint16_t h1 = wq_eval_e2m3_pair(v2,  v3,  sc, inv_s, col_w, col0 + 2,  col0 + 3,  err);
        uint16_t h2 = wq_eval_e2m3_pair(v4,  v5,  sc, inv_s, col_w, col0 + 4,  col0 + 5,  err);
        uint16_t h3 = wq_eval_e2m3_pair(v6,  v7,  sc, inv_s, col_w, col0 + 6,  col0 + 7,  err);
        uint16_t h4 = wq_eval_e2m3_pair(v8,  v9,  sc, inv_s, col_w, col0 + 8,  col0 + 9,  err);
        uint16_t h5 = wq_eval_e2m3_pair(v10, v11, sc, inv_s, col_w, col0 + 10, col0 + 11, err);
        uint16_t h6 = wq_eval_e2m3_pair(v12, v13, sc, inv_s, col_w, col0 + 12, col0 + 13, err);
        uint16_t h7 = wq_eval_e2m3_pair(v14, v15, sc, inv_s, col_w, col0 + 14, col0 + 15, err);
        if (err < best_err) {
            best_err = err;
            best_c = c;
            uint32_t p0 = (h0 & 0x3fu) | (((h0 >> 8) & 0x3fu) << 6) | ((h1 & 0x3fu) << 12) | (((h1 >> 8) & 0x3fu) << 18);
            uint32_t p1 = (h2 & 0x3fu) | (((h2 >> 8) & 0x3fu) << 6) | ((h3 & 0x3fu) << 12) | (((h3 >> 8) & 0x3fu) << 18);
            uint32_t p2 = (h4 & 0x3fu) | (((h4 >> 8) & 0x3fu) << 6) | ((h5 & 0x3fu) << 12) | (((h5 >> 8) & 0x3fu) << 18);
            uint32_t p3 = (h6 & 0x3fu) | (((h6 >> 8) & 0x3fu) << 6) | ((h7 & 0x3fu) << 12) | (((h7 >> 8) & 0x3fu) << 18);
            best_w0 = p0 | ((p1 & 0xffu) << 24);
            best_w1 = (p1 >> 8) | ((p2 & 0xffffu) << 16);
            best_w2 = (p2 >> 16) | (p3 << 8);
        }
    }

    q_scale[blk] = (uint8_t)best_c;
    uint8_t* pb = q_data + blk * 12;
    pb[0]  = (uint8_t)(best_w0 >> 0);
    pb[1]  = (uint8_t)(best_w0 >> 8);
    pb[2]  = (uint8_t)(best_w0 >> 16);
    pb[3]  = (uint8_t)(best_w0 >> 24);
    pb[4]  = (uint8_t)(best_w1 >> 0);
    pb[5]  = (uint8_t)(best_w1 >> 8);
    pb[6]  = (uint8_t)(best_w1 >> 16);
    pb[7]  = (uint8_t)(best_w1 >> 24);
    pb[8]  = (uint8_t)(best_w2 >> 0);
    pb[9]  = (uint8_t)(best_w2 >> 8);
    pb[10] = (uint8_t)(best_w2 >> 16);
    pb[11] = (uint8_t)(best_w2 >> 24);

    if (dst_bf16_shadow != nullptr && base + 16 <= N) {
        float sc = ptx_decode_ue4m3((uint8_t)best_c) * tensor_scale;
        uint32_t p0 = best_w0 & 0x00ffffffu;
        uint32_t p1 = (best_w0 >> 24) | ((best_w1 & 0x0000ffffu) << 8);
        uint32_t p2 = (best_w1 >> 16) | ((best_w2 & 0x000000ffu) << 16);
        uint32_t p3 = (best_w2 >> 8);
        auto dec2 = [&](uint32_t p24, int sh, float& a, float& b) {
            uint16_t h = (uint16_t)(((p24 >> sh) & 0x3fu) | (((p24 >> (sh + 6)) & 0x3fu) << 8));
            ptx_dequant_e2m3x2(h, sc, a, b);
        };
        float a, b;
        u32x8 out;
        dec2(p0, 0,  a, b);
        out.x0 = f32x2_to_bf16x2(a, b);
        dec2(p0, 12, a, b);
        out.x1 = f32x2_to_bf16x2(a, b);
        dec2(p1, 0,  a, b);
        out.x2 = f32x2_to_bf16x2(a, b);
        dec2(p1, 12, a, b);
        out.x3 = f32x2_to_bf16x2(a, b);
        dec2(p2, 0,  a, b);
        out.x4 = f32x2_to_bf16x2(a, b);
        dec2(p2, 12, a, b);
        out.x5 = f32x2_to_bf16x2(a, b);
        dec2(p3, 0,  a, b);
        out.x6 = f32x2_to_bf16x2(a, b);
        dec2(p3, 12, a, b);
        out.x7 = f32x2_to_bf16x2(a, b);
        st_global_256_safe(dst_bf16_shadow + base, out);
    }
}

 // FP8 / MXFP8 (E4M3 + UE8M0, block_size = 16 or 32) ScaleSweep (0 spills)
extern "C" __global__ void mt_wq_quant_mxfp8_scalesweep(
    const __nv_bfloat16* __restrict__ src,
    const float* __restrict__ col_w,
    uint8_t* __restrict__ q_data,
    uint8_t* __restrict__ q_scale,
    __nv_bfloat16* __restrict__ dst_bf16_shadow,
    int64_t N, int64_t K, int block_size,
    int sweep_lo, int sweep_hi
) {
    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t base = tid * 16;
    bool is32 = (block_size == 32);
    int64_t blk = is32 ? (tid >> 1) : tid;
    int half_id = is32 ? (int)(tid & 1) : 0;
    if ((is32 ? (blk * 32) : base) >= N) return;

    float v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15;
    wq_load_bf16x16_safe(src, base, N, v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);

    float my_amax = wq_amax16(v0, v1, v2, v3, v4, v5, v6, v7, v8, v9, v10, v11, v12, v13, v14, v15);
    float amax = is32 ? pair_reduce_max(my_amax) : my_amax;
    if (amax == 0.0f) {
        if (half_id == 0) q_scale[blk] = 0u;
        u32x4 z = {0u, 0u, 0u, 0u};
        st_global_128_safe(q_data + base, z);
        if (dst_bf16_shadow != nullptr) wq_store_e2m1_bf16_shadow(dst_bf16_shadow, base, N, 0ull, 0.0f);
        return;
    }

    float dummy_inv = 0.0f;
    int e0 = (int)encode_ue8m0_rp(amax * (1.0f / 448.0f), dummy_inv);
    int e_lo = max(1, e0 + sweep_lo);
    int e_hi = min(254, e0 + sweep_hi);
    int64_t col0 = (col_w != nullptr && K > 0) ? (base % K) : 0;

    float best_err = 3.402823466e38f;
    int best_e = e0;
    u32x4 best_pk = {0u, 0u, 0u, 0u};

    for (int e = e_lo; e <= e_hi; ++e) {
        float sc = decode_ue8m0((uint8_t)e);
        float inv_s = ptx_rcp_f32(sc);
        float err = 0.0f;
        uint16_t h0 = wq_eval_e4m3_pair(v0,  v1,  sc, inv_s, col_w, col0 + 0,  col0 + 1,  err);
        uint16_t h1 = wq_eval_e4m3_pair(v2,  v3,  sc, inv_s, col_w, col0 + 2,  col0 + 3,  err);
        uint16_t h2 = wq_eval_e4m3_pair(v4,  v5,  sc, inv_s, col_w, col0 + 4,  col0 + 5,  err);
        uint16_t h3 = wq_eval_e4m3_pair(v6,  v7,  sc, inv_s, col_w, col0 + 6,  col0 + 7,  err);
        uint16_t h4 = wq_eval_e4m3_pair(v8,  v9,  sc, inv_s, col_w, col0 + 8,  col0 + 9,  err);
        uint16_t h5 = wq_eval_e4m3_pair(v10, v11, sc, inv_s, col_w, col0 + 10, col0 + 11, err);
        uint16_t h6 = wq_eval_e4m3_pair(v12, v13, sc, inv_s, col_w, col0 + 12, col0 + 13, err);
        uint16_t h7 = wq_eval_e4m3_pair(v14, v15, sc, inv_s, col_w, col0 + 14, col0 + 15, err);
        float tot_err = is32 ? pair_reduce_sum(err) : err;
        if (tot_err < best_err) {
            best_err = tot_err;
            best_e = e;
            best_pk.x0 = (uint32_t)h0 | ((uint32_t)h1 << 16);
            best_pk.x1 = (uint32_t)h2 | ((uint32_t)h3 << 16);
            best_pk.x2 = (uint32_t)h4 | ((uint32_t)h5 << 16);
            best_pk.x3 = (uint32_t)h6 | ((uint32_t)h7 << 16);
        }
    }

    if (half_id == 0) q_scale[blk] = (uint8_t)best_e;
    st_global_128_safe(q_data + base, best_pk);
    if (dst_bf16_shadow != nullptr && base + 16 <= N) {
        float sc = decode_ue8m0((uint8_t)best_e);
        u32x8 out;
        float f0, f1;
        dequant_e4m3x2_to_f32x2((uint16_t)(best_pk.x0 & 0xffffu), sc, f0, f1);
        out.x0 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(best_pk.x0 >> 16),     sc, f0, f1);
        out.x1 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(best_pk.x1 & 0xffffu), sc, f0, f1);
        out.x2 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(best_pk.x1 >> 16),     sc, f0, f1);
        out.x3 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(best_pk.x2 & 0xffffu), sc, f0, f1);
        out.x4 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(best_pk.x2 >> 16),     sc, f0, f1);
        out.x5 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(best_pk.x3 & 0xffffu), sc, f0, f1);
        out.x6 = f32x2_to_bf16x2(f0, f1);
        dequant_e4m3x2_to_f32x2((uint16_t)(best_pk.x3 >> 16),     sc, f0, f1);
        out.x7 = f32x2_to_bf16x2(f0, f1);
        st_global_256_safe(dst_bf16_shadow + base, out);
    }
}
