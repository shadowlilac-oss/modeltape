// SM121A (Blackwell GB10) Engram (DeepSeek-V4 / Qwen 4 Conditional Hash N-Gram Memory + NVMe Offload).
// UBLKPF.L2 Hash/Staged Gather + Single-Read Reg-Cached 256-bit Gate Fwd/Bwd + REDG.E.ADD.F32x4 Scatter (0 spills).
#include <cuda_bf16.h>
#include <stdint.h>
#include "common/ptx/ptx_math.cuh"
#include "common/ptx/ptx_mem.cuh"
#include "common/ptx/ptx_quant.cuh"
#include "common/reduce.cuh"

__device__ __forceinline__ int engram_hash(int32_t tok_prev, int32_t tok_cur, int head, int n_slots) {
    uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(tok_cur)) * 0x9E3779B97F4A7C15ULL
               ^ (static_cast<uint64_t>(static_cast<uint32_t>(tok_prev)) * 0xBF58476D1CE4E5B9ULL)
               ^ (static_cast<uint64_t>(head + 1) * 0x94D049BB133111EBULL);
    h ^= h >> 30;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 27;
    return static_cast<int>(h % static_cast<uint64_t>(n_slots));
}

// 1. GPU-Resident Multi-Head Hash Gather (UBLKPF.L2 lookahead + 256-bit LDG/STG.256, 100% CUDA-Graph safe).
//    Optional pos[T] seals cross-document bigrams at pos[t] == 0 for padding-free packed sequences.
// Grid: (T, 1, 1), blockDim.x = 32
extern "C" __global__ void mt_engram_hash_gather_fwd(
    const int32_t* __restrict__ tokens,         // [T]
    const int32_t* __restrict__ pos,            // [T] optional (nullable)
    const __nv_bfloat16* __restrict__ table,    // [N_slots, D_e]
    __nv_bfloat16* __restrict__ e_out,          // [T, D_e]
    int T, int N_slots, int D_e, int n_hashes
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;
    int32_t tok_cur  = tokens[t];
    int32_t tok_prev = (t > 0 && (pos == nullptr || pos[t] > 0)) ? tokens[t - 1] : 0;

    if (lane < n_hashes && t + 4 < T) {
        int32_t nc = tokens[t + 4];
        int32_t np_tok = (pos == nullptr || pos[t + 4] > 0) ? tokens[t + 3] : 0;
        int nslot = engram_hash(np_tok, nc, lane, N_slots);
        const __nv_bfloat16* np = table + static_cast<int64_t>(nslot) * D_e;
        int nb = D_e * 2;
        if ((nb & 15) == 0 && ((reinterpret_cast<uintptr_t>(np) & 15u) == 0u)) {
            ptx_prefetch_l2_bulk(np, static_cast<uint32_t>(nb));
        }
    }

    float inv_h = ptx_rcp_f32(static_cast<float>(n_hashes));
    __nv_bfloat16* dst = e_out + static_cast<int64_t>(t) * D_e;
    int n_blk = ((D_e & 15) == 0) ? (D_e >> 4) : 0;

    for (int blk = lane; blk < n_blk; blk += 32) {
        int c0 = blk * 16;
        float acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int h = 0; h < n_hashes; ++h) {
            int slot = engram_hash(tok_prev, tok_cur, h, N_slots);
            float tv[16];
            ptx_load_bf16x16(table + static_cast<int64_t>(slot) * D_e + c0, tv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] += tv[i];
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] *= inv_h;
        ptx_store_bf16x16(dst + c0, acc);
    }
    for (int c = (n_blk << 4) + lane; c < D_e; c += 32) {
        float acc = 0.0f;
        for (int h = 0; h < n_hashes; ++h) {
            int slot = engram_hash(tok_prev, tok_cur, h, N_slots);
            acc += __bfloat162float(table[static_cast<int64_t>(slot) * D_e + c]);
        }
        dst[c] = __float2bfloat16(acc * inv_h);
    }
}

// 2. NVMe Offload Zero-Copy Staged Gather (reads directly from pinned staging buffer populated by pread/preadv).
// Grid: (T, 1, 1), blockDim.x = 32
extern "C" __global__ void mt_engram_gather_staged_fwd(
    const int32_t* __restrict__ inv_idx,        // [T, n_hashes] slot index in [0, U)
    const __nv_bfloat16* __restrict__ staged,   // [U, D_e] BF16 rows in pinned staging buffer
    __nv_bfloat16* __restrict__ e_out,          // [T, D_e]
    int T, int D_e, int n_hashes
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;
    if (lane < n_hashes && t + 4 < T) {
        int u_next = inv_idx[static_cast<int64_t>(t + 4) * n_hashes + lane];
        const __nv_bfloat16* np = staged + static_cast<int64_t>(u_next) * D_e;
        int nb = D_e * 2;
        if ((nb & 15) == 0 && ((reinterpret_cast<uintptr_t>(np) & 15u) == 0u)) {
            ptx_prefetch_l2_bulk(np, static_cast<uint32_t>(nb));
        }
    }

    float inv_h = ptx_rcp_f32(static_cast<float>(n_hashes));
    __nv_bfloat16* dst = e_out + static_cast<int64_t>(t) * D_e;
    int n_blk = ((D_e & 15) == 0) ? (D_e >> 4) : 0;
    const int32_t* row_inv = inv_idx + static_cast<int64_t>(t) * n_hashes;

    for (int blk = lane; blk < n_blk; blk += 32) {
        int c0 = blk * 16;
        float acc[16] = {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
        for (int h = 0; h < n_hashes; ++h) {
            int u = row_inv[h];
            float tv[16];
            ptx_load_bf16x16(staged + static_cast<int64_t>(u) * D_e + c0, tv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] += tv[i];
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] *= inv_h;
        ptx_store_bf16x16(dst + c0, acc);
    }
    for (int c = (n_blk << 4) + lane; c < D_e; c += 32) {
        float acc = 0.0f;
        for (int h = 0; h < n_hashes; ++h) {
            acc += __bfloat162float(staged[static_cast<int64_t>(row_inv[h]) * D_e + c]);
        }
        dst[c] = __float2bfloat16(acc * inv_h);
    }
}

// 3. Single-Read Register-Cached 256-bit Engram Context-Aware Gate + Residual Add Forward.
// Grid: (T, 1, 1), blockDim.x = 256
extern "C" __global__ void mt_engram_gate_res_fwd(
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const __nv_bfloat16* __restrict__ k,        // [T, D]
    const __nv_bfloat16* __restrict__ v,        // [T, D]
    __nv_bfloat16* __restrict__ out,            // [T, D]
    float* __restrict__ stats_out,              // [T, 4]: (alpha, rx, rk, c_val) (nullable)
    int T, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_blk = ((D & 15) == 0) ? (D >> 4) : 0;
    float inv_D = ptx_rcp_f32(static_cast<float>(D));

    const __nv_bfloat16* xt = x + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* kt = k + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* vt = v + static_cast<int64_t>(t) * D;
    __nv_bfloat16* ot       = out + static_cast<int64_t>(t) * D;

    __shared__ float s_alpha;

    // Register-cached single-read path for D <= 8192 && D % 16 == 0 (reads x, k, v ONCE each).
    if (n_blk <= bdim * 2 && (D & 15) == 0) {
        u32x8 xp0 = {0, 0, 0, 0, 0, 0, 0, 0}, xp1 = {0, 0, 0, 0, 0, 0, 0, 0};
        float sq_x = 0.0f, sq_k = 0.0f, dot_xk = 0.0f;
        if (tid < n_blk) {
            int d0 = tid * 16;
            xp0 = ld_global_256_safe(xt + d0);
            float xv[16], kv[16];
            ptx_unpack_bf16x16(xp0, xv);
            ptx_load_bf16x16(kt + d0, kv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                sq_x   = __fmaf_rn(xv[i], xv[i], sq_x);
                sq_k   = __fmaf_rn(kv[i], kv[i], sq_k);
                dot_xk = __fmaf_rn(xv[i], kv[i], dot_xk);
            }
        }
        int blk1 = tid + bdim;
        if (blk1 < n_blk) {
            int d1 = blk1 * 16;
            xp1 = ld_global_256_safe(xt + d1);
            float xv[16], kv[16];
            ptx_unpack_bf16x16(xp1, xv);
            ptx_load_bf16x16(kt + d1, kv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                sq_x   = __fmaf_rn(xv[i], xv[i], sq_x);
                sq_k   = __fmaf_rn(kv[i], kv[i], sq_k);
                dot_xk = __fmaf_rn(xv[i], kv[i], dot_xk);
            }
        }
        sq_x   = block_reduce_sum_256(sq_x);
        sq_k   = block_reduce_sum_256(sq_k);
        dot_xk = block_reduce_sum_256(dot_xk);
        if (tid == 0) {
            float rx = fast_rsqrt_f32(sq_x * inv_D + eps);
            float rk = fast_rsqrt_f32(sq_k * inv_D + eps);
            float inv_sd = fast_rsqrt_f32(static_cast<float>(D));
            float c_val = dot_xk * rx * rk * inv_D;
            float alpha = fast_sigmoid_f32(dot_xk * rx * rk * inv_sd);
            s_alpha = alpha;
            if (stats_out != nullptr) {
                float* sp = stats_out + static_cast<int64_t>(t) * 4;
                sp[0] = alpha; sp[1] = rx; sp[2] = rk; sp[3] = c_val;
            }
        }
        __syncthreads();
        float alpha = s_alpha;
        if (tid < n_blk) {
            float xv[16], vv[16], ov[16];
            ptx_unpack_bf16x16(xp0, xv);
            ptx_load_bf16x16(vt + tid * 16, vv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) ov[i] = __fmaf_rn(alpha, vv[i], xv[i]);
            ptx_store_bf16x16(ot + tid * 16, ov);
        }
        if (blk1 < n_blk) {
            float xv[16], vv[16], ov[16];
            ptx_unpack_bf16x16(xp1, xv);
            ptx_load_bf16x16(vt + blk1 * 16, vv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) ov[i] = __fmaf_rn(alpha, vv[i], xv[i]);
            ptx_store_bf16x16(ot + blk1 * 16, ov);
        }
        return;
    }

    // General D > 8192 or odd tail: 256-bit streaming loads/stores + predicated tail.
    float sq_x = 0.0f, sq_k = 0.0f, dot_xk = 0.0f;
    for (int blk = tid; blk < n_blk; blk += bdim) {
        int d0 = blk * 16;
        float xv[16], kv[16];
        ptx_load_bf16x16(xt + d0, xv);
        ptx_load_bf16x16(kt + d0, kv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            sq_x   = __fmaf_rn(xv[i], xv[i], sq_x);
            sq_k   = __fmaf_rn(kv[i], kv[i], sq_k);
            dot_xk = __fmaf_rn(xv[i], kv[i], dot_xk);
        }
    }
    for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
        float xv = __bfloat162float(xt[d]);
        float kv = __bfloat162float(kt[d]);
        sq_x   = __fmaf_rn(xv, xv, sq_x);
        sq_k   = __fmaf_rn(kv, kv, sq_k);
        dot_xk = __fmaf_rn(xv, kv, dot_xk);
    }
    sq_x   = block_reduce_sum_256(sq_x);
    sq_k   = block_reduce_sum_256(sq_k);
    dot_xk = block_reduce_sum_256(dot_xk);
    if (tid == 0) {
        float rx = fast_rsqrt_f32(sq_x * inv_D + eps);
        float rk = fast_rsqrt_f32(sq_k * inv_D + eps);
        float inv_sd = fast_rsqrt_f32(static_cast<float>(D));
        float c_val = dot_xk * rx * rk * inv_D;
        float alpha = fast_sigmoid_f32(dot_xk * rx * rk * inv_sd);
        s_alpha = alpha;
        if (stats_out != nullptr) {
            float* sp = stats_out + static_cast<int64_t>(t) * 4;
            sp[0] = alpha; sp[1] = rx; sp[2] = rk; sp[3] = c_val;
        }
    }
    __syncthreads();
    float alpha = s_alpha;
    for (int blk = tid; blk < n_blk; blk += bdim) {
        int d0 = blk * 16;
        float xv[16], vv[16], ov[16];
        ptx_load_bf16x16(xt + d0, xv);
        ptx_load_bf16x16(vt + d0, vv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) ov[i] = __fmaf_rn(alpha, vv[i], xv[i]);
        ptx_store_bf16x16(ot + d0, ov);
    }
    for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
        ot[d] = __float2bfloat16(__fmaf_rn(alpha, __bfloat162float(vt[d]), __bfloat162float(xt[d])));
    }
}

// 4. Single-Read Register-Cached 256-bit Engram Context-Gate + Residual Backward.
// Grid: (T, 1, 1), blockDim.x = 256
extern "C" __global__ void mt_engram_gate_res_bwd(
    const __nv_bfloat16* __restrict__ dy,       // [T, D]
    const __nv_bfloat16* __restrict__ x,        // [T, D]
    const __nv_bfloat16* __restrict__ k,        // [T, D]
    const __nv_bfloat16* __restrict__ v,        // [T, D]
    const float* __restrict__ stats_in,         // [T, 4] (alpha, rx, rk, c_val) (nullable)
    __nv_bfloat16* __restrict__ dx,             // [T, D]
    __nv_bfloat16* __restrict__ dk,             // [T, D]
    __nv_bfloat16* __restrict__ dv,             // [T, D]
    int T, int D, float eps
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_blk = ((D & 15) == 0) ? (D >> 4) : 0;
    float inv_D = ptx_rcp_f32(static_cast<float>(D));
    float inv_sd = fast_rsqrt_f32(static_cast<float>(D));

    const __nv_bfloat16* dyt = dy + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* xt  = x  + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* kt  = k  + static_cast<int64_t>(t) * D;
    const __nv_bfloat16* vt  = v  + static_cast<int64_t>(t) * D;
    __nv_bfloat16* dxt       = dx + static_cast<int64_t>(t) * D;
    __nv_bfloat16* dkt       = dk + static_cast<int64_t>(t) * D;
    __nv_bfloat16* dvt       = dv + static_cast<int64_t>(t) * D;

    __shared__ float s_st[5];  // alpha, dlogit, rx, rk, c_val

    // Register-cached single-read path for D <= 8192 && D % 16 == 0.
    if (n_blk <= bdim * 2 && (D & 15) == 0 && stats_in != nullptr) {
        u32x8 dyp0 = {0, 0, 0, 0, 0, 0, 0, 0}, dyp1 = {0, 0, 0, 0, 0, 0, 0, 0};
        float d_alpha = 0.0f;
        if (tid < n_blk) {
            int d0 = tid * 16;
            dyp0 = ld_global_256_safe(dyt + d0);
            float yv[16], vv[16];
            ptx_unpack_bf16x16(dyp0, yv);
            ptx_load_bf16x16(vt + d0, vv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) d_alpha = __fmaf_rn(yv[i], vv[i], d_alpha);
        }
        int blk1 = tid + bdim;
        if (blk1 < n_blk) {
            int d1 = blk1 * 16;
            dyp1 = ld_global_256_safe(dyt + d1);
            float yv[16], vv[16];
            ptx_unpack_bf16x16(dyp1, yv);
            ptx_load_bf16x16(vt + d1, vv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) d_alpha = __fmaf_rn(yv[i], vv[i], d_alpha);
        }
        d_alpha = block_reduce_sum_256(d_alpha);
        if (tid == 0) {
            const float* sp = stats_in + static_cast<int64_t>(t) * 4;
            float alpha = sp[0];
            s_st[0] = alpha;
            s_st[1] = d_alpha * alpha * (1.0f - alpha) * inv_sd;
            s_st[2] = sp[1];
            s_st[3] = sp[2];
            s_st[4] = sp[3];
        }
        __syncthreads();
        float alpha = s_st[0], dlogit = s_st[1], rx = s_st[2], rk = s_st[3], c_val = s_st[4];
        if (tid < n_blk) {
            int d0 = tid * 16;
            float yv[16], xv[16], kv[16], gxv[16], gkv[16], gvv[16];
            ptx_unpack_bf16x16(dyp0, yv);
            ptx_load_bf16x16(xt + d0, xv);
            ptx_load_bf16x16(kt + d0, kv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float xn = xv[i] * rx;
                float kn = kv[i] * rk;
                gxv[i] = yv[i] + dlogit * rx * (kn - xn * c_val);
                gkv[i] = dlogit * rk * (xn - kn * c_val);
                gvv[i] = alpha * yv[i];
            }
            ptx_store_bf16x16(dxt + d0, gxv);
            ptx_store_bf16x16(dkt + d0, gkv);
            ptx_store_bf16x16(dvt + d0, gvv);
        }
        if (blk1 < n_blk) {
            int d1 = blk1 * 16;
            float yv[16], xv[16], kv[16], gxv[16], gkv[16], gvv[16];
            ptx_unpack_bf16x16(dyp1, yv);
            ptx_load_bf16x16(xt + d1, xv);
            ptx_load_bf16x16(kt + d1, kv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float xn = xv[i] * rx;
                float kn = kv[i] * rk;
                gxv[i] = yv[i] + dlogit * rx * (kn - xn * c_val);
                gkv[i] = dlogit * rk * (xn - kn * c_val);
                gvv[i] = alpha * yv[i];
            }
            ptx_store_bf16x16(dxt + d1, gxv);
            ptx_store_bf16x16(dkt + d1, gkv);
            ptx_store_bf16x16(dvt + d1, gvv);
        }
        return;
    }

    float d_alpha = 0.0f, sq_x = 0.0f, sq_k = 0.0f, dot_xk = 0.0f;
    for (int blk = tid; blk < n_blk; blk += bdim) {
        int d0 = blk * 16;
        float yv[16], vv[16];
        ptx_load_bf16x16(dyt + d0, yv);
        ptx_load_bf16x16(vt + d0, vv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) d_alpha = __fmaf_rn(yv[i], vv[i], d_alpha);
        if (stats_in == nullptr) {
            float xv[16], kv[16];
            ptx_load_bf16x16(xt + d0, xv);
            ptx_load_bf16x16(kt + d0, kv);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                sq_x = __fmaf_rn(xv[i], xv[i], sq_x);
                sq_k = __fmaf_rn(kv[i], kv[i], sq_k);
                dot_xk = __fmaf_rn(xv[i], kv[i], dot_xk);
            }
        }
    }
    for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
        d_alpha = __fmaf_rn(__bfloat162float(dyt[d]), __bfloat162float(vt[d]), d_alpha);
        if (stats_in == nullptr) {
            float xv = __bfloat162float(xt[d]), kv = __bfloat162float(kt[d]);
            sq_x = __fmaf_rn(xv, xv, sq_x);
            sq_k = __fmaf_rn(kv, kv, sq_k);
            dot_xk = __fmaf_rn(xv, kv, dot_xk);
        }
    }
    d_alpha = block_reduce_sum_256(d_alpha);
    if (stats_in == nullptr) {
        sq_x = block_reduce_sum_256(sq_x);
        sq_k = block_reduce_sum_256(sq_k);
        dot_xk = block_reduce_sum_256(dot_xk);
    }
    if (tid == 0) {
        if (stats_in != nullptr) {
            const float* sp = stats_in + static_cast<int64_t>(t) * 4;
            float alpha = sp[0];
            s_st[0] = alpha;
            s_st[1] = d_alpha * alpha * (1.0f - alpha) * inv_sd;
            s_st[2] = sp[1]; s_st[3] = sp[2]; s_st[4] = sp[3];
        } else {
            float rx = fast_rsqrt_f32(sq_x * inv_D + eps);
            float rk = fast_rsqrt_f32(sq_k * inv_D + eps);
            float c_val = dot_xk * rx * rk * inv_D;
            float alpha = fast_sigmoid_f32(dot_xk * rx * rk * inv_sd);
            s_st[0] = alpha;
            s_st[1] = d_alpha * alpha * (1.0f - alpha) * inv_sd;
            s_st[2] = rx; s_st[3] = rk; s_st[4] = c_val;
        }
    }
    __syncthreads();

    float alpha = s_st[0], dlogit = s_st[1], rx = s_st[2], rk = s_st[3], c_val = s_st[4];
    for (int blk = tid; blk < n_blk; blk += bdim) {
        int d0 = blk * 16;
        float yv[16], xv[16], kv[16], gxv[16], gkv[16], gvv[16];
        ptx_load_bf16x16(dyt + d0, yv);
        ptx_load_bf16x16(xt + d0, xv);
        ptx_load_bf16x16(kt + d0, kv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float xn = xv[i] * rx;
            float kn = kv[i] * rk;
            gxv[i] = yv[i] + dlogit * rx * (kn - xn * c_val);
            gkv[i] = dlogit * rk * (xn - kn * c_val);
            gvv[i] = alpha * yv[i];
        }
        ptx_store_bf16x16(dxt + d0, gxv);
        ptx_store_bf16x16(dkt + d0, gkv);
        ptx_store_bf16x16(dvt + d0, gvv);
    }
    for (int d = (n_blk << 4) + tid; d < D; d += bdim) {
        float yv = __bfloat162float(dyt[d]);
        float xn = __bfloat162float(xt[d]) * rx;
        float kn = __bfloat162float(kt[d]) * rk;
        dxt[d] = __float2bfloat16(yv + dlogit * rx * (kn - xn * c_val));
        dkt[d] = __float2bfloat16(dlogit * rk * (xn - kn * c_val));
        dvt[d] = __float2bfloat16(alpha * yv);
    }
}

// 5. Vectorized 128-bit REDG.E.ADD.F32x4 Scatter Backward for Engram Table (GPU or NVMe compact [U, D_e]).
// Grid: (T, 1, 1), blockDim.x = 32
extern "C" __global__ void mt_engram_hash_scatter_bwd(
    const __nv_bfloat16* __restrict__ de,       // [T, D_e]
    const int32_t* __restrict__ tokens,         // [T] (used when inv_idx == nullptr)
    const int32_t* __restrict__ pos,            // [T] optional packed-sequence positions (nullable)
    const int32_t* __restrict__ inv_idx,        // [T, n_hashes] (nullable -> hash tokens directly)
    float* __restrict__ dtable_f32,             // [N_slots or U, D_e] (zeroed)
    int T, int N_slots, int D_e, int n_hashes
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int lane = threadIdx.x;
    int32_t tok_cur  = (inv_idx == nullptr) ? tokens[t] : 0;
    int32_t tok_prev = (inv_idx == nullptr && t > 0 && (pos == nullptr || pos[t] > 0)) ? tokens[t - 1] : 0;
    float inv_h = ptx_rcp_f32(static_cast<float>(n_hashes));

    const __nv_bfloat16* det = de + static_cast<int64_t>(t) * D_e;
    int n_blk = ((D_e & 15) == 0) ? (D_e >> 4) : 0;
    bool red_vec_ok = ((D_e & 3) == 0) && ((reinterpret_cast<uintptr_t>(dtable_f32) & 15u) == 0u);

    for (int blk = lane; blk < n_blk; blk += 32) {
        int c0 = blk * 16;
        float gv[16];
        ptx_load_bf16x16(det + c0, gv);
        #pragma unroll
        for (int i = 0; i < 16; ++i) gv[i] *= inv_h;
        for (int h = 0; h < n_hashes; ++h) {
            int slot = (inv_idx != nullptr)
                ? inv_idx[static_cast<int64_t>(t) * n_hashes + h]
                : engram_hash(tok_prev, tok_cur, h, N_slots);
            float* dp = dtable_f32 + static_cast<int64_t>(slot) * D_e + c0;
            if (red_vec_ok) {
                red_global_add_f32x4(dp + 0,  gv[0],  gv[1],  gv[2],  gv[3]);
                red_global_add_f32x4(dp + 4,  gv[4],  gv[5],  gv[6],  gv[7]);
                red_global_add_f32x4(dp + 8,  gv[8],  gv[9],  gv[10], gv[11]);
                red_global_add_f32x4(dp + 12, gv[12], gv[13], gv[14], gv[15]);
            } else {
                #pragma unroll
                for (int i = 0; i < 16; ++i) atomicAdd(&dp[i], gv[i]);
            }
        }
    }
    for (int c = (n_blk << 4) + lane; c < D_e; c += 32) {
        float g = __bfloat162float(det[c]) * inv_h;
        for (int h = 0; h < n_hashes; ++h) {
            int slot = (inv_idx != nullptr)
                ? inv_idx[static_cast<int64_t>(t) * n_hashes + h]
                : engram_hash(tok_prev, tok_cur, h, N_slots);
            atomicAdd(&dtable_f32[static_cast<int64_t>(slot) * D_e + c], g);
        }
    }
}
