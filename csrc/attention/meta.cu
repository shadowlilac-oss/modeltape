// SM121A (Blackwell GB10) Tensor Core Flex-Attention.
#include "attention/attn_common.cuh"

extern "C" __global__ void mt_attn_doc_bounds_kernel(
    const int32_t* __restrict__ cu_seqlens,  // [n_docs + 1]
    int32_t* __restrict__ doc_start_arr,     // [T]
    int32_t* __restrict__ doc_end_arr,       // [T]
    int T, int n_docs
) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    ptx_pdl_wait();
    if (t < T) {
        if (cu_seqlens == nullptr || n_docs <= 0) {
            doc_start_arr[t] = 0;
            doc_end_arr[t]   = T;
        } else {
            int c0 = max(0, min(cu_seqlens[0], T));
            int cN = max(c0, min(cu_seqlens[n_docs], T));
            if (t < c0) {
                doc_start_arr[t] = c0;
                doc_end_arr[t]   = c0;
            } else if (t >= cN) {
                doc_start_arr[t] = cN;
                doc_end_arr[t]   = cN;
            } else {
                int lo = 0, hi = n_docs - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (cu_seqlens[mid + 1] <= t) lo = mid + 1;
                    else hi = mid;
                }
                int ds = max(0, min(cu_seqlens[lo], T));
                int de = max(ds, min(cu_seqlens[lo + 1], T));
                doc_start_arr[t] = ds;
                doc_end_arr[t]   = de;
            }
        }
    }
    ptx_pdl_launch_dependents();
}

// Computes exact Delta[t, hq] = dot(dO[t, hq], O[t, hq]) AND exact d_sink[hq] = -sum_t p_sink * Delta!
// Grid: (cdiv(T, 64), H_q, 1), Block: (256, 1, 1) — dynamic sub-warp group width (0% dead lanes) + 1 atomic/CTA!
extern "C" __global__ __launch_bounds__(256) void mt_attn_delta_dsink_kernel(
    const __nv_bfloat16* __restrict__ dO,    // [T, H_q, D_v]
    const __nv_bfloat16* __restrict__ O,     // [T, H_q, D_v]
    const float* __restrict__ LSE_log2,      // [T, H_q]
    const __nv_bfloat16* __restrict__ sink,  // optional [H_q]
    float* __restrict__ Delta,               // [T, H_q]
    float* __restrict__ d_sink_f32,          // optional [H_q] (zeroed before launch)
    int T, int H_q, int D_v
) {
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int t0 = static_cast<int>(blockIdx.x) * 64;
    int hq = static_cast<int>(blockIdx.y);
    int grp_sz = (D_v <= 64) ? 4 : ((D_v <= 128) ? 8 : ((D_v <= 256) ? 16 : 32));
    int grp_id = tid / grp_sz;
    int grp_lane = tid & (grp_sz - 1);
    int rows_step = 256 / grp_sz;
    bool has_sink = (sink != nullptr && d_sink_f32 != nullptr);
    bool aligned32 = ((D_v & 15) == 0) && ((((uintptr_t)dO | (uintptr_t)O) & 31u) == 0u);
    bool aligned16 = ((D_v & 7) == 0) && ((((uintptr_t)dO | (uintptr_t)O) & 15u) == 0u);
    uint64_t pol_el = ptx_createpolicy_l2_evict_last();
    __shared__ float s_w[8];

    ptx_pdl_wait();
    float sv_log2 = has_sink ? (__bfloat162float(sink[hq]) * LOG2E_F) : 0.0f;
    float local_dsink = 0.0f;

    for (int r_in = grp_id; r_in < 64; r_in += rows_step) {
        int t = t0 + r_in;
        float acc = 0.0f;
        if (t < T) {
            int64_t row = static_cast<int64_t>(t) * H_q + hq;
            const __nv_bfloat16* dop = dO + row * D_v;
            const __nv_bfloat16* op  = O  + row * D_v;
            if (aligned32) {
                for (int c = grp_lane * 16; c < D_v; c += grp_sz * 16) {
                    u32x8 a = ld_global_256_ef_efl2(dop + c);
                    u32x8 b = ld_global_256_ef_efl2(op  + c);
                    acc = ptx_bf16x2_dot_acc_f32(a.x0, b.x0, acc);
                    acc = ptx_bf16x2_dot_acc_f32(a.x1, b.x1, acc);
                    acc = ptx_bf16x2_dot_acc_f32(a.x2, b.x2, acc);
                    acc = ptx_bf16x2_dot_acc_f32(a.x3, b.x3, acc);
                    acc = ptx_bf16x2_dot_acc_f32(a.x4, b.x4, acc);
                    acc = ptx_bf16x2_dot_acc_f32(a.x5, b.x5, acc);
                    acc = ptx_bf16x2_dot_acc_f32(a.x6, b.x6, acc);
                    acc = ptx_bf16x2_dot_acc_f32(a.x7, b.x7, acc);
                }
            } else if (aligned16) {
                for (int c = grp_lane * 8; c < D_v; c += grp_sz * 8) {
                    u32x4 a = ld_global_128_ef_efl2(dop + c);
                    u32x4 b = ld_global_128_ef_efl2(op  + c);
                    acc = ptx_bf16x2_dot_acc_f32(a.x0, b.x0, acc);
                    acc = ptx_bf16x2_dot_acc_f32(a.x1, b.x1, acc);
                    acc = ptx_bf16x2_dot_acc_f32(a.x2, b.x2, acc);
                    acc = ptx_bf16x2_dot_acc_f32(a.x3, b.x3, acc);
                }
            } else {
                for (int d = grp_lane; d < D_v; d += grp_sz) {
                    acc = __fmaf_rn(__bfloat162float(dop[d]), __bfloat162float(op[d]), acc);
                }
            }
        }
        if (grp_sz >= 32) acc += __shfl_xor_sync(0xffffffffu, acc, 16);
        if (grp_sz >= 16) acc += __shfl_xor_sync(0xffffffffu, acc, 8);
        if (grp_sz >= 8)  acc += __shfl_xor_sync(0xffffffffu, acc, 4);
        acc += __shfl_xor_sync(0xffffffffu, acc, 2);
        acc += __shfl_xor_sync(0xffffffffu, acc, 1);
        if (grp_lane == 0 && t < T) {
            int64_t row = static_cast<int64_t>(t) * H_q + hq;
            st_global_32_na_hint(&Delta[row], __float_as_uint(acc), pol_el);
            if (has_sink) {
                float lse_v = LSE_log2[row];
                if (lse_v > -1e20f) {
                    float p_sink = fast_ex2_f32(sv_log2 - lse_v);
                    local_dsink = __fmaf_rn(-p_sink, acc, local_dsink);
                }
            }
        }
    }

    if (has_sink) {
        float w_sum = warp_reduce_sum(local_dsink);
        if (lane == 0) {
            s_w[wid] = w_sum;
        }
        __syncthreads();
        if (tid == 0) {
            float tot = (s_w[0] + s_w[1]) + (s_w[2] + s_w[3]) + (s_w[4] + s_w[5]) + (s_w[6] + s_w[7]);
            red_global_add_f32_noftz_hint(&d_sink_f32[hq], tot, pol_el);
        }
    }
    ptx_pdl_launch_dependents();
}

// L1-normalize each row of p_teacher[T, K] in-place (for DSA Sparse Indexer KL distillation).
// Grid: (T, 1, 1), Block: (128, 1, 1), vectorized 256-bit LDG/STG with odd-K fallback.
extern "C" __global__ __launch_bounds__(128) void mt_attn_l1_norm_rows_kernel(
    float* __restrict__ p_teacher,  // [T, K]
    int T, int K
) {
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_w[4];
    float* row = p_teacher + (int64_t)t * K;
    bool fast256 = ((K & 7) == 0) && ((reinterpret_cast<uintptr_t>(row) & 31u) == 0u);
    ptx_pdl_wait();
    if (t < T) {
        float acc = 0.0f;
        if (fast256) {
            for (int k = tid * 8; k < K; k += 128 * 8) {
                u32x8 v = ld_global_256_ef_efl2(row + k);
                acc += (__uint_as_float(v.x0) + __uint_as_float(v.x1))
                     + (__uint_as_float(v.x2) + __uint_as_float(v.x3))
                     + (__uint_as_float(v.x4) + __uint_as_float(v.x5))
                     + (__uint_as_float(v.x6) + __uint_as_float(v.x7));
            }
        } else {
            for (int k = tid; k < K; k += 128) acc += row[k];
        }
        acc = warp_reduce_sum(acc);
        if (lane == 0) s_w[wid] = acc;
        __syncthreads();
        if (tid == 0) {
            float tot = s_w[0] + s_w[1] + s_w[2] + s_w[3];
            s_w[0] = (tot > 1e-20f) ? attn_rcp_f32(tot) : 0.0f;
        }
        __syncthreads();
        float inv = s_w[0];
        if (fast256) {
            for (int k = tid * 8; k < K; k += 128 * 8) {
                u32x8 v = ld_global_256_ef_efl2(row + k);
                u32x8 o{
                    __float_as_uint(__uint_as_float(v.x0) * inv),
                    __float_as_uint(__uint_as_float(v.x1) * inv),
                    __float_as_uint(__uint_as_float(v.x2) * inv),
                    __float_as_uint(__uint_as_float(v.x3) * inv),
                    __float_as_uint(__uint_as_float(v.x4) * inv),
                    __float_as_uint(__uint_as_float(v.x5) * inv),
                    __float_as_uint(__uint_as_float(v.x6) * inv),
                    __float_as_uint(__uint_as_float(v.x7) * inv),
                };
                st_global_256_na_efl2(row + k, o);
            }
        } else {
            for (int k = tid; k < K; k += 128) row[k] *= inv;
        }
    }
    ptx_pdl_launch_dependents();
}

// Fused PDL-aware dK_f32 + dV_f32 -> BF16 cast + immediate L2 line discard (CCTL.E.RML2).
// Grid: (cdiv(max(N_k, N_v), 256 * 16), 2, 1), Block: (256, 1, 1).
// Eliminates 2 separate cast launches + l2_discard_multi and stops dirty FP32 writeback to DRAM.
extern "C" __global__ __launch_bounds__(256) void mt_attn_cast_dkv_f32_to_bf16_discard(
    const float* __restrict__ dk_f32,
    __nv_bfloat16* __restrict__ dk_out,
    int64_t N_k,
    const float* __restrict__ dv_f32,
    __nv_bfloat16* __restrict__ dv_out,
    int64_t N_v
) {
    const float* src = (blockIdx.y == 0) ? dk_f32 : dv_f32;
    __nv_bfloat16* dst = (blockIdx.y == 0) ? dk_out : dv_out;
    int64_t N = (blockIdx.y == 0) ? N_k : N_v;
    int tid = threadIdx.x;
    int wid = tid >> 5;
    int lane = tid & 31;
    int64_t warp_base = (static_cast<int64_t>(blockIdx.x) * 8 + wid) * 512;
    int64_t i = warp_base + static_cast<int64_t>(lane) * 16;

    ptx_pdl_wait();
    bool aligned = (((reinterpret_cast<uintptr_t>(src) | reinterpret_cast<uintptr_t>(dst)) & 31u) == 0u);
    if (aligned && warp_base + 512 <= N) {
        u32x8 v0 = ld_global_256_ef_efl2(src + i);
        u32x8 v1 = ld_global_256_ef_efl2(src + i + 8);
        u32x8 out{
            f32x2_to_bf16x2(__uint_as_float(v0.x0), __uint_as_float(v0.x1)),
            f32x2_to_bf16x2(__uint_as_float(v0.x2), __uint_as_float(v0.x3)),
            f32x2_to_bf16x2(__uint_as_float(v0.x4), __uint_as_float(v0.x5)),
            f32x2_to_bf16x2(__uint_as_float(v0.x6), __uint_as_float(v0.x7)),
            f32x2_to_bf16x2(__uint_as_float(v1.x0), __uint_as_float(v1.x1)),
            f32x2_to_bf16x2(__uint_as_float(v1.x2), __uint_as_float(v1.x3)),
            f32x2_to_bf16x2(__uint_as_float(v1.x4), __uint_as_float(v1.x5)),
            f32x2_to_bf16x2(__uint_as_float(v1.x6), __uint_as_float(v1.x7)),
        };
        st_global_256_na_efl2(dst + i, out);
        ptx_bar_warp_sync();
        if (lane < 16 && ((reinterpret_cast<uintptr_t>(src + warp_base) & 127u) == 0u)) {
            ptx_discard_l2(src + warp_base + static_cast<int64_t>(lane) * 32);
        }
    } else if (i < N) {
        if (aligned && i + 16 <= N) {
            u32x8 v0 = ld_global_256_ef_efl2(src + i);
            u32x8 v1 = ld_global_256_ef_efl2(src + i + 8);
            u32x8 out{
                f32x2_to_bf16x2(__uint_as_float(v0.x0), __uint_as_float(v0.x1)),
                f32x2_to_bf16x2(__uint_as_float(v0.x2), __uint_as_float(v0.x3)),
                f32x2_to_bf16x2(__uint_as_float(v0.x4), __uint_as_float(v0.x5)),
                f32x2_to_bf16x2(__uint_as_float(v0.x6), __uint_as_float(v0.x7)),
                f32x2_to_bf16x2(__uint_as_float(v1.x0), __uint_as_float(v1.x1)),
                f32x2_to_bf16x2(__uint_as_float(v1.x2), __uint_as_float(v1.x3)),
                f32x2_to_bf16x2(__uint_as_float(v1.x4), __uint_as_float(v1.x5)),
                f32x2_to_bf16x2(__uint_as_float(v1.x6), __uint_as_float(v1.x7)),
            };
            st_global_256_na_efl2(dst + i, out);
        } else {
            for (int64_t j = i; j < N && j < i + 16; ++j) {
                dst[j] = __float2bfloat16(src[j]);
            }
        }
    }
    ptx_pdl_launch_dependents();
}

// Fused PDL-aware d_sink F32 -> BF16 cast + in-place zero reset.
// Runs AFTER bwd_dkv / bwd_dv / gather_bwd so no memset_async breaks backward PDL
// and CUDA-Graph replays always start with dsink_f32 == 0. 0B spills.
extern "C" __global__ __launch_bounds__(128) void mt_attn_cast_dsink_f32_to_bf16_and_zero(
    float* __restrict__ dsink_f32,
    __nv_bfloat16* __restrict__ dsink_out,
    int H_q
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    ptx_pdl_wait();
    if (i < H_q) {
        float v = dsink_f32[i];
        dsink_out[i] = __float2bfloat16(v);
        dsink_f32[i] = 0.0f;
    }
    ptx_pdl_launch_dependents();
}

// Fast FP16 -> BF16 unscale cast (for 128-bit FP16x2 Gather-Sparse atomic dK/dV buffer!)
extern "C" __global__ void mt_attn_f16_unscale_to_bf16(
    const uint16_t* __restrict__ src_f16,
    __nv_bfloat16* __restrict__ dst_bf16,
    int64_t N_elem, float inv_scale,
    const float* __restrict__ do_scale_pair
) {
    float eff = inv_scale * ((do_scale_pair != nullptr) ? do_scale_pair[1] : 1.0f);
    int64_t i = ((int64_t)blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < N_elem) {
        uint2 v = *reinterpret_cast<const uint2*>(src_f16 + i);
        float a0, a1, a2, a3;
        unpack_f16x2_to_f32x2(v.x, a0, a1);
        unpack_f16x2_to_f32x2(v.y, a2, a3);
        uint32_t b0 = f32x2_to_bf16x2(a0 * eff, a1 * eff);
        uint32_t b1 = f32x2_to_bf16x2(a2 * eff, a3 * eff);
        *reinterpret_cast<uint2*>(dst_bf16 + i) = make_uint2(b0, b1);
    } else {
        for (int64_t j = i; j < N_elem; ++j) {
            float lo, hi;
            unpack_f16x2_to_f32x2(static_cast<uint32_t>(src_f16[j]), lo, hi);
            dst_bf16[j] = __float2bfloat16(lo * eff);
        }
    }
}

// Strided FP16 [N_rows, D_pad] -> BF16 [N_rows, D_out] unscale cast
extern "C" __global__ void mt_attn_f16_unscale_to_bf16_2d(
    const uint16_t* __restrict__ src_f16,
    __nv_bfloat16* __restrict__ dst_bf16,
    int N_rows, int D_pad, int D_out, float inv_scale,
    const float* __restrict__ do_scale_pair
) {
    int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t tot = (int64_t)N_rows * D_out;
    if (idx >= tot) return;
    float eff = inv_scale * ((do_scale_pair != nullptr) ? do_scale_pair[1] : 1.0f);
    int r = (int)(idx / D_out);
    int c = (int)(idx - (int64_t)r * D_out);
    float lo, hi;
    unpack_f16x2_to_f32x2(static_cast<uint32_t>(src_f16[(int64_t)r * D_pad + c]), lo, hi);
    dst_bf16[idx] = __float2bfloat16(lo * eff);
}
