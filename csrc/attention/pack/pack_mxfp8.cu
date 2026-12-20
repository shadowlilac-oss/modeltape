// SM121A (Blackwell GB10) 0-Dynamic-SMEM Zero-Hole Row-Coalesced Register-Resident MXFP8 Packers (0B spills):
//   - 2 rows x 16 contiguous cols/thread (32 elems/thread in registers, 0B dynamic SMEM across all 6 buckets!)
//   - Zero-hole coalesced LDG.256 (L2::128B on non-256B rows, L2::256B on 256B-multiple rows)
//   - Even/odd pair swap -> 100% active PTX 8.8 STG.E.NA.ELL2.256 + packed u32 dst_sf
//   - 0 SMEM atomics, 0 s_dot SMEM, 1 barrier (down from 3), PTX 8.6 FHFMA.BF16 dot, CTA-reduced REDG d_sink.

#include "attention/attn_common.cuh"

__device__ __forceinline__ u32x8 pack_mxfp8_ld_bf16x16_guarded(
    const __nv_bfloat16* rp, int c0, int D_in
) {
    u32x8 v = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (c0 + 16 <= D_in) {
        uintptr_t addr = reinterpret_cast<uintptr_t>(rp);
        if ((addr & 31u) == 0u) return ld_global_256_ef_efl2_128b(rp);
        if ((addr & 15u) == 0u) {
            uint4 v0 = *reinterpret_cast<const uint4*>(rp);
            uint4 v1 = *reinterpret_cast<const uint4*>(rp + 8);
            return {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
        }
        if ((addr & 3u) == 0u) {
            const uint32_t* p32 = reinterpret_cast<const uint32_t*>(rp);
            return {p32[0], p32[1], p32[2], p32[3], p32[4], p32[5], p32[6], p32[7]};
        }
    }
    if (c0 < D_in) {
        uint32_t u[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint16_t lo = (c0 + 2 * i < D_in)     ? __bfloat16_as_ushort(rp[2 * i])     : 0u;
            uint16_t hi = (c0 + 2 * i + 1 < D_in) ? __bfloat16_as_ushort(rp[2 * i + 1]) : 0u;
            u[i] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
        }
        return {u[0], u[1], u[2], u[3], u[4], u[5], u[6], u[7]};
    }
    return v;
}

__device__ __forceinline__ u32x8 pack_mxfp8_ld_bf16x16(
    const __nv_bfloat16* row_ptr, int c0, int D_in, bool fast_aligned
) {
    if (fast_aligned && c0 + 16 <= D_in) {
        return ld_global_256_ef_efl2(row_ptr + c0);
    }
    return pack_mxfp8_ld_bf16x16_guarded(row_ptr + c0, c0, D_in);
}

__device__ __forceinline__ float pack_mxfp8_bf16x16_dot_f32(const u32x8& vd, const u32x8& vo) {
    float acc = 0.0f;
    acc = ptx_bf16x2_dot_acc_f32(vd.x0, vo.x0, acc);
    acc = ptx_bf16x2_dot_acc_f32(vd.x1, vo.x1, acc);
    acc = ptx_bf16x2_dot_acc_f32(vd.x2, vo.x2, acc);
    acc = ptx_bf16x2_dot_acc_f32(vd.x3, vo.x3, acc);
    acc = ptx_bf16x2_dot_acc_f32(vd.x4, vo.x4, acc);
    acc = ptx_bf16x2_dot_acc_f32(vd.x5, vo.x5, acc);
    acc = ptx_bf16x2_dot_acc_f32(vd.x6, vo.x6, acc);
    acc = ptx_bf16x2_dot_acc_f32(vd.x7, vo.x7, acc);
    return acc;
}

// Even lane writes 32B of row0, odd lane writes 32B of row1 -> 100% active STG.E.NA.ELL2.256!
__device__ __forceinline__ void pack_mxfp8_st_pair256(
    uint8_t* dst_fp8, int row0, int row1, int T, int H, int h, int D_pad, int d32,
    bool active, uint4 q0, uint4 q1, int lane
) {
    bool is_odd = (lane & 1) != 0;
    uint32_t s0 = is_odd ? q0.x : q1.x;
    uint32_t s1 = is_odd ? q0.y : q1.y;
    uint32_t s2 = is_odd ? q0.z : q1.z;
    uint32_t s3 = is_odd ? q0.w : q1.w;
    uint32_t r0 = __shfl_xor_sync(0xffffffffu, s0, 1);
    uint32_t r1 = __shfl_xor_sync(0xffffffffu, s1, 1);
    uint32_t r2 = __shfl_xor_sync(0xffffffffu, s2, 1);
    uint32_t r3 = __shfl_xor_sync(0xffffffffu, s3, 1);
    int my_row = is_odd ? row1 : row0;
    if (active && my_row < T) {
        u32x8 out = is_odd
            ? u32x8{r0, r1, r2, r3, q1.x, q1.y, q1.z, q1.w}
            : u32x8{q0.x, q0.y, q0.z, q0.w, r0, r1, r2, r3};
        st_global_256_na_ell2(
            dst_fp8 + (static_cast<int64_t>(my_row) * H + h) * D_pad + d32 * 32, out
        );
    }
}

__device__ __forceinline__ void pack_mxfp8_write_sf_u32(
    uint8_t* dst_sf, int64_t sf_base, int r_in, int c16, int d32_base,
    int n_d32, int sf_stride, int stride_d32, uint32_t sbu
) {
    // Must be called warp-uniformly (all 32 lanes of warp 0 active).
    int d32_g = d32_base + (c16 >> 1);
    uint32_t my_sf = (d32_g < n_d32) ? (sbu & 0xffu) : 127u;
    if (stride_d32 == 2) {
        uint32_t b1 = __shfl_sync(0xffffffffu, my_sf, 2);
        if (r_in == 0 && c16 == 0) {
            *reinterpret_cast<uint32_t*>(&dst_sf[sf_base]) =
                my_sf | (b1 << 8) | (127u << 16) | (127u << 24);
        }
    } else {
        int base_c = c16 & ~7;
        uint32_t b0 = my_sf;
        uint32_t b1 = __shfl_sync(0xffffffffu, my_sf, base_c | 2);
        uint32_t b2 = __shfl_sync(0xffffffffu, my_sf, base_c | 4);
        uint32_t b3 = __shfl_sync(0xffffffffu, my_sf, base_c | 6);
        if (r_in == 0 && (c16 & 7) == 0 && d32_g < sf_stride) {
            *reinterpret_cast<uint32_t*>(&dst_sf[sf_base + d32_g]) =
                b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
}

// Grid: (cdiv(T, 32), H_k, V_ONLY ? 1 : 2), Block: (stride_d32 * 32, 1, 1) where stride_d32 in {2, 4, 8, 16}.
// Supports arbitrary D_pad <= 1024 (including decoupled MLA DK_pad=576 -> n_d32=18 via chunked d32_base loop).
template <bool V_ONLY>
__device__ __forceinline__ void attn_pack_kv_mxfp8_2d_impl(
    const __nv_bfloat16* __restrict__ K_src, uint8_t* __restrict__ K_fp8, uint8_t* __restrict__ K_sf,
    const __nv_bfloat16* __restrict__ V_src, uint8_t* __restrict__ V_fp8, uint8_t* __restrict__ V_sf,
    int T, int H_k, int D_k, int DK_pad, int sfk_str, int D_v, int DV_pad, int sfv_str
) {
    ptx_pdl_wait();
    __shared__ uint32_t s_am[16][16];

    bool is_v = V_ONLY ? true : (blockIdx.z != 0);
    const __nv_bfloat16* src = is_v ? V_src : K_src;
    uint8_t* dst_fp8 = is_v ? V_fp8 : K_fp8;
    uint8_t* dst_sf = is_v ? V_sf : K_sf;
    int D_in = is_v ? D_v : D_k;
    int D_pad = is_v ? DV_pad : DK_pad;
    int sf_stride = is_v ? sfv_str : sfk_str;

    int t32 = static_cast<int>(blockIdx.x);
    int h = static_cast<int>(blockIdx.y);
    int tid = static_cast<int>(threadIdx.x);
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = static_cast<int>(blockDim.x) >> 5;
    int stride_d32 = n_warps;
    int stride_c16 = stride_d32 << 1;
    int shift_c16 = __ffs(stride_c16) - 1;
    int r_in = tid >> shift_c16;        // 0..15
    int c16 = tid & (stride_c16 - 1);   // 0..stride_c16-1
    int d32 = c16 >> 1;
    int n_d32 = D_pad >> 5;
    int n_t32 = (T + 31) >> 5;
    int row0 = t32 * 32 + r_in;
    int row1 = row0 + 16;
    bool fast_aligned = ((((uintptr_t)src) & 31u) == 0u) && ((D_in & 15) == 0);
    int64_t sf_base = (static_cast<int64_t>(h) * n_t32 + t32) * sf_stride;

    for (int d32_base = 0; d32_base < n_d32; d32_base += stride_d32) {
        int d32_g = d32_base + d32;
        int c0 = d32_base * 32 + c16 * 16;
        bool active = (d32_g < n_d32);

        u32x8 v0 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        u32x8 v1 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        float am = 0.0f;
        if (active) {
            if (row0 < T) {
                v0 = pack_mxfp8_ld_bf16x16(
                    src + (static_cast<int64_t>(row0) * H_k + h) * D_in, c0, D_in, fast_aligned
                );
            }
            if (row1 < T) {
                v1 = pack_mxfp8_ld_bf16x16(
                    src + (static_cast<int64_t>(row1) * H_k + h) * D_in, c0, D_in, fast_aligned
                );
            }
            am = fmaxf(ptx_bf16x16_absmax_f32(v0), ptx_bf16x16_absmax_f32(v1));
        }

        // Intra-warp reduction: pair (c16 ^ 1) + rows within warp (zero SMEM atomics!)
        am = pair_reduce_max(am);
        for (int off = 16; off >= stride_c16; off >>= 1) {
            am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
        }
        if (lane < stride_c16 && (lane & 1) == 0 && (d32_base + (lane >> 1)) < n_d32) {
            s_am[wid][lane >> 1] = __float_as_uint(am) & 0x7fffffffu;
        }
        __syncthreads();

        uint32_t sbu = 127u;
        uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
        uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
        if (active) {
            uint32_t m_bits = s_am[0][d32];
            for (int w = 1; w < n_warps; ++w) {
                uint32_t cand = s_am[w][d32];
                if (cand > m_bits) m_bits = cand;
            }
            float inv_s;
            ptx_hw_ue8m0_scale_fp8(__uint_as_float(m_bits), sbu, inv_s);
            uint32_t inv_bf2 = ptx_inv_ue8m0_to_bf16x2(sbu, inv_s == 0.0f);
            if (row0 < T) q0 = ptx_cvt_bf16x16_scaled_to_e4m3x16(v0, inv_bf2);
            if (row1 < T) q1 = ptx_cvt_bf16x16_scaled_to_e4m3x16(v1, inv_bf2);
        }
        pack_mxfp8_st_pair256(dst_fp8, row0, row1, T, H_k, h, D_pad, d32_g, active, q0, q1, lane);
        if (wid == 0) {
            pack_mxfp8_write_sf_u32(dst_sf, sf_base, r_in, c16, d32_base, n_d32, sf_stride, stride_d32, sbu);
        }
        if (d32_base + stride_d32 < n_d32) {
            __syncthreads();
        }
    }
    ptx_pdl_launch_dependents();
}

extern "C" __global__ __launch_bounds__(512, 2) void mt_attn_pack_kv_mxfp8_2d(
    const __nv_bfloat16* K_src, uint8_t* K_fp8, uint8_t* K_sf,
    const __nv_bfloat16* V_src, uint8_t* V_fp8, uint8_t* V_sf,
    int T, int H_k, int D_k, int DK_pad, int sfk_str, int D_v, int DV_pad, int sfv_str
) {
    attn_pack_kv_mxfp8_2d_impl<false>(
        K_src, K_fp8, K_sf, V_src, V_fp8, V_sf, T, H_k, D_k, DK_pad, sfk_str, D_v, DV_pad, sfv_str
    );
}

extern "C" __global__ __launch_bounds__(512, 2) void mt_attn_pack_v_mxfp8_2d(
    const __nv_bfloat16* K_src, uint8_t* K_fp8, uint8_t* K_sf,
    const __nv_bfloat16* V_src, uint8_t* V_fp8, uint8_t* V_sf,
    int T, int H_k, int D_k, int DK_pad, int sfk_str, int D_v, int DV_pad, int sfv_str
) {
    attn_pack_kv_mxfp8_2d_impl<true>(
        K_src, K_fp8, K_sf, V_src, V_fp8, V_sf, T, H_k, D_k, DK_pad, sfk_str, D_v, DV_pad, sfv_str
    );
}

// Grid: (H_q, cdiv(T, 32), 1), Block: (stride_d32 * 32, 1, 1) where stride_d32 in {2, 4, 8, 16}.
extern "C" __global__ __launch_bounds__(512, 2) void mt_attn_pack_do_delta_dsink_mxfp8(
    const __nv_bfloat16* __restrict__ dO,      // [T, H_q, D_v]
    const __nv_bfloat16* __restrict__ O,       // [T, H_q, D_v]
    const float* __restrict__ LSE_log2,        // [T, H_q]
    const __nv_bfloat16* __restrict__ sink,    // optional [H_q]
    uint8_t* __restrict__ dst_fp8,             // [T, H_q, D_pad]
    uint8_t* __restrict__ dst_sf,              // [H_q, n_t32, sf_stride]
    float* __restrict__ Delta,                 // optional [T, H_q]
    float2* __restrict__ LD_ht,                // [H_q, T_pad]
    float* __restrict__ d_sink_f32,            // optional [H_q]
    int T, int T_pad, int H_q, int D_v, int D_pad, int sf_stride
) {
    __shared__ uint32_t s_am[16][16];
    __shared__ float s_dsink[16];

    int h = static_cast<int>(blockIdx.x);
    int t32 = static_cast<int>(blockIdx.y);
    int tid = static_cast<int>(threadIdx.x);
    int wid = tid >> 5;
    int lane = tid & 31;
    int n_warps = static_cast<int>(blockDim.x) >> 5;
    int stride_d32 = n_warps;
    int stride_c16 = stride_d32 << 1;
    int shift_c16 = __ffs(stride_c16) - 1;
    int r_in = tid >> shift_c16;
    int c16 = tid & (stride_c16 - 1);
    int d32 = c16 >> 1;
    int c0 = c16 * 16;
    int n_d32 = D_pad >> 5;
    int n_t32 = (T + 31) >> 5;
    int row0 = t32 * 32 + r_in;
    int row1 = row0 + 16;
    bool active = (d32 < n_d32);
    bool fast_do = ((((uintptr_t)dO) & 31u) == 0u) && ((D_v & 15) == 0);
    bool fast_o = ((((uintptr_t)O) & 31u) == 0u) && ((D_v & 15) == 0);
    bool has_sink = (sink != nullptr && d_sink_f32 != nullptr);

    int64_t th0 = static_cast<int64_t>(row0) * H_q + h;
    int64_t th1 = static_cast<int64_t>(row1) * H_q + h;

    // Preload Forward-pass tensors (O, LSE_log2, sink) BEFORE ptx_pdl_wait()!
    float lval0 = (c16 == 0 && row0 < T) ? __ldg(&LSE_log2[th0]) : 0.0f;
    float lval1 = (c16 == 0 && row1 < T) ? __ldg(&LSE_log2[th1]) : 0.0f;
    float sv_log2 = (c16 == 0 && has_sink) ? (__bfloat162float(sink[h]) * LOG2E_F) : 0.0f;
    u32x8 vo0 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    u32x8 vo1 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    if (active) {
        if (row0 < T) vo0 = pack_mxfp8_ld_bf16x16(O + th0 * D_v, c0, D_v, fast_o);
        if (row1 < T) vo1 = pack_mxfp8_ld_bf16x16(O + th1 * D_v, c0, D_v, fast_o);
    }

    ptx_pdl_wait();

    u32x8 vd0 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    u32x8 vd1 = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
    float am = 0.0f;
    float dot0 = 0.0f;
    float dot1 = 0.0f;
    if (active) {
        if (row0 < T) vd0 = pack_mxfp8_ld_bf16x16(dO + th0 * D_v, c0, D_v, fast_do);
        if (row1 < T) vd1 = pack_mxfp8_ld_bf16x16(dO + th1 * D_v, c0, D_v, fast_do);
        if (row0 < T) dot0 = pack_mxfp8_bf16x16_dot_f32(vd0, vo0);
        if (row1 < T) dot1 = pack_mxfp8_bf16x16_dot_f32(vd1, vo1);
        am = fmaxf(ptx_bf16x16_absmax_f32(vd0), ptx_bf16x16_absmax_f32(vd1));
    }

    // Intra-warp row dot reduction across contiguous c16 lanes (0 s_dot SMEM!)
    for (int off = 1; off < stride_c16; off <<= 1) {
        dot0 += __shfl_xor_sync(0xffffffffu, dot0, off);
        dot1 += __shfl_xor_sync(0xffffffffu, dot1, off);
    }
    float dsink_lane = 0.0f;
    if (c16 == 0) {
        if (row0 < T) {
            if (Delta != nullptr) Delta[th0] = dot0;
            st_global_64_na_el(
                &LD_ht[static_cast<int64_t>(h) * T_pad + row0],
                make_uint2(__float_as_uint(lval0), __float_as_uint(dot0))
            );
            if (has_sink) dsink_lane -= fast_ex2_f32(sv_log2 - lval0) * dot0;
        }
        if (row1 < T) {
            if (Delta != nullptr) Delta[th1] = dot1;
            st_global_64_na_el(
                &LD_ht[static_cast<int64_t>(h) * T_pad + row1],
                make_uint2(__float_as_uint(lval1), __float_as_uint(dot1))
            );
            if (has_sink) dsink_lane -= fast_ex2_f32(sv_log2 - lval1) * dot1;
        }
    }
    if (has_sink) {
        float ws = warp_reduce_sum(dsink_lane);
        if (lane == 0) s_dsink[wid] = ws;
    }

    am = pair_reduce_max(am);
    for (int off = 16; off >= stride_c16; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    }
    if (lane < stride_c16 && (lane & 1) == 0 && (lane >> 1) < n_d32) {
        s_am[wid][lane >> 1] = __float_as_uint(am) & 0x7fffffffu;
    }
    __syncthreads();

    uint32_t sbu = 127u;
    uint4 q0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 q1 = make_uint4(0u, 0u, 0u, 0u);
    if (active) {
        uint32_t m_bits = s_am[0][d32];
        for (int w = 1; w < n_warps; ++w) {
            uint32_t cand = s_am[w][d32];
            if (cand > m_bits) m_bits = cand;
        }
        float inv_s;
        ptx_hw_ue8m0_scale_fp8(__uint_as_float(m_bits), sbu, inv_s);
        uint32_t inv_bf2 = ptx_inv_ue8m0_to_bf16x2(sbu, inv_s == 0.0f);
        if (row0 < T) q0 = ptx_cvt_bf16x16_scaled_to_e4m3x16(vd0, inv_bf2);
        if (row1 < T) q1 = ptx_cvt_bf16x16_scaled_to_e4m3x16(vd1, inv_bf2);
    }
    pack_mxfp8_st_pair256(dst_fp8, row0, row1, T, H_q, h, D_pad, d32, active, q0, q1, lane);
    if (wid == 0) {
        int64_t sf_base = (static_cast<int64_t>(h) * n_t32 + t32) * sf_stride;
        pack_mxfp8_write_sf_u32(dst_sf, sf_base, r_in, c16, 0, n_d32, sf_stride, stride_d32, sbu);
        if (has_sink) {
            float v = (lane < n_warps) ? s_dsink[lane] : 0.0f;
            v = warp_reduce_sum(v);
            if (lane == 0 && v != 0.0f) {
                red_global_add_f32_noftz_hint(&d_sink_f32[h], v, ptx_createpolicy_l2_evict_last());
            }
        }
        if (t32 == n_t32 - 1) {
            for (int r = T + lane; r < T_pad; r += 32) {
                st_global_64_na_el(
                    &LD_ht[static_cast<int64_t>(h) * T_pad + r],
                    make_uint2(__float_as_uint(1e30f), 0u)
                );
            }
        }
    }
    ptx_pdl_launch_dependents();
}
