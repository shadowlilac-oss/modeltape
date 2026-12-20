#pragma once
// SM121A (Blackwell GB10) MXFP8 Flex-Attention Epilogues & Row Quantizers.
// - mxfp8_store_stsm256: STSM.16 + 0-conflict 64B-swizzled LDS.128 + 100%-active STG.E.EF.ENL2.256 (Fwd).
// - mxfp8_store_pair_256: 0-SMEM 0-barrier quad-transpose + STG.E.NA.EFL2.256 / REDG.BF16x8 (Bwd dQ & dKV).
// - mxfp8_quant_row8_e4m3 & mxfp8_quant_row8_bf16x4_e4m3: native SM121A row-8 E4M3 + UE8M0 quantizers.

#include "attention/bf16/bf16_epilogue.cuh"

// Quantize 8-elem FP32 row fragment to E4M3x8 + UE8M0 scale.
__device__ __forceinline__ void mxfp8_quant_row8_e4m3(
    const float (&vals)[8], uint32_t& out0, uint32_t& out2, uint32_t& sb_out, int lane
) {
    float inv_s;
    ptx_hw_ue8m0_scale_fp8(
        attn_quad_max_f32(attn_amax8_f32(vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], vals[6], vals[7])),
        sb_out, inv_s
    );
    out0 = transpose_2x2_u16_quad(
        ptx_cvt_f32x4_to_e4m3x4(vals[0] * inv_s, vals[1] * inv_s, vals[2] * inv_s, vals[3] * inv_s), lane
    );
    out2 = transpose_2x2_u16_quad(
        ptx_cvt_f32x4_to_e4m3x4(vals[4] * inv_s, vals[5] * inv_s, vals[6] * inv_s, vals[7] * inv_s), lane
    );
}

// Native SM121A BF16x2 -> UE8M0 + E4M3x8 row quantizer (HMNMX2 + HMUL2 + F2FP.E4M3.BF16, zero FP32 unpack!).
__device__ __forceinline__ void mxfp8_quant_row8_bf16x4_e4m3(
    uint32_t d0, uint32_t d1, uint32_t d2, uint32_t d3,
    uint32_t& out0, uint32_t& out2, uint32_t& sb_out, int lane
) {
    uint32_t mx = ptx_bf16x2_absmax(ptx_bf16x2_absmax(d0, d1), ptx_bf16x2_absmax(d2, d3));
    mx = ptx_bf16x2_absmax(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
    mx = ptx_bf16x2_absmax(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
    uint32_t lo = (mx & 0x7fffu) << 16;
    uint32_t hi = (mx & 0x7fff0000u);
    float amax = __uint_as_float(lo > hi ? lo : hi);
    float inv_s;
    ptx_hw_ue8m0_scale_fp8(amax, sb_out, inv_s);
    uint32_t inv_bf2 = ptx_inv_ue8m0_to_bf16x2(sb_out, inv_s == 0.0f);
    out0 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(d0, d1, inv_bf2), lane);
    out2 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(d2, d3, inv_bf2), lane);
}

template <int N_DN, bool APPLY_SCALE>
__device__ __forceinline__ void mxfp8_store_pair(
    __nv_bfloat16* out, const float (&acc)[4][N_DN], float sc_hi, float sc_lo,
    int r_hi, int r_lo, int T, int H, int h, int d_off, int D_stride, int D_col_lim, int lt
) {
    if (r_hi < T) {
        __nv_bfloat16* dst = out + (static_cast<int64_t>(r_hi) * H + h) * D_stride;
        attn_store_bf16_row<N_DN, false, APPLY_SCALE>(dst, acc[0], acc[1], sc_hi, d_off, D_col_lim, lt);
    }
    if (r_lo < T) {
        __nv_bfloat16* dst = out + (static_cast<int64_t>(r_lo) * H + h) * D_stride;
        attn_store_bf16_row<N_DN, false, APPLY_SCALE>(dst, acc[2], acc[3], sc_lo, d_off, D_col_lim, lt);
    }
}

// 0-SMEM 0-barrier quad-transpose + STG.E.NA.EFL2.256 / STG.E.EF.ENL2.256 / REDG.BF16x8, exact for asymmetric D_col_lim.
template <int N_DN, bool APPLY_SCALE, bool ALLOW_RED = false, bool L2_NORMAL = false>
__device__ __forceinline__ void mxfp8_store_pair_256(
    __nv_bfloat16* __restrict__ out, const float (&acc)[4][N_DN], float sc_hi, float sc_lo,
    int r_hi, int r_lo, int T, int H, int h, int d_off, int D_stride, int D_col_lim, int lt,
    bool use_red = false
) {
    bool use_vec;
    if constexpr (ALLOW_RED) {
        use_vec = use_red
            ? (((D_stride & 7) == 0) && ((D_col_lim & 7) == 0) && ((d_off & 7) == 0) && ((reinterpret_cast<uintptr_t>(out) & 15u) == 0u))
            : (((D_stride & 15) == 0) && ((D_col_lim & 15) == 0) && ((d_off & 15) == 0) && ((reinterpret_cast<uintptr_t>(out) & 31u) == 0u));
    } else {
        use_vec = ((D_stride & 15) == 0) && ((D_col_lim & 15) == 0) && ((d_off & 15) == 0)
               && ((reinterpret_cast<uintptr_t>(out) & 31u) == 0u);
    }
    bool v_hi = (r_hi < T);
    bool v_lo = (r_lo < T);
    __nv_bfloat16* dst_hi = v_hi ? (out + (static_cast<int64_t>(r_hi) * H + h) * D_stride) : out;
    __nv_bfloat16* dst_lo = v_lo ? (out + (static_cast<int64_t>(r_lo) * H + h) * D_stride) : out;
    bf16_store_row_256<N_DN, APPLY_SCALE, ALLOW_RED, L2_NORMAL>(
        dst_hi, acc[0], acc[1], sc_hi, d_off, D_col_lim, lt, v_hi, use_vec, use_red
    );
    bf16_store_row_256<N_DN, APPLY_SCALE, ALLOW_RED, L2_NORMAL>(
        dst_lo, acc[2], acc[3], sc_lo, d_off, D_col_lim, lt, v_lo, use_vec, use_red
    );
}

// Native SM121A STSM.16 + 0-conflict 64B-swizzled LDS.128 + 100%-active STG.E.EF.ENL2.256 epilogue.
// Reuses 1024 B/warp at smem_base (zero extra SMEM, supports all 13 buckets including 96 / 320 / 576!).
template <int D_PAD, int WARP_D, int N_DN, int N_CTHR, bool APPLY_SCALE>
__device__ __forceinline__ void mxfp8_store_stsm256(
    __nv_bfloat16* __restrict__ out, const float (&acc)[4][N_DN],
    float sc_hi, float sc_lo, uint32_t smem_base,
    int r_base, int T, int H, int h, int d_off, int my_k32,
    int D_stride, int D_col_lim, int wid, int lane
) {
    using WD = Mxfp8WarpDim<D_PAD, WARP_D>;
    bool use_vec = ((D_stride & 15) == 0) && ((reinterpret_cast<uintptr_t>(out) & 31u) == 0u);
    if (__builtin_expect(use_vec, 1)) {
        attn_bar_sync(10, N_CTHR);
        uint32_t w_smem = smem_base + static_cast<uint32_t>(wid) * 1024u;
        int r_st  = lane & 15;
        int cb_st = ((lane >> 4) & 1) * 16;
        uint32_t st_swz = static_cast<uint32_t>((r_st >> 1) & 3) << 4;
        uint32_t st_a0  = w_smem + static_cast<uint32_t>(r_st * 64) + (static_cast<uint32_t>(cb_st) ^ st_swz);
        uint32_t st_a1  = w_smem + static_cast<uint32_t>(r_st * 64) + (static_cast<uint32_t>(32 + cb_st) ^ st_swz);
        int r_ld  = lane >> 1;
        int cb_ld = (lane & 1) * 32;
        uint32_t ld_swz = static_cast<uint32_t>((r_ld >> 1) & 3) << 4;
        uint32_t ld_a0  = w_smem + static_cast<uint32_t>(r_ld * 64) + (static_cast<uint32_t>(cb_ld) ^ ld_swz);
        uint32_t ld_a1  = w_smem + static_cast<uint32_t>(r_ld * 64) + (static_cast<uint32_t>(cb_ld + 16) ^ ld_swz);
        int row_out = r_base + r_ld;
        __nv_bfloat16* row_ptr = (row_out < T)
            ? (out + (static_cast<int64_t>(row_out) * H + h) * D_stride) : nullptr;
        auto pack2 = [&](float a, float b, float sc) -> uint32_t {
            if constexpr (APPLY_SCALE) return f32x2_to_bf16x2(a * sc, b * sc);
            return f32x2_to_bf16x2(a, b);
        };
        #pragma unroll
        for (int k32 = 0; k32 < WD::K32_MAX; ++k32) {
            if constexpr (WD::K32_REM > 0) {
                if (k32 >= my_k32) break;
            }
            int dn = k32 * 4;
            ptx_stmatrix_x4_saddr(
                st_a0,
                pack2(acc[0][dn],     acc[1][dn],     sc_hi),
                pack2(acc[2][dn],     acc[3][dn],     sc_lo),
                pack2(acc[0][dn + 1], acc[1][dn + 1], sc_hi),
                pack2(acc[2][dn + 1], acc[3][dn + 1], sc_lo)
            );
            ptx_stmatrix_x4_saddr(
                st_a1,
                pack2(acc[0][dn + 2], acc[1][dn + 2], sc_hi),
                pack2(acc[2][dn + 2], acc[3][dn + 2], sc_lo),
                pack2(acc[0][dn + 3], acc[1][dn + 3], sc_hi),
                pack2(acc[2][dn + 3], acc[3][dn + 3], sc_lo)
            );
            ptx_bar_warp_sync();
            u32x8 vec;
            ptx_lds_v4_u32(ld_a0, vec.x0, vec.x1, vec.x2, vec.x3);
            ptx_lds_v4_u32(ld_a1, vec.x4, vec.x5, vec.x6, vec.x7);
            int col = d_off + k32 * 32 + (lane & 1) * 16;
            if (row_ptr != nullptr && col + 16 <= D_col_lim) {
                st_global_256_ef_en(row_ptr + col, vec);
            }
            if (k32 + 1 < WD::K32_MAX) ptx_bar_warp_sync();
        }
        attn_bar_sync(10, N_CTHR);
        return;
    }
    int g = lane >> 2;
    int lt = lane & 3;
    mxfp8_store_pair<N_DN, APPLY_SCALE>(
        out, acc, sc_hi, sc_lo, r_base + g, r_base + g + 8, T, H, h, d_off, D_stride, D_col_lim, lt
    );
}

// Fused 32-col P^T softmax + native SM121A BF16x2 dynamic per-row UE8M0 E4M3 quant + bf16x2 P^T cache.
template <int BQ_NT, bool COMPACT_PT = false, bool USE_F16 = false>
__device__ __forceinline__ float mxfp8_bwd_dkv_quant_pt_kc(
    float (&st_acc)[4][BQ_NT], uint32_t (&pt_bf16)[2][BQ_NT],
    const float2* sLD_qs, int wb, bool fast_fma, bool is_full, bool has_softcap,
    int q0, int kr_hi, int kr_lo, int T, int causal, int window_size,
    float sm_scale, float sm_scale_log2, float softcap,
    const int32_t* doc_start, const int32_t* doc_end,
    uint32_t& pa0, uint32_t& pa1, uint32_t& pa2, uint32_t& pa3, uint32_t& sfpt_reg,
    int lane, int lt, int t0
) {
    float md_hi = -1e30f;
    float md_lo = -1e30f;
    uint32_t sbh;
    uint32_t sbl;
    float inv_h;
    float inv_l;
    if constexpr (COMPACT_PT) {
        if (__builtin_expect(fast_fma, 1)) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q_in = (wb + j) * 8 + (lt << 1);
                float l0 = sLD_qs[q_in].x;
                float l1 = sLD_qs[q_in + 1].x;
                float d0 = __fmaf_rn(st_acc[0][wb + j], sm_scale_log2, -l0);
                float d1 = __fmaf_rn(st_acc[1][wb + j], sm_scale_log2, -l1);
                float d2 = __fmaf_rn(st_acc[2][wb + j], sm_scale_log2, -l0);
                float d3 = __fmaf_rn(st_acc[3][wb + j], sm_scale_log2, -l1);
                md_hi = fmaxf(md_hi, fmaxf(d0, d1));
                md_lo = fmaxf(md_lo, fmaxf(d2, d3));
                float p0 = fast_ex2_f32(d0);
                float p1 = fast_ex2_f32(d1);
                float p2 = fast_ex2_f32(d2);
                float p3 = fast_ex2_f32(d3);
                st_acc[0][wb + j] = p0;
                st_acc[1][wb + j] = p1;
                st_acc[2][wb + j] = p2;
                st_acc[3][wb + j] = p3;
                pt_bf16[0][wb + j] = USE_F16 ? pack_f32x2_to_f16x2_u32(p0, p1) : f32x2_to_bf16x2(p0, p1);
                pt_bf16[1][wb + j] = USE_F16 ? pack_f32x2_to_f16x2_u32(p2, p3) : f32x2_to_bf16x2(p2, p3);
            }
        } else {
            ptx_compiler_barrier();
            int ds_h = (doc_start != nullptr && kr_hi < T) ? doc_start[kr_hi] : 0;
            int de_h = (doc_end   != nullptr && kr_hi < T) ? doc_end[kr_hi]   : T;
            int ds_l = (doc_start != nullptr && kr_lo < T) ? doc_start[kr_lo] : 0;
            int de_l = (doc_end   != nullptr && kr_lo < T) ? doc_end[kr_lo]   : T;
            float sc_e = __uint_as_float(ptx_smem_epoch_u32(__float_as_uint(softcap)));
            float sc_cap       = has_softcap ? (sm_scale * attn_rcp_f32(sc_e)) : 0.0f;
            float softcap_log2 = has_softcap ? (sc_e * LOG2E_F) : 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int q_in = (wb + j) * 8 + (lt << 1);
                float l0 = sLD_qs[q_in].x;
                float l1 = sLD_qs[q_in + 1].x;
                float s0;
                float s1;
                float s2;
                float s3;
                float cd0 = 1.0f;
                float cd1 = 1.0f;
                float cd2 = 1.0f;
                float cd3 = 1.0f;
                if (has_softcap) {
                    float th0 = fast_tanh_f32(st_acc[0][wb + j] * sc_cap);
                    float th1 = fast_tanh_f32(st_acc[1][wb + j] * sc_cap);
                    float th2 = fast_tanh_f32(st_acc[2][wb + j] * sc_cap);
                    float th3 = fast_tanh_f32(st_acc[3][wb + j] * sc_cap);
                    s0 = softcap_log2 * th0;
                    s1 = softcap_log2 * th1;
                    s2 = softcap_log2 * th2;
                    s3 = softcap_log2 * th3;
                    cd0 = fmaf(-th0, th0, 1.0f);
                    cd1 = fmaf(-th1, th1, 1.0f);
                    cd2 = fmaf(-th2, th2, 1.0f);
                    cd3 = fmaf(-th3, th3, 1.0f);
                } else {
                    s0 = st_acc[0][wb + j] * sm_scale_log2;
                    s1 = st_acc[1][wb + j] * sm_scale_log2;
                    s2 = st_acc[2][wb + j] * sm_scale_log2;
                    s3 = st_acc[3][wb + j] * sm_scale_log2;
                }
                if (!is_full) {
                    int qc0 = q0 + q_in;
                    s0 = attn_apply_mask_dkv(s0, kr_hi, qc0,     ds_h, de_h, T, causal, window_size, -1e30f);
                    s1 = attn_apply_mask_dkv(s1, kr_hi, qc0 + 1, ds_h, de_h, T, causal, window_size, -1e30f);
                    s2 = attn_apply_mask_dkv(s2, kr_lo, qc0,     ds_l, de_l, T, causal, window_size, -1e30f);
                    s3 = attn_apply_mask_dkv(s3, kr_lo, qc0 + 1, ds_l, de_l, T, causal, window_size, -1e30f);
                }
                float d0 = s0 - l0;
                float d1 = s1 - l1;
                float d2 = s2 - l0;
                float d3 = s3 - l1;
                md_hi = fmaxf(md_hi, fmaxf(d0, d1));
                md_lo = fmaxf(md_lo, fmaxf(d2, d3));
                float p0 = fast_ex2_f32(d0);
                float p1 = fast_ex2_f32(d1);
                float p2 = fast_ex2_f32(d2);
                float p3 = fast_ex2_f32(d3);
                st_acc[0][wb + j] = p0;
                st_acc[1][wb + j] = p1;
                st_acc[2][wb + j] = p2;
                st_acc[3][wb + j] = p3;
                pt_bf16[0][wb + j] = USE_F16 ? pack_f32x2_to_f16x2_u32(p0 * cd0, p1 * cd1) : f32x2_to_bf16x2(p0 * cd0, p1 * cd1);
                pt_bf16[1][wb + j] = USE_F16 ? pack_f32x2_to_f16x2_u32(p2 * cd2, p3 * cd3) : f32x2_to_bf16x2(p2 * cd2, p3 * cd3);
            }
        }
        md_hi = attn_quad_max_f32(md_hi);
        md_lo = attn_quad_max_f32(md_lo);
        ptx_hw_ue8m0_scale_fp8(fast_ex2_f32(md_hi), sbh, inv_h);
        ptx_hw_ue8m0_scale_fp8(fast_ex2_f32(md_lo), sbl, inv_l);
        pa0 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(
            st_acc[0][wb] * inv_h, st_acc[1][wb] * inv_h, st_acc[0][wb + 1] * inv_h, st_acc[1][wb + 1] * inv_h), lane);
        pa1 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(
            st_acc[2][wb] * inv_l, st_acc[3][wb] * inv_l, st_acc[2][wb + 1] * inv_l, st_acc[3][wb + 1] * inv_l), lane);
        pa2 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(
            st_acc[0][wb + 2] * inv_h, st_acc[1][wb + 2] * inv_h, st_acc[0][wb + 3] * inv_h, st_acc[1][wb + 3] * inv_h), lane);
        pa3 = transpose_2x2_u16_quad(ptx_cvt_f32x4_to_e4m3x4(
            st_acc[2][wb + 2] * inv_l, st_acc[3][wb + 2] * inv_l, st_acc[2][wb + 3] * inv_l, st_acc[3][wb + 3] * inv_l), lane);
        sfpt_reg = (t0 == 0) ? sbh : sbl;
        return fmaxf(md_hi, md_lo);
    }
    if (__builtin_expect(fast_fma, 1)) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q_in = (wb + j) * 8 + (lt << 1);
            float l0 = sLD_qs[q_in].x;
            float l1 = sLD_qs[q_in + 1].x;
            float d0 = __fmaf_rn(st_acc[0][wb + j], sm_scale_log2, -l0);
            float d1 = __fmaf_rn(st_acc[1][wb + j], sm_scale_log2, -l1);
            float d2 = __fmaf_rn(st_acc[2][wb + j], sm_scale_log2, -l0);
            float d3 = __fmaf_rn(st_acc[3][wb + j], sm_scale_log2, -l1);
            md_hi = fmaxf(md_hi, fmaxf(d0, d1));
            md_lo = fmaxf(md_lo, fmaxf(d2, d3));
            pt_bf16[0][wb + j] = f32x2_to_bf16x2(fast_ex2_f32(d0), fast_ex2_f32(d1));
            pt_bf16[1][wb + j] = f32x2_to_bf16x2(fast_ex2_f32(d2), fast_ex2_f32(d3));
        }
        md_hi = attn_quad_max_f32(md_hi);
        md_lo = attn_quad_max_f32(md_lo);
        ptx_hw_ue8m0_scale_fp8(fast_ex2_f32(md_hi), sbh, inv_h);
        ptx_hw_ue8m0_scale_fp8(fast_ex2_f32(md_lo), sbl, inv_l);
        uint32_t inv_hb = ptx_inv_ue8m0_to_bf16x2(sbh, inv_h == 0.0f);
        uint32_t inv_lb = ptx_inv_ue8m0_to_bf16x2(sbl, inv_l == 0.0f);
        pa0 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(pt_bf16[0][wb],     pt_bf16[0][wb + 1], inv_hb), lane);
        pa1 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(pt_bf16[1][wb],     pt_bf16[1][wb + 1], inv_lb), lane);
        pa2 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(pt_bf16[0][wb + 2], pt_bf16[0][wb + 3], inv_hb), lane);
        pa3 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(pt_bf16[1][wb + 2], pt_bf16[1][wb + 3], inv_lb), lane);
    } else {
        ptx_compiler_barrier();
        uint32_t p_h[4];
        uint32_t p_l[4];
        int ds_h = (doc_start != nullptr && kr_hi < T) ? doc_start[kr_hi] : 0;
        int de_h = (doc_end   != nullptr && kr_hi < T) ? doc_end[kr_hi]   : T;
        int ds_l = (doc_start != nullptr && kr_lo < T) ? doc_start[kr_lo] : 0;
        int de_l = (doc_end   != nullptr && kr_lo < T) ? doc_end[kr_lo]   : T;
        float sc_cap       = has_softcap ? (sm_scale * attn_rcp_f32(softcap)) : 0.0f;
        float softcap_log2 = has_softcap ? (softcap * LOG2E_F) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int q_in = (wb + j) * 8 + (lt << 1);
            float l0 = sLD_qs[q_in].x;
            float l1 = sLD_qs[q_in + 1].x;
            float s0;
            float s1;
            float s2;
            float s3;
            float cd0 = 1.0f;
            float cd1 = 1.0f;
            float cd2 = 1.0f;
            float cd3 = 1.0f;
            if (has_softcap) {
                float th0 = fast_tanh_f32(st_acc[0][wb + j] * sc_cap);
                float th1 = fast_tanh_f32(st_acc[1][wb + j] * sc_cap);
                float th2 = fast_tanh_f32(st_acc[2][wb + j] * sc_cap);
                float th3 = fast_tanh_f32(st_acc[3][wb + j] * sc_cap);
                s0 = softcap_log2 * th0;
                s1 = softcap_log2 * th1;
                s2 = softcap_log2 * th2;
                s3 = softcap_log2 * th3;
                cd0 = fmaf(-th0, th0, 1.0f);
                cd1 = fmaf(-th1, th1, 1.0f);
                cd2 = fmaf(-th2, th2, 1.0f);
                cd3 = fmaf(-th3, th3, 1.0f);
            } else {
                s0 = st_acc[0][wb + j] * sm_scale_log2;
                s1 = st_acc[1][wb + j] * sm_scale_log2;
                s2 = st_acc[2][wb + j] * sm_scale_log2;
                s3 = st_acc[3][wb + j] * sm_scale_log2;
            }
            if (!is_full) {
                int qc0 = q0 + q_in;
                s0 = attn_apply_mask_dkv(s0, kr_hi, qc0,     ds_h, de_h, T, causal, window_size, -1e30f);
                s1 = attn_apply_mask_dkv(s1, kr_hi, qc0 + 1, ds_h, de_h, T, causal, window_size, -1e30f);
                s2 = attn_apply_mask_dkv(s2, kr_lo, qc0,     ds_l, de_l, T, causal, window_size, -1e30f);
                s3 = attn_apply_mask_dkv(s3, kr_lo, qc0 + 1, ds_l, de_l, T, causal, window_size, -1e30f);
            }
            float d0 = s0 - l0;
            float d1 = s1 - l1;
            float d2 = s2 - l0;
            float d3 = s3 - l1;
            md_hi = fmaxf(md_hi, fmaxf(d0, d1));
            md_lo = fmaxf(md_lo, fmaxf(d2, d3));
            float p0 = fast_ex2_f32(d0);
            float p1 = fast_ex2_f32(d1);
            float p2 = fast_ex2_f32(d2);
            float p3 = fast_ex2_f32(d3);
            p_h[j] = f32x2_to_bf16x2(p0, p1);
            p_l[j] = f32x2_to_bf16x2(p2, p3);
            pt_bf16[0][wb + j] = has_softcap ? f32x2_to_bf16x2(p0 * cd0, p1 * cd1) : p_h[j];
            pt_bf16[1][wb + j] = has_softcap ? f32x2_to_bf16x2(p2 * cd2, p3 * cd3) : p_l[j];
        }
        md_hi = attn_quad_max_f32(md_hi);
        md_lo = attn_quad_max_f32(md_lo);
        ptx_hw_ue8m0_scale_fp8(fast_ex2_f32(md_hi), sbh, inv_h);
        ptx_hw_ue8m0_scale_fp8(fast_ex2_f32(md_lo), sbl, inv_l);
        uint32_t inv_hb = ptx_inv_ue8m0_to_bf16x2(sbh, inv_h == 0.0f);
        uint32_t inv_lb = ptx_inv_ue8m0_to_bf16x2(sbl, inv_l == 0.0f);
        pa0 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(p_h[0], p_h[1], inv_hb), lane);
        pa1 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(p_l[0], p_l[1], inv_lb), lane);
        pa2 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(p_h[2], p_h[3], inv_hb), lane);
        pa3 = transpose_2x2_u16_quad(ptx_cvt_bf16x4_scaled_to_e4m3x4(p_l[2], p_l[3], inv_lb), lane);
    }
    sfpt_reg = (t0 == 0) ? sbh : sbl;
    return fmaxf(md_hi, md_lo);
}
