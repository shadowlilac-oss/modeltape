// SM121A (Blackwell GB10) Fused K+V Multi-Row-Per-Warp Dual Flat Quantizer
// (BF16 -> NVFP4 UE4M3 + MXFP8 E4M3/UE8M0) for Gather-Sparse NVFP4 Flex-Attention.
// Single launch (grid_y=2: y=0 K [fp4 hot], y=1 V [fp8 hot]), 32 elem/lane sub-warp groups,
// 256-bit STG.E.NA.{EL,EF}L2.256 on both FP4 & FP8 outputs, packed 32-bit SF4 stores,
// zero bwd-only writes when !has_bwd (nullptr outputs), general decoupled MLA <= (576, 512).
#include "attention/gather/nvfp4/nvfp4_gather_common.cuh"

template <int D_PAD, bool FP4_HOT>
__device__ __forceinline__ void gs_quant_nvfp4_dual_rows_subwarp(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sf4,
    uint8_t* __restrict__ out_fp8, float* __restrict__ out_sc8,
    int N_rows, int D_in, int rows_per_cta
) {
    constexpr int N32 = D_PAD / 32;
    static_assert((D_PAD % 64) == 0 && N32 >= 2 && N32 <= 32, "D_PAD must be multiple of 64 in [64, 576]");
    constexpr int GRP_SZ = (N32 <= 2) ? 2 : ((N32 <= 4) ? 4 : ((N32 <= 8) ? 8 : ((N32 <= 16) ? 16 : 32)));
    constexpr int R_STEP = 256 / GRP_SZ;

    int tid = threadIdx.x;
    int grp_id = tid / GRP_SZ;
    int grp_lane = tid & (GRP_SZ - 1);
    int row0 = static_cast<int>(blockIdx.x) * rows_per_cta;
    int n_iters = (rows_per_cta + R_STEP - 1) / R_STEP;

    uint64_t pol_el = ptx_createpolicy_l2_evict_last();
    uint64_t pol_ef = ptx_createpolicy_l2_evict_first();
    uint64_t pol_4  = FP4_HOT ? pol_el : pol_ef;
    bool write_fp4  = (out_fp4 != nullptr);
    bool write_fp8  = (out_fp8 != nullptr);

    for (int it = 0; it < n_iters; ++it) {
        int r_in = grp_id + it * R_STEP;
        int row = row0 + r_in;
        bool row_ok = (r_in < rows_per_cta) && (row < N_rows);

        u32x8 v0{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        u32x8 v1{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        float am0 = 0.0f;
        float am1 = 0.0f;
        if (row_ok && grp_lane < N32) {
            int c0 = grp_lane * 32;
            const __nv_bfloat16* rp = src + static_cast<int64_t>(row) * D_in;
            v0 = gs_load_bf16x16(rp + c0,      c0,      D_in);
            v1 = gs_load_bf16x16(rp + c0 + 16, c0 + 16, D_in);
            am0 = ptx_bf16x16_absmax_f32(v0);
            am1 = ptx_bf16x16_absmax_f32(v1);
        }
        float am = fmaxf(am0, am1);
        if constexpr (GRP_SZ == 32) {
            am = warp_reduce_amax_f32(am);
        } else {
            #pragma unroll
            for (int sh = GRP_SZ / 2; sh >= 1; sh >>= 1) {
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
            }
        }
        uint32_t sb8;
        float inv8;
        ptx_hw_ue8m0_scale_fp8(am, sb8, inv8);

        if (write_fp4) {
            uint32_t q0 = 0u, q1 = 0u, q2 = 0u, q3 = 0u;
            uint8_t sf0 = 0u, sf1 = 0u;
            if (row_ok && grp_lane < N32) {
                gs_nv4_quant_e2m1_block16(v0, am0, inv8, q0, q1, sf0);
                gs_nv4_quant_e2m1_block16(v1, am1, inv8, q2, q3, sf1);
            }
            uint32_t sf_pair = static_cast<uint32_t>(sf0) | (static_cast<uint32_t>(sf1) << 8);
            uint32_t q4    = __shfl_down_sync(0xffffffffu, q0, 1);
            uint32_t q5    = __shfl_down_sync(0xffffffffu, q1, 1);
            uint32_t q6    = __shfl_down_sync(0xffffffffu, q2, 1);
            uint32_t q7    = __shfl_down_sync(0xffffffffu, q3, 1);
            uint32_t sf_hi = __shfl_down_sync(0xffffffffu, sf_pair, 1);
            if (row_ok && ((grp_lane & 1) == 0) && grp_lane < N32) {
                u32x8 pk4{q0, q1, q2, q3, q4, q5, q6, q7};
                void* dst4 = out_fp4 + static_cast<int64_t>(row) * (D_PAD / 2) + (grp_lane >> 1) * 32;
                if constexpr (FP4_HOT) {
                    st_global_256_na_ell2(dst4, pk4);
                } else {
                    st_global_256_na_efl2(dst4, pk4);
                }
                if (out_sf4 != nullptr) {
                    st_global_32_na_hint(
                        out_sf4 + static_cast<int64_t>(row) * (D_PAD / 16) + (grp_lane >> 1) * 4,
                        sf_pair | (sf_hi << 16), pol_4
                    );
                }
            }
        }

        if (write_fp8) {
            uint32_t inv8_bf2 = ptx_inv_ue8m0_to_bf16x2(sb8, inv8 == 0.0f);
            if (row_ok && grp_lane < N32) {
                uint4 e0 = ptx_cvt_bf16x16_scaled_to_e4m3x16(v0, inv8_bf2);
                uint4 e1 = ptx_cvt_bf16x16_scaled_to_e4m3x16(v1, inv8_bf2);
                u32x8 pk8{e0.x, e0.y, e0.z, e0.w, e1.x, e1.y, e1.z, e1.w};
                void* dst8 = out_fp8 + static_cast<int64_t>(row) * D_PAD + grp_lane * 32;
                if constexpr (FP4_HOT) {
                    st_global_256_na_efl2(dst8, pk8);
                } else {
                    st_global_256_na_ell2(dst8, pk8);
                }
            }
        }

        if (row_ok && grp_lane == 0) {
            float sc_val = (inv8 == 0.0f) ? 0.0f : __uint_as_float(sb8 << 23);
            st_global_32_na_hint(out_sc8 + row, __float_as_uint(sc_val), pol_el);
        }
    }
}

template <int DK_PAD, int DV_PAD>
__device__ __forceinline__ void attn_fused_quant_kv_nvfp4_impl(
    const __nv_bfloat16* __restrict__ K_src,
    uint8_t* __restrict__ K_fp4, uint8_t* __restrict__ K_sf4,
    uint8_t* __restrict__ K_fp8, float* __restrict__ K_sc8,
    const __nv_bfloat16* __restrict__ V_src,
    uint8_t* __restrict__ V_fp4, uint8_t* __restrict__ V_sf4,
    uint8_t* __restrict__ V_fp8, float* __restrict__ V_sc8,
    int N_rows, int D_k, int D_v
) {
    constexpr int NK32 = DK_PAD / 32;
    constexpr int GK   = (NK32 <= 2) ? 2 : ((NK32 <= 4) ? 4 : ((NK32 <= 8) ? 8 : ((NK32 <= 16) ? 16 : 32)));
    constexpr int ROWS_PER_CTA = 256 / GK;
    ptx_pdl_wait();
    if (blockIdx.y == 0) {
        gs_quant_nvfp4_dual_rows_subwarp<DK_PAD, true>(
            K_src, K_fp4, K_sf4, K_fp8, K_sc8, N_rows, D_k, ROWS_PER_CTA
        );
    } else {
        gs_quant_nvfp4_dual_rows_subwarp<DV_PAD, false>(
            V_src, V_fp4, V_sf4, V_fp8, V_sc8, N_rows, D_v, ROWS_PER_CTA
        );
    }
    ptx_pdl_launch_dependents();
}

#define DEF_FUSED_QUANT_KV_NVFP4(NAME, DKP, DVP) \
extern "C" __global__ __launch_bounds__(256, 4) void NAME( \
    const __nv_bfloat16* ks, uint8_t* k4, uint8_t* ksf4, uint8_t* k8, float* ksc8, \
    const __nv_bfloat16* vs, uint8_t* v4, uint8_t* vsf4, uint8_t* v8, float* vsc8, \
    int N_rows, int D_k, int D_v \
) { \
    attn_fused_quant_kv_nvfp4_impl<DKP, DVP>(ks, k4, ksf4, k8, ksc8, vs, v4, vsf4, v8, vsc8, N_rows, D_k, D_v); \
}

DEF_FUSED_QUANT_KV_NVFP4(mt_attn_flat_quant_kv_nvfp4_64,       64,  64)
DEF_FUSED_QUANT_KV_NVFP4(mt_attn_flat_quant_kv_nvfp4_128_64,  128,  64)
DEF_FUSED_QUANT_KV_NVFP4(mt_attn_flat_quant_kv_nvfp4_128,     128, 128)
DEF_FUSED_QUANT_KV_NVFP4(mt_attn_flat_quant_kv_nvfp4_mla192,  192, 128)
DEF_FUSED_QUANT_KV_NVFP4(mt_attn_flat_quant_kv_nvfp4_256_128, 256, 128)
DEF_FUSED_QUANT_KV_NVFP4(mt_attn_flat_quant_kv_nvfp4_256,     256, 256)
DEF_FUSED_QUANT_KV_NVFP4(mt_attn_flat_quant_kv_nvfp4_320_256, 320, 256)
DEF_FUSED_QUANT_KV_NVFP4(mt_attn_flat_quant_kv_nvfp4_512_256, 512, 256)
DEF_FUSED_QUANT_KV_NVFP4(mt_attn_flat_quant_kv_nvfp4_512,     512, 512)
DEF_FUSED_QUANT_KV_NVFP4(mt_attn_flat_quant_kv_nvfp4_576_512, 576, 512)
