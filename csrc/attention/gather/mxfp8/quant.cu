// SM121A (Blackwell GB10) Fused K+V Multi-Row-Per-Warp BF16 -> MXFP8 (E4M3 + UE8M0) Quantizer.
// Single kernel launch (grid_y=2: y=0 K, y=1 V), 100% active lanes via sub-warp groups (32 elem/lane),
// 256-bit LDG.EF.EFL2 + 256-bit STG.E.NA.ELL2.256, general decoupled MLA up to (576, 512), 0 B spills.
#include "attention/gather/mxfp8/mxfp8_gather_common.cuh"

template <int D_PAD>
__device__ __forceinline__ void gs_quant_mxfp8_rows_subwarp(
    const __nv_bfloat16* __restrict__ src,
    uint8_t* __restrict__ out_fp8,
    float* __restrict__ out_sc,
    int N_rows, int D_in, int rows_per_cta
) {
    constexpr int N32 = D_PAD / 32;
    static_assert(N32 >= 2 && N32 <= 32, "D_PAD must be multiple of 32 in [64, 576]");
    constexpr int GRP_SZ = (N32 <= 2) ? 2 : ((N32 <= 4) ? 4 : ((N32 <= 8) ? 8 : ((N32 <= 16) ? 16 : 32)));
    constexpr int R_STEP = 256 / GRP_SZ;

    int tid = threadIdx.x;
    int grp_id = tid / GRP_SZ;
    int grp_lane = tid & (GRP_SZ - 1);
    int row0 = static_cast<int>(blockIdx.x) * rows_per_cta;

    for (int r_in = grp_id; r_in < rows_per_cta; r_in += R_STEP) {
        int row = row0 + r_in;
        bool row_ok = (row < N_rows);
        u32x8 v0{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        u32x8 v1{0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        float am = 0.0f;
        if (row_ok && grp_lane < N32) {
            int c0 = grp_lane * 32;
            const __nv_bfloat16* rp = src + static_cast<int64_t>(row) * D_in;
            v0 = gs_load_bf16x16(rp + c0,      c0,      D_in);
            v1 = gs_load_bf16x16(rp + c0 + 16, c0 + 16, D_in);
            am = fmaxf(ptx_bf16x16_absmax_f32(v0), ptx_bf16x16_absmax_f32(v1));
        }
        if constexpr (GRP_SZ == 32) {
            am = warp_reduce_amax_f32(am);
        } else {
            #pragma unroll
            for (int sh = GRP_SZ / 2; sh >= 1; sh >>= 1) {
                am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, sh));
            }
        }
        uint32_t sb;
        float inv_s;
        ptx_hw_ue8m0_scale_fp8(am, sb, inv_s);
        uint32_t inv_bf2 = ptx_inv_ue8m0_to_bf16x2(sb, inv_s == 0.0f);
        if (row_ok && grp_lane < N32) {
            uint4 q0 = ptx_cvt_bf16x16_scaled_to_e4m3x16(v0, inv_bf2);
            uint4 q1 = ptx_cvt_bf16x16_scaled_to_e4m3x16(v1, inv_bf2);
            u32x8 pk{q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
            st_global_256_na_ell2(out_fp8 + static_cast<int64_t>(row) * D_PAD + grp_lane * 32, pk);
        }
        if (row_ok && grp_lane == 0) {
            out_sc[row] = (inv_s == 0.0f) ? 0.0f : __uint_as_float(sb << 23);
        }
    }
}

template <int DK_PAD, int DV_PAD>
__device__ __forceinline__ void attn_fused_quant_kv_mxfp8_impl(
    const __nv_bfloat16* __restrict__ K_src,
    uint8_t* __restrict__ K_fp8,
    float* __restrict__ K_sc,
    const __nv_bfloat16* __restrict__ V_src,
    uint8_t* __restrict__ V_fp8,
    float* __restrict__ V_sc,
    int N_rows, int D_k, int D_v
) {
    constexpr int NK32 = DK_PAD / 32;
    constexpr int GK   = (NK32 <= 2) ? 2 : ((NK32 <= 4) ? 4 : ((NK32 <= 8) ? 8 : ((NK32 <= 16) ? 16 : 32)));
    constexpr int ROWS_PER_CTA = 256 / GK;
    ptx_pdl_wait();
    if (blockIdx.y == 0) {
        gs_quant_mxfp8_rows_subwarp<DK_PAD>(K_src, K_fp8, K_sc, N_rows, D_k, ROWS_PER_CTA);
    } else {
        gs_quant_mxfp8_rows_subwarp<DV_PAD>(V_src, V_fp8, V_sc, N_rows, D_v, ROWS_PER_CTA);
    }
    ptx_pdl_launch_dependents();
}

#define DEF_FUSED_QUANT_KV_MXFP8(NAME, DKP, DVP) \
extern "C" __global__ __launch_bounds__(256, 4) void NAME( \
    const __nv_bfloat16* k, uint8_t* k8, float* ksc, \
    const __nv_bfloat16* v, uint8_t* v8, float* vsc, \
    int N_rows, int D_k, int D_v \
) { \
    attn_fused_quant_kv_mxfp8_impl<DKP, DVP>(k, k8, ksc, v, v8, vsc, N_rows, D_k, D_v); \
}

DEF_FUSED_QUANT_KV_MXFP8(mt_attn_flat_quant_kv_mxfp8_64,      64,  64)
DEF_FUSED_QUANT_KV_MXFP8(mt_attn_flat_quant_kv_mxfp8_128_64, 128,  64)
DEF_FUSED_QUANT_KV_MXFP8(mt_attn_flat_quant_kv_mxfp8_128,    128, 128)
DEF_FUSED_QUANT_KV_MXFP8(mt_attn_flat_quant_kv_mxfp8_mla192, 192, 128)
DEF_FUSED_QUANT_KV_MXFP8(mt_attn_flat_quant_kv_mxfp8_256_128,256, 128)
DEF_FUSED_QUANT_KV_MXFP8(mt_attn_flat_quant_kv_mxfp8_256,    256, 256)
DEF_FUSED_QUANT_KV_MXFP8(mt_attn_flat_quant_kv_mxfp8_320_256,320, 256)
DEF_FUSED_QUANT_KV_MXFP8(mt_attn_flat_quant_kv_mxfp8_512,    512, 512)
DEF_FUSED_QUANT_KV_MXFP8(mt_attn_flat_quant_kv_mxfp8_576_512,576, 512)
