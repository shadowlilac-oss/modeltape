// SM121A (Blackwell GB10) Single-Read Dual Weight Quantizer: BF16 W [R, C] ->
// BOTH row-wise fwd operand B (R_pad x C_pad, tile_rows=128) AND col-wise bwd dX operand B
// (C_pad x R_pad, tile_rows=128) in 1 SMEM pass (34 KB). Reuses quant_dual_helpers.cuh. 0B spills.
#include "gemm/quant_dual_helpers.cuh"

template <int MODE>
__device__ __forceinline__ void mt_quant_weight_dual_impl(
    const __nv_bfloat16* __restrict__ w,
    uint8_t* __restrict__ row_q,
    uint8_t* __restrict__ row_sf,
    uint8_t* __restrict__ col_q,
    uint8_t* __restrict__ col_sf,
    const float* __restrict__ row_sp,
    const float* __restrict__ col_sp,
    const float* __restrict__ col_scale,
    int R, int C,
    int R_pad_fwd, int C_pad_fwd,
    int C_pad_bwd, int R_pad_bwd
) {
    __shared__ __align__(128) uint16_t sTile[128 * 136];

    int c_blk = blockIdx.x;
    int r_blk = blockIdx.y;
    int tid = threadIdx.x;
    int c_off = (tid & 15) * 8;
    int r0 = tid >> 4;
    int gc0 = c_blk * 128 + c_off;

    // Single coalesced load of 128x128 tile of W [R, C] into sTile[128 * 136]
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        int rl = r0 + it * 16;
        int gr = r_blk * 128 + rl;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gr < R) {
            int64_t off = static_cast<int64_t>(gr) * C + gc0;
            if (gc0 + 8 <= C && ((reinterpret_cast<uintptr_t>(w + off) & 15u) == 0u)) {
                u32x4 ld = ld_global_128_ef(w + off);
                v = make_uint4(ld.x0, ld.x1, ld.x2, ld.x3);
            } else {
                uint16_t tmp[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int gc = gc0 + j;
                    tmp[j] = (gc < C) ? __bfloat16_as_ushort(w[static_cast<int64_t>(gr) * C + gc]) : 0u;
                }
                v.x = static_cast<uint32_t>(tmp[0]) | (static_cast<uint32_t>(tmp[1]) << 16);
                v.y = static_cast<uint32_t>(tmp[2]) | (static_cast<uint32_t>(tmp[3]) << 16);
                v.z = static_cast<uint32_t>(tmp[4]) | (static_cast<uint32_t>(tmp[5]) << 16);
                v.w = static_cast<uint32_t>(tmp[6]) | (static_cast<uint32_t>(tmp[7]) << 16);
            }
        }
        *reinterpret_cast<uint4*>(&sTile[rl * 136 + c_off]) = v;
    }
    __syncthreads();

    if (row_q != nullptr) {
        dual_emit_dx_row<MODE, false>(
            sTile, row_q, row_sf, nullptr, row_sp, R_pad_fwd, C_pad_fwd, 128, r_blk, c_blk, 0u, 0u, col_scale
        );
    }
    if (col_q != nullptr) {
        dual_emit_dw_col<MODE, false>(
            sTile, col_q, col_sf, nullptr, col_sp, C_pad_bwd, R_pad_bwd, 128, r_blk, c_blk, 0u, 0u
        );
    }
}

extern "C" __global__ void mt_quant_weight_dual_nvfp4_d(
    const __nv_bfloat16* w,
    uint8_t* row_q, uint8_t* row_sf,
    uint8_t* col_q, uint8_t* col_sf,
    const float* row_sp, const float* col_sp, const float* col_scale,
    int R, int C, int R_pad_fwd, int C_pad_fwd, int C_pad_bwd, int R_pad_bwd
) {
    mt_quant_weight_dual_impl<0>(w, row_q, row_sf, col_q, col_sf, row_sp, col_sp, col_scale, R, C, R_pad_fwd, C_pad_fwd, C_pad_bwd, R_pad_bwd);
}

extern "C" __global__ void mt_quant_weight_dual_mxfp8_d(
    const __nv_bfloat16* w,
    uint8_t* row_q, uint8_t* row_sf,
    uint8_t* col_q, uint8_t* col_sf,
    const float* row_sp, const float* col_sp, const float* col_scale,
    int R, int C, int R_pad_fwd, int C_pad_fwd, int C_pad_bwd, int R_pad_bwd
) {
    mt_quant_weight_dual_impl<2>(w, row_q, row_sf, col_q, col_sf, row_sp, col_sp, col_scale, R, C, R_pad_fwd, C_pad_fwd, C_pad_bwd, R_pad_bwd);
}

extern "C" __global__ void mt_quant_weight_dual_nvfp4_e8(
    const __nv_bfloat16* w,
    uint8_t* row_q, uint8_t* row_sf,
    uint8_t* col_q, uint8_t* col_sf,
    const float* row_sp, const float* col_sp, const float* col_scale,
    int R, int C, int R_pad_fwd, int C_pad_fwd, int C_pad_bwd, int R_pad_bwd
) {
    mt_quant_weight_dual_impl<5>(w, row_q, row_sf, col_q, col_sf, row_sp, col_sp, col_scale, R, C, R_pad_fwd, C_pad_fwd, C_pad_bwd, R_pad_bwd);
}

extern "C" __global__ void mt_quant_weight_dual_fp8_d(
    const __nv_bfloat16* w,
    uint8_t* row_q, uint8_t* row_sf,
    uint8_t* col_q, uint8_t* col_sf,
    const float* row_sp, const float* col_sp, const float* col_scale,
    int R, int C, int R_pad_fwd, int C_pad_fwd, int C_pad_bwd, int R_pad_bwd
) {
    mt_quant_weight_dual_impl<6>(w, row_q, row_sf, col_q, col_sf, row_sp, col_sp, col_scale, R, C, R_pad_fwd, C_pad_fwd, C_pad_bwd, R_pad_bwd);
}
