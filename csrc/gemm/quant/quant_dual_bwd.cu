// SM121A (Blackwell GB10) Fused Single-Read Dual-Output Backward `dy` Quantizer.
// Loads each 128x128 BF16 tile of `dy [M, N]` ONCE into SMEM, then emits BOTH row-wise dX A and col-wise dW A.
// Strict 0B register spills across all 5 precision pairs.
#include "gemm/quant_dual_helpers.cuh"

template <int DX_MODE, int DW_MODE, bool USE_SR>
__device__ __forceinline__ void mt_quant_dual_dy_impl(
    uint16_t* __restrict__ sTile,
    const __nv_bfloat16* __restrict__ dy,
    uint8_t* __restrict__ dx_q, uint8_t* __restrict__ dx_sf, uint32_t* __restrict__ dx_e, const float* __restrict__ dx_sp,
    uint8_t* __restrict__ dw_q, uint8_t* __restrict__ dw_sf, uint32_t* __restrict__ dw_e, const float* __restrict__ dw_sp,
    int M, int N, int M_pad_dx, int K_pad_dx, int tm_dx, int M_pad_dw, int K_pad_dw, int tm_dw,
    uint32_t seed_dx, uint32_t seed_dw, const int32_t* __restrict__ rng_state
) {
    int c_blk = blockIdx.x;
    int r_blk = blockIdx.y;
    uint32_t step_t = (USE_SR && rng_state != nullptr) ? static_cast<uint32_t>(rng_state[0]) : 0u;
    gemm_load_bf16_tile_128c<128>(sTile, dy, M, N, r_blk, c_blk);
    dual_emit_dx_row<DX_MODE, USE_SR>(sTile, dx_q, dx_sf, dx_e, dx_sp, M_pad_dx, K_pad_dx, tm_dx, r_blk, c_blk, seed_dx, step_t);
    dual_emit_dw_col<DW_MODE, USE_SR>(sTile, dw_q, dw_sf, dw_e, dw_sp, M_pad_dw, K_pad_dw, tm_dw, r_blk, c_blk, seed_dw, step_t);
}

#define DEFINE_DUAL_DY_QUANT(NAME, DX_M, DW_M) \
extern "C" __global__ void NAME( \
    const __nv_bfloat16* dy, \
    uint8_t* dx_q, uint8_t* dx_sf, uint32_t* dx_e, const float* dx_sp, \
    uint8_t* dw_q, uint8_t* dw_sf, uint32_t* dw_e, const float* dw_sp, \
    int M, int N, int M_pad_dx, int K_pad_dx, int tm_dx, int M_pad_dw, int K_pad_dw, int tm_dw, \
    uint32_t seed_dx, uint32_t seed_dw, int use_sr, const int32_t* rng_state \
) { \
    __shared__ __align__(128) uint16_t sTile[128 * 136]; \
    if (use_sr) { \
        mt_quant_dual_dy_impl<DX_M, DW_M, true>( \
            sTile, dy, dx_q, dx_sf, dx_e, dx_sp, dw_q, dw_sf, dw_e, dw_sp, \
            M, N, M_pad_dx, K_pad_dx, tm_dx, M_pad_dw, K_pad_dw, tm_dw, seed_dx, seed_dw, rng_state); \
    } else { \
        mt_quant_dual_dy_impl<DX_M, DW_M, false>( \
            sTile, dy, dx_q, dx_sf, dx_e, dx_sp, dw_q, dw_sf, dw_e, dw_sp, \
            M, N, M_pad_dx, K_pad_dx, tm_dx, M_pad_dw, K_pad_dw, tm_dw, seed_dx, seed_dw, rng_state); \
    } \
}

DEFINE_DUAL_DY_QUANT(mt_quant_dual_dy_nvfp4sp_mxfp8sp, 1, 3)
DEFINE_DUAL_DY_QUANT(mt_quant_dual_dy_nvfp4d_nvfp4d,   0, 0)
DEFINE_DUAL_DY_QUANT(mt_quant_dual_dy_nvfp4sp_nvfp4sp, 1, 1)
DEFINE_DUAL_DY_QUANT(mt_quant_dual_dy_mxfp8d_mxfp8d,   2, 2)
DEFINE_DUAL_DY_QUANT(mt_quant_dual_dy_mxfp8sp_mxfp8sp, 3, 3)
DEFINE_DUAL_DY_QUANT(mt_quant_dual_dy_nvfp4e8_nvfp4e8, 5, 5)
DEFINE_DUAL_DY_QUANT(mt_quant_dual_dy_fp8d_fp8d,       6, 6)
