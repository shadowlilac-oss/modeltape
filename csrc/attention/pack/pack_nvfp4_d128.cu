#include "attention/pack/pack_nvfp4_common.cuh"

// D<=64 & D<=128 (BQ=128, BK=128) & TILE_R=64 (for MLA/Wide Bwd)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_r_128x64,      128,  64, 0, true,  false, false)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_t_128x64,      128,  64, 0, false, true,  false)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_rt_128x64,     128,  64, 0, true,  true,  false)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_r_128x128,     128, 128, 0, true,  false, false)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_t_128x128,     128, 128, 0, false, true,  false)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_t_sp4_128x128, 128, 128, 0, false, true,  true)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_rt_128x128,    128, 128, 0, true,  true,  false)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_rt_sp4_128x128,128, 128, 0, true,  true,  true)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_r_64x128,       64, 128, 0, true,  false, false)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_t_64x128,       64, 128, 0, false, true,  false)
DEF_PACK_NVFP4(mt_attn_pack_nvfp4_rt_64x128,      64, 128, 0, true,  true,  false)

extern "C" __global__ void mt_attn_flat_quant_nvfp4_128(
    const __nv_bfloat16* s, uint8_t* f4, uint8_t* s4, uint8_t* f8, uint8_t* s8, int N, int D_in
) { attn_flat_quant_nvfp4_impl<128, 0>(s, f4, s4, f8, s8, N, D_in); }

extern "C" __global__ void mt_attn_flat_quant_nvfp4_192_t64(
    const __nv_bfloat16* s, uint8_t* f4, uint8_t* s4, uint8_t* f8, uint8_t* s8, int N, int D_in
) { attn_flat_quant_nvfp4_impl<192, 64>(s, f4, s4, f8, s8, N, D_in); }

extern "C" __global__ void mt_attn_flat_quant_nvfp4_256(
    const __nv_bfloat16* s, uint8_t* f4, uint8_t* s4, uint8_t* f8, uint8_t* s8, int N, int D_in
) { attn_flat_quant_nvfp4_impl<256, 0>(s, f4, s4, f8, s8, N, D_in); }
