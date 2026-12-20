// SM121A (Blackwell GB10) Tensor Core Flex-Attention — Gather-Sparse NVFP4 Forward V3 (Narrow).
// Decoupled buckets: (64, 64), (128, 64), (128, 128), (192, 128) | HM in {16, 32, 64, 128}.
// 1-warp HM=16 (0 duplicated Q@K^T/softmax, 0 CTA barriers), 4-lane TID_B=0..3 OMMA.SF.16864,
// L2::256B hinted async FP4+SF/FP8 gathers w/ D_real tail-skip, BAR.RED.OR skip, CLC, 0 B spills.
#include "attention/gather/nvfp4/nvfp4_fwd_core.cuh"

#define DEF_GS_NVFP4_FWD_NARROW(NAME, DKP, DVP, HM, BK, NTHR, MINCTA) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __nv_bfloat16* q, const uint8_t* k4, const uint8_t* sfk, const float* ksc8, const uint8_t* v8, const float* vsc, \
    const int32_t* idx, const __nv_bfloat16* sink, const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* o, float* lse, float* pt, \
    int T, int Hq, int Hk, int Dk, int Dv, int Ksp, int idx_h, int causal, int win, float scale, float cap \
) { \
    attn_gs_nvfp4_fwd_core<DKP, DVP, HM, BK, 1, true>( \
        q, k4, sfk, ksc8, v8, vsc, idx, sink, ds, de, o, lse, pt, \
        T, Hq, Hk, Dk, Dv, Ksp, idx_h, causal, win, scale, cap \
    ); \
}

DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_64_hm16,      64,  64,  16, 32,  32, 12)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_64_hm32,      64,  64,  32, 32,  64, 6)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_64_hm64,      64,  64,  64, 64, 128, 3)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_128_64_hm16, 128,  64,  16, 32,  32, 12)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_128_64_hm32, 128,  64,  32, 32,  64, 6)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_128_64_hm64, 128,  64,  64, 64, 128, 3)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_128_hm16,    128, 128,  16, 32,  32, 12)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_128_hm32,    128, 128,  32, 32,  64, 6)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_128_hm64,    128, 128,  64, 64, 128, 2)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_128_hm128,   128, 128, 128, 64, 256, 1)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_mla192_hm16, 192, 128,  16, 32,  32, 8)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_mla192_hm32, 192, 128,  32, 32,  64, 4)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_mla192_hm64, 192, 128,  64, 64, 128, 2)
DEF_GS_NVFP4_FWD_NARROW(mt_attn_gs_nvfp4_fwd_mla192_hm128,192, 128, 128, 64, 256, 1)
