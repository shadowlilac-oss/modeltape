// SM121A (Blackwell GB10) Tensor Core Flex-Attention — Gather-Sparse NVFP4 Forward V3 (Wide MLA).
// Decoupled buckets: (320, 256), (512, 256), (512, 512), (576, 512) | HM in {16, 32, 64}.
// 4-lane TID_B=0..3 OMMA.SF.16864, L2::256B async gathers w/ D_real tail-skip, CLC, 0 B spills.
#include "attention/gather/nvfp4/nvfp4_fwd_core.cuh"

#define DEF_GS_NVFP4_FWD_WIDE(NAME, DKP, DVP, HM, NWD, NTHR, MINCTA) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __nv_bfloat16* q, const uint8_t* k4, const uint8_t* sfk, const float* ksc8, const uint8_t* v8, const float* vsc, \
    const int32_t* idx, const __nv_bfloat16* sink, const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* o, float* lse, float* pt, \
    int T, int Hq, int Hk, int Dk, int Dv, int Ksp, int idx_h, int causal, int win, float scale, float cap \
) { \
    attn_gs_nvfp4_fwd_core<DKP, DVP, HM, 32, NWD, true>( \
        q, k4, sfk, ksc8, v8, vsc, idx, sink, ds, de, o, lse, pt, \
        T, Hq, Hk, Dk, Dv, Ksp, idx_h, causal, win, scale, cap \
    ); \
}

DEF_GS_NVFP4_FWD_WIDE(mt_attn_gs_nvfp4_fwd_320_256_hm16, 320, 256, 16, 2,  64, 4)
DEF_GS_NVFP4_FWD_WIDE(mt_attn_gs_nvfp4_fwd_320_256_hm32, 320, 256, 32, 2, 128, 2)
DEF_GS_NVFP4_FWD_WIDE(mt_attn_gs_nvfp4_fwd_320_256_hm64, 320, 256, 64, 2, 256, 1)
DEF_GS_NVFP4_FWD_WIDE(mt_attn_gs_nvfp4_fwd_512_256_hm16, 512, 256, 16, 4, 128, 3)
DEF_GS_NVFP4_FWD_WIDE(mt_attn_gs_nvfp4_fwd_512_256_hm32, 512, 256, 32, 4, 256, 1)
DEF_GS_NVFP4_FWD_WIDE(mt_attn_gs_nvfp4_fwd_512_hm16,     512, 512, 16, 4, 128, 2)
DEF_GS_NVFP4_FWD_WIDE(mt_attn_gs_nvfp4_fwd_512_hm32,     512, 512, 32, 4, 256, 1)
DEF_GS_NVFP4_FWD_WIDE(mt_attn_gs_nvfp4_fwd_576_512_hm16, 576, 512, 16, 4, 128, 2)
DEF_GS_NVFP4_FWD_WIDE(mt_attn_gs_nvfp4_fwd_576_512_hm32, 576, 512, 32, 4, 256, 1)
