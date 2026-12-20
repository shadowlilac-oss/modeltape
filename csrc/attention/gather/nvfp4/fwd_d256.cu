// SM121A (Blackwell GB10) Tensor Core Flex-Attention — Gather-Sparse NVFP4 Forward V3 (d256).
// Decoupled buckets: (256, 128) [N_WARP_D=1, 0 sRed barrier] & (256, 256) [N_WARP_D=2],
// HM in {16, 32, 64}, 4-lane TID_B=0..3 OMMA.SF.16864, L2::256B async gathers, CLC, 0 B spills.
#include "attention/gather/nvfp4/nvfp4_fwd_core.cuh"

#define DEF_GS_NVFP4_FWD_D256(NAME, DKP, DVP, HM, BK, NWD, NTHR, MINCTA) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __nv_bfloat16* q, const uint8_t* k4, const uint8_t* sfk, const float* ksc8, const uint8_t* v8, const float* vsc, \
    const int32_t* idx, const __nv_bfloat16* sink, const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* o, float* lse, float* pt, \
    int T, int Hq, int Hk, int Dk, int Dv, int Ksp, int idx_h, int causal, int win, float scale, float cap \
) { \
    attn_gs_nvfp4_fwd_core<DKP, DVP, HM, BK, NWD, true>( \
        q, k4, sfk, ksc8, v8, vsc, idx, sink, ds, de, o, lse, pt, \
        T, Hq, Hk, Dk, Dv, Ksp, idx_h, causal, win, scale, cap \
    ); \
}

DEF_GS_NVFP4_FWD_D256(mt_attn_gs_nvfp4_fwd_256_128_hm16, 256, 128, 16, 32, 1,  32, 8)
DEF_GS_NVFP4_FWD_D256(mt_attn_gs_nvfp4_fwd_256_128_hm32, 256, 128, 32, 32, 1,  64, 4)
DEF_GS_NVFP4_FWD_D256(mt_attn_gs_nvfp4_fwd_256_128_hm64, 256, 128, 64, 64, 1, 128, 2)
DEF_GS_NVFP4_FWD_D256(mt_attn_gs_nvfp4_fwd_256_hm16,     256, 256, 16, 32, 2,  64, 6)
DEF_GS_NVFP4_FWD_D256(mt_attn_gs_nvfp4_fwd_256_hm32,     256, 256, 32, 32, 2, 128, 3)
DEF_GS_NVFP4_FWD_D256(mt_attn_gs_nvfp4_fwd_256_hm64,     256, 256, 64, 32, 2, 256, 1)
