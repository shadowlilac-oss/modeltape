// SM121A (Blackwell GB10) Tensor Core Flex-Attention — Gather-Sparse NVFP4 Backward V3 (Wide MLA).
// Decoupled buckets: (320, 256) [N_WARP_D=2] & (512, 256), (512, 512), (576, 512) [N_WARP_D=4].
// Half-split reduce-scatter + sK4 dh/dl exchange, bank-free pipelined UBLKRED.BF16,
// L2-windowed token-bucketed backward support, 2-slot CLC, 0 B spills.
#include "attention/gather/nvfp4/nvfp4_bwd_core.cuh"

#define DEF_GS_NVFP4_BWD_WIDE(NAME, DKP, DVP, HM, NWD, NTHR, MINCTA) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* d_o, \
    const uint8_t* k4, const uint8_t* sfk4, const uint8_t* k8, const float* ksc8, \
    const uint8_t* v4, const uint8_t* sfv4, const float* vsc8, \
    const int32_t* idx, const float* lse, const __nv_bfloat16* o_fwd, const __nv_bfloat16* sink, float* d_sink_f32, \
    const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* dq, __nv_bfloat16* dk, __nv_bfloat16* dv, \
    int T, int Hq, int Hk, int Dk, int Dv, int Ksp, int idx_h, int causal, int win, float scale, float cap, \
    int tok_lo, int tok_hi, int q_start, int q_count, int bkt_id, const float* delta_in \
) { \
    attn_gs_nvfp4_bwd_core<DKP, DVP, HM, 32, NTHR, NWD, false>( \
        q, d_o, k4, sfk4, k8, ksc8, v4, sfv4, vsc8, idx, lse, o_fwd, sink, d_sink_f32, ds, de, dq, dk, dv, \
        T, Hq, Hk, Dk, Dv, Ksp, idx_h, causal, win, scale, cap, tok_lo, tok_hi, q_start, q_count, bkt_id, delta_in \
    ); \
}

DEF_GS_NVFP4_BWD_WIDE(mt_attn_gs_nvfp4_bwd_320_256_hm16, 320, 256, 16, 2,  64, 3)
DEF_GS_NVFP4_BWD_WIDE(mt_attn_gs_nvfp4_bwd_320_256_hm32, 320, 256, 32, 2, 128, 2)
DEF_GS_NVFP4_BWD_WIDE(mt_attn_gs_nvfp4_bwd_512_256_hm16, 512, 256, 16, 4, 128, 2)
DEF_GS_NVFP4_BWD_WIDE(mt_attn_gs_nvfp4_bwd_512_256_hm32, 512, 256, 32, 4, 256, 1)
DEF_GS_NVFP4_BWD_WIDE(mt_attn_gs_nvfp4_bwd_512_hm16,     512, 512, 16, 4, 128, 1)
DEF_GS_NVFP4_BWD_WIDE(mt_attn_gs_nvfp4_bwd_512_hm32,     512, 512, 32, 4, 256, 1)
DEF_GS_NVFP4_BWD_WIDE(mt_attn_gs_nvfp4_bwd_576_512_hm16, 576, 512, 16, 4, 128, 1)
DEF_GS_NVFP4_BWD_WIDE(mt_attn_gs_nvfp4_bwd_576_512_hm32, 576, 512, 32, 4, 256, 1)
