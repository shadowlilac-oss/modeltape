// SM121A (Blackwell GB10) Tensor Core Gather-Sparse BF16 Forward (Wide Decoupled MLA <= (576, 512)).
// Supports (256, 128), (256, 256), (320, 256), (512, 512), and absorbed DeepSeek MLA (576, 512).
#include "attention/gather/bf16/bf16_fwd_core.cuh"

#define DEF_GS_BF16_FWD_W(NAME, DKP, DVP, HM, BK, NTHR, NWD, MINCTA) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, \
    const int32_t* idx, const __nv_bfloat16* sink, const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* o, float* lse, float* pt, \
    int T, int Hq, int Hk, int Dk, int Dv, int Ksp, int idx_h, int causal, int win, \
    float scale, float cap, int cache_pt \
) { \
    attn_gs_bf16_fwd_core<DKP, DVP, HM, BK, NTHR, NWD>( \
        q, k, v, idx, sink, ds, de, o, lse, pt, T, Hq, Hk, Dk, Dv, Ksp, idx_h, causal, win, scale, cap, cache_pt \
    ); \
}

DEF_GS_BF16_FWD_W(mt_attn_gs_bf16_fwd_256_128_hm16, 256, 128, 16, 32, 128, 2, 2)
DEF_GS_BF16_FWD_W(mt_attn_gs_bf16_fwd_256_128_hm32, 256, 128, 32, 32, 256, 2, 1)
DEF_GS_BF16_FWD_W(mt_attn_gs_bf16_fwd_256_hm16,     256, 256, 16, 32, 128, 2, 2)
DEF_GS_BF16_FWD_W(mt_attn_gs_bf16_fwd_256_hm32,     256, 256, 32, 32, 256, 2, 1)
DEF_GS_BF16_FWD_W(mt_attn_gs_bf16_fwd_320_256_hm16, 320, 256, 16, 32, 256, 4, 1)
DEF_GS_BF16_FWD_W(mt_attn_gs_bf16_fwd_512_hm16,     512, 512, 16, 32, 256, 4, 1)
DEF_GS_BF16_FWD_W(mt_attn_gs_bf16_fwd_576_512_hm16, 576, 512, 16, 32, 256, 4, 1)
