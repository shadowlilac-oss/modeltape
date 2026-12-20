// SM121A (Blackwell GB10) Tensor Core Gather-Sparse BF16 Forward (Narrow & Mid: d64, 128/64, d128, mla192).
// HM in {16, 32, 64}, 2+ CTAs/SM across narrow/mid buckets, STSM.16 + STG.E.NA.EFL2.256, 0 B spills.
#include "attention/gather/bf16/bf16_fwd_core.cuh"

#define DEF_GS_BF16_FWD(NAME, DKP, DVP, HM, BK, NTHR, MINCTA) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, \
    const int32_t* idx, const __nv_bfloat16* sink, const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* o, float* lse, float* pt, \
    int T, int Hq, int Hk, int Dk, int Dv, int Ksp, int idx_h, int causal, int win, \
    float scale, float cap, int cache_pt \
) { \
    attn_gs_bf16_fwd_core<DKP, DVP, HM, BK, NTHR, 1>( \
        q, k, v, idx, sink, ds, de, o, lse, pt, T, Hq, Hk, Dk, Dv, Ksp, idx_h, causal, win, scale, cap, cache_pt \
    ); \
}

// Native d64 (64, 64)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_64_hm16,      64,  64, 16, 64, 128, 3)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_64_hm32,      64,  64, 32, 64, 256, 2)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_64_hm64,      64,  64, 64, 32, 256, 2)

// Asymmetric (128, 64)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_128_64_hm16, 128,  64, 16, 64, 128, 2)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_128_64_hm32, 128,  64, 32, 64, 256, 2)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_128_64_hm64, 128,  64, 64, 32, 256, 2)

// Standard d128 (128, 128)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_128_hm16,    128, 128, 16, 64, 128, 2)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_128_hm32,    128, 128, 32, 32, 128, 2)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_128_hm64,    128, 128, 64, 32, 256, 2)

// DeepSeek MLA (192, 128)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_mla192_hm16, 192, 128, 16, 64, 128, 2)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_mla192_hm32, 192, 128, 32, 32, 128, 2)
DEF_GS_BF16_FWD(mt_attn_gs_bf16_fwd_mla192_hm64, 192, 128, 64, 32, 256, 2)
