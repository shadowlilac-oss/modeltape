// SM121A (Blackwell GB10) Tensor Core Gather-Sparse BF16 Backward (Narrow & Mid: d64, 128/64, d128, mla192).
// Fused Delta + d_sink prologue, HM in {16, 32, 64}, 2 CTAs/SM for HM=16/32, bank-free pipelined UBLKRED.F32.
#include "attention/gather/bf16/bf16_bwd_core.cuh"

#define DEF_GS_BF16_BWD(NAME, DKP, DVP, HM, BK, NTHR, MINCTA) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* d_o, \
    const int32_t* idx, const float* lse, const __nv_bfloat16* o_fwd, const __nv_bfloat16* sink, float* d_sink_f32, \
    const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* dq, __nv_bfloat16* dk, __nv_bfloat16* dv, \
    int T, int Hq, int Hk, int Dk, int Dv, int Ksp, int idx_h, int causal, int win, float scale, float cap \
) { \
    attn_gs_bf16_bwd_core<DKP, DVP, HM, BK, NTHR, 1>( \
        q, k, v, d_o, idx, lse, o_fwd, sink, d_sink_f32, ds, de, dq, dk, dv, \
        T, Hq, Hk, Dk, Dv, Ksp, idx_h, causal, win, scale, cap \
    ); \
}

// Native d64 (64, 64)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_64_hm16,      64,  64, 16, 64, 128, 2)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_64_hm32,      64,  64, 32, 32, 128, 2)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_64_hm64,      64,  64, 64, 32, 256, 1)

// Asymmetric (128, 64)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_128_64_hm16, 128,  64, 16, 64, 128, 2)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_128_64_hm32, 128,  64, 32, 32, 128, 2)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_128_64_hm64, 128,  64, 64, 32, 256, 1)

// Standard d128 (128, 128)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_128_hm16,    128, 128, 16, 64, 128, 2)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_128_hm32,    128, 128, 32, 32, 128, 2)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_128_hm64,    128, 128, 64, 32, 256, 1)

// DeepSeek MLA (192, 128)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_mla192_hm16, 192, 128, 16, 32,  64, 2)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_mla192_hm32, 192, 128, 32, 32, 128, 2)
DEF_GS_BF16_BWD(mt_attn_gs_bf16_bwd_mla192_hm64, 192, 128, 64, 32, 256, 1)
