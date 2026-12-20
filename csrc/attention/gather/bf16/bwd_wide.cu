// SM121A (Blackwell GB10) Tensor Core Gather-Sparse BF16 Backward (Wide Decoupled MLA <= (576, 512)).
// Fused Delta + d_sink prologue, supports (256, 128), (256, 256), (320, 256), (512, 512), (576, 512).
#include "attention/gather/bf16/bf16_bwd_core.cuh"

#define DEF_GS_BF16_BWD_W(NAME, DKP, DVP, HM, BK, NTHR, NWD, MINCTA) \
extern "C" __global__ __launch_bounds__(NTHR, MINCTA) void NAME( \
    const __nv_bfloat16* q, const __nv_bfloat16* k, const __nv_bfloat16* v, const __nv_bfloat16* d_o, \
    const int32_t* idx, const float* lse, const __nv_bfloat16* o_fwd, const __nv_bfloat16* sink, float* d_sink_f32, \
    const int32_t* ds, const int32_t* de, \
    __nv_bfloat16* dq, __nv_bfloat16* dk, __nv_bfloat16* dv, \
    int T, int Hq, int Hk, int Dk, int Dv, int Ksp, int idx_h, int causal, int win, float scale, float cap \
) { \
    attn_gs_bf16_bwd_core<DKP, DVP, HM, BK, NTHR, NWD>( \
        q, k, v, d_o, idx, lse, o_fwd, sink, d_sink_f32, ds, de, dq, dk, dv, \
        T, Hq, Hk, Dk, Dv, Ksp, idx_h, causal, win, scale, cap \
    ); \
}

DEF_GS_BF16_BWD_W(mt_attn_gs_bf16_bwd_256_128_hm16, 256, 128, 16, 32, 128, 2, 2)
DEF_GS_BF16_BWD_W(mt_attn_gs_bf16_bwd_256_128_hm32, 256, 128, 32, 32, 256, 2, 1)
DEF_GS_BF16_BWD_W(mt_attn_gs_bf16_bwd_256_hm16,     256, 256, 16, 16, 128, 4, 2)
DEF_GS_BF16_BWD_W(mt_attn_gs_bf16_bwd_256_hm32,     256, 256, 32, 32, 256, 2, 1)
DEF_GS_BF16_BWD_W(mt_attn_gs_bf16_bwd_320_256_hm16, 320, 256, 16, 16, 128, 4, 2)
DEF_GS_BF16_BWD_W(mt_attn_gs_bf16_bwd_512_hm16,     512, 512, 16, 16, 128, 4, 1)
DEF_GS_BF16_BWD_W(mt_attn_gs_bf16_bwd_576_512_hm16, 576, 512, 16, 16, 128, 4, 1)
