// SM121A (Blackwell GB10) Tensor Core Flex-Attention — Gather-Sparse NVFP4 Backward V3 (Narrow).
// Decoupled buckets: (64, 64), (128, 64), (128, 128), (192, 128) | HM in {16, 32, 64, 128}.
// K_PER_W=32 everywhere (zero K16_ONLY dQ waste), 4-lane TID_B=0..3 OMMA.SF.16864,
// native p_bf16 + conflict-free sPT/sdST, bank-free pipelined UBLKRED.BF16, HM=128 4w dK||4w dV,
// L2-windowed token-bucketed backward support, 2-slot CLC, 0 B spills.
#include "attention/gather/nvfp4/nvfp4_bwd_core.cuh"

#define DEF_GS_NVFP4_BWD_NARROW(NAME, DKP, DVP, HM, BK, NTHR, MINCTA) \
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
    attn_gs_nvfp4_bwd_core<DKP, DVP, HM, BK, NTHR, 1, false>( \
        q, d_o, k4, sfk4, k8, ksc8, v4, sfv4, vsc8, idx, lse, o_fwd, sink, d_sink_f32, ds, de, dq, dk, dv, \
        T, Hq, Hk, Dk, Dv, Ksp, idx_h, causal, win, scale, cap, tok_lo, tok_hi, q_start, q_count, bkt_id, delta_in \
    ); \
}

DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_64_hm16,      64,  64,  16, 128, 128, 3)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_64_hm32,      64,  64,  32, 64, 128, 2)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_64_hm64,      64,  64,  64, 32, 128, 2)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_128_64_hm16, 128,  64,  16, 64, 128, 3)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_128_64_hm32, 128,  64,  32, 64, 128, 2)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_128_64_hm64, 128,  64,  64, 32, 128, 2)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_128_hm16,    128, 128,  16, 64, 128, 3)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_128_hm32,    128, 128,  32, 64, 128, 2)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_128_hm64,    128, 128,  64, 32, 128, 2)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_128_hm128,   128, 128, 128, 32, 256, 1)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_mla192_hm16, 192, 128,  16, 64, 128, 2)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_mla192_hm32, 192, 128,  32, 64, 128, 2)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_mla192_hm64, 192, 128,  64, 32, 128, 2)
DEF_GS_NVFP4_BWD_NARROW(mt_attn_gs_nvfp4_bwd_mla192_hm128,192, 128, 128, 32, 256, 1)
