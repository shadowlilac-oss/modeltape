// SM121A (Blackwell GB10) Gather-Sparse MXFP8 Backward V2 Instantiations (Wide & Absorbed MLA: (256,128)..(576,512)).
#include "attention/gather/mxfp8/mxfp8_bwd_core.cuh"

#define DEF_GS_MXFP8_BWD_WIDE(NAME, DKP, DVP, HM_V, BK_V, NTHR_V, NWD_V, MINCTA) \
extern "C" __global__ __launch_bounds__(NTHR_V, MINCTA) void NAME( \
    const __nv_bfloat16* Q_bf16, const __nv_bfloat16* dO_bf16, \
    const uint8_t* K_fp8, const float* K_sc, \
    const uint8_t* V_fp8, const float* V_sc, \
    const int32_t* indices, const float* LSE_log2, \
    const __nv_bfloat16* O_fwd, const __nv_bfloat16* sink, float* d_sink_f32, \
    const int32_t* doc_start, const int32_t* doc_end, \
    __nv_bfloat16* dQ_out, __nv_bfloat16* dK_out, __nv_bfloat16* dV_out, \
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp, \
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap \
) { \
    attn_gs_mxfp8_bwd_v2_core<DKP, DVP, HM_V, BK_V, NTHR_V, NWD_V>( \
        Q_bf16, dO_bf16, K_fp8, K_sc, V_fp8, V_sc, indices, LSE_log2, O_fwd, sink, d_sink_f32, \
        doc_start, doc_end, dQ_out, dK_out, dV_out, \
        T, H_q, H_k, D_k, D_v, K_sp, idx_has_head, causal, window_size, sm_scale, softcap \
    ); \
}

// decoupled (256, 128) & d256 (256, 256) — 2 CTAs/SM via <= 49 KB SMEM!
DEF_GS_MXFP8_BWD_WIDE(mt_attn_gs_mxfp8_bwd_256_128_hm16, 256, 128, 16, 64, 128, 2, 2)
DEF_GS_MXFP8_BWD_WIDE(mt_attn_gs_mxfp8_bwd_256_128_hm32, 256, 128, 32, 32, 128, 2, 2)
DEF_GS_MXFP8_BWD_WIDE(mt_attn_gs_mxfp8_bwd_256_hm16,     256, 256, 16, 64, 128, 2, 2)
DEF_GS_MXFP8_BWD_WIDE(mt_attn_gs_mxfp8_bwd_256_hm32,     256, 256, 32, 32, 128, 2, 2)

// decoupled (320, 256)
DEF_GS_MXFP8_BWD_WIDE(mt_attn_gs_mxfp8_bwd_320_256_hm16, 320, 256, 16, 32,  64, 2, 2)

// d512 (512, 512) & absorbed DeepSeek MLA (576, 512)
DEF_GS_MXFP8_BWD_WIDE(mt_attn_gs_mxfp8_bwd_512_hm16,     512, 512, 16, 32, 128, 4, 1)
DEF_GS_MXFP8_BWD_WIDE(mt_attn_gs_mxfp8_bwd_576_512_hm16, 576, 512, 16, 32, 128, 4, 1)
