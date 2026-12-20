// SM121A (Blackwell GB10) Gather-Sparse MXFP8 Forward V2 Instantiations (Wide & Absorbed MLA: (256,128)..(576,512)).
#include "attention/gather/mxfp8/mxfp8_fwd_core.cuh"

#define DEF_GS_MXFP8_FWD_WIDE(NAME, DKP, DVP, HM_V, NWD_V, NTHR_V, MINCTA) \
extern "C" __global__ __launch_bounds__(NTHR_V, MINCTA) void NAME( \
    const __nv_bfloat16* Q_bf16, \
    const uint8_t* K_fp8, const float* K_sc, \
    const uint8_t* V_fp8, const float* V_sc, \
    const int32_t* indices, const __nv_bfloat16* sink, \
    const int32_t* doc_start, const int32_t* doc_end, \
    __nv_bfloat16* O_out, float* LSE_log2, float* p_teacher, \
    int T, int H_q, int H_k, int D_k, int D_v, int K_sp, \
    int idx_has_head, int causal, int window_size, float sm_scale, float softcap \
) { \
    attn_gs_mxfp8_fwd_qreg_core<DKP, DVP, HM_V, NWD_V>( \
        Q_bf16, K_fp8, K_sc, V_fp8, V_sc, indices, sink, doc_start, doc_end, \
        O_out, LSE_log2, p_teacher, T, H_q, H_k, D_k, D_v, K_sp, \
        idx_has_head, causal, window_size, sm_scale, softcap \
    ); \
}

// decoupled (256, 128) & d256 (256, 256)
DEF_GS_MXFP8_FWD_WIDE(mt_attn_gs_mxfp8_fwd_256_128_hm16, 256, 128, 16, 2,  64, 6)
DEF_GS_MXFP8_FWD_WIDE(mt_attn_gs_mxfp8_fwd_256_128_hm32, 256, 128, 32, 2, 128, 3)
DEF_GS_MXFP8_FWD_WIDE(mt_attn_gs_mxfp8_fwd_256_hm16,     256, 256, 16, 2,  64, 4)
DEF_GS_MXFP8_FWD_WIDE(mt_attn_gs_mxfp8_fwd_256_hm32,     256, 256, 32, 2, 128, 3)

// decoupled (320, 256)
DEF_GS_MXFP8_FWD_WIDE(mt_attn_gs_mxfp8_fwd_320_256_hm16, 320, 256, 16, 2,  64, 4)
DEF_GS_MXFP8_FWD_WIDE(mt_attn_gs_mxfp8_fwd_320_256_hm32, 320, 256, 32, 2, 128, 3)

// d512 (512, 512) & absorbed DeepSeek MLA (576, 512)
DEF_GS_MXFP8_FWD_WIDE(mt_attn_gs_mxfp8_fwd_512_hm16,     512, 512, 16, 4, 128, 2)
DEF_GS_MXFP8_FWD_WIDE(mt_attn_gs_mxfp8_fwd_512_hm32,     512, 512, 32, 4, 256, 1)
DEF_GS_MXFP8_FWD_WIDE(mt_attn_gs_mxfp8_fwd_576_512_hm16, 576, 512, 16, 4, 128, 2)
DEF_GS_MXFP8_FWD_WIDE(mt_attn_gs_mxfp8_fwd_576_512_hm32, 576, 512, 32, 4, 256, 1)
