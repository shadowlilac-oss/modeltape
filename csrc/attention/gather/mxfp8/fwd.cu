// SM121A (Blackwell GB10) Gather-Sparse MXFP8 Forward V2 Instantiations (Narrow & Mid MLA: d64..mla192).
#include "attention/gather/mxfp8/mxfp8_fwd_core.cuh"

#define DEF_GS_MXFP8_FWD(NAME, DKP, DVP, HM_V, NTHR_V, MINCTA) \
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
    attn_gs_mxfp8_fwd_qreg_core<DKP, DVP, HM_V, 1>( \
        Q_bf16, K_fp8, K_sc, V_fp8, V_sc, indices, sink, doc_start, doc_end, \
        O_out, LSE_log2, p_teacher, T, H_q, H_k, D_k, D_v, K_sp, \
        idx_has_head, causal, window_size, sm_scale, softcap \
    ); \
}

// d64 (64, 64)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_64_hm16,      64,  64, 16,  32, 16)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_64_hm32,      64,  64, 32,  64,  8)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_64_hm64,      64,  64, 64, 128,  4)

// decoupled (128, 64)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_128_64_hm16, 128,  64, 16,  32, 16)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_128_64_hm32, 128,  64, 32,  64,  8)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_128_64_hm64, 128,  64, 64, 128,  3)

// d128 (128, 128)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_128_hm16,    128, 128, 16,  32, 12)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_128_hm32,    128, 128, 32,  64,  6)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_128_hm64,    128, 128, 64, 128,  3)

// mla192 (192, 128)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_mla192_hm16, 192, 128, 16,  32, 12)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_mla192_hm32, 192, 128, 32,  64,  6)
DEF_GS_MXFP8_FWD(mt_attn_gs_mxfp8_fwd_mla192_hm64, 192, 128, 64, 128,  3)
