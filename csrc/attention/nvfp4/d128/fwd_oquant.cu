// SM121A (Blackwell GB10) Fused O-Quant Entry Points for Dense NVFP4/QAT Forward (d96 & d128).
// Split sibling of fwd.cu keeping both modules <= 13 kernels and <= 470 lines (0 B spills).

#define ATTN_NVFP4_FWD_D128_OQUANT_ONLY
#include "attention/nvfp4/d128/fwd.cu"

// d96: Native 96-wide fused O-quant (384 threads, BQ=128, N_STG=3)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d96_fast_qnvfp4,
    false, 96, 128, 8, 3, 1, 1, 40, 232, true
)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d96_fast_qmxfp8,
    false, 96, 128, 8, 3, 2, 1, 40, 232, true
)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d96_fast_qnvfp4_e8,
    false, 96, 128, 8, 3, 5, 1, 40, 232, true
)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d96_qat_qnvfp4,
    true, 96, 128, 8, 3, 1, 1, 40, 232, true
)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d96_qat_qmxfp8,
    true, 96, 128, 8, 3, 2, 1, 40, 232, true
)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d96_qat_qnvfp4_e8,
    true, 96, 128, 8, 3, 5, 1, 40, 232, true
)

// d128: 1-CTA/SM 2-WG Ping-Pong fused O-quant (384 threads, BQ=128, N_STG=3)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d128_fast_qnvfp4,
    false, 128, 128, 8, 3, 1, 1, 40, 232, true
)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d128_fast_qmxfp8,
    false, 128, 128, 8, 3, 2, 1, 40, 232, true
)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d128_fast_qnvfp4_e8,
    false, 128, 128, 8, 3, 5, 1, 40, 232, true
)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d128_qat_qnvfp4,
    true, 128, 128, 8, 3, 1, 1, 40, 232, true
)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d128_qat_qmxfp8,
    true, 128, 128, 8, 3, 2, 1, 40, 232, true
)
DEFINE_ATTN_FWD(
    mt_attn_nvfp4_fwd_d128_qat_qnvfp4_e8,
    true, 128, 128, 8, 3, 5, 1, 40, 232, true
)
