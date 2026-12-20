// SM121A (Blackwell GB10) Decoupled Narrow Asymmetric MLA Forward Entry Points ((96,64), (128,64), (128,96)).
// Split sibling of fwd.cu keeping all modules <= 13 kernels and eliminating 2x V padding waste when D_v < D_k <= 128.

#define ATTN_NVFP4_FWD_D128_OQUANT_ONLY
#include "attention/nvfp4/d128/fwd.cu"

DEFINE_ATTN_FWD_EX(
    mt_attn_nvfp4_fwd_d96_v64_fast,
    false, 96, 64, 128, 8, 3, 0, 1, 40, 232, true
)
DEFINE_ATTN_FWD_EX(
    mt_attn_nvfp4_fwd_d96_v64_qat,
    true, 96, 64, 128, 8, 3, 0, 1, 40, 232, false
)
DEFINE_ATTN_FWD_EX(
    mt_attn_nvfp4_fwd_d128_v64_fast,
    false, 128, 64, 128, 8, 3, 0, 1, 40, 232, true
)
DEFINE_ATTN_FWD_EX(
    mt_attn_nvfp4_fwd_d128_v64_qat,
    true, 128, 64, 128, 8, 3, 0, 1, 40, 232, true
)
DEFINE_ATTN_FWD_EX(
    mt_attn_nvfp4_fwd_d128_v96_fast,
    false, 128, 96, 128, 8, 3, 0, 1, 40, 232, true
)
DEFINE_ATTN_FWD_EX(
    mt_attn_nvfp4_fwd_d128_v96_qat,
    true, 128, 96, 128, 8, 3, 0, 1, 40, 232, true
)
