// SM121A (Blackwell GB10) Wide & Absorbed-MLA NVFP4 Flex-Attention Forward (Fused O-Quant, DV_PAD=512).
#include "attention/nvfp4/d512/fwd_impl.cuh"

DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_fast_qnvfp4,         512, 512, false, 1)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_fast_qmxfp8,         512, 512, false, 2)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_fast_qnvfp4_e8,      512, 512, false, 5)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_qat_qnvfp4,          512, 512, true,  1)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_qat_qmxfp8,          512, 512, true,  2)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_qat_qnvfp4_e8,       512, 512, true,  5)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v512_fast_qnvfp4,    576, 512, false, 1)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v512_fast_qmxfp8,    576, 512, false, 2)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v512_fast_qnvfp4_e8, 576, 512, false, 5)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v512_qat_qnvfp4,     576, 512, true,  1)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v512_qat_qmxfp8,     576, 512, true,  2)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v512_qat_qnvfp4_e8,  576, 512, true,  5)
