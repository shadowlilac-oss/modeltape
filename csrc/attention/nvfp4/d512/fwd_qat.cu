// SM121A (Blackwell GB10) Wide & Absorbed-MLA NVFP4 Flex-Attention Forward (QAT mode, 12 decoupled buckets).
#include "attention/nvfp4/d512/fwd_impl.cuh"

DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d320_v128_qat, 320, 128, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d384_v128_qat, 384, 128, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d448_v128_qat, 448, 128, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_v128_qat, 512, 128, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v128_qat, 576, 128, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d320_v256_qat, 320, 256, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d384_v256_qat, 384, 256, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d448_v256_qat, 448, 256, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_v256_qat, 512, 256, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v256_qat, 576, 256, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_qat,      512, 512, true, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v512_qat, 576, 512, true, 0)
