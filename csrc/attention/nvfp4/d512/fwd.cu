// SM121A (Blackwell GB10) Wide & Absorbed-MLA NVFP4 Flex-Attention Forward (Fast mode, 12 decoupled buckets).
#include "attention/nvfp4/d512/fwd_impl.cuh"

DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d320_v128_fast, 320, 128, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d384_v128_fast, 384, 128, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d448_v128_fast, 448, 128, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_v128_fast, 512, 128, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v128_fast, 576, 128, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d320_v256_fast, 320, 256, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d384_v256_fast, 384, 256, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d448_v256_fast, 448, 256, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_v256_fast, 512, 256, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v256_fast, 576, 256, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d512_fast,      512, 512, false, 0)
DEFINE_ATTN_WIDE_FWD(mt_attn_nvfp4_fwd_d576_v512_fast, 576, 512, false, 0)
