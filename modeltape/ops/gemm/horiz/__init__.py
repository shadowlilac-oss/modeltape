"""SM121A launchers & workspace preparation for OpKind.GEMM_HORIZ (fwd) and OpKind.BWD_GEMM_HORIZ (bwd)."""

from __future__ import annotations

from modeltape.ops.gemm.horiz.bwd import launch_bwd_gemm_horiz, prepare_bwd_gemm_horiz
from modeltape.ops.gemm.horiz.common import BS_SK_FN_MAP, _l2_chunk_m_cands
from modeltape.ops.gemm.horiz.fwd import (
    launch_gemm_horiz,
    launch_parallel_splitk_bs,
    prepare_gemm_horiz,
)

__all__ = [
    "BS_SK_FN_MAP",
    "_l2_chunk_m_cands",
    "launch_bwd_gemm_horiz",
    "launch_gemm_horiz",
    "launch_parallel_splitk_bs",
    "prepare_bwd_gemm_horiz",
    "prepare_gemm_horiz",
]
