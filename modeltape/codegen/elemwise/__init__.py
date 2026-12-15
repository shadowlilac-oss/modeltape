"""Auto-generated 0-spill 256-bit SM121A CUDA kernels (fwd + exact bwd) for FUSED_ELEMWISE subgraphs."""

from __future__ import annotations

from modeltape.codegen.elemwise.compile import (
    COMMON_EW_HELPERS,
    GeneratedElemwiseKernel,
    compile_elemwise_kernel,
)
from modeltape.codegen.elemwise.emit_bwd import generate_fused_elemwise_bwd
from modeltape.codegen.elemwise.emit_fwd import generate_fused_elemwise_fwd

__all__ = [
    "COMMON_EW_HELPERS",
    "GeneratedElemwiseKernel",
    "compile_elemwise_kernel",
    "generate_fused_elemwise_bwd",
    "generate_fused_elemwise_fwd",
]
