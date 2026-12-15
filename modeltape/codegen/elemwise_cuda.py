"""Compatibility shim re-exporting fused elementwise SM121A CUDA codegen from `modeltape.codegen.elemwise`."""

from __future__ import annotations

from modeltape.codegen.elemwise import (
    GeneratedElemwiseKernel,
    compile_elemwise_kernel,
    generate_fused_elemwise_bwd,
    generate_fused_elemwise_fwd,
)

__all__ = [
    "GeneratedElemwiseKernel",
    "compile_elemwise_kernel",
    "generate_fused_elemwise_bwd",
    "generate_fused_elemwise_fwd",
]
