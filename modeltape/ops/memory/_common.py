"""Shared CUDA launcher helpers for memory wrapper kernels (memory/mem_hmma.cu)."""

from __future__ import annotations

import ctypes

from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

MEM_HMMA_CU = "memory/mem_hmma.cu"


def cast_f32_to_bf16_vec(
    ctx: ExecContext, src_f32: GpuTensor, dst_bf16: GpuTensor, stream: ctypes.c_void_p
) -> None:
    """Launch 256-bit vectorized FP32 -> BF16 cast for sparse scatter buffers."""
    n = dst_bf16.numel
    fn = ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_cast_f32_to_bf16_vec")
    n_blks = cdiv(n, 16)
    ctx.drv.launch(
        fn,
        (cdiv(n_blks, 256), 1, 1),
        (256, 1, 1),
        [c_ptr(src_f32.ptr), c_ptr(dst_bf16.ptr), c_i64(n)],
        stream,
    )
