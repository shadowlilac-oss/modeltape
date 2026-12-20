"""Shared constants, launch heuristics, and small gradient helpers for SM121A normalization ops."""

from __future__ import annotations

import ctypes

from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.tensor import GpuTensor

SM121A_NUM_SMS = 48
_RMSNORM_SRC = "elementwise/norms/rmsnorm.cu"
_LAYERNORM_SRC = "elementwise/norms/layernorm.cu"
_RMSNORM_GEMM_Q_SRC = "elementwise/norms/rmsnorm_gemm_quant.cu"
_RES_RMSNORM_BWD_Q_SRC = "elementwise/norms/res_rmsnorm_bwd_quant.cu"


def _use_res_rmsnorm_bwd_2d(rows: int, D: int) -> bool:
    return (cdiv(rows, 128) < SM121A_NUM_SMS) or (D > 3072)


def _use_norm_fwd_dual_2d(M: int) -> bool:
    return cdiv(M, 128) < SM121A_NUM_SMS


def _rmsnorm_tpb(D: int, *, is_bwd: bool = False) -> int:
    if D <= 512:
        return 32
    if D <= 2048:
        return 128
    if D <= 4096:
        return 256
    if D <= 8192 or is_bwd:
        return 512
    return 1024


def _norm_bwd_grid(rows: int, tpb: int) -> int:
    mult = 8 if tpb <= 32 else (6 if tpb <= 128 else (3 if tpb <= 256 else 2))
    return min(rows, SM121A_NUM_SMS * mult)


def _resolve_ruiz_ptrs(ctx: ExecContext, out_id: int) -> tuple[int, int]:
    """Return (inv_d_ptr, x_cmax_ptr) for an output value participating in a Ruiz group."""
    inv_d_t = ctx.aux.get((out_id, "ruiz_inv_d"))
    xc_t = ctx.aux.get((out_id, "ruiz_x_cmax"))
    if inv_d_t is not None and inv_d_t.ptr:
        return inv_d_t.ptr, (xc_t.ptr if (xc_t is not None and xc_t.ptr) else 0)
    return 0, 0


def _cast_or_copy_f32_grad(
    ctx: ExecContext, src_f32: GpuTensor, dst: GpuTensor, stream: ctypes.c_void_p
) -> None:
    """Finalize an FP32 gradient accumulator into BF16 or FP32 destination tensor."""
    if dst.dtype == "bf16":
        ctx.cast_f32_to_bf16(src_f32, dst, stream)
    else:
        ctx.drv.memcpy_d2d_async(dst.ptr, src_f32.ptr, dst.nbytes, stream)
