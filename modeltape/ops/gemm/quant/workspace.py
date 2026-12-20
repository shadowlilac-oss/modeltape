"""Stream-scoped grow-once quantization workspaces, mode geometry, and dual-dy buffer layout."""

from __future__ import annotations

import ctypes

from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.tensor import GpuTensor

_DUAL_DY_FN_MAP: dict[tuple[int, int], str] = {
    (1, 3): "mt_quant_dual_dy_nvfp4sp_mxfp8sp",
    (0, 0): "mt_quant_dual_dy_nvfp4d_nvfp4d",
    (1, 1): "mt_quant_dual_dy_nvfp4sp_nvfp4sp",
    (2, 2): "mt_quant_dual_dy_mxfp8d_mxfp8d",
    (3, 3): "mt_quant_dual_dy_mxfp8sp_mxfp8sp",
    (5, 5): "mt_quant_dual_dy_nvfp4e8_nvfp4e8",
    (6, 6): "mt_quant_dual_dy_fp8d_fp8d",
}


def gemm_mode_geometry(mode: int) -> tuple[bool, bool, bool, int, int]:
    """Return (is_sparse, is_e4m3, has_sf, tile_k, sf_row_bytes) for block-scaled/FP8 GEMM mode."""
    is_sparse = mode in (1, 3)
    is_e4m3 = mode in (2, 3, 6)
    has_sf = (mode != 6)
    tile_k = (128 if is_e4m3 else 256) if is_sparse else (64 if is_e4m3 else 128)
    sf_row_b = 4 if is_e4m3 else 8
    return is_sparse, is_e4m3, has_sf, tile_k, sf_row_b


def _get_workspace(ctx: ExecContext, stream: ctypes.c_void_p | None, tag: str, nbytes: int) -> GpuTensor:
    """Shared stream-scoped grow-once workspace (0 allocs & 0 syncs during CUDA Graph capture/replay)."""
    s_id = (int(stream.value) & 0xFFFF) if (stream is not None and getattr(stream, "value", None)) else 0
    key = (-10000 - s_id, tag)
    need = max(64, ((nbytes + 255) // 256) * 256)
    cur = ctx.scratch.get(key)
    if cur is not None and cur.nbytes >= need:
        return cur
    if cur is not None:
        cur.free()
    t = GpuTensor.alloc((need,), "u8", name=f"gemm_ws_{tag}", zero=(need <= 256))
    ctx.scratch[key] = t
    return t


def alloc_dual_dy_buffers(
    ctx: ExecContext,
    stream: ctypes.c_void_p | None,
    dx_mode: int,
    dw_mode: int,
    M: int,
    N: int,
    tm_dx: int,
    tm_dw: int,
    prefix: str,
) -> tuple[int, int, int, int, int, int, int, int, int, int, int, int]:
    """Allocate (or reuse) workspaces for dual-output dX & dW operand A buffers for `dy [M, N]`."""
    def _alloc_one(mode: int, rows: int, cols: int, tm: int, tag: str) -> tuple[int, int, int, int, int, int]:
        is_sp, is_fp8, has_sf, tk, sfb = gemm_mode_geometry(mode)
        rp = cdiv(rows, tm) * tm
        kp = cdiv(cols, tk) * tk
        kpa = kp // (2 if is_fp8 else 4) if is_sp else (kp if is_fp8 else kp // 2)
        q_ws = _get_workspace(ctx, stream, f"{tag}aq", rp * kpa)
        sf_ptr = _get_workspace(ctx, stream, f"{tag}sfa", (rp // tm) * (kp // tk) * tm * sfb).ptr if has_sf else 0
        e_ptr = _get_workspace(ctx, stream, f"{tag}e", max(64, (rp // tm) * (kp // tk) * tm * 16)).ptr if is_sp else 0
        sp_ptr = _get_workspace(ctx, stream, f"{tag}sa", 16).ptr if mode in (0, 1, 6) else 0
        return q_ws.ptr, sf_ptr, e_ptr, sp_ptr, rp, kp

    dx_q, dx_sf, dx_e, dx_sp, M_pad_dx, K_pad_dx = _alloc_one(dx_mode, M, N, tm_dx, f"{prefix}dx_")
    dw_q, dw_sf, dw_e, dw_sp, M_pad_dw, K_pad_dw = _alloc_one(dw_mode, N, M, tm_dw, f"{prefix}dw_")
    return dx_q, dx_sf, dx_e, dx_sp, M_pad_dx, K_pad_dx, dw_q, dw_sf, dw_e, dw_sp, M_pad_dw, K_pad_dw


def prepare_gemm_qcache_workspaces(
    ctx: ExecContext,
    stream: ctypes.c_void_p | None,
    *,
    fwd_x_qcache: tuple[str, int] | None,
    dw_x_qcache: tuple[str, int] | None,
    dy_dual_slot: int | None,
    is_adaptive_fwd: bool,
    fwd_mode: int,
    dx_mode: int,
    dw_mode: int,
    M: int,
    N: int,
    K: int,
    tm_fwd: int,
    tm_dx: int,
    tm_dw: int,
) -> None:
    """Pre-allocate grow-once shared quant cache & dual-dy workspaces before CUDA Graph capture."""
    if fwd_x_qcache is not None:
        pfx = f"qcf{fwd_x_qcache[1]}_"
        if is_adaptive_fwd:
            mp, kp = cdiv(M, tm_fwd) * tm_fwd, cdiv(K, 256) * 256
            num_mk = (mp // tm_fwd) * (kp // 256)
            _get_workspace(ctx, stream, f"{pfx}aq", mp * (kp // 4))
            _get_workspace(ctx, stream, f"{pfx}aq2", mp * (kp // 4))
            _get_workspace(ctx, stream, f"{pfx}sfa", num_mk * tm_fwd * 8)
            _get_workspace(ctx, stream, f"{pfx}sfa2", num_mk * tm_fwd * 8)
            _get_workspace(ctx, stream, f"{pfx}e", num_mk * tm_fwd * 16)
            _get_workspace(ctx, stream, f"{pfx}p2sc", num_mk * 4)
            _get_workspace(ctx, stream, f"{pfx}sa", 16)
        elif fwd_mode >= 0:
            is_sp, is_fp8, has_sf, tk, sfb = gemm_mode_geometry(fwd_mode)
            mp, kp = cdiv(M, tm_fwd) * tm_fwd, cdiv(K, tk) * tk
            kpa = kp // (2 if is_fp8 else 4) if is_sp else (kp if is_fp8 else kp // 2)
            _get_workspace(ctx, stream, f"{pfx}aq", mp * kpa)
            if has_sf:
                _get_workspace(ctx, stream, f"{pfx}sfa", (mp // tm_fwd) * (kp // tk) * tm_fwd * sfb)
            if is_sp:
                _get_workspace(ctx, stream, f"{pfx}e", max(64, (mp // tm_fwd) * (kp // tk) * tm_fwd * 16))
            if fwd_mode in (0, 1, 6):
                _get_workspace(ctx, stream, f"{pfx}sa", 16)

    if dw_x_qcache is not None and dw_mode >= 0:
        pfx = f"qcb{dw_x_qcache[1]}_"
        _, is_fp8, has_sf, tk, sfb = gemm_mode_geometry(dw_mode)
        np_, kp = cdiv(K, 128) * 128, cdiv(M, tk) * tk
        kpb = kp if is_fp8 else (kp // 2)
        _get_workspace(ctx, stream, f"{pfx}bq", np_ * kpb)
        if has_sf:
            _get_workspace(ctx, stream, f"{pfx}sfb", (np_ // 128) * (kp // tk) * 128 * sfb)
        if dw_mode in (0, 1, 6):
            _get_workspace(ctx, stream, f"{pfx}sb", 16)

    if dx_mode >= 0 and dw_mode >= 0 and (dx_mode, dw_mode) in _DUAL_DY_FN_MAP:
        pfx = f"dyq{dy_dual_slot}_" if dy_dual_slot is not None else "dual_"
        alloc_dual_dy_buffers(ctx, stream, dx_mode, dw_mode, M, N, tm_dx, tm_dw, pfx)
