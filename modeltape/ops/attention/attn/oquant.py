"""Fused Attention O-Quant workspace setup and amax dispatch helper."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import CU_ATTN_NVFP4_FWD_D128


def prepare_fused_o_q_ws(ctx: ExecContext, stream: ctypes.c_void_p | None, node: Node) -> None:
    """Pre-allocate fused ATTN -> o_proj quantized activation buffers (CUDA Graph safe)."""
    fused_oq = node.attrs.get("_fused_attn_o_q")
    if fused_oq is None:
        return
    from modeltape.ops.gemm.quant import _get_workspace

    slot_id, qmode, tm_o, M_o, K_o, _ = fused_oq
    pfx = f"qcf{slot_id}_"
    is_fp8 = (qmode == 2)
    tk = 64 if is_fp8 else 128
    mp, kp = cdiv(M_o, tm_o) * tm_o, cdiv(K_o, tk) * tk
    _get_workspace(ctx, stream, f"{pfx}aq", mp * (kp if is_fp8 else kp // 2))
    _get_workspace(ctx, stream, f"{pfx}sfa", (mp // tm_o) * (kp // tk) * tm_o * (4 if is_fp8 else 8))
    if qmode == 0:
        _get_workspace(ctx, stream, f"{pfx}sa", 16)


def prep_fused_oq_before_pack(
    ctx: ExecContext, node: Node, T: int, bq: int, stream: ctypes.c_void_p,
) -> tuple[int, int, int, int, int, int, str, int, int]:
    """Resolve fused O-quant workspace and zero any padded tail rows BEFORE pack_qkv (unbroken PDL)."""
    fused_oq = node.attrs.get("_fused_attn_o_q")
    if fused_oq is None:
        return 0, 0, 0, 0, 0, 128, "", -1, 0
    from modeltape.ops.gemm.quant import _get_workspace

    slot_id, qmode, tm_o, M_o, K_o, o_flat_id = fused_oq
    is_fp8 = (qmode == 2)
    tk = 64 if is_fp8 else 128
    mp, kp = cdiv(M_o, tm_o) * tm_o, cdiv(K_o, tk) * tk
    pfx = f"qcf{slot_id}_"
    row_b_o = kp if is_fp8 else (kp // 2)
    sf_b_o = 4 if is_fp8 else 8
    o_q_ptr = _get_workspace(ctx, stream, f"{pfx}aq", mp * row_b_o).ptr
    o_sf_ptr = _get_workspace(ctx, stream, f"{pfx}sfa", (mp // tm_o) * (kp // tk) * tm_o * sf_b_o).ptr
    o_sp_ptr = _get_workspace(ctx, stream, f"{pfx}sa", 16).ptr if qmode == 0 else 0
    inv_d_t = ctx.aux.get((o_flat_id, "ruiz_inv_d")) if qmode == 0 else None
    o_inv_d_ptr = inv_d_t.ptr if (inv_d_t is not None and inv_d_t.ptr) else 0
    covered_rows = cdiv(T, bq) * bq
    if mp > covered_rows:
        ctx.drv.memset_async(o_q_ptr + covered_rows * row_b_o, 0, (mp - covered_rows) * row_b_o, stream)
        last_rt = (mp // tm_o) - 1
        sf_tile_b = (kp // tk) * tm_o * sf_b_o
        ctx.drv.memset_async(o_sf_ptr + last_rt * sf_tile_b, 0, sf_tile_b, stream)
    q_sfx = "_qmxfp8" if is_fp8 else ("_qnvfp4_e8" if qmode == 5 else "_qnvfp4")
    return o_q_ptr, o_sf_ptr, o_sp_ptr, o_inv_d_ptr, kp, tm_o, q_sfx, qmode, K_o


def launch_fused_oq_amax(
    ctx: ExecContext,
    v: GpuTensor,
    o_inv_d_ptr: int,
    o_sp_ptr: int,
    qmode: int,
    K_o: int,
    stream: ctypes.c_void_p,
) -> None:
    """Launch 1-CTA convex upper-bound amax estimator for NVFP4 UE4M3 O-quant (qmode == 0)."""
    if qmode != 0:
        return
    fn_am = ctx.get_csrc_fn(CU_ATTN_NVFP4_FWD_D128, "mt_fast_amax_attn_v_for_o")
    ctx.drv.launch(
        fn_am, (1, 1, 1), (256, 1, 1),
        [c_ptr(v.ptr), c_ptr(o_inv_d_ptr), c_ptr(o_sp_ptr), c_i64(v.numel), c_i32(K_o)],
        stream, pdl=True,
    )


def fused_oq_tail_args(
    o_q_ptr: int, o_sf_ptr: int, o_sp_ptr: int, o_inv_d_ptr: int, K_pad_o: int, tm_o: int,
) -> list:
    return [
        c_ptr(o_q_ptr), c_ptr(o_sf_ptr), c_ptr(o_sp_ptr), c_ptr(o_inv_d_ptr),
        c_i32(K_pad_o), c_i32(tm_o),
    ]
