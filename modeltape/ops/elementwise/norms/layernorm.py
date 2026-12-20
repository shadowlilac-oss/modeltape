"""SM121A launchers for LayerNorm (fwd + bwd, BF16 and FP32)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ops._ctx import ExecContext, extract_bwd_parts
from modeltape.ops.elementwise.norms.common import (
    _LAYERNORM_SRC,
    _cast_or_copy_f32_grad,
    _norm_bwd_grid,
    _rmsnorm_tpb,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def launch_layernorm_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if "_fused_ew_fwd_q" in node.attrs:
        from modeltape.ops.elementwise.fused import launch_ew_fwd_quant_sink

        launch_ew_fwd_quant_sink(ctx, node, ins, outs, stream)
        return
    x = ins[0]
    w = ins[1] if len(ins) >= 2 else None
    b = ins[2] if len(ins) >= 3 else None
    y = outs[0]
    rows = numel(x.shape[:-1])
    D = x.shape[-1]
    eps = float(node.attrs.get("eps", 1e-5))
    out_id = node.outputs[0].id
    mean_t = ctx.get_aux_slice(out_id, "ln_mean", rows)
    rstd_t = ctx.get_aux_slice(out_id, "ln_rstd", rows)
    tpb = _rmsnorm_tpb(D)
    suffix = "f32" if x.dtype == "f32" else "bf16"
    fn = ctx.get_csrc_fn(_LAYERNORM_SRC, f"mt_layernorm_fwd_{suffix}")
    ctx.drv.launch(
        fn, (rows, 1, 1), (tpb, 1, 1),
        [
            c_ptr(x.ptr),
            c_ptr(w.ptr if w is not None else 0),
            c_ptr(b.ptr if b is not None else 0),
            c_ptr(y.ptr),
            c_ptr(mean_t.ptr if mean_t is not None else 0),
            c_ptr(rstd_t.ptr if rstd_t is not None else 0),
            c_i64(rows), c_i32(D), c_f32(eps),
        ],
        stream,
    )


def launch_layernorm_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if "_fused_ew_bwd_dy" in node.attrs:
        from modeltape.ops.elementwise.fused import launch_ew_bwd_quant_sink

        launch_ew_bwd_quant_sink(ctx, node, ins, outs, stream)
        return
    drv = ctx.drv
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    dy = dys[0]
    x = fwd_ins[0]
    w = fwd_ins[1] if len(fwd_ins) >= 2 else None
    dx = grad_map.get(0)
    dw = grad_map.get(1)
    db = grad_map.get(2)
    rows = numel(x.shape[:-1])
    D = x.shape[-1]
    eps = float(node.attrs.get("eps", 1e-5))
    fid = int(node.attrs.get("rmsnorm_fwd_out_id", fwd_out_ids[0] if fwd_out_ids else -1))
    mean_t = ctx.get_aux_slice(fid, "ln_mean", rows) if fid >= 0 else None
    rstd_t = ctx.get_aux_slice(fid, "ln_rstd", rows) if fid >= 0 else None

    dw_f32 = ctx.get_scratch(node.id, "dw_f32") if dw is not None else None
    db_f32 = ctx.get_scratch(node.id, "db_f32") if db is not None else None
    if ctx.chunk_idx == 0:
        if dw_f32 is not None:
            drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
        if db_f32 is not None:
            drv.memset_async(db_f32.ptr, 0, db_f32.nbytes, stream)

    tpb = _rmsnorm_tpb(D, is_bwd=True)
    grid_x = _norm_bwd_grid(rows, tpb)
    suffix = "f32" if x.dtype == "f32" else "bf16"
    fn = ctx.get_csrc_fn(_LAYERNORM_SRC, f"mt_layernorm_bwd_{suffix}")
    drv.launch(
        fn, (grid_x, 1, 1), (tpb, 1, 1),
        [
            c_ptr(dy.ptr), c_ptr(x.ptr),
            c_ptr(w.ptr if w is not None else 0),
            c_ptr(mean_t.ptr if mean_t is not None else 0),
            c_ptr(rstd_t.ptr if rstd_t is not None else 0),
            c_ptr(dx.ptr if dx is not None else 0),
            c_ptr(dw_f32.ptr if dw_f32 is not None else 0),
            c_ptr(db_f32.ptr if db_f32 is not None else 0),
            c_i64(rows), c_i32(D), c_f32(eps),
        ],
        stream,
    )
    if ctx.chunk_idx == ctx.chunk_count - 1:
        if dw is not None and dw_f32 is not None:
            _cast_or_copy_f32_grad(ctx, dw_f32, dw, stream)
        if db is not None and db_f32 is not None:
            _cast_or_copy_f32_grad(ctx, db_f32, db, stream)
