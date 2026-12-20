"""SM121A launchers and preparation for RMSNorm and fused Residual+RMSNorm (fwd + bwd)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, extract_bwd_parts
from modeltape.ops.elementwise.norms.common import (
    _RMSNORM_SRC,
    _cast_or_copy_f32_grad,
    _norm_bwd_grid,
    _rmsnorm_tpb,
)
from modeltape.ops.elementwise.norms.gemm_quant import (
    _launch_norm_dual_gemm_q,
    _launch_norm_gemm_q,
    _launch_res_rmsnorm_bwd_quant,
    prepare_norm_fwd_gemm_quant,
    prepare_res_rmsnorm_bwd_quant,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def prepare_norms(ctx: ExecContext, node: Node) -> None:
    if "_fused_ew_fwd_q" in node.attrs or "_fused_ew_bwd_dy" in node.attrs:
        from modeltape.ops.elementwise.fused import prepare_ew_quant_sink

        if prepare_ew_quant_sink(ctx, node):
            if node.op in (OpKind.RMSNORM, OpKind.RES_RMSNORM):
                ctx.alloc_aux(node.outputs[0].id, "inv_rms", (numel(node.inputs[0].shape[:-1]),), "f32")
            elif node.op == OpKind.LAYERNORM:
                rows = numel(node.inputs[0].shape[:-1])
                ctx.alloc_aux(node.outputs[0].id, "ln_mean", (rows,), "f32")
                ctx.alloc_aux(node.outputs[0].id, "ln_rstd", (rows,), "f32")
            return
    op = node.op
    if op in (OpKind.RMSNORM, OpKind.RES_RMSNORM):
        rows = numel(node.inputs[0].shape[:-1])
        D = node.inputs[0].shape[-1]
        out_id = node.outputs[0].id
        ctx.alloc_aux(out_id, "inv_rms", (rows,), "f32")
        if "_fused_norm_dual_gemm_q" in node.attrs or "_fused_norm_gemm_q" in node.attrs:
            prepare_norm_fwd_gemm_quant(ctx, node, out_id)
        out_q = str(node.attrs.get("out_quant", "bf16") or "bf16").lower()
        if out_q in ("nvfp4", "mxfp8", "mxfp6", "mxfp4") and (D % 16 == 0):
            from modeltape.ops.elementwise.quant_fused import blk16_data_bytes

            n_elems = rows * D
            ctx.alloc_aux(out_id, "q_data", (blk16_data_bytes(n_elems, out_q),), "u8")
            ctx.alloc_aux(out_id, "q_sf", (n_elems // 16,), "u8")
    elif op == OpKind.LAYERNORM:
        rows = numel(node.inputs[0].shape[:-1])
        out_id = node.outputs[0].id
        ctx.alloc_aux(out_id, "ln_mean", (rows,), "f32")
        ctx.alloc_aux(out_id, "ln_rstd", (rows,), "f32")
    elif op == OpKind.BWD_LAYERNORM:
        n_dy = int(node.attrs["n_out_grads"])
        n_in = int(node.attrs["n_fwd_ins"])
        if n_in >= 2:
            ctx.alloc_scratch(node.id, "dw_f32", node.inputs[n_dy + 1].shape, "f32")
        if n_in >= 3:
            ctx.alloc_scratch(node.id, "db_f32", node.inputs[n_dy + 2].shape, "f32")
    elif op in (OpKind.BWD_RMSNORM, OpKind.BWD_RES_RMSNORM):
        n_dy = int(node.attrs["n_out_grads"])
        n_in = int(node.attrs["n_fwd_ins"])
        w_idx = 1 if op == OpKind.BWD_RMSNORM else (0 if n_in == 1 else 2)
        w_shape = node.inputs[n_dy + w_idx].shape
        ctx.alloc_scratch(node.id, "dw_f32", w_shape, "f32")
        if "_fused_bwd_res_rmsnorm_dy" in node.attrs:
            prepare_res_rmsnorm_bwd_quant(ctx, node)


def launch_rmsnorm_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if "_fused_ew_fwd_q" in node.attrs:
        from modeltape.ops.elementwise.fused import launch_ew_fwd_quant_sink

        launch_ew_fwd_quant_sink(ctx, node, ins, outs, stream)
        return
    x, w, y = ins[0], ins[1], outs[0]
    rows = numel(x.shape[:-1])
    D = x.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    out_id = node.outputs[0].id
    ir_t = ctx.get_aux_slice(out_id, "inv_rms", rows)
    if "_fused_norm_dual_gemm_q" in node.attrs and ir_t is not None:
        _launch_norm_dual_gemm_q(ctx, node, x, None, w, None, ir_t, eps, w_off, stream)
        return
    if "_fused_norm_gemm_q" in node.attrs:
        _launch_norm_gemm_q(ctx, node, x, None, w, y, None, ir_t, eps, w_off, stream)
        return
    out_q = str(node.attrs.get("out_quant", "bf16") or "bf16").lower()
    if out_q in ("nvfp4", "mxfp8", "mxfp6", "mxfp4") and (D % 16 == 0) and (out_id, "q_data") in ctx.aux:
        from modeltape.ops.elementwise.quant_fused import launch_dequant_blk16_to_bf16, launch_res_rmsnorm_quant_fwd

        qd, qs = ctx.get_aux(out_id, "q_data"), ctx.get_aux(out_id, "q_sf")
        launch_res_rmsnorm_quant_fwd(ctx, x, None, w, None, qd, qs, ir_t, out_q, eps, w_off, stream)
        launch_dequant_blk16_to_bf16(ctx, qd, qs, y, (rows * D) // 16, out_q, stream)
        return
    ir_ptr = ir_t.ptr if ir_t is not None else 0
    tpb = _rmsnorm_tpb(D)
    fn = ctx.get_csrc_fn(_RMSNORM_SRC, "mt_rmsnorm_fwd")
    ctx.drv.launch(
        fn, (rows, 1, 1), (tpb, 1, 1),
        [c_ptr(x.ptr), c_ptr(w.ptr), c_ptr(y.ptr), c_ptr(ir_ptr), c_i64(rows), c_i32(D), c_f32(eps), c_f32(w_off)],
        stream,
    )


def launch_rmsnorm_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if "_fused_ew_bwd_dy" in node.attrs:
        from modeltape.ops.elementwise.fused import launch_ew_bwd_quant_sink

        launch_ew_bwd_quant_sink(ctx, node, ins, outs, stream)
        return
    drv = ctx.drv
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    x, w = fwd_ins[0], fwd_ins[1]
    dx, dw = grad_map[0], grad_map[1]
    dw_f32 = ctx.get_scratch(node.id, "dw_f32")
    if ctx.chunk_idx == 0:
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
    rows = numel(x.shape[:-1])
    D = x.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    fid = node.attrs.get("rmsnorm_fwd_out_id", fwd_out_ids[0] if fwd_out_ids else -1)
    ir_t = ctx.get_aux_slice(int(fid), "inv_rms", rows) if int(fid) >= 0 else None
    ir_ptr = ir_t.ptr if ir_t is not None else 0
    tpb = _rmsnorm_tpb(D, is_bwd=True)
    use_smem = 1 if (D * 4 <= 98304 and (D % 4 == 0)) else 0
    grid_x = _norm_bwd_grid(rows, tpb)
    fn = ctx.get_csrc_fn(_RMSNORM_SRC, "mt_rmsnorm_bwd")
    drv.launch(
        fn, (grid_x, 1, 1), (tpb, 1, 1),
        [
            c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(w.ptr), c_ptr(ir_ptr),
            c_ptr(dx.ptr), c_ptr(dw_f32.ptr),
            c_i64(rows), c_i32(D), c_f32(eps), c_f32(w_off), c_i32(use_smem),
        ],
        stream,
        smem_bytes=(D * 4 if use_smem else 0),
    )
    if ctx.chunk_idx == ctx.chunk_count - 1:
        _cast_or_copy_f32_grad(ctx, dw_f32, dw, stream)


def launch_res_rmsnorm_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    already_idx = node.attrs.get("_res_already_added_idx")
    if already_idx is not None:
        a = ins[int(already_idx)]
        b = None
        w = ins[2]
        sum_out = None
    else:
        a, b, w = ins[0], ins[1], ins[2]
        sum_out = outs[1]
    normed_out = outs[0]
    rows = numel(a.shape[:-1])
    D = a.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    out_id = node.outputs[0].id
    ir_t = ctx.get_aux_slice(out_id, "inv_rms", rows)
    if "_fused_norm_dual_gemm_q" in node.attrs and ir_t is not None:
        _launch_norm_dual_gemm_q(ctx, node, a, b, w, sum_out, ir_t, eps, w_off, stream)
        return
    if "_fused_norm_gemm_q" in node.attrs:
        _launch_norm_gemm_q(ctx, node, a, b, w, normed_out, sum_out, ir_t, eps, w_off, stream)
        return
    out_q = str(node.attrs.get("out_quant", "bf16") or "bf16").lower()
    if out_q in ("nvfp4", "mxfp8", "mxfp6", "mxfp4") and (D % 16 == 0) and (out_id, "q_data") in ctx.aux:
        from modeltape.ops.elementwise.quant_fused import launch_dequant_blk16_to_bf16, launch_res_rmsnorm_quant_fwd

        qd, qs = ctx.get_aux(out_id, "q_data"), ctx.get_aux(out_id, "q_sf")
        launch_res_rmsnorm_quant_fwd(ctx, a, b, w, sum_out, qd, qs, ir_t, out_q, eps, w_off, stream)
        launch_dequant_blk16_to_bf16(ctx, qd, qs, normed_out, (rows * D) // 16, out_q, stream)
        return
    ir_ptr = ir_t.ptr if ir_t is not None else 0
    tpb = _rmsnorm_tpb(D)
    if b is None:
        fn = ctx.get_csrc_fn(_RMSNORM_SRC, "mt_rmsnorm_fwd")
        ctx.drv.launch(
            fn, (rows, 1, 1), (tpb, 1, 1),
            [c_ptr(a.ptr), c_ptr(w.ptr), c_ptr(normed_out.ptr), c_ptr(ir_ptr), c_i64(rows), c_i32(D), c_f32(eps), c_f32(w_off)],
            stream,
        )
        return
    fn = ctx.get_csrc_fn(_RMSNORM_SRC, "mt_res_rmsnorm_fwd")
    ctx.drv.launch(
        fn, (rows, 1, 1), (tpb, 1, 1),
        [
            c_ptr(a.ptr), c_ptr(b.ptr), c_ptr(w.ptr),
            c_ptr(normed_out.ptr), c_ptr(sum_out.ptr), c_ptr(ir_ptr),
            c_i64(rows), c_i32(D), c_f32(eps), c_f32(w_off),
        ],
        stream,
    )


def launch_res_rmsnorm_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    dys, fwd_ins, fwd_outs, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    d_norm, d_sum = dys[0], dys[1]
    w = fwd_ins[0] if len(fwd_ins) == 1 else fwd_ins[2]
    sum_in = fwd_outs[0] if len(fwd_outs) == 1 else fwd_outs[1]
    da, db, dw = grad_map[0], grad_map[1], grad_map[2]
    dw_f32 = ctx.get_scratch(node.id, "dw_f32")
    if ctx.chunk_idx == 0:
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
    rows = numel(sum_in.shape[:-1])
    D = sum_in.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    fid = node.attrs.get("rmsnorm_fwd_out_id", fwd_out_ids[0] if fwd_out_ids else -1)
    ir_t = ctx.get_aux_slice(int(fid), "inv_rms", rows) if int(fid) >= 0 else None
    ir_ptr = ir_t.ptr if ir_t is not None else 0

    if "_fused_bwd_res_rmsnorm_dy" in node.attrs:
        _launch_res_rmsnorm_bwd_quant(
            ctx, node, d_norm, d_sum, sum_in, w, da, db, dw, dw_f32, ir_ptr, rows, D, eps, w_off, stream
        )
        return

    tpb = _rmsnorm_tpb(D, is_bwd=True)
    use_smem = 1 if (D * 4 <= 98304 and (D % 4 == 0)) else 0
    grid_x = _norm_bwd_grid(rows, tpb)
    fn = ctx.get_csrc_fn(_RMSNORM_SRC, "mt_res_rmsnorm_bwd")
    drv.launch(
        fn, (grid_x, 1, 1), (tpb, 1, 1),
        [
            c_ptr(d_norm.ptr), c_ptr(d_sum.ptr), c_ptr(sum_in.ptr), c_ptr(w.ptr), c_ptr(ir_ptr),
            c_ptr(da.ptr), c_ptr(db.ptr), c_ptr(dw_f32.ptr),
            c_i64(rows), c_i32(D), c_f32(eps), c_f32(w_off), c_i32(use_smem),
        ],
        stream,
        smem_bytes=(D * 4 if use_smem else 0),
    )
    if ctx.chunk_idx == ctx.chunk_count - 1:
        _cast_or_copy_f32_grad(ctx, dw_f32, dw, stream)
