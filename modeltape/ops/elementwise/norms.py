"""SM121A launchers for standalone RMSNorm and fused Residual+RMSNorm (fwd + bwd)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

SM121A_NUM_SMS = 48
_RMSNORM_SRC = "elementwise/rmsnorm.cu"


def _rmsnorm_tpb(D: int) -> int:
    if D <= 512:
        return 32
    if D <= 2048:
        return 128
    return 256


def prepare_norms(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op in (OpKind.RMSNORM, OpKind.RES_RMSNORM):
        rows = numel(node.inputs[0].shape[:-1])
        D = node.inputs[0].shape[-1]
        out_id = node.outputs[0].id
        ctx.alloc_aux(out_id, "inv_rms", (rows,), "f32")
        out_q = str(node.attrs.get("out_quant", "bf16") or "bf16").lower()
        if out_q in ("nvfp4", "mxfp8", "mxfp6", "mxfp4") and (D % 16 == 0):
            from modeltape.ops.elementwise.quant_fused import blk16_data_bytes

            n_elems = rows * D
            ctx.alloc_aux(out_id, "q_data", (blk16_data_bytes(n_elems, out_q),), "u8")
            ctx.alloc_aux(out_id, "q_sf", (n_elems // 16,), "u8")
    elif op in (OpKind.BWD_RMSNORM, OpKind.BWD_RES_RMSNORM):
        n_dy = int(node.attrs["n_out_grads"])
        w_idx = 1 if op == OpKind.BWD_RMSNORM else 2
        w_shape = node.inputs[n_dy + w_idx].shape
        ctx.alloc_scratch(node.id, "dw_f32", w_shape, "f32")


def launch_rmsnorm_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    x, w, y = ins[0], ins[1], outs[0]
    rows = numel(x.shape[:-1])
    D = x.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    out_id = node.outputs[0].id
    ir_t = ctx.aux.get((out_id, "inv_rms"))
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
    drv = ctx.drv
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    x, w = fwd_ins[0], fwd_ins[1]
    dx, dw = grad_map[0], grad_map[1]
    dw_f32 = ctx.get_scratch(node.id, "dw_f32")
    drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
    rows = numel(x.shape[:-1])
    D = x.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    ir_t = ctx.aux.get((fwd_out_ids[0], "inv_rms")) if fwd_out_ids else None
    ir_ptr = ir_t.ptr if ir_t is not None else 0
    tpb = _rmsnorm_tpb(D)
    use_smem = 1 if (D * 4 <= 81920 and (D % 4 == 0)) else 0
    grid_x = min(rows, SM121A_NUM_SMS * (3 if tpb == 256 else (6 if tpb == 128 else 8)))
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
    if dw.dtype == "bf16":
        ctx.cast_f32_to_bf16(dw_f32, dw, stream)
    else:
        drv.memcpy_d2d_async(dw.ptr, dw_f32.ptr, dw.nbytes, stream)


def launch_res_rmsnorm_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    a, b, w = ins[0], ins[1], ins[2]
    normed_out, sum_out = outs[0], outs[1]
    rows = numel(a.shape[:-1])
    D = a.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    out_id = node.outputs[0].id
    ir_t = ctx.aux.get((out_id, "inv_rms"))
    out_q = str(node.attrs.get("out_quant", "bf16") or "bf16").lower()
    if out_q in ("nvfp4", "mxfp8", "mxfp6", "mxfp4") and (D % 16 == 0) and (out_id, "q_data") in ctx.aux:
        from modeltape.ops.elementwise.quant_fused import launch_dequant_blk16_to_bf16, launch_res_rmsnorm_quant_fwd

        qd, qs = ctx.get_aux(out_id, "q_data"), ctx.get_aux(out_id, "q_sf")
        launch_res_rmsnorm_quant_fwd(ctx, a, b, w, sum_out, qd, qs, ir_t, out_q, eps, w_off, stream)
        launch_dequant_blk16_to_bf16(ctx, qd, qs, normed_out, (rows * D) // 16, out_q, stream)
        return
    ir_ptr = ir_t.ptr if ir_t is not None else 0
    tpb = _rmsnorm_tpb(D)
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
    w = fwd_ins[2]
    sum_in = fwd_outs[1]
    da, db, dw = grad_map[0], grad_map[1], grad_map[2]
    dw_f32 = ctx.get_scratch(node.id, "dw_f32")
    drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
    rows = numel(sum_in.shape[:-1])
    D = sum_in.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    ir_t = ctx.aux.get((fwd_out_ids[0], "inv_rms")) if fwd_out_ids else None
    ir_ptr = ir_t.ptr if ir_t is not None else 0
    tpb = _rmsnorm_tpb(D)
    use_smem = 1 if (D * 4 <= 81920 and (D % 4 == 0)) else 0
    grid_x = min(rows, SM121A_NUM_SMS * (3 if tpb == 256 else (6 if tpb == 128 else 8)))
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
    if dw.dtype == "bf16":
        ctx.cast_f32_to_bf16(dw_f32, dw, stream)
    else:
        drv.memcpy_d2d_async(dw.ptr, dw_f32.ptr, dw.nbytes, stream)
