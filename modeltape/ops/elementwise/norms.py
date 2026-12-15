"""SM121A launchers for standalone RMSNorm and fused Residual+RMSNorm (fwd + bwd)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

SM121A_NUM_SMS = 48
_RMSNORM_SRC = "elementwise/rmsnorm.cu"
_LAYERNORM_SRC = "elementwise/layernorm.cu"
_RMSNORM_GEMM_Q_SRC = "elementwise/rmsnorm_gemm_quant.cu"


def _rmsnorm_tpb(D: int) -> int:
    if D <= 512:
        return 32
    if D <= 2048:
        return 128
    return 256


def _launch_norm_gemm_q(
    ctx: ExecContext,
    node: Node,
    a: GpuTensor,
    b: GpuTensor | None,
    w: GpuTensor,
    normed_out: GpuTensor,
    sum_out: GpuTensor | None,
    ir_t: GpuTensor | None,
    eps: float,
    w_off: float,
    stream: ctypes.c_void_p,
) -> None:
    from modeltape.ops.gemm.quant import _get_workspace

    slot_id, mode, tm, M, K, need_bf16 = node.attrs["_fused_norm_gemm_q"]
    pfx = f"qcf{slot_id}_"
    is_fp8 = (mode == 2)
    tk = 64 if is_fp8 else 128
    mp, kp = cdiv(M, tm) * tm, cdiv(K, tk) * tk
    kpa = kp if is_fp8 else (kp // 2)
    aq_ptr = _get_workspace(ctx, stream, f"{pfx}aq", mp * kpa).ptr
    sfa_ptr = _get_workspace(ctx, stream, f"{pfx}sfa", (mp // tm) * (kp // tk) * tm * (4 if is_fp8 else 8)).ptr
    sa_ptr = _get_workspace(ctx, stream, f"{pfx}sa", 16).ptr if not is_fp8 else 0
    if sa_ptr:
        fn_am = ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, "mt_fast_amax_rmsnorm_fwd")
        ctx.drv.launch(
            fn_am, (1, 1, 1), (256, 1, 1),
            [
                c_ptr(a.ptr), c_ptr(b.ptr if b is not None else 0), c_ptr(w.ptr),
                c_ptr(sa_ptr), c_i64(M), c_i32(K), c_f32(eps), c_f32(w_off),
            ],
            stream,
        )
    has_res = b is not None
    fn_name = (
        ("mt_res_rmsnorm_fwd_q_mxfp8_d" if is_fp8 else "mt_res_rmsnorm_fwd_q_nvfp4_d")
        if has_res
        else ("mt_rmsnorm_fwd_q_mxfp8_d" if is_fp8 else "mt_rmsnorm_fwd_q_nvfp4_d")
    )
    fn = ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, fn_name)
    ctx.drv.launch(
        fn, (mp, 1, 1), (256, 1, 1),
        [
            c_ptr(a.ptr), c_ptr(b.ptr if b is not None else 0), c_ptr(w.ptr),
            c_ptr(normed_out.ptr if need_bf16 else 0),
            c_ptr(sum_out.ptr if sum_out is not None else 0),
            c_ptr(ir_t.ptr if ir_t is not None else 0),
            c_ptr(aq_ptr), c_ptr(sfa_ptr), c_ptr(sa_ptr),
            c_i32(M), c_i32(K), c_i32(mp), c_i32(kp), c_i32(tm),
            c_f32(eps), c_f32(w_off),
        ],
        stream,
    )


def prepare_norms(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op in (OpKind.RMSNORM, OpKind.RES_RMSNORM):
        rows = numel(node.inputs[0].shape[:-1])
        D = node.inputs[0].shape[-1]
        out_id = node.outputs[0].id
        ctx.alloc_aux(out_id, "inv_rms", (rows,), "f32")
        if "_fused_norm_gemm_q" in node.attrs:
            from modeltape.ops.gemm.quant import _get_workspace

            slot_id, mode, tm, M, K, _ = node.attrs["_fused_norm_gemm_q"]
            st = ctx.streams.get(node.stream)
            pfx = f"qcf{slot_id}_"
            is_fp8 = (mode == 2)
            tk = 64 if is_fp8 else 128
            mp, kp = cdiv(M, tm) * tm, cdiv(K, tk) * tk
            _get_workspace(ctx, st, f"{pfx}aq", mp * (kp if is_fp8 else kp // 2))
            _get_workspace(ctx, st, f"{pfx}sfa", (mp // tm) * (kp // tk) * tm * (4 if is_fp8 else 8))
            if not is_fp8:
                _get_workspace(ctx, st, f"{pfx}sa", 16)
                ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, "mt_fast_amax_rmsnorm_fwd")
            has_res = (op == OpKind.RES_RMSNORM)
            fn_name = (
                ("mt_res_rmsnorm_fwd_q_mxfp8_d" if is_fp8 else "mt_res_rmsnorm_fwd_q_nvfp4_d")
                if has_res
                else ("mt_rmsnorm_fwd_q_mxfp8_d" if is_fp8 else "mt_rmsnorm_fwd_q_nvfp4_d")
            )
            ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, fn_name)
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
    fid = node.attrs.get("rmsnorm_fwd_out_id", fwd_out_ids[0] if fwd_out_ids else -1)
    ir_t = ctx.aux.get((int(fid), "inv_rms")) if int(fid) >= 0 else None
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
    sum_in = fwd_outs[0] if len(fwd_outs) == 1 else fwd_outs[1]
    da, db, dw = grad_map[0], grad_map[1], grad_map[2]
    dw_f32 = ctx.get_scratch(node.id, "dw_f32")
    drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
    rows = numel(sum_in.shape[:-1])
    D = sum_in.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    fid = node.attrs.get("rmsnorm_fwd_out_id", fwd_out_ids[0] if fwd_out_ids else -1)
    ir_t = ctx.aux.get((int(fid), "inv_rms")) if int(fid) >= 0 else None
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


def launch_layernorm_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    x = ins[0]
    w = ins[1] if len(ins) >= 2 else None
    b = ins[2] if len(ins) >= 3 else None
    y = outs[0]
    rows = numel(x.shape[:-1])
    D = x.shape[-1]
    eps = float(node.attrs.get("eps", 1e-5))
    out_id = node.outputs[0].id
    mean_t = ctx.aux.get((out_id, "ln_mean"))
    rstd_t = ctx.aux.get((out_id, "ln_rstd"))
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
    mean_t = ctx.aux.get((fid, "ln_mean")) if fid >= 0 else None
    rstd_t = ctx.aux.get((fid, "ln_rstd")) if fid >= 0 else None

    dw_f32 = ctx.get_scratch(node.id, "dw_f32") if dw is not None else None
    db_f32 = ctx.get_scratch(node.id, "db_f32") if db is not None else None
    if dw_f32 is not None:
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
    if db_f32 is not None:
        drv.memset_async(db_f32.ptr, 0, db_f32.nbytes, stream)

    tpb = _rmsnorm_tpb(D)
    grid_x = min(rows, SM121A_NUM_SMS * (3 if tpb == 256 else (6 if tpb == 128 else 8)))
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
    if dw is not None and dw_f32 is not None:
        if dw.dtype == "bf16":
            ctx.cast_f32_to_bf16(dw_f32, dw, stream)
        else:
            drv.memcpy_d2d_async(dw.ptr, dw_f32.ptr, dw.nbytes, stream)
    if db is not None and db_f32 is not None:
        if db.dtype == "bf16":
            ctx.cast_f32_to_bf16(db_f32, db, stream)
        else:
            drv.memcpy_d2d_async(db.ptr, db_f32.ptr, db.nbytes, stream)
