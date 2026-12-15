"""Zero-allocation SM121A launchers for CausalConv1d+SiLU and RMSNormGated (Fwd & Bwd)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts, extract_kw_tensors
from modeltape.ops.linear_attn.config import (
    CU_CONV_BWD,
    CU_CONV_FWD,
    CU_RMSNORM,
    SM121A_NUM_SMS,
    rmsnorm_lanes_per_row,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def launch_causal_conv1d_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    pos, kws = extract_kw_tensors(node, ins)
    x, w = pos[0], pos[1]
    b = pos[2] if len(pos) > 2 else kws.get("bias")
    cu = kws.get("cu_seqlens")
    dids = kws.get("doc_ids")
    T = numel(x.shape[:-1])
    C = x.shape[-1]
    w_is_kc = 1 if (len(w.shape) == 2 and w.shape[1] == C and w.shape[0] != C) else 0
    K = w.shape[0] if w_is_kc else w.shape[-1]
    apply_silu = 1 if (node.op == OpKind.CAUSAL_CONV1D_SILU or bool(node.attrs.get("apply_silu", False))) else 0
    n_docs = (cu.shape[0] - 1) if cu is not None else 0
    cu_is_i64 = 1 if (cu is not None and cu.dtype == "i64") else 0

    if K == 4:
        tpb = 128
        grid_y = cdiv(cdiv(C, 16), tpb)
        target_tx = max(1, min(T, (SM121A_NUM_SMS * 8) // max(1, grid_y)))
        T_chunk = cdiv(T, target_tx)
        grid_x = cdiv(T, T_chunk)
        fn = ctx.get_csrc_fn(CU_CONV_FWD, "mt_causal_conv1d_fwd_k4")
        drv.launch(
            fn, (grid_x, grid_y, 1), (tpb, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(w.ptr),
                c_ptr(b.ptr if b is not None else 0),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(dids.ptr if dids is not None else 0),
                c_ptr(outs[0].ptr),
                c_i32(T), c_i32(C), c_i32(apply_silu),
                c_i32(n_docs), c_i32(cu_is_i64), c_i32(w_is_kc), c_i32(T_chunk),
            ],
            stream,
        )
    else:
        tpb = 256 if C >= 2048 else 128
        fn = ctx.get_csrc_fn(CU_CONV_FWD, "mt_causal_conv1d_fwd")
        drv.launch(
            fn, (T, 1, 1), (tpb, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(w.ptr),
                c_ptr(b.ptr if b is not None else 0),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(dids.ptr if dids is not None else 0),
                c_ptr(outs[0].ptr),
                c_i32(T), c_i32(C), c_i32(K), c_i32(apply_silu),
                c_i32(n_docs), c_i32(cu_is_i64), c_i32(w_is_kc),
            ],
            stream,
        )


def launch_causal_conv1d_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
    pos, kws = extract_kw_tensors(node, fwd_ins)
    x, w = pos[0], pos[1]
    b = pos[2] if len(pos) > 2 else kws.get("bias")
    cu = kws.get("cu_seqlens")
    dids = kws.get("doc_ids")
    T = numel(x.shape[:-1])
    C = x.shape[-1]
    w_is_kc = 1 if (len(w.shape) == 2 and w.shape[1] == C and w.shape[0] != C) else 0
    K = w.shape[0] if w_is_kc else w.shape[-1]
    apply_silu = 1 if (node.op == OpKind.BWD_CAUSAL_CONV1D_SILU or bool(node.attrs.get("apply_silu", False))) else 0
    n_docs = (cu.shape[0] - 1) if cu is not None else 0
    cu_is_i64 = 1 if (cu is not None and cu.dtype == "i64") else 0

    dx = grad_map[0]
    dw = grad_map[1]
    dw_f32 = dw if dw.dtype == "f32" else ctx.get_scratch(node.id, "dw_f32")
    drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)

    db_f32 = None
    db_out = None
    if b is not None:
        b_idx = 2 if len(pos) > 2 else len(pos) + list(node.attrs.get("_kw_tensors", ())).index("bias")
        db_out = grad_map.get(b_idx)
        if db_out is not None:
            db_f32 = db_out if db_out.dtype == "f32" else ctx.get_scratch(node.id, "db_f32")
            drv.memset_async(db_f32.ptr, 0, db_f32.nbytes, stream)

    tpb = 256
    grid_y = cdiv(cdiv(C, 4), tpb)
    target_tx = max(1, min(T, (SM121A_NUM_SMS * 6) // max(1, grid_y)))
    T_chunk = cdiv(T, target_tx)
    grid_x = cdiv(T, T_chunk)

    if K == 4:
        fn = ctx.get_csrc_fn(CU_CONV_BWD, "mt_causal_conv1d_bwd_k4")
        drv.launch(
            fn, (grid_x, grid_y, 1), (tpb, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(w.ptr),
                c_ptr(b.ptr if b is not None else 0),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(dids.ptr if dids is not None else 0),
                c_ptr(dx.ptr), c_ptr(dw_f32.ptr),
                c_ptr(db_f32.ptr if db_f32 is not None else 0),
                c_i32(T), c_i32(C), c_i32(apply_silu),
                c_i32(n_docs), c_i32(cu_is_i64), c_i32(w_is_kc), c_i32(T_chunk),
            ],
            stream,
        )
    else:
        fn = ctx.get_csrc_fn(CU_CONV_BWD, "mt_causal_conv1d_bwd")
        drv.launch(
            fn, (grid_x, grid_y, 1), (tpb, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(w.ptr),
                c_ptr(b.ptr if b is not None else 0),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(dids.ptr if dids is not None else 0),
                c_ptr(dx.ptr), c_ptr(dw_f32.ptr),
                c_ptr(db_f32.ptr if db_f32 is not None else 0),
                c_i32(T), c_i32(C), c_i32(K), c_i32(apply_silu),
                c_i32(n_docs), c_i32(cu_is_i64), c_i32(w_is_kc), c_i32(T_chunk),
            ],
            stream,
        )

    if dw.dtype != "f32":
        ctx.cast_f32_to_bf16(dw_f32, dw, stream)
    if db_f32 is not None and db_out is not None and db_out.dtype != "f32":
        ctx.cast_f32_to_bf16(db_f32, db_out, stream)


def launch_rmsnorm_gated_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    x, z, w = ins[0], ins[1], ins[2]
    rows = numel(x.shape[:-1])
    D = x.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    lpr = rmsnorm_lanes_per_row(D)
    rows_per_cta = (256 // lpr) if ((D & 15) == 0 and D <= 512) else 8
    inv_rms = ctx.aux.get((node.outputs[0].id, "inv_rms"))
    fn = ctx.get_csrc_fn(CU_RMSNORM, "mt_rmsnorm_gated_fwd")
    ctx.drv.launch(
        fn, (cdiv(rows, rows_per_cta), 1, 1), (256, 1, 1),
        [
            c_ptr(x.ptr), c_ptr(z.ptr), c_ptr(w.ptr), c_ptr(outs[0].ptr),
            c_ptr(inv_rms.ptr if inv_rms is not None else 0),
            c_i64(rows), c_i32(D), c_f32(eps), c_i32(lpr),
        ],
        stream,
    )


def launch_rmsnorm_gated_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    x, z, w = fwd_ins[0], fwd_ins[1], fwd_ins[2]
    dx, dz, dw = grad_map[0], grad_map[1], grad_map[2]
    dw_f32 = dw if dw.dtype == "f32" else ctx.get_scratch(node.id, "dw_f32")
    drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
    rows = numel(x.shape[:-1])
    D = x.shape[-1]
    eps = float(node.attrs.get("eps", 1e-6))
    lpr = rmsnorm_lanes_per_row(D)
    inv_rms = ctx.aux.get((fwd_out_ids[0], "inv_rms"))
    n_ctas = min(rows, SM121A_NUM_SMS * 4)
    rows_per_cta = cdiv(rows, max(1, n_ctas))
    grid_x = cdiv(rows, rows_per_cta)
    smem_bytes = (D * 4) if D <= 24576 else 0
    fn = ctx.get_csrc_fn(CU_RMSNORM, "mt_rmsnorm_gated_bwd")
    drv.launch(
        fn, (grid_x, 1, 1), (256, 1, 1),
        [
            c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(z.ptr), c_ptr(w.ptr),
            c_ptr(inv_rms.ptr if inv_rms is not None else 0),
            c_ptr(dx.ptr), c_ptr(dz.ptr), c_ptr(dw_f32.ptr),
            c_i64(rows), c_i32(D), c_f32(eps), c_i64(rows_per_cta), c_i32(lpr),
        ],
        stream,
        smem_bytes=smem_bytes,
    )
    if dw.dtype != "f32":
        ctx.cast_f32_to_bf16(dw_f32, dw, stream)
