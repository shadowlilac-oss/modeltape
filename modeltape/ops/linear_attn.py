"""Thin SM121A launchers for CausalConv1d+SiLU, RMSNormGated, and GDN / KDA / SSD linear attention."""

from __future__ import annotations

import ctypes
import math

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts, extract_kw_tensors
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

_LA_CKPT_C = 16
_LA_MODES = {
    OpKind.GDN: 0, OpKind.BWD_GDN: 0,
    OpKind.KDA: 1, OpKind.BWD_KDA: 1,
    OpKind.SSD: 2, OpKind.BWD_SSD: 2,
}


def prepare_linear_attn(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op in (OpKind.BWD_CONV1D, OpKind.BWD_CAUSAL_CONV1D_SILU):
        n_dy = int(node.attrs["n_out_grads"])
        n_in = int(node.attrs["n_fwd_ins"])
        fwd_ins = node.inputs[n_dy : n_dy + n_in]
        kw_names = node.attrs.get("_kw_tensors", ())
        n_pos = len(fwd_ins) - len(kw_names)
        ctx.alloc_scratch(node.id, "dw_f32", fwd_ins[1].shape, "f32")
        if n_pos > 2 or "bias" in kw_names:
            b_val = fwd_ins[2] if n_pos > 2 else fwd_ins[n_pos + kw_names.index("bias")]
            ctx.alloc_scratch(node.id, "db_f32", b_val.shape, "f32")

    elif op == OpKind.BWD_RMSNORM_GATED:
        n_dy = int(node.attrs["n_out_grads"])
        w_val = node.inputs[n_dy + 2]
        ctx.alloc_scratch(node.id, "dw_f32", w_val.shape, "f32")

    elif op in (OpKind.GDN, OpKind.KDA, OpKind.SSD):
        q, _, v = node.inputs[0], node.inputs[1], node.inputs[2]
        T, _, D_k = q.shape
        _, H_v, D_v = v.shape
        n_chunks = cdiv(T, _LA_CKPT_C)
        ctx.alloc_aux(node.outputs[0].id, "S_ckpt", (n_chunks, H_v, D_k, D_v), "f32")

    elif op in (OpKind.BWD_GDN, OpKind.BWD_KDA, OpKind.BWD_SSD):
        n_dy = int(node.attrs["n_out_grads"])
        q, k, _, g, beta = node.inputs[n_dy : n_dy + 5]
        ctx.alloc_scratch(node.id, "dq_f32", q.shape, "f32")
        ctx.alloc_scratch(node.id, "dk_f32", k.shape, "f32")
        ctx.alloc_scratch(node.id, "dg_f32", g.shape, "f32")
        ctx.alloc_scratch(node.id, "dbeta_f32", beta.shape, "f32")


def launch_linear_attn(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    drv = ctx.drv

    # --- CausalConv1d / CausalConv1d+SiLU ---
    if op in (OpKind.CONV1D, OpKind.CAUSAL_CONV1D_SILU):
        pos, kws = extract_kw_tensors(node, ins)
        x, w = pos[0], pos[1]
        b = pos[2] if len(pos) > 2 else kws.get("bias")
        cu = kws.get("cu_seqlens")
        T, C = x.shape
        K = w.shape[-1]
        apply_silu = 1 if (op == OpKind.CAUSAL_CONV1D_SILU or bool(node.attrs.get("apply_silu", False))) else 0
        n_docs = (cu.shape[0] - 1) if cu is not None else 0
        fn = ctx.get_csrc_fn("linear_attn/conv_norm.cu", "mt_causal_conv1d_fwd")
        drv.launch(
            fn, (cdiv(C, 256), T, 1), (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(w.ptr),
                c_ptr(b.ptr if b is not None else 0),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(outs[0].ptr),
                c_i32(T), c_i32(C), c_i32(K), c_i32(apply_silu), c_i32(n_docs),
            ],
            stream,
        )
        return

    if op in (OpKind.BWD_CONV1D, OpKind.BWD_CAUSAL_CONV1D_SILU):
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        pos, kws = extract_kw_tensors(node, fwd_ins)
        x, w = pos[0], pos[1]
        b = pos[2] if len(pos) > 2 else kws.get("bias")
        cu = kws.get("cu_seqlens")
        T, C = x.shape
        K = w.shape[-1]
        apply_silu = 1 if (op == OpKind.BWD_CAUSAL_CONV1D_SILU or bool(node.attrs.get("apply_silu", False))) else 0
        n_docs = (cu.shape[0] - 1) if cu is not None else 0

        dx = grad_map[0]
        dw = grad_map[1]
        dw_f32 = ctx.get_scratch(node.id, "dw_f32")
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)

        db_f32 = None
        db_out = None
        if b is not None:
            b_idx = 2 if len(pos) > 2 else len(pos) + list(node.attrs.get("_kw_tensors", ())).index("bias")
            db_out = grad_map.get(b_idx)
            if db_out is not None:
                db_f32 = ctx.get_scratch(node.id, "db_f32")
                drv.memset_async(db_f32.ptr, 0, db_f32.nbytes, stream)

        fn = ctx.get_csrc_fn("linear_attn/conv_norm.cu", "mt_causal_conv1d_bwd")
        drv.launch(
            fn, (cdiv(C, 256), T, 1), (256, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(w.ptr),
                c_ptr(b.ptr if b is not None else 0),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(dx.ptr), c_ptr(dw_f32.ptr),
                c_ptr(db_f32.ptr if db_f32 is not None else 0),
                c_i32(T), c_i32(C), c_i32(K), c_i32(apply_silu), c_i32(n_docs),
            ],
            stream,
        )
        ctx.cast_f32_to_bf16(dw_f32, dw, stream)
        if db_f32 is not None and db_out is not None:
            ctx.cast_f32_to_bf16(db_f32, db_out, stream)
        return

    # --- RMSNormGated ---
    if op == OpKind.RMSNORM_GATED:
        x, z, w = ins[0], ins[1], ins[2]
        rows = numel(x.shape[:-1])
        D = x.shape[-1]
        eps = float(node.attrs.get("eps", 1e-6))
        fn = ctx.get_csrc_fn("linear_attn/conv_norm.cu", "mt_rmsnorm_gated_fwd")
        drv.launch(
            fn, (rows, 1, 1), (256, 1, 1),
            [c_ptr(x.ptr), c_ptr(z.ptr), c_ptr(w.ptr), c_ptr(outs[0].ptr), c_i64(rows), c_i32(D), c_f32(eps)],
            stream,
        )
        return

    if op == OpKind.BWD_RMSNORM_GATED:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        x, z, w = fwd_ins[0], fwd_ins[1], fwd_ins[2]
        dx, dz, dw = grad_map[0], grad_map[1], grad_map[2]
        dw_f32 = ctx.get_scratch(node.id, "dw_f32")
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
        rows = numel(x.shape[:-1])
        D = x.shape[-1]
        eps = float(node.attrs.get("eps", 1e-6))
        fn = ctx.get_csrc_fn("linear_attn/conv_norm.cu", "mt_rmsnorm_gated_bwd")
        drv.launch(
            fn, (rows, 1, 1), (256, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(z.ptr), c_ptr(w.ptr),
                c_ptr(dx.ptr), c_ptr(dz.ptr), c_ptr(dw_f32.ptr),
                c_i64(rows), c_i32(D), c_f32(eps),
            ],
            stream,
        )
        ctx.cast_f32_to_bf16(dw_f32, dw, stream)
        return

    # --- Unified Linear Attention: GDN / KDA / SSD ---
    if op in (OpKind.GDN, OpKind.KDA, OpKind.SSD):
        pos, kws = extract_kw_tensors(node, ins)
        q, k, v, g, beta = pos[0], pos[1], pos[2], pos[3], pos[4]
        cu = kws.get("cu_seqlens")
        T, H_k, D_k = q.shape
        _, H_v, D_v = v.shape
        mode = _LA_MODES[op]
        use_l2 = 1 if bool(node.attrs.get("l2norm", node.attrs.get("use_l2norm", mode != 2))) else 0
        scale = float(node.attrs.get("scale", 1.0 / math.sqrt(D_k)))
        n_docs = (cu.shape[0] - 1) if cu is not None else 1

        s_ckpt = ctx.get_aux(node.outputs[0].id, "S_ckpt")
        smem_bytes = (D_k * 32 + 3 * D_k + 4 * 32 + 32) * 4
        fn = ctx.get_csrc_fn("linear_attn/delta_rule.cu", "mt_linear_attn_fwd")
        drv.launch(
            fn, (cdiv(D_v, 32), H_v, n_docs), (128, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr), c_ptr(g.ptr), c_ptr(beta.ptr),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(outs[0].ptr), c_ptr(s_ckpt.ptr),
                c_i32(T), c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
                c_i32(mode), c_i32(use_l2), c_f32(scale), c_i32(n_docs if cu is not None else 0),
            ],
            stream,
            smem_bytes=smem_bytes,
        )
        return

    if op in (OpKind.BWD_GDN, OpKind.BWD_KDA, OpKind.BWD_SSD):
        dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
        pos, kws = extract_kw_tensors(node, fwd_ins)
        q, k, v, g, beta = pos[0], pos[1], pos[2], pos[3], pos[4]
        cu = kws.get("cu_seqlens")
        T, H_k, D_k = q.shape
        _, H_v, D_v = v.shape
        mode = _LA_MODES[op]
        use_l2 = 1 if bool(node.attrs.get("l2norm", node.attrs.get("use_l2norm", mode != 2))) else 0
        scale = float(node.attrs.get("scale", 1.0 / math.sqrt(D_k)))
        n_docs = (cu.shape[0] - 1) if cu is not None else 1

        s_ckpt = ctx.get_aux(fwd_out_ids[0], "S_ckpt")
        dq_f32 = ctx.get_scratch(node.id, "dq_f32")
        dk_f32 = ctx.get_scratch(node.id, "dk_f32")
        dg_f32 = ctx.get_scratch(node.id, "dg_f32")
        dbeta_f32 = ctx.get_scratch(node.id, "dbeta_f32")
        for buf in (dq_f32, dk_f32, dg_f32, dbeta_f32):
            drv.memset_async(buf.ptr, 0, buf.nbytes, stream)

        smem_bytes = (2 * D_k * 32 + 5 * D_k + 4 * 32 + 96) * 4
        fn = ctx.get_csrc_fn("linear_attn/delta_rule.cu", "mt_linear_attn_bwd")
        drv.launch(
            fn, (cdiv(D_v, 32), H_v, n_docs), (128, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr), c_ptr(g.ptr), c_ptr(beta.ptr),
                c_ptr(s_ckpt.ptr),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(dq_f32.ptr), c_ptr(dk_f32.ptr), c_ptr(grad_map[2].ptr),
                c_ptr(dg_f32.ptr), c_ptr(dbeta_f32.ptr),
                c_i32(T), c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
                c_i32(mode), c_i32(use_l2), c_f32(scale), c_i32(n_docs if cu is not None else 0),
            ],
            stream,
            smem_bytes=smem_bytes,
        )
        ctx.cast_f32_to_bf16(dq_f32, grad_map[0], stream)
        ctx.cast_f32_to_bf16(dk_f32, grad_map[1], stream)
        ctx.cast_f32_to_bf16(dg_f32, grad_map[3], stream)
        ctx.cast_f32_to_bf16(dbeta_f32, grad_map[4], stream)
        return

    raise NotImplementedError(f"launch_linear_attn cannot handle {op}")
