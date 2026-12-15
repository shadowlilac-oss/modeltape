"""Thin SM121A launchers for unified Flex-Attention (GQA/MLA/SWA/Softcap/Sink/Sparse/Ragged) and Sparse Indexer."""

from __future__ import annotations

import ctypes
import math

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts, extract_kw_tensors
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor


def prepare_attention(ctx: ExecContext, node: Node) -> None:
    if node.op == OpKind.ATTN:
        q = node.inputs[0]
        T, H_q, _ = q.shape
        ctx.alloc_aux(node.outputs[0].id, "lse", (T, H_q), "f32")
    elif node.op == OpKind.BWD_ATTN:
        n_dy = int(node.attrs["n_out_grads"])
        n_in = int(node.attrs["n_fwd_ins"])
        fwd_ins = node.inputs[n_dy : n_dy + n_in]
        pos, kws = _meta_kw(node, fwd_ins)
        k_val, v_val = pos[1], pos[2]
        ctx.alloc_scratch(node.id, "dk_f32", k_val.shape, "f32")
        ctx.alloc_scratch(node.id, "dv_f32", v_val.shape, "f32")
        if "sink" in kws:
            ctx.alloc_scratch(node.id, "dsink_f32", kws["sink"].shape, "f32")


def _meta_kw(node: Node, vals):
    kw_names = node.attrs.get("_kw_tensors", ())
    n_kw = len(kw_names)
    if n_kw == 0:
        return list(vals), {}
    return list(vals[: len(vals) - n_kw]), dict(zip(kw_names, vals[len(vals) - n_kw :]))


def launch_attention(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv

    if node.op == OpKind.ATTN:
        pos, kws = extract_kw_tensors(node, ins)
        q, k, v = pos[0], pos[1], pos[2]
        sink = kws.get("sink")
        indices = kws.get("indices")
        cu = kws.get("cu_seqlens")

        T, H_q, D_k = q.shape
        _, H_k, D_v = v.shape
        causal = 1 if bool(node.attrs.get("causal", True)) else 0
        window_size = int(node.attrs.get("window", node.attrs.get("window_size", 0)) or 0)
        scale = float(node.attrs.get("scale", 1.0 / math.sqrt(D_k)))
        softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
        k_sparse = indices.shape[-1] if indices is not None else 0
        n_docs = (cu.shape[0] - 1) if cu is not None else 0

        lse = ctx.get_aux(node.outputs[0].id, "lse")
        fn = ctx.get_csrc_fn("attention/attn_flex.cu", "mt_attn_flex_fwd")
        drv.launch(
            fn, (cdiv(T, 4), H_q, 1), (128, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr),
                c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(indices.ptr if indices is not None else 0),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(outs[0].ptr), c_ptr(lse.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                c_i32(k_sparse), c_i32(n_docs),
            ],
            stream,
        )
        return

    if node.op == OpKind.BWD_ATTN:
        dys, fwd_ins, fwd_outs, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
        pos, kws = extract_kw_tensors(node, fwd_ins)
        q, k, v = pos[0], pos[1], pos[2]
        sink = kws.get("sink")
        indices = kws.get("indices")
        cu = kws.get("cu_seqlens")

        T, H_q, D_k = q.shape
        _, H_k, D_v = v.shape
        causal = 1 if bool(node.attrs.get("causal", True)) else 0
        window_size = int(node.attrs.get("window", node.attrs.get("window_size", 0)) or 0)
        scale = float(node.attrs.get("scale", 1.0 / math.sqrt(D_k)))
        softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
        k_sparse = indices.shape[-1] if indices is not None else 0
        n_docs = (cu.shape[0] - 1) if cu is not None else 0

        lse = ctx.get_aux(fwd_out_ids[0], "lse")
        dq = grad_map[0]
        dk_out = grad_map[1]
        dv_out = grad_map[2]

        dk_f32 = ctx.get_scratch(node.id, "dk_f32")
        dv_f32 = ctx.get_scratch(node.id, "dv_f32")
        drv.memset_async(dk_f32.ptr, 0, dk_f32.nbytes, stream)
        drv.memset_async(dv_f32.ptr, 0, dv_f32.nbytes, stream)

        dsink_f32 = None
        dsink_out = None
        if sink is not None:
            kw_names = list(node.attrs.get("_kw_tensors", ()))
            sink_fwd_idx = len(pos) + kw_names.index("sink")
            dsink_out = grad_map.get(sink_fwd_idx)
            if dsink_out is not None:
                dsink_f32 = ctx.get_scratch(node.id, "dsink_f32")
                drv.memset_async(dsink_f32.ptr, 0, dsink_f32.nbytes, stream)

        fn = ctx.get_csrc_fn("attention/attn_flex.cu", "mt_attn_flex_bwd")
        drv.launch(
            fn, (cdiv(T, 4), H_q, 1), (128, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr),
                c_ptr(fwd_outs[0].ptr), c_ptr(lse.ptr),
                c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(indices.ptr if indices is not None else 0),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(dq.ptr), c_ptr(dk_f32.ptr), c_ptr(dv_f32.ptr),
                c_ptr(dsink_f32.ptr if dsink_f32 is not None else 0),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                c_i32(k_sparse), c_i32(n_docs),
            ],
            stream,
        )
        ctx.cast_f32_to_bf16(dk_f32, dk_out, stream)
        ctx.cast_f32_to_bf16(dv_f32, dv_out, stream)
        if dsink_f32 is not None and dsink_out is not None:
            ctx.cast_f32_to_bf16(dsink_f32, dsink_out, stream)
        return

    if node.op == OpKind.SPARSE_INDEX:
        pos, kws = extract_kw_tensors(node, ins)
        q, k = pos[0], pos[1]
        w_head = pos[2] if len(pos) > 2 else kws.get("w_head")
        cu = kws.get("cu_seqlens")

        T = q.shape[0]
        H_q = q.shape[1] if len(q.shape) == 3 else 1
        D_idx = q.shape[-1]
        H_k = k.shape[1] if len(k.shape) == 3 else 1
        top_k = int(node.attrs.get("top_k", outs[0].shape[-1]))
        use_relu = 1 if bool(node.attrs.get("relu", True)) else 0
        n_docs = (cu.shape[0] - 1) if cu is not None else 0

        smem_bytes = (H_q * D_idx + 2 * top_k) * 4
        fn = ctx.get_csrc_fn("indexer/sparse_index.cu", "mt_sparse_index_fwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k.ptr),
                c_ptr(w_head.ptr if w_head is not None else 0),
                c_ptr(cu.ptr if cu is not None else 0),
                c_ptr(outs[0].ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_idx), c_i32(top_k), c_i32(use_relu), c_i32(n_docs),
            ],
            stream,
            smem_bytes=smem_bytes,
        )
        return

    raise NotImplementedError(f"launch_attention cannot handle {node.op}")
