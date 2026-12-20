"""Top-level launch dispatcher (`launch_attention`) for Flex-Attention & Sparse Indexer."""

from __future__ import annotations

import ctypes
import math

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts, extract_kw_tensors
from modeltape.runtime.cuda_driver import c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

from .config import (
    CU_ATTN_META,
    OP_BWD_SPARSE_INDEX_KL,
    OP_SPARSE_INDEX_KL,
    resolve_attn_mode,
)
from .attn.dense_mxfp8_bf16 import (
    launch_bf16_bwd,
    launch_bf16_fwd,
    launch_mxfp8_bwd,
    launch_mxfp8_fwd,
)
from .attn.dense_nvfp4 import launch_nvfp4_bwd, launch_nvfp4_fwd
from .attn.gather import launch_gather_bwd, launch_gather_fwd, use_warp_gather, zero_gather_bwd_accum
from .attn.prepare_attn import get_attn_workspace
from .indexer.dsa_kl import launch_bwd_sparse_index_kl, launch_sparse_index_kl
from .indexer.indexer import launch_sparse_index


def launch_attn_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    pos, kws = extract_kw_tensors(node, ins)
    q, k, v = pos[0], pos[1], pos[2]
    sink = kws.get("sink")
    indices = kws.get("indices")
    cu = kws.get("cu_seqlens")

    T, H_q, D_k = q.shape
    _, H_k, D_v = v.shape
    if H_k <= 0 or H_q % H_k != 0:
        raise ValueError(f"GQA requires H_q ({H_q}) divisible by H_k ({H_k})")
    causal = 1 if bool(node.attrs.get("causal", True)) else 0
    window_size = int(node.attrs.get("window", node.attrs.get("window_size", 0)) or 0)
    scale = float(node.attrs.get("scale", 1.0 / math.sqrt(D_k)))
    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)

    out_id = node.outputs[0].id
    lse = ctx.get_aux(out_id, "lse")
    doc_start_ptr, doc_end_ptr = 0, 0
    if cu is not None:
        n_docs = cu.shape[0] - 1
        ds_buf, de_buf = ctx.get_aux(out_id, "doc_start"), ctx.get_aux(out_id, "doc_end")
        fn_doc = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_doc_bounds_kernel")
        drv.launch(
            fn_doc, (cdiv(T, 256), 1, 1), (256, 1, 1),
            [c_ptr(cu.ptr), c_ptr(ds_buf.ptr), c_ptr(de_buf.ptr), c_i32(T), c_i32(n_docs)],
            stream, pdl=True,
        )
        doc_start_ptr, doc_end_ptr = ds_buf.ptr, de_buf.ptr

    has_indices = indices is not None
    want_pt = bool(node.attrs.get("return_p_teacher", False)) and (len(outs) > 1)
    p_t_ptr = outs[1].ptr if want_pt else 0
    mode = resolve_attn_mode(node, T, D_k, D_v, has_indices)

    if has_indices:
        launch_gather_fwd(
            ctx, node.id, mode, q, k, v, indices, sink, outs, lse, out_id,
            want_pt, p_t_ptr, doc_start_ptr, doc_end_ptr,
            T, H_q, H_k, D_k, D_v, causal, window_size, scale, softcap, stream,
        )
        return

    if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
        launch_nvfp4_fwd(
            ctx, node, mode, q, k, v, sink, outs[0], lse, out_id,
            doc_start_ptr, doc_end_ptr, T, H_q, H_k, D_k, D_v,
            causal, window_size, scale, softcap, stream,
        )
    elif mode == "mxfp8":
        launch_mxfp8_fwd(
            ctx, node, q, k, v, sink, outs[0], lse, out_id,
            doc_start_ptr, doc_end_ptr, T, H_q, H_k, D_k, D_v,
            causal, window_size, scale, softcap, stream,
        )
    else:
        launch_bf16_fwd(
            ctx, q, k, v, sink, outs[0], lse,
            doc_start_ptr, doc_end_ptr, T, H_q, H_k, D_k, D_v,
            causal, window_size, scale, softcap, stream,
        )

    if want_pt:
        drv.memcpy_d2d_async(p_t_ptr, lse.ptr, lse.nbytes, stream)


def launch_attn_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    dys, fwd_ins, fwd_outs, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    pos, kws = extract_kw_tensors(node, fwd_ins)
    q, k, v = pos[0], pos[1], pos[2]
    sink = kws.get("sink")
    indices = kws.get("indices")
    cu = kws.get("cu_seqlens")

    T, H_q, D_k = q.shape
    _, H_k, D_v = v.shape
    if H_k <= 0 or H_q % H_k != 0:
        raise ValueError(f"GQA requires H_q ({H_q}) divisible by H_k ({H_k})")
    causal = 1 if bool(node.attrs.get("causal", True)) else 0
    window_size = int(node.attrs.get("window", node.attrs.get("window_size", 0)) or 0)
    scale = float(node.attrs.get("scale", 1.0 / math.sqrt(D_k)))
    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)

    fwd_oid = fwd_out_ids[0]
    lse = ctx.get_aux(fwd_oid, "lse")
    dq_out, dk_out, dv_out = grad_map[0], grad_map[1], grad_map[2]
    doc_start_ptr = ctx.get_aux(fwd_oid, "doc_start").ptr if cu is not None else 0
    doc_end_ptr = ctx.get_aux(fwd_oid, "doc_end").ptr if cu is not None else 0

    has_indices = indices is not None
    mode = resolve_attn_mode(node, T, D_k, D_v, has_indices)
    can_bf16_tma = (
        (not has_indices) and mode == "bf16"
        and (D_k & 7) == 0 and (D_v & 7) == 0 and D_k > 0 and D_v > 0 and T > 0
        and ((q.ptr | k.ptr | v.ptr | dys[0].ptr | fwd_outs[0].ptr) & 15) == 0
    )
    can_bf16_gs_tc = has_indices and (mode == "bf16") and (not use_warp_gather(mode, H_q, H_k, D_k, D_v))
    fuse_delta = (mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp", "mxfp8")) or can_bf16_tma or can_bf16_gs_tc

    delta = None if fuse_delta else get_attn_workspace(ctx, stream, "delta", (T, H_q), "f32")
    dsink_f32 = None
    dsink_out = None
    if sink is not None:
        kw_names = list(node.attrs.get("_kw_tensors", ()))
        dsink_out = grad_map.get(len(pos) + kw_names.index("sink"))
        if dsink_out is not None:
            dsink_f32 = get_attn_workspace(ctx, stream, "dsink_f32", sink.shape, "f32", zero=True)

    if has_indices:
        zero_gather_bwd_accum(ctx, mode, k, v, dk_out, dv_out, H_q, H_k, D_k, D_v, stream)

    if not fuse_delta:
        assert delta is not None
        fn_delta = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_delta_dsink_kernel")
        drv.launch(
            fn_delta, (cdiv(T, 64), H_q, 1), (256, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(fwd_outs[0].ptr), c_ptr(lse.ptr),
                c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(delta.ptr),
                c_ptr(dsink_f32.ptr if dsink_f32 is not None else 0),
                c_i32(T), c_i32(H_q), c_i32(D_v),
            ],
            stream, pdl=True,
        )

    if has_indices:
        launch_gather_bwd(
            ctx, node, mode, q, k, v, dys[0], indices,
            fwd_outs[0], sink, lse, dsink_f32, delta,
            dq_out, dk_out, dv_out, fwd_oid, doc_start_ptr, doc_end_ptr,
            T, H_q, H_k, D_k, D_v, causal, window_size, scale, softcap, stream,
        )
    elif mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
        launch_nvfp4_bwd(
            ctx, node, mode, q, k, v, dys[0], fwd_outs[0], sink, lse,
            dsink_f32, dq_out, dk_out, dv_out, fwd_oid,
            doc_start_ptr, doc_end_ptr, T, H_q, H_k, D_k, D_v,
            causal, window_size, scale, softcap, stream,
        )
    elif mode == "mxfp8":
        launch_mxfp8_bwd(
            ctx, node, q, k, v, dys[0], fwd_outs[0], sink, lse,
            dsink_f32, dq_out, dk_out, dv_out, fwd_oid,
            doc_start_ptr, doc_end_ptr, T, H_q, H_k, D_k, D_v,
            causal, window_size, scale, softcap, stream,
        )
    else:
        launch_bf16_bwd(
            ctx, q, k, v, dys[0], fwd_outs[0], sink, lse, dsink_f32, delta,
            dq_out, dk_out, dv_out, doc_start_ptr, doc_end_ptr,
            T, H_q, H_k, D_k, D_v, causal, window_size, scale, softcap, stream,
        )

    if dsink_f32 is not None and dsink_out is not None:
        fn_ds = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_cast_dsink_f32_to_bf16_and_zero")
        drv.launch(
            fn_ds, (cdiv(H_q, 128), 1, 1), (128, 1, 1),
            [c_ptr(dsink_f32.ptr), c_ptr(dsink_out.ptr), c_i32(H_q)],
            stream, pdl=True,
        )


def launch_attention(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if node.op == OpKind.ATTN:
        launch_attn_fwd(ctx, node, ins, outs, stream)
        return
    if node.op == OpKind.BWD_ATTN:
        launch_attn_bwd(ctx, node, ins, outs, stream)
        return
    if node.op == OpKind.SPARSE_INDEX:
        launch_sparse_index(ctx, node, ins, outs, stream)
        return
    if OP_SPARSE_INDEX_KL is not None and node.op == OP_SPARSE_INDEX_KL:
        launch_sparse_index_kl(ctx, node, ins, outs, stream)
        return
    if OP_BWD_SPARSE_INDEX_KL is not None and node.op == OP_BWD_SPARSE_INDEX_KL:
        launch_bwd_sparse_index_kl(ctx, node, ins, outs, stream)
        return
    raise NotImplementedError(f"launch_attention cannot handle {node.op}")
