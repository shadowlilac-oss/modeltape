"""DSA Sparse Indexer KL distillation forward and backward launchers."""

from __future__ import annotations

import ctypes
import math

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    CU_ATTN_META,
    CU_IDX_KL_DENSE,
    CU_IDX_KL_SPARSE,
    parse_kl_inputs,
    resolve_idx_act,
)


def launch_sparse_index_kl(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    has_indices, q_i, k_i, w_i, idx, p_t, kws = parse_kl_inputs(node, ins)
    T, H_I, D_I = q_i.shape
    N_k = k_i.shape[0]
    act_mode = resolve_idx_act(node)
    score_scale = float(node.attrs.get("score_scale", node.attrs.get("scale", 1.0)))
    inv_T = 1.0 / float(max(1, T))
    out_id = node.outputs[0].id
    drv.memset_async(outs[0].ptr, 0, outs[0].nbytes, stream)

    if has_indices:
        K_sp = idx.shape[-1]
        g_I = ctx.get_aux(out_id, "g_I")
        d_pad = cdiv(D_I, 16) * 16
        s_str = d_pad + 8
        h_tile_pad = cdiv(min(H_I, 64), 16) * 16
        smem = h_tile_pad * s_str * 2 + 32 * s_str * 2 + cdiv(H_I, 4) * 16 + K_sp * 4
        fn = ctx.get_csrc_fn(CU_IDX_KL_SPARSE, "dsa_sparse_kl_fwd_kernel")
        drv.launch(
            fn, (T, 1, 1), (128, 1, 1),
            [
                c_ptr(q_i.ptr), c_ptr(k_i.ptr), c_ptr(w_i.ptr if w_i is not None else 0),
                c_ptr(idx.ptr), c_ptr(p_t.ptr),
                c_ptr(0), c_ptr(g_I.ptr), c_ptr(0), c_ptr(outs[0].ptr),
                c_i32(T), c_i32(H_I), c_i32(D_I), c_i32(N_k), c_i32(K_sp),
                c_f32(inv_T), c_f32(score_scale), c_i32(act_mode),
            ],
            stream, smem_bytes=smem,
        )
        return

    q_main = kws["q_main"]
    k_main = kws["k_main"]
    cu = kws.get("cu_seqlens")
    _, H_q, D_k = q_main.shape
    _, H_k, _ = k_main.shape
    causal = 1 if bool(node.attrs.get("causal", True)) else 0
    window_size = int(node.attrs.get("window", node.attrs.get("window_size", 0)) or 0)
    sm_scale = float(node.attrs.get("sm_scale", 1.0 / math.sqrt(D_k)))
    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
    doc_start_ptr, doc_end_ptr = 0, 0
    if cu is not None:
        n_docs = cu.shape[0] - 1
        ds_buf, de_buf = ctx.get_aux(out_id, "doc_start"), ctx.get_aux(out_id, "doc_end")
        fn_doc = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_doc_bounds_kernel")
        drv.launch(
            fn_doc, (cdiv(T, 256), 1, 1), (256, 1, 1),
            [c_ptr(cu.ptr), c_ptr(ds_buf.ptr), c_ptr(de_buf.ptr), c_i32(T), c_i32(n_docs)],
            stream,
        )
        doc_start_ptr, doc_end_ptr = ds_buf.ptr, de_buf.ptr
    aux_z = ctx.get_aux(out_id, "aux_z")
    aux_lse_I = ctx.get_aux(out_id, "aux_lse_I")
    d_max = max(cdiv(D_I, 16) * 16, cdiv(D_k, 16) * 16)
    smem = (16 + 32) * (d_max + 8) * 2
    fn = ctx.get_csrc_fn(CU_IDX_KL_DENSE, "mt_dsa_dense_kl_fwd_kernel")
    drv.launch(
        fn, (T, 1, 1), (128, 1, 1),
        [
            c_ptr(q_i.ptr), c_ptr(k_i.ptr), c_ptr(w_i.ptr if w_i is not None else 0),
            c_ptr(q_main.ptr), c_ptr(k_main.ptr), c_ptr(p_t.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(aux_z.ptr), c_ptr(aux_lse_I.ptr), c_ptr(outs[0].ptr),
            c_i32(T), c_i32(H_I), c_i32(D_I), c_i32(H_q), c_i32(H_k), c_i32(D_k),
            c_i32(causal), c_i32(window_size), c_f32(sm_scale), c_f32(softcap),
            c_f32(inv_T), c_f32(score_scale), c_i32(act_mode),
        ],
        stream, smem_bytes=smem,
    )


def launch_bwd_sparse_index_kl(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    has_indices, q_i, k_i, w_i, idx, p_t, kws = parse_kl_inputs(node, fwd_ins)
    T, H_I, D_I = q_i.shape
    N_k = k_i.shape[0]
    act_mode = resolve_idx_act(node)
    fwd_oid = fwd_out_ids[0]
    dq_out = grad_map.get(0)
    dk_out = grad_map.get(1)
    dw_out = grad_map.get(2) if (w_i is not None) else None
    dk_f32 = ctx.get_scratch(node.id, "dk_f32")
    if dk_out is not None:
        drv.memset_async(dk_f32.ptr, 0, dk_f32.nbytes, stream)

    if has_indices:
        K_sp = idx.shape[-1]
        g_I = ctx.get_aux(fwd_oid, "g_I")
        d_pad = cdiv(D_I, 16) * 16
        smem = (16 + 32) * (d_pad + 8) * 2
        fn = ctx.get_csrc_fn(CU_IDX_KL_SPARSE, "dsa_sparse_kl_bwd_kernel")
        drv.launch(
            fn, (T, 1, 1), (128, 1, 1),
            [
                c_ptr(q_i.ptr), c_ptr(k_i.ptr), c_ptr(w_i.ptr if w_i is not None else 0),
                c_ptr(idx.ptr), c_ptr(g_I.ptr), c_ptr(dys[0].ptr),
                c_ptr(dq_out.ptr if dq_out is not None else 0),
                c_ptr(dk_f32.ptr if dk_out is not None else 0),
                c_ptr(dw_out.ptr if dw_out is not None else 0),
                c_i32(T), c_i32(H_I), c_i32(D_I), c_i32(N_k), c_i32(K_sp), c_i32(act_mode),
            ],
            stream, smem_bytes=smem,
        )
        if dk_out is not None:
            ctx.cast_f32_to_bf16(dk_f32, dk_out, stream)
        return

    q_main = kws["q_main"]
    k_main = kws["k_main"]
    cu = kws.get("cu_seqlens")
    _, H_q, D_k = q_main.shape
    _, H_k, _ = k_main.shape
    causal = 1 if bool(node.attrs.get("causal", True)) else 0
    window_size = int(node.attrs.get("window", node.attrs.get("window_size", 0)) or 0)
    sm_scale = float(node.attrs.get("sm_scale", 1.0 / math.sqrt(D_k)))
    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
    score_scale = float(node.attrs.get("score_scale", node.attrs.get("scale", 1.0)))
    inv_T = 1.0 / float(max(1, T))
    doc_start_ptr = ctx.get_aux(fwd_oid, "doc_start").ptr if cu is not None else 0
    doc_end_ptr = ctx.get_aux(fwd_oid, "doc_end").ptr if cu is not None else 0
    aux_z = ctx.get_aux(fwd_oid, "aux_z")
    aux_lse_I = ctx.get_aux(fwd_oid, "aux_lse_I")
    dq_f32 = ctx.get_scratch(node.id, "dq_f32")
    dw_f32 = ctx.get_scratch(node.id, "dw_f32") if (w_i is not None) else None
    if dq_out is not None:
        drv.memset_async(dq_f32.ptr, 0, dq_f32.nbytes, stream)
    if dw_out is not None and dw_f32 is not None:
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
    d_max = max(cdiv(D_I, 16) * 16, cdiv(D_k, 16) * 16)
    smem = (16 + 32) * (d_max + 8) * 2
    fn = ctx.get_csrc_fn(CU_IDX_KL_DENSE, "mt_dsa_dense_kl_bwd_kernel")
    drv.launch(
        fn, (T, 1, 1), (128, 1, 1),
        [
            c_ptr(q_i.ptr), c_ptr(k_i.ptr), c_ptr(w_i.ptr if w_i is not None else 0),
            c_ptr(q_main.ptr), c_ptr(k_main.ptr), c_ptr(p_t.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(aux_z.ptr), c_ptr(aux_lse_I.ptr), c_ptr(dys[0].ptr),
            c_ptr(dq_f32.ptr if dq_out is not None else 0),
            c_ptr(dk_f32.ptr if dk_out is not None else 0),
            c_ptr(dw_f32.ptr if (dw_out is not None and dw_f32 is not None) else 0),
            c_i32(T), c_i32(H_I), c_i32(D_I), c_i32(H_q), c_i32(H_k), c_i32(D_k),
            c_i32(causal), c_i32(window_size), c_f32(sm_scale), c_f32(softcap),
            c_f32(inv_T), c_f32(score_scale), c_i32(act_mode),
        ],
        stream, smem_bytes=smem,
    )
    if dq_out is not None:
        ctx.cast_f32_to_bf16(dq_f32, dq_out, stream)
    if dk_out is not None:
        ctx.cast_f32_to_bf16(dk_f32, dk_out, stream)
    if dw_out is not None and dw_f32 is not None:
        ctx.cast_f32_to_bf16(dw_f32, dw_out, stream)
