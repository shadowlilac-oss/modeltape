"""Standalone SM121A moe_aux_loss(logits, topk_idx, ...) prepare & forward/backward launchers."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts, extract_kw_tensors
from modeltape.ops.moe.weights import _parse_aux_mode, _parse_routing_mode
from modeltape.runtime.cuda_driver import c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

_AUX_SRC = "moe/routing/aux_loss.cu"
_PLAN_SRC = "moe/routing/plan_scatter.cu"


def prepare_moe_aux_loss_fwd(ctx: ExecContext, node: Node) -> None:
    pos_vals, kw_vals = extract_kw_tensors(node, list(node.inputs))
    logits = pos_vals[0]
    cu_val = kw_vals.get("cu_seqlens")
    T, E = logits.shape
    aux_mode = _parse_aux_mode(node.attrs)
    oid = node.outputs[0].id

    ctx.alloc_aux(oid, "probs", (T, E), "f32")
    ctx.alloc_aux(oid, "router_lse", (T,), "f32")
    has_seq = (
        aux_mode == "seq"
        and cu_val is not None
        and len(cu_val.shape) >= 1
        and cu_val.shape[0] >= 2
    )
    if has_seq:
        max_docs = cu_val.shape[0] - 1
        ctx.alloc_aux(oid, "aux_doc_len", (max_docs + 1,), "i32")
        ctx.alloc_aux(oid, "aux_tok_doc", (T,), "i32")
        ctx.alloc_aux(oid, "aux_doc_f", (max_docs, E), "f32")
    else:
        ctx.alloc_scratch(node.id, "expert_counts", (E,), "i32")
        ctx.alloc_aux(oid, "aux_f_e", (E,), "f32")


def launch_moe_aux_loss_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    pos_ins, kw_ins = extract_kw_tensors(node, ins)
    logits, topk_idx = pos_ins[0], pos_ins[1]
    cu_seqlens = kw_ins.get("cu_seqlens")
    lb_out, rz_out = outs[0], outs[1]

    T, E = logits.shape
    K = topk_idx.shape[1]
    TK = T * K
    routing_mode = _parse_routing_mode(node.attrs)
    aux_mode = _parse_aux_mode(node.attrs)
    has_seq = (aux_mode == "seq") and (cu_seqlens is not None) and (cu_seqlens.numel >= 2)
    oid = node.outputs[0].id

    probs = ctx.get_aux(oid, "probs")
    lse = ctx.get_aux(oid, "router_lse")

    drv.memset_async(lb_out.ptr, 0, lb_out.nbytes, stream)
    drv.memset_async(rz_out.ptr, 0, rz_out.nbytes, stream)

    suffix = "f32" if logits.dtype == "f32" else "bf16"
    fn_pr = ctx.get_csrc_fn(_AUX_SRC, f"mt_moe_aux_probs_rz_fwd_{suffix}")
    drv.launch(
        fn_pr, (cdiv(T, 8), 1, 1), (256, 1, 1),
        [c_ptr(logits.ptr), c_ptr(probs.ptr), c_ptr(lse.ptr), c_ptr(rz_out.ptr), c_i32(T), c_i32(E), c_i32(routing_mode)],
        stream,
    )

    if has_seq and cu_seqlens is not None:
        max_docs = cu_seqlens.numel - 1
        doc_len = ctx.get_aux(oid, "aux_doc_len")
        tok_doc = ctx.get_aux(oid, "aux_tok_doc")
        doc_f = ctx.get_aux(oid, "aux_doc_f")
        drv.memset_async(doc_f.ptr, 0, doc_f.nbytes, stream)
        drv.launch(
            ctx.get_csrc_fn(_AUX_SRC, "mt_moe_aux_seq_init"), (1, 1, 1), (256, 1, 1),
            [c_ptr(cu_seqlens.ptr), c_ptr(doc_len.ptr), c_ptr(tok_doc.ptr), c_i32(T), c_i32(max_docs)],
            stream,
        )
        drv.launch(
            ctx.get_csrc_fn(_AUX_SRC, "mt_moe_aux_seq_accum"), (cdiv(TK, 256), 1, 1), (256, 1, 1),
            [c_ptr(topk_idx.ptr), c_ptr(tok_doc.ptr), c_ptr(doc_f.ptr), c_i32(TK), c_i32(K), c_i32(E)],
            stream,
        )
        drv.launch(
            ctx.get_csrc_fn(_AUX_SRC, "mt_moe_aux_seq_scale"), (cdiv(max_docs * E, 256), 1, 1), (256, 1, 1),
            [c_ptr(doc_f.ptr), c_ptr(doc_len.ptr), c_i32(max_docs), c_i32(E), c_i32(K)],
            stream,
        )
        drv.launch(
            ctx.get_csrc_fn(_AUX_SRC, "mt_moe_aux_lb_reduce"), (cdiv(T, 8), 1, 1), (256, 1, 1),
            [
                c_ptr(probs.ptr), c_ptr(doc_f.ptr), c_ptr(tok_doc.ptr), c_ptr(doc_len.ptr),
                c_ptr(lb_out.ptr), c_i32(T), c_i32(E), c_i32(max_docs), c_i32(routing_mode), c_i32(1),
            ],
            stream,
        )
        return

    expert_counts = ctx.get_scratch(node.id, "expert_counts")
    aux_f_e = ctx.get_aux(oid, "aux_f_e")
    drv.memset_async(expert_counts.ptr, 0, expert_counts.nbytes, stream)
    drv.launch(
        ctx.get_csrc_fn(_PLAN_SRC, "mt_moe_count_experts"), (cdiv(TK, 256), 1, 1), (256, 1, 1),
        [c_ptr(topk_idx.ptr), c_ptr(expert_counts.ptr), c_i32(TK)],
        stream,
    )
    drv.launch(
        ctx.get_csrc_fn(_AUX_SRC, "mt_moe_aux_make_f_e"), (cdiv(E, 256), 1, 1), (256, 1, 1),
        [c_ptr(expert_counts.ptr), c_ptr(aux_f_e.ptr), c_i32(E), c_i32(TK)],
        stream,
    )
    if aux_mode == "global":
        ctx.transport.all_reduce(aux_f_e.ptr, aux_f_e.ptr, E, "f32", stream, op="avg")
    drv.launch(
        ctx.get_csrc_fn(_AUX_SRC, "mt_moe_aux_lb_reduce"), (cdiv(T, 8), 1, 1), (256, 1, 1),
        [
            c_ptr(probs.ptr), c_ptr(aux_f_e.ptr), c_ptr(0), c_ptr(0),
            c_ptr(lb_out.ptr), c_i32(T), c_i32(E), c_i32(0), c_i32(routing_mode), c_i32(0),
        ],
        stream,
    )


def launch_moe_aux_loss_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    pos_ins, kw_ins = extract_kw_tensors(node, fwd_ins)
    d_logits = grad_map.get(0)
    if d_logits is None:
        return
    logits = pos_ins[0]
    cu_seqlens = kw_ins.get("cu_seqlens")
    d_lb = dys[0] if len(dys) >= 1 else None
    d_rz = dys[1] if len(dys) >= 2 else None

    T, E = logits.shape
    routing_mode = _parse_routing_mode(node.attrs)
    aux_mode = _parse_aux_mode(node.attrs)
    has_seq = (aux_mode == "seq") and (cu_seqlens is not None) and (cu_seqlens.numel >= 2)
    oid = fwd_out_ids[0]

    probs = ctx.get_aux(oid, "probs")
    lse = ctx.get_aux(oid, "router_lse")
    f_table_ptr = 0
    tok_doc_ptr = 0
    doc_len_ptr = 0
    max_docs = 0
    if has_seq and cu_seqlens is not None and (oid, "aux_doc_f") in ctx.aux:
        max_docs = cu_seqlens.numel - 1
        f_table_ptr = ctx.get_aux(oid, "aux_doc_f").ptr
        tok_doc_ptr = ctx.get_aux(oid, "aux_tok_doc").ptr
        doc_len_ptr = ctx.get_aux(oid, "aux_doc_len").ptr
    elif (oid, "aux_f_e") in ctx.aux:
        f_table_ptr = ctx.get_aux(oid, "aux_f_e").ptr

    suffix = "f32" if d_logits.dtype == "f32" else "bf16"
    fn = ctx.get_csrc_fn(_AUX_SRC, f"mt_moe_aux_bwd_logits_{suffix}")
    ctx.drv.launch(
        fn, (cdiv(T, 8), 1, 1), (256, 1, 1),
        [
            c_ptr(probs.ptr), c_ptr(lse.ptr), c_ptr(f_table_ptr), c_ptr(tok_doc_ptr), c_ptr(doc_len_ptr),
            c_ptr(d_lb.ptr if d_lb is not None else 0),
            c_ptr(d_rz.ptr if d_rz is not None else 0),
            c_ptr(d_logits.ptr),
            c_i32(T), c_i32(E), c_i32(max_docs), c_i32(routing_mode), c_i32(1 if has_seq else 0),
        ],
        stream,
    )
