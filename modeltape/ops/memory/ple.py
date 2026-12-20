"""Prepare & launch handlers for PLE (Gemma 4 Per-Layer Embeddings)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.ops.memory._common import MEM_HMMA_CU, cast_f32_to_bf16_vec
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

PLE_CU = "memory/ple.cu"
_EMBED_SLICE_SRC = "core/embed_slice.cu"


def prepare_ple(ctx: ExecContext, node: Node) -> None:
    if node.op == OpKind.PLE:
        x, _, w_ple = node.inputs[0], node.inputs[1], node.inputs[2]
        T = x.shape[0]
        D_ple = w_ple.shape[1]
        ctx.alloc_aux(node.outputs[0].id, "ple_g", (T, D_ple), "bf16")
        ctx.alloc_aux(node.outputs[0].id, "ple_h", (T, D_ple), "bf16")
        ctx.get_csrc_fn(PLE_CU, "mt_ple_gate_gemm_fwd")
        ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_nt_res")
        return

    n_dy = int(node.attrs["n_out_grads"])
    x, _, w_ple, _, _ = node.inputs[n_dy : n_dy + 5]
    T = x.shape[0]
    V, D_ple = w_ple.shape
    ctx.alloc_scratch(node.id, "dh", (T, D_ple), "bf16")
    ctx.alloc_scratch(node.id, "dg", (T, D_ple), "bf16")
    diff_indices = [int(k) for k in node.attrs.get("diff_indices", ())]
    dw_ple_dt = node.outputs[diff_indices.index(2)].dtype if (2 in diff_indices and diff_indices.index(2) < len(node.outputs)) else "bf16"
    if T < V and dw_ple_dt == "bf16":
        # Compact unique-token FP32 scratch: [T, D_ple] instead of full [V, D_ple] (saves ~266 MB/layer at V=262K!)
        ctx.alloc_scratch(node.id, "ple_v2u", (V,), "i32")
        ctx.alloc_scratch(node.id, "ple_u2v", (max(1, T),), "i32")
        ctx.alloc_scratch(node.id, "ple_slot_of_t", (max(1, T),), "i32")
        ctx.alloc_scratch(node.id, "ple_n_uniq", (1,), "i32")
        ctx.alloc_scratch(node.id, "dw_uniq_f32", (max(1, T), D_ple), "f32")
        ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_zero_prev_rows_bf16")
        ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_claim_tokens")
        ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_resolve_and_zero")
        ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_commit_bf16")
    else:
        ctx.alloc_scratch(node.id, "dw_ple_f32", (V, D_ple), "f32")
    ctx.alloc_scratch(node.id, "g_fb", (T, D_ple), "bf16")
    ctx.alloc_scratch(node.id, "h_fb", (T, D_ple), "bf16")
    ctx.get_csrc_fn(PLE_CU, "mt_ple_gate_gemm_fwd")
    ctx.get_csrc_fn(PLE_CU, "mt_ple_bwd_gate_scatter")
    ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_nn_res")
    ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_tn")
    ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_cast_f32_to_bf16_vec")


def launch_ple(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    if node.op == OpKind.PLE:
        x, tokens, w_ple, w_gate, w_proj = ins[0], ins[1], ins[2], ins[3], ins[4]
        T, D = x.shape
        V, D_ple = w_ple.shape
        g_t = ctx.get_aux(node.outputs[0].id, "ple_g")
        h_t = ctx.get_aux(node.outputs[0].id, "ple_h")

        fn1 = ctx.get_csrc_fn(PLE_CU, "mt_ple_gate_gemm_fwd")
        drv.launch(
            fn1,
            (cdiv(D_ple, 64), cdiv(T, 128), 1),
            (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(w_gate.ptr), c_ptr(tokens.ptr), c_ptr(w_ple.ptr),
                c_ptr(g_t.ptr), c_ptr(h_t.ptr),
                c_i32(T), c_i32(D_ple), c_i32(D), c_i32(V),
            ],
            stream,
        )
        fn2 = ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_nt_res")
        drv.launch(
            fn2,
            (cdiv(D, 64), cdiv(T, 128), 1),
            (256, 1, 1),
            [
                c_ptr(h_t.ptr), c_ptr(w_proj.ptr), c_ptr(x.ptr), c_ptr(outs[0].ptr),
                c_i32(T), c_i32(D), c_i32(D_ple),
            ],
            stream,
        )
        return

    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    x, tokens, w_ple, w_gate, w_proj = fwd_ins[0], fwd_ins[1], fwd_ins[2], fwd_ins[3], fwd_ins[4]
    T, D = x.shape
    V, D_ple = w_ple.shape

    g_t = ctx.aux.get((fwd_out_ids[0], "ple_g")) if fwd_out_ids else None
    h_t = ctx.aux.get((fwd_out_ids[0], "ple_h")) if fwd_out_ids else None
    if g_t is None or h_t is None:
        g_t = ctx.get_scratch(node.id, "g_fb")
        h_t = ctx.get_scratch(node.id, "h_fb")
        fn_re = ctx.get_csrc_fn(PLE_CU, "mt_ple_gate_gemm_fwd")
        drv.launch(
            fn_re,
            (cdiv(D_ple, 64), cdiv(T, 128), 1),
            (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(w_gate.ptr), c_ptr(tokens.ptr), c_ptr(w_ple.ptr),
                c_ptr(g_t.ptr), c_ptr(h_t.ptr),
                c_i32(T), c_i32(D_ple), c_i32(D), c_i32(V),
            ],
            stream,
        )

    dh = ctx.get_scratch(node.id, "dh")
    dg = ctx.get_scratch(node.id, "dg")
    dw_ple_out = grad_map[2]
    use_compact = T < V and (node.id, "dw_uniq_f32") in ctx.scratch and dw_ple_out.dtype == "bf16"

    fn_nn = ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_nn_res")
    fn_tn = ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_tn")
    fn_sc = ctx.get_csrc_fn(PLE_CU, "mt_ple_bwd_gate_scatter")

    drv.launch(
        fn_nn,
        (cdiv(D_ple, 64), cdiv(T, 128), 1),
        (256, 1, 1),
        [c_ptr(dys[0].ptr), c_ptr(w_proj.ptr), c_ptr(0), c_ptr(dh.ptr), c_i32(T), c_i32(D_ple), c_i32(D)],
        stream,
    )
    drv.launch(
        fn_tn,
        (cdiv(D_ple, 64), cdiv(D, 128), 1),
        (256, 1, 1),
        [c_ptr(dys[0].ptr), c_ptr(h_t.ptr), c_ptr(grad_map[4].ptr), c_i32(D), c_i32(D_ple), c_i32(T)],
        stream,
    )
    if use_compact:
        v2u = ctx.get_scratch(node.id, "ple_v2u")
        u2v = ctx.get_scratch(node.id, "ple_u2v")
        slot_of_t = ctx.get_scratch(node.id, "ple_slot_of_t")
        n_uniq = ctx.get_scratch(node.id, "ple_n_uniq")
        dw_uniq = ctx.get_scratch(node.id, "dw_uniq_f32")

        if bool(node.attrs.get("_sparse_zero_dw", False)):
            fn_zprev = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_zero_prev_rows_bf16")
            drv.launch(
                fn_zprev, (max(1, T), 1, 1), (256, 1, 1),
                [c_ptr(dw_ple_out.ptr), c_ptr(u2v.ptr), c_ptr(n_uniq.ptr), c_i64(T), c_i32(D_ple), c_i32(V)],
                stream,
            )
        else:
            drv.memset_async(dw_ple_out.ptr, 0, dw_ple_out.nbytes, stream)
        drv.memset_async(v2u.ptr, 0xFF, v2u.nbytes, stream)
        drv.memset_async(n_uniq.ptr, 0, n_uniq.nbytes, stream)

        fn_claim = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_claim_tokens")
        fn_res = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_resolve_and_zero")
        fn_commit = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_commit_bf16")
        drv.launch(
            fn_claim, (cdiv(T, 256), 1, 1), (256, 1, 1),
            [c_ptr(tokens.ptr), c_ptr(v2u.ptr), c_ptr(u2v.ptr), c_ptr(n_uniq.ptr), c_i64(T), c_i32(V)],
            stream,
        )
        drv.launch(
            fn_res, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(tokens.ptr), c_ptr(v2u.ptr), c_ptr(n_uniq.ptr), c_ptr(slot_of_t.ptr),
                c_ptr(dw_uniq.ptr), c_i64(T), c_i32(D_ple), c_i32(V),
            ],
            stream,
        )
        drv.launch(
            fn_sc,
            (T, 1, 1),
            (32, 1, 1),
            [
                c_ptr(dh.ptr), c_ptr(g_t.ptr), c_ptr(tokens.ptr), c_ptr(w_ple.ptr),
                c_ptr(dg.ptr), c_ptr(dw_uniq.ptr), c_ptr(slot_of_t.ptr),
                c_i32(T), c_i32(D_ple), c_i32(V),
            ],
            stream,
        )
        drv.launch(
            fn_commit, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(u2v.ptr), c_ptr(n_uniq.ptr), c_ptr(dw_uniq.ptr), c_ptr(dw_ple_out.ptr),
                c_i64(T), c_i32(D_ple), c_i32(0),
            ],
            stream,
        )
    else:
        dw_ple_f32 = ctx.get_scratch(node.id, "dw_ple_f32")
        drv.memset_async(dw_ple_f32.ptr, 0, dw_ple_f32.nbytes, stream)
        drv.launch(
            fn_sc,
            (T, 1, 1),
            (32, 1, 1),
            [
                c_ptr(dh.ptr), c_ptr(g_t.ptr), c_ptr(tokens.ptr), c_ptr(w_ple.ptr),
                c_ptr(dg.ptr), c_ptr(dw_ple_f32.ptr), c_ptr(0),
                c_i32(T), c_i32(D_ple), c_i32(V),
            ],
            stream,
        )
        cast_f32_to_bf16_vec(ctx, dw_ple_f32, dw_ple_out, stream)

    drv.launch(
        fn_tn,
        (cdiv(D, 64), cdiv(D_ple, 128), 1),
        (256, 1, 1),
        [c_ptr(dg.ptr), c_ptr(x.ptr), c_ptr(grad_map[3].ptr), c_i32(D_ple), c_i32(D), c_i32(T)],
        stream,
    )
    drv.launch(
        fn_nn,
        (cdiv(D, 64), cdiv(T, 128), 1),
        (256, 1, 1),
        [c_ptr(dg.ptr), c_ptr(w_gate.ptr), c_ptr(dys[0].ptr), c_ptr(grad_map[0].ptr), c_i32(T), c_i32(D), c_i32(D_ple)],
        stream,
    )
