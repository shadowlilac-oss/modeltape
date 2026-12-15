"""Thin SM121A launcher for Top-K Mixture-of-Experts (Router + SwiGLU/GeGLU Experts, Fwd + Exact Bwd)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor


def prepare_moe(ctx: ExecContext, node: Node) -> None:
    if node.op == OpKind.MOE:
        x, w_router = node.inputs[0], node.inputs[1]
        T, D = x.shape
        E = w_router.shape[0]
        K = int(node.attrs.get("top_k", 2))
        oid = node.outputs[0].id
        ctx.alloc_aux(oid, "topk_idx", (T, K), "i32")
        ctx.alloc_aux(oid, "topk_w", (T, K), "f32")
        ctx.alloc_aux(oid, "probs", (T, E), "f32")
        ctx.alloc_scratch(node.id, "out_f32", (T, D), "f32")

    elif node.op == OpKind.BWD_MOE:
        n_dy = int(node.attrs["n_out_grads"])
        x, w_r, w_g, w_u, w_d = node.inputs[n_dy : n_dy + 5]
        T = x.shape[0]
        K = int(node.attrs.get("top_k", 2))
        ctx.alloc_scratch(node.id, "dx_f32", x.shape, "f32")
        ctx.alloc_scratch(node.id, "dwr_f32", w_r.shape, "f32")
        ctx.alloc_scratch(node.id, "dwg_f32", w_g.shape, "f32")
        ctx.alloc_scratch(node.id, "dwu_f32", w_u.shape, "f32")
        ctx.alloc_scratch(node.id, "dwd_f32", w_d.shape, "f32")
        ctx.alloc_scratch(node.id, "d_topk_w", (T, K), "f32")


def launch_moe(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv

    if node.op == OpKind.MOE:
        x, w_router, w_gate, w_up, w_down = ins[0], ins[1], ins[2], ins[3], ins[4]
        T, D = x.shape
        E = w_router.shape[0]
        H_e = w_gate.shape[1]
        K = int(node.attrs.get("top_k", 2))
        norm_topk = 1 if bool(node.attrs.get("norm_topk", True)) else 0
        is_gelu = 1 if str(node.attrs.get("act", "swiglu")).lower() == "geglu" else 0

        oid = node.outputs[0].id
        topk_idx = ctx.get_aux(oid, "topk_idx")
        topk_w = ctx.get_aux(oid, "topk_w")
        probs = ctx.get_aux(oid, "probs")
        out_f32 = ctx.get_scratch(node.id, "out_f32")
        drv.memset_async(out_f32.ptr, 0, out_f32.nbytes, stream)

        fn_r = ctx.get_csrc_fn("moe/moe_fused.cu", "mt_moe_router_fwd")
        drv.launch(
            fn_r, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(w_router.ptr),
                c_ptr(topk_idx.ptr), c_ptr(topk_w.ptr), c_ptr(probs.ptr),
                c_i32(T), c_i32(D), c_i32(E), c_i32(K), c_i32(norm_topk),
            ],
            stream,
            smem_bytes=(D + E) * 4,
        )

        fn_e = ctx.get_csrc_fn("moe/moe_fused.cu", "mt_moe_expert_fwd")
        drv.launch(
            fn_e, (T * K, 1, 1), (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(topk_idx.ptr), c_ptr(topk_w.ptr),
                c_ptr(w_gate.ptr), c_ptr(w_up.ptr), c_ptr(w_down.ptr),
                c_ptr(out_f32.ptr),
                c_i32(T), c_i32(D), c_i32(H_e), c_i32(K), c_i32(is_gelu),
            ],
            stream,
            smem_bytes=(D + H_e) * 4,
        )
        ctx.cast_f32_to_bf16(out_f32, outs[0], stream)
        return

    if node.op == OpKind.BWD_MOE:
        dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
        x, w_router, w_gate, w_up, w_down = fwd_ins[0], fwd_ins[1], fwd_ins[2], fwd_ins[3], fwd_ins[4]
        T, D = x.shape
        E = w_router.shape[0]
        H_e = w_gate.shape[1]
        K = int(node.attrs.get("top_k", 2))
        norm_topk = 1 if bool(node.attrs.get("norm_topk", True)) else 0
        is_gelu = 1 if str(node.attrs.get("act", "swiglu")).lower() == "geglu" else 0

        oid = fwd_out_ids[0]
        topk_idx = ctx.get_aux(oid, "topk_idx")
        topk_w = ctx.get_aux(oid, "topk_w")
        probs = ctx.get_aux(oid, "probs")

        dx_f32 = ctx.get_scratch(node.id, "dx_f32")
        dwr_f32 = ctx.get_scratch(node.id, "dwr_f32")
        dwg_f32 = ctx.get_scratch(node.id, "dwg_f32")
        dwu_f32 = ctx.get_scratch(node.id, "dwu_f32")
        dwd_f32 = ctx.get_scratch(node.id, "dwd_f32")
        d_topk_w = ctx.get_scratch(node.id, "d_topk_w")
        for buf in (dx_f32, dwr_f32, dwg_f32, dwu_f32, dwd_f32, d_topk_w):
            drv.memset_async(buf.ptr, 0, buf.nbytes, stream)

        fn_eb = ctx.get_csrc_fn("moe/moe_fused.cu", "mt_moe_expert_bwd")
        drv.launch(
            fn_eb, (T * K, 1, 1), (256, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(topk_idx.ptr), c_ptr(topk_w.ptr),
                c_ptr(w_gate.ptr), c_ptr(w_up.ptr), c_ptr(w_down.ptr),
                c_ptr(dx_f32.ptr), c_ptr(dwg_f32.ptr), c_ptr(dwu_f32.ptr), c_ptr(dwd_f32.ptr),
                c_ptr(d_topk_w.ptr),
                c_i32(T), c_i32(D), c_i32(H_e), c_i32(K), c_i32(is_gelu),
            ],
            stream,
            smem_bytes=(2 * D + 4 * H_e) * 4,
        )

        fn_rb = ctx.get_csrc_fn("moe/moe_fused.cu", "mt_moe_router_bwd")
        drv.launch(
            fn_rb, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(w_router.ptr), c_ptr(topk_idx.ptr), c_ptr(probs.ptr),
                c_ptr(d_topk_w.ptr), c_ptr(dx_f32.ptr), c_ptr(dwr_f32.ptr),
                c_i32(T), c_i32(D), c_i32(E), c_i32(K), c_i32(norm_topk),
            ],
            stream,
            smem_bytes=(D + E) * 4,
        )

        ctx.cast_f32_to_bf16(dx_f32, grad_map[0], stream)
        ctx.cast_f32_to_bf16(dwr_f32, grad_map[1], stream)
        ctx.cast_f32_to_bf16(dwg_f32, grad_map[2], stream)
        ctx.cast_f32_to_bf16(dwu_f32, grad_map[3], stream)
        ctx.cast_f32_to_bf16(dwd_f32, grad_map[4], stream)
        return

    raise NotImplementedError(f"launch_moe cannot handle {node.op}")
