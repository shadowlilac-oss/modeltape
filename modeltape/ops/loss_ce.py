"""Thin SM121A launcher for O(1)-VRAM online-softmax chunked Cross-Entropy (CE / HIRE_CE)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor


def prepare_ce(ctx: ExecContext, node: Node) -> None:
    if node.op in (OpKind.CE, OpKind.HIRE_CE):
        x = node.inputs[0]
        ctx.alloc_aux(node.outputs[0].id, "lse", (x.shape[0],), "f32")
    elif node.op in (OpKind.BWD_CE, OpKind.BWD_HIRE_CE):
        n_dy = int(node.attrs["n_out_grads"])
        w = node.inputs[n_dy + 1]
        ctx.alloc_scratch(node.id, "dw_f32", w.shape, "f32")


def launch_ce(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
    z_loss = float(node.attrs.get("z_loss", 0.0) or 0.0)

    if node.op in (OpKind.CE, OpKind.HIRE_CE):
        x, w, targets = ins[0], ins[1], ins[2]
        loss_out = outs[0]
        T, D = x.shape
        V = w.shape[0]
        lse = ctx.get_aux(node.outputs[0].id, "lse")
        drv.memset_async(loss_out.ptr, 0, loss_out.nbytes, stream)
        fn = ctx.get_csrc_fn("elementwise/loss_ce.cu", "mt_ce_fwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(w.ptr), c_ptr(targets.ptr),
                c_ptr(lse.ptr), c_ptr(loss_out.ptr),
                c_i32(T), c_i32(D), c_i32(V), c_f32(softcap), c_f32(z_loss),
            ],
            stream,
            smem_bytes=D * 4,
        )
        return

    if node.op in (OpKind.BWD_CE, OpKind.BWD_HIRE_CE):
        dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
        x, w, targets = fwd_ins[0], fwd_ins[1], fwd_ins[2]
        T, D = x.shape
        V = w.shape[0]
        lse = ctx.get_aux(fwd_out_ids[0], "lse")
        dx = grad_map[0]
        dw = grad_map[1]
        dw_f32 = ctx.get_scratch(node.id, "dw_f32")
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)

        fn = ctx.get_csrc_fn("elementwise/loss_ce.cu", "mt_ce_bwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(w.ptr), c_ptr(targets.ptr),
                c_ptr(lse.ptr), c_ptr(dx.ptr), c_ptr(dw_f32.ptr),
                c_i32(T), c_i32(D), c_i32(V), c_f32(softcap), c_f32(z_loss),
            ],
            stream,
            smem_bytes=2 * D * 4,
        )
        ctx.cast_f32_to_bf16(dw_f32, dw, stream)
        return

    raise NotImplementedError(f"launch_ce cannot handle {node.op}")
