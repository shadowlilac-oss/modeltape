"""Prepare & launch handlers for AttnRes (Kimi K3 Block Attention Residuals)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, extract_bwd_parts
from modeltape.ops.memory._common import MEM_HMMA_CU, cast_f32_to_bf16_vec
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

ATTN_RES_CU = "memory/attn_res.cu"


def prepare_attn_res(ctx: ExecContext, node: Node) -> None:
    if node.op == OpKind.ATTN_RES:
        x, bank = node.inputs[0], node.inputs[1]
        T = x.shape[0]
        M = bank.shape[1] if len(bank.shape) == 3 else 1
        ctx.alloc_aux(node.outputs[0].id, "ar_stats", (T, M + 1, 3), "f32")
        ctx.get_csrc_fn(ATTN_RES_CU, "mt_attn_res_fwd")
        return

    n_dy = int(node.attrs["n_out_grads"])
    w_q = node.inputs[n_dy + 2]
    D_pad = (w_q.shape[0] + 3) & ~3
    ctx.alloc_scratch(node.id, "dwq_f32", (D_pad,), "f32")
    ctx.get_csrc_fn(ATTN_RES_CU, "mt_attn_res_bwd")
    ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_cast_f32_to_bf16_vec")


def launch_attn_res(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    if node.op == OpKind.ATTN_RES:
        x, bank, w_q = ins[0], ins[1], ins[2]
        T, D = x.shape
        M = bank.shape[1] if len(bank.shape) == 3 else 1
        eps = float(node.attrs.get("eps", 1e-6))
        stats_t = ctx.aux.get((node.outputs[0].id, "ar_stats"))
        stats_ptr = stats_t.ptr if stats_t is not None else 0
        fn = ctx.get_csrc_fn(ATTN_RES_CU, "mt_attn_res_fwd")
        drv.launch(
            fn,
            (T, 1, 1),
            (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(bank.ptr), c_ptr(w_q.ptr), c_ptr(outs[0].ptr),
                c_ptr(stats_ptr), c_i32(T), c_i32(M), c_i32(D), c_f32(eps),
            ],
            stream,
        )
        return

    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    x, bank, w_q = fwd_ins[0], fwd_ins[1], fwd_ins[2]
    T, D = x.shape
    M = bank.shape[1] if len(bank.shape) == 3 else 1
    eps = float(node.attrs.get("eps", 1e-6))
    dwq_f32 = ctx.get_scratch(node.id, "dwq_f32")
    drv.memset_async(dwq_f32.ptr, 0, dwq_f32.nbytes, stream)

    stats_t = ctx.aux.get((fwd_out_ids[0], "ar_stats")) if fwd_out_ids else None
    stats_ptr = stats_t.ptr if stats_t is not None else 0
    D_pad = (D + 3) & ~3
    smem_dw = D_pad * 4
    use_smem_dw = 1 if smem_dw <= 65536 else 0
    grid_t = min(T, 128 if use_smem_dw else T)

    fn = ctx.get_csrc_fn(ATTN_RES_CU, "mt_attn_res_bwd")
    drv.launch(
        fn,
        (grid_t, 1, 1),
        (256, 1, 1),
        [
            c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(bank.ptr), c_ptr(w_q.ptr),
            c_ptr(stats_ptr), c_ptr(grad_map[0].ptr), c_ptr(grad_map[1].ptr), c_ptr(dwq_f32.ptr),
            c_i32(T), c_i32(M), c_i32(D), c_f32(eps), c_i32(use_smem_dw),
        ],
        stream,
        smem_bytes=smem_dw if use_smem_dw else 0,
    )
    cast_f32_to_bf16_vec(ctx, dwq_f32, grad_map[2], stream)
