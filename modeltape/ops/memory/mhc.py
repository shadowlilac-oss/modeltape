"""Prepare & launch handlers for mHC (Sinkhorn-Knopp Doubly-Stochastic Hyper-Connections)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

MHC_CU = "memory/mhc.cu"


def prepare_mhc(ctx: ExecContext, node: Node) -> None:
    if node.op == OpKind.MHC:
        ctx.get_csrc_fn(MHC_CU, "mt_mhc_fwd_n4")
        ctx.get_csrc_fn(MHC_CU, "mt_mhc_fwd")
        return

    n_dy = int(node.attrs["n_out_grads"])
    w_mix = node.inputs[n_dy + 2]
    N = w_mix.shape[0]
    nn_pad = max(16, (N * N + 3) & ~3)
    n_pad = max(4, (N + 3) & ~3)
    ctx.alloc_scratch(node.id, "dM_f32", (nn_pad,), "f32")
    ctx.alloc_scratch(node.id, "dw_out_f32", (n_pad,), "f32")
    ctx.get_csrc_fn(MHC_CU, "mt_mhc_bwd_data_n4")
    ctx.get_csrc_fn(MHC_CU, "mt_mhc_bwd_data")
    ctx.get_csrc_fn(MHC_CU, "mt_mhc_bwd_sinkhorn")


def launch_mhc(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    if node.op == OpKind.MHC:
        streams, branch, w_mix, w_out = ins[0], ins[1], ins[2], ins[3]
        T, N, D = streams.shape
        iters = int(node.attrs.get("iters", 4))
        fn = ctx.get_csrc_fn(MHC_CU, "mt_mhc_fwd_n4" if N == 4 else "mt_mhc_fwd")
        drv.launch(
            fn,
            (T, 1, 1),
            (256, 1, 1),
            [
                c_ptr(streams.ptr), c_ptr(branch.ptr), c_ptr(w_mix.ptr), c_ptr(w_out.ptr),
                c_ptr(outs[0].ptr), c_i32(T), c_i32(N), c_i32(D), c_i32(iters),
            ],
            stream,
        )
        return

    dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
    streams, branch, w_mix, w_out = fwd_ins[0], fwd_ins[1], fwd_ins[2], fwd_ins[3]
    T, N, D = streams.shape
    iters = int(node.attrs.get("iters", 4))
    dM_f32 = ctx.get_scratch(node.id, "dM_f32")
    dw_out_f32 = ctx.get_scratch(node.id, "dw_out_f32")
    drv.memset_async(dM_f32.ptr, 0, dM_f32.nbytes, stream)
    drv.memset_async(dw_out_f32.ptr, 0, dw_out_f32.nbytes, stream)

    grid_t = min(T, 192)
    fn1 = ctx.get_csrc_fn(MHC_CU, "mt_mhc_bwd_data_n4" if N == 4 else "mt_mhc_bwd_data")
    drv.launch(
        fn1,
        (grid_t, 1, 1),
        (256, 1, 1),
        [
            c_ptr(dys[0].ptr), c_ptr(streams.ptr), c_ptr(branch.ptr), c_ptr(w_mix.ptr), c_ptr(w_out.ptr),
            c_ptr(grad_map[0].ptr), c_ptr(grad_map[1].ptr), c_ptr(dM_f32.ptr), c_ptr(dw_out_f32.ptr),
            c_i32(T), c_i32(N), c_i32(D), c_i32(iters),
        ],
        stream,
    )
    fn2 = ctx.get_csrc_fn(MHC_CU, "mt_mhc_bwd_sinkhorn")
    drv.launch(
        fn2,
        (1, 1, 1),
        (1, 1, 1),
        [
            c_ptr(w_mix.ptr), c_ptr(dM_f32.ptr), c_ptr(dw_out_f32.ptr),
            c_ptr(grad_map[2].ptr), c_ptr(grad_map[3].ptr),
            c_i32(N), c_i32(iters),
        ],
        stream,
    )
