"""Thin SM121A HMMA.16816.F32 GEMM launcher (Forward NT + Backward NN dX & TN dW)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor


def launch_gemm(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    if node.op == OpKind.GEMM:
        x, w = ins[0], ins[1]
        y = outs[0]
        M = numel(x.shape[:-1])
        K = x.shape[-1]
        N = w.shape[0]
        fn = ctx.get_csrc_fn("gemm/gemm_hmma.cu", "mt_gemm_nt_bf16")
        drv.launch(
            fn, (cdiv(N, 64), cdiv(M, 64), 1), (128, 1, 1),
            [c_ptr(x.ptr), c_ptr(w.ptr), c_ptr(y.ptr), c_i32(M), c_i32(N), c_i32(K)],
            stream,
        )
        return

    if node.op == OpKind.BWD_GEMM:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        dy = dys[0]
        x, w = fwd_ins[0], fwd_ins[1]
        M = numel(x.shape[:-1])
        K = x.shape[-1]
        N = w.shape[0]

        # dX[M, K] = dY[M, N] @ W[N, K] (NN)
        if 0 in grad_map:
            dx = grad_map[0]
            fn_dx = ctx.get_csrc_fn("gemm/gemm_hmma.cu", "mt_gemm_nn_bf16")
            drv.launch(
                fn_dx, (cdiv(K, 64), cdiv(M, 64), 1), (128, 1, 1),
                [c_ptr(dy.ptr), c_ptr(w.ptr), c_ptr(dx.ptr), c_i32(M), c_i32(K), c_i32(N)],
                stream,
            )

        # dW[N, K] = dY[M, N]^T @ X[M, K] (TN)
        if 1 in grad_map:
            dw = grad_map[1]
            fn_dw = ctx.get_csrc_fn("gemm/gemm_hmma.cu", "mt_gemm_tn_bf16")
            drv.launch(
                fn_dw, (cdiv(K, 64), cdiv(N, 64), 1), (128, 1, 1),
                [c_ptr(dy.ptr), c_ptr(x.ptr), c_ptr(dw.ptr), c_i32(N), c_i32(K), c_i32(M)],
                stream,
            )
        return

    raise NotImplementedError(f"launch_gemm cannot handle {node.op}")
