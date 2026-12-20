"""SM121A prep and launchers for auto-generated FUSED_ELEMWISE (fwd + bwd)."""

from __future__ import annotations

import ctypes

from modeltape.codegen.elemwise.compile import dropout_base_salt
from modeltape.codegen.elemwise_cuda import generate_fused_elemwise_bwd, generate_fused_elemwise_fwd
from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.elementwise.fused.quant_sink import (
    launch_ew_bwd_quant_sink,
    launch_ew_fwd_quant_sink,
    prepare_ew_quant_sink,
)
from modeltape.ops.elementwise.norms.common import (
    SM121A_NUM_SMS,
    _cast_or_copy_f32_grad,
    _norm_bwd_grid,
    _rmsnorm_tpb,
)
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr, c_u32
from modeltape.runtime.tensor import GpuTensor


def prepare_fused(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op == OpKind.FUSED_ELEMWISE:
        if prepare_ew_quant_sink(ctx, node):
            return
        gen = generate_fused_elemwise_fwd(node)
        cubin, _ = ctx.compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
        bs = dropout_base_salt(node.attrs["sub_ops"]) if gen.has_dropout else 0
        if gen.has_dropout:
            ctx.get_rng_state()
        ctx.elemwise_kernels[node.id] = (gen.kernel_name, cubin, gen.is_row_reduce, gen.has_dropout, bs)
    elif op == OpKind.FUSED_ELEMWISE_BWD:
        if prepare_ew_quant_sink(ctx, node):
            return
        gen = generate_fused_elemwise_bwd(node)
        cubin, _ = ctx.compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
        bs = dropout_base_salt(node.attrs["sub_ops"]) if gen.has_dropout else 0
        if gen.has_dropout:
            ctx.get_rng_state()
        ctx.elemwise_kernels[node.id] = (gen.kernel_name, cubin, gen.is_row_reduce, gen.has_dropout, bs)
        anchor_shape = node.inputs[0].shape
        d_last = anchor_shape[-1] if anchor_shape else 1
        for oi, k in enumerate(node.attrs["diff_indices"]):
            ov = node.outputs[oi]
            if len(ov.shape) == 1 and ov.shape[0] == d_last and len(anchor_shape) > 1:
                ctx.alloc_scratch(node.id, f"ew_g1d_{k}", ov.shape, "f32")


def launch_fused_elemwise_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if "_fused_ew_fwd_q" in node.attrs:
        launch_ew_fwd_quant_sink(ctx, node, ins, outs, stream)
        return
    drv = ctx.drv
    kname, cubin, is_row_reduce, has_dropout, base_salt = ctx.elemwise_kernels[node.id]
    fn = drv.get_function(kname, cubin.cubin_bytes, kname)
    out = outs[0]
    D = out.shape[-1] if out.shape else 1
    args = [c_ptr(t.ptr) for t in ins]
    if has_dropout:
        args.extend([c_ptr(ctx.get_rng_state().ptr), c_u32(base_salt)])
    args.append(c_ptr(out.ptr))
    if is_row_reduce:
        rows = numel(out.shape[:-1])
        tpb = _rmsnorm_tpb(D, is_bwd=False)
        args += [c_i64(rows), c_i32(D)]
        drv.launch(fn, (rows, 1, 1), (tpb, 1, 1), args, stream)
    else:
        n = out.numel
        args += [c_i64(n), c_i32(D)]
        drv.launch(fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1), args, stream)


def launch_fused_elemwise_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if "_fused_ew_bwd_dy" in node.attrs:
        launch_ew_bwd_quant_sink(ctx, node, ins, outs, stream)
        return
    drv = ctx.drv
    kname, cubin, is_row_reduce, has_dropout, base_salt = ctx.elemwise_kernels[node.id]
    fn = drv.get_function(kname, cubin.cubin_bytes, kname)
    dy = ins[0]
    diff_indices: list[int] = list(node.attrs["diff_indices"])
    anchor_shape = dy.shape
    D = anchor_shape[-1] if anchor_shape else 1

    out_ptrs: list[int] = []
    cast_back: list[tuple[GpuTensor, GpuTensor]] = []
    n_row1d_grads = 0
    for k, out_t in zip(diff_indices, outs):
        if len(out_t.shape) == 1 and out_t.shape[0] == D and len(anchor_shape) > 1:
            scr = ctx.get_scratch(node.id, f"ew_g1d_{k}")
            if ctx.chunk_idx == 0:
                drv.memset_async(scr.ptr, 0, scr.nbytes, stream)
            out_ptrs.append(scr.ptr)
            cast_back.append((scr, out_t))
            n_row1d_grads += 1
        else:
            out_ptrs.append(out_t.ptr)

    args = [c_ptr(t.ptr) for t in ins]
    if has_dropout:
        args.extend([c_ptr(ctx.get_rng_state().ptr), c_u32(base_salt)])
    args += [c_ptr(p) for p in out_ptrs]
    if is_row_reduce:
        rows = numel(anchor_shape[:-1])
        tpb = _rmsnorm_tpb(D, is_bwd=True)
        use_smem = 1 if (n_row1d_grads > 0 and n_row1d_grads * D * 4 <= 98304 and (D % 4 == 0)) else 0
        smem_bytes = (n_row1d_grads * D * 4) if use_smem else 0
        grid_x = min(rows, SM121A_NUM_SMS * (2 if tpb >= 512 else 2)) if n_row1d_grads > 0 else _norm_bwd_grid(rows, tpb)
        args += [c_i64(rows), c_i32(D), c_i32(use_smem)]
        drv.launch(fn, (grid_x, 1, 1), (tpb, 1, 1), args, stream, smem_bytes=smem_bytes)
    else:
        n = dy.numel
        args += [c_i64(n), c_i32(D)]
        drv.launch(fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1), args, stream)

    if ctx.chunk_idx == ctx.chunk_count - 1:
        for scr, dst in cast_back:
            _cast_or_copy_f32_grad(ctx, scr, dst, stream)
