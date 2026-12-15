"""SM121A launchers for auto-generated FUSED_ELEMWISE and 256-bit streaming FUSED_GATED_ACT."""

from __future__ import annotations

import ctypes

from modeltape.codegen.elemwise_cuda import generate_fused_elemwise_bwd, generate_fused_elemwise_fwd
from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.ops.elementwise.norms import SM121A_NUM_SMS
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

_GATED_SRC = "elementwise/gated_act.cu"
_GLU_ACT_MAP = {"swiglu": 0, "silu": 0, "geglu": 1, "gelu": 1, "gelu_tanh": 1, "relu2": 2}


def prepare_fused(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op == OpKind.FUSED_ELEMWISE:
        gen = generate_fused_elemwise_fwd(node)
        cubin, _ = ctx.compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
        ctx.elemwise_kernels[node.id] = (gen.kernel_name, cubin, gen.is_row_reduce)
    elif op == OpKind.FUSED_ELEMWISE_BWD:
        gen = generate_fused_elemwise_bwd(node)
        cubin, _ = ctx.compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
        ctx.elemwise_kernels[node.id] = (gen.kernel_name, cubin, gen.is_row_reduce)
        anchor_shape = node.inputs[0].shape
        d_last = anchor_shape[-1] if anchor_shape else 1
        fwd_ins = node.inputs[1:]
        for k in node.attrs["diff_indices"]:
            iv = fwd_ins[k]
            if len(iv.shape) == 1 and iv.shape[0] == d_last and len(anchor_shape) > 1:
                ctx.alloc_scratch(node.id, f"ew_g1d_{k}", iv.shape, "f32")


def launch_fused_elemwise_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    kname, cubin, is_row_reduce = ctx.elemwise_kernels[node.id]
    fn = drv.get_function(kname, cubin.cubin_bytes, kname)
    out = outs[0]
    D = out.shape[-1] if out.shape else 1
    args = [c_ptr(t.ptr) for t in ins] + [c_ptr(out.ptr)]
    if is_row_reduce:
        rows = numel(out.shape[:-1])
        args += [c_i64(rows), c_i32(D)]
        drv.launch(fn, (rows, 1, 1), (256, 1, 1), args, stream)
    else:
        n = out.numel
        args += [c_i64(n), c_i32(D)]
        drv.launch(fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1), args, stream)


def launch_fused_elemwise_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    kname, cubin, is_row_reduce = ctx.elemwise_kernels[node.id]
    fn = drv.get_function(kname, cubin.cubin_bytes, kname)
    dy = ins[0]
    fwd_ins = ins[1:]
    diff_indices: list[int] = list(node.attrs["diff_indices"])
    anchor_shape = dy.shape
    D = anchor_shape[-1] if anchor_shape else 1

    out_ptrs: list[int] = []
    cast_back: list[tuple[GpuTensor, GpuTensor]] = []
    n_row1d_grads = 0
    for k, out_t in zip(diff_indices, outs):
        iv = fwd_ins[k]
        if len(iv.shape) == 1 and iv.shape[0] == D and len(anchor_shape) > 1:
            scr = ctx.get_scratch(node.id, f"ew_g1d_{k}")
            drv.memset_async(scr.ptr, 0, scr.nbytes, stream)
            out_ptrs.append(scr.ptr)
            cast_back.append((scr, out_t))
            n_row1d_grads += 1
        else:
            out_ptrs.append(out_t.ptr)

    args = [c_ptr(t.ptr) for t in ins] + [c_ptr(p) for p in out_ptrs]
    if is_row_reduce:
        rows = numel(anchor_shape[:-1])
        use_smem = 1 if (n_row1d_grads > 0 and n_row1d_grads * D * 4 <= 81920 and (D % 4 == 0)) else 0
        smem_bytes = (n_row1d_grads * D * 4) if use_smem else 0
        grid_x = min(rows, SM121A_NUM_SMS * 2) if n_row1d_grads > 0 else min(rows, SM121A_NUM_SMS * 4)
        args += [c_i64(rows), c_i32(D), c_i32(use_smem)]
        drv.launch(fn, (grid_x, 1, 1), (256, 1, 1), args, stream, smem_bytes=smem_bytes)
    else:
        n = dy.numel
        args += [c_i64(n), c_i32(D)]
        drv.launch(fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1), args, stream)

    for scr, dst in cast_back:
        if dst.dtype == "bf16":
            ctx.cast_f32_to_bf16(scr, dst, stream)
        else:
            drv.memcpy_d2d_async(dst.ptr, scr.ptr, dst.nbytes, stream)


def launch_gated_act_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    g, u, out = ins[0], ins[1], outs[0]
    n = out.numel
    act_type = _GLU_ACT_MAP.get(str(node.attrs.get("act", "swiglu")).lower(), 0)
    fn = ctx.get_csrc_fn(_GATED_SRC, "mt_gated_act_fwd")
    ctx.drv.launch(
        fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1),
        [c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(out.ptr), c_i64(n), c_i32(act_type)],
        stream,
    )


def launch_gated_act_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
    g, u = fwd_ins[0], fwd_ins[1]
    dg, du = grad_map[0], grad_map[1]
    n = g.numel
    act_type = _GLU_ACT_MAP.get(str(node.attrs.get("act", "swiglu")).lower(), 0)
    fn = ctx.get_csrc_fn(_GATED_SRC, "mt_gated_act_bwd")
    ctx.drv.launch(
        fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1),
        [c_ptr(dys[0].ptr), c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(dg.ptr), c_ptr(du.ptr), c_i64(n), c_i32(act_type)],
        stream,
    )
