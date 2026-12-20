"""SM121A launchers for multi-CTA Split-R REDUCE_SUM / REDUCE_MEAN forward & backward."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

_BASIC_SRC = "core/basic_ops.cu"
_REDUCE_SRC = "core/reduce_ops.cu"
_REDUCE_MINMAX_SRC = "core/reduce_minmax.cu"


def _reduce_layout(x_shape: tuple[int, ...], dim: int | None) -> tuple[int, int, int]:
    if dim is None:
        return 1, max(1, numel(x_shape)), 1
    d = int(dim)
    if d < 0:
        d += len(x_shape)
    return numel(x_shape[:d]), x_shape[d], numel(x_shape[d + 1 :])


def _reduce_split_r(outer: int, R: int, inner: int) -> int:
    if inner == 1:
        if outer < 96 and R >= 4096:
            return max(1, min(cdiv(R, 4096), max(1, 192 // max(1, outer))))
        return 1
    ctas_x = cdiv(outer * inner, 256)
    if ctas_x < 48 and R >= 256:
        return max(1, min(cdiv(R, 128), max(1, 192 // max(1, ctas_x))))
    return 1


def prepare_reduce(ctx: ExecContext, node: Node) -> None:
    x, out = node.inputs[0], node.outputs[0]
    if node.op in (OpKind.REDUCE_MAX, OpKind.REDUCE_MIN):
        ctx.alloc_aux(out.id, "argidx", out.shape if out.shape else (1,), "i32")
        return
    outer, R, inner = _reduce_layout(x.shape, node.attrs.get("dim", None))
    if out.dtype != "f32" and _reduce_split_r(outer, R, inner) > 1:
        ctx.alloc_scratch(node.id, "red_f32", out.shape if out.shape else (1,), "f32")


def launch_reduce_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    x, out = ins[0], outs[0]
    outer, R, inner = _reduce_layout(x.shape, node.attrs.get("dim", None))
    if node.op in (OpKind.REDUCE_MAX, OpKind.REDUCE_MIN):
        suffix = "f32" if out.dtype == "f32" else "bf16"
        argidx = ctx.aux.get((node.outputs[0].id, "argidx"))
        fn = ctx.get_csrc_fn(_REDUCE_MINMAX_SRC, f"mt_reduce_minmax_fwd_{suffix}")
        if inner == 1:
            grid = cdiv(max(1, outer), 8) if R <= 1024 else max(1, outer)
        else:
            grid = cdiv(outer * inner, 256)
        drv.launch(
            fn, (grid, 1, 1), (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(out.ptr), c_ptr(argidx.ptr if argidx is not None else 0),
                c_i64(outer), c_i64(R), c_i64(inner), c_i32(1 if node.op == OpKind.REDUCE_MAX else 0),
            ],
            stream,
        )
        return
    scale = 1.0 if node.op == OpKind.REDUCE_SUM else (1.0 / max(1, R))
    split_r = _reduce_split_r(outer, R, inner)

    if out.dtype == "f32":
        if split_r > 1:
            drv.memset_async(out.ptr, 0, out.nbytes, stream)
        if inner == 1:
            fn = ctx.get_csrc_fn(_REDUCE_SRC, "mt_reduce_inner1_f32")
            drv.launch(
                fn, (max(1, outer), split_r, 1), (256, 1, 1),
                [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(outer), c_i64(R), c_f32(scale)],
                stream,
            )
        else:
            fn = ctx.get_csrc_fn(_REDUCE_SRC, "mt_reduce_strided_f32")
            drv.launch(
                fn, (cdiv(outer * inner, 256), split_r, 1), (256, 1, 1),
                [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(outer), c_i64(R), c_i64(inner), c_f32(scale)],
                stream,
            )
        return

    if split_r == 1:
        if inner == 1:
            fn = ctx.get_csrc_fn(_REDUCE_SRC, "mt_reduce_inner1_bf16")
            drv.launch(
                fn, (max(1, outer), 1, 1), (256, 1, 1),
                [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(outer), c_i64(R), c_f32(scale)],
                stream,
            )
        else:
            fn = ctx.get_csrc_fn(_REDUCE_SRC, "mt_reduce_strided_bf16")
            drv.launch(
                fn, (cdiv(outer * inner, 256), 1, 1), (256, 1, 1),
                [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(outer), c_i64(R), c_i64(inner), c_f32(scale)],
                stream,
            )
        return

    red_f32 = ctx.get_scratch(node.id, "red_f32")
    drv.memset_async(red_f32.ptr, 0, red_f32.nbytes, stream)
    if inner == 1:
        fn = ctx.get_csrc_fn(_REDUCE_SRC, "mt_reduce_inner1_bf16_to_f32")
        drv.launch(
            fn, (max(1, outer), split_r, 1), (256, 1, 1),
            [c_ptr(x.ptr), c_ptr(red_f32.ptr), c_i64(outer), c_i64(R), c_f32(scale)],
            stream,
        )
    else:
        fn = ctx.get_csrc_fn(_REDUCE_SRC, "mt_reduce_strided_bf16_to_f32")
        drv.launch(
            fn, (cdiv(outer * inner, 256), split_r, 1), (256, 1, 1),
            [c_ptr(x.ptr), c_ptr(red_f32.ptr), c_i64(outer), c_i64(R), c_i64(inner), c_f32(scale)],
            stream,
        )
    n_out = out.numel
    fn_c = ctx.get_csrc_fn(_BASIC_SRC, "mt_cast_f32_to_bf16")
    drv.launch(fn_c, (cdiv(n_out, 2048), 1, 1), (256, 1, 1), [c_ptr(red_f32.ptr), c_ptr(out.ptr), c_i64(n_out)], stream)


def launch_reduce_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    dy, x, dx = dys[0], fwd_ins[0], grad_map[0]
    outer, R, inner = _reduce_layout(x.shape, node.attrs.get("dim", None))
    if node.op in (OpKind.BWD_REDUCE_MAX, OpKind.BWD_REDUCE_MIN):
        ctx.drv.memset_async(dx.ptr, 0, dx.nbytes, stream)
        argidx = ctx.get_aux(fwd_out_ids[0], "argidx")
        suffix = "f32" if dx.dtype == "f32" else "bf16"
        fn = ctx.get_csrc_fn(_REDUCE_MINMAX_SRC, f"mt_reduce_minmax_bwd_{suffix}")
        ctx.drv.launch(
            fn, (cdiv(max(1, outer * inner), 256), 1, 1), (256, 1, 1),
            [c_ptr(dy.ptr), c_ptr(argidx.ptr), c_ptr(dx.ptr), c_i64(outer), c_i64(R), c_i64(inner)],
            stream,
        )
        return
    scale = 1.0 if node.op == OpKind.BWD_REDUCE_SUM else (1.0 / max(1, R))
    suffix = "f32" if dx.dtype == "f32" else "bf16"
    fn = ctx.get_csrc_fn(_REDUCE_SRC, f"mt_reduce_bwd_{suffix}")
    total = outer * R * inner
    ctx.drv.launch(
        fn, (cdiv(total, 256), 1, 1), (256, 1, 1),
        [c_ptr(dy.ptr), c_ptr(dx.ptr), c_i64(outer), c_i64(R), c_i64(inner), c_f32(scale)],
        stream,
    )


def launch_softmax_lse(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    op = node.op
    if op == OpKind.SOFTMAX:
        x, y = ins[0], outs[0]
        R = x.shape[-1]
        outer = max(1, x.numel // max(1, R))
        suffix = "f32" if x.dtype == "f32" else "bf16"
        grid = cdiv(outer, 8) if R <= 1024 else outer
        fn = ctx.get_csrc_fn(_REDUCE_SRC, f"mt_softmax_fwd_{suffix}")
        drv.launch(fn, (grid, 1, 1), (256, 1, 1), [c_ptr(x.ptr), c_ptr(y.ptr), c_i64(outer), c_i64(R)], stream)
        return
    if op == OpKind.BWD_SOFTMAX:
        dys, _, fwd_outs, grad_map, _ = extract_bwd_parts(node, ins, outs)
        dy, y, dx = dys[0], fwd_outs[0], grad_map[0]
        R = y.shape[-1]
        outer = max(1, y.numel // max(1, R))
        suffix = "f32" if dx.dtype == "f32" else "bf16"
        grid = cdiv(outer, 8) if R <= 1024 else outer
        fn = ctx.get_csrc_fn(_REDUCE_SRC, f"mt_softmax_bwd_{suffix}")
        drv.launch(fn, (grid, 1, 1), (256, 1, 1), [c_ptr(dy.ptr), c_ptr(y.ptr), c_ptr(dx.ptr), c_i64(outer), c_i64(R)], stream)
        return
    if op == OpKind.LOGSUMEXP:
        x, out = ins[0], outs[0]
        R = x.shape[-1]
        outer = max(1, x.numel // max(1, R))
        suffix = "f32" if x.dtype == "f32" else "bf16"
        grid = cdiv(outer, 8) if R <= 1024 else outer
        fn = ctx.get_csrc_fn(_REDUCE_SRC, f"mt_logsumexp_fwd_{suffix}")
        drv.launch(fn, (grid, 1, 1), (256, 1, 1), [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(outer), c_i64(R)], stream)
        return
    if op == OpKind.BWD_LOGSUMEXP:
        dys, fwd_ins, fwd_outs, grad_map, _ = extract_bwd_parts(node, ins, outs)
        dy, x, lse, dx = dys[0], fwd_ins[0], fwd_outs[0], grad_map[0]
        R = x.shape[-1]
        outer = max(1, x.numel // max(1, R))
        suffix = "f32" if dx.dtype == "f32" else "bf16"
        fn = ctx.get_csrc_fn(_REDUCE_SRC, f"mt_logsumexp_bwd_{suffix}")
        drv.launch(
            fn, (cdiv(outer * R, 256), 1, 1), (256, 1, 1),
            [c_ptr(dy.ptr), c_ptr(x.ptr), c_ptr(lse.ptr), c_ptr(dx.ptr), c_i64(outer), c_i64(R)],
            stream,
        )
        return
    raise NotImplementedError(f"launch_softmax_lse cannot handle {op}")
