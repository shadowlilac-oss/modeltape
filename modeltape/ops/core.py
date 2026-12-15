"""Thin SM121A launchers for core ops: EMBED, VIEW, SPLIT, SLICE, CONCAT, CONSTANT, CAST, GRAD_ACCUM, basic elemwise."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

_ACT_MODES = {
    OpKind.SILU: 0,
    OpKind.GELU: 1,
    OpKind.RELU: 2,
    OpKind.SIGMOID: 3,
    OpKind.TANH: 4,
}
_ACT_NAME_MODES = {k.name: v for k, v in _ACT_MODES.items()}


def prepare_core(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op == OpKind.BWD_EMBED:
        _, fwd_ins, _, _, _ = _meta_bwd_shapes(node)
        w_shape = fwd_ins[1].shape
        ctx.alloc_scratch(node.id, "dw_f32", w_shape, "f32")


def _meta_bwd_shapes(node: Node):
    n_dy = int(node.attrs["n_out_grads"])
    n_in = int(node.attrs["n_fwd_ins"])
    return node.inputs[:n_dy], node.inputs[n_dy : n_dy + n_in], node.inputs[n_dy + n_in :], None, None


def launch_core(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    drv = ctx.drv

    if op == OpKind.VIEW:
        # Zero-copy alias in StaticArena (ptr already equals ins[0].ptr unless input/param)
        if outs[0].ptr != ins[0].ptr:
            drv.memcpy_d2d_async(outs[0].ptr, ins[0].ptr, outs[0].nbytes, stream)
        return

    if op == OpKind.CONSTANT:
        val = float(node.attrs.get("value", 0.0))
        out = outs[0]
        n = out.numel
        fn_name = "mt_fill_f32" if out.dtype == "f32" else "mt_fill_bf16"
        fn = ctx.get_csrc_fn("core/basic_ops.cu", fn_name)
        drv.launch(fn, (cdiv(n, 256), 1, 1), (256, 1, 1), [c_ptr(out.ptr), c_f32(val), c_i64(n)], stream)
        return

    if op == OpKind.CAST:
        x, y = ins[0], outs[0]
        if x.dtype == y.dtype:
            drv.memcpy_d2d_async(y.ptr, x.ptr, y.nbytes, stream)
        elif x.dtype == "f32" and y.dtype == "bf16":
            ctx.cast_f32_to_bf16(x, y, stream)
        elif x.dtype == "bf16" and y.dtype == "f32":
            ctx.cast_bf16_to_f32(x, y, stream)
        else:
            raise ValueError(f"Unsupported cast {x.dtype} -> {y.dtype}")
        return

    if op == OpKind.GRAD_ACCUM:
        a, b = ins[0], ins[1]
        out = outs[0]
        n = out.numel
        fn_name = "mt_grad_accum_f32" if out.dtype == "f32" else "mt_grad_accum_bf16"
        fn = ctx.get_csrc_fn("core/basic_ops.cu", fn_name)
        drv.launch(
            fn, (cdiv(n, 1024), 1, 1), (256, 1, 1),
            [c_ptr(a.ptr), c_ptr(b.ptr), c_ptr(out.ptr), c_i64(n)],
            stream,
        )
        return

    if op == OpKind.EMBED:
        tok, w = ins[0], ins[1]
        out = outs[0]
        T = tok.numel
        V, D = w.shape
        fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_embed_fwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [c_ptr(tok.ptr), c_ptr(w.ptr), c_ptr(out.ptr), c_i64(T), c_i32(D), c_i32(V)],
            stream,
        )
        return

    if op == OpKind.BWD_EMBED:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        tok, w = fwd_ins[0], fwd_ins[1]
        dw_out = grad_map[1]
        dw_f32 = ctx.get_scratch(node.id, "dw_f32")
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
        T = tok.numel
        V, D = w.shape
        fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_embed_bwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [c_ptr(tok.ptr), c_ptr(dys[0].ptr), c_ptr(dw_f32.ptr), c_i64(T), c_i32(D), c_i32(V)],
            stream,
        )
        if dw_out.dtype == "bf16":
            ctx.cast_f32_to_bf16(dw_f32, dw_out, stream)
        else:
            drv.memcpy_d2d_async(dw_out.ptr, dw_f32.ptr, dw_out.nbytes, stream)
        return

    if op in (OpKind.ADD, OpKind.SUB, OpKind.MUL):
        a, b = ins[0], ins[1]
        out = outs[0]
        n = out.numel
        suffix = "f32" if out.dtype == "f32" else "bf16"
        fn = ctx.get_csrc_fn("core/basic_ops.cu", f"mt_{op.name.lower()}_{suffix}")
        blocks = cdiv(n, 256) if out.dtype == "f32" else cdiv(n, 1024)
        drv.launch(fn, (blocks, 1, 1), (256, 1, 1), [c_ptr(a.ptr), c_ptr(b.ptr), c_ptr(out.ptr), c_i64(n)], stream)
        return

    if op == OpKind.SCALE:
        x, out = ins[0], outs[0]
        sc = float(node.attrs["scale"])
        n = out.numel
        suffix = "f32" if out.dtype == "f32" else "bf16"
        fn = ctx.get_csrc_fn("core/basic_ops.cu", f"mt_scale_{suffix}")
        blocks = cdiv(n, 256) if out.dtype == "f32" else cdiv(n, 1024)
        drv.launch(fn, (blocks, 1, 1), (256, 1, 1), [c_ptr(x.ptr), c_f32(sc), c_ptr(out.ptr), c_i64(n)], stream)
        return

    if op == OpKind.NEG:
        x, out = ins[0], outs[0]
        n = out.numel
        suffix = "f32" if out.dtype == "f32" else "bf16"
        fn = ctx.get_csrc_fn("core/basic_ops.cu", f"mt_neg_{suffix}")
        blocks = cdiv(n, 256) if out.dtype == "f32" else cdiv(n, 1024)
        drv.launch(fn, (blocks, 1, 1), (256, 1, 1), [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(n)], stream)
        return

    if op in _ACT_MODES:
        x, out = ins[0], outs[0]
        n = out.numel
        fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_unary_act_fwd")
        drv.launch(
            fn, (cdiv(n, 1024), 1, 1), (256, 1, 1),
            [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(n), c_i32(_ACT_MODES[op])],
            stream,
        )
        return

    if op == OpKind.BWD_ELEMENTWISE:
        fwd_name = str(node.attrs["fwd_op"])
        dy = ins[0]
        fwd_ins = ins[1:]
        n = dy.numel
        if fwd_name == "MUL":
            fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_mul_bwd_bf16")
            drv.launch(
                fn, (cdiv(n, 1024), 1, 1), (256, 1, 1),
                [c_ptr(dy.ptr), c_ptr(fwd_ins[0].ptr), c_ptr(fwd_ins[1].ptr), c_ptr(outs[0].ptr), c_ptr(outs[1].ptr), c_i64(n)],
                stream,
            )
            return
        if fwd_name in _ACT_NAME_MODES:
            fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_unary_act_bwd")
            drv.launch(
                fn, (cdiv(n, 1024), 1, 1), (256, 1, 1),
                [c_ptr(dy.ptr), c_ptr(fwd_ins[0].ptr), c_ptr(outs[0].ptr), c_i64(n), c_i32(_ACT_NAME_MODES[fwd_name])],
                stream,
            )
            return
        if fwd_name == "CAST":
            launch_core(ctx, Node(node.id, OpKind.CAST, (), ()), [dy], [outs[0]], stream)
            return
        raise NotImplementedError(f"Standalone BWD_ELEMENTWISE for {fwd_name} not implemented")

    if op == OpKind.SPLIT:
        x = ins[0]
        dim = int(node.attrs.get("dim", -1))
        if dim < 0:
            dim += len(x.shape)
        if dim == len(x.shape) - 1:
            rows = numel(x.shape[:-1])
            src_D = x.shape[-1]
            fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_slice_lastdim_fwd")
            off = 0
            for ov in outs:
                dst_D = ov.shape[-1]
                drv.launch(
                    fn, (rows, 1, 1), (256, 1, 1),
                    [c_ptr(x.ptr), c_ptr(ov.ptr), c_i64(rows), c_i32(src_D), c_i32(dst_D), c_i32(off)],
                    stream,
                )
                off += dst_D
            return
        # Contiguous outer-dim split
        outer = numel(x.shape[:dim])
        inner_bytes = numel(x.shape[dim + 1 :]) * (x.nbytes // max(1, x.numel))
        if outer == 1:
            byte_off = 0
            for ov in outs:
                drv.memcpy_d2d_async(ov.ptr, x.ptr + byte_off, ov.nbytes, stream)
                byte_off += ov.nbytes
            return
        raise NotImplementedError(f"SPLIT along middle dim={dim} for shape {x.shape}")

    if op == OpKind.CONCAT:
        out = outs[0]
        dim = int(node.attrs.get("dim", -1))
        if dim < 0:
            dim += len(out.shape)
        if dim == len(out.shape) - 1:
            rows = numel(out.shape[:-1])
            dst_D = out.shape[-1]
            fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_slice_lastdim_scatter")
            off = 0
            for iv in ins:
                src_D = iv.shape[-1]
                drv.launch(
                    fn, (rows, 1, 1), (256, 1, 1),
                    [c_ptr(iv.ptr), c_ptr(out.ptr), c_i64(rows), c_i32(src_D), c_i32(dst_D), c_i32(off)],
                    stream,
                )
                off += src_D
            return
        outer = numel(out.shape[:dim])
        if outer == 1:
            byte_off = 0
            for iv in ins:
                drv.memcpy_d2d_async(out.ptr + byte_off, iv.ptr, iv.nbytes, stream)
                byte_off += iv.nbytes
            return
        raise NotImplementedError(f"CONCAT along middle dim={dim} for shape {out.shape}")

    if op == OpKind.SLICE:
        x, out = ins[0], outs[0]
        slices = node.attrs["slices"]
        # Last-dim slice (most common: e.g. q[:, :64] or streams[:, 0, :])
        rows = numel(x.shape[:-1])
        src_D = x.shape[-1]
        dst_D = out.shape[-1]
        s0 = slices[-1][0] if len(slices) == len(x.shape) else 0
        col_off = 0 if s0 is None else (s0 if s0 >= 0 else src_D + s0)
        if len(slices) == len(x.shape) and all(
            (sl[0] in (None, 0) and sl[1] in (None, x.shape[i])) for i, sl in enumerate(slices[:-1])
        ):
            fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_slice_lastdim_fwd")
            drv.launch(
                fn, (rows, 1, 1), (256, 1, 1),
                [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(rows), c_i32(src_D), c_i32(dst_D), c_i32(col_off)],
                stream,
            )
            return
        # Slice on middle dim (e.g. streams[:, 0, :] -> [T, 1, D] from [T, N, D])
        if len(x.shape) == 3 and len(slices) >= 2:
            T, N, D = x.shape
            n0 = slices[1][0] or 0
            n1 = slices[1][1] if slices[1][1] is not None else N
            fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_slice_lastdim_fwd")
            drv.launch(
                fn, (T, 1, 1), (256, 1, 1),
                [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(T), c_i32(N * D), c_i32((n1 - n0) * D), c_i32(n0 * D)],
                stream,
            )
            return
        raise NotImplementedError(f"Unsupported slice pattern {slices} on {x.shape}")

    if op == OpKind.BWD_SLICE:
        dy, dx = ins[0], outs[0]
        slices = node.attrs["slices"]
        orig_shape = tuple(node.attrs["orig_shape"])
        drv.memset_async(dx.ptr, 0, dx.nbytes, stream)
        if len(slices) == len(orig_shape) and all(
            (sl[0] in (None, 0) and sl[1] in (None, orig_shape[i])) for i, sl in enumerate(slices[:-1])
        ):
            rows = numel(orig_shape[:-1])
            dst_D = orig_shape[-1]
            src_D = dy.shape[-1]
            s0 = slices[-1][0]
            col_off = 0 if s0 is None else (s0 if s0 >= 0 else dst_D + s0)
            fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_slice_lastdim_scatter")
            drv.launch(
                fn, (rows, 1, 1), (256, 1, 1),
                [c_ptr(dy.ptr), c_ptr(dx.ptr), c_i64(rows), c_i32(src_D), c_i32(dst_D), c_i32(col_off)],
                stream,
            )
            return
        if len(orig_shape) == 3 and len(slices) >= 2:
            T, N, D = orig_shape
            n0 = slices[1][0] or 0
            n1 = slices[1][1] if slices[1][1] is not None else N
            fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_slice_lastdim_scatter")
            drv.launch(
                fn, (T, 1, 1), (256, 1, 1),
                [c_ptr(dy.ptr), c_ptr(dx.ptr), c_i64(T), c_i32((n1 - n0) * D), c_i32(N * D), c_i32(n0 * D)],
                stream,
            )
            return
        raise NotImplementedError(f"Unsupported BWD_SLICE {slices} on {orig_shape}")

    raise NotImplementedError(f"launch_core cannot handle {op}")
