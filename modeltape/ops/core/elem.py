"""SM121A launchers for core elementwise ops: VIEW, STOP_GRAD, CONSTANT, CAST, GRAD_ACCUM, binops, unary, bwd."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr, c_u32
from modeltape.runtime.tensor import GpuTensor

_BASIC_SRC = "core/basic_ops.cu"
_BINARY_SRC = "core/elem_binary.cu"
_UNARY_SRC = "core/elem_unary.cu"
_CMP_WHERE_SRC = "core/cmp_where.cu"
_DROPOUT_SRC = "core/dropout.cu"

ACT_MODES = {
    OpKind.SILU: 0,
    OpKind.GELU: 1,
    OpKind.RELU: 2,
    OpKind.SIGMOID: 3,
    OpKind.TANH: 4,
    OpKind.EXP: 5,
    OpKind.LOG: 6,
    OpKind.SQRT: 7,
    OpKind.RSQRT: 8,
    OpKind.POW: 9,
    OpKind.CLAMP: 10,
    OpKind.ABS: 11,
    OpKind.SIN: 12,
    OpKind.COS: 13,
    OpKind.SOFTPLUS: 14,
}
_ACT_NAME_MODES = {k.name: v for k, v in ACT_MODES.items()}
BINOP_MODES = {
    OpKind.ADD: 0,
    OpKind.SUB: 1,
    OpKind.MUL: 2,
    OpKind.DIV: 3,
}
CMP_MINMAX_MODES = {
    OpKind.MINIMUM: 0,
    OpKind.MAXIMUM: 1,
    OpKind.LT: 2,
    OpKind.LE: 3,
    OpKind.GT: 4,
    OpKind.GE: 5,
    OpKind.EQ: 6,
    OpKind.NE: 7,
}


def _bcast_div_mod(in_shape: tuple[int, ...], out_shape: tuple[int, ...]) -> tuple[int, int]:
    n_in = numel(in_shape)
    n_out = numel(out_shape)
    if n_in == n_out:
        return 1, max(1, n_out)
    if n_in == 1:
        return 1, 1
    r_in = len(in_shape)
    if r_in <= len(out_shape) and out_shape[len(out_shape) - r_in :] == in_shape:
        return 1, n_in
    pad_in = (1,) * (len(out_shape) - r_in) + in_shape
    non1 = [i for i, d in enumerate(pad_in) if d > 1]
    if non1 and non1 == list(range(non1[0], non1[-1] + 1)):
        inner = numel(out_shape[non1[-1] + 1 :])
        return max(1, inner), n_in
    raise NotImplementedError(f"Unsupported broadcast pattern {in_shape} -> {out_shape}")


def _vec_blocks(n: int, dtype: str) -> int:
    return cdiv(n, 2048) if dtype == "f32" else cdiv(n, 4096)


def launch_view_const_cast_accum(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    drv = ctx.drv
    if op in (OpKind.VIEW, OpKind.STOP_GRAD):
        if outs[0].ptr != ins[0].ptr:
            drv.memcpy_d2d_async(outs[0].ptr, ins[0].ptr, outs[0].nbytes, stream)
        return

    if op == OpKind.CONSTANT:
        val = float(node.attrs.get("value", 0.0))
        out = outs[0]
        n = out.numel
        fn = ctx.get_csrc_fn(_BASIC_SRC, "mt_fill_f32" if out.dtype == "f32" else "mt_fill_bf16")
        drv.launch(fn, (_vec_blocks(n, out.dtype), 1, 1), (256, 1, 1), [c_ptr(out.ptr), c_f32(val), c_i64(n)], stream)
        return

    if op == OpKind.CAST:
        x, y = ins[0], outs[0]
        if x.dtype == y.dtype:
            drv.memcpy_d2d_async(y.ptr, x.ptr, y.nbytes, stream)
        elif x.dtype == "f32" and y.dtype == "bf16":
            n = y.numel
            fn = ctx.get_csrc_fn(_BASIC_SRC, "mt_cast_f32_to_bf16")
            drv.launch(fn, (cdiv(n, 2048), 1, 1), (256, 1, 1), [c_ptr(x.ptr), c_ptr(y.ptr), c_i64(n)], stream)
        elif x.dtype == "bf16" and y.dtype == "f32":
            n = y.numel
            fn = ctx.get_csrc_fn(_BASIC_SRC, "mt_cast_bf16_to_f32")
            drv.launch(fn, (cdiv(n, 2048), 1, 1), (256, 1, 1), [c_ptr(x.ptr), c_ptr(y.ptr), c_i64(n)], stream)
        else:
            raise ValueError(f"Unsupported cast {x.dtype} -> {y.dtype}")
        return

    if op == OpKind.GRAD_ACCUM:
        a, b, out = ins[0], ins[1], outs[0]
        if a.dtype != out.dtype or b.dtype != out.dtype:
            raise TypeError(f"GRAD_ACCUM dtype mismatch: a={a.dtype}, b={b.dtype}, out={out.dtype}")
        n = out.numel
        fn = ctx.get_csrc_fn(_BINARY_SRC, "mt_grad_accum_f32" if out.dtype == "f32" else "mt_grad_accum_bf16")
        drv.launch(
            fn, (_vec_blocks(n, out.dtype), 1, 1), (256, 1, 1),
            [c_ptr(a.ptr), c_ptr(b.ptr), c_ptr(out.ptr), c_i64(n)],
            stream,
        )
        return

    raise NotImplementedError(f"launch_view_const_cast_accum cannot handle {op}")


def launch_binop(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    a, b, out = ins[0], ins[1], outs[0]
    if a.dtype != out.dtype or b.dtype != out.dtype:
        raise TypeError(f"{op.name} dtype mismatch: a={a.dtype}, b={b.dtype}, out={out.dtype}")
    n = out.numel
    suffix = "f32" if out.dtype == "f32" else "bf16"
    if a.numel == n and b.numel == n:
        fn = ctx.get_csrc_fn(_BINARY_SRC, f"mt_{op.name.lower()}_{suffix}")
        ctx.drv.launch(
            fn, (_vec_blocks(n, out.dtype), 1, 1), (256, 1, 1),
            [c_ptr(a.ptr), c_ptr(b.ptr), c_ptr(out.ptr), c_i64(n)],
            stream,
        )
    else:
        a_div, a_mod = _bcast_div_mod(a.shape, out.shape)
        b_div, b_mod = _bcast_div_mod(b.shape, out.shape)
        fn = ctx.get_csrc_fn(_BINARY_SRC, f"mt_binop_bcast_{suffix}")
        ctx.drv.launch(
            fn, (cdiv(n, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(a.ptr), c_ptr(b.ptr), c_ptr(out.ptr), c_i64(n),
                c_i64(a_div), c_i64(a_mod), c_i64(b_div), c_i64(b_mod), c_i32(BINOP_MODES[op]),
            ],
            stream,
        )


def launch_scale_neg_unary(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    x, out = ins[0], outs[0]
    n = out.numel
    suffix = "f32" if out.dtype == "f32" else "bf16"
    if op == OpKind.SCALE:
        sc = float(node.attrs["scale"])
        fn = ctx.get_csrc_fn(_UNARY_SRC, f"mt_scale_{suffix}")
        ctx.drv.launch(fn, (_vec_blocks(n, out.dtype), 1, 1), (256, 1, 1), [c_ptr(x.ptr), c_f32(sc), c_ptr(out.ptr), c_i64(n)], stream)
    elif op == OpKind.NEG:
        fn = ctx.get_csrc_fn(_UNARY_SRC, f"mt_neg_{suffix}")
        ctx.drv.launch(fn, (_vec_blocks(n, out.dtype), 1, 1), (256, 1, 1), [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(n)], stream)
    elif op in ACT_MODES:
        if op == OpKind.POW:
            p1, p2 = float(node.attrs.get("exp", 2.0)), 0.0
        elif op == OpKind.CLAMP:
            p1, p2 = float(node.attrs.get("min", -1e9)), float(node.attrs.get("max", 1e9))
        else:
            p1, p2 = 0.0, 0.0
        fn = ctx.get_csrc_fn(_UNARY_SRC, "mt_unary_act_fwd_f32" if out.dtype == "f32" else "mt_unary_act_fwd")
        ctx.drv.launch(
            fn, (_vec_blocks(n, out.dtype), 1, 1), (256, 1, 1),
            [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(n), c_i32(ACT_MODES[op]), c_f32(p1), c_f32(p2)],
            stream,
        )
    else:
        raise NotImplementedError(f"launch_scale_neg_unary cannot handle {op}")


def launch_extra_elem(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    out = outs[0]
    n = out.numel
    suffix = "f32" if out.dtype == "f32" else "bf16"
    if op in CMP_MINMAX_MODES:
        a, b = ins[0], ins[1]
        a_div, a_mod = _bcast_div_mod(a.shape, out.shape)
        b_div, b_mod = _bcast_div_mod(b.shape, out.shape)
        fn = ctx.get_csrc_fn(_CMP_WHERE_SRC, f"mt_cmp_minmax_fwd_{suffix}")
        ctx.drv.launch(
            fn, (_vec_blocks(n, out.dtype), 1, 1), (256, 1, 1),
            [
                c_ptr(a.ptr), c_ptr(b.ptr), c_ptr(out.ptr), c_i64(n),
                c_i64(a_div), c_i64(a_mod), c_i64(b_div), c_i64(b_mod), c_i32(CMP_MINMAX_MODES[op]),
            ],
            stream,
        )
        return
    if op == OpKind.WHERE:
        cond, a, b = ins[0], ins[1], ins[2]
        c_div, c_mod = _bcast_div_mod(cond.shape, out.shape)
        a_div, a_mod = _bcast_div_mod(a.shape, out.shape)
        b_div, b_mod = _bcast_div_mod(b.shape, out.shape)
        fn = ctx.get_csrc_fn(_CMP_WHERE_SRC, f"mt_where_fwd_{suffix}")
        ctx.drv.launch(
            fn, (_vec_blocks(n, out.dtype), 1, 1), (256, 1, 1),
            [
                c_ptr(cond.ptr), c_i32(1 if cond.dtype == "f32" else 0),
                c_ptr(a.ptr), c_ptr(b.ptr), c_ptr(out.ptr), c_i64(n),
                c_i64(c_div), c_i64(c_mod), c_i64(a_div), c_i64(a_mod), c_i64(b_div), c_i64(b_mod),
            ],
            stream,
        )
        return
    if op == OpKind.DROPOUT:
        p = float(node.attrs.get("p", 0.1))
        inv_keep = 1.0 / (1.0 - p)
        salt = int(node.attrs.get("dropout_salt", 1))
        rng = ctx.get_rng_state()
        fn = ctx.get_csrc_fn(_DROPOUT_SRC, f"mt_dropout_fwd_{suffix}")
        ctx.drv.launch(
            fn, (_vec_blocks(n, out.dtype), 1, 1), (256, 1, 1),
            [c_ptr(ins[0].ptr), c_ptr(out.ptr), c_ptr(rng.ptr), c_u32(salt), c_f32(p), c_f32(inv_keep), c_i64(n)],
            stream,
        )
        return
    raise NotImplementedError(f"launch_extra_elem cannot handle {op}")


def launch_bwd_elementwise(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    fwd_name = str(node.attrs["fwd_op"])
    dy = ins[0]
    fwd_ins = ins[1:]
    n = dy.numel
    diff_indices = [int(k) for k in node.attrs.get("diff_indices", range(len(outs)))]
    grad_map = dict(zip(diff_indices, outs))
    drv = ctx.drv

    if fwd_name == "MUL":
        a, b = fwd_ins[0], fwd_ins[1]
        da, db = grad_map.get(0), grad_map.get(1)
        if dy.dtype == "bf16" and a.numel == n and b.numel == n and da is not None and db is not None:
            fn = ctx.get_csrc_fn(_UNARY_SRC, "mt_mul_bwd_bf16")
            drv.launch(
                fn, (cdiv(n, 1024), 1, 1), (256, 1, 1),
                [c_ptr(dy.ptr), c_ptr(a.ptr), c_ptr(b.ptr), c_ptr(da.ptr), c_ptr(db.ptr), c_i64(n)],
                stream,
            )
        else:
            suffix = "f32" if dy.dtype == "f32" else "bf16"
            a_div, a_mod = _bcast_div_mod(a.shape, dy.shape)
            b_div, b_mod = _bcast_div_mod(b.shape, dy.shape)
            fn = ctx.get_csrc_fn(_UNARY_SRC, f"mt_mul_bwd_bcast_{suffix}")
            drv.launch(
                fn, (cdiv(n, 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(dy.ptr), c_ptr(a.ptr), c_ptr(b.ptr),
                    c_ptr(da.ptr if da is not None else 0),
                    c_ptr(db.ptr if db is not None else 0),
                    c_i64(n), c_i64(a_div), c_i64(a_mod), c_i64(b_div), c_i64(b_mod),
                ],
                stream,
            )
        return

    if fwd_name == "DIV":
        a, b = fwd_ins[0], fwd_ins[1]
        da, db = grad_map.get(0), grad_map.get(1)
        suffix = "f32" if dy.dtype == "f32" else "bf16"
        a_div, a_mod = _bcast_div_mod(a.shape, dy.shape)
        b_div, b_mod = _bcast_div_mod(b.shape, dy.shape)
        fn = ctx.get_csrc_fn(_UNARY_SRC, f"mt_div_bwd_bcast_{suffix}")
        drv.launch(
            fn, (cdiv(n, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(dy.ptr), c_ptr(a.ptr), c_ptr(b.ptr),
                c_ptr(da.ptr if da is not None else 0),
                c_ptr(db.ptr if db is not None else 0),
                c_i64(n), c_i64(a_div), c_i64(a_mod), c_i64(b_div), c_i64(b_mod),
            ],
            stream,
        )
        return

    if fwd_name in ("MINIMUM", "MAXIMUM"):
        a, b = fwd_ins[0], fwd_ins[1]
        da, db = grad_map.get(0), grad_map.get(1)
        suffix = "f32" if dy.dtype == "f32" else "bf16"
        a_div, a_mod = _bcast_div_mod(a.shape, dy.shape)
        b_div, b_mod = _bcast_div_mod(b.shape, dy.shape)
        fn = ctx.get_csrc_fn(_CMP_WHERE_SRC, f"mt_minmax_bwd_{suffix}")
        drv.launch(
            fn, (_vec_blocks(n, dy.dtype), 1, 1), (256, 1, 1),
            [
                c_ptr(dy.ptr), c_ptr(a.ptr), c_ptr(b.ptr),
                c_ptr(da.ptr if da is not None else 0),
                c_ptr(db.ptr if db is not None else 0),
                c_i64(n), c_i64(a_div), c_i64(a_mod), c_i64(b_div), c_i64(b_mod),
                c_i32(1 if fwd_name == "MAXIMUM" else 0),
            ],
            stream,
        )
        return

    if fwd_name == "WHERE":
        cond = fwd_ins[0]
        da, db = grad_map.get(1), grad_map.get(2)
        suffix = "f32" if dy.dtype == "f32" else "bf16"
        c_div, c_mod = _bcast_div_mod(cond.shape, dy.shape)
        fn = ctx.get_csrc_fn(_CMP_WHERE_SRC, f"mt_where_bwd_{suffix}")
        drv.launch(
            fn, (_vec_blocks(n, dy.dtype), 1, 1), (256, 1, 1),
            [
                c_ptr(dy.ptr), c_ptr(cond.ptr), c_i32(1 if cond.dtype == "f32" else 0),
                c_ptr(da.ptr if da is not None else 0),
                c_ptr(db.ptr if db is not None else 0),
                c_i64(n), c_i64(c_div), c_i64(c_mod),
            ],
            stream,
        )
        return

    if fwd_name == "DROPOUT":
        p = float(node.attrs.get("p", 0.1))
        inv_keep = 1.0 / (1.0 - p)
        salt = int(node.attrs.get("dropout_salt", 1))
        rng = ctx.get_rng_state()
        suffix = "f32" if dy.dtype == "f32" else "bf16"
        fn = ctx.get_csrc_fn(_DROPOUT_SRC, f"mt_dropout_bwd_{suffix}")
        drv.launch(
            fn, (_vec_blocks(n, dy.dtype), 1, 1), (256, 1, 1),
            [c_ptr(dy.ptr), c_ptr(outs[0].ptr), c_ptr(rng.ptr), c_u32(salt), c_f32(p), c_f32(inv_keep), c_i64(n)],
            stream,
        )
        return

    if fwd_name in _ACT_NAME_MODES:
        if fwd_name == "POW":
            p1, p2 = float(node.attrs.get("exp", 2.0)), 0.0
        elif fwd_name == "CLAMP":
            p1, p2 = float(node.attrs.get("min", -1e9)), float(node.attrs.get("max", 1e9))
        else:
            p1, p2 = 0.0, 0.0
        fn = ctx.get_csrc_fn(_UNARY_SRC, "mt_unary_act_bwd_f32" if dy.dtype == "f32" else "mt_unary_act_bwd")
        drv.launch(
            fn, (_vec_blocks(n, dy.dtype), 1, 1), (256, 1, 1),
            [c_ptr(dy.ptr), c_ptr(fwd_ins[0].ptr), c_ptr(outs[0].ptr), c_i64(n), c_i32(_ACT_NAME_MODES[fwd_name]), c_f32(p1), c_f32(p2)],
            stream,
        )
        return

    if fwd_name == "CAST":
        launch_view_const_cast_accum(ctx, Node(node.id, OpKind.CAST, (), ()), [dy], [outs[0]], stream)
        return

    raise NotImplementedError(f"Standalone BWD_ELEMENTWISE for {fwd_name} not implemented")
