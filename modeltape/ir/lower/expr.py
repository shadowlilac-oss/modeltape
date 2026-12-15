"""Expression, binary-op, and call lowering for .tape AST -> SSA IRGraph."""

from __future__ import annotations

from typing import Any

from modeltape.dsl.ast_nodes import (
    Attr,
    BinOp,
    BoolLit,
    Call,
    Expr,
    FloatLit,
    Index,
    IntLit,
    ListLit,
    NoneLit,
    SliceExpr,
    StrLit,
    Ternary,
    TupleLit,
    UnaryOp,
    Var,
)
from modeltape.ir.graph import Value
from modeltape.ir.lower.builtins import BlockInstance, LowerError, emit_builtin
from modeltape.ir.ops import BUILTIN_CALL_MAP, OpKind

_UNHANDLED = object()


def _eval_scalar_binop(op: str, lv: Any, rv: Any) -> Any:
    """Evaluate a pure compile-time scalar binary expression."""
    match op:
        case "+": return lv + rv
        case "-": return lv - rv
        case "*": return lv * rv
        case "/": return lv / rv
        case "//": return lv // rv
        case "%": return lv % rv
        case "**": return lv ** rv
        case "==": return lv == rv
        case "!=": return lv != rv
        case "<": return lv < rv
        case "<=": return lv <= rv
        case ">": return lv > rv
        case ">=": return lv >= rv
        case "and": return lv and rv
        case "or": return lv or rv
        case "in": return lv in rv
        case "not_in": return lv not in rv
    raise LowerError(f"Unknown scalar op {op!r}")


def _emit_scalar_tensor_binop(lowerer: Any, op: str, lv: Any, rv: Any) -> Any:
    """Lower scalar-tensor ops into SCALE / POW / ADD / NEG / DIV with identity folding."""
    recomp = lowerer._cur_recomp()
    stage = lowerer._cur_stage()

    if isinstance(lv, Value) and not isinstance(rv, Value):
        rv_f = float(rv)
        if op == "*":
            if rv_f == 1.0:
                return lv
            return lowerer.graph.emit(
                OpKind.SCALE, (lv,), [("scale", (), lv.dtype)],
                attrs={"scale": rv_f}, recompute_group=recomp, stage=stage,
            ).outputs[0]
        if op == "/":
            if rv_f == 1.0:
                return lv
            return lowerer.graph.emit(
                OpKind.SCALE, (lv,), [("scale", (), lv.dtype)],
                attrs={"scale": 1.0 / rv_f}, recompute_group=recomp, stage=stage,
            ).outputs[0]
        if op == "**":
            return lowerer.graph.emit(
                OpKind.POW, (lv,), [("pow", (), lv.dtype)],
                attrs={"exp": rv_f}, recompute_group=recomp, stage=stage,
            ).outputs[0]
        if op in ("+", "-"):
            val = rv_f if op == "+" else -rv_f
            if val == 0.0:
                return lv
            c = lowerer.graph.emit(
                OpKind.CONSTANT, (), [("const", (), lv.dtype)],
                attrs={"value": val}, recompute_group=recomp, stage=stage,
            ).outputs[0]
            return lowerer.graph.emit(
                OpKind.ADD, (lv, c), [("add", (), lv.dtype)],
                recompute_group=recomp, stage=stage,
            ).outputs[0]
        if op in ("<", "<=", ">", ">=", "==", "!="):
            c = lowerer.graph.emit(
                OpKind.CONSTANT, (), [("const", (), lv.dtype)],
                attrs={"value": rv_f}, recompute_group=recomp, stage=stage,
            ).outputs[0]
            return emit_binop(lowerer, op, lv, c)
        return _UNHANDLED

    if not isinstance(lv, Value) and isinstance(rv, Value):
        lv_f = float(lv)
        if op in ("<", "<=", ">", ">=", "==", "!="):
            c = lowerer.graph.emit(
                OpKind.CONSTANT, (), [("const", (), rv.dtype)],
                attrs={"value": lv_f}, recompute_group=recomp, stage=stage,
            ).outputs[0]
            return emit_binop(lowerer, op, c, rv)
        if op == "*":
            if lv_f == 1.0:
                return rv
            return lowerer.graph.emit(
                OpKind.SCALE, (rv,), [("scale", (), rv.dtype)],
                attrs={"scale": lv_f}, recompute_group=recomp, stage=stage,
            ).outputs[0]
        if op == "+":
            if lv_f == 0.0:
                return rv
            return emit_binop(lowerer, "+", rv, lv)
        if op == "-":
            neg_rv = lowerer.graph.emit(
                OpKind.NEG, (rv,), [("neg", (), rv.dtype)],
                recompute_group=recomp, stage=stage,
            ).outputs[0]
            if lv_f == 0.0:
                return neg_rv
            return emit_binop(lowerer, "+", neg_rv, lv)
        if op == "/":
            c = lowerer.graph.emit(
                OpKind.CONSTANT, (), [("const", (), rv.dtype)],
                attrs={"value": lv_f}, recompute_group=recomp, stage=stage,
            ).outputs[0]
            return lowerer.graph.emit(
                OpKind.DIV, (c, rv), [("div", (), rv.dtype)],
                recompute_group=recomp, stage=stage,
            ).outputs[0]
        return _UNHANDLED

    return _UNHANDLED


def emit_binop(lowerer: Any, op: str, lv: Any, rv: Any) -> Any:
    """Lower compile-time scalar, scalar-tensor, or tensor-tensor binary operations."""
    if not isinstance(lv, Value) and not isinstance(rv, Value):
        return _eval_scalar_binop(op, lv, rv)

    res = _emit_scalar_tensor_binop(lowerer, op, lv, rv)
    if res is not _UNHANDLED:
        return res

    # Tensor-tensor binary ops (auto-promote mixed bf16/f32 via explicit CAST so kernels never mix dtypes!)
    assert isinstance(lv, Value) and isinstance(rv, Value)
    tmap = {
        "+": OpKind.ADD, "-": OpKind.SUB, "*": OpKind.MUL, "/": OpKind.DIV,
        "<": OpKind.LT, "<=": OpKind.LE, ">": OpKind.GT, ">=": OpKind.GE,
        "==": OpKind.EQ, "!=": OpKind.NE,
    }
    if op not in tmap:
        raise LowerError(f"Unsupported tensor binary op {op!r}")
    out_dt = "f32" if ("f32" in (lv.dtype, rv.dtype)) else lv.dtype
    recomp = lowerer._cur_recomp()
    stage = lowerer._cur_stage()
    if lv.dtype != out_dt:
        lv = lowerer.graph.emit(
            OpKind.CAST, (lv,), [("cast", (), out_dt)],
            attrs={"dtype": out_dt}, recompute_group=recomp, stage=stage,
        ).outputs[0]
    if rv.dtype != out_dt:
        rv = lowerer.graph.emit(
            OpKind.CAST, (rv,), [("cast", (), out_dt)],
            attrs={"dtype": out_dt}, recompute_group=recomp, stage=stage,
        ).outputs[0]
    return lowerer.graph.emit(
        tmap[op], (lv, rv), [(tmap[op].name.lower(), (), out_dt)],
        recompute_group=recomp, stage=stage,
    ).outputs[0]


def eval_expr(lowerer: Any, expr: Expr, env: dict[str, Any]) -> Any:
    """Symbolically evaluate a .tape AST expression into a Python constant or SSA Value."""
    if isinstance(expr, IntLit):
        return expr.value
    if isinstance(expr, FloatLit):
        return expr.value
    if isinstance(expr, BoolLit):
        return expr.value
    if isinstance(expr, StrLit):
        return expr.value
    if isinstance(expr, NoneLit):
        return None
    if isinstance(expr, Var):
        if expr.name in env:
            return env[expr.name]
        if expr.name in lowerer.consts:
            return lowerer.consts[expr.name]
        raise LowerError(f"Undefined identifier {expr.name!r}")
    if isinstance(expr, ListLit):
        return [eval_expr(lowerer, e, env) for e in expr.items]
    if isinstance(expr, TupleLit):
        return tuple(eval_expr(lowerer, e, env) for e in expr.items)
    if isinstance(expr, Ternary):
        c = bool(lowerer.eval_const(expr.cond, env))
        return eval_expr(lowerer, expr.then_expr if c else expr.else_expr, env)
    if isinstance(expr, UnaryOp):
        v = eval_expr(lowerer, expr.operand, env)
        if isinstance(v, Value):
            if expr.op == "-":
                return lowerer.graph.emit(
                    OpKind.NEG, (v,), [("neg", (), v.dtype)],
                    recompute_group=lowerer._cur_recomp(), stage=lowerer._cur_stage(),
                ).outputs[0]
            if expr.op == "+":
                return v
            raise LowerError(f"Unsupported unary op {expr.op!r} on tensor")
        if expr.op == "-":
            return -v
        if expr.op == "+":
            return +v
        if expr.op == "not":
            return not v
    if isinstance(expr, BinOp):
        lv = eval_expr(lowerer, expr.left, env)
        rv = eval_expr(lowerer, expr.right, env)
        return emit_binop(lowerer, expr.op, lv, rv)
    if isinstance(expr, Attr):
        obj = eval_expr(lowerer, expr.obj, env)
        if isinstance(obj, BlockInstance):
            if expr.name in obj.params:
                return obj.params[expr.name]
            if expr.name in obj.fields:
                return obj.fields[expr.name]
            if expr.name in obj.tparams:
                return obj.tparams[expr.name]
            return (obj, lowerer._find_method(obj.block_def, expr.name))
        return (obj, expr.name)  # method reference on Value (e.g. x.view)
    if isinstance(expr, Index):
        obj = eval_expr(lowerer, expr.obj, env)
        if isinstance(obj, (list, tuple)):
            ix0 = expr.indices[0]
            if isinstance(ix0, SliceExpr):
                s0 = None if ix0.start is None else int(lowerer.eval_const(ix0.start, env))
                s1 = None if ix0.stop is None else int(lowerer.eval_const(ix0.stop, env))
                return obj[s0:s1]
            idx = int(lowerer.eval_const(ix0, env))
            return obj[idx]
        if isinstance(obj, Value):
            slices = []
            for ix in expr.indices:
                if isinstance(ix, SliceExpr):
                    s0 = None if ix.start is None else int(lowerer.eval_const(ix.start, env))
                    s1 = None if ix.stop is None else int(lowerer.eval_const(ix.stop, env))
                    slices.append((s0, s1))
                else:
                    k = int(lowerer.eval_const(ix, env))
                    slices.append((k, k + 1))
            return lowerer.graph.emit(
                OpKind.SLICE, (obj,), [("slice", (), obj.dtype)],
                attrs={"slices": slices},
                recompute_group=lowerer._cur_recomp(), stage=lowerer._cur_stage(),
            ).outputs[0]
        raise LowerError(f"Cannot index object {obj!r}")
    if isinstance(expr, Call):
        return eval_call(lowerer, expr, env)

    raise LowerError(f"Unsupported expression: {expr!r}")


def eval_call(lowerer: Any, call: Call, env: dict[str, Any]) -> Any:
    """Lower a call expression (builtin op, top-level fn, block method, or tensor view/transpose)."""
    # 1. Builtin op by direct identifier
    if isinstance(call.callee, Var) and call.callee.name in BUILTIN_CALL_MAP:
        return emit_builtin(lowerer, call.callee.name, call.args, call.kwargs, env)

    # 2. Pure top-level `fn` call
    if isinstance(call.callee, Var) and call.callee.name in lowerer.funcs:
        fdef = lowerer.funcs[call.callee.name]
        tvals = lowerer._bind_template_params(fdef.template_params, call.type_args, env)
        return lowerer._call_method(fdef, None, tvals, call.args, call.kwargs, env)

    # 3. Evaluate callee (BlockInstance, (BlockInstance, MethodDef), or (Value, method_name))
    target = eval_expr(lowerer, call.callee, env)
    if isinstance(target, BlockInstance):
        fwd = lowerer._find_method(target.block_def, "forward")
        return lowerer._call_method(fwd, target, target.tparams, call.args, call.kwargs, env)
    if isinstance(target, tuple) and len(target) == 2 and isinstance(target[0], BlockInstance):
        inst, mdef = target
        return lowerer._call_method(mdef, inst, inst.tparams, call.args, call.kwargs, env)
    if isinstance(target, tuple) and len(target) == 2 and isinstance(target[0], Value):
        val, mname = target
        if mname in ("view", "reshape"):
            shape = tuple(int(lowerer.eval_const(a, env)) for a in call.args)
            return lowerer.graph.emit(
                OpKind.VIEW, (val,), [("view", shape, val.dtype)],
                attrs={"shape": shape},
                recompute_group=lowerer._cur_recomp(), stage=lowerer._cur_stage(),
            ).outputs[0]
        if mname == "transpose":
            d0 = int(lowerer.eval_const(call.args[0], env))
            d1 = int(lowerer.eval_const(call.args[1], env))
            return lowerer.graph.emit(
                OpKind.TRANSPOSE, (val,), [("transpose", (), val.dtype)],
                attrs={"dim0": d0, "dim1": d1},
                recompute_group=lowerer._cur_recomp(), stage=lowerer._cur_stage(),
            ).outputs[0]
        raise LowerError(f"Unknown tensor method {mname!r}")

    raise LowerError(f"Uncallable target: {call.callee!r}")
