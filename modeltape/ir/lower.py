"""Lower .tape AST -> flat SSA IRGraph (handles generics, loops, shared looped blocks, @recompute, @stage)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from modeltape.dsl.ast_nodes import (
    AssignStmt,
    Attr,
    BinOp,
    BlockDef,
    BoolLit,
    Call,
    Decorator,
    Expr,
    ExprStmt,
    FloatLit,
    ForStmt,
    IfStmt,
    Index,
    IntLit,
    ListComp,
    ListLit,
    MethodDef,
    NoneLit,
    Program,
    RangeExpr,
    ReturnStmt,
    SliceExpr,
    Stmt,
    StrLit,
    TensorType,
    Ternary,
    TupleLit,
    UnaryOp,
    Var,
)
from modeltape.ir.graph import IRGraph, Value
from modeltape.ir.ops import BUILTIN_CALL_MAP, OpKind


class LowerError(RuntimeError):
    pass


@dataclass
class BlockInstance:
    """Instantiated stateful block owning concrete parameter Values (reused across loops!)."""
    block_def: BlockDef
    prefix: str
    tparams: dict[str, Any]
    params: dict[str, Value] = field(default_factory=dict)
    fields: dict[str, Any] = field(default_factory=dict)


class _Lowerer:
    def __init__(self, prog: Program, model_name: str | None, overrides: dict[str, Any]) -> None:
        self.prog = prog
        self.consts: dict[str, Any] = {}
        self.blocks: dict[str, BlockDef] = {b.name: b for b in prog.blocks}
        self.funcs: dict[str, MethodDef] = {f.name: f for f in prog.functions}
        self.models: dict[str, BlockDef] = {m.name: m for m in prog.models}
        self.overrides = dict(overrides)
        self.recompute_stack: list[str] = []
        self.stage_stack: list[int] = [0]
        self._recomp_counter = 0

        if not self.models:
            raise LowerError(f"No 'model' definition found in {prog.filename}")
        if model_name is None:
            self.target_model = prog.models[-1]
        elif model_name in self.models:
            self.target_model = self.models[model_name]
        else:
            raise LowerError(f"Model {model_name!r} not found (available: {list(self.models)})")

        self.graph = IRGraph(name=self.target_model.name)

    def lower(self) -> IRGraph:
        # 1. Evaluate top-level constants
        for c in self.prog.consts:
            self.consts[c.name] = self.eval_const(c.value, self.consts)
        self.consts.update(self.overrides)

        # 2. Instantiate top-level model (allocates its params & sub-block instances once!)
        mdef = self.target_model
        tvals = self._bind_template_params(mdef.template_params, (), self.consts, allow_override=True)
        model_inst = self._instantiate_block(mdef, prefix="", tvals=tvals)

        # 3. Find forward method & bind symbolic inputs
        fwd = self._find_method(mdef, "forward")
        env: dict[str, Any] = {**self.consts, **model_inst.tparams, **model_inst.params, **model_inst.fields}
        # Populate symbolic input dimension overrides (e.g. T=4096, N=1)
        for arg in fwd.args:
            if arg.type_spec is None:
                raise LowerError(f"Model forward arg {arg.name!r} must have a tensor type annotation")
            assert isinstance(arg.type_spec, TensorType)
            shape = tuple(int(self.eval_const(d, env)) for d in arg.type_spec.dims)
            env[arg.name] = self.graph.add_input(arg.name, shape, arg.type_spec.dtype)

        # 4. Execute forward body symbolically -> flat SSA graph
        ret = self._exec_stmts(fwd.body, env, scope_prefix="")
        if ret is None:
            raise LowerError(f"Model {mdef.name}.forward must return at least one Value")
        if isinstance(ret, Value):
            self.graph.outputs = [ret]
        elif isinstance(ret, tuple):
            self.graph.outputs = [v for v in ret if isinstance(v, Value)]
        else:
            raise LowerError(f"Model forward returned non-tensor value: {ret!r}")
        return self.graph

    # --- Block instantiation ---

    def _bind_template_params(
        self,
        tparams,
        type_args: tuple[tuple[str | None, Expr], ...],
        env: dict[str, Any],
        allow_override: bool = False,
    ) -> dict[str, Any]:
        bound: dict[str, Any] = {}
        pos_idx = 0
        for name, expr in type_args:
            if name is None:
                if pos_idx >= len(tparams):
                    raise LowerError("Too many positional template arguments")
                bound[tparams[pos_idx].name] = self.eval_const(expr, env)
                pos_idx += 1
            else:
                bound[name] = self.eval_const(expr, env)
        for tp in tparams:
            if tp.name in bound:
                continue
            if allow_override and tp.name in self.overrides:
                bound[tp.name] = self.overrides[tp.name]
            elif tp.default is not None:
                bound[tp.name] = self.eval_const(tp.default, {**env, **bound})
            else:
                raise LowerError(f"Missing template parameter {tp.name!r}")
        return bound

    def _instantiate_block(self, bdef: BlockDef, prefix: str, tvals: dict[str, Any]) -> BlockInstance:
        inst = BlockInstance(block_def=bdef, prefix=prefix, tparams=tvals)
        env: dict[str, Any] = {**self.consts, **tvals}

        # Weights declared directly on this block
        for wd in bdef.weights:
            shape = tuple(int(self.eval_const(d, env)) for d in wd.type_spec.dims)
            full_name = f"{prefix}.{wd.name}" if prefix else wd.name
            alias = f"{prefix}.{wd.alias}" if (wd.alias and prefix) else wd.alias
            pval = self.graph.add_param(full_name, shape, wd.type_spec.dtype, alias=alias, init=wd.init)
            inst.params[wd.name] = pval
            env[wd.name] = pval

        # Sub-block fields (e.g. `layers = [LlamaLayer<D=D>() for _ in 0..L]`, `core = [...]`)
        for fd in bdef.fields:
            fprefix = f"{prefix}.{fd.name}" if prefix else fd.name
            val = self._eval_field_init(fd.value, env, fprefix)
            inst.fields[fd.name] = val
            env[fd.name] = val

        return inst

    def _eval_field_init(self, expr: Expr, env: dict[str, Any], prefix: str) -> Any:
        if isinstance(expr, ListComp):
            it = self._eval_iterable(expr.iterable, env)
            items = []
            for idx, item in enumerate(it):
                sub_env = {**env, expr.var: item}
                items.append(self._eval_field_init(expr.elem, sub_env, f"{prefix}.{idx}"))
            return items
        if isinstance(expr, ListLit):
            return [self._eval_field_init(e, env, f"{prefix}.{i}") for i, e in enumerate(expr.items)]
        if isinstance(expr, Ternary):
            cond = bool(self.eval_const(expr.cond, env))
            return self._eval_field_init(expr.then_expr if cond else expr.else_expr, env, prefix)
        if isinstance(expr, Call) and isinstance(expr.callee, Var) and expr.callee.name in self.blocks:
            bdef = self.blocks[expr.callee.name]
            tvals = self._bind_template_params(bdef.template_params, expr.type_args, env)
            return self._instantiate_block(bdef, prefix=prefix, tvals=tvals)
        return self.eval_const(expr, env)

    def _find_method(self, bdef: BlockDef, name: str) -> MethodDef:
        for m in bdef.methods:
            if m.name == name:
                return m
        raise LowerError(f"Block {bdef.name!r} has no method {name!r}")

    # --- Statement execution ---

    def _exec_stmts(self, stmts: tuple[Stmt, ...], env: dict[str, Any], scope_prefix: str) -> Any:
        for st in stmts:
            res = self._exec_stmt(st, env, scope_prefix)
            if res is not None:
                return res
        return None

    def _exec_stmt(self, st: Stmt, env: dict[str, Any], scope_prefix: str) -> Any:
        if isinstance(st, ReturnStmt):
            return None if st.value is None else self._eval(st.value, env)

        if isinstance(st, ExprStmt):
            self._eval(st.expr, env)
            return None

        if isinstance(st, AssignStmt):
            val = self._eval(st.value, env)
            if st.op == "=":
                if len(st.targets) == 1:
                    env[st.targets[0]] = val
                else:
                    if not isinstance(val, (tuple, list)) or len(val) != len(st.targets):
                        raise LowerError(f"Cannot unpack {val!r} into {st.targets}")
                    for t, v in zip(st.targets, val):
                        env[t] = v
            else:
                tgt = st.targets[0]
                lhs = env[tgt]
                op_map = {"+=": "+", "-=": "-", "*=": "*"}
                env[tgt] = self._emit_binop(op_map[st.op], lhs, val)
            return None

        if isinstance(st, IfStmt):
            for cond, body in st.branches:
                if bool(self.eval_const(cond, env)):
                    return self._exec_stmts(body, env, scope_prefix)
            if st.else_body:
                return self._exec_stmts(st.else_body, env, scope_prefix)
            return None

        if isinstance(st, ForStmt):
            it = self._eval_iterable(st.iterable, env)
            has_recomp = any(d.name == "recompute" for d in st.decorators)
            stage_dec = next((d for d in st.decorators if d.name == "stage"), None)
            if stage_dec and stage_dec.args:
                self.stage_stack.append(int(self.eval_const(stage_dec.args[0], env)))
            try:
                for idx, item in enumerate(it):
                    if len(st.vars) == 1:
                        env[st.vars[0]] = item
                    else:
                        if not isinstance(item, tuple) or len(item) != len(st.vars):
                            raise LowerError(f"Cannot unpack loop item {item!r} into {st.vars}")
                        for vn, vv in zip(st.vars, item):
                            env[vn] = vv
                    if has_recomp:
                        self._recomp_counter += 1
                        self.recompute_stack.append(f"recomp_{self._recomp_counter}")
                    try:
                        res = self._exec_stmts(st.body, env, f"{scope_prefix}_{idx}")
                        if res is not None:
                            return res
                    finally:
                        if has_recomp:
                            self.recompute_stack.pop()
            finally:
                if stage_dec and stage_dec.args:
                    self.stage_stack.pop()
            return None

        raise LowerError(f"Unsupported statement: {st!r}")

    def _eval_iterable(self, expr: Expr, env: dict[str, Any]) -> list[Any]:
        if isinstance(expr, RangeExpr):
            a = int(self.eval_const(expr.start, env))
            b = int(self.eval_const(expr.stop, env))
            return list(range(a, b))
        if isinstance(expr, Call) and isinstance(expr.callee, Var) and expr.callee.name == "enumerate":
            inner = self._eval_iterable(expr.args[0], env)
            return list(enumerate(inner))
        val = self._eval(expr, env)
        if isinstance(val, (list, tuple)):
            return list(val)
        raise LowerError(f"Non-iterable expression in 'for': {val!r}")

    # --- Expression evaluation ---

    def eval_const(self, expr: Expr, env: dict[str, Any]) -> Any:
        val = self._eval(expr, env)
        if isinstance(val, Value):
            raise LowerError(f"Expected compile-time constant, got tensor Value {val!r}")
        return val

    def _cur_recomp(self) -> str | None:
        return self.recompute_stack[-1] if self.recompute_stack else None

    def _cur_stage(self) -> int:
        return self.stage_stack[-1]

    def _eval(self, expr: Expr, env: dict[str, Any]) -> Any:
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
            if expr.name in self.consts:
                return self.consts[expr.name]
            raise LowerError(f"Undefined identifier {expr.name!r}")
        if isinstance(expr, ListLit):
            return [self._eval(e, env) for e in expr.items]
        if isinstance(expr, TupleLit):
            return tuple(self._eval(e, env) for e in expr.items)
        if isinstance(expr, Ternary):
            c = bool(self.eval_const(expr.cond, env))
            return self._eval(expr.then_expr if c else expr.else_expr, env)
        if isinstance(expr, UnaryOp):
            v = self._eval(expr.operand, env)
            if isinstance(v, Value):
                if expr.op == "-":
                    return self.graph.emit(
                        OpKind.NEG, (v,), [("neg", (), v.dtype)],
                        recompute_group=self._cur_recomp(), stage=self._cur_stage(),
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
            lv = self._eval(expr.left, env)
            rv = self._eval(expr.right, env)
            return self._emit_binop(expr.op, lv, rv)
        if isinstance(expr, Attr):
            obj = self._eval(expr.obj, env)
            if isinstance(obj, BlockInstance):
                if expr.name in obj.params:
                    return obj.params[expr.name]
                if expr.name in obj.fields:
                    return obj.fields[expr.name]
                if expr.name in obj.tparams:
                    return obj.tparams[expr.name]
                return (obj, self._find_method(obj.block_def, expr.name))
            return (obj, expr.name)  # method reference on Value (e.g. x.view)
        if isinstance(expr, Index):
            obj = self._eval(expr.obj, env)
            if isinstance(obj, (list, tuple)):
                idx = int(self.eval_const(expr.indices[0], env))
                return obj[idx]
            if isinstance(obj, Value):
                slices = []
                for ix in expr.indices:
                    if isinstance(ix, SliceExpr):
                        s0 = None if ix.start is None else int(self.eval_const(ix.start, env))
                        s1 = None if ix.stop is None else int(self.eval_const(ix.stop, env))
                        slices.append((s0, s1))
                    else:
                        k = int(self.eval_const(ix, env))
                        slices.append((k, k + 1))
                return self.graph.emit(
                    OpKind.SLICE, (obj,), [("slice", (), obj.dtype)],
                    attrs={"slices": slices},
                    recompute_group=self._cur_recomp(), stage=self._cur_stage(),
                ).outputs[0]
            raise LowerError(f"Cannot index object {obj!r}")
        if isinstance(expr, Call):
            return self._eval_call(expr, env)

        raise LowerError(f"Unsupported expression: {expr!r}")

    def _emit_binop(self, op: str, lv: Any, rv: Any) -> Any:
        # Pure compile-time arithmetic/logic
        if not isinstance(lv, Value) and not isinstance(rv, Value):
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

        # Scalar-tensor ops -> SCALE / POW / ADD / SUB / MUL / DIV
        if isinstance(lv, Value) and not isinstance(rv, Value):
            if op == "*":
                return self.graph.emit(
                    OpKind.SCALE, (lv,), [("scale", (), lv.dtype)],
                    attrs={"scale": float(rv)},
                    recompute_group=self._cur_recomp(), stage=self._cur_stage(),
                ).outputs[0]
            if op == "/":
                return self.graph.emit(
                    OpKind.SCALE, (lv,), [("scale", (), lv.dtype)],
                    attrs={"scale": 1.0 / float(rv)},
                    recompute_group=self._cur_recomp(), stage=self._cur_stage(),
                ).outputs[0]
            if op == "**":
                return self.graph.emit(
                    OpKind.POW, (lv,), [("pow", (), lv.dtype)],
                    attrs={"exp": float(rv)},
                    recompute_group=self._cur_recomp(), stage=self._cur_stage(),
                ).outputs[0]
            if op in ("+", "-"):
                c = self.graph.emit(
                    OpKind.CONSTANT, (), [("const", (1,), lv.dtype)],
                    attrs={"value": float(rv) if op == "+" else -float(rv)},
                    recompute_group=self._cur_recomp(), stage=self._cur_stage(),
                ).outputs[0]
                return self.graph.emit(
                    OpKind.ADD, (lv, c), [("add", (), lv.dtype)],
                    recompute_group=self._cur_recomp(), stage=self._cur_stage(),
                ).outputs[0]
        if not isinstance(lv, Value) and isinstance(rv, Value):
            if op == "*":
                return self.graph.emit(
                    OpKind.SCALE, (rv,), [("scale", (), rv.dtype)],
                    attrs={"scale": float(lv)},
                    recompute_group=self._cur_recomp(), stage=self._cur_stage(),
                ).outputs[0]
            if op == "+":
                return self._emit_binop("+", rv, lv)

        # Tensor-tensor binary ops
        assert isinstance(lv, Value) and isinstance(rv, Value)
        tmap = {"+": OpKind.ADD, "-": OpKind.SUB, "*": OpKind.MUL, "/": OpKind.DIV}
        if op not in tmap:
            raise LowerError(f"Unsupported tensor binary op {op!r}")
        return self.graph.emit(
            tmap[op], (lv, rv), [(tmap[op].name.lower(), (), lv.dtype)],
            recompute_group=self._cur_recomp(), stage=self._cur_stage(),
        ).outputs[0]

    def _eval_call(self, call: Call, env: dict[str, Any]) -> Any:
        # 1. Builtin op by direct identifier
        if isinstance(call.callee, Var) and call.callee.name in BUILTIN_CALL_MAP:
            return self._emit_builtin(call.callee.name, call.args, call.kwargs, env)

        # 2. Pure top-level `fn` call
        if isinstance(call.callee, Var) and call.callee.name in self.funcs:
            fdef = self.funcs[call.callee.name]
            tvals = self._bind_template_params(fdef.template_params, call.type_args, env)
            return self._call_method(fdef, None, tvals, call.args, call.kwargs, env)

        # 3. Evaluate callee (BlockInstance, (BlockInstance, MethodDef), or (Value, method_name))
        target = self._eval(call.callee, env)
        if isinstance(target, BlockInstance):
            fwd = self._find_method(target.block_def, "forward")
            return self._call_method(fwd, target, target.tparams, call.args, call.kwargs, env)
        if isinstance(target, tuple) and len(target) == 2 and isinstance(target[0], BlockInstance):
            inst, mdef = target
            return self._call_method(mdef, inst, inst.tparams, call.args, call.kwargs, env)
        if isinstance(target, tuple) and len(target) == 2 and isinstance(target[0], Value):
            val, mname = target
            if mname in ("view", "reshape"):
                shape = tuple(int(self.eval_const(a, env)) for a in call.args)
                return self.graph.emit(
                    OpKind.VIEW, (val,), [("view", shape, val.dtype)],
                    attrs={"shape": shape},
                    recompute_group=self._cur_recomp(), stage=self._cur_stage(),
                ).outputs[0]
            if mname == "transpose":
                d0 = int(self.eval_const(call.args[0], env))
                d1 = int(self.eval_const(call.args[1], env))
                return self.graph.emit(
                    OpKind.TRANSPOSE, (val,), [("transpose", (), val.dtype)],
                    attrs={"dim0": d0, "dim1": d1},
                    recompute_group=self._cur_recomp(), stage=self._cur_stage(),
                ).outputs[0]
            raise LowerError(f"Unknown tensor method {mname!r}")

        raise LowerError(f"Uncallable target: {call.callee!r}")

    def _call_method(
        self,
        mdef: MethodDef,
        inst: BlockInstance | None,
        tvals: dict[str, Any],
        args: tuple[Expr, ...],
        kwargs: tuple[tuple[str, Expr], ...],
        caller_env: dict[str, Any],
    ) -> Any:
        eval_args = [self._eval(a, caller_env) for a in args]
        eval_kw = {k: self._eval(v, caller_env) for k, v in kwargs}
        local_env: dict[str, Any] = {**self.consts, **tvals}
        if inst is not None:
            local_env.update(inst.params)
            local_env.update(inst.fields)

        for i, pa in enumerate(mdef.args):
            if i < len(eval_args):
                local_env[pa.name] = eval_args[i]
            elif pa.name in eval_kw:
                local_env[pa.name] = eval_kw[pa.name]
            elif pa.default is not None:
                local_env[pa.name] = self._eval(pa.default, local_env)
            else:
                raise LowerError(f"Missing argument {pa.name!r} to {mdef.name}")

        has_recomp = any(d.name == "recompute" for d in mdef.decorators) or (
            inst is not None and any(d.name == "recompute" for d in inst.block_def.decorators)
        )
        if has_recomp:
            self._recomp_counter += 1
            self.recompute_stack.append(f"recomp_{self._recomp_counter}")
        try:
            prefix = inst.prefix if inst is not None else mdef.name
            return self._exec_stmts(mdef.body, local_env, scope_prefix=prefix)
        finally:
            if has_recomp:
                self.recompute_stack.pop()

    def _emit_builtin(
        self,
        name: str,
        args: tuple[Expr, ...],
        kwargs: tuple[tuple[str, Expr], ...],
        env: dict[str, Any],
    ) -> Any:
        op = BUILTIN_CALL_MAP[name]
        in_vals: list[Value] = []
        attrs: dict[str, Any] = {}

        # Separate tensor Value arguments from compile-time scalar/list attributes
        pos_eval = [self._eval(a, env) for a in args]
        kw_eval = {k: self._eval(v, env) for k, v in kwargs}

        for idx, item in enumerate(pos_eval):
            if isinstance(item, Value):
                in_vals.append(item)
            elif isinstance(item, list) and item and all(isinstance(x, Value) for x in item):
                in_vals.extend(item)
                attrs[f"_list_arg_{idx}"] = len(item)
            else:
                attrs[f"_pos_{idx}"] = item

        # Keep keyword tensor Values in deterministic input order + record their names in attrs
        kw_tensor_keys: list[str] = []
        for k, v in kw_eval.items():
            if isinstance(v, Value):
                kw_tensor_keys.append(k)
                in_vals.append(v)
            elif v is not None:
                attrs[k] = v
        if kw_tensor_keys:
            attrs["_kw_tensors"] = kw_tensor_keys

        # Multi-output builtins
        if op == OpKind.SPLIT:
            sizes = attrs.get("_pos_1") or attrs.get("sizes")
            if not isinstance(sizes, (list, tuple)):
                raise LowerError("split(x, [s0, s1, ...]) requires a constant list of sizes")
            attrs["sizes"] = [int(s) for s in sizes]
            attrs.pop("_pos_1", None)
            out_specs = [(f"split_{i}", (), in_vals[0].dtype) for i in range(len(sizes))]
            return self.graph.emit(
                op, in_vals, out_specs, attrs,
                recompute_group=self._cur_recomp(), stage=self._cur_stage(),
            ).outputs

        if op == OpKind.ROPE and len(in_vals) >= 3 and in_vals[1].dtype == in_vals[0].dtype:
            # Dual rope(q, k, pos) convenience!
            out_specs = [("q_rope", (), in_vals[0].dtype), ("k_rope", (), in_vals[1].dtype)]
            return self.graph.emit(
                op, in_vals, out_specs, attrs,
                recompute_group=self._cur_recomp(), stage=self._cur_stage(),
            ).outputs

        if op == OpKind.CE:
            out_specs = [("loss", (), "f32")]
        elif op == OpKind.SPARSE_INDEX:
            out_specs = [("indices", (), "i32")]
        elif op == OpKind.CAST:
            dt = str(attrs.get("dtype") or attrs.get("_pos_1") or "bf16")
            attrs["dtype"] = dt
            out_specs = [("cast", (), dt)]
        else:
            dt = in_vals[0].dtype if in_vals else "bf16"
            if op == OpKind.EMBED and len(in_vals) >= 2:
                dt = in_vals[1].dtype
            out_specs = [(name, (), dt)]

        nd = self.graph.emit(
            op, in_vals, out_specs, attrs,
            recompute_group=self._cur_recomp(), stage=self._cur_stage(),
        )
        return nd.outputs[0]


def lower_program(
    prog: Program,
    model_name: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> IRGraph:
    """Lower a parsed .tape Program into a flat SSA IRGraph."""
    return _Lowerer(prog, model_name, overrides or {}).lower()
