"""Lower .tape AST -> flat SSA IRGraph (handles generics, loops, shared looped blocks, @recompute, @stage)."""

from __future__ import annotations

from typing import Any

from modeltape.dsl.ast_nodes import (
    AssignStmt,
    BlockDef,
    Call,
    Expr,
    ExprStmt,
    ForStmt,
    IfStmt,
    ListComp,
    ListLit,
    MethodDef,
    Program,
    RangeExpr,
    ReturnStmt,
    Stmt,
    TensorType,
    Ternary,
    Var,
)
from modeltape.ir.graph import IRGraph, Value
from modeltape.ir.lower.builtins import BlockInstance, LowerError, emit_builtin
from modeltape.ir.lower.expr import emit_binop, eval_call, eval_expr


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
        self._dropout_salt = 0

        if not self.models:
            raise LowerError(f"No 'model' definition found in {prog.filename}")
        if model_name is None:
            self.target_model = prog.models[-1]
        elif model_name in self.models:
            self.target_model = self.models[model_name]
        else:
            raise LowerError(f"Model {model_name!r} not found (available: {list(self.models)})")

        self.graph = IRGraph(name=self.target_model.name)

    def next_dropout_salt(self) -> int:
        self._dropout_salt += 1
        return self._dropout_salt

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
        # Populate symbolic input dimension overrides (e.g. T=4096, N=1, MAX_DOCS=0)
        for arg in fwd.args:
            if arg.type_spec is None:
                if arg.default is not None:
                    env[arg.name] = self._eval(arg.default, env)
                    continue
                raise LowerError(f"Model forward arg {arg.name!r} must have a tensor type annotation")
            assert isinstance(arg.type_spec, TensorType)
            shape = tuple(int(self.eval_const(d, env)) for d in arg.type_spec.dims)
            if any(d <= 0 for d in shape):
                if arg.default is not None:
                    env[arg.name] = self._eval(arg.default, env)
                    continue
                raise LowerError(f"Model forward arg {arg.name!r} has non-positive shape {shape}")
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

        # Weights & non-grad buffers declared directly on this block
        for wd in bdef.weights:
            shape = tuple(int(self.eval_const(d, env)) for d in wd.type_spec.dims)
            full_name = f"{prefix}.{wd.name}" if prefix else wd.name
            alias = f"{prefix}.{wd.alias}" if (wd.alias and prefix) else wd.alias
            pval = self.graph.add_param(
                full_name, shape, wd.type_spec.dtype, alias=alias, init=wd.init, requires_grad=wd.requires_grad
            )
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

    # --- Statement execution & method dispatch ---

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
                val = eval_args[i]
                local_env[pa.name] = val
            elif pa.name in eval_kw:
                val = eval_kw[pa.name]
                local_env[pa.name] = val
            elif pa.default is not None:
                val = self._eval(pa.default, local_env)
                local_env[pa.name] = val
            else:
                raise LowerError(f"Missing argument {pa.name!r} to {mdef.name}")
            if isinstance(val, Value) and isinstance(pa.type_spec, TensorType) and len(val.shape) == len(pa.type_spec.dims):
                for dim_expr, dim_size in zip(pa.type_spec.dims, val.shape):
                    if isinstance(dim_expr, Var) and dim_expr.name not in local_env:
                        local_env[dim_expr.name] = int(dim_size)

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

    # --- Helpers & expression/builtin delegations ---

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
        return eval_expr(self, expr, env)

    def _emit_binop(self, op: str, lv: Any, rv: Any) -> Any:
        return emit_binop(self, op, lv, rv)

    def _eval_call(self, call: Call, env: dict[str, Any]) -> Any:
        return eval_call(self, call, env)

    def _emit_builtin(
        self,
        name: str,
        args: tuple[Expr, ...],
        kwargs: tuple[tuple[str, Expr], ...],
        env: dict[str, Any],
    ) -> Any:
        return emit_builtin(self, name, args, kwargs, env)


def lower_program(
    prog: Program,
    model_name: str | None = None,
    overrides: dict[str, Any] | None = None,
) -> IRGraph:
    """Lower a parsed .tape Program into a flat SSA IRGraph."""
    return _Lowerer(prog, model_name, overrides or {}).lower()


__all__ = ["BlockInstance", "LowerError", "lower_program"]
