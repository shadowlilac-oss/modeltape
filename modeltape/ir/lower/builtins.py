"""Builtin op lowering and shared lowering types for .tape AST -> SSA IRGraph."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from modeltape.dsl.ast_nodes import BlockDef, Expr
from modeltape.ir.graph import Value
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


def _split_builtin_args(
    lowerer: Any,
    args: tuple[Expr, ...],
    kwargs: tuple[tuple[str, Expr], ...],
    env: dict[str, Any],
) -> tuple[list[Value], dict[str, Any], list[Any], list[str]]:
    """Separate tensor Value arguments from compile-time scalar/list attributes."""
    in_vals: list[Value] = []
    attrs: dict[str, Any] = {}

    pos_eval = [lowerer._eval(a, env) for a in args]
    kw_eval = {k: lowerer._eval(v, env) for k, v in kwargs}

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

    return in_vals, attrs, pos_eval, kw_tensor_keys


def _emit_multi_output_builtin(
    lowerer: Any,
    op: OpKind,
    in_vals: list[Value],
    attrs: dict[str, Any],
) -> tuple[Value, ...] | None:
    """Handle multi-output builtin ops; return outputs tuple or None for single-output ops."""
    recomp = lowerer._cur_recomp()
    stage = lowerer._cur_stage()

    if op == OpKind.SPLIT:
        sizes = attrs.get("_pos_1") or attrs.get("sizes")
        if not isinstance(sizes, (list, tuple)):
            raise LowerError("split(x, [s0, s1, ...]) requires a constant list of sizes")
        attrs["sizes"] = [int(s) for s in sizes]
        attrs.pop("_pos_1", None)
        out_specs = [(f"split_{i}", (), in_vals[0].dtype) for i in range(len(sizes))]
        return lowerer.graph.emit(op, in_vals, out_specs, attrs, recompute_group=recomp, stage=stage).outputs

    if op == OpKind.ROPE and len(in_vals) >= 3 and in_vals[1].dtype == in_vals[0].dtype:
        # Dual rope(q, k, pos) convenience!
        out_specs = [("q_rope", (), in_vals[0].dtype), ("k_rope", (), in_vals[1].dtype)]
        return lowerer.graph.emit(op, in_vals, out_specs, attrs, recompute_group=recomp, stage=stage).outputs

    if op == OpKind.MOE and bool(attrs.get("return_idx", False)):
        out_specs = [("moe", (), in_vals[0].dtype), ("moe_idx", (), "i32")]
        return lowerer.graph.emit(op, in_vals, out_specs, attrs, recompute_group=recomp, stage=stage).outputs

    if op == OpKind.MOE_AUX_LOSS:
        out_specs = [("moe_lb", (), "f32"), ("moe_rz", (), "f32")]
        return lowerer.graph.emit(op, in_vals, out_specs, attrs, recompute_group=recomp, stage=stage).outputs

    if op == OpKind.ATTN and bool(attrs.get("return_p_teacher", False)):
        out_specs = [
            ("attn", (), in_vals[0].dtype),
            ("p_teacher", (), "f32"),
        ]
        return lowerer.graph.emit(op, in_vals, out_specs, attrs, recompute_group=recomp, stage=stage).outputs

    if op == OpKind.DCA_MIX:
        K = int(attrs.get("_list_arg_0", 1))
        if len(in_vals) != K + 2:
            raise LowerError(f"dca_mix(hist, w, b) expects K={K} history tensors + (w, b), got {len(in_vals)} tensors")
        w_val, b_val = in_vals[K], in_vals[K + 1]
        if len(w_val.shape) == 2:
            M = int(w_val.shape[0])
        elif len(w_val.shape) == 1:
            M = 1
        elif len(b_val.shape) == 3:
            M = int(b_val.shape[0])
        elif len(b_val.shape) == 2:
            M = int(b_val.shape[0])
        elif attrs.get("_dca_name") == "dca_mix3":
            M = 3
        else:
            M = 1
        attrs["dca_k"] = K
        attrs["dca_heads"] = M
        attrs["dca_head_counts"] = [M]
        dt = in_vals[0].dtype
        if M > 1 or attrs.get("_dca_name") == "dca_mix3":
            out_specs = [(f"dca_{m}", (), dt) for m in range(M)]
            return lowerer.graph.emit(op, in_vals, out_specs, attrs, recompute_group=recomp, stage=stage).outputs
        return None

    return None


def _promote_tensor_pair(
    lowerer: Any, a: Any, b: Any, recomp: str | None, stage: int, fallback_dtype: str = "bf16"
) -> tuple[Value, Value, str]:
    """Promote two scalar/tensor operands to matching tensor Values and common dtype."""
    if not isinstance(a, Value) and not isinstance(b, Value):
        ca = lowerer.graph.emit(
            OpKind.CONSTANT, (), [("const", (), fallback_dtype)],
            attrs={"value": float(a)}, recompute_group=recomp, stage=stage,
        ).outputs[0]
        cb = lowerer.graph.emit(
            OpKind.CONSTANT, (), [("const", (), fallback_dtype)],
            attrs={"value": float(b)}, recompute_group=recomp, stage=stage,
        ).outputs[0]
        return ca, cb, fallback_dtype
    if isinstance(a, Value) and not isinstance(b, Value):
        c = lowerer.graph.emit(
            OpKind.CONSTANT, (), [("const", (), a.dtype)],
            attrs={"value": float(b)}, recompute_group=recomp, stage=stage,
        ).outputs[0]
        return a, c, a.dtype
    if not isinstance(a, Value) and isinstance(b, Value):
        c = lowerer.graph.emit(
            OpKind.CONSTANT, (), [("const", (), b.dtype)],
            attrs={"value": float(a)}, recompute_group=recomp, stage=stage,
        ).outputs[0]
        return c, b, b.dtype
    assert isinstance(a, Value) and isinstance(b, Value)
    out_dt = "f32" if ("f32" in (a.dtype, b.dtype)) else a.dtype
    if a.dtype != out_dt:
        a = lowerer.graph.emit(
            OpKind.CAST, (a,), [("cast", (), out_dt)],
            attrs={"dtype": out_dt}, recompute_group=recomp, stage=stage,
        ).outputs[0]
    if b.dtype != out_dt:
        b = lowerer.graph.emit(
            OpKind.CAST, (b,), [("cast", (), out_dt)],
            attrs={"dtype": out_dt}, recompute_group=recomp, stage=stage,
        ).outputs[0]
    return a, b, out_dt


def emit_builtin(
    lowerer: Any,
    name: str,
    args: tuple[Expr, ...],
    kwargs: tuple[tuple[str, Expr], ...],
    env: dict[str, Any],
) -> Any:
    """Lower a built-in .tape op call into one SSA IR Node."""
    op = BUILTIN_CALL_MAP[name]
    in_vals, attrs, pos_eval, kw_tensor_keys = _split_builtin_args(lowerer, args, kwargs, env)
    recomp = lowerer._cur_recomp()
    stage = lowerer._cur_stage()

    # Compile-time scalar min/max/abs fallback (e.g. inside template expressions)
    if not in_vals:
        if name in ("min", "minimum"):
            return min(pos_eval)
        if name in ("max", "maximum"):
            return max(pos_eval)
        if name == "abs":
            return abs(pos_eval[0])

    # Overload min/max: 2 tensors or (tensor, float) -> elementwise MINIMUM/MAXIMUM; else reduction
    if op in (OpKind.REDUCE_MIN, OpKind.REDUCE_MAX) and "dim" not in attrs and len(pos_eval) == 2:
        if isinstance(pos_eval[1], Value) or isinstance(pos_eval[1], float) or isinstance(pos_eval[0], float):
            op = OpKind.MINIMUM if op == OpKind.REDUCE_MIN else OpKind.MAXIMUM

    if op in (OpKind.MINIMUM, OpKind.MAXIMUM):
        if len(pos_eval) != 2:
            raise LowerError(f"{name}(a, b) expects 2 arguments")
        va, vb, out_dt = _promote_tensor_pair(lowerer, pos_eval[0], pos_eval[1], recomp, stage)
        return lowerer.graph.emit(
            op, (va, vb), [(name, (), out_dt)], {}, recompute_group=recomp, stage=stage,
        ).outputs[0]

    if op == OpKind.WHERE:
        if len(pos_eval) != 3 or not isinstance(pos_eval[0], Value):
            raise LowerError("where(cond, a, b) expects a condition tensor and two values")
        va, vb, out_dt = _promote_tensor_pair(
            lowerer, pos_eval[1], pos_eval[2], recomp, stage, fallback_dtype=pos_eval[0].dtype
        )
        return lowerer.graph.emit(
            op, (pos_eval[0], va, vb), [("where", (), out_dt)], {}, recompute_group=recomp, stage=stage,
        ).outputs[0]

    if op == OpKind.DROPOUT:
        p = float(attrs.pop("_pos_1", attrs.get("p", 0.1)))
        if p < 0.0 or p >= 1.0:
            raise LowerError(f"dropout probability p must be in [0, 1), got {p}")
        if p == 0.0:
            return in_vals[0]
        attrs["p"] = p
        attrs["dropout_salt"] = lowerer.next_dropout_salt()

    if op == OpKind.CLAMP:
        if "_pos_1" in attrs and "min" not in attrs:
            attrs["min"] = float(attrs.pop("_pos_1"))
        if "_pos_2" in attrs and "max" not in attrs:
            attrs["max"] = float(attrs.pop("_pos_2"))

    if op == OpKind.TRANSPOSE:
        if "_pos_1" in attrs and "dim0" not in attrs:
            attrs["dim0"] = int(attrs.pop("_pos_1"))
        if "_pos_2" in attrs and "dim1" not in attrs:
            attrs["dim1"] = int(attrs.pop("_pos_2"))

    if op == OpKind.DCA_MIX:
        attrs["_dca_name"] = name

    multi = _emit_multi_output_builtin(lowerer, op, in_vals, attrs)
    if multi is not None:
        return multi

    if op == OpKind.SPARSE_INDEX_KL:
        # Sparse: (q_i, k_i, w_i, idx, p_t); Dense warmup (idx=none or omitted): (q_i, k_i, w_i, p_t) + q_main/k_main
        attrs.pop("_pos_3", None)
        has_w_i = len(pos_eval) >= 3 and isinstance(pos_eval[2], Value)
        has_idx = (len(pos_eval) >= 5 and isinstance(pos_eval[3], Value)) or ("indices" in kw_tensor_keys)
        attrs["has_w_i"] = has_w_i
        attrs["has_indices"] = has_idx
        out_specs = [("idx_kl", (), "f32")]
    elif op in (OpKind.REDUCE_SUM, OpKind.REDUCE_MEAN, OpKind.REDUCE_MAX, OpKind.REDUCE_MIN):
        if "_pos_1" in attrs and "dim" not in attrs:
            attrs["dim"] = attrs.pop("_pos_1")
        if "_pos_2" in attrs and "keepdim" not in attrs:
            attrs["keepdim"] = attrs.pop("_pos_2")
        out_specs = [(name, (), in_vals[0].dtype)]
    elif op == OpKind.LOGSUMEXP:
        if "_pos_1" in attrs and "dim" not in attrs:
            attrs["dim"] = attrs.pop("_pos_1")
        if "_pos_2" in attrs and "keepdim" not in attrs:
            attrs["keepdim"] = attrs.pop("_pos_2")
        out_specs = [("lse", (), "f32")]
    elif op == OpKind.CE:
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

    nd = lowerer.graph.emit(
        op,
        in_vals,
        out_specs,
        attrs,
        recompute_group=recomp,
        stage=stage,
    )
    return nd.outputs[0]
