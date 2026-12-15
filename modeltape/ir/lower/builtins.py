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
    elif op in (OpKind.REDUCE_SUM, OpKind.REDUCE_MEAN):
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
        recompute_group=lowerer._cur_recomp(),
        stage=lowerer._cur_stage(),
    )
    return nd.outputs[0]
