"""Pointwise expression lowering, input classification, liveness analysis, and 256-bit lane helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from modeltape.ir.passes.fuse_elemwise import SubOp
from modeltape.ir.graph import Value
from modeltape.ir.ops import OpKind


@dataclass(frozen=True)
class RmsNormFwdPlan:
    """Liveness-split plan around a fused RMSNorm barrier for 1-pass register caching."""

    pre_ops: list[SubOp]
    rn_op: SubOp
    post_ops: list[SubOp]
    eps: float
    w_offset: float
    is_ln: bool
    rn_x_slot: int
    rn_w_slot: int | None
    rn_b_slot: int | None
    rn_out_slot: int
    pre_ext_ins: list[int]
    pre_ops_active: list[SubOp]
    pre_ops_deferred: list[SubOp]
    post_ext_ins: list[int]
    shared_ext_ins: list[int]
    post_only_ext_ins: list[int]
    can_1pass_reg: bool


_BWD_NO_FWD_OPS: frozenset[OpKind] = frozenset({
    OpKind.ADD,
    OpKind.SUB,
    OpKind.NEG,
    OpKind.SCALE,
    OpKind.CAST,
    OpKind.DROPOUT,
    OpKind.LT,
    OpKind.LE,
    OpKind.GT,
    OpKind.GE,
    OpKind.EQ,
    OpKind.NE,
})

_BWD_OUT_ONLY_OPS: frozenset[OpKind] = frozenset({
    OpKind.EXP,
    OpKind.RSQRT,
    OpKind.SIGMOID,
    OpKind.TANH,
})

_BWD_OUT_RECON_OPS: frozenset[OpKind] = frozenset({
    OpKind.TANH,
    OpKind.SIGMOID,
    OpKind.EXP,
    OpKind.RELU,
})


def bwd_needed_fwd_info(
    sub_ops: Sequence[SubOp],
    out_slot: int,
    n_ext: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, float, str] | None]:
    """Compute exact backward forward-input requirements for a FUSED_ELEMWISE subgraph.

    Returns ``(kept_ext_slots, needed_subop_indices, out_recon)``:
      - ``kept_ext_slots``: sorted external input indices (0..n_ext-1) actually read in backward.
      - ``needed_subop_indices``: indices into ``sub_ops`` whose forward value must be recomputed.
      - ``out_recon``: optional ``(recon_slot, inv_scale, op_name)`` when backward only needs
        ``fwd_out`` (e.g. ``tanh``, ``sigmoid``, ``relu``, or Gemma softcap ``cap * tanh((y+b)/cap)``),
        letting ALL forward inputs (including a producer GEMM's raw output) die immediately!
    """
    if any(s.op in (OpKind.RMSNORM, OpKind.LAYERNORM) for s in sub_ops):
        return tuple(range(n_ext)), tuple(range(len(sub_ops))), None

    by_out = {s.out_slot: s for s in sub_ops}

    # Check if every nonlinear op in sub_ops reduces to a single terminal output-invertible op
    # reachable from out_slot via invertible affine ops (SCALE != 0, NEG, CAST).
    cur = out_slot
    inv_scale = 1.0
    visited_tail: set[int] = set()
    while cur in by_out and cur not in visited_tail:
        visited_tail.add(cur)
        sp = by_out[cur]
        if sp.op == OpKind.CAST:
            cur = sp.in_slots[0]
        elif sp.op == OpKind.NEG:
            inv_scale = -inv_scale
            cur = sp.in_slots[0]
        elif sp.op == OpKind.SCALE:
            sc = float(sp.attrs["scale"])
            if sc == 0.0:
                break
            inv_scale /= sc
            cur = sp.in_slots[0]
        else:
            break

    term = by_out.get(cur)
    if term is not None and term.op in _BWD_OUT_RECON_OPS:
        others_affine = all(
            (s.out_slot == term.out_slot)
            or (s.op in _BWD_NO_FWD_OPS)
            or (s.op == OpKind.POW and float(s.attrs.get("exp", 0.0)) == 1.0)
            for s in sub_ops
        )
        if others_affine:
            return (), (), (term.out_slot, inv_scale, term.op.name)

    needed: set[int] = set()
    for s in sub_ops:
        if s.op in _BWD_NO_FWD_OPS or (s.op == OpKind.POW and float(s.attrs.get("exp", 0.0)) == 1.0):
            continue
        if s.op in _BWD_OUT_ONLY_OPS:
            needed.add(s.out_slot)
        elif s.op == OpKind.WHERE:
            needed.add(s.in_slots[0])
        else:
            needed.update(s.in_slots)

    for s in reversed(sub_ops):
        if s.out_slot in needed:
            needed.update(s.in_slots)

    kept_ext = tuple(sorted(i for i in needed if i < n_ext))
    needed_sub = tuple(idx for idx, s in enumerate(sub_ops) if s.out_slot in needed)
    return kept_ext, needed_sub, None


def classify_input_specs(
    shapes: Sequence[tuple[int, ...]],
    dtypes: Sequence[str],
    anchor_shape: tuple[int, ...],
) -> tuple[list[str], list[str]]:
    """Classify input specs from raw (shapes, dtypes) when unused forward tensors were pruned."""
    d_last = anchor_shape[-1] if anchor_shape else 1
    in_kinds: list[str] = []
    in_dtypes: list[str] = []
    for shp, dt in zip(shapes, dtypes):
        in_dtypes.append(str(dt))
        if shp in ((), (1,)):
            in_kinds.append("scalar")
        elif len(shp) == 1 and shp[0] == d_last and len(anchor_shape) > 1:
            in_kinds.append("row1d")
        else:
            in_kinds.append("full")
    return in_kinds, in_dtypes


def classify_inputs(inputs: Sequence[Value], anchor_shape: tuple[int, ...]) -> tuple[list[str], list[str]]:
    """Classify each external input as 'scalar', 'row1d', or 'full' alongside its dtype."""
    return classify_input_specs([iv.shape for iv in inputs], [iv.dtype for iv in inputs], anchor_shape)


def analyze_rmsnorm_fwd(
    sub_ops: list[SubOp],
    n_ext: int,
    in_dtypes: Sequence[str],
    in_kinds: Sequence[str],
) -> RmsNormFwdPlan:
    """Perform exact liveness analysis across an RMSNorm barrier for 1-pass register caching."""
    rn_idx = next(i for i, s in enumerate(sub_ops) if s.op in (OpKind.RMSNORM, OpKind.LAYERNORM))
    pre_ops = sub_ops[:rn_idx]
    rn_op = sub_ops[rn_idx]
    post_ops = sub_ops[rn_idx + 1 :]
    is_ln = rn_op.op == OpKind.LAYERNORM
    eps = float(rn_op.attrs.get("eps", 1e-5 if is_ln else 1e-6))
    w_offset = 0.0 if is_ln else float(rn_op.attrs.get("w_offset", 0.0))

    rn_x_slot = rn_op.in_slots[0]
    rn_w_slot = rn_op.in_slots[1] if len(rn_op.in_slots) > 1 else None
    rn_b_slot = rn_op.in_slots[2] if (is_ln and len(rn_op.in_slots) > 2) else None
    rn_out_slot = rn_op.out_slot

    pre_used: set[int] = {rn_x_slot}
    for s in reversed(pre_ops):
        if s.out_slot in pre_used:
            pre_used.update(s.in_slots)
    pre_ext_ins = sorted(i for i in pre_used if i < n_ext)
    pre_ops_active = [s for s in pre_ops if s.out_slot in pre_used]

    post_needed: set[int] = set()
    if rn_w_slot is not None:
        post_needed.add(rn_w_slot)
    if rn_b_slot is not None:
        post_needed.add(rn_b_slot)
    for s in post_ops:
        post_needed.update(s.in_slots)
    # Any pre_op that wasn't needed for rn_x is deferred into post_ops!
    pre_ops_deferred = [s for s in pre_ops if s.out_slot not in pre_used]
    for s in reversed(pre_ops_deferred):
        if s.out_slot in post_needed:
            post_needed.update(s.in_slots)
    post_ext_ins = sorted(i for i in post_needed if i < n_ext)
    shared_ext_ins = sorted(set(pre_ext_ins) & set(post_ext_ins))
    post_only_ext_ins = sorted(set(post_ext_ins) - set(pre_ext_ins))
    pre_sub_live_to_post = {
        s.out_slot for s in pre_ops_active if s.out_slot != rn_x_slot and s.out_slot in post_needed
    }

    can_1pass_reg = (
        len(pre_sub_live_to_post) == 0
        and len(shared_ext_ins) <= 2
        and all(in_dtypes[i] == "bf16" or in_kinds[i] == "scalar" for i in shared_ext_ins)
    )
    return RmsNormFwdPlan(
        pre_ops=pre_ops,
        rn_op=rn_op,
        post_ops=post_ops,
        eps=eps,
        w_offset=w_offset,
        is_ln=is_ln,
        rn_x_slot=rn_x_slot,
        rn_w_slot=rn_w_slot,
        rn_b_slot=rn_b_slot,
        rn_out_slot=rn_out_slot,
        pre_ext_ins=pre_ext_ins,
        pre_ops_active=pre_ops_active,
        pre_ops_deferred=pre_ops_deferred,
        post_ext_ins=post_ext_ins,
        shared_ext_ins=shared_ext_ins,
        post_only_ext_ins=post_only_ext_ins,
        can_1pass_reg=can_1pass_reg,
    )


def f32_lit(v: float) -> str:
    """Format a Python float as a valid C++/CUDA float32 literal (never '10f')."""
    s = f"{float(v):.9g}"
    return f"{s}f" if ("." in s or "e" in s or "E" in s) else f"{s}.0f"


def emit_pointwise_fwd(s: SubOp, dropout_base_salt: int = 0) -> str:
    """Emit a single forward scalar CUDA C expression for a pointwise SubOp."""
    o = f"v{s.out_slot}"
    ins = [f"v{i}" for i in s.in_slots]
    match s.op:
        case OpKind.ADD:     return f"float {o} = {ins[0]} + {ins[1]};"
        case OpKind.SUB:     return f"float {o} = {ins[0]} - {ins[1]};"
        case OpKind.MUL:     return f"float {o} = {ins[0]} * {ins[1]};"
        case OpKind.DIV:     return f"float {o} = {ins[0]} / ({ins[1]} + 1e-12f);"
        case OpKind.NEG:     return f"float {o} = -{ins[0]};"
        case OpKind.SCALE:   return f"float {o} = {ins[0]} * {f32_lit(s.attrs['scale'])};"
        case OpKind.POW:
            p = float(s.attrs["exp"])
            if p == 2.0:
                return f"float {o} = {ins[0]} * {ins[0]};"
            if p == 1.0:
                return f"float {o} = {ins[0]};"
            if p == 3.0:
                return f"float {o} = {ins[0]} * {ins[0]} * {ins[0]};"
            if p == 0.5:
                return f"float {o} = sqrtf(fmaxf({ins[0]}, 0.0f));"
            return f"float {o} = powf({ins[0]}, {f32_lit(p)});"
        case OpKind.EXP:     return f"float {o} = fast_ex2_f32({ins[0]} * LOG2E_F);"
        case OpKind.LOG:     return f"float {o} = logf(fmaxf({ins[0]}, 1e-12f));"
        case OpKind.SQRT:    return f"float {o} = sqrtf(fmaxf({ins[0]}, 0.0f));"
        case OpKind.RSQRT:   return f"float {o} = fast_rsqrt_f32(fmaxf({ins[0]}, 1e-12f));"
        case OpKind.SILU:    return f"float {o} = fast_silu_f32({ins[0]});"
        case OpKind.GELU:    return f"float {o} = fast_gelu_f32({ins[0]});"
        case OpKind.RELU:    return f"float {o} = fmaxf({ins[0]}, 0.0f);"
        case OpKind.SIGMOID: return f"float {o} = fast_sigmoid_f32({ins[0]});"
        case OpKind.TANH:    return f"float {o} = fast_tanh_f32({ins[0]});"
        case OpKind.ABS:     return f"float {o} = fabsf({ins[0]});"
        case OpKind.SIN:     return f"float {o} = sinf({ins[0]});"
        case OpKind.COS:     return f"float {o} = cosf({ins[0]});"
        case OpKind.SOFTPLUS: return f"float {o} = ({ins[0]} > 20.0f) ? {ins[0]} : log1pf(expf({ins[0]}));"
        case OpKind.MINIMUM: return f"float {o} = fminf({ins[0]}, {ins[1]});"
        case OpKind.MAXIMUM: return f"float {o} = fmaxf({ins[0]}, {ins[1]});"
        case OpKind.LT:      return f"float {o} = ({ins[0]} < {ins[1]}) ? 1.0f : 0.0f;"
        case OpKind.LE:      return f"float {o} = ({ins[0]} <= {ins[1]}) ? 1.0f : 0.0f;"
        case OpKind.GT:      return f"float {o} = ({ins[0]} > {ins[1]}) ? 1.0f : 0.0f;"
        case OpKind.GE:      return f"float {o} = ({ins[0]} >= {ins[1]}) ? 1.0f : 0.0f;"
        case OpKind.EQ:      return f"float {o} = ({ins[0]} == {ins[1]}) ? 1.0f : 0.0f;"
        case OpKind.NE:      return f"float {o} = ({ins[0]} != {ins[1]}) ? 1.0f : 0.0f;"
        case OpKind.WHERE:   return f"float {o} = ({ins[0]} != 0.0f) ? {ins[1]} : {ins[2]};"
        case OpKind.DROPOUT:
            p = float(s.attrs.get("p", 0.1))
            inv_k = 1.0 / (1.0 - p)
            rel = (int(s.attrs.get("dropout_salt", 1)) - dropout_base_salt) & 0xFFFFFFFF
            s_expr = "dropout_base_salt" if rel == 0 else f"(dropout_base_salt + {rel}u)"
            return f"float {o} = ew_dropout_apply({ins[0]}, rng_state, {s_expr}, _ew_pos, {f32_lit(p)}, {f32_lit(inv_k)});"
        case OpKind.CLAMP:
            lo = float(s.attrs.get("min", -1e9))
            hi = float(s.attrs.get("max", 1e9))
            return f"float {o} = fminf(fmaxf({ins[0]}, {f32_lit(lo)}), {f32_lit(hi)});"
        case OpKind.CAST:    return f"float {o} = {ins[0]};"
        case _:
            raise ValueError(f"Unsupported pointwise op in codegen: {s.op}")


def emit_pointwise_bwd(
    s: SubOp,
    dropout_base_salt: int = 0,
    relu_use_out_slot: int | None = None,
) -> list[str]:
    """Emit reverse-mode cotangent updates in CUDA C for a pointwise SubOp."""
    g = f"g{s.out_slot}"
    ins = [f"v{i}" for i in s.in_slots]
    gs = [f"g{i}" for i in s.in_slots]
    match s.op:
        case OpKind.ADD:
            return [f"{gs[0]} += {g};", f"{gs[1]} += {g};"]
        case OpKind.SUB:
            return [f"{gs[0]} += {g};", f"{gs[1]} -= {g};"]
        case OpKind.MUL:
            return [f"{gs[0]} += {g} * {ins[1]};", f"{gs[1]} += {g} * {ins[0]};"]
        case OpKind.DIV:
            return [
                f"float _inv_{s.out_slot} = 1.0f / ({ins[1]} + 1e-12f);",
                f"{gs[0]} += {g} * _inv_{s.out_slot};",
                f"{gs[1]} -= {g} * {ins[0]} * _inv_{s.out_slot} * _inv_{s.out_slot};",
            ]
        case OpKind.NEG:
            return [f"{gs[0]} -= {g};"]
        case OpKind.SCALE:
            sc = float(s.attrs["scale"])
            return [f"{gs[0]} += {g} * {f32_lit(sc)};"]
        case OpKind.POW:
            p = float(s.attrs["exp"])
            if p == 2.0:
                return [f"{gs[0]} += {g} * 2.0f * {ins[0]};"]
            if p == 1.0:
                return [f"{gs[0]} += {g};"]
            if p == 3.0:
                return [f"{gs[0]} += {g} * 3.0f * ({ins[0]} * {ins[0]});"]
            if p == 0.5:
                return [f"{gs[0]} += {g} * 0.5f * fast_rsqrt_f32(fmaxf({ins[0]}, 1e-12f));"]
            return [f"{gs[0]} += {g} * {f32_lit(p)} * powf({ins[0]}, {f32_lit(p - 1.0)});"]
        case OpKind.EXP:
            return [f"{gs[0]} += {g} * v{s.out_slot};"]
        case OpKind.LOG:
            return [f"{gs[0]} += {g} / fmaxf({ins[0]}, 1e-12f);"]
        case OpKind.SQRT:
            return [f"{gs[0]} += {g} * 0.5f * fast_rsqrt_f32(fmaxf({ins[0]}, 1e-12f));"]
        case OpKind.RSQRT:
            return [f"{gs[0]} -= {g} * 0.5f * v{s.out_slot} * v{s.out_slot} * v{s.out_slot};"]
        case OpKind.SILU:
            return [
                f"float _sig_{s.out_slot} = fast_sigmoid_f32({ins[0]});",
                f"{gs[0]} += {g} * (_sig_{s.out_slot} * (1.0f + {ins[0]} * (1.0f - _sig_{s.out_slot})));",
            ]
        case OpKind.GELU:
            return [f"{gs[0]} += {g} * fast_gelu_bwd_f32({ins[0]});"]
        case OpKind.RELU:
            cond_v = f"v{s.out_slot}" if (relu_use_out_slot is not None and s.out_slot == relu_use_out_slot) else ins[0]
            return [f"{gs[0]} += ({cond_v} > 0.0f) ? {g} : 0.0f;"]
        case OpKind.SIGMOID:
            return [f"{gs[0]} += {g} * v{s.out_slot} * (1.0f - v{s.out_slot});"]
        case OpKind.TANH:
            return [f"{gs[0]} += {g} * (1.0f - v{s.out_slot} * v{s.out_slot});"]
        case OpKind.ABS:
            return [f"{gs[0]} += ({ins[0]} > 0.0f) ? {g} : (({ins[0]} < 0.0f) ? -{g} : 0.0f);"]
        case OpKind.SIN:
            return [f"{gs[0]} += {g} * cosf({ins[0]});"]
        case OpKind.COS:
            return [f"{gs[0]} -= {g} * sinf({ins[0]});"]
        case OpKind.SOFTPLUS:
            return [f"{gs[0]} += {g} * fast_sigmoid_f32({ins[0]});"]
        case OpKind.MINIMUM:
            return [
                f"{gs[0]} += ({ins[0]} < {ins[1]}) ? {g} : (({ins[0]} == {ins[1]}) ? (0.5f * {g}) : 0.0f);",
                f"{gs[1]} += ({ins[1]} < {ins[0]}) ? {g} : (({ins[0]} == {ins[1]}) ? (0.5f * {g}) : 0.0f);",
            ]
        case OpKind.MAXIMUM:
            return [
                f"{gs[0]} += ({ins[0]} > {ins[1]}) ? {g} : (({ins[0]} == {ins[1]}) ? (0.5f * {g}) : 0.0f);",
                f"{gs[1]} += ({ins[1]} > {ins[0]}) ? {g} : (({ins[0]} == {ins[1]}) ? (0.5f * {g}) : 0.0f);",
            ]
        case OpKind.LT | OpKind.LE | OpKind.GT | OpKind.GE | OpKind.EQ | OpKind.NE:
            return []
        case OpKind.WHERE:
            return [
                f"{gs[1]} += ({ins[0]} != 0.0f) ? {g} : 0.0f;",
                f"{gs[2]} += ({ins[0]} != 0.0f) ? 0.0f : {g};",
            ]
        case OpKind.DROPOUT:
            p = float(s.attrs.get("p", 0.1))
            inv_k = 1.0 / (1.0 - p)
            rel = (int(s.attrs.get("dropout_salt", 1)) - dropout_base_salt) & 0xFFFFFFFF
            s_expr = "dropout_base_salt" if rel == 0 else f"(dropout_base_salt + {rel}u)"
            return [f"{gs[0]} += ew_dropout_apply({g}, rng_state, {s_expr}, _ew_pos, {f32_lit(p)}, {f32_lit(inv_k)});"]
        case OpKind.CLAMP:
            lo = float(s.attrs.get("min", -1e9))
            hi = float(s.attrs.get("max", 1e9))
            return [f"{gs[0]} += ({ins[0]} >= {f32_lit(lo)} && {ins[0]} <= {f32_lit(hi)}) ? {g} : 0.0f;"]
        case OpKind.CAST:
            return [f"{gs[0]} += {g};"]
        case _:
            raise ValueError(f"Unsupported pointwise bwd op: {s.op}")


def cuda_load_scalar_expr(idx: int, dtype: str, kind: str) -> str:
    if kind == "scalar":
        return f"in{idx}[0]" if dtype == "f32" else f"__bfloat162float(in{idx}[0])"
    if kind == "row1d":
        return f"in{idx}[c]" if dtype == "f32" else f"__bfloat162float(in{idx}[c])"
    return f"in{idx}[pos]" if dtype == "f32" else f"__bfloat162float(in{idx}[pos])"


def cuda_ptr_type(dtype: str, const: bool = True) -> str:
    base = "float" if dtype == "f32" else "__nv_bfloat16"
    return f"const {base}* __restrict__" if const else f"{base}* __restrict__"


def vec_load_decl(idx: int, dtype: str, kind: str, pos_var: str, col_var: str, indent: str = "        ") -> str:
    if kind == "scalar":
        expr = f"in{idx}[0]" if dtype == "f32" else f"__bfloat162float(in{idx}[0])"
        return f"{indent}float s_in{idx} = {expr};"
    ptr_expr = f"in{idx} + {col_var}" if kind == "row1d" else f"in{idx} + {pos_var}"
    if dtype == "f32":
        return f"{indent}float f_in{idx}[16]; ew_load_f32_16({ptr_expr}, f_in{idx});"
    return f"{indent}u32x8 pk_in{idx} = ew_load_bf16_16_pk({ptr_expr});"


def dy_vec_decl(dy_dtype: str, pos_var: str, indent: str) -> str:
    if dy_dtype == "f32":
        return f"{indent}float f_dy[16]; ew_load_f32_16(dy + {pos_var}, f_dy);"
    return f"{indent}u32x8 pk_dy = ew_load_bf16_16_pk(dy + {pos_var});"


def dy_unpack(dy_dtype: str, fld: str, i0: int, i1: int, indent: str) -> str:
    if dy_dtype == "f32":
        return f"{indent}float _dya = f_dy[{i0}], _dyb = f_dy[{i1}];"
    return f"{indent}float _dya, _dyb; bf16x2_to_f32x2(pk_dy.{fld}, _dya, _dyb);"


def unpack_pair_lines(
    indices: list[int],
    dtypes: list[str],
    kinds: list[str],
    field: str,
    i0: int,
    i1: int,
    indent: str,
) -> list[str]:
    lines: list[str] = []
    for idx in indices:
        dt, kd = dtypes[idx], kinds[idx]
        if kd == "scalar":
            lines.append(f"{indent}float _a{idx} = s_in{idx}, _b{idx} = s_in{idx};")
        elif dt == "f32":
            lines.append(f"{indent}float _a{idx} = f_in{idx}[{i0}], _b{idx} = f_in{idx}[{i1}];")
        else:
            lines.append(f"{indent}float _a{idx}, _b{idx}; bf16x2_to_f32x2(pk_in{idx}.{field}, _a{idx}, _b{idx});")
    return lines


def emit_two_lane_eval(
    indices: list[int],
    body_lines: list[str],
    capture_vars: list[tuple[str, str, str]],
    indent: str,
    extra_a: list[str] | None = None,
    extra_b: list[str] | None = None,
) -> list[str]:
    """Evaluate body_lines for lane A (_a{i}) and lane B (_b{i}), capturing outputs into caller vars."""
    out: list[str] = []
    for pfx, extras, cap_idx in (("_a", extra_a or [], 1), ("_b", extra_b or [], 2)):
        out.append(f"{indent}{{")
        for idx in indices:
            out.append(f"{indent}    float v{idx} = {pfx}{idx};")
        for ex in extras:
            out.append(f"{indent}    {ex}")
        for ln in body_lines:
            out.append(f"{indent}    {ln}")
        for src_expr, dst_a, dst_b in capture_vars:
            dst = dst_a if cap_idx == 1 else dst_b
            out.append(f"{indent}    {dst} = {src_expr};")
        out.append(f"{indent}}}")
    return out


def emit_sq_pairs(
    indices: list[int],
    in_dtypes: list[str],
    in_kinds: list[str],
    body_lines: list[str],
    rn_x_expr: str,
    indent: str,
    is_ln: bool = False,
    has_dropout: bool = False,
) -> list[str]:
    """Emit 8-pair sum-of-squares (and optional sum for LayerNorm) loop over 16 lanes."""
    inner = indent + "    "
    pairs: list[str] = []
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        blk = [f"{indent}{{"]
        blk.extend(unpack_pair_lines(indices, in_dtypes, in_kinds, fld, i0, i1, inner))
        blk.append(f"{inner}float _r0, _r1;")
        ea = [f"int64_t _ew_pos = pos0 + {i0};"] if has_dropout else None
        eb = [f"int64_t _ew_pos = pos0 + {i1};"] if has_dropout else None
        blk.extend(emit_two_lane_eval(indices, body_lines, [(rn_x_expr, "_r0", "_r1")], inner, extra_a=ea, extra_b=eb))
        if is_ln:
            blk.append(f"{inner}s1 += _r0 + _r1;")
        blk.append(f"{inner}sq = __fmaf_rn(_r0, _r0, __fmaf_rn(_r1, _r1, sq));")
        blk.append(f"{indent}}}")
        pairs.append("\n".join(blk))
    return pairs


def emit_dot_pairs(
    indices: list[int],
    in_dtypes: list[str],
    in_kinds: list[str],
    dy_dtype: str,
    dot_body: list[str],
    indent: str,
    is_ln: bool = False,
    has_dropout: bool = False,
) -> list[str]:
    """Emit 8-pair RMSNorm/LayerNorm backward dot-product accumulation loop over 16 lanes."""
    inner = indent + "    "
    pairs: list[str] = []
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        blk = [f"{indent}{{"]
        blk.append(dy_unpack(dy_dtype, fld, i0, i1, inner))
        blk.extend(unpack_pair_lines(indices, in_dtypes, in_kinds, fld, i0, i1, inner))
        ea = ["float _dy_v = _dya;"] + ([f"int64_t _ew_pos = pos0 + {i0};"] if has_dropout else [])
        eb = ["float _dy_v = _dyb;"] + ([f"int64_t _ew_pos = pos0 + {i1};"] if has_dropout else [])
        if is_ln:
            blk.append(f"{inner}float _d0, _d1, _e0, _e1;")
            caps = [("_dot_term", "_d0", "_d1"), ("_gw_term", "_e0", "_e1")]
            blk.extend(emit_two_lane_eval(indices, dot_body, caps, inner, extra_a=ea, extra_b=eb))
            blk.append(f"{inner}dot += _d0 + _d1; dot_gw += _e0 + _e1;")
        else:
            blk.append(f"{inner}float _d0, _d1;")
            blk.extend(emit_two_lane_eval(indices, dot_body, [("_dot_term", "_d0", "_d1")], inner, extra_a=ea, extra_b=eb))
            blk.append(f"{inner}dot += _d0 + _d1;")
        blk.append(f"{indent}}}")
        pairs.append("\n".join(blk))
    return pairs
