"""Shared data types, op-normalization, and CUDA snippet builders for QuantSink emitters."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Sequence

from modeltape.codegen.elemwise.compile import COMMON_EW_HELPERS
from modeltape.codegen.elemwise.expr_ir import (
    dy_unpack,
    emit_two_lane_eval,
    unpack_pair_lines,
)
from modeltape.ir.graph import Node, Value
from modeltape.ir.ops import OpKind
from modeltape.ir.passes.fuse_elemwise import SubOp

_QUANT_EW_HEADER = (
    COMMON_EW_HELPERS
    + '\n#include "common/ptx/ptx_barrier.cuh"\n#include "gemm/quant_dual_helpers.cuh"\n'
)


@dataclass(frozen=True)
class GeneratedQuantSinkKernel:
    """Compiled kernel artifact(s) for a QuantSink-fused forward or backward elementwise/norm op."""

    stats_kname: str | None
    stats_source: str | None
    tile_kname: str
    tile_source: str
    has_rn: bool
    is_ln: bool
    has_dropout: bool = False


def _synth_norm_sub_ops(node: Node) -> tuple[list[SubOp], int, Sequence[Value]]:
    """Return (sub_ops, out_slot, fwd_ins) for FUSED_ELEMWISE, LAYERNORM, or RMSNORM (fwd or bwd)."""
    if node.op in (OpKind.FUSED_ELEMWISE, OpKind.FUSED_ELEMWISE_BWD):
        fwd_ins = node.inputs if node.op == OpKind.FUSED_ELEMWISE else node.inputs[1:]
        return list(node.attrs["sub_ops"]), int(node.attrs["out_slot"]), fwd_ins
    if node.op in (OpKind.LAYERNORM, OpKind.RMSNORM):
        n_in = len(node.inputs)
        attrs = dict(node.attrs)
        return [SubOp(op=node.op, in_slots=tuple(range(n_in)), out_slot=n_in, attrs=attrs)], n_in, node.inputs
    if node.op in (OpKind.BWD_LAYERNORM, OpKind.BWD_RMSNORM):
        n_dy = int(node.attrs.get("n_out_grads", 1))
        n_in = int(node.attrs.get("n_fwd_ins", len(node.inputs) - n_dy))
        fwd_ins = node.inputs[n_dy : n_dy + n_in]
        fwd_op = OpKind.LAYERNORM if node.op == OpKind.BWD_LAYERNORM else OpKind.RMSNORM
        attrs = dict(node.attrs)
        return [SubOp(op=fwd_op, in_slots=tuple(range(n_in)), out_slot=n_in, attrs=attrs)], n_in, fwd_ins
    raise ValueError(f"Unsupported op for QuantSink codegen: {node.op}")


def _hash_sig(tag: str) -> str:
    return hashlib.sha256(tag.encode()).hexdigest()[:10]


def build_hoisted_input_loads(
    hoisted_idx: Sequence[int],
    in_kinds: Sequence[str],
    in_dtypes: Sequence[str],
) -> tuple[list[str], list[str]]:
    """Hoist scalar & row1d loads outside the 4-iteration row loop."""
    hoist_decls: list[str] = []
    hoist_loads: list[str] = []
    for i in hoisted_idx:
        if in_kinds[i] == "scalar":
            expr = f"in{i}[0]" if in_dtypes[i] == "f32" else f"__bfloat162float(in{i}[0])"
            hoist_decls.append(f"    float s_in{i} = {expr};")
        else:
            if in_dtypes[i] == "f32":
                hoist_decls.append(f"    float f_in{i}[16];")
                hoist_loads.append(f"        ew_load_f32_16(in{i} + g_col0, f_in{i});")
            else:
                hoist_decls.append(f"    u32x8 pk_in{i} = {{0u,0u,0u,0u,0u,0u,0u,0u}};")
                hoist_loads.append(f"        pk_in{i} = ew_load_bf16_16_pk(in{i} + g_col0);")
    return hoist_decls, hoist_loads


def build_bwd_extra_grad_snippets(
    bf16_full_grads: Sequence[int],
    inline_1d: Sequence[int],
    in_dtypes: Sequence[str],
) -> tuple[str, str, str]:
    """Emit declarations, vectorized stores, and scalar stores for non-quantized backward grads."""
    extra_decls = "\n".join(
        f"            float f_g{bk}[16];" if in_dtypes[bk] == "f32" else f"            u32x8 pk_g{bk};"
        for bk in bf16_full_grads
    )
    extra_vec_stores = "\n".join(
        f"            ew_store_f32_16(grad_{bk} + pos0, f_g{bk});"
        if in_dtypes[bk] == "f32"
        else f"            ew_store_bf16_16_pk(grad_{bk} + pos0, pk_g{bk});"
        for bk in bf16_full_grads
    )
    extra_sc_stores = "\n".join(
        [
            f"                    grad_{bk}[pos] = g{bk};"
            if in_dtypes[bk] == "f32"
            else f"                    grad_{bk}[pos] = __float2bfloat16(g{bk});"
            for bk in bf16_full_grads
        ]
        + [f"                    atomicAdd(&grad_{rk}[c], g{rk});" for rk in inline_1d]
    )
    return extra_decls, extra_vec_stores, extra_sc_stores


def build_bwd_pair_chunks(
    all_in_idx: Sequence[int],
    in_dtypes: Sequence[str],
    in_kinds: Sequence[str],
    dy_dtype: str,
    full_bwd_body: Sequence[str],
    cap_ks: Sequence[int],
    q_targets: Sequence[tuple[str, int]],
    bf16_full_grads: Sequence[int],
    inline_1d: Sequence[int],
    emit_extras: bool,
) -> list[str]:
    """Emit the 8 two-lane unpack/evaluate/pack blocks for a 16-wide backward tile iteration."""
    pair_chunks: list[str] = []
    for p in range(8):
        fld = f"x{p}"
        i0, i1 = 2 * p, 2 * p + 1
        blk = ["            {"]
        blk.append(dy_unpack(dy_dtype, fld, i0, i1, "                "))
        blk.extend(unpack_pair_lines(all_in_idx, in_dtypes, in_kinds, fld, i0, i1, "                "))
        for ck in cap_ks:
            blk.append(f"                float _ga{ck}, _gb{ck};")
        caps = [(f"g{ck}", f"_ga{ck}", f"_gb{ck}") for ck in cap_ks]
        blk.extend(
            emit_two_lane_eval(
                all_in_idx,
                full_bwd_body,
                caps,
                "                ",
                extra_a=["float _dy_v = _dya;"],
                extra_b=["float _dy_v = _dyb;"],
            )
        )
        for pk_var, q_k in q_targets:
            blk.append(f"                {pk_var}.{fld} = f32x2_to_bf16x2(_ga{q_k}, _gb{q_k});")
        if emit_extras:
            for bk in bf16_full_grads:
                if in_dtypes[bk] == "f32":
                    blk.append(f"                f_g{bk}[{i0}] = _ga{bk}; f_g{bk}[{i1}] = _gb{bk};")
                else:
                    blk.append(f"                pk_g{bk}.{fld} = f32x2_to_bf16x2(_ga{bk}, _gb{bk});")
            for rk in inline_1d:
                blk.append(f"                acc1d_{rk}[{i0}] += _ga{rk}; acc1d_{rk}[{i1}] += _gb{rk};")
        blk.append("            }")
        pair_chunks.append("\n".join(blk))
    return pair_chunks
