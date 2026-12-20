"""Forward norm & universal elementwise QuantSink fusion planning (RMSNORM / RES_RMSNORM / FUSED_ELEMWISE)."""

from __future__ import annotations

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ir.passes.quant_share.common import (
    _color_intervals,
    _find_matching_bwd_dw_consumers,
    _fwd_x_quant_sig,
)


def _select_best_bs_fwd_group(
    fwd_gemms: list[Node], allowed_modes: tuple[int, ...]
) -> tuple[list[Node], tuple] | None:
    """Select the largest matching block-scaled (mode, M, K) subset of sibling GEMMs.

    Allows multi-branch norms feeding heterogeneous consumers (e.g. NVFP4-E8 QKV/Mamba projections
    alongside narrow BF16 gate/router projections or MoE) to still fuse a direct QuantSink with
    `need_bf16=True` instead of bailing out on `any(s != sig0)`.
    """
    by_key: dict[tuple[int, int, int], list[tuple[Node, tuple]]] = {}
    for c in fwd_gemms:
        s = _fwd_x_quant_sig(c)
        if s is None or s[0] != "bs" or s[1] not in allowed_modes:
            continue
        by_key.setdefault((int(s[1]), int(s[3]), int(s[4])), []).append((c, s))
    if not by_key:
        return None

    def _group_score(items: list[tuple[Node, tuple]]) -> tuple[int, int, int]:
        has_shared = int(all("_fwd_x_qcache" in nd.attrs for nd, _ in items))
        tot_n = 0
        for nd, _ in items:
            if nd.op == OpKind.GEMM_HORIZ:
                tot_n += sum(int(w.shape[0]) for w in nd.inputs[1:])
            else:
                tot_n += int(nd.inputs[1].shape[0])
        return (len(items), has_shared, tot_n)

    best_items = max(by_key.values(), key=_group_score)
    sel_gemms = [nd for nd, _ in best_items]
    shared_tm = min(int(s[2]) for _, s in best_items)
    if any(int(s[2]) != shared_tm for _, s in best_items):
        for nd in sel_gemms:
            nd.attrs["_force_tm"] = shared_tm
    _, m0, _, sm, sk = best_items[0][1]
    return sel_gemms, ("bs", int(m0), shared_tm, int(sm), int(sk))


def _attach_norm_fwd_q(
    norm_n: Node,
    fg: list[Node],
    bg: list[Node],
    slot_id: int,
    sg: tuple,
    n_bf16: bool,
) -> None:
    _, mode, tm, sm, sk = sg
    if bg:
        norm_n.attrs["_fused_norm_dual_gemm_q"] = (slot_id, mode, tm, sm, sk)
        norm_n.attrs["_dead_outputs"] = [0]
        for bc in bg:
            bc.attrs.pop("_dw_x_qcache", None)
            bc.attrs["_dw_x_aux_id"] = norm_n.outputs[0].id
    else:
        norm_n.attrs["_fused_norm_gemm_q"] = (slot_id, mode, tm, sm, sk, n_bf16)
        if not n_bf16:
            norm_n.attrs["_dead_outputs"] = [0]
    for fc in fg:
        fc.attrs["_fwd_x_qcache"] = ("get", slot_id)


def _plan_norm_fwd_quant(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    node_pos: dict[int, int],
    graph_out_ids: set[int],
    next_fwd_slot: int,
) -> int:
    """Fuse RMSNORM / RES_RMSNORM -> direct GEMM operand A (and dual bwd dW X^T!) quantization."""
    new_intervals: list[tuple[int, int, tuple[Node, list[Node], list[Node], tuple, bool]]] = []
    for idx, nd in enumerate(nodes):
        if nd.op not in (OpKind.RMSNORM, OpKind.RES_RMSNORM):
            continue
        is_recomp = bool(nd.attrs.get("_recomputed", False))
        if nd.is_backward and not is_recomp:
            continue
        if str(nd.attrs.get("out_quant", "bf16") or "bf16").lower() != "bf16":
            continue
        normed = nd.outputs[0]
        if len(normed.shape) < 2 or normed.dtype != "bf16":
            continue
        M, K = numel(normed.shape[:-1]), normed.shape[-1]
        if M < 64 or (K % 16) != 0:
            continue
        all_cons = cons.get(normed.id, [])
        all_fwd_gemms = [
            c for c in all_cons
            if c.op in (OpKind.GEMM, OpKind.GEMM_HORIZ)
            and (not c.is_backward or bool(c.attrs.get("_recomputed", False)))
            and c.inputs[0].id == normed.id
            and c.stream == nd.stream
        ]
        picked = _select_best_bs_fwd_group(all_fwd_gemms, (0, 2, 5))
        if picked is None:
            continue
        fwd_gemms, sig0 = picked
        bwd_gemms = _find_matching_bwd_dw_consumers(normed, fwd_gemms, all_cons, sig0[1], nd.stream, M, graph_out_ids)
        need_bf16 = (not bwd_gemms) and ((len(all_cons) > len(fwd_gemms)) or (normed.id in graph_out_ids))

        # If Rule 1 already assigned a shared slot to these siblings, reuse that exact slot directly!
        existing_slot = fwd_gemms[0].attrs.get("_fwd_x_qcache")
        if existing_slot is not None and all(
            c.attrs.get("_fwd_x_qcache", (None, -1))[1] == existing_slot[1] for c in fwd_gemms
        ):
            _attach_norm_fwd_q(nd, fwd_gemms, bwd_gemms, existing_slot[1], sig0, need_bf16)
        elif all("_fwd_x_qcache" not in c.attrs for c in fwd_gemms):
            end_idx = max(node_pos[c.id] for c in fwd_gemms)
            new_intervals.append((idx, end_idx, (nd, fwd_gemms, bwd_gemms, sig0, need_bf16)))

    max_used = next_fwd_slot - 1
    for rel_slot, (norm_nd, fwd_gemms, bwd_gemms, sig0, need_bf16) in _color_intervals(new_intervals):
        slot_id = next_fwd_slot + rel_slot
        max_used = max(max_used, slot_id)
        _attach_norm_fwd_q(norm_nd, fwd_gemms, bwd_gemms, slot_id, sig0, need_bf16)
    return max_used + 1


def _attach_elemwise_fwd_q(
    nd: Node,
    fwd_gemms: list[Node],
    bwd_gemms: list[Node],
    slot_id: int,
    sig0: tuple,
    need_bf16: bool,
    emit_dwx: bool,
) -> None:
    _, mode, tm, sm, sk = sig0
    nd.attrs["_fused_ew_fwd_q"] = (slot_id, mode, tm, sm, sk, need_bf16, emit_dwx)
    if not need_bf16:
        nd.attrs["_dead_outputs"] = [0]
    for fc in fwd_gemms:
        fc.attrs["_fwd_x_qcache"] = ("get", slot_id)
    for bc in bwd_gemms:
        bc.attrs.pop("_dw_x_qcache", None)
        bc.attrs["_dw_x_aux_id"] = nd.outputs[0].id


def _plan_elemwise_fwd_quant(
    nodes: list[Node],
    cons: dict[int, list[Node]],
    node_pos: dict[int, int],
    graph_out_ids: set[int],
    next_fwd_slot: int,
) -> int:
    """Universal codegen forward QuantSink for ANY FUSED_ELEMWISE / LAYERNORM / wide-RMSNORM -> GEMM (NVFP4-E8 / MXFP8)."""
    intervals: list[tuple[int, int, tuple]] = []
    for idx, nd in enumerate(nodes):
        if nd.op not in (OpKind.FUSED_ELEMWISE, OpKind.LAYERNORM, OpKind.RMSNORM):
            continue
        is_recomp = bool(nd.attrs.get("_recomputed", False))
        if nd.is_backward and not is_recomp:
            continue
        if nd.attrs.get("has_dropout"):
            continue
        if "_fused_norm_gemm_q" in nd.attrs or "_fused_norm_dual_gemm_q" in nd.attrs:
            continue
        if str(nd.attrs.get("out_quant", "bf16") or "bf16").lower() != "bf16":
            continue
        out_v = nd.outputs[0]
        if len(out_v.shape) < 2 or out_v.dtype != "bf16":
            continue
        M, K = numel(out_v.shape[:-1]), out_v.shape[-1]
        if M < 128 or K < 128 or (K % 16) != 0:
            continue
        all_cons = cons.get(out_v.id, [])
        all_fwd_gemms = [
            c for c in all_cons
            if c.op in (OpKind.GEMM, OpKind.GEMM_HORIZ)
            and (not c.is_backward or bool(c.attrs.get("_recomputed", False)))
            and c.inputs[0].id == out_v.id
            and c.stream == nd.stream
        ]
        # Zero-amax block-scaled modes only: 5 (NVFP4-E8 UE8M0) and 2 (MXFP8 UE8M0)
        picked = _select_best_bs_fwd_group(all_fwd_gemms, (2, 5))
        if picked is None:
            continue
        fwd_gemms, sig0 = picked
        bwd_gemms = _find_matching_bwd_dw_consumers(out_v, fwd_gemms, all_cons, sig0[1], nd.stream, M, graph_out_ids)
        emit_dwx = len(bwd_gemms) > 0
        need_bf16 = (not emit_dwx) and ((len(all_cons) > len(fwd_gemms)) or (out_v.id in graph_out_ids))

        existing_slot = fwd_gemms[0].attrs.get("_fwd_x_qcache")
        if existing_slot is not None and all(
            c.attrs.get("_fwd_x_qcache", (None, -1))[1] == existing_slot[1] for c in fwd_gemms
        ):
            _attach_elemwise_fwd_q(nd, fwd_gemms, bwd_gemms, int(existing_slot[1]), sig0, need_bf16, emit_dwx)
        elif all("_fwd_x_qcache" not in c.attrs for c in fwd_gemms):
            end_idx = max(node_pos[c.id] for c in fwd_gemms)
            intervals.append((idx, end_idx, (nd, fwd_gemms, bwd_gemms, sig0, need_bf16, emit_dwx)))

    max_used = next_fwd_slot - 1
    for rel_slot, (nd, fwd_gemms, bwd_gemms, sig0, need_bf16, emit_dwx) in _color_intervals(intervals):
        slot_id = next_fwd_slot + rel_slot
        max_used = max(max_used, slot_id)
        _attach_elemwise_fwd_q(nd, fwd_gemms, bwd_gemms, slot_id, sig0, need_bf16, emit_dwx)
    return max_used + 1
