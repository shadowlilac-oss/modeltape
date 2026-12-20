"""Exact per-node FLOPs, fusion-aware logical bytes, SM121A precision/SASS class & cubin cost model."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any

from modeltape.ir.graph import IRGraph, Node, numel
from modeltape.ir.ops import OpKind, VIEW_OPS
from modeltape.profile.analysis.cost_kernels import (
    _build_cubin_kernel_index,
    _cdiv,
    _default_kernel_resources,
    _hire_plan_dims,
    _match_live_kernel,
    _op_category,
    _qmode_bpe,
    _resolve_node_precision,
    extract_node_fusions,
)
from modeltape.profile.analysis.cost_ops import (
    _adjust_fused_non_gemm_bytes,
    _bpe_for_prec,
    _gemm_bytes,
    _gemm_cost,
    _seq_mixer_cost,
    _structured_op_cost,
    attn_node_flops,
    compute_node_flops_and_bytes,
)
from modeltape.profile.analysis.hw_spec import GB10_PEAK_BW_GBPS, GB10_PEAK_TFLOPS


@dataclass
class NodeCostInfo:
    node_id: int
    op_name: str
    category: str
    precision: str
    sass_class: str
    kernel_name: str
    flops: int
    bytes_read: int
    bytes_write: int
    total_bytes: int
    arithmetic_intensity: float
    peak_tflops: float
    regs: int
    spill_stores: int
    spill_loads: int
    smem_bytes: int
    est_ms: float
    precision_flops: dict[str, int] = field(default_factory=dict)
    fusions: list[dict[str, str]] = field(default_factory=list)
    dead_outputs: tuple[int, ...] = ()


def node_step_precision_flops(
    nd: Node,
    cost: NodeCostInfo,
    *,
    doc_len_sq_sum: int | None = None,
    num_docs: int | None = None,
) -> tuple[int, dict[str, int]]:
    """Return step-exact (total_flops, precision_flops_map) accounting for packed `cu_seqlens` Attention."""
    if nd.op in (OpKind.ATTN, OpKind.BWD_ATTN) and (
        doc_len_sq_sum is not None or (num_docs is not None and num_docs > 1)
    ):
        fl = attn_node_flops(nd, doc_len_sq_sum=doc_len_sq_sum, num_docs=num_docs)
        return fl, ({cost.precision: fl} if fl > 0 else {})
    if cost.precision_flops:
        return cost.flops, cost.precision_flops
    return cost.flops, ({cost.precision: cost.flops} if cost.flops > 0 else {})


def analyze_graph_costs(graph: IRGraph, cubins: dict[str, Any] | None = None) -> dict[int, NodeCostInfo]:
    """Compute analytical cost + fusion metadata + live cubin resources for every SSA node in IRGraph."""
    cubin_idx = _build_cubin_kernel_index(cubins)
    costs: dict[int, NodeCostInfo] = {}

    for nd in graph.nodes:
        prec, sass = _resolve_node_precision(nd, graph)
        cat = _op_category(nd.op)
        flops, br, bw, pmap = compute_node_flops_and_bytes(nd, prec)
        tot_b = br + bw
        ai = (flops / tot_b) if tot_b > 0 else 0.0
        peak_tf = GB10_PEAK_TFLOPS.get(prec, GB10_PEAK_TFLOPS["bf16"])

        kname, regs, ss, sl, smem = _default_kernel_resources(nd.op, prec)
        live = _match_live_kernel(nd, prec, kname, cubin_idx)
        if live is not None:
            kname, regs, ss, sl, smem = live

        if nd.op in VIEW_OPS or nd.op == OpKind.CONSTANT:
            est_ms = 0.0
        else:
            comp_eff = 0.68 if "nvfp4" in prec else (0.72 if "mxfp8" in prec else 0.76)
            t_comp_ms = 0.0
            if pmap:
                for pk, pfl in pmap.items():
                    ptf = GB10_PEAK_TFLOPS.get(pk, peak_tf)
                    t_comp_ms += (pfl / (ptf * 1e12 * comp_eff)) * 1e3
            elif flops > 0:
                t_comp_ms = (flops / (peak_tf * 1e12 * comp_eff)) * 1e3
            t_mem_ms = (tot_b / (GB10_PEAK_BW_GBPS * 1e9 * 0.78)) * 1e3 if tot_b > 0 else 0.0
            if nd.op == OpKind.ENGRAM and str(nd.attrs.get("offload", "gpu")).lower() == "nvme":
                t_mem_ms = max(t_mem_ms, (tot_b / 6.0e9) * 1e3)
            est_ms = max(0.008, t_comp_ms, t_mem_ms)

        dead = tuple(int(i) for i in nd.attrs.get("_dead_outputs", ()))
        costs[nd.id] = NodeCostInfo(
            node_id=nd.id,
            op_name=nd.op.name,
            category=cat,
            precision=prec,
            sass_class=sass,
            kernel_name=kname,
            flops=flops,
            bytes_read=br,
            bytes_write=bw,
            total_bytes=tot_b,
            arithmetic_intensity=ai,
            peak_tflops=peak_tf,
            regs=regs,
            spill_stores=ss,
            spill_loads=sl,
            smem_bytes=smem,
            est_ms=est_ms,
            precision_flops=pmap,
            fusions=extract_node_fusions(nd),
            dead_outputs=dead,
        )
    return costs


def infer_active_precision(
    graph: IRGraph, costs: dict[int, NodeCostInfo], override: str | None = None
) -> tuple[str, float]:
    """Determine the model's dominant compute precision & its GB10 SM121A peak TFLOPS."""
    if override:
        key = override.lower().strip()
        return key, GB10_PEAK_TFLOPS.get(key, GB10_PEAK_TFLOPS["bf16"])
    flops_by_prec: dict[str, int] = defaultdict(int)
    for c in costs.values():
        if c.precision_flops:
            for pk, pfl in c.precision_flops.items():
                if pfl > 0 and pk in GB10_PEAK_TFLOPS:
                    flops_by_prec[pk] += pfl
        elif c.flops > 0 and c.precision in GB10_PEAK_TFLOPS:
            flops_by_prec[c.precision] += c.flops
    if not flops_by_prec:
        return "bf16", GB10_PEAK_TFLOPS["bf16"]
    dom = max(flops_by_prec.items(), key=lambda kv: kv[1])[0]
    return dom, GB10_PEAK_TFLOPS[dom]


def _infer_seq_len(graph: IRGraph) -> int:
    for iv in graph.inputs:
        if iv.name in ("tokens", "input_ids", "pos") and iv.shape:
            return int(numel(iv.shape))
    for iv in graph.inputs:
        if iv.shape:
            return int(iv.shape[0])
    return 1


__all__ = [
    "NodeCostInfo",
    "_adjust_fused_non_gemm_bytes",
    "_bpe_for_prec",
    "_build_cubin_kernel_index",
    "_cdiv",
    "_default_kernel_resources",
    "_gemm_bytes",
    "_gemm_cost",
    "_hire_plan_dims",
    "_infer_seq_len",
    "_match_live_kernel",
    "_op_category",
    "_qmode_bpe",
    "_resolve_node_precision",
    "_seq_mixer_cost",
    "_structured_op_cost",
    "analyze_graph_costs",
    "attn_node_flops",
    "compute_node_flops_and_bytes",
    "extract_node_fusions",
    "infer_active_precision",
    "node_step_precision_flops",
]
