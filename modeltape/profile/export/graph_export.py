"""Hierarchical collapsible IRGraph DAG serializer with fusion & elided-edge awareness."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from modeltape.codegen.mem_plan import MemoryPlan
from modeltape.dist.spec import StreamId
from modeltape.ir.graph import IRGraph, Node, nbytes
from modeltape.ir.ops import OpKind
from modeltape.profile.analysis.cost_model import NodeCostInfo, _qmode_bpe, node_step_precision_flops
from modeltape.profile.analysis.hw_spec import GB10_PEAK_TFLOPS, _json_safe
from modeltape.profile.analysis.scopes import NodeScopeInfo

_HIDDEN_INTERNAL_ATTRS = frozenset({
    "_kw_tensors", "n_out_grads", "n_fwd_ins", "diff_indices",
    "_fused_norm_gemm_q", "_fused_fwd_dual_gemm_q", "_fused_fwd_gemm_q",
    "_fused_bwd_dy_quant", "_fused_attn_qk_pack", "_fwd_x_qcache",
    "_dw_x_qcache", "_dy_dual_qcache", "_dx_accum_in_idx", "_dw_accum_in_idx",
    "_inplace_aliases", "_dead_outputs", "_horiz_mode", "_horiz_n_list",
})


def _classify_scope_kind(label: str, is_root: bool) -> str:
    if is_root:
        return "model"
    lo = label.lower()
    if "looped" in lo:
        return "loop"
    if lo.startswith("iter_"):
        return "loop_iter"
    if lo in ("attn", "qsa"):
        return "attn"
    if lo in ("gdn", "kda", "ssd"):
        return "gdn"
    if lo == "ffn":
        return "ffn"
    if lo == "moe":
        return "moe"
    if lo in ("embed", "engram", "ple"):
        return "embed"
    if lo in ("head", "mtp"):
        return "head"
    if lo.startswith(("layers.", "prelude.", "core.", "coda.")):
        return "layer"
    if lo in ("prelude", "coda"):
        return "stage"
    return "block"


def _serialize_ir_node(
    nd: Node,
    sc: NodeScopeInfo,
    cost: NodeCostInfo,
    mem_plan: MemoryPlan,
    ms: float,
    total_ms: float,
    eff_flops: int,
) -> dict[str, Any]:
    tflops = (eff_flops / 1e12) / (ms / 1e3) if ms > 0 else 0.0
    gbps = (cost.total_bytes / 1e9) / (ms / 1e3) if ms > 0 else 0.0
    dead_set = set(cost.dead_outputs)

    ins_ser = [
        {
            "val_id": iv.id, "name": iv.name, "shape": list(iv.shape), "dtype": iv.dtype,
            "is_param": bool(iv.is_param), "is_input": bool(iv.is_input),
            "param_name": iv.param_name, "nbytes": nbytes(iv.shape, iv.dtype),
        }
        for iv in nd.inputs
    ]
    outs_ser = []
    for o_idx, ov in enumerate(nd.outputs):
        slot = mem_plan.slots.get(ov.id)
        is_dead = o_idx in dead_set
        outs_ser.append({
            "val_id": ov.id, "name": ov.name, "shape": list(ov.shape), "dtype": ov.dtype,
            "nbytes": 0 if is_dead else nbytes(ov.shape, ov.dtype),
            "elided": is_dead,
            "arena_offset": int(slot.offset) if (slot is not None and not is_dead) else None,
            "arena_size": int(slot.size_bytes) if (slot is not None and not is_dead) else 0,
        })

    clean_attrs = {}
    for ak, av in nd.attrs.items():
        if ak in _HIDDEN_INTERNAL_ATTRS:
            continue
        clean_attrs[ak] = [s.op.name for s in av] if ak == "sub_ops" else _json_safe(av)

    return {
        "id": nd.id, "uid": f"n{nd.id}", "op": nd.op.name, "label": sc.label,
        "category": cost.category, "scope_id": sc.scope_path, "block": sc.block_name,
        "submodule": sc.submodule, "phase": sc.phase, "is_backward": bool(nd.is_backward),
        "is_recompute": sc.phase == "recompute", "recompute_group": nd.recompute_group,
        "stream": nd.stream.name, "precision": cost.precision, "sass_class": cost.sass_class,
        "kernel": cost.kernel_name, "time_ms": round(ms, 4),
        "pct_time": round(100.0 * ms / total_ms, 2), "flops": eff_flops,
        "bytes": cost.total_bytes, "tflops": round(tflops, 2), "gbps": round(gbps, 2),
        "regs": cost.regs, "spills": cost.spill_stores + cost.spill_loads,
        "smem_kb": round(cost.smem_bytes / 1024.0, 1),
        "is_fused": bool(cost.fusions),
        "fusions": cost.fusions,
        "dead_outputs": list(cost.dead_outputs),
        "attrs": clean_attrs,
        "inputs": ins_ser, "outputs": outs_ser,
    }


def _describe_elided_transport(src_nd: Node) -> tuple[str, float]:
    """Return (label, bytes_per_elem) for an elided BF16 output carried over fused quant cache."""
    attrs = src_nd.attrs
    if "_fused_norm_gemm_q" in attrs:
        _, mode, *_ = attrs["_fused_norm_gemm_q"]
        p, bpe = _qmode_bpe(int(mode))
        return f"{p.upper()} qcache", bpe
    if "_fused_fwd_dual_gemm_q" in attrs:
        _, mode, *_ = attrs["_fused_fwd_dual_gemm_q"]
        p, bpe = _qmode_bpe(int(mode))
        return f"{p.upper()} dual-qcache", bpe
    if "_fused_fwd_gemm_q" in attrs:
        _, mode, *_ = attrs["_fused_fwd_gemm_q"]
        p, bpe = _qmode_bpe(int(mode))
        return f"{p.upper()} qcache", bpe
    if "_fused_attn_qk_pack" in attrs:
        return "FP4 QK pack", 0.5625
    return "qcache", 0.5625


def _serialize_edges_and_outputs(
    graph: IRGraph, val_to_src: dict[int, str], val_to_node: dict[int, tuple[Node, int]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build directed tensor edges annotated with fusion transport (`dram` | `qcache` | `inplace`)."""
    edges_out: list[dict[str, Any]] = []
    for nd in graph.nodes:
        dst_uid = f"n{nd.id}"
        inplace_src_vals: set[int] = set()
        for alias in nd.attrs.get("_inplace_aliases", ()):
            if isinstance(alias, (tuple, list)) and len(alias) >= 2:
                inplace_src_vals.add(int(alias[1]))

        for iv in nd.inputs:
            if iv.is_param:
                continue
            src_uid = val_to_src.get(iv.id)
            if not src_uid or src_uid == dst_uid:
                continue

            edge_kind = "dram"
            transport = iv.dtype
            eff_bytes = nbytes(iv.shape, iv.dtype)
            shape_str = f"[{', '.join(str(d) for d in iv.shape)}]" if iv.shape else ""
            label = f"{iv.dtype}{shape_str}"

            prod = val_to_node.get(iv.id)
            if iv.id in inplace_src_vals:
                edge_kind = "inplace"
                transport = "in-place beta=1"
                label = f"in-place {iv.dtype}{shape_str}"
            elif prod is not None:
                src_nd, out_idx = prod
                dead = set(int(i) for i in src_nd.attrs.get("_dead_outputs", ()))
                if out_idx in dead:
                    edge_kind = "qcache"
                    transport, bpe = _describe_elided_transport(src_nd)
                    n_el = 1
                    for d in iv.shape:
                        n_el *= d
                    eff_bytes = int(n_el * bpe)
                    label = f"{transport}{shape_str}"
                elif (
                    ("_fused_bwd_dy_quant" in src_nd.attrs and "_dy_dual_qcache" in nd.attrs)
                    or ("_fused_norm_gemm_q" in src_nd.attrs and "_fwd_x_qcache" in nd.attrs)
                    or ("_fused_fwd_dual_gemm_q" in src_nd.attrs and "_fwd_x_qcache" in nd.attrs)
                    or ("_fused_fwd_gemm_q" in src_nd.attrs and "_fwd_x_qcache" in nd.attrs)
                ):
                    edge_kind = "qcache"
                    transport = "qcache"
                    label = f"qcache{shape_str}"

            edges_out.append({
                "src": src_uid, "dst": dst_uid, "val_id": iv.id, "name": iv.name,
                "shape": list(iv.shape), "dtype": iv.dtype, "label": label,
                "nbytes": eff_bytes, "is_backward": bool(nd.is_backward),
                "edge_kind": edge_kind, "transport": transport,
            })

    outputs_out: list[dict[str, Any]] = []
    for ov in graph.outputs:
        src_uid = val_to_src.get(ov.id)
        out_uid = f"out:{ov.name}_{ov.id}"
        outputs_out.append({
            "id": out_uid, "val_id": ov.id, "name": ov.name, "shape": list(ov.shape), "dtype": ov.dtype,
        })
        if src_uid:
            edges_out.append({
                "src": src_uid, "dst": out_uid, "val_id": ov.id, "name": ov.name,
                "shape": list(ov.shape), "dtype": ov.dtype,
                "label": f"{ov.dtype}[{', '.join(str(d) for d in ov.shape)}]" if ov.shape else ov.dtype,
                "nbytes": nbytes(ov.shape, ov.dtype), "is_backward": False,
                "edge_kind": "dram", "transport": ov.dtype,
            })
    return edges_out, outputs_out


def serialize_ir_graph(
    graph: IRGraph,
    mem_plan: MemoryPlan,
    scopes: dict[int, NodeScopeInfo],
    costs: dict[int, NodeCostInfo],
    avg_node_ms: dict[int, float],
    looped_roots: dict[str, int],
    *,
    doc_len_sq_sum: int | None = None,
    num_docs: int | None = None,
) -> dict[str, Any]:
    """Serialize IRGraph into a fusion-aware hierarchical collapsible DAG."""
    total_ms = max(1e-6, sum(avg_node_ms.values()))
    scope_nodes: dict[str, dict[str, Any]] = {}

    def ensure_scope(path: str) -> dict[str, Any]:
        if path in scope_nodes:
            return scope_nodes[path]
        parts = path.split("/")
        parent_id = "/".join(parts[:-1]) if len(parts) > 1 else None
        if parent_id:
            parent = ensure_scope(parent_id)
            if path not in parent["child_scope_ids"]:
                parent["child_scope_ids"].append(path)
        entry = {
            "id": path, "label": parts[-1], "parent_id": parent_id,
            "kind": _classify_scope_kind(parts[-1], parent_id is None),
            "depth": len(parts) - 1, "child_scope_ids": [], "node_ids": [],
            "fwd_node_ids": [], "bwd_node_ids": [], "has_recompute": False,
            "fused_count": 0, "time_ms": 0.0, "fwd_time_ms": 0.0, "flops": 0, "bytes": 0,
            "precision": "bf16", "stream": "COMPUTE", "_prec_flops": defaultdict(int),
        }
        scope_nodes[path] = entry
        return entry

    root_name = graph.name or "Model"
    ensure_scope(root_name)

    val_to_src: dict[int, str] = {}
    val_to_node: dict[int, tuple[Node, int]] = {}
    inputs_out = []
    for iv in graph.inputs:
        val_to_src[iv.id] = f"in:{iv.name}"
        inputs_out.append({
            "id": f"in:{iv.name}", "val_id": iv.id, "name": iv.name,
            "shape": list(iv.shape), "dtype": iv.dtype, "nbytes": nbytes(iv.shape, iv.dtype),
        })
    for pname, pv in graph.param_values.items():
        val_to_src[pv.id] = f"param:{pname}"

    fusion_counts: dict[str, int] = defaultdict(int)
    nodes_out: list[dict[str, Any]] = []
    for nd in graph.nodes:
        sc = scopes[nd.id]
        cost = costs[nd.id]
        ms = float(avg_node_ms.get(nd.id, 0.0))
        eff_flops, pmap = node_step_precision_flops(nd, cost, doc_len_sq_sum=doc_len_sq_sum, num_docs=num_docs)

        if cost.fusions:
            fusion_counts["fused_nodes"] += 1
            for f in cost.fusions:
                fusion_counts[f["kind"]] += 1
        if nd.op == OpKind.GEMM_HORIZ:
            fusion_counts["horiz_gemms"] += 1

        sp = ensure_scope(sc.scope_path)
        sp["node_ids"].append(nd.id)
        (sp["fwd_node_ids"] if sc.phase == "fwd" else sp["bwd_node_ids"]).append(nd.id)
        if sc.phase == "recompute" or nd.recompute_group is not None:
            sp["has_recompute"] = True

        cur_p: str | None = sc.scope_path
        while cur_p is not None:
            s_obj = scope_nodes[cur_p]
            s_obj["time_ms"] += ms
            if sc.phase == "fwd":
                s_obj["fwd_time_ms"] += ms
            s_obj["flops"] += eff_flops
            s_obj["bytes"] += cost.total_bytes
            if cost.fusions:
                s_obj["fused_count"] += 1
            for pk, pfl in pmap.items():
                if pfl > 0 and pk in GB10_PEAK_TFLOPS:
                    s_obj["_prec_flops"][pk] += pfl
            if nd.stream != StreamId.COMPUTE:
                s_obj["stream"] = nd.stream.name
            if sc.phase == "recompute" or nd.recompute_group is not None:
                s_obj["has_recompute"] = True
            cur_p = s_obj["parent_id"]

        for o_idx, ov in enumerate(nd.outputs):
            val_to_src[ov.id] = f"n{nd.id}"
            val_to_node[ov.id] = (nd, o_idx)
        nodes_out.append(_serialize_ir_node(nd, sc, cost, mem_plan, ms, total_ms, eff_flops))

    edges_out, outputs_out = _serialize_edges_and_outputs(graph, val_to_src, val_to_node)
    fusion_counts["qcache_edges"] = sum(1 for e in edges_out if e["edge_kind"] == "qcache")
    fusion_counts["inplace_edges"] = sum(1 for e in edges_out if e["edge_kind"] == "inplace")

    scopes_list: list[dict[str, Any]] = []
    for s_obj in scope_nodes.values():
        pf = s_obj.pop("_prec_flops")
        if pf:
            s_obj["precision"] = max(pf.items(), key=lambda kv: kv[1])[0]
        s_obj["time_ms"] = round(s_obj["time_ms"], 4)
        s_obj["fwd_time_ms"] = round(s_obj["fwd_time_ms"], 4)
        s_obj["pct_time"] = round(100.0 * s_obj["time_ms"] / total_ms, 2)
        scopes_list.append(s_obj)

    return {
        "model_name": root_name, "root_scope_id": root_name, "looped_blocks": dict(looped_roots),
        "fusions_summary": dict(fusion_counts),
        "inputs": inputs_out, "outputs": outputs_out,
        "scopes": scopes_list, "nodes": nodes_out, "edges": edges_out,
    }
