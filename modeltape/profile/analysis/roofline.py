"""Hierarchical .tape Op Profile tree and GB10 SM121A Roofline scatter aggregation."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from modeltape.ir.graph import IRGraph
from modeltape.ir.ops import VIEW_OPS
from modeltape.profile.analysis.cost_model import NodeCostInfo, node_step_precision_flops
from modeltape.profile.analysis.hw_spec import (
    GB10_PEAK_BW_GBPS,
    GB10_PEAK_TFLOPS,
    GB10_ROOFLINE_CEILINGS,
    GB10_SM121A_SPEC,
)
from modeltape.profile.analysis.scopes import NodeScopeInfo


def _finalize_op_tree(node: dict[str, Any], total_gpu_ms: float) -> dict[str, Any]:
    pf = node.pop("_prec_flops")
    if pf:
        node["precision"] = max(pf.items(), key=lambda kv: kv[1])[0]
    ms = node["time_ms"]
    sec = max(1e-9, ms / 1e3)
    node["time_ms"] = round(ms, 4)
    node["recompute_ms"] = round(node["recompute_ms"], 4)
    node["pct_time"] = round(100.0 * ms / total_gpu_ms, 2)
    node["tflops"] = round((node["flops"] / 1e12) / sec, 2) if ms > 0 else 0.0
    node["gbps"] = round((node["bytes"] / 1e9) / sec, 2) if ms > 0 else 0.0
    node["children"] = [_finalize_op_tree(c, total_gpu_ms) for c in node["children"]]
    node["children"].sort(key=lambda c: -c["time_ms"])
    node["ops"].sort(key=lambda o: -o["time_ms"])
    return node


def build_op_profile_and_roofline(
    graph: IRGraph,
    scopes: dict[int, NodeScopeInfo],
    costs: dict[int, NodeCostInfo],
    avg_node_ms: dict[int, float],
    active_precision: str,
    *,
    doc_len_sq_sum: int | None = None,
    num_docs: int | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build hierarchical .tape Op Profile tree + sortable kernel table + GB10 Roofline scatter data."""
    total_gpu_ms = max(1e-6, sum(avg_node_ms.values()))
    flat_ops: list[dict[str, Any]] = []
    roofline_points: list[dict[str, Any]] = []
    tree_map: dict[str, dict[str, Any]] = {}

    def _ensure_tree(path: str) -> dict[str, Any]:
        if path in tree_map:
            return tree_map[path]
        parts = path.split("/")
        parent_p = "/".join(parts[:-1]) if len(parts) > 1 else None
        node = {
            "id": path, "name": parts[-1], "parent_id": parent_p, "depth": len(parts) - 1,
            "time_ms": 0.0, "pct_time": 0.0, "flops": 0, "bytes": 0, "op_count": 0,
            "recompute_ms": 0.0, "max_spills": 0, "precision": "bf16",
            "_prec_flops": defaultdict(int), "children": [], "ops": [],
        }
        tree_map[path] = node
        if parent_p is not None:
            _ensure_tree(parent_p)["children"].append(node)
        return node

    root_id = graph.name or "Model"
    _ensure_tree(root_id)

    for nd in graph.nodes:
        sc = scopes[nd.id]
        cost = costs[nd.id]
        ms = float(avg_node_ms.get(nd.id, 0.0))
        if nd.op in VIEW_OPS and ms <= 0.0:
            continue

        eff_flops, pmap = node_step_precision_flops(
            nd, cost, doc_len_sq_sum=doc_len_sq_sum, num_docs=num_docs
        )
        eff_ai = (eff_flops / cost.total_bytes) if cost.total_bytes > 0 else 0.0
        sec = max(1e-9, ms / 1e3)
        tflops = (eff_flops / 1e12) / sec if ms > 0 else 0.0
        gbps = (cost.total_bytes / 1e9) / sec if ms > 0 else 0.0
        pct = 100.0 * ms / total_gpu_ms
        spills = cost.spill_stores + cost.spill_loads

        ridge = (cost.peak_tflops * 1e3) / GB10_PEAK_BW_GBPS
        if eff_flops == 0 and cost.total_bytes == 0:
            boundness = "Launch"
        elif eff_ai >= ridge * 0.85:
            boundness = "Compute"
        elif ms <= 0.012:
            boundness = "Launch"
        else:
            boundness = "Memory"

        roof_cap_tf = min(cost.peak_tflops, (eff_ai * GB10_PEAK_BW_GBPS) / 1e3)
        roof_eff_pct = (100.0 * tflops / roof_cap_tf) if roof_cap_tf > 1e-6 else 0.0

        row = {
            "node_id": nd.id, "name": sc.label, "op": nd.op.name, "category": cost.category,
            "scope": sc.scope_path, "block": sc.block_name, "submodule": sc.submodule,
            "phase": sc.phase, "stream": nd.stream.name, "precision": cost.precision,
            "sass_class": cost.sass_class, "kernel": cost.kernel_name,
            "time_ms": round(ms, 4), "pct_time": round(pct, 2),
            "flops": eff_flops, "bytes": cost.total_bytes,
            "tflops": round(tflops, 2), "gbps": round(gbps, 2),
            "ai": round(eff_ai, 2), "regs": cost.regs, "spills": spills,
            "smem_kb": round(cost.smem_bytes / 1024.0, 1), "boundness": boundness,
            "roofline_eff_pct": round(min(100.0, roof_eff_pct), 1),
            "fusions": [f["tag"] for f in cost.fusions],
            "in_shapes": [f"{v.name}: {v.dtype}{list(v.shape)}" for v in nd.inputs[:6]],
            "out_shapes": [f"{v.name}: {v.dtype}{list(v.shape)}" for v in nd.outputs[:4]],
        }
        flat_ops.append(row)

        leaf = _ensure_tree(sc.scope_path)
        leaf["ops"].append(row)
        cur_p: str | None = sc.scope_path
        while cur_p is not None:
            t_node = tree_map[cur_p]
            t_node["time_ms"] += ms
            t_node["flops"] += eff_flops
            t_node["bytes"] += cost.total_bytes
            t_node["op_count"] += 1
            if sc.phase == "recompute":
                t_node["recompute_ms"] += ms
            t_node["max_spills"] = max(t_node["max_spills"], spills)
            for pk, pfl in pmap.items():
                if pfl > 0 and pk in GB10_PEAK_TFLOPS:
                    t_node["_prec_flops"][pk] += pfl
            cur_p = t_node["parent_id"]

        if eff_flops > 0 and cost.total_bytes > 0 and ms > 0:
            roofline_points.append({
                "node_id": nd.id, "name": sc.label, "op": nd.op.name, "scope": sc.scope_path,
                "category": cost.category, "phase": sc.phase, "precision": cost.precision,
                "sass_class": cost.sass_class, "kernel": cost.kernel_name,
                "ai": round(eff_ai, 3), "tflops": round(tflops, 3),
                "gbps": round(gbps, 2), "time_ms": round(ms, 4), "pct_time": round(pct, 2),
                "boundness": boundness, "roofline_eff_pct": round(min(100.0, roof_eff_pct), 1),
                "peak_tflops": cost.peak_tflops, "regs": cost.regs, "spills": spills,
                "smem_kb": round(cost.smem_bytes / 1024.0, 1), "out_shapes": row["out_shapes"],
            })

    tree_root = _finalize_op_tree(tree_map[root_id], total_gpu_ms)
    flat_ops.sort(key=lambda o: -o["time_ms"])
    roofline_points.sort(key=lambda p: -p["time_ms"])

    by_cat: dict[str, dict[str, Any]] = {}
    for o in flat_ops:
        c = by_cat.setdefault(
            o["category"], {"category": o["category"], "time_ms": 0.0, "flops": 0, "bytes": 0, "count": 0}
        )
        c["time_ms"] += o["time_ms"]
        c["flops"] += o["flops"]
        c["bytes"] += o["bytes"]
        c["count"] += 1
    cat_list = [
        {**c, "time_ms": round(c["time_ms"], 4), "pct_time": round(100.0 * c["time_ms"] / total_gpu_ms, 2)}
        for c in by_cat.values()
    ]
    cat_list.sort(key=lambda x: -x["time_ms"])

    op_profile = {
        "total_gpu_ms": round(total_gpu_ms, 4),
        "tree": tree_root,
        "flat_ops": flat_ops,
        "categories": cat_list,
    }
    roofline = {
        "hardware": GB10_SM121A_SPEC["name"],
        "peak_bw_gbps": GB10_PEAK_BW_GBPS,
        "active_precision": active_precision,
        "ceilings": GB10_ROOFLINE_CEILINGS,
        "points": roofline_points,
    }
    return op_profile, roofline
