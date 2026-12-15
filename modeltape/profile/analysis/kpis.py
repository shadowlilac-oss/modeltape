"""Exact GB10 SM121A step KPI math (MFU, HFU, Goodput, 8-segment breakdown) + Op Profile / Roofline."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from modeltape.dist.spec import StreamId
from modeltape.ir.graph import IRGraph
from modeltape.ir.ops import COLLECTIVE_OPS, OpKind, VIEW_OPS
from modeltape.profile.analysis.cost_model import NodeCostInfo
from modeltape.profile.analysis.hw_spec import (
    BREAKDOWN_META,
    GB10_GRACE_CORES,
    GB10_PEAK_BW_GBPS,
    GB10_PEAK_TFLOPS,
    GB10_ROOFLINE_CEILINGS,
    GB10_SM121A_SPEC,
    _safe_float,
)
from modeltape.profile.analysis.scopes import NodeScopeInfo


def _merge_intervals(ivs: list[tuple[float, float]]) -> list[tuple[float, float]]:
    if not ivs:
        return []
    s = sorted(ivs)
    out = [s[0]]
    for a, b in s[1:]:
        pa, pb = out[-1]
        if a <= pb:
            out[-1] = (pa, max(pb, b))
        else:
            out.append((a, b))
    return out


def _exposed_duration(
    target: list[tuple[float, float]], cover: list[tuple[float, float]]
) -> float:
    t_m = _merge_intervals(target)
    c_m = _merge_intervals(cover)
    exposed = 0.0
    ci = 0
    for a, b in t_m:
        cur = a
        while ci < len(c_m) and c_m[ci][1] <= cur:
            ci += 1
        j = ci
        while j < len(c_m) and c_m[j][0] < b:
            ca, cb = c_m[j]
            if ca > cur:
                exposed += ca - cur
            cur = max(cur, cb)
            if cur >= b:
                break
            j += 1
        if cur < b:
            exposed += b - cur
    return max(0.0, exposed)


def _collect_step_spans(
    graph: IRGraph,
    scopes: dict[int, NodeScopeInfo],
    costs: dict[int, NodeCostInfo],
    node_spans: dict[int, tuple[float, float]],
) -> dict[str, Any]:
    """Accumulate per-stream durations, intervals, FLOPs/bytes, and GPU trace spans for one step."""
    useful_flops = recompute_flops = total_bytes = 0
    compute_non_rc_ms = recompute_ms = comm_ms = io_ms = gpu_end_ms = 0.0
    compute_intervals: list[tuple[float, float]] = []
    comm_intervals: list[tuple[float, float]] = []
    io_intervals: list[tuple[float, float]] = []
    node_timings_compact: list[list[Any]] = []
    trace_spans: list[dict[str, Any]] = []

    for nd in graph.nodes:
        start_ms, dur_ms = node_spans.get(nd.id, (0.0, 0.0))
        cost = costs[nd.id]
        sc = scopes[nd.id]
        is_rc = sc.phase == "recompute"

        if is_rc:
            recompute_flops += cost.flops
        else:
            useful_flops += cost.flops
        total_bytes += cost.total_bytes

        end_ms = start_ms + dur_ms
        if end_ms > gpu_end_ms:
            gpu_end_ms = end_ms

        is_nvme = nd.stream == StreamId.IO or (
            nd.op in (OpKind.ENGRAM, OpKind.BWD_ENGRAM)
            and str(nd.attrs.get("offload", "gpu")).lower() == "nvme"
        )
        if is_nvme:
            io_ms += dur_ms
            if dur_ms > 0:
                io_intervals.append((start_ms, end_ms))
            lane = "StreamId.IO"
        elif nd.stream == StreamId.COMM or nd.op in COLLECTIVE_OPS:
            comm_ms += dur_ms
            if dur_ms > 0:
                comm_intervals.append((start_ms, end_ms))
            lane = "StreamId.COMM"
        else:
            if is_rc:
                recompute_ms += dur_ms
            else:
                compute_non_rc_ms += dur_ms
            if dur_ms > 0:
                compute_intervals.append((start_ms, end_ms))
            lane = "StreamId.COMPUTE"

        if dur_ms > 0.0 or nd.op not in VIEW_OPS:
            node_timings_compact.append([nd.id, round(start_ms, 4), round(dur_ms, 4)])
        if dur_ms > 0.0:
            tflops_op = (cost.flops / 1e12) / (dur_ms / 1e3)
            gbps_op = (cost.total_bytes / 1e9) / (dur_ms / 1e3)
            trace_spans.append({
                "id": f"n{nd.id}",
                "node_id": nd.id,
                "lane": lane,
                "name": sc.label,
                "op": nd.op.name,
                "scope": sc.scope_path,
                "phase": sc.phase,
                "category": cost.category,
                "precision": cost.precision,
                "kernel": cost.kernel_name,
                "start_ms": round(start_ms, 4),
                "dur_ms": round(dur_ms, 4),
                "flops": cost.flops,
                "bytes": cost.total_bytes,
                "tflops": round(tflops_op, 2),
                "gbps": round(gbps_op, 2),
                "regs": cost.regs,
                "spills": cost.spill_stores + cost.spill_loads,
                "smem_kb": round(cost.smem_bytes / 1024.0, 1),
                "shapes": [f"{v.dtype}{list(v.shape)}" for v in nd.outputs],
            })

    return {
        "useful_flops": useful_flops,
        "recompute_flops": recompute_flops,
        "total_bytes": total_bytes,
        "compute_non_rc_ms": compute_non_rc_ms,
        "recompute_ms": recompute_ms,
        "comm_ms": comm_ms,
        "io_ms": io_ms,
        "gpu_end_ms": gpu_end_ms,
        "compute_intervals": compute_intervals,
        "comm_intervals": comm_intervals,
        "io_intervals": io_intervals,
        "node_timings_compact": node_timings_compact,
        "trace_spans": trace_spans,
    }


def _append_host_and_opt_spans(
    trace_spans: list[dict[str, Any]],
    *,
    step_idx: int,
    dl_wait: float,
    opt_ms: float,
    gpu_end_ms: float,
    tokens_total: int,
    tokens_real: int,
    num_docs: int,
    optimizer_name: str,
    input_meta: dict[str, Any],
) -> None:
    if dl_wait > 0.0 or input_meta.get("prefetch_ms", 0.0) > 0.0:
        dl_dur = dl_wait if dl_wait > 0.0 else float(input_meta.get("prefetch_ms", 0.0))
        trace_spans.append({
            "id": f"dl_s{step_idx}",
            "node_id": -1,
            "lane": "DataLoader",
            "name": f"PackedDataLoader ({num_docs} docs, {100.0 * tokens_real / max(1, tokens_total):.1f}% pack)",
            "op": "DATALOADER",
            "scope": "Host/DataLoader",
            "phase": "host",
            "category": "DataLoader",
            "precision": "i32",
            "kernel": "grace_rust_binpack_prefetch",
            "start_ms": 0.0,
            "dur_ms": round(max(0.05, dl_dur), 4),
            "flops": 0,
            "bytes": tokens_total * 12,
            "tflops": 0.0,
            "gbps": round((tokens_total * 12 / 1e9) / max(1e-6, dl_dur / 1e3), 2),
            "regs": 0,
            "spills": 0,
            "smem_kb": 0.0,
            "shapes": [f"i32[{tokens_total}]"],
        })

    if opt_ms > 0.0:
        opt_bytes = int(input_meta.get("optimizer_bytes", 0))
        trace_spans.append({
            "id": f"opt_s{step_idx}",
            "node_id": -2,
            "lane": "Optimizer",
            "name": f"{optimizer_name}.step()",
            "op": "OPTIMIZER",
            "scope": f"Optimizer/{optimizer_name}",
            "phase": "optim",
            "category": "Optimizer",
            "precision": input_meta.get("optimizer_master_dtype", "fp4"),
            "kernel": "mt_laprop_soap_eco_step",
            "start_ms": round(gpu_end_ms + 0.05, 4),
            "dur_ms": round(opt_ms, 4),
            "flops": 0,
            "bytes": opt_bytes,
            "tflops": 0.0,
            "gbps": round((opt_bytes / 1e9) / max(1e-6, opt_ms / 1e3), 2),
            "regs": 72,
            "spills": 0,
            "smem_kb": 16.0,
            "shapes": [],
        })


def compute_step_kpis(
    *,
    step_idx: int,
    graph: IRGraph,
    scopes: dict[int, NodeScopeInfo],
    costs: dict[int, NodeCostInfo],
    node_spans: dict[int, tuple[float, float]],
    wall_ms: float,
    active_precision: str,
    peak_tflops: float,
    tokens_total: int,
    tokens_real: int,
    tokens_loss: int,
    num_docs: int,
    max_docs: int,
    dataloader_wait_ms: float,
    optimizer_ms: float,
    optimizer_name: str,
    loss: float | None,
    input_meta: dict[str, Any],
) -> dict[str, Any]:
    """Compute exact MFU, HFU, Goodput, 8-segment step breakdown, GB/s, tok/s, and multi-lane trace spans."""
    acc = _collect_step_spans(graph, scopes, costs, node_spans)
    dl_wait = max(0.0, float(dataloader_wait_ms))
    opt_ms = max(0.0, float(optimizer_ms))
    _append_host_and_opt_spans(
        acc["trace_spans"],
        step_idx=step_idx,
        dl_wait=dl_wait,
        opt_ms=opt_ms,
        gpu_end_ms=acc["gpu_end_ms"],
        tokens_total=tokens_total,
        tokens_real=tokens_real,
        num_docs=num_docs,
        optimizer_name=optimizer_name,
        input_meta=input_meta,
    )

    comm_exposed_ms = (
        _exposed_duration(acc["comm_intervals"], acc["compute_intervals"]) if acc["comm_intervals"] else 0.0
    )
    io_exposed_ms = (
        _exposed_duration(acc["io_intervals"], acc["compute_intervals"]) if acc["io_intervals"] else 0.0
    )

    packing_util = max(0.0, min(1.0, tokens_real / max(1, tokens_total)))
    useful_compute_ms = acc["compute_non_rc_ms"] * packing_util
    packing_slack_ms = acc["compute_non_rc_ms"] * (1.0 - packing_util)
    recompute_ms = acc["recompute_ms"]

    accounted_ms = (
        useful_compute_ms + recompute_ms + packing_slack_ms + dl_wait + comm_exposed_ms + io_exposed_ms + opt_ms
    )
    eff_wall_ms = max(wall_ms, accounted_ms, 1e-4)
    launch_overhead_ms = max(0.0, eff_wall_ms - accounted_ms)
    gpu_active_ms = max(1e-4, acc["compute_non_rc_ms"] + recompute_ms + comm_exposed_ms + io_exposed_ms)

    useful_flops = acc["useful_flops"]
    recompute_flops = acc["recompute_flops"]
    hw_flops = useful_flops + recompute_flops
    step_sec = eff_wall_ms / 1e3
    gpu_sec = gpu_active_ms / 1e3

    achieved_model_tflops = (useful_flops / 1e12) / step_sec
    achieved_useful_tflops = (useful_flops * packing_util / 1e12) / step_sec
    achieved_hw_tflops = (hw_flops / 1e12) / step_sec
    mfu_pct = (100.0 * achieved_model_tflops / peak_tflops) if peak_tflops > 0 else 0.0
    hfu_pct = (100.0 * achieved_hw_tflops / peak_tflops) if peak_tflops > 0 else 0.0
    goodput_pct = 100.0 * useful_compute_ms / eff_wall_ms
    achieved_bw_gbps = (acc["total_bytes"] / 1e9) / gpu_sec
    bw_util_pct = 100.0 * achieved_bw_gbps / GB10_PEAK_BW_GBPS

    raw_parts = {
        "useful_compute": useful_compute_ms,
        "recompute": recompute_ms,
        "packing_slack": packing_slack_ms,
        "dataloader_stall": dl_wait,
        "comm_sync": comm_exposed_ms,
        "nvme_io": io_exposed_ms,
        "optimizer_step": opt_ms,
        "launch_overhead": launch_overhead_ms,
    }
    breakdown = [
        {"key": k, "label": lbl, "color": col, "ms": round(raw_parts[k], 4), "pct": round(100.0 * raw_parts[k] / eff_wall_ms, 2)}
        for k, lbl, col in BREAKDOWN_META
    ]

    return {
        "step_idx": int(step_idx),
        "loss": round(float(loss), 5) if loss is not None else None,
        "wall_ms": round(eff_wall_ms, 4),
        "gpu_active_ms": round(gpu_active_ms, 4),
        "tokens_total": int(tokens_total),
        "tokens_real": int(tokens_real),
        "tokens_loss": int(tokens_loss),
        "packing_util_pct": round(packing_util * 100.0, 2),
        "loss_density_pct": round(100.0 * tokens_loss / max(1, tokens_total), 2),
        "num_docs": int(num_docs),
        "max_docs": int(max_docs),
        "useful_flops": int(useful_flops),
        "recompute_flops": int(recompute_flops),
        "hw_flops": int(hw_flops),
        "total_bytes": int(acc["total_bytes"]),
        "kpis": {
            "mfu_pct": round(mfu_pct, 2),
            "hfu_pct": round(hfu_pct, 2),
            "goodput_pct": round(goodput_pct, 2),
            "active_precision": active_precision,
            "peak_tflops": peak_tflops,
            "achieved_model_tflops": round(achieved_model_tflops, 2),
            "achieved_useful_tflops": round(achieved_useful_tflops, 2),
            "achieved_hw_tflops": round(achieved_hw_tflops, 2),
            "achieved_bw_gbps": round(achieved_bw_gbps, 2),
            "bw_util_pct": round(bw_util_pct, 2),
            "throughput_tok_s": round(tokens_real / step_sec, 1),
            "raw_throughput_tok_s": round(tokens_total / step_sec, 1),
            "step_time_ms": round(eff_wall_ms, 3),
            "packing_util_pct": round(packing_util * 100.0, 2),
        },
        "breakdown": breakdown,
        "node_timings": acc["node_timings_compact"],
        "trace_spans": acc["trace_spans"],
        "input_pipeline": {
            "wait_ms": round(dl_wait, 4),
            "stall_pct": round(100.0 * dl_wait / eff_wall_ms, 2),
            "packing_util_pct": round(packing_util * 100.0, 2),
            "loss_density_pct": round(100.0 * tokens_loss / max(1, tokens_total), 2),
            "num_docs": int(num_docs),
            "max_docs": int(max_docs),
            "tokenize_tok_s": round(_safe_float(input_meta.get("tokenize_tok_s", 0.0)), 1),
            "ring_slots": int(input_meta.get("ring_slots", 0)),
            "ring_depth": int(input_meta.get("ring_depth", 0)),
            "pinned_memory": bool(input_meta.get("pinned_memory", False)),
            "rust_tokenizer": bool(input_meta.get("rust_tokenizer", False)),
            "grace_workers": int(input_meta.get("grace_workers", GB10_GRACE_CORES)),
            "fadvise_bytes_evicted": int(input_meta.get("fadvise_bytes_evicted", 0)),
            "fadvise_calls": int(input_meta.get("fadvise_calls", 0)),
            "source_kind": str(input_meta.get("source_kind", "synthetic")),
        },
    }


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
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build hierarchical .tape Op Profile tree + sortable flat kernel table + GB10 Roofline scatter data."""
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

        sec = max(1e-9, ms / 1e3)
        tflops = (cost.flops / 1e12) / sec if ms > 0 else 0.0
        gbps = (cost.total_bytes / 1e9) / sec if ms > 0 else 0.0
        pct = 100.0 * ms / total_gpu_ms
        spills = cost.spill_stores + cost.spill_loads

        ridge = (cost.peak_tflops * 1e3) / GB10_PEAK_BW_GBPS
        if cost.flops == 0 and cost.total_bytes == 0:
            boundness = "Launch"
        elif cost.arithmetic_intensity >= ridge * 0.85:
            boundness = "Compute"
        elif ms <= 0.012:
            boundness = "Launch"
        else:
            boundness = "Memory"

        roof_cap_tf = min(cost.peak_tflops, (cost.arithmetic_intensity * GB10_PEAK_BW_GBPS) / 1e3)
        roof_eff_pct = (100.0 * tflops / roof_cap_tf) if roof_cap_tf > 1e-6 else 0.0

        row = {
            "node_id": nd.id, "name": sc.label, "op": nd.op.name, "category": cost.category,
            "scope": sc.scope_path, "block": sc.block_name, "submodule": sc.submodule,
            "phase": sc.phase, "stream": nd.stream.name, "precision": cost.precision,
            "sass_class": cost.sass_class, "kernel": cost.kernel_name,
            "time_ms": round(ms, 4), "pct_time": round(pct, 2),
            "flops": cost.flops, "bytes": cost.total_bytes,
            "tflops": round(tflops, 2), "gbps": round(gbps, 2),
            "ai": round(cost.arithmetic_intensity, 2), "regs": cost.regs, "spills": spills,
            "smem_kb": round(cost.smem_bytes / 1024.0, 1), "boundness": boundness,
            "roofline_eff_pct": round(min(100.0, roof_eff_pct), 1),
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
            t_node["flops"] += cost.flops
            t_node["bytes"] += cost.total_bytes
            t_node["op_count"] += 1
            if sc.phase == "recompute":
                t_node["recompute_ms"] += ms
            t_node["max_spills"] = max(t_node["max_spills"], spills)
            if cost.flops > 0 and cost.precision in GB10_PEAK_TFLOPS:
                t_node["_prec_flops"][cost.precision] += cost.flops
            cur_p = t_node["parent_id"]

        if cost.flops > 0 and cost.total_bytes > 0 and ms > 0:
            roofline_points.append({
                "node_id": nd.id, "name": sc.label, "op": nd.op.name, "scope": sc.scope_path,
                "category": cost.category, "phase": sc.phase, "precision": cost.precision,
                "sass_class": cost.sass_class, "kernel": cost.kernel_name,
                "ai": round(cost.arithmetic_intensity, 3), "tflops": round(tflops, 3),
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
        c = by_cat.setdefault(o["category"], {"category": o["category"], "time_ms": 0.0, "flops": 0, "bytes": 0, "count": 0})
        c["time_ms"] += o["time_ms"]
        c["flops"] += o["flops"]
        c["bytes"] += o["bytes"]
        c["count"] += 1
    cat_list = [
        {**c, "time_ms": round(c["time_ms"], 4), "pct_time": round(100.0 * c["time_ms"] / total_gpu_ms, 2)}
        for c in by_cat.values()
    ]
    cat_list.sort(key=lambda x: -x["time_ms"])

    op_profile = {"total_gpu_ms": round(total_gpu_ms, 4), "tree": tree_root, "flat_ops": flat_ops, "categories": cat_list}
    roofline = {
        "hardware": GB10_SM121A_SPEC["name"], "peak_bw_gbps": GB10_PEAK_BW_GBPS,
        "active_precision": active_precision, "ceilings": GB10_ROOFLINE_CEILINGS, "points": roofline_points,
    }
    return op_profile, roofline
