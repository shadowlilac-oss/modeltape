"""Profile payload aggregation and atomic JSON persistence."""

from __future__ import annotations

import datetime as _dt
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

from modeltape.ir.graph import numel
from modeltape.profile.analysis.cost_model import NodeCostInfo
from modeltape.profile.analysis.diagnostics import build_diagnostics
from modeltape.profile.export.graph_export import serialize_ir_graph
from modeltape.profile.analysis.hw_spec import BREAKDOWN_META, GB10_SM121A_SPEC, SCHEMA_VERSION
from modeltape.profile.analysis.kpis import build_op_profile_and_roofline
from modeltape.profile.export.memory_view import serialize_memory_plan
from modeltape.profile.analysis.scopes import NodeScopeInfo


def _aggregate_input_pipeline(steps: list[dict[str, Any]]) -> dict[str, Any]:
    n_steps = len(steps)
    return {
        "packing_util_pct": round(sum(s["input_pipeline"]["packing_util_pct"] for s in steps) / n_steps, 2),
        "loss_density_pct": round(sum(s["input_pipeline"]["loss_density_pct"] for s in steps) / n_steps, 2),
        "avg_wait_ms": round(sum(s["input_pipeline"]["wait_ms"] for s in steps) / n_steps, 4),
        "avg_stall_pct": round(sum(s["input_pipeline"]["stall_pct"] for s in steps) / n_steps, 2),
        "avg_docs_per_batch": round(sum(s["input_pipeline"]["num_docs"] for s in steps) / n_steps, 1),
        "max_docs": steps[-1]["input_pipeline"]["max_docs"],
        "tokenize_tok_s": round(max((s["input_pipeline"]["tokenize_tok_s"] for s in steps), default=0.0), 1),
        "ring_slots": steps[-1]["input_pipeline"]["ring_slots"],
        "ring_depth": steps[-1]["input_pipeline"]["ring_depth"],
        "pinned_memory": steps[-1]["input_pipeline"]["pinned_memory"],
        "rust_tokenizer": steps[-1]["input_pipeline"]["rust_tokenizer"],
        "grace_workers": steps[-1]["input_pipeline"]["grace_workers"],
        "fadvise_bytes_evicted": steps[-1]["input_pipeline"]["fadvise_bytes_evicted"],
        "fadvise_calls": steps[-1]["input_pipeline"]["fadvise_calls"],
        "source_kind": steps[-1]["input_pipeline"]["source_kind"],
        "per_step": [
            {
                "step_idx": s["step_idx"],
                "wall_ms": s["wall_ms"],
                "gpu_ms": s["gpu_active_ms"],
                "wait_ms": s["input_pipeline"]["wait_ms"],
                "stall_pct": s["input_pipeline"]["stall_pct"],
                "packing_util_pct": s["input_pipeline"]["packing_util_pct"],
                "loss_density_pct": s["input_pipeline"]["loss_density_pct"],
                "num_docs": s["input_pipeline"]["num_docs"],
                "tokens_real": s["tokens_real"],
                "tokens_total": s["tokens_total"],
            }
            for s in steps
        ],
    }


def assemble_profile_payload(
    *,
    model: Any,
    run_name: str,
    mode: str,
    steps: list[dict[str, Any]],
    scopes: dict[int, NodeScopeInfo],
    looped_roots: dict[str, int],
    costs: dict[int, NodeCostInfo],
    active_precision: str,
    peak_tflops: float,
    seq_len: int,
    optimizer: Any,
) -> dict[str, Any]:
    """Assemble the complete JSON-serializable profile payload from recorded steps & graph metadata."""
    n_steps = len(steps)
    node_ms_sum: dict[int, float] = defaultdict(float)
    for st in steps:
        for nid, _, dur in st["node_timings"]:
            node_ms_sum[int(nid)] += float(dur)
    avg_node_ms = {nid: val / n_steps for nid, val in node_ms_sum.items()}

    def _avg(key: str) -> float:
        return sum(float(st["kpis"][key]) for st in steps) / n_steps

    avg_kpis = {
        "mfu_pct": round(_avg("mfu_pct"), 2),
        "hfu_pct": round(_avg("hfu_pct"), 2),
        "goodput_pct": round(_avg("goodput_pct"), 2),
        "active_precision": active_precision,
        "peak_tflops": peak_tflops,
        "achieved_model_tflops": round(_avg("achieved_model_tflops"), 2),
        "achieved_useful_tflops": round(_avg("achieved_useful_tflops"), 2),
        "achieved_hw_tflops": round(_avg("achieved_hw_tflops"), 2),
        "achieved_bw_gbps": round(_avg("achieved_bw_gbps"), 2),
        "bw_util_pct": round(_avg("bw_util_pct"), 2),
        "throughput_tok_s": round(_avg("throughput_tok_s"), 1),
        "raw_throughput_tok_s": round(_avg("raw_throughput_tok_s"), 1),
        "step_time_ms": round(_avg("step_time_ms"), 3),
        "packing_util_pct": round(_avg("packing_util_pct"), 2),
    }

    bd_ms_sum: dict[str, float] = defaultdict(float)
    for st in steps:
        for seg in st["breakdown"]:
            bd_ms_sum[seg["key"]] += float(seg["ms"])
    avg_wall = max(1e-4, sum(bd_ms_sum.values()) / n_steps)
    avg_breakdown = [
        {
            "key": k, "label": lbl, "color": col,
            "ms": round(bd_ms_sum[k] / n_steps, 4),
            "pct": round(100.0 * (bd_ms_sum[k] / n_steps) / avg_wall, 2),
        }
        for k, lbl, col in BREAKDOWN_META
    ]

    ex = getattr(model, "executor", None)
    cubins = model.cubins if hasattr(model, "cubins") else {}
    n_kernels = sum(len(getattr(c, "kernels", ())) for c in cubins.values())
    max_spills = max(
        (max(k.spill_stores, k.spill_loads) for c in cubins.values() for k in getattr(c, "kernels", ())),
        default=0,
    )
    cudagraph_on = bool(getattr(ex, "use_cudagraph", False)) if ex is not None else False

    opt_bytes_override = None
    if optimizer is None:
        for st in steps:
            for sp in st["trace_spans"]:
                if sp["lane"] == "Optimizer" and sp["bytes"] > 0:
                    opt_bytes_override = sp["bytes"]
                    break

    memory = serialize_memory_plan(
        model.graph, model.mem_plan, scopes,
        executor=ex, optimizer=optimizer, optimizer_bytes_override=opt_bytes_override,
    )
    op_profile, roofline = build_op_profile_and_roofline(
        model.graph, scopes, costs, avg_node_ms, active_precision
    )
    ir_graph = serialize_ir_graph(
        model.graph, model.mem_plan, scopes, costs, avg_node_ms, looped_roots
    )
    diagnostics = build_diagnostics(avg_kpis, avg_breakdown, op_profile, memory, cudagraph_on)

    graph = model.graph
    n_fwd = sum(1 for nd in graph.nodes if not nd.is_backward)
    n_rc = sum(1 for nd in graph.nodes if nd.attrs.get("_recomputed"))
    n_param_elems = sum(numel(p.local_shape) for p in graph.params.values())

    return {
        "schema_version": SCHEMA_VERSION,
        "run_name": run_name,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "mode": mode,
        "hardware": GB10_SM121A_SPEC,
        "model": {
            "name": graph.name,
            "num_params": len(graph.params),
            "total_param_elements": int(n_param_elems),
            "num_fwd_nodes": n_fwd,
            "num_recompute_nodes": n_rc,
            "num_bwd_nodes": len(graph.nodes) - n_fwd,
            "num_total_nodes": len(graph.nodes),
            "seq_len": seq_len,
            "cudagraph": cudagraph_on,
            "cubin_count": len(cubins),
            "kernel_count": n_kernels,
            "max_spill_bytes": int(max_spills),
            "frontend_compile_ms": round(float(getattr(model, "frontend_compile_ms", 0.0)), 2),
            "looped_blocks": dict(looped_roots),
        },
        "summary": {
            "num_steps": n_steps,
            "kpis": avg_kpis,
            "breakdown": avg_breakdown,
            "top_ops": op_profile["flat_ops"][:10],
            "diagnostics": diagnostics,
        },
        "steps": steps,
        "op_profile": op_profile,
        "roofline": roofline,
        "memory": memory,
        "graph": ir_graph,
        "input_pipeline": _aggregate_input_pipeline(steps),
    }


def save_profile_json(logdir: Path, run_name: str, payload: dict[str, Any]) -> Path:
    """Atomically persist `modeltape_profile.json` under `<logdir>/<run_name>/`."""
    run_dir = logdir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    out_path = run_dir / "modeltape_profile.json"
    tmp_path = run_dir / f".modeltape_profile.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    os.replace(tmp_path, out_path)
    return out_path
