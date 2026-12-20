"""Profile payload aggregation (mixed-precision MFU, CUPTI HW telemetry) and atomic JSON persistence."""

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
from modeltape.profile.analysis.hw_spec import (
    BREAKDOWN_META,
    GB10_MAX_SM_CLOCK_MHZ,
    GB10_PEAK_BW_GBPS,
    GB10_SM121A_SPEC,
    SCHEMA_VERSION,
)
from modeltape.profile.analysis.kpis import build_op_profile_and_roofline
from modeltape.profile.analysis.scopes import NodeScopeInfo
from modeltape.profile.cupti_pm import _unavailable_telemetry
from modeltape.profile.export.graph_export import serialize_ir_graph
from modeltape.profile.export.memory_view import serialize_memory_plan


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


def _aggregate_precision_mfu(steps: list[dict[str, Any]], avg_wall_ms: float, avg_gpu_ms: float) -> list[dict[str, Any]]:
    n_steps = len(steps)
    acc: dict[str, dict[str, Any]] = {}
    for st in steps:
        for row in st.get("precision_mfu", []):
            pk = row["precision"]
            slot = acc.get(pk)
            if slot is None:
                acc[pk] = {
                    "precision": pk,
                    "label": row["label"],
                    "short_label": row["short_label"],
                    "sass_class": row["sass_class"],
                    "color": row["color"],
                    "peak_tflops": float(row["peak_tflops"]),
                    "op_count": int(row["op_count"]),
                    "useful_flops": float(row["useful_flops"]),
                    "recompute_flops": float(row["recompute_flops"]),
                    "hw_flops": float(row["hw_flops"]),
                    "time_ms": float(row["time_ms"]),
                }
            else:
                slot["op_count"] = max(slot["op_count"], int(row["op_count"]))
                slot["useful_flops"] += float(row["useful_flops"])
                slot["recompute_flops"] += float(row["recompute_flops"])
                slot["hw_flops"] += float(row["hw_flops"])
                slot["time_ms"] += float(row["time_ms"])

    step_sec = max(1e-9, avg_wall_ms / 1e3)
    tot_u_flops = sum(slot["useful_flops"] / n_steps for slot in acc.values())
    tot_ideal_ms = sum(
        ((slot["useful_flops"] / n_steps) / (slot["peak_tflops"] * 1e12)) * 1e3
        for slot in acc.values()
        if slot["peak_tflops"] > 0
    )
    out: list[dict[str, Any]] = []
    for slot in acc.values():
        u_fl = int(round(slot["useful_flops"] / n_steps))
        r_fl = int(round(slot["recompute_flops"] / n_steps))
        hw_fl = int(round(slot["hw_flops"] / n_steps))
        t_ms = slot["time_ms"] / n_steps
        peak_p = slot["peak_tflops"]
        achieved_tf = (hw_fl / 1e12) / (t_ms / 1e3) if t_ms > 0.0 else 0.0
        step_tf = (u_fl / 1e12) / step_sec
        active_mfu = (100.0 * achieved_tf / peak_p) if peak_p > 0.0 else 0.0
        ideal_u_p = (u_fl / (peak_p * 1e12)) * 1e3 if peak_p > 0.0 else 0.0
        step_mfu = 100.0 * ideal_u_p / max(1e-6, avg_wall_ms)
        step_hfu = 100.0 * ((hw_fl / (peak_p * 1e12)) * 1e3) / max(1e-6, avg_wall_ms)
        out.append({
            "precision": slot["precision"],
            "label": slot["label"],
            "short_label": slot["short_label"],
            "sass_class": slot["sass_class"],
            "color": slot["color"],
            "peak_tflops": peak_p,
            "op_count": slot["op_count"],
            "useful_flops": u_fl,
            "recompute_flops": r_fl,
            "hw_flops": hw_fl,
            "pct_flops": round(100.0 * u_fl / max(1.0, tot_u_flops), 2),
            "pct_ideal_time": round(100.0 * ideal_u_p / max(1e-9, tot_ideal_ms), 2),
            "time_ms": round(t_ms, 4),
            "pct_step_time": round(100.0 * t_ms / max(1e-6, avg_wall_ms), 2),
            "pct_gpu_time": round(100.0 * t_ms / max(1e-6, avg_gpu_ms), 2),
            "achieved_tflops": round(achieved_tf, 2),
            "step_tflops": round(step_tf, 2),
            "active_mfu_pct": round(active_mfu, 2),
            "step_mfu_contrib_pct": round(step_mfu, 2),
            "step_hfu_contrib_pct": round(step_hfu, 2),
        })
    out.sort(key=lambda r: (-r["time_ms"], -r["hw_flops"]))
    return out


def _aggregate_hw_telemetry(steps: list[dict[str, Any]]) -> dict[str, Any]:
    avail_tels = [st["hardware_telemetry"] for st in steps if st.get("hardware_telemetry", {}).get("available")]
    if not avail_tels:
        last_tel = steps[-1].get("hardware_telemetry") if steps else None
        if isinstance(last_tel, dict):
            return last_tel
        return _unavailable_telemetry("not_collected", "No CUPTI hardware telemetry captured")

    num_keys = (
        "l2_util_pct", "l2_hit_rate_pct", "l2_bw_gbps", "l2_miss_bw_gbps", "l2_amplification",
        "dram_bw_gbps", "dram_util_pct", "dram_rx_gbps", "dram_tx_gbps",
        "tensor_pipe_util_pct", "hmma_pipe_util_pct", "imma_pipe_util_pct",
        "sm_clock_mhz", "clock_ratio_pct", "tfu_pct",
    )
    agg: dict[str, Any] = {
        "available": True,
        "status": "ok",
        "reason": "",
        "chip_name": avail_tels[-1].get("chip_name", ""),
        "dram_bw_source": avail_tels[-1].get("dram_bw_source"),
        "max_sm_clock_mhz": float(avail_tels[-1].get("max_sm_clock_mhz", GB10_MAX_SM_CLOCK_MHZ)),
        "num_samples": sum(int(t.get("num_samples", 0)) for t in avail_tels),
        "overflow": any(bool(t.get("overflow", False)) for t in avail_tels),
        "sampling_interval_ms": avail_tels[-1].get("sampling_interval_ms", 0.0),
        "metrics_collected": avail_tels[-1].get("metrics_collected", []),
        "samples": avail_tels[-1].get("samples", []),
    }
    for k in num_keys:
        vals = [float(t[k]) for t in avail_tels if t.get(k) is not None]
        agg[k] = round(sum(vals) / len(vals), 2) if vals else None
    return agg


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

    avg_wall_ms = sum(float(st["wall_ms"]) for st in steps) / n_steps
    avg_gpu_ms = sum(float(st["gpu_active_ms"]) for st in steps) / n_steps
    avg_precision_mfu = _aggregate_precision_mfu(steps, avg_wall_ms, avg_gpu_ms)
    avg_hw_telemetry = _aggregate_hw_telemetry(steps)

    avg_logical_bw = _avg("logical_bw_gbps")
    if avg_hw_telemetry.get("available") and avg_hw_telemetry.get("dram_bw_gbps") is not None:
        avg_bw = float(avg_hw_telemetry["dram_bw_gbps"])
        avg_bw_util = float(avg_hw_telemetry.get("dram_util_pct") or (100.0 * avg_bw / GB10_PEAK_BW_GBPS))
        bw_source = str(avg_hw_telemetry.get("dram_bw_source") or "cupti_dram")
    else:
        avg_bw = avg_logical_bw
        avg_bw_util = 100.0 * avg_logical_bw / GB10_PEAK_BW_GBPS
        bw_source = "analytical_logical"

    tc_rows = [r for r in avg_precision_mfu if r["precision"] not in ("vector", "f32")]
    summary_rows = tc_rows if tc_rows else avg_precision_mfu
    avg_precision_summary = [
        {
            "precision": r["precision"],
            "short_label": r["short_label"],
            "active_mfu_pct": r["active_mfu_pct"],
            "pct_flops": r["pct_flops"],
            "pct_step_time": r["pct_step_time"],
            "step_mfu_contrib_pct": r["step_mfu_contrib_pct"],
            "peak_tflops": r["peak_tflops"],
        }
        for r in summary_rows
    ]
    avg_precisions_used = [r["precision"] for r in summary_rows]

    avg_kpis = {
        "mfu_pct": round(_avg("mfu_pct"), 2),
        "hfu_pct": round(_avg("hfu_pct"), 2),
        "goodput_pct": round(_avg("goodput_pct"), 2),
        "active_precision": "mixed" if len(avg_precisions_used) > 1 else (avg_precisions_used[0] if avg_precisions_used else active_precision),
        "precisions_used": avg_precisions_used,
        "precision_summary": avg_precision_summary,
        "peak_tflops": round(_avg("peak_tflops"), 2),
        "dominant_peak_tflops": peak_tflops,
        "achieved_model_tflops": round(_avg("achieved_model_tflops"), 2),
        "achieved_useful_tflops": round(_avg("achieved_useful_tflops"), 2),
        "achieved_hw_tflops": round(_avg("achieved_hw_tflops"), 2),
        "achieved_bw_gbps": round(avg_bw, 2),
        "logical_bw_gbps": round(avg_logical_bw, 2),
        "bw_util_pct": round(avg_bw_util, 2),
        "bw_source": bw_source,
        "throughput_tok_s": round(_avg("throughput_tok_s"), 1),
        "raw_throughput_tok_s": round(_avg("raw_throughput_tok_s"), 1),
        "step_time_ms": round(_avg("step_time_ms"), 3),
        "packing_util_pct": round(_avg("packing_util_pct"), 2),
    }

    bd_ms_sum: dict[str, float] = defaultdict(float)
    for st in steps:
        for seg in st["breakdown"]:
            bd_ms_sum[seg["key"]] += float(seg["ms"])
    avg_bd_wall = max(1e-4, sum(bd_ms_sum.values()) / n_steps)
    avg_breakdown = [
        {
            "key": k, "label": lbl, "color": col,
            "ms": round(bd_ms_sum[k] / n_steps, 4),
            "pct": round(100.0 * (bd_ms_sum[k] / n_steps) / avg_bd_wall, 2),
        }
        for k, lbl, col in BREAKDOWN_META
    ]

    sq_vals = [int(st["doc_len_sq_sum"]) for st in steps if st.get("doc_len_sq_sum") is not None]
    avg_doc_len_sq = int(round(sum(sq_vals) / len(sq_vals))) if sq_vals else None
    avg_num_docs = int(round(sum(int(st.get("num_docs", 1)) for st in steps) / n_steps))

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
        model.graph, scopes, costs, avg_node_ms, active_precision,
        doc_len_sq_sum=avg_doc_len_sq, num_docs=avg_num_docs,
    )
    ir_graph = serialize_ir_graph(
        model.graph, model.mem_plan, scopes, costs, avg_node_ms, looped_roots,
        doc_len_sq_sum=avg_doc_len_sq, num_docs=avg_num_docs,
    )
    diagnostics = build_diagnostics(avg_kpis, avg_breakdown, op_profile, memory, cudagraph_on)

    graph = model.graph
    n_fwd = sum(1 for nd in graph.nodes if not nd.is_backward)
    n_rc = sum(1 for nd in graph.nodes if nd.attrs.get("_recomputed"))
    n_param_elems = sum(numel(p.local_shape) for p in graph.params.values())

    avg_useful_flops = int(round(sum(int(st["useful_flops"]) for st in steps) / n_steps))
    avg_hw_flops = int(round(sum(int(st["hw_flops"]) for st in steps) / n_steps))
    precision_hw = {
        "overall_mfu_pct": avg_kpis["mfu_pct"],
        "overall_hfu_pct": avg_kpis["hfu_pct"],
        "effective_peak_tflops": avg_kpis["peak_tflops"],
        "achieved_model_tflops": avg_kpis["achieved_model_tflops"],
        "achieved_hw_tflops": avg_kpis["achieved_hw_tflops"],
        "useful_flops": avg_useful_flops,
        "hw_flops": avg_hw_flops,
        "step_time_ms": avg_kpis["step_time_ms"],
        "gpu_active_ms": round(avg_gpu_ms, 4),
        "logical_bw_gbps": avg_kpis["logical_bw_gbps"],
        "achieved_bw_gbps": avg_kpis["achieved_bw_gbps"],
        "bw_util_pct": avg_kpis["bw_util_pct"],
        "bw_source": bw_source,
        "precision_mfu": avg_precision_mfu,
        "hardware_telemetry": avg_hw_telemetry,
    }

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
        "precision_hw": precision_hw,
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
