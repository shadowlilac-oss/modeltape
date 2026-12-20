"""Exact GB10 SM121A step KPI math (mixed-precision & per-precision MFU, Goodput, hardware telemetry)."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from modeltape.dist.spec import StreamId
from modeltape.ir.graph import IRGraph
from modeltape.ir.ops import COLLECTIVE_OPS, OpKind, VIEW_OPS
from modeltape.profile.analysis.cost_model import NodeCostInfo, node_step_precision_flops
from modeltape.profile.analysis.hw_spec import (
    BREAKDOWN_META,
    GB10_GRACE_CORES,
    GB10_PEAK_BW_GBPS,
    GB10_PEAK_TFLOPS,
    _safe_float,
    precision_meta,
)
from modeltape.profile.analysis.roofline import _finalize_op_tree, build_op_profile_and_roofline
from modeltape.profile.analysis.scopes import NodeScopeInfo
from modeltape.profile.cupti_pm import _unavailable_telemetry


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
    *,
    doc_len_sq_sum: int | None = None,
    num_docs: int | None = None,
) -> dict[str, Any]:
    """Accumulate per-stream durations, per-precision FLOPs/time, bytes, and trace spans for one step."""
    useful_flops = recompute_flops = total_bytes = 0
    compute_non_rc_ms = recompute_ms = comm_ms = io_ms = gpu_end_ms = 0.0
    compute_intervals: list[tuple[float, float]] = []
    comm_intervals: list[tuple[float, float]] = []
    io_intervals: list[tuple[float, float]] = []
    node_timings_compact: list[list[Any]] = []
    trace_spans: list[dict[str, Any]] = []

    prec_useful_flops: dict[str, int] = defaultdict(int)
    prec_recomp_flops: dict[str, int] = defaultdict(int)
    prec_time_ms: dict[str, float] = defaultdict(float)
    prec_op_count: dict[str, int] = defaultdict(int)

    for nd in graph.nodes:
        start_ms, dur_ms = node_spans.get(nd.id, (0.0, 0.0))
        cost = costs[nd.id]
        sc = scopes[nd.id]
        is_rc = sc.phase == "recompute"
        eff_flops, pmap = node_step_precision_flops(
            nd, cost, doc_len_sq_sum=doc_len_sq_sum, num_docs=num_docs
        )

        if is_rc:
            recompute_flops += eff_flops
        else:
            useful_flops += eff_flops
        total_bytes += cost.total_bytes

        # Distribute FLOPs & active time honestly across every precision actually executed
        valid_pmap = {pk: fl for pk, fl in pmap.items() if pk in GB10_PEAK_TFLOPS and fl > 0}
        if valid_pmap:
            if len(valid_pmap) == 1:
                p_only, fl_only = next(iter(valid_pmap.items()))
                (prec_recomp_flops if is_rc else prec_useful_flops)[p_only] += fl_only
                prec_time_ms[p_only] += dur_ms
                prec_op_count[p_only] += 1
            else:
                # Hybrid op (e.g. HiRE CE fwd: sparse NVFP4 Stage-1 + BF16 Stage-2):
                # apportion op duration by theoretical compute time per sub-precision
                weights = {pk: fl / GB10_PEAK_TFLOPS[pk] for pk, fl in valid_pmap.items()}
                w_tot = sum(weights.values()) or 1.0
                for pk, fl in valid_pmap.items():
                    (prec_recomp_flops if is_rc else prec_useful_flops)[pk] += fl
                    prec_time_ms[pk] += dur_ms * (weights[pk] / w_tot)
                    prec_op_count[pk] += 1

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
            tflops_op = (eff_flops / 1e12) / (dur_ms / 1e3)
            gbps_op = (cost.total_bytes / 1e9) / (dur_ms / 1e3)
            trace_spans.append({
                "id": f"n{nd.id}",
                "node_id": nd.id,
                "lane": lane,
                "block": sc.block_name,
                "name": sc.label,
                "op": nd.op.name,
                "scope": sc.scope_path,
                "phase": sc.phase,
                "category": cost.category,
                "precision": cost.precision,
                "kernel": cost.kernel_name,
                "start_ms": round(start_ms, 4),
                "dur_ms": round(dur_ms, 4),
                "flops": eff_flops,
                "bytes": cost.total_bytes,
                "tflops": round(tflops_op, 2),
                "gbps": round(gbps_op, 2),
                "regs": cost.regs,
                "spills": cost.spill_stores + cost.spill_loads,
                "smem_kb": round(cost.smem_bytes / 1024.0, 1),
                "fusions": [f["tag"] for f in cost.fusions],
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
        "prec_useful_flops": dict(prec_useful_flops),
        "prec_recomp_flops": dict(prec_recomp_flops),
        "prec_time_ms": dict(prec_time_ms),
        "prec_op_count": dict(prec_op_count),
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
            "block": "DataLoader",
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
            "fusions": [],
            "shapes": [f"i32[{tokens_total}]"],
        })

    if opt_ms > 0.0:
        opt_bytes = int(input_meta.get("optimizer_bytes", 0))
        trace_spans.append({
            "id": f"opt_s{step_idx}",
            "node_id": -2,
            "lane": "Optimizer",
            "block": "Optimizer",
            "name": f"{optimizer_name}.step()",
            "op": "OPTIMIZER",
            "scope": f"Optimizer/{optimizer_name}",
            "phase": "optim",
            "category": "Optimizer",
            "precision": input_meta.get("optimizer_master_dtype", "fp4"),
            "kernel": "mt_optimizer_step",
            "start_ms": round(gpu_end_ms + 0.05, 4),
            "dur_ms": round(opt_ms, 4),
            "flops": 0,
            "bytes": opt_bytes,
            "tflops": 0.0,
            "gbps": round((opt_bytes / 1e9) / max(1e-6, opt_ms / 1e3), 2),
            "regs": 72,
            "spills": 0,
            "smem_kb": 16.0,
            "fusions": [],
            "shapes": [],
        })


def _build_precision_mfu_rows(
    prec_useful_flops: dict[str, int],
    prec_recomp_flops: dict[str, int],
    prec_time_ms: dict[str, float],
    prec_op_count: dict[str, int],
    *,
    eff_wall_ms: float,
    gpu_active_ms: float,
) -> tuple[list[dict[str, Any]], float, float, float]:
    """Build per-precision MFU rows + exact mixed-precision (mfu_pct, hfu_pct, effective_peak_tflops)."""
    all_precs = set(prec_useful_flops) | set(prec_recomp_flops) | set(prec_time_ms)
    step_sec = max(1e-9, eff_wall_ms / 1e3)
    ideal_useful_ms = 0.0
    ideal_hw_ms = 0.0
    total_useful_flops = 0
    rows: list[dict[str, Any]] = []

    for pk in all_precs:
        if pk not in GB10_PEAK_TFLOPS:
            continue
        u_fl = int(prec_useful_flops.get(pk, 0))
        r_fl = int(prec_recomp_flops.get(pk, 0))
        hw_fl = u_fl + r_fl
        t_ms = float(prec_time_ms.get(pk, 0.0))
        cnt = int(prec_op_count.get(pk, 0))
        if hw_fl <= 0 and t_ms <= 0.0:
            continue

        peak_p = float(GB10_PEAK_TFLOPS[pk])
        ideal_u_ms_p = (u_fl / (peak_p * 1e12)) * 1e3
        ideal_hw_ms_p = (hw_fl / (peak_p * 1e12)) * 1e3
        ideal_useful_ms += ideal_u_ms_p
        ideal_hw_ms += ideal_hw_ms_p
        total_useful_flops += u_fl

        achieved_tf_p = (hw_fl / 1e12) / (t_ms / 1e3) if t_ms > 0.0 else 0.0
        step_tf_p = (u_fl / 1e12) / step_sec
        active_mfu_pct = (100.0 * achieved_tf_p / peak_p) if peak_p > 0 else 0.0
        step_mfu_contrib_pct = 100.0 * ideal_u_ms_p / eff_wall_ms
        step_hfu_contrib_pct = 100.0 * ideal_hw_ms_p / eff_wall_ms
        meta = precision_meta(pk)

        rows.append({
            "precision": pk,
            "label": meta["label"],
            "short_label": meta["short"],
            "sass_class": meta["sass"],
            "color": meta["color"],
            "peak_tflops": peak_p,
            "op_count": cnt,
            "useful_flops": u_fl,
            "recompute_flops": r_fl,
            "hw_flops": hw_fl,
            "time_ms": round(t_ms, 4),
            "pct_step_time": round(100.0 * t_ms / eff_wall_ms, 2),
            "pct_gpu_time": round(100.0 * t_ms / max(1e-6, gpu_active_ms), 2),
            "achieved_tflops": round(achieved_tf_p, 2),
            "step_tflops": round(step_tf_p, 2),
            "active_mfu_pct": round(active_mfu_pct, 2),
            "step_mfu_contrib_pct": round(step_mfu_contrib_pct, 2),
            "step_hfu_contrib_pct": round(step_hfu_contrib_pct, 2),
        })

    rows.sort(key=lambda r: (-r["time_ms"], -r["hw_flops"]))
    for r in rows:
        peak_p = float(r["peak_tflops"])
        ideal_u_p = (r["useful_flops"] / (peak_p * 1e12)) * 1e3 if peak_p > 0 else 0.0
        r["pct_flops"] = round(100.0 * r["useful_flops"] / max(1, total_useful_flops), 2)
        r["pct_ideal_time"] = round(100.0 * ideal_u_p / max(1e-9, ideal_useful_ms), 2)
    mfu_pct = 100.0 * ideal_useful_ms / eff_wall_ms
    hfu_pct = 100.0 * ideal_hw_ms / eff_wall_ms
    eff_peak = (
        (total_useful_flops / 1e12) / (ideal_useful_ms / 1e3)
        if ideal_useful_ms > 1e-12
        else GB10_PEAK_TFLOPS["bf16"]
    )
    return rows, mfu_pct, hfu_pct, eff_peak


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
    doc_len_sq_sum: int | None = None,
    hardware_telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute mixed-precision MFU, per-precision MFU, Goodput, honest BW, and trace spans."""
    acc = _collect_step_spans(
        graph, scopes, costs, node_spans,
        doc_len_sq_sum=doc_len_sq_sum,
        num_docs=num_docs,
    )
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

    precision_mfu, mfu_pct, hfu_pct, eff_peak_tf = _build_precision_mfu_rows(
        acc["prec_useful_flops"],
        acc["prec_recomp_flops"],
        acc["prec_time_ms"],
        acc["prec_op_count"],
        eff_wall_ms=eff_wall_ms,
        gpu_active_ms=gpu_active_ms,
    )

    achieved_model_tflops = (useful_flops / 1e12) / step_sec
    achieved_useful_tflops = (useful_flops * packing_util / 1e12) / step_sec
    achieved_hw_tflops = (hw_flops / 1e12) / step_sec
    goodput_pct = 100.0 * useful_compute_ms / eff_wall_ms

    logical_bw_gbps = (acc["total_bytes"] / 1e9) / gpu_sec
    hw_tel = hardware_telemetry or _unavailable_telemetry("not_collected", "Static or non-CUPTI step")
    if hw_tel.get("available") and hw_tel.get("dram_bw_gbps") is not None:
        achieved_bw_gbps = float(hw_tel["dram_bw_gbps"])
        bw_util_pct = float(hw_tel["dram_util_pct"] if hw_tel.get("dram_util_pct") is not None else (100.0 * achieved_bw_gbps / GB10_PEAK_BW_GBPS))
        bw_source = str(hw_tel.get("dram_bw_source") or "cupti_dram")
    else:
        achieved_bw_gbps = logical_bw_gbps
        bw_util_pct = 100.0 * logical_bw_gbps / GB10_PEAK_BW_GBPS
        bw_source = "analytical_logical"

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

    tc_rows = [r for r in precision_mfu if r["precision"] not in ("vector", "f32")]
    summary_rows = tc_rows if tc_rows else precision_mfu
    precision_summary = [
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
    precisions_used = [r["precision"] for r in summary_rows]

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
        "doc_len_sq_sum": int(doc_len_sq_sum) if doc_len_sq_sum is not None else None,
        "useful_flops": int(useful_flops),
        "recompute_flops": int(recompute_flops),
        "hw_flops": int(hw_flops),
        "total_bytes": int(acc["total_bytes"]),
        "kpis": {
            "mfu_pct": round(mfu_pct, 2),
            "hfu_pct": round(hfu_pct, 2),
            "goodput_pct": round(goodput_pct, 2),
            "active_precision": "mixed" if len(precisions_used) > 1 else (precisions_used[0] if precisions_used else active_precision),
            "precisions_used": precisions_used,
            "precision_summary": precision_summary,
            "peak_tflops": round(eff_peak_tf, 2),
            "dominant_peak_tflops": peak_tflops,
            "achieved_model_tflops": round(achieved_model_tflops, 2),
            "achieved_useful_tflops": round(achieved_useful_tflops, 2),
            "achieved_hw_tflops": round(achieved_hw_tflops, 2),
            "achieved_bw_gbps": round(achieved_bw_gbps, 2),
            "logical_bw_gbps": round(logical_bw_gbps, 2),
            "bw_util_pct": round(bw_util_pct, 2),
            "bw_source": bw_source,
            "throughput_tok_s": round(tokens_real / step_sec, 1),
            "raw_throughput_tok_s": round(tokens_total / step_sec, 1),
            "step_time_ms": round(eff_wall_ms, 3),
            "packing_util_pct": round(packing_util * 100.0, 2),
        },
        "precision_mfu": precision_mfu,
        "hardware_telemetry": hw_tel,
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


__all__ = ["_finalize_op_tree", "build_op_profile_and_roofline", "compute_step_kpis"]
