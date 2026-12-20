"""Thread-safe profile run discovery, mtime-cached JSON loader, and API view builders."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

PROFILE_FILENAME = "modeltape_profile.json"


class ProfileStore:
    """Thread-safe logdir scanner & mtime-cached loader for `modeltape_profile.json` runs."""

    def __init__(self, logdir: str | Path) -> None:
        self.logdir = Path(logdir) if logdir else Path(".")
        self._lock = threading.Lock()
        self._cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def discover_runs(self) -> dict[str, Path]:
        """Find all profile JSON files under `logdir` (up to depth 4)."""
        root = self.logdir
        runs: dict[str, Path] = {}
        if not root.exists():
            return runs

        direct = root / PROFILE_FILENAME
        if direct.is_file():
            runs[root.name or "default"] = direct

        def _walk(cur: Path, depth: int) -> None:
            if depth > 4:
                return
            try:
                entries = sorted(cur.iterdir(), key=lambda p: p.name)
            except OSError:
                return
            for entry in entries:
                if not entry.is_dir() or entry.name.startswith("."):
                    continue
                cand = entry / PROFILE_FILENAME
                if cand.is_file():
                    rel = entry.relative_to(root).as_posix()
                    runs[rel] = cand
                else:
                    _walk(entry, depth + 1)

        _walk(root, 1)
        ordered = sorted(
            runs.items(),
            key=lambda kv: kv[1].stat().st_mtime if kv[1].exists() else 0.0,
            reverse=True,
        )
        return dict(ordered)

    def load_run(self, run_id: str) -> dict[str, Any] | None:
        runs = self.discover_runs()
        if not run_id:
            if not runs:
                return None
            run_id = next(iter(runs))
        path = runs.get(run_id)
        if path is None or not path.is_file():
            return None
        mtime = path.stat().st_mtime
        key = str(path)
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None and cached[0] == mtime:
                return cached[1]
        data = json.loads(path.read_text(encoding="utf-8"))
        with self._lock:
            self._cache[key] = (mtime, data)
        return data

    def list_runs_summary(self) -> list[dict[str, Any]]:
        runs = self.discover_runs()
        out: list[dict[str, Any]] = []
        for run_id, path in runs.items():
            data = self.load_run(run_id)
            if not data:
                continue
            kpis = data.get("summary", {}).get("kpis", {})
            model = data.get("model", {})
            out.append({
                "id": run_id,
                "run_name": data.get("run_name", run_id),
                "created_at": data.get("created_at", ""),
                "mode": data.get("mode", "static_estimate"),
                "model_name": model.get("name", "Model"),
                "num_steps": data.get("summary", {}).get("num_steps", len(data.get("steps", []))),
                "steps": [int(s.get("step_idx", i)) for i, s in enumerate(data.get("steps", []))],
                "mfu_pct": kpis.get("mfu_pct", 0.0),
                "goodput_pct": kpis.get("goodput_pct", 0.0),
                "active_precision": kpis.get("active_precision", "bf16"),
                "max_spill_bytes": model.get("max_spill_bytes", 0),
                "path": str(path),
            })
        return out


def _select_step(data: dict[str, Any], step_param: str | None) -> dict[str, Any] | None:
    steps = data.get("steps", [])
    if not steps or not step_param or step_param.lower() in ("all", "avg", "average"):
        return None
    try:
        target = int(step_param)
    except ValueError:
        return None
    for st in steps:
        if int(st.get("step_idx", -1)) == target:
            return st
    return None


def build_overview_response(data: dict[str, Any], step_param: str | None) -> dict[str, Any]:
    st = _select_step(data, step_param)
    summary = data.get("summary", {})
    steps = data.get("steps", [])
    mem = data.get("memory", {})
    ip = data.get("input_pipeline", {})

    kpis = st["kpis"] if st is not None else summary.get("kpis", {})
    breakdown = st["breakdown"] if st is not None else summary.get("breakdown", [])
    step_chart = [
        {
            "step_idx": s["step_idx"],
            "wall_ms": s["wall_ms"],
            "loss": s.get("loss"),
            "mfu_pct": s["kpis"]["mfu_pct"],
            "goodput_pct": s["kpis"]["goodput_pct"],
            "breakdown": s["breakdown"],
        }
        for s in steps
    ]

    flat_ops = data.get("op_profile", {}).get("flat_ops", [])
    cat_acc: dict[str, list[float]] = {}
    for op in flat_ops:
        cat = str(op.get("category", "Other"))
        slot = cat_acc.get(cat)
        if slot is None:
            cat_acc[cat] = [float(op.get("time_ms", 0.0)), 1.0]
        else:
            slot[0] += float(op.get("time_ms", 0.0))
            slot[1] += 1.0
    total_cat_ms = sum(v[0] for v in cat_acc.values()) or 1.0
    op_categories = sorted(
        [
            {
                "category": k,
                "time_ms": round(v[0], 4),
                "pct": round(100.0 * v[0] / total_cat_ms, 2),
                "op_count": int(v[1]),
            }
            for k, v in cat_acc.items()
        ],
        key=lambda r: r["time_ms"],
        reverse=True,
    )

    return {
        "run_name": data.get("run_name", ""),
        "mode": data.get("mode", "static_estimate"),
        "selected_step": st["step_idx"] if st is not None else "all",
        "hardware": data.get("hardware", {}),
        "model": data.get("model", {}),
        "kpis": kpis,
        "breakdown": breakdown,
        "step_chart": step_chart,
        "top_ops": summary.get("top_ops", []),
        "op_categories": op_categories,
        "diagnostics": summary.get("diagnostics", {}),
        "memory_summary": {
            "used_ram_bytes": mem.get("used_ram_bytes", 0),
            "free_ram_bytes": mem.get("free_ram_bytes", 0),
            "unified_ram_bytes": mem.get("unified_ram_bytes", 128 * (1024 ** 3)),
            "ram_util_pct": mem.get("ram_util_pct", 0.0),
            "param_bytes": mem.get("param_bytes", 0),
            "param_grad_bytes": mem.get("param_grad_bytes", 0),
            "activation_arena_bytes": mem.get("activation_arena_bytes", 0),
            "arena_bytes": mem.get("arena_bytes", 0),
            "reuse_ratio": mem.get("reuse_ratio", 1.0),
            "optimizer_bytes": mem.get("optimizer_bytes", 0),
            "aux_scratch_bytes": mem.get("aux_scratch_bytes", 0),
            "nvme_offload_bytes": mem.get("nvme_offload_bytes", 0),
            "params_by_dtype": mem.get("params_by_dtype", {}),
        },
        "input_summary": {
            "packing_util_pct": st["packing_util_pct"] if st is not None else ip.get("packing_util_pct", 100.0),
            "tokens_real": st["tokens_real"] if st is not None else (steps[0]["tokens_real"] if steps else 0),
            "tokens_total": st["tokens_total"] if st is not None else (steps[0]["tokens_total"] if steps else 0),
            "avg_wait_ms": st["input_pipeline"]["wait_ms"] if st is not None else ip.get("avg_wait_ms", 0.0),
            "tokenize_tok_s": ip.get("tokenize_tok_s", 0.0),
        },
    }


def build_precision_hw_response(data: dict[str, Any], step_param: str | None) -> dict[str, Any]:
    st = _select_step(data, step_param)
    hw_spec = data.get("hardware", {})
    if st is not None:
        k = st.get("kpis", {})
        return {
            "run_name": data.get("run_name", ""),
            "mode": data.get("mode", "static_estimate"),
            "selected_step": st["step_idx"],
            "hardware": hw_spec,
            "overall_mfu_pct": k.get("mfu_pct", 0.0),
            "overall_hfu_pct": k.get("hfu_pct", 0.0),
            "effective_peak_tflops": k.get("peak_tflops", 0.0),
            "achieved_model_tflops": k.get("achieved_model_tflops", 0.0),
            "achieved_hw_tflops": k.get("achieved_hw_tflops", 0.0),
            "useful_flops": st.get("useful_flops", 0),
            "hw_flops": st.get("hw_flops", 0),
            "step_time_ms": k.get("step_time_ms", st.get("wall_ms", 0.0)),
            "gpu_active_ms": st.get("gpu_active_ms", 0.0),
            "logical_bw_gbps": k.get("logical_bw_gbps", k.get("achieved_bw_gbps", 0.0)),
            "achieved_bw_gbps": k.get("achieved_bw_gbps", 0.0),
            "bw_util_pct": k.get("bw_util_pct", 0.0),
            "bw_source": k.get("bw_source", "analytical_logical"),
            "precision_mfu": st.get("precision_mfu", []),
            "hardware_telemetry": st.get("hardware_telemetry", {"available": False, "status": "not_collected", "reason": ""}),
        }

    phw = data.get("precision_hw", {})
    return {
        "run_name": data.get("run_name", ""),
        "mode": data.get("mode", "static_estimate"),
        "selected_step": "all",
        "hardware": hw_spec,
        **phw,
    }


def build_trace_response(data: dict[str, Any], step_param: str | None) -> dict[str, Any]:
    steps = data.get("steps", [])
    st = _select_step(data, step_param) or (steps[0] if steps else None)
    if st is None:
        return {"step_idx": 0, "wall_ms": 0.0, "lanes": [], "spans": []}
    return {
        "run_name": data.get("run_name", ""),
        "mode": data.get("mode", "static_estimate"),
        "step_idx": st["step_idx"],
        "wall_ms": st["wall_ms"],
        "gpu_active_ms": st["gpu_active_ms"],
        "lanes": ["StreamId.COMPUTE", "StreamId.COMM", "StreamId.IO", "Optimizer", "DataLoader"],
        "spans": st.get("trace_spans", []),
    }
