"""Raw op-boundness summary counts for ModelTape XProf telemetry (no opinions or recommendations)."""

from __future__ import annotations

from typing import Any


def build_diagnostics(
    avg_kpis: dict[str, Any],
    avg_breakdown: list[dict[str, Any]],
    op_profile: dict[str, Any],
    memory: dict[str, Any],
    cudagraph_on: bool,
) -> dict[str, Any]:
    """Return neutral op-boundness counts without prose verdicts or recommendations."""
    del avg_kpis, avg_breakdown, memory, cudagraph_on
    flat_ops = op_profile.get("flat_ops", [])
    return {
        "op_boundness_counts": {
            "compute": sum(1 for o in flat_ops if o.get("boundness") == "Compute"),
            "memory": sum(1 for o in flat_ops if o.get("boundness") == "Memory"),
            "launch": sum(1 for o in flat_ops if o.get("boundness") == "Launch"),
        },
        "recommendations": [],
    }
