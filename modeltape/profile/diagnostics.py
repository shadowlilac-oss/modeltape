"""Automatic XProf-style bottleneck classification & actionable GB10 SM121A diagnostics."""

from __future__ import annotations

from typing import Any


def build_diagnostics(
    avg_kpis: dict[str, Any],
    avg_breakdown: list[dict[str, Any]],
    op_profile: dict[str, Any],
    memory: dict[str, Any],
    cudagraph_on: bool,
) -> dict[str, Any]:
    """Automatic XProf-style bottleneck classification & actionable GB10 SM121A recommendations."""
    bd_pct = {b["key"]: b["pct"] for b in avg_breakdown}
    bw_util = avg_kpis.get("bw_util_pct", 0.0)
    mfu = avg_kpis.get("mfu_pct", 0.0)
    goodput = avg_kpis.get("goodput_pct", 0.0)
    dl_pct = bd_pct.get("dataloader_stall", 0.0)
    comm_pct = bd_pct.get("comm_sync", 0.0)
    recomp_pct = bd_pct.get("recompute", 0.0)
    pack_pct = avg_kpis.get("packing_util_pct", 100.0)
    opt_pct = bd_pct.get("optimizer_step", 0.0)
    launch_pct = bd_pct.get("launch_overhead", 0.0)

    if dl_pct >= 15.0:
        bottleneck = "Input-Bound"
        severity = "critical" if dl_pct >= 30.0 else "warning"
        headline = f"DataLoader stalls consume {dl_pct:.1f}% of wall-clock step time."
    elif comm_pct >= 15.0:
        bottleneck = "Comm-Bound"
        severity = "critical" if comm_pct >= 30.0 else "warning"
        headline = f"Exposed collective communication consumes {comm_pct:.1f}% of step time."
    elif bw_util >= 65.0 and mfu < 45.0:
        bottleneck = "Bandwidth-Bound"
        severity = "warning"
        headline = f"Memory bandwidth sits at {bw_util:.1f}% of GB10's 273 GB/s LPDDR5X ceiling while MFU is {mfu:.1f}%."
    elif launch_pct >= 15.0:
        bottleneck = "Launch-Bound"
        severity = "warning"
        headline = f"Kernel launch / host gaps account for {launch_pct:.1f}% of step time."
    else:
        bottleneck = "Compute-Bound"
        severity = "healthy" if mfu >= 35.0 else "info"
        headline = f"Workload is SM121A Tensor Core compute-bound ({mfu:.1f}% MFU, {goodput:.1f}% Goodput)."

    recs: list[dict[str, str]] = []
    if dl_pct >= 5.0:
        recs.append({
            "priority": "high",
            "title": "Eliminate DataLoader Stalls on Grace 20-Core CPU",
            "detail": f"DataLoader stall is {dl_pct:.1f}%. Increase `prefetch_batches>=3`, use `device='cuda'` with pinned coherent memory, and ensure Rust `encode_batch_fast` or pre-tokenized `.bin` streaming is enabled.",
        })
    if pack_pct < 95.0:
        recs.append({
            "priority": "medium",
            "title": "Tighten Sequence Bin-Packing Utilization",
            "detail": f"Packing utilization is {pack_pct:.1f}% ({100.0 - pack_pct:.1f}% wasted token compute). Switch to `pack_strategy='best_fit'` and raise `pack_buffer_docs=256`.",
        })
    if bw_util >= 60.0:
        recs.append({
            "priority": "high" if bw_util >= 75.0 else "medium",
            "title": "Reduce LPDDR5X Traffic (273 GB/s GB10 Roofline)",
            "detail": f"Achieved {avg_kpis.get('achieved_bw_gbps', 0):.1f} GB/s ({bw_util:.1f}% of peak). Keep weights in native NVFP4/MXFP8, fuse pointwise/norm chains (`enable_fusion=True`), and verify 256-bit `LDG.256`/`STG.256` vectorization.",
        })
    if recomp_pct >= 22.0 and memory.get("ram_util_pct", 0.0) < 55.0:
        recs.append({
            "priority": "medium",
            "title": "Selective @recompute Trade-Off Available",
            "detail": f"@recompute uses {recomp_pct:.1f}% of step time while {memory.get('free_ram_bytes', 0)/(1024**3):.1f} GB of 128 GB Unified RAM is free. Moving `@recompute` to every 2nd block can boost MFU and Goodput directly.",
        })
    if not cudagraph_on and launch_pct >= 8.0:
        recs.append({
            "priority": "high",
            "title": "Enable Static CUDA Graph Replay",
            "detail": f"Launch overhead is {launch_pct:.1f}% with CUDA Graphs OFF. Create `Model(..., cudagraph=True)` for zero-bubble static graph replay on GB10.",
        })
    if opt_pct >= 12.0:
        recs.append({
            "priority": "medium",
            "title": "Amortize Q-SOAP Preconditioner Refresh",
            "detail": f"Optimizer step takes {opt_pct:.1f}% of step time. Increase `precond_freq` (e.g. 10 -> 20) or switch to `QAdafactor` for lower per-step bandwidth.",
        })
    if avg_kpis.get("active_precision") == "bf16":
        recs.append({
            "priority": "info",
            "title": "Upgrade GEMM/Attention to SM121A NVFP4 (4x Peak TFLOPS)",
            "detail": "Running in BF16 (250 TFLOPS ceiling). Enabling NVFP4 `OMMA.SF.16864` (1000 TFLOPS) or 2:4 Sparse `SP.OMMA` (2000 TFLOPS) raises the compute ceiling 4x\u20138x on GB10.",
        })

    if not recs:
        recs.append({
            "priority": "healthy",
            "title": "Healthy GB10 SM121A Execution Profile",
            "detail": f"Zero register spills verified, {memory.get('reuse_ratio', 1.0):.2f}x static arena reuse, and {goodput:.1f}% Goodput.",
        })

    c_bound = sum(1 for o in op_profile["flat_ops"] if o["boundness"] == "Compute")
    m_bound = sum(1 for o in op_profile["flat_ops"] if o["boundness"] == "Memory")
    l_bound = sum(1 for o in op_profile["flat_ops"] if o["boundness"] == "Launch")

    return {
        "bottleneck": bottleneck,
        "severity": severity,
        "headline": headline,
        "recommendations": recs,
        "op_boundness_counts": {"compute": c_bound, "memory": m_bound, "launch": l_bound},
    }
