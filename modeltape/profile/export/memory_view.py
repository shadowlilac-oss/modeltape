"""StaticArena 2D lifetime serializer + GB10 128 GB unified RAM composition breakdown."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from modeltape.codegen.mem_plan import MemoryPlan
from modeltape.ir.graph import IRGraph, Value, nbytes
from modeltape.ir.ops import OpKind
from modeltape.profile.analysis.hw_spec import GB10_UNIFIED_RAM_BYTES
from modeltape.profile.analysis.scopes import NodeScopeInfo


def _collect_arena_slots(
    graph: IRGraph,
    mem_plan: MemoryPlan,
    scopes: dict[int, NodeScopeInfo],
) -> tuple[list[dict[str, Any]], list[list[int]], int, int, list[list[int]]]:
    """Serialize non-alias arena slots [birth, death] x [offset, offset+size], live curve & recompute ranges."""
    vals_by_id: dict[int, Value] = {iv.id: iv for iv in graph.inputs}
    for pv in graph.param_values.values():
        vals_by_id[pv.id] = pv
    for nd in graph.nodes:
        for ov in nd.outputs:
            vals_by_id[ov.id] = ov

    param_grad_ids = {v.id for v in graph.param_grads.values()}
    output_ids = {v.id for v in graph.outputs}
    node_step_by_id = {nd.id: idx for idx, nd in enumerate(graph.nodes)}

    alias_counts: dict[int, int] = defaultdict(int)
    for sl in mem_plan.slots.values():
        if sl.alias_of is not None:
            alias_counts[sl.alias_of] += 1

    n_nodes = len(graph.nodes)
    recomp_ranges: list[list[int]] = []
    cur_start: int | None = None
    for step_i, nd in enumerate(graph.nodes):
        if nd.attrs.get("_recomputed"):
            if cur_start is None:
                cur_start = step_i
        elif cur_start is not None:
            recomp_ranges.append([cur_start, step_i - 1])
            cur_start = None
    if cur_start is not None:
        recomp_ranges.append([cur_start, n_nodes - 1])

    slots_out: list[dict[str, Any]] = []
    live_bytes_at_step: list[int] = [0] * (n_nodes + 1)

    for vid, sl in mem_plan.slots.items():
        if sl.alias_of is not None or sl.size_bytes <= 0:
            continue
        v = vals_by_id.get(vid)
        prod_id = v.producer if v is not None else None
        sc = scopes.get(prod_id) if prod_id is not None else None
        if vid in param_grad_ids:
            kind = "param_grad"
        elif vid in output_ids:
            kind = "output"
        elif sc is not None and sc.phase == "recompute":
            kind = "recompute"
        elif sc is not None and sc.phase == "bwd":
            kind = "act_grad"
        else:
            kind = "activation"

        b = max(0, min(n_nodes, int(sl.birth)))
        d = max(b, min(n_nodes, int(sl.death)))
        live_bytes_at_step[b] += sl.size_bytes
        if d + 1 <= n_nodes:
            live_bytes_at_step[d + 1] -= sl.size_bytes

        slots_out.append({
            "val_id": int(vid),
            "name": sl.name,
            "offset": int(sl.offset),
            "size_bytes": int(sl.size_bytes),
            "birth": b,
            "death": d,
            "lifespan": d - b + 1,
            "shape": list(v.shape) if v is not None else [],
            "dtype": v.dtype if v is not None else "bf16",
            "kind": kind,
            "scope": sc.scope_path if sc is not None else graph.name,
            "producer_node": prod_id,
            "producer_step": node_step_by_id.get(prod_id, b) if prod_id is not None else b,
            "alias_count": alias_counts.get(vid, 0),
        })

    running = peak_live_bytes = peak_step = 0
    live_curve: list[int] = []
    for s_i in range(n_nodes + 1):
        running += live_bytes_at_step[s_i]
        live_curve.append(running)
        if running > peak_live_bytes:
            peak_live_bytes = running
            peak_step = s_i

    stride = max(1, len(live_curve) // 256)
    curve_pts = [[s_i, live_curve[s_i]] for s_i in range(0, len(live_curve), stride)]
    if curve_pts and curve_pts[-1][0] != len(live_curve) - 1:
        curve_pts.append([len(live_curve) - 1, live_curve[-1]])

    return slots_out, curve_pts, peak_live_bytes, peak_step, recomp_ranges


def _compute_ram_breakdown(
    graph: IRGraph,
    mem_plan: MemoryPlan,
    *,
    executor: Any,
    optimizer: Any,
    optimizer_bytes_override: int | None,
) -> dict[str, Any]:
    """Compute Unified RAM breakdown without double-counting param_grads inside arena."""
    params_by_dtype: dict[str, int] = defaultdict(int)
    nvme_offload_bytes = 0
    engram_nvme_params: set[str] = set()
    for nd in graph.nodes:
        if nd.op == OpKind.ENGRAM and str(nd.attrs.get("offload", "gpu")).lower() == "nvme":
            for iv in nd.inputs:
                if iv.is_param and iv.param_name and "tbl" in iv.param_name:
                    engram_nvme_params.add(iv.param_name)

    actual_param_bytes = 0
    for pname, p in graph.params.items():
        if executor is not None and pname in getattr(executor, "params", {}):
            t = executor.params[pname]
            if getattr(t, "nvme_path", None) is not None or pname in engram_nvme_params:
                nvme_offload_bytes += nbytes(p.local_shape, p.dtype)
                continue
            dt = (t.master_dtype or t.dtype or p.dtype).lower()
            nb = t.allocated_gpu_bytes() or nbytes(p.local_shape, dt)
        else:
            if pname in engram_nvme_params:
                nvme_offload_bytes += nbytes(p.local_shape, p.dtype)
                continue
            dt = p.dtype.lower()
            nb = nbytes(p.local_shape, dt)
        params_by_dtype[dt] += nb
        actual_param_bytes += nb

    param_grad_bytes = int(mem_plan.param_grad_bytes)
    arena_bytes = int(mem_plan.arena_bytes)
    activation_arena_bytes = max(0, arena_bytes - param_grad_bytes)

    if optimizer_bytes_override is not None:
        optimizer_bytes = int(optimizer_bytes_override)
    elif optimizer is not None and hasattr(optimizer, "state_bytes"):
        optimizer_bytes = int(optimizer.state_bytes())
    else:
        optimizer_bytes = 0

    aux_scratch_bytes = 0
    if executor is not None and getattr(executor, "ctx", None) is not None:
        for t in getattr(executor.ctx, "aux", {}).values():
            aux_scratch_bytes += int(getattr(t, "nbytes", 0))
        for t in getattr(executor.ctx, "scratch", {}).values():
            aux_scratch_bytes += int(getattr(t, "nbytes", 0))

    used_ram_bytes = actual_param_bytes + arena_bytes + optimizer_bytes + aux_scratch_bytes
    free_ram_bytes = max(0, GB10_UNIFIED_RAM_BYTES - used_ram_bytes)

    return {
        "arena_bytes": arena_bytes,
        "param_bytes": int(actual_param_bytes),
        "param_grad_bytes": param_grad_bytes,
        "activation_arena_bytes": activation_arena_bytes,
        "optimizer_bytes": optimizer_bytes,
        "aux_scratch_bytes": aux_scratch_bytes,
        "nvme_offload_bytes": int(nvme_offload_bytes),
        "unified_ram_bytes": GB10_UNIFIED_RAM_BYTES,
        "used_ram_bytes": int(used_ram_bytes),
        "free_ram_bytes": int(free_ram_bytes),
        "ram_util_pct": round(100.0 * used_ram_bytes / GB10_UNIFIED_RAM_BYTES, 2),
        "params_by_dtype": dict(params_by_dtype),
    }


def serialize_memory_plan(
    graph: IRGraph,
    mem_plan: MemoryPlan,
    scopes: dict[int, NodeScopeInfo],
    *,
    executor: Any = None,
    optimizer: Any = None,
    optimizer_bytes_override: int | None = None,
) -> dict[str, Any]:
    """Serialize StaticArena 2D lifetimes + GB10 128 GB unified RAM composition without double-counting."""
    slots_out, curve_pts, peak_live_bytes, peak_step, recomp_ranges = _collect_arena_slots(
        graph, mem_plan, scopes
    )
    ram = _compute_ram_breakdown(
        graph, mem_plan, executor=executor, optimizer=optimizer, optimizer_bytes_override=optimizer_bytes_override
    )

    top_buffers = sorted(slots_out, key=lambda x: -x["size_bytes"])[:25]
    # Sort descending by size so smaller buffers render crisply on top of large spans
    slots_out.sort(key=lambda x: (-x["size_bytes"], x["birth"]))
    fwd_end = sum(1 for nd in graph.nodes if not nd.is_backward)

    return {
        **ram,
        "naive_activation_bytes": int(mem_plan.naive_activation_bytes),
        "reuse_ratio": round(float(mem_plan.reuse_ratio), 2),
        "peak_live_bytes": int(peak_live_bytes),
        "peak_step": int(peak_step),
        "phase_boundaries": {
            "fwd_end": fwd_end,
            "total_steps": len(graph.nodes),
            "recompute_ranges": recomp_ranges,
        },
        "live_curve": curve_pts,
        "slots": slots_out,
        "top_buffers": top_buffers,
        "total_slot_count": len(slots_out),
    }
