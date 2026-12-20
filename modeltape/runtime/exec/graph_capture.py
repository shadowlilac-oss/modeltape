"""CUDA Graph state-preserving capture and Executor GPU resource teardown."""

from __future__ import annotations

from typing import Any

from modeltape.runtime.tensor import GpuTensor


def capture_cudagraph_preserving_state(executor: Any) -> None:
    """Capture CUDA Graph while snapshotting & restoring in-place mutated stateful buffers.

    Snapshots any in-place stateful buffers mutated during the capture warmup pass
    (e.g. MoE dynamic bias `b_rtr`, HiRE `step_rng`, Ruiz EMA, delayed `_amax_state`)
    so Step 0 CUDA Graph replay is semantically identical to eager execution.
    """
    saved_state: list[tuple[GpuTensor, bytes]] = []
    for pname, pspec in executor.graph.params.items():
        if not pspec.requires_grad:
            pt = executor.params[pname]
            if pt.ptr and pt.nbytes > 0 and pt.nbytes <= 4 * 1024 * 1024:
                saved_state.append((pt, executor.drv.memcpy_d2h(pt.ptr, pt.nbytes)))
    for (_, aname), t in executor.ctx.aux.items():
        if t.ptr and t.nbytes > 0 and (
            aname.endswith("_amax_state")
            or aname == "step_rng"
            or aname in ("ruiz_x_cmax", "ruiz_inv_d")
        ):
            saved_state.append((t, executor.drv.memcpy_d2h(t.ptr, t.nbytes)))
    executor._graph_runner.capture([("gpu", lambda: executor._run_node_list(executor._all_nodes))])
    for st_t, raw_b in saved_state:
        executor.drv.memcpy_h2d(st_t.ptr, raw_b)


def close_executor_resources(executor: Any) -> None:
    """Release CUDA Graph, weight caches, ExecContext scratch, StaticArena, tensors, events, and streams."""
    executor._graph_runner.release()
    for sp in executor._moe_wcache_specs.values():
        for nd in sp["fwd_nodes"]:
            nd.attrs.pop("prequant_weights", None)
            nd.attrs.pop("_use_moe_wcache", None)
        for nd in sp["bwd_nodes"]:
            nd.attrs.pop("prequant_weights", None)
            nd.attrs.pop("_use_moe_wcache", None)
    for bundle in executor._moe_wcaches.values():
        bundle.free()
    executor._moe_wcaches.clear()
    executor.ctx.free_all()
    executor.arena.free()
    for t in executor.params.values():
        t.free()
    for t in executor.inputs.values():
        t.free()
    for ev in executor._sync_events:
        try:
            executor.drv.destroy_event(ev)
        except Exception:
            pass
    for s in executor.streams.values():
        try:
            executor.drv.destroy_stream(s)
        except Exception:
            pass
    executor._sync_events.clear()
    executor.streams.clear()
