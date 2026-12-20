"""Static multi-stream SM121A IR executor with automatic CUDA Graph capture/replay."""

from __future__ import annotations

import ctypes
import struct
from typing import Any

from modeltape.codegen.mem_plan import MemoryPlan
from modeltape.dist.collectives import create_transport
from modeltape.dist.spec import DistConfig, StreamId
from modeltape.ir.graph import IRGraph, Node
from modeltape.ops._ctx import ExecContext
from modeltape.ops.dispatch import launch_node, prepare_node
from modeltape.runtime.arena import StaticArena
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.cudagraph import CudaGraphRunner
from modeltape.runtime.exec.graph_capture import (
    capture_cudagraph_preserving_state,
    close_executor_resources,
)
from modeltape.runtime.exec.l2_chunk_runner import run_l2_region
from modeltape.runtime.exec.param_init import (
    _init_param_numpy,
    _try_init_param_gpu,
    allocate_params_and_inputs,
    bind_param_views_and_grads,
    ensure_compute_weights,
    init_unallocated_buffers,
)
from modeltape.runtime.tensor import GpuTensor


class Executor:
    """Binds a compiled IRGraph + MemoryPlan onto GPU Params, StaticArena, multi-stream events, and CUDA Graphs."""

    def __init__(
        self,
        graph: IRGraph,
        mem_plan: MemoryPlan,
        *,
        dist: DistConfig | None = None,
        cudagraph: bool = True,
        strict_spills: bool = True,
        verify_sass: bool = False,
        seed: int = 42,
        init: bool = True,
        enable_weight_cache: bool = True,
    ) -> None:
        self.graph = graph
        self.mem_plan = mem_plan
        self.dist = dist or DistConfig()
        self.use_cudagraph = cudagraph
        self.seed = seed
        self.training = True
        self._rng_step = int(seed)
        self._enable_weight_cache = bool(enable_weight_cache)
        self.drv = CudaDriver.get()
        if self.drv.max_persisting_l2_bytes > 0:
            # GB10 has 24 MB L2 total: reserving 18 MB leaves only 6 MB for normal traffic and
            # drops streaming LPDDR5X bandwidth 3.7x (222 -> 59 GB/s). Reserve <=4 MB ONLY when
            # L2 token-chunking actively pins weights, leaving >=20 MB for L2-resident chunks.
            has_l2_pin = any(r.pinned_weight_ids for r in getattr(graph, "l2_regions", ()))
            want_pl2 = min(8 * 1024 * 1024, self.drv.max_persisting_l2_bytes) if has_l2_pin else 0
            self.drv.set_persisting_l2_cache_size(want_pl2)

        # Multi-stream setup (COMPUTE primary + COMM + IO)
        self.streams: dict[StreamId, ctypes.c_void_p] = {
            StreamId.COMPUTE: self.drv.create_stream(),
            StreamId.COMM: self.drv.create_stream(),
            StreamId.IO: self.drv.create_stream(),
        }
        self._sync_events: list[ctypes.c_void_p] = []

        self.transport = create_transport(self.dist, self.drv)
        self.ctx = ExecContext(
            drv=self.drv,
            streams=self.streams,
            transport=self.transport,
            strict_spills=strict_spills,
            verify_sass=verify_sass,
        )

        # 1. Allocate persistent Params (or deferred 0-byte shells when init=False!) & Inputs
        self.params, self.inputs, self.val_tensors = allocate_params_and_inputs(
            graph, self.ctx, self.drv, self.streams[StreamId.COMPUTE], seed, init
        )

        # 2. Allocate contiguous StaticArena for all intermediate activations & gradients
        self.arena = StaticArena(mem_plan, graph)
        self.val_tensors.update(self.arena.tensors)

        # Resolve zero-copy VIEW aliases pointing back to persistent Params/Inputs & wire Param.grad
        self._param_views = bind_param_views_and_grads(graph, self.params, self.val_tensors)

        # 3. Mark MoE Cached-FP4W nodes BEFORE prepare_node so per-node duplicate weight scratch/aux is skipped!
        self._moe_wcaches: dict[tuple[str, str, str, str], Any] = {}
        if self._enable_weight_cache:
            from modeltape.ops.moe.weights import collect_moe_weight_cache_specs

            self._moe_wcache_specs = collect_moe_weight_cache_specs(graph)
        else:
            self._moe_wcache_specs = {}

        # Compile all .cubins (enforcing 0-spill SM121A gate!) & pre-allocate op aux/scratch buffers
        for nd in graph.nodes:
            prepare_node(self.ctx, nd)

        # Pre-resolve per-node tensor lists & L2 chunking/discard metadata for zero-overhead dispatch
        self._fwd_nodes = [nd for nd in graph.nodes if not nd.is_backward]
        self._all_nodes = list(graph.nodes)
        self._node_ins = {nd.id: [self.val_tensors[v.id] for v in nd.inputs] for nd in graph.nodes}
        self._node_outs = {nd.id: [self.val_tensors[v.id] for v in nd.outputs] for nd in graph.nodes}
        self._l2_regions = list(getattr(graph, "l2_regions", ()))
        self._l2_region_by_start_id = {graph.nodes[r.start_idx].id: r for r in self._l2_regions}
        self._l2_discards: dict[int, tuple[int, ...]] = dict(getattr(graph, "l2_discards", {}))
        self._chunk_internal_ids: set[int] = set(mem_plan.chunk_shapes.keys())
        self._param_val_ids: set[int] = {v.id for v in graph.param_values.values()}
        self._param_grad_val_ids: set[int] = {v.id for v in graph.param_grads.values()}
        if self._l2_regions or self._l2_discards:
            self.ctx.get_csrc_fn("core/l2_ops.cu", "mt_l2_discard_range")
            self.ctx.get_csrc_fn("core/l2_ops.cu", "mt_l2_demote_range")
            self.ctx.get_csrc_fn("core/l2_ops.cu", "mt_l2_prefetch_persist_range")

        # Pre-allocate reusable cross-stream sync events (1 per stream transition)
        n_transitions = 1 + sum(
            1 for a, b in zip(graph.nodes, graph.nodes[1:]) if a.stream != b.stream
        ) + 4
        self._sync_events = [self.drv.create_event() for _ in range(n_transitions)]

        self._graph_runner = CudaGraphRunner(self.streams[StreamId.COMPUTE])
        self._profiler: Any = None
        if self._enable_weight_cache:
            from modeltape.ops.gemm.weight_cache import collect_ruiz_group_specs, collect_weight_cache_specs

            self._wcache_specs = collect_weight_cache_specs(graph)
            self._ruiz_specs = collect_ruiz_group_specs(graph)
        else:
            self._wcache_specs = {}
            self._ruiz_specs = {}

    def _run_l2_region(
        self, reg: Any, sub_nodes: list[Node], cur_stream: ctypes.c_void_p, profiler: Any
    ) -> None:
        run_l2_region(self, reg, sub_nodes, cur_stream, profiler)

    def _run_node_list(self, nodes: list[Node], profiler: Any = None) -> None:
        primary = self.streams[StreamId.COMPUTE]
        ev_idx = 0
        prev_stream = StreamId.COMPUTE
        n_nodes = len(nodes)
        idx = 0

        while idx < n_nodes:
            nd = nodes[idx]
            cur_sid = nd.stream
            cur_stream = self.streams[cur_sid]
            if cur_sid != prev_stream:
                ev = self._sync_events[ev_idx]
                ev_idx += 1
                self.drv.event_record(ev, self.streams[prev_stream])
                self.drv.stream_wait_event(cur_stream, ev)
                prev_stream = cur_sid

            reg = self._l2_region_by_start_id.get(nd.id)
            if reg is not None:
                span_len = reg.end_idx - reg.start_idx + 1
                if (
                    idx + span_len <= n_nodes
                    and nodes[idx + span_len - 1].id == self.graph.nodes[reg.end_idx].id
                ):
                    self._run_l2_region(reg, nodes[idx : idx + span_len], cur_stream, profiler)
                    idx += span_len
                    continue

            if profiler is not None:
                profiler.before_node(nd, cur_stream)
            launch_node(self.ctx, nd, self._node_ins[nd.id], self._node_outs[nd.id], cur_stream)
            if profiler is not None:
                profiler.after_node(nd, cur_stream)
            d_vids = self._l2_discards.get(nd.id)
            if d_vids:
                for vid in d_vids:
                    t = self.val_tensors[vid]
                    self.ctx.l2_discard(t.ptr, t.nbytes, cur_stream)
            idx += 1

        # Always join back onto primary COMPUTE stream so CUDA Graph capture terminates cleanly!
        if prev_stream != StreamId.COMPUTE:
            ev = self._sync_events[ev_idx]
            self.drv.event_record(ev, self.streams[prev_stream])
            self.drv.stream_wait_event(primary, ev)

    def _load_inputs(self, feed: dict[str, Any]) -> None:
        for name, dst in self.inputs.items():
            if name not in feed:
                raise KeyError(f"Missing model input {name!r} (expected {list(self.inputs)})")
            val = feed[name]
            if isinstance(val, GpuTensor):
                self.drv.memcpy_d2d_async(dst.ptr, val.ptr, dst.nbytes, self.streams[StreamId.COMPUTE])
            else:
                dst.copy_from_numpy(val)

    def refresh_param_views(self) -> None:
        """Update zero-copy VIEW alias pointers after deferred param allocation or weight loading."""
        for t in self.params.values():
            t.mark_dirty()
        for ov_id, src_id in self._param_views:
            self.val_tensors[ov_id].ptr = self.val_tensors[src_id].ptr

    def invalidate_cudagraph(self) -> None:
        """Release any previously captured CUDA Graph (next fwd_bwd() will re-capture lazily)."""
        self._graph_runner.release()

    def param_allocated_bytes(self) -> int:
        """Return total GPU bytes currently allocated across all model parameters (0 right after init=False)."""
        return sum(t.allocated_gpu_bytes() for t in self.params.values())

    def init_unallocated_buffers(self) -> bool:
        """Allocate & initialize any unloaded `requires_grad=False` buffers (e.g. MoE dynamic bias `b_rtr`)."""
        return init_unallocated_buffers(
            self.graph, self.params, self.ctx, self.drv, self.streams[StreamId.COMPUTE], self.seed
        )

    def ensure_compute_weights(self) -> None:
        """Verify all params are loaded and lazily materialize BF16 compute buffers from packed fp4/fp6/fp8 if needed."""
        ensure_compute_weights(self)

    def _sync_rng_state(self, bump: bool) -> None:
        rs = self.ctx.rng_state
        if rs is None:
            return
        if bump and self.training:
            self._rng_step = (self._rng_step + 1) & 0x7FFFFFFF
        self.drv.memcpy_h2d(rs.ptr, struct.pack("<2i", self._rng_step, 1 if self.training else 0))

    def forward(self, **feed: Any) -> list[GpuTensor]:
        """Run forward pass only (returns output GpuTensors)."""
        self.ensure_compute_weights()
        self._sync_rng_state(bump=False)
        prof = self._profiler
        if prof is not None and prof.should_profile_current_step():
            prof.begin_step(self.streams[StreamId.COMPUTE], feed)
            self._load_inputs(feed)
            self._run_node_list(self._fwd_nodes, profiler=prof)
            self.drv.stream_sync(self.streams[StreamId.COMPUTE])
            outs = [self.val_tensors[o.id] for o in self.graph.outputs]
            prof.end_step(outs)
            return outs
        self._load_inputs(feed)
        self._run_node_list(self._fwd_nodes)
        self.drv.stream_sync(self.streams[StreamId.COMPUTE])
        if prof is not None:
            prof.on_unprofiled_step()
        return [self.val_tensors[o.id] for o in self.graph.outputs]

    def fwd_bwd(self, **feed: Any) -> list[GpuTensor]:
        """Run full forward + backward pass (automatically CUDA-graphed when enabled!)."""
        self.ensure_compute_weights()
        self._sync_rng_state(bump=True)
        prof = self._profiler
        if prof is not None and prof.should_profile_current_step():
            prof.begin_step(self.streams[StreamId.COMPUTE], feed)
            self._load_inputs(feed)
            # Profiled step runs direct per-node cuEvent path without touching captured CUDA Graph!
            self._run_node_list(self._all_nodes, profiler=prof)
            self.drv.stream_sync(self.streams[StreamId.COMPUTE])
            outs = [self.val_tensors[o.id] for o in self.graph.outputs]
            prof.end_step(outs)
            return outs
        self._load_inputs(feed)
        if self.use_cudagraph:
            if not self._graph_runner.is_captured:
                capture_cudagraph_preserving_state(self)
            self._graph_runner.replay()
        else:
            self._run_node_list(self._all_nodes)
        self.drv.stream_sync(self.streams[StreamId.COMPUTE])
        if prof is not None:
            prof.on_unprofiled_step()
        return [self.val_tensors[o.id] for o in self.graph.outputs]

    def close(self) -> None:
        close_executor_resources(self)


__all__ = ["Executor", "_init_param_numpy", "_try_init_param_gpu"]
