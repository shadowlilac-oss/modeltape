"""Static multi-stream SM121A IR executor with automatic CUDA Graph capture/replay."""

from __future__ import annotations

import ctypes
import hashlib
import struct
from typing import Any

from modeltape.codegen.mem_plan import MemoryPlan
from modeltape.dist.collectives import create_transport
from modeltape.dist.spec import DistConfig, StreamId
from modeltape.ir.graph import IRGraph, Node, Param, numel
from modeltape.ir.ops import VIEW_OPS
from modeltape.ops._ctx import ExecContext
from modeltape.ops.dispatch import launch_node, prepare_node
from modeltape.runtime.arena import StaticArena
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.cudagraph import CudaGraphRunner
from modeltape.runtime.tensor import GpuTensor


def _init_param_numpy(p: Param, seed: int) -> Any:
    import numpy as np  # type: ignore

    # Deterministic per-parameter seed derived from global seed + param name
    h = int.from_bytes(hashlib.sha256(f"{seed}:{p.name}".encode()).digest()[:4], "little")
    rng = np.random.default_rng(h)
    shape = p.local_shape
    spec = (p.init or "normal").lower()
    if spec == "ones":
        return np.ones(shape, dtype=np.float32)
    if spec == "zeros":
        return np.zeros(shape, dtype=np.float32)
    if spec == "eye" and len(shape) == 2 and shape[0] == shape[1]:
        return np.eye(shape[0], dtype=np.float32)
    if spec.startswith("const:"):
        v = float(spec.split(":", 1)[1])
        return np.full(shape, v, dtype=np.float32)
    # Default: scaled normal (keeps activation variance O(1) across deep & looped models!)
    fan_in = shape[-1] if len(shape) >= 2 else max(1, numel(shape))
    std = min(0.02, 1.0 / (fan_in ** 0.5)) if len(shape) >= 2 else 0.02
    if spec == "normal_002":
        std = 0.02
    return rng.normal(0.0, std, size=shape).astype(np.float32)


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
        self.params: dict[str, GpuTensor] = {}
        self.inputs: dict[str, GpuTensor] = {}
        self.val_tensors: dict[int, GpuTensor] = {}

        for pname, p in graph.params.items():
            if init:
                t = GpuTensor.alloc(p.local_shape, p.dtype, name=pname, shard=p.shard)
                t.copy_from_numpy(_init_param_numpy(p, seed))
            else:
                # Zero param GPU memory up front (allocated per-param in target precision inside weight_loader!)
                t = GpuTensor(
                    ptr=0,
                    shape=p.local_shape,
                    dtype=p.dtype,
                    owns_memory=False,
                    name=pname,
                    shard=p.shard,
                )
            self.params[pname] = t
            self.val_tensors[graph.param_values[pname].id] = t

        for iv in graph.inputs:
            t = GpuTensor.alloc(iv.shape, iv.dtype, name=iv.name, zero=True)
            self.inputs[iv.name] = t
            self.val_tensors[iv.id] = t

        # 2. Allocate contiguous StaticArena for all intermediate activations & gradients
        self.arena = StaticArena(mem_plan, graph)
        self.val_tensors.update(self.arena.tensors)

        # Resolve zero-copy VIEW aliases pointing back to persistent Params or Inputs
        self._param_views: list[tuple[int, int]] = []
        for nd in graph.nodes:
            if nd.op in VIEW_OPS and nd.inputs and nd.outputs:
                ov = nd.outputs[0]
                if ov.id not in self.val_tensors:
                    src_id = nd.inputs[0].id
                    src_t = self.val_tensors[src_id]
                    self.val_tensors[ov.id] = GpuTensor(
                        ptr=src_t.ptr,
                        shape=ov.shape,
                        dtype=ov.dtype,
                        owns_memory=False,
                        name=ov.name,
                    )
                    self._param_views.append((ov.id, src_id))

        # Wire Param.grad directly to its arena slot (0 extra copies!)
        for pname, gv in graph.param_grads.items():
            if pname in self.params and gv.id in self.val_tensors:
                self.params[pname].grad = self.val_tensors[gv.id]

        # 3. Compile all .cubins (enforcing 0-spill SM121A gate!) & pre-allocate op aux/scratch buffers
        for nd in graph.nodes:
            prepare_node(self.ctx, nd)

        # Pre-resolve per-node tensor lists for zero-overhead dispatch & graph capture
        self._fwd_nodes = [nd for nd in graph.nodes if not nd.is_backward]
        self._all_nodes = list(graph.nodes)
        self._node_ins = {nd.id: [self.val_tensors[v.id] for v in nd.inputs] for nd in graph.nodes}
        self._node_outs = {nd.id: [self.val_tensors[v.id] for v in nd.outputs] for nd in graph.nodes}

        # Pre-allocate reusable cross-stream sync events (1 per stream transition)
        n_transitions = 1 + sum(
            1 for a, b in zip(graph.nodes, graph.nodes[1:]) if a.stream != b.stream
        ) + 4
        self._sync_events = [self.drv.create_event() for _ in range(n_transitions)]

        self._graph_runner = CudaGraphRunner(self.streams[StreamId.COMPUTE])
        self._profiler: Any = None
        if self._enable_weight_cache:
            from modeltape.ops.gemm.weight_cache import collect_weight_cache_specs

            self._wcache_specs = collect_weight_cache_specs(graph)
        else:
            self._wcache_specs = {}

    def _run_node_list(self, nodes: list[Node], profiler: Any = None) -> None:
        primary = self.streams[StreamId.COMPUTE]
        ev_idx = 0
        prev_stream = StreamId.COMPUTE

        if profiler is None:
            for nd in nodes:
                cur_sid = nd.stream
                cur_stream = self.streams[cur_sid]
                if cur_sid != prev_stream:
                    ev = self._sync_events[ev_idx]
                    ev_idx += 1
                    self.drv.event_record(ev, self.streams[prev_stream])
                    self.drv.stream_wait_event(cur_stream, ev)
                    prev_stream = cur_sid
                launch_node(self.ctx, nd, self._node_ins[nd.id], self._node_outs[nd.id], cur_stream)
        else:
            for nd in nodes:
                cur_sid = nd.stream
                cur_stream = self.streams[cur_sid]
                if cur_sid != prev_stream:
                    ev = self._sync_events[ev_idx]
                    ev_idx += 1
                    self.drv.event_record(ev, self.streams[prev_stream])
                    self.drv.stream_wait_event(cur_stream, ev)
                    prev_stream = cur_sid
                profiler.before_node(nd, cur_stream)
                launch_node(self.ctx, nd, self._node_ins[nd.id], self._node_outs[nd.id], cur_stream)
                profiler.after_node(nd, cur_stream)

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
        changed = False
        for pname, p in self.graph.params.items():
            if p.requires_grad:
                continue
            t = self.params[pname]
            if not t.ptr and t.q_data is None and t.nvme_path is None:
                nb = max(16, t.nbytes)
                t.ptr = self.drv.alloc(nb)
                t.owns_memory = True
                t.dtype = p.dtype
                t.master_dtype = p.dtype
                t.copy_from_numpy(_init_param_numpy(p, self.seed))
                changed = True
        return changed

    def ensure_compute_weights(self) -> None:
        """Verify all params are loaded and lazily materialize BF16 compute buffers from packed fp4/fp6/fp8 if needed."""
        changed = self.init_unallocated_buffers()
        for pname, t in self.params.items():
            if t.nvme_path is not None:
                continue
            if not t.ptr and t.q_data is None:
                raise RuntimeError(
                    f"Parameter {pname!r} is uninitialized (Model created with init=False). "
                    f"Load weights inside `with model.weight_loader(...) as wl:` before running."
                )
            ir_dt = self.graph.params[pname].dtype
            if t.master_dtype in ("fp4", "mxfp4", "fp6", "fp8", "mxfp8") and t.dtype != ir_dt and ir_dt == "bf16":
                from modeltape.runtime.weight_loader import dequant_param_to_bf16_gpu

                dequant_param_to_bf16_gpu(
                    self.drv, t, self.streams[StreamId.COMPUTE], strict_spills=self.ctx.strict_spills
                )
                changed = True
        if changed:
            self.refresh_param_views()
            self.invalidate_cudagraph()
        if self._wcache_specs:
            from modeltape.ops.gemm.weight_cache import ensure_param_weight_caches

            if ensure_param_weight_caches(
                self._wcache_specs, self.params, self.drv, self.streams[StreamId.COMPUTE],
                strict_spills=self.ctx.strict_spills,
            ):
                self.invalidate_cudagraph()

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
                self._graph_runner.capture([("gpu", lambda: self._run_node_list(self._all_nodes))])
            self._graph_runner.replay()
        else:
            self._run_node_list(self._all_nodes)
        self.drv.stream_sync(self.streams[StreamId.COMPUTE])
        if prof is not None:
            prof.on_unprofiled_step()
        return [self.val_tensors[o.id] for o in self.graph.outputs]

    def close(self) -> None:
        self._graph_runner.release()
        self.ctx.free_all()
        self.arena.free()
        for t in self.params.values():
            t.free()
        for t in self.inputs.values():
            t.free()
        for ev in self._sync_events:
            try:
                self.drv.destroy_event(ev)
            except Exception:
                pass
        for s in self.streams.values():
            try:
                self.drv.destroy_stream(s)
            except Exception:
                pass
        self._sync_events.clear()
        self.streams.clear()
