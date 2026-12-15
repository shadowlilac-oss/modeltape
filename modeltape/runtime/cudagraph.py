"""Automatic multi-stream CUDA Graph capture & replay (with safe split points around host-IO nodes)."""

from __future__ import annotations

import ctypes
import gc
from collections.abc import Callable
from dataclasses import dataclass

from modeltape.runtime.cuda_driver import CudaDriver


@dataclass
class GraphSegment:
    """Either a captured CUDA Graph executable or an uncapturable host-IO callback."""

    kind: str  # "graph" | "host_io"
    graph_exec: ctypes.c_void_p | None = None
    fn: Callable[[], None] | None = None


class CudaGraphRunner:
    """Captures one or more static execution segments into CUDA Graphs and replays them with ~5us overhead."""

    def __init__(self, primary_stream: ctypes.c_void_p) -> None:
        self.drv = CudaDriver.get()
        self.stream = primary_stream
        self.segments: list[GraphSegment] = []
        self._captured = False

    @property
    def is_captured(self) -> bool:
        return self._captured

    def capture(self, segments_plan: list[tuple[str, Callable[[], None]]]) -> None:
        """Warmup & capture each ('gpu', fn) segment into a CUDA Graph; keep ('host_io', fn) inline."""
        self.release()
        # 1. Warmup run so all lazy module loads / SMEM attributes settle before capture!
        for _, fn in segments_plan:
            fn()
        self.drv.stream_sync(self.stream)

        # 2. Drain any dead GPU objects before capture and pause GC during capture so
        #    `__del__` destructors (`cuMemFree`/`cuStreamSync`) cannot invalidate capture!
        gc.collect()
        gc_was_enabled = gc.isenabled()
        gc.disable()
        try:
            for kind, fn in segments_plan:
                if kind == "host_io":
                    self.segments.append(GraphSegment(kind="host_io", fn=fn))
                    continue
                self.drv.begin_capture(self.stream)
                try:
                    fn()
                except Exception:
                    try:
                        g = self.drv.end_capture(self.stream)
                        self.drv.destroy_graph(g)
                    except Exception:
                        pass
                    raise
                graph = self.drv.end_capture(self.stream)
                gexec = self.drv.instantiate_graph(graph)
                self.drv.destroy_graph(graph)
                self.segments.append(GraphSegment(kind="graph", graph_exec=gexec))
        finally:
            if gc_was_enabled:
                gc.enable()
        self._captured = True

    def replay(self) -> None:
        if not self._captured:
            raise RuntimeError("CudaGraphRunner.replay() called before capture()")
        for seg in self.segments:
            if seg.kind == "graph" and seg.graph_exec is not None:
                self.drv.launch_graph(seg.graph_exec, self.stream)
            elif seg.fn is not None:
                self.drv.stream_sync(self.stream)
                seg.fn()

    def release(self) -> None:
        for seg in self.segments:
            if seg.graph_exec is not None:
                try:
                    self.drv.destroy_graph_exec(seg.graph_exec)
                except Exception:
                    pass
        self.segments.clear()
        self._captured = False

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass
