"""Executor subsystems: parameter initialization/binding, L2 chunk execution, and CUDA Graph lifecycle."""

from __future__ import annotations

from modeltape.runtime.exec.graph_capture import (
    capture_cudagraph_preserving_state,
    close_executor_resources,
)
from modeltape.runtime.exec.l2_chunk_runner import (
    node_pinned_window,
    resolve_pinned_weight_range,
    run_l2_region,
    slice_io_for_chunk,
    slice_tensor_chunk,
)
from modeltape.runtime.exec.param_init import (
    _init_param_numpy,
    _try_init_param_gpu,
    allocate_params_and_inputs,
    bind_param_views_and_grads,
    ensure_compute_weights,
    init_unallocated_buffers,
)

__all__ = [
    "_init_param_numpy",
    "_try_init_param_gpu",
    "allocate_params_and_inputs",
    "bind_param_views_and_grads",
    "capture_cudagraph_preserving_state",
    "close_executor_resources",
    "ensure_compute_weights",
    "init_unallocated_buffers",
    "node_pinned_window",
    "resolve_pinned_weight_range",
    "run_l2_region",
    "slice_io_for_chunk",
    "slice_tensor_chunk",
]
