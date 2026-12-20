"""Parameter/input GPU allocation, on-GPU initialization, view binding, and compute-weight materialization."""

from __future__ import annotations

import ctypes
import hashlib
from typing import Any

from modeltape.dist.spec import StreamId
from modeltape.ir.graph import IRGraph, Param, numel
from modeltape.ir.ops import VIEW_OPS
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import CudaDriver, c_f32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def _try_init_param_gpu(
    ctx: ExecContext, t: GpuTensor, p: Param, seed: int, stream: ctypes.c_void_p
) -> bool:
    """Fast SM121A GPU initializer for large BF16/FP32 params (zero host RAM, ~220 GB/s)."""
    n = numel(p.local_shape)
    if n < 65536 or p.dtype not in ("bf16", "f32"):
        return False
    spec = (p.init or "normal").lower()
    if spec == "zeros":
        ctx.drv.memset_async(t.ptr, 0, t.nbytes, stream)
        return True
    if spec == "ones" or spec.startswith("const:"):
        val = 1.0 if spec == "ones" else float(spec.split(":", 1)[1])
        is_bf16 = (p.dtype == "bf16")
        fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_fill_bf16" if is_bf16 else "mt_fill_f32")
        vec = 16 if is_bf16 else 8
        ctx.drv.launch(
            fn,
            (cdiv(cdiv(n, vec), 256), 1, 1),
            (256, 1, 1),
            [c_ptr(t.ptr), c_f32(val), c_i64(n)],
            stream,
        )
        return True
    if spec in ("", "normal", "normal_002"):
        shape = p.local_shape
        fan_in = shape[-1] if len(shape) >= 2 else max(1, n)
        std = 0.02 if spec == "normal_002" else (min(0.02, 1.0 / (fan_in ** 0.5)) if len(shape) >= 2 else 0.02)
        digest = hashlib.sha256(f"{seed}:{p.name}".encode()).digest()
        seed_lo = int.from_bytes(digest[:4], "little")
        seed_hi = int.from_bytes(digest[4:8], "little")
        is_bf16 = (p.dtype == "bf16")
        fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_init_normal_bf16" if is_bf16 else "mt_init_normal_f32")
        vec = 16 if is_bf16 else 8
        grid_x = min(cdiv(cdiv(n, vec), 256), 65536)
        ctx.drv.launch(
            fn,
            (max(1, grid_x), 1, 1),
            (256, 1, 1),
            [c_ptr(t.ptr), c_i64(n), c_f32(std), ctypes.c_uint32(seed_lo), ctypes.c_uint32(seed_hi)],
            stream,
        )
        return True
    return False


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


def allocate_params_and_inputs(
    graph: IRGraph,
    ctx: ExecContext,
    drv: CudaDriver,
    init_stream: ctypes.c_void_p,
    seed: int,
    init: bool,
) -> tuple[dict[str, GpuTensor], dict[str, GpuTensor], dict[int, GpuTensor]]:
    """Allocate persistent Params (or deferred 0-byte shells when init=False) & Input buffers."""
    params: dict[str, GpuTensor] = {}
    inputs: dict[str, GpuTensor] = {}
    val_tensors: dict[int, GpuTensor] = {}

    gpu_inited = False
    for pname, p in graph.params.items():
        if init:
            t = GpuTensor.alloc(p.local_shape, p.dtype, name=pname, shard=p.shard)
            if _try_init_param_gpu(ctx, t, p, seed, init_stream):
                gpu_inited = True
            else:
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
        params[pname] = t
        val_tensors[graph.param_values[pname].id] = t
    if gpu_inited:
        drv.stream_sync(init_stream)

    for iv in graph.inputs:
        t = GpuTensor.alloc(iv.shape, iv.dtype, name=iv.name, zero=True)
        inputs[iv.name] = t
        val_tensors[iv.id] = t
    return params, inputs, val_tensors


def bind_param_views_and_grads(
    graph: IRGraph,
    params: dict[str, GpuTensor],
    val_tensors: dict[int, GpuTensor],
) -> list[tuple[int, int]]:
    """Resolve zero-copy VIEW aliases pointing to Params/Inputs and wire Param.grad to arena slots."""
    param_views: list[tuple[int, int]] = []
    for nd in graph.nodes:
        if nd.op in VIEW_OPS and nd.inputs and nd.outputs:
            ov = nd.outputs[0]
            if ov.id not in val_tensors or val_tensors[ov.id].ptr == 0:
                src_id = nd.inputs[0].id
                src_t = val_tensors[src_id]
                val_tensors[ov.id] = GpuTensor(
                    ptr=src_t.ptr,
                    shape=ov.shape,
                    dtype=ov.dtype,
                    owns_memory=False,
                    name=ov.name,
                )
                param_views.append((ov.id, src_id))

    # Wire Param.grad directly to its arena slot (0 extra copies!)
    for pname, gv in graph.param_grads.items():
        if pname in params and gv.id in val_tensors:
            params[pname].grad = val_tensors[gv.id]
    return param_views


def init_unallocated_buffers(
    graph: IRGraph,
    params: dict[str, GpuTensor],
    ctx: ExecContext,
    drv: CudaDriver,
    compute_stream: ctypes.c_void_p,
    seed: int,
) -> bool:
    """Allocate & initialize any unloaded `requires_grad=False` buffers (e.g. MoE dynamic bias `b_rtr`)."""
    changed = False
    for pname, p in graph.params.items():
        if p.requires_grad:
            continue
        t = params[pname]
        if not t.ptr and t.q_data is None and t.nvme_path is None:
            nb = max(16, t.nbytes)
            t.ptr = drv.alloc(nb)
            t.owns_memory = True
            t.dtype = p.dtype
            t.master_dtype = p.dtype
            if _try_init_param_gpu(ctx, t, p, seed, compute_stream):
                drv.stream_sync(compute_stream)
            else:
                t.copy_from_numpy(_init_param_numpy(p, seed))
            changed = True
    return changed


def ensure_compute_weights(executor: Any) -> None:
    """Verify all params are loaded and lazily materialize BF16 compute buffers & weight caches."""
    compute_stream = executor.streams[StreamId.COMPUTE]
    changed = executor.init_unallocated_buffers()
    for pname, t in executor.params.items():
        if t.nvme_path is not None:
            continue
        if not t.ptr and t.q_data is None:
            raise RuntimeError(
                f"Parameter {pname!r} is uninitialized (Model created with init=False). "
                f"Load weights inside `with model.weight_loader(...) as wl:` before running."
            )
        ir_dt = executor.graph.params[pname].dtype
        if t.master_dtype in ("fp4", "mxfp4", "fp6", "fp8", "mxfp8") and t.dtype != ir_dt and ir_dt == "bf16":
            from modeltape.runtime.weight_loader import dequant_param_to_bf16_gpu

            dequant_param_to_bf16_gpu(
                executor.drv, t, compute_stream, strict_spills=executor.ctx.strict_spills
            )
            changed = True
    if changed:
        executor.refresh_param_views()
        executor.invalidate_cudagraph()
    if executor._wcache_specs:
        from modeltape.ops.gemm.weight_cache import ensure_param_weight_caches

        if ensure_param_weight_caches(
            executor._wcache_specs,
            executor.params,
            executor.drv,
            compute_stream,
            strict_spills=executor.ctx.strict_spills,
            ruiz_specs=executor._ruiz_specs,
            ctx=executor.ctx,
        ):
            executor.invalidate_cudagraph()
    if executor._moe_wcache_specs:
        from modeltape.ops.moe.weights import ensure_moe_weight_caches

        if ensure_moe_weight_caches(
            executor._moe_wcache_specs,
            executor._moe_wcaches,
            executor.params,
            executor.ctx,
            compute_stream,
        ):
            executor.invalidate_cudagraph()
