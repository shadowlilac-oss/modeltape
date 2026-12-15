"""Streaming assignment primitives (`load`, `load_concat`, `load_slice`) for WeightLoader."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from modeltape.dist.spec import ShardKind
from modeltape.ir.graph import numel
from modeltape.runtime.tensor import GpuTensor
from modeltape.weights.quant.expr import WeightExpr
from modeltape.weights.safetensors.slice import SafeTensorSlice
from modeltape.weights.safetensors.codec import dtype_bytes
from modeltape.weights.quant.specs import _Mxfp4Spec, _Nvfp4Spec
from modeltape.weights.quant.staging import _QUANT_DTYPES, _RAW_DTYPES, _compute_tensor_scale, _sweep_bounds

if TYPE_CHECKING:
    from modeltape.weights.loader import WeightLoader


def load_param(
    loader: WeightLoader,
    dst_name: str,
    src: Any,
    *,
    dtype: str | None = None,
    offload: str | Path | None = None,
) -> None:
    assert loader.model.executor is not None
    if dst_name not in loader.model.graph.params:
        raise KeyError(f"Unknown model parameter {dst_name!r}")
    if dst_name in loader._written_params or dst_name in loader._written_slices:
        raise ValueError(f"Duplicate write to parameter {dst_name!r}")

    p = loader.model.graph.params[dst_name]
    dst = loader.model.executor.params[dst_name]
    expr = loader._resolve_expr(src)
    expr.mark_consumed()

    if p.shard.kind in (ShardKind.SHARDED, ShardKind.EXPERT_SHARDED) and p.shard.world_size > 1:
        if expr.shape == p.shape:
            s0, s1 = p.shard.slice_bounds(p.shape)
            local_expr = expr.slice_dim(p.shard.dim, s0, s1)
        elif expr.shape == p.local_shape:
            local_expr = expr
        else:
            raise ValueError(
                f"Shape mismatch for {dst_name!r}: source {expr.shape} vs global {p.shape} / local {p.local_shape}"
            )
    else:
        if expr.shape != p.local_shape:
            raise ValueError(f"Shape mismatch for {dst_name!r}: source {expr.shape} vs model param {p.local_shape}")
        local_expr = expr

    target_dtype = loader._target_dtype(dst_name, dtype)

    if offload is not None:
        loader._offload_to_nvme(dst_name, dst, local_expr, offload, target_dtype)
        loader._written_params.add(dst_name)
        loader.stats["loaded_params"] += 1
        if loader._calibrator is not None:
            loader._calibrator.try_advance()
        return

    if target_dtype == "fp4" and local_expr.can_nvfp4_passthrough():
        sp4: _Nvfp4Spec = local_expr.payload
        n_blks = dst.numel // 16
        q_data = GpuTensor.alloc((n_blks * 8,), "u8", name=f"{dst_name}.q_data")
        q_scale = GpuTensor.alloc((n_blks,), "u8", name=f"{dst_name}.q_scale")
        sp4.w_slice.stream_base_to_gpu(q_data.ptr, loader.drv)
        sp4.s_slice.stream_base_to_gpu(q_scale.ptr, loader.drv)
        ts_val = sp4.ts_source if isinstance(sp4.ts_source, float) else (
            sp4.ts_source.read_scalar_f32() if isinstance(sp4.ts_source, SafeTensorSlice) else 1.0
        )
        dst.free()
        dst.q_data = q_data
        dst.q_scale = q_scale
        dst.tensor_scale = ts_val
        dst.master_dtype = "fp4"
        dst.dtype = "fp4"
        dst.ptr = q_data.ptr
        dst.owns_memory = False
        dst.nvme_path = None
        loader._written_params.add(dst_name)
        loader.stats["nvfp4_passthrough"] += 1
        loader.stats["loaded_params"] += 1
        if loader._calibrator is not None:
            loader._calibrator.try_advance()
        return

    if target_dtype == "mxfp4" and local_expr.can_mxfp4_passthrough():
        spm: _Mxfp4Spec = local_expr.payload
        n_blks32 = dst.numel // 32
        q_data = GpuTensor.alloc((n_blks32 * 16,), "u8", name=f"{dst_name}.q_data")
        q_scale = GpuTensor.alloc((n_blks32,), "u8", name=f"{dst_name}.q_scale")
        spm.w_slice.stream_base_to_gpu(q_data.ptr, loader.drv)
        spm.s_slice.stream_base_to_gpu(q_scale.ptr, loader.drv)
        dst.free()
        dst.q_data = q_data
        dst.q_scale = q_scale
        dst.tensor_scale = 1.0
        dst.master_dtype = "mxfp4"
        dst.dtype = "mxfp4"
        dst.ptr = q_data.ptr
        dst.owns_memory = False
        dst.nvme_path = None
        loader._written_params.add(dst_name)
        loader.stats["mxfp4_passthrough"] += 1
        loader.stats["loaded_params"] += 1
        if loader._calibrator is not None:
            loader._calibrator.try_advance()
        return

    if local_expr.kind == "raw" and not local_expr.ops and local_expr.dtype == target_dtype:
        loader._alloc_raw_dst(dst, target_dtype)
        local_expr.payload.stream_base_to_gpu(dst.ptr, loader.drv)
        loader._written_params.add(dst_name)
        loader.stats["direct_raw_copies"] += 1
        loader.stats["loaded_params"] += 1
        if loader._calibrator is not None:
            loader._calibrator.try_advance()
        return

    s_ptr, s_dt, _ = loader._stage_expr_to_gpu(local_expr, prefer_dtype=target_dtype)
    loader._store_staged_into_dst(dst, s_ptr, s_dt, target_dtype)
    loader._written_params.add(dst_name)
    loader.stats["loaded_params"] += 1
    if loader._calibrator is not None:
        loader._calibrator.try_advance()


def load_concat_param(
    loader: WeightLoader,
    dst_name: str,
    srcs: Sequence[Any],
    *,
    dim: int = 0,
    dtype: str | None = None,
) -> None:
    assert loader.model.executor is not None and loader._stream is not None
    if dst_name not in loader.model.graph.params:
        raise KeyError(f"Unknown model parameter {dst_name!r}")
    if dst_name in loader._written_params or dst_name in loader._written_slices:
        raise ValueError(f"Duplicate write to parameter {dst_name!r}")
    if not srcs:
        raise ValueError(f"load_concat({dst_name!r}) received empty srcs list")

    p = loader.model.graph.params[dst_name]
    dst = loader.model.executor.params[dst_name]
    exprs = [loader._resolve_expr(s) for s in srcs]
    for e in exprs:
        e.mark_consumed()

    nd = len(exprs[0].shape)
    c_dim = dim + nd if dim < 0 else dim
    if not (0 <= c_dim < nd):
        raise IndexError(f"load_concat dim={dim} out of range for shape {exprs[0].shape}")
    for e in exprs[1:]:
        if len(e.shape) != nd or any(e.shape[i] != exprs[0].shape[i] for i in range(nd) if i != c_dim):
            raise ValueError(f"load_concat shape mismatch: {exprs[0].shape} vs {e.shape}")

    full_shape = list(exprs[0].shape)
    full_shape[c_dim] = sum(e.shape[c_dim] for e in exprs)
    full_shape_t = tuple(full_shape)

    is_sharded = p.shard.kind in (ShardKind.SHARDED, ShardKind.EXPERT_SHARDED) and p.shard.world_size > 1
    if is_sharded:
        if full_shape_t != p.shape:
            raise ValueError(f"load_concat shape mismatch for {dst_name!r}: {full_shape_t} vs global {p.shape}")
        s_dim = p.shard.dim
        sh_lo, sh_hi = p.shard.slice_bounds(p.shape)
    else:
        if full_shape_t != p.local_shape:
            raise ValueError(f"load_concat shape mismatch for {dst_name!r}: {full_shape_t} vs param {p.local_shape}")
        s_dim, sh_lo, sh_hi = -1, 0, full_shape_t[c_dim]

    active_chunks: list[tuple[int, WeightExpr]] = []
    if is_sharded and s_dim == c_dim:
        cur = 0
        for e in exprs:
            clen = e.shape[c_dim]
            ov_lo, ov_hi = max(cur, sh_lo), min(cur + clen, sh_hi)
            if ov_lo >= ov_hi:
                loader.stats["skipped_chunks"] += 1
            else:
                sub = e if (ov_lo == cur and ov_hi == cur + clen) else e.slice_dim(c_dim, ov_lo - cur, ov_hi - cur)
                active_chunks.append((ov_lo - sh_lo, sub))
            cur += clen
    elif is_sharded:
        cur = 0
        for e in exprs:
            active_chunks.append((cur, e.slice_dim(s_dim, sh_lo, sh_hi)))
            cur += e.shape[c_dim]
    else:
        cur = 0
        for e in exprs:
            active_chunks.append((cur, e))
            cur += e.shape[c_dim]

    target_dtype = loader._target_dtype(dst_name, dtype)

    if (
        target_dtype == "fp4"
        and c_dim == 0
        and active_chunks
        and all(ch.can_nvfp4_passthrough() for _, ch in active_chunks)
    ):
        ts_vals = [
            ch.payload.ts_source if isinstance(ch.payload.ts_source, float)
            else (ch.payload.ts_source.read_scalar_f32() if isinstance(ch.payload.ts_source, SafeTensorSlice) else 1.0)
            for _, ch in active_chunks
        ]
        if all(abs(v - ts_vals[0]) < 1e-12 for v in ts_vals):
            n_blks = dst.numel // 16
            q_data = GpuTensor.alloc((n_blks * 8,), "u8", name=f"{dst_name}.q_data")
            q_scale = GpuTensor.alloc((n_blks,), "u8", name=f"{dst_name}.q_scale")
            row_blks = numel(dst.shape[1:]) // 16
            for row_off, ch in active_chunks:
                ch.payload.w_slice.stream_base_to_gpu(q_data.ptr + row_off * row_blks * 8, loader.drv)
                ch.payload.s_slice.stream_base_to_gpu(q_scale.ptr + row_off * row_blks, loader.drv)
            dst.free()
            dst.q_data, dst.q_scale, dst.tensor_scale = q_data, q_scale, ts_vals[0]
            dst.master_dtype, dst.dtype, dst.ptr, dst.owns_memory, dst.nvme_path = "fp4", "fp4", q_data.ptr, False, None
            loader._written_params.add(dst_name)
            loader.stats["nvfp4_passthrough"] += 1
            loader.stats["loaded_params"] += 1
            if loader._calibrator is not None:
                loader._calibrator.try_advance()
            return

    work_dt = target_dtype if target_dtype in _RAW_DTYPES else "bf16"
    eb = dtype_bytes(work_dt)
    defer_calib = (loader._calibrator is not None) and (target_dtype in _QUANT_DTYPES) and (len(dst.shape) >= 2)
    tmp_dst: GpuTensor | None = None
    if target_dtype in _QUANT_DTYPES and not defer_calib:
        tmp_dst = GpuTensor.alloc(dst.shape, "bf16", name=f"{dst_name}.concat_tmp")
        out_base_ptr = tmp_dst.ptr
    else:
        loader._alloc_raw_dst(dst, work_dt)
        out_base_ptr = dst.ptr

    kernels = loader._get_kernels()
    try:
        outer_rows = numel(dst.shape[:c_dim])
        inner_elems = numel(dst.shape[c_dim + 1 :])
        dst_dim_size = dst.shape[c_dim]
        for dim_off, ch in active_chunks:
            ch_dim_size = ch.shape[c_dim]
            if ch.numel == 0:
                continue
            if c_dim == 0 and ch.kind == "raw" and not ch.ops and ch.dtype == work_dt:
                ch.payload.stream_base_to_gpu(out_base_ptr + dim_off * inner_elems * eb, loader.drv)
                loader.stats["direct_raw_copies"] += 1
                continue
            s_ptr, s_dt, _ = loader._stage_expr_to_gpu(ch, prefer_dtype=work_dt)
            tmp_c: GpuTensor | None = None
            if s_dt != work_dt:
                tmp_c = GpuTensor.alloc(ch.shape, work_dt, name="wl_concat_cast")
                kernels.cast(s_ptr, s_dt, tmp_c.ptr, work_dt, ch.numel, loader._stream)
                src_chunk_ptr = tmp_c.ptr
            else:
                src_chunk_ptr = s_ptr
            try:
                if c_dim == 0:
                    loader.drv.memcpy_d2d_async(
                        out_base_ptr + dim_off * inner_elems * eb, src_chunk_ptr, ch.numel * eb, loader._stream
                    )
                else:
                    kernels.copy_2d(
                        src_chunk_ptr, out_base_ptr, rows=outer_rows,
                        src_stride=ch_dim_size * inner_elems, dst_stride=dst_dim_size * inner_elems,
                        cols=ch_dim_size * inner_elems, src_col_off=0, dst_col_off=dim_off * inner_elems,
                        elem_bytes=eb, stream=loader._stream,
                    )
                loader.drv.stream_sync(loader._stream)
            finally:
                if tmp_c is not None:
                    tmp_c.free()

        if defer_calib:
            assert loader._calibrator is not None
            loader._calibrator.register_deferred_quant(dst_name, target_dtype)
        elif tmp_dst is not None:
            loader._quantize_bf16_into_dst(dst, tmp_dst.ptr, target_dtype)
    finally:
        if tmp_dst is not None:
            loader.drv.stream_sync(loader._stream)
            tmp_dst.free()

    loader._written_params.add(dst_name)
    loader.stats["loaded_params"] += 1
    if loader._calibrator is not None:
        loader._calibrator.try_advance()


def load_slice_param(
    loader: WeightLoader,
    dst_name: str,
    index: int,
    src: Any,
    *,
    dtype: str | None = None,
) -> None:
    assert loader.model.executor is not None and loader._stream is not None
    if dst_name not in loader.model.graph.params:
        raise KeyError(f"Unknown model parameter {dst_name!r}")
    if dst_name in loader._written_params:
        raise ValueError(f"Duplicate write to parameter {dst_name!r} (already fully loaded)")

    p = loader.model.graph.params[dst_name]
    dst = loader.model.executor.params[dst_name]
    if len(p.shape) < 1:
        raise ValueError(f"Cannot load_slice into scalar parameter {dst_name!r}")

    global_e = p.shape[0]
    idx = index + global_e if index < 0 else index
    if idx < 0 or idx >= global_e:
        raise IndexError(f"Slice index {index} out of range [0, {global_e}) for {dst_name!r}")

    expr = loader._resolve_expr(src)
    expr.mark_consumed()

    local_range = loader.local_experts(dst_name)
    if idx not in local_range:
        loader.stats["skipped_experts"] += 1
        return

    local_idx = idx - local_range.start
    seen = loader._written_slices.setdefault(dst_name, set())
    if local_idx in seen:
        raise ValueError(f"Duplicate write to slice {index} (local {local_idx}) of parameter {dst_name!r}")

    slice_shape = p.local_shape[1:]
    if expr.shape != slice_shape:
        raise ValueError(f"Slice shape mismatch for {dst_name!r}[{index}]: {expr.shape} vs expected {slice_shape}")

    target_dtype = loader._target_dtype(dst_name, dtype)
    prev_dt = loader._slice_dtypes.get(dst_name)
    if prev_dt is not None and prev_dt != target_dtype:
        raise ValueError(f"Inconsistent slice dtype for {dst_name!r}: {prev_dt!r} vs {target_dtype!r}")
    loader._slice_dtypes[dst_name] = target_dtype

    first_slice = len(seen) == 0
    slice_elems = numel(slice_shape)
    slice_K = slice_shape[-1] if slice_shape else slice_elems

    if target_dtype in _RAW_DTYPES or (
        loader._calibrator is not None and target_dtype in _QUANT_DTYPES and not expr.can_nvfp4_passthrough()
    ):
        store_dt = target_dtype if target_dtype in _RAW_DTYPES else "bf16"
        if first_slice:
            loader._alloc_raw_dst(dst, store_dt)
        eb = dtype_bytes(store_dt)
        dst_slice_ptr = dst.ptr + local_idx * slice_elems * eb
        if expr.kind == "raw" and not expr.ops and expr.dtype == store_dt:
            expr.payload.stream_base_to_gpu(dst_slice_ptr, loader.drv)
            loader.stats["direct_raw_copies"] += 1
        else:
            s_ptr, s_dt, _ = loader._stage_expr_to_gpu(expr, prefer_dtype=store_dt)
            loader._get_kernels().cast(s_ptr, s_dt, dst_slice_ptr, store_dt, slice_elems, loader._stream)
            loader.drv.stream_sync(loader._stream)
        if first_slice and target_dtype in _QUANT_DTYPES and loader._calibrator is not None:
            loader._calibrator.register_deferred_quant(dst_name, target_dtype)
    else:
        blk_sz = 32 if target_dtype in ("mxfp4", "mxfp8") else 16
        if slice_elems % blk_sz != 0:
            raise ValueError(f"load_slice dtype={target_dtype!r} requires slice numel % {blk_sz} == 0, got {slice_shape}")
        blks_per_slice = slice_elems // blk_sz
        total_blks = p.local_shape[0] * blks_per_slice
        slo, shi = _sweep_bounds(target_dtype, "rtn" if loader.quant_mode == "rtn" else "mse")

        if target_dtype == "fp4" and expr.can_nvfp4_passthrough():
            sp4: _Nvfp4Spec = expr.payload
            ts_val = sp4.ts_source if isinstance(sp4.ts_source, float) else (
                sp4.ts_source.read_scalar_f32() if isinstance(sp4.ts_source, SafeTensorSlice) else 1.0
            )
            if first_slice:
                q_data = GpuTensor.alloc((total_blks * 8,), "u8", name=f"{dst_name}.q_data")
                q_scale = GpuTensor.alloc((total_blks,), "u8", name=f"{dst_name}.q_scale")
                dst.free()
                dst.q_data, dst.q_scale, dst.tensor_scale = q_data, q_scale, ts_val
                dst.master_dtype, dst.dtype, dst.ptr, dst.owns_memory, dst.nvme_path = "fp4", "fp4", q_data.ptr, False, None
            assert dst.q_data is not None and dst.q_scale is not None
            if abs(dst.tensor_scale - ts_val) < 1e-12:
                sp4.w_slice.stream_base_to_gpu(dst.q_data.ptr + local_idx * blks_per_slice * 8, loader.drv)
                sp4.s_slice.stream_base_to_gpu(dst.q_scale.ptr + local_idx * blks_per_slice, loader.drv)
                loader.stats["nvfp4_passthrough"] += 1
            else:
                s_ptr, _, _ = loader._stage_expr_to_gpu(expr, prefer_dtype="bf16")
                loader._get_kernels().quant_nvfp4_scalesweep(
                    s_ptr, 0,
                    dst.q_data.ptr + local_idx * blks_per_slice * 8,
                    dst.q_scale.ptr + local_idx * blks_per_slice,
                    0, slice_elems, slice_K, dst.tensor_scale, slo, shi, loader._stream,
                )
                loader.drv.stream_sync(loader._stream)
                loader.stats["gpu_quant_ops"] += 1
        else:
            s_ptr, s_dt, _ = loader._stage_expr_to_gpu(expr, prefer_dtype="bf16")
            kernels = loader._get_kernels()
            bf_ptr = s_ptr
            tmp_bf: GpuTensor | None = None
            if s_dt != "bf16":
                tmp_bf = GpuTensor.alloc(slice_shape, "bf16", name="wl_slice_bf16")
                kernels.cast(s_ptr, s_dt, tmp_bf.ptr, "bf16", slice_elems, loader._stream)
                bf_ptr = tmp_bf.ptr
            try:
                bytes_per_blk = {"fp4": 8, "mxfp4": 16, "fp6": 12, "fp8": 16, "mxfp8": 32}[target_dtype]
                if first_slice:
                    ts_val = 1.0
                    if target_dtype in ("fp4", "fp6"):
                        g_amax = kernels.amax_bf16(bf_ptr, loader._get_amax_scratch().ptr, slice_elems, loader._stream)
                        ts_val = _compute_tensor_scale(g_amax, target_dtype, loader.for_training)
                    q_data = GpuTensor.alloc((total_blks * bytes_per_blk,), "u8", name=f"{dst_name}.q_data")
                    q_scale = GpuTensor.alloc((total_blks,), "u8", name=f"{dst_name}.q_scale")
                    dst.free()
                    dst.q_data, dst.q_scale, dst.tensor_scale = q_data, q_scale, ts_val
                    dst.master_dtype, dst.dtype, dst.ptr, dst.owns_memory, dst.nvme_path = (
                        target_dtype, target_dtype, q_data.ptr, False, None
                    )
                assert dst.q_data is not None and dst.q_scale is not None
                qd_off = dst.q_data.ptr + local_idx * blks_per_slice * bytes_per_blk
                qs_off = dst.q_scale.ptr + local_idx * blks_per_slice
                if target_dtype == "fp4":
                    kernels.quant_nvfp4_scalesweep(bf_ptr, 0, qd_off, qs_off, 0, slice_elems, slice_K, dst.tensor_scale, slo, shi, loader._stream)
                elif target_dtype == "mxfp4":
                    kernels.quant_mxfp4_scalesweep(bf_ptr, 0, qd_off, qs_off, 0, slice_elems, slice_K, slo, shi, loader._stream)
                elif target_dtype == "fp6":
                    kernels.quant_fp6_e2m3_scalesweep(bf_ptr, 0, qd_off, qs_off, 0, slice_elems, slice_K, dst.tensor_scale, slo, shi, loader._stream)
                else:
                    kernels.quant_mxfp8_scalesweep(bf_ptr, 0, qd_off, qs_off, 0, slice_elems, slice_K, blk_sz, slo, shi, loader._stream)
                loader.drv.stream_sync(loader._stream)
                loader.stats["gpu_quant_ops"] += 1
            finally:
                if tmp_bf is not None:
                    tmp_bf.free()

    seen.add(local_idx)
    if len(seen) == p.local_shape[0]:
        loader.stats["loaded_params"] += 1
        if loader._calibrator is not None:
            loader._calibrator.try_advance()
