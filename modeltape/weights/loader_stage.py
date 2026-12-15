"""GPU staging, ScaleSweep/GPTQ quantization, parameter storage, and NVMe offload helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

from modeltape.ir.graph import nbytes as calc_nbytes, numel
from modeltape.ir.ops import OpKind
from modeltape.runtime.tensor import GpuTensor
from modeltape.weights.quant.expr import WeightExpr, _apply_gpu_ops, _estimate_ops_scratch_bytes
from modeltape.weights.safetensors.slice import SafeTensorSlice
from modeltape.weights.safetensors.codec import _convert_raw_bytes, dtype_bytes, evict_page_cache
from modeltape.weights.quant.specs import _Fp8Spec, _Mxfp4Spec, _Nvfp4Spec
from modeltape.weights.quant.staging import (
    _QUANT_DTYPES,
    _RAW_DTYPES,
    _align256,
    _cdiv,
    _compute_tensor_scale,
    _iter_gpu_chunks,
    _sweep_bounds,
)

if TYPE_CHECKING:
    from modeltape.weights.loader import WeightLoader


def alloc_raw_dst(loader: WeightLoader, dst: GpuTensor, target_dtype: str) -> None:
    need = max(16, calc_nbytes(dst.shape, target_dtype))
    if dst.q_data is not None:
        if dst.ptr == dst.q_data.ptr:
            dst.ptr = 0
        dst.q_data.free()
        dst.q_data = None
    if dst.q_scale is not None:
        dst.q_scale.free()
        dst.q_scale = None
    if dst.owns_memory and dst.ptr and dst.dtype == target_dtype and max(16, dst.nbytes) == need:
        dst.master_dtype = target_dtype
        dst.nvme_path = None
        return
    if dst.owns_memory and dst.ptr:
        loader.drv.free(dst.ptr)
    dst.ptr = loader.drv.alloc(need)
    dst.dtype = target_dtype
    dst.owns_memory = True
    dst.master_dtype = target_dtype
    dst.nvme_path = None


def bind_engram_nvme_path(loader: WeightLoader, dst_name: str, nvme_path: str) -> None:
    for nd in loader.model.graph.nodes:
        if nd.op == OpKind.ENGRAM and len(nd.inputs) >= 3 and nd.inputs[2].param_name == dst_name:
            nd.attrs["disk_path"] = nvme_path


def stage_expr_to_gpu(
    loader: WeightLoader, expr: WeightExpr, *, prefer_dtype: str = "bf16"
) -> tuple[int, str, tuple[int, ...]]:
    assert loader._stream is not None
    staging = loader._ensure_staging()
    kernels = loader._get_kernels()
    work_dt = prefer_dtype if prefer_dtype in _RAW_DTYPES else "bf16"

    if expr.kind == "raw":
        sl: SafeTensorSlice = expr.payload
        src_dt = sl.dtype
        base_elems = numel(expr.base_shape)
        src_bytes = sl.nbytes
        need_cast = (src_dt != work_dt) and not (src_dt in ("i32", "i64", "u8") and work_dt == src_dt)
        op_dt = work_dt if need_cast else src_dt
        op_eb = dtype_bytes(op_dt)
        total_need = (
            _align256(max(16, src_bytes))
            + (_align256(max(16, base_elems * op_eb)) if need_cast else 0)
            + _estimate_ops_scratch_bytes(expr.base_shape, op_eb, expr.ops)
            + 1024
        )
        staging.begin_op(total_need)
        raw_ptr = staging.alloc(max(16, src_bytes))
        sl.stream_base_to_gpu(raw_ptr, loader.drv)
        if need_cast:
            cast_ptr = staging.alloc(max(16, base_elems * op_eb))
            kernels.cast(raw_ptr, src_dt, cast_ptr, op_dt, base_elems, loader._stream)
            cur_ptr = cast_ptr
        else:
            cur_ptr = raw_ptr
        out_ptr, out_sh = _apply_gpu_ops(kernels, loader.drv, staging, cur_ptr, expr.base_shape, op_eb, expr.ops, loader._stream)
        return out_ptr, op_dt, out_sh

    if expr.kind == "fp8":
        sp: _Fp8Spec = expr.payload
        base_elems = numel(expr.base_shape)
        total_need = (
            _align256(max(16, sp.w_slice.nbytes))
            + _align256(max(16, sp.s_slice.nbytes))
            + _align256(max(16, base_elems * 2))
            + _estimate_ops_scratch_bytes(expr.base_shape, 2, expr.ops)
            + 1024
        )
        staging.begin_op(total_need)
        w_ptr = staging.alloc(max(16, sp.w_slice.nbytes))
        s_ptr = staging.alloc(max(16, sp.s_slice.nbytes))
        bf_ptr = staging.alloc(max(16, base_elems * 2))
        sp.w_slice.stream_base_to_gpu(w_ptr, loader.drv)
        sp.s_slice.stream_base_to_gpu(s_ptr, loader.drv)
        K = expr.base_shape[-1]
        total_rows = base_elems // K if K > 0 else 0
        kernels.dequant_fp8_to_bf16(
            w_ptr, s_ptr, bf_ptr,
            total_rows=total_rows, K=K, s_cols=sp.s_cols,
            bm=sp.bm, bk=sp.bk, row_off=sp.row_off, col_off=sp.col_off,
            batch_rows=sp.batch_rows, batch_s_rows=sp.batch_s_rows,
            scale_dtype_mode=sp.scale_dtype_mode, stream=loader._stream,
        )
        loader.stats["gpu_dequant_ops"] += 1
        out_ptr, out_sh = _apply_gpu_ops(kernels, loader.drv, staging, bf_ptr, expr.base_shape, 2, expr.ops, loader._stream)
        return out_ptr, "bf16", out_sh

    if expr.kind == "nvfp4":
        sp4: _Nvfp4Spec = expr.payload
        base_elems = numel(expr.base_shape)
        ts_val = sp4.ts_source if isinstance(sp4.ts_source, float) else (
            sp4.ts_source.read_scalar_f32() if isinstance(sp4.ts_source, SafeTensorSlice) else 1.0
        )
        total_need = (
            _align256(max(16, sp4.w_slice.nbytes))
            + _align256(max(16, sp4.s_slice.nbytes))
            + _align256(max(16, base_elems * 2))
            + _estimate_ops_scratch_bytes(expr.base_shape, 2, expr.ops)
            + 1024
        )
        staging.begin_op(total_need)
        w_ptr = staging.alloc(max(16, sp4.w_slice.nbytes))
        s_ptr = staging.alloc(max(16, sp4.s_slice.nbytes))
        bf_ptr = staging.alloc(max(16, base_elems * 2))
        sp4.w_slice.stream_base_to_gpu(w_ptr, loader.drv)
        sp4.s_slice.stream_base_to_gpu(s_ptr, loader.drv)
        kernels.dequant_nvfp4_to_bf16(w_ptr, s_ptr, bf_ptr, base_elems, ts_val, loader._stream)
        loader.stats["gpu_dequant_ops"] += 1
        out_ptr, out_sh = _apply_gpu_ops(kernels, loader.drv, staging, bf_ptr, expr.base_shape, 2, expr.ops, loader._stream)
        return out_ptr, "bf16", out_sh

    if expr.kind == "mxfp4":
        spm: _Mxfp4Spec = expr.payload
        base_elems = numel(expr.base_shape)
        total_need = (
            _align256(max(16, spm.w_slice.nbytes))
            + _align256(max(16, spm.s_slice.nbytes))
            + _align256(max(16, base_elems * 2))
            + _estimate_ops_scratch_bytes(expr.base_shape, 2, expr.ops)
            + 1024
        )
        staging.begin_op(total_need)
        w_ptr = staging.alloc(max(16, spm.w_slice.nbytes))
        s_ptr = staging.alloc(max(16, spm.s_slice.nbytes))
        bf_ptr = staging.alloc(max(16, base_elems * 2))
        spm.w_slice.stream_base_to_gpu(w_ptr, loader.drv)
        spm.s_slice.stream_base_to_gpu(s_ptr, loader.drv)
        kernels.dequant_mxfp4_to_bf16(w_ptr, s_ptr, bf_ptr, base_elems, spm.block_size, loader._stream)
        loader.stats["gpu_dequant_ops"] += 1
        out_ptr, out_sh = _apply_gpu_ops(kernels, loader.drv, staging, bf_ptr, expr.base_shape, 2, expr.ops, loader._stream)
        return out_ptr, "bf16", out_sh

    if expr.kind == "gpu":
        gt: GpuTensor = expr.payload
        eb = dtype_bytes(gt.dtype)
        total_need = _align256(max(16, gt.nbytes)) + _estimate_ops_scratch_bytes(expr.base_shape, eb, expr.ops) + 1024
        staging.begin_op(total_need)
        buf = staging.alloc(max(16, gt.nbytes))
        loader.drv.memcpy_d2d_async(buf, gt.ptr, gt.nbytes, loader._stream)
        out_ptr, out_sh = _apply_gpu_ops(kernels, loader.drv, staging, buf, expr.base_shape, eb, expr.ops, loader._stream)
        return out_ptr, gt.dtype, out_sh

    if expr.kind == "numpy":
        raw = expr.payload.tobytes()
        eb = dtype_bytes(expr.dtype)
        total_need = _align256(max(16, len(raw))) + _estimate_ops_scratch_bytes(expr.base_shape, eb, expr.ops) + 1024
        staging.begin_op(total_need)
        buf = staging.alloc(max(16, len(raw)))
        loader.drv.memcpy_h2d(buf, raw)
        out_ptr, out_sh = _apply_gpu_ops(kernels, loader.drv, staging, buf, expr.base_shape, eb, expr.ops, loader._stream)
        return out_ptr, expr.dtype, out_sh

    raise ValueError(f"Unsupported WeightExpr kind {expr.kind!r}")


def quantize_bf16_into_dst(
    loader: WeightLoader,
    dst: GpuTensor,
    bf_ptr: int,
    target_dtype: str,
    *,
    col_w_gpu: GpuTensor | None = None,
    gram_gpu: GpuTensor | None = None,
    keep_bf16_shadow: bool = False,
) -> None:
    assert loader._stream is not None
    kernels = loader._get_kernels()
    n = dst.numel
    K = dst.shape[-1] if dst.shape else n
    col_w_ptr = col_w_gpu.ptr if col_w_gpu is not None else 0
    eff_qmode = loader.quant_mode if (col_w_gpu is not None or gram_gpu is not None or loader.quant_mode == "rtn") else "mse"
    slo, shi = _sweep_bounds(target_dtype, eff_qmode)
    shadow_ptr = (dst.ptr if (keep_bf16_shadow and dst.owns_memory and dst.ptr and dst.dtype == "bf16") else 0)

    tensor_scale = 1.0
    if target_dtype == "fp4":
        n_blks = _cdiv(n, 16)
        g_amax = kernels.amax_bf16(bf_ptr, loader._get_amax_scratch().ptr, n, loader._stream)
        tensor_scale = _compute_tensor_scale(g_amax, "fp4", loader.for_training)
        q_data = GpuTensor.alloc((n_blks * 8,), "u8", name=f"{dst.name}.q_data")
        q_scale = GpuTensor.alloc((n_blks,), "u8", name=f"{dst.name}.q_scale")
        if gram_gpu is not None and len(dst.shape) == 2 and (K % 16 == 0):
            kernels.gptq_quant_nvfp4(
                bf_ptr, gram_gpu, q_data.ptr, q_scale.ptr, shadow_ptr,
                dst.shape[0], K, tensor_scale, loader.damp, slo, shi, loader._stream,
            )
        else:
            kernels.quant_nvfp4_scalesweep(
                bf_ptr, col_w_ptr, q_data.ptr, q_scale.ptr, shadow_ptr,
                n, K, tensor_scale, slo, shi, loader._stream,
            )
    elif target_dtype == "mxfp4":
        n_blks32 = _cdiv(n, 32)
        q_data = GpuTensor.alloc((n_blks32 * 16,), "u8", name=f"{dst.name}.q_data")
        q_scale = GpuTensor.alloc((n_blks32,), "u8", name=f"{dst.name}.q_scale")
        kernels.quant_mxfp4_scalesweep(
            bf_ptr, col_w_ptr, q_data.ptr, q_scale.ptr, shadow_ptr,
            n, K, slo, shi, loader._stream,
        )
    elif target_dtype == "fp6":
        n_blks = _cdiv(n, 16)
        g_amax = kernels.amax_bf16(bf_ptr, loader._get_amax_scratch().ptr, n, loader._stream)
        tensor_scale = _compute_tensor_scale(g_amax, "fp6", loader.for_training)
        q_data = GpuTensor.alloc((n_blks * 12,), "u8", name=f"{dst.name}.q_data")
        q_scale = GpuTensor.alloc((n_blks,), "u8", name=f"{dst.name}.q_scale")
        kernels.quant_fp6_e2m3_scalesweep(
            bf_ptr, col_w_ptr, q_data.ptr, q_scale.ptr, shadow_ptr,
            n, K, tensor_scale, slo, shi, loader._stream,
        )
    elif target_dtype in ("fp8", "mxfp8"):
        blk_sz = 32 if target_dtype == "mxfp8" else 16
        n_blks = _cdiv(n, blk_sz)
        padded = _cdiv(n, 16) * 16
        q_data = GpuTensor.alloc((padded,), "u8", name=f"{dst.name}.q_data")
        q_scale = GpuTensor.alloc((n_blks,), "u8", name=f"{dst.name}.q_scale")
        kernels.quant_mxfp8_scalesweep(
            bf_ptr, col_w_ptr, q_data.ptr, q_scale.ptr, shadow_ptr,
            n, K, blk_sz, slo, shi, loader._stream,
        )
    else:
        raise ValueError(f"Unsupported quantized target dtype {target_dtype!r}")

    loader.drv.stream_sync(loader._stream)
    if not keep_bf16_shadow:
        dst.free()
        dst.ptr = q_data.ptr
        dst.dtype = target_dtype
        dst.owns_memory = False
    else:
        if dst.q_data is not None:
            dst.q_data.free()
        if dst.q_scale is not None:
            dst.q_scale.free()
    dst.q_data = q_data
    dst.q_scale = q_scale
    dst.tensor_scale = tensor_scale
    dst.master_dtype = target_dtype
    dst.nvme_path = None
    loader.stats["gpu_quant_ops"] += 1


def store_staged_into_dst(
    loader: WeightLoader, dst: GpuTensor, staged_ptr: int, staged_dtype: str, target_dtype: str
) -> None:
    assert loader._stream is not None
    kernels = loader._get_kernels()
    n = dst.numel

    if target_dtype in _RAW_DTYPES:
        loader._alloc_raw_dst(dst, target_dtype)
        kernels.cast(staged_ptr, staged_dtype, dst.ptr, target_dtype, n, loader._stream)
        return

    if loader._calibrator is not None and len(dst.shape) >= 2:
        loader._alloc_raw_dst(dst, "bf16")
        kernels.cast(staged_ptr, staged_dtype, dst.ptr, "bf16", n, loader._stream)
        loader.drv.stream_sync(loader._stream)
        loader._calibrator.register_deferred_quant(dst.name, target_dtype)
        return

    bf_ptr = staged_ptr
    tmp_bf: GpuTensor | None = None
    if staged_dtype != "bf16":
        tmp_bf = GpuTensor.alloc(dst.shape, "bf16", name="wl_tmp_bf16")
        kernels.cast(staged_ptr, staged_dtype, tmp_bf.ptr, "bf16", n, loader._stream)
        bf_ptr = tmp_bf.ptr
    try:
        loader._quantize_bf16_into_dst(dst, bf_ptr, target_dtype)
    finally:
        if tmp_bf is not None:
            loader.drv.stream_sync(loader._stream)
            tmp_bf.free()


def offload_to_nvme(
    loader: WeightLoader,
    dst_name: str,
    dst: GpuTensor,
    expr: WeightExpr,
    offload_path: str | Path,
    target_dtype: str,
) -> None:
    out_p = Path(offload_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY  # type: ignore[attr-defined]
    out_fd = os.open(str(out_p), flags, 0o644)
    try:
        if expr.kind == "raw" and not expr.ops and expr.dtype == target_dtype:
            expr.payload.stream_base_to_fd(out_fd, 0)
        elif expr.kind == "raw" and not expr.ops and target_dtype in ("bf16", "f32"):
            sl: SafeTensorSlice = expr.payload
            rows = expr.shape[0] if len(expr.shape) >= 1 else 1
            row_elems = numel(expr.shape[1:]) if len(expr.shape) >= 1 else 1
            chunk_rows = max(1, (16 * 1024 * 1024) // max(1, row_elems * sl.elem_bytes))
            out_off = 0
            for r0 in range(0, rows, chunk_rows):
                r1 = min(rows, r0 + chunk_rows)
                sub = sl[r0:r1] if len(expr.shape) >= 1 else sl
                conv = _convert_raw_bytes(sub.read_bytes(), sl.dtype, target_dtype, sub.shape)
                mv = memoryview(conv)
                pos = 0
                while pos < len(mv):
                    w = os.write(out_fd, mv[pos:])
                    if w <= 0:
                        raise OSError("Short write during NVMe offload")
                    pos += w
                evict_page_cache(out_fd, None, out_off, len(conv))
                out_off += len(conv)
        else:
            assert loader._stream is not None
            s_ptr, s_dt, _ = loader._stage_expr_to_gpu(expr, prefer_dtype=target_dtype)
            tmp: GpuTensor | None = None
            if s_dt != target_dtype:
                tmp = GpuTensor.alloc(dst.shape, target_dtype, name="wl_nvme_cast")
                loader._get_kernels().cast(s_ptr, s_dt, tmp.ptr, target_dtype, dst.numel, loader._stream)
                loader.drv.stream_sync(loader._stream)
                src_p, total_b = tmp.ptr, tmp.nbytes
            else:
                loader.drv.stream_sync(loader._stream)
                src_p, total_b = s_ptr, calc_nbytes(dst.shape, target_dtype)
            try:
                out_off = 0
                for chunk in _iter_gpu_chunks(loader.drv, src_p, total_b):
                    os.write(out_fd, chunk)
                    evict_page_cache(out_fd, None, out_off, len(chunk))
                    out_off += len(chunk)
            finally:
                if tmp is not None:
                    tmp.free()
    finally:
        os.close(out_fd)

    dst.free()
    dst.ptr = 0
    dst.dtype = target_dtype
    dst.owns_memory = False
    dst.master_dtype = target_dtype
    dst.nvme_path = str(out_p)
    loader._bind_engram_nvme_path(dst_name, str(out_p))
    loader.stats["nvme_offloads"] += 1
