"""Symmetric streaming WeightExporter writing ModelTape params to sharded `.safetensors` checkpoints."""

from __future__ import annotations

import ctypes
import struct
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from modeltape.ir.graph import nbytes as calc_nbytes, numel
from modeltape.runtime.tensor import GpuTensor
from modeltape.weights.quant.expr import _apply_gpu_ops, _estimate_ops_scratch_bytes
from modeltape.weights.quant.kernels import _WeightQuantKernels
from modeltape.weights.safetensors.codec import (
    MT_TO_ST_DTYPE,
    dtype_bytes,
    normalize_slice_key,
    resolve_reshape,
)
from modeltape.weights.safetensors.writer import ShardedSafeTensorsWriter
from modeltape.weights.quant.staging import (
    _QUANT_DTYPES,
    _GpuStagingBuffer,
    _align256,
    _compute_tensor_scale,
    _iter_file_chunks,
    _iter_gpu_chunks,
)

if TYPE_CHECKING:
    from modeltape.runtime.model import Model


class WeightExporter:
    """Symmetric streaming exporter writing ModelTape params to sharded `.safetensors` + `model.safetensors.index.json`."""

    def __init__(
        self,
        model: Model,
        out_dir: str | Path,
        *,
        max_shard_bytes: int = 5 * 1024 * 1024 * 1024,
        metadata: dict[str, str] | None = None,
        default_dtype: str | None = None,
        staging_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        if model.executor is None:
            raise RuntimeError("Cannot open weight_exporter on a compile_only Model")
        self.model = model
        self.out_dir = Path(out_dir)
        self.max_shard_bytes = int(max_shard_bytes)
        self.metadata = dict(metadata) if metadata else {}
        self.default_dtype = default_dtype.lower() if default_dtype else None
        self.staging_bytes = int(staging_bytes)

        self.drv = model.executor.drv
        self._stream: ctypes.c_void_p | None = None
        self._staging: _GpuStagingBuffer | None = None
        self._kernels: _WeightQuantKernels | None = None
        self._amax_scratch: GpuTensor | None = None
        self._writer: ShardedSafeTensorsWriter | None = None
        self.written_files: list[Path] = []
        self.exported_keys: list[str] = []

    def _get_kernels(self) -> _WeightQuantKernels:
        if self._kernels is None:
            self._kernels = _WeightQuantKernels(
                self.drv,
                strict_spills=True,
                verify_sass=self.model.executor.ctx.verify_sass,  # type: ignore[union-attr]
            )
        return self._kernels

    def _get_staging(self) -> _GpuStagingBuffer:
        assert self._stream is not None
        if self._staging is None:
            self._staging = _GpuStagingBuffer(self.drv, self._stream, initial_bytes=self.staging_bytes)
        return self._staging

    def _get_amax_scratch(self) -> GpuTensor:
        if self._amax_scratch is None:
            self._amax_scratch = GpuTensor.alloc((1,), "i32", name="we_amax_scratch", zero=True)
        return self._amax_scratch

    def __enter__(self) -> WeightExporter:
        self._stream = self.drv.create_stream()
        self._writer = ShardedSafeTensorsWriter(
            self.out_dir, max_shard_bytes=self.max_shard_bytes, metadata=self.metadata
        )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if self._stream is not None:
                self.drv.stream_sync(self._stream)
            if self._writer is not None:
                if exc_type is None:
                    self.written_files = self._writer.finalize()
                else:
                    self._writer.abort()
        finally:
            if self._staging is not None:
                self._staging.free()
                self._staging = None
            if self._amax_scratch is not None:
                self._amax_scratch.free()
                self._amax_scratch = None
            if self._stream is not None:
                try:
                    self.drv.stream_sync(self._stream)
                    self.drv.destroy_stream(self._stream)
                except Exception:
                    pass
                self._stream = None

    def _resolve_param(self, param_or_tensor: str | GpuTensor) -> GpuTensor:
        if isinstance(param_or_tensor, GpuTensor):
            return param_or_tensor
        assert self.model.executor is not None
        t = self.model.executor.params.get(param_or_tensor)
        if t is None:
            raise KeyError(f"Unknown model parameter {param_or_tensor!r}")
        return t

    def save(
        self,
        hf_key: str,
        param_name: str | GpuTensor,
        *,
        dtype: str | None = None,
        slice: Any = None,
        transpose: tuple[int, int] | None = None,
        reshape: tuple[int, ...] | None = None,
    ) -> None:
        assert self._writer is not None and self._stream is not None
        t = self._resolve_param(param_name)
        out_dt = (dtype or self.default_dtype or ("bf16" if t.dtype in _QUANT_DTYPES else t.dtype)).lower()
        st_dt = MT_TO_ST_DTYPE.get(out_dt)
        if st_dt is None:
            raise ValueError(f"Unsupported export dtype {out_dt!r} for {hf_key!r}")

        if t.nvme_path is not None and t.ptr == 0:
            if slice is not None or transpose is not None or out_dt != t.dtype:
                raise ValueError(
                    f"NVMe-offloaded param {t.name!r} only supports direct same-dtype streaming export ({t.dtype})"
                )
            shape = reshape if reshape is not None else t.shape
            nb = calc_nbytes(shape, out_dt)
            self._writer.write_chunks(hf_key, st_dt, shape, nb, _iter_file_chunks(Path(t.nvme_path), nb))
            self.exported_keys.append(hf_key)
            return

        if t.ptr != 0 and t.dtype == out_dt and t.dtype not in _QUANT_DTYPES and slice is None and transpose is None:
            shape = resolve_reshape(t.shape, reshape) if reshape is not None else t.shape
            self._writer.write_chunks(hf_key, st_dt, shape, t.nbytes, _iter_gpu_chunks(self.drv, t.ptr, t.nbytes))
            self.exported_keys.append(hf_key)
            return

        kernels = self._get_kernels()
        staging = self._get_staging()
        ops: list[tuple[Any, ...]] = []
        cur_sh = t.shape
        if slice is not None:
            norm, cur_sh = normalize_slice_key(slice, cur_sh)
            ops.append(("slice", norm))
        if transpose is not None:
            nd = len(cur_sh)
            d0 = transpose[0] + nd if transpose[0] < 0 else transpose[0]
            d1 = transpose[1] + nd if transpose[1] < 0 else transpose[1]
            ops.append(("transpose", d0, d1))
            sl = list(cur_sh)
            sl[d0], sl[d1] = sl[d1], sl[d0]
            cur_sh = tuple(sl)
        if reshape is not None:
            cur_sh = resolve_reshape(cur_sh, reshape)
            ops.append(("reshape", cur_sh))

        ops_t = tuple(ops)
        src_is_packed = t.dtype in _QUANT_DTYPES and t.q_data is not None and t.q_scale is not None
        work_dt = "bf16" if src_is_packed else t.dtype
        work_eb = dtype_bytes(work_dt)
        out_eb = dtype_bytes(out_dt)

        base_bytes = numel(t.shape) * work_eb
        final_bytes = numel(cur_sh) * out_eb
        total_need = (
            _align256(max(16, base_bytes))
            + _estimate_ops_scratch_bytes(t.shape, work_eb, ops_t)
            + (_align256(max(16, final_bytes)) if work_dt != out_dt else 0)
            + 1024
        )
        staging.begin_op(total_need)

        if src_is_packed:
            assert t.q_data is not None and t.q_scale is not None
            base_ptr = staging.alloc(max(16, base_bytes))
            if t.master_dtype == "fp4":
                kernels.dequant_nvfp4_to_bf16(t.q_data.ptr, t.q_scale.ptr, base_ptr, t.numel, t.tensor_scale, self._stream)
            elif t.master_dtype == "mxfp4":
                kernels.dequant_mxfp4_to_bf16(t.q_data.ptr, t.q_scale.ptr, base_ptr, t.numel, 32, self._stream)
            elif t.master_dtype == "fp6":
                kernels.dequant_fp6_e2m3_to_bf16(t.q_data.ptr, t.q_scale.ptr, base_ptr, t.numel, t.tensor_scale, self._stream)
            elif t.master_dtype == "fp8":
                kernels.dequant_mxfp8_to_bf16(t.q_data.ptr, t.q_scale.ptr, base_ptr, t.numel, 16, self._stream)
            elif t.master_dtype == "mxfp8":
                kernels.dequant_mxfp8_to_bf16(t.q_data.ptr, t.q_scale.ptr, base_ptr, t.numel, 32, self._stream)
        else:
            base_ptr = t.ptr

        tr_ptr, tr_sh = _apply_gpu_ops(kernels, self.drv, staging, base_ptr, t.shape, work_eb, ops_t, self._stream)
        if work_dt != out_dt:
            fin_ptr = staging.alloc(max(16, final_bytes))
            kernels.cast(tr_ptr, work_dt, fin_ptr, out_dt, numel(tr_sh), self._stream)
        else:
            fin_ptr = tr_ptr

        self.drv.stream_sync(self._stream)
        self._writer.write_chunks(hf_key, st_dt, tr_sh, final_bytes, _iter_gpu_chunks(self.drv, fin_ptr, final_bytes))
        self.exported_keys.append(hf_key)

    def save_slice(self, hf_key: str, param_name: str | GpuTensor, index: int, *, dtype: str | None = None) -> None:
        self.save(hf_key, param_name, dtype=dtype, slice=index)

    def save_split(
        self, hf_keys: Sequence[str], param_name: str | GpuTensor, *,
        sizes: Sequence[int] | None = None, dim: int = 0, dtype: str | None = None,
    ) -> None:
        t = self._resolve_param(param_name)
        nd = len(t.shape)
        d = dim + nd if dim < 0 else dim
        if not (0 <= d < nd):
            raise IndexError(f"save_split dim={dim} out of range for shape {t.shape}")
        if sizes is None:
            if t.shape[d] % len(hf_keys) != 0:
                raise ValueError(f"Cannot evenly split dim {d} (size={t.shape[d]}) into {len(hf_keys)} keys")
            szs = [t.shape[d] // len(hf_keys)] * len(hf_keys)
        else:
            szs = [int(s) for s in sizes]
            if len(szs) != len(hf_keys) or sum(szs) != t.shape[d]:
                raise ValueError(f"save_split sizes {szs} do not match dim {d} size {t.shape[d]}")
        off = 0
        for k, sz in zip(hf_keys, szs):
            self.save(k, t, dtype=dtype, slice=tuple(slice(off, off + sz) if i == d else slice(None) for i in range(nd)))
            off += sz

    def save_nvfp4(
        self, weight_key: str, block_scale_key: str, param_name: str | GpuTensor, tensor_scale_key: str | None = None
    ) -> None:
        assert self._writer is not None and self._stream is not None
        t = self._resolve_param(param_name)
        if len(t.shape) < 1 or (t.shape[-1] % 16 != 0):
            raise ValueError(f"save_nvfp4 requires last dim % 16 == 0, got shape {t.shape}")
        w_shape = t.shape[:-1] + (t.shape[-1] // 2,)
        s_shape = t.shape[:-1] + (t.shape[-1] // 16,)

        if t.master_dtype == "fp4" and t.q_data is not None and t.q_scale is not None:
            self._writer.write_chunks(weight_key, "U8", w_shape, t.q_data.nbytes, _iter_gpu_chunks(self.drv, t.q_data.ptr, t.q_data.nbytes))
            self._writer.write_chunks(block_scale_key, "U8", s_shape, t.q_scale.nbytes, _iter_gpu_chunks(self.drv, t.q_scale.ptr, t.q_scale.nbytes))
            if tensor_scale_key is not None:
                self._writer.write_bytes(tensor_scale_key, "F32", (), struct.pack("<f", float(t.tensor_scale)))
            self.exported_keys.extend([weight_key, block_scale_key] + ([tensor_scale_key] if tensor_scale_key else []))
            return

        kernels = self._get_kernels()
        staging = self._get_staging()
        n = t.numel
        n_blks = n // 16
        need_cast = t.dtype != "bf16"
        total_need = (_align256(max(16, n * 2)) if need_cast else 0) + _align256(max(16, n_blks * 8)) + _align256(max(16, n_blks)) + 1024
        staging.begin_op(total_need)
        if need_cast:
            bf_ptr = staging.alloc(max(16, n * 2))
            kernels.cast(t.ptr, t.dtype, bf_ptr, "bf16", n, self._stream)
        else:
            bf_ptr = t.ptr
        qd_ptr = staging.alloc(max(16, n_blks * 8))
        qs_ptr = staging.alloc(max(16, n_blks))
        g_amax = kernels.amax_bf16(bf_ptr, self._get_amax_scratch().ptr, n, self._stream)
        ts_val = _compute_tensor_scale(g_amax, "fp4", for_training=False) if tensor_scale_key is not None else 1.0
        kernels.quant_nvfp4_scalesweep(bf_ptr, 0, qd_ptr, qs_ptr, 0, n, t.shape[-1], ts_val, -3, 7, self._stream)
        self.drv.stream_sync(self._stream)

        self._writer.write_chunks(weight_key, "U8", w_shape, n_blks * 8, _iter_gpu_chunks(self.drv, qd_ptr, n_blks * 8))
        self._writer.write_chunks(block_scale_key, "U8", s_shape, n_blks, _iter_gpu_chunks(self.drv, qs_ptr, n_blks))
        if tensor_scale_key is not None:
            self._writer.write_bytes(tensor_scale_key, "F32", (), struct.pack("<f", float(ts_val)))
        self.exported_keys.extend([weight_key, block_scale_key] + ([tensor_scale_key] if tensor_scale_key else []))

    def save_all(self, *, dtype: str | None = None) -> None:
        assert self.model.executor is not None
        for pname, p in self.model.graph.params.items():
            self.save(p.alias or pname, pname, dtype=dtype)


__all__ = [
    "WeightExporter",
    "_iter_file_chunks",
    "_iter_gpu_chunks",
]
