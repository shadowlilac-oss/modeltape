"""Streaming HuggingFace WeightLoader context manager (ScaleSweep + Calibration + Atomic Disk Cache)."""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from modeltape.dist.spec import ShardKind
from modeltape.runtime.tensor import GpuTensor
from modeltape.weights.cache import (
    cache_rank_dir,
    compute_fingerprints,
    try_load_from_cache,
    write_cache_atomic,
)
from modeltape.weights.quant.calib import _CalibStreamer, _normalize_calib_batches
from modeltape.weights.quant.expr import WeightExpr
from modeltape.weights.quant.kernels import _WeightQuantKernels
from modeltape.weights.loader_ops import load_concat_param, load_param, load_slice_param
from modeltape.weights.loader_stage import (
    alloc_raw_dst,
    bind_engram_nvme_path,
    offload_to_nvme,
    quantize_bf16_into_dst,
    stage_expr_to_gpu,
    store_staged_into_dst,
)
from modeltape.weights.safetensors.reader import SafeTensors
from modeltape.weights.safetensors.slice import SafeTensorSlice
from modeltape.weights.quant.specs import _infer_fp8_spec, _infer_mxfp4_spec, _infer_nvfp4_spec
from modeltape.weights.quant.staging import _ALL_TARGET_DTYPES, _GpuStagingBuffer

if TYPE_CHECKING:
    from modeltape.runtime.model import Model


class WeightLoader:
    """Context manager for streaming HF `.safetensors` weights straight into ModelTape GPU params.

    Usage:
        model = Model("./my_model.tape", T=4096, init=False)
        hf = SafeTensors("/path/to/hf_ckpt")
        with model.weight_loader(hf, default_dtype="fp4", quant="auto", calib=calib_toks, cache="/nvme/qcache") as wl:
            if not wl.cached:
                wl.load("w_tok", hf["model.embed_tokens.weight"], dtype="bf16")
                ...
    """

    def __init__(
        self,
        model: Model,
        hf: SafeTensors | str | Path | None = None,
        *,
        default_dtype: str = "bf16",
        quant: str = "auto",
        calib: Any = None,
        for_training: bool = True,
        damp: float = 0.01,
        ignore: Sequence[str] | str = (),
        strict: bool = True,
        check_unused_hf: bool = True,
        cache: str | Path | None = None,
        staging_bytes: int = 64 * 1024 * 1024,
    ) -> None:
        if model.executor is None:
            raise RuntimeError("Cannot open weight_loader on a compile_only Model")
        self.model = model
        self._owns_hf = False
        if isinstance(hf, (str, Path)):
            self.hf: SafeTensors | None = SafeTensors(hf)
            self._owns_hf = True
        else:
            self.hf = hf

        self.default_dtype = default_dtype.lower()
        if self.default_dtype not in _ALL_TARGET_DTYPES:
            raise ValueError(f"Unsupported default_dtype={default_dtype!r} (expected one of {_ALL_TARGET_DTYPES})")

        q_lo = quant.lower()
        if q_lo not in ("auto", "mse", "wmse", "gptq", "rtn"):
            raise ValueError(f"Unsupported quant={quant!r} (expected auto|mse|wmse|gptq|rtn)")
        if q_lo == "auto":
            self.quant_mode = "wmse" if calib is not None else "mse"
        else:
            if q_lo in ("wmse", "gptq") and calib is None:
                raise ValueError(f"quant={q_lo!r} requires `calib=...` calibration data")
            self.quant_mode = q_lo

        self.for_training = bool(for_training)
        self.damp = float(damp)
        self.ignore: tuple[str, ...] = (ignore,) if isinstance(ignore, str) else tuple(ignore)
        self.strict = bool(strict)
        self.check_unused_hf = bool(check_unused_hf)
        self.cache_dir: Path | None = Path(cache) if cache is not None else None
        self.staging_bytes = int(staging_bytes)

        self._calib_batches: list[dict[str, Any]] | None = None
        self._calib_fp: str | None = None
        if calib is not None:
            self._calib_batches, self._calib_fp = _normalize_calib_batches(model, calib)

        self.cached: bool = False
        self.drv = model.executor.drv
        self._stream: ctypes.c_void_p | None = None
        self._staging: _GpuStagingBuffer | None = None
        self._kernels: _WeightQuantKernels | None = None
        self._amax_scratch: GpuTensor | None = None
        self._calibrator: _CalibStreamer | None = None

        self._written_params: set[str] = set()
        self._written_slices: dict[str, set[int]] = {}
        self._slice_dtypes: dict[str, str] = {}

        self.stats: dict[str, int] = {
            "loaded_params": 0,
            "nvfp4_passthrough": 0,
            "mxfp4_passthrough": 0,
            "direct_raw_copies": 0,
            "gpu_dequant_ops": 0,
            "gpu_quant_ops": 0,
            "calib_stages_run": 0,
            "nvme_offloads": 0,
            "skipped_chunks": 0,
            "skipped_experts": 0,
            "cache_hit": 0,
            "cache_written": 0,
            "staging_peak_bytes": 0,
            "staging_allocs": 0,
        }

    def _get_kernels(self) -> _WeightQuantKernels:
        if self._kernels is None:
            self._kernels = _WeightQuantKernels(
                self.drv,
                strict_spills=True,
                verify_sass=self.model.executor.ctx.verify_sass,  # type: ignore[union-attr]
            )
        return self._kernels

    def _get_amax_scratch(self) -> GpuTensor:
        if self._amax_scratch is None:
            self._amax_scratch = GpuTensor.alloc((1,), "i32", name="wl_amax_scratch", zero=True)
        return self._amax_scratch

    def _ensure_staging(self) -> _GpuStagingBuffer:
        assert self._stream is not None
        if self._staging is None:
            self._staging = _GpuStagingBuffer(self.drv, self._stream, initial_bytes=self.staging_bytes)
        return self._staging

    def _is_param_complete(self, pname: str) -> bool:
        p = self.model.graph.params[pname]
        if not p.requires_grad:
            return True
        if pname in self._written_params:
            return True
        if pname in self._written_slices:
            return len(self._written_slices[pname]) == p.local_shape[0]
        return False

    def _cache_rank_dir(self) -> Path | None:
        return cache_rank_dir(self)

    def _compute_fingerprints(self) -> dict[str, str | None]:
        return compute_fingerprints(self)

    def _try_load_from_cache(self) -> bool:
        return try_load_from_cache(self)

    def _write_cache_atomic(self) -> None:
        write_cache_atomic(self)

    def __enter__(self) -> WeightLoader:
        self._stream = self.drv.create_stream()
        if not self._try_load_from_cache():
            self._staging = _GpuStagingBuffer(self.drv, self._stream, initial_bytes=self.staging_bytes)
            if self._calib_batches is not None:
                self._calibrator = _CalibStreamer(self, self._calib_batches)
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        try:
            if exc_type is None and self._calibrator is not None:
                self._calibrator.flush_remaining()
                self._calibrator = None

            if self._stream is not None:
                self.drv.stream_sync(self._stream)
            if self._staging is not None:
                self.stats["staging_peak_bytes"] = self._staging.peak_bytes
                self.stats["staging_allocs"] = self._staging.num_allocs
                self._staging.free()
                self._staging = None
            if self._amax_scratch is not None:
                self._amax_scratch.free()
                self._amax_scratch = None

            if exc_type is None:
                assert self.model.executor is not None
                self.model.executor.init_unallocated_buffers()
                self.model.executor.refresh_param_views()
                self.model.executor.invalidate_cudagraph()
                self._validate_on_exit()
                if self.cache_dir is not None and not self.cached:
                    self._write_cache_atomic()
        finally:
            if self._calibrator is not None:
                self._calibrator.close()
                self._calibrator = None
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
            if self.hf is not None:
                self.hf.evict_all()
                if self._owns_hf:
                    self.hf.close()

    def _validate_on_exit(self) -> None:
        if self.strict:
            missing_params: list[str] = []
            for pname, p in self.model.graph.params.items():
                if not p.requires_grad or pname in self._written_params:
                    continue
                if pname in self._written_slices:
                    expected = set(range(p.local_shape[0]))
                    missed = sorted(expected - self._written_slices[pname])
                    if missed:
                        raise ValueError(
                            f"Incomplete slice load for parameter {pname!r}: "
                            f"missing {len(missed)}/{p.local_shape[0]} local slices {missed[:10]}"
                        )
                else:
                    missing_params.append(pname)
            if missing_params:
                raise ValueError(
                    f"WeightLoader strict check failed: {len(missing_params)} model parameters "
                    f"were not loaded: {missing_params[:10]}"
                )

        if self.check_unused_hf and (self.hf is not None) and (not self.cached):
            unused = self.hf.unconsumed_keys(ignore=self.ignore)
            if unused:
                raise ValueError(
                    f"WeightLoader check_unused_hf failed: {len(unused)} HuggingFace keys "
                    f"were not consumed: {unused[:10]}"
                )

    def _resolve_slice(self, key_or_slice: str | SafeTensorSlice) -> SafeTensorSlice:
        if isinstance(key_or_slice, SafeTensorSlice):
            return key_or_slice
        if isinstance(key_or_slice, str):
            if self.hf is None:
                raise ValueError(f"Cannot resolve string key {key_or_slice!r} without `hf=SafeTensors(...)`")
            return self.hf[key_or_slice]
        raise TypeError(f"Expected SafeTensorSlice or str key, got {type(key_or_slice).__name__}")

    def _resolve_expr(self, src: Any) -> WeightExpr:
        if isinstance(src, WeightExpr):
            return src
        if isinstance(src, SafeTensorSlice):
            return WeightExpr("raw", src, src.shape, src.base_shape, src.dtype, src.ops)
        if isinstance(src, str):
            sl = self._resolve_slice(src)
            return WeightExpr("raw", sl, sl.shape, sl.base_shape, sl.dtype, sl.ops)
        if isinstance(src, GpuTensor):
            return WeightExpr("gpu", src, src.shape, src.shape, src.dtype, ())
        if hasattr(src, "__array__"):
            import numpy as np  # type: ignore

            arr = np.ascontiguousarray(src)
            dt_map = {
                np.dtype("float32"): "f32",
                np.dtype("float16"): "f16",
                np.dtype("int32"): "i32",
                np.dtype("int64"): "i64",
                np.dtype("uint8"): "u8",
            }
            dt = dt_map.get(arr.dtype, "f32")
            if arr.dtype not in dt_map:
                arr = arr.astype(np.float32)
            return WeightExpr("numpy", arr, tuple(arr.shape), tuple(arr.shape), dt, ())
        raise TypeError(f"Unsupported weight source type: {type(src).__name__}")

    def fp8(
        self, weight_key: str | SafeTensorSlice, scale_inv_key: str | SafeTensorSlice, *, block: int | tuple[int, int] = 128
    ) -> WeightExpr:
        w_sl = self._resolve_slice(weight_key)
        s_sl = self._resolve_slice(scale_inv_key)
        spec = _infer_fp8_spec(w_sl, s_sl, block)
        return WeightExpr("fp8", spec, w_sl.shape, w_sl.shape, "bf16", ())

    def nvfp4(
        self,
        weight_key: str | SafeTensorSlice,
        block_scale_key: str | SafeTensorSlice,
        tensor_scale_key: str | SafeTensorSlice | float | None = None,
    ) -> WeightExpr:
        w_sl = self._resolve_slice(weight_key)
        s_sl = self._resolve_slice(block_scale_key)
        ts: SafeTensorSlice | float | None = None
        if isinstance(tensor_scale_key, (int, float)):
            ts = float(tensor_scale_key)
        elif tensor_scale_key is not None:
            ts = self._resolve_slice(tensor_scale_key)
        spec = _infer_nvfp4_spec(w_sl, s_sl, ts)
        return WeightExpr("nvfp4", spec, spec.logical_shape, spec.logical_shape, "bf16", ())

    def mxfp4(self, weight_key: str | SafeTensorSlice, scale_key: str | SafeTensorSlice) -> WeightExpr:
        w_sl = self._resolve_slice(weight_key)
        s_sl = self._resolve_slice(scale_key)
        spec = _infer_mxfp4_spec(w_sl, s_sl)
        return WeightExpr("mxfp4", spec, spec.logical_shape, spec.logical_shape, "bf16", ())

    def _target_dtype(self, dst_name: str, explicit_dtype: str | None) -> str:
        if explicit_dtype is not None:
            dt = explicit_dtype.lower()
            if dt not in _ALL_TARGET_DTYPES:
                raise ValueError(f"Unsupported target dtype={explicit_dtype!r} for {dst_name!r}")
            return dt
        p = self.model.graph.params[dst_name]
        return self.default_dtype if p.dtype == "bf16" else p.dtype

    def _alloc_raw_dst(self, dst: GpuTensor, target_dtype: str) -> None:
        alloc_raw_dst(self, dst, target_dtype)

    def _bind_engram_nvme_path(self, dst_name: str, nvme_path: str) -> None:
        bind_engram_nvme_path(self, dst_name, nvme_path)

    def _stage_expr_to_gpu(self, expr: WeightExpr, *, prefer_dtype: str = "bf16") -> tuple[int, str, tuple[int, ...]]:
        return stage_expr_to_gpu(self, expr, prefer_dtype=prefer_dtype)

    def _quantize_bf16_into_dst(
        self, dst: GpuTensor, bf_ptr: int, target_dtype: str, *,
        col_w_gpu: GpuTensor | None = None, gram_gpu: GpuTensor | None = None, keep_bf16_shadow: bool = False,
    ) -> None:
        quantize_bf16_into_dst(
            self, dst, bf_ptr, target_dtype,
            col_w_gpu=col_w_gpu, gram_gpu=gram_gpu, keep_bf16_shadow=keep_bf16_shadow,
        )

    def _finalize_deferred_param(
        self, pname: str, target_dtype: str, *,
        col_w_gpu: GpuTensor | None, gram_gpu: GpuTensor | None, keep_bf16_shadow: bool,
    ) -> None:
        assert self.model.executor is not None
        dst = self.model.executor.params[pname]
        self._quantize_bf16_into_dst(
            dst, dst.ptr, target_dtype,
            col_w_gpu=col_w_gpu, gram_gpu=gram_gpu, keep_bf16_shadow=keep_bf16_shadow,
        )

    def _store_staged_into_dst(
        self, dst: GpuTensor, staged_ptr: int, staged_dtype: str, target_dtype: str
    ) -> None:
        store_staged_into_dst(self, dst, staged_ptr, staged_dtype, target_dtype)

    def _offload_to_nvme(
        self, dst_name: str, dst: GpuTensor, expr: WeightExpr, offload_path: str | Path, target_dtype: str
    ) -> None:
        offload_to_nvme(self, dst_name, dst, expr, offload_path, target_dtype)

    def load(
        self, dst_name: str, src: Any, *, dtype: str | None = None, offload: str | Path | None = None
    ) -> None:
        load_param(self, dst_name, src, dtype=dtype, offload=offload)

    def load_concat(
        self, dst_name: str, srcs: Sequence[Any], *, dim: int = 0, dtype: str | None = None
    ) -> None:
        load_concat_param(self, dst_name, srcs, dim=dim, dtype=dtype)

    def local_experts(self, dst_name: str) -> range:
        if dst_name not in self.model.graph.params:
            raise KeyError(f"Unknown model parameter {dst_name!r}")
        p = self.model.graph.params[dst_name]
        if p.shard.kind in (ShardKind.EXPERT_SHARDED, ShardKind.SHARDED) and p.shard.dim == 0 and p.shard.world_size > 1:
            lo, hi = p.shard.slice_bounds(p.shape)
            return range(lo, hi)
        return range(0, p.shape[0])

    def load_slice(
        self, dst_name: str, index: int, src: Any, *, dtype: str | None = None
    ) -> None:
        load_slice_param(self, dst_name, index, src, dtype=dtype)
