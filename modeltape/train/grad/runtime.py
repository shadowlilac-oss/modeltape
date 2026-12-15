"""Shared SM121A kernel runtime, static 8-byte stats scratch, and multi-tensor descriptor cache
for `modeltape.train.grad.accum` and `modeltape.train.grad.guard`.
"""

from __future__ import annotations

import ctypes
import math
import struct
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from modeltape.codegen.nvcc_cache import CompiledCubin, compile_csrc_file
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.tensor import GpuTensor

ACCUM_MOD_KEY = "train/grad_accum.cu"
CLIP_MOD_KEY = "train/grad_clip_guard.cu"

DTYPE_CODE = {"bf16": 0, "f32": 1}
DTYPE_BYTES = {"bf16": 2, "f32": 4}
ALIGN_BYTES = 256
CHUNK_ITERS = 8
MAX_PERSISTENT_CTAS = 96

_DESC_STRUCT = struct.Struct("<QQqii")  # 32 bytes: ptr_a, ptr_b, numel, dtype_a, dtype_b
_STATS_STRUCT = struct.Struct("<fI")    # 8 bytes: norm_sq (f32), nf_flags (u32: bit0=NaN, bit1=Inf)
_DESC_CACHE_MAX = 32


def align_up(n: int, align: int = ALIGN_BYTES) -> int:
    return (n + align - 1) & ~(align - 1)


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def extract_grad_tensors(params: Sequence[Any], *, tensors_are_grads: bool = False) -> list[GpuTensor]:
    """Flatten `GpuTensor`s or `ParamGroup`s into a deduplicated list of active gradient `GpuTensor`s."""
    flat: list[GpuTensor] = []
    for item in params:
        if hasattr(item, "params") and hasattr(item, "frozen"):
            if getattr(item, "frozen", False):
                continue
            flat.extend(item.params)
        else:
            flat.append(item)

    grads: list[GpuTensor] = []
    seen: set[int] = set()
    for t in flat:
        g = t if tensors_are_grads else getattr(t, "grad", None)
        if g is None or not g.ptr or g.numel <= 0:
            continue
        if g.ptr in seen:
            continue
        if g.dtype not in DTYPE_CODE:
            raise TypeError(f"Unsupported gradient dtype {g.dtype!r} for {g.name!r} (expected 'bf16' or 'f32')")
        seen.add(g.ptr)
        grads.append(g)
    return grads


def decode_stats_bytes(raw: bytes) -> tuple[float, bool]:
    """Decode the 8-byte GPU `(norm_sq_f32, nf_flags_u32)` buffer into `(grad_norm, is_finite)`."""
    norm_sq, nf_flags = _STATS_STRUCT.unpack(raw)
    if nf_flags & 1:
        return float("nan"), False
    if (nf_flags & 2) or (not math.isfinite(norm_sq)):
        return float("inf"), False
    return math.sqrt(max(0.0, norm_sq)), True


@dataclass
class MultiTensorDesc:
    descs_gpu: GpuTensor
    prefix_gpu: GpuTensor
    num_tensors: int
    total_chunks: int

    def free(self) -> None:
        self.descs_gpu.free()
        self.prefix_gpu.free()


def build_multi_desc(
    a_tensors: Sequence[GpuTensor],
    b_tensors: Sequence[GpuTensor] | None = None,
) -> MultiTensorDesc:
    """Pack device-side `MtTrainTensorDesc[]` + `prefix_chunks[]` once per static pointer signature."""
    n = len(a_tensors)
    desc_buf = bytearray(n * 32)
    prefix: list[int] = [0]
    total_chunks = 0

    for idx, ta in enumerate(a_tensors):
        da = DTYPE_CODE[ta.dtype]
        if b_tensors is not None:
            tb = b_tensors[idx]
            pb = tb.ptr
            db = DTYPE_CODE[tb.dtype]
        else:
            pb = 0
            db = da
        _DESC_STRUCT.pack_into(desc_buf, idx * 32, ta.ptr, pb, ta.numel, da, db)
        vec_w = 8 if (da == 1 and db == 1) else 16
        chunk_elems = CHUNK_ITERS * 256 * vec_w
        chunks = cdiv(ta.numel, chunk_elems) if ta.numel > 0 else 0
        total_chunks += chunks
        prefix.append(total_chunks)

    prefix_bytes = struct.pack(f"<{n + 1}q", *prefix)
    descs_gpu = GpuTensor.alloc((max(1, len(desc_buf)),), "u8", name="mt_train_descs")
    descs_gpu.copy_from_bytes(bytes(desc_buf))
    prefix_gpu = GpuTensor.alloc((n + 1,), "i64", name="mt_train_prefix")
    prefix_gpu.copy_from_bytes(prefix_bytes)
    return MultiTensorDesc(
        descs_gpu=descs_gpu,
        prefix_gpu=prefix_gpu,
        num_tensors=n,
        total_chunks=total_chunks,
    )


class TrainKernelRuntime:
    """Lazily initialized SM121A runtime for `csrc/train/{grad_accum,grad_clip_guard}.cu`."""

    _instance: TrainKernelRuntime | None = None

    def __init__(self, *, strict_spills: bool = True) -> None:
        self.drv = CudaDriver.get()
        self.strict_spills = bool(strict_spills)
        self.stream: ctypes.c_void_p = self.drv.create_stream()
        # Static pre-allocated 8-byte device scratch: [norm_sq (f32), nf_flags (u32)]
        self.stats_gpu: GpuTensor = GpuTensor.alloc((2,), "i32", zero=True, name="mt_train_grad_stats")
        self._cubins: dict[str, CompiledCubin] = {}
        self._desc_cache: OrderedDict[tuple[tuple[int, int, int], ...], MultiTensorDesc] = OrderedDict()

    @classmethod
    def get(cls, *, strict_spills: bool = True) -> TrainKernelRuntime:
        if cls._instance is None:
            cls._instance = cls(strict_spills=strict_spills)
        return cls._instance

    def cubin(self, mod_key: str) -> CompiledCubin:
        c = self._cubins.get(mod_key)
        if c is None:
            c = compile_csrc_file(mod_key, strict_spills=self.strict_spills)
            self._cubins[mod_key] = c
        return c

    def fn(self, mod_key: str, name: str) -> ctypes.c_void_p:
        return self.drv.get_function(mod_key, self.cubin(mod_key).cubin_bytes, name)

    def get_grad_desc(self, grads: Sequence[GpuTensor]) -> MultiTensorDesc:
        key = tuple((g.ptr, g.numel, DTYPE_CODE[g.dtype]) for g in grads)
        cached = self._desc_cache.get(key)
        if cached is not None:
            self._desc_cache.move_to_end(key)
            return cached
        desc = build_multi_desc(grads, None)
        self._desc_cache[key] = desc
        while len(self._desc_cache) > _DESC_CACHE_MAX:
            _, evicted = self._desc_cache.popitem(last=False)
            evicted.free()
        return desc

    def clear_cache(self) -> None:
        while self._desc_cache:
            _, d = self._desc_cache.popitem(last=False)
            d.free()


def clear_grad_cache() -> None:
    """Release cached multi-tensor GPU descriptor tables (useful between independent runs/tests)."""
    inst = TrainKernelRuntime._instance
    if inst is not None:
        inst.clear_cache()
