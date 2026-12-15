"""Reusable GPU bump-allocator staging buffer, geometry/stride/ScaleSweep helpers, and chunk iterators."""

from __future__ import annotations

import ctypes
import struct
from collections.abc import Iterator
from pathlib import Path

from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.weights.safetensors_utils import evict_page_cache

_QUANT_DTYPES = ("fp4", "mxfp4", "fp6", "fp8", "mxfp8")
_RAW_DTYPES = ("bf16", "f32", "f16", "i32", "i64", "u8")
_ALL_TARGET_DTYPES = _RAW_DTYPES + _QUANT_DTYPES
_CACHE_FORMAT_VERSION = 2


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align256(n: int) -> int:
    return (n + 255) & ~255


def _contiguous_strides(shape: tuple[int, ...]) -> tuple[int, ...]:
    if not shape:
        return ()
    strides = [1] * len(shape)
    acc = 1
    for i in range(len(shape) - 1, -1, -1):
        strides[i] = acc
        acc *= shape[i]
    return tuple(strides)


def _fold_to_4d(
    shape: tuple[int, ...], strides: tuple[int, ...]
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    dims = [int(d) for d in shape]
    strs = [int(s) for s in strides]
    f_dims: list[int] = []
    f_strs: list[int] = []
    for d, s in zip(dims, strs):
        if d != 1:
            f_dims.append(d)
            f_strs.append(s)
    if not f_dims:
        return (1, 1, 1, 1), (0, 0, 0, 0)
    m_dims: list[int] = [f_dims[0]]
    m_strs: list[int] = [f_strs[0]]
    for d, s in zip(f_dims[1:], f_strs[1:]):
        if m_strs[-1] == s * d:
            m_dims[-1] *= d
            m_strs[-1] = s
        else:
            m_dims.append(d)
            m_strs.append(s)
    if len(m_dims) > 4:
        raise ValueError(f"Non-contiguous strided copy requires rank <= 4 after folding, got {len(m_dims)} ({shape})")
    while len(m_dims) < 4:
        m_dims.insert(0, 1)
        m_strs.insert(0, 0)
    return (m_dims[0], m_dims[1], m_dims[2], m_dims[3]), (m_strs[0], m_strs[1], m_strs[2], m_strs[3])


def _sweep_bounds(target_dtype: str, quant_mode: str) -> tuple[int, int]:
    if quant_mode == "rtn":
        return (0, 0)
    weighted = quant_mode in ("wmse", "gptq")
    if target_dtype == "fp4":
        return (-8, 7) if weighted else (-3, 7)
    if target_dtype == "mxfp4":
        return (-2, 0) if weighted else (-1, 0)
    if target_dtype == "fp6":
        return (-4, 2) if weighted else (-2, 2)
    if target_dtype in ("fp8", "mxfp8"):
        return (-1, 0)
    return (0, 0)


def _compute_tensor_scale(g_amax: float, target_dtype: str, for_training: bool) -> float:
    if target_dtype == "fp4":
        denom = (6.0 * 128.0) if for_training else (3.5 * 448.0)
        val = max(g_amax / denom, 1e-12)
        return float(struct.unpack("<f", struct.pack("<f", val))[0])
    if target_dtype == "fp6":
        denom = (7.5 * 128.0) if for_training else (5.5 * 448.0)
        val = max(g_amax / denom, 1e-12)
        return float(struct.unpack("<f", struct.pack("<f", val))[0])
    return 1.0


def _iter_gpu_chunks(drv: CudaDriver, ptr: int, nbytes: int, chunk_bytes: int = 16 * 1024 * 1024) -> Iterator[bytes]:
    if nbytes <= 0:
        return
    drv.ctx_sync()
    off = 0
    while off < nbytes:
        n = min(chunk_bytes, nbytes - off)
        yield drv.memcpy_d2h(ptr + off, n)
        off += n


def _iter_file_chunks(path: Path, nbytes: int, chunk_bytes: int = 16 * 1024 * 1024) -> Iterator[bytes]:
    with path.open("rb") as f:
        fd = f.fileno()
        rem = nbytes
        off = 0
        while rem > 0:
            n = min(chunk_bytes, rem)
            data = f.read(n)
            if not data:
                raise EOFError(f"Unexpected EOF reading NVMe offload file {path} at offset {off}")
            evict_page_cache(fd, None, off, len(data))
            yield data
            off += len(data)
            rem -= len(data)


class _GpuStagingBuffer:
    """Single reusable GPU bump allocator that grows only when a larger tensor is staged."""

    def __init__(self, drv: CudaDriver, stream: ctypes.c_void_p, initial_bytes: int = 64 * 1024 * 1024) -> None:
        self.drv = drv
        self.stream = stream
        self.capacity = _align256(max(4096, int(initial_bytes)))
        self.ptr = drv.alloc(self.capacity)
        self.offset = 0
        self.peak_bytes = self.capacity
        self.num_allocs = 1

    def begin_op(self, total_need: int) -> None:
        self.drv.stream_sync(self.stream)
        need = _align256(max(256, total_need))
        if need > self.capacity:
            if self.ptr:
                self.drv.free(self.ptr)
                self.ptr = 0
            self.capacity = need
            self.ptr = self.drv.alloc(self.capacity)
            self.peak_bytes = max(self.peak_bytes, self.capacity)
            self.num_allocs += 1
        self.offset = 0

    def alloc(self, nbytes: int) -> int:
        sz = _align256(max(16, int(nbytes)))
        if self.offset + sz > self.capacity:
            raise RuntimeError(f"Staging buffer overflow: requested {self.offset + sz}B > capacity {self.capacity}B")
        addr = self.ptr + self.offset
        self.offset += sz
        return addr

    def free(self) -> None:
        if self.ptr:
            self.drv.stream_sync(self.stream)
            self.drv.free(self.ptr)
            self.ptr = 0
            self.capacity = 0
            self.offset = 0
