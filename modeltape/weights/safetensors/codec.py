"""Shared safetensors dtype tables, page-cache eviction, slicing/reshape math, and atomic file helpers."""

from __future__ import annotations

import mmap
import os
from pathlib import Path
from typing import Any

from modeltape.ir.graph import DTYPE_BYTES, numel
from modeltape.runtime.tensor import bf16_bytes_to_f32_numpy, f32_to_bf16_bytes

# Complete safetensors dtype registry: ST name -> (normalized mt dtype, elem_bytes)
ST_DTYPE_INFO: dict[str, tuple[str, int]] = {
    "BF16": ("bf16", 2),
    "F16": ("f16", 2),
    "F32": ("f32", 4),
    "F64": ("f64", 8),
    "F8_E4M3": ("fp8_e4m3", 1),
    "F8_E5M2": ("fp8_e5m2", 1),
    "F8_E8M0": ("ue8m0", 1),
    "U8": ("u8", 1),
    "I8": ("i8", 1),
    "I16": ("i16", 2),
    "U16": ("u16", 2),
    "I32": ("i32", 4),
    "U32": ("u32", 4),
    "I64": ("i64", 8),
    "U64": ("u64", 8),
    "BOOL": ("bool", 1),
}

MT_TO_ST_DTYPE: dict[str, str] = {
    "bf16": "BF16",
    "f16": "F16",
    "f32": "F32",
    "f64": "F64",
    "fp8": "F8_E4M3",
    "fp8_e4m3": "F8_E4M3",
    "fp8_e5m2": "F8_E5M2",
    "ue8m0": "F8_E8M0",
    "u8": "U8",
    "i8": "I8",
    "i16": "I16",
    "u16": "U16",
    "i32": "I32",
    "u32": "U32",
    "i64": "I64",
    "u64": "U64",
    "bool": "BOOL",
}

# Backwards-compatible aliases
_ST_TO_MT_DTYPE = {k: v[0] for k, v in ST_DTYPE_INFO.items()}
_MT_TO_ST_DTYPE = dict(MT_TO_ST_DTYPE)


def dtype_bytes(dt: str) -> int:
    if dt in ("fp8_e4m3", "fp8_e5m2", "ue8m0", "i8", "u8", "bool", "fp8"):
        return 1
    if dt in ("bf16", "f16", "i16", "u16"):
        return 2
    if dt in ("f32", "i32", "u32"):
        return 4
    if dt in ("f64", "i64", "u64"):
        return 8
    return int(DTYPE_BYTES.get(dt, 2))


def _get_page_size() -> int:
    try:
        if hasattr(os, "sysconf"):
            return int(os.sysconf("SC_PAGE_SIZE"))
    except Exception:
        pass
    return 4096


_PAGE_SIZE = _get_page_size()


def evict_page_cache(fd: int | None, mm: mmap.mmap | None, offset: int, length: int) -> int:
    """Evict [offset, offset + length) from Linux page cache (GB10 unified memory protection).

    Returns number of page-aligned bytes advised for eviction (0 on non-POSIX/Windows).
    """
    if length <= 0:
        return 0
    pg = _PAGE_SIZE
    aligned_start = (offset // pg) * pg
    end = offset + length
    aligned_len = end - aligned_start
    evicted = 0

    if mm is not None and hasattr(mm, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
        try:
            mm_len = len(mm)
            m_len = min(aligned_len, max(0, mm_len - aligned_start))
            if m_len > 0:
                mm.madvise(mmap.MADV_DONTNEED, aligned_start, m_len)
                evicted = max(evicted, m_len)
        except OSError:
            pass

    if fd is not None and fd >= 0 and hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED"):
        try:
            os.posix_fadvise(fd, aligned_start, aligned_len, os.POSIX_FADV_DONTNEED)
            evicted = max(evicted, aligned_len)
        except OSError:
            pass

    return evicted


def normalize_slice_key(item: Any, shape: tuple[int, ...]) -> tuple[tuple[Any, ...], tuple[int, ...]]:
    """Normalize a Python __getitem__ index against `shape` -> (norm_indices_per_dim, out_shape)."""
    raw = item if isinstance(item, tuple) else (item,)
    n_ell = sum(1 for x in raw if x is Ellipsis)
    if n_ell > 1:
        raise IndexError("Only one Ellipsis (...) is allowed in indexing")
    n_non_none = sum(1 for x in raw if x is not None and x is not Ellipsis)
    if n_non_none > len(shape):
        raise IndexError(f"Too many indices ({n_non_none}) for tensor of shape {shape}")

    expanded: list[Any] = []
    for x in raw:
        if x is Ellipsis:
            expanded.extend([slice(None)] * (len(shape) - n_non_none))
        else:
            expanded.append(x)
    while sum(1 for x in expanded if x is not None) < len(shape):
        expanded.append(slice(None))

    norm: list[Any] = []
    out_shape: list[int] = []
    dim_i = 0
    for x in expanded:
        if x is None:
            norm.append(None)
            out_shape.append(1)
        elif isinstance(x, int):
            sz = shape[dim_i]
            idx = x + sz if x < 0 else x
            if idx < 0 or idx >= sz:
                raise IndexError(f"Index {x} out of bounds for dim {dim_i} with size {sz}")
            norm.append(idx)
            dim_i += 1
        elif isinstance(x, slice):
            sz = shape[dim_i]
            s0, s1, step = x.indices(sz)
            if step <= 0:
                raise ValueError(f"Negative/zero slice step {step} is not supported")
            length = max(0, (s1 - s0 + step - 1) // step)
            norm.append(slice(s0, s1, step))
            out_shape.append(length)
            dim_i += 1
        else:
            raise TypeError(f"Unsupported index element type: {type(x).__name__}")
    return tuple(norm), tuple(out_shape)


def resolve_reshape(old_shape: tuple[int, ...], new_shape: tuple[int, ...]) -> tuple[int, ...]:
    total = numel(old_shape)
    out = list(new_shape)
    neg_idx = -1
    known = 1
    for i, d in enumerate(out):
        di = int(d)
        if di == -1:
            if neg_idx >= 0:
                raise ValueError(f"Only one -1 dimension allowed in reshape({new_shape})")
            neg_idx = i
        elif di < 0:
            raise ValueError(f"Invalid negative dimension {di} in reshape({new_shape})")
        else:
            out[i] = di
            known *= di
    if neg_idx >= 0:
        if known == 0 or total % known != 0:
            raise ValueError(f"Cannot reshape {old_shape} (numel={total}) to {new_shape}")
        out[neg_idx] = total // known
    elif known != total:
        raise ValueError(f"Cannot reshape {old_shape} (numel={total}) to {new_shape} (numel={known})")
    return tuple(out)


def _convert_raw_bytes(raw: bytes, src_dtype: str, dst_dtype: str, shape: tuple[int, ...]) -> bytes:
    if src_dtype == dst_dtype:
        return raw
    import numpy as np  # type: ignore

    if src_dtype == "f32" and dst_dtype == "bf16":
        return f32_to_bf16_bytes(np.frombuffer(raw, dtype=np.float32))
    if src_dtype == "bf16" and dst_dtype == "f32":
        return bf16_bytes_to_f32_numpy(raw, shape).astype(np.float32).tobytes()
    if src_dtype == "f16" and dst_dtype == "bf16":
        return f32_to_bf16_bytes(np.frombuffer(raw, dtype=np.float16).astype(np.float32))
    if src_dtype == "f16" and dst_dtype == "f32":
        return np.frombuffer(raw, dtype=np.float16).astype(np.float32).tobytes()
    raise ValueError(f"Unsupported safetensors dtype conversion {src_dtype} -> {dst_dtype}")


def _fsync_and_replace(tmp_path: Path, dst_path: Path) -> None:
    try:
        with tmp_path.open("rb") as f:
            os.fsync(f.fileno())
    except OSError:
        pass
    os.replace(str(tmp_path), str(dst_path))
