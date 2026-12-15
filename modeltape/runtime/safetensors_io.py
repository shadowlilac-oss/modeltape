"""Thin re-export shim for safetensors I/O (implementation lives in `modeltape.weights`)."""

from __future__ import annotations

from modeltape.weights.safetensors.reader import (
    SafeTensors,
    SafeTensorSlice,
    _ShardHandle,
    _TensorMeta,
    load_safetensors,
)
from modeltape.weights.safetensors.codec import (
    MT_TO_ST_DTYPE,
    ST_DTYPE_INFO,
    _MT_TO_ST_DTYPE,
    _ST_TO_MT_DTYPE,
    _convert_raw_bytes,
    dtype_bytes,
    evict_page_cache,
    normalize_slice_key,
    resolve_reshape,
)
from modeltape.weights.safetensors.writer import ShardedSafeTensorsWriter, _PendingShard, save_safetensors

__all__ = [
    "MT_TO_ST_DTYPE", "ST_DTYPE_INFO", "SafeTensorSlice", "SafeTensors", "ShardedSafeTensorsWriter",
    "_MT_TO_ST_DTYPE", "_PendingShard", "_ST_TO_MT_DTYPE", "_ShardHandle", "_TensorMeta",
    "_convert_raw_bytes", "dtype_bytes", "evict_page_cache", "load_safetensors",
    "normalize_slice_key", "resolve_reshape", "save_safetensors",
]
