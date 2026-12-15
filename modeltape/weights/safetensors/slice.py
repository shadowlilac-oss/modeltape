"""Lazy shard handles and byte-seekable SafeTensorSlice views with GB10 page-cache eviction."""

from __future__ import annotations

import mmap
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from modeltape.ir.graph import numel
from modeltape.weights.safetensors.codec import (
    evict_page_cache,
    normalize_slice_key,
    resolve_reshape,
)

if TYPE_CHECKING:
    from modeltape.weights.safetensors.reader import SafeTensors


@dataclass(frozen=True)
class _TensorMeta:
    key: str
    shard_idx: int
    file_path: Path
    raw_dtype: str
    dtype: str
    elem_bytes: int
    shape: tuple[int, ...]
    data_offset: int
    nbytes: int


@dataclass
class _ShardHandle:
    path: Path
    file_size: int
    mtime_ns: int
    header_sha256: str
    data_base: int
    file_obj: Any = None
    fd: int = -1
    mm: mmap.mmap | None = None

    def ensure_mapped(self) -> tuple[int, mmap.mmap]:
        if self.mm is not None:
            return self.fd, self.mm
        f = self.path.open("rb")
        fd = f.fileno()
        mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
        self.file_obj = f
        self.fd = fd
        self.mm = mm
        return fd, mm

    def evict(self, offset: int = 0, length: int | None = None) -> int:
        if self.mm is None and self.fd < 0:
            return 0
        ln = self.file_size if length is None else length
        return evict_page_cache(self.fd, self.mm, offset, ln)

    def close(self) -> None:
        if self.mm is not None:
            try:
                self.evict(0, self.file_size)
            except Exception:
                pass
            try:
                self.mm.close()
            except Exception:
                pass
            self.mm = None
        if self.file_obj is not None:
            try:
                self.file_obj.close()
            except Exception:
                pass
            self.file_obj = None
            self.fd = -1


class SafeTensorSlice:
    """Lazy handle to a safetensors tensor (or byte-seeked slice / deferred GPU transform chain).

    Supports zero-read dim-0 byte-seek slicing (`sl[a:b]`, `sl[idx]`), `.reshape(...)`,
    `.transpose(...)`, `.squeeze(...)`, `.unsqueeze(...)`, and chunked zero-copy H2D streaming
    with GB10 unified-memory page-cache eviction (`POSIX_FADV_DONTNEED` / `MADV_DONTNEED`).
    """

    def __init__(
        self,
        parent: SafeTensors,
        key: str,
        shard_idx: int,
        file_path: Path,
        dtype: str,
        raw_dtype: str,
        elem_bytes: int,
        shape: tuple[int, ...],
        base_shape: tuple[int, ...],
        data_offset: int,
        nbytes: int,
        ops: tuple[tuple[Any, ...], ...] = (),
    ) -> None:
        self.parent = parent
        self.key = key
        self.shard_idx = shard_idx
        self.file_path = file_path
        self.dtype = dtype
        self.raw_dtype = raw_dtype
        self.elem_bytes = elem_bytes
        self.shape = tuple(shape)
        self.base_shape = tuple(base_shape)
        self.data_offset = int(data_offset)
        self.nbytes = int(nbytes)
        self.ops = tuple(ops)

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        return numel(self.shape)

    @property
    def has_gpu_ops(self) -> bool:
        return bool(self.ops)

    @property
    def T(self) -> SafeTensorSlice:
        if len(self.shape) < 2:
            return self
        return self.transpose(-2, -1)

    def _clone(
        self,
        *,
        shape: tuple[int, ...] | None = None,
        base_shape: tuple[int, ...] | None = None,
        data_offset: int | None = None,
        nbytes: int | None = None,
        ops: tuple[tuple[Any, ...], ...] | None = None,
    ) -> SafeTensorSlice:
        return SafeTensorSlice(
            parent=self.parent,
            key=self.key,
            shard_idx=self.shard_idx,
            file_path=self.file_path,
            dtype=self.dtype,
            raw_dtype=self.raw_dtype,
            elem_bytes=self.elem_bytes,
            shape=self.shape if shape is None else shape,
            base_shape=self.base_shape if base_shape is None else base_shape,
            data_offset=self.data_offset if data_offset is None else data_offset,
            nbytes=self.nbytes if nbytes is None else nbytes,
            ops=self.ops if ops is None else ops,
        )

    def __getitem__(self, item: Any) -> SafeTensorSlice:
        norm, out_shape = normalize_slice_key(item, self.shape)
        if not self.ops and len(self.base_shape) >= 1 and all(x is not None for x in norm):
            rest_full = all(
                isinstance(x, slice) and x.start == 0 and x.stop == self.base_shape[i] and x.step == 1
                for i, x in enumerate(norm[1:], start=1)
            )
            if rest_full:
                d0 = norm[0]
                row_elems = numel(self.base_shape[1:])
                row_bytes = row_elems * self.elem_bytes
                if isinstance(d0, int):
                    new_off = self.data_offset + d0 * row_bytes
                    new_sh = self.base_shape[1:]
                    return self._clone(
                        shape=new_sh,
                        base_shape=new_sh,
                        data_offset=new_off,
                        nbytes=row_bytes,
                    )
                if isinstance(d0, slice) and d0.step == 1:
                    new_off = self.data_offset + d0.start * row_bytes
                    rows = max(0, d0.stop - d0.start)
                    new_sh = (rows,) + self.base_shape[1:]
                    return self._clone(
                        shape=new_sh,
                        base_shape=new_sh,
                        data_offset=new_off,
                        nbytes=rows * row_bytes,
                    )
        return self._clone(shape=out_shape, ops=self.ops + (("slice", norm),))

    def slice_dim(self, dim: int, start: int, stop: int) -> SafeTensorSlice:
        nd = len(self.shape)
        d = dim + nd if dim < 0 else dim
        if d < 0 or d >= nd:
            raise IndexError(f"slice_dim({dim}) out of range for shape {self.shape}")
        idx = tuple(slice(start, stop) if i == d else slice(None) for i in range(nd))
        return self[idx]

    def reshape(self, *shape: Any) -> SafeTensorSlice:
        sh = shape[0] if (len(shape) == 1 and isinstance(shape[0], (tuple, list))) else shape
        new_sh = resolve_reshape(self.shape, tuple(int(x) for x in sh))
        if not self.ops:
            return self._clone(shape=new_sh, base_shape=new_sh)
        return self._clone(shape=new_sh, ops=self.ops + (("reshape", new_sh),))

    def view(self, *shape: Any) -> SafeTensorSlice:
        return self.reshape(*shape)

    def transpose(self, dim0: int = 0, dim1: int = 1) -> SafeTensorSlice:
        nd = len(self.shape)
        d0 = dim0 + nd if dim0 < 0 else dim0
        d1 = dim1 + nd if dim1 < 0 else dim1
        if not (0 <= d0 < nd and 0 <= d1 < nd):
            raise IndexError(f"transpose({dim0}, {dim1}) out of range for shape {self.shape}")
        if d0 == d1:
            return self
        out_sh = list(self.shape)
        out_sh[d0], out_sh[d1] = out_sh[d1], out_sh[d0]
        return self._clone(shape=tuple(out_sh), ops=self.ops + (("transpose", d0, d1),))

    def squeeze(self, dim: int | None = None) -> SafeTensorSlice:
        if dim is None:
            new_sh = tuple(d for d in self.shape if d != 1)
        else:
            nd = len(self.shape)
            d = dim + nd if dim < 0 else dim
            if not (0 <= d < nd):
                raise IndexError(f"squeeze({dim}) out of range for shape {self.shape}")
            if self.shape[d] != 1:
                return self
            new_sh = self.shape[:d] + self.shape[d + 1 :]
        if not self.ops:
            return self._clone(shape=new_sh, base_shape=new_sh)
        return self._clone(shape=new_sh, ops=self.ops + (("reshape", new_sh),))

    def unsqueeze(self, dim: int) -> SafeTensorSlice:
        nd = len(self.shape)
        d = dim + nd + 1 if dim < 0 else dim
        if not (0 <= d <= nd):
            raise IndexError(f"unsqueeze({dim}) out of range for shape {self.shape}")
        new_sh = self.shape[:d] + (1,) + self.shape[d:]
        if not self.ops:
            return self._clone(shape=new_sh, base_shape=new_sh)
        return self._clone(shape=new_sh, ops=self.ops + (("reshape", new_sh),))

    def read_base_bytes(self, *, evict: bool = True, mark_consumed: bool = True) -> bytes:
        """Read the raw contiguous on-disk slice [data_offset, data_offset + nbytes) and evict page cache."""
        if mark_consumed:
            self.parent.mark_consumed(self.key)
        if self.nbytes == 0:
            return b""
        shard = self.parent._shards[self.shard_idx]
        fd, mm = shard.ensure_mapped()
        raw = bytes(mm[self.data_offset : self.data_offset + self.nbytes])
        self.parent.bytes_read += self.nbytes
        if evict:
            ev = evict_page_cache(fd, mm, self.data_offset, self.nbytes)
            self.parent.evicted_bytes += ev
            self.parent.evict_calls += 1
        return raw

    def read_bytes(self, *, evict: bool = True, mark_consumed: bool = True) -> bytes:
        """Read bytes (applying any deferred CPU slice/transpose/reshape ops if present)."""
        raw = self.read_base_bytes(evict=evict, mark_consumed=mark_consumed)
        if not self.ops:
            return raw
        import numpy as np  # type: ignore

        arr = np.frombuffer(raw, dtype=np.uint8).reshape(self.base_shape + (self.elem_bytes,))
        for op in self.ops:
            kind = op[0]
            if kind == "slice":
                norm = op[1]
                arr = arr[norm + (slice(None),)]
            elif kind == "reshape":
                arr = np.ascontiguousarray(arr).reshape(op[1] + (self.elem_bytes,))
            elif kind == "transpose":
                d0, d1 = op[1], op[2]
                axes = list(range(arr.ndim))
                axes[d0], axes[d1] = axes[d1], axes[d0]
                arr = np.transpose(arr, axes)
        return np.ascontiguousarray(arr).tobytes()

    def read_slice_dim0(self, start: int, stop: int, *, evict: bool = True, mark_consumed: bool = True) -> bytes:
        """Byte-seek partial row read [start, stop) along dim 0 without reading other rows."""
        return self[start:stop].read_bytes(evict=evict, mark_consumed=mark_consumed)

    def read_scalar_f32(self, *, evict: bool = True, mark_consumed: bool = True) -> float:
        """Read a scalar F32/BF16/F16 tensor as a Python float."""
        if self.numel != 1:
            raise ValueError(f"Expected scalar tensor for {self.key!r}, got shape {self.shape}")
        raw = self.read_bytes(evict=evict, mark_consumed=mark_consumed)
        if self.dtype == "f32":
            return float(struct.unpack("<f", raw)[0])
        if self.dtype == "bf16":
            u16 = struct.unpack("<H", raw)[0]
            return float(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
        if self.dtype == "f16":
            import numpy as np  # type: ignore

            return float(np.frombuffer(raw, dtype=np.float16)[0])
        raise ValueError(f"Cannot read scalar float from dtype {self.dtype!r} ({self.key!r})")

    def stream_base_to_gpu(
        self,
        dst_ptr: int,
        drv: Any,
        *,
        chunk_bytes: int = 32 * 1024 * 1024,
        evict: bool = True,
        mark_consumed: bool = True,
    ) -> int:
        """Stream the contiguous on-disk slice straight from lazy mmap -> GPU pointer in bounded chunks,
        evicting OS page cache after every chunk so GB10 unified RAM is never hoarded.
        """
        if mark_consumed:
            self.parent.mark_consumed(self.key)
        total = self.nbytes
        if total == 0:
            return 0
        shard = self.parent._shards[self.shard_idx]
        fd, mm = shard.ensure_mapped()

        try:
            import numpy as np  # type: ignore

            has_np = True
        except ImportError:
            has_np = False

        done = 0
        while done < total:
            n = min(chunk_bytes, total - done)
            off = self.data_offset + done
            if has_np:
                view = np.frombuffer(mm, dtype=np.uint8, count=n, offset=off)
                drv.memcpy_h2d_ptr(dst_ptr + done, int(view.ctypes.data), n)
                del view
            else:
                drv.memcpy_h2d(dst_ptr + done, mm[off : off + n])
            if evict:
                ev = evict_page_cache(fd, mm, off, n)
                self.parent.evicted_bytes += ev
                self.parent.evict_calls += 1
            done += n

        self.parent.bytes_read += total
        return total

    def stream_base_to_fd(
        self,
        out_fd: int,
        out_offset: int = 0,
        *,
        chunk_bytes: int = 16 * 1024 * 1024,
        evict: bool = True,
        mark_consumed: bool = True,
    ) -> int:
        """Stream raw bytes directly from lazy mmap -> output file descriptor (0 GPU RAM, bounded page cache)."""
        if mark_consumed:
            self.parent.mark_consumed(self.key)
        total = self.nbytes
        if total == 0:
            return 0
        shard = self.parent._shards[self.shard_idx]
        fd, mm = shard.ensure_mapped()

        done = 0
        while done < total:
            n = min(chunk_bytes, total - done)
            off = self.data_offset + done
            chunk = mm[off : off + n]
            written = 0
            while written < n:
                if hasattr(os, "pwrite"):
                    w = os.pwrite(out_fd, chunk[written:], out_offset + done + written)
                else:
                    os.lseek(out_fd, out_offset + done + written, os.SEEK_SET)
                    w = os.write(out_fd, chunk[written:])
                if w <= 0:
                    raise OSError("Short write during stream_base_to_fd")
                written += w
            if evict:
                ev = evict_page_cache(fd, mm, off, n)
                self.parent.evicted_bytes += ev
                self.parent.evict_calls += 1
                evict_page_cache(out_fd, None, out_offset + done, n)
            done += n

        self.parent.bytes_read += total
        return total

    def __repr__(self) -> str:
        op_s = f", ops={len(self.ops)}" if self.ops else ""
        return f"SafeTensorSlice({self.key!r}, shape={self.shape}, dtype={self.raw_dtype!r}, offset={self.data_offset}{op_s})"
