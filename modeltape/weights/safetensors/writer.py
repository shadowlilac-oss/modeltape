"""Streaming sharded `.safetensors` writer with bounded host RAM and atomic finalization."""

from __future__ import annotations

import json
import os
import shutil
import struct
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modeltape.runtime.tensor import GpuTensor
from modeltape.weights.safetensors.codec import (
    MT_TO_ST_DTYPE,
    ST_DTYPE_INFO,
    _fsync_and_replace,
    evict_page_cache,
)


@dataclass
class _PendingShard:
    idx: int
    body_path: Path
    entries: dict[str, dict[str, Any]]
    body_bytes: int


class ShardedSafeTensorsWriter:
    """Streams tensors straight into temporary shard body files (<= 16 MB host RAM),
    then prepends exact 8B-aligned JSON headers and emits model.safetensors.index.json.
    """

    def __init__(
        self,
        out_path: str | Path,
        *,
        max_shard_bytes: int = 5 * 1024 * 1024 * 1024,
        metadata: dict[str, str] | None = None,
    ) -> None:
        self.out_path = Path(out_path)
        self.single_file = self.out_path.suffix == ".safetensors"
        self.out_dir = self.out_path.parent if self.single_file else self.out_path
        self.max_shard_bytes = max(1, int(max_shard_bytes))
        self.metadata = dict(metadata) if metadata else {}

        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._shards: list[_PendingShard] = []
        self._cur_fd: int = -1
        self._cur_shard: _PendingShard | None = None
        self._dirty_bytes: int = 0
        self._evict_mark: int = 0
        self._written_keys: set[str] = set()
        self.total_bytes: int = 0
        self.written_files: list[Path] = []
        self._finalized = False

    @staticmethod
    def _flush_and_evict(fd: int, start: int, length: int) -> None:
        if fd < 0 or length <= 0:
            return
        try:
            if hasattr(os, "fdatasync"):
                os.fdatasync(fd)
            else:
                os.fsync(fd)
        except OSError:
            pass
        evict_page_cache(fd, None, start, length)

    def _open_new_shard(self) -> None:
        self._close_current_fd()
        idx = len(self._shards) + 1
        body_path = self.out_dir / f".mt_tmp_shard_{os.getpid()}_{idx:05d}.body"
        flags = os.O_RDWR | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY  # type: ignore[attr-defined]
        self._cur_fd = os.open(str(body_path), flags, 0o644)
        self._cur_shard = _PendingShard(idx=idx, body_path=body_path, entries={}, body_bytes=0)
        self._dirty_bytes = 0
        self._evict_mark = 0
        self._shards.append(self._cur_shard)

    def _close_current_fd(self) -> None:
        if self._cur_fd >= 0:
            try:
                if self._cur_shard is not None and self._cur_shard.body_bytes > 0:
                    self._flush_and_evict(self._cur_fd, 0, self._cur_shard.body_bytes)
                os.close(self._cur_fd)
            except Exception:
                pass
            self._cur_fd = -1
            self._dirty_bytes = 0
            self._evict_mark = 0

    def _ensure_shard_for(self, nbytes: int) -> _PendingShard:
        if self._cur_shard is None:
            self._open_new_shard()
        elif (
            not self.single_file
            and self._cur_shard.body_bytes > 0
            and (self._cur_shard.body_bytes + nbytes) > self.max_shard_bytes
        ):
            self._open_new_shard()
        assert self._cur_shard is not None
        return self._cur_shard

    def write_chunks(
        self,
        key: str,
        st_dtype: str,
        shape: tuple[int, ...],
        nbytes: int,
        chunks: Iterable[bytes | bytearray | memoryview],
    ) -> None:
        if key in self._written_keys:
            raise ValueError(f"Duplicate safetensors export key {key!r}")
        if st_dtype not in ST_DTYPE_INFO:
            raise ValueError(f"Unsupported safetensors dtype {st_dtype!r} for {key!r}")

        shard = self._ensure_shard_for(nbytes)
        start = shard.body_bytes
        written_total = 0
        for chunk in chunks:
            if not chunk:
                continue
            mv = memoryview(chunk)
            pos = 0
            while pos < len(mv):
                w = os.write(self._cur_fd, mv[pos:])
                if w <= 0:
                    raise OSError("Short write in ShardedSafeTensorsWriter")
                pos += w
            written_total += len(mv)
            self._dirty_bytes += len(mv)
            if self._dirty_bytes >= 256 * 1024 * 1024:
                cur_end = start + written_total
                self._flush_and_evict(self._cur_fd, self._evict_mark, cur_end - self._evict_mark)
                self._evict_mark = cur_end
                self._dirty_bytes = 0
        if written_total != nbytes:
            raise ValueError(f"Export byte count mismatch for {key!r}: wrote {written_total}, expected {nbytes}")
        if written_total > 0:
            evict_page_cache(self._cur_fd, None, start, written_total)

        end = start + written_total
        shard.entries[key] = {
            "dtype": st_dtype,
            "shape": [int(d) for d in shape],
            "data_offsets": [start, end],
        }
        shard.body_bytes = end
        self.total_bytes += written_total
        self._written_keys.add(key)

    def write_bytes(self, key: str, st_dtype: str, shape: tuple[int, ...], raw: bytes) -> None:
        self.write_chunks(key, st_dtype, shape, len(raw), (raw,))

    def finalize(self) -> list[Path]:
        if self._finalized:
            return list(self.written_files)
        self._close_current_fd()

        n_shards = len(self._shards)
        weight_map: dict[str, str] = {}
        out_files: list[Path] = []

        for sh in self._shards:
            if self.single_file:
                final_path = self.out_path
            else:
                fname = f"model-{sh.idx:05d}-of-{n_shards:05d}.safetensors"
                final_path = self.out_dir / fname

            hdr: dict[str, Any] = {}
            if self.metadata:
                hdr["__metadata__"] = self.metadata
            for k in sorted(sh.entries.keys()):
                hdr[k] = sh.entries[k]
                weight_map[k] = final_path.name

            hdr_bytes = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
            pad = (8 - (len(hdr_bytes) % 8)) % 8
            hdr_bytes += b" " * pad

            tmp_final = final_path.with_suffix(".safetensors.tmp")
            with tmp_final.open("wb") as out_f:
                out_f.write(struct.pack("<Q", len(hdr_bytes)))
                out_f.write(hdr_bytes)
                out_f.flush()
                with sh.body_path.open("rb") as in_f:
                    if hasattr(os, "sendfile") and sh.body_bytes > 0:
                        in_fd = in_f.fileno()
                        out_fd = out_f.fileno()
                        sent = 0
                        dirty_out = 0
                        evict_out = 0
                        while sent < sh.body_bytes:
                            step = min(16 * 1024 * 1024, sh.body_bytes - sent)
                            n = os.sendfile(out_fd, in_fd, sent, step)
                            if n <= 0:
                                break
                            evict_page_cache(in_fd, None, sent, n)
                            sent += n
                            dirty_out += n
                            if dirty_out >= 256 * 1024 * 1024:
                                cur_off = 8 + len(hdr_bytes) + sent
                                self._flush_and_evict(out_fd, evict_out, cur_off - evict_out)
                                evict_out = cur_off
                                dirty_out = 0
                        if sent < sh.body_bytes:
                            in_f.seek(sent)
                            shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)
                    else:
                        shutil.copyfileobj(in_f, out_f, length=16 * 1024 * 1024)
                out_f.flush()
                self._flush_and_evict(out_f.fileno(), 0, 8 + len(hdr_bytes) + sh.body_bytes)

            os.replace(str(tmp_final), str(final_path))
            try:
                sh.body_path.unlink(missing_ok=True)
            except OSError:
                pass
            out_files.append(final_path)

        if not self.single_file and n_shards > 0:
            index_obj = {
                "metadata": {"total_size": self.total_bytes, **self.metadata},
                "weight_map": {k: weight_map[k] for k in sorted(weight_map.keys())},
            }
            idx_path = self.out_dir / "model.safetensors.index.json"
            tmp_idx = self.out_dir / ".model.safetensors.index.json.tmp"
            tmp_idx.write_text(json.dumps(index_obj, indent=2), encoding="utf-8")
            os.replace(str(tmp_idx), str(idx_path))

        self.written_files = out_files
        self._finalized = True
        return out_files

    def abort(self) -> None:
        self._close_current_fd()
        for sh in self._shards:
            try:
                sh.body_path.unlink(missing_ok=True)
            except OSError:
                pass
        self._shards.clear()
        self._finalized = True


def save_safetensors(path: str | Path, tensors: dict[str, GpuTensor], metadata: dict[str, str] | None = None) -> None:
    """Write GPU tensors directly to a standard HuggingFace-compatible .safetensors file (zero PyTorch)."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata

    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name]
        st_dt = MT_TO_ST_DTYPE.get(t.dtype)
        if st_dt is None:
            raise ValueError(f"Unsupported safetensors save dtype '{t.dtype}' for '{name}'")
        raw = t.to_bytes()
        end = offset + len(raw)
        header[name] = {"dtype": st_dt, "shape": list(t.shape), "data_offsets": [offset, end]}
        blobs.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)


__all__ = [
    "ShardedSafeTensorsWriter",
    "_PendingShard",
    "_fsync_and_replace",
    "save_safetensors",
]
