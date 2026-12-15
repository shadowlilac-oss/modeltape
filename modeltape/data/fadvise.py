"""Linux page-cache hygiene (`POSIX_FADV_DONTNEED` / `MADV_DONTNEED`) and file-path resolution.

Designed for GB10 unified LPDDR5X memory so streaming multi-TB `.parquet`, `.jsonl`, and mmap
`.bin` datasets never starve GPU memory with stale OS page-cache pages.
"""

from __future__ import annotations

import glob
import mmap
import os
import threading
from collections.abc import Sequence
from pathlib import Path


class _FadviseTracker:
    """Tracks Linux POSIX_FADV_DONTNEED / MADV_DONTNEED evictions safely across platforms."""

    __slots__ = ("enabled", "calls", "bytes_evicted", "_lock")

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = bool(enabled)
        self.calls = 0
        self.bytes_evicted = 0
        self._lock = threading.Lock()

    def advise_sequential(self, fd: int, offset: int = 0, length: int = 0) -> bool:
        if not self.enabled or not hasattr(os, "posix_fadvise"):
            return False
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_SEQUENTIAL)
            return True
        except OSError:
            return False

    def advise_dontneed(self, fd: int, offset: int = 0, length: int = 0) -> bool:
        if not self.enabled or not hasattr(os, "posix_fadvise"):
            return False
        if length < 0:
            return False
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
            with self._lock:
                self.calls += 1
                self.bytes_evicted += int(length) if length > 0 else 0
            return True
        except OSError:
            return False

    def madvise_sequential(self, mm: mmap.mmap) -> bool:
        if not self.enabled or not hasattr(mm, "madvise") or not hasattr(mmap, "MADV_SEQUENTIAL"):
            return False
        try:
            mm.madvise(mmap.MADV_SEQUENTIAL)
            return True
        except OSError:
            return False

    def madvise_dontneed(self, mm: mmap.mmap, offset: int, length: int) -> bool:
        if not self.enabled or not hasattr(mm, "madvise") or not hasattr(mmap, "MADV_DONTNEED"):
            return False
        if length <= 0:
            return False
        page = getattr(mmap, "PAGESIZE", 4096)
        aligned_off = (offset // page) * page
        aligned_end = min(len(mm), offset + length)
        aligned_len = ((aligned_end - aligned_off) // page) * page
        if aligned_len <= 0:
            return False
        try:
            mm.madvise(mmap.MADV_DONTNEED, aligned_off, aligned_len)
            with self._lock:
                self.calls += 1
                self.bytes_evicted += aligned_len
            return True
        except OSError:
            return False

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"calls": self.calls, "bytes_evicted": self.bytes_evicted}


def _resolve_file_paths(
    source: str | Path | Sequence[str | Path],
    suffixes: tuple[str, ...],
) -> list[Path] | None:
    """Resolve a single path, glob pattern, directory, or list of matching paths; else None."""
    if isinstance(source, (str, Path)):
        s = str(source)
        if any(ch in s for ch in "*?["):
            matched = sorted(Path(p) for p in glob.glob(s) if Path(p).is_file())
            if matched and all(p.suffix.lower() in suffixes for p in matched):
                return matched
            return None
        p = Path(s)
        if p.is_file() and p.suffix.lower() in suffixes:
            return [p]
        if p.is_dir():
            matched = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in suffixes)
            if matched:
                return matched
        return None
    if isinstance(source, Sequence) and not isinstance(source, (bytes, bytearray)) and len(source) > 0:
        if all(isinstance(x, (str, Path)) for x in source):
            paths = [Path(x) for x in source]
            if all(p.is_file() and p.suffix.lower() in suffixes for p in paths):
                return paths
    return None
