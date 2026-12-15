"""Zero-copy mmap streaming dataset for pre-tokenized `.bin` files (`uint16`/`uint32`/`int32`).

Supports:
- Explicit `.idx` int64 cumulative document-offset index files (O(1) seek on resume).
- Fixed-window contiguous token slicing when `eos_token_id=None` (O(1) file/window seek).
- EOS-delimited document extraction via vectorized `np.flatnonzero` over mmap chunks.
- Periodic `POSIX_FADV_DONTNEED` / `MADV_DONTNEED` eviction to bound GB10 page cache.
"""

from __future__ import annotations

import mmap
import os
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np

from modeltape.data.sources.fadvise import _FadviseTracker, _resolve_file_paths

_BIN_DTYPE_MAP: dict[str, np.dtype] = {
    "uint16": np.dtype("<u2"),
    "u16": np.dtype("<u2"),
    "uint32": np.dtype("<u4"),
    "u32": np.dtype("<u4"),
    "int32": np.dtype("<i4"),
    "i32": np.dtype("<i4"),
}


class PreTokenizedBinDataset:
    """Zero-copy mmap streaming reader for pre-tokenized `.bin` token files (`uint16`/`uint32`/`int32`).

    Features:
    - Uses `mmap` + `POSIX_FADV_SEQUENTIAL` + periodic `MADV_DONTNEED` / `POSIX_FADV_DONTNEED` so
      GB10 unified LPDDR5X page cache stays bounded even over multi-TB corpora.
    - Supports EOS-delimited document splitting (vectorized `np.flatnonzero`), optional `.idx`
      int64/uint64 cumulative document-offset index files, or contiguous `seq_len` window slicing.
    - Deterministic `(rank, world_size)` sharding and O(1) resumable byte/token cursor.
    """

    def __init__(
        self,
        paths: str | Path | Sequence[str | Path],
        *,
        dtype: str = "uint16",
        eos_token_id: int | None = None,
        window_size: int | None = None,
        doc_offsets_path: str | Path | None = None,
        chunk_tokens: int = 524_288,
        fadvise_dontneed: bool = True,
        fadvise_window_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        dt_key = dtype.lower()
        if dt_key not in _BIN_DTYPE_MAP:
            raise ValueError(f"Unsupported bin dtype {dtype!r}; expected one of {sorted(_BIN_DTYPE_MAP)}")
        self.np_dtype: np.dtype = _BIN_DTYPE_MAP[dt_key]
        self.itemsize: int = int(self.np_dtype.itemsize)
        self.dtype_name = dt_key

        resolved = _resolve_file_paths(paths, (".bin",))
        if not resolved:
            raise FileNotFoundError(f"No .bin files found for {paths!r}")
        self.paths: list[Path] = resolved
        self.eos_token_id = int(eos_token_id) if eos_token_id is not None else None
        self.window_size = int(window_size) if window_size is not None else None
        self.doc_offsets_path = Path(doc_offsets_path) if doc_offsets_path is not None else None
        self.chunk_tokens = max(1024, int(chunk_tokens))
        self.fadvise_window_bytes = max(4096, int(fadvise_window_bytes))
        self.fadvise = _FadviseTracker(enabled=fadvise_dontneed)

        self._file_tokens: list[int] = [p.stat().st_size // self.itemsize for p in self.paths]
        self.total_tokens: int = sum(self._file_tokens)

    def _iter_indexed_docs(
        self,
        tracker: _FadviseTracker,
        *,
        rank: int,
        world_size: int,
        start_rank_doc_idx: int,
    ) -> Iterator[np.ndarray]:
        assert self.doc_offsets_path is not None
        offsets = np.fromfile(self.doc_offsets_path, dtype=np.int64)
        if offsets.size < 2:
            return
        num_docs = int(offsets.size - 1)
        fd = os.open(str(self.paths[0]), os.O_RDONLY)
        try:
            fsize = os.fstat(fd).st_size
            if fsize == 0:
                return
            tracker.advise_sequential(fd, 0, fsize)
            mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
            tracker.madvise_sequential(mm)
            try:
                last_evict = 0
                arr: np.ndarray | None = None
                end_r = (num_docs - rank + world_size - 1) // world_size
                for r_idx in range(start_rank_doc_idx, end_r):
                    g_idx = rank + r_idx * world_size
                    if g_idx >= num_docs:
                        break
                    s_tok = int(offsets[g_idx])
                    e_tok = int(offsets[g_idx + 1])
                    if e_tok <= s_tok:
                        continue
                    arr = np.frombuffer(mm, dtype=self.np_dtype, count=e_tok - s_tok, offset=s_tok * self.itemsize)
                    out_doc = arr.astype(np.int32, copy=True)
                    arr = None
                    yield out_doc
                    cur_byte = e_tok * self.itemsize
                    if cur_byte - last_evict >= self.fadvise_window_bytes:
                        evict_len = cur_byte - last_evict
                        tracker.madvise_dontneed(mm, last_evict, evict_len)
                        tracker.advise_dontneed(fd, last_evict, evict_len)
                        last_evict = cur_byte
                if fsize > last_evict:
                    tracker.madvise_dontneed(mm, last_evict, fsize - last_evict)
                    tracker.advise_dontneed(fd, last_evict, fsize - last_evict)
            finally:
                arr = None
                mm.close()
        finally:
            os.close(fd)

    def _iter_windowed_docs(
        self,
        tracker: _FadviseTracker,
        *,
        rank: int,
        world_size: int,
        win: int,
        start_rank_doc_idx: int,
    ) -> Iterator[np.ndarray]:
        rank_doc_seen = 0
        global_win_idx = 0
        for path, n_toks in zip(self.paths, self._file_tokens):
            n_wins = (n_toks + win - 1) // win
            if n_wins == 0:
                continue
            first_local = (rank - (global_win_idx % world_size)) % world_size
            if first_local >= n_wins:
                global_win_idx += n_wins
                continue
            rank_wins_in_file = 1 + (n_wins - 1 - first_local) // world_size
            if rank_doc_seen + rank_wins_in_file <= start_rank_doc_idx:
                rank_doc_seen += rank_wins_in_file
                global_win_idx += n_wins
                continue

            skip_here = max(0, start_rank_doc_idx - rank_doc_seen)
            fd = os.open(str(path), os.O_RDONLY)
            try:
                fsize = os.fstat(fd).st_size
                if fsize == 0:
                    global_win_idx += n_wins
                    continue
                tracker.advise_sequential(fd, 0, fsize)
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                tracker.madvise_sequential(mm)
                try:
                    last_evict = 0
                    arr: np.ndarray | None = None
                    for k in range(skip_here, rank_wins_in_file):
                        local_w = first_local + k * world_size
                        s_tok = local_w * win
                        cnt = min(win, n_toks - s_tok)
                        arr = np.frombuffer(mm, dtype=self.np_dtype, count=cnt, offset=s_tok * self.itemsize)
                        out_doc = arr.astype(np.int32, copy=True)
                        arr = None
                        yield out_doc
                        cur_byte = (s_tok + cnt) * self.itemsize
                        if cur_byte - last_evict >= self.fadvise_window_bytes:
                            evict_len = cur_byte - last_evict
                            tracker.madvise_dontneed(mm, last_evict, evict_len)
                            tracker.advise_dontneed(fd, last_evict, evict_len)
                            last_evict = cur_byte
                    if fsize > last_evict:
                        tracker.madvise_dontneed(mm, last_evict, fsize - last_evict)
                        tracker.advise_dontneed(fd, last_evict, fsize - last_evict)
                finally:
                    arr = None
                    mm.close()
            finally:
                os.close(fd)
            rank_doc_seen += rank_wins_in_file
            global_win_idx += n_wins

    def _iter_eos_docs(
        self,
        tracker: _FadviseTracker,
        *,
        rank: int,
        world_size: int,
        start_rank_doc_idx: int,
    ) -> Iterator[np.ndarray]:
        eos = self.eos_token_id
        global_doc_idx = 0
        rank_doc_seen = 0
        for path, n_toks in zip(self.paths, self._file_tokens):
            if n_toks == 0:
                continue
            fd = os.open(str(path), os.O_RDONLY)
            try:
                fsize = os.fstat(fd).st_size
                if fsize == 0:
                    continue
                tracker.advise_sequential(fd, 0, fsize)
                mm = mmap.mmap(fd, 0, access=mmap.ACCESS_READ)
                tracker.madvise_sequential(mm)
                try:
                    carry: np.ndarray | None = None
                    chunk: np.ndarray | None = None
                    last_evict = 0
                    pos_tok = 0
                    while pos_tok < n_toks:
                        cnt = min(self.chunk_tokens, n_toks - pos_tok)
                        chunk = np.frombuffer(mm, dtype=self.np_dtype, count=cnt, offset=pos_tok * self.itemsize)
                        # Single vectorized cast per chunk -> zero-copy int32 doc views & immediate mmap release
                        chunk_i32 = chunk.astype(np.int32, copy=True)
                        chunk = None
                        eos_indices = np.flatnonzero(chunk_i32 == eos)

                        prev = 0
                        for end_i in (eos_indices + 1).tolist():
                            part = chunk_i32[prev:end_i]
                            if carry is not None:
                                if global_doc_idx % world_size == rank:
                                    if rank_doc_seen >= start_rank_doc_idx:
                                        doc_arr = np.empty(carry.shape[0] + part.shape[0], dtype=np.int32)
                                        doc_arr[: carry.shape[0]] = carry
                                        doc_arr[carry.shape[0] :] = part
                                        yield doc_arr
                                    rank_doc_seen += 1
                                carry = None
                            else:
                                if global_doc_idx % world_size == rank:
                                    if rank_doc_seen >= start_rank_doc_idx:
                                        yield part
                                    rank_doc_seen += 1
                            global_doc_idx += 1
                            prev = end_i

                        if prev < cnt:
                            tail = chunk_i32[prev:]
                            carry = tail if carry is None else np.concatenate((carry, tail))

                        pos_tok += cnt
                        cur_byte = pos_tok * self.itemsize
                        if cur_byte - last_evict >= self.fadvise_window_bytes:
                            evict_len = cur_byte - last_evict
                            tracker.madvise_dontneed(mm, last_evict, evict_len)
                            tracker.advise_dontneed(fd, last_evict, evict_len)
                            last_evict = cur_byte

                    if carry is not None and carry.shape[0] > 0:
                        if global_doc_idx % world_size == rank:
                            if rank_doc_seen >= start_rank_doc_idx:
                                yield carry
                            rank_doc_seen += 1
                        global_doc_idx += 1

                    if fsize > last_evict:
                        tracker.madvise_dontneed(mm, last_evict, fsize - last_evict)
                        tracker.advise_dontneed(fd, last_evict, fsize - last_evict)
                finally:
                    chunk = None
                    mm.close()
            finally:
                os.close(fd)

    def iter_docs(
        self,
        *,
        rank: int = 0,
        world_size: int = 1,
        default_window_size: int = 4096,
        start_rank_doc_idx: int = 0,
        fadvise_tracker: _FadviseTracker | None = None,
    ) -> Iterator[np.ndarray]:
        """Yield `int32` 1D token arrays belonging to `(rank, world_size)` starting at `start_rank_doc_idx`."""
        tracker = fadvise_tracker or self.fadvise
        if self.doc_offsets_path is not None and len(self.paths) == 1:
            yield from self._iter_indexed_docs(
                tracker, rank=rank, world_size=world_size, start_rank_doc_idx=start_rank_doc_idx
            )
            return
        if self.eos_token_id is None:
            win = self.window_size or default_window_size
            yield from self._iter_windowed_docs(
                tracker, rank=rank, world_size=world_size, win=win, start_rank_doc_idx=start_rank_doc_idx
            )
            return
        yield from self._iter_eos_docs(
            tracker, rank=rank, world_size=world_size, start_rank_doc_idx=start_rank_doc_idx
        )
