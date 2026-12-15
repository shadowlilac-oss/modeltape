"""Local file streaming chunk readers (Parquet & JSONL/NDJSON/TXT) with page-cache eviction."""

from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from modeltape.data.sources.fadvise import _FadviseTracker
from modeltape.data.sources.source_base import _RawChunk


def _iter_parquet_chunks(
    paths: list[Path],
    *,
    rank: int,
    world_size: int,
    batch_size: int,
    columns: list[str] | None,
    single_text_col: str | None,
    start_rank_idx: int,
    fadvise: _FadviseTracker,
) -> Iterator[_RawChunk]:
    """Stream rank-sharded `_RawChunk`s from local Parquet files with O(1) row-group resume & fadvise."""
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    # Shard across files when len(paths) >= world_size to eliminate duplicate disk reads;
    # otherwise stripe rows deterministically across ranks.
    if world_size > 1 and len(paths) >= world_size:
        my_paths = paths[rank::world_size]
        stripe_rows = False
    else:
        my_paths = paths
        stripe_rows = world_size > 1

    rank_seen = 0
    global_row = 0

    for p in my_paths:
        fd = -1
        try:
            if hasattr(os, "O_RDONLY"):
                fd = os.open(str(p), os.O_RDONLY)
                fadvise.advise_sequential(fd, 0, 0)
        except OSError:
            fd = -1

        try:
            pf = pq.ParquetFile(str(p))
            n_rows_file = pf.metadata.num_rows if pf.metadata is not None else 0

            # O(1) file-level skip on resume
            if not stripe_rows and n_rows_file > 0 and rank_seen + n_rows_file <= start_rank_idx:
                rank_seen += n_rows_file
                continue

            schema = pf.schema_arrow
            schema_names = set(schema.names)
            read_cols = [c for c in columns if c in schema_names] if columns is not None else None
            if read_cols is not None and not read_cols:
                read_cols = None
            fast_text = False
            if (
                single_text_col is not None
                and read_cols is not None
                and len(read_cols) == 1
                and read_cols[0] == single_text_col
            ):
                ft = schema.field(single_text_col).type
                fast_text = bool(pa.types.is_string(ft) or pa.types.is_large_string(ft))

            # Row-group level O(1) skip when not row-striping
            for rg_idx in range(pf.num_row_groups):
                rg_rows = pf.metadata.row_group(rg_idx).num_rows
                if not stripe_rows and rank_seen + rg_rows <= start_rank_idx:
                    rank_seen += rg_rows
                    continue

                for rb in pf.iter_batches(batch_size=batch_size, row_groups=[rg_idx], columns=read_cols):
                    n_rb = rb.num_rows
                    if n_rb == 0:
                        continue
                    if not stripe_rows:
                        if rank_seen + n_rb <= start_rank_idx:
                            rank_seen += n_rb
                            continue
                        drop_n = max(0, start_rank_idx - rank_seen)
                        if fast_text:
                            vals = rb.column(0).to_pylist()
                            if drop_n:
                                vals = vals[drop_n:]
                            chunk_start = rank_seen + drop_n
                            rank_seen += n_rb
                            yield _RawChunk(items=vals, start_rank_idx=chunk_start, is_plain_text_batch=True)
                        else:
                            rows = rb.to_pylist()
                            if drop_n:
                                rows = rows[drop_n:]
                            chunk_start = rank_seen + drop_n
                            rank_seen += n_rb
                            yield _RawChunk(items=rows, start_rank_idx=chunk_start)
                    else:
                        rem = (rank - (global_row % world_size)) % world_size
                        idxs = list(range(rem, n_rb, world_size))
                        global_row += n_rb
                        if not idxs:
                            continue
                        if rank_seen + len(idxs) <= start_rank_idx:
                            rank_seen += len(idxs)
                            continue
                        drop_n = max(0, start_rank_idx - rank_seen)
                        if drop_n:
                            idxs = idxs[drop_n:]
                        chunk_start = rank_seen + drop_n
                        rank_seen += len(idxs) + drop_n
                        if fast_text:
                            col_list = rb.column(0).to_pylist()
                            yield _RawChunk(
                                items=[col_list[i] for i in idxs],
                                start_rank_idx=chunk_start,
                                is_plain_text_batch=True,
                            )
                        else:
                            rows = rb.to_pylist()
                            yield _RawChunk(items=[rows[i] for i in idxs], start_rank_idx=chunk_start)
        finally:
            if fd >= 0:
                try:
                    fsize = os.fstat(fd).st_size
                    fadvise.advise_dontneed(fd, 0, fsize)
                finally:
                    os.close(fd)


def _iter_jsonl_chunks(
    paths: list[Path],
    *,
    rank: int,
    world_size: int,
    batch_size: int,
    start_rank_idx: int,
    fadvise: _FadviseTracker,
    fadvise_window_bytes: int,
) -> Iterator[_RawChunk]:
    """Stream rank-sharded `_RawChunk`s from `.jsonl`/`.ndjson`/`.txt` files with rolling fadvise eviction."""
    if world_size > 1 and len(paths) >= world_size:
        my_paths = paths[rank::world_size]
        stripe_rows = False
    else:
        my_paths = paths
        stripe_rows = world_size > 1

    rank_seen = 0
    global_row = 0
    buf: list[Any] = []
    chunk_start = start_rank_idx
    is_txt_all = all(p.suffix.lower() == ".txt" for p in my_paths)

    for p in my_paths:
        is_txt = p.suffix.lower() == ".txt"
        with open(p, "rb") as fh:
            fd = fh.fileno()
            fadvise.advise_sequential(fd, 0, 0)
            last_evict = 0
            pos_bytes = 0
            for raw_line in fh:
                pos_bytes += len(raw_line)
                if pos_bytes - last_evict >= fadvise_window_bytes:
                    fadvise.advise_dontneed(fd, last_evict, pos_bytes - last_evict)
                    last_evict = pos_bytes
                line = raw_line.strip()
                if not line:
                    continue
                if stripe_rows:
                    take = (global_row % world_size) == rank
                    global_row += 1
                    if not take:
                        continue
                if rank_seen < start_rank_idx:
                    rank_seen += 1
                    continue
                if not buf:
                    chunk_start = rank_seen
                rank_seen += 1
                if is_txt:
                    buf.append(line.decode("utf-8", errors="replace"))
                else:
                    buf.append(json.loads(line))
                if len(buf) >= batch_size:
                    yield _RawChunk(items=buf, start_rank_idx=chunk_start, is_plain_text_batch=is_txt_all)
                    buf = []
            if pos_bytes > last_evict:
                fadvise.advise_dontneed(fd, last_evict, pos_bytes - last_evict)
    if buf:
        yield _RawChunk(items=buf, start_rank_idx=chunk_start, is_plain_text_batch=is_txt_all)
