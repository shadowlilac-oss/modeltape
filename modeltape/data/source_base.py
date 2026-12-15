"""Shared chunk container, generic Python iterable source, and deterministic streaming shuffle."""

from __future__ import annotations

import random
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class _RawChunk:
    """Ordered chunk of rank-sharded raw examples with boundary checkpoint metadata."""

    items: list[Any]
    start_rank_idx: int
    source_state: Any = None
    is_plain_text_batch: bool = False
    is_pretokenized_batch: bool = False


def _iter_generic_chunks(
    source: Any,
    *,
    rank: int,
    world_size: int,
    batch_size: int,
    shuffle: bool,
    seed: int,
    epoch: int,
    start_rank_idx: int,
) -> Iterator[_RawChunk]:
    """Yield rank-sharded `_RawChunk`s from a Python sequence, factory callable, or arbitrary iterable."""
    obj = source() if callable(source) and not isinstance(source, Sequence) else source

    if isinstance(obj, Sequence) and not isinstance(obj, (str, bytes, bytearray)):
        n = len(obj)
        if n == 0:
            return
        if shuffle:
            rng = random.Random(seed + epoch * 1_000_003)
            indices = list(range(n))
            rng.shuffle(indices)
            my_idx: Sequence[int] = indices[rank::world_size]
        else:
            my_idx = range(rank, n, world_size)
        total_rank = len(my_idx)
        for off in range(start_rank_idx, total_rank, batch_size):
            end = min(total_rank, off + batch_size)
            items = [obj[my_idx[i]] for i in range(off, end)]
            yield _RawChunk(items=items, start_rank_idx=off)
        return

    # Arbitrary Python iterable / generator
    it = iter(obj)
    global_i = 0
    rank_seen = 0
    buf: list[Any] = []
    chunk_start = start_rank_idx
    for item in it:
        if world_size > 1:
            take = (global_i % world_size) == rank
            global_i += 1
            if not take:
                continue
        if rank_seen < start_rank_idx:
            rank_seen += 1
            continue
        if not buf:
            chunk_start = rank_seen
        buf.append(item)
        rank_seen += 1
        if len(buf) >= batch_size:
            yield _RawChunk(items=buf, start_rank_idx=chunk_start)
            buf = []
    if buf:
        yield _RawChunk(items=buf, start_rank_idx=chunk_start)


def _apply_streaming_reservoir_shuffle(
    chunks: Iterator[_RawChunk],
    *,
    buffer_size: int,
    seed: int,
    epoch: int,
    rank: int,
    batch_size: int,
    start_rank_idx: int,
) -> Iterator[_RawChunk]:
    """Deterministic streaming reservoir shuffle (re-indexes rank_docs after shuffle)."""
    rng = random.Random(seed + epoch * 1_000_003 + rank * 7919)
    reservoir: list[Any] = []
    out_idx = 0
    out_buf: list[Any] = []
    chunk_start = start_rank_idx

    def _emit_one(val: Any) -> _RawChunk | None:
        nonlocal out_idx, out_buf, chunk_start
        if out_idx < start_rank_idx:
            out_idx += 1
            return None
        if not out_buf:
            chunk_start = out_idx
        out_buf.append(val)
        out_idx += 1
        if len(out_buf) >= batch_size:
            c = _RawChunk(items=out_buf, start_rank_idx=chunk_start)
            out_buf = []
            return c
        return None

    for chunk in chunks:
        for item in chunk.items:
            if len(reservoir) < buffer_size:
                reservoir.append(item)
            else:
                j = rng.randrange(buffer_size)
                picked = reservoir[j]
                reservoir[j] = item
                emitted = _emit_one(picked)
                if emitted is not None:
                    yield emitted

    rng.shuffle(reservoir)
    for item in reservoir:
        emitted = _emit_one(item)
        if emitted is not None:
            yield emitted
    if out_buf:
        yield _RawChunk(items=out_buf, start_rank_idx=chunk_start)
