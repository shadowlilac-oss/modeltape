"""HuggingFace `datasets.Dataset` (map-style) and `datasets.IterableDataset` streaming adapters."""

from __future__ import annotations

import copy
from collections.abc import Iterator
from typing import Any

import numpy as np

from modeltape.data.sources.source_base import _RawChunk


def _is_hf_iterable_dataset(obj: Any) -> bool:
    cls = type(obj)
    return cls.__name__ == "IterableDataset" and cls.__module__.startswith("datasets")


def _is_hf_map_dataset(obj: Any) -> bool:
    cls = type(obj)
    return cls.__name__ == "Dataset" and cls.__module__.startswith("datasets")


def _iter_hf_map_chunks(
    ds: Any,
    *,
    rank: int,
    world_size: int,
    batch_size: int,
    text_column: str,
    use_fast_text: bool,
    shuffle: bool,
    seed: int,
    epoch: int,
    start_rank_idx: int,
) -> Iterator[_RawChunk]:
    """Stream rank-sharded `_RawChunk`s from a map-style HF `datasets.Dataset` with Arrow zero-overhead slicing."""
    n = len(ds)
    if n == 0:
        return
    if shuffle:
        rng = np.random.default_rng(seed + epoch * 1_000_003)
        perm = rng.permutation(n)
        my_indices: np.ndarray | None = perm[rank::world_size]
    else:
        my_indices = None

    total_rank = (
        int(my_indices.shape[0])
        if my_indices is not None
        else ((n - rank + world_size - 1) // world_size if rank < n else 0)
    )
    if start_rank_idx >= total_rank:
        return

    col_names = set(getattr(ds, "column_names", ()))
    sft_or_tok_cols = {"prompt", "completion", "prompt_ids", "completion_ids", "input_ids", "loss_mask", "tokens"}
    arrow_table = getattr(ds, "_data", None)
    fast_col = bool(use_fast_text and (text_column in col_names) and not (col_names & sft_or_tok_cols))
    if fast_col and arrow_table is not None:
        try:
            import pyarrow as pa  # type: ignore

            ft = arrow_table.schema.field(text_column).type
            fast_col = bool(pa.types.is_string(ft) or pa.types.is_large_string(ft))
        except Exception:
            pass

    for off in range(start_rank_idx, total_rank, batch_size):
        end = min(total_rank, off + batch_size)
        if my_indices is not None:
            idx_list = my_indices[off:end].tolist()
            if fast_col and arrow_table is not None:
                vals = arrow_table.column(text_column).take(idx_list).to_pylist()
                yield _RawChunk(items=vals, start_rank_idx=off, is_plain_text_batch=True)
            else:
                sub = ds.select(idx_list)
                if fast_col:
                    yield _RawChunk(items=list(sub[text_column]), start_rank_idx=off, is_plain_text_batch=True)
                else:
                    yield _RawChunk(items=sub.to_list(), start_rank_idx=off)
        elif world_size == 1:
            # Contiguous Arrow slice — zero index gather
            if fast_col and arrow_table is not None:
                vals = arrow_table.column(text_column).slice(off, end - off).to_pylist()
                yield _RawChunk(items=vals, start_rank_idx=off, is_plain_text_batch=True)
            else:
                batch_dict = ds[off:end]
                if fast_col:
                    yield _RawChunk(items=list(batch_dict[text_column]), start_rank_idx=off, is_plain_text_batch=True)
                else:
                    keys = list(batch_dict.keys())
                    rows = [{k: batch_dict[k][i] for k in keys} for i in range(end - off)]
                    yield _RawChunk(items=rows, start_rank_idx=off)
        else:
            idx_list = list(range(rank + off * world_size, rank + end * world_size, world_size))
            if fast_col and arrow_table is not None:
                vals = arrow_table.column(text_column).take(idx_list).to_pylist()
                yield _RawChunk(items=vals, start_rank_idx=off, is_plain_text_batch=True)
            else:
                sub = ds.select(idx_list)
                if fast_col:
                    yield _RawChunk(items=list(sub[text_column]), start_rank_idx=off, is_plain_text_batch=True)
                else:
                    yield _RawChunk(items=sub.to_list(), start_rank_idx=off)


def _iter_hf_iterable_chunks(
    ds: Any,
    *,
    rank: int,
    world_size: int,
    batch_size: int,
    epoch: int,
    start_rank_idx: int,
    chunk_start_idx: int,
    chunk_source_state: Any,
) -> Iterator[_RawChunk]:
    """Stream rank-sharded `_RawChunk`s from a streaming HF `IterableDataset` with native state_dict resume."""
    work_ds = ds
    manual_stride = False
    if world_size > 1:
        try:
            from datasets.distributed import split_dataset_by_node  # type: ignore

            work_ds = split_dataset_by_node(work_ds, rank=rank, world_size=world_size)
        except Exception:
            manual_stride = True

    if hasattr(work_ds, "set_epoch"):
        try:
            work_ds.set_epoch(epoch)
        except Exception:
            pass

    has_native_state = hasattr(work_ds, "state_dict") and hasattr(work_ds, "load_state_dict")
    restored_native = False
    if has_native_state and chunk_source_state is not None:
        try:
            work_ds.load_state_dict(chunk_source_state)
            restored_native = True
        except Exception:
            restored_native = False

    skip_needed = (start_rank_idx - chunk_start_idx) if restored_native else start_rank_idx
    rank_seen = chunk_start_idx if restored_native else 0
    global_seen = 0

    it = iter(work_ds)
    while skip_needed > 0:
        try:
            _ = next(it)
        except StopIteration:
            return
        if manual_stride:
            if (global_seen % world_size) == rank:
                rank_seen += 1
                skip_needed -= 1
            global_seen += 1
        else:
            rank_seen += 1
            skip_needed -= 1

    while True:
        snap_state = copy.deepcopy(work_ds.state_dict()) if (has_native_state and not manual_stride) else None
        c_start = rank_seen
        buf: list[Any] = []
        while len(buf) < batch_size:
            try:
                item = next(it)
            except StopIteration:
                break
            if manual_stride:
                take = (global_seen % world_size) == rank
                global_seen += 1
                if not take:
                    continue
            buf.append(item)
            rank_seen += 1
        if not buf:
            break
        yield _RawChunk(items=buf, start_rank_idx=c_start, source_state=snap_state)
        if len(buf) < batch_size:
            break
