"""Unified dataset source classification and sharded streaming chunk dispatch."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

from modeltape.data.sources.bin_dataset import PreTokenizedBinDataset
from modeltape.data.sources.fadvise import _FadviseTracker, _resolve_file_paths
from modeltape.data.sources.file_sources import _iter_jsonl_chunks, _iter_parquet_chunks
from modeltape.data.sources.hf_sources import (
    _is_hf_iterable_dataset,
    _is_hf_map_dataset,
    _iter_hf_iterable_chunks,
    _iter_hf_map_chunks,
)
from modeltape.data.sources.source_base import (
    _RawChunk,
    _apply_streaming_reservoir_shuffle,
    _iter_generic_chunks,
)

__all__ = [
    "_RawChunk",
    "_apply_streaming_reservoir_shuffle",
    "_is_hf_iterable_dataset",
    "_is_hf_map_dataset",
    "_iter_generic_chunks",
    "_iter_hf_iterable_chunks",
    "_iter_hf_map_chunks",
    "_iter_jsonl_chunks",
    "_iter_parquet_chunks",
    "classify_source",
    "open_source_chunks",
]


def classify_source(
    dataset: Any,
    *,
    bin_dtype: str,
    eos_token_id: int | None,
    seq_len: int,
    fadvise_enabled: bool,
    fadvise_window_bytes: int,
) -> tuple[str, Any]:
    """Auto-detect dataset kind once (`.bin`, `.parquet`, `.jsonl`, HF map/iterable, or generic)."""
    if isinstance(dataset, PreTokenizedBinDataset):
        return "bin", dataset
    bin_paths = _resolve_file_paths(dataset, (".bin",))
    if bin_paths is not None:
        ds = PreTokenizedBinDataset(
            bin_paths,
            dtype=bin_dtype,
            eos_token_id=eos_token_id,
            window_size=seq_len,
            fadvise_dontneed=fadvise_enabled,
            fadvise_window_bytes=fadvise_window_bytes,
        )
        return "bin", ds
    pq_paths = _resolve_file_paths(dataset, (".parquet", ".pq"))
    if pq_paths is not None:
        return "parquet", pq_paths
    jl_paths = _resolve_file_paths(dataset, (".jsonl", ".ndjson", ".txt"))
    if jl_paths is not None:
        return "jsonl", jl_paths
    if _is_hf_iterable_dataset(dataset):
        return "hf_iterable", dataset
    if _is_hf_map_dataset(dataset):
        return "hf_map", dataset
    return "generic", dataset


def _iter_bin_chunks(
    bin_ds: PreTokenizedBinDataset,
    *,
    rank: int,
    world_size: int,
    seq_len: int,
    batch_size: int,
    start_rank_idx: int,
    fadvise: _FadviseTracker,
) -> Iterator[_RawChunk]:
    gen = bin_ds.iter_docs(
        rank=rank,
        world_size=world_size,
        default_window_size=seq_len,
        start_rank_doc_idx=start_rank_idx,
        fadvise_tracker=fadvise,
    )
    idx = start_rank_idx
    buf: list[Any] = []
    c_start = idx
    for arr in gen:
        if not buf:
            c_start = idx
        buf.append(arr)
        idx += 1
        if len(buf) >= batch_size:
            yield _RawChunk(items=buf, start_rank_idx=c_start, is_pretokenized_batch=True)
            buf = []
    if buf:
        yield _RawChunk(items=buf, start_rank_idx=c_start, is_pretokenized_batch=True)


def open_source_chunks(
    source_kind: str,
    source_obj: Any,
    *,
    rank: int,
    world_size: int,
    seq_len: int,
    batch_size: int,
    text_column: str,
    prompt_column: str,
    completion_column: str,
    has_format_fn: bool,
    shuffle: bool,
    shuffle_buffer_size: int,
    seed: int,
    epoch: int,
    start_rank_idx: int,
    chunk_start_idx: int,
    chunk_source_state: Any,
    fadvise: _FadviseTracker,
    fadvise_window_bytes: int,
) -> Iterator[_RawChunk]:
    """Open a rank-sharded, resumable `_RawChunk` stream for any classified source kind."""
    use_stream_shuffle = shuffle_buffer_size > 0 and source_kind in (
        "hf_iterable",
        "parquet",
        "jsonl",
        "generic",
    )
    raw_start = 0 if use_stream_shuffle else start_rank_idx

    if source_kind == "bin":
        chunks = _iter_bin_chunks(
            source_obj,
            rank=rank,
            world_size=world_size,
            seq_len=seq_len,
            batch_size=batch_size,
            start_rank_idx=raw_start,
            fadvise=fadvise,
        )
    elif source_kind == "parquet":
        cols = None
        single_text = None
        if not has_format_fn:
            cols = [
                text_column,
                prompt_column,
                completion_column,
                "input_ids",
                "loss_mask",
                "prompt_ids",
                "completion_ids",
                "tokens",
                "targets",
            ]
            single_text = text_column
        chunks = _iter_parquet_chunks(
            source_obj,
            rank=rank,
            world_size=world_size,
            batch_size=batch_size,
            columns=cols,
            single_text_col=single_text,
            start_rank_idx=raw_start,
            fadvise=fadvise,
        )
    elif source_kind == "jsonl":
        chunks = _iter_jsonl_chunks(
            source_obj,
            rank=rank,
            world_size=world_size,
            batch_size=batch_size,
            start_rank_idx=raw_start,
            fadvise=fadvise,
            fadvise_window_bytes=fadvise_window_bytes,
        )
    elif source_kind == "hf_map":
        chunks = _iter_hf_map_chunks(
            source_obj,
            rank=rank,
            world_size=world_size,
            batch_size=batch_size,
            text_column=text_column,
            use_fast_text=not has_format_fn,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            start_rank_idx=raw_start,
        )
    elif source_kind == "hf_iterable":
        chunks = _iter_hf_iterable_chunks(
            source_obj,
            rank=rank,
            world_size=world_size,
            batch_size=batch_size,
            epoch=epoch,
            start_rank_idx=raw_start,
            chunk_start_idx=0 if use_stream_shuffle else chunk_start_idx,
            chunk_source_state=None if use_stream_shuffle else chunk_source_state,
        )
    else:
        chunks = _iter_generic_chunks(
            source_obj,
            rank=rank,
            world_size=world_size,
            batch_size=batch_size,
            shuffle=shuffle,
            seed=seed,
            epoch=epoch,
            start_rank_idx=raw_start,
        )

    if use_stream_shuffle:
        return _apply_streaming_reservoir_shuffle(
            chunks,
            buffer_size=shuffle_buffer_size,
            seed=seed,
            epoch=epoch,
            rank=rank,
            batch_size=batch_size,
            start_rank_idx=start_rank_idx,
        )
    return chunks
