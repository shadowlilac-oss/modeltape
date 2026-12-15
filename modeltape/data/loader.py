"""GB10-native, zero-PyTorch streaming DataLoader for modeltape.

Designed specifically for NVIDIA Grace-Blackwell GB10 (20 Grace ARM cores + 128 GB coherent
unified LPDDR5X):
- Multi-threaded (NEVER `multiprocessing.fork()`) so unified memory is never duplicated and
  pickle/SHM copies are completely eliminated.
- Rust `tokenizers.Tokenizer.encode_batch_fast` releases the Python GIL across all 20 Grace cores.
- Pre-allocated zero-malloc double-buffered ring buffer stages `(tokens, targets, pos, cu_seqlens)`
  via a single async `cuMemcpyHtoDAsync_v2` on a dedicated CUDA IO stream into `Model.fwd_bwd(**batch)`.
- Explicit `POSIX_FADV_DONTNEED` / `MADV_DONTNEED` page-cache eviction on Linux keeps unified RAM
  free for GPU compute even over multi-TB `.parquet`, `.jsonl`, and mmap `.bin` corpora.
- Deterministic DDP/DiLoCo `(rank, world_size)` sharding and bit-exact resumable
  `state_dict()` / `load_state_dict()` even with background prefetching enabled.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Iterator
from typing import Any, Literal

from modeltape.data.sources.bin_dataset import PreTokenizedBinDataset
from modeltape.data.sources.fadvise import _FadviseTracker
from modeltape.data.formatting import SampleFormatter
from modeltape.data.iterator import _PackedIterator
from modeltape.data.packing.pack_types import IGNORE_INDEX, PackedBatch, PackedDoc, PackerStats
from modeltape.data.packing.packer import StreamingBinPacker
from modeltape.data.ring_buffer import _LoaderCheckpoint, _RingBuffer
from modeltape.data.sources.source_base import _RawChunk
from modeltape.data.sources.registry import classify_source, open_source_chunks
from modeltape.data.tokenizer import _TokenizerAdapter

__all__ = ["PackedDataLoader", "PreTokenizedBinDataset"]


class PackedDataLoader:
    """GB10-optimized zero-PyTorch streaming DataLoader + padding-free bin-packer.

    Usage (Pretraining — HF streaming or local Parquet / JSONL / .bin):
        loader = PackedDataLoader(
            dataset, tokenizer,
            seq_len=4096, max_docs=128,
            rank=rank, world_size=world_size,
            device="cuda",  # zero-malloc pinned host -> async H2D -> GpuTensor ring buffer
        )
        for batch in loader:
            loss = model.fwd_bwd(**batch)  # unpacks tokens, targets, pos, cu_seqlens

    Usage (SFT / Masked mode):
        # Option A: dataset of (prompt_ids, completion_ids) or (prompt_str, completion_str)
        loader = PackedDataLoader(sft_pairs, tokenizer, seq_len=4096, max_docs=128)
        # Option B: custom format_fn returning (input_ids, loss_mask)
        loader = PackedDataLoader(dataset, format_fn=my_sft_formatter, seq_len=4096, max_docs=128)
    """

    def __init__(
        self,
        dataset: Any,
        tokenizer: Any = None,
        *,
        seq_len: int = 4096,
        max_docs: int = 128,
        pack_buffer_docs: int = 128,
        pack_strategy: Literal["best_fit", "first_fit"] = "best_fit",
        max_open_bins: int | None = None,
        long_doc_strategy: Literal["split", "truncate", "drop"] = "split",
        text_column: str = "text",
        prompt_column: str = "prompt",
        completion_column: str = "completion",
        format_fn: Callable[[Any], Any] | None = None,
        tuple_format: Literal["auto", "prompt_completion", "input_mask"] = "auto",
        add_special_tokens: bool = False,
        add_bos: bool = False,
        add_eos: bool | None = None,
        bos_token_id: int | None = None,
        eos_token_id: int | None = None,
        pad_token_id: int = 0,
        ignore_index: int = IGNORE_INDEX,
        min_doc_len: int = 1,
        drop_last: bool = False,
        # DDP / DiLoCo sharding & determinism
        rank: int = 0,
        world_size: int = 1,
        seed: int = 42,
        epoch: int = 0,
        shuffle: bool = False,
        shuffle_buffer_size: int = 0,
        # GB10 threading, page-cache hygiene & ring buffer
        num_workers: int | None = None,
        tokenize_batch_size: int = 512,
        prefetch_batches: int = 2,
        device: Literal["cpu", "cuda", "auto"] = "cpu",
        pin_memory: bool | None = None,
        bin_dtype: str = "uint16",
        fadvise_dontneed: bool = True,
        fadvise_window_bytes: int = 32 * 1024 * 1024,
        copy_batches: bool = False,
    ) -> None:
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, got {world_size}")
        if not (0 <= rank < world_size):
            raise ValueError(f"rank must satisfy 0 <= rank < world_size ({world_size}), got {rank}")
        if tuple_format not in ("auto", "prompt_completion", "input_mask"):
            raise ValueError(f"Invalid tuple_format {tuple_format!r}")
        if tokenize_batch_size < 1:
            raise ValueError(f"tokenize_batch_size must be >= 1, got {tokenize_batch_size}")
        if prefetch_batches < 0:
            raise ValueError(f"prefetch_batches must be >= 0, got {prefetch_batches}")

        self.dataset = dataset
        self.seq_len = int(seq_len)
        self.max_docs = int(max_docs)
        self.text_column = text_column
        self.prompt_column = prompt_column
        self.completion_column = completion_column
        self.format_fn = format_fn
        self.tuple_format = tuple_format
        self.rank = int(rank)
        self.world_size = int(world_size)
        self.seed = int(seed)
        self.epoch = int(epoch)
        self.shuffle = bool(shuffle)
        self.shuffle_buffer_size = int(shuffle_buffer_size)
        self.num_workers = int(num_workers) if num_workers is not None else min(os.cpu_count() or 4, 20)
        self.tokenize_batch_size = int(tokenize_batch_size)
        self.prefetch_batches = int(prefetch_batches)
        self.device = device
        self.bin_dtype = bin_dtype
        self.fadvise_window_bytes = int(fadvise_window_bytes)
        self.copy_batches = bool(copy_batches)

        self._fadvise = _FadviseTracker(enabled=fadvise_dontneed)
        self._tokenizer = _TokenizerAdapter(
            tokenizer,
            add_special_tokens=add_special_tokens,
            add_bos=add_bos,
            add_eos=add_eos,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            num_workers=self.num_workers,
        )
        self._formatter = SampleFormatter(
            self._tokenizer,
            text_column=self.text_column,
            prompt_column=self.prompt_column,
            completion_column=self.completion_column,
            format_fn=self.format_fn,
            tuple_format=self.tuple_format,
        )
        self._packer = StreamingBinPacker(
            seq_len=self.seq_len,
            max_docs=self.max_docs,
            pack_buffer_docs=pack_buffer_docs,
            strategy=pack_strategy,
            max_open_bins=max_open_bins,
            long_doc_strategy=long_doc_strategy,
            pad_token_id=pad_token_id,
            ignore_index=ignore_index,
            min_doc_len=min_doc_len,
            drop_last=drop_last,
        )

        # Pre-allocate ring buffer ONCE:
        # 1 active consumer slot + `prefetch_batches` producer lookahead slots (min 2 total when async)
        num_slots = (max(2, self.prefetch_batches) + 1) if self.prefetch_batches > 0 else 2
        self._ring = _RingBuffer(
            num_slots=num_slots,
            seq_len=self.seq_len,
            max_docs=self.max_docs,
            device=device,
            pin_memory=pin_memory,
        )

        # Runtime iteration, telemetry & exact checkpoint state
        self._resume_state: dict[str, Any] | None = None
        self._last_checkpoint: _LoaderCheckpoint | None = None
        self._batches_yielded: int = 0
        self._total_stall_ns: int = 0
        self._iter_start_ns: int = 0
        self._tokens_yielded: int = 0
        self._active_iter: _PackedIterator | None = None
        self._closed = False

        # Auto-detect file-based dataset kinds once
        self._source_kind, self._source_obj = classify_source(
            dataset,
            bin_dtype=self.bin_dtype,
            eos_token_id=self._tokenizer.eos_token_id,
            seq_len=self.seq_len,
            fadvise_enabled=self._fadvise.enabled,
            fadvise_window_bytes=self.fadvise_window_bytes,
        )

    # ------------------------------------------------------------------
    # Public properties & telemetry
    # ------------------------------------------------------------------
    @property
    def stats(self) -> PackerStats:
        if self._last_checkpoint is not None:
            return self._last_checkpoint.packer_snapshot.stats
        return self._packer.stats

    @property
    def fadvise_stats(self) -> dict[str, int]:
        return self._fadvise.stats()

    def pipeline_stats(self) -> dict[str, Any]:
        """Lightweight Input Pipeline telemetry (for profiler UI / logging)."""
        st = self.stats
        fadv = self.fadvise_stats
        elapsed_s = (
            max(1e-9, (time.perf_counter_ns() - self._iter_start_ns) * 1e-9)
            if self._iter_start_ns > 0
            else 0.0
        )
        stall_ms = self._total_stall_ns * 1e-6
        ready_depth = (
            self._active_iter._ready_q.qsize()
            if (self._active_iter is not None and self._active_iter._async)
            else 0
        )
        return {
            "batches_yielded": self._batches_yielded,
            "tokens_yielded": self._tokens_yielded,
            "utilization": st.utilization,
            "loss_density": st.loss_density,
            "tok_per_sec": (self._tokens_yielded / elapsed_s) if elapsed_s > 0.0 else 0.0,
            "total_stall_ms": stall_ms,
            "avg_stall_ms": (stall_ms / self._batches_yielded) if self._batches_yielded > 0 else 0.0,
            "ring_slots": len(self._ring.slots),
            "ring_ready_depth": ready_depth,
            "is_gpu": self._ring.use_gpu,
            "is_pinned": self._ring.pin_memory,
            "fadvise_calls": fadv["calls"],
            "fadvise_bytes_evicted": fadv["bytes_evicted"],
        }

    @property
    def is_gpu(self) -> bool:
        return self._ring.use_gpu

    @property
    def is_pinned(self) -> bool:
        return self._ring.pin_memory

    def ring_buffer_addresses(self) -> list[int]:
        """Return pre-allocated base addresses of `tokens` across all ring slots (for zero-malloc verification)."""
        return self._ring.addresses()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    # ------------------------------------------------------------------
    # Source opening & sample formatting hooks (used by _PackedIterator)
    # ------------------------------------------------------------------
    def _open_raw_chunks(
        self,
        *,
        start_rank_idx: int,
        chunk_start_idx: int,
        chunk_source_state: Any,
    ) -> Iterator[_RawChunk]:
        return open_source_chunks(
            self._source_kind,
            self._source_obj,
            rank=self.rank,
            world_size=self.world_size,
            seq_len=self.seq_len,
            batch_size=self.tokenize_batch_size,
            text_column=self.text_column,
            prompt_column=self.prompt_column,
            completion_column=self.completion_column,
            has_format_fn=self.format_fn is not None,
            shuffle=self.shuffle,
            shuffle_buffer_size=self.shuffle_buffer_size,
            seed=self.seed,
            epoch=self.epoch,
            start_rank_idx=start_rank_idx,
            chunk_start_idx=chunk_start_idx,
            chunk_source_state=chunk_source_state,
            fadvise=self._fadvise,
            fadvise_window_bytes=self.fadvise_window_bytes,
        )

    def _chunk_to_docs(self, chunk: _RawChunk) -> list[PackedDoc | None]:
        return self._formatter.chunk_to_docs(chunk)

    # ------------------------------------------------------------------
    # Resumable state_dict() / load_state_dict() & lifecycle
    # ------------------------------------------------------------------
    def state_dict(self) -> dict[str, Any]:
        """Capture exact resumable loader state as of the last yielded batch (JSON/pickle-friendly)."""
        if self._last_checkpoint is not None:
            cp = self._last_checkpoint
            packer_sd = cp.packer_snapshot.to_state_dict()
            packer_sd["config"] = self._packer.config_dict()
            return {
                "version": 1,
                "seq_len": self.seq_len,
                "max_docs": self.max_docs,
                "rank": self.rank,
                "world_size": self.world_size,
                "seed": self.seed,
                "epoch": self.epoch,
                "batches_yielded": cp.batches_yielded,
                "rank_docs_fed": cp.rank_docs_fed,
                "chunk_start_idx": cp.chunk_start_idx,
                "chunk_source_state": cp.chunk_source_state,
                "eof_reached": cp.eof_reached,
                "packer": packer_sd,
            }
        if self._resume_state is not None:
            return dict(self._resume_state)
        return {
            "version": 1,
            "seq_len": self.seq_len,
            "max_docs": self.max_docs,
            "rank": self.rank,
            "world_size": self.world_size,
            "seed": self.seed,
            "epoch": self.epoch,
            "batches_yielded": 0,
            "rank_docs_fed": 0,
            "chunk_start_idx": 0,
            "chunk_source_state": None,
            "eof_reached": False,
            "packer": self._packer.state_dict(),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact loader state so the next iteration resumes bit-for-bit identically."""
        if int(state.get("seq_len", self.seq_len)) != self.seq_len:
            raise ValueError(f"Checkpoint seq_len={state.get('seq_len')} != loader seq_len={self.seq_len}")
        if int(state.get("max_docs", self.max_docs)) != self.max_docs:
            raise ValueError(f"Checkpoint max_docs={state.get('max_docs')} != loader max_docs={self.max_docs}")
        self._stop_active_iter()
        self.epoch = int(state.get("epoch", self.epoch))
        self._batches_yielded = int(state.get("batches_yielded", 0))
        self._last_checkpoint = None
        self._resume_state = dict(state)
        if "packer" in state:
            self._packer.load_state_dict(state["packer"])

    def _stop_active_iter(self) -> None:
        if self._active_iter is not None:
            self._active_iter.close()
            self._active_iter = None

    def __iter__(self) -> Iterator[PackedBatch]:
        if self._closed:
            raise RuntimeError("PackedDataLoader has been closed.")
        self._stop_active_iter()
        resume = self._resume_state
        self._resume_state = None
        it = _PackedIterator(self, resume_state=resume)
        self._active_iter = it
        return it

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop_active_iter()
        self._tokenizer.close()
        self._ring.close()

    def __enter__(self) -> PackedDataLoader:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
