"""Padding-free First-Fit / Best-Fit Decreasing streaming bin-packer for modeltape.

Zero PyTorch imports. Produces static-shape CUDA-Graph-safe batches:
    tokens:     i32[seq_len]
    targets:    i32[seq_len]       (next-token targets; -100 at doc ends, SFT prompt tokens, and tail slack)
    pos:        i32[seq_len]       (resets to 0..L_d-1 at every document boundary)
    cu_seqlens: i32[max_docs + 1]  ([0, L1, L1+L2, ..., used, T, T, ...] with trailing unused slots = T)

Guarantees:
- Zero cross-document target leakage (last token of every packed segment always has target = ignore_index).
- Exact SFT alignment: given (prompt_ids, completion_ids) or (input_ids, loss_mask), token i predicts
  input_ids[i + 1] iff loss_mask[i + 1] is True.
- Zero-malloc materialization straight into caller-owned pre-allocated int32 ring-buffer arrays.
- Deterministic, JSON/pickle-serializable state_dict() / load_state_dict() for bit-exact resume.
"""

from __future__ import annotations

from bisect import bisect_left
from collections import deque
from collections.abc import Iterable, Iterator, Sequence
from typing import Any, Literal

import numpy as np

from modeltape.data.packing.materialize import materialize_packed_bin
from modeltape.data.packing.pack_types import (
    IGNORE_INDEX,
    PackedBatch,
    PackedDoc,
    PackerSnapshot,
    PackerStats,
    _OpenBin,
)

__all__ = [
    "IGNORE_INDEX",
    "PackedBatch",
    "PackedDoc",
    "PackerSnapshot",
    "PackerStats",
    "StreamingBinPacker",
]


class StreamingBinPacker:
    """Greedy First-Fit / Best-Fit Decreasing streaming bin-packer.

    Maintains a rolling buffer of `pack_buffer_docs` documents (sorted descending by length before
    placement) and up to `max_open_bins` partially-filled open bins across rounds, consistently
    achieving >=98-99% token utilization on realistic variable-length corpora while keeping memory
    strictly bounded and emitting static CUDA-Graph-safe shapes `(T,)` and `(max_docs + 1,)`.
    """

    def __init__(
        self,
        seq_len: int = 4096,
        *,
        max_docs: int = 128,
        pack_buffer_docs: int = 128,
        strategy: Literal["best_fit", "first_fit"] = "best_fit",
        max_open_bins: int | None = None,
        long_doc_strategy: Literal["split", "truncate", "drop"] = "split",
        pad_token_id: int = 0,
        ignore_index: int = IGNORE_INDEX,
        min_doc_len: int = 1,
        drop_last: bool = False,
    ) -> None:
        if seq_len < 1:
            raise ValueError(f"seq_len must be >= 1, got {seq_len}")
        if max_docs < 1:
            raise ValueError(f"max_docs must be >= 1, got {max_docs}")
        if pack_buffer_docs < 1:
            raise ValueError(f"pack_buffer_docs must be >= 1, got {pack_buffer_docs}")
        if strategy not in ("best_fit", "first_fit"):
            raise ValueError(f"strategy must be 'best_fit' or 'first_fit', got {strategy!r}")
        if long_doc_strategy not in ("split", "truncate", "drop"):
            raise ValueError(
                f"long_doc_strategy must be 'split', 'truncate', or 'drop', got {long_doc_strategy!r}"
            )
        if min_doc_len < 1:
            raise ValueError(f"min_doc_len must be >= 1, got {min_doc_len}")

        self.seq_len = int(seq_len)
        self.max_docs = int(max_docs)
        self.pack_buffer_docs = int(pack_buffer_docs)
        self.strategy = strategy
        self.max_open_bins = (
            int(max_open_bins)
            if max_open_bins is not None
            else max(16, min(64, max(pack_buffer_docs // 2, 16)))
        )
        if self.max_open_bins < 1:
            raise ValueError(f"max_open_bins must be >= 1, got {self.max_open_bins}")
        self.long_doc_strategy = long_doc_strategy
        self.pad_token_id = int(pad_token_id)
        self.ignore_index = int(ignore_index)
        self.min_doc_len = int(min_doc_len)
        self.drop_last = bool(drop_last)

        # Static precomputed position ramp [0, 1, ..., seq_len - 1] (zero per-bin arange allocation)
        self._arange = np.arange(self.seq_len, dtype=np.int32)

        self._doc_buffer: list[PackedDoc] = []
        # For best_fit: _open_bins & _open_rems stay sorted ascending by remaining space (O(log B) bisect).
        # For first_fit: _open_bins preserves bin creation order.
        self._open_bins: list[_OpenBin] = []
        self._open_rems: list[int] = []
        self._ready_bins: deque[list[PackedDoc]] = deque()
        self._stats = PackerStats()

    @property
    def stats(self) -> PackerStats:
        return self._stats

    @property
    def pending_ready_count(self) -> int:
        return len(self._ready_bins)

    def has_ready_bin(self) -> bool:
        return bool(self._ready_bins)

    def reset(self) -> None:
        self._doc_buffer.clear()
        self._open_bins.clear()
        self._open_rems.clear()
        self._ready_bins.clear()
        self._stats = PackerStats()

    def config_dict(self) -> dict[str, Any]:
        return {
            "seq_len": self.seq_len,
            "max_docs": self.max_docs,
            "pack_buffer_docs": self.pack_buffer_docs,
            "strategy": self.strategy,
            "max_open_bins": self.max_open_bins,
            "long_doc_strategy": self.long_doc_strategy,
            "pad_token_id": self.pad_token_id,
            "ignore_index": self.ignore_index,
        }

    # ------------------------------------------------------------------
    # Bin placement helpers
    # ------------------------------------------------------------------
    def _can_fit(self, b: _OpenBin, doc_len: int) -> bool:
        if doc_len > b.remaining:
            return False
        n = len(b.docs)
        if n >= self.max_docs:
            return False
        # When max_docs >= 2, reserve 1 cu_seqlens slot for isolated trailing slack [used, T)
        # unless this doc completes the bin to 100% capacity (used + doc_len == seq_len).
        if self.max_docs >= 2 and n == self.max_docs - 1 and doc_len < b.remaining:
            return False
        return True

    def _is_bin_sealed(self, b: _OpenBin) -> bool:
        return b.remaining == 0 or len(b.docs) >= self.max_docs

    def _insert_open_bin(self, b: _OpenBin) -> None:
        if self._is_bin_sealed(b):
            self._ready_bins.append(b.docs)
            return
        if self.strategy == "best_fit":
            rem = b.remaining
            idx = bisect_left(self._open_rems, rem)
            self._open_rems.insert(idx, rem)
            self._open_bins.insert(idx, b)
        else:
            self._open_bins.append(b)
            self._open_rems.append(b.remaining)

    def _place_doc_into_open_bins(self, doc: PackedDoc) -> None:
        length = doc.length
        if length == self.seq_len:
            self._ready_bins.append([doc])
            return

        if self.strategy == "best_fit":
            idx = bisect_left(self._open_rems, length)
            n_open = len(self._open_bins)
            chosen = -1
            while idx < n_open:
                if self._can_fit(self._open_bins[idx], length):
                    chosen = idx
                    break
                idx += 1
            if chosen >= 0:
                b = self._open_bins.pop(chosen)
                self._open_rems.pop(chosen)
                b.docs.append(doc)
                b.used += length
                self._insert_open_bin(b)
                return
        else:
            for idx, b in enumerate(self._open_bins):
                if self._can_fit(b, length):
                    b.docs.append(doc)
                    b.used += length
                    self._open_rems[idx] = b.remaining
                    if self._is_bin_sealed(b):
                        self._open_bins.pop(idx)
                        self._open_rems.pop(idx)
                        self._ready_bins.append(b.docs)
                    return

        self._insert_open_bin(_OpenBin(docs=[doc], used=length, seq_len=self.seq_len))

    def _evict_excess_open_bins(self) -> None:
        while len(self._open_bins) > self.max_open_bins:
            if self.strategy == "best_fit":
                # Index 0 is always the fullest bin (smallest remaining space)
                b = self._open_bins.pop(0)
                self._open_rems.pop(0)
            else:
                best_i = min(range(len(self._open_rems)), key=self._open_rems.__getitem__)
                b = self._open_bins.pop(best_i)
                self._open_rems.pop(best_i)
            self._ready_bins.append(b.docs)

    def _pack_doc_buffer(self) -> None:
        if not self._doc_buffer:
            return
        # Decreasing sort by length (Python Timsort is stable -> deterministic tie-breaking)
        self._doc_buffer.sort(key=lambda d: d.length, reverse=True)
        for doc in self._doc_buffer:
            self._place_doc_into_open_bins(doc)
        self._doc_buffer.clear()
        self._evict_excess_open_bins()

    # ------------------------------------------------------------------
    # Document ingestion & stream finalization
    # ------------------------------------------------------------------
    def push_doc(self, doc: PackedDoc) -> None:
        """Ingest one PackedDoc into the packer (ready bins accumulate in internal ready queue)."""
        length = doc.length
        if length < self.min_doc_len:
            return
        self._stats.docs_in += 1

        if length <= self.seq_len:
            self._stats.segments_in += 1
            self._stats.tokens_in += length
            if length == self.seq_len:
                self._ready_bins.append([doc])
                return
            self._doc_buffer.append(doc)
            if len(self._doc_buffer) >= self.pack_buffer_docs:
                self._pack_doc_buffer()
            return

        if self.long_doc_strategy == "drop":
            return
        if self.long_doc_strategy == "truncate":
            seg = doc.slice(0, self.seq_len)
            self._stats.segments_in += 1
            self._stats.tokens_in += self.seq_len
            self._ready_bins.append([seg])
            return

        # "split": emit full seq_len chunks immediately, pack tail segment with buffer
        seq_len = self.seq_len
        for start in range(0, length, seq_len):
            end = min(length, start + seq_len)
            seg_len = end - start
            if seg_len < self.min_doc_len:
                break
            seg = doc.slice(start, end)
            self._stats.segments_in += 1
            self._stats.tokens_in += seg_len
            if seg_len == seq_len:
                self._ready_bins.append([seg])
            else:
                self._doc_buffer.append(seg)
                if len(self._doc_buffer) >= self.pack_buffer_docs:
                    self._pack_doc_buffer()

    def finalize_stream(self, *, drop_last: bool | None = None) -> None:
        """Flush buffered docs & open bins into the ready queue at end of stream."""
        dl = self.drop_last if drop_last is None else bool(drop_last)
        self._pack_doc_buffer()
        if dl:
            self._open_bins.clear()
            self._open_rems.clear()
            return
        if self.strategy == "best_fit":
            for b in self._open_bins:
                self._ready_bins.append(b.docs)
        else:
            order = sorted(range(len(self._open_bins)), key=self._open_rems.__getitem__)
            for i in order:
                self._ready_bins.append(self._open_bins[i].docs)
        self._open_bins.clear()
        self._open_rems.clear()

    # ------------------------------------------------------------------
    # Zero-malloc bin materialization
    # ------------------------------------------------------------------
    def materialize_bin_into(
        self,
        bin_docs: Sequence[PackedDoc],
        tokens_out: np.ndarray,
        targets_out: np.ndarray,
        pos_out: np.ndarray,
        cu_out: np.ndarray,
        *,
        slot_index: int = -1,
    ) -> PackedBatch:
        """Materialize `bin_docs` IN-PLACE into pre-allocated int32 arrays (zero per-step malloc!)."""
        batch = materialize_packed_bin(
            bin_docs,
            tokens_out,
            targets_out,
            pos_out,
            cu_out,
            seq_len=self.seq_len,
            max_docs=self.max_docs,
            pad_token_id=self.pad_token_id,
            ignore_index=self.ignore_index,
            arange=self._arange,
            slot_index=slot_index,
        )
        self._stats.bins_out += 1
        self._stats.capacity_out += self.seq_len
        self._stats.real_tokens_out += batch.num_tokens
        self._stats.loss_tokens_out += batch.num_loss_tokens
        return batch

    def pop_ready_into(
        self,
        tokens_out: np.ndarray,
        targets_out: np.ndarray,
        pos_out: np.ndarray,
        cu_out: np.ndarray,
        *,
        slot_index: int = -1,
    ) -> PackedBatch | None:
        if not self._ready_bins:
            return None
        bin_docs = self._ready_bins.popleft()
        return self.materialize_bin_into(
            bin_docs, tokens_out, targets_out, pos_out, cu_out, slot_index=slot_index
        )

    def _drain_ready_alloc(self) -> list[PackedBatch]:
        out: list[PackedBatch] = []
        t_len = self.seq_len
        m1 = self.max_docs + 1
        while self._ready_bins:
            bin_docs = self._ready_bins.popleft()
            out.append(
                self.materialize_bin_into(
                    bin_docs,
                    np.empty(t_len, dtype=np.int32),
                    np.empty(t_len, dtype=np.int32),
                    np.empty(t_len, dtype=np.int32),
                    np.empty(m1, dtype=np.int32),
                )
            )
        return out

    # ------------------------------------------------------------------
    # Ergonomic public packing APIs
    # ------------------------------------------------------------------
    def add_document(
        self,
        tokens: Sequence[int] | np.ndarray,
        loss_mask: Sequence[bool | int] | np.ndarray | None = None,
        *,
        targets: Sequence[int] | np.ndarray | None = None,
    ) -> list[PackedBatch]:
        """Add one document (pretraining or SFT-masked) and return any newly ready PackedBatches."""
        self.push_doc(PackedDoc(tokens=tokens, loss_mask=loss_mask, explicit_targets=targets))
        return self._drain_ready_alloc()

    def add_sft_pair(
        self,
        prompt_ids: Sequence[int] | np.ndarray,
        completion_ids: Sequence[int] | np.ndarray,
    ) -> list[PackedBatch]:
        """Add an SFT `(prompt_ids, completion_ids)` pair with exact prompt masking (-100)."""
        doc = PackedDoc.from_sft_pair(prompt_ids, completion_ids)
        if doc is None:
            return []
        self.push_doc(doc)
        return self._drain_ready_alloc()

    def add_documents(self, docs: Iterable[Any]) -> list[PackedBatch]:
        """Add an iterable of token sequences or PackedDocs and return newly ready PackedBatches."""
        for item in docs:
            self.push_doc(item if isinstance(item, PackedDoc) else PackedDoc(tokens=item))
        return self._drain_ready_alloc()

    def flush(self, *, drop_last: bool | None = None) -> list[PackedBatch]:
        """Flush all buffered documents & open bins and return remaining PackedBatches."""
        self.finalize_stream(drop_last=drop_last)
        return self._drain_ready_alloc()

    def pack_all(self, docs: Iterable[Any], *, drop_last: bool | None = None) -> Iterator[PackedBatch]:
        """One-shot streaming generator packing an iterable of docs into PackedBatches."""
        for item in docs:
            self.push_doc(item if isinstance(item, PackedDoc) else PackedDoc(tokens=item))
            if self._ready_bins:
                yield from self._drain_ready_alloc()
        yield from self.flush(drop_last=drop_last)

    # ------------------------------------------------------------------
    # Lightweight snapshotting & exact resumable state_dict()
    # ------------------------------------------------------------------
    def snapshot(self) -> PackerSnapshot:
        """Capture an O(open_bins + ready_bins) zero-array-copy snapshot for exact async checkpointing."""
        return PackerSnapshot(
            doc_buffer=tuple(self._doc_buffer),
            open_bins=tuple(tuple(b.docs) for b in self._open_bins),
            ready_bins=tuple(tuple(b) for b in self._ready_bins),
            stats=self._stats.copy(),
        )

    def state_dict(self) -> dict[str, Any]:
        """Return a JSON/pickle-serializable state dict for bit-exact resume."""
        snap = self.snapshot().to_state_dict()
        snap["config"] = self.config_dict()
        return snap

    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact internal packer state (doc buffer, open bins, ready bins, stats)."""
        cfg = state.get("config")
        if cfg is not None:
            if int(cfg.get("seq_len", self.seq_len)) != self.seq_len:
                raise ValueError(
                    f"Packer state seq_len mismatch: checkpoint has {cfg['seq_len']}, packer has {self.seq_len}"
                )
            if int(cfg.get("max_docs", self.max_docs)) != self.max_docs:
                raise ValueError(
                    f"Packer state max_docs mismatch: checkpoint has {cfg['max_docs']}, packer has {self.max_docs}"
                )

        self.reset()
        self._doc_buffer = [PackedDoc.from_state(d) for d in state.get("doc_buffer", ())]
        for bin_state in state.get("open_bins", ()):
            docs = [PackedDoc.from_state(d) for d in bin_state]
            b = _OpenBin(docs=docs, used=sum(d.length for d in docs), seq_len=self.seq_len)
            self._open_bins.append(b)
            self._open_rems.append(b.remaining)
        if self.strategy == "best_fit" and self._open_bins:
            order = sorted(range(len(self._open_bins)), key=self._open_rems.__getitem__)
            self._open_bins = [self._open_bins[i] for i in order]
            self._open_rems = [self._open_rems[i] for i in order]
        for bin_state in state.get("ready_bins", ()):
            self._ready_bins.append([PackedDoc.from_state(d) for d in bin_state])
        self._stats = PackerStats.from_state(state.get("stats", {}))
