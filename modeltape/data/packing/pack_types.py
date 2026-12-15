"""Core data structures for modeltape's zero-PyTorch streaming bin-packer.

Defines:
- `PackedDoc`: immutable single unpacked document segment (pretraining or SFT-masked).
- `PackerStats`: cumulative utilization, loss-density, and document accounting.
- `PackedBatch`: static-shape CUDA-Graph-safe packed batch implementing `Mapping[str, Any]`
  so callers can unpack directly via `model.fwd_bwd(**batch)`.
- `_OpenBin`: internal mutable partially-filled bin tracked during BFD/FFD packing.
- `PackerSnapshot`: zero-array-copy lightweight snapshot for exact async checkpointing.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

IGNORE_INDEX: int = -100
_BATCH_KEYS: tuple[str, ...] = ("tokens", "targets", "pos", "cu_seqlens")


def _to_i32_1d(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.int32)
    if a.ndim != 1:
        a = a.reshape(-1)
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a, dtype=np.int32)
    return a


def _to_bool_1d(arr: Any) -> np.ndarray:
    a = np.asarray(arr, dtype=np.bool_)
    if a.ndim != 1:
        a = a.reshape(-1)
    if not a.flags.c_contiguous:
        a = np.ascontiguousarray(a, dtype=np.bool_)
    return a


@dataclass(slots=True)
class PackedDoc:
    """Immutable single unpacked document segment (pretraining or SFT-masked)."""

    tokens: np.ndarray  # int32[L]
    loss_mask: np.ndarray | None = None  # optional bool[L]: True => compute loss when predicting tokens[j]
    explicit_targets: np.ndarray | None = None  # optional int32[L] pre-shifted targets

    def __post_init__(self) -> None:
        t = self.tokens
        if not (isinstance(t, np.ndarray) and t.dtype == np.int32 and t.ndim == 1 and t.flags.c_contiguous):
            self.tokens = _to_i32_1d(t)
        m = self.loss_mask
        if m is not None:
            if not (isinstance(m, np.ndarray) and m.dtype == np.bool_ and m.ndim == 1 and m.flags.c_contiguous):
                self.loss_mask = _to_bool_1d(m)
            if self.loss_mask.shape[0] != self.tokens.shape[0]:
                raise ValueError(
                    f"loss_mask length ({self.loss_mask.shape[0]}) must match tokens length ({self.tokens.shape[0]})"
                )
        y = self.explicit_targets
        if y is not None:
            if not (isinstance(y, np.ndarray) and y.dtype == np.int32 and y.ndim == 1 and y.flags.c_contiguous):
                self.explicit_targets = _to_i32_1d(y)
            if self.explicit_targets.shape[0] != self.tokens.shape[0]:
                raise ValueError(
                    f"explicit_targets length ({self.explicit_targets.shape[0]}) must match "
                    f"tokens length ({self.tokens.shape[0]})"
                )

    @property
    def length(self) -> int:
        return int(self.tokens.shape[0])

    def slice(self, start: int, end: int) -> PackedDoc:
        return PackedDoc(
            tokens=self.tokens[start:end],
            loss_mask=self.loss_mask[start:end] if self.loss_mask is not None else None,
            explicit_targets=self.explicit_targets[start:end] if self.explicit_targets is not None else None,
        )

    @classmethod
    def from_sft_pair(
        cls,
        prompt_ids: Sequence[int] | np.ndarray,
        completion_ids: Sequence[int] | np.ndarray,
    ) -> PackedDoc | None:
        """Build an SFT-masked PackedDoc from `(prompt_ids, completion_ids)`, or None if empty."""
        p = _to_i32_1d(prompt_ids)
        c = _to_i32_1d(completion_ids)
        total = p.shape[0] + c.shape[0]
        if total == 0:
            return None
        tokens = np.empty(total, dtype=np.int32)
        mask = np.zeros(total, dtype=np.bool_)
        if p.shape[0] > 0:
            tokens[: p.shape[0]] = p
        if c.shape[0] > 0:
            tokens[p.shape[0] :] = c
            mask[p.shape[0] :] = True
        return cls(tokens=tokens, loss_mask=mask)

    def to_state(self) -> dict[str, Any]:
        return {
            "t": self.tokens.tolist(),
            "m": self.loss_mask.tolist() if self.loss_mask is not None else None,
            "y": self.explicit_targets.tolist() if self.explicit_targets is not None else None,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> PackedDoc:
        return cls(
            tokens=np.asarray(state["t"], dtype=np.int32),
            loss_mask=np.asarray(state["m"], dtype=np.bool_) if state.get("m") is not None else None,
            explicit_targets=np.asarray(state["y"], dtype=np.int32) if state.get("y") is not None else None,
        )


@dataclass(slots=True)
class PackerStats:
    """Cumulative utilization and document accounting for StreamingBinPacker."""

    docs_in: int = 0
    segments_in: int = 0
    tokens_in: int = 0
    bins_out: int = 0
    capacity_out: int = 0
    real_tokens_out: int = 0
    loss_tokens_out: int = 0

    @property
    def utilization(self) -> float:
        return (self.real_tokens_out / self.capacity_out) if self.capacity_out > 0 else 0.0

    @property
    def loss_density(self) -> float:
        return (self.loss_tokens_out / self.capacity_out) if self.capacity_out > 0 else 0.0

    def copy(self) -> PackerStats:
        return PackerStats(
            docs_in=self.docs_in,
            segments_in=self.segments_in,
            tokens_in=self.tokens_in,
            bins_out=self.bins_out,
            capacity_out=self.capacity_out,
            real_tokens_out=self.real_tokens_out,
            loss_tokens_out=self.loss_tokens_out,
        )

    def to_state(self) -> dict[str, int]:
        return {
            "docs_in": self.docs_in,
            "segments_in": self.segments_in,
            "tokens_in": self.tokens_in,
            "bins_out": self.bins_out,
            "capacity_out": self.capacity_out,
            "real_tokens_out": self.real_tokens_out,
            "loss_tokens_out": self.loss_tokens_out,
        }

    @classmethod
    def from_state(cls, state: dict[str, Any]) -> PackerStats:
        return cls(
            docs_in=int(state.get("docs_in", 0)),
            segments_in=int(state.get("segments_in", 0)),
            tokens_in=int(state.get("tokens_in", 0)),
            bins_out=int(state.get("bins_out", 0)),
            capacity_out=int(state.get("capacity_out", 0)),
            real_tokens_out=int(state.get("real_tokens_out", 0)),
            loss_tokens_out=int(state.get("loss_tokens_out", 0)),
        )


class PackedBatch(Mapping[str, Any]):
    """Static-shape packed batch supporting both attribute access and `model.fwd_bwd(**batch)` unpacking.

    Keys exposed via Mapping protocol: ("tokens", "targets", "pos", "cu_seqlens").
    When yielded by a ring-buffered PackedDataLoader with `copy_batches=False`, the underlying buffers
    are owned by the ring slot and remain valid until the next iterator step; call `.clone()` to retain
    an independent copy across steps.
    """

    __slots__ = (
        "tokens",
        "targets",
        "pos",
        "cu_seqlens",
        "num_docs",
        "num_tokens",
        "num_loss_tokens",
        "seq_len",
        "max_docs",
        "is_gpu",
        "slot_index",
    )

    def __init__(
        self,
        tokens: Any,
        targets: Any,
        pos: Any,
        cu_seqlens: Any,
        *,
        num_docs: int,
        num_tokens: int,
        num_loss_tokens: int,
        seq_len: int,
        max_docs: int,
        is_gpu: bool = False,
        slot_index: int = -1,
    ) -> None:
        self.tokens = tokens
        self.targets = targets
        self.pos = pos
        self.cu_seqlens = cu_seqlens
        self.num_docs = int(num_docs)
        self.num_tokens = int(num_tokens)
        self.num_loss_tokens = int(num_loss_tokens)
        self.seq_len = int(seq_len)
        self.max_docs = int(max_docs)
        self.is_gpu = bool(is_gpu)
        self.slot_index = int(slot_index)

    @property
    def utilization(self) -> float:
        return self.num_tokens / self.seq_len if self.seq_len > 0 else 0.0

    @property
    def loss_density(self) -> float:
        return self.num_loss_tokens / self.seq_len if self.seq_len > 0 else 0.0

    def __getitem__(self, key: str) -> Any:
        if key == "tokens":
            return self.tokens
        if key == "targets":
            return self.targets
        if key == "pos":
            return self.pos
        if key == "cu_seqlens":
            return self.cu_seqlens
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(_BATCH_KEYS)

    def __len__(self) -> int:
        return 4

    def keys(self):  # type: ignore[override]
        return _BATCH_KEYS

    def as_dict(self) -> dict[str, Any]:
        return {
            "tokens": self.tokens,
            "targets": self.targets,
            "pos": self.pos,
            "cu_seqlens": self.cu_seqlens,
        }

    def clone(self) -> PackedBatch:
        """Return an independent copy of this batch (detached from any ring-buffer slot)."""
        if self.is_gpu:
            from modeltape.runtime.cuda_driver import CudaDriver
            from modeltape.runtime.tensor import GpuTensor

            drv = CudaDriver.get()
            copies = []
            for name, src in (
                ("tokens", self.tokens),
                ("targets", self.targets),
                ("pos", self.pos),
                ("cu_seqlens", self.cu_seqlens),
            ):
                dst = GpuTensor.alloc(src.shape, src.dtype, name=name)
                drv.memcpy_d2d_async(dst.ptr, src.ptr, src.nbytes, None)
                copies.append(dst)
            drv.ctx_sync()
            return PackedBatch(
                copies[0],
                copies[1],
                copies[2],
                copies[3],
                num_docs=self.num_docs,
                num_tokens=self.num_tokens,
                num_loss_tokens=self.num_loss_tokens,
                seq_len=self.seq_len,
                max_docs=self.max_docs,
                is_gpu=True,
                slot_index=-1,
            )
        return PackedBatch(
            np.array(self.tokens, dtype=np.int32, copy=True),
            np.array(self.targets, dtype=np.int32, copy=True),
            np.array(self.pos, dtype=np.int32, copy=True),
            np.array(self.cu_seqlens, dtype=np.int32, copy=True),
            num_docs=self.num_docs,
            num_tokens=self.num_tokens,
            num_loss_tokens=self.num_loss_tokens,
            seq_len=self.seq_len,
            max_docs=self.max_docs,
            is_gpu=False,
            slot_index=-1,
        )

    def to_numpy(self) -> PackedBatch:
        """Return a CPU numpy copy of this batch."""
        if not self.is_gpu:
            return self.clone()
        return PackedBatch(
            self.tokens.to_numpy(),
            self.targets.to_numpy(),
            self.pos.to_numpy(),
            self.cu_seqlens.to_numpy(),
            num_docs=self.num_docs,
            num_tokens=self.num_tokens,
            num_loss_tokens=self.num_loss_tokens,
            seq_len=self.seq_len,
            max_docs=self.max_docs,
            is_gpu=False,
            slot_index=-1,
        )

    def to_gpu(self) -> PackedBatch:
        """Return a GpuTensor-backed copy (or self if already on GPU)."""
        if self.is_gpu:
            return self
        from modeltape.runtime.tensor import GpuTensor

        return PackedBatch(
            GpuTensor.from_numpy(self.tokens, dtype="i32", name="tokens"),
            GpuTensor.from_numpy(self.targets, dtype="i32", name="targets"),
            GpuTensor.from_numpy(self.pos, dtype="i32", name="pos"),
            GpuTensor.from_numpy(self.cu_seqlens, dtype="i32", name="cu_seqlens"),
            num_docs=self.num_docs,
            num_tokens=self.num_tokens,
            num_loss_tokens=self.num_loss_tokens,
            seq_len=self.seq_len,
            max_docs=self.max_docs,
            is_gpu=True,
            slot_index=-1,
        )

    def __repr__(self) -> str:
        dev = "cuda" if self.is_gpu else "cpu"
        return (
            f"PackedBatch(seq_len={self.seq_len}, docs={self.num_docs}/{self.max_docs}, "
            f"util={self.utilization * 100:.2f}%, loss_toks={self.num_loss_tokens}, device={dev})"
        )


@dataclass(slots=True)
class _OpenBin:
    docs: list[PackedDoc]
    used: int
    seq_len: int

    @property
    def remaining(self) -> int:
        return self.seq_len - self.used


@dataclass(slots=True)
class PackerSnapshot:
    """Zero-array-copy lightweight snapshot of StreamingBinPacker state for exact async resume."""

    doc_buffer: tuple[PackedDoc, ...]
    open_bins: tuple[tuple[PackedDoc, ...], ...]
    ready_bins: tuple[tuple[PackedDoc, ...], ...]
    stats: PackerStats

    def to_state_dict(self) -> dict[str, Any]:
        return {
            "doc_buffer": [d.to_state() for d in self.doc_buffer],
            "open_bins": [[d.to_state() for d in b] for b in self.open_bins],
            "ready_bins": [[d.to_state() for d in b] for b in self.ready_bins],
            "stats": self.stats.to_state(),
        }
