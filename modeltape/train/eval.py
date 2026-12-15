"""Forward-only validation evaluation for modeltape (zero backward pass, zero grad/param mutation).

Future Incremental Decoding Note:
    This module currently runs full-sequence prefill/validation via `Model.forward(**batch)`.
    For autoregressive generation and incremental decode benchmarking in `.tape`, a future
    `DecodeState` can attach persistent KV-cache tensors (`[L, H_kv, max_T, Dh]`) and recurrent
    linear-attention state tensors (e.g., Gated DeltaNet `S: [L, H, Dv, Dk]` and short-conv
    ring buffers) as explicit graph inputs/outputs so token-by-token `T=1` CUDA-graphed decode
    reuses the exact same `Executor.forward` path without recompilation.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from modeltape.runtime.tensor import GpuTensor


@dataclass(frozen=True)
class EvalResult:
    """Summary metrics from forward-only validation."""

    loss: float
    perplexity: float
    mean_batch_loss: float
    num_steps: int
    num_tokens: int
    num_loss_tokens: int
    elapsed_s: float

    def to_metrics(self) -> dict[str, float]:
        """Return canonical scalar metrics dictionary ready for `ScalarLogger.log(..., stage=...)`."""
        return {
            "loss": self.loss,
            "ppl": self.perplexity,
            "mean_batch_loss": self.mean_batch_loss,
            "tokens": float(self.num_tokens),
            "loss_tokens": float(self.num_loss_tokens),
            "eval_ms": self.elapsed_s * 1000.0,
        }


def _find_overlapping_grads(model: Any) -> list[GpuTensor]:
    """Identify `p.grad` tensors whose StaticArena byte range overlaps any forward-node output."""
    ex = getattr(model, "executor", None)
    if ex is None:
        return []
    mp = getattr(model, "mem_plan", None)
    graph = getattr(model, "graph", None)
    if mp is None or graph is None:
        return [p.grad for p in model.params() if p.grad is not None and p.grad.ptr]

    # Collect byte intervals [off, off + size) written during forward nodes
    fwd_intervals: list[tuple[int, int]] = []
    for nd in ex._fwd_nodes:
        for ov in nd.outputs:
            slot = mp.slots.get(ov.id)
            if slot is not None:
                fwd_intervals.append((slot.offset, slot.offset + slot.size_bytes))

    if not fwd_intervals:
        return []

    overlapping: list[GpuTensor] = []
    seen_ptrs: set[int] = set()
    for pname, gv in graph.param_grads.items():
        p = ex.params.get(pname)
        if p is None or p.grad is None or not p.grad.ptr:
            continue
        if p.grad.ptr in seen_ptrs:
            continue
        gslot = mp.slots.get(gv.id)
        if gslot is None:
            overlapping.append(p.grad)
            seen_ptrs.add(p.grad.ptr)
            continue
        g_lo = gslot.offset
        g_hi = gslot.offset + gslot.size_bytes
        for f_lo, f_hi in fwd_intervals:
            if not (g_hi <= f_lo or f_hi <= g_lo):
                overlapping.append(p.grad)
                seen_ptrs.add(p.grad.ptr)
                break
    return overlapping


def _extract_batch_counts(batch: Any, ignore_index: int) -> tuple[int, int]:
    """Return `(num_tokens, num_loss_tokens)` for a PackedBatch or dict batch."""
    n_tok = getattr(batch, "num_tokens", None)
    n_loss = getattr(batch, "num_loss_tokens", None)
    if n_tok is not None and n_loss is not None:
        return int(n_tok), int(n_loss)

    if isinstance(batch, Mapping) and "targets" in batch:
        tgts = batch["targets"]
        if isinstance(tgts, GpuTensor):
            arr = tgts.to_numpy()
        else:
            import numpy as np  # type: ignore

            arr = np.asarray(tgts)
        total = int(arr.size)
        valid = int((arr != ignore_index).sum())
        return total, valid

    return 0, 1


def eval_loss(
    model: Any,
    val_loader: Iterable[Any],
    *,
    max_steps: int | None = None,
    preserve_grads: bool = True,
    preserve_buffers: bool = True,
    ignore_index: int = -100,
) -> EvalResult:
    """Run forward-only validation on `val_loader`, returning exact token-weighted loss & perplexity.

    Guarantees:
      - Runs ONLY `model.forward(...)` (zero backward kernels launched).
      - Never mutates parameters; when `preserve_grads=True` (default), snapshots & restores any
        `p.grad` arena slots overlapped by forward activations so mid-step grads stay bit-identical.
      - When `preserve_buffers=True` (default), snapshots & restores non-grad `model.buffers()`
        (such as MoE dynamic bias `b_rtr`) so evaluation is strictly side-effect free.
    """
    if model.executor is None:
        raise RuntimeError("Cannot run eval_loss on a compile_only Model")
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be >= 0 or None, got {max_steps}")

    saved_grads: list[tuple[GpuTensor, bytes]] = []
    saved_buffers: list[tuple[GpuTensor, bytes]] = []

    if preserve_grads:
        for g in _find_overlapping_grads(model):
            saved_grads.append((g, g.to_bytes()))
    if preserve_buffers:
        for b in model.buffers():
            if b.ptr:
                saved_buffers.append((b, b.to_bytes()))

    input_keys = tuple(model.executor.inputs.keys())
    weighted_loss_sum = 0.0
    batch_loss_sum = 0.0
    total_loss_tokens = 0
    total_tokens = 0
    num_steps = 0
    t0 = time.perf_counter()

    try:
        for batch in val_loader:
            if max_steps is not None and num_steps >= max_steps:
                break

            if isinstance(batch, Mapping):
                feed = {k: batch[k] for k in input_keys if k in batch}
            else:
                feed = {k: getattr(batch, k) for k in input_keys if hasattr(batch, k)}

            out = model.forward(**feed)
            loss_tensor = out[0] if isinstance(out, tuple) else out
            loss_val = float(loss_tensor.item())

            n_tok, n_loss = _extract_batch_counts(batch, ignore_index)
            total_tokens += n_tok
            batch_loss_sum += loss_val
            num_steps += 1
            if n_loss > 0:
                weighted_loss_sum += loss_val * n_loss
                total_loss_tokens += n_loss
    finally:
        for b, raw in saved_buffers:
            b.copy_from_bytes(raw)
        for g, raw in saved_grads:
            g.copy_from_bytes(raw)

    elapsed = time.perf_counter() - t0
    if num_steps == 0:
        mean_loss = float("nan")
        mean_batch = float("nan")
        ppl = float("nan")
    else:
        mean_batch = batch_loss_sum / num_steps
        mean_loss = (weighted_loss_sum / total_loss_tokens) if total_loss_tokens > 0 else mean_batch
        ppl = math.exp(min(mean_loss, 88.0)) if math.isfinite(mean_loss) else float("inf")

    return EvalResult(
        loss=mean_loss,
        perplexity=ppl,
        mean_batch_loss=mean_batch,
        num_steps=num_steps,
        num_tokens=total_tokens,
        num_loss_tokens=total_loss_tokens,
        elapsed_s=elapsed,
    )
