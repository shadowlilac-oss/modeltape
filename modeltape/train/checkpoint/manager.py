"""Public full-state checkpointing (`save_checkpoint`, `load_checkpoint`, `AsyncCheckpointer`).

Atomically saves & restores ALL training state (weights, packed masters `__qdata`/`__qscale`/`__tscale`,
non-grad `model.buffers()`, `QSOAP`/`QAdafactor` states, scheduler(s), `PackedDataLoader`, and RNG).
"""

from __future__ import annotations

import json
import queue
import shutil
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.train.checkpoint.format import (
    StagedCheckpoint,
    abort_staged_checkpoint,
    finalize_staged_checkpoint,
    find_latest_checkpoint,
    from_json_safe,
    restore_rng_state,
)
from modeltape.train.checkpoint.state import (
    restore_model_state,
    restore_optimizer_state,
    stage_training_state,
)


def save_checkpoint(
    ckpt_dir: str | Path,
    *,
    model: Any,
    optimizer: Any = None,
    scheduler: Any = None,
    dataloader: Any = None,
    step: int | None = None,
    rng: Any = None,
    extra: Mapping[str, Any] | None = None,
    max_shard_bytes: int = 5 * 1024 * 1024 * 1024,
) -> Path:
    """Atomically save complete resumable training state to `ckpt_dir` (<= 16 MiB host RAM)."""
    staged = stage_training_state(
        ckpt_dir,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        dataloader=dataloader,
        step=step,
        rng=rng,
        extra=extra,
        max_shard_bytes=max_shard_bytes,
    )
    return finalize_staged_checkpoint(staged)


def load_checkpoint(
    ckpt_dir: str | Path,
    *,
    model: Any = None,
    optimizer: Any = None,
    scheduler: Any = None,
    dataloader: Any = None,
    rng: Any = None,
    restore_rng: bool = True,
    restore_optim_hparams: bool = True,
    strict: bool = True,
) -> dict[str, Any]:
    """Restore full training state from `ckpt_dir` (weights, buffers, optimizer, scheduler, loader, RNG).

    Returns metadata dict containing `step`, `extra`, `saved_at_wall_time`, and `ckpt_dir`.
    """
    cdir = Path(ckpt_dir)
    state_path = cdir / "train_state.json"
    if not state_path.is_file():
        raise FileNotFoundError(f"Checkpoint manifest not found: {state_path}")

    train_state = json.loads(state_path.read_text(encoding="utf-8"))
    drv = CudaDriver.get()

    id_to_pname: dict[int, str] = {}
    if model is not None:
        id_to_pname = restore_model_state(
            cdir, model, train_state.get("model_params", {}), drv, strict=strict
        )

    opt_manifest = train_state.get("optimizer")
    if optimizer is not None and opt_manifest is not None:
        restore_optimizer_state(
            cdir,
            optimizer,
            opt_manifest,
            id_to_pname,
            drv,
            restore_optim_hparams=restore_optim_hparams,
            strict=strict,
        )

    drv.ctx_sync()

    sched_manifest = train_state.get("scheduler")
    if scheduler is not None and sched_manifest is not None:
        skind = sched_manifest.get("kind")
        if skind == "dict" and isinstance(scheduler, Mapping):
            items = sched_manifest.get("items", {})
            for k, sch in scheduler.items():
                if k in items:
                    sch.load_state_dict(from_json_safe(items[k]))
                elif strict:
                    raise KeyError(f"Scheduler {k!r} missing in checkpoint {cdir}")
        elif skind == "single":
            scheduler.load_state_dict(from_json_safe(sched_manifest["state_dict"]))

    dl_state = train_state.get("dataloader")
    if dataloader is not None and dl_state is not None and hasattr(dataloader, "load_state_dict"):
        dataloader.load_state_dict(from_json_safe(dl_state))

    if restore_rng and "rng" in train_state:
        restore_rng_state(train_state["rng"], rng=rng)

    return {
        "step": int(train_state.get("step", 0)),
        "extra": from_json_safe(train_state.get("extra", {})),
        "saved_at_wall_time": train_state.get("saved_at_wall_time"),
        "ckpt_dir": cdir,
    }


class AsyncCheckpointer:
    """Two-phase streaming NVMe checkpointer with O(1) (<= 16 MiB) host RAM and async finalization.

    On `save(...)`:
      1. Waits if a previous background finalization is still active.
      2. Streams GPU tensors directly into temporary NVMe shard `.body` files using a single
         16 MiB scratch buffer with periodic `fdatasync + POSIX_FADV_DONTNEED` (zero data races,
         zero unified-memory RAM spike even when GPU memory is >90% full!).
      3. Hands the disk-backed `StagedCheckpoint` to a dedicated worker thread that asynchronously
         prepends headers via `sendfile`, fsyncs `train_state.json`, atomically swaps into place,
         and prunes old checkpoints while training immediately resumes.
    """

    def __init__(
        self,
        *,
        max_to_keep: int | None = None,
        max_shard_bytes: int = 5 * 1024 * 1024 * 1024,
    ) -> None:
        if max_to_keep is not None and max_to_keep < 1:
            raise ValueError(f"max_to_keep must be >= 1 or None, got {max_to_keep}")
        self.max_to_keep = max_to_keep
        self.max_shard_bytes = max(1, int(max_shard_bytes))

        self._q: queue.Queue[StagedCheckpoint | None] = queue.Queue(maxsize=1)
        self._lock = threading.Lock()
        self._idle = threading.Event()
        self._idle.set()
        self._error: BaseException | None = None
        self._saved_history: list[Path] = []
        self._closed = False

        self.last_saved: Path | None = None
        self.last_stage_ms: float = 0.0
        self.last_write_ms: float = 0.0
        self.num_saved: int = 0

        self._thread = threading.Thread(target=self._worker_loop, name="mt-async-ckpt", daemon=False)
        self._thread.start()

    def _raise_if_error(self) -> None:
        with self._lock:
            err = self._error
            self._error = None
        if err is not None:
            raise err

    def _worker_loop(self) -> None:
        while True:
            staged = self._q.get()
            if staged is None:
                self._q.task_done()
                return
            t0 = time.perf_counter()
            try:
                out_dir = finalize_staged_checkpoint(staged)
                dt_ms = (time.perf_counter() - t0) * 1000.0
                with self._lock:
                    self.last_saved = out_dir
                    self.last_write_ms = dt_ms
                    self.num_saved += 1
                    if out_dir not in self._saved_history:
                        self._saved_history.append(out_dir)
                    if self.max_to_keep is not None:
                        while len(self._saved_history) > self.max_to_keep:
                            old = self._saved_history.pop(0)
                            if old != out_dir and old.exists():
                                shutil.rmtree(old, ignore_errors=True)
            except BaseException as exc:
                abort_staged_checkpoint(staged)
                with self._lock:
                    self._error = exc
            finally:
                self._q.task_done()
                if self._q.empty():
                    self._idle.set()

    def is_busy(self) -> bool:
        return not self._idle.is_set()

    def wait(self, timeout: float | None = None) -> None:
        """Block until any in-flight background checkpoint write completes; re-raises any writer error."""
        if timeout is None:
            self._q.join()
        else:
            if not self._idle.wait(timeout=timeout):
                raise TimeoutError(f"AsyncCheckpointer.wait timed out after {timeout:.2f}s")
        self._raise_if_error()

    def save(
        self,
        ckpt_dir: str | Path,
        *,
        model: Any,
        optimizer: Any = None,
        scheduler: Any = None,
        dataloader: Any = None,
        step: int | None = None,
        rng: Any = None,
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """Stream GPU tensors to NVMe `.body` shards (<= 16 MiB RAM) and enqueue async finalization."""
        if self._closed:
            raise RuntimeError("AsyncCheckpointer has been closed")
        self.wait()

        t0 = time.perf_counter()
        staged = stage_training_state(
            ckpt_dir,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            dataloader=dataloader,
            step=step,
            rng=rng,
            extra=extra,
            max_shard_bytes=self.max_shard_bytes,
        )
        self.last_stage_ms = (time.perf_counter() - t0) * 1000.0
        self._idle.clear()
        self._q.put(staged)
        return staged.ckpt_dir

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self.wait()
        finally:
            self._q.put(None)
            self._thread.join(timeout=30.0)

    def __enter__(self) -> AsyncCheckpointer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            if not self._closed:
                self.close()
        except Exception:
            pass


__all__ = [
    "AsyncCheckpointer",
    "find_latest_checkpoint",
    "load_checkpoint",
    "save_checkpoint",
]
