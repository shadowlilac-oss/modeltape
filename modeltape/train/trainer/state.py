"""Internal stateful helpers for `Trainer`: divergence monitoring, profiler arming, and signal safety."""

from __future__ import annotations

import math
import signal
import threading
import time
from pathlib import Path
from typing import Any

from modeltape.train.checkpoint import find_latest_checkpoint


class DivergenceMonitor:
    """Tracks step health (NaN/Inf loss, consecutive grad skips, EMA loss spikes) with zero GPU overhead."""

    def __init__(self, *, ema_beta: float = 0.95) -> None:
        if not (0.0 <= ema_beta < 1.0):
            raise ValueError(f"ema_beta must be in [0, 1), got {ema_beta}")
        self.ema_beta = float(ema_beta)
        self.ema_loss: float | None = None
        self.prev_ema_loss: float | None = None
        self.ema_steps: int = 0
        self.last_loss: float = 0.0
        self.last_grad_norm: float = 0.0
        self.last_skipped: bool = False
        self.consecutive_skips: int = 0
        self.has_step: bool = False
        self.reason: str | None = None

    def observe(
        self,
        *,
        loss: float,
        grad_norm: float,
        skipped: bool,
        consecutive_skips: int,
    ) -> None:
        """Record latest step scalars; preserves pre-step EMA so spike detection compares cleanly."""
        self.has_step = True
        self.last_loss = float(loss)
        self.last_grad_norm = float(grad_norm)
        self.last_skipped = bool(skipped)
        self.consecutive_skips = int(consecutive_skips)
        self.prev_ema_loss = self.ema_loss
        self.reason = None

        if (not skipped) and math.isfinite(self.last_loss):
            if self.ema_loss is None:
                self.ema_loss = self.last_loss
            else:
                b = self.ema_beta
                self.ema_loss = b * self.ema_loss + (1.0 - b) * self.last_loss
            self.ema_steps += 1

    def check(
        self,
        *,
        max_consecutive_skips: int = 1,
        max_loss: float | None = None,
        spike_factor: float | None = None,
        spike_warmup: int = 20,
        max_grad_norm: float | None = None,
    ) -> bool:
        """Evaluate whether the latest step indicates divergence; populates `self.reason`."""
        self.reason = None
        if not self.has_step:
            return False

        if not math.isfinite(self.last_loss):
            self.reason = f"non_finite_loss({self.last_loss})"
            return True

        if max_consecutive_skips >= 1 and self.consecutive_skips >= max_consecutive_skips:
            self.reason = f"non_finite_grad(consecutive_skips={self.consecutive_skips})"
            return True

        if max_loss is not None and self.last_loss > float(max_loss):
            self.reason = f"loss_exceeded({self.last_loss:.4f} > {float(max_loss):.4f})"
            return True

        if (
            spike_factor is not None
            and self.prev_ema_loss is not None
            and self.prev_ema_loss > 0.0
            and self.ema_steps >= int(spike_warmup)
            and self.last_loss > float(spike_factor) * self.prev_ema_loss
        ):
            self.reason = (
                f"loss_spike({self.last_loss:.4f} > {float(spike_factor):.2f}x ema {self.prev_ema_loss:.4f})"
            )
            return True

        if (
            max_grad_norm is not None
            and math.isfinite(self.last_grad_norm)
            and self.last_grad_norm > float(max_grad_norm)
        ):
            self.reason = f"grad_norm_exceeded({self.last_grad_norm:.4f} > {float(max_grad_norm):.4f})"
            return True

        return False

    def reset_step_flags(self) -> None:
        """Clear transient per-step failure flags after a checkpoint rollback."""
        self.last_skipped = False
        self.consecutive_skips = 0
        self.reason = None

    def state_dict(self) -> dict[str, Any]:
        return {
            "ema_beta": self.ema_beta,
            "ema_loss": self.ema_loss if (self.ema_loss is not None and math.isfinite(self.ema_loss)) else None,
            "ema_steps": self.ema_steps,
        }

    def load_state_dict(self, state: dict[str, Any] | None) -> None:
        if not state:
            return
        if "ema_beta" in state:
            self.ema_beta = float(state["ema_beta"])
        el = state.get("ema_loss")
        self.ema_loss = None if el is None else float(el)
        self.prev_ema_loss = self.ema_loss
        self.ema_steps = int(state.get("ema_steps", 0))
        self.reset_step_flags()


class ProfilerArm:
    """Manages plain `t.profile(steps=N)` arming over `ProfileSession` with 0 overhead on normal steps."""

    def __init__(self, model: Any, optimizer: Any, default_logdir: Path | None, default_run_name: str | None) -> None:
        self._model = model
        self._optimizer = optimizer
        self._default_logdir = default_logdir
        self._default_run_name = default_run_name
        self._remaining: int = 0
        self._session: Any = None
        self.last_saved_path: Path | None = None

    @property
    def is_armed(self) -> bool:
        return self._remaining > 0

    def arm(
        self,
        steps: int = 1,
        *,
        logdir: str | Path | None = None,
        run_name: str | None = None,
        dataloader: Any = None,
    ) -> None:
        n = int(steps)
        if n < 1:
            raise ValueError(f"profile steps must be >= 1, got {steps}")
        target_dir = Path(logdir) if logdir is not None else self._default_logdir
        if target_dir is None:
            raise ValueError("Trainer.profile() requires `logdir` either on Trainer(...) or passed to t.profile(logdir=...)")

        if self._session is None:
            from modeltape.profile.session import ProfileSession

            self._session = ProfileSession(
                self._model,
                target_dir,
                steps=None,
                dataloader=dataloader,
                optimizer=self._optimizer,
                run_name=run_name or self._default_run_name,
                auto_save=True,
            )
        self._remaining += n

    def attach_for_microstep(self, *, dataloader_wait_ms: float = 0.0, batch: Any = None) -> None:
        """Attach hardware cuEvent hooks strictly for the profiled micro-step via ProfileSession."""
        if self._session is None:
            return
        self._session.attach_gpu()
        self._session.record_dataloader_wait(dataloader_wait_ms, batch=batch)

    def detach_after_microstep(self) -> None:
        if self._session is not None:
            self._session.detach_gpu()

    def finish_step(self, *, optimizer_ms: float = 0.0) -> Path | None:
        """Record optimizer duration, decrement remaining armed steps, and flush when complete."""
        self.detach_after_microstep()
        if self._session is None:
            self._remaining = 0
            return None
        if optimizer_ms > 0.0:
            self._session.record_optimizer_step(optimizer_ms)
        self._remaining = max(0, self._remaining - 1)
        if self._remaining == 0:
            return self.close()
        return None

    def close(self) -> Path | None:
        sess = self._session
        self._session = None
        self._remaining = 0
        if sess is None:
            return None
        saved = sess.close(save=True, only_if_recorded=True)
        if saved is not None:
            self.last_saved_path = saved
        return saved


class SignalGuard:
    """Installs graceful SIGINT/SIGTERM handling on main thread; second signal raises normally."""

    def __init__(self, on_stop: Any) -> None:
        self._on_stop = on_stop
        self._prev: dict[int, Any] = {}
        self._triggered = False

    def install(self) -> None:
        if threading.current_thread() is not threading.main_thread():
            return
        sigs = [signal.SIGINT]
        if hasattr(signal, "SIGTERM"):
            sigs.append(signal.SIGTERM)

        def _handler(signum: int, frame: Any) -> None:
            if self._triggered:
                prev = self._prev.get(signum)
                if callable(prev):
                    prev(signum, frame)
                raise KeyboardInterrupt
            self._triggered = True
            self._on_stop()

        for sig in sigs:
            try:
                self._prev[sig] = signal.getsignal(sig)
                signal.signal(sig, _handler)
            except (OSError, ValueError):
                pass

    def uninstall(self) -> None:
        for sig, prev in self._prev.items():
            try:
                signal.signal(sig, prev)
            except (OSError, ValueError):
                pass
        self._prev.clear()
        self._triggered = False


def resolve_resume_path(resume: bool | str | Path, checkpoint_dir: Path | None) -> Path | None:
    """Resolve `resume` ('auto' | True | False | path) into an existing checkpoint dir or None."""
    if resume is False:
        return None
    if resume is True:
        if checkpoint_dir is None:
            raise ValueError("resume=True requires `checkpoint_dir` to be set")
        found = find_latest_checkpoint(checkpoint_dir)
        if found is None:
            raise FileNotFoundError(f"resume=True requested but no checkpoint found in {checkpoint_dir}")
        return found
    if isinstance(resume, str) and resume.lower() == "auto":
        return find_latest_checkpoint(checkpoint_dir) if checkpoint_dir is not None else None
    p = Path(resume)
    if not (p / "train_state.json").is_file():
        raise FileNotFoundError(f"Checkpoint manifest not found at {p / 'train_state.json'}")
    return p


def extract_batch_tokens(batch: Any) -> int:
    """Fast token count extraction without forcing GPU->CPU transfers."""
    n_tok = getattr(batch, "num_tokens", None)
    if n_tok is not None:
        return int(n_tok)
    if isinstance(batch, dict) and "tokens" in batch:
        toks = batch["tokens"]
        if hasattr(toks, "numel"):
            return int(toks.numel)
        if hasattr(toks, "size"):
            return int(toks.size)
        try:
            return len(toks)
        except TypeError:
            pass
    return 0


def extract_loss_and_aux(out: Any) -> tuple[float, dict[str, float]]:
    """Extract primary scalar loss and any extra 1-element scalar outputs from `model.fwd_bwd(...)`."""
    extras: dict[str, float] = {}
    if isinstance(out, tuple):
        loss_t = out[0]
        for idx, extra_t in enumerate(out[1:], start=1):
            if hasattr(extra_t, "numel") and int(extra_t.numel) == 1:
                extras[f"aux_{idx}"] = float(extra_t.item())
    else:
        loss_t = out
    loss_val = float(loss_t.item()) if hasattr(loss_t, "item") else float(loss_t)
    return loss_val, extras


class LoaderCursor:
    """Caches active iterators per dataloader instance and measures host wait latency."""

    def __init__(self) -> None:
        self._iters: dict[int, tuple[Any, Any]] = {}

    def next_batch(self, loader: Any) -> tuple[Any, float]:
        key = id(loader)
        entry = self._iters.get(key)
        if entry is None or entry[0] is not loader:
            it = iter(loader)
            self._iters[key] = (loader, it)
        else:
            it = entry[1]
        t0 = time.perf_counter()
        batch = next(it)
        return batch, (time.perf_counter() - t0) * 1000.0

    def reset(self, loader: Any | None = None) -> None:
        if loader is None:
            self._iters.clear()
        else:
            self._iters.pop(id(loader), None)

