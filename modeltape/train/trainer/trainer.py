"""User-controlled, zero-PyTorch `Trainer` coordinator built atop `modeltape.train` primitives.

Keeps training control flow in plain Python (no callback hell), while abstracting away:
  - Single-slab GPU gradient accumulation (`GradAccumulator`, supports dynamic `batch_size`)
  - Global L2 grad norm clipping + NaN/Inf skip protection (`NonFiniteGradGuard`)
  - Auto-resume & async NVMe checkpointing (`AsyncCheckpointer` / `load_checkpoint`)
  - Dual TensorBoard `.tfevents` + JSONL scalar logging (`ScalarLogger`)
  - On-demand zero-overhead hardware `cuEvent` XProf tracing (`t.profile()`)
  - Divergence detection & clean checkpoint rollback (`t.diverged()` / `t.restore()`)
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from modeltape.train.checkpoint import (
    AsyncCheckpointer,
    find_latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from modeltape.train.eval import eval_loss
from modeltape.train.grad import GradAccumulator, NonFiniteGradGuard
from modeltape.train.logger import ScalarLogger
from modeltape.train.param_groups import ParamGroup, trainable_params
from modeltape.train.trainer.state import (
    DivergenceMonitor,
    LoaderCursor,
    ProfilerArm,
    SignalGuard,
    extract_batch_tokens,
    extract_loss_and_aux,
    resolve_resume_path,
)


class Trainer:
    """Thin stateful training coordinator that leaves loop control flow in user Python.

    Example:
        with Trainer(model, opt, train_loader=dl, val_loader=val_dl, logdir="./runs") as t:
            while t.running:
                metrics = t.step(batch_size=32)
                t.log(metrics, stage="train")
                if t.diverged():
                    t.restore(restore_dataloader=False)
                if t.interleaved_step(500):
                    t.log(t.eval(batch_size=32), stage="val")
                    t.checkpoint()
                if t.interleaved_step(1000):
                    t.profile()
                if t.global_step(50_000):
                    t.shutdown()
    """

    def __init__(
        self,
        model: Any,
        optimizer: Any,
        *,
        train_loader: Any = None,
        val_loader: Any = None,
        scheduler: Any = None,
        param_groups: Sequence[ParamGroup] | None = None,
        logdir: str | Path | None = None,
        run_name: str | None = None,
        checkpoint_dir: str | Path | None = None,
        resume: bool | str | Path = "auto",
        max_grad_norm: float | None = 1.0,
        grad_accum_dtype: str = "f32",
        max_checkpoints: int | None = 3,
        enable_tb: bool = True,
        enable_jsonl: bool = True,
        ema_beta: float = 0.95,
        catch_signals: bool = True,
        strict_spills: bool = True,
        rng: Any = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.scheduler = scheduler
        self.param_groups: list[ParamGroup] | None = list(param_groups) if param_groups is not None else None
        self.logdir: Path | None = Path(logdir) if logdir is not None else None
        self.run_name = run_name
        self.checkpoint_dir: Path | None = Path(checkpoint_dir) if checkpoint_dir is not None else None
        self.resume = resume
        self.grad_accum_dtype = grad_accum_dtype
        self.max_checkpoints = max_checkpoints
        self.enable_tb = bool(enable_tb)
        self.enable_jsonl = bool(enable_jsonl)
        self.catch_signals = bool(catch_signals)
        self.strict_spills = bool(strict_spills)
        self.rng = rng

        self._active_params = (
            trainable_params(self.param_groups) if self.param_groups is not None else list(optimizer.params)
        )
        self.guard = NonFiniteGradGuard(max_norm=max_grad_norm, strict_spills=strict_spills)
        self._div = DivergenceMonitor(ema_beta=ema_beta)
        self._profiler = ProfilerArm(model, optimizer, self.logdir, run_name)
        self._signals = SignalGuard(self._on_signal_stop)

        self.logger: ScalarLogger | None = None
        self._checkpointer: AsyncCheckpointer | None = None
        self._accum: GradAccumulator | None = None
        self._cursor = LoaderCursor()

        self.running: bool = True
        self.current_step: int = 0
        self.tokens_seen: int = 0
        self.last_batch: Any = None
        self.last_metrics: dict[str, float] = {}
        self.resumed_from: Path | None = None
        self._stepped_this_iter: bool = False
        self._entered: bool = False
        self._closed: bool = False

    def __enter__(self) -> Trainer:
        if self._entered:
            return self
        self._entered = True
        self._closed = False
        self.running = True

        if self.logdir is not None:
            self.logger = ScalarLogger(
                self.logdir,
                run_name=self.run_name,
                enable_tb=self.enable_tb,
                enable_jsonl=self.enable_jsonl,
            )
        if self.catch_signals:
            self._signals.install()

        resume_path = resolve_resume_path(self.resume, self.checkpoint_dir)
        if resume_path is not None:
            self.restore(resume_path, restore_dataloader=True, restore_rng=True)
            self.resumed_from = resume_path
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _on_signal_stop(self) -> None:
        self.running = False

    def _ensure_checkpointer(self) -> AsyncCheckpointer:
        if self._checkpointer is None:
            self._checkpointer = AsyncCheckpointer(max_to_keep=self.max_checkpoints)
        return self._checkpointer

    def _ensure_accum(self, batch_size: int) -> GradAccumulator | None:
        if batch_size <= 1:
            return None
        if self._accum is None:
            self._accum = GradAccumulator(
                self._active_params,
                accum_steps=batch_size,
                average=True,
                accum_dtype=self.grad_accum_dtype,
                strict_spills=self.strict_spills,
            )
        else:
            if self._accum.micro_step != 0:
                self._accum.reset()
            self._accum.set_accum_steps(batch_size)
        return self._accum

    def step(self, batch_size: int = 1, *, loader: Any = None) -> dict[str, float]:
        """Run `batch_size` micro-batches, clip + NaN-guard grads, step scheduler & optimizer."""
        bs = int(batch_size)
        if bs < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        src_loader = self.train_loader if loader is None else loader
        if src_loader is None:
            raise ValueError("No train_loader provided to Trainer(...) or t.step(loader=...)")

        self._stepped_this_iter = False
        t_step0 = time.perf_counter()
        accum = self._ensure_accum(bs)
        profile_armed = self._profiler.is_armed

        loss_sum = 0.0
        aux_sums: dict[str, float] = {}
        step_tokens = 0
        micro_done = 0
        exhausted = False

        for m in range(bs):
            try:
                batch, dl_wait_ms = self._cursor.next_batch(src_loader)
            except StopIteration:
                exhausted = True
                break

            self.last_batch = batch
            step_tokens += extract_batch_tokens(batch)
            is_profiled = profile_armed and (m == bs - 1)
            if is_profiled:
                self._profiler.attach_for_microstep(dataloader_wait_ms=dl_wait_ms, batch=batch)
            try:
                out = self.model.fwd_bwd(**batch)
            finally:
                if is_profiled:
                    self._profiler.detach_after_microstep()

            lv, extras = extract_loss_and_aux(out)
            loss_sum += lv
            for ek, ev in extras.items():
                aux_sums[ek] = aux_sums.get(ek, 0.0) + ev
            micro_done += 1
            if accum is not None:
                accum.accumulate(sync=False)

        if micro_done == 0:
            self.running = False
            self._div.reason = None
            return {"loss": 0.0, "grad_norm": 0.0, "lr": float(self.optimizer.lr), "skipped": 1.0, "tokens": 0.0, "step_ms": 0.0, "tok_s": 0.0}

        if accum is not None and micro_done < bs:
            accum.finalize(scale=1.0 / micro_done, sync=False)

        mean_loss = loss_sum / micro_done
        t_opt0 = time.perf_counter() if profile_armed else 0.0
        report = self.guard.step(
            self.optimizer, self._active_params, param_groups=self.param_groups, scheduler=self.scheduler
        )
        opt_ms = ((time.perf_counter() - t_opt0) * 1000.0) if profile_armed else 0.0
        eff_lr = float(report.lr) if report.lr is not None else float(self.optimizer.lr)

        if report.stepped:
            self.current_step += 1
            self.tokens_seen += step_tokens
            self._stepped_this_iter = True
        if profile_armed:
            self._profiler.finish_step(optimizer_ms=opt_ms)
        if exhausted:
            self.running = False

        self._div.observe(
            loss=mean_loss, grad_norm=report.grad_norm, skipped=not report.stepped, consecutive_skips=self.guard.consecutive_skips
        )
        step_ms = (time.perf_counter() - t_step0) * 1000.0
        tok_s = (step_tokens / (step_ms / 1000.0)) if (step_ms > 0.0 and step_tokens > 0) else 0.0
        metrics: dict[str, float] = {
            "loss": mean_loss, "grad_norm": report.grad_norm, "lr": eff_lr,
            "skipped": 0.0 if report.stepped else 1.0, "tokens": float(step_tokens), "step_ms": step_ms, "tok_s": tok_s,
        }
        for ek, esum in aux_sums.items():
            metrics[ek] = esum / micro_done
        self.last_metrics = metrics
        return metrics

    def eval(
        self,
        batch_size: int = 1,
        *,
        loader: Any = None,
        preserve_grads: bool = True,
        preserve_buffers: bool = True,
    ) -> dict[str, float]:
        """Run forward-only validation over `batch_size` batches without mutating grads or buffers."""
        bs = int(batch_size)
        if bs < 1:
            raise ValueError(f"eval batch_size must be >= 1, got {batch_size}")
        src_loader = self.val_loader if loader is None else loader
        if src_loader is None:
            raise ValueError("No val_loader provided to Trainer(...) or t.eval(loader=...)")

        return eval_loss(
            self.model,
            src_loader,
            max_steps=bs,
            preserve_grads=preserve_grads,
            preserve_buffers=preserve_buffers,
        ).to_metrics()

    def log(
        self,
        metrics: Mapping[str, float | int],
        *,
        stage: str | None = "train",
        step: int | None = None,
    ) -> None:
        """Log metrics grouped under `{stage}/*` in TensorBoard `.tfevents` and JSONL."""
        if self.logger is None or not metrics:
            return
        self.logger.log(metrics, step=self.current_step if step is None else int(step), stage=stage)

    def interleaved_step(self, step: int, *, offset: int = 0) -> bool:
        """Idempotent cadence check (`current_step % step == 0`); never fires on skipped steps."""
        every = int(step)
        if every < 1:
            raise ValueError(f"interleaved_step interval must be >= 1, got {step}")
        off = int(offset)
        if not self._stepped_this_iter or self.current_step <= 0 or self.current_step < off:
            return False
        return ((self.current_step - off) % every) == 0

    def global_step(self, target: int) -> bool:
        """Return True once `current_step >= target`."""
        return self.current_step >= int(target)

    def diverged(
        self,
        *,
        max_consecutive_skips: int = 1,
        max_loss: float | None = None,
        spike_factor: float | None = None,
        spike_warmup: int = 20,
        max_grad_norm: float | None = None,
    ) -> bool:
        """Return True on NaN/Inf loss or grad (or optional loss/spike/grad-norm criteria)."""
        return self._div.check(
            max_consecutive_skips=max_consecutive_skips,
            max_loss=max_loss,
            spike_factor=spike_factor,
            spike_warmup=spike_warmup,
            max_grad_norm=max_grad_norm,
        )

    @property
    def divergence_reason(self) -> str | None:
        return self._div.reason

    @property
    def last_step_skipped(self) -> bool:
        return self._div.last_skipped

    @property
    def last_profile_path(self) -> Path | None:
        return self._profiler.last_saved_path

    def profile(
        self,
        steps: int = 1,
        *,
        logdir: str | Path | None = None,
        run_name: str | None = None,
    ) -> None:
        """Arm hardware cuEvent XProf profiling for the next `steps` `t.step()` call(s)."""
        self._profiler.arm(steps=steps, logdir=logdir, run_name=run_name, dataloader=self.train_loader)

    def checkpoint(
        self,
        dir: str | Path | None = None,
        *,
        name: str | None = None,
        async_save: bool = True,
        extra: Mapping[str, Any] | None = None,
    ) -> Path:
        """Save complete resumable training state asynchronously (default) or synchronously."""
        base = Path(dir) if dir is not None else self.checkpoint_dir
        if base is None:
            raise ValueError("Trainer.checkpoint() requires `dir=...` or `checkpoint_dir` on Trainer(...)")
        leaf = name if name is not None else f"step_{self.current_step:07d}"
        dst = base / leaf

        payload_extra: dict[str, Any] = dict(extra) if extra else {}
        payload_extra["trainer"] = {
            "current_step": self.current_step,
            "tokens_seen": self.tokens_seen,
            "guard": self.guard.state_dict(),
            "divergence": self._div.state_dict(),
        }
        kwargs = dict(
            model=self.model,
            optimizer=self.optimizer,
            scheduler=self.scheduler,
            dataloader=self.train_loader,
            step=self.current_step,
            rng=self.rng,
            extra=payload_extra,
        )
        if async_save:
            return self._ensure_checkpointer().save(dst, **kwargs)
        if self._checkpointer is not None:
            self._checkpointer.wait()
        return save_checkpoint(dst, **kwargs)

    def restore(
        self,
        path: str | Path | None = None,
        *,
        restore_dataloader: bool = True,
        restore_rng: bool = True,
        strict: bool = True,
    ) -> dict[str, Any]:
        """Restore training state from `path` (or latest checkpoint in `checkpoint_dir`)."""
        if self._checkpointer is not None:
            self._checkpointer.wait()

        target = path if path is not None else self.checkpoint_dir
        if target is None:
            raise ValueError("Trainer.restore() requires `path=...` or `checkpoint_dir` on Trainer(...)")
        ckpt_path = find_latest_checkpoint(target)
        if ckpt_path is None:
            raise FileNotFoundError(f"No checkpoint found at {target}")

        meta = load_checkpoint(
            ckpt_path,
            model=self.model, optimizer=self.optimizer, scheduler=self.scheduler,
            dataloader=self.train_loader if restore_dataloader else None,
            rng=self.rng, restore_rng=restore_rng, strict=strict,
        )

        tr_meta = (meta.get("extra") or {}).get("trainer") or {}
        self.current_step = int(tr_meta.get("current_step", meta.get("step", 0)))
        self.tokens_seen = int(tr_meta.get("tokens_seen", 0))
        if "guard" in tr_meta:
            self.guard.load_state_dict(tr_meta["guard"])
        self._div.load_state_dict(tr_meta.get("divergence"))
        self._div.reset_step_flags()
        self._stepped_this_iter = False

        if restore_dataloader and self.train_loader is not None:
            self._cursor.reset(self.train_loader)
        return meta

    def shutdown(self) -> None:
        """Stop the loop cleanly and flush any pending async checkpoints, logs, and profile traces."""
        self.running = False
        if self._checkpointer is not None:
            self._checkpointer.wait()
        self._profiler.close()
        if self.logger is not None:
            self.logger.flush()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self.running = False
        err: BaseException | None = None
        for fn in (
            self._profiler.close,
            self._checkpointer.close if self._checkpointer is not None else None,
            self.logger.close if self.logger is not None else None,
            self._accum.close if self._accum is not None else None,
            self._signals.uninstall,
        ):
            if fn is None:
                continue
            try:
                fn()
            except BaseException as exc:
                err = err or exc
        self._checkpointer = None
        self.logger = None
        self._accum = None
        if err is not None:
            raise err
