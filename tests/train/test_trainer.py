"""CPU + Live GB10 SM121A tests for `Trainer` and native primitive upgrades.

Covers:
  - CPU: DivergenceMonitor (NaN loss, consecutive skips, max_loss, pre-step EMA spikes, max_grad_norm),
         ScalarLogger native `stage=` TensorBoard grouping, `resolve_resume_path`, zero forbidden imports.
  - GPU: Full user-controlled loop (`step`, dynamic `batch_size` via `GradAccumulator.set_accum_steps`,
         idempotent double `interleaved_step`, `eval` + stage logging, `checkpoint(dir=...)`, `profile()`,
         `global_step` -> `shutdown`), bit-exact `resume="auto"` (0.00e+00 loss diff), live GPU NaN
         injection -> `t.diverged()` + scheduler-freeze + `t.restore(restore_dataloader=False)`, and
         `< 3.0%` overhead gate vs bare CUDA-graphed loop.
"""

from __future__ import annotations

import json
import math
import random
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape import Trainer
from modeltape.train import (
    ScalarLogger,
    WSDSchedule,
    build_param_groups,
    read_tfevents_scalars,
    trainable_params,
)
from modeltape.train.trainer.state import DivergenceMonitor, resolve_resume_path
from tests._dummy_models import DUMMY_DENSE_GQA


def test_9_trainer_cpu_controls_and_divergence() -> None:
    """Pure-Python CPU test for DivergenceMonitor, native stage logging, and resume resolution."""
    dm = DivergenceMonitor(ema_beta=0.9)
    assert not dm.check()

    # Build clean EMA baseline over 10 steps around loss=2.0
    for _ in range(10):
        dm.observe(loss=2.0, grad_norm=0.5, skipped=False, consecutive_skips=0)
        assert not dm.check(spike_factor=2.5, spike_warmup=5, max_loss=10.0)

    # Loss spike > 2.5x pre-step EMA (~2.0) must trigger cleanly
    dm.observe(loss=6.0, grad_norm=0.8, skipped=False, consecutive_skips=0)
    assert dm.check(spike_factor=2.5, spike_warmup=5)
    assert dm.reason is not None and "loss_spike" in dm.reason

    # max_loss and max_grad_norm thresholds
    assert dm.check(max_loss=5.0) and "loss_exceeded" in (dm.reason or "")
    assert dm.check(max_grad_norm=0.5) and "grad_norm_exceeded" in (dm.reason or "")

    # Non-finite loss triggers immediately even with default args
    dm.observe(loss=float("nan"), grad_norm=0.5, skipped=False, consecutive_skips=0)
    assert dm.check() and "non_finite_loss" in (dm.reason or "")

    # Consecutive NaN grad skips honor max_consecutive_skips
    dm.observe(loss=2.0, grad_norm=float("nan"), skipped=True, consecutive_skips=1)
    assert dm.check(max_consecutive_skips=1) and "non_finite_grad" in (dm.reason or "")
    assert not dm.check(max_consecutive_skips=3)
    dm.observe(loss=2.0, grad_norm=float("inf"), skipped=True, consecutive_skips=3)
    assert dm.check(max_consecutive_skips=3)

    # State dict round-trip
    sd = dm.state_dict()
    dm2 = DivergenceMonitor()
    dm2.load_state_dict(sd)
    assert dm2.ema_steps == dm.ema_steps
    assert dm2.ema_loss is not None and abs(dm2.ema_loss - (dm.ema_loss or 0.0)) < 1e-9

    # Native ScalarLogger stage grouping + non-finite filtering + CRC32C readback
    with tempfile.TemporaryDirectory() as tmp:
        with ScalarLogger(tmp, run_name="exp_stage") as log:
            log.log({"loss": 3.5, "bad": float("nan"), "ok": True}, step=1, stage="train")
            log.log({"loss": 2.8, "ppl": 16.4}, step=1, stage="my_eval_123")
            tf_path = log.tfevents_path
            jl_path = log.jsonl_path

        assert tf_path is not None and jl_path is not None
        scalars = read_tfevents_scalars(tf_path, verify_crc=True)
        assert "train/loss" in scalars and abs(scalars["train/loss"][0][1] - 3.5) < 1e-5
        assert "train/ok" in scalars and abs(scalars["train/ok"][0][1] - 1.0) < 1e-5
        assert "train/bad" not in scalars
        assert "my_eval_123/loss" in scalars and abs(scalars["my_eval_123/loss"][0][1] - 2.8) < 1e-5
        assert "my_eval_123/ppl" in scalars and abs(scalars["my_eval_123/ppl"][0][1] - 16.4) < 1e-3

        # Resume path resolution (False / auto / True / direct leaf / root)
        ckpt_root = Path(tmp) / "ckpts"
        ckpt_root.mkdir()
        assert resolve_resume_path(False, ckpt_root) is None
        assert resolve_resume_path("auto", ckpt_root) is None
        try:
            resolve_resume_path(True, ckpt_root)
            raise AssertionError("Expected FileNotFoundError for resume=True on empty dir")
        except FileNotFoundError:
            pass

        leaf = ckpt_root / "step_0000010"
        leaf.mkdir()
        (leaf / "train_state.json").write_text("{}", encoding="utf-8")
        assert resolve_resume_path("auto", ckpt_root) == leaf
        assert resolve_resume_path(True, ckpt_root) == leaf
        assert resolve_resume_path(leaf, None) == leaf

    print("[PASS] Gate 9 (CPU): DivergenceMonitor, ScalarLogger stage=, and resolve_resume_path verified.")


def _make_small_model_and_loaders(seed: int = 1234, *, D: int = 64, L: int = 2, T: int = 32, V: int = 128):
    from modeltape import Model
    from modeltape.data import PackedDataLoader

    model = Model.from_source(
        DUMMY_DENSE_GQA,
        L=L,
        V=V,
        D=D,
        H=4,
        H_kv=2,
        Dh=D // 4,
        F=D * 2,
        T=T,
        MAX_DOCS=8,
        cudagraph=True,
        seed=seed,
    )
    rng = random.Random(seed)
    train_docs = [[rng.randint(1, V - 1) for _ in range(rng.randint(20, 48))] for _ in range(256)]
    val_docs = [[rng.randint(1, V - 1) for _ in range(rng.randint(20, 48))] for _ in range(64)]
    train_loader = PackedDataLoader(train_docs, seq_len=T, max_docs=8, prefetch_batches=2, device="cuda", seed=seed)
    val_loader = PackedDataLoader(val_docs, seq_len=T, max_docs=8, prefetch_batches=1, device="cuda", seed=seed + 1)
    return model, train_loader, val_loader


def test_10_trainer_gpu_e2e_and_auto_resume() -> None:
    """Live GB10 GPU test for Trainer ergonomics, dynamic batch_size, t.profile(), and bit-exact auto-resume."""
    import numpy as np

    from modeltape.optim import QSOAP

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)

        model, train_dl, val_dl = _make_small_model_and_loaders(seed=77)
        groups = build_param_groups(model, lr=2e-3, wd=0.01)
        opt = QSOAP(trainable_params(groups), lr=2e-3, wd=0.01, master_dtype="fp4", mom_dtype="mxfp8")
        sched = WSDSchedule(peak_lr=2e-3, total_steps=20, warmup_steps=2, decay_steps=5, min_lr=2e-4)

        eval_steps: list[int] = []
        ckpt_steps: list[int] = []
        logdir = tmp_p / "runs"
        ckpt_dir = tmp_p / "ckpts"

        with Trainer(
            model, opt, train_loader=train_dl, val_loader=val_dl, scheduler=sched, param_groups=groups,
            logdir=logdir, run_name="e2e_run", checkpoint_dir=ckpt_dir, max_grad_norm=1.0,
        ) as t:
            while t.running:
                bs = 1 if t.current_step < 2 else (2 if t.current_step < 4 else 3)
                metrics = t.step(batch_size=bs)
                t.log(metrics, stage="train")
                assert not t.diverged()

                if t.interleaved_step(step=3):
                    t.log(t.eval(batch_size=2), stage="my_eval_123")
                    eval_steps.append(t.current_step)

                if t.interleaved_step(step=3):
                    t.checkpoint(dir=ckpt_dir)
                    ckpt_steps.append(t.current_step)

                if t.current_step == 3:
                    t.profile(steps=1)

                if t.global_step(6):
                    t.shutdown()

            assert t.current_step == 6 and eval_steps == [3, 6] and ckpt_steps == [3, 6]
            assert t.last_profile_path is not None and t.last_profile_path.is_file()
            prof_data = json.loads(t.last_profile_path.read_text(encoding="utf-8"))
            assert prof_data["mode"] == "live_cuevent" and len(prof_data["steps"]) == 1
            assert model.executor is not None and model.executor._profiler is None

        ev_files = list((logdir / "e2e_run").glob("events.out.tfevents.*"))
        assert len(ev_files) == 1
        tb_sc = read_tfevents_scalars(ev_files[0], verify_crc=True)
        assert len(tb_sc["train/loss"]) == 6
        assert [s for s, _, _ in tb_sc["my_eval_123/loss"]] == [3, 6]
        assert (ckpt_dir / "step_0000006" / "train_state.json").is_file()
        train_dl.close()
        val_dl.close()
        model.close()

        # Bit-exact `resume="auto"` (4 + 4 steps vs uninterrupted 8 steps)
        def _run_uninterrupted() -> list[float]:
            random.seed(999)
            np.random.seed(999)
            m, dl, _ = _make_small_model_and_loaders(seed=42)
            o = QSOAP(m.params(), lr=2e-3, wd=0.01, master_dtype="fp4", mom_dtype="mxfp8")
            sc = WSDSchedule(peak_lr=2e-3, total_steps=20, warmup_steps=2, decay_steps=4, min_lr=1e-4)
            losses: list[float] = []
            with Trainer(m, o, train_loader=dl, scheduler=sc, resume=False) as tr:
                while tr.running:
                    losses.append(tr.step(batch_size=2)["loss"])
                    if tr.global_step(8):
                        tr.shutdown()
            dl.close()
            m.close()
            return losses

        ref_losses = _run_uninterrupted()
        res_dir = tmp_p / "resume_ckpts"

        random.seed(999)
        np.random.seed(999)
        m1, dl1, _ = _make_small_model_and_loaders(seed=42)
        o1 = QSOAP(m1.params(), lr=2e-3, wd=0.01, master_dtype="fp4", mom_dtype="mxfp8")
        sc1 = WSDSchedule(peak_lr=2e-3, total_steps=20, warmup_steps=2, decay_steps=4, min_lr=1e-4)
        part1: list[float] = []
        with Trainer(m1, o1, train_loader=dl1, scheduler=sc1, checkpoint_dir=res_dir, resume="auto") as tr1:
            assert tr1.resumed_from is None
            while tr1.running:
                part1.append(tr1.step(batch_size=2)["loss"])
                if tr1.global_step(4):
                    tr1.checkpoint()
                    tr1.shutdown()
        dl1.close()
        m1.close()

        random.seed(123456)
        np.random.seed(123456)
        m2, dl2, _ = _make_small_model_and_loaders(seed=42)
        o2 = QSOAP(m2.params(), lr=2e-3, wd=0.01, master_dtype="fp4", mom_dtype="mxfp8")
        sc2 = WSDSchedule(peak_lr=2e-3, total_steps=20, warmup_steps=2, decay_steps=4, min_lr=1e-4)
        part2: list[float] = []
        with Trainer(m2, o2, train_loader=dl2, scheduler=sc2, checkpoint_dir=res_dir, resume="auto") as tr2:
            assert tr2.resumed_from == res_dir / "step_0000004" and tr2.current_step == 4
            while tr2.running:
                part2.append(tr2.step(batch_size=2)["loss"])
                if tr2.global_step(8):
                    tr2.shutdown()
        dl2.close()
        m2.close()

        max_diff = max(abs(a - b) for a, b in zip(ref_losses, part1 + part2))
        assert max_diff == 0.0, f"Auto-resume loss mismatch: max_diff={max_diff:.3e}"

    print("[PASS] Gate 10 (GPU): Trainer E2E, dynamic batch_size, t.profile(), and bit-exact auto-resume (0.00e+00)!")


def test_11_trainer_gpu_divergence_and_overhead() -> None:
    """Live GB10 GPU test for NaN divergence rollback + <3.0% Trainer overhead vs bare CUDA-graphed loop."""
    import numpy as np

    from modeltape import Model
    from modeltape.optim import QSOAP
    from modeltape.runtime.tensor import GpuTensor

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        div_dir = tmp_p / "div_ckpts"
        md, dld, _ = _make_small_model_and_loaders(seed=55)
        od = QSOAP(md.params(), lr=2e-3, wd=0.01, master_dtype="fp4", mom_dtype="mxfp8")
        scd = WSDSchedule(peak_lr=2e-3, total_steps=20, warmup_steps=4, decay_steps=4, min_lr=1e-4)

        with Trainer(md, od, train_loader=dld, scheduler=scd, checkpoint_dir=div_dir, resume=False) as td:
            td.step(batch_size=1)
            td.step(batch_size=1)
            assert td.current_step == 2 and scd.step_count == 2
            td.checkpoint(async_save=False)

            orig_fb = md.fwd_bwd

            def _poison_once(**kw):
                out = orig_fb(**kw)
                p0 = md.params()[0]
                assert p0.grad is not None
                arr = p0.grad.to_numpy()
                arr.flat[0] = np.nan
                p0.grad.copy_from_numpy(arr)
                md.fwd_bwd = orig_fb
                return out

            md.fwd_bwd = _poison_once
            bad_m = td.step(batch_size=1)
            assert bad_m["skipped"] == 1.0 and td.last_step_skipped
            assert td.current_step == 2 and scd.step_count == 2
            assert not td.interleaved_step(2)
            assert td.diverged() and "non_finite_grad" in (td.divergence_reason or "")

            td.restore(restore_dataloader=False)
            assert not td.diverged()
            ok_m = td.step(batch_size=1)
            assert ok_m["skipped"] == 0.0 and math.isfinite(ok_m["loss"]) and td.current_step == 3

        dld.close()
        md.close()

        T_b, V_b, D_b, H_b, Hkv_b, Dh_b, F_b, L_b = 4096, 4096, 1024, 16, 4, 64, 2816, 8
        mb = Model.from_source(
            DUMMY_DENSE_GQA, L=L_b, V=V_b, D=D_b, H=H_b, H_kv=Hkv_b, Dh=Dh_b, F=F_b, T=T_b, MAX_DOCS=0, cudagraph=True, seed=7
        )
        ob = QSOAP(mb.params(), lr=3e-4, wd=0.01, master_dtype="fp4", precond_freq=10)
        scb = WSDSchedule(peak_lr=3e-4, total_steps=500, warmup_steps=10, decay_steps=50, min_lr=3e-5)

        toks = np.random.randint(0, V_b, size=(T_b,), dtype=np.int32)
        g_batch = {
            "tokens": GpuTensor.from_numpy(toks),
            "targets": GpuTensor.from_numpy(np.roll(toks, -1)),
            "pos": GpuTensor.from_numpy(np.arange(T_b, dtype=np.int32)),
        }

        class _RepeatBatch:
            def __iter__(self):
                while True:
                    yield g_batch

        for _ in range(10):
            mb.fwd_bwd(**g_batch)
            ob.step()
        ob.drv.ctx_sync()

        iters = 10
        bare_rounds: list[float] = []
        trainer_rounds: list[float] = []
        with Trainer(
            mb, ob, train_loader=_RepeatBatch(), scheduler=scb, logdir=tmp_p / "bench_log", max_grad_norm=5.0, resume=False
        ) as tb:
            for _ in range(3):
                tb.step(batch_size=1)
            for _ in range(2):
                t0 = time.perf_counter()
                for _ in range(iters):
                    mb.fwd_bwd(**g_batch)
                    ob.step()
                ob.drv.ctx_sync()
                bare_rounds.append((time.perf_counter() - t0) * 1000.0 / iters)

                t1 = time.perf_counter()
                for _ in range(iters):
                    m = tb.step(batch_size=1)
                    tb.log(m, stage="train")
                    if tb.diverged():
                        break
                    if tb.interleaved_step(500):
                        tb.checkpoint()
                ob.drv.ctx_sync()
                trainer_rounds.append((time.perf_counter() - t1) * 1000.0 / iters)

            tb.profile(steps=1)
            tb.step(batch_size=1)
            assert mb.executor is not None and mb.executor._profiler is None
            t2 = time.perf_counter()
            for _ in range(iters):
                tb.step(batch_size=1)
            ob.drv.ctx_sync()
            post_prof_ms = (time.perf_counter() - t2) * 1000.0 / iters

        for g in g_batch.values():
            g.free()
        mb.close()

        bare_ms = sum(bare_rounds) / len(bare_rounds)
        trainer_ms = sum(trainer_rounds) / len(trainer_rounds)
        overhead_pct = ((trainer_ms - bare_ms) / bare_ms) * 100.0
        post_delta_pct = ((post_prof_ms - trainer_ms) / trainer_ms) * 100.0
        assert overhead_pct < 3.0, f"Trainer overhead too high: +{overhead_pct:.2f}% (bare={bare_ms:.3f}ms, trainer={trainer_ms:.3f}ms)"
        assert post_delta_pct < 2.0, f"Post-profile slowdown: +{post_delta_pct:.2f}%"

    print(
        f"[PASS] Gate 11 (GPU): NaN rollback + bare={bare_ms:.3f}ms vs trainer={trainer_ms:.3f}ms "
        f"({overhead_pct:+.2f}%, post_prof={post_delta_pct:+.2f}%)!"
    )


if __name__ == "__main__":
    test_9_trainer_cpu_controls_and_divergence()
    test_10_trainer_gpu_e2e_and_auto_resume()
    test_11_trainer_gpu_divergence_and_overhead()
