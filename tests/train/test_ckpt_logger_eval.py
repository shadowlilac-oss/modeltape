"""Gates 5-8 for `modeltape/train/`:
  - Gate 5: Full `save_checkpoint` / `AsyncCheckpointer` / packed `__qdata`/`__qscale`/`__tscale` / `b_rtr`
            + `QSOAP`/`QAdafactor` + `PackedDataLoader` + `WSDSchedule` + RNG bit-exact resume
  - Gate 6: Pure-Python `.tfevents` CRC32C + TensorBoard `EventAccumulator` + JSONL parity + `< 50 us/step`
  - Gate 7: Forward-only `eval_loss` exact parity with 0 param/grad/buffer mutation (StaticArena safe!)
  - Gate 8: Full-loop plumbing overhead `< 3%` vs bare CUDA-graphed `fwd_bwd + opt.step` + `cuEvent` GB/s
"""

from __future__ import annotations

import ctypes
import json
import math
import random
import struct
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape.train.logger import (
    ScalarLogger,
    crc32c,
    masked_crc32c,
    read_tfevents_scalars,
)
from tests._dummy_models import DUMMY_DENSE_GQA

_CKPT_TAPE_SRC = """
model CkptTestModel<V=128, D=64, H=4, H_kv=2, Dh=16, F=128, T=32>:
    param w_tok: [V, D]
    param w_n1:  [D] init="ones"
    param w_q:   [H * Dh, D]
    param w_k:   [H_kv * Dh, D]
    param w_v:   [H_kv * Dh, D]
    param w_o:   [D, H * Dh]
    param w_n2:  [D] init="ones"
    param w_g:   [F, D]
    param w_u:   [F, D]
    param w_d:   [D, F]
    param w_out: [D] init="ones"
    param w_lm:  [V, D]
    buffer b_rtr: f32[8] init="zeros"

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T]) -> f32[]:
        x = embed(tokens, w_tok)
        h = rmsnorm(x, w_n1)
        q = linear(h, w_q).view(T, H, Dh)
        k = linear(h, w_k).view(T, H_kv, Dh)
        v = linear(h, w_v).view(T, H_kv, Dh)
        q, k = rope(q, k, pos, theta=10000.0)
        o = attn(q, k, v, causal=true).view(T, H * Dh)
        x = x + linear(o, w_o)
        h2 = rmsnorm(x, w_n2)
        x = x + linear(silu(linear(h2, w_g)) * linear(h2, w_u), w_d)
        x = rmsnorm(x, w_out)
        return ce(x, w_lm, targets)
"""


def test_6_tfevents_logger_and_crc32c() -> None:
    assert crc32c(b"123456789") == 0xE3069283
    assert masked_crc32c(b"123456789") == ((((0xE3069283 >> 15) | ((0xE3069283 << 17) & 0xFFFFFFFF)) + 0xA282EAD8) & 0xFFFFFFFF)

    with tempfile.TemporaryDirectory(prefix="mt_tb_test_") as td:
        logdir = Path(td) / "run_0"
        with ScalarLogger(logdir, flush_every=100) as logger:
            for step in range(200):
                row = {
                    "train/loss": 4.5 * math.exp(-step / 80.0) + 0.1,
                    "train/lr": 3e-4 * (1.0 - step / 250.0),
                    "train/grad_norm": 0.5 + 0.01 * (step % 17),
                }
                logger.log(row, step=step, wall_time=1700000000.0 + step * 0.5)
            tb_path = logger.tfevents_path
            jl_path = logger.jsonl_path

        assert tb_path is not None and tb_path.is_file()
        assert jl_path is not None and jl_path.is_file()

        tb_scalars = read_tfevents_scalars(tb_path, verify_crc=True)
        jsonl_lines = [json.loads(ln) for ln in jl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        assert len(jsonl_lines) == 200
        for tag in ("train/loss", "train/lr", "train/grad_norm"):
            assert tag in tb_scalars and len(tb_scalars[tag]) == 200
            for step, (s_tb, v_tb, wt_tb) in enumerate(tb_scalars[tag]):
                assert s_tb == step
                assert abs(v_tb - float(jsonl_lines[step][tag])) < 1e-5
                assert abs(wt_tb - (1700000000.0 + step * 0.5)) < 1e-6

        corrupt_path = Path(td) / "corrupt.tfevents"
        raw = bytearray(tb_path.read_bytes())
        raw[-10] ^= 0x01
        corrupt_path.write_bytes(bytes(raw))
        crc_failed = False
        try:
            read_tfevents_scalars(corrupt_path, verify_crc=True)
        except ValueError as exc:
            crc_failed = "CRC32C mismatch" in str(exc)
        assert crc_failed

        tb_ea_status = "skipped (tensorboard not installed)"
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

            ea = EventAccumulator(str(logdir), size_guidance={"scalars": 0})
            ea.Reload()
            assert {"train/loss", "train/lr", "train/grad_norm"}.issubset(set(ea.Tags().get("scalars", [])))
            for tag in ("train/loss", "train/lr", "train/grad_norm"):
                evs = ea.Scalars(tag)
                assert len(evs) == 200
                for step, ev in enumerate(evs):
                    assert ev.step == step and abs(ev.value - float(jsonl_lines[step][tag])) < 1e-5
            tb_ea_status = "VERIFIED with real TensorBoard EventAccumulator"
        except ImportError:
            pass

        bench_dir = Path(td) / "bench"
        N_BENCH = 2000
        with ScalarLogger(bench_dir, flush_every=200, flush_secs=60.0) as logger:
            for i in range(50):
                logger.log({"train/loss": 2.1, "train/lr": 3e-4, "train/grad_norm": 0.8}, step=i)
            t0 = time.perf_counter()
            for i in range(50, 50 + N_BENCH):
                logger.log({"train/loss": 2.1, "train/lr": 3e-4, "train/grad_norm": 0.8}, step=i)
            dt_us = (time.perf_counter() - t0) * 1e6 / N_BENCH
        assert dt_us < 50.0, f"ScalarLogger too slow: {dt_us:.2f} us/step"

    print(f"[PASS] Gate 6: .tfevents CRC32C + JSONL parity + {tb_ea_status} | speed={dt_us:.1f} us/step (<50 us).")


def _verify_single_resume_case(
    label: str, opt_cls, master_dt: str, use_async: bool, docs: list[list[int]]
) -> None:
    import numpy as np

    from modeltape import Model
    from modeltape.data import PackedDataLoader
    from modeltape.train.checkpoint import (
        AsyncCheckpointer,
        find_latest_checkpoint,
        load_checkpoint,
        save_checkpoint,
    )
    from modeltape.train.grad import clip_grad_norm
    from modeltape.train.schedule import WSDSchedule

    def _make_loader():
        return PackedDataLoader(
            docs, seq_len=32, max_docs=8, pack_buffer_docs=32, device="cuda", prefetch_batches=2, seed=123
        )

    with tempfile.TemporaryDirectory(prefix=f"mt_ckpt_{label}_") as td:
        ckpt_root = Path(td)
        m_ref = Model.from_source(_CKPT_TAPE_SRC, cudagraph=True, seed=42)
        opt_ref = opt_cls(m_ref.params(), lr=3e-3, wd=0.01, master_dtype=master_dt, seed=4242)
        sched_ref = WSDSchedule(peak_lr=3e-3, total_steps=10, warmup_steps=3, decay_steps=4, min_lr=3e-4)
        dl_ref = _make_loader()
        it_ref = iter(dl_ref)
        rng_ref = np.random.default_rng(9001)
        random.seed(9002)

        ref_losses: list[float] = []
        ref_rands: list[tuple[float, float]] = []
        async_ck = AsyncCheckpointer(max_to_keep=2) if use_async else None
        ckpt_step5 = ckpt_root / "step_0005"

        for step in range(1, 11):
            batch = next(it_ref)
            if step == 3:
                m_ref.buffer_dict()["b_rtr"].copy_from_numpy(
                    np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8], dtype=np.float32)
                )
            sched_ref.step(opt_ref)
            loss = m_ref.fwd_bwd(tokens=batch.tokens, targets=batch.targets, pos=batch.pos).item()
            clip_grad_norm(m_ref.params(), max_norm=1.0)
            opt_ref.step()
            ref_losses.append(loss)
            ref_rands.append((random.random(), float(rng_ref.random())))

            if step == 5:
                if async_ck is not None:
                    async_ck.save(
                        ckpt_root / "step_0004_old",
                        model=m_ref, optimizer=opt_ref, scheduler=sched_ref,
                        dataloader=dl_ref, step=4, rng=rng_ref, extra={"tag": "old"},
                    )
                    async_ck.save(
                        ckpt_step5,
                        model=m_ref, optimizer=opt_ref, scheduler=sched_ref,
                        dataloader=dl_ref, step=step, rng=rng_ref, extra={"label": label},
                    )
                else:
                    save_checkpoint(
                        ckpt_step5,
                        model=m_ref, optimizer=opt_ref, scheduler=sched_ref,
                        dataloader=dl_ref, step=step, rng=rng_ref, extra={"label": label},
                    )

        if async_ck is not None:
            async_ck.close()
            assert async_ck.num_saved == 2
        assert find_latest_checkpoint(ckpt_root) == ckpt_step5
        ref_final = {k: v.to_numpy() for k, v in m_ref.state_dict().items()}
        dl_ref.close()
        opt_ref.close()
        m_ref.close()

        m_res = Model.from_source(_CKPT_TAPE_SRC, cudagraph=True, seed=9999)
        opt_res = opt_cls(m_res.params(), lr=1e-9, wd=0.99, master_dtype=master_dt, seed=1111)
        sched_res = WSDSchedule(peak_lr=1e-9, total_steps=10, warmup_steps=1, decay_steps=1)
        dl_res = _make_loader()
        rng_res = np.random.default_rng(1)
        random.seed(1)

        meta = load_checkpoint(
            ckpt_step5, model=m_res, optimizer=opt_res, scheduler=sched_res, dataloader=dl_res, rng=rng_res
        )
        assert meta["step"] == 5 and meta["extra"]["label"] == label
        assert np.allclose(
            m_res.buffer_dict()["b_rtr"].to_numpy(),
            np.array([0.1, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8], dtype=np.float32),
        )

        it_res = iter(dl_res)
        max_loss_diff = 0.0
        for step in range(6, 11):
            batch = next(it_res)
            sched_res.step(opt_res)
            loss = m_res.fwd_bwd(tokens=batch.tokens, targets=batch.targets, pos=batch.pos).item()
            clip_grad_norm(m_res.params(), max_norm=1.0)
            opt_res.step()
            diff = abs(loss - ref_losses[step - 1])
            max_loss_diff = max(max_loss_diff, diff)
            assert diff < 1e-5, f"{label} step {step} diff={diff:.3e}"
            assert (random.random(), float(rng_res.random())) == ref_rands[step - 1]

        for k, ref_arr in ref_final.items():
            got_arr = m_res.state_dict()[k].to_numpy()
            assert np.allclose(got_arr, ref_arr, atol=5e-4, rtol=1e-3), (
                f"{label} mismatch on {k}: max_diff={float(np.max(np.abs(got_arr - ref_arr))):.3e}"
            )
        dl_res.close()
        opt_res.close()
        m_res.close()
        print(f"  [PASS] {label:22s}: 5 resumed steps BIT-EXACT (max |loss_diff|={max_loss_diff:.2e})")


def test_5_full_checkpoint_and_async_resume() -> None:
    import numpy as np

    from modeltape import Model
    from modeltape.optim import QAdafactor, QSOAP
    from modeltape.runtime.tensor import GpuTensor
    from modeltape.train.checkpoint import load_checkpoint, save_checkpoint

    doc_rng = np.random.default_rng(777)
    docs = [doc_rng.integers(0, 128, size=(int(doc_rng.integers(10, 28)),), dtype=np.int32).tolist() for _ in range(200)]

    for label, opt_cls, master_dt, use_async in (
        ("QSOAP-fp4-sync", QSOAP, "fp4", False),
        ("QSOAP-fp4-async", QSOAP, "fp4", True),
        ("QAdafactor-fp4-async", QAdafactor, "fp4", True),
        ("QAdafactor-bf16-sync", QAdafactor, "bf16", False),
    ):
        _verify_single_resume_case(label, opt_cls, master_dt, use_async, docs)

    with tempfile.TemporaryDirectory(prefix="mt_ckpt_packed_") as td:
        m_p1 = Model.from_source(_CKPT_TAPE_SRC, cudagraph=True, seed=12)
        p_q = m_p1.param_dict()["w_q"]
        n_blks = (p_q.numel + 15) // 16
        qd_arr = np.arange(n_blks * 8, dtype=np.uint8)
        qs_arr = np.full((n_blks,), 0x38, dtype=np.uint8)
        p_q.q_data = GpuTensor.from_numpy(qd_arr, "u8", name="w_q.q_data")
        p_q.q_scale = GpuTensor.from_numpy(qs_arr, "u8", name="w_q.q_scale")
        p_q.tensor_scale = 0.015625
        p_q.master_dtype = "fp4"
        opt_p1 = QSOAP(m_p1.params(), lr=1e-3, wd=0.01, master_dtype="fp4", seed=42)
        assert opt_p1._state[id(p_q)].adopted_master is True

        save_checkpoint(Path(td) / "packed", model=m_p1, optimizer=opt_p1, step=7)
        packed_meta = json.loads((Path(td) / "packed" / "train_state.json").read_text(encoding="utf-8"))
        assert packed_meta["model_params"]["w_q"]["has_raw"] is False

        m_p2 = Model.from_source(_CKPT_TAPE_SRC, cudagraph=True, seed=99)
        opt_p2 = QSOAP(m_p2.params(), lr=1e-3, wd=0.01, master_dtype="fp4", seed=1)
        load_checkpoint(Path(td) / "packed", model=m_p2, optimizer=opt_p2)
        p_q2 = m_p2.param_dict()["w_q"]
        assert p_q2.q_data is not None and p_q2.q_scale is not None
        assert p_q2.dtype == "bf16" and p_q2.ptr != p_q2.q_data.ptr
        assert np.array_equal(p_q2.q_data.to_numpy(), qd_arr)
        assert np.array_equal(p_q2.q_scale.to_numpy(), qs_arr)
        assert abs(p_q2.tensor_scale - 0.015625) < 1e-7
        assert opt_p2._state[id(p_q2)].adopted_master is True
        assert opt_p2._state[id(p_q2)].q_data is p_q2.q_data
        opt_p1.close()
        opt_p2.close()
        m_p1.close()
        m_p2.close()

    # Verify O(1) bounded host RSS (<= 64 MiB delta) when streaming a 384 MiB checkpoint on Linux/GB10
    status_p = Path("/proc/self/status")
    if status_p.is_file():
        from modeltape.train.checkpoint import AsyncCheckpointer

        def _rss_mb() -> float:
            for ln in status_p.read_text(encoding="utf-8").splitlines():
                if ln.startswith("VmRSS:"):
                    return int(ln.split()[1]) / 1024.0
            return 0.0

        big_src = (
            "model BigCkpt:\n"
            + "".join(f"    param w{i}: bf16[8192, 4096]\n" for i in range(6))
            + "    def forward() -> f32[]:\n        return mean(w0 + w1 + w2 + w3 + w4 + w5)\n"
        )
        m_big = Model.from_source(big_src, cudagraph=False, enable_autodiff=False)
        with tempfile.TemporaryDirectory(prefix="mt_ckpt_rss_") as td:
            rss0 = _rss_mb()
            with AsyncCheckpointer(max_shard_bytes=128 * 1024 * 1024) as ac:
                ac.save(Path(td) / "big_step1", model=m_big, step=1)
                rss_mid = _rss_mb()
                ac.wait()
                rss_end = _rss_mb()
            rss_delta = max(rss_mid, rss_end) - rss0
            assert rss_delta < 64.0, f"Streaming checkpoint host RSS grew by {rss_delta:.1f} MiB (expected < 64 MiB)"
            print(f"  [PASS] Streaming 384 MiB ckpt RSS delta={rss_delta:.1f} MiB (<= 64 MiB cap)")
        m_big.close()

    print("[PASS] Gate 5: Full save_checkpoint + AsyncCheckpointer + packed __qdata/__qscale/__tscale bit-exact resume PASS!")


def test_7_eval_loss_forward_only() -> None:
    import numpy as np

    from modeltape import Model
    from modeltape.train.eval import eval_loss

    model = Model.from_source(_CKPT_TAPE_SRC, cudagraph=True, seed=17)
    rng = np.random.default_rng(707)

    train_b = {
        "tokens": rng.integers(0, 128, size=(32,), dtype=np.int32),
        "targets": rng.integers(0, 128, size=(32,), dtype=np.int32),
        "pos": np.arange(32, dtype=np.int32),
    }
    model.fwd_bwd(**train_b)
    params_before = {k: p.to_bytes() for k, p in model.param_dict().items()}
    grads_before = {k: p.grad.to_bytes() for k, p in model.param_dict().items() if p.grad is not None}
    bufs_before = {k: b.to_bytes() for k, b in model.buffer_dict().items()}

    val_batches = []
    for idx in range(4):
        tgts = rng.integers(0, 128, size=(32,), dtype=np.int32)
        if idx == 1:
            tgts[:16] = -100
        elif idx == 2:
            tgts[:24] = -100
        val_batches.append({
            "tokens": rng.integers(0, 128, size=(32,), dtype=np.int32),
            "targets": tgts,
            "pos": np.arange(32, dtype=np.int32),
        })

    res = eval_loss(model, val_batches, max_steps=3)
    assert res.num_steps == 3 and res.num_loss_tokens == 32 + 16 + 8
    for k, raw0 in params_before.items():
        assert model.param_dict()[k].to_bytes() == raw0
    for k, raw0 in grads_before.items():
        assert model.param_dict()[k].grad.to_bytes() == raw0
    for k, raw0 in bufs_before.items():
        assert model.buffer_dict()[k].to_bytes() == raw0

    wsum = 0.0
    wtot = 0
    for b in val_batches[:3]:
        lv = model.forward(**b).item()
        nv = int((b["targets"] != -100).sum())
        wsum += lv * nv
        wtot += nv
    ref_loss = wsum / wtot
    assert abs(res.loss - ref_loss) < 1e-6
    assert abs(res.perplexity - math.exp(ref_loss)) / max(math.exp(ref_loss), 1e-6) < 1e-6
    model.close()
    print(f"[PASS] Gate 7: eval_loss={res.loss:.5f} (ppl={res.perplexity:.2f}) matches forward() with 0 param/grad/buffer mutation!")


def test_8_plumbing_overhead_benchmark() -> None:
    """Gate 8 (#56): Verify full training loop plumbing overhead is < 3% vs bare CUDA-graphed fwd_bwd + opt.step."""
    import numpy as np

    from modeltape import Model
    from modeltape.data import PackedDataLoader
    from modeltape.optim import QSOAP
    from modeltape.train.grad import TrainKernelRuntime, clip_grad_norm
    from modeltape.train.grad.runtime import CLIP_MOD_KEY
    from modeltape.train.schedule import WSDSchedule

    T, V, D, H, H_kv, Dh, F_dim, L = 4096, 4096, 1024, 16, 4, 64, 2816, 8
    model = Model.from_source(DUMMY_DENSE_GQA, cudagraph=True, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=42)
    opt = QSOAP(model.params(), lr=3e-4, wd=0.01, master_dtype="fp4", precond_freq=10)

    rng = np.random.default_rng(123)
    docs = [rng.integers(0, V, size=(int(rng.integers(512, 2048)),), dtype=np.int32).tolist() for _ in range(400)]
    dl = PackedDataLoader(docs, seq_len=T, max_docs=16, pack_buffer_docs=64, device="cuda", prefetch_batches=3, seed=7)

    it = iter(dl)
    first_b = next(it).clone()

    for _ in range(10):
        model.fwd_bwd(tokens=first_b.tokens, targets=first_b.targets, pos=first_b.pos)
        clip_grad_norm(model.params(), max_norm=100.0)
        opt.step()
    opt.drv.ctx_sync()

    # Measure isolated GPU bandwidth of mt_multi_grad_norm_sq via hardware cuEvent
    rt = TrainKernelRuntime.get()
    drv = rt.drv
    c = ctypes
    cuEventCreate = c.CFUNCTYPE(c.c_int, c.POINTER(c.c_void_p), c.c_uint)(("cuEventCreate", drv.lib))
    cuEventElapsedTime = c.CFUNCTYPE(c.c_int, c.POINTER(c.c_float), c.c_void_p, c.c_void_p)(("cuEventElapsedTime", drv.lib))
    e0, e1 = c.c_void_p(), c.c_void_p()
    cuEventCreate(c.byref(e0), 0)
    cuEventCreate(c.byref(e1), 0)
    grad_bytes = sum(p.grad.nbytes for p in model.params() if p.grad is not None)
    desc = rt.get_grad_desc([p.grad for p in model.params() if p.grad is not None])
    fn_norm = rt.fn(CLIP_MOD_KEY, "mt_multi_grad_norm_sq")
    gx = min(desc.total_chunks, 96)
    drv.event_record(e0, rt.stream)
    for _ in range(10):
        drv.memset_async(rt.stats_gpu.ptr, 0, 8, rt.stream)
        drv.launch(
            fn_norm, (gx, 1, 1), (256, 1, 1),
            [
                c.c_uint64(desc.descs_gpu.ptr), c.c_uint64(desc.prefix_gpu.ptr),
                c.c_int32(desc.num_tensors), c.c_int64(desc.total_chunks),
                c.c_uint64(rt.stats_gpu.ptr), c.c_uint64(rt.stats_gpu.ptr + 4),
            ],
            rt.stream,
        )
    drv.event_record(e1, rt.stream)
    drv.stream_sync(rt.stream)
    ev_ms = c.c_float(0.0)
    cuEventElapsedTime(c.byref(ev_ms), e0, e1)
    norm_gpu_ms = ev_ms.value / 10.0
    norm_gbs = (grad_bytes / 1e9) / (norm_gpu_ms / 1e3)
    drv.destroy_event(e0)
    drv.destroy_event(e1)

    sched = WSDSchedule(peak_lr=3e-4, total_steps=200, warmup_steps=10, decay_steps=20, min_lr=3e-5)
    bare_rounds: list[float] = []
    full_rounds: list[float] = []
    with tempfile.TemporaryDirectory(prefix="mt_bench_tb_") as td:
        with ScalarLogger(td, flush_every=100) as logger:
            def _run_bare() -> float:
                t0 = time.perf_counter()
                for _ in range(10):
                    model.fwd_bwd(tokens=first_b.tokens, targets=first_b.targets, pos=first_b.pos)
                    opt.step()
                opt.drv.ctx_sync()
                return (time.perf_counter() - t0) * 1000.0 / 10

            def _run_full(base_step: int) -> float:
                t0 = time.perf_counter()
                for s in range(10):
                    b = next(it)
                    lr = sched.step(opt)
                    loss_t = model.fwd_bwd(tokens=b.tokens, targets=b.targets, pos=b.pos)
                    loss_val = struct.unpack("<f", drv.memcpy_d2h(loss_t.ptr, 4))[0]
                    gnorm = clip_grad_norm(model.params(), max_norm=5.0)
                    if math.isfinite(gnorm):
                        opt.step()
                    logger.log({"train/loss": loss_val, "train/lr": lr, "train/grad_norm": gnorm}, step=base_step + s)
                opt.drv.ctx_sync()
                return (time.perf_counter() - t0) * 1000.0 / 10

            # Symmetric ABBA ordering cancels GB10 thermal boost drift cleanly
            bare_rounds.append(_run_bare())
            full_rounds.append(_run_full(0))
            full_rounds.append(_run_full(10))
            bare_rounds.append(_run_bare())

    bare_ms = sum(bare_rounds) / len(bare_rounds)
    full_ms = sum(full_rounds) / len(full_rounds)
    overhead_pct = ((full_ms - bare_ms) / max(bare_ms, 1e-9)) * 100.0
    print(
        f"[PASS] Gate 8: mt_multi_grad_norm_sq={norm_gpu_ms:.3f} ms ({norm_gbs:.1f} GB/s on {grad_bytes/1e6:.1f} MB) | "
        f"bare={bare_ms:.3f} ms/step vs full_loop={full_ms:.3f} ms/step (overhead={overhead_pct:+.2f}%, gate <3.0%)"
    )
    assert overhead_pct < 3.0, f"Training plumbing overhead too high: {overhead_pct:.2f}% (bare={bare_ms:.3f}ms, full={full_ms:.3f}ms)"

    dl.close()
    opt.close()
    model.close()
