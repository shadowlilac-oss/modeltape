"""Gates 0-4 for `modeltape/train/` & `csrc/train/`:
  - Gate 0: Static AST audit (zero torch / tensorflow / google.protobuf imports in `modeltape/train/`)
  - Gate 1: `csrc/train/{grad_accum,grad_clip_guard}.cu` 0-spill + SM121A SASS + odd/huge shapes (1, 17, 73, 1023, 16M)
  - Gate 2: `GradAccumulator` (K=4, sum & mean, f32 & bf16) + `clip_grad_norm` + NaN/Inf step-skip guard
  - Gate 3: `WSDSchedule` / `CosineSchedule` / `LinearSchedule` / `PiecewiseSchedule` + JSON resume
  - Gate 4: `build_param_groups` + `apply_param_groups_step` (no-decay 1D/embed, custom LR, bit-exact freeze)
"""

from __future__ import annotations

import ast
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape.train.schedule import (
    CosineSchedule,
    LinearSchedule,
    PiecewiseSchedule,
    WSDSchedule,
    schedule_from_state_dict,
)
from tests._dummy_models import DUMMY_DENSE_GQA


def _cosine_sim(a, b) -> float:
    import numpy as np

    af = np.asarray(a, dtype=np.float64).ravel()
    bf = np.asarray(b, dtype=np.float64).ravel()
    na = float(np.linalg.norm(af))
    nb = float(np.linalg.norm(bf))
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    return float(np.dot(af, bf) / (max(na, 1e-12) * max(nb, 1e-12)))


def test_0_zero_forbidden_imports() -> None:
    forbidden = {"torch", "tensorflow", "google", "jax", "flax"}
    train_dir = ROOT / "modeltape" / "train"
    py_files = sorted(train_dir.rglob("*.py"))
    assert len(py_files) >= 10, f"Expected decomposed train modules, found {[p.name for p in py_files]}"
    for pf in py_files:
        tree = ast.parse(pf.read_text(encoding="utf-8"), filename=str(pf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".", 1)[0] not in forbidden, f"Forbidden import {alias.name!r} in {pf}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".", 1)[0] not in forbidden, f"Forbidden from-import {node.module!r} in {pf}"
    print(f"[PASS] Gate 0: Audited {len(py_files)} files in modeltape/train/ — ZERO torch/tf/protobuf/jax imports.")


def test_3_schedules_and_json_resume() -> None:
    for style in ("sqrt", "cosine", "linear"):
        wsd = WSDSchedule(
            peak_lr=3e-4, total_steps=100, warmup_steps=10, decay_steps=20,
            min_lr=3e-5, warmup_start_lr=0.0, decay_style=style,
        )
        assert abs(wsd.value_at(0) - 0.0) < 1e-12
        assert abs(wsd.value_at(5) - 1.5e-4) < 1e-12
        assert abs(wsd.value_at(10) - 3e-4) < 1e-12
        assert abs(wsd.value_at(50) - 3e-4) < 1e-12
        assert abs(wsd.value_at(80) - 3e-4) < 1e-12
        mid = wsd.value_at(90)
        if style == "sqrt":
            exp_mid = 3e-5 + (3e-4 - 3e-5) * (1.0 - math.sqrt(0.5))
        elif style == "cosine":
            exp_mid = 3e-5 + 0.5 * (3e-4 - 3e-5) * (1.0 + math.cos(math.pi * 0.5))
        else:
            exp_mid = 3e-5 + (3e-4 - 3e-5) * 0.5
        assert abs(mid - exp_mid) < 1e-12, f"WSD({style}) mid mismatch: {mid} vs {exp_mid}"
        assert abs(wsd.value_at(100) - 3e-5) < 1e-12
        assert abs(wsd.value_at(150) - 3e-5) < 1e-12

    cos = CosineSchedule(peak_lr=1e-3, total_steps=110, warmup_steps=10, min_lr=1e-4)
    assert abs(cos.value_at(0) - 0.0) < 1e-12
    assert abs(cos.value_at(10) - 1e-3) < 1e-12
    assert abs(cos.value_at(60) - 5.5e-4) < 1e-12
    assert abs(cos.value_at(110) - 1e-4) < 1e-12

    lin = LinearSchedule(peak_lr=1e-3, total_steps=110, warmup_steps=10, min_lr=1e-4)
    assert abs(lin.value_at(0) - 0.0) < 1e-12
    assert abs(lin.value_at(10) - 1e-3) < 1e-12
    assert abs(lin.value_at(60) - 5.5e-4) < 1e-12
    assert abs(lin.value_at(110) - 1e-4) < 1e-12

    gamma_sched = PiecewiseSchedule([(0, 0.001), (900, 0.0)], mode="step")
    assert gamma_sched.value_at(0) == 0.001 and gamma_sched.value_at(899) == 0.001
    assert gamma_sched.value_at(900) == 0.0 and gamma_sched.value_at(1000) == 0.0

    mtp_sched = PiecewiseSchedule([(0, 0.3, "step"), (50, 0.3, "linear"), (100, 0.1, "cosine"), (150, 0.0, "step")])
    assert abs(mtp_sched.value_at(25) - 0.3) < 1e-12
    assert abs(mtp_sched.value_at(75) - 0.2) < 1e-12
    assert abs(mtp_sched.value_at(125) - 0.05) < 1e-12
    assert abs(mtp_sched.value_at(150) - 0.0) < 1e-12

    for sched in (
        WSDSchedule(3e-4, 120, warmup_steps=15, decay_steps=30, min_lr=3e-5, decay_style="sqrt"),
        CosineSchedule(1e-3, 120, warmup_steps=15, min_lr=1e-4),
        LinearSchedule(1e-3, 120, warmup_steps=15, min_lr=1e-4),
        PiecewiseSchedule([(0, 0.001, "step"), (60, 0.0005, "cosine"), (120, 0.0, "step")]),
    ):
        ref_vals = []
        sd_json = ""
        for i in range(130):
            if i == 47:
                sd_json = json.dumps(sched.state_dict())
            ref_vals.append(sched.step())

        restored = schedule_from_state_dict(json.loads(sd_json))
        assert [restored.step() for _ in range(47, 130)] == ref_vals[47:]

    print("[PASS] Gate 3: WSDSchedule / CosineSchedule / LinearSchedule / PiecewiseSchedule curves & JSON resume bit-exact.")


def test_1_train_cuda_0_spill_sass_and_shapes() -> None:
    import numpy as np

    from modeltape.codegen.nvcc_cache import compile_csrc_file
    from modeltape.runtime.tensor import GpuTensor
    from modeltape.train.grad import (
        GradAccumulator,
        grad_norm_and_finite,
        single_grad_norm_and_clip,
    )

    csrc_specs = [
        ("train/grad_accum.cu", ("LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256")),
        ("train/grad_clip_guard.cu", ("LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "SHFL.BFLY")),
    ]
    total_kernels = 0
    max_regs = 0
    sass_summary = {}
    for rel, expected in csrc_specs:
        cubin = compile_csrc_file(rel, strict_spills=True, verify_sass=True, expected_sass=expected)
        max_spill = max(max(k.spill_stores, k.spill_loads) for k in cubin.kernels)
        assert max_spill == 0, f"{rel} spilled: {cubin.kernels}"
        total_kernels += len(cubin.kernels)
        max_regs = max(max_regs, max(k.regs for k in cubin.kernels))
        sass_summary[rel] = cubin.sass_counts

    rng = np.random.default_rng(1234)
    for dtype in ("bf16", "f32"):
        for n in (1, 17, 73, 1023, 4096 * 4096):
            arr = rng.normal(0.0, 0.25, size=(n,)).astype(np.float32)
            t = GpuTensor.from_numpy(arr, dtype=dtype, name=f"g_{dtype}_{n}")
            ref_arr = t.to_numpy().astype(np.float64)
            ref_norm = float(np.linalg.norm(ref_arr))

            max_norm = ref_norm * 0.5 if ref_norm > 0 else 1.0
            got_norm, ok = single_grad_norm_and_clip(t, max_norm=max_norm, eps=1e-6)
            assert ok and math.isfinite(got_norm)
            assert abs(got_norm - ref_norm) / max(ref_norm, 1e-6) < 2e-3

            after_norm = float(np.linalg.norm(t.to_numpy().astype(np.float64)))
            exp_after = ref_norm * (max_norm / (ref_norm + 1e-6))
            tol = 1e-2 if dtype == "bf16" else 1e-4
            assert abs(after_norm - exp_after) / max(exp_after, 1e-6) < tol
            t.free()

    tensors = [
        GpuTensor.from_numpy(rng.normal(0.0, 0.5, size=(17,)).astype(np.float32), "bf16", name="m0"),
        GpuTensor.from_numpy(rng.normal(0.0, 0.5, size=(73,)).astype(np.float32), "f32", name="m1"),
        GpuTensor.from_numpy(rng.normal(0.0, 0.5, size=(4096, 64)).astype(np.float32), "bf16", name="m2"),
    ]
    refs = [t.to_numpy().astype(np.float64) for t in tensors]
    ref_total = math.sqrt(sum(float(np.sum(r * r)) for r in refs))
    got_total, ok = grad_norm_and_finite(tensors, tensors_are_grads=True)
    assert ok and abs(got_total - ref_total) / max(ref_total, 1e-6) < 1e-3

    with GradAccumulator(tensors, accum_steps=3, average=False, accum_dtype="f32", tensors_are_grads=True) as acc:
        sum_ref = [np.zeros_like(r) for r in refs]
        for k in range(3):
            for t, sr in zip(tensors, sum_ref):
                t.copy_from_numpy(rng.normal(0.0, 0.2, size=t.shape).astype(np.float32))
                sr += t.to_numpy().astype(np.float64)
            assert acc.accumulate() == (k == 2)
        for t, sr in zip(tensors, sum_ref):
            assert _cosine_sim(t.to_numpy(), sr) >= 0.99999
    for t in tensors:
        t.free()

    print(
        f"[PASS] Gate 1: csrc/train/{{grad_accum,grad_clip_guard}}.cu ({total_kernels} SM121A kernels, "
        f"max_regs={max_regs}, max_spill=0B, sass={sass_summary}) + shapes N=1,17,73,1023,16M PASS!"
    )


def test_2_grad_accum_clip_and_nan_guard() -> None:
    import numpy as np

    from modeltape import Model
    from modeltape.optim import QSOAP
    from modeltape.train.grad import (
        GradAccumulator,
        NonFiniteGradGuard,
        clip_grad_norm,
        grad_norm_and_finite,
    )

    T, V, D, H, H_kv, Dh, F_dim, L = 32, 64, 64, 4, 2, 16, 128, 2
    model = Model.from_source(DUMMY_DENSE_GQA, cudagraph=True, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=101)
    rng = np.random.default_rng(2026)

    K = 4
    batches = [
        {
            "tokens": rng.integers(0, V, size=(T,), dtype=np.int32),
            "targets": rng.integers(0, V, size=(T,), dtype=np.int32),
            "pos": np.arange(T, dtype=np.int32),
        }
        for _ in range(K)
    ]

    ref_sum: dict[str, np.ndarray] = {}
    for b in batches:
        model.fwd_bwd(**b)
        for name, p in model.param_dict().items():
            g_np = p.grad.to_numpy().astype(np.float64)
            ref_sum[name] = g_np if name not in ref_sum else (ref_sum[name] + g_np)

    for avg, adt in ((False, "f32"), (True, "f32"), (False, "bf16")):
        with GradAccumulator(model.params(), accum_steps=K, average=avg, accum_dtype=adt) as acc:
            for k, b in enumerate(batches):
                model.fwd_bwd(**b)
                assert acc.accumulate() == (k == K - 1)
            div = float(K) if avg else 1.0
            min_cos = min(
                _cosine_sim(p.grad.to_numpy().astype(np.float64), ref_sum[name] / div)
                for name, p in model.param_dict().items()
            )
            assert min_cos >= (0.99999 if adt == "f32" else 0.9995), f"GradAccumulator({avg},{adt}) cos={min_cos}"

    with GradAccumulator(model.params(), accum_steps=1) as acc1:
        assert acc1.accum_bytes() == 0 and acc1.accumulate() is True

    model.fwd_bwd(**batches[0])
    grads_before = {k: p.grad.to_numpy().astype(np.float64) for k, p in model.param_dict().items()}
    ref_norm = math.sqrt(sum(float(np.sum(g * g)) for g in grads_before.values()))

    n_noop = clip_grad_norm(model.params(), max_norm=ref_norm * 2.0 + 1.0)
    assert abs(n_noop - ref_norm) / max(ref_norm, 1e-6) < 1e-3
    for k, p in model.param_dict().items():
        assert np.array_equal(p.grad.to_numpy(), grads_before[k].astype(np.float32))

    target_max = ref_norm * 0.25
    n_clip = clip_grad_norm(model.params(), max_norm=target_max, eps=1e-6)
    assert abs(n_clip - ref_norm) / max(ref_norm, 1e-6) < 1e-3
    clipped_norm, is_fin = grad_norm_and_finite(model.params())
    assert is_fin and abs(clipped_norm - target_max) / max(target_max, 1e-6) < 1e-2

    opt = QSOAP(model.params(), lr=1e-3, wd=0.01, master_dtype="fp4")
    guard = NonFiniteGradGuard(max_norm=1.0, zero_grad_on_skip=True)
    model.fwd_bwd(**batches[0])
    rep_ok = guard.step(opt, model.params())
    assert rep_ok.is_finite and rep_ok.stepped and opt.step_count == 1

    weights_snap = {k: p.to_bytes() for k, p in model.param_dict().items()}
    for bad_name, bad_val in (("NaN", float("nan")), ("+Inf", float("inf")), ("-Inf", float("-inf"))):
        model.fwd_bwd(**batches[1])
        tp = model.param_dict()["layers.0.w_q"]
        gc = tp.grad.to_numpy()
        gc[0, 3] = bad_val
        tp.grad.copy_from_numpy(gc)

        rep = guard.step(opt, model.params())
        assert not rep.is_finite and not rep.stepped and opt.step_count == 1
        assert (math.isnan(rep.grad_norm) if bad_name == "NaN" else math.isinf(rep.grad_norm))
        for k, p in model.param_dict().items():
            assert p.to_bytes() == weights_snap[k], f"Weight {k} corrupted on {bad_name} skip!"

    assert guard.skipped_steps == 3 and guard.total_steps == 1
    opt.close()
    model.close()
    print("[PASS] Gate 2: GradAccumulator(K=4) cos>=0.99999, clip_grad_norm exact, NaN/Inf skips with 0 weight corruption!")


def test_4_param_groups_and_freezing() -> None:
    import numpy as np

    from modeltape import Model
    from modeltape.optim import QAdafactor, QSOAP
    from modeltape.train.param_groups import (
        apply_param_groups_step,
        build_param_groups,
        frozen_params,
        trainable_params,
    )

    T, V, D, H, H_kv, Dh, F_dim, L = 32, 64, 64, 4, 2, 16, 128, 2
    rng = np.random.default_rng(404)
    batch = {
        "tokens": rng.integers(0, V, size=(T,), dtype=np.int32),
        "targets": rng.integers(0, V, size=(T,), dtype=np.int32),
        "pos": np.arange(T, dtype=np.int32),
    }

    for opt_cls in (QSOAP, QAdafactor):
        model = Model.from_source(DUMMY_DENSE_GQA, cudagraph=True, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=77)
        groups = build_param_groups(
            model,
            lr=1e-3,
            wd=0.05,
            no_decay_1d=True,
            no_decay_embed=True,
            freeze=["w_tok", "layers.0.w_k"],
            lr_overrides={"layers.0.w_q": 1e-2, "layers.1.w_q": 1e-5},
        )
        by_name = {pn: g for g in groups for pn in g.param_names}
        assert by_name["w_tok"].frozen and by_name["layers.0.w_k"].frozen
        assert by_name["w_out"].wd == 0.0 and by_name["layers.0.w_n1"].wd == 0.0 and by_name["layers.0.w_n2"].wd == 0.0
        assert by_name["layers.0.w_v"].wd == 0.05
        assert abs(by_name["layers.0.w_q"].lr - 1e-2) < 1e-12 and abs(by_name["layers.1.w_q"].lr - 1e-5) < 1e-12
        assert len(frozen_params(groups)) == 2 and len(trainable_params(groups)) == len(model.params()) - 2

        opt = opt_cls(model.params(), lr=1e-3, wd=0.05, master_dtype="bf16", seed=99)
        frozen_before = {
            "w_tok": model.param_dict()["w_tok"].to_bytes(),
            "layers.0.w_k": model.param_dict()["layers.0.w_k"].to_bytes(),
        }
        q0_before = model.param_dict()["layers.0.w_q"].to_numpy()
        q1_before = model.param_dict()["layers.1.w_q"].to_numpy()

        for step in range(5):
            model.fwd_bwd(**batch)
            apply_param_groups_step(opt, groups)
            assert opt.step_count == step + 1

        for fname, raw0 in frozen_before.items():
            assert model.param_dict()[fname].to_bytes() == raw0, f"{opt_cls.__name__} mutated frozen {fname}!"

        dq0 = float(np.linalg.norm(model.param_dict()["layers.0.w_q"].to_numpy() - q0_before))
        dq1 = float(np.linalg.norm(model.param_dict()["layers.1.w_q"].to_numpy() - q1_before))
        assert dq0 > dq1 * 5.0 and dq0 > 1e-3
        opt.close()
        model.close()

    m_a = Model.from_source(DUMMY_DENSE_GQA, cudagraph=True, L=1, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=55)
    m_b = Model.from_source(DUMMY_DENSE_GQA, cudagraph=True, L=1, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=55)
    opt_a = QSOAP(m_a.params(), lr=1e-3, wd=0.01, master_dtype="fp4", seed=4242)
    opt_b = QSOAP(m_b.params(), lr=1e-3, wd=0.01, master_dtype="fp4", seed=4242)
    groups_b = build_param_groups(m_b, lr=1e-3, wd=0.01, no_decay_1d=False, no_decay_embed=False)
    for _ in range(3):
        assert abs(m_a.fwd_bwd(**batch).item() - m_b.fwd_bwd(**batch).item()) < 1e-6
        opt_a.step()
        apply_param_groups_step(opt_b, groups_b)
    for k in m_a.param_dict():
        assert m_a.param_dict()[k].to_bytes() == m_b.param_dict()[k].to_bytes()
    opt_a.close()
    opt_b.close()
    m_a.close()
    m_b.close()

    # Verify QSOAP fused_batch=True vs fused_batch=False parity under split decay/no_decay groups (including QR refresh).
    m_c = Model.from_source(DUMMY_DENSE_GQA, cudagraph=True, L=2, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=66)
    m_d = Model.from_source(DUMMY_DENSE_GQA, cudagraph=True, L=2, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=66)
    opt_c = QSOAP(
        m_c.params(), lr=1e-3, wd=0.05, precond_freq=5, master_dtype="bf16",
        stochastic_rounding=False, cautious=False, fused_batch=True, seed=4242,
    )
    opt_d = QSOAP(
        m_d.params(), lr=1e-3, wd=0.05, precond_freq=5, master_dtype="bf16",
        stochastic_rounding=False, cautious=False, fused_batch=False, seed=4242,
    )
    groups_c = build_param_groups(m_c, lr=1e-3, wd=0.05, no_decay_1d=True, no_decay_embed=True)
    groups_d = build_param_groups(m_d, lr=1e-3, wd=0.05, no_decay_1d=True, no_decay_embed=True)
    assert len(groups_c) >= 2
    for _ in range(6):
        lc = m_c.fwd_bwd(**batch).item()
        ld = m_d.fwd_bwd(**batch).item()
        assert abs(lc - ld) < 1e-3, f"QSOAP fused vs unfused param_groups loss diff: {lc} vs {ld}"
        apply_param_groups_step(opt_c, groups_c)
        apply_param_groups_step(opt_d, groups_d)
    for k in m_c.param_dict():
        wc = m_c.param_dict()[k].to_numpy().astype(np.float32).ravel()
        wd = m_d.param_dict()[k].to_numpy().astype(np.float32).ravel()
        cos = float(np.dot(wc, wd) / (np.linalg.norm(wc) * np.linalg.norm(wd) + 1e-12))
        assert cos > 0.999, f"QSOAP fused vs unfused param_groups mismatch on {k}: cos={cos:.6f}"
        nrm_ratio = float(np.linalg.norm(wc) / (np.linalg.norm(wd) + 1e-12))
        assert 0.98 < nrm_ratio < 1.02, f"QSOAP fused vs unfused norm drift on {k}: ratio={nrm_ratio:.4f}"
    opt_c.close()
    opt_d.close()
    m_c.close()
    m_d.close()
    print("[PASS] Gate 4: build_param_groups + apply_param_groups_step (no-decay 1D/embed, custom LR, bit-exact freeze) PASS!")
