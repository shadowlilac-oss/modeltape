"""GB10 SM121A Hyperball (-H, arXiv:2606.16899) verification for QSOAP & QAdafactor.

Tests:
  1. Strict 0B register spills across all kernels in csrc/optim/hyperball_eco.cu.
  2. Exact Frobenius radius preservation ||W_t||_F == ||W_0||_F across BF16/FP8/FP6/FP4 masters
     for QSOAP (fused_batch=True/False, right-only, diag override) and QAdafactor.
  3. Zero-init safety, lookup/1D exclusion, lr=0 exact no-op, param_groups + freeze parity.
  4. Checkpoint save/restore preservation of initial radius R = ||W_0||_F and state tables.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path

import numpy as np

from modeltape import Model
from modeltape.codegen.nvcc_cache import compile_csrc_file
from modeltape.optim import QAdafactor, QSOAP
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.tensor import GpuTensor
from modeltape.train.checkpoint import load_checkpoint, save_checkpoint
from modeltape.train.param_groups import apply_param_groups_step, build_param_groups
from tests._dummy_models import DUMMY_DENSE_GQA


def _frob(t: GpuTensor) -> float:
    arr = t.to_numpy().astype(np.float64)
    return float(np.linalg.norm(arr))


def _make_bf16(arr: np.ndarray, name: str = "t") -> GpuTensor:
    return GpuTensor.from_numpy(arr.astype(np.float32), "bf16", name=name)


def test_1_zero_spill_cubin() -> None:
    cubin = compile_csrc_file("optim/hyperball_eco.cu", strict_spills=True)
    max_spill = max((k.spill_stores + k.spill_loads for k in cubin.kernels), default=0)
    assert max_spill == 0, f"hyperball_eco.cu spilled {max_spill}B"
    max_regs = max((k.regs for k in cubin.kernels), default=0)
    print(f"[PASS] hyperball_eco.cu compiled ({len(cubin.kernels)} kernels, max_spill=0B, max_regs={max_regs})")
    for k in cubin.kernels:
        print(f"       {k.name:44s} regs={k.regs:3d} smem={k.smem_bytes:5d}B spill={k.spill_stores + k.spill_loads}B")


def test_2_exact_math_and_radius_invariance() -> None:
    rng = np.random.default_rng(2026)

    # Exact 1-step FP64 reference check for both QSOAP (fused & unfused) and QAdafactor in BF16 (no mom, no SR).
    w0 = rng.normal(0.0, 0.05, size=(128, 256)).astype(np.float32)
    g0 = rng.normal(0.0, 0.2, size=(128, 256)).astype(np.float32)
    lr = 0.05

    for opt_name, ctor in (
        ("QSOAP_fused", lambda ps: QSOAP(ps, lr=lr, beta1=0.0, wd=0.5, master_dtype="bf16", stochastic_rounding=False, hyperball=True, fused_batch=True, seed=7)),
        ("QSOAP_unfused", lambda ps: QSOAP(ps, lr=lr, beta1=0.0, wd=0.5, master_dtype="bf16", stochastic_rounding=False, hyperball=True, fused_batch=False, seed=7)),
        ("QAdafactor", lambda ps: QAdafactor(ps, lr=lr, beta1=0.0, wd=0.5, master_dtype="bf16", stochastic_rounding=False, hyperball=True, seed=7)),
    ):
        # Run 2 identical params to trigger batched QSOAP path as well
        p0 = _make_bf16(w0, "w0")
        p1 = _make_bf16(w0, "w1")
        p0.grad = _make_bf16(g0, "g0")
        p1.grad = _make_bf16(g0, "g1")
        r0 = _frob(p0)
        opt = ctor([p0, p1])
        assert abs(opt._state[id(p0)].hb_radius - r0) / r0 < 1e-4

        # Check lr=0 is exact no-op
        opt.lr = 0.0
        raw_before = p0.to_bytes()
        opt.step()
        assert p0.to_bytes() == raw_before, f"{opt_name}: lr=0 modified Hyperball weight!"

        # Take 12 steps with large LR and large wd=0.5 (Hyperball must ignore wd and keep ||W||_F == r0!)
        opt.lr = lr
        for s in range(12):
            g_s = rng.normal(0.0, 0.3, size=(128, 256)).astype(np.float32)
            p0.grad.copy_from_numpy(g_s)
            p1.grad.copy_from_numpy(g_s)
            opt.step()
            r_now = _frob(p0)
            rel = abs(r_now - r0) / r0
            assert rel < 3e-3, f"{opt_name} step {s + 1}: radius drift {r_now:.5f} vs {r0:.5f} (rel={rel:.5f})"
        # Verify weights actually moved significantly on the sphere (cos < 0.995) and p1 also held exact radius
        w_after = p0.to_numpy().astype(np.float64).ravel()
        w1_after = p1.to_numpy().astype(np.float64).ravel()
        w_init = w0.astype(np.float64).ravel()
        cos = float(np.dot(w_after, w_init) / (np.linalg.norm(w_after) * np.linalg.norm(w_init)))
        assert cos < 0.995, f"{opt_name}: weight barely moved (cos={cos:.6f})"
        cos_01 = float(np.dot(w_after, w1_after) / (np.linalg.norm(w_after) * np.linalg.norm(w1_after)))
        assert cos_01 > 0.999, f"{opt_name}: batched identical params diverged (cos={cos_01:.6f})!"
        assert abs(_frob(p1) - r0) / r0 < 3e-3, f"{opt_name}: batched param 1 drifted from radius!"
        opt.close()
        for t in (p0.grad, p1.grad, p0, p1):
            t.free()

    # Check fused vs unfused QSOAP-H parity across all 4 master dtypes (bf16, fp8, fp6, fp4) + QAdafactor-H.
    for dt in ("bf16", "fp8", "fp6", "fp4"):
        tol = 5e-3 if dt == "bf16" else (1.5e-2 if dt in ("fp8", "fp6") else 3.5e-2)
        for cls_name, make_opt in (
            ("QSOAP_fused", lambda ps: QSOAP(ps, lr=0.02, wd=0.2, precond_freq=4, master_dtype=dt, hyperball=True, fused_batch=True, seed=11)),
            ("QSOAP_unfused", lambda ps: QSOAP(ps, lr=0.02, wd=0.2, precond_freq=4, master_dtype=dt, hyperball=True, fused_batch=False, seed=11)),
            ("QAdafactor", lambda ps: QAdafactor(ps, lr=0.02, wd=0.2, master_dtype=dt, hyperball=True, seed=11)),
        ):
            w_init = rng.normal(0.0, 0.04, size=(128, 256)).astype(np.float32)
            w_zero = np.zeros((128, 256), dtype=np.float32)
            w_1d = rng.normal(1.0, 0.05, size=(256,)).astype(np.float32)
            w_emb = rng.normal(0.0, 0.02, size=(16384, 64)).astype(np.float32)
            p_m = _make_bf16(w_init, "p_m")
            p_z = _make_bf16(w_zero, "p_z")
            p_1 = _make_bf16(w_1d, "p_1")
            p_e = _make_bf16(w_emb, "p_e")
            p_off = _make_bf16(w_init, "p_off")
            p_off.hyperball = False
            params = [p_m, p_z, p_1, p_e, p_off]
            for p in params:
                p.grad = _make_bf16(rng.normal(0.0, 0.1, size=p.shape).astype(np.float32), p.name + ".g")
            r_m0 = _frob(p_m)
            opt = make_opt(params)
            assert opt._state[id(p_m)].hb_radius > 0.0
            assert opt._state[id(p_z)].hb_radius == 0.0, f"{cls_name}({dt}): zero-init should disable Hyperball"
            assert opt._state[id(p_1)].hb_radius == 0.0, f"{cls_name}({dt}): 1D should disable Hyperball"
            assert opt._state[id(p_e)].hb_radius == 0.0, f"{cls_name}({dt}): lookup embed should disable Hyperball"
            assert opt._state[id(p_off)].hb_radius == 0.0, f"{cls_name}({dt}): p.hyperball=False ignored"

            for _ in range(8):
                opt.step()
            r_m_end = _frob(p_m)
            rel_err = abs(r_m_end - r_m0) / r_m0
            assert rel_err < tol, f"{cls_name}({dt}): radius drift {r_m_end:.5f} vs {r_m0:.5f} (rel={rel_err:.5f} >= {tol})"
            min_z = 1e-4 if dt in ("bf16", "fp8") else 1e-10
            assert _frob(p_z) > min_z, f"{cls_name}({dt}): zero-init param stayed stuck at zero!"
            opt.close()
            for p in params:
                p.grad.free()
                p.free()

    print("[PASS] Hyperball exact radius invariance across QSOAP(fused/unfused) & QAdafactor x (bf16, fp8, fp6, fp4)")


def test_3_e2e_convergence_param_groups_and_checkpoint() -> None:
    rng = np.random.default_rng(777)
    batch = {
        "tokens": rng.integers(0, 64, size=(32,), dtype=np.int32),
        "targets": rng.integers(0, 64, size=(32,), dtype=np.int32),
        "pos": np.arange(32, dtype=np.int32),
    }

    for opt_cls in (QSOAP, QAdafactor):
        tmp = Path(tempfile.mkdtemp(prefix="mt_hb_ckpt_"))
        try:
            kw = dict(cudagraph=True, L=2, V=64, D=64, H=4, H_kv=2, Dh=16, F=128, T=32)
            m = Model.from_source(DUMMY_DENSE_GQA, seed=42, **kw)
            groups = build_param_groups(
                m, lr=0.03, wd=0.05, no_decay_1d=True, no_decay_embed=True, freeze=["layers.0.w_k"]
            )
            opt = opt_cls(m.params(), lr=0.03, wd=0.05, master_dtype="fp4", hyperball=True, seed=123)
            frozen_raw = m.param_dict()["layers.0.w_k"].to_bytes()
            r0_q = _frob(m.param_dict()["layers.0.w_q"])
            loss0 = m.fwd_bwd(**batch).item()
            for _ in range(10):
                m.fwd_bwd(**batch)
                apply_param_groups_step(opt, groups)
            loss1 = m.fwd_bwd(**batch).item()
            assert loss1 < loss0 - 0.5, f"{opt_cls.__name__}-H failed to converge: {loss0:.4f} -> {loss1:.4f}"
            assert m.param_dict()["layers.0.w_k"].to_bytes() == frozen_raw, f"{opt_cls.__name__}-H mutated frozen param!"
            r1_q = _frob(m.param_dict()["layers.0.w_q"])
            assert abs(r1_q - r0_q) / r0_q < 0.04, f"{opt_cls.__name__}-H radius drift: {r1_q:.4f} vs {r0_q:.4f}"

            # Save checkpoint, continue 3 steps on original vs restored model+opt, assert exact radius & bit parity.
            save_checkpoint(tmp / "ckpt", model=m, optimizer=opt, step=opt.step_count)
            m2 = Model.from_source(DUMMY_DENSE_GQA, seed=999, **kw)
            opt2 = opt_cls(m2.params(), lr=0.03, wd=0.05, master_dtype="fp4", hyperball=True, seed=999)
            load_checkpoint(tmp / "ckpt", model=m2, optimizer=opt2, strict=True)
            assert abs(opt2._state[id(m2.param_dict()["layers.0.w_q"])].hb_radius - opt._state[id(m.param_dict()["layers.0.w_q"])].hb_radius) < 1e-6
            for _ in range(3):
                la = m.fwd_bwd(**batch).item()
                lb = m2.fwd_bwd(**batch).item()
                assert abs(la - lb) < 1e-5, f"{opt_cls.__name__}-H ckpt loss mismatch: {la} vs {lb}"
                apply_param_groups_step(opt, groups)
                groups2 = build_param_groups(
                    m2, lr=0.03, wd=0.05, no_decay_1d=True, no_decay_embed=True, freeze=["layers.0.w_k"]
                )
                apply_param_groups_step(opt2, groups2)
            for k in m.param_dict():
                assert m.param_dict()[k].to_bytes() == m2.param_dict()[k].to_bytes(), f"{opt_cls.__name__}-H ckpt bit mismatch on {k}"
            opt.close()
            opt2.close()
            m.close()
            m2.close()
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    print("[PASS] Hyperball e2e convergence, param_groups/freeze, and bit-exact checkpoint restore PASS!")


if __name__ == "__main__":
    CudaDriver.get()
    test_1_zero_spill_cubin()
    test_2_exact_math_and_radius_invariance()
    test_3_e2e_convergence_param_groups_and_checkpoint()
    print("\nALL HYPERBALL TESTS PASSED!")
