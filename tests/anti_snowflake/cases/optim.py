"""Anti-Snowflake stress & perf-cliff cases: Low-Bit Optimizers (QAdafactor / QSOAP)."""

from __future__ import annotations

import math

import torch

from modeltape.optim import QAdafactor, QSOAP
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.tensor import GpuTensor
from tests.anti_snowflake.harness import CaseResult, check_finite, cleanup, rec, rec_cliff, run_case
from tests.bench.engines.optim import _opt_max_spills
from tests.bench.runner import bench_wall_ms, copy_torch_to_mt, cosine_sim, mt_to_torch


def stress_optim() -> None:
    print("\n=== [ANTI-SNOWFLAKE 6B] Optimizers (QAdafactor / QSOAP odd 1D/2D/3D x bf16/fp8/fp6/fp4) ===")
    torch.manual_seed(651)
    shapes = [(17,), (73, 131), (4096, 4096), (64, 512, 128)]
    for opt_name, cls in [("QAdafactor", QAdafactor), ("QSOAP", QSOAP)]:
        for dt in ("bf16", "fp8", "fp6", "fp4"):
            for sh in shapes:
                def _do(opt_name=opt_name, cls=cls, dt=dt, sh=sh):
                    w = torch.randn(sh, device="cuda", dtype=torch.bfloat16) * 0.02
                    g = torch.randn(sh, device="cuda", dtype=torch.bfloat16) * 0.01
                    p = GpuTensor.alloc(sh, "bf16", name="p")
                    p.grad = GpuTensor.alloc(sh, "bf16", name="dp")
                    copy_torch_to_mt(w, p)
                    copy_torch_to_mt(g, p.grad)
                    kw = dict(lr=1e-3, master_dtype=dt, eco_alpha=1.0, strict_spills=True)
                    if opt_name == "QSOAP":
                        kw["precond_freq"] = 5
                        kw["max_precond_dim"] = 512
                    opt = cls([p], **kw)
                    for _ in range(3):
                        opt.step()
                    CudaDriver.get().ctx_sync()
                    w_after = mt_to_torch(p)
                    sp = _opt_max_spills(opt)
                    opt.close()
                    p.grad.free()
                    p.free()
                    fin = check_finite(w_after)
                    c = cosine_sim(w_after.float() - w.float(), -g.float())
                    return c, sp, None, (fin and sp == 0 and c > 0.1), f"descent_cos={c:.4f}"
                run_case("optim", f"{opt_name}({dt})", "x".join(map(str, sh)), _do)


def cliff_optim() -> None:
    print("\n=== [PERF-CLIFF 6B] Low-Bit Optimizers Stability (QAdafactor & QSOAP FP4) ===")
    torch.manual_seed(807)
    for name, cls in [("QAdafactor", QAdafactor), ("QSOAP", QSOAP)]:
        base_bw = None
        for lbl, sh in [("canon 4096^2", (4096, 4096)), ("3840x3584", (3840, 3584)), ("5120x3072", (5120, 3072)), ("14336x4096", (14336, 4096))]:
            try:
                w = torch.randn(sh, device="cuda", dtype=torch.bfloat16) * 0.02
                g = torch.randn(sh, device="cuda", dtype=torch.bfloat16) * 0.01
                p = GpuTensor.alloc(sh, "bf16", name="w")
                p.grad = GpuTensor.alloc(sh, "bf16", name="dw")
                copy_torch_to_mt(w, p); copy_torch_to_mt(g, p.grad)
                kw = dict(lr=1e-3, master_dtype="fp4", eco_alpha=1.0, strict_spills=True)
                if name == "QSOAP":
                    kw["precond_freq"] = 10
                    kw["max_precond_dim"] = 512
                opt = cls([p], **kw)
                opt.step()
                ms = bench_wall_ms(lambda: opt.step(), 2, 10)
                opt.close(); p.grad.free(); p.free()
                ges = math.prod(sh) / (ms * 1e6)
                if base_bw is None:
                    base_bw = ges
                rec_cliff("optim", f"{name}-FP4", lbl, f"{sh[0]}x{sh[1]}", ges, base_bw, "GE/s")
                del w, g
            except Exception as exc:
                rec(CaseResult("optim", f"CLIFF:{name} {lbl}", f"{sh[0]}x{sh[1]}", "FAIL", detail=str(exc)[:120]))
            cleanup()
