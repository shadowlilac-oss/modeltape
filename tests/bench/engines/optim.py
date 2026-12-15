"""ENGINE 8B: Low-Bit Optimizers (QAdafactor-ECO & QSOAP-ECO) vs sm121_lowbit_optimizer.py."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from modeltape.optim import QAdafactor, QSOAP
from modeltape.runtime.tensor import GpuTensor
from tests.bench.runner import (
    SPEED_TOLERANCE_RATIO,
    BenchRow,
    bench_torch_ms,
    bench_wall_ms,
    cleanup_gpu,
    copy_torch_to_mt,
    cosine_sim,
    load_godfile,
    mt_to_torch,
    record_row,
)


def _opt_max_spills(opt: Any) -> int:
    cubins: list[Any] = []
    if getattr(opt, "cubin", None) is not None:
        cubins.append(opt.cubin)
    cs = getattr(opt, "cubins", None)
    if isinstance(cs, dict):
        cubins.extend(cs.values())
    elif isinstance(cs, (list, tuple)):
        cubins.extend(cs)
    return max((max(k.spill_stores, k.spill_loads) for c in cubins for k in getattr(c, "kernels", ())), default=0)


def bench_optim(godfiles_dir: Path, quick: bool = False) -> None:
    print("\n=== [ENGINE 8B] Low-Bit Optimizers: QAdafactor-ECO & QSOAP-ECO (vs sm121_lowbit_optimizer.py) ===")
    god = load_godfile("sm121_lowbit_optimizer", godfiles_dir)
    torch.manual_seed(91)

    shape = (4096, 4096)
    numel = math.prod(shape)
    it = 6 if quick else 15

    w_init = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.02
    g_bf16 = torch.randn(shape, device="cuda", dtype=torch.bfloat16) * 0.01

    # QAdafactor-ECO (FP4 master)
    try:
        p_mt = GpuTensor.alloc(shape, "bf16", name="w")
        p_mt.grad = GpuTensor.alloc(shape, "bf16", name="dw")
        copy_torch_to_mt(w_init, p_mt)
        copy_torch_to_mt(g_bf16, p_mt.grad)
        opt_mt = QAdafactor([p_mt], lr=1e-3, master_dtype="fp4", eco_alpha=1.0, strict_spills=True)
        opt_mt.step()
        w_after = mt_to_torch(p_mt)
        descent_cos = cosine_sim(w_after.float() - w_init.float(), -g_bf16.float())
        mt_ms = bench_wall_ms(lambda: opt_mt.step(), 3, it)
        mt_bpp = opt_mt.state_bytes() / float(numel)
        mt_sp = _opt_max_spills(opt_mt)
        opt_mt.close()
        p_mt.grad.free()
        p_mt.free()

        p_g = nn.Parameter(w_init.clone())
        p_g.grad = g_bf16.clone()
        opt_g = god.SM121LowBitAdafactor(
            [p_g], lr=1e-3, master_dtype="fp4", mom_dtype="mxfp8", beta1=0.9,
            tiled_groups=8, use_eco=True, scale_hysteresis=True,
        )
        opt_g.step()
        god_ms = bench_torch_ms(lambda: opt_g.step(), 3, it)
        god_bpp = opt_g.memory_bytes()["total_bytes"] / float(numel)
        del p_g, opt_g
        cleanup_gpu()

        vram_ok = mt_bpp <= max(2.5, god_bpp * 1.25)
        ok = (mt_sp == 0) and (descent_cos > 0.3) and vram_ok and (mt_ms / god_ms <= SPEED_TOLERANCE_RATIO)
        record_row(BenchRow(
            "optim", "QAdafactor-ECO (FP4)", f"{shape[0]}x{shape[1]}", "step",
            mt_ms, god_ms, mt_ms / god_ms, f"VRAM={mt_bpp:.2f}B/p(god={god_bpp:.2f}B/p)",
            descent_cos, mt_sp, None, "PASS" if ok else "FAIL", f"vram_ok={vram_ok}",
        ))
    except Exception as exc:
        record_row(BenchRow("optim", "QAdafactor-ECO (FP4)", f"{shape[0]}x{shape[1]}", "step", status="FAIL", note=str(exc)[:140]))

    # QSOAP-ECO (FP4 master) on (512, 512) and (4096, 4096)
    for sh_s in ((512, 512), (4096, 4096)):
        n_s = math.prod(sh_s)
        ws = torch.randn(sh_s, device="cuda", dtype=torch.bfloat16) * 0.02
        gs = torch.randn(sh_s, device="cuda", dtype=torch.bfloat16) * 0.01
        try:
            p_mt = GpuTensor.alloc(sh_s, "bf16", name="w")
            p_mt.grad = GpuTensor.alloc(sh_s, "bf16", name="dw")
            copy_torch_to_mt(ws, p_mt)
            copy_torch_to_mt(gs, p_mt.grad)
            opt_mt = QSOAP([p_mt], lr=1e-3, precond_freq=10, max_precond_dim=512, master_dtype="fp4", eco_alpha=1.0, strict_spills=True)
            opt_mt.step()
            w_after = mt_to_torch(p_mt)
            descent_cos = cosine_sim(w_after.float() - ws.float(), -gs.float())
            mt_ms = bench_wall_ms(lambda: opt_mt.step(), 2, 10)
            mt_bpp = opt_mt.state_bytes() / float(n_s)
            mt_sp = _opt_max_spills(opt_mt)
            opt_mt.close()
            p_mt.grad.free()
            p_mt.free()

            p_g = nn.Parameter(ws.clone())
            p_g.grad = gs.clone()
            opt_g = god.SM121LowBitSOAP(
                [p_g], lr=1e-3, master_dtype="fp4", mom_dtype="mxfp8", v_dtype="bl4_sr",
                precond_dtype="mxfp8", eig_bits=8, laprop=True, max_precond_dim=512, precondition_frequency=10,
            )
            opt_g.step()
            god_ms = bench_torch_ms(lambda: opt_g.step(), 2, 10)
            god_bpp = opt_g.memory_bytes()["total_bytes"] / float(n_s)
            del p_g, opt_g
            cleanup_gpu()

            vram_ok = mt_bpp <= max(3.5, god_bpp * 1.4)
            ok = (mt_sp == 0) and (descent_cos > 0.2) and vram_ok and (mt_ms / god_ms <= SPEED_TOLERANCE_RATIO)
            record_row(BenchRow(
                "optim", "QSOAP-ECO (FP4)", f"{sh_s[0]}x{sh_s[1]}", "step",
                mt_ms, god_ms, mt_ms / god_ms, f"VRAM={mt_bpp:.2f}B/p(god={god_bpp:.2f}B/p)",
                descent_cos, mt_sp, None, "PASS" if ok else "FAIL", f"vram_ok={vram_ok}",
            ))
        except Exception as exc:
            record_row(BenchRow("optim", "QSOAP-ECO (FP4)", f"{sh_s[0]}x{sh_s[1]}", "step", status="FAIL", note=str(exc)[:140]))
        del ws, gs
        cleanup_gpu()
