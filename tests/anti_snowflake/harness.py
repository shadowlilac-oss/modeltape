"""Shared Anti-Snowflake harness: result recording, finite checks, cliff gates, magic-shape audit."""

from __future__ import annotations

import gc
import math
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLIFF_MIN_RATIO = 0.65  # Perturbed shape/flag must retain >= 65% of canonical TFLOPS or GB/s!


@dataclass
class CaseResult:
    engine: str
    name: str
    shape: str
    status: str
    cos_min: float | None = None
    spills: int = 0
    cg_ok: bool | None = None
    detail: str = ""


RESULTS: list[CaseResult] = []


def cleanup() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def rec(r: CaseResult) -> None:
    RESULTS.append(r)
    cs = f"cos={r.cos_min:.5f}" if (r.cos_min is not None and not math.isnan(r.cos_min)) else "cos=N/A"
    cg = "CG:OK" if r.cg_ok is True else ("CG:FAIL" if r.cg_ok is False else "CG:-")
    print(f"  [{r.status:4s}] {r.engine:6s} | {r.name:34s} | {r.shape:28s} | {cs:11s} | sp={r.spills} | {cg:7s} | {r.detail}")


def rec_cliff(
    engine: str, group: str, label: str, shape: str,
    val: float, base: float, unit: str, min_ratio: float = CLIFF_MIN_RATIO,
) -> None:
    ratio = val / max(base, 1e-9)
    ok = ratio >= min_ratio
    rec(CaseResult(
        engine, f"CLIFF:{group} {label}", shape, "PASS" if ok else "FAIL",
        None, 0, None, f"{val:.1f} {unit} vs canon {base:.1f} {unit} ({ratio * 100:.1f}%, min {min_ratio * 100:.0f}%)",
    ))


def check_finite(*tensors: torch.Tensor | None) -> bool:
    for t in tensors:
        if t is None:
            continue
        if not torch.isfinite(t).all().item():
            return False
    return True


def run_case(engine: str, name: str, shape: str, fn: Callable[[], tuple]) -> None:
    try:
        cos_min, spills, cg_ok, ok, detail = fn()
        rec(CaseResult(engine, name, shape, "PASS" if ok else "FAIL", cos_min, spills, cg_ok, detail))
    except Exception as exc:
        tb = traceback.format_exc().strip().splitlines()[-1]
        rec(CaseResult(engine, name, shape, "FAIL", None, -1, None, f"{type(exc).__name__}: {str(exc)[:140]} ({tb[:60]})"))
    finally:
        cleanup()


def audit_no_magic_shape_hardcoding() -> bool:
    """Static audit (#47): reject hardcoded benchmark/model dimensions in csrc/ and modeltape/ops/."""
    pat = re.compile(r"\b(?:==|!=)\s*(?:3840|3072|3584|5120|2688|3328|2777|3000|14336|11008|15360|1408|1152|151936|128256|262144)\b")
    hits: list[str] = []
    for folder in (ROOT / "csrc", ROOT / "modeltape" / "ops", ROOT / "modeltape" / "optim"):
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.suffix not in (".cu", ".cuh", ".py"):
                continue
            for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("//", 1)[0].split("#", 1)[0]
                if pat.search(code):
                    hits.append(f"{p.relative_to(ROOT)}:{lineno}: {code.strip()}")
    if hits:
        for h in hits:
            rec(CaseResult("audit", "MAGIC_SHAPE_HARDCODING", "-", "FAIL", detail=h[:140]))
        return False
    print("[PASS] Static Audit (#47): ZERO hardcoded model/benchmark shape checks across csrc/, ops/, optim/!")
    return True
