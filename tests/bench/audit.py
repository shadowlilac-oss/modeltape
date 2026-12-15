"""Dynamic SM121A csrc/**/*.cu 0-spill, <=99KB SMEM, Blackwell SASS & zero-PyTorch audit."""

from __future__ import annotations

import ast
import subprocess
from collections import defaultdict
from pathlib import Path

from modeltape.codegen.nvcc_cache import SM121A_MAX_SMEM_BYTES, compile_csrc_file
from tests.bench.runner import ROOT

# Subsystem-level Blackwell SM121A SASS expectations (evaluated over ALL *.cu files in each csrc/<dir>/).
DIR_SASS_EXPECTATIONS: dict[str, tuple[str, ...]] = {
    "core": ("LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "REDG", "SHFL.BFLY"),
    "weights": ("F2FP.", "LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "SHFL.BFLY"),
    "train": ("LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "SHFL.BFLY"),
    "elementwise": ("LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "UBLKRED", "MUFU.RSQ", "MUFU.TANH", "SHFL.BFLY"),
    "loss_ce": ("HMMA.16816.F32", "OMMA.SF.SP", "LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "MUFU.EX2", "MUFU.TANH", "F2FP.", "SHFL.BFLY"),
    "gemm": (
        "HMMA.16816.F32", "QMMA.SF.16832", "QMMA.SF.SP", "OMMA.SF.16864", "OMMA.SF.SP",
        "UTMALDG.2D", "UGETNEXTWORKID", "F2FP.", "F2FP.SATFINITE.S2_6", "VIADD.U8x4",
    ),
    "moe": ("OMMA.SF.16864", "OMMA.SF.SP", "REDG", "UTMALDG.2D", "UGETNEXTWORKID", "MUFU.TANH", "F2FP.", "SHFL.BFLY"),
    "attention": (
        "HMMA.16816.F32", "QMMA.SF.16832", "OMMA.SF.16864", "OMMA.SF.SP",
        "LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "REDG",
        "MUFU.EX2", "MUFU.TANH", "F2FP.", "SHFL.BFLY",
    ),
    "indexer": (
        "HMMA.16816.F32", "QMMA.SF.16832", "OMMA.SF.16864", "OMMA.SF.SP",
        "LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "REDG",
        "MUFU.EX2", "MUFU.TANH", "MUFU.RSQ", "F2FP.", "SHFL.BFLY",
    ),
    "linear_attn": ("HMMA.16816.F32", "QMMA.SF", "OMMA.SF", "LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "MUFU.EX2", "MUFU.RSQ", "MUFU.TANH", "F2FP.", "SHFL.BFLY"),
    "memory": ("LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "UBLKRED", "REDG", "HMMA.16816.F32", "MUFU.RSQ", "MUFU.TANH", "F2FP.", "SHFL.BFLY"),
    "optim": ("LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "UBLKRED", "HMMA.16816.F32", "F2FP.", "SHFL.BFLY"),
}

ENGINE_TO_CSRC_DIRS: dict[str, tuple[str, ...]] = {
    "elem": ("core", "elementwise"),
    "ce": ("loss_ce",),
    "gemm": ("gemm",),
    "moe": ("moe",),
    "attn": ("attention",),
    "indexer": ("indexer",),
    "linear": ("linear_attn",),
    "memory": ("memory",),
    "optim": ("optim",),
}

ALL_SASS_PATTERNS: tuple[str, ...] = (
    "HMMA.16816.F32", "QMMA.SF.16832", "QMMA.SF.SP", "QMMA.SF", "OMMA.SF.16864", "OMMA.SF.SP", "OMMA.SF",
    "UTMALDG.2D", "UGETNEXTWORKID",
    "LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "UBLKRED", "REDG",
    "MUFU.EX2", "MUFU.TANH", "MUFU.RSQ", "F2FP.SATFINITE.S2_6", "F2FP.", "VIADD.U8x4", "SHFL.BFLY",
)


def audit_zero_torch_imports() -> bool:
    pkg = ROOT / "modeltape"
    forbidden = ("torch", "tensorflow", "jax", "flax")
    bad: list[str] = []
    for py in sorted(pkg.rglob("*.py")):
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top in forbidden:
                        bad.append(f"{py.relative_to(ROOT)}:{node.lineno} import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                if top in forbidden:
                    bad.append(f"{py.relative_to(ROOT)}:{node.lineno} from {node.module}")
    if bad:
        print(f"[FAIL] Forbidden ML framework import(s) inside modeltape/: {bad}")
        return False
    print("[PASS] Audit: ZERO `import torch/tensorflow/jax/flax` inside modeltape/")
    return True


def discover_csrc_modules(subdirs: list[str] | None = None) -> dict[str, list[str]]:
    """Dynamically discover all csrc/<subdir>/**/*.cu files grouped by top-level subdir."""
    csrc_root = ROOT / "csrc"
    grouped: dict[str, list[str]] = defaultdict(list)
    for cu in sorted(csrc_root.rglob("*.cu")):
        rel = cu.relative_to(csrc_root).as_posix()
        top = rel.split("/", 1)[0]
        if top == "common":
            continue
        if subdirs is None or top in subdirs:
            grouped[top].append(rel)
    if subdirs is not None:
        for d in subdirs:
            grouped.setdefault(d, [])
    return dict(grouped)


def audit_csrc_sass(engines: set[str]) -> bool:
    dirs: list[str] = []
    for eng in sorted(engines):
        for d in ENGINE_TO_CSRC_DIRS.get(eng, ()):
            if d not in dirs:
                dirs.append(d)

    grouped = discover_csrc_modules(dirs)
    print("\n=== [GATE 0] Dynamic SM121A csrc/**/*.cu 0-Spill, <=99KB SMEM & Blackwell SASS Audit ===")
    all_ok = True
    for d in dirs:
        files = grouped.get(d, [])
        if not files:
            all_ok = False
            print(f"  [FAIL] csrc/{d}/: no .cu files discovered!", flush=True)
            continue
        dir_counts: dict[str, int] = defaultdict(int)
        dir_ok = True
        for rel in files:
            try:
                cubin = compile_csrc_file(rel, strict_spills=True, verify_sass=False)
                sass_txt = subprocess.check_output(["cuobjdump", "--dump-sass", str(cubin.cubin_path)], text=True)
                counts = {p: sass_txt.count(p) for p in ALL_SASS_PATTERNS if sass_txt.count(p) > 0}
                for k, v in counts.items():
                    dir_counts[k] += v
                max_regs = max((k.regs for k in cubin.kernels), default=0)
                max_smem = max((k.smem_bytes for k in cubin.kernels), default=0)
                max_spill = max((max(k.spill_stores, k.spill_loads) for k in cubin.kernels), default=0)
                ok = (max_spill == 0) and (max_smem <= SM121A_MAX_SMEM_BYTES)
                dir_ok &= ok
                tag = "PASS" if ok else "FAIL"
                print(
                    f"  [{tag}] {rel:32s}: {len(cubin.kernels):2d} kernels, max_regs={max_regs:3d}, "
                    f"max_smem={max_smem:5d}B, spill={max_spill}B | sass={counts}",
                    flush=True,
                )
            except Exception as exc:
                dir_ok = False
                print(f"  [FAIL] {rel:32s}: {exc}", flush=True)

        expected = DIR_SASS_EXPECTATIONS.get(d, ())
        missing = [p for p in expected if dir_counts.get(p, 0) == 0]
        if missing:
            dir_ok = False
            print(f"  [FAIL] csrc/{d}/ missing expected Blackwell SASS: {missing}", flush=True)
        all_ok &= dir_ok
    return all_ok
