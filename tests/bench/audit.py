"""Dynamic SM121A csrc/**/*.cu 0-spill, <=99KB SMEM, <16 barriers, Blackwell SASS & Bible §3.1/§3.2 audit."""

from __future__ import annotations

import ast
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape.codegen.nvcc_cache import SM121A_MAX_SMEM_BYTES, compile_csrc_file

SM121A_MAX_BARRIERS = 16

# Subsystem-level Blackwell SM121A SASS expectations (evaluated over ALL *.cu files in each csrc/<dir>/).
DIR_SASS_EXPECTATIONS: dict[str, tuple[str, ...]] = {
    "core": ("LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "REDG", "SHFL.BFLY"),
    "weights": ("F2FP.", "LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "SHFL.BFLY"),
    "train": ("LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256", "SHFL.BFLY"),
    "elementwise": (
        "LDG.E.EF.ENL2.LTC256B.256",
        "STG.E.EF.ENL2.256",
        "UBLKRED",
        "MUFU.RSQ",
        "MUFU.TANH",
        "SHFL.BFLY",
    ),
    "loss_ce": (
        "HMMA.16816.F32",
        "OMMA.SF.SP",
        "LDG.E.EF.ENL2.LTC256B.256",
        "STG.E.EF.ENL2.256",
        "MUFU.EX2",
        "MUFU.TANH",
        "F2FP.",
        "SHFL.BFLY",
    ),
    "gemm": (
        "HMMA.16816.F32",
        "QMMA.SF.16832",
        "QMMA.SF.SP",
        "OMMA.SF.16864",
        "OMMA.SF.SP",
        "UTMALDG.2D",
        "UGETNEXTWORKID",
        "F2FP.",
        "F2FP.SATFINITE.S2_6",
        "VIADD.U8x4",
    ),
    "moe": (
        "OMMA.SF.16864",
        "OMMA.SF.SP",
        "REDG",
        "UTMALDG.2D",
        "UGETNEXTWORKID",
        "MUFU.TANH",
        "F2FP.",
        "SHFL.BFLY",
    ),
    "attention": (
        "HMMA.16816.F32",
        "QMMA.SF.16832",
        "OMMA.SF.16864",
        "OMMA.SF.SP",
        "LDG.E.EF.EFL2.LTC256B.256",
        "STG.E.NA.EFL2.256",
        "REDG",
        "MUFU.EX2",
        "MUFU.TANH",
        "F2FP.",
        "SHFL.BFLY",
    ),
    "indexer": (
        "HMMA.16816.F32",
        "QMMA.SF.16832",
        "OMMA.SF.16864",
        "OMMA.SF.SP",
        "LDG.E.EF.ENL2.LTC256B.256",
        "STG.E.EF.ENL2.256",
        "REDG",
        "MUFU.EX2",
        "MUFU.TANH",
        "MUFU.RSQ",
        "F2FP.",
        "SHFL.BFLY",
    ),
    "linear_attn": (
        "HMMA.16816.F32",
        "QMMA.SF",
        "OMMA.SF",
        "LDG.E.EF.ENL2.LTC256B.256",
        "STG.E.EF.ENL2.256",
        "MUFU.EX2",
        "MUFU.RSQ",
        "MUFU.TANH",
        "F2FP.",
        "SHFL.BFLY",
    ),
    "memory": (
        "LDG.E.EF.ENL2.LTC256B.256",
        "STG.E.EF.ENL2.256",
        "UBLKRED",
        "REDG",
        "HMMA.16816.F32",
        "MUFU.RSQ",
        "MUFU.TANH",
        "F2FP.",
        "SHFL.BFLY",
    ),
    "optim": (
        "LDG.E.EF.ENL2.LTC256B.256",
        "STG.E.EF.ENL2.256",
        "UBLKRED",
        "HMMA.16816.F32",
        "F2FP.",
        "SHFL.BFLY",
    ),
}

ENGINE_TO_CSRC_DIRS: dict[str, tuple[str, ...]] = {
    "elem": ("core", "elementwise"),
    "weights": ("weights",),
    "train": ("train",),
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
    "HMMA.16816.F32",
    "QMMA.SF.16832",
    "QMMA.SF.SP",
    "QMMA.SF",
    "OMMA.SF.16864",
    "OMMA.SF.SP",
    "OMMA.SF",
    "UTMALDG.2D",
    "UGETNEXTWORKID",
    "LDG.E.EF.ENL2.LTC256B.256",
    "LDG.E.EF.EFL2.LTC256B.256",
    "STG.E.EF.ENL2.256",
    "STG.E.NA.EFL2.256",
    "UBLKRED",
    "REDG",
    "MUFU.EX2",
    "MUFU.TANH",
    "MUFU.RSQ",
    "F2FP.SATFINITE.S2_6",
    "F2FP.",
    "VIADD.U8x4",
    "SHFL.BFLY",
)

FORBIDDEN_BIBLE_32_SASS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("BPT.TRAP", re.compile(r"\bBPT\.TRAP\b")),
)

FORBIDDEN_BIBLE_31_PTX: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("tcgen05.", re.compile(r"\btcgen05\.")),
    ("wgmma.", re.compile(r"\bwgmma\.")),
    ("cvt.rs.", re.compile(r"\bcvt\.rs\.")),
    ("redux.sync.*.f32", re.compile(r"\bredux\.sync\.[A-Za-z0-9_.]*\.f32\b")),
    (".tile::scatter4", re.compile(r"\.tile::scatter4\b")),
    ("cp.async.bulk.*.shared::cluster.global", re.compile(r"\bcp\.async\.bulk\.[^\n\"']*shared::cluster\.global\b")),
)

FORBIDDEN_BIBLE_32_PTX: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("st.async.*.global", re.compile(r"\bst\.async\.(?:[A-Za-z0-9_.:]*\.)?global\b")),
    ("multimem.*", re.compile(r"\bmultimem\.[A-Za-z0-9_.:]+")),
    ("fabric.*", re.compile(r"\bfabric\.[A-Za-z0-9_.:]+")),
)

_C_COMMENT_OR_STR_RE = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')
_SASS_INSN_LINE_RE = re.compile(r"^\s*/\*[0-9a-fA-F]+\*/\s*(.*)$")


def _strip_c_comments(code: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("//"):
            return ""
        if tok.startswith("/*"):
            return "\n" * tok.count("\n")
        return tok

    return _C_COMMENT_OR_STR_RE.sub(_repl, code)


def _find_forbidden_sass(sass_txt: str) -> dict[str, int]:
    hits: dict[str, int] = defaultdict(int)
    for line in sass_txt.splitlines():
        m = _SASS_INSN_LINE_RE.match(line)
        if not m:
            continue
        body = m.group(1)
        for label, pat in FORBIDDEN_BIBLE_32_SASS:
            cnt = len(pat.findall(body))
            if cnt:
                hits[label] += cnt
    return dict(hits)


def _audit_csrc_dir_coverage() -> bool:
    """Fail if any top-level csrc/<dir>/ (except common) lacks SASS expectations or engine mapping."""
    csrc_root = ROOT / "csrc"
    mapped_dirs = {d for ds in ENGINE_TO_CSRC_DIRS.values() for d in ds}
    top_dirs = [
        p.name
        for p in sorted(csrc_root.iterdir())
        if p.is_dir() and p.name not in ("common", "__pycache__") and not p.name.startswith(".")
    ]
    ok = True
    for d in top_dirs:
        if d not in DIR_SASS_EXPECTATIONS:
            ok = False
            print(f"  [FAIL] csrc/{d}/ is missing from DIR_SASS_EXPECTATIONS!", flush=True)
        if d not in mapped_dirs:
            ok = False
            print(f"  [FAIL] csrc/{d}/ is missing from ENGINE_TO_CSRC_DIRS!", flush=True)
    return ok


def _audit_bible_sources() -> bool:
    """Fail if any csrc/**/*.{cu,cuh} source emits forbidden SM121A Bible §3.1 or §3.2 PTX."""
    csrc_root = ROOT / "csrc"
    rules = (("§3.1", FORBIDDEN_BIBLE_31_PTX), ("§3.2", FORBIDDEN_BIBLE_32_PTX))
    ok = True
    for p in sorted(csrc_root.rglob("*")):
        if not p.is_file() or p.suffix not in (".cu", ".cuh"):
            continue
        clean = _strip_c_comments(p.read_text(encoding="utf-8", errors="replace"))
        for sec, patterns in rules:
            for label, pat in patterns:
                hits = list(pat.finditer(clean))
                if hits:
                    ok = False
                    ln = clean.count("\n", 0, hits[0].start()) + 1
                    rel = p.relative_to(csrc_root).as_posix()
                    print(
                        f"  [FAIL] csrc/{rel}:{ln} contains forbidden SM121A Bible {sec} PTX `{label}` ({len(hits)}x)!",
                        flush=True,
                    )
    return ok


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


def audit_csrc_sass(engines: set[str] | None = None) -> bool:
    target_engines = set(ENGINE_TO_CSRC_DIRS.keys()) if engines is None else engines
    dirs: list[str] = []
    for eng in sorted(target_engines):
        for d in ENGINE_TO_CSRC_DIRS.get(eng, ()):
            if d not in dirs:
                dirs.append(d)

    print("\n=== [GATE 0] Dynamic SM121A csrc/**/*.cu 0-Spill, <=99KB SMEM, <16 Barriers & Blackwell SASS Audit ===")
    all_ok = _audit_csrc_dir_coverage()
    all_ok &= _audit_bible_sources()

    grouped = discover_csrc_modules(dirs)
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
                bad_sass = _find_forbidden_sass(sass_txt)
                max_regs = max((k.regs for k in cubin.kernels), default=0)
                max_smem = max((k.smem_bytes for k in cubin.kernels), default=0)
                max_spill = max((max(k.spill_stores, k.spill_loads) for k in cubin.kernels), default=0)
                max_bar = max((k.barriers for k in cubin.kernels), default=0)
                ok = (
                    max_spill == 0
                    and max_smem <= SM121A_MAX_SMEM_BYTES
                    and max_bar < SM121A_MAX_BARRIERS
                    and not bad_sass
                )
                dir_ok &= ok
                tag = "PASS" if ok else "FAIL"
                print(
                    f"  [{tag}] {rel:32s}: {len(cubin.kernels):2d} kernels, max_regs={max_regs:3d}, "
                    f"max_smem={max_smem:5d}B, spill={max_spill}B, bar={max_bar:2d} | sass={counts}",
                    flush=True,
                )
                if bad_sass:
                    print(f"  [FAIL] {rel}: forbidden SM121A Bible §3.2 SASS emitted: {bad_sass}", flush=True)
                if max_bar >= SM121A_MAX_BARRIERS:
                    hot = [f"{k.name}({k.barriers})" for k in cubin.kernels if k.barriers >= SM121A_MAX_BARRIERS]
                    print(
                        f"  [FAIL] {rel}: hardware barrier exhaustion (>={SM121A_MAX_BARRIERS}): {', '.join(hot)}",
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


if __name__ == "__main__":
    ok = audit_zero_torch_imports()
    ok &= audit_csrc_sass()
    print(f"\n[GATE 0] {'PASS' if ok else 'FAIL'}", flush=True)
    sys.exit(0 if ok else 1)
