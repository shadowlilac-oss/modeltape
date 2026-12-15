#!/usr/bin/env python3
"""Independent Architecture & Anti-Monolith Gatekeeper for ModelTape.

Zero-dependency stdlib audit enforcing all 5 hard architecture gates:
  G1: Hard file line caps (.cu/.cuh <=750, .py <=650, .js/.css <=550)
  G2: Legacy monolith elimination, thin shims (<=60L), ops packages
  G3: Zero duplicated SM121A inline PTX / reductions outside csrc/common/
  G4: Python AST func/class caps (<=260L / <=420L) & CUDA kernel caps
  G5: Zero torch/tf/jax/flax imports & nvcc_cache subdir .cuh hashing

CLI: python tests/test_architecture_audit.py [--scope <rel_path> ...] [--baseline]
"""

from __future__ import annotations

import argparse
import ast
import importlib
import re
import sys
import tempfile
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_DIRS = frozenset({".git", "__pycache__", ".modeltape_cache", "node_modules", ".pytest_cache"})
LINE_CAPS = {".cu": 750, ".cuh": 750, ".py": 650, ".js": 550, ".css": 550}
COMMON_CUH_WARN_CAP = 450
SELF_AUDIT_CAP = 500
SHIM_LINE_CAP = 60
PY_FUNC_CAP = 260
PY_CLASS_CAP = 420
CU_MAX_KERNELS_FAIL = 18
CU_MAX_KERNELS_WARN = 16
CU_KERNEL_LINE_CAP = 450
MAX_FILES_PER_DIR = 10
FORBIDDEN_DUMPSTER_DIRS = frozenset({"utils", "util", "helpers", "misc", "stuff", "extras"})

FORBIDDEN_LEGACY_FILES = (
    "csrc/attention/attn_flex.cu",
    "csrc/linear_attn/delta_rule.cu",
    "csrc/linear_attn/conv_norm.cu",
    "csrc/indexer/sparse_index.cu",
    "csrc/moe/moe_fused.cu",
    "csrc/gemm/gemm_hmma.cu",
    "csrc/memory/wrappers.cu",
    "csrc/optim/optimizers.cu",
    "csrc/elementwise/loss_ce.cu",
    "csrc/elementwise/norms_rope.cu",
    "csrc/core/weight_quant.cu",
    "csrc/core/train_utils.cu",
    "tests/bench_godfile_parity.py",
    "tests/test_anti_snowflake.py",
)
COMPAT_SHIM_FILES = (
    "modeltape/runtime/weight_loader.py",
    "modeltape/runtime/safetensors_io.py",
    "modeltape/profile/collector.py",
    "modeltape/codegen/elemwise_cuda.py",
)
REQUIRED_OPS_PACKAGES = ("attention", "linear_attn", "moe", "loss_ce", "memory")
FORBIDDEN_IMPORTS = frozenset({"torch", "tensorflow", "jax", "flax"})

FORBIDDEN_PTX_PATTERNS = tuple(
    (label, re.compile(pat))
    for label, pat in (
        ("mma.sync.", r"\bmma\.sync\."),
        ("ldmatrix.sync.", r"\bldmatrix\.sync\."),
        ("cvt.rn.satfinite.e2m1", r"\bcvt\.rn\.satfinite\.e2m1"),
        ("cvt.rn.satfinite.e4m3", r"\bcvt\.rn\.satfinite\.e4m3"),
        ("cvt.rp.satfinite.ue8m0", r"\bcvt\.rp\.satfinite\.ue8m0"),
        ("ld.global.L1::evict_first", r"\bld\.global\.L1::evict_first"),
        ("st.global.L1::evict_first", r"\bst\.global\.L1::evict_first"),
        ("cp.async.ca", r"\bcp\.async\.ca"),
        ("cp.async.cg", r"\bcp\.async\.cg"),
        ("cp.reduce.async.bulk", r"\bcp\.reduce\.async\.bulk"),
        ("mbarrier.init", r"\bmbarrier\.init"),
        ("mbarrier.arrive", r"\bmbarrier\.arrive"),
        ("mbarrier.try_wait", r"\bmbarrier\.try_wait"),
        ("red.global.add", r"\bred\.global\.add"),
    )
)
LOCAL_REDUCE_DEF_RE = re.compile(
    r"(?:^|[\n;{}])\s*(?:template\s*<[^>]*>\s*)?"
    r"(?:(?:__device__|__forceinline__|__host__|static|inline)\s+)*"
    r"(?:float|double|int|uint32_t|unsigned|T|auto)\s+"
    r"(warp_reduce_sum|warp_reduce_max|block_reduce_sum_256)\s*\([^()]*\)\s*\{",
    re.S,
)
TC_OR_VECMEM_RE = re.compile(
    r"\b(?:mma_m16n8k16|qmma_sf_|omma_sf_|ldmatrix_|load_frag_|hmma_|wmma|"
    r"ld_global_256|st_global_256|ld_global_128|st_global_128|u32x8|u32x4|"
    r"cp_async|tma_reduce|red_global_add|mbarrier_|float4|uint4|int4)\b|"
    r"\b(?:mma\.sync\.|ldmatrix\.sync\.|cp\.async\.|evict_first)\b"
)
INCLUDE_COMMON_RE = re.compile(r'#\s*include\s*["<]common/')
LOCAL_INCLUDE_RE = re.compile(r'#\s*include\s*"([^"]+)"')
C_TOK_RE = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'')


@dataclass(frozen=True)
class Finding:
    gate: str
    severity: str
    path: str
    line: int
    detail: str


def _norm_rel(raw: str) -> str:
    p = Path(raw)
    return (p.relative_to(REPO_ROOT) if p.is_absolute() else p).as_posix().strip("/")


def _matches_scope(rel_posix: str, scopes: list[str] | None) -> bool:
    return not scopes or any(rel_posix == s or rel_posix.startswith(s + "/") for s in scopes)


def _scope_touches(target: str, scopes: list[str] | None) -> bool:
    return not scopes or any(
        target == s or target.startswith(s + "/") or s.startswith(target + "/") for s in scopes
    )


def _iter_repo_files(scopes: list[str] | None) -> list[Path]:
    out: list[Path] = []
    for p in sorted(REPO_ROOT.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(REPO_ROOT)
        if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if _matches_scope(rel.as_posix(), scopes):
            out.append(p)
    return out


def _strip_c_comments(code: str, *, blank_strings: bool = False) -> str:
    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok.startswith("//"):
            return ""
        if tok.startswith("/*"):
            return "\n" * tok.count("\n")
        if blank_strings:
            return tok[0] + ("\n" * tok.count("\n")) + tok[-1]
        return tok

    return C_TOK_RE.sub(_repl, code)


def _has_common_include(path: Path, seen: set[Path] | None = None) -> bool:
    seen = set() if seen is None else seen
    resolved = path.resolve()
    if resolved in seen or not resolved.is_file():
        return False
    seen.add(resolved)
    clean = _strip_c_comments(resolved.read_text(encoding="utf-8", errors="replace"))
    if INCLUDE_COMMON_RE.search(clean):
        return True
    csrc = REPO_ROOT / "csrc"
    for m in LOCAL_INCLUDE_RE.finditer(clean):
        for base in (resolved.parent, csrc):
            cand = base / m.group(1)
            if cand.is_file() and _has_common_include(cand, seen):
                return True
    return False


def _find_global_kernels(code: str) -> list[tuple[str, int, int]]:
    clean = _strip_c_comments(code, blank_strings=True)
    kernels: list[tuple[str, int, int]] = []
    n = len(clean)
    for m in re.finditer(r"\b__global__\b", clean):
        start_line = clean.count("\n", 0, m.start()) + 1
        i, paren, brace_pos = m.end(), 0, -1
        while i < n:
            c = clean[i]
            if c == "(":
                paren += 1
            elif c == ")":
                paren = max(0, paren - 1)
            elif c == ";" and paren == 0:
                break
            elif c == "{" and paren == 0:
                brace_pos = i
                break
            i += 1
        if brace_pos < 0:
            continue
        sig = re.sub(r"__launch_bounds__\s*\([^)]*\)", " ", clean[m.end():brace_pos])
        nm = re.search(r"(\b[A-Za-z_]\w*)\s*\(", sig)
        kname = nm.group(1) if nm else "<anonymous>"
        depth, j = 1, brace_pos + 1
        while j < n and depth > 0:
            depth += 1 if clean[j] == "{" else (-1 if clean[j] == "}" else 0)
            j += 1
        kernels.append((kname, start_line, clean.count("\n", 0, j) + 1 - start_line + 1))
    return kernels


def _category_for(rel: str, suffix: str) -> str | None:
    if suffix == ".cu":
        return ".cu"
    if suffix == ".cuh":
        return "csrc/common/*.cuh" if rel.startswith("csrc/common/") else ".cuh (other)"
    if suffix == ".py":
        return "tests/*.py" if rel.startswith("tests/") else "modeltape/*.py"
    return suffix if suffix in (".js", ".css") else None


def gate1_line_caps(files: list[Path], findings: list[Finding], max_by_cat: dict[str, tuple[int, str]]) -> None:
    for p in files:
        cap = LINE_CAPS.get(p.suffix)
        if cap is None:
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        nlines = len(p.read_text(encoding="utf-8", errors="replace").splitlines())
        cat = _category_for(rel, p.suffix)
        if cat is not None and nlines > max_by_cat.get(cat, (0, "-"))[0]:
            max_by_cat[cat] = (nlines, rel)
        eff_cap = SELF_AUDIT_CAP if rel == "tests/test_architecture_audit.py" else cap
        if nlines > eff_cap:
            findings.append(Finding("G1", "FAIL", rel, nlines, f"{nlines}L > {eff_cap}L hard cap"))
        elif rel.startswith("csrc/common/") and p.suffix == ".cuh" and nlines > COMMON_CUH_WARN_CAP:
            findings.append(Finding("G1", "WARN", rel, nlines, f"{nlines}L > {COMMON_CUH_WARN_CAP}L common/.cuh target"))


def gate2_legacy_monoliths(scopes: list[str] | None, findings: list[Finding]) -> None:
    for rel in FORBIDDEN_LEGACY_FILES:
        if _matches_scope(rel, scopes) and (REPO_ROOT / rel).exists():
            findings.append(Finding("G2", "FAIL", rel, 1, "legacy monolith god-file still exists (must delete)"))

    for rel in COMPAT_SHIM_FILES:
        p = REPO_ROOT / rel
        if not (_matches_scope(rel, scopes) and p.is_file()):
            continue
        src = p.read_text(encoding="utf-8", errors="replace")
        nlines = len(src.splitlines())
        if nlines > SHIM_LINE_CAP:
            findings.append(Finding("G2", "FAIL", rel, nlines, f"compat shim {nlines}L > {SHIM_LINE_CAP}L"))
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError as exc:
            findings.append(Finding("G2", "FAIL", rel, exc.lineno or 1, f"syntax error: {exc.msg}"))
            continue
        impls = [
            f"{type(n).__name__}:{n.name}"
            for n in ast.walk(tree)
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        ]
        if impls:
            preview = ", ".join(impls[:4]) + ("..." if len(impls) > 4 else "")
            findings.append(Finding("G2", "FAIL", rel, 1, f"compat shim contains implementations ({len(impls)}): {preview}"))

    for pkg in REQUIRED_OPS_PACKAGES:
        flat_rel, pkg_rel = f"modeltape/ops/{pkg}.py", f"modeltape/ops/{pkg}"
        if not (_scope_touches(flat_rel, scopes) or _scope_touches(pkg_rel, scopes)):
            continue
        if (REPO_ROOT / flat_rel).exists():
            findings.append(Finding("G2", "FAIL", flat_rel, 1, f"flat monolith still exists; replace with {pkg_rel}/"))
        pkg_dir = REPO_ROOT / pkg_rel
        py_files = list(pkg_dir.rglob("*.py")) if pkg_dir.is_dir() else []
        if not (pkg_dir / "__init__.py").is_file() or len(py_files) < 2:
            findings.append(Finding("G2", "FAIL", pkg_rel, 1, f"missing focused package ({len(py_files)} .py files, need >=2)"))


def gate3_cuda_ptx_hygiene(files: list[Path], findings: list[Finding]) -> None:
    for p in files:
        if p.suffix not in (".cu", ".cuh"):
            continue
        rel = p.relative_to(REPO_ROOT).as_posix()
        if rel.startswith("csrc/common/"):
            continue
        clean = _strip_c_comments(p.read_text(encoding="utf-8", errors="replace"), blank_strings=False)
        for label, pat in FORBIDDEN_PTX_PATTERNS:
            hits = list(pat.finditer(clean))
            if hits:
                ln = clean.count("\n", 0, hits[0].start()) + 1
                findings.append(Finding("G3", "FAIL", rel, ln, f"duplicated PTX `{label}` ({len(hits)}x) — move to csrc/common/"))
        for m in LOCAL_REDUCE_DEF_RE.finditer(clean):
            ln = clean.count("\n", 0, m.start(1)) + 1
            findings.append(Finding("G3", "FAIL", rel, ln, f"local `{m.group(1)}` def — include common/reduce.cuh"))
        if p.suffix == ".cu" and TC_OR_VECMEM_RE.search(clean) and not _has_common_include(p):
            findings.append(Finding("G3", "FAIL", rel, 1, 'uses Tensor Cores / vectorized memory without #include "common/..."'))


def gate4_size_and_srp(files: list[Path], findings: list[Finding]) -> None:
    for p in files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        if p.suffix == ".py":
            try:
                tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=rel)
            except SyntaxError as exc:
                findings.append(Finding("G4", "FAIL", rel, exc.lineno or 1, f"syntax error: {exc.msg}"))
                continue
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    span = (node.end_lineno or node.lineno) - node.lineno + 1
                    if span > PY_FUNC_CAP:
                        findings.append(Finding("G4", "FAIL", rel, node.lineno, f"func `{node.name}` {span}L > {PY_FUNC_CAP}L"))
                elif isinstance(node, ast.ClassDef):
                    span = (node.end_lineno or node.lineno) - node.lineno + 1
                    if span > PY_CLASS_CAP:
                        findings.append(Finding("G4", "FAIL", rel, node.lineno, f"class `{node.name}` {span}L > {PY_CLASS_CAP}L"))
        elif p.suffix == ".cu":
            kernels = _find_global_kernels(p.read_text(encoding="utf-8", errors="replace"))
            if len(kernels) > CU_MAX_KERNELS_FAIL:
                findings.append(Finding("G4", "FAIL", rel, 1, f"{len(kernels)} __global__ kernels > {CU_MAX_KERNELS_FAIL} cap"))
            elif len(kernels) > CU_MAX_KERNELS_WARN:
                findings.append(Finding("G4", "WARN", rel, 1, f"{len(kernels)} __global__ kernels (> {CU_MAX_KERNELS_WARN} soft target)"))
            for kname, start_ln, span in kernels:
                if span > CU_KERNEL_LINE_CAP:
                    findings.append(Finding("G4", "FAIL", rel, start_ln, f"__global__ `{kname}` {span}L > {CU_KERNEL_LINE_CAP}L"))


def gate5_deps_and_cache(files: list[Path], scopes: list[str] | None, findings: list[Finding]) -> None:
    for p in files:
        rel = p.relative_to(REPO_ROOT).as_posix()
        if p.suffix != ".py" or not rel.startswith("modeltape/"):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=rel)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name.split(".")[0] in FORBIDDEN_IMPORTS:
                        findings.append(Finding("G5", "FAIL", rel, node.lineno, f"forbidden import `{a.name}`"))
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                findings.append(Finding("G5", "FAIL", rel, node.lineno, f"forbidden import from `{node.module}`"))
            elif isinstance(node, ast.Call) and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                fn = node.func
                fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fname in ("__import__", "import_module") and node.args[0].value.split(".")[0] in FORBIDDEN_IMPORTS:
                    findings.append(Finding("G5", "FAIL", rel, node.lineno, f"forbidden dynamic import `{node.args[0].value}`"))

    cache_rel = "modeltape/codegen/nvcc_cache.py"
    if not _scope_touches(cache_rel, scopes):
        return
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        mod = importlib.reload(importlib.import_module("modeltape.codegen.nvcc_cache"))
        hash_fn = getattr(mod, "_hash_with_headers", None)
        if hash_fn is None:
            findings.append(Finding("G5", "FAIL", cache_rel, 1, "missing `_hash_with_headers`"))
            return
        with tempfile.TemporaryDirectory() as td:
            root_d, sub_d = Path(td) / "csrc", Path(td) / "csrc" / "sub"
            (root_d / "common").mkdir(parents=True)
            sub_d.mkdir(parents=True)
            common_h, local_h = root_d / "common" / "shared.cuh", sub_d / "local.cuh"
            common_h.write_text("#pragma once\n// v1\n", encoding="utf-8")
            local_h.write_text("#pragma once\n// v1\n", encoding="utf-8")
            h1 = hash_fn("void k(){}", [root_d, sub_d])
            local_h.write_text("#pragma once\n// v2\n", encoding="utf-8")
            h2 = hash_fn("void k(){}", [root_d, sub_d])
            if h1 == h2:
                findings.append(Finding("G5", "FAIL", cache_rel, 1, "_hash_with_headers ignores subdir *.cuh in include_dirs"))
            common_h.write_text("#pragma once\n// v2\n", encoding="utf-8")
            if h2 == hash_fn("void k(){}", [root_d, sub_d]):
                findings.append(Finding("G5", "FAIL", cache_rel, 1, "_hash_with_headers ignores csrc/common/*.cuh"))
    except Exception as exc:
        findings.append(Finding("G5", "FAIL", cache_rel, 1, f"nvcc_cache check failed: {exc}"))


def gate6_folder_hygiene(files: list[Path], findings: list[Finding]) -> None:
    if (REPO_ROOT / "models").exists():
        findings.append(Finding("G6", "FAIL", "models", 1, "hardcoded models/ folder must stay external to this repo"))
    by_dir: dict[str, int] = defaultdict(int)
    seen_dirs: set[str] = set()
    for p in files:
        if p.suffix == ".tape":
            findings.append(Finding("G6", "FAIL", p.relative_to(REPO_ROOT).as_posix(), 1, "shipped .tape model file must live outside repo"))
        parent = p.parent.relative_to(REPO_ROOT).as_posix()
        by_dir[parent] += 1
        cur = p.parent
        while cur != REPO_ROOT:
            drel = cur.relative_to(REPO_ROOT).as_posix()
            if drel not in seen_dirs:
                seen_dirs.add(drel)
                if cur.name.lower() in FORBIDDEN_DUMPSTER_DIRS:
                    findings.append(Finding("G6", "FAIL", drel, 1, f"forbidden generic dumpster folder `{cur.name}`"))
            cur = cur.parent
    for drel, count in sorted(by_dir.items()):
        if count > MAX_FILES_PER_DIR:
            findings.append(Finding("G6", "FAIL", drel, 1, f"{count} flat files > {MAX_FILES_PER_DIR} max/folder (add subfolders)"))


def run_audit(scopes: list[str] | None = None) -> tuple[list[Finding], dict[str, tuple[int, str]]]:
    findings: list[Finding] = []
    max_by_cat: dict[str, tuple[int, str]] = {}
    norm_scopes = [_norm_rel(s) for s in scopes] if scopes else None
    if norm_scopes:
        for s in norm_scopes:
            if not (REPO_ROOT / s).exists() and s not in FORBIDDEN_LEGACY_FILES:
                findings.append(Finding("CLI", "FAIL", s, 1, "scope path does not exist"))
    files = _iter_repo_files(norm_scopes)
    gate1_line_caps(files, findings, max_by_cat)
    gate2_legacy_monoliths(norm_scopes, findings)
    gate3_cuda_ptx_hygiene(files, findings)
    gate4_size_and_srp(files, findings)
    gate5_deps_and_cache(files, norm_scopes, findings)
    gate6_folder_hygiene(files, findings)
    return findings, max_by_cat


def format_report(findings: list[Finding], max_by_cat: dict[str, tuple[int, str]], scopes: list[str] | None) -> str:
    fails = [f for f in findings if f.severity == "FAIL"]
    warns = [f for f in findings if f.severity == "WARN"]
    lines = [
        f"=== ModelTape Architecture Audit (scope={scopes or 'FULL REPO'}) ===",
        f"Summary: {len(fails)} FAIL, {len(warns)} WARN",
        "Max line counts by category:",
    ]
    for cat in (".cu", ".cuh (other)", "csrc/common/*.cuh", "modeltape/*.py", "tests/*.py", ".js", ".css"):
        if cat in max_by_cat:
            n, rel = max_by_cat[cat]
            lines.append(f"  {cat:18s}: {n:5d}L  ({rel})")
    by_gate: dict[str, list[Finding]] = defaultdict(list)
    for f in findings:
        by_gate[f.gate].append(f)
    for gate in ("CLI", "G1", "G2", "G3", "G4", "G5", "G6"):
        glist = by_gate.get(gate, [])
        if glist:
            lines.append(f"\n[{gate}] ({len(glist)} items):")
            for f in sorted(glist, key=lambda x: (x.severity != "FAIL", x.path, x.line)):
                lines.append(f"  {f.severity} {f.path}:{f.line} — {f.detail}")
    return "\n".join(lines)


def test_architecture_audit() -> None:
    findings, max_by_cat = run_audit(None)
    fails = [f for f in findings if f.severity == "FAIL"]
    assert not fails, format_report(findings, max_by_cat, None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ModelTape Architecture & Anti-Monolith Auditor")
    parser.add_argument("--scope", action="append", nargs="+", default=None, help="Relative path(s) or dir(s)")
    parser.add_argument("--baseline", action="store_true", help="Print full baseline without failing exit code")
    args = parser.parse_args(argv)
    scopes = [t.strip() for g in args.scope for x in g for t in x.split(",") if t.strip()] if args.scope else None
    findings, max_by_cat = run_audit(scopes)
    print(format_report(findings, max_by_cat, scopes))
    fails = [f for f in findings if f.severity == "FAIL"]
    return 0 if (args.baseline or not fails) else 1


if __name__ == "__main__":
    raise SystemExit(main())
