"""Gates 2, 5, and 6: legacy monoliths, ops packages, orphan .cu, deps/cache, and folder hygiene."""

from __future__ import annotations

import ast
import importlib
import re
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

from tests.arch_audit.config import (
    ALLOWED_OPS_ROOT_FILES,
    COMPAT_SHIM_FILES,
    DUMPSTER_STEM_RE,
    FORBIDDEN_DUMPSTER_DIRS,
    FORBIDDEN_IMPORTS,
    FORBIDDEN_LEGACY_FILES,
    Finding,
    LINE_CAPS,
    MAX_FILES_PER_DIR,
    REPO_ROOT,
    REQUIRED_OPS_PACKAGES,
    SHIM_LINE_CAP,
)
from tests.arch_audit.parsers import matches_scope, scope_touches


def _build_py_reference_haystack(repo_root: Path) -> str:
    chunks: list[str] = []
    for base_name in ("modeltape", "tests"):
        base_dir = repo_root / base_name
        if not base_dir.is_dir():
            continue
        for py in sorted(base_dir.rglob("*.py")):
            rel = py.relative_to(repo_root).as_posix()
            if rel == "tests/test_architecture_audit.py" or rel.startswith("tests/arch_audit/"):
                continue
            chunks.append(py.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(chunks)


def _check_orphan_cu_files(
    files: list[Path],
    repo_root: Path,
    findings: list[Finding],
) -> None:
    legacy_set = set(FORBIDDEN_LEGACY_FILES)
    csrc_dir = repo_root / "csrc"
    cu_files = [
        p
        for p in files
        if p.suffix == ".cu"
        and p.relative_to(repo_root).as_posix().startswith("csrc/")
        and p.relative_to(repo_root).as_posix() not in legacy_set
    ]
    if not cu_files or not csrc_dir.is_dir():
        return
    haystack = _build_py_reference_haystack(repo_root)
    for cu in cu_files:
        rel_csrc = cu.relative_to(csrc_dir).as_posix()
        stem_pat = rf"(?<![A-Za-z0-9_]){re.escape(cu.stem)}(?![A-Za-z0-9_])"
        if rel_csrc in haystack or cu.name in haystack or re.search(stem_pat, haystack):
            continue
        findings.append(
            Finding(
                "G2",
                "FAIL",
                f"csrc/{rel_csrc}",
                1,
                "orphan .cu file not referenced by any .py under modeltape/ or tests/",
            )
        )


def gate2_legacy_monoliths(
    files: list[Path],
    scopes: list[str] | None,
    repo_root: Path,
    findings: list[Finding],
) -> None:
    for rel in FORBIDDEN_LEGACY_FILES:
        if matches_scope(rel, scopes) and (repo_root / rel).exists():
            findings.append(Finding("G2", "FAIL", rel, 1, "legacy monolith god-file still exists (must delete)"))

    for rel in COMPAT_SHIM_FILES:
        p = repo_root / rel
        if not (matches_scope(rel, scopes) and p.is_file()):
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
            findings.append(
                Finding("G2", "FAIL", rel, 1, f"compat shim contains implementations ({len(impls)}): {preview}")
            )

    ops_root = repo_root / "modeltape/ops"
    if ops_root.is_dir() or repo_root == REPO_ROOT:
        for pkg in REQUIRED_OPS_PACKAGES:
            flat_rel = f"modeltape/ops/{pkg}.py"
            pkg_rel = f"modeltape/ops/{pkg}"
            if not (scope_touches(flat_rel, scopes) or scope_touches(pkg_rel, scopes)):
                continue
            if (repo_root / flat_rel).exists():
                findings.append(
                    Finding("G2", "FAIL", flat_rel, 1, f"flat monolith still exists; replace with {pkg_rel}/")
                )
            pkg_dir = repo_root / pkg_rel
            py_files = list(pkg_dir.rglob("*.py")) if pkg_dir.is_dir() else []
            if not (pkg_dir / "__init__.py").is_file() or len(py_files) < 2:
                findings.append(
                    Finding("G2", "FAIL", pkg_rel, 1, f"missing focused package ({len(py_files)} .py files, need >=2)")
                )

    if ops_root.is_dir() and scope_touches("modeltape/ops", scopes):
        for child in sorted(ops_root.iterdir()):
            if not (child.is_file() and child.suffix == ".py"):
                continue
            if child.name in ALLOWED_OPS_ROOT_FILES:
                continue
            rel = child.relative_to(repo_root).as_posix()
            if matches_scope(rel, scopes):
                findings.append(
                    Finding(
                        "G2",
                        "FAIL",
                        rel,
                        1,
                        f"unexpected flat .py module directly under modeltape/ops/ (allowed: {sorted(ALLOWED_OPS_ROOT_FILES)})",
                    )
                )

    _check_orphan_cu_files(files, repo_root, findings)


def gate5_deps_and_cache(
    files: list[Path],
    scopes: list[str] | None,
    repo_root: Path,
    findings: list[Finding],
) -> None:
    for p in files:
        rel = p.relative_to(repo_root).as_posix()
        if p.suffix != ".py" or not rel.startswith("modeltape/"):
            continue
        try:
            tree = ast.parse(p.read_text(encoding="utf-8", errors="replace"), filename=rel)
        except SyntaxError:
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in FORBIDDEN_IMPORTS:
                        findings.append(Finding("G5", "FAIL", rel, node.lineno, f"forbidden import `{alias.name}`"))
            elif isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in FORBIDDEN_IMPORTS:
                findings.append(Finding("G5", "FAIL", rel, node.lineno, f"forbidden import from `{node.module}`"))
            elif (
                isinstance(node, ast.Call)
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                fn = node.func
                fname = fn.id if isinstance(fn, ast.Name) else (fn.attr if isinstance(fn, ast.Attribute) else "")
                if fname in ("__import__", "import_module") and node.args[0].value.split(".")[0] in FORBIDDEN_IMPORTS:
                    findings.append(
                        Finding("G5", "FAIL", rel, node.lineno, f"forbidden dynamic import `{node.args[0].value}`")
                    )

    cache_rel = "modeltape/codegen/nvcc_cache.py"
    if not scope_touches(cache_rel, scopes):
        return
    if repo_root != REPO_ROOT and not (repo_root / cache_rel).is_file():
        return
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    try:
        mod = importlib.reload(importlib.import_module("modeltape.codegen.nvcc_cache"))
        hash_fn = getattr(mod, "_hash_with_headers", None)
        if hash_fn is None:
            findings.append(Finding("G5", "FAIL", cache_rel, 1, "missing `_hash_with_headers`"))
            return
        with tempfile.TemporaryDirectory() as td:
            root_d = Path(td) / "csrc"
            sub_d = root_d / "sub"
            (root_d / "common").mkdir(parents=True)
            sub_d.mkdir(parents=True)
            common_h = root_d / "common" / "shared.cuh"
            local_h = sub_d / "local.cuh"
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


def gate6_folder_hygiene(
    files: list[Path],
    repo_root: Path,
    findings: list[Finding],
) -> None:
    if (repo_root / "models").exists():
        findings.append(Finding("G6", "FAIL", "models", 1, "hardcoded models/ folder must stay external to this repo"))
    by_dir: dict[str, int] = defaultdict(int)
    seen_dirs: set[str] = set()
    for p in files:
        rel = p.relative_to(repo_root).as_posix()
        if p.suffix == ".tape":
            findings.append(Finding("G6", "FAIL", rel, 1, "shipped .tape model file must live outside repo"))
        if p.suffix in LINE_CAPS and DUMPSTER_STEM_RE.search(p.stem):
            findings.append(Finding("G6", "FAIL", rel, 1, f"forbidden overflow/dumpster file stem `{p.stem}`"))
        parent = p.parent.relative_to(repo_root).as_posix()
        by_dir[parent] += 1
        cur = p.parent
        while cur != repo_root:
            drel = cur.relative_to(repo_root).as_posix()
            if drel not in seen_dirs:
                seen_dirs.add(drel)
                if cur.name.lower() in FORBIDDEN_DUMPSTER_DIRS:
                    findings.append(Finding("G6", "FAIL", drel, 1, f"forbidden generic dumpster folder `{cur.name}`"))
            cur = cur.parent
    for drel, count in sorted(by_dir.items()):
        if count > MAX_FILES_PER_DIR:
            findings.append(
                Finding("G6", "FAIL", drel, 1, f"{count} flat files > {MAX_FILES_PER_DIR} max/folder (add subfolders)")
            )
