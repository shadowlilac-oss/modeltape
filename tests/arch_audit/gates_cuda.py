"""Gate 3: CUDA PTX hygiene, common includes, and cross-file duplicate function detection."""

from __future__ import annotations

import ast
from collections import defaultdict
from pathlib import Path

from tests.arch_audit.config import (
    DUP_BODY_MIN_LINES,
    DUP_DEVICE_MIN_LINES,
    FORBIDDEN_PTX_PATTERNS,
    Finding,
    LOCAL_REDUCE_DEF_RE,
    TC_OR_VECMEM_RE,
)
from tests.arch_audit.parsers import (
    find_cuda_functions,
    has_common_include,
    iter_repo_files,
    strip_c_comments,
    strip_py_comments_and_strings,
)


def _normalize_lines(lines: list[str]) -> list[str]:
    out: list[str] = []
    for raw in lines:
        norm = " ".join(raw.split())
        if norm:
            out.append(norm)
    return out


def _check_cuda_duplicates(
    scoped_rels: set[str],
    repo_root: Path,
    findings: list[Finding],
) -> None:
    if not any(r.endswith((".cu", ".cuh")) for r in scoped_rels):
        return
    all_cuda = [p for p in iter_repo_files(None, repo_root) if p.suffix in (".cu", ".cuh")]
    dev_name_locs: dict[str, list[tuple[str, int, int]]] = defaultdict(list)
    body_locs: dict[str, list[tuple[str, int, str, int]]] = defaultdict(list)

    for p in all_cuda:
        rel = p.relative_to(repo_root).as_posix()
        src = p.read_text(encoding="utf-8", errors="replace")
        is_common = rel.startswith("csrc/common/")
        for qual in ("__device__", "__global__"):
            for fn in find_cuda_functions(src, qual):
                if qual == "__device__" and not is_common:
                    if fn.span_lines >= DUP_DEVICE_MIN_LINES and fn.name != "<anonymous>":
                        dev_name_locs[fn.name].append((rel, fn.start_line, fn.span_lines))
                norm = _normalize_lines(fn.body.splitlines())
                if len(norm) >= DUP_BODY_MIN_LINES:
                    body_locs["\n".join(norm)].append((rel, fn.start_line, f"{qual} {fn.name}", len(norm)))

    for name, locs in sorted(dev_name_locs.items()):
        distinct = sorted({r for r, _, _ in locs})
        if len(distinct) < 2 or not any(r in scoped_rels for r in distinct):
            continue
        primary = next(loc for loc in locs if loc[0] in scoped_rels)
        others = ", ".join(f"{r}:{ln}" for r, ln, _ in locs if r != primary[0])
        findings.append(
            Finding(
                "G3",
                "FAIL",
                primary[0],
                primary[1],
                f"duplicate __device__ `{name}` ({primary[2]}L) also defined in {others} — share via csrc/common/",
            )
        )

    for locs in body_locs.values():
        distinct = sorted({r for r, _, _, _ in locs})
        if len(distinct) < 2 or not any(r in scoped_rels for r in distinct):
            continue
        primary = next(loc for loc in locs if loc[0] in scoped_rels)
        others = ", ".join(f"{r}:{ln}({fn})" for r, ln, fn, _ in locs if r != primary[0])
        findings.append(
            Finding(
                "G3",
                "FAIL",
                primary[0],
                primary[1],
                f"duplicate CUDA body `{primary[2]}` ({primary[3]} lines) also in {others}",
            )
        )


def _check_python_duplicates(
    scoped_rels: set[str],
    repo_root: Path,
    findings: list[Finding],
) -> None:
    if not any(r.endswith(".py") for r in scoped_rels):
        return
    all_py = [p for p in iter_repo_files(None, repo_root) if p.suffix == ".py"]
    body_locs: dict[str, list[tuple[str, int, str, int]]] = defaultdict(list)

    for p in all_py:
        rel = p.relative_to(repo_root).as_posix()
        src = p.read_text(encoding="utf-8", errors="replace")
        try:
            tree = ast.parse(src, filename=rel)
        except SyntaxError:
            continue
        nc_lines, _, _ = strip_py_comments_and_strings(src)
        for node in ast.walk(tree):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) or not node.end_lineno:
                continue
            body_stmts = node.body
            if (
                body_stmts
                and isinstance(body_stmts[0], ast.Expr)
                and isinstance(body_stmts[0].value, ast.Constant)
                and isinstance(body_stmts[0].value.value, str)
            ):
                body_stmts = body_stmts[1:]
            if not body_stmts:
                continue
            s_ln = body_stmts[0].lineno
            e_ln = node.end_lineno
            norm = _normalize_lines(nc_lines[s_ln - 1 : e_ln])
            if len(norm) >= DUP_BODY_MIN_LINES:
                body_locs["\n".join(norm)].append((rel, node.lineno, node.name, len(norm)))

    for locs in body_locs.values():
        distinct = sorted({r for r, _, _, _ in locs})
        if len(distinct) < 2 or not any(r in scoped_rels for r in distinct):
            continue
        primary = next(loc for loc in locs if loc[0] in scoped_rels)
        others = ", ".join(f"{r}:{ln}({fn})" for r, ln, fn, _ in locs if r != primary[0])
        findings.append(
            Finding(
                "G3",
                "FAIL",
                primary[0],
                primary[1],
                f"duplicate Python body `{primary[2]}` ({primary[3]} lines) also in {others}",
            )
        )


def gate3_cuda_ptx_hygiene(
    files: list[Path],
    repo_root: Path,
    findings: list[Finding],
) -> None:
    scoped_rels = {p.relative_to(repo_root).as_posix() for p in files}
    for p in files:
        if p.suffix not in (".cu", ".cuh"):
            continue
        rel = p.relative_to(repo_root).as_posix()
        if rel.startswith("csrc/common/"):
            continue
        clean = strip_c_comments(p.read_text(encoding="utf-8", errors="replace"), blank_strings=False)
        for label, pat in FORBIDDEN_PTX_PATTERNS:
            hits = list(pat.finditer(clean))
            if hits:
                ln = clean.count("\n", 0, hits[0].start()) + 1
                findings.append(
                    Finding("G3", "FAIL", rel, ln, f"duplicated PTX `{label}` ({len(hits)}x) — move to csrc/common/")
                )
        for m in LOCAL_REDUCE_DEF_RE.finditer(clean):
            ln = clean.count("\n", 0, m.start(1)) + 1
            findings.append(
                Finding("G3", "FAIL", rel, ln, f"local `{m.group(1)}` def — include common/reduce.cuh")
            )
        if p.suffix == ".cu" and TC_OR_VECMEM_RE.search(clean) and not has_common_include(p, repo_root):
            findings.append(
                Finding("G3", "FAIL", rel, 1, 'uses Tensor Cores / vectorized memory without #include "common/..."')
            )

    _check_cuda_duplicates(scoped_rels, repo_root, findings)
    _check_python_duplicates(scoped_rels, repo_root, findings)
