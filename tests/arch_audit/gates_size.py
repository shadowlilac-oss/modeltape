"""Gate 1 (line/byte/anti-code-golf caps) and Gate 4 (AST/CUDA function & class caps)."""

from __future__ import annotations

import ast
import re
from pathlib import Path

from tests.arch_audit.config import (
    COMMON_CUH_WARN_CAP,
    CU_DEVICE_LINE_CAP,
    CU_KERNEL_LINE_CAP,
    CU_MAX_KERNELS_FAIL,
    CU_MAX_KERNELS_WARN,
    C_MAX_COLLAPSED_BLOCKS,
    C_MAX_TWO_STMT_PCT,
    DENSITY_CAPS,
    DENSITY_MIN_LINES,
    DENSITY_TINY_HARD_CAP,
    Finding,
    LINE_CAPS,
    LONG_LINE_CHARS,
    LONG_LINE_HARD_CHARS,
    LONG_LINE_MAX_PCT,
    LONG_LINE_MIN_HITS,
    NON_WS_BYTE_CAPS,
    PY_CLASS_CAP,
    PY_CLASS_STMT_CAP,
    PY_FUNC_CAP,
    PY_FUNC_STMT_CAP,
    PY_MAX_SEMI_LINES,
    PY_MAX_SINGLE_LINE_SUITES,
    REPO_ROOT,
    SELF_AUDIT_CAP,
)
from tests.arch_audit.parsers import (
    category_for,
    find_cuda_functions,
    mask_for_headers,
    strip_c_comments,
    strip_js_comments,
    strip_py_comments_and_strings,
)

_COMPOUND_NODES: tuple[type[ast.AST], ...] = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.With,
    ast.AsyncWith,
    ast.FunctionDef,
    ast.AsyncFunctionDef,
    ast.ClassDef,
    ast.Try,
    ast.ExceptHandler,
)
if hasattr(ast, "TryStar"):
    _COMPOUND_NODES = _COMPOUND_NODES + (ast.TryStar,)

_CLOSING_SEMI_RE = re.compile(r"\}[)\]]*\s*;")
_CASE_TERM_RE = re.compile(r"^(?:case\b[^:]*:|default\s*:)(.*);\s*(?:break|return)\s*;$")
_COLLAPSED_BLK_RE = re.compile(r"\{[^{}]*;[^{}]*;[^{}]*\}")
_ELSE_FINALLY_INLINE_RE = re.compile(r"^\s*(?:else|finally)\s*:\s*\S")


def _is_trivial_stub_body(body: list[ast.stmt]) -> bool:
    if len(body) != 1:
        return False
    stmt = body[0]
    if isinstance(stmt, ast.Pass):
        return True
    if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
        return stmt.value.value is Ellipsis
    return False


def _check_density_and_long_lines(
    rel: str,
    suffix: str,
    nc_lines: list[str],
    bl_lines: list[str],
    code_indices: list[int],
    findings: list[Finding],
) -> None:
    if not code_indices:
        return
    n_code = len(code_indices)
    over140_lns = [
        idx + 1
        for idx in code_indices
        if idx < len(bl_lines) and len(bl_lines[idx]) > LONG_LINE_CHARS
    ]
    max_len = max((len(bl_lines[idx]) for idx in code_indices if idx < len(bl_lines)), default=0)
    pct_over = 100.0 * len(over140_lns) / n_code
    if pct_over > LONG_LINE_MAX_PCT and (
        len(over140_lns) >= LONG_LINE_MIN_HITS or max_len > LONG_LINE_HARD_CHARS
    ):
        findings.append(
            Finding(
                "G1",
                "FAIL",
                rel,
                over140_lns[0],
                f"{len(over140_lns)}/{n_code} ({pct_over:.1f}%) code lines > {LONG_LINE_CHARS} chars"
                f" (max {max_len}ch; cap {LONG_LINE_MAX_PCT:.0f}%)",
            )
        )

    dens_cap = DENSITY_CAPS.get(suffix)
    if dens_cap is None:
        return
    total_nws = sum(len("".join(nc_lines[idx].split())) for idx in code_indices if idx < len(nc_lines))
    avg_nws = total_nws / n_code
    if (n_code >= DENSITY_MIN_LINES and avg_nws > dens_cap) or avg_nws > DENSITY_TINY_HARD_CAP:
        findings.append(
            Finding(
                "G1",
                "FAIL",
                rel,
                1,
                f"code-golf density {avg_nws:.1f} non-ws chars/line > {dens_cap:.0f} cap ({n_code} code lines)",
            )
        )


def _check_py_packing(rel: str, src: str, findings: list[Finding]) -> None:
    try:
        tree = ast.parse(src, filename=rel)
    except SyntaxError:
        return

    raw_lines = src.splitlines()
    semi_lines: set[int] = set()
    suite_lines: set[int] = set()

    def _scan_block(stmts: list[ast.stmt]) -> None:
        for prev, nxt in zip(stmts, stmts[1:]):
            if nxt.lineno == prev.lineno or (prev.end_lineno is not None and nxt.lineno <= prev.end_lineno):
                semi_lines.add(nxt.lineno)

    for node in ast.walk(tree):
        for attr in ("body", "orelse", "finalbody"):
            blk = getattr(node, attr, None)
            if isinstance(blk, list) and blk and isinstance(blk[0], ast.stmt):
                _scan_block(blk)
        if isinstance(node, _COMPOUND_NODES):
            body = getattr(node, "body", None)
            if isinstance(body, list) and body and body[0].lineno == node.lineno:
                is_def_or_cls = isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                if not (is_def_or_cls and _is_trivial_stub_body(body)):
                    suite_lines.add(node.lineno)
        for attr in ("orelse", "finalbody"):
            blk = getattr(node, attr, None)
            if isinstance(blk, list) and blk:
                ln = blk[0].lineno
                if 1 <= ln <= len(raw_lines) and _ELSE_FINALLY_INLINE_RE.match(raw_lines[ln - 1]):
                    suite_lines.add(ln)

    if len(semi_lines) > PY_MAX_SEMI_LINES:
        first_ln = min(semi_lines)
        findings.append(
            Finding(
                "G1",
                "FAIL",
                rel,
                first_ln,
                f"{len(semi_lines)} semicolon multi-statement lines > {PY_MAX_SEMI_LINES} cap",
            )
        )
    if len(suite_lines) > PY_MAX_SINGLE_LINE_SUITES:
        first_ln = min(suite_lines)
        findings.append(
            Finding(
                "G1",
                "FAIL",
                rel,
                first_ln,
                f"{len(suite_lines)} single-line compound suites > {PY_MAX_SINGLE_LINE_SUITES} cap",
            )
        )

    nc_lines, bl_lines, code_lns_1b = strip_py_comments_and_strings(src)
    _check_density_and_long_lines(rel, ".py", nc_lines, bl_lines, [ln - 1 for ln in code_lns_1b], findings)


def _check_c_or_js_packing(rel: str, suffix: str, src: str, findings: list[Finding]) -> None:
    is_js = suffix == ".js"
    strip_fn = strip_js_comments if is_js else strip_c_comments
    nc_lines = [ln.rstrip() for ln in strip_fn(src, blank_strings=False).splitlines()]
    bl_text = strip_fn(src, blank_strings=True)
    bl_lines = [ln.rstrip() for ln in bl_text.splitlines()]
    masked_lines = mask_for_headers(bl_text).splitlines()

    code_indices: list[int] = []
    three_plus_lns: list[tuple[int, int]] = []
    two_plus_count = 0
    collapsed_lns: list[int] = []

    for idx, line in enumerate(masked_lines):
        s = line.strip()
        if not s:
            continue
        if not is_js and s.startswith("#"):
            continue
        if is_js and s in ("`", "`;", "``", "``;"):
            continue
        code_indices.append(idx)
        s_clean = _CLOSING_SEMI_RE.sub("}", s)
        case_m = _CASE_TERM_RE.match(s_clean)
        if case_m:
            s_clean = case_m.group(1) + ";"
        n_semi = s_clean.count(";")
        if n_semi >= 3:
            three_plus_lns.append((idx + 1, n_semi))
        if n_semi >= 2:
            two_plus_count += 1
        if _COLLAPSED_BLK_RE.search(s_clean):
            collapsed_lns.append(idx + 1)

    if three_plus_lns:
        ln0, n0 = three_plus_lns[0]
        findings.append(
            Finding(
                "G1",
                "FAIL",
                rel,
                ln0,
                f"line packs {n0} statements (>=3 cap; {len(three_plus_lns)} offending line(s))",
            )
        )

    if code_indices:
        pct_two = 100.0 * two_plus_count / len(code_indices)
        if pct_two > C_MAX_TWO_STMT_PCT and two_plus_count >= 2:
            findings.append(
                Finding(
                    "G1",
                    "FAIL",
                    rel,
                    1,
                    f"{two_plus_count}/{len(code_indices)} ({pct_two:.1f}%) code lines pack >=2 statements"
                    f" (> {C_MAX_TWO_STMT_PCT:.0f}% cap)",
                )
            )

    if len(collapsed_lns) > C_MAX_COLLAPSED_BLOCKS:
        findings.append(
            Finding(
                "G1",
                "FAIL",
                rel,
                collapsed_lns[0],
                f"{len(collapsed_lns)} single-line collapsed multi-statement {{...}} blocks"
                f" (> {C_MAX_COLLAPSED_BLOCKS} cap)",
            )
        )

    _check_density_and_long_lines(rel, suffix, nc_lines, bl_lines, code_indices, findings)


def gate1_line_and_density_caps(
    files: list[Path],
    repo_root: Path,
    findings: list[Finding],
    max_by_cat: dict[str, tuple[int, str]],
) -> None:
    for p in files:
        cap = LINE_CAPS.get(p.suffix)
        if cap is None:
            continue
        rel = p.relative_to(repo_root).as_posix()
        src = p.read_text(encoding="utf-8", errors="replace")
        nlines = len(src.splitlines())
        cat = category_for(rel, p.suffix)
        if cat is not None and nlines > max_by_cat.get(cat, (0, "-"))[0]:
            max_by_cat[cat] = (nlines, rel)
        eff_cap = SELF_AUDIT_CAP if rel == "tests/test_architecture_audit.py" else cap
        if nlines > eff_cap:
            findings.append(Finding("G1", "FAIL", rel, nlines, f"{nlines}L > {eff_cap}L hard cap"))
        elif rel.startswith("csrc/common/") and p.suffix == ".cuh" and nlines > COMMON_CUH_WARN_CAP:
            findings.append(
                Finding("G1", "WARN", rel, nlines, f"{nlines}L > {COMMON_CUH_WARN_CAP}L common/.cuh target")
            )

        byte_cap = NON_WS_BYTE_CAPS.get(p.suffix)
        if byte_cap is not None:
            non_ws_bytes = len("".join(src.split()).encode("utf-8"))
            if non_ws_bytes > byte_cap:
                findings.append(
                    Finding(
                        "G1",
                        "FAIL",
                        rel,
                        1,
                        f"{non_ws_bytes / 1024:.1f} KB non-ws bytes > {byte_cap // 1024} KB cap",
                    )
                )

        if p.suffix == ".py":
            _check_py_packing(rel, src, findings)
        elif p.suffix in (".cu", ".cuh", ".js"):
            _check_c_or_js_packing(rel, p.suffix, src, findings)


def _count_ast_statements(node: ast.AST) -> int:
    return sum(1 for sub in ast.walk(node) if isinstance(sub, ast.stmt)) - 1


def gate4_size_and_srp(
    files: list[Path],
    repo_root: Path,
    findings: list[Finding],
) -> None:
    for p in files:
        rel = p.relative_to(repo_root).as_posix()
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
                        findings.append(
                            Finding("G4", "FAIL", rel, node.lineno, f"func `{node.name}` {span}L > {PY_FUNC_CAP}L")
                        )
                    stmts = _count_ast_statements(node)
                    if stmts > PY_FUNC_STMT_CAP:
                        findings.append(
                            Finding(
                                "G4",
                                "FAIL",
                                rel,
                                node.lineno,
                                f"func `{node.name}` {stmts} AST stmts > {PY_FUNC_STMT_CAP} cap",
                            )
                        )
                elif isinstance(node, ast.ClassDef):
                    span = (node.end_lineno or node.lineno) - node.lineno + 1
                    if span > PY_CLASS_CAP:
                        findings.append(
                            Finding("G4", "FAIL", rel, node.lineno, f"class `{node.name}` {span}L > {PY_CLASS_CAP}L")
                        )
                    stmts = _count_ast_statements(node)
                    if stmts > PY_CLASS_STMT_CAP:
                        findings.append(
                            Finding(
                                "G4",
                                "FAIL",
                                rel,
                                node.lineno,
                                f"class `{node.name}` {stmts} AST stmts > {PY_CLASS_STMT_CAP} cap",
                            )
                        )
        elif p.suffix in (".cu", ".cuh"):
            src = p.read_text(encoding="utf-8", errors="replace")
            if p.suffix == ".cu":
                kernels = find_cuda_functions(src, "__global__")
                if len(kernels) > CU_MAX_KERNELS_FAIL:
                    findings.append(
                        Finding("G4", "FAIL", rel, 1, f"{len(kernels)} __global__ kernels > {CU_MAX_KERNELS_FAIL} cap")
                    )
                elif len(kernels) > CU_MAX_KERNELS_WARN:
                    findings.append(
                        Finding(
                            "G4",
                            "WARN",
                            rel,
                            1,
                            f"{len(kernels)} __global__ kernels (> {CU_MAX_KERNELS_WARN} soft target)",
                        )
                    )
                for fn in kernels:
                    if fn.span_lines > CU_KERNEL_LINE_CAP:
                        findings.append(
                            Finding(
                                "G4",
                                "FAIL",
                                rel,
                                fn.start_line,
                                f"__global__ `{fn.name}` {fn.span_lines}L > {CU_KERNEL_LINE_CAP}L",
                            )
                        )
            for fn in find_cuda_functions(src, "__device__"):
                if fn.span_lines > CU_DEVICE_LINE_CAP:
                    findings.append(
                        Finding(
                            "G4",
                            "FAIL",
                            rel,
                            fn.start_line,
                            f"__device__ `{fn.name}` {fn.span_lines}L > {CU_DEVICE_LINE_CAP}L",
                        )
                    )
