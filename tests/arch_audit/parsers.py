"""Lexers, scope filters, and CUDA/JS/Python parsers for ModelTape architecture audit."""

from __future__ import annotations

import io
import re
import tokenize
from dataclasses import dataclass
from pathlib import Path

from tests.arch_audit.config import (
    C_TOK_RE,
    EXCLUDED_DIRS,
    INCLUDE_COMMON_RE,
    LOCAL_INCLUDE_RE,
    REPO_ROOT,
)

_CUDA_ATTR_RE = re.compile(
    r"__launch_bounds__\s*\([^)]*\)|__attribute__\s*\(\([^)]*\)\)|alignas\s*\([^)]*\)"
)
_CUDA_QUAL_RE = re.compile(
    r"\b(?:__forceinline__|__noinline__|__host__|__device__|__global__|"
    r"inline|static|constexpr|extern)\b"
)
_CUDA_NAME_RE = re.compile(r"(\boperator\s*[^\s(]+|\b[A-Za-z_]\w*)\s*(?:<[^>]*>)?\s*\(")


@dataclass(frozen=True)
class CudaFunc:
    qualifier: str
    name: str
    start_line: int
    span_lines: int
    body: str


def norm_rel(raw: str, repo_root: Path = REPO_ROOT) -> str:
    p = Path(raw)
    if p.is_absolute():
        return p.relative_to(repo_root).as_posix().strip("/")
    return p.as_posix().strip("/")


def matches_scope(rel_posix: str, scopes: list[str] | None) -> bool:
    if not scopes:
        return True
    return any(rel_posix == s or rel_posix.startswith(s + "/") for s in scopes)


def scope_touches(target: str, scopes: list[str] | None) -> bool:
    if not scopes:
        return True
    return any(
        target == s or target.startswith(s + "/") or s.startswith(target + "/")
        for s in scopes
    )


def iter_repo_files(
    scopes: list[str] | None,
    repo_root: Path = REPO_ROOT,
) -> list[Path]:
    out: list[Path] = []
    for p in sorted(repo_root.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(repo_root)
        if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in rel.parts):
            continue
        if matches_scope(rel.as_posix(), scopes):
            out.append(p)
    return out


def category_for(rel: str, suffix: str) -> str | None:
    if suffix == ".cu":
        return ".cu"
    if suffix == ".cuh":
        return "csrc/common/*.cuh" if rel.startswith("csrc/common/") else ".cuh (other)"
    if suffix == ".py":
        return "tests/*.py" if rel.startswith("tests/") else "modeltape/*.py"
    if suffix in (".js", ".css"):
        return suffix
    return None


def strip_c_comments(code: str, *, blank_strings: bool = False) -> str:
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


def _consume_js_quoted(
    code: str,
    idx: int,
    out: list[str],
    *,
    blank_strings: bool,
) -> int:
    quote = code[idx]
    out.append(quote)
    idx += 1
    n = len(code)
    while idx < n and code[idx] != quote:
        if code[idx] == "\\" and idx + 1 < n:
            if code[idx + 1] == "\n":
                out.append("\n")
            elif not blank_strings:
                out.append(code[idx : idx + 2])
            idx += 2
            continue
        if code[idx] == "\n":
            out.append("\n")
        elif not blank_strings:
            out.append(code[idx])
        idx += 1
    if idx < n:
        out.append(quote)
        idx += 1
    return idx


def strip_js_comments(code: str, *, blank_strings: bool = False) -> str:
    """Strip JS comments and optionally string/template text, handling nested ${...}."""
    out: list[str] = []
    n = len(code)
    i = 0
    tpl_stack: list[int] = []
    in_tpl = False
    while i < n:
        c = code[i]
        if in_tpl:
            if c == "\\" and i + 1 < n:
                if code[i + 1] == "\n":
                    out.append("\n")
                elif not blank_strings:
                    out.append(code[i : i + 2])
                i += 2
                continue
            if c == "`":
                out.append("`")
                in_tpl = False
                i += 1
                continue
            if c == "$" and i + 1 < n and code[i + 1] == "{":
                if not blank_strings:
                    out.append("${")
                tpl_stack.append(1)
                in_tpl = False
                i += 2
                continue
            if c == "\n":
                out.append("\n")
            elif not blank_strings:
                out.append(c)
            i += 1
            continue

        if c == "/" and i + 1 < n and code[i + 1] == "/":
            i += 2
            while i < n and code[i] != "\n":
                i += 1
            continue
        if c == "/" and i + 1 < n and code[i + 1] == "*":
            i += 2
            while i + 1 < n and not (code[i] == "*" and code[i + 1] == "/"):
                if code[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        if c in ('"', "'"):
            i = _consume_js_quoted(code, i, out, blank_strings=blank_strings)
            continue
        if c == "`":
            out.append("`")
            in_tpl = True
            i += 1
            continue
        if tpl_stack:
            if c == "{":
                tpl_stack[-1] += 1
                if not blank_strings:
                    out.append(c)
                i += 1
                continue
            if c == "}":
                tpl_stack[-1] -= 1
                if tpl_stack[-1] == 0:
                    tpl_stack.pop()
                    if not blank_strings:
                        out.append(c)
                    in_tpl = True
                    i += 1
                    continue
        out.append(c)
        i += 1
    return "".join(out)


def mask_for_headers(clean_code: str) -> str:
    """Replace characters inside `for (...)` headers with spaces while preserving newlines."""
    out = list(clean_code)
    n = len(clean_code)
    for m in re.finditer(r"\bfor\s*\(", clean_code):
        i = m.end()
        depth = 1
        while i < n and depth > 0:
            c = clean_code[i]
            if c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
            if depth > 0 and c != "\n":
                out[i] = " "
            i += 1
    return "".join(out)


def strip_py_comments_and_strings(src: str) -> tuple[list[str], list[str], list[int]]:
    """Return (no_comment_lines, blanked_string_lines, sorted_1based_code_line_nos)."""
    lines = src.splitlines()
    nc = [list(ln) for ln in lines]
    bl = [list(ln) for ln in lines]
    code_lns: set[int] = set()
    skip_types = {
        tokenize.NL,
        tokenize.NEWLINE,
        tokenize.INDENT,
        tokenize.DEDENT,
        tokenize.ENDMARKER,
        tokenize.ENCODING,
    }
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            tt = tok.type
            (sl, sc), (el, ec) = tok.start, tok.end
            if tt == tokenize.COMMENT:
                if 1 <= sl <= len(nc):
                    for col in range(sc, min(ec, len(nc[sl - 1]))):
                        nc[sl - 1][col] = " "
                        bl[sl - 1][col] = " "
            elif tt == tokenize.STRING:
                for lno in range(sl, el + 1):
                    if 1 <= lno <= len(bl):
                        c0 = sc if lno == sl else 0
                        c1 = ec if lno == el else len(bl[lno - 1])
                        for col in range(c0, min(c1, len(bl[lno - 1]))):
                            bl[lno - 1][col] = " "
            elif tt not in skip_types:
                for lno in range(sl, el + 1):
                    code_lns.add(lno)
    except (tokenize.TokenError, IndentationError):
        code_lns = set(range(1, len(lines) + 1))
    nc_out = ["".join(row).rstrip() for row in nc]
    bl_out = ["".join(row).rstrip() for row in bl]
    return nc_out, bl_out, sorted(code_lns)


def find_cuda_functions(code: str, qualifier: str) -> list[CudaFunc]:
    """Parse all definitions for `__global__` or `__device__` across .cu/.cuh."""
    clean = strip_c_comments(code, blank_strings=True)
    funcs: list[CudaFunc] = []
    n = len(clean)
    seen_braces: set[int] = set()
    pat = re.compile(rf"\b{re.escape(qualifier)}\b")
    for m in pat.finditer(clean):
        start_line = clean.count("\n", 0, m.start()) + 1
        i = m.end()
        paren = 0
        brace_pos = -1
        saw_paren = False
        aborted = False
        while i < n:
            c = clean[i]
            if c == "(":
                paren += 1
                saw_paren = True
            elif c == ")":
                paren = max(0, paren - 1)
            elif c == ";" and paren == 0:
                aborted = True
                break
            elif c == "=" and paren == 0 and not saw_paren:
                aborted = True
                break
            elif c == "{" and paren == 0:
                if saw_paren:
                    brace_pos = i
                break
            i += 1
        if aborted or brace_pos < 0 or brace_pos in seen_braces:
            continue
        seen_braces.add(brace_pos)
        sig = _CUDA_ATTR_RE.sub(" ", clean[m.end() : brace_pos])
        sig = _CUDA_QUAL_RE.sub(" ", sig)
        nm = _CUDA_NAME_RE.search(sig)
        name = nm.group(1) if nm else "<anonymous>"
        depth = 1
        j = brace_pos + 1
        while j < n and depth > 0:
            if clean[j] == "{":
                depth += 1
            elif clean[j] == "}":
                depth -= 1
            j += 1
        end_line = clean.count("\n", 0, j) + 1
        span = end_line - start_line + 1
        body = strip_c_comments(code[brace_pos:j], blank_strings=False)
        funcs.append(CudaFunc(qualifier, name, start_line, span, body))
    return funcs


def has_common_include(
    path: Path,
    repo_root: Path = REPO_ROOT,
    seen: set[Path] | None = None,
) -> bool:
    visited = set() if seen is None else seen
    resolved = path.resolve()
    if resolved in visited or not resolved.is_file():
        return False
    visited.add(resolved)
    clean = strip_c_comments(resolved.read_text(encoding="utf-8", errors="replace"))
    if INCLUDE_COMMON_RE.search(clean):
        return True
    csrc = repo_root / "csrc"
    for m in LOCAL_INCLUDE_RE.finditer(clean):
        for base in (resolved.parent, csrc):
            cand = base / m.group(1)
            if cand.is_file() and has_common_include(cand, repo_root, visited):
                return True
    return False
