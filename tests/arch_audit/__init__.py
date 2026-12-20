"""Orchestrator and report formatting for ModelTape's independent architecture audit."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from tests.arch_audit.config import (
    ALLOWED_OPS_ROOT_FILES,
    COMMON_CUH_WARN_CAP,
    COMPAT_SHIM_FILES,
    CU_DEVICE_LINE_CAP,
    CU_KERNEL_LINE_CAP,
    CU_MAX_KERNELS_FAIL,
    CU_MAX_KERNELS_WARN,
    DENSITY_CAPS,
    DUMPSTER_STEM_RE,
    EXCLUDED_DIRS,
    FORBIDDEN_DUMPSTER_DIRS,
    FORBIDDEN_IMPORTS,
    FORBIDDEN_LEGACY_FILES,
    FORBIDDEN_PTX_PATTERNS,
    Finding,
    LINE_CAPS,
    MAX_FILES_PER_DIR,
    NON_WS_BYTE_CAPS,
    PY_CLASS_CAP,
    PY_CLASS_STMT_CAP,
    PY_FUNC_CAP,
    PY_FUNC_STMT_CAP,
    REPO_ROOT,
    REQUIRED_OPS_PACKAGES,
    SELF_AUDIT_CAP,
    SHIM_LINE_CAP,
)
from tests.arch_audit.gates_cuda import gate3_cuda_ptx_hygiene
from tests.arch_audit.gates_size import gate1_line_and_density_caps, gate4_size_and_srp
from tests.arch_audit.gates_structure import (
    gate2_legacy_monoliths,
    gate5_deps_and_cache,
    gate6_folder_hygiene,
)
from tests.arch_audit.parsers import iter_repo_files, norm_rel


def run_audit(
    scopes: list[str] | None = None,
    *,
    repo_root: Path | None = None,
) -> tuple[list[Finding], dict[str, tuple[int, str]]]:
    root = REPO_ROOT if repo_root is None else repo_root.resolve()
    findings: list[Finding] = []
    max_by_cat: dict[str, tuple[int, str]] = {}
    norm_scopes = [norm_rel(s, root) for s in scopes] if scopes else None
    if norm_scopes:
        for s in norm_scopes:
            if not (root / s).exists() and s not in FORBIDDEN_LEGACY_FILES:
                findings.append(Finding("CLI", "FAIL", s, 1, "scope path does not exist"))
    files = iter_repo_files(norm_scopes, root)
    gate1_line_and_density_caps(files, root, findings, max_by_cat)
    gate2_legacy_monoliths(files, norm_scopes, root, findings)
    gate3_cuda_ptx_hygiene(files, root, findings)
    gate4_size_and_srp(files, root, findings)
    gate5_deps_and_cache(files, norm_scopes, root, findings)
    gate6_folder_hygiene(files, root, findings)
    return findings, max_by_cat


def format_report(
    findings: list[Finding],
    max_by_cat: dict[str, tuple[int, str]],
    scopes: list[str] | None,
) -> str:
    fails = [f for f in findings if f.severity == "FAIL"]
    warns = [f for f in findings if f.severity == "WARN"]
    lines = [
        f"=== ModelTape Architecture Audit (scope={scopes or 'FULL REPO'}) ===",
        f"Summary: {len(fails)} FAIL, {len(warns)} WARN",
        "Max line counts by category:",
    ]
    cats = (".cu", ".cuh (other)", "csrc/common/*.cuh", "modeltape/*.py", "tests/*.py", ".js", ".css")
    for cat in cats:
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


__all__ = [
    "ALLOWED_OPS_ROOT_FILES",
    "COMMON_CUH_WARN_CAP",
    "COMPAT_SHIM_FILES",
    "CU_DEVICE_LINE_CAP",
    "CU_KERNEL_LINE_CAP",
    "CU_MAX_KERNELS_FAIL",
    "CU_MAX_KERNELS_WARN",
    "DENSITY_CAPS",
    "DUMPSTER_STEM_RE",
    "EXCLUDED_DIRS",
    "FORBIDDEN_DUMPSTER_DIRS",
    "FORBIDDEN_IMPORTS",
    "FORBIDDEN_LEGACY_FILES",
    "FORBIDDEN_PTX_PATTERNS",
    "Finding",
    "LINE_CAPS",
    "MAX_FILES_PER_DIR",
    "NON_WS_BYTE_CAPS",
    "PY_CLASS_CAP",
    "PY_CLASS_STMT_CAP",
    "PY_FUNC_CAP",
    "PY_FUNC_STMT_CAP",
    "REPO_ROOT",
    "REQUIRED_OPS_PACKAGES",
    "SELF_AUDIT_CAP",
    "SHIM_LINE_CAP",
    "format_report",
    "gate1_line_and_density_caps",
    "gate2_legacy_monoliths",
    "gate3_cuda_ptx_hygiene",
    "gate4_size_and_srp",
    "gate5_deps_and_cache",
    "gate6_folder_hygiene",
    "run_audit",
]
