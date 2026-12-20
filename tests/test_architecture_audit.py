#!/usr/bin/env python3
"""Independent Architecture & Anti-Monolith Gatekeeper for ModelTape.

Zero-dependency stdlib audit enforcing all 6 hard architecture gates:
  G1: File line caps, non-ws byte caps, anti-line-packing & anti-code-golf density caps
  G2: Legacy monolith elimination, thin shims (<=60L), all 8 ops packages, orphan .cu ban
  G3: Zero duplicated SM121A inline PTX / reductions / cross-file duplicate functions
  G4: Python AST line & statement caps, CUDA __global__ & __device__ caps (<=450L)
  G5: Zero torch/tf/jax/flax imports & nvcc_cache subdir .cuh hashing
  G6: Folder hygiene, flat-file limits, and overflow/dumpster folder & file-stem ban

CLI: python tests/test_architecture_audit.py [--scope <rel_path> ...] [--baseline]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.arch_audit import (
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
    REQUIRED_OPS_PACKAGES,
    SELF_AUDIT_CAP,
    SHIM_LINE_CAP,
    format_report,
    run_audit,
)


def test_architecture_audit() -> None:
    findings, max_by_cat = run_audit(None)
    fails = [f for f in findings if f.severity == "FAIL"]
    assert not fails, format_report(findings, max_by_cat, None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="ModelTape Architecture & Anti-Monolith Auditor")
    parser.add_argument("--scope", action="append", nargs="+", default=None, help="Relative path(s) or dir(s)")
    parser.add_argument("--baseline", action="store_true", help="Print full baseline without failing exit code")
    args = parser.parse_args(argv)
    if args.scope:
        scopes: list[str] | None = [
            tok.strip()
            for grp in args.scope
            for item in grp
            for tok in item.split(",")
            if tok.strip()
        ]
    else:
        scopes = None
    findings, max_by_cat = run_audit(scopes)
    print(format_report(findings, max_by_cat, scopes))
    fails = [f for f in findings if f.severity == "FAIL"]
    return 0 if (args.baseline or not fails) else 1


if __name__ == "__main__":
    raise SystemExit(main())
