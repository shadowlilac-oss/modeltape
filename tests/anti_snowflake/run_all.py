"""CLI entrypoint for Anti-Snowflake Stress + Performance-Cliff Matrix on GB10 (SM121A)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.anti_snowflake.cases.attn import cliff_attn, stress_attn
from tests.anti_snowflake.cases.elem import cliff_elem, stress_elem
from tests.anti_snowflake.cases.gemm import cliff_gemm, stress_gemm
from tests.anti_snowflake.cases.hf import stress_hf
from tests.anti_snowflake.cases.indexer import cliff_indexer, stress_indexer
from tests.anti_snowflake.cases.linear import cliff_linear, stress_linear
from tests.anti_snowflake.cases.memory import cliff_memory, stress_memory
from tests.anti_snowflake.cases.moe import cliff_moe, stress_moe
from tests.anti_snowflake.cases.optim import cliff_optim, stress_optim
from tests.anti_snowflake.harness import RESULTS, audit_no_magic_shape_hardcoding
from tests.anti_snowflake.test_arch_generality_gb10 import stress_arch_generality

ENGINE_MAP = {
    "elem": stress_elem,
    "gemm": stress_gemm,
    "moe": stress_moe,
    "attn": stress_attn,
    "linear": stress_linear,
    "indexer": stress_indexer,
    "memory": stress_memory,
    "optim": stress_optim,
    "hf": stress_hf,
    "arch": stress_arch_generality,
}

CLIFF_MAP = {
    "elem": cliff_elem,
    "gemm": cliff_gemm,
    "moe": cliff_moe,
    "attn": cliff_attn,
    "linear": cliff_linear,
    "indexer": cliff_indexer,
    "memory": cliff_memory,
    "optim": cliff_optim,
}


def main() -> None:
    p = argparse.ArgumentParser(description="Anti-Snowflake Stress + Performance-Cliff Matrix for modeltape on GB10")
    p.add_argument("--engine", type=str, default="all", help="Comma-separated engines or 'all'")
    p.add_argument("--no-cliff", action="store_true", help="Skip performance-cliff stability checks")
    p.add_argument("--cliff-only", action="store_true", help="Run ONLY performance-cliff stability checks")
    args = p.parse_args()

    t_start = time.perf_counter()
    audit_no_magic_shape_hardcoding()
    engines = list(ENGINE_MAP) if args.engine.strip().lower() == "all" else [e.strip().lower() for e in args.engine.split(",") if e.strip()]
    for e in engines:
        if e not in ENGINE_MAP:
            raise ValueError(f"Unknown engine {e!r}; valid: {list(ENGINE_MAP)}")
        if not args.cliff_only:
            ENGINE_MAP[e]()
        if not args.no_cliff and e in CLIFF_MAP:
            CLIFF_MAP[e]()

    elapsed_s = time.perf_counter() - t_start
    n_pass = sum(1 for r in RESULTS if r.status == "PASS")
    n_fail = sum(1 for r in RESULTS if r.status != "PASS")
    print("\n" + "=" * 116)
    print(f"ANTI-SNOWFLAKE + PERF-CLIFF MATRIX SUMMARY: {n_pass}/{len(RESULTS)} PASSED, {n_fail} FAILED ({elapsed_s:.1f}s)")
    if n_fail:
        print("FAILURES:")
        for r in RESULTS:
            if r.status != "PASS":
                print(f"  - [{r.engine}] {r.name} ({r.shape}): {r.detail}")
    print("=" * 116)
    sys.exit(0 if n_fail == 0 else 1)


if __name__ == "__main__":
    main()
