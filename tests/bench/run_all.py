"""CLI entrypoint for head-to-head GB10 benchmark suite (modeltape vs /godfiles/sm121_*.py)."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from dataclasses import asdict
from pathlib import Path
from typing import Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.bench.engines.attn import bench_attn
from tests.bench.audit import ENGINE_TO_CSRC_DIRS, audit_csrc_sass, audit_zero_torch_imports
from tests.bench.engines.ce import bench_ce
from tests.bench.engines.elem import bench_elem
from tests.bench.engines.gemm import bench_gemm
from tests.bench.engines.indexer import bench_indexer
from tests.bench.engines.linear import bench_linear
from tests.bench.engines.memory import bench_memory
from tests.bench.engines.moe import bench_moe
from tests.bench.engines.optim import bench_optim
from tests.bench.runner import ALL_ROWS, BenchRow, print_summary_table, record_row

ENGINE_DISPATCH: dict[str, Callable[[Path, bool], None]] = {
    "elem": bench_elem,
    "ce": bench_ce,
    "gemm": bench_gemm,
    "moe": bench_moe,
    "attn": bench_attn,
    "indexer": bench_indexer,
    "linear": bench_linear,
    "memory": bench_memory,
    "optim": bench_optim,
}


def main() -> None:
    parser = argparse.ArgumentParser(description="GB10 Head-to-Head Parity Benchmark: modeltape vs sm121 godfiles")
    parser.add_argument("--engine", type=str, default="all", help="Comma-separated engines or 'all'")
    parser.add_argument("--godfiles", type=str, default=None, help="Path to sm121_*.py god files (default: /godfiles or parent dir)")
    parser.add_argument("--json", type=str, default=None, help="Optional JSON output path")
    parser.add_argument("--quick", action="store_true", help="Use smaller T=4096/fewer iters for fast smoke runs")
    parser.add_argument("--skip-sass", action="store_true", help="Skip initial csrc SASS audit")
    args = parser.parse_args()

    if args.godfiles:
        god_dir = Path(args.godfiles)
    elif Path("/godfiles").is_dir():
        god_dir = Path("/godfiles")
    else:
        god_dir = ROOT.parent

    if args.engine.strip().lower() == "all":
        engines = list(ENGINE_DISPATCH.keys())
        sass_engines = set(ENGINE_TO_CSRC_DIRS.keys())
    else:
        engines = [e.strip().lower() for e in args.engine.split(",") if e.strip()]
        for e in engines:
            if e not in ENGINE_DISPATCH:
                raise ValueError(f"Unknown engine {e!r}; valid: {list(ENGINE_DISPATCH)}")
        sass_engines = set(engines)

    print(f"GPU: {torch.cuda.get_device_name(0)} (CC {torch.cuda.get_device_capability()}) | godfiles={god_dir}")
    torch_ok = audit_zero_torch_imports()
    sass_ok = True if args.skip_sass else audit_csrc_sass(sass_engines)

    for eng in engines:
        try:
            ENGINE_DISPATCH[eng](god_dir, args.quick)
        except Exception as exc:
            traceback.print_exc()
            record_row(BenchRow(eng, f"{eng} CRASH", "-", "-", status="FAIL", note=str(exc)[:140]))

    bench_ok = print_summary_table()
    if args.json:
        Path(args.json).write_text(
            json.dumps({"torch_ok": torch_ok, "sass_ok": sass_ok, "rows": [asdict(r) for r in ALL_ROWS]}, indent=2),
            encoding="utf-8",
        )
        print(f"Saved JSON -> {args.json}")

    if not (torch_ok and sass_ok and bench_ok):
        sys.exit(1)


if __name__ == "__main__":
    main()
