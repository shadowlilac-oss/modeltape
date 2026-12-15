"""Modular GB10 (SM121A) head-to-head benchmark suite: modeltape vs backup god files."""

from tests.bench.audit import audit_csrc_sass, audit_zero_torch_imports, discover_csrc_modules
from tests.bench.runner import (
    GB10_PEAK_BW_GBS,
    ROOT,
    SPEED_TOLERANCE_RATIO,
    BenchRow,
    SingleOpRunner,
    bench_mt_ms,
    bench_torch_ms,
    bench_wall_ms,
    copy_torch_to_mt,
    cosine_sim,
    load_godfile,
    min_cos_dict,
    mt_to_torch,
    print_summary_table,
    record_row,
)

__all__ = [
    "GB10_PEAK_BW_GBS",
    "ROOT",
    "SPEED_TOLERANCE_RATIO",
    "BenchRow",
    "SingleOpRunner",
    "audit_csrc_sass",
    "audit_zero_torch_imports",
    "bench_mt_ms",
    "bench_torch_ms",
    "bench_wall_ms",
    "copy_torch_to_mt",
    "cosine_sim",
    "discover_csrc_modules",
    "load_godfile",
    "min_cos_dict",
    "mt_to_torch",
    "print_summary_table",
    "record_row",
]
