"""Shared ArchSpec descriptor for GB10 architecture-generality stress cases."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ArchSpec:
    name: str
    category: str   # "real" | "bullshit"
    tier: str       # "small" | "medium" | "large" | "frontier"
    regime: str     # "batch-32k" | "ragged-32k"
    source: str
    input_specs: dict[str, tuple[tuple[int, ...], str]]
    min_y_cos: float = 0.96
    min_g_cos: float = 0.88
    min_speedup: float = 1.15
    expect_fusions: bool = True
    min_l2_regions: int = 0
    bench_iters: int = 5
    has_stochastic_ops: bool = False
