"""Domain-grouped architecture-generality stress test cases for GB10 (SM121A)."""

from __future__ import annotations

from tests.anti_snowflake.arch_cases.adversarial import build_adversarial_cases
from tests.anti_snowflake.arch_cases.dense_llm import build_dense_llm_cases
from tests.anti_snowflake.arch_cases.linear_hybrid import build_linear_hybrid_cases
from tests.anti_snowflake.arch_cases.moe_sparse import build_moe_sparse_cases
from tests.anti_snowflake.arch_cases.spec import ArchSpec
from tests.anti_snowflake.arch_cases.vision_dit import build_vision_dit_cases


def build_arch_suite() -> list[ArchSpec]:
    """Assemble all 18 real and adversarial architecture specs in canonical 01..18 order."""
    specs = [
        *build_vision_dit_cases(),
        *build_linear_hybrid_cases(),
        *build_moe_sparse_cases(),
        *build_dense_llm_cases(),
        *build_adversarial_cases(),
    ]
    specs.sort(key=lambda s: s.name)
    return specs


__all__ = [
    "ArchSpec",
    "build_arch_suite",
    "build_vision_dit_cases",
    "build_linear_hybrid_cases",
    "build_moe_sparse_cases",
    "build_dense_llm_cases",
    "build_adversarial_cases",
]
