"""Modular Anti-Snowflake Stress + Performance-Cliff Matrix for modeltape on GB10 (SM121A)."""

from tests.anti_snowflake.harness import (
    CLIFF_MIN_RATIO,
    RESULTS,
    CaseResult,
    audit_no_magic_shape_hardcoding,
    check_finite,
    cleanup,
    rec,
    rec_cliff,
    run_case,
)

__all__ = [
    "CLIFF_MIN_RATIO",
    "RESULTS",
    "CaseResult",
    "audit_no_magic_shape_hardcoding",
    "check_finite",
    "cleanup",
    "rec",
    "rec_cliff",
    "run_case",
]
