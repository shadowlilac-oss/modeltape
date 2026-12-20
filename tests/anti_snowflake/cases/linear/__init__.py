"""Anti-Snowflake Linear Attention stress and roofline-normalized perf-cliff subpackage."""

from __future__ import annotations

from tests.anti_snowflake.cases.linear.conv_norm_stress import stress_conv_and_rmsnorm_gated
from tests.anti_snowflake.cases.linear.perf_cliff import cliff_linear
from tests.anti_snowflake.cases.linear.recurrence_stress import stress_recurrence


def stress_linear() -> None:
    print("\n=== [ANTI-SNOWFLAKE 5] Linear Attention (GDN/KDA/SSD/Conv1d/RMSNormGated Anti-Snowflake) ===")
    stress_conv_and_rmsnorm_gated()
    stress_recurrence()


__all__ = ["cliff_linear", "stress_linear"]
