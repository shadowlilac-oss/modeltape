"""Anti-Snowflake Flex-Attention & Gather-Sparse stress and perf-cliff subpackage."""

from __future__ import annotations

from tests.anti_snowflake.cases.attn.dense_cliff import cliff_dense_attn
from tests.anti_snowflake.cases.attn.dense_stress import stress_dense_attn
from tests.anti_snowflake.cases.attn.sparse_cliff import cliff_sparse_attn
from tests.anti_snowflake.cases.attn.sparse_stress import stress_sparse_attn


def stress_attn() -> None:
    stress_dense_attn()
    stress_sparse_attn()


def cliff_attn() -> None:
    cliff_dense_attn()
    cliff_sparse_attn()


__all__ = ["cliff_attn", "stress_attn"]
