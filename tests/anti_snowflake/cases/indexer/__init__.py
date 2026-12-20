"""Anti-Snowflake Sparse Indexer & KL Distillation stress and perf-cliff subpackage."""

from __future__ import annotations

from tests.anti_snowflake.cases.indexer.index_stress import stress_sparse_index
from tests.anti_snowflake.cases.indexer.kl_stress import stress_sparse_index_kl
from tests.anti_snowflake.cases.indexer.perf_cliff import cliff_indexer


def stress_indexer() -> None:
    stress_sparse_index()
    stress_sparse_index_kl()


__all__ = ["cliff_indexer", "stress_indexer"]
