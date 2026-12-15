"""SM121A (Blackwell) Tensor Core Flex-Attention & Sparse Indexer op package."""

from __future__ import annotations

from .dispatch import launch_attention
from .prepare import prepare_attention

__all__ = ["prepare_attention", "launch_attention"]
