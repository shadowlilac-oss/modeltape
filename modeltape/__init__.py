"""modeltape: Zero-PyTorch .tape DSL, SM121A compiler, and CUDA-Graph runtime."""

from modeltape.runtime.model import Model
from modeltape.dist.spec import DistConfig, ShardSpec

__all__ = ["Model", "DistConfig", "ShardSpec"]
