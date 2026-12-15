"""Day-1 multi-GPU/DiLoCo/EP/FSDP/DDP/PP sharding specs and collective transport seam."""

from modeltape.dist.spec import DistConfig, ShardKind, ShardSpec, StreamId

__all__ = ["DistConfig", "ShardKind", "ShardSpec", "StreamId"]
