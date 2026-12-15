"""Distributed sharding, multi-stream, and parallelism specs (day-1 seam for DDP/FSDP/EP/PP/DiLoCo)."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto


class StreamId(Enum):
    """Logical execution streams captured cleanly with CUDA events inside CUDA Graphs."""
    COMPUTE = 0
    COMM = 1
    IO = 2


class ShardKind(Enum):
    REPLICATED = auto()
    SHARDED = auto()        # FSDP / TP: split evenly along `dim`
    EXPERT_SHARDED = auto() # MoE EP: split expert dim 0 across ep_size
    STAGE_LOCAL = auto()    # Pipeline stage owns this param exclusively


@dataclass(frozen=True)
class ShardSpec:
    kind: ShardKind = ShardKind.REPLICATED
    dim: int = 0
    rank: int = 0
    world_size: int = 1
    stage: int = 0

    def local_shape(self, global_shape: tuple[int, ...]) -> tuple[int, ...]:
        if self.kind in (ShardKind.REPLICATED, ShardKind.STAGE_LOCAL) or self.world_size <= 1:
            return global_shape
        dims = list(global_shape)
        if dims[self.dim] % self.world_size != 0:
            raise ValueError(
                f"Cannot shard dim {self.dim} (size={dims[self.dim]}) across world_size={self.world_size}"
            )
        dims[self.dim] //= self.world_size
        return tuple(dims)

    def slice_bounds(self, global_shape: tuple[int, ...]) -> tuple[int, int]:
        """Return [start, stop) along `self.dim` for direct shard-only safetensors loading."""
        if self.kind in (ShardKind.REPLICATED, ShardKind.STAGE_LOCAL) or self.world_size <= 1:
            return (0, global_shape[self.dim] if global_shape else 0)
        chunk = global_shape[self.dim] // self.world_size
        return (self.rank * chunk, (self.rank + 1) * chunk)


@dataclass(frozen=True)
class DistConfig:
    """Parallelism strategy passed to Model(..., dist=DistConfig(...)). Never written inside .tape."""
    strategy: str = "single"  # "single" | "ddp" | "fsdp" | "ep" | "pp" | "diloco"
    rank: int = 0
    world_size: int = 1
    dp_size: int = 1
    ep_size: int = 1
    pp_stages: int = 1
    diloco_inner_steps: int = 1
    backend: str = "nccl"     # "nccl" | "rdma_cx7" | "stub"
