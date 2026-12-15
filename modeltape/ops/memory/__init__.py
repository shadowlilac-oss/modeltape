"""SM121A residual & memory wrapper op dispatch package (mHC, AttnRes, PLE, Engram GPU + NVMe)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext
from modeltape.ops.memory.attn_res import launch_attn_res, prepare_attn_res
from modeltape.ops.memory.dca_mix import launch_dca_mix, prepare_dca_mix
from modeltape.ops.memory.engram import launch_engram, prepare_engram
from modeltape.ops.memory.mhc import launch_mhc, prepare_mhc
from modeltape.ops.memory.nvme_io import _engram_hash_numpy
from modeltape.ops.memory.nvme_store import _NVME_STORES, NvmeEngramStore, get_nvme_engram_store
from modeltape.ops.memory.ple import launch_ple, prepare_ple
from modeltape.runtime.tensor import GpuTensor

_PREPARE_TABLE = {
    OpKind.MHC: prepare_mhc,
    OpKind.BWD_MHC: prepare_mhc,
    OpKind.ATTN_RES: prepare_attn_res,
    OpKind.BWD_ATTN_RES: prepare_attn_res,
    OpKind.DCA_MIX: prepare_dca_mix,
    OpKind.BWD_DCA_MIX: prepare_dca_mix,
    OpKind.PLE: prepare_ple,
    OpKind.BWD_PLE: prepare_ple,
    OpKind.ENGRAM: prepare_engram,
    OpKind.BWD_ENGRAM: prepare_engram,
}

_LAUNCH_TABLE = {
    OpKind.MHC: launch_mhc,
    OpKind.BWD_MHC: launch_mhc,
    OpKind.ATTN_RES: launch_attn_res,
    OpKind.BWD_ATTN_RES: launch_attn_res,
    OpKind.DCA_MIX: launch_dca_mix,
    OpKind.BWD_DCA_MIX: launch_dca_mix,
    OpKind.PLE: launch_ple,
    OpKind.BWD_PLE: launch_ple,
    OpKind.ENGRAM: launch_engram,
    OpKind.BWD_ENGRAM: launch_engram,
}


def prepare_memory(ctx: ExecContext, node: Node) -> None:
    handler = _PREPARE_TABLE.get(node.op)
    if handler is not None:
        handler(ctx, node)


def launch_memory(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    handler = _LAUNCH_TABLE.get(node.op)
    if handler is None:
        raise NotImplementedError(f"launch_memory cannot handle {node.op}")
    handler(ctx, node, ins, outs, stream)


__all__ = [
    "prepare_memory",
    "launch_memory",
    "NvmeEngramStore",
    "get_nvme_engram_store",
    "_engram_hash_numpy",
    "_NVME_STORES",
]
