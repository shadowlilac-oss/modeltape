"""Compiler-level L2-resident token-chunked execution + CCTL.E.RML2 discard + weight pinning pass.

Architecture-invariant GB10 (`sm_121a`) pass:
  - GB10 has a 24 MB L2 cache @ 2,227 GB/s (18 MB max persisting) vs 273 GB/s LPDDR5X DRAM (8.2x cliff).
  - Automatically discovers maximal contiguous token-independent subgraphs (both forward AND backward)
    across ANY model topology (Gemma-4 sandwich norms, LayerNorm, multi-branch custom activations,
    post-norm, PLE, adversarial multi-hop graphs) without pattern matching any specific architecture.
  - Selects an L2-resident chunk size `T_chunk` using a hardware roofline cost model
    (`B_trans_saved > 1.25 * B_weight_extra` & SM saturation check), shrinks region-internal transient
    arena buffers from `[T, ...]` to `[T_chunk, ...]`, emits `CCTL.E.RML2` (`discard.global.L2`)
    after every dead transient, and pins reused weights (`<= 18 MB`) in persisting L2.
"""

from __future__ import annotations

from modeltape.ir.passes.l2_token_chunk.analysis import (
    CHUNK_DISCARD_MIN_BYTES,
    L2_DISCARD_MAX_BYTES,
    L2_DISCARD_MIN_BYTES,
    L2_PERSIST_WEIGHT_CAP_BYTES,
    L2_REGION_WEIGHT_CAP_BYTES,
    L2_TOTAL_CHUNK_BUDGET_BYTES,
    L2ChunkRegion,
    _cdiv,
    _is_node_chunkable,
    _is_non_token_tensor,
    _node_token_dim,
    _qcache_events_of,
)
from modeltape.ir.passes.l2_token_chunk.cost import (
    _choose_chunk_size,
    _estimate_gemm_weight_bytes,
    _node_weights,
    _peak_live_bytes,
)
from modeltape.ir.passes.l2_token_chunk.planner import plan_l2_token_chunking

__all__ = [
    "CHUNK_DISCARD_MIN_BYTES",
    "L2_DISCARD_MAX_BYTES",
    "L2_DISCARD_MIN_BYTES",
    "L2_PERSIST_WEIGHT_CAP_BYTES",
    "L2_REGION_WEIGHT_CAP_BYTES",
    "L2_TOTAL_CHUNK_BUDGET_BYTES",
    "L2ChunkRegion",
    "_cdiv",
    "_choose_chunk_size",
    "_estimate_gemm_weight_bytes",
    "_is_node_chunkable",
    "_is_non_token_tensor",
    "_node_token_dim",
    "_node_weights",
    "_peak_live_bytes",
    "_qcache_events_of",
    "plan_l2_token_chunking",
]
