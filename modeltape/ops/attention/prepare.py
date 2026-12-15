"""Top-level pre-allocation dispatcher (`prepare_attention`)."""

from __future__ import annotations

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext

from .config import OP_BWD_SPARSE_INDEX_KL, OP_SPARSE_INDEX_KL
from .attn.prepare_attn import prepare_attn_bwd, prepare_attn_fwd
from .indexer.prepare_idx import prepare_bwd_sparse_index_kl, prepare_sparse_index, prepare_sparse_index_kl


def prepare_attention(ctx: ExecContext, node: Node) -> None:
    if node.op == OpKind.ATTN:
        prepare_attn_fwd(ctx, node)
    elif node.op == OpKind.BWD_ATTN:
        prepare_attn_bwd(ctx, node)
    elif node.op == OpKind.SPARSE_INDEX:
        prepare_sparse_index(ctx, node)
    elif OP_SPARSE_INDEX_KL is not None and node.op == OP_SPARSE_INDEX_KL:
        prepare_sparse_index_kl(ctx, node)
    elif OP_BWD_SPARSE_INDEX_KL is not None and node.op == OP_BWD_SPARSE_INDEX_KL:
        prepare_bwd_sparse_index_kl(ctx, node)
