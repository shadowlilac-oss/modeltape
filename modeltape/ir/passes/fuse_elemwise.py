"""General elementwise & row-reduction fusion pass for arbitrary novel model tweaks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from modeltape.ir.graph import IRGraph, Node, Value
from modeltape.ir.ops import ELEMWISE_FUSIBLE_OPS, ELEMWISE_POINTWISE_OPS, OpKind


@dataclass(frozen=True)
class SubOp:
    """One primitive op inside a FUSED_ELEMWISE micro-DAG (used by both codegen & autodiff)."""
    op: OpKind
    in_slots: tuple[int, ...]  # indices into [ext_inputs... , sub_results...]
    out_slot: int
    attrs: dict[str, Any]


def _can_fuse_node(nd: Node, anchor_shape: tuple[int, ...], const_ids: set[int]) -> bool:
    if nd.op not in ELEMWISE_FUSIBLE_OPS:
        return False
    if nd.op == OpKind.RMSNORM and str(nd.attrs.get("out_quant", "bf16") or "bf16").lower() != "bf16":
        return False
    if not nd.outputs or nd.outputs[0].shape != anchor_shape:
        return False
    # Allow same-shape tensor inputs, non-grad scalar [1] constants, or 1D [D] RMSNorm weights
    d_last = anchor_shape[-1] if anchor_shape else 1
    for iv in nd.inputs:
        if iv.shape == anchor_shape:
            continue
        if (iv.shape == (1,) or iv.shape == ()) and iv.id in const_ids:
            continue
        if nd.op in (OpKind.RMSNORM, OpKind.LAYERNORM) and iv.shape == (d_last,):
            continue
        return False
    return True


def fuse_elementwise_chains(graph: IRGraph) -> IRGraph:
    """Group any remaining contiguous elementwise/RMSNorm chains (>=2 ops) into FUSED_ELEMWISE.

    Ensures any novel minor tweak (post-norm, residual scaling, custom activation/gate mashup)
    lowers to a single-pass 256-bit SM121A kernel instead of multiple DRAM round-trips.
    """
    nodes = graph.nodes
    cons = graph.value_consumers()
    out_ids = {v.id for v in graph.outputs}
    const_ids = {nd.outputs[0].id for nd in nodes if nd.op == OpKind.CONSTANT and nd.outputs}
    result: list[Node] = []

    i = 0
    while i < len(nodes):
        nd = nodes[i]
        if nd.op not in ELEMWISE_FUSIBLE_OPS or not nd.outputs or not nd.outputs[0].shape:
            result.append(nd)
            i += 1
            continue

        anchor_shape = nd.outputs[0].shape
        if not _can_fuse_node(nd, anchor_shape, const_ids):
            result.append(nd)
            i += 1
            continue

        # Greedily extend a linear/DAG cluster of fusible nodes sharing anchor_shape & recompute/stage
        cluster: list[Node] = [nd]
        cluster_val_ids: set[int] = {nd.outputs[0].id}
        j = i + 1
        while j < len(nodes):
            cand = nodes[j]
            if (
                cand.recompute_group != nd.recompute_group
                or cand.stage != nd.stage
                or cand.stream != nd.stream
                or not _can_fuse_node(cand, anchor_shape, const_ids)
            ):
                break
            norm_count = sum(1 for x in cluster if x.op in (OpKind.RMSNORM, OpKind.LAYERNORM))
            if cand.op in (OpKind.RMSNORM, OpKind.LAYERNORM) and norm_count >= 1:
                break

            consumes_cluster = any(iv.id in cluster_val_ids for iv in cand.inputs)
            if not consumes_cluster:
                # Allow absorbing a single-use pointwise sibling (e.g. `tanh(b)` right before `rn * tanh(b)`)
                c_cons = cons.get(cand.outputs[0].id, [])
                if (
                    cand.op in ELEMWISE_POINTWISE_OPS
                    and cand.outputs[0].id not in out_ids
                    and len(c_cons) == 1
                    and j + 1 < len(nodes)
                    and c_cons[0].id == nodes[j + 1].id
                    and any(iv.id in cluster_val_ids for iv in nodes[j + 1].inputs)
                    and _can_fuse_node(nodes[j + 1], anchor_shape, const_ids)
                ):
                    cluster.append(cand)
                    cluster_val_ids.add(cand.outputs[0].id)
                    j += 1
                    continue
                break

            cluster.append(cand)
            cluster_val_ids.add(cand.outputs[0].id)
            j += 1

        # Trim trailing nodes until strictly only cluster[-1].outputs[0] escapes the cluster!
        while len(cluster) > 1:
            c_ids = {x.id for x in cluster}
            bad = False
            for x in cluster[:-1]:
                o = x.outputs[0]
                if o.id in out_ids or any(c.id not in c_ids for c in cons.get(o.id, [])):
                    bad = True
                    break
            if not bad:
                break
            cluster.pop()
            j -= 1

        if len(cluster) == 1:
            result.append(nd)
            i += 1
            continue

        # Build canonical external inputs + SubOp micro-DAG
        ext_inputs: list[Value] = []
        val_to_slot: dict[int, int] = {}
        for cnd in cluster:
            for iv in cnd.inputs:
                if iv.id not in cluster_val_ids and iv.id not in val_to_slot:
                    val_to_slot[iv.id] = len(ext_inputs)
                    ext_inputs.append(iv)

        sub_ops: list[SubOp] = []
        next_slot = len(ext_inputs)
        for cnd in cluster:
            in_slots = tuple(val_to_slot[iv.id] for iv in cnd.inputs)
            out_slot = next_slot
            next_slot += 1
            val_to_slot[cnd.outputs[0].id] = out_slot
            sub_ops.append(SubOp(op=cnd.op, in_slots=in_slots, out_slot=out_slot, attrs=dict(cnd.attrs)))

        final_out = cluster[-1].outputs[0]
        fused = Node(
            id=cluster[0].id,
            op=OpKind.FUSED_ELEMWISE,
            inputs=tuple(ext_inputs),
            outputs=(final_out,),
            attrs={
                "sub_ops": sub_ops,
                "out_slot": val_to_slot[final_out.id],
                "shape": anchor_shape,
                "out_dtype": final_out.dtype,
                "has_rmsnorm": any(s.op in (OpKind.RMSNORM, OpKind.LAYERNORM) for s in sub_ops),
                "has_dropout": any(s.op == OpKind.DROPOUT for s in sub_ops),
                "op_sig": "+".join(s.op.name.lower() for s in sub_ops),
            },
            stream=nd.stream,
            recompute_group=nd.recompute_group,
            stage=nd.stage,
        )
        final_out.producer = fused.id
        result.append(fused)
        i = j

    graph.nodes = result
    return graph
