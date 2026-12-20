"""General connected-DAG elementwise & row-reduction fusion pass for arbitrary novel topologies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from modeltape.ir.graph import IRGraph, Node, Value
from modeltape.ir.ops import ELEMWISE_FUSIBLE_OPS, OpKind

_MAX_CLUSTER_EXT_INS = 8
_MAX_CLUSTER_FULL_INS = 6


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
    # Allow same-shape tensor inputs, non-grad scalar constants, OR 1D [D] row-broadcast vectors (bias/scale/norm)
    d_last = anchor_shape[-1] if anchor_shape else 1
    for iv in nd.inputs:
        if iv.shape == anchor_shape:
            continue
        if (iv.shape == (1,) or iv.shape == ()) and iv.id in const_ids:
            continue
        if len(iv.shape) == 1 and iv.shape[0] == d_last and len(anchor_shape) > 1:
            continue
        return False
    return True


def _count_ext_inputs(
    cluster_nodes: list[Node],
    cluster_val_ids: set[int],
    anchor_shape: tuple[int, ...],
) -> tuple[int, int]:
    """Return (total_ext_inputs, full_tensor_ext_inputs) for a candidate cluster."""
    seen: set[int] = set()
    n_full = 0
    for nd in cluster_nodes:
        for iv in nd.inputs:
            if iv.id in cluster_val_ids or iv.id in seen:
                continue
            seen.add(iv.id)
            if iv.shape == anchor_shape:
                n_full += 1
    return len(seen), n_full


def fuse_elementwise_chains(graph: IRGraph) -> IRGraph:
    """Collapse arbitrary connected elementwise / norm micro-DAGs (>=2 ops) into FUSED_ELEMWISE.

    Uses reverse-topological backward-cone clustering so multi-branch trees, internal diamonds
    (e.g. `tanh(a)*gelu(b) + relu(c)*relu(c) -> rmsnorm`), bias+activation, sandwich norms,
    weighted multi-hop residuals, and logit soft-capping all compile to 1 single-pass kernel
    with provably cycle-free SSA scheduling.
    """
    nodes = graph.nodes
    if not nodes:
        return graph

    cons = graph.value_consumers()
    out_ids = {v.id for v in graph.outputs}
    const_ids = {nd.outputs[0].id for nd in nodes if nd.op == OpKind.CONSTANT and nd.outputs}
    by_prod: dict[int, Node] = {o.id: nd for nd in nodes for o in nd.outputs}
    node_idx: dict[int, int] = {nd.id: i for i, nd in enumerate(nodes)}

    absorbed_ids: set[int] = set()
    fused_at_sink: dict[int, Node] = {}  # sink node.id -> fused Node

    def _feeds_from_upstream_norm(start: Node, anchor_shape: tuple[int, ...], sink: Node) -> bool:
        """Return True if `start` is a post-op of an upstream fusible Norm that cannot join this cluster."""
        stack = [start]
        seen: set[int] = {start.id}
        while stack:
            cur = stack.pop()
            for iv in cur.inputs:
                up = by_prod.get(iv.id)
                if up is None or up.id in seen or up.id in absorbed_ids:
                    continue
                if (
                    up.recompute_group != sink.recompute_group
                    or up.stage != sink.stage
                    or up.stream != sink.stream
                    or not _can_fuse_node(up, anchor_shape, const_ids)
                ):
                    continue
                if up.op in (OpKind.RMSNORM, OpKind.LAYERNORM):
                    return True
                seen.add(up.id)
                stack.append(up)
        return False

    # Scan candidate sinks in reverse topological order so maximal single-output cones collapse cleanly!
    for idx in range(len(nodes) - 1, -1, -1):
        sink = nodes[idx]
        if sink.id in absorbed_ids:
            continue
        if sink.op not in ELEMWISE_FUSIBLE_OPS or not sink.outputs or not sink.outputs[0].shape:
            continue
        anchor_shape = sink.outputs[0].shape
        if not _can_fuse_node(sink, anchor_shape, const_ids):
            continue

        cluster_nodes: list[Node] = [sink]
        cluster_ids: set[int] = {sink.id}
        cluster_val_ids: set[int] = {sink.outputs[0].id}
        norm_count = 1 if sink.op in (OpKind.RMSNORM, OpKind.LAYERNORM) else 0

        # Iteratively absorb ancestors whose ALL consumers lie strictly inside `cluster_ids`.
        # This guarantees zero escaping intermediates and 100% cycle-free placement at `sink`.
        while True:
            cand_map: dict[int, Node] = {}
            for nd in cluster_nodes:
                for iv in nd.inputs:
                    if iv.id in cluster_val_ids:
                        continue
                    p = by_prod.get(iv.id)
                    if p is None or p.id in absorbed_ids or p.id in cluster_ids:
                        continue
                    cand_map[p.id] = p

            picked: Node | None = None
            for p in sorted(cand_map.values(), key=lambda x: -node_idx[x.id]):
                if (
                    p.recompute_group != sink.recompute_group
                    or p.stage != sink.stage
                    or p.stream != sink.stream
                    or not _can_fuse_node(p, anchor_shape, const_ids)
                ):
                    continue
                p_is_norm = p.op in (OpKind.RMSNORM, OpKind.LAYERNORM)
                if p_is_norm and norm_count >= 1:
                    continue
                if norm_count >= 1 and _feeds_from_upstream_norm(p, anchor_shape, sink):
                    continue
                po = p.outputs[0]
                if po.id in out_ids:
                    continue
                p_cons = cons.get(po.id, ())
                if not p_cons or any(c.id not in cluster_ids for c in p_cons):
                    continue

                trial_nodes = cluster_nodes + [p]
                trial_vids = cluster_val_ids | {po.id}
                n_ext, n_full = _count_ext_inputs(trial_nodes, trial_vids, anchor_shape)
                if n_ext > _MAX_CLUSTER_EXT_INS or n_full > _MAX_CLUSTER_FULL_INS:
                    continue

                picked = p
                break

            if picked is None:
                break
            cluster_nodes.append(picked)
            cluster_ids.add(picked.id)
            cluster_val_ids.add(picked.outputs[0].id)
            if picked.op in (OpKind.RMSNORM, OpKind.LAYERNORM):
                norm_count += 1

        if len(cluster_nodes) < 2:
            continue

        # Sort in original topological order (sink is guaranteed last!)
        cluster_nodes.sort(key=lambda x: node_idx[x.id])
        assert cluster_nodes[-1].id == sink.id

        ext_inputs: list[Value] = []
        val_to_slot: dict[int, int] = {}
        for cnd in cluster_nodes:
            for iv in cnd.inputs:
                if iv.id not in cluster_val_ids and iv.id not in val_to_slot:
                    val_to_slot[iv.id] = len(ext_inputs)
                    ext_inputs.append(iv)

        sub_ops: list[SubOp] = []
        next_slot = len(ext_inputs)
        for cnd in cluster_nodes:
            in_slots = tuple(val_to_slot[iv.id] for iv in cnd.inputs)
            out_slot = next_slot
            next_slot += 1
            val_to_slot[cnd.outputs[0].id] = out_slot
            sub_ops.append(SubOp(op=cnd.op, in_slots=in_slots, out_slot=out_slot, attrs=dict(cnd.attrs)))

        final_out = sink.outputs[0]
        fused = Node(
            id=cluster_nodes[0].id,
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
            stream=sink.stream,
            recompute_group=sink.recompute_group,
            stage=sink.stage,
        )
        final_out.producer = fused.id
        absorbed_ids.update(cluster_ids)
        fused_at_sink[sink.id] = fused

    result: list[Node] = []
    for nd in nodes:
        if nd.id in fused_at_sink:
            result.append(fused_at_sink[nd.id])
        elif nd.id not in absorbed_ids:
            result.append(nd)

    graph.nodes = result
    return graph
