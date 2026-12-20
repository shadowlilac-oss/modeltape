"""Top-level L2 token-chunking planner coordinating region discovery, chunk selection, and discard schedules."""

from __future__ import annotations

from modeltape.ir.graph import IRGraph, Node, nbytes
from modeltape.ir.passes.l2_token_chunk.analysis import (
    _GEMM_OPS,
    CHUNK_DISCARD_MIN_BYTES,
    L2_PERSIST_WEIGHT_CAP_BYTES,
    L2ChunkRegion,
    _cdiv,
    _is_node_chunkable,
    _node_token_dim,
)
from modeltape.ir.passes.l2_token_chunk.cost import _choose_chunk_size, _node_weights
from modeltape.ir.passes.l2_token_chunk.rewrite import (
    annotate_region_and_unify_tm,
    classify_span_values,
    collect_alias_and_qslot_info,
    plan_global_l2_discards,
    trim_span_boundaries,
)


def _try_emit_region(
    nodes: list[Node],
    s_idx: int,
    e_idx: int,
    T: int,
    is_bwd: bool,
    regions: list[L2ChunkRegion],
    node_qslot_ivs: list[list[list[int]]],
    alias_root: dict[int, int],
    dead_output_ids: set[int],
    protected_ids: set[int],
    param_ids: set[int],
    param_grad_ids: set[int],
    cons: dict[int, list[Node]],
) -> bool:
    """Validate, cost-evaluate, and emit one L2ChunkRegion for `[s_idx, e_idx]` if profitable."""
    s_idx, e_idx = trim_span_boundaries(nodes, s_idx, e_idx, node_qslot_ivs, alias_root, protected_ids)
    if e_idx - s_idx + 1 < 2:
        return False

    sub_nodes = nodes[s_idx : e_idx + 1]
    internal_vals, reuse_vals, boundary_vals = classify_span_values(
        sub_nodes, T, alias_root, dead_output_ids, protected_ids, param_ids, param_grad_ids, cons
    )
    if not internal_vals and not reuse_vals:
        return False

    w_map: dict[int, int] = {}
    for nd in sub_nodes:
        for wid, wb in _node_weights(nd, param_ids):
            w_map[wid] = max(w_map.get(wid, 0), wb)
    w_bytes_total = sum(w_map.values())

    choice = _choose_chunk_size(sub_nodes, internal_vals, reuse_vals, boundary_vals, alias_root, T, w_bytes_total)
    if choice is None:
        return False
    T_chunk, peak_chunk_bytes, est_saved, est_w_extra = choice
    n_chunks = _cdiv(T, T_chunk)

    last_use_step: dict[int, int] = {}
    for loc_step, nd in enumerate(sub_nodes):
        for iv in nd.inputs:
            r = alias_root.get(iv.id, iv.id)
            if r in internal_vals:
                last_use_step[r] = loc_step
    discard_map: dict[int, list[int]] = {}
    for vid, v in internal_vals.items():
        lu = last_use_step.get(vid)
        if lu is None:
            continue
        chunk_sh = (T_chunk, *v.shape[1:])
        if nbytes(chunk_sh, v.dtype) >= CHUNK_DISCARD_MIN_BYTES:
            discard_map.setdefault(sub_nodes[lu].id, []).append(vid)

    pinned: list[int] = []
    pin_used = 0
    for wid, wb in sorted(w_map.items(), key=lambda kv: -kv[1]):
        if wb > 0 and pin_used + wb <= L2_PERSIST_WEIGHT_CAP_BYTES:
            pinned.append(wid)
            pin_used += wb

    reg_id = len(regions)
    full_trans_bytes = sum(nbytes(v.shape, v.dtype) for v in internal_vals.values()) + sum(
        nbytes(v.shape, v.dtype) for v in reuse_vals.values()
    )
    region = L2ChunkRegion(
        region_id=reg_id,
        start_idx=s_idx,
        end_idx=e_idx,
        is_backward=is_bwd,
        T=T,
        T_chunk=T_chunk,
        n_chunks=n_chunks,
        internal_val_ids=frozenset(internal_vals.keys()),
        discard_after_node={nid: tuple(vids) for nid, vids in discard_map.items()},
        pinned_weight_ids=tuple(pinned),
        full_transient_bytes=full_trans_bytes,
        peak_chunk_bytes=peak_chunk_bytes,
        est_dram_saved_bytes=est_saved,
        est_weight_extra_bytes=est_w_extra,
    )
    regions.append(region)
    annotate_region_and_unify_tm(sub_nodes, reg_id, T, T_chunk)
    return True


def plan_l2_token_chunking(graph: IRGraph) -> IRGraph:
    """Partition eligible token-independent subgraphs into L2-resident chunks & plan CCTL.E.RML2 discards."""
    nodes = graph.nodes
    graph.l2_regions = []
    graph.l2_discards = {}
    if not nodes:
        return graph

    param_ids = {v.id for v in graph.param_values.values()}
    persistent_ids = param_ids | {v.id for v in graph.inputs}
    param_grad_ids = {v.id for v in graph.param_grads.values()}
    protected_ids = (
        persistent_ids
        | {v.id for v in graph.outputs}
        | param_grad_ids
        | {v.id for v in graph.input_grads.values()}
    )
    waited_ids = {wid for nd in nodes for wid in nd.wait_nodes}
    cons = graph.value_consumers()

    alias_root, inplace_roots, dead_output_ids, node_qslot_ivs = collect_alias_and_qslot_info(nodes)

    # 1. Discover maximal contiguous runs of chunkable nodes sharing (T, is_backward, stream, stage, recompute_group).
    #    If a maximal run contains GEMMs that don't satisfy the strict GB10 GEMM-chunking roofline (e.g. BWD_GEMM
    #    or weights > 16 MB or wave-efficiency drop), split the run at those GEMM boundaries so surrounding
    #    pure elementwise/norm/residual chains STILL execute L2-resident at 2,227 GB/s!
    n_nodes = len(nodes)
    regions: list[L2ChunkRegion] = []

    i = 0
    while i < n_nodes:
        nd0 = nodes[i]
        T = _node_token_dim(nd0, param_ids)
        if T is None or not _is_node_chunkable(nd0, T, param_ids, param_grad_ids, waited_ids):
            i += 1
            continue

        j = i + 1
        while j < n_nodes:
            ndj = nodes[j]
            if (
                ndj.is_backward != nd0.is_backward
                or ndj.stream != nd0.stream
                or ndj.stage != nd0.stage
                or ndj.recompute_group != nd0.recompute_group
            ):
                break
            Tj = _node_token_dim(ndj, param_ids)
            if Tj != T or not _is_node_chunkable(ndj, T, param_ids, param_grad_ids, waited_ids):
                break
            j += 1

        s_idx, e_idx = i, j - 1
        i = j

        emitted = _try_emit_region(
            nodes, s_idx, e_idx, T, nd0.is_backward, regions,
            node_qslot_ivs, alias_root, dead_output_ids, protected_ids, param_ids, param_grad_ids, cons,
        )
        if not emitted and any(nodes[k].op in _GEMM_OPS for k in range(s_idx, e_idx + 1)):
            # If whole span didn't qualify (e.g. had heavy GEMM or BWD_GEMM), split around GEMM barriers
            # so every pure elementwise/norm/residual sub-span still executes L2-resident!
            sub_s = s_idx
            for k in range(s_idx, e_idx + 2):
                if k > e_idx or nodes[k].op in _GEMM_OPS:
                    if k - 1 > sub_s:
                        _try_emit_region(
                            nodes, sub_s, k - 1, T, nd0.is_backward, regions,
                            node_qslot_ivs, alias_root, dead_output_ids, protected_ids, param_ids, param_grad_ids, cons,
                        )
                    sub_s = k + 1

    graph.l2_regions = regions
    graph.l2_discards = plan_global_l2_discards(
        nodes, regions, alias_root, inplace_roots, dead_output_ids, protected_ids
    )
    return graph
