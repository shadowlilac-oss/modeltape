"""Static liveness analysis & contiguous 256B-aligned GPU memory arena planner."""

from __future__ import annotations

from dataclasses import dataclass

from modeltape.ir.graph import IRGraph, Value, nbytes, numel
from modeltape.ir.ops import VIEW_OPS, OpKind

ALIGN_BYTES = 256


def _align(x: int) -> int:
    return (x + ALIGN_BYTES - 1) & ~(ALIGN_BYTES - 1)


@dataclass(frozen=True)
class BufferSlot:
    val_id: int
    name: str
    offset: int
    size_bytes: int
    birth: int
    death: int
    alias_of: int | None = None


@dataclass(frozen=True)
class MemoryPlan:
    slots: dict[int, BufferSlot]
    arena_bytes: int
    naive_activation_bytes: int
    param_bytes: int
    param_grad_bytes: int
    chunk_shapes: dict[int, tuple[int, ...]] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.chunk_shapes is None:
            object.__setattr__(self, "chunk_shapes", {})

    @property
    def reuse_ratio(self) -> float:
        return self.naive_activation_bytes / max(1, self.arena_bytes)

    def summary(self) -> str:
        mb = 1024 ** 2
        return (
            f"MemoryPlan: params={self.param_bytes/mb:.1f} MB | "
            f"param_grads={self.param_grad_bytes/mb:.1f} MB | "
            f"arena={self.arena_bytes/mb:.1f} MB "
            f"(vs {self.naive_activation_bytes/mb:.1f} MB naive = {self.reuse_ratio:.2f}x reuse)"
        )


def plan_memory(graph: IRGraph) -> MemoryPlan:
    """Compute exact static offsets inside one contiguous GPU arena for all intermediate buffers."""
    n_nodes = len(graph.nodes)
    # 1. Track zero-copy VIEW aliasing & compiler-verified in-place accumulator aliasing back to root Value
    alias_root: dict[int, int] = {}
    inplace_roots: set[int] = set()
    for nd in graph.nodes:
        if nd.op in VIEW_OPS and nd.inputs and nd.outputs:
            src_id = nd.inputs[0].id
            alias_root[nd.outputs[0].id] = alias_root.get(src_id, src_id)
        for out_idx, in_idx in nd.attrs.get("_inplace_aliases", ()):
            src_id = nd.inputs[in_idx].id
            r_in = alias_root.get(src_id, src_id)
            alias_root[nd.outputs[out_idx].id] = r_in
            inplace_roots.add(r_in)

    def root_of(vid: int) -> int:
        return alias_root.get(vid, vid)

    # Identify non-aliased large vocab gradient buffers safe for sparse previous-row zeroing (avoids full [V, D] memset!)
    sparse_zero_ids: set[int] = set()
    for nd in graph.nodes:
        if nd.op == OpKind.BWD_EMBED and len(nd.outputs) == 1:
            n_dy = int(nd.attrs.get("n_out_grads", 1))
            if len(nd.inputs) > n_dy + 1:
                tok_v, w_v = nd.inputs[n_dy], nd.inputs[n_dy + 1]
                dw_v = nd.outputs[0]
                T_em = numel(tok_v.shape)
                V_em = w_v.shape[0] if w_v.shape else 0
                if (
                    dw_v.dtype == "bf16"
                    and T_em > 0
                    and T_em * 2 < V_em
                    and dw_v.id not in alias_root
                    and dw_v.id not in inplace_roots
                ):
                    nd.attrs["_sparse_zero_dw"] = True
                    sparse_zero_ids.add(dw_v.id)
        elif nd.op == OpKind.BWD_PLE:
            n_dy = int(nd.attrs.get("n_out_grads", 1))
            diff_indices = [int(k) for k in nd.attrs.get("diff_indices", ())]
            if 2 in diff_indices and len(nd.inputs) > n_dy + 2:
                dw_idx = diff_indices.index(2)
                if dw_idx < len(nd.outputs):
                    tok_v, w_ple_v = nd.inputs[n_dy + 1], nd.inputs[n_dy + 2]
                    dw_v = nd.outputs[dw_idx]
                    T_pl = numel(tok_v.shape)
                    V_pl = w_ple_v.shape[0] if w_ple_v.shape else 0
                    if (
                        dw_v.dtype == "bf16"
                        and T_pl > 0
                        and T_pl * 2 < V_pl
                        and dw_v.id not in alias_root
                        and dw_v.id not in inplace_roots
                    ):
                        nd.attrs["_sparse_zero_dw"] = True
                        sparse_zero_ids.add(dw_v.id)
        elif nd.op in (OpKind.BWD_HIRE_CE, OpKind.BWD_CE):
            n_dy = int(nd.attrs.get("n_out_grads", 1))
            diff_indices = [int(k) for k in nd.attrs.get("diff_indices", ())]
            if 1 in diff_indices and len(nd.inputs) > n_dy + 1:
                dw_idx = diff_indices.index(1)
                if dw_idx < len(nd.outputs):
                    from modeltape.ops.loss_ce.hire import hire_plan

                    x_v, w_v = nd.inputs[n_dy], nd.inputs[n_dy + 1]
                    dw_v = nd.outputs[dw_idx]
                    T_ce = numel(x_v.shape[:-1])
                    D_ce = x_v.shape[-1]
                    V_ce = w_v.shape[0]
                    hp = hire_plan(T_ce, D_ce, V_ce, nd.op, nd.attrs)
                    # Allow sparse zeroing even when a companion BWD_EMBED folds in-place into dw_v
                    # (as long as ALL in-place writers to dw_v are tracked companions!)
                    companions = list(nd.attrs.get("_embed_accum_companions", ()))
                    comp_ids = {int(cid) for cid, _ in companions}
                    all_writers_known = (dw_v.id not in inplace_roots) or (
                        bool(comp_ids)
                        and all(
                            (n2.id in comp_ids)
                            for n2 in graph.nodes
                            for _, in_i in n2.attrs.get("_inplace_aliases", ())
                            if root_of(n2.inputs[in_i].id) == dw_v.id
                        )
                    )
                    if (
                        hp is not None
                        and dw_v.dtype == "bf16"
                        and (hp["n_sup"] * hp["u_fixed"] * 2) < V_ce
                        and dw_v.id not in alias_root
                        and all_writers_known
                    ):
                        nd.attrs["_sparse_zero_dw"] = True
                        if companions:
                            nd.attrs["_sparse_zero_embed_companions"] = companions
                        sparse_zero_ids.add(dw_v.id)

    # 2. Compute [birth, death] intervals on root Values
    vals_by_id: dict[int, Value] = {}
    birth: dict[int, int] = {}
    death: dict[int, int] = {}

    for iv in graph.inputs:
        vals_by_id[iv.id] = iv
    for pv in graph.param_values.values():
        vals_by_id[pv.id] = pv

    persistent_ids: set[int] = {iv.id for iv in graph.inputs} | {pv.id for pv in graph.param_values.values()}
    output_roots: set[int] = {root_of(o.id) for o in graph.outputs} | {
        root_of(g.id) for g in graph.param_grads.values()
    } | {root_of(g.id) for g in graph.input_grads.values()}

    dead_output_ids: set[int] = set()
    for nd in graph.nodes:
        for oi in nd.attrs.get("_dead_outputs", ()):
            if 0 <= int(oi) < len(nd.outputs):
                dead_output_ids.add(nd.outputs[int(oi)].id)

    for step, nd in enumerate(graph.nodes):
        for iv in nd.inputs:
            if iv.id in dead_output_ids:
                continue
            r = root_of(iv.id)
            if r not in persistent_ids:
                death[r] = max(death.get(r, step), step)
        for ov in nd.outputs:
            vals_by_id[ov.id] = ov
            if ov.id in dead_output_ids:
                continue
            if ov.id in alias_root:
                r = root_of(ov.id)
                if r not in persistent_ids:
                    death[r] = max(death.get(r, step), step)
            else:
                birth[ov.id] = step
                death[ov.id] = max(death.get(ov.id, step), step)

    for r in output_roots:
        if r in birth:
            death[r] = n_nodes  # live until end of step

    for vid in sparse_zero_ids:
        if vid in birth:
            birth[vid] = 0
            death[vid] = n_nodes

    # Extend liveness of any boundary-crossing buffer across the entire enclosing L2ChunkRegion loop:
    # because chunks c=0..n_chunks-1 iterate over [reg.start_idx, reg.end_idx], full-[T] inputs/outputs
    # live across ALL chunks and must NEVER alias chunk-internal transients or later outputs in the loop!
    for reg in getattr(graph, "l2_regions", ()):
        s_i, e_i = int(reg.start_idx), int(reg.end_idx)
        int_ids = reg.internal_val_ids
        for vid in list(birth.keys()):
            if vid in int_ids:
                continue
            if birth[vid] <= e_i and death[vid] >= s_i:
                if birth[vid] > s_i:
                    birth[vid] = s_i
                if death[vid] < e_i:
                    death[vid] = e_i

    # 3. Greedy best-fit offset assignment sorted by size descending (classic optimal static arena packing)
    #    Region-internal transient buffers in L2ChunkRegions are shrunk from [T, ...] to [T_chunk, ...]
    #    so they stay 100% resident in GB10's 24 MB L2 cache across all chunks!
    chunk_t_override: dict[int, int] = {}
    for reg in getattr(graph, "l2_regions", ()):
        for vid in reg.internal_val_ids:
            chunk_t_override[vid] = int(reg.T_chunk)

    chunk_shapes: dict[int, tuple[int, ...]] = {}
    live_ids = [vid for vid in birth if vid not in persistent_ids]
    sizes: dict[int, int] = {}
    for vid in live_ids:
        v = vals_by_id[vid]
        if vid in chunk_t_override and len(v.shape) >= 2:
            sh = (chunk_t_override[vid], *v.shape[1:])
            chunk_shapes[vid] = sh
        else:
            sh = v.shape
        sizes[vid] = _align(max(ALIGN_BYTES, nbytes(sh, v.dtype)))
    naive_bytes = sum(sizes.values())

    placed: list[tuple[int, int, int, int]] = []  # (offset, size, birth, death)
    slots: dict[int, BufferSlot] = {}
    arena_high = 0

    for vid in sorted(live_ids, key=lambda x: (-sizes[x], birth[x])):
        sz = sizes[vid]
        b, d = birth[vid], death[vid]
        # Collect occupied [off, off+sz) intervals that overlap in time with [b, d]
        busy = sorted(
            (poff, poff + psz)
            for poff, psz, pb, pd in placed
            if not (pd < b or d < pb)
        )
        # Find lowest gap >= sz
        chosen = 0
        for lo, hi in busy:
            if chosen + sz <= lo:
                break
            if hi > chosen:
                chosen = _align(hi)
        placed.append((chosen, sz, b, d))
        arena_high = max(arena_high, chosen + sz)
        slots[vid] = BufferSlot(vid, vals_by_id[vid].name, chosen, sz, b, d, alias_of=None)

    # Record alias slots pointing directly to root offset (0 extra bytes!)
    for vid, root_id in alias_root.items():
        if root_id in slots:
            rs = slots[root_id]
            slots[vid] = BufferSlot(vid, vals_by_id[vid].name, rs.offset, 0, rs.birth, rs.death, alias_of=root_id)
            if root_id in chunk_t_override and len(vals_by_id[vid].shape) >= 2:
                chunk_shapes[vid] = (chunk_t_override[root_id], *vals_by_id[vid].shape[1:])

    param_bytes = sum(_align(nbytes(p.local_shape, p.dtype)) for p in graph.params.values())
    param_grad_bytes = sum(
        _align(nbytes(g.shape, g.dtype)) for g in graph.param_grads.values()
    )

    return MemoryPlan(
        slots=slots,
        arena_bytes=arena_high,
        naive_activation_bytes=naive_bytes,
        param_bytes=param_bytes,
        param_grad_bytes=param_grad_bytes,
        chunk_shapes=chunk_shapes,
    )
