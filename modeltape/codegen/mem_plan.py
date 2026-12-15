"""Static liveness analysis & contiguous 256B-aligned GPU memory arena planner."""

from __future__ import annotations

from dataclasses import dataclass

from modeltape.ir.graph import IRGraph, Value, nbytes
from modeltape.ir.ops import VIEW_OPS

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
    for nd in graph.nodes:
        if nd.op in VIEW_OPS and nd.inputs and nd.outputs:
            src_id = nd.inputs[0].id
            alias_root[nd.outputs[0].id] = alias_root.get(src_id, src_id)
        for out_idx, in_idx in nd.attrs.get("_inplace_aliases", ()):
            src_id = nd.inputs[in_idx].id
            alias_root[nd.outputs[out_idx].id] = alias_root.get(src_id, src_id)

    def root_of(vid: int) -> int:
        return alias_root.get(vid, vid)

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

    # 3. Greedy best-fit offset assignment sorted by size descending (classic optimal static arena packing)
    live_ids = [vid for vid in birth if vid not in persistent_ids]
    sizes = {vid: _align(max(ALIGN_BYTES, nbytes(vals_by_id[vid].shape, vals_by_id[vid].dtype))) for vid in live_ids}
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
    )
