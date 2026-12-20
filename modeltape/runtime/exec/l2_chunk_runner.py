"""L2-resident token-chunked region execution, weight-pinning window resolution, and chunk tensor slicing."""

from __future__ import annotations

import ctypes
from typing import Any

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops.dispatch import launch_node
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.tensor import GpuTensor


def resolve_pinned_weight_range(
    val_tensors: dict[int, GpuTensor], wid: int, is_bwd: bool
) -> tuple[int, int]:
    t = val_tensors.get(wid)
    if t is None:
        return (0, 0)
    wc = t._wcache
    if wc:
        for mkey in (5, 0, 2):
            entry = wc.get(mkey)
            if entry is not None:
                qt = entry.col_q if is_bwd else entry.row_q
                if qt is not None and qt.ptr:
                    return (qt.ptr, qt.nbytes)
    return (t.ptr, t.nbytes)


def node_pinned_window(
    drv: CudaDriver, nd: Node, pinned_ranges: dict[int, tuple[int, int]]
) -> tuple[int, int, float] | None:
    if not pinned_ranges or drv.max_access_policy_window_bytes <= 0:
        return None
    wid: int | None = None
    if nd.op == OpKind.GEMM and len(nd.inputs) >= 2:
        wid = nd.inputs[1].id
    elif nd.op == OpKind.GEMM_HORIZ:
        for wv in nd.inputs[1:]:
            if wv.id in pinned_ranges:
                wid = wv.id
                break
    elif nd.op == OpKind.BWD_GEMM and len(nd.inputs) >= 3:
        wid = nd.inputs[2].id
    elif nd.op == OpKind.BWD_GEMM_HORIZ:
        G = int(nd.attrs.get("_horiz_g", 0))
        for wv in nd.inputs[1 + G : 1 + 2 * G]:
            if wv.id in pinned_ranges:
                wid = wv.id
                break
    if wid is None or wid not in pinned_ranges:
        return None
    ptr, nb = pinned_ranges[wid]
    if ptr and 0 < nb <= drv.max_access_policy_window_bytes:
        return (ptr, nb, 1.0)
    return None


def slice_tensor_chunk(
    chunk_internal_ids: set[int],
    t: GpuTensor,
    vid: int,
    should_slice: bool,
    row0: int,
    cur_rows: int,
) -> GpuTensor:
    if not should_slice:
        return t
    if vid in chunk_internal_ids:
        if int(t.shape[0]) == cur_rows:
            return t
        return GpuTensor(
            ptr=t.ptr, shape=(cur_rows, *t.shape[1:]), dtype=t.dtype, owns_memory=False, name=t.name
        )
    row_elems = t.numel // max(1, int(t.shape[0]))
    elem_b = max(1, t.nbytes // max(1, t.numel))
    return GpuTensor(
        ptr=(t.ptr + row0 * row_elems * elem_b) if t.ptr else 0,
        shape=(cur_rows, *t.shape[1:]),
        dtype=t.dtype,
        owns_memory=False,
        name=t.name,
    )


def slice_io_for_chunk(
    nd: Node,
    raw_ins: list[GpuTensor],
    raw_outs: list[GpuTensor],
    param_val_ids: set[int],
    param_grad_val_ids: set[int],
    chunk_internal_ids: set[int],
    row0: int,
    cur_rows: int,
    T: int,
) -> tuple[list[GpuTensor], list[GpuTensor]]:
    op = nd.op
    c_ins: list[GpuTensor] = []
    c_outs: list[GpuTensor] = []

    if op == OpKind.GEMM:
        for k, (v, t) in enumerate(zip(nd.inputs, raw_ins)):
            s_in = (k == 0) or (
                k >= 2
                and (v.id not in param_val_ids)
                and len(t.shape) >= 2
                and (v.id in chunk_internal_ids or int(t.shape[0]) == T)
            )
            c_ins.append(slice_tensor_chunk(chunk_internal_ids, t, v.id, s_in, row0, cur_rows))
        for v, t in zip(nd.outputs, raw_outs):
            c_outs.append(slice_tensor_chunk(chunk_internal_ids, t, v.id, True, row0, cur_rows))
        return c_ins, c_outs

    if op == OpKind.GEMM_HORIZ:
        for k, (v, t) in enumerate(zip(nd.inputs, raw_ins)):
            c_ins.append(slice_tensor_chunk(chunk_internal_ids, t, v.id, k == 0, row0, cur_rows))
        for v, t in zip(nd.outputs, raw_outs):
            c_outs.append(slice_tensor_chunk(chunk_internal_ids, t, v.id, True, row0, cur_rows))
        return c_ins, c_outs

    if op == OpKind.BWD_GEMM:
        dw_acc_in = nd.attrs.get("_dw_accum_in_idx")
        dw_acc_k = int(dw_acc_in) if dw_acc_in is not None else -1
        for k, (v, t) in enumerate(zip(nd.inputs, raw_ins)):
            c_ins.append(slice_tensor_chunk(chunk_internal_ids, t, v.id, (k != 2) and (k != dw_acc_k), row0, cur_rows))
        diff_indices = [int(d) for d in nd.attrs.get("diff_indices", ())]
        for k, (v, t) in enumerate(zip(nd.outputs, raw_outs)):
            s_out = (k < len(diff_indices)) and (diff_indices[k] == 0)
            c_outs.append(slice_tensor_chunk(chunk_internal_ids, t, v.id, s_out, row0, cur_rows))
        return c_ins, c_outs

    if op == OpKind.BWD_GEMM_HORIZ:
        G = int(nd.attrs.get("_horiz_g", 0))
        dw_acc_ins = set((nd.attrs.get("_dw_accum_in_map") or {}).values())
        for k, (v, t) in enumerate(zip(nd.inputs, raw_ins)):
            s_in = (k <= G) or (k >= 1 + 2 * G and k not in dw_acc_ins)
            c_ins.append(slice_tensor_chunk(chunk_internal_ids, t, v.id, s_in, row0, cur_rows))
        for k, (v, t) in enumerate(zip(nd.outputs, raw_outs)):
            c_outs.append(slice_tensor_chunk(chunk_internal_ids, t, v.id, k == 0, row0, cur_rows))
        return c_ins, c_outs

    for v, t in zip(nd.inputs, raw_ins):
        s_in = (
            (v.id not in param_val_ids)
            and (v.id not in param_grad_val_ids)
            and len(t.shape) >= 2
            and (v.id in chunk_internal_ids or int(t.shape[0]) == T)
        )
        c_ins.append(slice_tensor_chunk(chunk_internal_ids, t, v.id, s_in, row0, cur_rows))
    for v, t in zip(nd.outputs, raw_outs):
        s_out = (
            (v.id not in param_val_ids)
            and (v.id not in param_grad_val_ids)
            and len(t.shape) >= 2
            and (v.id in chunk_internal_ids or int(t.shape[0]) == T)
        )
        c_outs.append(slice_tensor_chunk(chunk_internal_ids, t, v.id, s_out, row0, cur_rows))
    return c_ins, c_outs


def run_l2_region(
    executor: Any, reg: Any, sub_nodes: list[Node], cur_stream: ctypes.c_void_p, profiler: Any
) -> None:
    """Execute one L2ChunkRegion in token slabs with persisting weight windows and L2 discards."""
    pinned_ranges: dict[int, tuple[int, int]] = {}
    for wid in reg.pinned_weight_ids:
        ptr, nb = resolve_pinned_weight_range(executor.val_tensors, wid, reg.is_backward)
        if ptr and nb >= 128:
            pinned_ranges[wid] = (ptr, nb)

    ctx = executor.ctx
    prev_state = (
        ctx.chunk_row_offset,
        ctx.chunk_idx,
        ctx.chunk_count,
        ctx.chunk_total_tokens,
        ctx.active_l2_window,
    )
    try:
        ctx.chunk_count = reg.n_chunks
        ctx.chunk_total_tokens = reg.T
        for c in range(reg.n_chunks):
            row0 = c * reg.T_chunk
            cur_rows = min(reg.T_chunk, reg.T - row0)
            ctx.chunk_row_offset = row0
            ctx.chunk_idx = c
            for nd in sub_nodes:
                ctx.active_l2_window = node_pinned_window(executor.drv, nd, pinned_ranges) if pinned_ranges else None
                c_ins, c_outs = slice_io_for_chunk(
                    nd,
                    executor._node_ins[nd.id],
                    executor._node_outs[nd.id],
                    executor._param_val_ids,
                    executor._param_grad_val_ids,
                    executor._chunk_internal_ids,
                    row0,
                    cur_rows,
                    reg.T,
                )
                if profiler is not None:
                    profiler.before_node(nd, cur_stream)
                launch_node(ctx, nd, c_ins, c_outs, cur_stream)
                if profiler is not None:
                    profiler.after_node(nd, cur_stream)
                d_vids = reg.discard_after_node.get(nd.id)
                if d_vids:
                    for vid in d_vids:
                        t = executor.val_tensors[vid]
                        ctx.l2_discard(t.ptr, t.nbytes, cur_stream)
    finally:
        (
            ctx.chunk_row_offset,
            ctx.chunk_idx,
            ctx.chunk_count,
            ctx.chunk_total_tokens,
            ctx.active_l2_window,
        ) = prev_state
    for ptr, nb in pinned_ranges.values():
        ctx.l2_demote(ptr, nb, cur_stream)
