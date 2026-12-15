"""Layer-by-layer streaming calibrator (bounded 1-layer BF16 peak) for WMSE & GPTQ quantization."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from modeltape.dist.spec import StreamId
from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.runtime.tensor import GpuTensor
from modeltape.weights.quant.staging import _QUANT_DTYPES

if TYPE_CHECKING:
    from modeltape.runtime.model import Model
    from modeltape.weights.loader import WeightLoader


@dataclass
class _CalibStage:
    nodes: list[Node]
    required_params: set[str]
    live_in_ids: list[int]
    live_out_ids: list[int]


def _normalize_calib_batches(model: Model, calib: Any) -> tuple[list[dict[str, Any]], str]:
    """Normalize user `calib` into list of model input feed dicts + exact SHA-256 fingerprint."""
    import numpy as np  # type: ignore

    in_specs = {iv.name: iv for iv in model.graph.inputs}
    batches: list[dict[str, Any]] = []

    if isinstance(calib, dict):
        first_v = next(iter(calib.values()))
        arr0 = np.asarray(first_v)
        first_name = next(iter(calib.keys()))
        exp_ndim = len(in_specs[first_name].shape) if first_name in in_specs else arr0.ndim
        if arr0.ndim == exp_ndim + 1:
            n_b = int(arr0.shape[0])
            for i in range(n_b):
                batches.append({k: np.asarray(v)[i] for k, v in calib.items()})
        else:
            batches.append({k: np.asarray(v) for k, v in calib.items()})
    elif isinstance(calib, (list, tuple)) and calib and isinstance(calib[0], dict):
        for item in calib:
            batches.append({k: np.asarray(v) for k, v in item.items()})
    else:
        arr = np.asarray(calib, dtype=np.int32)
        if arr.ndim == 1:
            arr = arr[None, :]
        if arr.ndim != 2:
            raise ValueError(f"calib tokens array must be 1D [T] or 2D [N_cal, T], got shape {arr.shape}")
        tok_key = "tokens" if "tokens" in in_specs else model.graph.inputs[0].name
        for i in range(arr.shape[0]):
            row = np.ascontiguousarray(arr[i], dtype=np.int32)
            feed: dict[str, Any] = {tok_key: row}
            if "pos" in in_specs and "pos" not in feed:
                feed["pos"] = np.arange(row.shape[0], dtype=np.int32)
            if "targets" in in_specs and "targets" not in feed:
                feed["targets"] = np.zeros_like(row)
            batches.append(feed)

    h = hashlib.sha256()
    norm_batches: list[dict[str, Any]] = []
    for b in batches:
        nb: dict[str, Any] = {}
        for iv in model.graph.inputs:
            if iv.name in b:
                a = np.ascontiguousarray(b[iv.name])
            elif iv.name == "pos":
                a = np.arange(iv.shape[0], dtype=np.int32)
            elif iv.name == "targets":
                a = np.zeros(iv.shape, dtype=np.int32)
            else:
                raise KeyError(f"Calibration batch missing required model input {iv.name!r}")
            if tuple(a.shape) != iv.shape:
                raise ValueError(f"Calibration input {iv.name!r} shape {a.shape} != model input shape {iv.shape}")
            nb[iv.name] = a
            h.update(iv.name.encode("utf-8"))
            h.update(str(a.shape).encode("ascii"))
            h.update(a.tobytes())
        norm_batches.append(nb)

    return norm_batches, h.hexdigest()


def _partition_forward_stages(model: Model) -> list[_CalibStage]:
    """Partition forward IR nodes into sequential stages by `@recompute` group, merging shared-param loops."""
    assert model.executor is not None
    fwd_nodes = list(model.executor._fwd_nodes)
    if not fwd_nodes:
        return []

    raw_groups: list[list[Node]] = []
    cur_tag: object = object()
    for nd in fwd_nodes:
        tag = nd.recompute_group
        if tag != cur_tag or not raw_groups:
            raw_groups.append([nd])
            cur_tag = tag
        else:
            raw_groups[-1].append(nd)

    param_first_grp: dict[str, int] = {}
    merge_to: list[int] = list(range(len(raw_groups)))

    def _find(i: int) -> int:
        while merge_to[i] != i:
            merge_to[i] = merge_to[merge_to[i]]
            i = merge_to[i]
        return i

    for gi, nodes in enumerate(raw_groups):
        for nd in nodes:
            for iv in nd.inputs:
                if iv.is_param and iv.param_name is not None:
                    prev = param_first_grp.get(iv.param_name)
                    if prev is None:
                        param_first_grp[iv.param_name] = gi
                    else:
                        r_prev = _find(prev)
                        for m in range(r_prev + 1, gi + 1):
                            merge_to[_find(m)] = r_prev

    merged: list[list[Node]] = []
    cur_root = -1
    for gi, nodes in enumerate(raw_groups):
        r = _find(gi)
        if r != cur_root:
            merged.append(list(nodes))
            cur_root = r
        else:
            merged[-1].extend(nodes)

    input_ids = {iv.id for iv in model.graph.inputs}
    param_ids = {pv.id for pv in model.graph.param_values.values()}
    output_ids = {ov.id for ov in model.graph.outputs}

    produced_by: dict[int, int] = {}
    for si, nodes in enumerate(merged):
        for nd in nodes:
            for ov in nd.outputs:
                produced_by[ov.id] = si

    stages: list[_CalibStage] = []
    for si, nodes in enumerate(merged):
        req_params: set[str] = set()
        for nd in nodes:
            for iv in nd.inputs:
                if iv.is_param and iv.param_name is not None:
                    req_params.add(iv.param_name)
        live_in: list[int] = []
        seen_in: set[int] = set()
        for nd in nodes:
            for iv in nd.inputs:
                if iv.id in input_ids or iv.id in param_ids:
                    continue
                if produced_by.get(iv.id, -1) < si and iv.id not in seen_in:
                    seen_in.add(iv.id)
                    live_in.append(iv.id)
        live_out: list[int] = []
        seen_out: set[int] = set()
        later_uses: set[int] = set(output_ids)
        for sj in range(si + 1, len(merged)):
            for nd in merged[sj]:
                for iv in nd.inputs:
                    later_uses.add(iv.id)
        for nd in nodes:
            for ov in nd.outputs:
                if ov.id in later_uses and ov.id not in seen_out:
                    seen_out.add(ov.id)
                    live_out.append(ov.id)
        for vid in live_in:
            if vid in later_uses and vid not in seen_out:
                seen_out.add(vid)
                live_out.append(vid)
        stages.append(_CalibStage(nodes=nodes, required_params=req_params, live_in_ids=live_in, live_out_ids=live_out))
    return stages


class _CalibStreamer:
    """Streams calibration batches stage-by-stage (1 layer BF16 at a time) to compute WMSE/GPTQ stats."""

    def __init__(self, loader: WeightLoader, batches: list[dict[str, Any]]) -> None:
        self.loader = loader
        self.model = loader.model
        self.batches = batches
        self.stages = _partition_forward_stages(self.model)
        self.cursor = 0
        self.pending_quant: dict[str, str] = {}
        self.boundary_acts: list[dict[int, GpuTensor]] = [{} for _ in batches]

    def register_deferred_quant(self, pname: str, target_dtype: str) -> None:
        self.pending_quant[pname] = target_dtype

    def try_advance(self) -> None:
        while self.cursor < len(self.stages):
            st = self.stages[self.cursor]
            if not all(self.loader._is_param_complete(p) for p in st.required_params):
                break
            self._run_stage(st)
            self.cursor += 1

    def flush_remaining(self) -> None:
        self.try_advance()
        for pname, tdt in list(self.pending_quant.items()):
            self.loader._finalize_deferred_param(pname, tdt, col_w_gpu=None, gram_gpu=None, keep_bf16_shadow=False)
            self.pending_quant.pop(pname, None)
        self.close()

    def _run_stage(self, st: _CalibStage) -> None:
        assert self.model.executor is not None and self.loader._stream is not None
        from modeltape.ops.dispatch import launch_node

        ex = self.model.executor
        drv = ex.drv
        stream = ex.streams[StreamId.COMPUTE]
        kernels = self.loader._get_kernels()
        qmode = self.loader.quant_mode

        ex.init_unallocated_buffers()
        ex.refresh_param_views()

        stage_pending = {p: self.pending_quant[p] for p in st.required_params if p in self.pending_quant}
        col_stats: dict[str, GpuTensor] = {}
        gram_stats: dict[str, GpuTensor] = {}
        stat_counts: dict[str, int] = {}

        def _exec_stage_for_batch(b_idx: int, collect_stats: bool) -> None:
            ex._load_inputs(self.batches[b_idx])
            for vid in st.live_in_ids:
                saved = self.boundary_acts[b_idx].get(vid)
                if saved is not None:
                    dst_v = ex.val_tensors[vid]
                    drv.memcpy_d2d_async(dst_v.ptr, saved.ptr, dst_v.nbytes, stream)

            for nd in st.nodes:
                if collect_stats and stage_pending:
                    if nd.op == OpKind.GEMM and len(nd.inputs) >= 2 and nd.inputs[1].param_name in stage_pending:
                        pname = nd.inputs[1].param_name
                        assert pname is not None
                        x_t = ex.val_tensors[nd.inputs[0].id]
                        rows = numel(x_t.shape[:-1])
                        K = x_t.shape[-1]
                        if qmode == "gptq" and stage_pending[pname] == "fp4" and (K % 16 == 0):
                            H_t = gram_stats.get(pname)
                            if H_t is None:
                                H_t = GpuTensor.alloc((K, K), "f32", name=f"cal_H_{pname}", zero=True)
                                gram_stats[pname] = H_t
                            kernels.accum_gram_bf16(x_t.ptr, H_t.ptr, rows, K, 2.0 / max(1, rows * len(self.batches)), stream)
                        else:
                            d_t = col_stats.get(pname)
                            if d_t is None:
                                d_t = GpuTensor.alloc((K,), "f32", name=f"cal_d_{pname}", zero=True)
                                col_stats[pname] = d_t
                            kernels.accum_col_sq_bf16(x_t.ptr, 0, d_t.ptr, rows, K, 1.0 / max(1, rows * len(self.batches)), stream)
                        stat_counts[pname] = stat_counts.get(pname, 0) + rows
                    elif nd.op == OpKind.MOE and len(nd.inputs) >= 5:
                        x_t = ex.val_tensors[nd.inputs[0].id]
                        rows = numel(x_t.shape[:-1])
                        D = x_t.shape[-1]
                        for inp_idx in (2, 3):
                            pn = nd.inputs[inp_idx].param_name
                            if pn in stage_pending:
                                d_t = col_stats.get(pn)
                                if d_t is None:
                                    d_t = GpuTensor.alloc((D,), "f32", name=f"cal_d_{pn}", zero=True)
                                    col_stats[pn] = d_t
                                kernels.accum_col_sq_bf16(x_t.ptr, 0, d_t.ptr, rows, D, 1.0 / max(1, rows * len(self.batches)), stream)
                                stat_counts[pn] = stat_counts.get(pn, 0) + rows

                launch_node(ex.ctx, nd, ex._node_ins[nd.id], ex._node_outs[nd.id], stream)
            drv.stream_sync(stream)

        if stage_pending:
            for b_idx in range(len(self.batches)):
                _exec_stage_for_batch(b_idx, collect_stats=True)
            need_pass2 = (self.cursor + 1) < len(self.stages)
            for pname, tdt in stage_pending.items():
                self.loader._finalize_deferred_param(
                    pname, tdt,
                    col_w_gpu=col_stats.get(pname),
                    gram_gpu=gram_stats.get(pname),
                    keep_bf16_shadow=need_pass2,
                )
                self.pending_quant.pop(pname, None)
            for t in col_stats.values():
                t.free()
            for t in gram_stats.values():
                t.free()
            col_stats.clear()
            gram_stats.clear()
            ex.refresh_param_views()

        has_next = (self.cursor + 1) < len(self.stages)
        if has_next:
            new_boundaries: list[dict[int, GpuTensor]] = []
            for b_idx in range(len(self.batches)):
                _exec_stage_for_batch(b_idx, collect_stats=False)
                snap: dict[int, GpuTensor] = {}
                for vid in st.live_out_ids:
                    src_v = ex.val_tensors[vid]
                    buf = GpuTensor.alloc(src_v.shape, src_v.dtype, name=f"cal_act_{b_idx}_{vid}")
                    drv.memcpy_d2d_async(buf.ptr, src_v.ptr, src_v.nbytes, stream)
                    snap[vid] = buf
                drv.stream_sync(stream)
                new_boundaries.append(snap)
            for old_snap in self.boundary_acts:
                for buf in old_snap.values():
                    buf.free()
            self.boundary_acts = new_boundaries

        for pname in stage_pending:
            t = ex.params[pname]
            if t.master_dtype in _QUANT_DTYPES and t.q_data is not None and t.owns_memory and t.ptr:
                drv.free(t.ptr)
                t.ptr = t.q_data.ptr
                t.dtype = t.master_dtype
                t.owns_memory = False
        ex.init_unallocated_buffers()
        ex.refresh_param_views()
        self.loader.stats["calib_stages_run"] += 1

    def close(self) -> None:
        for snap in self.boundary_acts:
            for buf in snap.values():
                buf.free()
            snap.clear()
