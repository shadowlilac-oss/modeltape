"""ProfileSession context manager (live cuEvent + CUPTI PM sampling + zero-GPU) & static exporter."""

from __future__ import annotations

import ctypes
import datetime as _dt
import re
import time
from pathlib import Path
from typing import Any, Iterator

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.profile.analysis.cost_model import (
    _infer_seq_len,
    analyze_graph_costs,
    infer_active_precision,
)
from modeltape.profile.analysis.hw_spec import GB10_GRACE_CORES
from modeltape.profile.analysis.kpis import compute_step_kpis
from modeltape.profile.analysis.scopes import infer_node_scopes
from modeltape.profile.cupti_pm import CuptiPmSampler
from modeltape.profile.export.payload import assemble_profile_payload, save_profile_json
from modeltape.profile.timer import _CudaEventTimer


def _build_step_spans(
    graph: Any,
    costs: dict[int, Any],
    node_timings_ms: dict[int, float] | dict[int, tuple[float, float]] | None,
    time_scale: float,
) -> tuple[dict[int, tuple[float, float]], str]:
    """Convert manual timings or analytical GB10 SM121A costs into per-node (start_ms, dur_ms) spans."""
    spans: dict[int, tuple[float, float]] = {}
    if node_timings_ms is not None:
        cursor = 0.0
        for nd in graph.nodes:
            val = node_timings_ms.get(nd.id)
            if val is None:
                s_ms, d_ms = cursor, 0.0
            elif isinstance(val, (tuple, list)):
                s_ms, d_ms = float(val[0]), float(val[1])
            else:
                s_ms, d_ms = cursor, float(val)
            spans[nd.id] = (s_ms, d_ms)
            cursor = max(cursor, s_ms + d_ms)
        return spans, "recorded"

    stream_cursors: dict[str, float] = {"COMPUTE": 0.0, "COMM": 0.0, "IO": 0.0}
    for nd in graph.nodes:
        d_ms = costs[nd.id].est_ms * float(time_scale)
        st_key = nd.stream.name
        if nd.op in (OpKind.ENGRAM, OpKind.BWD_ENGRAM) and str(nd.attrs.get("offload", "gpu")).lower() == "nvme":
            st_key = "IO"
        if st_key == "COMPUTE":
            s_ms = stream_cursors["COMPUTE"]
            stream_cursors["COMPUTE"] = s_ms + d_ms
        else:
            s_ms = max(stream_cursors[st_key], max(0.0, stream_cursors["COMPUTE"] - d_ms * 0.4))
            stream_cursors[st_key] = s_ms + d_ms
        spans[nd.id] = (s_ms, d_ms)
    return spans, "static_estimate"


def _extract_cu_seqlens_stats(cu_obj: Any, num_docs_hint: int | None = None) -> tuple[int | None, int | None]:
    """Extract (doc_len_sq_sum, inferred_num_docs) from a cu_seqlens GpuTensor / numpy array / sequence."""
    try:
        if hasattr(cu_obj, "to_numpy"):
            arr = cu_obj.to_numpy()
        elif hasattr(cu_obj, "tolist"):
            arr = cu_obj
        else:
            arr = list(cu_obj)
        vals = [int(x) for x in (arr.ravel().tolist() if hasattr(arr, "ravel") else arr)]
    except Exception:
        return None, None
    if len(vals) < 2:
        return None, None
    limit = min(len(vals) - 1, int(num_docs_hint)) if (num_docs_hint is not None and num_docs_hint > 0) else (len(vals) - 1)
    sq_sum = 0
    valid_docs = 0
    for i in range(limit):
        d = vals[i + 1] - vals[i]
        if d > 0:
            sq_sum += d * d
            valid_docs += 1
        elif vals[i + 1] == vals[i] and valid_docs > 0 and num_docs_hint is None:
            break
    if sq_sum <= 0:
        return None, None
    return sq_sum, (valid_docs if valid_docs > 0 else None)


class ProfileSession:
    """Zero-overhead profiler session attached via `with model.profile(logdir, ...) as prof:`.

    - On live CUDA hardware: captures exact per-node hardware `cuEvent` timestamps across
      `StreamId.COMPUTE`, `StreamId.COMM`, and `StreamId.IO` PLUS single-pass CUPTI PM Sampling
      hardware telemetry (L2 util/hit/BW, real C2C/DRAM BW, Tensor pipe, SM clock, TFU) ONLY
      on selected `steps`, leaving all other steps on the untouched CUDA Graph replay path.
    - Works seamlessly with `compile_only=True` models (no GPU needed) via `record_step(...)`
      or `model.export_graph_profile(logdir)`.
    """

    def __init__(
        self,
        model: Any,
        logdir: str | Path,
        *,
        steps: list[int] | tuple[int, ...] | set[int] | None = None,
        dataloader: Any = None,
        optimizer: Any = None,
        run_name: str | None = None,
        active_precision: str | None = None,
        auto_save: bool = True,
        enable_cupti: bool = True,
    ) -> None:
        self.model = model
        self.logdir = Path(logdir)
        self.target_steps: set[int] | None = set(int(s) for s in steps) if steps is not None else None
        self.dataloader = dataloader
        self.optimizer = optimizer
        self.active_precision_override = active_precision
        self.auto_save = bool(auto_save)
        self.enable_cupti = bool(enable_cupti)

        ts = _dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.run_name = re.sub(r"[^A-Za-z0-9._-]", "_", run_name or f"{model.graph.name}_{ts}")

        self._step_counter = 0
        self._recorded_steps: list[dict[str, Any]] = []
        self._mode: str = "static_estimate"

        self._scopes, self._looped_roots = infer_node_scopes(model.graph)
        cubins = model.cubins if hasattr(model, "cubins") else {}
        self._costs = analyze_graph_costs(model.graph, cubins)
        self._active_precision, self._peak_tflops = infer_active_precision(
            model.graph, self._costs, override=active_precision
        )
        self._seq_len = _infer_seq_len(model.graph)

        self._timer: _CudaEventTimer | None = None
        self._pm_sampler: CuptiPmSampler | None = None
        self._cur_step_active = False
        self._cur_step_wall_t0 = 0.0
        self._cur_node_events: list[tuple[int, ctypes.c_void_p, ctypes.c_void_p]] = []
        self._pending_dl_wait_ms: float = 0.0
        self._pending_batch_meta: dict[str, Any] = {}
        self._pending_opt_ms: float = 0.0
        self._last_saved_path: Path | None = None
        self._orig_opt_step: Any = None
        self._last_step_record: dict[str, Any] | None = None

    @property
    def has_recorded_steps(self) -> bool:
        return bool(self._recorded_steps)

    def attach_gpu(self) -> None:
        """Attach hardware cuEvent timer, optional CUPTI PM sampler, and hook onto `model.executor`."""
        ex = getattr(self.model, "executor", None)
        if ex is None:
            return
        if self._timer is None:
            self._timer = _CudaEventTimer(ex.drv)
            extra_chunk_ev = sum(
                (r.n_chunks - 1) * (r.end_idx - r.start_idx + 1) * 2
                for r in getattr(self.model.graph, "l2_regions", ())
            )
            self._timer.ensure_pool(len(self.model.graph.nodes) * 2 + extra_chunk_ev + 16)
        if self.enable_cupti and self._pm_sampler is None:
            dev_idx = int(getattr(ex.drv, "device_id", 0) or 0)
            sampler = CuptiPmSampler(device_index=dev_idx)
            sampler.attach()
            self._pm_sampler = sampler
        ex._profiler = self

    def detach_gpu(self) -> None:
        """Detach profiler hook from `model.executor` so subsequent steps run pure CUDA Graphs."""
        ex = getattr(self.model, "executor", None)
        if ex is not None and getattr(ex, "_profiler", None) is self:
            ex._profiler = None

    def close(self, *, save: bool | None = None, only_if_recorded: bool = False) -> Path | None:
        """Detach hooks, optionally export XProf JSON to `logdir`, and free CUDA / CUPTI resources."""
        self.detach_gpu()
        if self._orig_opt_step is not None and self.optimizer is not None:
            self.optimizer.step = self._orig_opt_step
            self._orig_opt_step = None
        saved: Path | None = None
        do_save = self.auto_save if save is None else bool(save)
        try:
            if do_save and (not only_if_recorded or self.has_recorded_steps):
                saved = self.save()
        finally:
            if self._pm_sampler is not None:
                self._pm_sampler.close()
                self._pm_sampler = None
            if self._timer is not None:
                self._timer.close()
                self._timer = None
        return saved

    def __enter__(self) -> ProfileSession:
        self.attach_gpu()
        if self.optimizer is not None and hasattr(self.optimizer, "step"):
            self._orig_opt_step = self.optimizer.step
            prof = self

            def _wrapped_opt_step(*args: Any, **kwargs: Any) -> Any:
                t0 = time.perf_counter()
                res = prof._orig_opt_step(*args, **kwargs)
                prof.record_optimizer_step((time.perf_counter() - t0) * 1000.0)
                return res

            self.optimizer.step = _wrapped_opt_step
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close(save=self.auto_save, only_if_recorded=False)

    def should_profile_current_step(self) -> bool:
        return True if self.target_steps is None else (self._step_counter in self.target_steps)

    def on_unprofiled_step(self) -> None:
        self._step_counter += 1
        self._pending_dl_wait_ms = 0.0
        self._pending_opt_ms = 0.0

    def begin_step(self, primary_stream: ctypes.c_void_p, feed: dict[str, Any] | None = None) -> None:
        self._cur_step_active = True
        self._cur_node_events.clear()
        if feed:
            self._capture_feed_meta(feed)
        if self._pm_sampler is not None and self._pm_sampler.available:
            self._pm_sampler.start()
        self._cur_step_wall_t0 = time.perf_counter()
        if self._timer is not None:
            self._timer.reset_step(primary_stream)

    def before_node(self, node: Node, stream: ctypes.c_void_p) -> None:
        if not self._cur_step_active or self._timer is None:
            return
        start_ev = self._timer.record_next(stream)
        self._cur_node_events.append((node.id, start_ev, start_ev))

    def after_node(self, node: Node, stream: ctypes.c_void_p) -> None:
        if not self._cur_step_active or self._timer is None or not self._cur_node_events:
            return
        nid, start_ev, _ = self._cur_node_events[-1]
        self._cur_node_events[-1] = (nid, start_ev, self._timer.record_next(stream))

    def end_step(self, outputs: list[Any] | None = None) -> dict[str, Any]:
        self._cur_step_active = False
        ex = getattr(self.model, "executor", None)
        if ex is not None:
            for st in ex.streams.values():
                ex.drv.stream_sync(st)

        wall_ms = (time.perf_counter() - self._cur_step_wall_t0) * 1000.0
        hw_tel: dict[str, Any] | None = None
        if self._pm_sampler is not None:
            hw_tel = self._pm_sampler.stop_and_collect() if self._pm_sampler.available else self._pm_sampler.unavailable_snapshot()

        node_spans: dict[int, tuple[float, float]] = {}
        if self._timer is not None and self._timer.origin_event is not None:
            origin = self._timer.origin_event
            for nid, sev, eev in self._cur_node_events:
                s_ms = self._timer.elapsed_ms(origin, sev)
                d_ms = self._timer.elapsed_ms(sev, eev)
                if nid in node_spans:
                    prev_s, prev_d = node_spans[nid]
                    node_spans[nid] = (min(prev_s, s_ms), prev_d + d_ms)
                else:
                    node_spans[nid] = (s_ms, d_ms)
            self._mode = "live_cuevent"

        loss_val: float | None = None
        if outputs:
            try:
                out0 = outputs[0]
                if hasattr(out0, "numel") and out0.numel == 1:
                    loss_val = float(out0.item())
            except Exception:
                loss_val = None

        rec = self._finalize_step_record(
            step_idx=self._step_counter, node_spans=node_spans, wall_ms=wall_ms, loss=loss_val,
            hardware_telemetry=hw_tel,
        )
        self._step_counter += 1
        return rec

    def iter_dataloader(self, dataloader: Any | None = None) -> Iterator[Any]:
        """Wrap a PackedDataLoader iterator to capture exact per-step stall wait_ms & packing stats."""
        dl = dataloader or self.dataloader
        if dl is None:
            return
        it = iter(dl)
        while True:
            t0 = time.perf_counter()
            try:
                batch = next(it)
            except StopIteration:
                break
            self.record_dataloader_wait((time.perf_counter() - t0) * 1000.0, batch=batch)
            yield batch

    def record_dataloader_wait(self, wait_ms: float, *, batch: Any = None) -> None:
        self._pending_dl_wait_ms = max(0.0, float(wait_ms))
        if batch is not None:
            self._capture_feed_meta(batch)

    def record_optimizer_step(self, opt_ms: float) -> None:
        """Attach measured optimizer step time to the most recently profiled step (or queue for next)."""
        opt_ms_f = max(0.0, float(opt_ms))
        if self._last_step_record is not None:
            last = self._last_step_record
            spans = {int(nid): (float(s), float(d)) for nid, s, d in last["node_timings"]}
            self._recorded_steps[-1] = compute_step_kpis(
                step_idx=last["step_idx"], graph=self.model.graph, scopes=self._scopes, costs=self._costs,
                node_spans=spans, wall_ms=last["wall_ms"] + opt_ms_f,
                active_precision=self._active_precision, peak_tflops=self._peak_tflops,
                tokens_total=last["tokens_total"], tokens_real=last["tokens_real"],
                tokens_loss=last["tokens_loss"], num_docs=last["num_docs"], max_docs=last["max_docs"],
                dataloader_wait_ms=last["input_pipeline"]["wait_ms"], optimizer_ms=opt_ms_f,
                optimizer_name=type(self.optimizer).__name__ if self.optimizer is not None else "Optimizer",
                loss=last["loss"], input_meta=self._collect_input_meta(),
                doc_len_sq_sum=last.get("doc_len_sq_sum"),
                hardware_telemetry=last.get("hardware_telemetry"),
            )
            self._last_step_record = None
        else:
            self._pending_opt_ms = opt_ms_f

    def record_step(
        self,
        *,
        step_idx: int | None = None,
        node_timings_ms: dict[int, float] | dict[int, tuple[float, float]] | None = None,
        wall_ms: float | None = None,
        tokens_real: int | None = None,
        tokens_loss: int | None = None,
        num_docs: int | None = None,
        max_docs: int | None = None,
        doc_len_sq_sum: int | None = None,
        cu_seqlens: Any = None,
        dataloader_wait_ms: float = 0.0,
        optimizer_ms: float = 0.0,
        optimizer_name: str | None = None,
        optimizer_bytes: int | None = None,
        loss: float | None = None,
        tokenize_tok_s: float | None = None,
        ring_slots: int | None = None,
        ring_depth: int | None = None,
        time_scale: float = 1.0,
        hardware_telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Record a profiled step manually (works with zero GPU, ideal for benchmarks, tests & offline analysis)."""
        s_idx = self._step_counter if step_idx is None else int(step_idx)
        spans, span_mode = _build_step_spans(self.model.graph, self._costs, node_timings_ms, time_scale)
        if span_mode == "recorded" or self._mode != "live_cuevent":
            self._mode = span_mode

        gpu_end = max((s + d for s, d in spans.values()), default=0.0)
        eff_wall = float(wall_ms) if wall_ms is not None else (
            gpu_end + dataloader_wait_ms + optimizer_ms + max(0.08, gpu_end * 0.015)
        )
        if doc_len_sq_sum is None and cu_seqlens is not None:
            sq, inferred_nd = _extract_cu_seqlens_stats(cu_seqlens, num_docs)
            if sq is not None:
                doc_len_sq_sum = sq
            if num_docs is None and inferred_nd is not None:
                num_docs = inferred_nd

        overrides = {
            "tokens_real": tokens_real, "tokens_loss": tokens_loss, "num_docs": num_docs,
            "max_docs": max_docs, "doc_len_sq_sum": doc_len_sq_sum,
            "tokenize_tok_s": tokenize_tok_s, "ring_slots": ring_slots,
            "ring_depth": ring_depth, "optimizer_bytes": optimizer_bytes, "optimizer_name": optimizer_name,
        }
        for k, v in overrides.items():
            if v is not None:
                self._pending_batch_meta[k] = v

        self._pending_dl_wait_ms = max(0.0, float(dataloader_wait_ms))
        self._pending_opt_ms = max(0.0, float(optimizer_ms))
        rec = self._finalize_step_record(
            step_idx=s_idx, node_spans=spans, wall_ms=eff_wall, loss=loss,
            hardware_telemetry=hardware_telemetry,
        )
        self._step_counter = max(self._step_counter + 1, s_idx + 1)
        return rec

    def _capture_feed_meta(self, feed: Any) -> None:
        for attr, key in (
            ("num_tokens", "tokens_real"), ("num_loss_tokens", "tokens_loss"),
            ("num_docs", "num_docs"), ("max_docs", "max_docs"), ("seq_len", "tokens_total"),
        ):
            if hasattr(feed, attr):
                self._pending_batch_meta[key] = int(getattr(feed, attr))
        cu_obj = None
        if isinstance(feed, dict):
            cu_obj = feed.get("cu_seqlens")
            if "num_docs" in feed and isinstance(feed["num_docs"], (int, float)):
                self._pending_batch_meta.setdefault("num_docs", int(feed["num_docs"]))
        elif hasattr(feed, "cu_seqlens"):
            cu_obj = getattr(feed, "cu_seqlens")
        if cu_obj is not None and "doc_len_sq_sum" not in self._pending_batch_meta:
            sq, inferred_nd = _extract_cu_seqlens_stats(cu_obj, self._pending_batch_meta.get("num_docs"))
            if sq is not None:
                self._pending_batch_meta["doc_len_sq_sum"] = sq
            if inferred_nd is not None and "num_docs" not in self._pending_batch_meta:
                self._pending_batch_meta["num_docs"] = inferred_nd

    def _collect_input_meta(self) -> dict[str, Any]:
        meta: dict[str, Any] = dict(self._pending_batch_meta)
        dl = self.dataloader
        if dl is not None:
            stats = getattr(dl, "stats", None)
            if stats is not None and stats.capacity_out > 0:
                meta.setdefault("packing_util", float(stats.utilization))
                meta.setdefault("loss_density", float(stats.loss_density))
            ring = getattr(dl, "_ring", None)
            if ring is not None:
                r_slots = getattr(ring, "slots", None)
                if r_slots is None:
                    r_slots = getattr(ring, "_slots", ())
                meta.setdefault("ring_slots", len(r_slots))
            elif hasattr(dl, "ring_buffer_addresses"):
                try:
                    meta.setdefault("ring_slots", len(dl.ring_buffer_addresses()))
                except Exception:
                    pass
            meta.setdefault("ring_depth", int(getattr(dl, "prefetch_batches", 0)))
            meta.setdefault("pinned_memory", bool(getattr(dl, "is_pinned", False)))
            tok = getattr(dl, "_tokenizer", None)
            meta.setdefault("rust_tokenizer", bool(getattr(tok, "is_rust", False)))
            meta.setdefault("grace_workers", int(getattr(dl, "num_workers", GB10_GRACE_CORES)))
            meta.setdefault("source_kind", str(getattr(dl, "_source_kind", "dataset")))
            fadv = getattr(dl, "fadvise_stats", None)
            if isinstance(fadv, dict):
                meta["fadvise_calls"] = int(fadv.get("calls", 0))
                meta["fadvise_bytes_evicted"] = int(fadv.get("bytes_evicted", 0))
        if self.optimizer is not None:
            meta.setdefault("optimizer_bytes", int(self.optimizer.state_bytes()) if hasattr(self.optimizer, "state_bytes") else 0)
            meta.setdefault("optimizer_master_dtype", str(getattr(self.optimizer, "master_dtype", "fp4")))
        return meta

    def _finalize_step_record(
        self,
        *,
        step_idx: int,
        node_spans: dict[int, tuple[float, float]],
        wall_ms: float,
        loss: float | None,
        hardware_telemetry: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        in_meta = self._collect_input_meta()
        tokens_total = int(in_meta.get("tokens_total", self._seq_len))
        if "tokens_real" in in_meta:
            tokens_real = int(in_meta["tokens_real"])
        elif "packing_util" in in_meta:
            tokens_real = int(round(tokens_total * float(in_meta["packing_util"])))
        else:
            tokens_real = tokens_total

        if "tokens_loss" in in_meta:
            tokens_loss = int(in_meta["tokens_loss"])
        elif "loss_density" in in_meta:
            tokens_loss = int(round(tokens_total * float(in_meta["loss_density"])))
        else:
            tokens_loss = max(1, tokens_real - 1)

        doc_len_sq = in_meta.get("doc_len_sq_sum")
        rec = compute_step_kpis(
            step_idx=step_idx, graph=self.model.graph, scopes=self._scopes, costs=self._costs,
            node_spans=node_spans, wall_ms=wall_ms, active_precision=self._active_precision,
            peak_tflops=self._peak_tflops, tokens_total=tokens_total, tokens_real=tokens_real,
            tokens_loss=tokens_loss, num_docs=int(in_meta.get("num_docs", 1)),
            max_docs=int(in_meta.get("max_docs", getattr(self.dataloader, "max_docs", 128))),
            dataloader_wait_ms=self._pending_dl_wait_ms, optimizer_ms=self._pending_opt_ms,
            optimizer_name=str(in_meta.get("optimizer_name") or (type(self.optimizer).__name__ if self.optimizer is not None else "QSOAP")),
            loss=loss, input_meta=in_meta,
            doc_len_sq_sum=int(doc_len_sq) if doc_len_sq is not None else None,
            hardware_telemetry=hardware_telemetry,
        )
        self._recorded_steps.append(rec)
        self._last_step_record = rec
        self._pending_dl_wait_ms = 0.0
        self._pending_opt_ms = 0.0
        self._pending_batch_meta.clear()
        return rec

    def build_payload(self) -> dict[str, Any]:
        """Assemble the complete JSON-serializable profile payload."""
        if not self._recorded_steps:
            self.record_step(step_idx=0, dataloader_wait_ms=0.0, optimizer_ms=0.0)
        return assemble_profile_payload(
            model=self.model, run_name=self.run_name, mode=self._mode,
            steps=list(self._recorded_steps), scopes=self._scopes, looped_roots=self._looped_roots,
            costs=self._costs, active_precision=self._active_precision,
            peak_tflops=self._peak_tflops, seq_len=self._seq_len, optimizer=self.optimizer,
        )

    def save(self) -> Path:
        """Atomically persist `modeltape_profile.json` under `<logdir>/<run_name>/`."""
        out_path = save_profile_json(self.logdir, self.run_name, self.build_payload())
        self._last_saved_path = out_path
        return out_path

    @property
    def output_path(self) -> Path | None:
        return self._last_saved_path


def export_graph_profile(
    model: Any,
    logdir: str | Path,
    *,
    run_name: str | None = None,
    active_precision: str | None = None,
    num_steps: int = 1,
    packing_util: float = 0.985,
    dataloader_wait_ms: float = 0.0,
    optimizer_ms: float = 0.0,
    optimizer_bytes: int = 0,
    optimizer_name: str = "QSOAP",
    tokenize_tok_s: float = 1_850_000.0,
) -> Path:
    """Zero-GPU static profile exporter: writes full IRGraph, MemoryPlan, Roofline & Op Profile to `logdir`."""
    prof = ProfileSession(
        model, logdir, run_name=run_name or f"{model.graph.name}_static",
        active_precision=active_precision, auto_save=False, enable_cupti=False,
    )
    seq_len = _infer_seq_len(model.graph)
    n_steps = max(1, int(num_steps))
    for s in range(n_steps):
        jitter = 1.0 + (0.015 * ((s % 3) - 1)) if n_steps > 1 else 1.0
        real_toks = max(1, int(round(seq_len * max(0.1, min(1.0, packing_util - 0.004 * (s % 2))))))
        prof.record_step(
            step_idx=s, tokens_real=real_toks, tokens_loss=max(1, real_toks - max(1, seq_len // 512)),
            num_docs=max(1, seq_len // 512), max_docs=128,
            dataloader_wait_ms=dataloader_wait_ms * (1.2 if s == 0 else 0.7),
            optimizer_ms=optimizer_ms * (1.3 if (s % 10 == 0 and optimizer_ms > 0) else 1.0),
            optimizer_name=optimizer_name, optimizer_bytes=optimizer_bytes,
            tokenize_tok_s=tokenize_tok_s, ring_slots=3, ring_depth=2, time_scale=jitter,
        )
    return prof.save()
