"""Pipelined multi-threaded / synchronous zero-malloc ring-buffer iterator for `PackedDataLoader`."""

from __future__ import annotations

import queue
import threading
import time
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from modeltape.data.packing.pack_types import PackedBatch, PackedDoc
from modeltape.data.ring_buffer import _LoaderCheckpoint, _RingSlot
from modeltape.data.sources.source_base import _RawChunk

if TYPE_CHECKING:
    from modeltape.data.loader import PackedDataLoader


class _WorkerError:
    """Sentinel wrapping an unhandled background producer exception for re-raising on consumer thread."""

    __slots__ = ("exc",)

    def __init__(self, exc: BaseException) -> None:
        self.exc = exc


class _PackedIterator(Iterator[PackedBatch]):
    """Drives the double-buffered ring buffer (2-stage async threaded pipeline or synchronous mode)."""

    def __init__(self, loader: PackedDataLoader, *, resume_state: dict[str, Any] | None) -> None:
        self._loader = loader
        self._ring = loader._ring
        self._packer = loader._packer
        self._stop = threading.Event()
        self._closed = False
        self._active_slot: _RingSlot | None = None

        if resume_state is not None:
            self._start_rank_idx = int(resume_state.get("rank_docs_fed", 0))
            self._chunk_start_idx = int(resume_state.get("chunk_start_idx", 0))
            self._chunk_source_state = resume_state.get("chunk_source_state")
            self._eof_already = bool(resume_state.get("eof_reached", False))
            self._batches_emitted = int(resume_state.get("batches_yielded", 0))
            if "packer" in resume_state:
                self._packer.load_state_dict(resume_state["packer"])
        else:
            self._start_rank_idx = 0
            self._chunk_start_idx = 0
            self._chunk_source_state = None
            self._eof_already = False
            self._batches_emitted = 0
            self._packer.reset()

        self._async = loader.prefetch_batches > 0
        self._free_q: queue.Queue[_RingSlot] = queue.Queue()
        self._ready_q: queue.Queue[_RingSlot | _WorkerError | None] = queue.Queue()
        self._tok_q: queue.Queue[tuple[_RawChunk, list[PackedDoc | None]] | _WorkerError | None] = queue.Queue(
            maxsize=max(2, loader.prefetch_batches + 1)
        )
        self._threads: list[threading.Thread] = []
        self._sync_gen: Iterator[_RingSlot] | None = None

        for s in self._ring.slots:
            self._free_q.put(s)

        self._loader._iter_start_ns = time.perf_counter_ns()
        self._loader._total_stall_ns = 0
        self._loader._tokens_yielded = 0

        if self._async:
            t_read = threading.Thread(target=self._reader_tok_loop, name="mt-data-read-tok", daemon=True)
            t_pack = threading.Thread(target=self._pack_stage_loop, name="mt-data-pack-h2d", daemon=True)
            self._threads = [t_read, t_pack]
            t_read.start()
            t_pack.start()
        else:
            self._sync_gen = self._sync_loop()

    # ------------------------------------------------------------------
    # Async pipeline Stage 1: Source read + 20-core Rust batch tokenization
    # ------------------------------------------------------------------
    def _reader_tok_loop(self) -> None:
        try:
            if not self._eof_already:
                chunks = self._loader._open_raw_chunks(
                    start_rank_idx=self._start_rank_idx,
                    chunk_start_idx=self._chunk_start_idx,
                    chunk_source_state=self._chunk_source_state,
                )
                for chunk in chunks:
                    if self._stop.is_set():
                        return
                    docs = self._loader._chunk_to_docs(chunk)
                    while not self._stop.is_set():
                        try:
                            self._tok_q.put((chunk, docs), timeout=0.05)
                            break
                        except queue.Full:
                            continue
            while not self._stop.is_set():
                try:
                    self._tok_q.put(None, timeout=0.05)
                    break
                except queue.Full:
                    continue
        except BaseException as exc:
            try:
                self._tok_q.put(_WorkerError(exc), timeout=1.0)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Async pipeline Stage 2: BFD packing + zero-malloc ring fill + async H2D
    # ------------------------------------------------------------------
    def _acquire_free_slot(self) -> _RingSlot | None:
        while not self._stop.is_set():
            try:
                return self._free_q.get(timeout=0.05)
            except queue.Empty:
                continue
        return None

    def _emit_ready_bins_async(
        self,
        *,
        docs_fed: int,
        c_start: int,
        c_state: Any,
        eof_reached: bool,
    ) -> bool:
        while self._packer.has_ready_bin():
            slot = self._acquire_free_slot()
            if slot is None:
                return False
            cpu_batch = self._packer.pop_ready_into(
                slot.host_tokens,
                slot.host_targets,
                slot.host_pos,
                slot.host_cu_seqlens,
                slot_index=slot.index,
            )
            assert cpu_batch is not None
            self._batches_emitted += 1
            slot.checkpoint = _LoaderCheckpoint(
                rank_docs_fed=docs_fed,
                chunk_start_idx=c_start,
                chunk_source_state=c_state,
                eof_reached=eof_reached,
                batches_yielded=self._batches_emitted,
                packer_snapshot=self._packer.snapshot(),
            )
            self._ring.stage_slot_async(slot, cpu_batch)
            self._ready_q.put(slot)
        return True

    def _pack_stage_loop(self) -> None:
        try:
            # Bind CUDA primary context to this worker thread before issuing async H2D copies
            if self._ring.use_gpu and self._ring.cuda is not None:
                self._ring.cuda.set_current_ctx()

            docs_fed = self._start_rank_idx
            last_c_start = self._chunk_start_idx
            last_c_state = self._chunk_source_state

            # Drain any pre-existing ready bins restored from a checkpoint first
            if not self._emit_ready_bins_async(
                docs_fed=docs_fed, c_start=last_c_start, c_state=last_c_state, eof_reached=self._eof_already
            ):
                return

            while not self._stop.is_set():
                try:
                    item = self._tok_q.get(timeout=0.05)
                except queue.Empty:
                    continue
                if item is None:
                    break
                if isinstance(item, _WorkerError):
                    self._ready_q.put(item)
                    return

                chunk, docs = item
                last_c_start = chunk.start_rank_idx
                last_c_state = chunk.source_state
                for offset, doc in enumerate(docs):
                    if self._stop.is_set():
                        return
                    docs_fed = chunk.start_rank_idx + offset + 1
                    if doc is not None:
                        self._packer.push_doc(doc)
                        if self._packer.has_ready_bin():
                            if not self._emit_ready_bins_async(
                                docs_fed=docs_fed,
                                c_start=last_c_start,
                                c_state=last_c_state,
                                eof_reached=False,
                            ):
                                return

            if not self._stop.is_set() and not self._eof_already:
                self._packer.finalize_stream()
                self._emit_ready_bins_async(
                    docs_fed=docs_fed, c_start=last_c_start, c_state=last_c_state, eof_reached=True
                )
            self._ready_q.put(None)
        except BaseException as exc:
            self._ready_q.put(_WorkerError(exc))

    # ------------------------------------------------------------------
    # Synchronous single-thread fallback (when prefetch_batches == 0)
    # ------------------------------------------------------------------
    def _sync_loop(self) -> Iterator[_RingSlot]:
        docs_fed = self._start_rank_idx
        last_c_start = self._chunk_start_idx
        last_c_state = self._chunk_source_state
        slot_cursor = 0

        def _drain(eof: bool) -> Iterator[_RingSlot]:
            nonlocal slot_cursor
            while self._packer.has_ready_bin():
                slot = self._ring.slots[slot_cursor % len(self._ring.slots)]
                slot_cursor += 1
                cpu_batch = self._packer.pop_ready_into(
                    slot.host_tokens,
                    slot.host_targets,
                    slot.host_pos,
                    slot.host_cu_seqlens,
                    slot_index=slot.index,
                )
                assert cpu_batch is not None
                self._batches_emitted += 1
                slot.checkpoint = _LoaderCheckpoint(
                    rank_docs_fed=docs_fed,
                    chunk_start_idx=last_c_start,
                    chunk_source_state=last_c_state,
                    eof_reached=eof,
                    batches_yielded=self._batches_emitted,
                    packer_snapshot=self._packer.snapshot(),
                )
                self._ring.stage_slot_async(slot, cpu_batch)
                yield slot

        yield from _drain(self._eof_already)

        if not self._eof_already:
            chunks = self._loader._open_raw_chunks(
                start_rank_idx=self._start_rank_idx,
                chunk_start_idx=self._chunk_start_idx,
                chunk_source_state=self._chunk_source_state,
            )
            for chunk in chunks:
                docs = self._loader._chunk_to_docs(chunk)
                last_c_start = chunk.start_rank_idx
                last_c_state = chunk.source_state
                for offset, doc in enumerate(docs):
                    docs_fed = chunk.start_rank_idx + offset + 1
                    if doc is not None:
                        self._packer.push_doc(doc)
                        if self._packer.has_ready_bin():
                            yield from _drain(False)
            self._packer.finalize_stream()
            yield from _drain(True)

    # ------------------------------------------------------------------
    # Consumer __next__ (releases previous active slot, waits GPU event)
    # ------------------------------------------------------------------
    def __next__(self) -> PackedBatch:
        if self._closed:
            raise StopIteration

        t0 = time.perf_counter_ns()
        if not self._async:
            assert self._sync_gen is not None
            try:
                slot = next(self._sync_gen)
            except StopIteration:
                self.close()
                raise
            self._ring.wait_slot_ready(slot)
            self._loader._total_stall_ns += time.perf_counter_ns() - t0
            self._loader._last_checkpoint = slot.checkpoint
            self._loader._batches_yielded = slot.checkpoint.batches_yielded if slot.checkpoint else 0
            batch = slot.batch
            assert batch is not None
            self._loader._tokens_yielded += batch.num_tokens
            return batch.clone() if self._loader.copy_batches else batch

        # Return previously active consumer slot back to producer pool (zero race)
        if self._active_slot is not None:
            self._free_q.put(self._active_slot)
            self._active_slot = None

        item = self._ready_q.get()
        if item is None:
            self.close()
            raise StopIteration
        if isinstance(item, _WorkerError):
            self.close()
            raise item.exc

        slot = item
        self._ring.wait_slot_ready(slot)
        self._loader._total_stall_ns += time.perf_counter_ns() - t0
        self._active_slot = slot
        self._loader._last_checkpoint = slot.checkpoint
        self._loader._batches_yielded = slot.checkpoint.batches_yielded if slot.checkpoint else 0
        batch = slot.batch
        assert batch is not None
        self._loader._tokens_yielded += batch.num_tokens
        return batch.clone() if self._loader.copy_batches else batch

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._stop.set()
        if self._active_slot is not None:
            self._free_q.put(self._active_slot)
            self._active_slot = None
        for t in self._threads:
            if t.is_alive() and t is not threading.current_thread():
                t.join(timeout=2.0)
        self._threads.clear()
