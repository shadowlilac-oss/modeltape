"""Pre-allocated zero-malloc double/multi-buffered ring buffer (CPU + CUDA async H2D).

Each ring slot owns a single 256-byte-aligned contiguous host slab (pinned coherent memory when
CUDA + pin_memory) and an optional contiguous GPU slab, enabling all 4 packed int32 tensors
`(tokens, targets, pos, cu_seqlens)` to be staged with one `cuMemcpyHtoDAsync_v2` DMA call.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from modeltape.data.packing.pack_types import PackedBatch, PackerSnapshot

_CU_MEMHOSTALLOC_PORTABLE = 0x01
_CU_MEMHOSTALLOC_DEVICEMAP = 0x02
_ALIGN_BYTES = 256


def _align_up(n: int, align: int = _ALIGN_BYTES) -> int:
    return ((n + align - 1) // align) * align


class _CudaAsyncBindings:
    """Isolated ctypes bindings for CUDA pinned host alloc + async H2D + event sync."""

    __slots__ = (
        "drv",
        "ctx",
        "cuCtxSetCurrent",
        "cuMemHostAlloc",
        "cuMemFreeHost",
        "cuMemcpyHtoDAsync_v2",
        "cuEventSynchronize",
    )

    def __init__(self) -> None:
        from modeltape.runtime.cuda_driver import CudaDriver

        self.drv = CudaDriver.get()
        self.ctx = self.drv.ctx
        lib = self.drv.lib
        c = ctypes
        self.cuCtxSetCurrent = c.CFUNCTYPE(c.c_int, c.c_void_p)(("cuCtxSetCurrent", lib))
        self.cuMemHostAlloc = c.CFUNCTYPE(c.c_int, c.POINTER(c.c_void_p), c.c_size_t, c.c_uint)(
            ("cuMemHostAlloc", lib)
        )
        self.cuMemFreeHost = c.CFUNCTYPE(c.c_int, c.c_void_p)(("cuMemFreeHost", lib))
        self.cuMemcpyHtoDAsync_v2 = c.CFUNCTYPE(c.c_int, c.c_uint64, c.c_void_p, c.c_size_t, c.c_void_p)(
            ("cuMemcpyHtoDAsync_v2", lib)
        )
        self.cuEventSynchronize = c.CFUNCTYPE(c.c_int, c.c_void_p)(("cuEventSynchronize", lib))

    def set_current_ctx(self) -> None:
        self.drv._check(self.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")

    def alloc_pinned(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p(0)
        err = self.cuMemHostAlloc(ctypes.byref(ptr), nbytes, _CU_MEMHOSTALLOC_PORTABLE | _CU_MEMHOSTALLOC_DEVICEMAP)
        if err != 0:
            err = self.cuMemHostAlloc(ctypes.byref(ptr), nbytes, _CU_MEMHOSTALLOC_PORTABLE)
        if err != 0:
            return 0
        return int(ptr.value or 0)

    def free_pinned(self, ptr: int) -> None:
        if ptr:
            self.drv._check(self.cuMemFreeHost(ctypes.c_void_p(ptr)), "cuMemFreeHost")

    def memcpy_h2d_async(self, dst_gpu_ptr: int, src_host_ptr: int, nbytes: int, stream: ctypes.c_void_p) -> None:
        self.drv._check(
            self.cuMemcpyHtoDAsync_v2(dst_gpu_ptr, ctypes.c_void_p(src_host_ptr), nbytes, stream),
            "cuMemcpyHtoDAsync_v2",
        )

    def event_sync(self, ev: ctypes.c_void_p) -> None:
        self.drv._check(self.cuEventSynchronize(ev), "cuEventSynchronize")


@dataclass(slots=True)
class _LoaderCheckpoint:
    """Exact per-yielded-batch checkpoint attached to a ring slot for bit-exact async resume."""

    rank_docs_fed: int
    chunk_start_idx: int
    chunk_source_state: Any
    eof_reached: bool
    batches_yielded: int
    packer_snapshot: PackerSnapshot


class _RingSlot:
    """Single pre-allocated ring slot: 1 contiguous pinned host slab + optional 1 contiguous GPU slab."""

    __slots__ = (
        "index",
        "seq_len",
        "max_docs",
        "total_bytes",
        "is_gpu",
        "is_pinned",
        "_host_slab_u8",
        "host_base_ptr",
        "host_tokens",
        "host_targets",
        "host_pos",
        "host_cu_seqlens",
        "gpu_base_ptr",
        "gpu_tokens",
        "gpu_targets",
        "gpu_pos",
        "gpu_cu_seqlens",
        "ready_event",
        "batch",
        "checkpoint",
        "_cuda",
    )

    def __init__(
        self,
        index: int,
        seq_len: int,
        max_docs: int,
        *,
        use_gpu: bool,
        pin_memory: bool,
        cuda: _CudaAsyncBindings | None,
    ) -> None:
        self.index = index
        self.seq_len = seq_len
        self.max_docs = max_docs
        self.is_gpu = use_gpu
        self.is_pinned = False
        self._cuda = cuda
        self._host_slab_u8: np.ndarray | None = None
        self.host_base_ptr = 0
        self.gpu_base_ptr = 0
        self.gpu_tokens: Any = None
        self.gpu_targets: Any = None
        self.gpu_pos: Any = None
        self.gpu_cu_seqlens: Any = None
        self.ready_event: ctypes.c_void_p | None = None
        self.batch: PackedBatch | None = None
        self.checkpoint: _LoaderCheckpoint | None = None

        tok_bytes = seq_len * 4
        cu_bytes = (max_docs + 1) * 4
        off_tokens = 0
        off_targets = _align_up(off_tokens + tok_bytes)
        off_pos = _align_up(off_targets + tok_bytes)
        off_cu = _align_up(off_pos + tok_bytes)
        self.total_bytes = _align_up(off_cu + cu_bytes)

        # Single contiguous host slab (pinned coherent host memory when CUDA + pin_memory)
        if pin_memory and cuda is not None:
            ptr = cuda.alloc_pinned(self.total_bytes)
            if ptr != 0:
                self.host_base_ptr = ptr
                self.is_pinned = True
                raw_buf = (ctypes.c_uint8 * self.total_bytes).from_address(ptr)
                slab = np.ctypeslib.as_array(raw_buf)
                self._host_slab_u8 = slab
            else:
                slab = np.empty(self.total_bytes, dtype=np.uint8)
                self._host_slab_u8 = slab
                self.host_base_ptr = int(slab.ctypes.data)
        else:
            slab = np.empty(self.total_bytes, dtype=np.uint8)
            self._host_slab_u8 = slab
            self.host_base_ptr = int(slab.ctypes.data)

        self.host_tokens = slab[off_tokens : off_tokens + tok_bytes].view(np.int32)
        self.host_targets = slab[off_targets : off_targets + tok_bytes].view(np.int32)
        self.host_pos = slab[off_pos : off_pos + tok_bytes].view(np.int32)
        self.host_cu_seqlens = slab[off_cu : off_cu + cu_bytes].view(np.int32)

        # Single contiguous GPU slab + zero-copy 256B-aligned GpuTensor views
        if use_gpu and cuda is not None:
            from modeltape.runtime.tensor import GpuTensor

            self.gpu_base_ptr = cuda.drv.alloc(self.total_bytes)
            self.gpu_tokens = GpuTensor(
                ptr=self.gpu_base_ptr + off_tokens, shape=(seq_len,), dtype="i32", owns_memory=False, name="tokens"
            )
            self.gpu_targets = GpuTensor(
                ptr=self.gpu_base_ptr + off_targets, shape=(seq_len,), dtype="i32", owns_memory=False, name="targets"
            )
            self.gpu_pos = GpuTensor(
                ptr=self.gpu_base_ptr + off_pos, shape=(seq_len,), dtype="i32", owns_memory=False, name="pos"
            )
            self.gpu_cu_seqlens = GpuTensor(
                ptr=self.gpu_base_ptr + off_cu,
                shape=(max_docs + 1,),
                dtype="i32",
                owns_memory=False,
                name="cu_seqlens",
            )
            self.ready_event = cuda.drv.create_event()

    def build_gpu_batch(self, cpu_batch: PackedBatch) -> PackedBatch:
        return PackedBatch(
            self.gpu_tokens,
            self.gpu_targets,
            self.gpu_pos,
            self.gpu_cu_seqlens,
            num_docs=cpu_batch.num_docs,
            num_tokens=cpu_batch.num_tokens,
            num_loss_tokens=cpu_batch.num_loss_tokens,
            seq_len=self.seq_len,
            max_docs=self.max_docs,
            is_gpu=True,
            slot_index=self.index,
        )

    def free(self) -> None:
        if self._cuda is not None:
            if self.ready_event is not None:
                try:
                    self._cuda.drv.destroy_event(self.ready_event)
                except Exception:
                    pass
                self.ready_event = None
            if self.gpu_base_ptr:
                try:
                    self._cuda.drv.free(self.gpu_base_ptr)
                except Exception:
                    pass
                self.gpu_base_ptr = 0
            if self.is_pinned and self.host_base_ptr:
                try:
                    self._cuda.free_pinned(self.host_base_ptr)
                except Exception:
                    pass
                self.host_base_ptr = 0
                self.is_pinned = False
        self._host_slab_u8 = None
        self.batch = None
        self.checkpoint = None


class _RingBuffer:
    """Pre-allocated double/multi-buffered ring buffer (zero per-step allocations)."""

    def __init__(
        self,
        num_slots: int,
        seq_len: int,
        max_docs: int,
        *,
        device: Literal["cpu", "cuda", "auto"] = "cpu",
        pin_memory: bool | None = None,
    ) -> None:
        use_gpu = False
        cuda: _CudaAsyncBindings | None = None
        if device == "cuda":
            cuda = _CudaAsyncBindings()
            use_gpu = True
        elif device == "auto":
            try:
                cuda = _CudaAsyncBindings()
                use_gpu = True
            except Exception:
                cuda = None
                use_gpu = False
        elif device != "cpu":
            raise ValueError(f"device must be 'cpu', 'cuda', or 'auto', got {device!r}")

        want_pin = use_gpu if pin_memory is None else bool(pin_memory)
        if want_pin and cuda is None:
            try:
                cuda = _CudaAsyncBindings()
            except Exception:
                want_pin = False

        self.use_gpu = use_gpu
        self.pin_memory = want_pin and cuda is not None
        self.cuda = cuda
        self.io_stream = cuda.drv.create_stream() if (use_gpu and cuda is not None) else None
        self.slots: list[_RingSlot] = [
            _RingSlot(i, seq_len, max_docs, use_gpu=use_gpu, pin_memory=self.pin_memory, cuda=cuda)
            for i in range(max(1, num_slots))
        ]
        self._closed = False

    def stage_slot_async(self, slot: _RingSlot, cpu_batch: PackedBatch) -> None:
        if self.use_gpu and self.cuda is not None and self.io_stream is not None:
            # Single contiguous 256B-aligned async H2D DMA for all 4 tensors
            self.cuda.memcpy_h2d_async(slot.gpu_base_ptr, slot.host_base_ptr, slot.total_bytes, self.io_stream)
            self.cuda.drv.event_record(slot.ready_event, self.io_stream)
            slot.batch = slot.build_gpu_batch(cpu_batch)
        else:
            slot.batch = cpu_batch

    def wait_slot_ready(self, slot: _RingSlot) -> None:
        if self.use_gpu and self.cuda is not None and slot.ready_event is not None:
            self.cuda.event_sync(slot.ready_event)

    def addresses(self) -> list[int]:
        if self.use_gpu:
            return [int(s.gpu_tokens.ptr) for s in self.slots]
        return [int(s.host_tokens.ctypes.data) for s in self.slots]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.io_stream is not None and self.cuda is not None:
            try:
                self.cuda.drv.stream_sync(self.io_stream)
            except Exception:
                pass
        for s in self.slots:
            s.free()
        if self.io_stream is not None and self.cuda is not None:
            try:
                self.cuda.drv.destroy_stream(self.io_stream)
            except Exception:
                pass
            self.io_stream = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
