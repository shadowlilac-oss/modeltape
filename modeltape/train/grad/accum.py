"""100% On-GPU SM121A single-slab micro-batch gradient accumulator (`GradAccumulator`).

Executes via 0-spill 256-bit streaming multi-tensor kernels in `csrc/train/grad_accum.cu`:
  - `accum_steps == 1`: allocates 0 GPU bytes and launches 0 kernels when `scale == 1.0`.
  - `accum_steps > 1`: allocates ONE contiguous 256B-aligned GPU slab for all params,
    uses `beta=0` overwrite on micro-step 0 (no memset pass!), and fuses the final K-th
    micro-batch `(acc + scale * p.grad) * out_scale -> p.grad` in 1 single pass.
"""

from __future__ import annotations

import ctypes
from collections.abc import Sequence
from typing import Any

from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor
from modeltape.train.grad.runtime import (
    ACCUM_MOD_KEY,
    DTYPE_BYTES,
    MAX_PERSISTENT_CTAS,
    MultiTensorDesc,
    TrainKernelRuntime,
    align_up,
    build_multi_desc,
    extract_grad_tensors,
)


class GradAccumulator:
    """Zero-PyTorch, single-slab SM121A micro-batch gradient accumulator."""

    def __init__(
        self,
        params: Sequence[Any],
        accum_steps: int = 1,
        *,
        average: bool = True,
        accum_dtype: str = "f32",
        tensors_are_grads: bool = False,
        stream: ctypes.c_void_p | None = None,
        strict_spills: bool = True,
    ) -> None:
        if accum_steps < 1:
            raise ValueError(f"accum_steps must be >= 1, got {accum_steps}")
        dt_lo = accum_dtype.lower()
        if dt_lo not in ("f32", "bf16", "same"):
            raise ValueError(f"accum_dtype must be 'f32', 'bf16', or 'same', got {accum_dtype!r}")

        self.accum_steps = int(accum_steps)
        self.average = bool(average)
        self.accum_dtype = dt_lo
        self.strict_spills = bool(strict_spills)
        self._grads: list[GpuTensor] = extract_grad_tensors(params, tensors_are_grads=tensors_are_grads)
        self._rt = TrainKernelRuntime.get(strict_spills=strict_spills)
        self._stream = self._rt.stream if stream is None else stream

        self._count: int = 0
        self._step_count: int = 0
        self._slab_ptr: int = 0
        self._slab_bytes: int = 0
        self.buffers: list[GpuTensor] = []
        self._desc: MultiTensorDesc | None = None
        self._closed: bool = False

        if self._grads and self.accum_steps > 1:
            self._ensure_slab()

    def _ensure_slab(self) -> None:
        """Lazily allocate the single contiguous 256B-aligned GPU accumulation slab once."""
        if self._slab_ptr or not self._grads:
            return
        offsets: list[tuple[int, str]] = []
        total = 0
        for g in self._grads:
            b_dt = g.dtype if self.accum_dtype == "same" else self.accum_dtype
            nb = g.numel * DTYPE_BYTES[b_dt]
            offsets.append((total, b_dt))
            total = align_up(total + max(16, nb))

        self._slab_bytes = total
        self._slab_ptr = self._rt.drv.alloc(total)
        self.buffers.clear()
        for g, (off, b_dt) in zip(self._grads, offsets):
            self.buffers.append(
                GpuTensor(
                    ptr=self._slab_ptr + off,
                    shape=g.shape,
                    dtype=b_dt,
                    owns_memory=False,
                    name=f"{g.name}.accum",
                )
            )
        self._desc = build_multi_desc(self._grads, self.buffers)

    def set_accum_steps(self, accum_steps: int) -> None:
        """Dynamically change `accum_steps` between optimizer steps (lazily allocates slab if >1)."""
        if self._closed:
            raise RuntimeError("GradAccumulator has been closed")
        n = int(accum_steps)
        if n < 1:
            raise ValueError(f"accum_steps must be >= 1, got {accum_steps}")
        if self._count != 0:
            raise RuntimeError(
                f"Cannot change accum_steps while {self._count} micro-batches are pending; call finalize() or reset() first"
            )
        self.accum_steps = n
        if n > 1 and self._grads:
            self._ensure_slab()

    @property
    def micro_step(self) -> int:
        return self._count

    @property
    def step_count(self) -> int:
        return self._step_count

    @property
    def is_ready(self) -> bool:
        return self._count >= self.accum_steps

    def accum_bytes(self) -> int:
        return self._slab_bytes

    def reset(self) -> None:
        self._count = 0

    def zero(self, *, sync: bool = False) -> None:
        self._count = 0
        if self._slab_ptr and self._slab_bytes > 0:
            self._rt.drv.memset_async(self._slab_ptr, 0, self._slab_bytes, self._stream)
            if sync:
                self._rt.drv.stream_sync(self._stream)

    def _launch_multi(self, alpha: float, beta: float, out_scale: float, mode: int, *, sync: bool) -> None:
        assert self._desc is not None
        if self._desc.total_chunks <= 0:
            return
        grid_x = min(self._desc.total_chunks, MAX_PERSISTENT_CTAS)
        self._rt.drv.launch(
            self._rt.fn(ACCUM_MOD_KEY, "mt_multi_grad_accum"),
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                c_ptr(self._desc.descs_gpu.ptr),
                c_ptr(self._desc.prefix_gpu.ptr),
                c_i32(self._desc.num_tensors),
                c_i64(self._desc.total_chunks),
                c_f32(alpha),
                c_f32(beta),
                c_f32(out_scale),
                c_i32(mode),
            ],
            self._stream,
        )
        if sync:
            self._rt.drv.stream_sync(self._stream)

    def accumulate(
        self,
        scale: float = 1.0,
        *,
        finalize_on_ready: bool = True,
        sync: bool = True,
    ) -> bool:
        """Accumulate current `p.grad` micro-batch on GPU. Returns True when ready to step."""
        if self._closed:
            raise RuntimeError("GradAccumulator has been closed")
        if not self._grads:
            self._count += 1
            if self._count >= self.accum_steps:
                self._count = 0
                self._step_count += 1
                return True
            return False

        sc = float(scale)
        if self.accum_steps == 1:
            if sc != 1.0:
                if self._desc is None:
                    self._desc = build_multi_desc(self._grads, None)
                self._launch_multi(1.0, 0.0, sc, mode=3, sync=sync)
            self._step_count += 1
            return True

        next_count = self._count + 1
        if finalize_on_ready and next_count == self.accum_steps:
            out_scale = (1.0 / self.accum_steps) if self.average else 1.0
            self._launch_multi(sc, 1.0, out_scale, mode=2, sync=sync)
            self._count = 0
            self._step_count += 1
            return True

        beta = 0.0 if self._count == 0 else 1.0
        self._launch_multi(sc, beta, 1.0, mode=0, sync=sync)
        self._count = next_count
        return self._count >= self.accum_steps

    def finalize(self, scale: float | None = None, *, sync: bool = True) -> None:
        """Write accumulated gradients (`acc * out_scale`) back into `p.grad` and reset counter."""
        if self._closed:
            raise RuntimeError("GradAccumulator has been closed")
        if self.accum_steps == 1 or not self._grads or self._count == 0:
            self._count = 0
            return
        out_scale = float(scale) if scale is not None else ((1.0 / self._count) if self.average else 1.0)
        self._launch_multi(1.0, 0.0, out_scale, mode=1, sync=sync)
        self._count = 0
        self._step_count += 1

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._desc is not None:
            self._desc.free()
            self._desc = None
        self.buffers.clear()
        if self._slab_ptr:
            self._rt.drv.free(self._slab_ptr)
            self._slab_ptr = 0
            self._slab_bytes = 0

    def __enter__(self) -> GradAccumulator:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
