"""100% On-GPU SM121A global L2 gradient clipping and NaN/Inf step-skip guard.

Executes via 0-spill 256-bit streaming multi-tensor kernels in `csrc/train/grad_clip_guard.cu`:
  - Single-launch global L2 norm + bit-exact NaN/Inf detection across all parameters.
  - Back-to-back GPU conditional clip-scale reading `(norm_sq, nf_flags)` directly from L2.
  - Zero per-step `cuMemAlloc` and AT MOST ONE single 8-byte D2H sync per step.
"""

from __future__ import annotations

import ctypes
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor
from modeltape.train.grad.runtime import (
    CLIP_MOD_KEY,
    DTYPE_CODE,
    MAX_PERSISTENT_CTAS,
    TrainKernelRuntime,
    cdiv,
    decode_stats_bytes,
    extract_grad_tensors,
)


def grad_norm_and_finite(
    params: Sequence[Any],
    *,
    tensors_are_grads: bool = False,
    stream: ctypes.c_void_p | None = None,
    strict_spills: bool = True,
) -> tuple[float, bool]:
    """Compute global L2 gradient norm + NaN/Inf check in 1 GPU launch + 1 single 8-byte D2H sync."""
    grads = extract_grad_tensors(params, tensors_are_grads=tensors_are_grads)
    if not grads:
        return 0.0, True

    rt = TrainKernelRuntime.get(strict_spills=strict_spills)
    st = rt.stream if stream is None else stream
    desc = rt.get_grad_desc(grads)
    if desc.total_chunks <= 0:
        return 0.0, True

    grid_x = min(desc.total_chunks, MAX_PERSISTENT_CTAS)
    rt.drv.memset_async(rt.stats_gpu.ptr, 0, 8, st)
    rt.drv.launch(
        rt.fn(CLIP_MOD_KEY, "mt_multi_grad_norm_sq"),
        (grid_x, 1, 1),
        (256, 1, 1),
        [
            c_ptr(desc.descs_gpu.ptr),
            c_ptr(desc.prefix_gpu.ptr),
            c_i32(desc.num_tensors),
            c_i64(desc.total_chunks),
            c_ptr(rt.stats_gpu.ptr),
            c_ptr(rt.stats_gpu.ptr + 4),
        ],
        st,
    )
    rt.drv.stream_sync(st)
    return decode_stats_bytes(rt.drv.memcpy_d2h(rt.stats_gpu.ptr, 8))


def clip_grad_norm(
    params: Sequence[Any],
    max_norm: float | None = 1.0,
    *,
    eps: float = 1e-6,
    tensors_are_grads: bool = False,
    stream: ctypes.c_void_p | None = None,
    strict_spills: bool = True,
) -> float:
    """Compute global L2 grad norm, check NaN/Inf, and rescale in-place on GPU if `norm > max_norm`.

    Executes back-to-back on GPU (`memset 8B -> mt_multi_grad_norm_sq -> mt_multi_grad_clip_scale`)
    with ZERO per-step allocations and AT MOST ONE single 8-byte `(norm_sq, nf_flags)` D2H sync!
    If any gradient element is NaN or Inf, gradients are left untouched and `nan` / `inf` is returned.
    """
    if max_norm is not None and float(max_norm) < 0.0:
        raise ValueError(f"max_norm must be >= 0 or None, got {max_norm}")

    grads = extract_grad_tensors(params, tensors_are_grads=tensors_are_grads)
    if not grads:
        return 0.0

    rt = TrainKernelRuntime.get(strict_spills=strict_spills)
    st = rt.stream if stream is None else stream
    desc = rt.get_grad_desc(grads)
    if desc.total_chunks <= 0:
        return 0.0

    grid_x = min(desc.total_chunks, MAX_PERSISTENT_CTAS)
    rt.drv.memset_async(rt.stats_gpu.ptr, 0, 8, st)
    rt.drv.launch(
        rt.fn(CLIP_MOD_KEY, "mt_multi_grad_norm_sq"),
        (grid_x, 1, 1),
        (256, 1, 1),
        [
            c_ptr(desc.descs_gpu.ptr),
            c_ptr(desc.prefix_gpu.ptr),
            c_i32(desc.num_tensors),
            c_i64(desc.total_chunks),
            c_ptr(rt.stats_gpu.ptr),
            c_ptr(rt.stats_gpu.ptr + 4),
        ],
        st,
    )
    if max_norm is not None:
        rt.drv.launch(
            rt.fn(CLIP_MOD_KEY, "mt_multi_grad_clip_scale"),
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                c_ptr(desc.descs_gpu.ptr),
                c_ptr(desc.prefix_gpu.ptr),
                c_i32(desc.num_tensors),
                c_i64(desc.total_chunks),
                c_ptr(rt.stats_gpu.ptr),
                c_ptr(rt.stats_gpu.ptr + 4),
                c_f32(float(max_norm)),
                c_f32(float(eps)),
            ],
            st,
        )
    rt.drv.stream_sync(st)
    norm, _ = decode_stats_bytes(rt.drv.memcpy_d2h(rt.stats_gpu.ptr, 8))
    return norm


def clip_grad_tensors(
    grads: Sequence[GpuTensor],
    max_norm: float | None = 1.0,
    *,
    eps: float = 1e-6,
    stream: ctypes.c_void_p | None = None,
    strict_spills: bool = True,
) -> float:
    """Clip a sequence of raw gradient `GpuTensor`s directly (without `.grad` indirection)."""
    return clip_grad_norm(
        grads, max_norm=max_norm, eps=eps, tensors_are_grads=True, stream=stream, strict_spills=strict_spills
    )


def single_grad_norm_and_clip(
    g: GpuTensor,
    max_norm: float | None = None,
    *,
    eps: float = 1e-6,
    strict_spills: bool = True,
) -> tuple[float, bool]:
    """Direct single-tensor 256-bit SM121A norm + NaN/Inf + optional clip launch."""
    rt = TrainKernelRuntime.get(strict_spills=strict_spills)
    if g.numel <= 0:
        return 0.0, True
    if g.dtype not in DTYPE_CODE:
        raise TypeError(f"Unsupported dtype {g.dtype!r}")

    vec_w = 16 if g.dtype == "bf16" else 8
    grid_x = min(max(1, cdiv(cdiv(g.numel, vec_w), 256)), MAX_PERSISTENT_CTAS)
    fn_norm = rt.fn(CLIP_MOD_KEY, "mt_train_grad_norm_sq_bf16" if g.dtype == "bf16" else "mt_train_grad_norm_sq_f32")

    rt.drv.memset_async(rt.stats_gpu.ptr, 0, 8, rt.stream)
    rt.drv.launch(
        fn_norm,
        (grid_x, 1, 1),
        (256, 1, 1),
        [c_ptr(g.ptr), c_ptr(rt.stats_gpu.ptr), c_ptr(rt.stats_gpu.ptr + 4), c_i64(g.numel)],
        rt.stream,
    )
    if max_norm is not None:
        fn_clip = rt.fn(
            CLIP_MOD_KEY, "mt_train_grad_clip_scale_bf16" if g.dtype == "bf16" else "mt_train_grad_clip_scale_f32"
        )
        rt.drv.launch(
            fn_clip,
            (grid_x, 1, 1),
            (256, 1, 1),
            [
                c_ptr(g.ptr),
                c_ptr(rt.stats_gpu.ptr),
                c_ptr(rt.stats_gpu.ptr + 4),
                c_i64(g.numel),
                c_f32(float(max_norm)),
                c_f32(float(eps)),
            ],
            rt.stream,
        )
    rt.drv.stream_sync(rt.stream)
    return decode_stats_bytes(rt.drv.memcpy_d2h(rt.stats_gpu.ptr, 8))


@dataclass(frozen=True)
class GradStepReport:
    """Outcome of a guarded clip + optimizer step."""

    grad_norm: float
    is_finite: bool
    stepped: bool
    clipped: bool
    skipped_steps: int
    lr: float | None = None


class NonFiniteGradGuard:
    """Clips gradients on GPU and cleanly skips `optimizer.step()` if any NaN/Inf is detected.

    Zero extra D2H syncs beyond the single 8-byte `(norm_sq, nf_flags)` read in `clip_grad_norm`.
    """

    def __init__(
        self,
        *,
        max_norm: float | None = 1.0,
        eps: float = 1e-6,
        zero_grad_on_skip: bool = True,
        strict_spills: bool = True,
    ) -> None:
        if max_norm is not None and float(max_norm) < 0.0:
            raise ValueError(f"max_norm must be >= 0 or None, got {max_norm}")
        self.max_norm = None if max_norm is None else float(max_norm)
        self.eps = float(eps)
        self.zero_grad_on_skip = bool(zero_grad_on_skip)
        self.strict_spills = bool(strict_spills)
        self.total_steps: int = 0
        self.skipped_steps: int = 0
        self.consecutive_skips: int = 0
        self.last_norm: float = 0.0

    def step(
        self,
        optimizer: Any,
        params: Sequence[Any],
        *,
        param_groups: Sequence[Any] | None = None,
        base_lr: float | None = None,
        scheduler: Any = None,
        sync: bool = True,
    ) -> GradStepReport:
        """Clip grads + verify finiteness on GPU; step optimizer & optional scheduler ONLY if finite."""
        norm = clip_grad_norm(
            params,
            max_norm=self.max_norm,
            eps=self.eps,
            strict_spills=self.strict_spills,
        )
        self.last_norm = norm

        if base_lr is not None:
            eff_lr: float | None = float(base_lr)
        elif scheduler is not None:
            eff_lr = float(scheduler())
        else:
            eff_lr = float(optimizer.lr) if hasattr(optimizer, "lr") else None

        if not math.isfinite(norm):
            self.skipped_steps += 1
            self.consecutive_skips += 1
            if self.zero_grad_on_skip and hasattr(optimizer, "zero_grad"):
                optimizer.zero_grad()
            return GradStepReport(
                grad_norm=norm,
                is_finite=False,
                stepped=False,
                clipped=False,
                skipped_steps=self.skipped_steps,
                lr=eff_lr,
            )

        self.consecutive_skips = 0
        self.total_steps += 1
        step_lr = eff_lr if (base_lr is not None or scheduler is not None) else None
        if param_groups is not None:
            from modeltape.train.param_groups import apply_param_groups_step

            apply_param_groups_step(optimizer, param_groups, base_lr=step_lr, sync=sync)
        else:
            if step_lr is not None:
                optimizer.lr = step_lr
            try:
                optimizer.step(sync=sync)
            except TypeError:
                optimizer.step()

        if scheduler is not None:
            scheduler.step(param_groups=param_groups)

        clipped = (self.max_norm is not None) and (norm > self.max_norm)
        return GradStepReport(
            grad_norm=norm,
            is_finite=True,
            stepped=True,
            clipped=clipped,
            skipped_steps=self.skipped_steps,
            lr=eff_lr,
        )

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_norm": self.max_norm,
            "eps": self.eps,
            "total_steps": self.total_steps,
            "skipped_steps": self.skipped_steps,
            "consecutive_skips": self.consecutive_skips,
            "last_norm": self.last_norm if math.isfinite(self.last_norm) else None,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.total_steps = int(state.get("total_steps", 0))
        self.skipped_steps = int(state.get("skipped_steps", 0))
        self.consecutive_skips = int(state.get("consecutive_skips", 0))
        ln = state.get("last_norm")
        self.last_norm = float(ln) if ln is not None else 0.0
