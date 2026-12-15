"""Composable learning-rate and hyperparameter cooldown schedules with JSON state_dict resume.

Zero third-party dependencies (zero PyTorch / TensorFlow / NumPy).
"""

from __future__ import annotations

import json
import math
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any


class Schedule(ABC):
    """Base protocol for deterministic step-indexed scalar schedules."""

    def __init__(self) -> None:
        self.step_count: int = 0

    @abstractmethod
    def value_at(self, step: int) -> float:
        """Pure stateless evaluation of schedule value at 0-based `step`."""
        ...

    def __call__(self, step: int | None = None) -> float:
        return self.value_at(self.step_count if step is None else int(step))

    @property
    def last_value(self) -> float:
        idx = max(0, self.step_count - 1) if self.step_count > 0 else 0
        return self.value_at(idx)

    def step(self, optimizer: Any = None, *, param_groups: Sequence[Any] | None = None) -> float:
        """Evaluate at current `step_count`, advance by 1, and optionally apply to optimizer/groups."""
        val = self.value_at(self.step_count)
        self.step_count += 1
        if optimizer is not None:
            optimizer.lr = val
        if param_groups is not None:
            for g in param_groups:
                if not getattr(g, "frozen", False):
                    scale = float(getattr(g, "lr_scale", 1.0))
                    g.lr = val * scale
        return val

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable state dictionary."""
        ...

    @abstractmethod
    def load_state_dict(self, state: dict[str, Any]) -> None:
        """Restore exact schedule state from a dictionary produced by `state_dict()`."""
        ...

    def to_json(self) -> str:
        return json.dumps(self.state_dict(), separators=(",", ":"))


class WSDSchedule(Schedule):
    """Warmup-Stable-Decay (WSD) schedule (DeepSeek / MiniCPM / Qwen modern LLM default).

    Phases (0-indexed `step`):
      1. Warmup `[0, warmup_steps)`: linear ramp from `warmup_start_lr` to `peak_lr`.
      2. Stable `[warmup_steps, total_steps - decay_steps]`: constant `peak_lr`.
      3. Decay  `(total_steps - decay_steps, total_steps)`: decays from `peak_lr` to `min_lr`
         using `decay_style` in `{"sqrt", "cosine", "linear"}` (default `"sqrt"` = 1 - sqrt(p)).
      4. Post-end `step >= total_steps`: clamps to `min_lr` (or `peak_lr` if `decay_steps == 0`).
    """

    _VALID_DECAY = ("sqrt", "cosine", "linear")

    def __init__(
        self,
        peak_lr: float,
        total_steps: int,
        *,
        warmup_steps: int = 0,
        decay_steps: int = 0,
        min_lr: float = 0.0,
        warmup_start_lr: float = 0.0,
        decay_style: str = "sqrt",
    ) -> None:
        super().__init__()
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        if warmup_steps < 0 or decay_steps < 0:
            raise ValueError(f"warmup_steps ({warmup_steps}) and decay_steps ({decay_steps}) must be >= 0")
        if warmup_steps + decay_steps > total_steps:
            raise ValueError(
                f"warmup_steps ({warmup_steps}) + decay_steps ({decay_steps}) > total_steps ({total_steps})"
            )
        style = decay_style.lower()
        if style not in self._VALID_DECAY:
            raise ValueError(f"decay_style must be one of {self._VALID_DECAY}, got {decay_style!r}")

        self.peak_lr = float(peak_lr)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.decay_steps = int(decay_steps)
        self.min_lr = float(min_lr)
        self.warmup_start_lr = float(warmup_start_lr)
        self.decay_style = style

    @property
    def decay_start(self) -> int:
        return self.total_steps - self.decay_steps

    def value_at(self, step: int) -> float:
        s = max(0, int(step))
        if self.warmup_steps > 0 and s < self.warmup_steps:
            frac = s / self.warmup_steps
            return self.warmup_start_lr + (self.peak_lr - self.warmup_start_lr) * frac

        if self.decay_steps == 0:
            return self.peak_lr

        d_start = self.total_steps - self.decay_steps
        if s <= d_start:
            return self.peak_lr
        if s >= self.total_steps:
            return self.min_lr

        p = (s - d_start) / self.decay_steps
        if self.decay_style == "sqrt":
            mult = 1.0 - math.sqrt(p)
        elif self.decay_style == "cosine":
            mult = 0.5 * (1.0 + math.cos(math.pi * p))
        else:
            mult = 1.0 - p
        return self.min_lr + (self.peak_lr - self.min_lr) * mult

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "WSDSchedule",
            "step_count": self.step_count,
            "peak_lr": self.peak_lr,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "decay_steps": self.decay_steps,
            "min_lr": self.min_lr,
            "warmup_start_lr": self.warmup_start_lr,
            "decay_style": self.decay_style,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("type", "WSDSchedule") != "WSDSchedule":
            raise ValueError(f"Expected WSDSchedule state, got {state.get('type')!r}")
        self.step_count = int(state["step_count"])
        if "peak_lr" in state:
            self.peak_lr = float(state["peak_lr"])
        if "total_steps" in state:
            self.total_steps = int(state["total_steps"])
        if "warmup_steps" in state:
            self.warmup_steps = int(state["warmup_steps"])
        if "decay_steps" in state:
            self.decay_steps = int(state["decay_steps"])
        if "min_lr" in state:
            self.min_lr = float(state["min_lr"])
        if "warmup_start_lr" in state:
            self.warmup_start_lr = float(state["warmup_start_lr"])
        if "decay_style" in state:
            style = str(state["decay_style"]).lower()
            if style not in self._VALID_DECAY:
                raise ValueError(f"Invalid decay_style {style!r}")
            self.decay_style = style


class CosineSchedule(Schedule):
    """Linear warmup followed by exact half-period cosine annealing to `min_lr`."""

    def __init__(
        self,
        peak_lr: float,
        total_steps: int,
        *,
        warmup_steps: int = 0,
        min_lr: float = 0.0,
        warmup_start_lr: float = 0.0,
    ) -> None:
        super().__init__()
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        if warmup_steps < 0 or warmup_steps > total_steps:
            raise ValueError(f"warmup_steps must be in [0, {total_steps}], got {warmup_steps}")
        self.peak_lr = float(peak_lr)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_lr = float(min_lr)
        self.warmup_start_lr = float(warmup_start_lr)

    def value_at(self, step: int) -> float:
        s = max(0, int(step))
        if self.warmup_steps > 0 and s < self.warmup_steps:
            frac = s / self.warmup_steps
            return self.warmup_start_lr + (self.peak_lr - self.warmup_start_lr) * frac
        if s >= self.total_steps:
            return self.min_lr
        decay_span = self.total_steps - self.warmup_steps
        if decay_span <= 0:
            return self.min_lr
        p = (s - self.warmup_steps) / decay_span
        return self.min_lr + 0.5 * (self.peak_lr - self.min_lr) * (1.0 + math.cos(math.pi * p))

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "CosineSchedule",
            "step_count": self.step_count,
            "peak_lr": self.peak_lr,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr": self.min_lr,
            "warmup_start_lr": self.warmup_start_lr,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("type", "CosineSchedule") != "CosineSchedule":
            raise ValueError(f"Expected CosineSchedule state, got {state.get('type')!r}")
        self.step_count = int(state["step_count"])
        if "peak_lr" in state:
            self.peak_lr = float(state["peak_lr"])
        if "total_steps" in state:
            self.total_steps = int(state["total_steps"])
        if "warmup_steps" in state:
            self.warmup_steps = int(state["warmup_steps"])
        if "min_lr" in state:
            self.min_lr = float(state["min_lr"])
        if "warmup_start_lr" in state:
            self.warmup_start_lr = float(state["warmup_start_lr"])


class LinearSchedule(Schedule):
    """Linear warmup followed by exact linear decay to `min_lr`."""

    def __init__(
        self,
        peak_lr: float,
        total_steps: int,
        *,
        warmup_steps: int = 0,
        min_lr: float = 0.0,
        warmup_start_lr: float = 0.0,
    ) -> None:
        super().__init__()
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        if warmup_steps < 0 or warmup_steps > total_steps:
            raise ValueError(f"warmup_steps must be in [0, {total_steps}], got {warmup_steps}")
        self.peak_lr = float(peak_lr)
        self.total_steps = int(total_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_lr = float(min_lr)
        self.warmup_start_lr = float(warmup_start_lr)

    def value_at(self, step: int) -> float:
        s = max(0, int(step))
        if self.warmup_steps > 0 and s < self.warmup_steps:
            frac = s / self.warmup_steps
            return self.warmup_start_lr + (self.peak_lr - self.warmup_start_lr) * frac
        if s >= self.total_steps:
            return self.min_lr
        decay_span = self.total_steps - self.warmup_steps
        if decay_span <= 0:
            return self.min_lr
        p = (s - self.warmup_steps) / decay_span
        return self.min_lr + (self.peak_lr - self.min_lr) * (1.0 - p)

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "LinearSchedule",
            "step_count": self.step_count,
            "peak_lr": self.peak_lr,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr": self.min_lr,
            "warmup_start_lr": self.warmup_start_lr,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("type", "LinearSchedule") != "LinearSchedule":
            raise ValueError(f"Expected LinearSchedule state, got {state.get('type')!r}")
        self.step_count = int(state["step_count"])
        if "peak_lr" in state:
            self.peak_lr = float(state["peak_lr"])
        if "total_steps" in state:
            self.total_steps = int(state["total_steps"])
        if "warmup_steps" in state:
            self.warmup_steps = int(state["warmup_steps"])
        if "min_lr" in state:
            self.min_lr = float(state["min_lr"])
        if "warmup_start_lr" in state:
            self.warmup_start_lr = float(state["warmup_start_lr"])


class PiecewiseSchedule(Schedule):
    """Generic multi-stage cooldown/ramp schedule for MoE `bias_gamma`, MTP weights, or custom LR curves.

    Each knot is `(step, value)` (using `default_mode`) or `(step, value, seg_mode)` where `seg_mode`
    governs interpolation over `[step_i, step_{i+1})` and is one of `{"step", "linear", "cosine"}`.

    Examples:
        # MoE aux-loss-free bias_gamma=0.001 for 90% of training, 0.0 during cooldown:
        bias_gamma = PiecewiseSchedule([(0, 0.001), (90_000, 0.0)], mode="step")
        # MTP weight smooth ramp down:
        mtp_w = PiecewiseSchedule([(0, 0.3, "step"), (50_000, 0.3, "cosine"), (100_000, 0.1, "linear")])
    """

    _VALID_MODES = ("step", "linear", "cosine")

    def __init__(
        self,
        points: Sequence[tuple[int, float] | tuple[int, float, str]],
        *,
        mode: str = "linear",
    ) -> None:
        super().__init__()
        default_m = mode.lower()
        if default_m not in self._VALID_MODES:
            raise ValueError(f"mode must be one of {self._VALID_MODES}, got {mode!r}")
        if not points:
            raise ValueError("PiecewiseSchedule requires at least one (step, value) point")

        norm: list[tuple[int, float, str]] = []
        prev_s = -1
        for pt in points:
            if len(pt) == 2:
                s, v = int(pt[0]), float(pt[1])
                m = default_m
            elif len(pt) == 3:
                s, v, m = int(pt[0]), float(pt[1]), str(pt[2]).lower()
            else:
                raise ValueError(f"Each point must be (step, value) or (step, value, mode), got {pt!r}")
            if m not in self._VALID_MODES:
                raise ValueError(f"Invalid segment mode {m!r}; expected one of {self._VALID_MODES}")
            if s < prev_s:
                raise ValueError(f"PiecewiseSchedule steps must be non-decreasing: {s} < {prev_s}")
            norm.append((s, v, m))
            prev_s = s

        self.default_mode = default_m
        self.points: list[tuple[int, float, str]] = norm

    def value_at(self, step: int) -> float:
        s = int(step)
        pts = self.points
        if s < pts[0][0]:
            return pts[0][1]
        if s >= pts[-1][0]:
            return pts[-1][1]

        # Find rightmost knot with knot_step <= s (handles duplicate-step instant jumps cleanly)
        lo = 0
        hi = len(pts) - 1
        while lo < hi:
            mid = (lo + hi + 1) >> 1
            if pts[mid][0] <= s:
                lo = mid
            else:
                hi = mid - 1

        s0, v0, seg_mode = pts[lo]
        if lo == len(pts) - 1 or s == s0:
            return v0
        s1, v1, _ = pts[lo + 1]
        if seg_mode == "step" or s1 <= s0:
            return v0
        p = (s - s0) / (s1 - s0)
        if seg_mode == "cosine":
            return v1 + 0.5 * (v0 - v1) * (1.0 + math.cos(math.pi * p))
        return v0 + (v1 - v0) * p

    def state_dict(self) -> dict[str, Any]:
        return {
            "type": "PiecewiseSchedule",
            "step_count": self.step_count,
            "default_mode": self.default_mode,
            "points": [[s, v, m] for s, v, m in self.points],
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        if state.get("type", "PiecewiseSchedule") != "PiecewiseSchedule":
            raise ValueError(f"Expected PiecewiseSchedule state, got {state.get('type')!r}")
        self.step_count = int(state["step_count"])
        if "default_mode" in state:
            self.default_mode = str(state["default_mode"]).lower()
        if "points" in state:
            pts = [(int(p[0]), float(p[1]), str(p[2]).lower()) for p in state["points"]]
            self.points = pts


def schedule_from_state_dict(state: dict[str, Any]) -> Schedule:
    """Reconstruct any built-in Schedule instance directly from its JSON state_dict."""
    kind = state.get("type")
    if kind == "WSDSchedule":
        obj: Schedule = WSDSchedule(
            peak_lr=float(state["peak_lr"]),
            total_steps=int(state["total_steps"]),
            warmup_steps=int(state.get("warmup_steps", 0)),
            decay_steps=int(state.get("decay_steps", 0)),
            min_lr=float(state.get("min_lr", 0.0)),
            warmup_start_lr=float(state.get("warmup_start_lr", 0.0)),
            decay_style=str(state.get("decay_style", "sqrt")),
        )
    elif kind == "CosineSchedule":
        obj = CosineSchedule(
            peak_lr=float(state["peak_lr"]),
            total_steps=int(state["total_steps"]),
            warmup_steps=int(state.get("warmup_steps", 0)),
            min_lr=float(state.get("min_lr", 0.0)),
            warmup_start_lr=float(state.get("warmup_start_lr", 0.0)),
        )
    elif kind == "LinearSchedule":
        obj = LinearSchedule(
            peak_lr=float(state["peak_lr"]),
            total_steps=int(state["total_steps"]),
            warmup_steps=int(state.get("warmup_steps", 0)),
            min_lr=float(state.get("min_lr", 0.0)),
            warmup_start_lr=float(state.get("warmup_start_lr", 0.0)),
        )
    elif kind == "PiecewiseSchedule":
        pts = [(int(p[0]), float(p[1]), str(p[2])) for p in state["points"]]
        obj = PiecewiseSchedule(pts, mode=str(state.get("default_mode", "linear")))
    else:
        raise ValueError(f"Unknown schedule type in state_dict: {kind!r}")
    obj.load_state_dict(state)
    return obj
