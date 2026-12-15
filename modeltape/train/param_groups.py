"""Parameter groups (per-group LR, weight decay, no-decay on 1D norms/embeddings, frozen params).

Operates cleanly atop unmodified `QAdafactor` / `QSOAP` optimizers with zero extra GPU syncs
between groups and bit-exact per-parameter step-count / PRNG parity.
"""

from __future__ import annotations

import fnmatch
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from modeltape.runtime.tensor import GpuTensor

_DEFAULT_NORM_PATTERNS: tuple[str, ...] = (
    "*norm*",
    "*bias*",
    "w_out",
    "*.w_out",
    "w_n*",
    "*.w_n*",
    "*_n1",
    "*_n2",
    "*_n3",
    "*_n4",
)

_DEFAULT_EMBED_PATTERNS: tuple[str, ...] = (
    "w_tok",
    "*.w_tok",
    "*embed*",
    "w_pos",
    "*.w_pos",
    "w_eng_tbl",
    "*.w_eng_tbl",
)


@dataclass
class ParamGroup:
    """Single optimizer parameter group with its own LR, WD, LR multiplier, and freeze flag."""

    name: str
    params: list[GpuTensor]
    param_names: list[str]
    lr: float
    wd: float
    lr_scale: float = 1.0
    frozen: bool = False

    def __len__(self) -> int:
        return len(self.params)


def _normalize_patterns(pats: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(pats, str):
        return (pats,) if pats else ()
    return tuple(str(p) for p in pats if p)


def _matches_any(name: str, patterns: Sequence[str]) -> bool:
    for pat in patterns:
        if name == pat or fnmatch.fnmatchcase(name, pat):
            return True
    return False


def _match_override(name: str, overrides: Mapping[str, float] | None) -> float | None:
    if not overrides:
        return None
    if name in overrides:
        return float(overrides[name])
    matched: float | None = None
    best_spec = -1
    for pat, val in overrides.items():
        if fnmatch.fnmatchcase(name, pat):
            # Prefer more specific patterns (more non-wildcard characters); later entry breaks ties
            spec = sum(1 for ch in pat if ch not in "*?[]")
            if spec >= best_spec:
                best_spec = spec
                matched = float(val)
    return matched


def _extract_param_dict(model: Any) -> dict[str, GpuTensor]:
    if hasattr(model, "param_dict") and callable(model.param_dict):
        return dict(model.param_dict())
    if isinstance(model, Mapping):
        return dict(model)
    raise TypeError(f"Expected Model or Mapping[str, GpuTensor], got {type(model).__name__}")


def build_param_groups(
    model: Any,
    *,
    lr: float = 3e-4,
    wd: float = 0.01,
    no_decay_1d: bool = True,
    no_decay_embed: bool = True,
    no_decay_patterns: Sequence[str] | str = (),
    freeze: Sequence[str] | str = (),
    lr_overrides: Mapping[str, float] | None = None,
    wd_overrides: Mapping[str, float] | None = None,
) -> list[ParamGroup]:
    """Partition `model.param_dict()` into clean `ParamGroup`s for LR, WD, and freezing.

    Rules (in precedence order):
      1. `freeze` (exact names or `fnmatch` globs, e.g. `["w_tok", "layers.0.*"]`):
         marked `frozen=True`, `lr=0.0`, `wd=0.0`, skipped entirely in `apply_param_groups_step`.
      2. `wd_overrides`: explicit per-name/glob weight decay overrides.
      3. `no_decay_1d=True`: sets `wd=0.0` on all 1D parameters (`len(p.shape) <= 1`) and
         norm/bias parameters; `no_decay_embed=True`: sets `wd=0.0` on token/position/engram
         embeddings (`w_tok`, `*embed*`, `w_eng_tbl`); `no_decay_patterns`: additional globs.
      4. `lr_overrides`: explicit per-name/glob LR overrides (also sets `lr_scale = eff_lr / lr`
         so dynamic schedules scale override groups proportionally!).
    """
    pdict = _extract_param_dict(model)
    base_lr = float(lr)
    base_wd = float(wd)
    freeze_pats = _normalize_patterns(freeze)
    extra_no_decay = _normalize_patterns(no_decay_patterns)

    buckets: dict[tuple[bool, float, float], tuple[list[GpuTensor], list[str]]] = {}

    for pname, tensor in pdict.items():
        if _matches_any(pname, freeze_pats):
            key = (True, 0.0, 0.0)
        else:
            ov_lr = _match_override(pname, lr_overrides)
            eff_lr = base_lr if ov_lr is None else ov_lr

            ov_wd = _match_override(pname, wd_overrides)
            if ov_wd is not None:
                eff_wd = ov_wd
            else:
                is_no_decay = False
                if no_decay_1d and (len(tensor.shape) <= 1 or _matches_any(pname, _DEFAULT_NORM_PATTERNS)):
                    is_no_decay = True
                if no_decay_embed and _matches_any(pname, _DEFAULT_EMBED_PATTERNS):
                    is_no_decay = True
                if extra_no_decay and _matches_any(pname, extra_no_decay):
                    is_no_decay = True
                eff_wd = 0.0 if is_no_decay else base_wd
            key = (False, eff_lr, eff_wd)

        if key not in buckets:
            buckets[key] = ([], [])
        buckets[key][0].append(tensor)
        buckets[key][1].append(pname)

    groups: list[ParamGroup] = []
    # Deterministic order: active decay -> active no_decay -> custom active -> frozen
    for is_frozen, eff_lr, eff_wd in buckets:
        plist, nlist = buckets[(is_frozen, eff_lr, eff_wd)]
        if is_frozen:
            gname = "frozen"
            scale = 0.0
        else:
            scale = (eff_lr / base_lr) if base_lr > 0.0 else 1.0
            if eff_lr == base_lr and eff_wd == base_wd and eff_wd > 0.0:
                gname = "decay"
            elif eff_lr == base_lr and eff_wd == 0.0:
                gname = "no_decay"
            else:
                gname = f"group_lr={eff_lr:g}_wd={eff_wd:g}"
        groups.append(
            ParamGroup(
                name=gname,
                params=plist,
                param_names=nlist,
                lr=eff_lr,
                wd=eff_wd,
                lr_scale=scale,
                frozen=is_frozen,
            )
        )

    return groups


def trainable_params(groups: Sequence[ParamGroup]) -> list[GpuTensor]:
    """Return flat list of all non-frozen `GpuTensor` parameters across `groups`."""
    out: list[GpuTensor] = []
    for g in groups:
        if not g.frozen:
            out.extend(g.params)
    return out


def frozen_params(groups: Sequence[ParamGroup]) -> list[GpuTensor]:
    """Return flat list of all frozen `GpuTensor` parameters across `groups`."""
    out: list[GpuTensor] = []
    for g in groups:
        if g.frozen:
            out.extend(g.params)
    return out


def set_group_lrs(groups: Sequence[ParamGroup], base_lr: float) -> None:
    """Update every active group's `lr` to `base_lr * group.lr_scale`."""
    blr = float(base_lr)
    for g in groups:
        if not g.frozen:
            g.lr = blr * g.lr_scale


def apply_param_groups_step(
    optimizer: Any,
    groups: Sequence[ParamGroup],
    *,
    base_lr: float | None = None,
    sync: bool = True,
) -> None:
    """Execute one optimizer step across `groups` without modifying `modeltape/optim/*`.

    Guarantees:
      - Frozen groups are never stepped (weights & optimizer states stay bit-identical).
      - Every active group runs with the exact same `t = start_step + 1` (identical bias
        correction, SOAP `precond_freq` refresh cadence, and SR PRNG seed!).
      - Zero inter-group GPU syncs: all active groups enqueue async onto `optimizer.stream`
        with at most ONE final `stream_sync` when `sync=True`.
    """
    active = [g for g in groups if (not g.frozen) and len(g.params) > 0]
    if not active:
        return

    orig_params = optimizer.params
    orig_lr = optimizer.lr
    orig_wd = optimizer.wd
    start_step = int(optimizer.step_count)
    state_map = getattr(optimizer, "_state", None)

    stepped_any = False
    try:
        for g in active:
            if state_map is not None:
                sub_params = [p for p in g.params if id(p) in state_map]
            else:
                sub_params = list(g.params)
            if not sub_params:
                continue

            eff_lr = (float(base_lr) * g.lr_scale) if base_lr is not None else float(g.lr)
            optimizer.params = sub_params
            optimizer.lr = eff_lr
            optimizer.wd = float(g.wd)
            optimizer.step_count = start_step
            try:
                optimizer.step(sync=False)
            except TypeError:
                optimizer.step()
            stepped_any = True
    finally:
        optimizer.params = orig_params
        optimizer.lr = float(base_lr) if base_lr is not None else orig_lr
        optimizer.wd = orig_wd
        optimizer.step_count = start_step + 1 if stepped_any else start_step

    if sync and stepped_any:
        drv = getattr(optimizer, "drv", None)
        stream = getattr(optimizer, "stream", None)
        if drv is not None and stream is not None:
            drv.stream_sync(stream)
