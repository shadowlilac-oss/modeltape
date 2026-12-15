"""Composable, zero-PyTorch, zero-TensorFlow training loop utilities for modeltape."""

from modeltape.train.checkpoint import (
    AsyncCheckpointer,
    find_latest_checkpoint,
    load_checkpoint,
    save_checkpoint,
)
from modeltape.train.eval import EvalResult, eval_loss
from modeltape.train.grad import (
    GradAccumulator,
    GradStepReport,
    NonFiniteGradGuard,
    clear_grad_cache,
    clip_grad_norm,
    clip_grad_tensors,
    grad_norm_and_finite,
    single_grad_norm_and_clip,
)
from modeltape.train.logger import (
    ScalarLogger,
    crc32c,
    masked_crc32c,
    read_tfevents_scalars,
)
from modeltape.train.param_groups import (
    ParamGroup,
    apply_param_groups_step,
    build_param_groups,
    frozen_params,
    set_group_lrs,
    trainable_params,
)
from modeltape.train.schedule import (
    CosineSchedule,
    LinearSchedule,
    PiecewiseSchedule,
    Schedule,
    WSDSchedule,
    schedule_from_state_dict,
)
from modeltape.train.trainer import Trainer

__all__ = [
    # trainer
    "Trainer",
    # grad
    "GradAccumulator",
    "GradStepReport",
    "NonFiniteGradGuard",
    "clear_grad_cache",
    "clip_grad_norm",
    "clip_grad_tensors",
    "grad_norm_and_finite",
    "single_grad_norm_and_clip",
    # schedule
    "Schedule",
    "WSDSchedule",
    "CosineSchedule",
    "LinearSchedule",
    "PiecewiseSchedule",
    "schedule_from_state_dict",
    # param_groups
    "ParamGroup",
    "build_param_groups",
    "apply_param_groups_step",
    "set_group_lrs",
    "trainable_params",
    "frozen_params",
    # checkpoint
    "save_checkpoint",
    "load_checkpoint",
    "AsyncCheckpointer",
    "find_latest_checkpoint",
    # logger
    "ScalarLogger",
    "crc32c",
    "masked_crc32c",
    "read_tfevents_scalars",
    # eval
    "EvalResult",
    "eval_loss",
]
