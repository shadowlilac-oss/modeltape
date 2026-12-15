"""Unified runner for all training plumbing verification gates (local CPU + live GB10)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.train.test_ckpt_logger_eval import (
    test_5_full_checkpoint_and_async_resume,
    test_6_tfevents_logger_and_crc32c,
    test_7_eval_loss_forward_only,
    test_8_plumbing_overhead_benchmark,
)
from tests.train.test_grad_schedule import (
    test_0_zero_forbidden_imports,
    test_1_train_cuda_0_spill_sass_and_shapes,
    test_2_grad_accum_clip_and_nan_guard,
    test_3_schedules_and_json_resume,
    test_4_param_groups_and_freezing,
)
from tests.train.test_trainer import (
    test_9_trainer_cpu_controls_and_divergence,
    test_10_trainer_gpu_e2e_and_auto_resume,
    test_11_trainer_gpu_divergence_and_overhead,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="ModelTape training plumbing verification suite.")
    parser.add_argument("--cpu-only", action="store_true", help="Run only zero-GPU pure-Python gates (0, 3, 6, 9).")
    args = parser.parse_args()

    test_0_zero_forbidden_imports()
    test_3_schedules_and_json_resume()
    test_6_tfevents_logger_and_crc32c()
    test_9_trainer_cpu_controls_and_divergence()

    if not args.cpu_only:
        test_1_train_cuda_0_spill_sass_and_shapes()
        test_2_grad_accum_clip_and_nan_guard()
        test_4_param_groups_and_freezing()
        test_5_full_checkpoint_and_async_resume()
        test_7_eval_loss_forward_only()
        test_8_plumbing_overhead_benchmark()
        test_10_trainer_gpu_e2e_and_auto_resume()
        test_11_trainer_gpu_divergence_and_overhead()

    print("\nALL TRAINING PLUMBING GATES PASSED!")


if __name__ == "__main__":
    main()
