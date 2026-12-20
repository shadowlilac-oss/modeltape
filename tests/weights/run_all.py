"""Runner for the complete 12-test CPU + Live GB10 (SM121A) WeightLoader & SafeTensors suite."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.weights.fixtures import has_cuda_gpu, np
from tests.weights.test_cache_export_gpu import run_cache_export_gpu_tests
from tests.weights.test_loader_gpu import run_loader_gpu_tests
from tests.weights.test_safetensors_expr import run_cpu_tests


def main() -> None:
    run_cpu_tests()

    run_gpu = ("--gpu" in sys.argv) or (("--cpu-only" not in sys.argv) and (np is not None) and has_cuda_gpu())
    if not run_gpu:
        print("\n[INFO] Skipping GPU suite (run on GB10 with numpy + SM121A CUDA Driver for full GPU suite).")
        return

    print("\n--- Running Live GB10 SM121A GPU WeightLoader Suite ---")
    run_loader_gpu_tests()
    run_cache_export_gpu_tests()
    print("\n============================================================")
    print("ALL WEIGHT LOADER + SCALESWEEP + CALIB + CACHE TESTS PASSED!")
    print("============================================================")


if __name__ == "__main__":
    main()
