"""Runner executing all `modeltape.data` unit, streaming, GPU isolation & throughput gates."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tests.data.test_gpu_and_bench import (
    bench_11_gb10_throughput,
    test_10_gb10_gpu_model_fwd_bwd_and_isolation,
)
from tests.data.test_loader_streaming import (
    test_6_pretokenized_bin_and_fadvise,
    test_7_sharding_and_all_sources,
    test_8_resumable_state_dict_bit_exact,
    test_9_zero_malloc_ring_buffer,
)
from tests.data.test_packer import (
    test_1_zero_pytorch_imports,
    test_2_packer_invariants_and_zero_leak,
    test_3_packing_utilization_ge_97_pct,
    test_4_sft_masking_exactness,
    test_5_rust_tokenizer_and_hf_fast_wrapper,
)


def main() -> None:
    test_1_zero_pytorch_imports()
    test_2_packer_invariants_and_zero_leak()
    test_3_packing_utilization_ge_97_pct()
    test_4_sft_masking_exactness()
    test_5_rust_tokenizer_and_hf_fast_wrapper()
    test_6_pretokenized_bin_and_fadvise()
    test_7_sharding_and_all_sources()
    test_8_resumable_state_dict_bit_exact()
    test_9_zero_malloc_ring_buffer()
    test_10_gb10_gpu_model_fwd_bwd_and_isolation()
    bench_11_gb10_throughput()
    print("\nALL DATALOADER GATES PASSED!")


if __name__ == "__main__":
    main()
