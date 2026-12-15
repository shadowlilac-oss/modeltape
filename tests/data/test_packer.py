"""Unit tests for `modeltape.data` zero-PyTorch gate, StreamingBinPacker, SFT masking & Rust tokenizer."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape.data import IGNORE_INDEX, PackedDataLoader, StreamingBinPacker
from tests.data._helpers import (
    _assert_batch_invariants,
    _has_pkg,
    _make_in_memory_rust_tokenizer,
)


# =============================================================================
# 1. Zero PyTorch Import Gate
# =============================================================================
def test_1_zero_pytorch_imports() -> None:
    data_dir = ROOT / "modeltape" / "data"
    py_files = sorted(data_dir.rglob("*.py"))
    assert len(py_files) >= 3
    for py in py_files:
        tree = ast.parse(py.read_text(encoding="utf-8"), filename=str(py))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith("torch"), f"Forbidden torch import in {py}"
            elif isinstance(node, ast.ImportFrom):
                if node.module and node.module.startswith("torch"):
                    raise AssertionError(f"Forbidden torch import in {py}")
    assert "torch" not in sys.modules, "Importing modeltape.data must NEVER import torch!"
    print(f"[PASS] Gate 1: Zero PyTorch imports across {len(py_files)} files in modeltape/data/")


# =============================================================================
# 2. Packer Invariants, Edge Cases & Zero Cross-Doc Target Leak
# =============================================================================
def test_2_packer_invariants_and_zero_leak() -> None:
    rng = np.random.default_rng(123)
    lengths = [1, 2, 3, 17, 64, 128, 129, 300, 15, 25, 40, 128, 5, 1, 77, 199]
    docs = [rng.integers(10, 5000, size=L, dtype=np.int32) for L in lengths]

    for strat in ("best_fit", "first_fit"):
        for long_strat in ("split", "truncate", "drop"):
            for max_docs in (1, 2, 4, 32):
                packer = StreamingBinPacker(
                    seq_len=128,
                    max_docs=max_docs,
                    pack_buffer_docs=8,
                    strategy=strat,
                    long_doc_strategy=long_strat,
                    pad_token_id=7,
                )
                batches = list(packer.pack_all(docs))
                assert len(batches) > 0
                for b in batches:
                    _assert_batch_invariants(
                        b, seq_len=128, max_docs=max_docs, pad_token_id=7, check_pretrain_targets=True
                    )
                if long_strat == "split":
                    assert sum(b.num_tokens for b in batches) == sum(lengths)

    # Anti-snowflake extreme shapes: prime seq_len=2777 & max_docs=37, tiny seq_len=1/2, 20K-token doc
    prime_docs = [rng.integers(1, 5000, size=int(L), dtype=np.int32) for L in rng.integers(17, 1900, size=240)]
    prime_docs.append(rng.integers(1, 5000, size=20000, dtype=np.int32))
    p_prime = StreamingBinPacker(seq_len=2777, max_docs=37, pack_buffer_docs=64)
    prime_batches = list(p_prime.pack_all(prime_docs))
    assert p_prime.stats.utilization >= 0.97, f"Prime T=2777 util too low: {p_prime.stats.utilization:.4f}"
    for b in prime_batches:
        _assert_batch_invariants(b, seq_len=2777, max_docs=37, check_pretrain_targets=True)

    for t_tiny in (1, 2):
        p_tiny = StreamingBinPacker(seq_len=t_tiny, max_docs=2, pack_buffer_docs=4)
        tb = list(p_tiny.pack_all([[42], [43], [44], [45]]))
        assert len(tb) >= 2
        for b in tb:
            _assert_batch_invariants(b, seq_len=t_tiny, max_docs=2, check_pretrain_targets=True)
            assert b.num_loss_tokens == 0

    print("[PASS] Gate 2: Packer invariants, zero cross-doc leak, cu_seqlens padding & extreme/prime shapes (T=1,2,128,2777)")


# =============================================================================
# 3. Packing Utilization >= 97% on Realistic Variable-Length Distributions
# =============================================================================
def test_3_packing_utilization_ge_97_pct() -> None:
    rng = np.random.default_rng(2026)
    T, max_docs = 4096, 128
    distributions = {
        "lognormal_fineweb": np.clip(rng.lognormal(mean=6.0, sigma=0.95, size=2000).astype(int), 16, 4096),
        "uniform_64_2048": rng.integers(64, 2048, size=1500),
        "heavy_tail_256_3200": rng.integers(256, 3200, size=1500),
    }

    for name, lens in distributions.items():
        docs = [np.arange(1, L + 1, dtype=np.int32) for L in lens]
        for strat in ("best_fit", "first_fit"):
            packer = StreamingBinPacker(
                seq_len=T, max_docs=max_docs, pack_buffer_docs=128, strategy=strat
            )
            batches = list(packer.pack_all(docs))
            util = packer.stats.utilization
            steady_util = float(np.mean([b.utilization for b in batches[:-4]])) if len(batches) > 6 else util
            assert util >= 0.97, f"{name}/{strat} utilization {util * 100:.2f}% < 97%!"
            for b in batches[:5]:
                _assert_batch_invariants(b, seq_len=T, max_docs=max_docs, check_pretrain_targets=True)
            print(f"       {name:22s} ({strat:9s}): overall={util * 100:.2f}%, steady={steady_util * 100:.2f}%, bins={len(batches)}")
    print("[PASS] Gate 3: Streaming BFD/FFD utilization >= 97% across all variable-length distributions")


# =============================================================================
# 4. SFT Masking Exactness (Single-Turn, Multi-Turn, Text Pairs & Packing)
# =============================================================================
def test_4_sft_masking_exactness() -> None:
    pairs = [
        ([10, 11, 12], [20, 21, 22]),
        ([30, 31], [40, 41, 42, 43]),
        ([50], [60]),
    ]
    with PackedDataLoader(pairs, seq_len=16, max_docs=8, pack_buffer_docs=8, prefetch_batches=0) as loader:
        batches = list(loader)
    assert len(batches) == 1
    b = batches[0]
    _assert_batch_invariants(b, seq_len=16, max_docs=8)
    assert b.num_docs == 3 and b.num_tokens == 14
    assert b.num_loss_tokens == 8, f"Expected 8 SFT loss tokens, got {b.num_loss_tokens}"

    expected_map = {
        (10, 11, 12, 20, 21, 22): (-100, -100, 20, 21, 22, -100),
        (30, 31, 40, 41, 42, 43): (-100, 40, 41, 42, 43, -100),
        (50, 60): (60, -100),
    }
    seen_docs = set()
    for d in range(b.num_docs):
        s, e = int(b.cu_seqlens[d]), int(b.cu_seqlens[d + 1])
        tok_t = tuple(b.tokens[s:e].tolist())
        tgt_t = tuple(b.targets[s:e].tolist())
        assert tok_t in expected_map, f"Unexpected doc tokens {tok_t}"
        assert tgt_t == expected_map[tok_t], f"SFT target mismatch for {tok_t}: got {tgt_t}, expected {expected_map[tok_t]}"
        seen_docs.add(tok_t)
    assert len(seen_docs) == 3

    def multi_turn_fmt(sample: dict) -> tuple[list[int], list[int]]:
        ids: list[int] = []
        mask: list[int] = []
        for role, toks in sample["turns"]:
            ids.extend(toks)
            mask.extend([1 if role == "assistant" else 0] * len(toks))
        return ids, mask

    chat_samples = [
        {"turns": [("user", [1, 2]), ("assistant", [3, 4]), ("user", [5, 6]), ("assistant", [7, 8, 9])]},
    ]
    with PackedDataLoader(chat_samples, format_fn=multi_turn_fmt, seq_len=16, max_docs=4, prefetch_batches=0) as loader:
        b_chat = next(iter(loader))
    _assert_batch_invariants(b_chat, seq_len=16, max_docs=4)
    exp_chat_tgt = [-100, 3, 4, -100, -100, 7, 8, 9, -100]
    assert b_chat.targets[:9].tolist() == exp_chat_tgt, f"Multi-turn SFT mismatch: {b_chat.targets[:9].tolist()}"
    assert b_chat.num_loss_tokens == 5

    if _has_pkg("tokenizers"):
        tok = _make_in_memory_rust_tokenizer()
        eos_id = tok.token_to_id("</s>")
        bos_id = tok.token_to_id("<s>")
        sft_text = [
            {"prompt": "User: What is GB10?\nAssistant:", "completion": " NVIDIA Grace Blackwell."},
            {"prompt": "User: Define packing.\nAssistant:", "completion": " Concatenating docs without padding."},
        ]
        with PackedDataLoader(
            sft_text, tok, seq_len=128, max_docs=8, add_bos=True, add_eos=True, prefetch_batches=1
        ) as loader:
            b_txt = next(iter(loader))
        _assert_batch_invariants(b_txt, seq_len=128, max_docs=8)
        assert b_txt.num_docs == 2
        for d in range(b_txt.num_docs):
            s, e = int(b_txt.cu_seqlens[d]), int(b_txt.cu_seqlens[d + 1])
            seg_tok = b_txt.tokens[s:e]
            seg_tgt = b_txt.targets[s:e]
            assert int(seg_tok[0]) == bos_id
            assert int(np.count_nonzero(seg_tok == bos_id)) == 1, "Double BOS leak in SFT completion!"
            assert int(seg_tok[-1]) == eos_id
            assert int(seg_tgt[-2]) == eos_id
            assert int(seg_tgt[-1]) == IGNORE_INDEX
            assert int(seg_tgt[0]) == IGNORE_INDEX

    print("[PASS] Gate 4: SFT masking exactness (prompt/completion pairs, multi-turn format_fn, Rust text SFT)")


# =============================================================================
# 5. Rust Tokenizer + AutoTokenizer._tokenizer Unwrapping
# =============================================================================
def test_5_rust_tokenizer_and_hf_fast_wrapper() -> None:
    if not _has_pkg("tokenizers"):
        print("[SKIP] Gate 5: tokenizers not installed")
        return

    tok = _make_in_memory_rust_tokenizer()

    class MockAutoTokenizerFast:
        """Mimics transformers.PreTrainedTokenizerFast exposing `._tokenizer` + `eos_token_id`."""

        def __init__(self, rust_tok):
            self._tokenizer = rust_tok
            self.eos_token_id = rust_tok.token_to_id("</s>")

    texts = [
        f"Document {i}: Grace Blackwell GB10 runs 20 ARM cores with Rust encode_batch_fast cleanly."
        for i in range(64)
    ]
    with PackedDataLoader(texts, tok, seq_len=256, max_docs=32, copy_batches=True) as l1:
        b1 = list(l1)
        assert l1._tokenizer.is_rust
    with PackedDataLoader(texts, MockAutoTokenizerFast(tok), seq_len=256, max_docs=32, copy_batches=True) as l2:
        b2 = list(l2)
        assert l2._tokenizer.is_rust

    assert len(b1) == len(b2) and len(b1) > 0
    for x, y in zip(b1, b2):
        assert np.array_equal(x.tokens, y.tokens)
        assert np.array_equal(x.targets, y.targets)
        assert np.array_equal(x.pos, y.pos)
        assert np.array_equal(x.cu_seqlens, y.cu_seqlens)
    print(
        f"[PASS] Gate 5: Rust tokenizer & AutoTokenizer._tokenizer unwrap parity "
        f"({len(b1)} batches, encode_batch_fast={l1._tokenizer.use_encode_batch_fast})"
    )


def main() -> None:
    test_1_zero_pytorch_imports()
    test_2_packer_invariants_and_zero_leak()
    test_3_packing_utilization_ge_97_pct()
    test_4_sft_masking_exactness()
    test_5_rust_tokenizer_and_hf_fast_wrapper()


if __name__ == "__main__":
    main()
