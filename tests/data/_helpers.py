"""Shared test helpers, invariant assertions, and resume verification utilities for `tests/data/`."""

from __future__ import annotations

import ctypes
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape.data import IGNORE_INDEX, PackedBatch, PackedDataLoader


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _has_cuda() -> bool:
    try:
        from modeltape.runtime.cuda_driver import CudaDriver

        CudaDriver.get()
        return True
    except Exception:
        return False


def _has_sm121() -> bool:
    try:
        from modeltape.runtime.cuda_driver import CudaDriver

        drv = CudaDriver.get()
        fn = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int)(
            ("cuDeviceGetAttribute", drv.lib)
        )
        maj, mn = ctypes.c_int(0), ctypes.c_int(0)
        if fn(ctypes.byref(maj), 75, drv.device) != 0:
            return False
        if fn(ctypes.byref(mn), 76, drv.device) != 0:
            return False
        return (maj.value, mn.value) >= (12, 0)
    except Exception:
        return False


def _make_in_memory_rust_tokenizer(vocab_size: int = 2048):
    """Train a fast real Rust ByteLevel BPE tokenizer completely offline (zero network)."""
    from tokenizers import Tokenizer  # type: ignore
    from tokenizers.models import BPE  # type: ignore
    from tokenizers.pre_tokenizers import ByteLevel  # type: ignore
    from tokenizers.trainers import BpeTrainer  # type: ignore

    tok = Tokenizer(BPE(unk_token="<unk>"))
    tok.pre_tokenizer = ByteLevel(add_prefix_space=False)
    trainer = BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=1,
        special_tokens=["<pad>", "<unk>", "<s>", "</s>"],
        initial_alphabet=ByteLevel.alphabet(),
    )
    corpus = [
        "The NVIDIA Grace Blackwell GB10 architecture combines 20 ARM Neoverse cores with coherent unified LPDDR5X memory.",
        "Padding-free sequence packing with Best-Fit Decreasing achieves over 99 percent token utilization without cross-document leakage.",
        "def attention(q, k, v, cu_seqlens): return flash_varlen(q, k, v, cu_seqlens, causal=True)",
        "User: Explain causal language modeling with supervised fine-tuning loss masking.\nAssistant: Prompt tokens receive target -100 while completion tokens receive shifted next-token IDs.",
        "Distributed training with DDP and DiLoCo shards Parquet and streaming datasets deterministically across ranks with resumable checkpoints.",
    ] * 20
    tok.train_from_iterator(corpus, trainer=trainer)
    return tok


def _assert_batch_invariants(
    batch: PackedBatch,
    *,
    seq_len: int,
    max_docs: int,
    pad_token_id: int = 0,
    ignore_index: int = IGNORE_INDEX,
    check_pretrain_targets: bool = False,
) -> None:
    b = batch.to_numpy() if batch.is_gpu else batch
    assert b.tokens.shape == (seq_len,) and b.tokens.dtype == np.int32 and b.tokens.flags.c_contiguous
    assert b.targets.shape == (seq_len,) and b.targets.dtype == np.int32 and b.targets.flags.c_contiguous
    assert b.pos.shape == (seq_len,) and b.pos.dtype == np.int32 and b.pos.flags.c_contiguous
    assert b.cu_seqlens.shape == (max_docs + 1,) and b.cu_seqlens.dtype == np.int32 and b.cu_seqlens.flags.c_contiguous

    cu = b.cu_seqlens
    assert cu[0] == 0, f"cu_seqlens[0] must be 0, got {cu[0]}"
    assert cu[-1] == seq_len, f"cu_seqlens[-1] must be {seq_len}, got {cu[-1]}"
    assert np.all(cu[1:] >= cu[:-1]), f"cu_seqlens not monotonic: {cu}"

    used = b.num_tokens
    assert 0 < used <= seq_len
    assert 1 <= b.num_docs <= max_docs

    for d in range(b.num_docs):
        s = int(cu[d])
        e = int(cu[d + 1]) if not (max_docs == 1 and used < seq_len) else used
        assert s < e <= used
        expected_pos = np.arange(e - s, dtype=np.int32)
        assert np.array_equal(b.pos[s:e], expected_pos), f"pos mismatch in doc {d}: [{s},{e})"
        # ZERO cross-doc target leak: last token of EVERY doc MUST have target = -100
        assert int(b.targets[e - 1]) == ignore_index, f"Cross-doc target leak at doc {d} end {e - 1}: {b.targets[e - 1]}"
        if check_pretrain_targets and (e - s) > 1:
            assert np.array_equal(b.targets[s : e - 1], b.tokens[s + 1 : e]), f"Target shift mismatch in doc {d}"

    if used < seq_len:
        assert np.all(b.tokens[used:] == pad_token_id), "Slack tokens must equal pad_token_id"
        assert np.all(b.targets[used:] == ignore_index), "Slack targets must equal ignore_index"
        assert np.array_equal(b.pos[used:], np.arange(seq_len - used, dtype=np.int32)), "Slack pos must reset at 0"
        if max_docs >= 2:
            assert int(cu[b.num_docs]) == used, f"Slack must be isolated from last real doc: cu={cu}, used={used}"
            assert np.all(cu[b.num_docs + 1 :] == seq_len), f"Trailing unused cu slots must equal T={seq_len}"
    else:
        assert int(cu[b.num_docs]) == seq_len
        assert np.all(cu[b.num_docs :] == seq_len)

    unpacked = dict(**b)
    assert set(unpacked.keys()) == {"tokens", "targets", "pos", "cu_seqlens"}


def _collect_doc_tokens_by_rank(source, tokenizer, *, world_size: int, **kw) -> list[list[tuple[int, ...]]]:
    per_rank: list[list[tuple[int, ...]]] = []
    for r in range(world_size):
        with PackedDataLoader(
            source, tokenizer, rank=r, world_size=world_size, copy_batches=True, **kw
        ) as loader:
            rank_docs: list[tuple[int, ...]] = []
            for b in loader:
                for d in range(b.num_docs):
                    s, e = int(b.cu_seqlens[d]), int(b.cu_seqlens[d + 1])
                    rank_docs.append(tuple(b.tokens[s:e].tolist()))
            per_rank.append(rank_docs)
    return per_rank


def _verify_exact_resume(name: str, make_loader, resume_step: int) -> None:
    with make_loader() as ref_loader:
        ref_batches = [b.clone() for b in ref_loader]
    assert len(ref_batches) > resume_step + 1, f"{name}: only {len(ref_batches)} batches, need > {resume_step + 1}"

    with make_loader() as part1:
        got_part1 = []
        for idx, b in enumerate(part1):
            got_part1.append(b.clone())
            if idx + 1 == resume_step:
                break
        ckpt_json = json.dumps(part1.state_dict())

    ckpt = json.loads(ckpt_json)
    with make_loader() as part2:
        part2.load_state_dict(ckpt)
        got_part2 = [b.clone() for b in part2]

    combined = got_part1 + got_part2
    assert len(combined) == len(ref_batches), (
        f"{name} resume count mismatch: {len(got_part1)} + {len(got_part2)} != {len(ref_batches)}"
    )
    for i, (a, b) in enumerate(zip(ref_batches, combined)):
        assert np.array_equal(a.tokens, b.tokens), f"{name}: tokens mismatch at batch {i}"
        assert np.array_equal(a.targets, b.targets), f"{name}: targets mismatch at batch {i}"
        assert np.array_equal(a.pos, b.pos), f"{name}: pos mismatch at batch {i}"
        assert np.array_equal(a.cu_seqlens, b.cu_seqlens), f"{name}: cu_seqlens mismatch at batch {i}"
