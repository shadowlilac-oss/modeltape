"""Streaming source, `.bin` mmap/fadvise, DDP sharding, exact checkpoint resume & ring-buffer tests."""

from __future__ import annotations

import json
import platform
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape.data import PackedDataLoader, PreTokenizedBinDataset
from tests.data._helpers import (
    _assert_batch_invariants,
    _collect_doc_tokens_by_rank,
    _has_pkg,
    _make_in_memory_rust_tokenizer,
    _verify_exact_resume,
)


# =============================================================================
# 6. Pre-Tokenized .bin (uint16 & uint32, EOS & .idx, POSIX_FADV_DONTNEED)
# =============================================================================
def test_6_pretokenized_bin_and_fadvise() -> None:
    rng = np.random.default_rng(77)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        eos = 50256
        docs_orig = [
            np.append(rng.integers(10, 40000, size=int(L), dtype=np.uint16), np.uint16(eos))
            for L in rng.integers(32, 350, size=200)
        ]
        flat = np.concatenate(docs_orig)
        bin_u16 = tmp_p / "train_u16.bin"
        flat.tofile(bin_u16)

        ds_u16 = PreTokenizedBinDataset(
            bin_u16, dtype="uint16", eos_token_id=eos, fadvise_window_bytes=8192
        )
        with PackedDataLoader(ds_u16, seq_len=512, max_docs=32, copy_batches=True) as loader:
            batches = list(loader)
            fadv = loader.fadvise_stats
        assert sum(b.num_tokens for b in batches) == flat.size
        for b in batches:
            _assert_batch_invariants(b, seq_len=512, max_docs=32, check_pretrain_targets=True)
        if platform.system() == "Linux":
            assert fadv["calls"] > 0 and fadv["bytes_evicted"] > 0, (
                f"Expected POSIX_FADV_DONTNEED calls on Linux: {fadv}"
            )

        # uint32 .bin with explicit .idx offsets
        bin_u32 = tmp_p / "train_u32.bin"
        idx_path = tmp_p / "train_u32.idx"
        docs_u32 = [rng.integers(100, 150000, size=int(L), dtype=np.uint32) for L in rng.integers(40, 200, size=80)]
        offsets = np.zeros(len(docs_u32) + 1, dtype=np.int64)
        np.cumsum([d.size for d in docs_u32], out=offsets[1:])
        np.concatenate(docs_u32).tofile(bin_u32)
        offsets.tofile(idx_path)

        ds_idx = PreTokenizedBinDataset(bin_u32, dtype="uint32", doc_offsets_path=idx_path, fadvise_window_bytes=8192)
        with PackedDataLoader(ds_idx, seq_len=512, max_docs=32, copy_batches=True) as l_idx:
            b_idx = list(l_idx)
        assert sum(b.num_tokens for b in b_idx) == int(offsets[-1])

        # Direct path auto-detection (no EOS -> fixed contiguous windows)
        with PackedDataLoader(bin_u16, seq_len=512, max_docs=8, bin_dtype="uint16", copy_batches=True) as l_auto:
            b_auto = list(l_auto)
        assert sum(b.num_tokens for b in b_auto) == flat.size

    print(f"[PASS] Gate 6: Pre-tokenized .bin (uint16 EOS, uint32 .idx, auto-path, fadvise={fadv})")


# =============================================================================
# 7. DDP / DiLoCo (rank, world_size) Sharding + JSONL / Parquet / HF Datasets
# =============================================================================
def test_7_sharding_and_all_sources() -> None:
    world_size = 4
    unique_docs = [list(range(1000 + i * 20, 1000 + i * 20 + 10 + (i % 15))) for i in range(120)]
    by_rank = _collect_doc_tokens_by_rank(unique_docs, None, world_size=world_size, seq_len=256, max_docs=32)
    flat_seen = [d for rd in by_rank for d in rd]
    assert len(flat_seen) == len(unique_docs), f"Sharding lost/duplicated docs: {len(flat_seen)} vs {len(unique_docs)}"
    assert len(set(flat_seen)) == len(unique_docs), "Duplicate doc across ranks!"
    assert all(len(rd) == 30 for rd in by_rank), f"Unbalanced sharding: {[len(rd) for rd in by_rank]}"

    e0 = _collect_doc_tokens_by_rank(unique_docs, None, world_size=2, seq_len=256, max_docs=32, shuffle=True, seed=99, epoch=0)
    e0_rep = _collect_doc_tokens_by_rank(unique_docs, None, world_size=2, seq_len=256, max_docs=32, shuffle=True, seed=99, epoch=0)
    e1 = _collect_doc_tokens_by_rank(unique_docs, None, world_size=2, seq_len=256, max_docs=32, shuffle=True, seed=99, epoch=1)
    assert e0 == e0_rep, "Shuffled sharding not deterministic!"
    assert e0 != e1, "set_epoch(1) did not change shuffle order!"
    assert set(e1[0]).isdisjoint(set(e1[1])) and len(e1[0]) + len(e1[1]) == len(unique_docs)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        for fi in range(2):
            p = tmp_p / f"part_{fi}.jsonl"
            with open(p, "w", encoding="utf-8") as fh:
                for j in range(40):
                    gid = fi * 40 + j
                    fh.write(json.dumps({"input_ids": [gid + 10, gid + 20, gid + 30, gid + 40]}) + "\n")
        jl_ranks = _collect_doc_tokens_by_rank(tmp_p, None, world_size=4, seq_len=128, max_docs=32)
        jl_all = [d for rd in jl_ranks for d in rd]
        assert len(jl_all) == 80 and len(set(jl_all)) == 80

        tested_extra = ["jsonl"]
        if _has_pkg("pyarrow"):
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            pq_dir = tmp_p / "pq"
            pq_dir.mkdir()
            for fi in range(4):
                tbl = pa.table(
                    {"text": [f"shard {fi} sample {j} with unique payload {fi * 100 + j}" for j in range(30)]}
                )
                pq.write_table(tbl, pq_dir / f"shard_{fi}.parquet")
            simple_tok = lambda s: [abs(hash(w)) % 10000 + 1 for w in s.split()]
            pq_ranks = _collect_doc_tokens_by_rank(pq_dir, simple_tok, world_size=4, seq_len=256, max_docs=32)
            pq_all = [d for rd in pq_ranks for d in rd]
            assert len(pq_all) == 120 and len(set(pq_all)) == 120
            pq_single = _collect_doc_tokens_by_rank(
                pq_dir / "shard_0.parquet", simple_tok, world_size=4, seq_len=256, max_docs=32
            )
            pq_s_all = [d for rd in pq_single for d in rd]
            assert len(pq_s_all) == 30 and len(set(pq_s_all)) == 30
            tested_extra.append("parquet")

        if _has_pkg("datasets"):
            import datasets  # type: ignore

            tok = _make_in_memory_rust_tokenizer() if _has_pkg("tokenizers") else (lambda s: [ord(c) for c in s])
            hf_ds = datasets.Dataset.from_dict(
                {"text": [f"hf row {i}: streaming fineweb edu sample number {i} end." for i in range(100)]}
            )
            hf_map_ranks = _collect_doc_tokens_by_rank(hf_ds, tok, world_size=4, seq_len=256, max_docs=32)
            assert sum(len(r) for r in hf_map_ranks) == 100 and len(set(d for r in hf_map_ranks for d in r)) == 100

            hf_iter = hf_ds.to_iterable_dataset(num_shards=4)
            hf_it_ranks = _collect_doc_tokens_by_rank(hf_iter, tok, world_size=4, seq_len=256, max_docs=32)
            assert sum(len(r) for r in hf_it_ranks) == 100 and len(set(d for r in hf_it_ranks for d in r)) == 100
            tested_extra.extend(["hf_Dataset", "hf_IterableDataset"])

    print(f"[PASS] Gate 7: Deterministic disjoint/complete (rank, world_size) sharding across sequence + {tested_extra}")


# =============================================================================
# 8. Bit-Exact Resumable state_dict() / load_state_dict() (Async Prefetch ON!)
# =============================================================================
def test_8_resumable_state_dict_bit_exact() -> None:
    rng = np.random.default_rng(4242)
    docs = [rng.integers(5, 8000, size=int(L), dtype=np.int32).tolist() for L in rng.integers(40, 380, size=180)]

    _verify_exact_resume(
        "seq_mid_async",
        lambda: PackedDataLoader(docs, seq_len=512, max_docs=32, pack_buffer_docs=32, prefetch_batches=2, rank=1, world_size=2),
        resume_step=7,
    )
    with PackedDataLoader(docs, seq_len=512, max_docs=32, pack_buffer_docs=32, prefetch_batches=2) as probe:
        total_b = sum(1 for _ in probe)
    _verify_exact_resume(
        "seq_near_eof_async",
        lambda: PackedDataLoader(docs, seq_len=512, max_docs=32, pack_buffer_docs=32, prefetch_batches=2),
        resume_step=total_b - 2,
    )

    _verify_exact_resume(
        "stream_shuffle",
        lambda: PackedDataLoader(
            lambda: iter(docs), seq_len=512, max_docs=32, pack_buffer_docs=32, shuffle_buffer_size=32, prefetch_batches=2
        ),
        resume_step=10,
    )

    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        eos = 9999
        bin_p = tmp_p / "resume.bin"
        np.concatenate([np.append(np.asarray(d, dtype=np.uint16), np.uint16(eos)) for d in docs]).tofile(bin_p)
        _verify_exact_resume(
            "bin_eos_async",
            lambda: PackedDataLoader(
                PreTokenizedBinDataset(bin_p, dtype="uint16", eos_token_id=eos),
                seq_len=512, max_docs=32, pack_buffer_docs=32, prefetch_batches=2,
            ),
            resume_step=9,
        )

        tested = ["seq_mid", "seq_eof", "stream_shuffle", "bin_eos"]
        if _has_pkg("pyarrow"):
            import pyarrow as pa  # type: ignore
            import pyarrow.parquet as pq  # type: ignore

            pq_p = tmp_p / "res.parquet"
            pq.write_table(
                pa.table({"text": [f"doc {i} " + ("alpha beta gamma delta " * (10 + (i % 25))) for i in range(200)]}),
                pq_p,
            )
            simple_tok = lambda s: [abs(hash(w)) % 4096 + 1 for w in s.split()]
            _verify_exact_resume(
                "parquet_async",
                lambda: PackedDataLoader(pq_p, simple_tok, seq_len=512, max_docs=32, pack_buffer_docs=32, prefetch_batches=2),
                resume_step=6,
            )
            tested.append("parquet")

        if _has_pkg("datasets"):
            import datasets  # type: ignore

            tok = _make_in_memory_rust_tokenizer() if _has_pkg("tokenizers") else (lambda s: [ord(c) for c in s])
            base_ds = datasets.Dataset.from_dict(
                {"text": [f"sample {i}: " + ("Blackwell Grace unified memory streaming test. " * (4 + (i % 12))) for i in range(180)]}
            )
            _verify_exact_resume(
                "hf_iterable_async",
                lambda: PackedDataLoader(
                    base_ds.to_iterable_dataset(num_shards=4),
                    tok, seq_len=512, max_docs=32, pack_buffer_docs=32, prefetch_batches=2, rank=0, world_size=2,
                ),
                resume_step=5,
            )
            tested.append("hf_IterableDataset")

    print(f"[PASS] Gate 8: Bit-exact JSON-serializable state_dict() resume with async prefetch ON ({tested})")


# =============================================================================
# 9. Zero-Malloc Ring Buffer Address Reuse & Race-Free Consumer Isolation
# =============================================================================
def test_9_zero_malloc_ring_buffer() -> None:
    rng = np.random.default_rng(999)
    docs = [rng.integers(1, 5000, size=int(L), dtype=np.int32).tolist() for L in rng.integers(64, 300, size=400)]

    with PackedDataLoader(docs, seq_len=512, max_docs=32, pack_buffer_docs=32, prefetch_batches=2, device="cpu") as loader:
        allowed_addrs = set(loader.ring_buffer_addresses())
        assert len(allowed_addrs) == 3, f"Expected 3 pre-allocated ring slots, got {len(allowed_addrs)}"
        seen_addrs = set()
        n_batches = 0
        for b in loader:
            addr = int(b.tokens.ctypes.data)
            assert addr in allowed_addrs, f"Unexpected per-step allocation! addr={addr} not in {allowed_addrs}"
            seen_addrs.add(addr)
            snap = b.tokens.copy()
            if n_batches < 5:
                time.sleep(0.005)
                assert np.array_equal(b.tokens, snap), "DATA RACE: producer overwrote active consumer slot!"
            n_batches += 1
        assert n_batches >= 20
        assert len(seen_addrs) == len(allowed_addrs), "Ring buffer did not rotate across all slots!"

    print(f"[PASS] Gate 9: Zero-malloc ring buffer verified ({n_batches} batches across {len(allowed_addrs)} fixed addresses, 0 races)")


def main() -> None:
    test_6_pretokenized_bin_and_fadvise()
    test_7_sharding_and_all_sources()
    test_8_resumable_state_dict_bit_exact()
    test_9_zero_malloc_ring_buffer()


if __name__ == "__main__":
    main()
