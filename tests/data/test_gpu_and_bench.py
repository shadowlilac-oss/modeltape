"""GB10 CUDA GpuTensor ring-buffer integration, SM121A CUDA-Graph isolation & throughput benchmarks."""

from __future__ import annotations

import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape.data import PackedDataLoader, PreTokenizedBinDataset
from tests._dummy_models import DUMMY_DENSE_GQA
from tests.data._helpers import (
    _has_cuda,
    _has_pkg,
    _has_sm121,
    _make_in_memory_rust_tokenizer,
)


def _check_gpu_ring_parity(docs: list[list[int]], *, seq_len: int, max_docs: int) -> None:
    from modeltape.runtime.tensor import GpuTensor

    with PackedDataLoader(
        docs, seq_len=seq_len, max_docs=max_docs, pack_buffer_docs=32, prefetch_batches=2, device="cpu", copy_batches=True
    ) as l_cpu:
        cpu_ref = list(l_cpu)
    with PackedDataLoader(
        docs, seq_len=seq_len, max_docs=max_docs, pack_buffer_docs=32, prefetch_batches=2, device="cuda"
    ) as l_gpu:
        assert l_gpu.is_gpu and l_gpu.is_pinned
        gpu_addrs = set(l_gpu.ring_buffer_addresses())
        assert len(gpu_addrs) == 3
        seen_gpu_addrs = set()
        gpu_cnt = 0
        for b_gpu, b_ref in zip(l_gpu, cpu_ref):
            assert b_gpu.is_gpu
            assert isinstance(b_gpu.tokens, GpuTensor) and isinstance(b_gpu.targets, GpuTensor)
            assert isinstance(b_gpu.pos, GpuTensor) and isinstance(b_gpu.cu_seqlens, GpuTensor)
            assert b_gpu.tokens.ptr in gpu_addrs, "GPU ring buffer allocated per step!"
            seen_gpu_addrs.add(b_gpu.tokens.ptr)
            b_h = b_gpu.to_numpy()
            assert np.array_equal(b_h.tokens, b_ref.tokens)
            assert np.array_equal(b_h.targets, b_ref.targets)
            assert np.array_equal(b_h.pos, b_ref.pos)
            assert np.array_equal(b_h.cu_seqlens, b_ref.cu_seqlens)
            gpu_cnt += 1
        assert gpu_cnt == len(cpu_ref) and len(seen_gpu_addrs) == 3
    print(f"[PASS] Gate 10a: CUDA pinned-host -> async H2D -> GpuTensor ring parity ({gpu_cnt} batches, 3 fixed GPU ptrs)")


def _check_sm121_gdn_and_isolation(
    rng: np.random.Generator,
    docs: list[list[int]],
    doc_first_1: list[int],
    doc_first_2: list[int],
    doc_second: list[int],
    *,
    T: int,
    V: int,
    max_docs: int,
) -> None:
    from modeltape import Model

    ragged_gdn_tape = f"""
model RaggedGdnLM<D=64, H_k=2, H_v=4, Dh=16, V={V}, T={T}, CU={max_docs + 1}>:
    param w_tok:   [V, D]
    param w_n1:    [D] init="ones"
    param w_q:     [H_k * Dh, D]
    param w_k:     [H_k * Dh, D]
    param w_v:     [H_v * Dh, D]
    param w_g:     [H_v, D]
    param w_beta:  [H_v, D]
    param w_conv:  [H_k * Dh, 4]
    param w_o:     [D, H_v * Dh]
    param w_out:   [D] init="ones"
    param w_lm:    [V, D]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[CU]) -> f32[]:
        x = embed(tokens, w_tok)
        h = rmsnorm(x, w_n1)
        q = silu(conv1d(linear(h, w_q), w_conv, cu_seqlens=cu_seqlens)).view(T, H_k, Dh)
        k = linear(h, w_k).view(T, H_k, Dh)
        v = linear(h, w_v).view(T, H_v, Dh)
        g = -exp(linear(h, w_g))
        beta = sigmoid(linear(h, w_beta))
        o = gdn(q, k, v, g, beta, l2norm=true, cu_seqlens=cu_seqlens).view(T, H_v * Dh)
        x = x + linear(o, w_o)
        x = rmsnorm(x, w_out)
        return ce(x, w_lm, targets, cu_seqlens=cu_seqlens)
"""
    m_gdn = Model.from_source(ragged_gdn_tape, cudagraph=True, strict_spills=True, seed=7)
    gdn_losses = []
    with PackedDataLoader(
        docs, seq_len=T, max_docs=max_docs, pack_buffer_docs=32, prefetch_batches=2, device="cuda"
    ) as loader:
        assert loader.is_gpu and loader.is_pinned
        gpu_addrs = set(loader.ring_buffer_addresses())
        assert len(gpu_addrs) == 3
        for step, batch in enumerate(loader):
            assert batch.is_gpu and batch.tokens.ptr in gpu_addrs
            lv = m_gdn.fwd_bwd(**batch).item()
            assert np.isfinite(lv) and lv > 0.0, f"Invalid GDN loss on step {step}: {lv}"
            gdn_losses.append(lv)
            if step >= 9:
                break
        pstats = loader.pipeline_stats()
        assert pstats["batches_yielded"] == 10 and pstats["utilization"] > 0.90
    m_gdn.close()
    assert len(gdn_losses) == 10

    sft_pairs = [
        (rng.integers(1, V, size=48, dtype=np.int32).tolist(), rng.integers(1, V, size=48, dtype=np.int32).tolist())
        for _ in range(30)
    ]
    m_sft = Model.from_source(ragged_gdn_tape, cudagraph=True, strict_spills=True, seed=9)
    with PackedDataLoader(
        sft_pairs, seq_len=T, max_docs=max_docs, pack_buffer_docs=16, prefetch_batches=2, device="cuda"
    ) as l_sft:
        b_sft = next(iter(l_sft))
        sft_loss = m_sft.fwd_bwd(**b_sft).item()
        assert np.isfinite(sft_loss) and sft_loss > 0.0
    m_sft.close()

    ragged_gdn_out_tape = f"""
model RaggedGdnOut<D=64, H_k=2, H_v=4, Dh=16, V={V}, T={T}, CU={max_docs + 1}>:
    param w_tok:   [V, D]
    param w_n1:    [D] init="ones"
    param w_q:     [H_k * Dh, D]
    param w_k:     [H_k * Dh, D]
    param w_v:     [H_v * Dh, D]
    param w_g:     [H_v, D]
    param w_beta:  [H_v, D]
    param w_conv:  [H_k * Dh, 4]
    param w_o:     [D, H_v * Dh]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[CU]) -> [T, D]:
        x = embed(tokens, w_tok)
        h = rmsnorm(x, w_n1)
        q = silu(conv1d(linear(h, w_q), w_conv, cu_seqlens=cu_seqlens)).view(T, H_k, Dh)
        k = linear(h, w_k).view(T, H_k, Dh)
        v = linear(h, w_v).view(T, H_v, Dh)
        g = -exp(linear(h, w_g))
        beta = sigmoid(linear(h, w_beta))
        o = gdn(q, k, v, g, beta, l2norm=true, cu_seqlens=cu_seqlens).view(T, H_v * Dh)
        return x + linear(o, w_o)
"""
    m_iso = Model.from_source(ragged_gdn_out_tape, cudagraph=False, enable_autodiff=False, strict_spills=True, seed=11)
    with PackedDataLoader([doc_first_1, doc_second], seq_len=T, max_docs=max_docs, pack_buffer_docs=2, device="cuda") as l1:
        o1 = m_iso.forward(**next(iter(l1))).to_numpy()
    with PackedDataLoader([doc_first_2, doc_second], seq_len=T, max_docs=max_docs, pack_buffer_docs=2, device="cuda") as l2:
        o2 = m_iso.forward(**next(iter(l2))).to_numpy()
    m_iso.close()

    diff_first = float(np.max(np.abs(o1[:156] - o2[:156])))
    diff_second = float(np.max(np.abs(o1[156:256] - o2[156:256])))
    assert diff_first > 1e-2, "Expected doc 0 outputs to differ"
    assert diff_second == 0.0, f"CROSS-DOC LEAK into doc 1! max_diff={diff_second}"
    print(
        f"[PASS] Gate 10b: Direct GPU GpuTensor ring -> SM121A RaggedGdnLM CUDA-Graph fwd_bwd() "
        f"(10 steps, loss[0]={gdn_losses[0]:.4f}, SFT loss={sft_loss:.4f}, 0-spill) "
        f"& cross-doc diff={diff_second:.1e} (bit-exact!)"
    )


def _check_sm121_llama_and_attn_isolation(
    docs: list[list[int]],
    doc_first_1: list[int],
    doc_first_2: list[int],
    doc_second: list[int],
    *,
    T: int,
    V: int,
    max_docs: int,
) -> None:
    from modeltape import Model
    from modeltape.runtime.tensor import GpuTensor

    D, H, H_kv, Dh, F_dim, L = 64, 4, 2, 16, 128, 2
    m_llama = Model.from_source(
        DUMMY_DENSE_GQA,
        cudagraph=True, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, MAX_DOCS=0, seed=7,
    )
    losses = []
    with PackedDataLoader(
        docs, seq_len=T, max_docs=max_docs, pack_buffer_docs=32, prefetch_batches=2, device="cuda"
    ) as loader:
        assert loader.is_gpu and loader.is_pinned
        gpu_addrs = set(loader.ring_buffer_addresses())
        assert len(gpu_addrs) == 3
        for step, batch in enumerate(loader):
            assert batch.is_gpu
            assert isinstance(batch.tokens, GpuTensor) and isinstance(batch.targets, GpuTensor)
            assert isinstance(batch.pos, GpuTensor) and isinstance(batch.cu_seqlens, GpuTensor)
            assert batch.tokens.ptr in gpu_addrs, "GPU ring buffer allocated per step!"
            lv = m_llama.fwd_bwd(**batch).item()
            assert np.isfinite(lv) and lv > 0.0, f"Invalid loss on step {step}: {lv}"
            losses.append(lv)
            if step >= 9:
                break
    m_llama.close()
    assert len(losses) == 10

    ragged_tape = f"""
model RaggedPackCheck<D=64, H=4, H_kv=2, Dh=16, V={V}, T={T}, CU={max_docs + 1}>:
    param w_tok: [V, D]
    param w_n:   [D] init="ones"
    param w_q:   [H * Dh, D]
    param w_k:   [H_kv * Dh, D]
    param w_v:   [H_kv * Dh, D]
    param w_o:   [D, H * Dh]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T], cu_seqlens: i32[CU]) -> [T, D]:
        x = embed(tokens, w_tok)
        h = rmsnorm(x, w_n)
        q = linear(h, w_q).view(T, H, Dh)
        k = linear(h, w_k).view(T, H_kv, Dh)
        v = linear(h, w_v).view(T, H_kv, Dh)
        q, k = rope(q, k, pos, theta=10000.0)
        o = attn(q, k, v, causal=true, cu_seqlens=cu_seqlens).view(T, H * Dh)
        return x + linear(o, w_o)
"""
    m_rag2 = Model.from_source(ragged_tape, cudagraph=False, enable_autodiff=False, seed=11)
    with PackedDataLoader([doc_first_1, doc_second], seq_len=T, max_docs=max_docs, pack_buffer_docs=2, device="cuda") as l1:
        o1 = m_rag2.forward(**next(iter(l1))).to_numpy()
    with PackedDataLoader([doc_first_2, doc_second], seq_len=T, max_docs=max_docs, pack_buffer_docs=2, device="cuda") as l2:
        o2 = m_rag2.forward(**next(iter(l2))).to_numpy()
    m_rag2.close()

    diff_first_a = float(np.max(np.abs(o1[:156] - o2[:156])))
    diff_second_a = float(np.max(np.abs(o1[156:256] - o2[156:256])))
    assert diff_first_a > 1e-2, "Expected doc 0 outputs to differ"
    assert diff_second_a == 0.0, f"CROSS-DOC ATTENTION LEAK into doc 1! max_diff={diff_second_a}"
    print(
        f"[PASS] Gate 10c: Direct GPU GpuTensor ring -> Llama3 CUDA-Graph fwd_bwd() (10 steps, loss[0]={losses[0]:.4f}) "
        f"& SM121A ragged Flex-Attn cross-doc diff={diff_second_a:.1e} (bit-exact isolation!)"
    )


# =============================================================================
# 10. GB10 GPU Direct GpuTensor Feed into Model.fwd_bwd() + CUDA Graph Isolation
# =============================================================================
def test_10_gb10_gpu_model_fwd_bwd_and_isolation() -> None:
    if not _has_cuda():
        print("[SKIP] Gate 10: No CUDA GPU on this host (runs on GB10)")
        return

    rng = np.random.default_rng(1337)
    T, V, max_docs = 256, 512, 16
    docs = [rng.integers(1, V, size=int(ln), dtype=np.int32).tolist() for ln in rng.integers(32, 180, size=120)]
    _check_gpu_ring_parity(docs, seq_len=T, max_docs=max_docs)

    if not _has_sm121():
        print("[SKIP] Gate 10b: Non-SM121A GPU on this host (Model.fwd_bwd runs on GB10)")
        return

    doc_first_1 = rng.integers(1, V, size=156, dtype=np.int32).tolist()
    doc_first_2 = rng.integers(1, V, size=156, dtype=np.int32).tolist()
    doc_second = rng.integers(1, V, size=100, dtype=np.int32).tolist()
    _check_sm121_gdn_and_isolation(rng, docs, doc_first_1, doc_first_2, doc_second, T=T, V=V, max_docs=max_docs)
    _check_sm121_llama_and_attn_isolation(docs, doc_first_1, doc_first_2, doc_second, T=T, V=V, max_docs=max_docs)


# =============================================================================
# 11. GB10 20-Core Grace Streaming Throughput & Packing Utilization Benchmark
# =============================================================================
def bench_11_gb10_throughput() -> None:
    if not (_has_pkg("tokenizers") and _has_pkg("pyarrow")):
        print("[SKIP] Gate 11: Full Parquet + Rust tokenizer benchmark requires pyarrow & tokenizers")
        return

    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore

    tok = _make_in_memory_rust_tokenizer(vocab_size=4096)
    rng = np.random.default_rng(2026)

    base_sentences = [
        "NVIDIA Grace Blackwell GB10 unifies twenty ARM cores with coherent LPDDR5X memory for high throughput LLM training. ",
        "Padding-free sequence packing with Best-Fit Decreasing packs variable-length documents at ninety-nine percent efficiency. ",
        "Rust tokenizers release the Python GIL across every Grace core while asynchronous CUDA H2D overlaps with compute. ",
        "Supervised fine-tuning masks prompt targets with negative one hundred while preserving exact next-token completion alignment. ",
        "Resumable streaming dataloaders maintain deterministic sharding across DDP and DiLoCo replicas without page cache bloat. ",
    ]
    n_docs = 8000
    n_repeats = np.clip(rng.lognormal(mean=2.6, sigma=0.85, size=n_docs).astype(int), 2, 140)
    docs_text = [
        "".join(base_sentences[(i + k) % len(base_sentences)] for k in range(int(r)))
        for i, r in enumerate(n_repeats)
    ]

    device = "cuda" if _has_cuda() else "cpu"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = Path(tmp)
        pq_dir = tmp_p / "bench_pq"
        pq_dir.mkdir()
        shard_size = n_docs // 4
        for s in range(4):
            tbl = pa.table({"text": docs_text[s * shard_size : (s + 1) * shard_size]})
            pq.write_table(tbl, pq_dir / f"shard_{s}.parquet")

        _ = tok.encode_batch_fast(docs_text[:64])

        t0 = time.perf_counter()
        total_toks = 0
        total_bins = 0
        with PackedDataLoader(
            pq_dir,
            tok,
            seq_len=4096,
            max_docs=128,
            pack_buffer_docs=128,
            tokenize_batch_size=512,
            prefetch_batches=3,
            device=device,
        ) as loader:
            for b in loader:
                total_toks += b.num_tokens
                total_bins += 1
            util_pq = loader.stats.utilization
            fadv_pq = loader.fadvise_stats
        dt_pq = time.perf_counter() - t0
        tps_pq = total_toks / dt_pq
        assert util_pq >= 0.97, f"Parquet BFD utilization {util_pq * 100:.2f}% < 97%"
        print(
            f"[BENCH 11a] Parquet + 20-core Rust BPE + BFD + {device.upper()} ring: "
            f"{tps_pq / 1e6:.2f} M tok/s ({total_toks:,} toks in {dt_pq:.3f}s, {total_bins} bins, "
            f"util={util_pq * 100:.2f}%, fadvise={fadv_pq})"
        )

        eos = 50256
        bin_lens = np.clip(rng.lognormal(mean=6.0, sigma=0.9, size=25000).astype(int), 32, 3800)
        bin_path = tmp_p / "bench_corpus.bin"
        chunks_u16 = []
        for L in bin_lens:
            arr = rng.integers(10, 40000, size=int(L), dtype=np.uint16)
            arr[-1] = eos
            chunks_u16.append(arr)
        np.concatenate(chunks_u16).tofile(bin_path)

        ds_bin = PreTokenizedBinDataset(
            bin_path, dtype="uint16", eos_token_id=eos, fadvise_window_bytes=8 * 1024 * 1024
        )
        t0 = time.perf_counter()
        bin_toks = 0
        bin_cnt = 0
        with PackedDataLoader(
            ds_bin,
            seq_len=4096,
            max_docs=128,
            pack_buffer_docs=128,
            tokenize_batch_size=512,
            prefetch_batches=3,
            device=device,
        ) as loader:
            for b in loader:
                bin_toks += b.num_tokens
                bin_cnt += 1
            util_bin = loader.stats.utilization
            fadv_bin = loader.fadvise_stats
        dt_bin = time.perf_counter() - t0
        tps_bin = bin_toks / dt_bin
        assert util_bin >= 0.97, f".bin BFD utilization {util_bin * 100:.2f}% < 97%"
        print(
            f"[BENCH 11b] Pre-tokenized .bin mmap + FADV_DONTNEED + BFD + {device.upper()} ring: "
            f"{tps_bin / 1e6:.2f} M tok/s ({bin_toks:,} toks in {dt_bin:.3f}s, {bin_cnt} bins, "
            f"util={util_bin * 100:.2f}%, fadvise_evicted={fadv_bin['bytes_evicted'] / 1e6:.1f} MB)"
        )


def main() -> None:
    test_10_gb10_gpu_model_fwd_bwd_and_isolation()
    bench_11_gb10_throughput()


if __name__ == "__main__":
    main()
