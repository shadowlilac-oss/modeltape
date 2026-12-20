"""Sparse Indexer functional & adversarial stress suite (24 cases across all 4 engines, T=1..128K)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tests.anti_snowflake.cases.indexer.reference import verify_sparse_index_rows
from tests.anti_snowflake.cases.linear.reference import make_uneven_cu_perf
from tests.anti_snowflake.harness import run_case
from tests.bench.runner import SingleOpRunner


@dataclass(frozen=True)
class IndexStressSpec:
    name: str
    T: int
    H_I: int
    D_I: int
    top_k: int
    prec: str
    act: str = "relu"
    pool_size: int = 1
    use_w: bool = True
    causal: bool = True
    cu_list: tuple[int, ...] | None = None
    uneven_docs: int = 0


def _build_index_specs() -> list[IndexStressSpec]:
    rag_131 = (0, 1, 1, 18, 19, 73, 131, 131, 131)
    rag_pad = (0, 1, 1, 18, 19, 73, 131, 131, 165)
    return [
        # Tiny/odd T & T < top_k & varied H_I / D_I across all engines
        IndexStressSpec("Idx sp4 T=1<K D32 H4", 1, 4, 32, 4, "sp4_nvfp4"),
        IndexStressSpec("Idx nvfp4 T=7<K D48 H8", 7, 8, 48, 17, "nvfp4"),
        IndexStressSpec("Idx mxfp8 T=17 K=1 D64 H8", 17, 8, 64, 1, "mxfp8"),
        IndexStressSpec("Idx nvfp4 T=63 K17 D80 H16", 63, 16, 80, 17, "nvfp4"),
        IndexStressSpec("Idx sp4 T=131 K64 D96 H32", 131, 32, 96, 64, "sp4_nvfp4"),
        IndexStressSpec("Idx mxfp8 T=131 K64 D192 H16", 131, 16, 192, 64, "mxfp8"),
        IndexStressSpec("Idx sp4 T=131 K64 D256 H16", 131, 16, 256, 64, "sp4_nvfp4"),
        IndexStressSpec("Idx nvfp4 T=131 K64 D256 H32", 131, 32, 256, 64, "nvfp4"),
        # Activations (linear, abs, silu), omitted w_i, non-causal
        IndexStressSpec("Idx nvfp4 T=131 act=linear", 131, 16, 128, 32, "nvfp4", act="linear"),
        IndexStressSpec("Idx mxfp8 T=131 act=abs", 131, 16, 128, 32, "mxfp8", act="abs"),
        IndexStressSpec("Idx sp4 T=131 act=silu", 131, 16, 128, 32, "sp4_nvfp4", act="silu"),
        IndexStressSpec("Idx nvfp4 T=131 no_w_i", 131, 16, 64, 32, "nvfp4", use_w=False),
        IndexStressSpec("Idx mxfp8 T=131 noncausal", 131, 16, 128, 32, "mxfp8", causal=False),
        # KPool (pool_size=4, 16)
        IndexStressSpec("Idx nvfp4 T=513 kpool=4", 513, 16, 128, 32, "nvfp4", pool_size=4),
        IndexStressSpec("Idx mxfp8 T=513 kpool=16", 513, 32, 64, 16, "mxfp8", pool_size=16),
        # Ragged cu_seqlens (1-tok + empty docs + trailing pad cu[-1] < T)
        IndexStressSpec("Idx nvfp4 T=131 ragged 1tok", 131, 16, 128, 32, "nvfp4", cu_list=rag_131),
        IndexStressSpec("Idx mxfp8 T=193 ragged pad<T", 193, 16, 128, 32, "mxfp8", cu_list=rag_pad),
        # HiRE coarse-to-fine (small & ragged)
        IndexStressSpec("Idx hire_c2f T=513 K64 D128", 513, 32, 128, 64, "hire_c2f", pool_size=16),
        IndexStressSpec("Idx hire_c2f T=513 ragged abs", 513, 16, 64, 64, "hire_c2f", act="abs", pool_size=16, uneven_docs=4),
        # Real 2026 long-context scale (16K, 32K, 64K, 128K) across all 4 engines
        IndexStressSpec("Idx sp4 T=16384 K2048 H64", 16384, 64, 128, 2048, "sp4_nvfp4"),
        IndexStressSpec("Idx nvfp4 T=32768 K2048 H32", 32768, 32, 128, 2048, "nvfp4"),
        IndexStressSpec("Idx mxfp8 T=32768 K512 D256", 32768, 16, 256, 512, "mxfp8"),
        IndexStressSpec("Idx hire_c2f T=65536 K2048", 65536, 32, 128, 2048, "hire_c2f", pool_size=16),
        IndexStressSpec("Idx hire_c2f T=131072 K4096", 131072, 32, 128, 4096, "hire_c2f", pool_size=16),
    ]


def _make_indexer_inputs(spec: IndexStressSpec) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    q_i = torch.randn(spec.T, spec.H_I, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.5
    if spec.prec == "hire_c2f":
        # Block-coherent semantic topic + per-token detail so coarse-to-fine pooling & Stage 2 rerank both work
        p = max(spec.pool_size, 16)
        n_blk = (spec.T + p - 1) // p
        blk_k = torch.randn(n_blk, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.6
        k_base = blk_k.repeat_interleave(p, dim=0)[: spec.T]
        k_i = (k_base + torch.randn(spec.T, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.25).to(torch.bfloat16)
    else:
        k_i = torch.randn(spec.T, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.5
    w_i = (torch.rand(spec.T, spec.H_I, device="cuda", dtype=torch.bfloat16) * 0.8 + 0.2) if spec.use_w else None
    return q_i, k_i, w_i


def _build_index_source(spec: IndexStressSpec, cu_len: int) -> str:
    in_args = ["q: [T, H, D]", "k: [T, D]"]
    call_args = ["q", "k"]
    if spec.use_w:
        in_args.append("w: [T, H]")
        call_args.append("w")
    if cu_len > 0:
        in_args.append(f"cu: i32[{cu_len}]")
    kw = [
        f"top_k={spec.top_k}",
        f'precision="{spec.prec}"',
        f'act="{spec.act}"',
        f"causal={'true' if spec.causal else 'false'}",
    ]
    if spec.pool_size > 1:
        kw.append(f"pool_size={spec.pool_size}")
    if cu_len > 0:
        kw.append("cu_seqlens=cu")
    return (
        f"model SfIdx<T={spec.T}, H={spec.H_I}, D={spec.D_I}, K={spec.top_k}>:\n"
        f"    def forward({', '.join(in_args)}) -> i32[T, K]:\n"
        f"        return sparse_index({', '.join(call_args)}, {', '.join(kw)})\n"
    )


def _run_index_case(spec: IndexStressSpec) -> tuple:
    cu_list: list[int] | None = None
    if spec.cu_list is not None:
        cu_list = list(spec.cu_list)
    elif spec.uneven_docs > 0:
        cu_list = make_uneven_cu_perf(spec.T, spec.uneven_docs)

    q_i, k_i, w_i = _make_indexer_inputs(spec)
    cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None
    src = _build_index_source(spec, len(cu_list) if cu_list is not None else 0)

    r = SingleOpRunner(src, enable_autodiff=False)
    try:
        r.set_input("q", q_i)
        r.set_input("k", k_i)
        if w_i is not None:
            r.set_input("w", w_i)
        if cu is not None:
            r.set_input("cu", cu)
        r.run_fwd()
        idx_mt = r.get_out(0)
        cg_ok = r.test_cudagraph() if spec.T <= 32768 else True
        sp = r.max_spills()
    finally:
        r.close()

    is_hire = (
        spec.prec == "hire_c2f"
        and spec.D_I <= 128
        and spec.H_I <= 64
        and spec.T > spec.top_k * 2
    )
    causal_ok, dup_ok, ratio, note = verify_sparse_index_rows(
        idx_mt, q_i, k_i, w_i,
        top_k=spec.top_k, act=spec.act, causal=spec.causal,
        pool_size=spec.pool_size, is_hire=is_hire, cu_list=cu_list,
        max_sample_rows=16 if spec.T >= 16384 else 32,
    )
    ok = (sp == 0) and bool(cg_ok) and causal_ok and dup_ok and (ratio >= 0.95)
    return ratio, sp, cg_ok, ok, f"[{spec.prec}/{spec.act}] {note}"


def stress_sparse_index() -> None:
    specs = _build_index_specs()
    print(f"\n=== [ANTI-SNOWFLAKE 6A] Sparse Indexer Stress ({len(specs)} cases: T=1..128K, 4 engines, 4 acts) ===")
    torch.manual_seed(601)
    for spec in specs:
        shape = f"T={spec.T},H={spec.H_I},D={spec.D_I},K={spec.top_k}"
        run_case("indexer", spec.name, shape, lambda s=spec: _run_index_case(s))
