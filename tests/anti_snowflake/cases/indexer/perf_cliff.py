"""Sparse Indexer & KL roofline-normalized training perf-cliff matrix (T=1024..128K, NO decode T=16/64)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tests.anti_snowflake.cases.attn.reference import make_gather_indices
from tests.anti_snowflake.cases.indexer.reference import (
    gb10_indexer_roofline_tf,
    gb10_kl_dense_roofline_tf,
    gb10_kl_sparse_roofline_tf,
)
from tests.anti_snowflake.harness import RooflineRow, cleanup, rec_roofline_group
from tests.bench.runner import SingleOpRunner


@dataclass(frozen=True)
class IdxCliffSpec:
    label: str
    T: int
    H_I: int
    D_I: int
    top_k: int
    prec: str
    pool_size: int = 1


@dataclass(frozen=True)
class KlSparseCliffSpec:
    label: str
    T: int
    H_I: int
    D_I: int
    K_sp: int


@dataclass(frozen=True)
class KlDenseCliffSpec:
    label: str
    T: int
    H_I: int
    D_I: int
    H_q: int
    H_k: int
    D_k: int
    window: int = 0


def _build_idx_cliff_specs() -> list[IdxCliffSpec]:
    return [
        # --- sp4_nvfp4 (8 training shapes: T=1024..65536) ---
        IdxCliffSpec("canon 4K H64 D128 K2K", 4096, 64, 128, 2048, "sp4_nvfp4"),
        IdxCliffSpec("T=1024 H64 D128 K256", 1024, 64, 128, 256, "sp4_nvfp4"),
        IdxCliffSpec("T=3000 H64 D128 K512", 3000, 64, 128, 512, "sp4_nvfp4"),
        IdxCliffSpec("8K H32 D128 K2K", 8192, 32, 128, 2048, "sp4_nvfp4"),
        IdxCliffSpec("8K H16 D256 K512", 8192, 16, 256, 512, "sp4_nvfp4"),
        IdxCliffSpec("16K H64 D128 K2K", 16384, 64, 128, 2048, "sp4_nvfp4"),
        IdxCliffSpec("32K H32 D128 K2K", 32768, 32, 128, 2048, "sp4_nvfp4"),
        IdxCliffSpec("64K H16 D128 K4K", 65536, 16, 128, 4096, "sp4_nvfp4"),
        # --- nvfp4 (7 training shapes: T=1024..32768) ---
        IdxCliffSpec("canon 4K H64 D128 K2K", 4096, 64, 128, 2048, "nvfp4"),
        IdxCliffSpec("T=1024 H32 D64 K256", 1024, 32, 64, 256, "nvfp4"),
        IdxCliffSpec("T=3000 H32 D128 K512", 3000, 32, 128, 512, "nvfp4"),
        IdxCliffSpec("8K H64 D64 K2K", 8192, 64, 64, 2048, "nvfp4"),
        IdxCliffSpec("8K H16 D256 K512", 8192, 16, 256, 512, "nvfp4"),
        IdxCliffSpec("16K H64 D128 K2K", 16384, 64, 128, 2048, "nvfp4"),
        IdxCliffSpec("32K H32 D128 K2K", 32768, 32, 128, 2048, "nvfp4"),
        # --- mxfp8 (6 training shapes: T=1024..32768) ---
        IdxCliffSpec("canon 4K H64 D128 K2K", 4096, 64, 128, 2048, "mxfp8"),
        IdxCliffSpec("T=1024 H32 D64 K256", 1024, 32, 64, 256, "mxfp8"),
        IdxCliffSpec("T=3000 H32 D128 K512", 3000, 32, 128, 512, "mxfp8"),
        IdxCliffSpec("8K H32 D256 K512", 8192, 32, 256, 512, "mxfp8"),
        IdxCliffSpec("16K H32 D128 K2K", 16384, 32, 128, 2048, "mxfp8"),
        IdxCliffSpec("32K H16 D128 K2K", 32768, 16, 128, 2048, "mxfp8"),
        # --- hire_c2f (5 training shapes: T=8192..131072) ---
        IdxCliffSpec("canon 16K H64 D128 K2K", 16384, 64, 128, 2048, "hire_c2f", pool_size=16),
        IdxCliffSpec("8K H32 D128 K512", 8192, 32, 128, 512, "hire_c2f", pool_size=16),
        IdxCliffSpec("32K H32 D128 K2K", 32768, 32, 128, 2048, "hire_c2f", pool_size=16),
        IdxCliffSpec("64K H32 D128 K2K", 65536, 32, 128, 2048, "hire_c2f", pool_size=16),
        IdxCliffSpec("128K H32 D128 K4K", 131072, 32, 128, 4096, "hire_c2f", pool_size=16),
    ]


def _build_kl_sparse_cliff_specs() -> list[KlSparseCliffSpec]:
    return [
        KlSparseCliffSpec("canon 4K H32 D128 K512", 4096, 32, 128, 512),
        KlSparseCliffSpec("T=1024 H32 D64 K256", 1024, 32, 64, 256),
        KlSparseCliffSpec("T=3000 H64 D128 K512", 3000, 64, 128, 512),
        KlSparseCliffSpec("8K H32 D128 K2K", 8192, 32, 128, 2048),
        KlSparseCliffSpec("16K H32 D128 K2K", 16384, 32, 128, 2048),
        KlSparseCliffSpec("32K H16 D64 K2K", 32768, 16, 64, 2048),
    ]


def _build_kl_dense_cliff_specs() -> list[KlDenseCliffSpec]:
    return [
        KlDenseCliffSpec("canon 2K H32 D128", 2048, 32, 128, 32, 8, 128),
        KlDenseCliffSpec("T=1024 H32 D64", 1024, 32, 64, 32, 8, 128),
        KlDenseCliffSpec("T=4096 H32 D128", 4096, 32, 128, 32, 8, 128),
        KlDenseCliffSpec("8K H16 D64 win2K", 8192, 16, 64, 32, 8, 128, window=2048),
        KlDenseCliffSpec("16K H16 D64 win2K", 16384, 16, 64, 32, 8, 128, window=2048),
    ]


def _bench_idx_case(spec: IdxCliffSpec) -> RooflineRow:
    shape = f"T={spec.T},H={spec.H_I},D={spec.D_I},K={spec.top_k}"
    try:
        q_i = torch.randn(spec.T, spec.H_I, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.5
        k_i = torch.randn(spec.T, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.5
        w_i = torch.rand(spec.T, spec.H_I, device="cuda", dtype=torch.bfloat16) * 0.8 + 0.2
        ps_kw = f", pool_size={spec.pool_size}" if spec.pool_size > 1 else ""
        src = (
            f"model CIdx<T={spec.T}, H={spec.H_I}, D={spec.D_I}, K={spec.top_k}>:\n"
            f"    def forward(q: [T, H, D], k: [T, D], w: [T, H]) -> i32[T, K]:\n"
            f'        return sparse_index(q, k, w, top_k=K, precision="{spec.prec}"{ps_kw})\n'
        )
        r = SingleOpRunner(src, enable_autodiff=False)
        try:
            r.set_input("q", q_i)
            r.set_input("k", k_i)
            r.set_input("w", w_i)
            warmup = 1 if spec.T >= 32768 else 2
            iters = 3 if spec.T >= 32768 else 5
            ms = r.time_fwd_ms(warmup, iters)
        finally:
            r.close()
        fl, rf_tf = gb10_indexer_roofline_tf(
            spec.T, spec.H_I, spec.D_I, spec.top_k, spec.prec, pool_size=spec.pool_size,
        )
        tf = fl / (ms * 1e9)
        del q_i, k_i, w_i
        return RooflineRow(spec.label, shape, tf, rf_tf, "TF", ms=ms)
    except Exception as exc:
        return RooflineRow(spec.label, shape, 0.0, 1.0, "TF", err=str(exc))
    finally:
        cleanup()


def _bench_kl_sparse_case(spec: KlSparseCliffSpec) -> RooflineRow:
    shape = f"T={spec.T},H={spec.H_I},D={spec.D_I},K={spec.K_sp}"
    try:
        q_i = torch.randn(spec.T, spec.H_I, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.25
        k_i = torch.randn(spec.T, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.25
        w_i = torch.rand(spec.T, spec.H_I, device="cuda", dtype=torch.bfloat16) * 0.6 + 0.2
        idx = make_gather_indices(spec.T, 1, spec.K_sp, causal=True, idx_3d=False)
        p_t = torch.full((spec.T, spec.K_sp), 1.0 / float(spec.K_sp), device="cuda", dtype=torch.float32)
        src = (
            f"model CKLS<T={spec.T}, H={spec.H_I}, D={spec.D_I}, K={spec.K_sp}>:\n"
            f"    def forward(q: [T, H, D], k: [T, D], w: [T, H], idx: i32[T, K], pt: f32[T, K]) -> f32[]:\n"
            f"        return sparse_index_kl(q, k, w, idx, pt)\n"
        )
        r = SingleOpRunner(src)
        try:
            r.set_input("q", q_i)
            r.set_input("k", k_i)
            r.set_input("w", w_i)
            r.set_input("idx", idx)
            r.set_input("pt", p_t)
            r.init_default_bwd_seeds()
            warmup = 1 if spec.T >= 16384 else 2
            iters = 3 if spec.T >= 16384 else 5
            ms = r.time_fwdbwd_ms(warmup, iters)
        finally:
            r.close()
        fl, rf_tf = gb10_kl_sparse_roofline_tf(spec.T, spec.H_I, spec.D_I, spec.K_sp)
        tf = fl / (ms * 1e9)
        del q_i, k_i, w_i, idx, p_t
        return RooflineRow(spec.label, shape, tf, rf_tf, "TF", ms=ms)
    except Exception as exc:
        return RooflineRow(spec.label, shape, 0.0, 1.0, "TF", err=str(exc))
    finally:
        cleanup()


def _bench_kl_dense_case(spec: KlDenseCliffSpec) -> RooflineRow:
    shape = f"T={spec.T},Hi={spec.H_I},Di={spec.D_I},w={spec.window}"
    try:
        q_i = torch.randn(spec.T, spec.H_I, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.25
        k_i = torch.randn(spec.T, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.25
        w_i = torch.rand(spec.T, spec.H_I, device="cuda", dtype=torch.bfloat16) * 0.6 + 0.2
        q_m = torch.randn(spec.T, spec.H_q, spec.D_k, device="cuda", dtype=torch.bfloat16) * 0.4
        k_m = torch.randn(spec.T, spec.H_k, spec.D_k, device="cuda", dtype=torch.bfloat16) * 0.4
        lse_m = torch.full((spec.T, spec.H_q), math.log2(max(1, spec.window or spec.T)), device="cuda", dtype=torch.float32)
        win_kw = f", window={spec.window}" if spec.window > 0 else ""
        src = (
            f"model CKLD<T={spec.T}, Hi={spec.H_I}, Di={spec.D_I}, Hq={spec.H_q}, Hk={spec.H_k}, Dk={spec.D_k}>:\n"
            f"    def forward(q: [T, Hi, Di], k: [T, Di], w: [T, Hi], lse: f32[T, Hq], "
            f"qm: [T, Hq, Dk], km: [T, Hk, Dk]) -> f32[]:\n"
            f"        return sparse_index_kl(q, k, w, lse, q_main=qm, k_main=km, causal=true{win_kw})\n"
        )
        r = SingleOpRunner(src)
        try:
            r.set_input("q", q_i)
            r.set_input("k", k_i)
            r.set_input("w", w_i)
            r.set_input("lse", lse_m)
            r.set_input("qm", q_m)
            r.set_input("km", k_m)
            r.init_default_bwd_seeds()
            warmup = 1 if spec.T >= 4096 else 2
            iters = 3 if spec.T >= 4096 else 4
            ms = r.time_fwdbwd_ms(warmup, iters)
        finally:
            r.close()
        fl, rf_tf = gb10_kl_dense_roofline_tf(
            spec.T, spec.H_I, spec.D_I, spec.H_q, spec.H_k, spec.D_k, window=spec.window,
        )
        tf = fl / (ms * 1e9)
        del q_i, k_i, w_i, q_m, k_m, lse_m
        return RooflineRow(spec.label, shape, tf, rf_tf, "TF", ms=ms)
    except Exception as exc:
        return RooflineRow(spec.label, shape, 0.0, 1.0, "TF", err=str(exc))
    finally:
        cleanup()


def cliff_indexer() -> None:
    idx_specs = _build_idx_cliff_specs()
    sp_specs = _build_kl_sparse_cliff_specs()
    dn_specs = _build_kl_dense_cliff_specs()
    total = len(idx_specs) + len(sp_specs) + len(dn_specs)
    print(f"\n=== [PERF-CLIFF 6] Sparse Indexer & KL Roofline Matrix ({total} training cases: T=1024..128K) ===")
    torch.manual_seed(806)

    groups: dict[str, list[RooflineRow]] = {}
    for spec in idx_specs:
        groups.setdefault(spec.prec, []).append(_bench_idx_case(spec))
    for prec, rows in groups.items():
        rec_roofline_group("indexer", f"Idx-{prec}", rows)

    rec_roofline_group("indexer", "KL-Sparse", [_bench_kl_sparse_case(s) for s in sp_specs])
    rec_roofline_group("indexer", "KL-Dense", [_bench_kl_dense_case(s) for s in dn_specs])
