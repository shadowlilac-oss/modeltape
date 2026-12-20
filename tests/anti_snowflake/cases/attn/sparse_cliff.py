"""Gather-Sparse Attention roofline-normalized perf-cliff matrix (training T=512..128K, G=1..128)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tests.anti_snowflake.cases.attn.reference import gather_active_pairs, make_gather_indices
from tests.anti_snowflake.harness import (
    RooflineRow,
    cleanup,
    gb10_gather_attn_roofline_tf,
    rec_roofline_group,
)
from tests.bench.runner import SingleOpRunner


@dataclass(frozen=True)
class SparseCliffSpec:
    label: str
    T: int
    Hq: int
    Hk: int
    Dk: int
    Dv: int
    K_sp: int
    prec: str


def _build_sparse_cliff_specs() -> list[SparseCliffSpec]:
    return [
        SparseCliffSpec("canon 4K G8 K512", 4096, 32, 4, 128, 128, 512, "nvfp4"),
        SparseCliffSpec("T=512 G16 K256", 512, 32, 2, 128, 128, 256, "nvfp4"),
        SparseCliffSpec("T=1024 G8 K512", 1024, 32, 4, 128, 128, 512, "nvfp4"),
        SparseCliffSpec("T=2048 G8 K512", 2048, 32, 4, 128, 128, 512, "nvfp4"),
        SparseCliffSpec("4K G1 MHA D128", 4096, 32, 32, 128, 128, 512, "nvfp4"),
        SparseCliffSpec("4K G4 D64 K512", 4096, 32, 8, 64, 64, 512, "nvfp4"),
        SparseCliffSpec("4K G8 D96 K512", 4096, 32, 4, 96, 96, 512, "nvfp4"),
        SparseCliffSpec("4K G8 asym 128/64", 4096, 32, 4, 128, 64, 512, "nvfp4"),
        SparseCliffSpec("4K G32 D128 K512", 4096, 32, 1, 128, 128, 512, "nvfp4"),
        SparseCliffSpec("4K G64 MLA K512", 4096, 64, 1, 192, 128, 512, "nvfp4"),
        SparseCliffSpec("4K G128 MLA K2K", 4096, 128, 1, 192, 128, 2048, "nvfp4"),
        SparseCliffSpec("4K G16 asym 256/128", 4096, 32, 2, 256, 128, 512, "nvfp4"),
        SparseCliffSpec("4K G16 D256 K512", 4096, 32, 2, 256, 256, 512, "nvfp4"),
        SparseCliffSpec("4K G16 MLA 320/256", 4096, 32, 2, 320, 256, 512, "nvfp4"),
        SparseCliffSpec("4K G16 MLA 512/256", 4096, 16, 1, 512, 256, 512, "nvfp4"),
        SparseCliffSpec("4K G16 d512 K512", 4096, 16, 1, 512, 512, 512, "nvfp4"),
        SparseCliffSpec("4K G32 MLA 576/512", 4096, 32, 1, 576, 512, 512, "nvfp4"),
        SparseCliffSpec("4K G128 MLA 576/512", 4096, 128, 1, 576, 512, 512, "nvfp4"),
        SparseCliffSpec("16K G128 MLA K2K", 16384, 128, 1, 192, 128, 2048, "nvfp4"),
        SparseCliffSpec("32K G16 D128 K2K", 32768, 32, 2, 128, 128, 2048, "nvfp4"),
        SparseCliffSpec("64K G8 D128 K2K", 65536, 32, 4, 128, 128, 2048, "nvfp4"),
        SparseCliffSpec("128K G8 D128 K2K", 131072, 32, 4, 128, 128, 2048, "nvfp4"),
        SparseCliffSpec("128K G16 D128 K4K", 131072, 32, 2, 128, 128, 4096, "nvfp4"),
        SparseCliffSpec("canon 4K G8 K512", 4096, 32, 4, 128, 128, 512, "mxfp8"),
        SparseCliffSpec("4K G128 MLA K2K", 4096, 128, 1, 192, 128, 2048, "mxfp8"),
        SparseCliffSpec("16K G16 D256 K512", 16384, 32, 2, 256, 256, 512, "mxfp8"),
        SparseCliffSpec("64K G8 D128 K2K", 65536, 32, 4, 128, 128, 2048, "mxfp8"),
        SparseCliffSpec("128K G32 D128 K2K", 131072, 32, 1, 128, 128, 2048, "mxfp8"),
        SparseCliffSpec("canon 4K G8 K512", 4096, 32, 4, 128, 128, 512, "bf16"),
        SparseCliffSpec("4K G4 warp D128", 4096, 32, 8, 128, 128, 512, "bf16"),
        SparseCliffSpec("32K G16 D128 K512", 32768, 32, 2, 128, 128, 512, "bf16"),
        SparseCliffSpec("64K G32 MLA K512", 65536, 32, 1, 192, 128, 512, "bf16"),
    ]


def _bench_sparse_cliff_case(spec: SparseCliffSpec) -> RooflineRow:
    shape = f"T={spec.T},{spec.Hq}/{spec.Hk},{spec.Dk}/{spec.Dv},K={spec.K_sp}"
    try:
        q = torch.randn(spec.T, spec.Hq, spec.Dk, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(spec.T, spec.Hk, spec.Dk, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(spec.T, spec.Hk, spec.Dv, device="cuda", dtype=torch.bfloat16) * 0.4
        do = torch.randn(spec.T, spec.Hq, spec.Dv, device="cuda", dtype=torch.bfloat16)
        idx = make_gather_indices(spec.T, spec.Hk, spec.K_sp, causal=True, idx_3d=False)
        src = (
            f"model CGS<T={spec.T}, Hq={spec.Hq}, Hk={spec.Hk}, Dk={spec.Dk}, Dv={spec.Dv}, K={spec.K_sp}>:\n"
            f"    def forward(q: [T, Hq, Dk], k: [T, Hk, Dk], v: [T, Hk, Dv], idx: i32[T, K]) -> [T, Hq, Dv]:\n"
            f'        return attn(q, k, v, causal=true, indices=idx, precision="{spec.prec}")\n'
        )
        r = SingleOpRunner(src)
        try:
            r.set_input("q", q)
            r.set_input("k", k)
            r.set_input("v", v)
            r.set_input("idx", idx)
            r.set_grad_out(do, 0)
            warmup = 1 if spec.T >= 16384 else 2
            iters = 3 if spec.T >= 16384 else 5
            ms = r.time_fwdbwd_ms(warmup, iters)
        finally:
            r.close()

        act_e = gather_active_pairs(spec.T, spec.K_sp, causal=True)
        fb_fl = (2.0 * (spec.Dk + spec.Dv) + 6.0 * spec.Dk + 4.0 * spec.Dv) * spec.Hq * act_e
        tf = fb_fl / (ms * 1e9)
        rf_tf = gb10_gather_attn_roofline_tf(
            spec.T, spec.Hq, spec.Hk, spec.Dk, spec.Dv, spec.K_sp, spec.prec, act_e,
        )
        del q, k, v, do, idx
        return RooflineRow(spec.label, shape, tf, rf_tf, "TF", ms=ms)
    except Exception as exc:
        return RooflineRow(spec.label, shape, 0.0, 1.0, "TF", err=str(exc))
    finally:
        cleanup()


def cliff_sparse_attn() -> None:
    specs = _build_sparse_cliff_specs()
    print(f"\n=== [PERF-CLIFF 4B] Gather-Sparse Roofline Matrix ({len(specs)} cases: T=512..128K, G=1..128, 3 precs) ===")
    torch.manual_seed(805)
    groups: dict[str, list[RooflineRow]] = {}
    for spec in specs:
        groups.setdefault(spec.prec, []).append(_bench_sparse_cliff_case(spec))
    for prec, rows in groups.items():
        rec_roofline_group("attn", f"Gather-{prec}", rows)
