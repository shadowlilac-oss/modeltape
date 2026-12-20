"""Linear Attention roofline-normalized training perf-cliff matrix (T=512..128K, NO decode T=16/64)."""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from tests.anti_snowflake.cases.linear.reference import (
    gb10_conv1d_roofline_gbs,
    gb10_linear_attn_roofline_etf,
    gb10_rmsnorm_gated_roofline_gbs,
    make_uneven_cu_perf,
)
from tests.anti_snowflake.harness import RooflineRow, cleanup, rec_roofline_group
from tests.bench.runner import SingleOpRunner


@dataclass(frozen=True)
class ConvCliffSpec:
    label: str
    T: int
    C: int
    K: int
    n_docs: int = 1


@dataclass(frozen=True)
class RngCliffSpec:
    label: str
    T: int
    H: int
    D: int


@dataclass(frozen=True)
class LaCliffSpec:
    label: str
    mode: str
    T: int
    Hk: int
    Hv: int
    Dk: int
    Dv: int
    l2: bool
    n_docs: int = 1


def _build_conv_specs() -> list[ConvCliffSpec]:
    return [
        ConvCliffSpec("canon 8K C4096 K4", 8192, 4096, 4),
        ConvCliffSpec("T=512 C4096 K4", 512, 4096, 4),
        ConvCliffSpec("T=2777 C2688 K4", 2777, 2688, 4),
        ConvCliffSpec("T=3000 C4096 K4", 3000, 4096, 4),
        ConvCliffSpec("8K C3584 K4", 8192, 3584, 4),
        ConvCliffSpec("8K ragged 8d K4", 8192, 4096, 4, n_docs=8),
        ConvCliffSpec("8K K3", 8192, 4096, 3),
        ConvCliffSpec("64K C4096 K4", 65536, 4096, 4),
    ]


def _build_rng_specs() -> list[RngCliffSpec]:
    return [
        RngCliffSpec("canon 8K 32x128", 8192, 32, 128),
        RngCliffSpec("T=512 32x128", 512, 32, 128),
        RngCliffSpec("T=3000 32x128", 3000, 32, 128),
        RngCliffSpec("8K 64x64", 8192, 64, 64),
        RngCliffSpec("8K 32x96", 8192, 32, 96),
        RngCliffSpec("8K 16x256", 8192, 16, 256),
        RngCliffSpec("64K 32x128", 65536, 32, 128),
    ]


def _build_la_cliff_specs() -> list[LaCliffSpec]:
    return [
        # --- GDN (16 training shapes: T=512..131072, D=64..256, GVA, l2=T/F, uneven ragged 8/16d) ---
        LaCliffSpec("canon 8K 16/16 D128", "gdn", 8192, 16, 16, 128, 128, True),
        LaCliffSpec("T=512 16/16 D128", "gdn", 512, 16, 16, 128, 128, True),
        LaCliffSpec("T=1024 16/16 D128", "gdn", 1024, 16, 16, 128, 128, True),
        LaCliffSpec("T=2777 16/16 D128", "gdn", 2777, 16, 16, 128, 128, True),
        LaCliffSpec("T=3000 16/16 D128", "gdn", 3000, 16, 16, 128, 128, True),
        LaCliffSpec("T=4096 16/16 D128", "gdn", 4096, 16, 16, 128, 128, True),
        LaCliffSpec("8K l2=False D128", "gdn", 8192, 16, 16, 128, 128, False),
        LaCliffSpec("8K ragged 8d D128", "gdn", 8192, 16, 16, 128, 128, True, n_docs=8),
        LaCliffSpec("8K GVA 4->16 D128", "gdn", 8192, 4, 16, 128, 128, True),
        LaCliffSpec("8K D=64 32/32", "gdn", 8192, 32, 32, 64, 64, True),
        LaCliffSpec("8K D=96 16/16", "gdn", 8192, 16, 16, 96, 96, True),
        LaCliffSpec("8K D=256 8/8", "gdn", 8192, 8, 8, 256, 256, True),
        LaCliffSpec("16K 16/16 D128", "gdn", 16384, 16, 16, 128, 128, True),
        LaCliffSpec("32K 16/16 D128", "gdn", 32768, 16, 16, 128, 128, True),
        LaCliffSpec("64K ragged 8d D128", "gdn", 65536, 16, 16, 128, 128, True, n_docs=8),
        LaCliffSpec("128K ragged 16d D128", "gdn", 131072, 16, 16, 128, 128, True, n_docs=16),
        # --- KDA (9 training shapes: T=1024..65536, D=64..128, GVA, l2=T/F, ragged 8d) ---
        LaCliffSpec("canon 8K 16/16 D128", "kda", 8192, 16, 16, 128, 128, True),
        LaCliffSpec("T=1024 16/16 D128", "kda", 1024, 16, 16, 128, 128, True),
        LaCliffSpec("T=3000 16/16 D128", "kda", 3000, 16, 16, 128, 128, True),
        LaCliffSpec("8K l2=False D128", "kda", 8192, 16, 16, 128, 128, False),
        LaCliffSpec("8K ragged 8d D128", "kda", 8192, 16, 16, 128, 128, True, n_docs=8),
        LaCliffSpec("8K GVA 8->16 D128", "kda", 8192, 8, 16, 128, 128, True),
        LaCliffSpec("8K D=64 32/32", "kda", 8192, 32, 32, 64, 64, True),
        LaCliffSpec("32K 16/16 D128", "kda", 32768, 16, 16, 128, 128, True),
        LaCliffSpec("64K ragged 8d D128", "kda", 65536, 16, 16, 128, 128, True, n_docs=8),
        # --- SSD (9 training shapes: T=1024..131072, D=64..256, H=8 parscan, ragged 8/16d) ---
        LaCliffSpec("canon 8K 16/16 D128", "ssd", 8192, 16, 16, 128, 128, False),
        LaCliffSpec("T=1024 16/16 D128", "ssd", 1024, 16, 16, 128, 128, False),
        LaCliffSpec("T=3000 16/16 D128", "ssd", 3000, 16, 16, 128, 128, False),
        LaCliffSpec("8K ragged 8d D128", "ssd", 8192, 16, 16, 128, 128, False, n_docs=8),
        LaCliffSpec("8K H=8 parscan D128", "ssd", 8192, 8, 8, 128, 128, False),
        LaCliffSpec("8K D=64 32/32", "ssd", 8192, 32, 32, 64, 64, False),
        LaCliffSpec("8K D=256 8/8", "ssd", 8192, 8, 8, 256, 256, False),
        LaCliffSpec("32K 16/16 D128", "ssd", 32768, 16, 16, 128, 128, False),
        LaCliffSpec("128K ragged 16d D128", "ssd", 131072, 16, 16, 128, 128, False, n_docs=16),
    ]


def _bench_conv_case(spec: ConvCliffSpec) -> RooflineRow:
    shape = f"T={spec.T},C={spec.C},K={spec.K}"
    try:
        x = torch.randn(spec.T, spec.C, device="cuda", dtype=torch.bfloat16)
        w = torch.randn(spec.C, spec.K, device="cuda", dtype=torch.bfloat16) * 0.2
        dy = torch.randn(spec.T, spec.C, device="cuda", dtype=torch.bfloat16)
        cu = (
            torch.tensor(make_uneven_cu_perf(spec.T, spec.n_docs), device="cuda", dtype=torch.int32)
            if spec.n_docs > 1
            else None
        )
        cu_sig = f", cu: i32[{spec.n_docs + 1}]" if cu is not None else ""
        cu_kw = ", cu_seqlens=cu" if cu is not None else ""
        src = (
            f"model CCV<T={spec.T}, C={spec.C}, K={spec.K}>:\n"
            f"    param w: [C, K]\n"
            f"    def forward(x: [T, C]{cu_sig}) -> [T, C]:\n"
            f"        return silu(conv1d(x, w{cu_kw}))\n"
        )
        r = SingleOpRunner(src)
        try:
            r.set_input("x", x)
            r.set_param("w", w)
            if cu is not None:
                r.set_input("cu", cu)
            r.set_grad_out(dy, 0)
            warmup = 1 if spec.T >= 65536 else 3
            iters = 3 if spec.T >= 65536 else 8
            ms = r.time_fwdbwd_ms(warmup, iters)
        finally:
            r.close()
        bw = (5.0 * spec.T * spec.C * 2.0) / (ms * 1e6)
        rf = gb10_conv1d_roofline_gbs(spec.T, spec.C)
        del x, w, dy, cu
        return RooflineRow(spec.label, shape, bw, rf, "GB/s", ms=ms)
    except Exception as exc:
        return RooflineRow(spec.label, shape, 0.0, 1.0, "GB/s", err=str(exc))
    finally:
        cleanup()


def _bench_rng_case(spec: RngCliffSpec) -> RooflineRow:
    shape = f"T={spec.T},H={spec.H},D={spec.D}"
    try:
        o = torch.randn(spec.T, spec.H, spec.D, device="cuda", dtype=torch.bfloat16)
        z = torch.randn(spec.T, spec.H, spec.D, device="cuda", dtype=torch.bfloat16)
        w = torch.ones(spec.D, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn(spec.T, spec.H, spec.D, device="cuda", dtype=torch.bfloat16)
        src = (
            f"model CRNG<T={spec.T}, H={spec.H}, D={spec.D}>:\n"
            f'    param w: [D] init="ones"\n'
            f"    def forward(o: [T, H, D], z: [T, H, D]) -> [T, H, D]:\n"
            f"        return rmsnorm(o, w) * silu(z)\n"
        )
        r = SingleOpRunner(src)
        try:
            r.set_input("o", o)
            r.set_input("z", z)
            r.set_param("w", w)
            r.set_grad_out(dy, 0)
            warmup = 1 if spec.T >= 65536 else 3
            iters = 3 if spec.T >= 65536 else 8
            ms = r.time_fwdbwd_ms(warmup, iters)
        finally:
            r.close()
        bw = (8.0 * spec.T * spec.H * spec.D * 2.0) / (ms * 1e6)
        rf = gb10_rmsnorm_gated_roofline_gbs(spec.T, spec.H, spec.D)
        del o, z, w, dy
        return RooflineRow(spec.label, shape, bw, rf, "GB/s", ms=ms)
    except Exception as exc:
        return RooflineRow(spec.label, shape, 0.0, 1.0, "GB/s", err=str(exc))
    finally:
        cleanup()


def _bench_la_case(spec: LaCliffSpec) -> RooflineRow:
    shape = f"T={spec.T},{spec.Hk}/{spec.Hv},{spec.Dk}/{spec.Dv}"
    try:
        q = torch.randn(spec.T, spec.Hk, spec.Dk, device="cuda", dtype=torch.bfloat16) * 0.1
        k = torch.randn(spec.T, spec.Hk, spec.Dk, device="cuda", dtype=torch.bfloat16) * 0.1
        v = torch.randn(spec.T, spec.Hv, spec.Dv, device="cuda", dtype=torch.bfloat16) * 0.1
        g_sh = (spec.T, spec.Hv, spec.Dk) if spec.mode == "kda" else (spec.T, spec.Hv)
        g = (-F.softplus(torch.randn(g_sh, device="cuda")) * 0.1).to(torch.bfloat16)
        beta = torch.sigmoid(torch.randn(spec.T, spec.Hv, device="cuda")).to(torch.bfloat16)
        do = torch.randn(spec.T, spec.Hv, spec.Dv, device="cuda", dtype=torch.bfloat16)
        cu = (
            torch.tensor(make_uneven_cu_perf(spec.T, spec.n_docs), device="cuda", dtype=torch.int32)
            if spec.n_docs > 1
            else None
        )
        gt = "[T, Hv, Dk]" if spec.mode == "kda" else "[T, Hv]"
        cu_sig = f", cu: i32[{spec.n_docs + 1}]" if cu is not None else ""
        cu_kw = ", cu_seqlens=cu" if cu is not None else ""
        l2s = "true" if spec.l2 else "false"
        if spec.mode == "ssd":
            src = (
                f"model CLA<T={spec.T}, Hk={spec.Hk}, Hv={spec.Hv}, Dk={spec.Dk}, Dv={spec.Dv}>:\n"
                f"    def forward(q: [T, Hk, Dk], k: [T, Hk, Dk], v: [T, Hv, Dv], g: {gt}{cu_sig}) -> [T, Hv, Dv]:\n"
                f"        return ssd(q, k, v, g, l2norm={l2s}{cu_kw})\n"
            )
        else:
            src = (
                f"model CLA<T={spec.T}, Hk={spec.Hk}, Hv={spec.Hv}, Dk={spec.Dk}, Dv={spec.Dv}>:\n"
                f"    def forward(q: [T, Hk, Dk], k: [T, Hk, Dk], v: [T, Hv, Dv], g: {gt}, "
                f"beta: [T, Hv]{cu_sig}) -> [T, Hv, Dv]:\n"
                f"        return {spec.mode}(q, k, v, g, beta, l2norm={l2s}{cu_kw})\n"
            )
        r = SingleOpRunner(src)
        try:
            r.set_input("q", q)
            r.set_input("k", k)
            r.set_input("v", v)
            r.set_input("g", g)
            if spec.mode != "ssd":
                r.set_input("beta", beta)
            if cu is not None:
                r.set_input("cu", cu)
            r.set_grad_out(do, 0)
            warmup = 1 if spec.T >= 32768 else 2
            iters = 3 if spec.T >= 32768 else 4
            ms = r.time_fwdbwd_ms(warmup, iters)
        finally:
            r.close()
        fl = 6.0 * spec.T * spec.Hv * (2.0 * spec.Dk * spec.Dv + 64.0 * (spec.Dk + spec.Dv))
        etf = fl / (ms * 1e9)
        rf = gb10_linear_attn_roofline_etf(
            spec.T, spec.Hk, spec.Hv, spec.Dk, spec.Dv, spec.mode, n_docs=spec.n_docs,
        )
        del q, k, v, g, beta, do, cu
        return RooflineRow(spec.label, shape, etf, rf, "eTF", ms=ms)
    except Exception as exc:
        return RooflineRow(spec.label, shape, 0.0, 1.0, "eTF", err=str(exc))
    finally:
        cleanup()


def cliff_linear() -> None:
    conv_specs = _build_conv_specs()
    rng_specs = _build_rng_specs()
    la_specs = _build_la_cliff_specs()
    total = len(conv_specs) + len(rng_specs) + len(la_specs)
    print(f"\n=== [PERF-CLIFF 5] Linear Attention Roofline Matrix ({total} training cases: T=512..128K) ===")
    torch.manual_seed(805)

    rec_roofline_group("linear", "Conv1d+SiLU", [_bench_conv_case(s) for s in conv_specs])
    rec_roofline_group("linear", "RMSNormGated", [_bench_rng_case(s) for s in rng_specs])

    groups: dict[str, list[RooflineRow]] = {}
    for spec in la_specs:
        groups.setdefault(spec.mode.upper(), []).append(_bench_la_case(spec))
    for grp, rows in groups.items():
        rec_roofline_group("linear", grp, rows)
