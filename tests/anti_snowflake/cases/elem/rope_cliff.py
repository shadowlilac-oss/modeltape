"""QK-Norm+RoPE & Fused QKR->Attn->O_proj roofline-normalized perf-cliff matrix (training T=512..128K)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tests.anti_snowflake.cases.attn.reference import dense_active_pairs
from tests.anti_snowflake.harness import (
    RooflineRow,
    cleanup,
    gb10_fused_attn_roofline_tf,
    gb10_qkr_roofline_gbs,
    rec_roofline_group,
)
from tests.bench.runner import SingleOpRunner


@dataclass(frozen=True)
class QkrCliffSpec:
    label: str
    T: int
    Hq: int
    Hk: int
    Dh: int
    rdim: int
    interleaved: bool = False


@dataclass(frozen=True)
class FusedAttnCliffSpec:
    label: str
    T: int
    Hq: int
    Hk: int
    Dk: int
    Dv: int
    Dout: int
    rdim: int
    prec: str
    win: int = 0


def _build_qkr_cliff_specs() -> list[QkrCliffSpec]:
    return [
        QkrCliffSpec("canon 8K 32/8x128", 8192, 32, 8, 128, 128),
        QkrCliffSpec("short T=512 32/8x128", 512, 32, 8, 128, 128),
        QkrCliffSpec("T=1024 32/8x128", 1024, 32, 8, 128, 128),
        QkrCliffSpec("T=2048 32/8x128", 2048, 32, 8, 128, 128),
        QkrCliffSpec("odd T=3000 32/8x128", 3000, 32, 8, 128, 128),
        QkrCliffSpec("8K 64/8x128 D=8192", 8192, 64, 8, 128, 128),
        QkrCliffSpec("8K 32/8x128 partial64", 8192, 32, 8, 128, 64),
        QkrCliffSpec("8K 32/8x128 intlv", 8192, 32, 8, 128, 128, interleaved=True),
        QkrCliffSpec("8K 32/8x64", 8192, 32, 8, 64, 64),
        QkrCliffSpec("8K 32/8x256 D=8192", 8192, 32, 8, 256, 256),
        QkrCliffSpec("8K 16/4x512 D=8192", 8192, 16, 4, 512, 128),
        QkrCliffSpec("64K 32/8x128", 65536, 32, 8, 128, 128),
        QkrCliffSpec("128K 32/8x128", 131072, 32, 8, 128, 128),
    ]


def _build_fused_attn_cliff_specs() -> list[FusedAttnCliffSpec]:
    return [
        FusedAttnCliffSpec("canon 4K D4096", 4096, 32, 8, 128, 128, 4096, 128, "nvfp4"),
        FusedAttnCliffSpec("short T=512 D4096", 512, 32, 8, 128, 128, 4096, 128, "nvfp4"),
        FusedAttnCliffSpec("T=1024 D4096", 1024, 32, 8, 128, 128, 4096, 128, "nvfp4"),
        FusedAttnCliffSpec("T=2048 D4096", 2048, 32, 8, 128, 128, 4096, 128, "nvfp4"),
        FusedAttnCliffSpec("4K D8192 H64", 4096, 64, 8, 128, 128, 8192, 128, "nvfp4"),
        FusedAttnCliffSpec("4K d64 D4096", 4096, 64, 8, 64, 64, 4096, 64, "nvfp4"),
        FusedAttnCliffSpec("4K mla192 D4096", 4096, 32, 32, 192, 128, 4096, 64, "nvfp4"),
        FusedAttnCliffSpec("4K asym256/128 D4096", 4096, 32, 8, 256, 128, 4096, 128, "nvfp4"),
        FusedAttnCliffSpec("4K d256 D8192", 4096, 32, 8, 256, 256, 8192, 256, "nvfp4"),
        FusedAttnCliffSpec("16K causal D4096", 16384, 32, 8, 128, 128, 4096, 128, "nvfp4"),
        FusedAttnCliffSpec("64K SWA4K D4096", 65536, 32, 8, 128, 128, 4096, 128, "nvfp4", win=4096),
        FusedAttnCliffSpec("128K SWA4K D4096", 131072, 32, 8, 128, 128, 4096, 128, "nvfp4", win=4096),
        FusedAttnCliffSpec("4K D4096", 4096, 32, 8, 128, 128, 4096, 128, "mxfp8"),
        FusedAttnCliffSpec("16K causal D4096", 16384, 32, 8, 128, 128, 4096, 128, "mxfp8"),
        FusedAttnCliffSpec("4K D4096", 4096, 32, 8, 128, 128, 4096, 128, "bf16"),
        FusedAttnCliffSpec("16K causal D4096", 16384, 32, 8, 128, 128, 4096, 128, "bf16"),
    ]


def _bench_qkr_cliff_case(spec: QkrCliffSpec) -> RooflineRow:
    shape = f"T={spec.T},{spec.Hq}/{spec.Hk}x{spec.Dh}"
    try:
        q = torch.randn(spec.T, spec.Hq, spec.Dh, device="cuda", dtype=torch.bfloat16) * 0.5
        k = torch.randn(spec.T, spec.Hk, spec.Dh, device="cuda", dtype=torch.bfloat16) * 0.5
        wq = torch.ones(spec.Dh, device="cuda", dtype=torch.bfloat16)
        wk = torch.ones(spec.Dh, device="cuda", dtype=torch.bfloat16)
        pos = torch.arange(spec.T, device="cuda", dtype=torch.int32)
        dqo, dko = torch.randn_like(q), torch.randn_like(k)
        intlv_s = "true" if spec.interleaved else "false"
        src = (
            f"model CQKR<T={spec.T}, Hq={spec.Hq}, Hk={spec.Hk}, Dh={spec.Dh}>:\n"
            f'    param wq: [Dh] init="ones"\n'
            f'    param wk: [Dh] init="ones"\n'
            f"    def forward(q: [T, Hq, Dh], k: [T, Hk, Dh], pos: i32[T]) -> ([T, Hq, Dh], [T, Hk, Dh]):\n"
            f"        return rope(rmsnorm(q, wq), rmsnorm(k, wk), pos, "
            f"rotary_dim={spec.rdim}, interleaved={intlv_s}, theta=500000.0)\n"
        )
        r = SingleOpRunner(src)
        try:
            r.set_input("q", q)
            r.set_input("k", k)
            r.set_input("pos", pos)
            r.set_param("wq", wq)
            r.set_param("wk", wk)
            r.set_grad_out(dqo, 0)
            r.set_grad_out(dko, 1)
            warmup = 1 if spec.T >= 65536 else 3
            iters = 3 if spec.T >= 65536 else 8
            ms = r.time_fwdbwd_ms(warmup, iters)
        finally:
            r.close()
        bw = (5.0 * spec.T * (spec.Hq + spec.Hk) * spec.Dh * 2.0) / (ms * 1e6)
        rf_gbs = gb10_qkr_roofline_gbs(spec.T, spec.Hq, spec.Hk, spec.Dh)
        del q, k, wq, wk, pos, dqo, dko
        return RooflineRow(spec.label, shape, bw, rf_gbs, "GB/s", ms=ms)
    except Exception as exc:
        return RooflineRow(spec.label, shape, 0.0, 1.0, "GB/s", err=str(exc))
    finally:
        cleanup()


def _bench_fused_attn_cliff_case(spec: FusedAttnCliffSpec) -> RooflineRow:
    din = spec.Hq * spec.Dv
    shape = f"T={spec.T},{spec.Hq}/{spec.Hk},{spec.Dk}/{spec.Dv}->{spec.Dout}"
    try:
        q = torch.randn(spec.T, spec.Hq, spec.Dk, device="cuda", dtype=torch.bfloat16) * 0.4
        k = torch.randn(spec.T, spec.Hk, spec.Dk, device="cuda", dtype=torch.bfloat16) * 0.4
        v = torch.randn(spec.T, spec.Hk, spec.Dv, device="cuda", dtype=torch.bfloat16) * 0.4
        wq = torch.ones(spec.Dk, device="cuda", dtype=torch.bfloat16)
        wk = torch.ones(spec.Dk, device="cuda", dtype=torch.bfloat16)
        wo = torch.randn(spec.Dout, din, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(din))
        pos = torch.arange(spec.T, device="cuda", dtype=torch.int32)
        dy = torch.randn(spec.T, spec.Dout, device="cuda", dtype=torch.bfloat16)

        win_s = f", window={spec.win}" if spec.win > 0 else ""
        src = (
            f"model CFA<T={spec.T}, Hq={spec.Hq}, Hk={spec.Hk}, Dk={spec.Dk}, Dv={spec.Dv}, Din={din}, Dout={spec.Dout}>:\n"
            f'    param wq: [Dk] init="ones"\n'
            f'    param wk: [Dk] init="ones"\n'
            f"    param wo: [Dout, Din]\n"
            f"    def forward(q: [T, Hq, Dk], k: [T, Hk, Dk], v: [T, Hk, Dv], pos: i32[T]) -> [T, Dout]:\n"
            f"        qn, kn = rope(rmsnorm(q, wq), rmsnorm(k, wk), pos, rotary_dim={spec.rdim}, theta=500000.0)\n"
            f'        o = attn(qn, kn, v, causal=true{win_s}, precision="{spec.prec}").view(T, Din)\n'
            f'        return linear(o, wo, precision="{spec.prec}")\n'
        )
        r = SingleOpRunner(src)
        try:
            r.set_input("q", q)
            r.set_input("k", k)
            r.set_input("v", v)
            r.set_input("pos", pos)
            r.set_param("wq", wq)
            r.set_param("wk", wk)
            r.set_param("wo", wo)
            r.set_grad_out(dy, 0)
            warmup = 1 if spec.T >= 16384 else 2
            iters = 3 if spec.T >= 16384 else 5
            ms = r.time_fwdbwd_ms(warmup, iters)
        finally:
            r.close()

        act_e = dense_active_pairs(spec.T, True, spec.win, None)
        attn_fl = (2.0 * (spec.Dk + spec.Dv) + 6.0 * spec.Dk + 4.0 * spec.Dv) * spec.Hq * act_e
        gemm_fl = 6.0 * spec.T * spec.Dout * din
        tf = (attn_fl + gemm_fl) / (ms * 1e9)
        rf_tf = gb10_fused_attn_roofline_tf(
            spec.T, spec.Hq, spec.Hk, spec.Dk, spec.Dv, spec.Dout, spec.prec, act_e, max_span=spec.win,
        )
        del q, k, v, wq, wk, wo, pos, dy
        return RooflineRow(spec.label, shape, tf, rf_tf, "TF", ms=ms)
    except Exception as exc:
        return RooflineRow(spec.label, shape, 0.0, 1.0, "TF", err=str(exc))
    finally:
        cleanup()


def cliff_rope_and_fused_attn() -> None:
    qkr_specs = _build_qkr_cliff_specs()
    fa_specs = _build_fused_attn_cliff_specs()
    print(f"\n=== [PERF-CLIFF 1B] QK-Norm+RoPE & Fused QKR->Attn->O Roofline Matrix ({len(qkr_specs) + len(fa_specs)} cases) ===")
    torch.manual_seed(806)
    qkr_rows = [_bench_qkr_cliff_case(spec) for spec in qkr_specs]
    rec_roofline_group("elem", "QKR", qkr_rows)
    fa_groups: dict[str, list[RooflineRow]] = {}
    for spec in fa_specs:
        fa_groups.setdefault(spec.prec, []).append(_bench_fused_attn_cliff_case(spec))
    for prec, rows in fa_groups.items():
        rec_roofline_group("elem", f"FusedAttn-{prec}", rows)
