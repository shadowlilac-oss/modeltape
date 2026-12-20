"""Dense Flex-Attention roofline-normalized perf-cliff matrix (training T=512..128K, D=64..512)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tests.anti_snowflake.cases.attn.reference import dense_active_pairs, make_uneven_cu_seqlens
from tests.anti_snowflake.harness import (
    RooflineRow,
    cleanup,
    gb10_dense_attn_roofline_tf,
    rec_roofline_group,
)
from tests.bench.runner import SingleOpRunner


@dataclass(frozen=True)
class DenseCliffSpec:
    label: str
    T: int
    Hq: int
    Hk: int
    Dk: int
    Dv: int
    prec: str
    causal: bool = True
    win: int = 0
    cap: float = 0.0
    use_sink: bool = False
    uneven_docs: int = 0


def _build_dense_cliff_specs() -> list[DenseCliffSpec]:
    return [
        DenseCliffSpec("canon 4K D128", 4096, 32, 8, 128, 128, "nvfp4"),
        DenseCliffSpec("short T=512 D128", 512, 32, 8, 128, 128, "nvfp4"),
        DenseCliffSpec("T=1024 D128", 1024, 32, 8, 128, 128, "nvfp4"),
        DenseCliffSpec("odd T=1537 D128", 1537, 32, 8, 128, 128, "nvfp4"),
        DenseCliffSpec("T=2048 D128", 2048, 32, 8, 128, 128, "nvfp4"),
        DenseCliffSpec("T=3000 D128", 3000, 32, 8, 128, 128, "nvfp4"),
        DenseCliffSpec("T=8192 H64 G8", 8192, 64, 8, 128, 128, "nvfp4"),
        DenseCliffSpec("T=16384 causal", 16384, 32, 8, 128, 128, "nvfp4"),
        DenseCliffSpec("T=32768 causal", 32768, 32, 4, 128, 128, "nvfp4"),
        DenseCliffSpec("T=65536 SWA4096", 65536, 32, 4, 128, 128, "nvfp4", win=4096),
        DenseCliffSpec("T=131072 SWA4096", 131072, 32, 2, 128, 128, "nvfp4", win=4096),
        DenseCliffSpec("T=131072 rag16", 131072, 32, 4, 128, 128, "nvfp4", uneven_docs=16),
        DenseCliffSpec("Dh=64 MQA32", 4096, 32, 1, 64, 64, "nvfp4"),
        DenseCliffSpec("odd Dh=80", 4096, 32, 8, 80, 80, "nvfp4"),
        DenseCliffSpec("Dh=96", 4096, 32, 8, 96, 96, "nvfp4"),
        DenseCliffSpec("asym 128/64", 4096, 32, 8, 128, 64, "nvfp4"),
        DenseCliffSpec("MLA 192/128 G1", 4096, 32, 32, 192, 128, "nvfp4"),
        DenseCliffSpec("MLA T=3000", 3000, 32, 32, 192, 128, "nvfp4"),
        DenseCliffSpec("asym 256/128", 4096, 32, 8, 256, 128, "nvfp4"),
        DenseCliffSpec("Dh=256", 4096, 32, 8, 256, 256, "nvfp4"),
        DenseCliffSpec("MLA 320/256", 4096, 32, 8, 320, 256, "nvfp4"),
        DenseCliffSpec("MLA 512/256", 4096, 32, 8, 512, 256, "nvfp4"),
        DenseCliffSpec("Dh=512", 4096, 32, 8, 512, 512, "nvfp4"),
        DenseCliffSpec("MLA 576/512 G16", 4096, 16, 1, 576, 512, "nvfp4"),
        DenseCliffSpec("nc+cap50+sink", 4096, 32, 8, 128, 128, "nvfp4", causal=False, cap=50.0, use_sink=True),
        DenseCliffSpec("uneven rag8", 4096, 32, 8, 128, 128, "nvfp4", uneven_docs=8),
        DenseCliffSpec("4K D128", 4096, 32, 8, 128, 128, "nvfp4_sp"),
        DenseCliffSpec("16K causal", 16384, 32, 8, 128, 128, "nvfp4_sp"),
        DenseCliffSpec("canon 4K D128", 4096, 32, 8, 128, 128, "mxfp8"),
        DenseCliffSpec("16K H64 G8", 16384, 64, 8, 128, 128, "mxfp8"),
        DenseCliffSpec("64K SWA4096", 65536, 32, 4, 128, 128, "mxfp8", win=4096),
        DenseCliffSpec("canon 4K D128", 4096, 32, 8, 128, 128, "bf16"),
        DenseCliffSpec("32K SWA4096", 32768, 32, 8, 128, 128, "bf16", win=4096),
    ]


def _bench_dense_cliff_case(spec: DenseCliffSpec) -> RooflineRow:
    shape = f"T={spec.T},{spec.Hq}/{spec.Hk},{spec.Dk}/{spec.Dv}"
    cu_list = make_uneven_cu_seqlens(spec.T, spec.uneven_docs) if spec.uneven_docs > 1 else None
    try:
        q = torch.randn(spec.T, spec.Hq, spec.Dk, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(spec.T, spec.Hk, spec.Dk, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(spec.T, spec.Hk, spec.Dv, device="cuda", dtype=torch.bfloat16) * 0.4
        do = torch.randn(spec.T, spec.Hq, spec.Dv, device="cuda", dtype=torch.bfloat16)
        sink = torch.randn(spec.Hq, device="cuda", dtype=torch.bfloat16) * 0.2 if spec.use_sink else None
        cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None

        attrs = [f"causal={'true' if spec.causal else 'false'}", f'precision="{spec.prec}"']
        if spec.win > 0:
            attrs.append(f"window={spec.win}")
        if spec.cap > 0.0:
            attrs.append(f"softcap={spec.cap}")
        if spec.use_sink:
            attrs.append("sink=w_sink")
        if cu is not None:
            attrs.append("cu_seqlens=cu")
        sdecl = '    param w_sink: [Hq] init="zeros"\n' if spec.use_sink else ""
        cu_sig = f", cu: i32[{len(cu_list)}]" if cu_list is not None else ""
        src = (
            f"model CDense<T={spec.T}, Hq={spec.Hq}, Hk={spec.Hk}, Dk={spec.Dk}, Dv={spec.Dv}>:\n"
            f"{sdecl}"
            f"    def forward(q: [T, Hq, Dk], k: [T, Hk, Dk], v: [T, Hk, Dv]{cu_sig}) -> [T, Hq, Dv]:\n"
            f"        return attn(q, k, v, {', '.join(attrs)})\n"
        )
        r = SingleOpRunner(src)
        try:
            r.set_input("q", q)
            r.set_input("k", k)
            r.set_input("v", v)
            if spec.use_sink and sink is not None:
                r.set_param("w_sink", sink)
            if cu is not None:
                r.set_input("cu", cu)
            r.set_grad_out(do, 0)
            warmup = 1 if spec.T >= 16384 else 2
            iters = 3 if spec.T >= 16384 else 5
            ms = r.time_fwdbwd_ms(warmup, iters)
        finally:
            r.close()

        act_e = dense_active_pairs(spec.T, spec.causal, spec.win, cu_list)
        fb_fl = (2.0 * (spec.Dk + spec.Dv) + 6.0 * spec.Dk + 4.0 * spec.Dv) * spec.Hq * act_e
        tf = fb_fl / (ms * 1e9)
        if spec.win > 0:
            max_span = spec.win
        elif cu_list is not None:
            max_span = max(cu_list[i + 1] - cu_list[i] for i in range(len(cu_list) - 1))
        else:
            max_span = spec.T
        rf_tf = gb10_dense_attn_roofline_tf(
            spec.T, spec.Hq, spec.Hk, spec.Dk, spec.Dv, spec.prec, act_e, max_span=max_span,
        )
        del q, k, v, do, sink, cu
        return RooflineRow(spec.label, shape, tf, rf_tf, "TF", ms=ms)
    except Exception as exc:
        return RooflineRow(spec.label, shape, 0.0, 1.0, "TF", err=str(exc))
    finally:
        cleanup()


def cliff_dense_attn() -> None:
    specs = _build_dense_cliff_specs()
    print(f"\n=== [PERF-CLIFF 4A] Dense Flex-Attention Roofline Matrix ({len(specs)} cases: T=512..128K, D=64..576, 4 precs) ===")
    torch.manual_seed(804)
    groups: dict[str, list[RooflineRow]] = {}
    for spec in specs:
        groups.setdefault(spec.prec, []).append(_bench_dense_cliff_case(spec))
    for prec, rows in groups.items():
        rec_roofline_group("attn", f"Dense-{prec}", rows)
