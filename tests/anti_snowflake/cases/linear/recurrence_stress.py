"""GDN / KDA / SSD functional & adversarial stress suite (33 diverse cases, T=1 through 128K)."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from tests.anti_snowflake.cases.linear.reference import (
    check_la_exact_segment,
    make_la_decay,
    make_uneven_cu_with_tail,
    ref_la_fp32,
)
from tests.anti_snowflake.harness import check_finite, run_case
from tests.bench.runner import SingleOpRunner, cosine_sim, min_cos_dict


@dataclass(frozen=True)
class RecurrenceStressSpec:
    name: str
    mode: str
    T: int
    Hk: int
    Hv: int
    Dk: int
    Dv: int
    l2: bool
    decay_mode: str = "normal"
    cu_list: tuple[int, ...] | None = None
    uneven_docs: int = 0
    tail_len: int = 96


def _build_recurrence_specs() -> list[RecurrenceStressSpec]:
    rag_131 = (0, 1, 1, 18, 19, 73, 131, 131, 131)
    rag_pad = (0, 1, 1, 18, 19, 73, 131, 131, 165)
    return [
        # --- GDN (16 diverse shapes: tiny T=1..257, asym/wide Dk/Dv, GVA, ragged+pad, weak/strong, 16K..128K) ---
        RecurrenceStressSpec("GDN tiny T=1 odd 48/80", "gdn", 1, 1, 4, 48, 80, True),
        RecurrenceStressSpec("GDN tiny T=7 32/32 1:1", "gdn", 7, 4, 4, 32, 32, True),
        RecurrenceStressSpec("GDN T=17 GVA 1->4 64/128", "gdn", 17, 1, 4, 64, 128, True),
        RecurrenceStressSpec("GDN T=63 GVA 2->8 96/96", "gdn", 63, 2, 8, 96, 96, True),
        RecurrenceStressSpec("GDN T=65 boundary 128/256", "gdn", 65, 2, 8, 128, 256, True),
        RecurrenceStressSpec("GDN T=131 256/64 l2=F", "gdn", 131, 2, 4, 256, 64, False),
        RecurrenceStressSpec("GDN T=131 wide 256/256 GVA", "gdn", 131, 2, 8, 256, 256, True),
        RecurrenceStressSpec("GDN T=131 ragged 1tok+empty", "gdn", 131, 2, 4, 128, 128, True, cu_list=rag_131),
        RecurrenceStressSpec("GDN T=193 ragged pad cu[-1]<T", "gdn", 193, 2, 8, 128, 128, True, cu_list=rag_pad),
        RecurrenceStressSpec("GDN T=131 weak g~-1e-4 b=1.9", "gdn", 131, 2, 4, 128, 128, True, decay_mode="weak"),
        RecurrenceStressSpec("GDN T=131 strong g=-10", "gdn", 131, 2, 4, 64, 64, True, decay_mode="strong"),
        RecurrenceStressSpec("GDN T=257 wide Hv=32 4->32", "gdn", 257, 4, 32, 64, 64, True),
        RecurrenceStressSpec("GDN T=16384 GVA 4->16 128", "gdn", 16384, 4, 16, 128, 128, True, decay_mode="med"),
        RecurrenceStressSpec("GDN T=32768 ragged8+tail96", "gdn", 32768, 4, 16, 128, 128, True, uneven_docs=8),
        RecurrenceStressSpec("GDN T=65536 ragged8+tail96", "gdn", 65536, 4, 16, 64, 128, True, uneven_docs=8),
        RecurrenceStressSpec("GDN T=131072 ragged16+tail96", "gdn", 131072, 4, 16, 64, 64, True, uneven_docs=16),
        # --- KDA (9 diverse shapes: tiny T=1..193, asym Dk/Dv, l2=F, weak/strong, ragged+pad, 16K..64K) ---
        RecurrenceStressSpec("KDA tiny T=1 32/32 1->4", "kda", 1, 1, 4, 32, 32, True),
        RecurrenceStressSpec("KDA T=17 odd 48/80", "kda", 17, 2, 4, 48, 80, True),
        RecurrenceStressSpec("KDA T=65 96/96 l2=F", "kda", 65, 2, 8, 96, 96, False),
        RecurrenceStressSpec("KDA T=131 128/256 GVA 2->8", "kda", 131, 2, 8, 128, 256, True),
        RecurrenceStressSpec("KDA T=131 ragged 1tok+empty", "kda", 131, 2, 4, 128, 128, True, cu_list=rag_131),
        RecurrenceStressSpec("KDA T=193 ragged pad cu[-1]<T", "kda", 193, 2, 8, 64, 128, True, cu_list=rag_pad),
        RecurrenceStressSpec("KDA T=131 strong g=-10", "kda", 131, 2, 4, 64, 64, True, decay_mode="strong"),
        RecurrenceStressSpec("KDA T=131 weak g~-1e-4 b=1.9", "kda", 131, 2, 4, 64, 128, True, decay_mode="weak"),
        RecurrenceStressSpec("KDA T=16384 ragged8+tail96", "kda", 16384, 4, 16, 128, 128, True, uneven_docs=8),
        RecurrenceStressSpec("KDA T=65536 ragged16+tail96", "kda", 65536, 4, 16, 64, 64, True, uneven_docs=16),
        # --- SSD (8 diverse shapes: tiny T=7..513, asym/wide Dk/Dv, wide Hv=64, ragged+pad, 32K..128K) ---
        RecurrenceStressSpec("SSD tiny T=7 32/32 1:1", "ssd", 7, 2, 2, 32, 32, False),
        RecurrenceStressSpec("SSD T=17 256/64 l2=F", "ssd", 17, 4, 4, 256, 64, False),
        RecurrenceStressSpec("SSD T=63 128/256 GVA 2->8 l2", "ssd", 63, 2, 8, 128, 256, True),
        RecurrenceStressSpec("SSD T=131 ragged 1tok+empty", "ssd", 131, 4, 16, 64, 128, False, cu_list=rag_131),
        RecurrenceStressSpec("SSD T=193 ragged pad cu[-1]<T", "ssd", 193, 2, 8, 128, 128, False, cu_list=rag_pad),
        RecurrenceStressSpec("SSD T=513 wide Hv=64 64/64", "ssd", 513, 16, 64, 64, 64, False, decay_mode="med"),
        RecurrenceStressSpec("SSD T=32768 H=8 par-scan", "ssd", 32768, 8, 8, 128, 128, False, decay_mode="med"),
        RecurrenceStressSpec("SSD T=131072 ragged16+tail96", "ssd", 131072, 4, 16, 64, 64, False, uneven_docs=16),
    ]


def _build_la_source(spec: RecurrenceStressSpec, cu_len: int) -> str:
    g_type = "[T, Hv, Dk]" if spec.mode == "kda" else "[T, Hv]"
    cu_sig = f", cu: i32[{cu_len}]" if cu_len > 0 else ""
    cu_kw = ", cu_seqlens=cu" if cu_len > 0 else ""
    l2_s = "true" if spec.l2 else "false"
    if spec.mode == "ssd":
        return (
            f"model SfLA<T={spec.T}, Hk={spec.Hk}, Hv={spec.Hv}, Dk={spec.Dk}, Dv={spec.Dv}>:\n"
            f"    def forward(q: [T, Hk, Dk], k: [T, Hk, Dk], v: [T, Hv, Dv], g: {g_type}{cu_sig}) -> [T, Hv, Dv]:\n"
            f"        return ssd(q, k, v, g, l2norm={l2_s}{cu_kw})\n"
        )
    return (
        f"model SfLA<T={spec.T}, Hk={spec.Hk}, Hv={spec.Hv}, Dk={spec.Dk}, Dv={spec.Dv}>:\n"
        f"    def forward(q: [T, Hk, Dk], k: [T, Hk, Dk], v: [T, Hv, Dv], g: {g_type}, "
        f"beta: [T, Hv]{cu_sig}) -> [T, Hv, Dv]:\n"
        f"        return {spec.mode}(q, k, v, g, beta, l2norm={l2_s}{cu_kw})\n"
    )


def _run_recurrence_case(spec: RecurrenceStressSpec) -> tuple:
    cu_list: list[int] | None = None
    if spec.cu_list is not None:
        cu_list = list(spec.cu_list)
    elif spec.uneven_docs > 0:
        cu_list = make_uneven_cu_with_tail(spec.T, spec.uneven_docs, spec.tail_len)

    q = torch.randn(spec.T, spec.Hk, spec.Dk, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(spec.T, spec.Hk, spec.Dk, device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn(spec.T, spec.Hv, spec.Dv, device="cuda", dtype=torch.bfloat16) * 0.1
    g, beta = make_la_decay(spec.mode, spec.T, spec.Hv, spec.Dk, spec.decay_mode)
    do = torch.randn(spec.T, spec.Hv, spec.Dv, device="cuda", dtype=torch.bfloat16)
    cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None

    src = _build_la_source(spec, len(cu_list) if cu_list is not None else 0)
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
        r.run_fwdbwd()
        o_mt = r.get_out(0)
        dq_mt, dk_mt, dv_mt, dg_mt = [r.get_input_grad(n) for n in ("q", "k", "v", "g")]
        db_mt = r.get_input_grad("beta") if spec.mode != "ssd" else None
        cg_ok = r.test_cudagraph() if spec.T <= 4096 else True
        sp = r.max_spills()
    finally:
        r.close()

    fin = check_finite(o_mt, dq_mt, dk_mt, dv_mt, dg_mt, db_mt)
    beta_arg = beta if spec.mode != "ssd" else None
    if spec.T <= 257:
        qr, kr, vr, gr = [t.float().requires_grad_(True) for t in (q, k, v, g)]
        br = beta_arg.float().requires_grad_(True) if beta_arg is not None else None
        or_ = ref_la_fp32(qr, kr, vr, gr, br, spec.mode, spec.l2, cu_list)
        or_.backward(do.float())
        pairs = {"o": (o_mt, or_), "dq": (dq_mt, qr.grad), "dk": (dk_mt, kr.grad), "dv": (dv_mt, vr.grad)}
        if gr.grad.norm().item() > 1e-6:
            pairs["dg"] = (dg_mt, gr.grad)
        if br is not None and br.grad is not None and db_mt is not None and br.grad.norm().item() > 1e-6:
            pairs["dbeta"] = (db_mt, br.grad)
        c_min, worst = min_cos_dict(pairs)
    elif cu_list is not None:
        # Exact FP32 fwd+bwd parity on the isolated trailing doc at [cu[-2], cu[-1]) near T=16K..128K!
        seg_s, seg_e = cu_list[-2], cu_list[-1]
        c_min, worst = check_la_exact_segment(
            q, k, v, g, beta_arg, do, o_mt, dq_mt, dk_mt, dv_mt, dg_mt, db_mt,
            mode=spec.mode, l2=spec.l2, seg_start=seg_s, seg_end=seg_e, eval_offset=0,
        )
        worst = f"tail[{seg_s}:{seg_e}] {worst}"
    else:
        # Exact FP32 fwd check on [0:64] + decayed-horizon exact fwd+bwd parity on [T-64:T]!
        head_o = ref_la_fp32(q[:64], k[:64], v[:64], g[:64], beta_arg[:64] if beta_arg is not None else None, spec.mode, spec.l2, None)
        c_head = cosine_sim(o_mt[:64], head_o)
        win = min(spec.T, 256)
        eval_off = max(0, win - 64)
        c_tail, worst_t = check_la_exact_segment(
            q, k, v, g, beta_arg, do, o_mt, dq_mt, dk_mt, dv_mt, dg_mt, db_mt,
            mode=spec.mode, l2=spec.l2, seg_start=spec.T - win, seg_end=spec.T, eval_offset=eval_off,
        )
        c_min = min(c_head, c_tail)
        worst = f"head_o={c_head:.5f} tail64({worst_t})"

    cos_gate = 0.920 if spec.decay_mode == "weak" else 0.990
    ok = fin and (sp == 0) and bool(cg_ok) and (c_min >= cos_gate)
    return c_min, sp, cg_ok, ok, worst


def stress_recurrence() -> None:
    specs = _build_recurrence_specs()
    print(f"  [Linear Recurrence Stress: {len(specs)} cases across GDN/KDA/SSD, T=1..131072]")
    torch.manual_seed(502)
    for spec in specs:
        shape = f"T={spec.T},{spec.Hk}/{spec.Hv},{spec.Dk}/{spec.Dv}"
        run_case("linear", spec.name, shape, lambda s=spec: _run_recurrence_case(s))
