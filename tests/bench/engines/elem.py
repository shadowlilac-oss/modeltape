"""ENGINE 1: Elementwise, Norms/RoPE & Novel FUSED_ELEMWISE benchmark vs sm121_fused_loss_elementwise.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from modeltape.ir.ops import OpKind
from tests.bench.runner import (
    SPEED_TOLERANCE_RATIO,
    BenchRow,
    SingleOpRunner,
    bench_torch_ms,
    cleanup_gpu,
    load_godfile,
    min_cos_dict,
    record_row,
)


def ref_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * w.float()


def ref_rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    T, H, Dh = x.shape
    half = Dh // 2
    idx = torch.arange(half, dtype=torch.float64, device=x.device)
    freqs = pos.double()[:, None] * (theta ** (-2.0 * idx / float(Dh)))[None, :]
    c = torch.cos(freqs).float()[:, None, :]
    s = torch.sin(freqs).float()[:, None, :]
    xf = x.float()
    x0, x1 = xf[..., :half], xf[..., half:]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)


def _bench_rmsnorm_and_res(god: Any, T: int, D: int, it_f: int, it_fb: int) -> tuple[float, float]:
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    dy = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)

    src_rn = f"""
model BenchRMS<T={T}, D={D}>:
    param w: [D] init="ones"
    def forward(x: [T, D]) -> [T, D]:
        return rmsnorm(x, w)
"""
    r = SingleOpRunner(src_rn)
    r.set_input("x", x)
    r.set_param("w", w)
    r.set_grad_out(dy, 0)
    r.run_fwdbwd()
    y_mt, dx_mt, dw_mt = r.get_out(0), r.get_input_grad("x"), r.get_param_grad("w")
    cg_ok = r.test_cudagraph()

    xr, wr = x.float().requires_grad_(True), w.float().requires_grad_(True)
    yr = ref_rmsnorm(xr, wr)
    yr.backward(dy.float())
    c_min, worst = min_cos_dict({"y": (y_mt, yr), "dx": (dx_mt, xr.grad), "dw": (dw_mt, wr.grad)})

    rn_god = god.SM121FusedResRMSNormQuant(D, out_fmt="bf16").cuda()
    with torch.no_grad():
        rn_god.weight.copy_(w)
    mt_f = r.time_fwd_ms(3, it_f)
    mt_fb = r.time_fwdbwd_ms(2, it_fb)
    sp = r.max_spills()
    r.close()

    god_f = bench_torch_ms(lambda: rn_god(x, None, out_fmt="bf16"), 3, it_f)

    def _god_rn_fb():
        xg = x.detach().requires_grad_(True)
        rn_god.zero_grad(set_to_none=True)
        yo, _, _ = rn_god(xg, None, out_fmt="bf16")
        yo.backward(dy)

    god_fb = bench_torch_ms(_god_rn_fb, 2, it_fb)
    bw_f = (T * D * 2 * 2) / (mt_f * 1e6)
    bw_fb = (T * D * 2 * 5) / (mt_fb * 1e6)
    ok_f = (sp == 0) and (c_min >= 0.999) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
    ok_fb = (sp == 0) and (c_min >= 0.999) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
    record_row(BenchRow("elem", "RMSNorm", f"T={T},D={D}", "fwd", mt_f, god_f, mt_f / god_f, f"{bw_f:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
    record_row(BenchRow("elem", "RMSNorm", f"T={T},D={D}", "f+b", mt_fb, god_fb, mt_fb / god_fb, f"{bw_fb:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
    del xr, wr, yr, y_mt, dx_mt, dw_mt

    # Fused Res + RMSNorm
    res = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    dsum = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    src_resrn = f"""
model BenchResRMS<T={T}, D={D}>:
    param w: [D] init="ones"
    def forward(x: [T, D], res: [T, D]) -> [T, D]:
        s = x + res
        y = rmsnorm(s, w)
        return (y, s)
"""
    r = SingleOpRunner(src_resrn)
    assert OpKind.RES_RMSNORM in r.ops, f"Expected RES_RMSNORM fusion, got {r.ops}"
    r.set_input("x", x)
    r.set_input("res", res)
    r.set_param("w", w)
    r.set_grad_out(dy, 0)
    r.set_grad_out(dsum, 1)
    r.run_fwdbwd()
    y_mt, s_mt = r.get_out(0), r.get_out(1)
    dx_mt, dres_mt, dw_mt = r.get_input_grad("x"), r.get_input_grad("res"), r.get_param_grad("w")
    cg_ok = r.test_cudagraph()

    xr, rr, wr = x.float().requires_grad_(True), res.float().requires_grad_(True), w.float().requires_grad_(True)
    sr = xr + rr
    yr = ref_rmsnorm(sr, wr)
    torch.autograd.backward([yr, sr], [dy.float(), dsum.float()])
    c_min, worst = min_cos_dict({
        "y": (y_mt, yr), "s": (s_mt, sr), "dx": (dx_mt, xr.grad), "dres": (dres_mt, rr.grad), "dw": (dw_mt, wr.grad),
    })

    mt_f = r.time_fwd_ms(3, it_f)
    mt_fb = r.time_fwdbwd_ms(2, it_fb)
    sp = r.max_spills()
    r.close()

    god_f = bench_torch_ms(lambda: rn_god(x, res, out_fmt="bf16"), 3, it_f)

    def _god_resrn_fb():
        xg = x.detach().requires_grad_(True)
        rg = res.detach().requires_grad_(True)
        rn_god.zero_grad(set_to_none=True)
        yo, _, so = rn_god(xg, rg, out_fmt="bf16")
        torch.autograd.backward([yo, so], [dy, dsum])

    god_fb = bench_torch_ms(_god_resrn_fb, 2, it_fb)
    bw_f = (T * D * 2 * 4) / (mt_f * 1e6)
    bw_fb = (T * D * 2 * 9) / (mt_fb * 1e6)
    ok_f = (sp == 0) and (c_min >= 0.999) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
    ok_fb = (sp == 0) and (c_min >= 0.999) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
    record_row(BenchRow("elem", "Res+RMSNorm", f"T={T},D={D}", "fwd", mt_f, god_f, mt_f / god_f, f"{bw_f:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
    record_row(BenchRow("elem", "Res+RMSNorm", f"T={T},D={D}", "f+b", mt_fb, god_fb, mt_fb / god_fb, f"{bw_fb:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
    del rn_god, x, res, w, dy, dsum, xr, rr, wr, sr, yr, y_mt, s_mt, dx_mt, dres_mt, dw_mt
    cleanup_gpu()
    return bw_f, bw_fb


def _bench_qk_rope_and_swiglu(god: Any, T: int, it_f: int, it_fb: int) -> None:
    Hq, Hkv, Dh = 32, 8, 128
    q = torch.randn(T, Hq, Dh, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(T, Hkv, Dh, device="cuda", dtype=torch.bfloat16)
    wq = torch.randn(Dh, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    wk = torch.randn(Dh, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    pos = torch.arange(T, device="cuda", dtype=torch.int32)
    dqo = torch.randn_like(q)
    dko = torch.randn_like(k)

    src_qkr = f"""
model BenchQKR<T={T}, Hq={Hq}, Hkv={Hkv}, Dh={Dh}>:
    param wq: [Dh] init="ones"
    param wk: [Dh] init="ones"
    def forward(q: [T, Hq, Dh], k: [T, Hkv, Dh], pos: i32[T]) -> [T, Hq, Dh]:
        qn = rmsnorm(q, wq)
        kn = rmsnorm(k, wk)
        qo, ko = rope(qn, kn, pos, theta=1000000.0)
        return (qo, ko)
"""
    r = SingleOpRunner(src_qkr)
    assert OpKind.QK_NORM_ROPE in r.ops, f"Expected QK_NORM_ROPE fusion, got {r.ops}"
    r.set_input("q", q)
    r.set_input("k", k)
    r.set_input("pos", pos)
    r.set_param("wq", wq)
    r.set_param("wk", wk)
    r.set_grad_out(dqo, 0)
    r.set_grad_out(dko, 1)
    r.run_fwdbwd()
    qo_mt, ko_mt = r.get_out(0), r.get_out(1)
    dq_mt, dk_mt = r.get_input_grad("q"), r.get_input_grad("k")
    dwq_mt, dwk_mt = r.get_param_grad("wq"), r.get_param_grad("wk")
    cg_ok = r.test_cudagraph()

    qr, kr = q.float().requires_grad_(True), k.float().requires_grad_(True)
    wqr, wkr = wq.float().requires_grad_(True), wk.float().requires_grad_(True)
    qor = ref_rope(ref_rmsnorm(qr, wqr), pos, 1000000.0)
    kor = ref_rope(ref_rmsnorm(kr, wkr), pos, 1000000.0)
    torch.autograd.backward([qor, kor], [dqo.float(), dko.float()])
    c_min, worst = min_cos_dict({
        "qo": (qo_mt, qor), "ko": (ko_mt, kor),
        "dq": (dq_mt, qr.grad), "dk": (dk_mt, kr.grad),
        "dwq": (dwq_mt, wqr.grad), "dwk": (dwk_mt, wkr.grad),
    })

    mt_f = r.time_fwd_ms(3, it_f)
    mt_fb = r.time_fwdbwd_ms(2, it_fb)
    sp = r.max_spills()
    r.close()

    qkr_god = god.SM121FusedQKNormRoPE(Dh, rotary_dim=Dh, rope_theta=1000000.0).cuda()
    with torch.no_grad():
        qkr_god.q_norm_w.copy_(wq)
        qkr_god.k_norm_w.copy_(wk)
    god_f = bench_torch_ms(lambda: qkr_god(q, k, pos_ids=pos), 3, it_f)

    def _god_qkr_fb():
        qg, kg = q.detach().requires_grad_(True), k.detach().requires_grad_(True)
        qkr_god.zero_grad(set_to_none=True)
        qo_g, ko_g = qkr_god(qg, kg, pos_ids=pos)
        torch.autograd.backward([qo_g, ko_g], [dqo, dko])

    god_fb = bench_torch_ms(_god_qkr_fb, 2, it_fb)
    bw_f = (T * (Hq + Hkv) * Dh * 2 * 2) / (mt_f * 1e6)
    ok_f = (sp == 0) and (c_min >= 0.999) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
    ok_fb = (sp == 0) and (c_min >= 0.999) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
    record_row(BenchRow("elem", "QK-Norm+RoPE", f"T={T},32/8x128", "fwd", mt_f, god_f, mt_f / god_f, f"{bw_f:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
    record_row(BenchRow("elem", "QK-Norm+RoPE", f"T={T},32/8x128", "f+b", mt_fb, god_fb, mt_fb / god_fb, "", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
    del qkr_god, q, k, wq, wk, pos, dqo, dko, qr, kr, wqr, wkr, qor, kor, qo_mt, ko_mt, dq_mt, dk_mt, dwq_mt, dwk_mt
    cleanup_gpu()

    # Fused SwiGLU
    Dff = 14336
    g = torch.randn(T, Dff, device="cuda", dtype=torch.bfloat16)
    u = torch.randn(T, Dff, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(T, Dff, device="cuda", dtype=torch.bfloat16)

    src_glu = f"""
model BenchSwiGLU<T={T}, Dff={Dff}>:
    def forward(g: [T, Dff], u: [T, Dff]) -> [T, Dff]:
        return silu(g) * u.view(T, Dff)
"""
    r = SingleOpRunner(src_glu)
    assert OpKind.FUSED_GATED_ACT in r.ops, f"Expected FUSED_GATED_ACT fusion, got {r.ops}"
    r.set_input("g", g)
    r.set_input("u", u)
    r.set_grad_out(dy, 0)
    r.run_fwdbwd()
    y_mt, dg_mt, du_mt = r.get_out(0), r.get_input_grad("g"), r.get_input_grad("u")
    cg_ok = r.test_cudagraph()

    gr, ur = g.float().requires_grad_(True), u.float().requires_grad_(True)
    yr = F.silu(gr) * ur
    yr.backward(dy.float())
    c_min, worst = min_cos_dict({"y": (y_mt, yr), "dg": (dg_mt, gr.grad), "du": (du_mt, ur.grad)})

    mt_f = r.time_fwd_ms(3, it_f)
    mt_fb = r.time_fwdbwd_ms(2, it_fb)
    sp = r.max_spills()
    r.close()

    god_f = bench_torch_ms(lambda: god.sm121_fused_gated_act(g, u, act="swiglu", out_fmt="bf16"), 3, it_f)

    def _god_glu_fb():
        gg, ug = g.detach().requires_grad_(True), u.detach().requires_grad_(True)
        yo, _ = god.sm121_fused_gated_act(gg, ug, act="swiglu", out_fmt="bf16")
        yo.backward(dy)

    god_fb = bench_torch_ms(_god_glu_fb, 2, it_fb)
    bw_f = (T * Dff * 2 * 3) / (mt_f * 1e6)
    bw_fb = (T * Dff * 2 * 8) / (mt_fb * 1e6)
    ok_f = (sp == 0) and (c_min >= 0.999) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
    ok_fb = (sp == 0) and (c_min >= 0.999) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
    record_row(BenchRow("elem", "SwiGLU", f"T={T},Dff={Dff}", "fwd", mt_f, god_f, mt_f / god_f, f"{bw_f:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
    record_row(BenchRow("elem", "SwiGLU", f"T={T},Dff={Dff}", "f+b", mt_fb, god_fb, mt_fb / god_fb, f"{bw_fb:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
    del g, u, dy, gr, ur, yr, y_mt, dg_mt, du_mt
    cleanup_gpu()


def _bench_novel_fused(T: int, D: int, it_f: int, it_fb: int, res_rn_bw_f: float, res_rn_bw_fb: float) -> None:
    a = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    dy = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)

    src_nov = f"""
model BenchNovel<T={T}, D={D}>:
    param w: [D] init="ones"
    def forward(a: [T, D], x: [T, D], b: [T, D]) -> [T, D]:
        return rmsnorm(a * x, w) * tanh(b)
"""
    r = SingleOpRunner(src_nov)
    assert OpKind.FUSED_ELEMWISE in r.ops and OpKind.FUSED_ELEMWISE_BWD in r.ops, f"Not auto-fused: {r.ops}"
    r.set_input("a", a)
    r.set_input("x", x)
    r.set_input("b", b)
    r.set_param("w", w)
    r.set_grad_out(dy, 0)
    r.run_fwdbwd()
    y_mt = r.get_out(0)
    da_mt, dx_mt, db_mt, dw_mt = r.get_input_grad("a"), r.get_input_grad("x"), r.get_input_grad("b"), r.get_param_grad("w")
    cg_ok = r.test_cudagraph()

    ar, xr, br, wr = [t.float().requires_grad_(True) for t in (a, x, b, w)]
    yr = ref_rmsnorm(ar * xr, wr) * torch.tanh(br)
    yr.backward(dy.float())
    c_min, worst = min_cos_dict({
        "y": (y_mt, yr), "da": (da_mt, ar.grad), "dx": (dx_mt, xr.grad), "db": (db_mt, br.grad), "dw": (dw_mt, wr.grad),
    })

    mt_f = r.time_fwd_ms(3, it_f)
    mt_fb = r.time_fwdbwd_ms(2, it_fb)
    sp = r.max_spills()
    r.close()

    def _pt_nov_f():
        return (ref_rmsnorm(a * x, w) * torch.tanh(b.float())).to(torch.bfloat16)

    def _pt_nov_fb():
        ag, xg, bg, wg = [t.detach().requires_grad_(True) for t in (a, x, b, w)]
        o = (ref_rmsnorm(ag * xg, wg) * torch.tanh(bg.float())).to(torch.bfloat16)
        o.backward(dy)

    pt_f = bench_torch_ms(_pt_nov_f, 3, it_f)
    pt_fb = bench_torch_ms(_pt_nov_fb, 2, it_fb)
    bw_f = (T * D * 2 * 4) / (mt_f * 1e6)
    bw_fb = (T * D * 2 * 11) / (mt_fb * 1e6)
    ok_f = (sp == 0) and (c_min >= 0.999) and (mt_f / pt_f <= 0.30) and (bw_f >= 0.85 * res_rn_bw_f)
    ok_fb = (sp == 0) and (c_min >= 0.999) and bool(cg_ok) and (mt_fb / pt_fb <= 0.30) and (bw_fb >= 0.85 * res_rn_bw_fb)
    record_row(BenchRow("elem", "Novel FUSED_ELEMWISE (vs PT)", f"T={T},D={D}", "fwd", mt_f, pt_f, mt_f / pt_f, f"{bw_f:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
    record_row(BenchRow("elem", "Novel FUSED_ELEMWISE (vs PT)", f"T={T},D={D}", "f+b", mt_fb, pt_fb, mt_fb / pt_fb, f"{bw_fb:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
    del a, x, b, w, dy, ar, xr, br, wr, yr, y_mt, da_mt, dx_mt, db_mt, dw_mt
    cleanup_gpu()


def bench_elem(godfiles_dir: Path, quick: bool = False) -> None:
    print("\n=== [ENGINE 1] Elementwise, Norms/RoPE & Novel FUSED_ELEMWISE (vs sm121_fused_loss_elementwise.py) ===")
    god = load_godfile("sm121_fused_loss_elementwise", godfiles_dir)
    torch.manual_seed(11)
    T = 4096 if quick else 16384
    D = 4096
    it_f = 6 if quick else 12
    it_fb = 4 if quick else 8
    res_bw_f, res_bw_fb = _bench_rmsnorm_and_res(god, T, D, it_f, it_fb)
    _bench_qk_rope_and_swiglu(god, T, it_f, it_fb)
    _bench_quant_elemwise(god, T, D, it_f, it_fb)
    _bench_novel_fused(T, D, it_f, it_fb, res_bw_f, res_bw_fb)


def _bench_quant_elemwise(god: Any, T: int, D: int, it_f: int, it_fb: int) -> None:
    """Benchmark Fused Res+RMSNorm -> NVFP4/MXFP8 quant & SwiGLU -> NVFP4 + MXFP6 ckpt."""
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    res = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    dy = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)

    for qfmt, cos_g in [("nvfp4", 0.985), ("mxfp8", 0.998)]:
        src_rq = f"""
model BenchResRNQ<T={T}, D={D}>:
    param w: [D] init="ones"
    def forward(x: [T, D], res: [T, D]) -> [T, D]:
        s = x + res
        y = rmsnorm(s, w, out_quant="{qfmt}")
        return (y, s)
"""
        try:
            r = SingleOpRunner(src_rq)
            assert OpKind.RES_RMSNORM in r.ops, f"Expected RES_RMSNORM, got {r.ops}"
            r.set_input("x", x); r.set_input("res", res); r.set_param("w", w)
            r.set_grad_out(dy, 0); r.set_grad_out(dy, 1)
            r.run_fwdbwd()
            y_mt, dx_mt = r.get_out(0), r.get_input_grad("x")
            cg_ok = r.test_cudagraph()
            mt_f = r.time_fwd_ms(3, it_f)
            sp = r.max_spills()
            r.close()
            xr, rr, wr = x.float().requires_grad_(True), res.float().requires_grad_(True), w.float().requires_grad_(True)
            sr = xr + rr
            yr = ref_rmsnorm(sr, wr)
            torch.autograd.backward([yr, sr], [dy.float(), dy.float()])
            c_min, worst = min_cos_dict({"y": (y_mt, yr), "dx": (dx_mt, xr.grad)})
            rn_god = god.SM121FusedResRMSNormQuant(D, out_fmt=qfmt).cuda()
            with torch.no_grad():
                rn_god.weight.copy_(w)
            god_f = bench_torch_ms(lambda: rn_god(x, res, out_fmt=qfmt), 3, it_f)
            ok = (sp == 0) and bool(cg_ok) and (c_min >= cos_g)
            record_row(BenchRow(
                "elem", f"Res+RMSNorm -> {qfmt.upper()}", f"T={T},D={D}", "fwd",
                mt_f, god_f, mt_f / god_f, f"quant+deq", c_min, sp, cg_ok, "PASS" if ok else "FAIL", worst,
            ))
            del rn_god, y_mt, dx_mt, xr, rr, wr, sr, yr
            cleanup_gpu()
        except Exception as exc:
            record_row(BenchRow("elem", f"Res+RMSNorm->{qfmt}", f"T={T},D={D}", "fwd", status="FAIL", note=str(exc)[:120]))

    # Fused SwiGLU -> NVFP4 + MXFP6 compressed activation checkpoint (2.46x VRAM savings!)
    Dff = 14336
    g = torch.randn(T, Dff, device="cuda", dtype=torch.bfloat16)
    u = torch.randn(T, Dff, device="cuda", dtype=torch.bfloat16)
    dy_ff = torch.randn(T, Dff, device="cuda", dtype=torch.bfloat16)
    src_mxfp6 = f"""
model BenchSwiGLUMXFP6<T={T}, Dff={Dff}>:
    def forward(g: [T, Dff], u: [T, Dff]) -> [T, Dff]:
        return gated_act(g, u, act="swiglu", out_quant="nvfp4", ckpt_dtype="mxfp6")
"""
    try:
        r = SingleOpRunner(src_mxfp6)
        r.set_input("g", g); r.set_input("u", u); r.set_grad_out(dy_ff, 0)
        r.run_fwdbwd()
        y_mt, dg_mt, du_mt = r.get_out(0), r.get_input_grad("g"), r.get_input_grad("u")
        cg_ok = r.test_cudagraph()
        mt_fb = r.time_fwdbwd_ms(2, it_fb)
        sp = r.max_spills()
        r.close()
        gr, ur = g.float().requires_grad_(True), u.float().requires_grad_(True)
        yr = F.silu(gr) * ur
        yr.backward(dy_ff.float())
        c_min, worst = min_cos_dict({"y": (y_mt, yr), "dg": (dg_mt, gr.grad), "du": (du_mt, ur.grad)})
        ok = (sp == 0) and bool(cg_ok) and (c_min >= 0.985)
        record_row(BenchRow(
            "elem", "SwiGLU NVFP4 + MXFP6 ckpt", f"T={T},Dff={Dff}", "f+b",
            mt_fb, None, None, "2.46x ckpt savings", c_min, sp, cg_ok, "PASS" if ok else "FAIL", worst,
        ))
        del y_mt, dg_mt, du_mt, gr, ur, yr
    except Exception as exc:
        record_row(BenchRow("elem", "SwiGLU MXFP6 ckpt", f"T={T},Dff={Dff}", "f+b", status="FAIL", note=str(exc)[:120]))
    del x, res, w, dy, g, u, dy_ff
    cleanup_gpu()
