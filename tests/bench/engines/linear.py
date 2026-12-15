"""ENGINE 7: Linear Attention (GDN / KDA / SSD + Conv1d+SiLU + RMSNormGated) vs sm121_linear_attention.py."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from modeltape.ir.ops import OpKind
from tests.bench.engines.elem import ref_rmsnorm
from tests.bench.runner import (
    SPEED_TOLERANCE_RATIO,
    BenchRow,
    SingleOpRunner,
    bench_torch_ms,
    cleanup_gpu,
    cosine_sim,
    load_godfile,
    min_cos_dict,
    record_row,
)


def _bench_conv_and_rmsnorm_gated(god: Any, T: int, it_f: int, it_fb: int) -> None:
    C_cv, K_cv = 8192, 4
    xc = torch.randn(T, C_cv, device="cuda", dtype=torch.bfloat16) * 0.2
    wc = torch.randn(C_cv, K_cv, device="cuda", dtype=torch.bfloat16) * 0.1
    dyc = torch.randn_like(xc)
    src_cv = f"""
model BenchConv<T={T}, C={C_cv}, K={K_cv}>:
    param w: [C, K]
    def forward(x: [T, C]) -> [T, C]:
        return silu(conv1d(x, w))
"""
    try:
        r = SingleOpRunner(src_cv)
        assert OpKind.CAUSAL_CONV1D_SILU in r.ops, f"Expected CAUSAL_CONV1D_SILU fusion, got {r.ops}"
        r.set_input("x", xc)
        r.set_param("w", wc)
        r.set_grad_out(dyc, 0)
        r.run_fwdbwd()
        yc_mt, dxc_mt, dwc_mt = r.get_out(0), r.get_input_grad("x"), r.get_param_grad("w")
        cg_ok = r.test_cudagraph()

        wc_god = wc.t().contiguous()
        xg_ref = xc.detach().requires_grad_(True)
        wg_ref = wc_god.detach().requires_grad_(True)
        yg_ref = god.sm121_causal_conv1d_silu(xg_ref, wg_ref, None, apply_silu=True)
        yg_ref.backward(dyc)
        c_fwd = cosine_sim(yc_mt, yg_ref)
        c_dx = cosine_sim(dxc_mt, xg_ref.grad)
        c_dw_direct = cosine_sim(dwc_mt, wg_ref.grad.t())
        c_dw_flip = cosine_sim(dwc_mt, wg_ref.grad.flip(0).t())
        c_min = min(c_fwd, c_dx, max(c_dw_direct, c_dw_flip))
        if c_fwd < 0.99:
            xg_r2 = xc.detach().requires_grad_(True)
            wg_r2 = wc.flip(1).t().contiguous().detach().requires_grad_(True)
            yg_r2 = god.sm121_causal_conv1d_silu(xg_r2, wg_r2, None, apply_silu=True)
            yg_r2.backward(dyc)
            c_min = min(cosine_sim(yc_mt, yg_r2), cosine_sim(dxc_mt, xg_r2.grad), cosine_sim(dwc_mt, wg_r2.grad.t().flip(1)))

        mt_f = r.time_fwd_ms(3, it_f)
        mt_fb = r.time_fwdbwd_ms(2, it_fb)
        sp = r.max_spills()
        r.close()

        god_f = bench_torch_ms(lambda: god.sm121_causal_conv1d_silu(xc, wc_god, None, apply_silu=True), 3, it_f)

        def _god_cv_fb():
            x_, w_ = xc.detach().requires_grad_(True), wc_god.detach().requires_grad_(True)
            god.sm121_causal_conv1d_silu(x_, w_, None, apply_silu=True).backward(dyc)

        god_fb = bench_torch_ms(_god_cv_fb, 2, it_fb)
        ok_fb = (sp == 0) and (c_min >= 0.999) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
        record_row(BenchRow("linear", "CausalConv1d+SiLU", f"T={T},C={C_cv},K={K_cv}", "f+b", mt_fb, god_fb, mt_fb / god_fb, f"fwd={mt_f:.2f}/{god_f:.2f}ms", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL"))
        del xc, wc, wc_god, dyc, yc_mt, dxc_mt, dwc_mt
        cleanup_gpu()
    except Exception as exc:
        record_row(BenchRow("linear", "CausalConv1d+SiLU", f"T={T},C={C_cv},K={K_cv}", "f+b", status="FAIL", note=str(exc)[:140]))

    # RMSNormGated
    H_rn, D_rn = 32, 128
    o_rn = torch.randn(T, H_rn, D_rn, device="cuda", dtype=torch.bfloat16) * 0.5
    z_rn = torch.randn_like(o_rn) * 0.5
    w_rn = torch.randn(D_rn, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    dy_rn = torch.randn_like(o_rn)
    src_rng = f"""
model BenchRNG<T={T}, H={H_rn}, D={D_rn}>:
    param w: [D] init="ones"
    def forward(o: [T, H, D], z: [T, H, D]) -> [T, H, D]:
        return rmsnorm(o, w) * silu(z)
"""
    try:
        r = SingleOpRunner(src_rng)
        assert OpKind.RMSNORM_GATED in r.ops, f"Expected RMSNORM_GATED fusion, got {r.ops}"
        r.set_input("o", o_rn)
        r.set_input("z", z_rn)
        r.set_param("w", w_rn)
        r.set_grad_out(dy_rn, 0)
        r.run_fwdbwd()
        y_mt, do_mt, dz_mt, dw_mt = r.get_out(0), r.get_input_grad("o"), r.get_input_grad("z"), r.get_param_grad("w")
        cg_ok = r.test_cudagraph()

        or_, zr_, wr_ = o_rn.float().requires_grad_(True), z_rn.float().requires_grad_(True), w_rn.float().requires_grad_(True)
        yr_ = ref_rmsnorm(or_, wr_) * F.silu(zr_)
        yr_.backward(dy_rn.float())
        c_min, worst = min_cos_dict({"y": (y_mt, yr_), "do": (do_mt, or_.grad), "dz": (dz_mt, zr_.grad), "dw": (dw_mt, wr_.grad)})
        mt_f = r.time_fwd_ms(3, it_f)
        mt_fb = r.time_fwdbwd_ms(2, it_fb)
        sp = r.max_spills()
        r.close()

        o4, z4, dy4 = o_rn.unsqueeze(0), z_rn.unsqueeze(0), dy_rn.unsqueeze(0)
        god_f = bench_torch_ms(lambda: god.sm121_rmsnorm_gated(o4, z4, w_rn, eps=1e-6), 3, it_f)

        def _god_rng_fb():
            og, zg, wg = o4.detach().requires_grad_(True), z4.detach().requires_grad_(True), w_rn.detach().requires_grad_(True)
            god.sm121_rmsnorm_gated(og, zg, wg, eps=1e-6).backward(dy4)

        god_fb = bench_torch_ms(_god_rng_fb, 2, it_fb)
        ok_fb = (sp == 0) and (c_min >= 0.999) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
        record_row(BenchRow("linear", "RMSNormGated", f"T={T},H={H_rn},D={D_rn}", "f+b", mt_fb, god_fb, mt_fb / god_fb, f"fwd={mt_f:.2f}/{god_f:.2f}ms", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
        del o_rn, z_rn, w_rn, dy_rn, or_, zr_, wr_, yr_, y_mt, do_mt, dz_mt, dw_mt
        cleanup_gpu()
    except Exception as exc:
        record_row(BenchRow("linear", "RMSNormGated", f"T={T},H={H_rn},D={D_rn}", "f+b", status="FAIL", note=str(exc)[:140]))


def _bench_recurrence_case(
    god: Any, label: str, op_name: str, T: int, Hk: int, Hv: int, D: int,
    use_l2: bool, g_is_vec: bool, it_f: int, it_fb: int,
) -> None:
    g_shape = "[T, Hv, D]" if g_is_vec else "[T, Hv]"
    l2_s = "true" if use_l2 else "false"
    Tp = 256
    qp = torch.randn(Tp, Hk, D, device="cuda", dtype=torch.bfloat16) * 0.1
    kp = torch.randn(Tp, Hk, D, device="cuda", dtype=torch.bfloat16) * 0.1
    vp = torch.randn(Tp, Hv, D, device="cuda", dtype=torch.bfloat16) * 0.1
    gp = (-F.softplus(torch.randn((Tp, Hv, D) if g_is_vec else (Tp, Hv), device="cuda")) * 0.1).to(torch.bfloat16)
    bp = torch.sigmoid(torch.randn(Tp, Hv, device="cuda")).to(torch.bfloat16)
    dop = torch.randn_like(vp)

    def _make_la_src(seq_len: int) -> str:
        if op_name == "ssd":
            return f"""
model BenchLA<T={seq_len}, Hk={Hk}, Hv={Hv}, D={D}>:
    def forward(q: [T, Hk, D], k: [T, Hk, D], v: [T, Hv, D], g: {g_shape}) -> [T, Hv, D]:
        return ssd(q, k, v, g, l2norm={l2_s})
"""
        return f"""
model BenchLA<T={seq_len}, Hk={Hk}, Hv={Hv}, D={D}>:
    def forward(q: [T, Hk, D], k: [T, Hk, D], v: [T, Hv, D], g: {g_shape}, beta: [T, Hv]) -> [T, Hv, D]:
        return {op_name}(q, k, v, g, beta, l2norm={l2_s})
"""

    rp = SingleOpRunner(_make_la_src(Tp))
    rp.set_input("q", qp)
    rp.set_input("k", kp)
    rp.set_input("v", vp)
    rp.set_input("g", gp)
    if op_name != "ssd":
        rp.set_input("beta", bp)
    rp.set_grad_out(dop, 0)
    rp.run_fwdbwd()
    op_mt = rp.get_out(0)
    dqp_mt, dkp_mt, dvp_mt, dgp_mt = [rp.get_input_grad(n) for n in ("q", "k", "v", "g")]
    dbp_mt = rp.get_input_grad("beta") if op_name != "ssd" else None
    rp.close()

    qr, kr, vr, gr, br = [t.unsqueeze(0).float().requires_grad_(True) for t in (qp, kp, vp, gp, bp)]
    or_, _ = god._ref_recurrent_unified(
        qr, kr, vr, gr, (None if op_name == "ssd" else br),
        mode=op_name, use_qk_l2norm=use_l2,
    )
    or_.backward(dop.unsqueeze(0).float())
    pairs = {"o": (op_mt, or_[0]), "dq": (dqp_mt, qr.grad[0]), "dk": (dkp_mt, kr.grad[0]), "dv": (dvp_mt, vr.grad[0]), "dg": (dgp_mt, gr.grad[0])}
    if op_name != "ssd" and br.grad is not None and dbp_mt is not None:
        pairs["dbeta"] = (dbp_mt, br.grad[0])
    c_min, worst = min_cos_dict(pairs)
    del qp, kp, vp, gp, bp, dop, qr, kr, vr, gr, br, or_, op_mt, dqp_mt, dkp_mt, dvp_mt, dgp_mt, dbp_mt
    cleanup_gpu()

    q = torch.randn(T, Hk, D, device="cuda", dtype=torch.bfloat16) * 0.1
    k = torch.randn(T, Hk, D, device="cuda", dtype=torch.bfloat16) * 0.1
    v = torch.randn(T, Hv, D, device="cuda", dtype=torch.bfloat16) * 0.1
    g = (-F.softplus(torch.randn((T, Hv, D) if g_is_vec else (T, Hv), device="cuda")) * 0.1).to(torch.bfloat16)
    beta = torch.sigmoid(torch.randn(T, Hv, device="cuda")).to(torch.bfloat16)
    do = torch.randn_like(v)

    r = SingleOpRunner(_make_la_src(T))
    r.set_input("q", q)
    r.set_input("k", k)
    r.set_input("v", v)
    r.set_input("g", g)
    if op_name != "ssd":
        r.set_input("beta", beta)
    r.set_grad_out(do, 0)
    cg_ok = r.test_cudagraph()
    mt_f = r.time_fwd_ms(3, it_f)
    mt_fb = r.time_fwdbwd_ms(2, it_fb)
    sp = r.max_spills()
    r.close()
    cleanup_gpu()

    q4, k4, v4, g4, b4, do4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), g.unsqueeze(0).float(), beta.unsqueeze(0).float(), do.unsqueeze(0)
    q4_tr = q4.detach().requires_grad_(True)

    def _god_la_f(prec: str = "mxfp8"):
        # Training forward (saves T_d/T_s checkpoints) — apples-to-apples with SingleOpRunner(enable_autodiff=True)!
        if op_name == "gdn":
            return god.sm121_chunk_gated_delta_rule(q4_tr, k4, v4, g4, b4, use_qk_l2norm_in_kernel=use_l2, precision=prec)
        if op_name == "kda":
            return god.sm121_chunk_kda(q4_tr, k4, v4, g4, b4, use_qk_l2norm_in_kernel=use_l2, precision=prec)
        return god.sm121_chunk_ssd_gla(q4_tr, k4, v4, g4, use_qk_l2norm_in_kernel=use_l2, precision=prec)

    def _god_la_fb(prec: str = "mxfp8"):
        q_, k_, v_, g_, b_ = [x_.detach().requires_grad_(True) for x_ in (q4, k4, v4, g4, b4)]
        if op_name == "gdn":
            o_, _ = god.sm121_chunk_gated_delta_rule(q_, k_, v_, g_, b_, use_qk_l2norm_in_kernel=use_l2, precision=prec)
        elif op_name == "kda":
            o_, _ = god.sm121_chunk_kda(q_, k_, v_, g_, b_, use_qk_l2norm_in_kernel=use_l2, precision=prec)
        else:
            o_, _ = god.sm121_chunk_ssd_gla(q_, k_, v_, g_, use_qk_l2norm_in_kernel=use_l2, precision=prec)
        o_.backward(do4)

    god_f = bench_torch_ms(lambda: _god_la_f("mxfp8"), 3, it_f)
    god_fb = bench_torch_ms(lambda: _god_la_fb("mxfp8"), 2, it_fb)
    ok_f = (sp == 0) and (c_min >= 0.990) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
    ok_fb = (sp == 0) and (c_min >= 0.990) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
    record_row(BenchRow("linear", label, f"T={T},{Hk}/{Hv}x{D}", "fwd", mt_f, god_f, mt_f / god_f, "", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
    record_row(BenchRow("linear", label, f"T={T},{Hk}/{Hv}x{D}", "f+b", mt_fb, god_fb, mt_fb / god_fb, "", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
    del q, k, v, g, beta, do, q4, k4, v4, g4, b4, do4
    cleanup_gpu()


def bench_linear(godfiles_dir: Path, quick: bool = False) -> None:
    print("\n=== [ENGINE 7] Linear Attention: GDN / KDA / SSD + Conv1d+SiLU + RMSNormGated (vs sm121_linear_attention.py) ===")
    god = load_godfile("sm121_linear_attention", godfiles_dir)
    torch.manual_seed(71)

    T = 4096 if quick else 16384
    it_f = 4 if quick else 8
    it_fb = 3 if quick else 5

    _bench_conv_and_rmsnorm_gated(god, T, it_f, it_fb)

    la_configs = [
        ("GDN (GVA 16->32)", "gdn", 16, 32, 128, True,  False),
        ("GDN (H=32)",       "gdn", 32, 32, 128, True,  False),
        ("KDA (H=32)",       "kda", 32, 32, 128, True,  True),
        ("SSD (H=32)",       "ssd", 32, 32, 128, False, False),
    ]
    for label, op_name, Hk, Hv, D, use_l2, g_is_vec in la_configs:
        try:
            _bench_recurrence_case(god, label, op_name, T, Hk, Hv, D, use_l2, g_is_vec, it_f, it_fb)
        except Exception as exc:
            record_row(BenchRow("linear", label, f"T={T},{Hk}/{Hv}x{D}", "f+b", status="FAIL", note=str(exc)[:140]))
