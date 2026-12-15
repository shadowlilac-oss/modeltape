"""ENGINE 4: Grouped Tensor Core MoE benchmark vs sm121_nvfp4_moe.py."""

from __future__ import annotations

import math
from pathlib import Path

import torch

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


def bench_moe(godfiles_dir: Path, quick: bool = False) -> None:
    print("\n=== [ENGINE 4] Grouped Tensor Core MoE (vs sm121_nvfp4_moe.py) ===")
    god = load_godfile("sm121_nvfp4_moe", godfiles_dir)
    torch.manual_seed(41)

    T, D, E, K, H_e = 4096, 2048, 64, 6, 1024
    it_f = 4 if quick else 10
    it_fb = 3 if quick else 8

    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.5
    w_r = torch.randn(E, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    w_g = torch.randn(E, H_e, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    w_u = torch.randn(E, H_e, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    w_d = torch.randn(E, D, H_e, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(H_e))
    dy = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)

    # 1) Exact FP32 math parity on T=256
    T_p = 256
    src_p = f"""
model BenchMoEParity<T={T_p}, D={D}, E={E}, K={K}, H_e={H_e}>:
    param w_r: [E, D]
    param w_g: [E, H_e, D]
    param w_u: [E, H_e, D]
    param w_d: [E, D, H_e]
    def forward(x: [T, D]) -> [T, D]:
        logits = linear(x, w_r, precision="bf16")
        return moe(x, logits, w_g, w_u, w_d, top_k=K, norm_topk=true)
"""
    rp = SingleOpRunner(src_p)
    xp, dyp = x[:T_p].contiguous(), dy[:T_p].contiguous()
    rp.set_input("x", xp)
    rp.set_param("w_r", w_r)
    rp.set_param("w_g", w_g)
    rp.set_param("w_u", w_u)
    rp.set_param("w_d", w_d)
    rp.set_grad_out(dyp, 0)
    rp.run_fwdbwd()
    yp_mt = rp.get_out(0)
    dxp_mt = rp.get_input_grad("x")
    dwr_mt, dwg_mt, dwu_mt, dwd_mt = rp.get_param_grad("w_r"), rp.get_param_grad("w_g"), rp.get_param_grad("w_u"), rp.get_param_grad("w_d")
    rp.close()

    xr_p = xp.float().requires_grad_(True)
    wrr = w_r.float().requires_grad_(True)
    w1r = torch.cat([w_g, w_u], dim=1).float().requires_grad_(True)
    w2r = w_d.float().requires_grad_(True)
    yr_p = god.reference_moe_fp32(
        xr_p, wrr, w1r, None, w2r, None, K,
        god.MoeActivationType.SWIGLU, god.MoeRoutingMode.TOPK_OVER_SOFTMAX, True, True,
    )
    yr_p.backward(dyp.float())
    dwg_ref, dwu_ref = w1r.grad.chunk(2, dim=1)
    c_min, worst = min_cos_dict({
        "y": (yp_mt, yr_p), "dx": (dxp_mt, xr_p.grad),
        "dw_r": (dwr_mt, wrr.grad), "dw_g": (dwg_mt, dwg_ref),
        "dw_u": (dwu_mt, dwu_ref), "dw_d": (dwd_mt, w2r.grad),
    })
    del xr_p, wrr, w1r, w2r, yr_p, yp_mt, dxp_mt, dwr_mt, dwg_mt, dwu_mt, dwd_mt
    cleanup_gpu()

    # 2) Full-scale benchmark at T=4096, D=2048, E=64, K=6, H_e=1024
    src = f"""
model BenchMoE<T={T}, D={D}, E={E}, K={K}, H_e={H_e}>:
    param w_r: [E, D]
    param w_g: [E, H_e, D]
    param w_u: [E, H_e, D]
    param w_d: [E, D, H_e]
    def forward(x: [T, D]) -> [T, D]:
        logits = linear(x, w_r, precision="bf16")
        return moe(x, logits, w_g, w_u, w_d, top_k=K, norm_topk=true)
"""
    r = SingleOpRunner(src)
    r.set_input("x", x)
    r.set_param("w_r", w_r)
    r.set_param("w_g", w_g)
    r.set_param("w_u", w_u)
    r.set_param("w_d", w_d)
    r.set_grad_out(dy, 0)
    cg_ok = r.test_cudagraph()
    mt_f = r.time_fwd_ms(3, it_f)
    mt_fb = r.time_fwdbwd_ms(2, it_fb)
    sp = r.max_spills()
    r.close()
    cleanup_gpu()

    w1_cat = torch.cat([w_g, w_u], dim=1).contiguous()
    mode_g = god.MoePrecisionMode.NVFP4_DENSE
    qw_cached = god.quantize_moe_weights(w1_cat, w_d, E=E, mode=mode_g, is_glu=True, concat_layout=True, need_grad=True)

    x_tr = x.detach().requires_grad_(True)

    def _god_fwd_fresh():
        # Training forward (saves checkpoints for backward) — apples-to-apples with SingleOpRunner(enable_autodiff=True)!
        god.sm121_nvfp4_moe(
            x_tr, w_r, w1_cat, None, w_d, None, K,
            mode=mode_g, routing_mode=god.MoeRoutingMode.TOPK_OVER_SOFTMAX,
            norm_topk_probs=True, concat_layout=True, use_clc=True, prequant_weights=None,
        )

    def _god_fb_fresh():
        xg, wrg, w1g, w2g = [t.detach().requires_grad_(True) for t in (x, w_r, w1_cat, w_d)]
        o, _, _ = god.sm121_nvfp4_moe(
            xg, wrg, w1g, None, w2g, None, K,
            mode=mode_g, routing_mode=god.MoeRoutingMode.TOPK_OVER_SOFTMAX,
            norm_topk_probs=True, concat_layout=True, use_clc=True, prequant_weights=None,
        )
        o.backward(dy)

    def _god_fb_cached():
        xg, wrg, w1g, w2g = [t.detach().requires_grad_(True) for t in (x, w_r, w1_cat, w_d)]
        o, _, _ = god.sm121_nvfp4_moe(
            xg, wrg, w1g, None, w2g, None, K,
            mode=mode_g, routing_mode=god.MoeRoutingMode.TOPK_OVER_SOFTMAX,
            norm_topk_probs=True, concat_layout=True, use_clc=True, prequant_weights=qw_cached,
        )
        o.backward(dy)

    god_f = bench_torch_ms(_god_fwd_fresh, 2, it_f)
    god_fb = bench_torch_ms(_god_fb_fresh, 2, it_fb)
    god_fb_c = bench_torch_ms(_god_fb_cached, 2, it_fb)
    fwd_fl = god.moe_canonical_flops(T, D, H_e, K, is_glu=True, backward=False)
    fb_fl = god.moe_canonical_flops(T, D, H_e, K, is_glu=True, backward=True)
    # Hardware NVFP4 across 4 chained E2M1 quants in MoE fwd+bwd has godfile floor dx=0.95988 vs FP32 ref!
    ok_f = (sp == 0) and (c_min >= 0.955) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
    ok_fb = (sp == 0) and (c_min >= 0.955) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
    record_row(BenchRow("moe", "Grouped MoE (SwiGLU)", f"T={T},D={D},E={E},K={K},He={H_e}", "fwd", mt_f, god_f, mt_f / god_f, f"{fwd_fl/(mt_f*1e9):5.1f}TF", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
    record_row(BenchRow("moe", "Grouped MoE (SwiGLU)", f"T={T},D={D},E={E},K={K},He={H_e}", "f+b", mt_fb, god_fb, mt_fb / god_fb, f"{fb_fl/(mt_fb*1e9):5.1f}TF (cachedGod={god_fb_c:.1f}ms)", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))

    del x, w_r, w_g, w_u, w_d, w1_cat, dy, qw_cached
    cleanup_gpu()
