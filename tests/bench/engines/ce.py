"""ENGINE 2: Chunked & HiRE Cross-Entropy benchmark vs sm121_fused_loss_elementwise.py."""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn.functional as F

from modeltape.ir.ops import OpKind
from tests.bench.runner import (
    SPEED_TOLERANCE_RATIO,
    BenchRow,
    SingleOpRunner,
    bench_torch_ms,
    cleanup_gpu,
    cosine_sim,
    load_godfile,
    record_row,
)


def chunked_fp32_ce_ref(
    x: torch.Tensor, w: torch.Tensor, targets: torch.Tensor, softcap: float = 0.0, v_chunk: int = 8192
) -> tuple[float, torch.Tensor, torch.Tensor]:
    """O(1)-VRAM exact FP32 PyTorch Cross-Entropy oracle (safe at V=151936!)."""
    T, D = x.shape
    V = w.shape[0]
    xf = x.float()
    tgt = targets.long()

    lse = torch.full((T,), float("-inf"), device="cuda", dtype=torch.float32)
    t_logit = torch.zeros((T,), device="cuda", dtype=torch.float32)
    for v0 in range(0, V, v_chunk):
        v1 = min(V, v0 + v_chunk)
        lg = F.linear(xf, w[v0:v1].float())
        if softcap > 0.0:
            lg = softcap * torch.tanh(lg / softcap)
        lse = torch.logaddexp(lse, torch.logsumexp(lg, dim=-1))
        mask = (tgt >= v0) & (tgt < v1)
        if mask.any():
            idx = (tgt[mask] - v0).unsqueeze(-1)
            t_logit[mask] = lg[mask].gather(-1, idx).squeeze(-1)
    loss = (lse - t_logit).mean().item()

    dx = torch.zeros_like(xf)
    dw = torch.zeros((V, D), device="cuda", dtype=torch.float32)
    inv_t = 1.0 / float(T)
    for v0 in range(0, V, v_chunk):
        v1 = min(V, v0 + v_chunk)
        wf = w[v0:v1].float()
        raw = F.linear(xf, wf)
        if softcap > 0.0:
            th = torch.tanh(raw / softcap)
            lg = softcap * th
            d_cap = 1.0 - th * th
        else:
            lg = raw
            d_cap = None
        probs = torch.exp(lg - lse.unsqueeze(-1))
        mask = (tgt >= v0) & (tgt < v1)
        if mask.any():
            rows = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            probs[rows, tgt[mask] - v0] -= 1.0
        dl = probs * inv_t
        if d_cap is not None:
            dl = dl * d_cap
        dx.addmm_(dl, wf)
        dw[v0:v1].addmm_(dl.t(), xf)
    return loss, dx, dw


def bench_ce(godfiles_dir: Path, quick: bool = False) -> None:
    print("\n=== [ENGINE 2] Chunked & HiRE Cross-Entropy (vs sm121_fused_loss_elementwise.py) ===")
    god = load_godfile("sm121_fused_loss_elementwise", godfiles_dir)
    torch.manual_seed(23)

    T, D, V = 4096, 4096, 151936
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.5
    w = torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * (0.5 / math.sqrt(D))
    with torch.no_grad():
        w[:512] += x[:512].mean(0, keepdim=True) * 0.5
    targets = torch.randint(0, V, (T,), device="cuda", dtype=torch.int32)
    targets[: T // 2] = torch.randint(0, 512, (T // 2,), device="cuda", dtype=torch.int32)

    it_ce = 2 if quick else 3
    ref_loss, ref_dx, ref_dw = chunked_fp32_ce_ref(x, w, targets, softcap=30.0)

    # Exact Chunked CE (`hire=false`, softcap=30.0)
    src_ce_exact = f"""
model BenchCEExact<T={T}, D={D}, V={V}>:
    param w_lm: [V, D]
    def forward(x: [T, D], targets: i32[T]) -> f32[]:
        return ce(x, w_lm, targets, softcap=30.0, hire=false)
"""
    try:
        r = SingleOpRunner(src_ce_exact)
        r.set_input("x", x)
        r.set_input("targets", targets)
        r.set_param("w_lm", w)
        r.init_default_bwd_seeds()
        r.run_fwdbwd()
        l_mt = r.get_out(0).item()
        dx_mt, dw_mt = r.get_input_grad("x"), r.get_param_grad("w_lm")
        cg_ok = r.test_cudagraph()
        c_dx = cosine_sim(dx_mt, ref_dx)
        c_dw = cosine_sim(dw_mt, ref_dw)
        l_rel = abs(l_mt - ref_loss) / (abs(ref_loss) + 1e-6)
        c_min = min(c_dx, c_dw)
        mt_fb = r.time_fwdbwd_ms(1, it_ce)
        sp = r.max_spills()
        r.close()
        del dx_mt, dw_mt
        cleanup_gpu()

        def _god_ce_bf16():
            hx = x.detach().requires_grad_(True)
            wx = w.detach().requires_grad_(True)
            god.sm121_chunked_cross_entropy(hx, wx, targets, softcap=30.0, compute_mode="bf16").backward()

        def _god_ce_fp4():
            hx = x.detach().requires_grad_(True)
            wx = w.detach().requires_grad_(True)
            god.sm121_chunked_cross_entropy(hx, wx, targets, softcap=30.0, compute_mode="nvfp4").backward()

        god_bf16 = bench_torch_ms(_god_ce_bf16, 1, it_ce)
        god_fp4 = bench_torch_ms(_god_ce_fp4, 1, it_ce)
        eq_tf = (6.0 * T * V * D) / (mt_fb * 1e9)
        ok = (sp == 0) and (l_rel < 5e-3) and (c_min >= 0.995) and bool(cg_ok) and (mt_fb / god_bf16 <= SPEED_TOLERANCE_RATIO)
        record_row(BenchRow(
            "ce", "Chunked CE (exact, softcap=30)", f"T={T},D={D},V={V}", "f+b",
            mt_fb, god_bf16, mt_fb / god_bf16, f"{eq_tf:5.1f}TF (godFP4={god_fp4:.1f}ms)",
            c_min, sp, cg_ok, "PASS" if ok else "FAIL", f"l_rel={l_rel:.2e} dX={c_dx:.5f} dW={c_dw:.5f}",
        ))
    except Exception as exc:
        record_row(BenchRow("ce", "Chunked CE (exact)", f"T={T},D={D},V={V}", "f+b", status="FAIL", note=str(exc)[:120]))

    # Exact Low-Bit Chunked CE (`precision="nvfp4" | "mxfp8" | "hybrid"`, `hire=false`)
    for cm_lbl, cos_g, lrel_g in [("mxfp8", 0.993, 1.5e-2), ("hybrid", 0.985, 2.0e-2), ("nvfp4", 0.980, 3.0e-2)]:
        src_lb = f"""
model BenchCELowBit<T={T}, D={D}, V={V}>:
    param w_lm: [V, D]
    def forward(x: [T, D], targets: i32[T]) -> f32[]:
        return ce(x, w_lm, targets, softcap=30.0, precision="{cm_lbl}", hire=false)
"""
        try:
            r = SingleOpRunner(src_lb)
            assert OpKind.CE in r.ops and OpKind.HIRE_CE not in r.ops, f"Expected exact CE, got {r.ops}"
            r.set_input("x", x); r.set_input("targets", targets); r.set_param("w_lm", w)
            r.init_default_bwd_seeds()
            r.run_fwdbwd()
            l_mt = r.get_out(0).item()
            dx_mt, dw_mt = r.get_input_grad("x"), r.get_param_grad("w_lm")
            cg_ok = r.test_cudagraph()
            c_dx, c_dw = cosine_sim(dx_mt, ref_dx), cosine_sim(dw_mt, ref_dw)
            l_rel = abs(l_mt - ref_loss) / (abs(ref_loss) + 1e-6)
            c_min = min(c_dx, c_dw)
            mt_fb = r.time_fwdbwd_ms(1, it_ce)
            sp = r.max_spills()
            r.close()
            del dx_mt, dw_mt
            cleanup_gpu()

            def _god_lb(cm=cm_lbl):
                hx = x.detach().requires_grad_(True)
                wx = w.detach().requires_grad_(True)
                god.sm121_chunked_cross_entropy(hx, wx, targets, softcap=30.0, compute_mode=cm).backward()

            god_lb = bench_torch_ms(_god_lb, 1, it_ce)
            eq_tf = (6.0 * T * V * D) / (mt_fb * 1e9)
            ok = (sp == 0) and (l_rel < lrel_g) and (c_min >= cos_g) and bool(cg_ok)
            record_row(BenchRow(
                "ce", f"Chunked CE ({cm_lbl}, exact)", f"T={T},D={D},V={V}", "f+b",
                mt_fb, god_lb, mt_fb / god_lb, f"{eq_tf:5.1f}TF",
                c_min, sp, cg_ok, "PASS" if ok else "FAIL", f"l_rel={l_rel:.2e} dX={c_dx:.4f} dW={c_dw:.4f}",
            ))
        except Exception as exc:
            record_row(BenchRow("ce", f"Chunked CE ({cm_lbl})", f"T={T},D={D},V={V}", "f+b", status="FAIL", note=str(exc)[:120]))

    # HiRE CE (`V=151936`, auto-promoted to OpKind.HIRE_CE!)
    src_ce_hire = f"""
model BenchCEHiRE<T={T}, D={D}, V={V}>:
    param w_lm: [V, D]
    def forward(x: [T, D], targets: i32[T]) -> f32[]:
        return ce(x, w_lm, targets, softcap=30.0)
"""
    try:
        r = SingleOpRunner(src_ce_hire)
        assert OpKind.HIRE_CE in r.ops, f"Expected HIRE_CE auto-promotion at V={V}, got {r.ops}"
        r.set_input("x", x)
        r.set_input("targets", targets)
        r.set_param("w_lm", w)
        r.init_default_bwd_seeds()
        r.run_fwdbwd()
        l_mt = r.get_out(0).item()
        dx_mt, dw_mt = r.get_input_grad("x"), r.get_param_grad("w_lm")
        cg_ok = r.test_cudagraph()
        c_dx = cosine_sim(dx_mt, ref_dx)
        c_dw = cosine_sim(dw_mt, ref_dw)
        l_rel = abs(l_mt - ref_loss) / (abs(ref_loss) + 1e-6)
        c_min = min(c_dx, c_dw)
        mt_fb = r.time_fwdbwd_ms(1, it_ce)
        sp = r.max_spills()
        r.close()
        del dx_mt, dw_mt
        cleanup_gpu()

        def _god_hire_bf16():
            hx = x.detach().requires_grad_(True)
            wx = w.detach().requires_grad_(True)
            god.sm121_hire_cross_entropy(hx, wx, targets, softcap=30.0, k_mass=6144, k_rand=2048, stage2_mode="bf16").backward()

        def _god_hire_fp4():
            hx = x.detach().requires_grad_(True)
            wx = w.detach().requires_grad_(True)
            god.sm121_hire_cross_entropy(hx, wx, targets, softcap=30.0, k_mass=6144, k_rand=2048, stage2_mode="nvfp4").backward()

        god_h_bf = bench_torch_ms(_god_hire_bf16, 1, it_ce)
        god_h_f4 = bench_torch_ms(_god_hire_fp4, 1, it_ce)
        eq_tf = (6.0 * T * V * D) / (mt_fb * 1e9)
        ok = (sp == 0) and (l_rel < 3e-2) and (c_dx >= 0.985) and (c_dw >= 0.980) and bool(cg_ok) and (mt_fb / god_h_bf <= SPEED_TOLERANCE_RATIO)
        record_row(BenchRow(
            "ce", "HiRE CE (V=151936, softcap=30)", f"T={T},D={D},V={V}", "f+b",
            mt_fb, god_h_bf, mt_fb / god_h_bf, f"{eq_tf:5.1f}eTF (godFP4={god_h_f4:.1f}ms)",
            c_min, sp, cg_ok, "PASS" if ok else "FAIL", f"l_rel={l_rel:.2e} dX={c_dx:.5f} dW={c_dw:.5f}",
        ))
    except Exception as exc:
        record_row(BenchRow("ce", "HiRE CE (V=151936)", f"T={T},D={D},V={V}", "f+b", status="FAIL", note=str(exc)[:120]))

    del x, w, targets, ref_dx, ref_dw
    cleanup_gpu()
