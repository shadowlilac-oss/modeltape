"""Anti-Snowflake stress & perf-cliff cases: Grouped Tensor Core MoE."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from tests.anti_snowflake.harness import (
    CLIFF_MIN_RATIO,
    CaseResult,
    check_finite,
    cleanup,
    rec,
    rec_cliff,
    run_case,
)
from tests.bench.runner import SingleOpRunner, copy_torch_to_mt, min_cos_dict


def _ref_moe(x, w_r, w_g, w_u, w_d, *, top_k, norm_topk=True, act="swiglu", routing="softmax", bias=None, return_aux=False):
    T, _ = x.shape
    E = w_r.shape[0]
    logits = F.linear(x, w_r)
    if routing == "sigmoid":
        scores = torch.sigmoid(logits)
        sel_scores = scores + bias[None, :] if bias is not None else scores
        _, top_idx = torch.topk(sel_scores, top_k, dim=-1)
        probs = torch.gather(scores, -1, top_idx)
        if norm_topk:
            probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-12)
        p_full = scores
    else:
        p_full = F.softmax(logits, dim=-1)
        sel_scores = p_full + bias[None, :] if bias is not None else p_full
        _, top_idx = torch.topk(sel_scores, top_k, dim=-1)
        probs = torch.gather(p_full, -1, top_idx)
        if norm_topk:
            probs = probs / (probs.sum(dim=-1, keepdim=True) + 1e-12)
    y = torch.zeros_like(x)
    for e in range(E):
        mask = top_idx == e
        if not mask.any():
            continue
        t_idx, k_idx = mask.nonzero(as_tuple=True)
        xe = x[t_idx]
        g = F.linear(xe, w_g[e])
        u = F.linear(xe, w_u[e])
        h = (F.silu(g) if act == "swiglu" else F.gelu(g, approximate="tanh")) * u
        o = F.linear(h, w_d[e])
        y.index_add_(0, t_idx, o * probs[t_idx, k_idx].unsqueeze(-1))
    if not return_aux:
        return y
    f_e = torch.zeros(E, device=x.device, dtype=x.dtype)
    for e in range(E):
        f_e[e] = (top_idx == e).float().sum() / (T * top_k)
    P_e = p_full.mean(dim=0)
    lb = float(E) * (f_e * P_e).sum()
    rz = torch.zeros((), device=x.device, dtype=x.dtype) if routing == "sigmoid" else (torch.logsumexp(logits, dim=-1) ** 2).mean()
    return y, lb, rz


def stress_moe() -> None:
    print("\n=== [ANTI-SNOWFLAKE 3] Grouped MoE (E=4..128, K=1..8, Skewed/Empty Experts, Sigmoid/Bias/Aux) ===")
    torch.manual_seed(301)
    cases = [
        ("MoE tiny T=1 E=4 K=1",       1,    128, 4,   1, 128, "swiglu", "softmax", False, False),
        ("MoE odd T=7 E=8 K=2 geglu",  7,    128, 8,   2, 128, "geglu",  "softmax", False, False),
        ("MoE skewed/empty experts",   131,  256, 8,   2, 128, "swiglu", "softmax", True,  False),
        ("MoE sigmoid+bias+aux",       131,  256, 16,  4, 256, "swiglu", "sigmoid", True,  True),
        ("MoE E=64 K=6 He=768",        131,  512, 64,  6, 768, "swiglu", "softmax", False, True),
        ("MoE E=128 K=8 He=1536",      131,  512, 128, 8, 1536, "swiglu", "sigmoid", True, True),
        ("MoE T=4096 E=64 K=6",        4096, 512, 64,  6, 768, "swiglu", "softmax", True,  False),
    ]
    for cname, T, D, E, K, He, act, routing, skewed, use_aux in cases:
        def _do(T=T, D=D, E=E, K=K, He=He, act=act, routing=routing, skewed=skewed, use_aux=use_aux):
            x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.4
            w_r = torch.randn(E, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
            w_g = torch.randn(E, He, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
            w_u = torch.randn(E, He, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
            w_d = torch.randn(E, D, He, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(He))
            bias = torch.zeros(E, device="cuda", dtype=torch.float32)
            if skewed:
                w_r[E // 2 :] = 0.0
                x[:, 0] = 2.0
                w_r[0, 0] = 5.0
                w_r[E // 2 :, 0] = -10.0
                bias[E // 2 :] = -10.0
            dy = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
            if use_aux:
                src = f'model SfMoEAux<T={T}, D={D}, E={E}, K={K}, He={He}>:\n    param w_r: [E, D]\n    param w_g: [E, He, D]\n    param w_u: [E, He, D]\n    param w_d: [E, D, He]\n    buffer b_rtr: f32[E] init="zeros"\n    def forward(x: [T, D], dy: [T, D]) -> (f32[], [T, D], f32[], f32[]):\n        logits = linear(x, w_r, precision="bf16")\n        y, idx = moe(x, logits, w_g, w_u, w_d, top_k=K, norm_topk=true, act="{act}", routing="{routing}", bias=b_rtr, bias_gamma=0.0, return_idx=true)\n        lb, rz = moe_aux_loss(logits, idx, routing="{routing}")\n        loss = sum(cast(y, "f32") * cast(dy, "f32")) + 0.05 * lb + 0.01 * rz\n        return loss, y, lb, rz\n'
            else:
                src = f'model SfMoE<T={T}, D={D}, E={E}, K={K}, He={He}>:\n    param w_r: [E, D]\n    param w_g: [E, He, D]\n    param w_u: [E, He, D]\n    param w_d: [E, D, He]\n    def forward(x: [T, D]) -> [T, D]:\n        logits = linear(x, w_r, precision="bf16")\n        return moe(x, logits, w_g, w_u, w_d, top_k=K, norm_topk=true, act="{act}", routing="{routing}")\n'
            r = SingleOpRunner(src)
            r.set_input("x", x); r.set_param("w_r", w_r); r.set_param("w_g", w_g); r.set_param("w_u", w_u); r.set_param("w_d", w_d)
            if use_aux:
                copy_torch_to_mt(bias, r.model.buffer_dict()["b_rtr"])
                r.set_input("dy", dy)
                r.set_grad_out(torch.tensor(1.0, device="cuda", dtype=torch.float32), 0)
            else:
                r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            y_mt = r.get_out(1) if use_aux else r.get_out(0)
            dx_mt = r.get_input_grad("x")
            dwr_mt, dwg_mt, dwu_mt, dwd_mt = [r.get_param_grad(n) for n in ("w_r", "w_g", "w_u", "w_d")]
            lb_mt = r.get_out(2).item() if use_aux else 0.0
            rz_mt = r.get_out(3).item() if use_aux else 0.0
            cg_ok = r.test_cudagraph() if T <= 131 else True
            sp = r.max_spills()
            r.close()
            fin = check_finite(y_mt, dx_mt, dwr_mt, dwg_mt, dwu_mt, dwd_mt) and math.isfinite(lb_mt) and math.isfinite(rz_mt)
            if T <= 131 and E <= 64:
                xr, wrr, wgr, wur, wdr = [t.float().requires_grad_(True) for t in (x, w_r, w_g, w_u, w_d)]
                if use_aux:
                    yr, lbr, rzr = _ref_moe(xr, wrr, wgr, wur, wdr, top_k=K, act=act, routing=routing, bias=bias, return_aux=True)
                    ((yr * dy.float()).sum() + 0.05 * lbr + 0.01 * rzr).backward()
                else:
                    yr = _ref_moe(xr, wrr, wgr, wur, wdr, top_k=K, act=act, routing=routing, return_aux=False)
                    yr.backward(dy.float())
                c_min, worst = min_cos_dict({
                    "y": (y_mt, yr), "dx": (dx_mt, xr.grad),
                    "dw_g": (dwg_mt, wgr.grad), "dw_u": (dwu_mt, wur.grad), "dw_d": (dwd_mt, wdr.grad),
                })
                if skewed:
                    empty_max = max(dwg_mt[E // 2 :].abs().max().item(), dwd_mt[E // 2 :].abs().max().item())
                    worst += f" empty_max={empty_max:.1e}"
            else:
                c_min, worst = (1.0 if (fin and y_mt.float().norm().item() > 0 and dx_mt.float().norm().item() > 0) else 0.0), "large-finite"
            ok = fin and sp == 0 and bool(cg_ok) and (c_min >= 0.955)
            return c_min, sp, cg_ok, ok, worst
        run_case("moe", cname, f"T={T},D={D},E={E},K={K},He={He}", _do)


def cliff_moe() -> None:
    print("\n=== [PERF-CLIFF 3] Grouped MoE Stability (H_e=1536/1408/768, T=3000, GeGLU, Sigmoid, Skewed) ===")
    torch.manual_seed(803)
    m_cases = [
        ("canon",        4096, 2048, 64, 6, 1536, "swiglu", "softmax", False, False, CLIFF_MIN_RATIO),
        ("H_e=1408",     4096, 2048, 64, 6, 1408, "swiglu", "softmax", False, False, CLIFF_MIN_RATIO),
        ("H_e=1152",     2777, 2688, 64, 6, 1152, "swiglu", "softmax", False, False, CLIFF_MIN_RATIO),
        ("H_e=768",      4096, 2048, 64, 6, 768,  "swiglu", "softmax", False, False, CLIFF_MIN_RATIO),
        ("T=3000",       3000, 2048, 64, 6, 1536, "swiglu", "softmax", False, False, CLIFF_MIN_RATIO),
        ("geglu",        4096, 2048, 64, 6, 1536, "geglu",  "softmax", False, False, CLIFF_MIN_RATIO),
        ("sigmoid+aux",  4096, 2048, 64, 6, 1536, "swiglu", "sigmoid", True,  False, CLIFF_MIN_RATIO),
        ("skewed>50%",   4096, 2048, 64, 6, 1536, "swiglu", "softmax", False, True,  0.55),
    ]
    base_tf = None
    for lbl, T, D, E, K, He, act, routing, use_aux, skewed, min_r in m_cases:
        try:
            x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.4
            w_r = torch.randn(E, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
            if skewed:
                x[:, 0] = 2.0; w_r[0, 0] = 5.0; w_r[E // 2 :, 0] = -10.0
            w_g = torch.randn(E, He, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
            w_u = torch.randn(E, He, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
            w_d = torch.randn(E, D, He, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(He))
            dy = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
            if use_aux:
                src = f'model CM<T={T}, D={D}, E={E}, K={K}, He={He}>:\n    param w_r: [E, D]\n    param w_g: [E, He, D]\n    param w_u: [E, He, D]\n    param w_d: [E, D, He]\n    buffer b_rtr: f32[E] init="zeros"\n    def forward(x: [T, D]) -> f32[]:\n        logits = linear(x, w_r, precision="bf16")\n        y, idx = moe(x, logits, w_g, w_u, w_d, top_k=K, norm_topk=true, act="{act}", routing="{routing}", bias=b_rtr, bias_gamma=0.001, return_idx=true)\n        lb, rz = moe_aux_loss(logits, idx, routing="{routing}")\n        return sum(cast(y, "f32")) + 0.01 * lb + 0.001 * rz\n'
            else:
                src = f'model CM<T={T}, D={D}, E={E}, K={K}, He={He}>:\n    param w_r: [E, D]\n    param w_g: [E, He, D]\n    param w_u: [E, He, D]\n    param w_d: [E, D, He]\n    def forward(x: [T, D]) -> [T, D]:\n        logits = linear(x, w_r, precision="bf16")\n        return moe(x, logits, w_g, w_u, w_d, top_k=K, norm_topk=true, act="{act}", routing="{routing}")\n'
            r = SingleOpRunner(src)
            r.set_input("x", x); r.set_param("w_r", w_r); r.set_param("w_g", w_g); r.set_param("w_u", w_u); r.set_param("w_d", w_d)
            if use_aux:
                r.set_grad_out(torch.tensor(1.0, device="cuda", dtype=torch.float32), 0)
            else:
                r.set_grad_out(dy, 0)
            ms = r.time_fwdbwd_ms(2, 5)
            r.close()
            tf = (18.0 * T * K * D * He) / (ms * 1e9)
            if base_tf is None:
                base_tf = tf
            rec_cliff("moe", "MoE", lbl, f"T={T},He={He}", tf, base_tf, "TF", min_r)
            del x, w_r, w_g, w_u, w_d, dy
        except Exception as exc:
            rec(CaseResult("moe", f"CLIFF:MoE {lbl}", f"T={T},He={He}", "FAIL", detail=str(exc)[:120]))
        cleanup()
