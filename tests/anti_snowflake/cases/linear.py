"""Anti-Snowflake stress & perf-cliff cases: Linear Attention (GDN / KDA / SSD / Conv1d / RMSNormGated)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tests.anti_snowflake.harness import CaseResult, check_finite, cleanup, rec, rec_cliff, run_case
from tests.bench.engines.elem import ref_rmsnorm
from tests.bench.runner import SingleOpRunner, min_cos_dict


def _ref_la_fp32(q, k, v, g, beta, mode: str, l2norm: bool, cu: list[int] | None = None):
    T, Hk, Dk = q.shape
    _, Hv, Dv = v.shape
    rep = Hv // Hk
    scale = Dk ** -0.5
    qf, kf, vf = q.float(), k.float(), v.float()
    if l2norm:
        qf = qf * torch.rsqrt(qf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
        kf = kf * torch.rsqrt(kf.pow(2).sum(dim=-1, keepdim=True) + 1e-6)
    qf = qf.repeat_interleave(rep, dim=1) * scale
    kf = kf.repeat_interleave(rep, dim=1)
    gf = g.float()
    bf = beta.float() if beta is not None else None
    bounds = [(cu[i], cu[i + 1]) for i in range(len(cu) - 1)] if cu is not None else [(0, T)]
    outs = torch.zeros(T, Hv, Dv, device=q.device, dtype=torch.float32)
    for s, e in bounds:
        if e <= s:
            continue
        S = torch.zeros(Hv, Dk, Dv, device=q.device, dtype=torch.float32)
        for t in range(s, e):
            qt, kt, vt = qf[t], kf[t], vf[t]
            if mode == "kda":
                S = S * torch.exp(gf[t]).unsqueeze(-1)
                pred = torch.einsum("hkv,hk->hv", S, kt)
                delta = bf[t].unsqueeze(-1) * (vt - pred)
                S = S + torch.einsum("hk,hv->hkv", kt, delta)
            elif mode == "gdn":
                S = S * torch.exp(gf[t])[:, None, None]
                pred = torch.einsum("hkv,hk->hv", S, kt)
                delta = bf[t].unsqueeze(-1) * (vt - pred)
                S = S + torch.einsum("hk,hv->hkv", kt, delta)
            else:
                S = S * torch.exp(gf[t])[:, None, None]
                S = S + torch.einsum("hk,hv->hkv", kt, vt if bf is None else (vt * bf[t].unsqueeze(-1)))
            outs[t] = torch.einsum("hkv,hk->hv", S, qt)
    return outs


def _stress_conv_and_rmsnorm_gated() -> None:
    for cname, T, C, K, ragged in [
        ("Conv1d K=4 tiny T=1 odd C=17", 1,     17,   4, False),
        ("Conv1d K=3 odd T=17 C=73",     17,    73,   3, False),
        ("Conv1d K=4 ragged 1tok+empty", 131,   192,  4, True),
        ("Conv1d K=3 ragged 1tok+empty", 131,   73,   3, True),
        ("Conv1d K=4 T=32768 C=1024",    32768, 1024, 4, False),
    ]:
        def _do(T=T, C=C, K=K, ragged=ragged):
            x = torch.randn(T, C, device="cuda", dtype=torch.bfloat16) * 0.3
            w = torch.randn(C, K, device="cuda", dtype=torch.bfloat16) * 0.2
            dy = torch.randn_like(x)
            cu = torch.tensor([0, 1, 1, 18, 19, 73, 131, 131, 131], device="cuda", dtype=torch.int32) if ragged else None
            cu_sig = f", cu: i32[{cu.numel()}]" if cu is not None else ""
            cu_kw = ", cu_seqlens=cu" if cu is not None else ""
            src = f"model SfConv<T={T}, C={C}, K={K}>:\n    param w: [C, K]\n    def forward(x: [T, C]{cu_sig}) -> [T, C]:\n        return silu(conv1d(x, w{cu_kw}))\n"
            r = SingleOpRunner(src)
            r.set_input("x", x); r.set_param("w", w)
            if cu is not None:
                r.set_input("cu", cu)
            r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            y_mt, dx_mt, dw_mt = r.get_out(0), r.get_input_grad("x"), r.get_param_grad("w")
            cg_ok = r.test_cudagraph() if T <= 4096 else True
            sp = r.max_spills()
            r.close()
            fin = check_finite(y_mt, dx_mt, dw_mt)
            if T <= 131:
                xr, wr = x.float().requires_grad_(True), w.float().requires_grad_(True)
                bounds = [(cu[i].item(), cu[i + 1].item()) for i in range(cu.numel() - 1)] if cu is not None else [(0, T)]
                ys = []
                for s, e in bounds:
                    if e <= s:
                        continue
                    xs = xr[s:e].t().unsqueeze(0)
                    ys.append(F.silu(F.conv1d(F.pad(xs, (K - 1, 0)), wr.unsqueeze(1), groups=C))[0].t())
                yr = torch.cat(ys, dim=0)
                yr.backward(dy.float())
                c_min, worst = min_cos_dict({"y": (y_mt, yr), "dx": (dx_mt, xr.grad), "dw": (dw_mt, wr.grad)})
            else:
                c_min, worst = (1.0 if (fin and y_mt.float().norm().item() > 0) else 0.0), "32K-finite"
            return c_min, sp, cg_ok, (fin and sp == 0 and bool(cg_ok) and c_min >= 0.998), worst
        run_case("linear", cname, f"T={T},C={C},K={K}", _do)

    for T, H, D in [(1, 2, 17), (17, 4, 73), (131, 4, 128), (131, 2, 1024), (131, 1, 4096), (32768, 8, 128)]:
        def _do(T=T, H=H, D=D):
            o = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16) * 0.4
            z = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16) * 0.4
            w = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
            dy = torch.randn_like(o)
            src = f'model SfRNG<T={T}, H={H}, D={D}>:\n    param w: [D] init="ones"\n    def forward(o: [T, H, D], z: [T, H, D]) -> [T, H, D]:\n        return rmsnorm(o, w) * silu(z)\n'
            r = SingleOpRunner(src)
            r.set_input("o", o); r.set_input("z", z); r.set_param("w", w); r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            y_mt, do_mt, dz_mt, dw_mt = r.get_out(0), r.get_input_grad("o"), r.get_input_grad("z"), r.get_param_grad("w")
            cg_ok = r.test_cudagraph() if T <= 4096 else True
            sp = r.max_spills()
            r.close()
            fin = check_finite(y_mt, do_mt, dz_mt, dw_mt)
            sl = min(T, 256)
            or_, zr_, wr_ = o[:sl].float().requires_grad_(True), z[:sl].float().requires_grad_(True), w.float().requires_grad_(True)
            yr_ = ref_rmsnorm(or_, wr_) * F.silu(zr_)
            yr_.backward(dy[:sl].float())
            pairs = {"y": (y_mt[:sl], yr_), "do": (do_mt[:sl], or_.grad), "dz": (dz_mt[:sl], zr_.grad)}
            if sl == T:
                pairs["dw"] = (dw_mt, wr_.grad)
            c_min, worst = min_cos_dict(pairs)
            return c_min, sp, cg_ok, (fin and sp == 0 and bool(cg_ok) and c_min >= 0.998), worst
        run_case("linear", "RMSNormGated", f"T={T},H={H},D={D}", _do)


def stress_linear() -> None:
    print("\n=== [ANTI-SNOWFLAKE 5] Linear Attention (GDN/KDA/SSD/Conv1d/RMSNormGated Anti-Snowflake) ===")
    torch.manual_seed(501)
    _stress_conv_and_rmsnorm_gated()

    la_cases = [
        ("GDN tiny T=1 odd 48/80",         "gdn", 1,     1,  4,  48,  80,  True,  False, "normal"),
        ("GDN T=17 GVA 1->4 64/128",       "gdn", 17,    1,  4,  64,  128, True,  False, "normal"),
        ("GDN T=131 256/64 l2=F",          "gdn", 131,   2,  4,  256, 64,  False, False, "normal"),
        ("GDN ragged 1tok+empty",          "gdn", 131,   2,  4,  128, 128, True,  True,  "normal"),
        ("GDN adversarial weak g~0 b=1.9", "gdn", 131,   2,  4,  128, 128, True,  False, "weak"),
        ("GDN adversarial strong g=-10",   "gdn", 131,   2,  4,  64,  64,  True,  False, "strong"),
        ("KDA T=17 odd 48/80",             "kda", 17,    2,  4,  48,  80,  True,  False, "normal"),
        ("KDA ragged 1tok+empty",          "kda", 131,   2,  4,  128, 128, True,  True,  "normal"),
        ("KDA adversarial strong g=-10",   "kda", 131,   2,  4,  64,  64,  True,  False, "strong"),
        ("SSD T=17 256/64",                "ssd", 17,    4,  4,  256, 64,  False, False, "normal"),
        ("SSD ragged 1tok+empty",          "ssd", 131,   4,  16, 64,  128, False, True,  "normal"),
        ("GDN T=32768 GVA 4->16",          "gdn", 32768, 4,  16, 128, 128, True,  False, "normal"),
        ("SSD T=32768 H=8 par-scan",       "ssd", 32768, 8,  8,  128, 128, False, False, "normal"),
    ]
    for cname, mode, T, Hk, Hv, Dk, Dv, l2, ragged, decay_mode in la_cases:
        def _do(mode=mode, T=T, Hk=Hk, Hv=Hv, Dk=Dk, Dv=Dv, l2=l2, ragged=ragged, decay_mode=decay_mode):
            q = torch.randn(T, Hk, Dk, device="cuda", dtype=torch.bfloat16) * 0.1
            k = torch.randn(T, Hk, Dk, device="cuda", dtype=torch.bfloat16) * 0.1
            v = torch.randn(T, Hv, Dv, device="cuda", dtype=torch.bfloat16) * 0.1
            g_sh = (T, Hv, Dk) if mode == "kda" else (T, Hv)
            if decay_mode == "weak":
                g = torch.full(g_sh, -1e-4, device="cuda", dtype=torch.bfloat16)
                beta = torch.full((T, Hv), 1.9, device="cuda", dtype=torch.bfloat16)
            elif decay_mode == "strong":
                g = torch.full(g_sh, -10.0, device="cuda", dtype=torch.bfloat16)
                beta = torch.sigmoid(torch.randn(T, Hv, device="cuda")).to(torch.bfloat16)
            else:
                g = (-F.softplus(torch.randn(g_sh, device="cuda")) * 0.15).to(torch.bfloat16)
                beta = torch.sigmoid(torch.randn(T, Hv, device="cuda")).to(torch.bfloat16)
            do = torch.randn(T, Hv, Dv, device="cuda", dtype=torch.bfloat16)
            cu = torch.tensor([0, 1, 1, 18, 19, 73, 131, 131, 131], device="cuda", dtype=torch.int32) if ragged else None
            g_type = "[T, Hv, Dk]" if mode == "kda" else "[T, Hv]"
            cu_sig = f", cu: i32[{cu.numel()}]" if cu is not None else ""
            cu_kw = ", cu_seqlens=cu" if cu is not None else ""
            l2_s = "true" if l2 else "false"
            if mode == "ssd":
                src = f"model SfLA<T={T}, Hk={Hk}, Hv={Hv}, Dk={Dk}, Dv={Dv}>:\n    def forward(q: [T, Hk, Dk], k: [T, Hk, Dk], v: [T, Hv, Dv], g: {g_type}{cu_sig}) -> [T, Hv, Dv]:\n        return ssd(q, k, v, g, l2norm={l2_s}{cu_kw})\n"
            else:
                src = f"model SfLA<T={T}, Hk={Hk}, Hv={Hv}, Dk={Dk}, Dv={Dv}>:\n    def forward(q: [T, Hk, Dk], k: [T, Hk, Dk], v: [T, Hv, Dv], g: {g_type}, beta: [T, Hv]{cu_sig}) -> [T, Hv, Dv]:\n        return {mode}(q, k, v, g, beta, l2norm={l2_s}{cu_kw})\n"
            r = SingleOpRunner(src)
            r.set_input("q", q); r.set_input("k", k); r.set_input("v", v); r.set_input("g", g)
            if mode != "ssd":
                r.set_input("beta", beta)
            if cu is not None:
                r.set_input("cu", cu)
            r.set_grad_out(do, 0)
            r.run_fwdbwd()
            o_mt = r.get_out(0)
            dq_mt, dk_mt, dv_mt, dg_mt = [r.get_input_grad(n) for n in ("q", "k", "v", "g")]
            db_mt = r.get_input_grad("beta") if mode != "ssd" else None
            cg_ok = r.test_cudagraph() if T <= 4096 else True
            sp = r.max_spills()
            r.close()
            fin = check_finite(o_mt, dq_mt, dk_mt, dv_mt, dg_mt, db_mt)
            if T <= 131:
                qr, kr, vr, gr = [t.float().requires_grad_(True) for t in (q, k, v, g)]
                br = beta.float().requires_grad_(True) if mode != "ssd" else None
                or_ = _ref_la_fp32(qr, kr, vr, gr, br, mode, l2, cu.tolist() if cu is not None else None)
                or_.backward(do.float())
                pairs = {"o": (o_mt, or_), "dq": (dq_mt, qr.grad), "dk": (dk_mt, kr.grad), "dv": (dv_mt, vr.grad)}
                if gr.grad.norm().item() > 1e-6:
                    pairs["dg"] = (dg_mt, gr.grad)
                if br is not None and br.grad is not None and br.grad.norm().item() > 1e-6:
                    pairs["dbeta"] = (db_mt, br.grad)
                c_min, worst = min_cos_dict(pairs)
            else:
                c_min, worst = (1.0 if (fin and o_mt.float().norm().item() > 0 and dq_mt.float().norm().item() > 0) else 0.0), "32K-finite"
            cos_gate = 0.920 if decay_mode == "weak" else 0.990
            return c_min, sp, cg_ok, (fin and sp == 0 and bool(cg_ok) and c_min >= cos_gate), worst
        run_case("linear", cname, f"T={T},{Hk}/{Hv},{Dk}/{Dv}", _do)


def cliff_linear() -> None:
    print("\n=== [PERF-CLIFF 5] Linear Attention Stability (Conv1d / RMSNormGated / GDN / KDA / SSD) ===")
    torch.manual_seed(805)
    base_bw = None
    for lbl, T, C, K, n_docs in [("canon K=4", 8192, 4096, 4, 1), ("C=3584", 8192, 3584, 4, 1), ("C=2688,T=2777", 2777, 2688, 4, 1), ("T=3000", 3000, 4096, 4, 1), ("ragged 8d", 8192, 4096, 4, 8), ("K=3", 8192, 4096, 3, 1)]:
        try:
            x = torch.randn(T, C, device="cuda", dtype=torch.bfloat16)
            w = torch.randn(C, K, device="cuda", dtype=torch.bfloat16) * 0.2
            dy = torch.randn(T, C, device="cuda", dtype=torch.bfloat16)
            cu = torch.linspace(0, T, n_docs + 1, device="cuda").to(torch.int32) if n_docs > 1 else None
            cu_sig = f", cu: i32[{n_docs + 1}]" if cu is not None else ""
            cu_kw = ", cu_seqlens=cu" if cu is not None else ""
            src = f"model CCV<T={T}, C={C}, K={K}>:\n    param w: [C, K]\n    def forward(x: [T, C]{cu_sig}) -> [T, C]:\n        return silu(conv1d(x, w{cu_kw}))\n"
            r = SingleOpRunner(src)
            r.set_input("x", x); r.set_param("w", w)
            if cu is not None:
                r.set_input("cu", cu)
            r.set_grad_out(dy, 0)
            ms = r.time_fwdbwd_ms(3, 8)
            r.close()
            bw = (5.0 * T * C * 2.0) / (ms * 1e6)
            if base_bw is None:
                base_bw = bw
            rec_cliff("linear", "Conv1d+SiLU", lbl, f"T={T},C={C},K={K}", bw, base_bw, "GB/s")
            del x, w, dy, cu
        except Exception as exc:
            rec(CaseResult("linear", f"CLIFF:Conv1d {lbl}", f"T={T},C={C},K={K}", "FAIL", detail=str(exc)[:120]))
        cleanup()

    base_bw = None
    for lbl, T, H, D in [("canon D=128", 8192, 32, 128), ("D=64", 8192, 64, 64), ("D=96", 8192, 32, 96), ("D=256", 8192, 16, 256), ("T=3000", 3000, 32, 128)]:
        try:
            o = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16)
            z = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16)
            w = torch.ones(D, device="cuda", dtype=torch.bfloat16)
            dy = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16)
            src = f'model CRNG<T={T}, H={H}, D={D}>:\n    param w: [D] init="ones"\n    def forward(o: [T, H, D], z: [T, H, D]) -> [T, H, D]:\n        return rmsnorm(o, w) * silu(z)\n'
            r = SingleOpRunner(src)
            r.set_input("o", o); r.set_input("z", z); r.set_param("w", w); r.set_grad_out(dy, 0)
            ms = r.time_fwdbwd_ms(3, 8)
            r.close()
            bw = (8.0 * T * H * D * 2.0) / (ms * 1e6)
            if base_bw is None:
                base_bw = bw
            rec_cliff("linear", "RMSNormGated", lbl, f"T={T},H={H},D={D}", bw, base_bw, "GB/s")
            del o, z, w, dy
        except Exception as exc:
            rec(CaseResult("linear", f"CLIFF:RMSNormGated {lbl}", f"T={T},H={H},D={D}", "FAIL", detail=str(exc)[:120]))
        cleanup()

    for mode, cases in [
        ("gdn", [("canon", 8192, 16, 16, 128, 128, True, 1), ("T=2777", 2777, 16, 16, 128, 128, True, 1), ("T=3000", 3000, 16, 16, 128, 128, True, 1), ("T=4000", 4000, 16, 16, 128, 128, True, 1), ("l2=False", 8192, 16, 16, 128, 128, False, 1), ("ragged 8d", 8192, 16, 16, 128, 128, True, 8), ("GVA 8->16", 8192, 8, 16, 128, 128, True, 1), ("D=64", 8192, 32, 32, 64, 64, True, 1)]),
        ("kda", [("canon", 8192, 16, 16, 128, 128, True, 1), ("T=3000", 3000, 16, 16, 128, 128, True, 1), ("l2=False", 8192, 16, 16, 128, 128, False, 1), ("ragged 8d", 8192, 16, 16, 128, 128, True, 8), ("D=64", 8192, 32, 32, 64, 64, True, 1)]),
        ("ssd", [("canon", 8192, 16, 16, 128, 128, False, 1), ("T=3000", 3000, 16, 16, 128, 128, False, 1), ("ragged 8d", 8192, 16, 16, 128, 128, False, 8), ("H=8 parscan", 8192, 8, 8, 128, 128, False, 1), ("D=64", 8192, 32, 32, 64, 64, False, 1)]),
    ]:
        base_tf = None
        for lbl, T, Hk, Hv, Dk, Dv, l2, n_docs in cases:
            try:
                q = torch.randn(T, Hk, Dk, device="cuda", dtype=torch.bfloat16) * 0.1
                k = torch.randn(T, Hk, Dk, device="cuda", dtype=torch.bfloat16) * 0.1
                v = torch.randn(T, Hv, Dv, device="cuda", dtype=torch.bfloat16) * 0.1
                g_sh = (T, Hv, Dk) if mode == "kda" else (T, Hv)
                g = (-F.softplus(torch.randn(g_sh, device="cuda")) * 0.1).to(torch.bfloat16)
                beta = torch.sigmoid(torch.randn(T, Hv, device="cuda")).to(torch.bfloat16)
                do = torch.randn(T, Hv, Dv, device="cuda", dtype=torch.bfloat16)
                cu = torch.linspace(0, T, n_docs + 1, device="cuda").to(torch.int32) if n_docs > 1 else None
                gt = "[T, Hv, Dk]" if mode == "kda" else "[T, Hv]"
                cu_sig = f", cu: i32[{n_docs + 1}]" if cu is not None else ""
                cu_kw = ", cu_seqlens=cu" if cu is not None else ""
                l2s = "true" if l2 else "false"
                if mode == "ssd":
                    src = f"model CLA<T={T}, Hk={Hk}, Hv={Hv}, Dk={Dk}, Dv={Dv}>:\n    def forward(q: [T, Hk, Dk], k: [T, Hk, Dk], v: [T, Hv, Dv], g: {gt}{cu_sig}) -> [T, Hv, Dv]:\n        return ssd(q, k, v, g, l2norm={l2s}{cu_kw})\n"
                else:
                    src = f"model CLA<T={T}, Hk={Hk}, Hv={Hv}, Dk={Dk}, Dv={Dv}>:\n    def forward(q: [T, Hk, Dk], k: [T, Hk, Dk], v: [T, Hv, Dv], g: {gt}, beta: [T, Hv]{cu_sig}) -> [T, Hv, Dv]:\n        return {mode}(q, k, v, g, beta, l2norm={l2s}{cu_kw})\n"
                r = SingleOpRunner(src)
                r.set_input("q", q); r.set_input("k", k); r.set_input("v", v); r.set_input("g", g)
                if mode != "ssd":
                    r.set_input("beta", beta)
                if cu is not None:
                    r.set_input("cu", cu)
                r.set_grad_out(do, 0)
                ms = r.time_fwdbwd_ms(2, 4)
                r.close()
                fl = 6.0 * T * Hv * (2.0 * Dk * Dv + 64.0 * (Dk + Dv))
                tf = fl / (ms * 1e9)
                if base_tf is None:
                    base_tf = tf
                rec_cliff("linear", mode.upper(), lbl, f"T={T},{Hk}/{Hv},{Dk}/{Dv}", tf, base_tf, "eTF")
                del q, k, v, g, beta, do, cu
            except Exception as exc:
                rec(CaseResult("linear", f"CLIFF:{mode.upper()} {lbl}", f"T={T},{Hk}/{Hv},{Dk}/{Dv}", "FAIL", detail=str(exc)[:120]))
            cleanup()
