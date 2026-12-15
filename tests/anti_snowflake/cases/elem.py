"""Anti-Snowflake stress & perf-cliff cases: Elementwise, Norms, RoPE, SwiGLU, FUSED_ELEMWISE, CE."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from tests.anti_snowflake.harness import CaseResult, check_finite, cleanup, rec, rec_cliff, run_case
from tests.bench.engines.elem import ref_rmsnorm, ref_rope
from tests.bench.runner import SingleOpRunner, cosine_sim, min_cos_dict


def _stress_norms_rope_swiglu() -> None:
    norm_cases = [
        (1, 17), (7, 73), (131, 192), (131, 3072), (131, 3840), (131, 5120), (131, 6144),
        (8192, 73), (8192, 3072), (32768, 192), (32768, 3840),
    ]
    for T, D in norm_cases:
        def _do(T=T, D=D):
            x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.5
            res = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.5
            w = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
            dy = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
            src = f'model SfResRN<T={T}, D={D}>:\n    param w: [D] init="ones"\n    def forward(x: [T, D], r: [T, D]) -> [T, D]:\n        return rmsnorm(x + r, w)\n'
            r = SingleOpRunner(src)
            r.set_input("x", x); r.set_input("r", res); r.set_param("w", w); r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            y_mt, dx_mt, dr_mt, dw_mt = r.get_out(0), r.get_input_grad("x"), r.get_input_grad("r"), r.get_param_grad("w")
            cg_ok = r.test_cudagraph() if T <= 8192 else True
            sp = r.max_spills()
            r.close()
            fin = check_finite(y_mt, dx_mt, dr_mt, dw_mt)
            if T <= 8192:
                xr, rr, wr = x.float().requires_grad_(True), res.float().requires_grad_(True), w.float().requires_grad_(True)
                yr = ref_rmsnorm(xr + rr, wr)
                yr.backward(dy.float())
                c_min, worst = min_cos_dict({"y": (y_mt, yr), "dx": (dx_mt, xr.grad), "dr": (dr_mt, rr.grad), "dw": (dw_mt, wr.grad)})
            else:
                xr, rr, wr = x[:256].float().requires_grad_(True), res[:256].float().requires_grad_(True), w.float().requires_grad_(True)
                yr = ref_rmsnorm(xr + rr, wr)
                yr.backward(dy[:256].float())
                c_min, worst = min_cos_dict({"y": (y_mt[:256], yr), "dx": (dx_mt[:256], xr.grad), "dr": (dr_mt[:256], rr.grad)})
            return c_min, sp, cg_ok, (fin and sp == 0 and bool(cg_ok) and c_min >= 0.998), worst
        run_case("elem", "Res+RMSNorm", f"T={T},D={D}", _do)

    for T, D in [(1, 17), (7, 73), (131, 6144), (32768, 5120)]:
        def _do(T=T, D=D):
            x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.5
            w = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
            dy = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
            src = f'model SfRN<T={T}, D={D}>:\n    param w: [D] init="ones"\n    def forward(x: [T, D]) -> [T, D]:\n        return rmsnorm(x, w)\n'
            r = SingleOpRunner(src)
            r.set_input("x", x); r.set_param("w", w); r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            y_mt, dx_mt, dw_mt = r.get_out(0), r.get_input_grad("x"), r.get_param_grad("w")
            cg_ok = r.test_cudagraph() if T <= 8192 else True
            sp = r.max_spills()
            r.close()
            fin = check_finite(y_mt, dx_mt, dw_mt)
            sl = min(T, 256)
            xr, wr = x[:sl].float().requires_grad_(True), w.float().requires_grad_(True)
            yr = ref_rmsnorm(xr, wr)
            yr.backward(dy[:sl].float())
            pairs = {"y": (y_mt[:sl], yr), "dx": (dx_mt[:sl], xr.grad)}
            if sl == T:
                pairs["dw"] = (dw_mt, wr.grad)
            c_min, worst = min_cos_dict(pairs)
            return c_min, sp, cg_ok, (fin and sp == 0 and bool(cg_ok) and c_min >= 0.998), worst
        run_case("elem", "RMSNorm", f"T={T},D={D}", _do)

    for T, Hq, Hk, Dh in [(1, 4, 1, 32), (7, 4, 2, 64), (131, 8, 2, 128), (8192, 8, 2, 128)]:
        def _do(T=T, Hq=Hq, Hk=Hk, Dh=Dh):
            q = torch.randn(T, Hq, Dh, device="cuda", dtype=torch.bfloat16) * 0.5
            k = torch.randn(T, Hk, Dh, device="cuda", dtype=torch.bfloat16) * 0.5
            wq = torch.randn(Dh, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
            wk = torch.randn(Dh, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
            pos = torch.arange(T, device="cuda", dtype=torch.int32)
            dq_in, dk_in = torch.randn_like(q), torch.randn_like(k)
            src = f'model SfQKR<T={T}, Hq={Hq}, Hk={Hk}, Dh={Dh}>:\n    param wq: [Dh] init="ones"\n    param wk: [Dh] init="ones"\n    def forward(q: [T, Hq, Dh], k: [T, Hk, Dh], pos: i32[T]) -> ([T, Hq, Dh], [T, Hk, Dh]):\n        qn, kn = rope(rmsnorm(q, wq), rmsnorm(k, wk), pos, theta=500000.0)\n        return qn, kn\n'
            r = SingleOpRunner(src)
            r.set_input("q", q); r.set_input("k", k); r.set_input("pos", pos)
            r.set_param("wq", wq); r.set_param("wk", wk)
            r.set_grad_out(dq_in, 0); r.set_grad_out(dk_in, 1)
            r.run_fwdbwd()
            qo, ko = r.get_out(0), r.get_out(1)
            dq, dk = r.get_input_grad("q"), r.get_input_grad("k")
            dwq, dwk = r.get_param_grad("wq"), r.get_param_grad("wk")
            cg_ok, sp = r.test_cudagraph(), r.max_spills()
            r.close()
            qr, kr, wqr, wkr = [t.float().requires_grad_(True) for t in (q, k, wq, wk)]
            qor = ref_rope(ref_rmsnorm(qr, wqr), pos, 500000.0)
            kor = ref_rope(ref_rmsnorm(kr, wkr), pos, 500000.0)
            (qor * dq_in.float()).sum().backward(retain_graph=True)
            (kor * dk_in.float()).sum().backward()
            c_min, worst = min_cos_dict({"q": (qo, qor), "k": (ko, kor), "dq": (dq, qr.grad), "dk": (dk, kr.grad), "dwq": (dwq, wqr.grad), "dwk": (dwk, wkr.grad)})
            return c_min, sp, cg_ok, (check_finite(qo, ko, dq, dk, dwq, dwk) and sp == 0 and bool(cg_ok) and c_min >= 0.998), worst
        run_case("elem", "QK-Norm+RoPE", f"T={T},{Hq}/{Hk}x{Dh}", _do)

    for T, Dff in [(1, 17), (7, 73), (131, 3072), (8192, 6144)]:
        def _do(T=T, Dff=Dff):
            g = torch.randn(T, Dff, device="cuda", dtype=torch.bfloat16) * 0.5
            u = torch.randn(T, Dff, device="cuda", dtype=torch.bfloat16) * 0.5
            dy = torch.randn_like(g)
            src = f"model SfSwiGLU<T={T}, D={Dff}>:\n    def forward(g: [T, D], u: [T, D]) -> [T, D]:\n        return silu(g) * u.view(T, D)\n"
            r = SingleOpRunner(src)
            r.set_input("g", g); r.set_input("u", u); r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            y_mt, dg_mt, du_mt = r.get_out(0), r.get_input_grad("g"), r.get_input_grad("u")
            cg_ok, sp = r.test_cudagraph(), r.max_spills()
            r.close()
            gr, ur = g.float().requires_grad_(True), u.float().requires_grad_(True)
            yr = F.silu(gr) * ur
            yr.backward(dy.float())
            c_min, worst = min_cos_dict({"y": (y_mt, yr), "dg": (dg_mt, gr.grad), "du": (du_mt, ur.grad)})
            return c_min, sp, cg_ok, (check_finite(y_mt, dg_mt, du_mt) and sp == 0 and bool(cg_ok) and c_min >= 0.998), worst
        run_case("elem", "SwiGLU", f"T={T},D={Dff}", _do)


def _stress_fused_and_ce() -> None:
    fused_cases = [
        ("FUSED_ELEMWISE norm+tanh", 131, 73, "rmsnorm(a * b, w) * tanh(a + b)", lambda a, b, w: ref_rmsnorm(a * b, w) * torch.tanh(a + b)),
        ("FUSED_ELEMWISE norm D=6144", 17, 6144, "rmsnorm(a * b, w) * tanh(a)", lambda a, b, w: ref_rmsnorm(a * b, w) * torch.tanh(a)),
        ("FUSED_ELEMWISE norm D=3840", 131, 3840, "rmsnorm(a * b, w) * sigmoid(a - b)", lambda a, b, w: ref_rmsnorm(a * b, w) * torch.sigmoid(a - b)),
        ("Macro ResRN+RMSNormGated", 17, 6144, "rmsnorm(a + b, w) * silu(a - b)", lambda a, b, w: ref_rmsnorm(a + b, w) * F.silu(a - b)),
        ("Macro ResRN+GeGLU", 131, 3840, "rmsnorm(a * a + b, w) * gelu(b)", lambda a, b, w: ref_rmsnorm(a * a + b, w) * F.gelu(b, approximate="tanh")),
        ("FUSED_ELEMWISE pure chain", 7, 17, "silu(a) * gelu(b) + tanh(a - b)", lambda a, b, w: F.silu(a) * F.gelu(b, approximate="tanh") + torch.tanh(a - b)),
        ("FUSED_ELEMWISE pure 8K", 8192, 192, "silu(a + b) * sigmoid(a - b)", lambda a, b, w: F.silu(a + b) * torch.sigmoid(a - b)),
    ]
    for cname, T, D, body, ref_fn in fused_cases:
        def _do(T=T, D=D, body=body, ref_fn=ref_fn):
            a = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.4
            b = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.4
            w = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
            dy = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
            has_w = "rmsnorm" in body
            pdecl = '    param w: [D] init="ones"\n' if has_w else ""
            src = f"model SfNovel<T={T}, D={D}>:\n{pdecl}    def forward(a: [T, D], b: [T, D]) -> [T, D]:\n        return {body}\n"
            r = SingleOpRunner(src)
            r.set_input("a", a); r.set_input("b", b)
            if has_w:
                r.set_param("w", w)
            r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            y_mt, da_mt, db_mt = r.get_out(0), r.get_input_grad("a"), r.get_input_grad("b")
            dw_mt = r.get_param_grad("w") if has_w else None
            cg_ok, sp = r.test_cudagraph(), r.max_spills()
            r.close()
            ar, br, wr = a.float().requires_grad_(True), b.float().requires_grad_(True), w.float().requires_grad_(True)
            yr = ref_fn(ar, br, wr)
            yr.backward(dy.float())
            pairs = {"y": (y_mt, yr), "da": (da_mt, ar.grad), "db": (db_mt, br.grad)}
            if has_w and dw_mt is not None:
                pairs["dw"] = (dw_mt, wr.grad)
            c_min, worst = min_cos_dict(pairs)
            return c_min, sp, cg_ok, (check_finite(y_mt, da_mt, db_mt, dw_mt) and sp == 0 and bool(cg_ok) and c_min >= 0.998), worst
        run_case("elem", cname, f"T={T},D={D}", _do)

    ce_cases = [
        ("CE tiny odd",          1,   17,  127,    0.0,  False, "normal",     0.999),
        ("CE small odd cap30",   7,   73,  127,    30.0, False, "normal",     0.999),
        ("CE odd V=5137",        131, 192, 5137,   0.0,  False, "normal",     0.999),
        ("CE odd V=5137 cap30",  131, 192, 5137,   30.0, False, "1_valid",    0.999),
        ("CE all-masked dense",  131, 192, 5137,   30.0, False, "all_masked", 1.000),
        ("CE exact V=151936",    131, 256, 151936, 30.0, False, "normal",     0.999),
        ("CE HiRE V=151936",     131, 256, 151936, 30.0, True,  "normal",     0.990),
        ("CE HiRE V=262144",     131, 128, 262144, 0.0,  True,  "normal",     0.990),
        ("CE HiRE V=262144 1v",  131, 128, 262144, 30.0, True,  "1_valid",    0.990),
        ("CE HiRE all-masked",   131, 128, 262144, 30.0, True,  "all_masked", 1.000),
    ]
    # Odd-shape exact low-bit CE anti-snowflake cases (NVFP4 / MXFP8 / Hybrid)
    for lb_prec, lb_cos in [("mxfp8", 0.990), ("hybrid", 0.980), ("nvfp4", 0.975)]:
        for lbl_s, T, D, V, cap in [
            ("tiny odd", 7, 73, 127, 0.0),
            ("odd V=5137", 131, 192, 5137, 30.0),
        ]:
            def _do_lb(T=T, D=D, V=V, cap=cap, lb_prec=lb_prec, lb_cos=lb_cos):
                x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.25
                w = torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
                tgts = torch.randint(0, V, (T,), device="cuda", dtype=torch.int32)
                cap_s = f", softcap={cap}" if cap > 0 else ""
                src = f'model SfCELB<T={T}, D={D}, V={V}>:\n    param w: [V, D]\n    def forward(x: [T, D], targets: i32[T]) -> f32[]:\n        return ce(x, w, targets, precision="{lb_prec}", hire=false{cap_s})\n'
                r = SingleOpRunner(src)
                r.set_input("x", x); r.set_input("targets", tgts); r.set_param("w", w)
                r.init_default_bwd_seeds()
                r.run_fwdbwd()
                l_mt = r.get_out(0).item()
                dx_mt, dw_mt = r.get_input_grad("x"), r.get_param_grad("w")
                cg_ok, sp = r.test_cudagraph(), r.max_spills()
                r.close()
                xr, wr = x.float().requires_grad_(True), w.float().requires_grad_(True)
                lg = F.linear(xr, wr)
                if cap > 0:
                    lg = cap * torch.tanh(lg / cap)
                ref = F.cross_entropy(lg, tgts.long(), ignore_index=-100)
                ref.backward()
                c_min = min(cosine_sim(dx_mt, xr.grad), cosine_sim(dw_mt, wr.grad))
                l_rel = abs(l_mt - ref.item()) / max(abs(ref.item()), 1e-6)
                ok = math.isfinite(l_mt) and check_finite(dx_mt, dw_mt) and sp == 0 and bool(cg_ok) and (c_min >= lb_cos) and (l_rel < 0.04)
                return c_min, sp, cg_ok, ok, f"lrel={l_rel:.2e}"
            run_case("elem", f"CE-{lb_prec} {lbl_s}", f"T={T},D={D},V={V}", _do_lb)
    for cname, T, D, V, cap, is_hire, mask_mode, cos_gate in ce_cases:
        def _do(T=T, D=D, V=V, cap=cap, is_hire=is_hire, mask_mode=mask_mode, cos_gate=cos_gate):
            x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.25
            w = torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
            if mask_mode == "all_masked":
                tgts = torch.full((T,), -100, device="cuda", dtype=torch.int32)
            elif mask_mode == "1_valid":
                tgts = torch.full((T,), -100, device="cuda", dtype=torch.int32)
                tgts[T // 2] = int(torch.randint(0, V, (1,)).item())
            else:
                tgts = torch.randint(0, V, (T,), device="cuda", dtype=torch.int32)
            attrs = [f"hire={'true' if is_hire else 'false'}"]
            if cap > 0:
                attrs.append(f"softcap={cap}")
            if is_hire:
                attrs.append("k_mass=2048, k_rand=2048")
            src = f"model SfCE<T={T}, D={D}, V={V}>:\n    param w: [V, D]\n    def forward(x: [T, D], targets: i32[T]) -> f32[]:\n        return ce(x, w, targets, {', '.join(attrs)})\n"
            r = SingleOpRunner(src)
            r.set_input("x", x); r.set_input("targets", tgts); r.set_param("w", w)
            r.init_default_bwd_seeds()
            r.run_fwdbwd()
            l_mt = r.get_out(0).item()
            dx_mt, dw_mt = r.get_input_grad("x"), r.get_param_grad("w")
            cg_ok, sp = r.test_cudagraph(), r.max_spills()
            r.close()
            fin = math.isfinite(l_mt) and check_finite(dx_mt, dw_mt)
            if mask_mode == "all_masked":
                z_ok = (l_mt == 0.0) and (dx_mt.abs().max().item() == 0.0) and (dw_mt.abs().max().item() == 0.0)
                return 1.0 if z_ok else 0.0, sp, cg_ok, (fin and sp == 0 and bool(cg_ok) and z_ok), f"loss={l_mt}"
            xr, wr = x.float().requires_grad_(True), w.float().requires_grad_(True)
            lg = F.linear(xr, wr)
            if cap > 0:
                lg = cap * torch.tanh(lg / cap)
            ref = F.cross_entropy(lg, tgts.long(), ignore_index=-100)
            ref.backward()
            l_rel = abs(l_mt - ref.item()) / max(abs(ref.item()), 1e-6)
            c_dx = cosine_sim(dx_mt, xr.grad)
            c_dw = cosine_sim(dw_mt, wr.grad)
            r_dx = float(dx_mt.float().norm().item() / max(xr.grad.norm().item(), 1e-12))
            c_min = min(c_dx, c_dw)
            ok = fin and sp == 0 and bool(cg_ok) and (c_min >= cos_gate) and (l_rel < (0.05 if is_hire else 5e-3)) and (abs(r_dx - 1.0) < 0.03)
            return c_min, sp, cg_ok, ok, f"lrel={l_rel:.2e} r_dx={r_dx:.4f} dx={c_dx:.5f} dw={c_dw:.5f}"
        run_case("elem", cname, f"T={T},D={D},V={V}", _do)


def stress_elem() -> None:
    print("\n=== [ANTI-SNOWFLAKE 1] Elementwise / Norms / RoPE / FUSED_ELEMWISE / CE ===")
    torch.manual_seed(101)
    _stress_norms_rope_swiglu()
    _stress_fused_and_ce()


def cliff_elem() -> None:
    print("\n=== [PERF-CLIFF 1] Elementwise / SwiGLU / Cross-Entropy Stability ===")
    torch.manual_seed(801)
    rn_shapes = [("canon", 8192, 4096), ("D=3840", 8192, 3840), ("D=3072", 8192, 3072), ("D=5120", 8192, 5120), ("D=3584", 8192, 3584), ("D=2688", 8192, 2688), ("D=3328", 8192, 3328), ("T=2777", 2777, 4352), ("T=3000", 3000, 4096)]
    base_bw = None
    for lbl, T, D in rn_shapes:
        try:
            x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
            res = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
            w = torch.ones(D, device="cuda", dtype=torch.bfloat16)
            dy = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
            src = f'model CRN<T={T}, D={D}>:\n    param w: [D] init="ones"\n    def forward(x: [T, D], r: [T, D]) -> [T, D]:\n        return rmsnorm(x + r, w)\n'
            r = SingleOpRunner(src)
            r.set_input("x", x); r.set_input("r", res); r.set_param("w", w); r.set_grad_out(dy, 0)
            ms = r.time_fwdbwd_ms(3, 10)
            r.close()
            bw = (8.0 * T * D * 2.0) / (ms * 1e6)
            if base_bw is None:
                base_bw = bw
            rec_cliff("elem", "ResRMSNorm", lbl, f"T={T},D={D}", bw, base_bw, "GB/s")
            del x, res, w, dy
        except Exception as exc:
            rec(CaseResult("elem", f"CLIFF:ResRMSNorm {lbl}", f"T={T},D={D}", "FAIL", detail=str(exc)[:120]))
        cleanup()

    sg_shapes = [("canon", 4096, 14336), ("F=11008", 4096, 11008), ("F=15360", 4096, 15360), ("F=12544", 4096, 12544), ("T=2777", 2777, 9472)]
    base_bw = None
    for lbl, T, Fdim in sg_shapes:
        try:
            g = torch.randn(T, Fdim, device="cuda", dtype=torch.bfloat16)
            u = torch.randn(T, Fdim, device="cuda", dtype=torch.bfloat16)
            dy = torch.randn(T, Fdim, device="cuda", dtype=torch.bfloat16)
            src = f"model CSG<T={T}, D={Fdim}>:\n    def forward(g: [T, D], u: [T, D]) -> [T, D]:\n        return silu(g) * u.view(T, D)\n"
            r = SingleOpRunner(src)
            r.set_input("g", g); r.set_input("u", u); r.set_grad_out(dy, 0)
            ms = r.time_fwdbwd_ms(3, 10)
            r.close()
            bw = (8.0 * T * Fdim * 2.0) / (ms * 1e6)
            if base_bw is None:
                base_bw = bw
            rec_cliff("elem", "SwiGLU", lbl, f"T={T},F={Fdim}", bw, base_bw, "GB/s")
            del g, u, dy
        except Exception as exc:
            rec(CaseResult("elem", f"CLIFF:SwiGLU {lbl}", f"T={T},F={Fdim}", "FAIL", detail=str(exc)[:120]))
        cleanup()

    ce_shapes = [
        ("canon",          2048, 4096, 151936, 0.0),
        ("softcap=30",     2048, 4096, 151936, 30.0),
        ("V=128256,D=3584",2048, 3584, 128256, 30.0),
        ("V=180224,D=3328",2777, 3328, 180224, 0.0),
        ("V=262144",       2048, 4096, 262144, 0.0),
    ]
    base_tf = None
    for lbl, T, D, V, cap in ce_shapes:
        try:
            x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.2
            w = torch.randn(V, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
            tgts = torch.randint(0, V, (T,), device="cuda", dtype=torch.int32)
            cap_s = f", softcap={cap}" if cap > 0 else ""
            src = f"model CCE<T={T}, D={D}, V={V}>:\n    param w: [V, D]\n    def forward(x: [T, D], targets: i32[T]) -> f32[]:\n        return ce(x, w, targets, hire=true, k_mass=2048, k_rand=2048{cap_s})\n"
            r = SingleOpRunner(src)
            r.set_input("x", x); r.set_input("targets", tgts); r.set_param("w", w); r.init_default_bwd_seeds()
            ms = r.time_fwdbwd_ms(2, 4)
            r.close()
            tf = (6.0 * T * V * D) / (ms * 1e9)
            if base_tf is None:
                base_tf = tf
            rec_cliff("elem", "HiRE-CE", lbl, f"T={T},D={D},V={V}", tf, base_tf, "eTF")
            del x, w, tgts
        except Exception as exc:
            rec(CaseResult("elem", f"CLIFF:HiRE-CE {lbl}", f"T={T},D={D},V={V}", "FAIL", detail=str(exc)[:120]))
        cleanup()
