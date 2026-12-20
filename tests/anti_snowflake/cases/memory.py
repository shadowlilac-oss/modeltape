"""Anti-Snowflake stress & perf-cliff cases: Memory Wrappers (mHC / AttnRes / PLE / Engram)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from tests.anti_snowflake.harness import CaseResult, check_finite, cleanup, rec, rec_cliff, run_case
from tests.bench.runner import SingleOpRunner, cosine_sim, min_cos_dict


def stress_memory() -> None:
    print("\n=== [ANTI-SNOWFLAKE 6A] Memory Wrappers (mHC / AttnRes / PLE / Engram pos==0 & NVMe) ===")
    torch.manual_seed(601)

    for T, N, D in [(1, 2, 73), (17, 4, 192), (131, 8, 512), (4096, 4, 1024)]:
        def _do(T=T, N=N, D=D):
            s = torch.randn(T, N, D, device="cuda", dtype=torch.bfloat16) * 0.4
            b = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.4
            wm = (
                torch.eye(N, device="cuda", dtype=torch.bfloat16) * 2.0
                + torch.randn(N, N, device="cuda", dtype=torch.bfloat16) * 0.2
            )
            wo = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.3
            dy = torch.randn_like(s)
            src = (
                f"model SfMHC<T={T}, N={N}, D={D}>:\n"
                f"    param wm: [N, N]\n"
                f"    param wo: [N]\n"
                f"    def forward(s: [T, N, D], b: [T, D]) -> [T, N, D]:\n"
                f"        return mhc(s, b, wm, wo, iters=4)\n"
            )
            r = SingleOpRunner(src)
            r.set_input("s", s)
            r.set_input("b", b)
            r.set_param("wm", wm)
            r.set_param("wo", wo)
            r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            o_mt = r.get_out(0)
            ds_mt = r.get_input_grad("s")
            db_mt = r.get_input_grad("b")
            dwm_mt = r.get_param_grad("wm")
            dwo_mt = r.get_param_grad("wo")
            cg_ok = r.test_cudagraph() if T <= 131 else True
            sp = r.max_spills()
            r.close()
            sr, br, wmr, wor = [t.float().requires_grad_(True) for t in (s, b, wm, wo)]
            M = torch.exp(wmr.clamp(-10.0, 10.0))
            for _ in range(4):
                M = M / M.sum(dim=-1, keepdim=True).clamp(min=1e-12)
                M = M / M.sum(dim=-2, keepdim=True).clamp(min=1e-12)
            or_ = torch.einsum("ij,tjd->tid", M, sr) + torch.sigmoid(wor)[None, :, None] * br[:, None, :]
            or_.backward(dy.float())
            c_min, worst = min_cos_dict({
                "o": (o_mt, or_),
                "ds": (ds_mt, sr.grad),
                "db": (db_mt, br.grad),
                "dwm": (dwm_mt, wmr.grad),
                "dwo": (dwo_mt, wor.grad),
            })
            ok = check_finite(o_mt, ds_mt, db_mt, dwm_mt, dwo_mt) and sp == 0 and bool(cg_ok) and c_min >= 0.998
            return c_min, sp, cg_ok, ok, worst
        run_case("memory", f"mHC N={N}", f"T={T},N={N},D={D}", _do)

    for T, M, D in [(1, 1, 73), (17, 4, 192), (131, 16, 512)]:
        def _do(T=T, M=M, D=D):
            x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.4
            bank = torch.randn(T, M, D, device="cuda", dtype=torch.bfloat16) * 0.4
            wq = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2
            dy = torch.randn_like(x)
            src = (
                f"model SfAR<T={T}, M={M}, D={D}>:\n"
                f"    param wq: [D]\n"
                f"    def forward(x: [T, D], bank: [T, M, D]) -> [T, D]:\n"
                f"        return attn_res(x, bank, wq)\n"
            )
            r = SingleOpRunner(src)
            r.set_input("x", x)
            r.set_input("bank", bank)
            r.set_param("wq", wq)
            r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            o_mt = r.get_out(0)
            dx_mt = r.get_input_grad("x")
            db_mt = r.get_input_grad("bank")
            dwq_mt = r.get_param_grad("wq")
            cg_ok, sp = r.test_cudagraph(), r.max_spills()
            r.close()
            xr, br, wqr = [t.float().requires_grad_(True) for t in (x, bank, wq)]
            V_all = torch.cat([xr.unsqueeze(1), br], dim=1)
            K_all = V_all * torch.rsqrt(V_all.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
            al = torch.softmax(torch.einsum("tmd,d->tm", K_all, wqr) * (D ** -0.5), dim=1)
            or_ = torch.einsum("tm,tmd->td", al, V_all)
            or_.backward(dy.float())
            c_min, worst = min_cos_dict({
                "o": (o_mt, or_),
                "dx": (dx_mt, xr.grad),
                "db": (db_mt, br.grad),
                "dwq": (dwq_mt, wqr.grad),
            })
            ok = check_finite(o_mt, dx_mt, db_mt, dwq_mt) and sp == 0 and bool(cg_ok) and c_min >= 0.998
            return c_min, sp, cg_ok, ok, worst
        run_case("memory", f"AttnRes M={M}", f"T={T},M={M},D={D}", _do)

    for T, D, Dp in [(1, 73, 32), (17, 192, 256), (131, 512, 256)]:
        def _do(T=T, D=D, Dp=Dp):
            V = 1024
            x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.4
            toks = torch.randint(0, V, (T,), device="cuda", dtype=torch.int32)
            wp = torch.randn(V, Dp, device="cuda", dtype=torch.bfloat16) * 0.05
            wg = torch.randn(Dp, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
            wj = torch.randn(D, Dp, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(Dp))
            dy = torch.randn_like(x)
            src = (
                f"model SfPLE<T={T}, D={D}, V={V}, Dp={Dp}>:\n"
                f"    param wp: [V, Dp]\n"
                f"    param wg: [Dp, D]\n"
                f"    param wj: [D, Dp]\n"
                f"    def forward(x: [T, D], toks: i32[T]) -> [T, D]:\n"
                f"        return ple(x, toks, wp, wg, wj)\n"
            )
            r = SingleOpRunner(src)
            r.set_input("x", x)
            r.set_input("toks", toks)
            r.set_param("wp", wp)
            r.set_param("wg", wg)
            r.set_param("wj", wj)
            r.set_grad_out(dy, 0)
            r.run_fwdbwd()
            o_mt = r.get_out(0)
            dx_mt = r.get_input_grad("x")
            dwp_mt = r.get_param_grad("wp")
            dwg_mt = r.get_param_grad("wg")
            dwj_mt = r.get_param_grad("wj")
            cg_ok, sp = r.test_cudagraph(), r.max_spills()
            r.close()
            xr, wpr, wgr, wjr = [t.float().requires_grad_(True) for t in (x, wp, wg, wj)]
            or_ = xr + F.linear(F.gelu(F.linear(xr, wgr), approximate="tanh") * wpr[toks.long()], wjr)
            or_.backward(dy.float())
            c_min, worst = min_cos_dict({
                "o": (o_mt, or_),
                "dx": (dx_mt, xr.grad),
                "dwp": (dwp_mt, wpr.grad),
                "dwg": (dwg_mt, wgr.grad),
                "dwj": (dwj_mt, wjr.grad),
            })
            ok = check_finite(o_mt, dx_mt, dwp_mt, dwg_mt, dwj_mt) and sp == 0 and bool(cg_ok) and c_min >= 0.995
            return c_min, sp, cg_ok, ok, worst
        run_case("memory", f"PLE Dp={Dp}", f"T={T},D={D},Dp={Dp}", _do)

    def _do_engram_boundary():
        T, D, N, De = 64, 128, 2048, 64
        x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.4
        toks1 = torch.randint(1, 500, (T,), device="cuda", dtype=torch.int32)
        toks2 = toks1.clone()
        toks2[31] = 999
        pos = torch.cat([torch.arange(32, dtype=torch.int32), torch.arange(32, dtype=torch.int32)]).cuda()
        tbl = torch.randn(N, De, device="cuda", dtype=torch.bfloat16) * 0.2
        wk = torch.randn(D, De, device="cuda", dtype=torch.bfloat16) * 0.1
        wv = torch.randn(D, De, device="cuda", dtype=torch.bfloat16) * 0.1
        dy = torch.randn_like(x)
        src_g = (
            f'model SfEngBnd<T={T}, D={D}, N={N}, De={De}>:\n'
            f'    param tbl: [N, De]\n'
            f'    param wk: [D, De]\n'
            f'    param wv: [D, De]\n'
            f'    def forward(x: [T, D], toks: i32[T], pos: i32[T]) -> [T, D]:\n'
            f'        return engram(x, toks, tbl, wk, wv, pos=pos, n_hashes=4, offload="gpu")\n'
        )
        r = SingleOpRunner(src_g)
        r.set_input("x", x)
        r.set_input("pos", pos)
        r.set_param("tbl", tbl)
        r.set_param("wk", wk)
        r.set_param("wv", wv)
        r.set_grad_out(dy, 0)
        r.set_input("toks", toks1)
        r.run_fwdbwd()
        o1 = r.get_out(0).clone()
        r.set_input("toks", toks2)
        r.run_fwdbwd()
        o2 = r.get_out(0).clone()
        cg_ok, sp = r.test_cudagraph(), r.max_spills()
        r.close()
        leak = float((o1[32:] - o2[32:]).abs().max().item())
        rnv = SingleOpRunner(src_g.replace('offload="gpu"', 'offload="nvme"'))
        rnv.set_input("x", x)
        rnv.set_input("toks", toks1)
        rnv.set_input("pos", pos)
        rnv.set_param("tbl", tbl)
        rnv.set_param("wk", wk)
        rnv.set_param("wv", wv)
        rnv.set_grad_out(dy, 0)
        rnv.run_fwdbwd()
        o_nv = rnv.get_out(0).clone()
        sp = max(sp, rnv.max_spills())
        rnv.close()
        c_nv = cosine_sim(o_nv, o1)
        ok = sp == 0 and bool(cg_ok) and leak == 0.0 and c_nv >= 0.999
        return c_nv, sp, cg_ok, ok, f"pos0_leak={leak:.1e} nvme_cos={c_nv:.6f}"
    run_case("memory", "Engram pos==0 seal + NVMe", "T=64,D=128,N=2048", _do_engram_boundary)


def cliff_memory() -> None:
    print("\n=== [PERF-CLIFF 6A] Memory Wrappers Stability (mHC / AttnRes / PLE) ===")
    torch.manual_seed(806)
    base_bw = None
    mhc_shapes = [
        ("canon D=4096", 4096, 4, 4096),
        ("D=3840", 4096, 4, 3840),
        ("D=3584", 4096, 4, 3584),
        ("D=2688", 2777, 4, 2688),
        ("D=5120", 4096, 4, 5120),
        ("T=3000", 3000, 4, 4096),
        ("N=8", 4096, 8, 4096),
    ]
    for lbl, T, N, D in mhc_shapes:
        try:
            s = torch.randn(T, N, D, device="cuda", dtype=torch.bfloat16)
            b = torch.randn(T, D, device="cuda", dtype=torch.bfloat16)
            wm = torch.eye(N, device="cuda", dtype=torch.bfloat16)
            wo = torch.zeros(N, device="cuda", dtype=torch.bfloat16)
            dy = torch.randn_like(s)
            src = (
                f"model CMHC<T={T}, N={N}, D={D}>:\n"
                f"    param wm: [N, N]\n"
                f"    param wo: [N]\n"
                f"    def forward(s: [T, N, D], b: [T, D]) -> [T, N, D]:\n"
                f"        return mhc(s, b, wm, wo, iters=4)\n"
            )
            r = SingleOpRunner(src)
            r.set_input("s", s)
            r.set_input("b", b)
            r.set_param("wm", wm)
            r.set_param("wo", wo)
            r.set_grad_out(dy, 0)
            ms = r.time_fwdbwd_ms(2, 6)
            r.close()
            bw = (2.0 * T * (2 * N + 1) * D * 2.0) / (ms * 1e6)
            if base_bw is None:
                base_bw = bw
            rec_cliff("memory", "mHC", lbl, f"T={T},N={N},D={D}", bw, base_bw, "GB/s")
            del s, b, wm, wo, dy
        except Exception as exc:
            rec(CaseResult("memory", f"CLIFF:mHC {lbl}", f"T={T},N={N},D={D}", "FAIL", detail=str(exc)[:120]))
        cleanup()
