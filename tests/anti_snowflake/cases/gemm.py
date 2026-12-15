"""Anti-Snowflake stress & perf-cliff cases: Tensor Core GEMM (BF16 / MXFP8 / NVFP4 / 4:8 Sparse)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from tests.anti_snowflake.harness import CaseResult, check_finite, cleanup, rec, rec_cliff, run_case
from tests.bench.runner import SingleOpRunner, min_cos_dict


def stress_gemm() -> None:
    print("\n=== [ANTI-SNOWFLAKE 2] Tensor Core GEMM (Tiny / Rectangular / Odd / Large) ===")
    torch.manual_seed(201)
    shapes = [
        ("tiny M=1",           1,    64,   64),
        ("tiny M=7 odd",       7,    73,   131),
        ("tiny M=17 odd",      17,   192,  73),
        ("rect 131x3072x1536", 131,  3072, 1536),
        ("rect 513x3840x2560", 513,  3840, 2560),
        ("large 8192x4096^2",  8192, 4096, 4096),
    ]
    precs = [
        ("bf16",  0.999),
        ("mxfp8", 0.992),
        ("nvfp4", 0.980),
        ("nvfp4_sparse", 0.850),
        ("nvfp4_adaptive", 0.850),
        ("nvfp4_mixed", 0.850),
        ("nvfp4_adaptive_mixed", 0.850),
        ("nvfp4_pca", 0.850),
        ("nvfp4_lowrank", 0.850),
    ]
    for sname, M, N, K in shapes:
        for prec, cos_gate in precs:
            def _do(M=M, N=N, K=K, prec=prec, cos_gate=cos_gate):
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
                w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
                dy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
                src = f'model SfGEMM<M={M}, N={N}, K={K}>:\n    param w: [N, K]\n    def forward(x: [M, K]) -> [M, N]:\n        return linear(x, w, precision="{prec}")\n'
                r = SingleOpRunner(src)
                r.set_input("x", x); r.set_param("w", w); r.set_grad_out(dy, 0)
                r.run_fwdbwd()
                y_mt, dx_mt, dw_mt = r.get_out(0), r.get_input_grad("x"), r.get_param_grad("w")
                cg_ok = r.test_cudagraph() if M <= 513 else True
                sp = r.max_spills()
                r.close()
                fin = check_finite(y_mt, dx_mt, dw_mt)
                xr, wr = x.float().requires_grad_(True), w.float().requires_grad_(True)
                yr = F.linear(xr, wr)
                yr.backward(dy.float())
                c_min, worst = min_cos_dict({"y": (y_mt, yr), "dx": (dx_mt, xr.grad), "dw": (dw_mt, wr.grad)})
                return c_min, sp, cg_ok, (fin and sp == 0 and bool(cg_ok) and c_min >= cos_gate), worst
            run_case("gemm", f"{prec} {sname}", f"{M}x{N}x{K}", _do)


def cliff_gemm() -> None:
    print("\n=== [PERF-CLIFF 2] Tensor Core GEMM Stability (BF16 / MXFP8 / NVFP4) ===")
    torch.manual_seed(802)
    g_shapes = [
        ("canon",          4096, 4096,  4096),
        ("M=2777",         2777, 3328,  2688),
        ("M=3000",         3000, 4096,  4096),
        ("4000x3840x3584", 4000, 3840,  3584),
        ("N=11008",        4096, 11008, 4096),
        ("N=15360",        4096, 15360, 4096),
        ("3072x5120",      4096, 3072,  5120),
    ]
    for prec in ("bf16", "mxfp8", "nvfp4"):
        base_tf = None
        for lbl, M, N, K in g_shapes:
            try:
                x = torch.randn(M, K, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
                w = torch.randn(N, K, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
                dy = torch.randn(M, N, device="cuda", dtype=torch.bfloat16)
                src = f'model CG<M={M}, N={N}, K={K}>:\n    param w: [N, K]\n    def forward(x: [M, K]) -> [M, N]:\n        return linear(x, w, precision="{prec}")\n'
                r = SingleOpRunner(src)
                r.set_input("x", x); r.set_param("w", w); r.set_grad_out(dy, 0)
                ms = r.time_fwdbwd_ms(2, 6)
                r.close()
                tf = (6.0 * M * N * K) / (ms * 1e9)
                if base_tf is None:
                    base_tf = tf
                rec_cliff("gemm", f"GEMM-{prec}", lbl, f"{M}x{N}x{K}", tf, base_tf, "TF")
                del x, w, dy
            except Exception as exc:
                rec(CaseResult("gemm", f"CLIFF:GEMM-{prec} {lbl}", f"{M}x{N}x{K}", "FAIL", detail=str(exc)[:120]))
            cleanup()
