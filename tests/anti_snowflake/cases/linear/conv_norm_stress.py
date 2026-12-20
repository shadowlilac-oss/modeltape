"""CausalConv1d+SiLU and RMSNormGated functional & adversarial stress cases."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from tests.anti_snowflake.harness import check_finite, run_case
from tests.bench.engines.elem import ref_rmsnorm
from tests.bench.runner import SingleOpRunner, min_cos_dict


def _run_conv1d_case(T: int, C: int, K: int, cu_list: tuple[int, ...] | None) -> tuple:
    x = torch.randn(T, C, device="cuda", dtype=torch.bfloat16) * 0.3
    w = torch.randn(C, K, device="cuda", dtype=torch.bfloat16) * 0.2
    dy = torch.randn_like(x)
    cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None
    cu_sig = f", cu: i32[{cu.numel()}]" if cu is not None else ""
    cu_kw = ", cu_seqlens=cu" if cu is not None else ""
    src = (
        f"model SfConv<T={T}, C={C}, K={K}>:\n"
        f"    param w: [C, K]\n"
        f"    def forward(x: [T, C]{cu_sig}) -> [T, C]:\n"
        f"        return silu(conv1d(x, w{cu_kw}))\n"
    )
    r = SingleOpRunner(src)
    try:
        r.set_input("x", x)
        r.set_param("w", w)
        if cu is not None:
            r.set_input("cu", cu)
        r.set_grad_out(dy, 0)
        r.run_fwdbwd()
        y_mt, dx_mt, dw_mt = r.get_out(0), r.get_input_grad("x"), r.get_param_grad("w")
        cg_ok = r.test_cudagraph() if T <= 4096 else True
        sp = r.max_spills()
    finally:
        r.close()

    fin = check_finite(y_mt, dx_mt, dw_mt)
    if T <= 256:
        xr = x.float().requires_grad_(True)
        wr = w.float().requires_grad_(True)
        bounds = [(cu_list[i], cu_list[i + 1]) for i in range(len(cu_list) - 1)] if cu_list is not None else [(0, T)]
        yr = torch.zeros(T, C, device="cuda", dtype=torch.float32)
        for s, e in bounds:
            if e <= s:
                continue
            xs = xr[s:e].t().unsqueeze(0)
            yr[s:e] = F.silu(F.conv1d(F.pad(xs, (K - 1, 0)), wr.unsqueeze(1), groups=C))[0].t()
        yr.backward(dy.float())
        c_min, worst = min_cos_dict({"y": (y_mt, yr), "dx": (dx_mt, xr.grad), "dw": (dw_mt, wr.grad)})
    else:
        seg = 128
        tail_s = T - seg
        xr = x[tail_s:].float().requires_grad_(True)
        wr = w.float().requires_grad_(True)
        xs = xr.t().unsqueeze(0)
        yr = F.silu(F.conv1d(F.pad(xs, (K - 1, 0)), wr.unsqueeze(1), groups=C))[0].t()
        yr.backward(dy[tail_s:].float())
        pad_s = K
        pad_e = seg - K
        c_min, worst = min_cos_dict({
            "y_tail": (y_mt[tail_s + pad_s : tail_s + pad_e], yr[pad_s:pad_e]),
            "dx_tail": (dx_mt[tail_s + pad_s : tail_s + pad_e], xr.grad[pad_s:pad_e]),
        })
        if dw_mt.float().norm().item() <= 0.0:
            c_min, worst = 0.0, "dw_zero"
    ok = fin and (sp == 0) and bool(cg_ok) and (c_min >= 0.998)
    return c_min, sp, cg_ok, ok, worst


def _run_rmsnorm_gated_case(T: int, H: int, D: int) -> tuple:
    o = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16) * 0.4
    z = torch.randn(T, H, D, device="cuda", dtype=torch.bfloat16) * 0.4
    w = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    dy = torch.randn_like(o)
    src = (
        f"model SfRNG<T={T}, H={H}, D={D}>:\n"
        f'    param w: [D] init="ones"\n'
        f"    def forward(o: [T, H, D], z: [T, H, D]) -> [T, H, D]:\n"
        f"        return rmsnorm(o, w) * silu(z)\n"
    )
    r = SingleOpRunner(src)
    try:
        r.set_input("o", o)
        r.set_input("z", z)
        r.set_param("w", w)
        r.set_grad_out(dy, 0)
        r.run_fwdbwd()
        y_mt = r.get_out(0)
        do_mt, dz_mt, dw_mt = r.get_input_grad("o"), r.get_input_grad("z"), r.get_param_grad("w")
        cg_ok = r.test_cudagraph() if T <= 4096 else True
        sp = r.max_spills()
    finally:
        r.close()

    fin = check_finite(y_mt, do_mt, dz_mt, dw_mt)
    if T <= 256:
        or_ = o.float().requires_grad_(True)
        zr_ = z.float().requires_grad_(True)
        wr_ = w.float().requires_grad_(True)
        yr_ = ref_rmsnorm(or_, wr_) * F.silu(zr_)
        yr_.backward(dy.float())
        pairs = {"y": (y_mt, yr_), "do": (do_mt, or_.grad), "dz": (dz_mt, zr_.grad), "dw": (dw_mt, wr_.grad)}
    else:
        tail_s = T - 128
        or_ = o[tail_s:].float().requires_grad_(True)
        zr_ = z[tail_s:].float().requires_grad_(True)
        wr_ = w.float().requires_grad_(True)
        yr_ = ref_rmsnorm(or_, wr_) * F.silu(zr_)
        yr_.backward(dy[tail_s:].float())
        pairs = {
            "y_tail": (y_mt[tail_s:], yr_),
            "do_tail": (do_mt[tail_s:], or_.grad),
            "dz_tail": (dz_mt[tail_s:], zr_.grad),
        }
        if dw_mt.float().norm().item() <= 0.0:
            return 0.0, sp, cg_ok, False, "dw_zero"
    c_min, worst = min_cos_dict(pairs)
    ok = fin and (sp == 0) and bool(cg_ok) and (c_min >= 0.998)
    return c_min, sp, cg_ok, ok, worst


def stress_conv_and_rmsnorm_gated() -> None:
    torch.manual_seed(501)
    conv_specs = [
        ("Conv1d K=4 tiny T=1 odd C=17", 1, 17, 4, None),
        ("Conv1d K=3 odd T=17 C=73", 17, 73, 3, None),
        ("Conv1d K=4 ragged 1tok+empty", 131, 192, 4, (0, 1, 1, 18, 19, 73, 131, 131, 131)),
        ("Conv1d K=3 ragged 1tok+empty", 131, 73, 3, (0, 1, 1, 18, 19, 73, 131, 131, 131)),
        ("Conv1d K=4 ragged pad cu[-1]<T", 193, 192, 4, (0, 1, 1, 18, 19, 73, 131, 131, 165)),
        ("Conv1d K=4 T=32768 C=1024", 32768, 1024, 4, None),
    ]
    for cname, T, C, K, cu_list in conv_specs:
        run_case("linear", cname, f"T={T},C={C},K={K}", lambda T=T, C=C, K=K, cu=cu_list: _run_conv1d_case(T, C, K, cu))

    for T, H, D in [(1, 2, 17), (17, 4, 73), (131, 4, 128), (131, 2, 1024), (131, 1, 4096), (32768, 8, 128)]:
        run_case("linear", "RMSNormGated", f"T={T},H={H},D={D}", lambda T=T, H=H, D=D: _run_rmsnorm_gated_case(T, H, D))
