"""QK-Norm+RoPE & Fused QK_NORM_ROPE -> ATTN -> O_proj adversarial stress suite (25 cases, T=1..128K)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from modeltape.ir.ops import OpKind
from tests.anti_snowflake.cases.attn.reference import precision_gates, ref_dense_full_fp32, sample_row_indices
from tests.anti_snowflake.harness import check_finite, run_case
from tests.bench.runner import SingleOpRunner, cosine_sim, min_cos_dict


@dataclass(frozen=True)
class QkrStressSpec:
    name: str
    T: int
    Hq: int
    Hk: int
    Dh: int
    rdim: int
    interleaved: bool = False
    theta: float = 500000.0
    w_offset: float = 0.0
    pos_mode: str = "seq"


@dataclass(frozen=True)
class FusedAttnGraphSpec:
    name: str
    T: int
    Hq: int
    Hk: int
    Dk: int
    Dv: int
    Dout: int
    rdim: int
    prec: str
    interleaved: bool = False
    theta: float = 500000.0
    win: int = 0
    pos_mode: str = "seq"
    qk_scale: float = 0.4


def make_pos_ids(T: int, mode: str, device: str = "cuda") -> torch.Tensor:
    """Build sequential, >=131K non-monotonic, or >=1M non-monotonic int32 position IDs."""
    idx = torch.arange(T, device=device, dtype=torch.int64)
    if mode == "huge_131k_nonmono":
        vals = 131072 + ((idx * 7919 + 17) % 131072)
        return vals.to(torch.int32).contiguous()
    if mode == "huge_1m_nonmono":
        vals = 1_000_000 + ((idx * 104729 + 31) % 500_000)
        return vals.to(torch.int32).contiguous()
    return idx.to(torch.int32).contiguous()


def ref_rmsnorm_off(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6, w_offset: float = 0.0) -> torch.Tensor:
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps) * (w.float() + w_offset)


def ref_rope_general(
    x: torch.Tensor,
    pos: torch.Tensor,
    theta: float,
    rotary_dim: int | None = None,
    interleaved: bool = False,
) -> torch.Tensor:
    """Exact FP64-phase RoPE supporting partial rotary_dim, interleaved layout, and pos >= 1M."""
    Dh = x.shape[-1]
    rdim = Dh if rotary_dim is None else rotary_dim
    xf = x.float()
    if rdim <= 0:
        return xf
    half = rdim // 2
    idx = torch.arange(half, dtype=torch.float64, device=x.device)
    inv_f_2pi = (theta ** (-2.0 * idx / float(rdim))) / (2.0 * math.pi)
    cyc = pos.double()[:, None] * inv_f_2pi[None, :]
    ang = (cyc - torch.floor(cyc)) * (2.0 * math.pi)
    c = torch.cos(ang).float()[:, None, :]
    s = torch.sin(ang).float()[:, None, :]

    x_rot = xf[..., :rdim]
    if interleaved:
        x0 = x_rot[..., 0::2]
        x1 = x_rot[..., 1::2]
        y0 = x0 * c - x1 * s
        y1 = x0 * s + x1 * c
        rot_out = torch.stack([y0, y1], dim=-1).reshape(*x.shape[:-1], rdim)
    else:
        x0 = x_rot[..., :half]
        x1 = x_rot[..., half:]
        rot_out = torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)
    if rdim < Dh:
        return torch.cat([rot_out, xf[..., rdim:]], dim=-1)
    return rot_out


def _build_qkr_specs() -> list[QkrStressSpec]:
    return [
        QkrStressSpec("QKR tiny T=1 Dh=32 H=8/2", 1, 8, 2, 32, 32, theta=10000.0),
        QkrStressSpec("QKR tiny T=17 Dh=48 rdim=32", 17, 8, 2, 48, 32),
        QkrStressSpec("QKR T=131 Dh=64 interleaved", 131, 8, 2, 64, 64, interleaved=True),
        QkrStressSpec("QKR T=131 odd Dh=80 rdim=48", 131, 8, 4, 80, 48),
        QkrStressSpec("QKR T=131 Dh=96 intlv+woff1", 131, 16, 4, 96, 96, interleaved=True, w_offset=1.0),
        QkrStressSpec("QKR T=513 Dh=128 partial r64", 513, 32, 8, 128, 64, theta=1000000.0),
        QkrStressSpec("QKR T=513 Dh=128 pos>=131K nm", 513, 32, 8, 128, 128, pos_mode="huge_131k_nonmono"),
        QkrStressSpec("QKR T=513 Dh=128 pos>=1M intlv", 513, 32, 8, 128, 128, interleaved=True, pos_mode="huge_1m_nonmono"),
        QkrStressSpec("QKR T=131 Dh=192 r64 intlv MLA", 131, 32, 32, 192, 64, interleaved=True, theta=10000.0),
        QkrStressSpec("QKR T=131 Dh=256 H32/8 woff1", 131, 32, 8, 256, 256, w_offset=1.0),
        QkrStressSpec("QKR T=131 Dh=512 r128 woff1", 131, 16, 4, 512, 128, w_offset=1.0),
        QkrStressSpec("QKR T=4096 H128/8 D128 pos>=1M", 4096, 128, 8, 128, 128, pos_mode="huge_1m_nonmono"),
        QkrStressSpec("QKR T=32768 H64/8 D128 pos131K", 32768, 64, 8, 128, 128, pos_mode="huge_131k_nonmono"),
        QkrStressSpec("QKR T=65536 H32/8 D128 r64", 65536, 32, 8, 128, 64),
        QkrStressSpec("QKR T=131072 H32/8 D128 pos1M", 131072, 32, 8, 128, 128, pos_mode="huge_1m_nonmono"),
    ]


def _build_fused_graph_specs() -> list[FusedAttnGraphSpec]:
    return [
        FusedAttnGraphSpec("Fused QKR->Attn->O d64 nvfp4", 131, 8, 2, 64, 64, 512, 64, "nvfp4"),
        FusedAttnGraphSpec("Fused QKR->Attn->O d96 mxfp8", 131, 8, 2, 96, 96, 768, 96, "mxfp8"),
        FusedAttnGraphSpec("Fused QKR->Attn->O d128 nvfp4", 256, 8, 2, 128, 128, 1024, 128, "nvfp4"),
        FusedAttnGraphSpec(
            "Fused QKR->Attn->O d128 r64+1M", 256, 8, 2, 128, 128, 1024, 64, "nvfp4",
            interleaved=True, pos_mode="huge_1m_nonmono",
        ),
        FusedAttnGraphSpec("Fused QKR->Attn->O d128 sp4", 256, 8, 2, 128, 128, 1024, 128, "nvfp4_sp", qk_scale=1.0),
        FusedAttnGraphSpec("Fused QKR->Attn->O d128 bf16", 131, 8, 2, 128, 128, 1024, 128, "bf16"),
        FusedAttnGraphSpec("Fused QKR->Attn->O mla192 fp4", 131, 8, 8, 192, 128, 1024, 64, "nvfp4"),
        FusedAttnGraphSpec("Fused QKR->Attn->O d256 mxfp8", 131, 8, 2, 256, 256, 2048, 256, "mxfp8"),
        FusedAttnGraphSpec("Fused QKR->Attn->O d512 nvfp4", 131, 4, 2, 512, 512, 2048, 128, "nvfp4"),
        FusedAttnGraphSpec(
            "Fused QKR->Attn->O 64K SWA1K", 65536, 32, 8, 128, 128, 4096, 128, "nvfp4", win=1024,
        ),
    ]


def _run_qkr_case(spec: QkrStressSpec) -> tuple:
    q = torch.randn(spec.T, spec.Hq, spec.Dh, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(spec.T, spec.Hk, spec.Dh, device="cuda", dtype=torch.bfloat16) * 0.5
    wq = torch.randn(spec.Dh, device="cuda", dtype=torch.bfloat16) * 0.2 + (0.0 if spec.w_offset > 0 else 1.0)
    wk = torch.randn(spec.Dh, device="cuda", dtype=torch.bfloat16) * 0.2 + (0.0 if spec.w_offset > 0 else 1.0)
    pos = make_pos_ids(spec.T, spec.pos_mode)
    dqo, dko = torch.randn_like(q), torch.randn_like(k)

    wo_s = f", w_offset={spec.w_offset}" if spec.w_offset != 0.0 else ""
    intlv_s = "true" if spec.interleaved else "false"
    src = (
        f"model SfQKR<T={spec.T}, Hq={spec.Hq}, Hk={spec.Hk}, Dh={spec.Dh}>:\n"
        f'    param wq: [Dh] init="ones"\n'
        f'    param wk: [Dh] init="ones"\n'
        f"    def forward(q: [T, Hq, Dh], k: [T, Hk, Dh], pos: i32[T]) -> ([T, Hq, Dh], [T, Hk, Dh]):\n"
        f"        qn, kn = rope(rmsnorm(q, wq{wo_s}), rmsnorm(k, wk{wo_s}), pos, "
        f"rotary_dim={spec.rdim}, interleaved={intlv_s}, theta={spec.theta})\n"
        f"        return qn, kn\n"
    )
    r = SingleOpRunner(src)
    try:
        has_qkr = OpKind.QK_NORM_ROPE in r.ops
        r.set_input("q", q)
        r.set_input("k", k)
        r.set_input("pos", pos)
        r.set_param("wq", wq)
        r.set_param("wk", wk)
        r.set_grad_out(dqo, 0)
        r.set_grad_out(dko, 1)
        r.run_fwdbwd()
        qo, ko = r.get_out(0), r.get_out(1)
        dq, dk = r.get_input_grad("q"), r.get_input_grad("k")
        dwq, dwk = r.get_param_grad("wq"), r.get_param_grad("wk")
        cg_ok = r.test_cudagraph() if spec.T <= 4096 else True
        sp = r.max_spills()
    finally:
        r.close()

    fin = check_finite(qo, ko, dq, dk, dwq, dwk)
    if spec.T <= 4096:
        qr, kr = q.float().requires_grad_(True), k.float().requires_grad_(True)
        wqr, wkr = wq.float().requires_grad_(True), wk.float().requires_grad_(True)
        qor = ref_rope_general(ref_rmsnorm_off(qr, wqr, w_offset=spec.w_offset), pos, spec.theta, spec.rdim, spec.interleaved)
        kor = ref_rope_general(ref_rmsnorm_off(kr, wkr, w_offset=spec.w_offset), pos, spec.theta, spec.rdim, spec.interleaved)
        torch.autograd.backward([qor, kor], [dqo.float(), dko.float()])
        c_min, worst = min_cos_dict({
            "qo": (qo, qor), "ko": (ko, kor),
            "dq": (dq, qr.grad), "dk": (dk, kr.grad),
            "dwq": (dwq, wqr.grad), "dwk": (dwk, wkr.grad),
        })
        nz_ok = True
    else:
        rows = sample_row_indices(spec.T, 64)
        rt = torch.tensor(rows, device="cuda", dtype=torch.long)
        qr = q[rt].float().requires_grad_(True)
        kr = k[rt].float().requires_grad_(True)
        wqr = wq.float().requires_grad_(True)
        wkr = wk.float().requires_grad_(True)
        qor = ref_rope_general(ref_rmsnorm_off(qr, wqr, w_offset=spec.w_offset), pos[rt], spec.theta, spec.rdim, spec.interleaved)
        kor = ref_rope_general(ref_rmsnorm_off(kr, wkr, w_offset=spec.w_offset), pos[rt], spec.theta, spec.rdim, spec.interleaved)
        torch.autograd.backward([qor, kor], [dqo[rt].float(), dko[rt].float()])
        c_min, worst = min_cos_dict({
            "qo": (qo[rt], qor), "ko": (ko[rt], kor), "dq": (dq[rt], qr.grad), "dk": (dk[rt], kr.grad),
        })
        nz_ok = dwq.float().norm().item() > 0.0 and dwk.float().norm().item() > 0.0
        worst = f"samp64 {worst} dw_nz={nz_ok}"

    ok = fin and has_qkr and (sp == 0) and bool(cg_ok) and nz_ok and (c_min >= 0.998)
    return c_min, sp, cg_ok, ok, f"qkr={has_qkr} {worst}"


def _run_fused_graph_case(spec: FusedAttnGraphSpec) -> tuple:
    din = spec.Hq * spec.Dv
    lin_prec = "nvfp4" if spec.prec == "nvfp4_sp" else spec.prec
    q = torch.randn(spec.T, spec.Hq, spec.Dk, device="cuda", dtype=torch.bfloat16) * spec.qk_scale
    k = torch.randn(spec.T, spec.Hk, spec.Dk, device="cuda", dtype=torch.bfloat16) * spec.qk_scale
    v = torch.randn(spec.T, spec.Hk, spec.Dv, device="cuda", dtype=torch.bfloat16) * 0.4
    wq = torch.randn(spec.Dk, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    wk = torch.randn(spec.Dk, device="cuda", dtype=torch.bfloat16) * 0.2 + 1.0
    wo = torch.randn(spec.Dout, din, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(din))
    pos = make_pos_ids(spec.T, spec.pos_mode)
    dy = torch.randn(spec.T, spec.Dout, device="cuda", dtype=torch.bfloat16)

    intlv_s = "true" if spec.interleaved else "false"
    win_s = f", window={spec.win}" if spec.win > 0 else ""
    src = (
        f"model SfFusedGA<T={spec.T}, Hq={spec.Hq}, Hk={spec.Hk}, Dk={spec.Dk}, Dv={spec.Dv}, Din={din}, Dout={spec.Dout}>:\n"
        f'    param wq: [Dk] init="ones"\n'
        f'    param wk: [Dk] init="ones"\n'
        f"    param wo: [Dout, Din]\n"
        f"    def forward(q: [T, Hq, Dk], k: [T, Hk, Dk], v: [T, Hk, Dv], pos: i32[T]) -> [T, Dout]:\n"
        f"        qn, kn = rope(rmsnorm(q, wq), rmsnorm(k, wk), pos, "
        f"rotary_dim={spec.rdim}, interleaved={intlv_s}, theta={spec.theta})\n"
        f'        o = attn(qn, kn, v, causal=true{win_s}, precision="{spec.prec}").view(T, Din)\n'
        f'        return linear(o, wo, precision="{lin_prec}")\n'
    )
    r = SingleOpRunner(src)
    try:
        has_qkr = OpKind.QK_NORM_ROPE in r.ops
        has_fpack = any("_fused_attn_qk_pack" in nd.attrs for nd in r.model.graph.nodes)
        has_foq = any("_fused_attn_o_q" in nd.attrs for nd in r.model.graph.nodes)
        r.set_input("q", q)
        r.set_input("k", k)
        r.set_input("v", v)
        r.set_input("pos", pos)
        r.set_param("wq", wq)
        r.set_param("wk", wk)
        r.set_param("wo", wo)
        r.set_grad_out(dy, 0)
        r.run_fwdbwd()
        y_mt = r.get_out(0)
        dq_mt, dk_mt, dv_mt = r.get_input_grad("q"), r.get_input_grad("k"), r.get_input_grad("v")
        dwq_mt, dwk_mt, dwo_mt = r.get_param_grad("wq"), r.get_param_grad("wk"), r.get_param_grad("wo")
        cg_ok = r.test_cudagraph() if spec.T <= 512 else True
        sp = r.max_spills()
    finally:
        r.close()

    fin = check_finite(y_mt, dq_mt, dk_mt, dv_mt, dwq_mt, dwk_mt, dwo_mt)
    o_gate, g_gate, _ = precision_gates(spec.prec)
    lin_gate = 0.999 if lin_prec == "bf16" else (0.992 if lin_prec == "mxfp8" else 0.980)
    # Composed QK_NORM_ROPE -> ATTN -> O_proj forward floor = attn_gate * linear_gate (exact match with unfused).
    y_floor = o_gate * lin_gate
    g_floor = max(0.75, g_gate - 0.03)

    if spec.T <= 512:
        qr, kr, vr = q.float().requires_grad_(True), k.float().requires_grad_(True), v.float().requires_grad_(True)
        wqr, wkr, wor = wq.float().requires_grad_(True), wk.float().requires_grad_(True), wo.float().requires_grad_(True)
        qnr = ref_rope_general(ref_rmsnorm_off(qr, wqr), pos, spec.theta, spec.rdim, spec.interleaved)
        knr = ref_rope_general(ref_rmsnorm_off(kr, wkr), pos, spec.theta, spec.rdim, spec.interleaved)
        or_ = ref_dense_full_fp32(qnr, knr, vr, causal=True, window=spec.win).reshape(spec.T, din)
        yr = F.linear(or_, wor)
        yr.backward(dy.float())
        c_min, worst = min_cos_dict({
            "y": (y_mt, yr), "dq": (dq_mt, qr.grad), "dk": (dk_mt, kr.grad),
            "dv": (dv_mt, vr.grad), "dwo": (dwo_mt, wor.grad),
        })
        y_cos = cosine_sim(y_mt, yr)
        num_ok = (y_cos >= y_floor) and (c_min >= g_floor)
        worst = f"y={y_cos:.5f} {worst}"
    else:
        rows = sample_row_indices(spec.T, 16)
        G = spec.Hq // spec.Hk
        scale = 1.0 / math.sqrt(spec.Dk)
        y_refs: list[torch.Tensor] = []
        with torch.no_grad():
            for qi in rows:
                ks = max(0, qi - spec.win + 1) if spec.win > 0 else 0
                ke = qi + 1
                q_row = ref_rope_general(
                    ref_rmsnorm_off(q[qi : qi + 1], wq), pos[qi : qi + 1], spec.theta, spec.rdim, spec.interleaved,
                )[0].view(spec.Hk, G, spec.Dk)
                k_sl = ref_rope_general(
                    ref_rmsnorm_off(k[ks:ke], wk), pos[ks:ke], spec.theta, spec.rdim, spec.interleaved,
                )
                v_sl = v[ks:ke].float()
                sc = torch.einsum("hgd,lhd->hgl", q_row, k_sl) * scale
                pr = F.softmax(sc, dim=-1)
                o_qi = torch.einsum("hgl,lhd->hgd", pr, v_sl).reshape(1, din)
                y_refs.append(F.linear(o_qi, wo.float())[0])
        y_ref_s = torch.stack(y_refs, dim=0)
        rt = torch.tensor(rows, device="cuda", dtype=torch.long)
        y_cos = cosine_sim(y_mt[rt], y_ref_s)
        nz_ok = (
            dq_mt.float().norm().item() > 0.0
            and dk_mt.float().norm().item() > 0.0
            and dv_mt.float().norm().item() > 0.0
            and dwo_mt.float().norm().item() > 0.0
        )
        c_min = y_cos
        num_ok = nz_ok and (y_cos >= y_floor)
        worst = f"samp16_y={y_cos:.5f} nz={nz_ok}"

    expect_pack = (spec.prec == "nvfp4") and (spec.Dk in (64, 128)) and (spec.Dv == spec.Dk) and (spec.T >= 64)
    fuse_ok = has_qkr and ((not expect_pack) or (has_fpack and has_foq))
    ok = fin and fuse_ok and (sp == 0) and bool(cg_ok) and num_ok
    return c_min, sp, cg_ok, ok, f"[{spec.prec}] fp={int(has_fpack)}/{int(has_foq)} {worst}"


def stress_rope_and_fused_attn() -> None:
    print("\n=== [ANTI-SNOWFLAKE 1B] QK-Norm+RoPE & Fused QKR->Attn->O Stress (25 cases: T=1..128K, D=32..512) ===")
    torch.manual_seed(102)
    for spec in _build_qkr_specs():
        shape = f"T={spec.T},{spec.Hq}/{spec.Hk}x{spec.Dh},r={spec.rdim}"
        run_case("elem", spec.name, shape, lambda s=spec: _run_qkr_case(s))
    for spec in _build_fused_graph_specs():
        shape = f"T={spec.T},{spec.Hq}/{spec.Hk},{spec.Dk}/{spec.Dv}->{spec.Dout}"
        run_case("elem", spec.name, shape, lambda s=spec: _run_fused_graph_case(s))
