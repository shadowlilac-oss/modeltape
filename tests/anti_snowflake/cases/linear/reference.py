"""FP32 reference recurrences, ragged cu_seqlens builders, and GB10 roofline models for Linear Attention."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from tests.anti_snowflake.harness import (
    GB10_DRAM_GBS,
    GB10_L2_GBS,
    GB10_LAUNCH_S,
    GB10_TC_SUST_TF,
    gb10_l2_hit_frac,
    gb10_mem_time_s,
)
from tests.bench.runner import min_cos_dict


def ref_la_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor | None,
    mode: str,
    l2norm: bool,
    cu: list[int] | None = None,
) -> torch.Tensor:
    """Exact sequential FP32 recurrence for GDN, KDA, and SSD (supports ragged docs & trailing pad)."""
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


def make_uneven_cu_with_tail(T: int, n_docs: int, tail_len: int = 96) -> list[int]:
    """Build deterministic uneven ragged cu_seqlens ending with an isolated short trailing doc."""
    if n_docs <= 1 or T <= tail_len + 8:
        return [0, T]
    body_T = T - tail_len
    n_body = n_docs - 1
    weights = [((i * 5 + 3) % 7) + 1 for i in range(n_body)]
    w_sum = sum(weights)
    cu = [0]
    acc = 0
    for i, w in enumerate(weights):
        if i == n_body - 1:
            acc = body_T
        else:
            step = max(1, (body_T * w) // w_sum)
            acc = min(body_T - (n_body - 1 - i), acc + step)
        cu.append(acc)
    cu.append(T)
    return cu


def make_uneven_cu_perf(T: int, n_docs: int) -> list[int]:
    """Build deterministic uneven ragged cu_seqlens covering [0, T] for perf-cliff testing."""
    if n_docs <= 1:
        return [0, T]
    weights = [((i * 7 + 2) % 9) + 2 for i in range(n_docs)]
    w_sum = sum(weights)
    cu = [0]
    acc = 0
    for i, w in enumerate(weights):
        if i == n_docs - 1:
            acc = T
        else:
            step = max(64, (T * w) // w_sum)
            acc = min(T - 64 * (n_docs - 1 - i), acc + step)
        cu.append(acc)
    return cu


def check_la_exact_segment(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor | None,
    do: torch.Tensor,
    o_mt: torch.Tensor,
    dq_mt: torch.Tensor,
    dk_mt: torch.Tensor,
    dv_mt: torch.Tensor,
    dg_mt: torch.Tensor,
    db_mt: torch.Tensor | None,
    *,
    mode: str,
    l2: bool,
    seg_start: int,
    seg_end: int,
    eval_offset: int = 0,
) -> tuple[float, str]:
    """Run exact FP32 fwd+bwd on [seg_start:seg_end] and check parity on [seg_start+eval_offset:seg_end]."""
    qr = q[seg_start:seg_end].float().detach().requires_grad_(True)
    kr = k[seg_start:seg_end].float().detach().requires_grad_(True)
    vr = v[seg_start:seg_end].float().detach().requires_grad_(True)
    gr = g[seg_start:seg_end].float().detach().requires_grad_(True)
    br = beta[seg_start:seg_end].float().detach().requires_grad_(True) if beta is not None else None
    or_ = ref_la_fp32(qr, kr, vr, gr, br, mode, l2, None)
    or_.backward(do[seg_start:seg_end].float())

    s0 = seg_start + eval_offset
    e0 = seg_end
    pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {
        "o": (o_mt[s0:e0], or_[eval_offset:]),
        "dq": (dq_mt[s0:e0], qr.grad[eval_offset:]),
        "dk": (dk_mt[s0:e0], kr.grad[eval_offset:]),
        "dv": (dv_mt[s0:e0], vr.grad[eval_offset:]),
    }
    if gr.grad[eval_offset:].norm().item() > 1e-6:
        pairs["dg"] = (dg_mt[s0:e0], gr.grad[eval_offset:])
    if br is not None and br.grad is not None and db_mt is not None:
        if br.grad[eval_offset:].norm().item() > 1e-6:
            pairs["dbeta"] = (db_mt[s0:e0], br.grad[eval_offset:])
    return min_cos_dict(pairs)


def gb10_conv1d_roofline_gbs(T: int, C: int) -> float:
    """Continuous GB10 bandwidth roofline (GB/s) for CausalConv1d+SiLU fwd+bwd (LPDDR5X + smooth 24 MiB L2)."""
    base = T * C * 2.0
    total_b = 5.0 * base
    ws_loop = 4.0 * base
    t_min = gb10_mem_time_s(total_b, ws_loop, max_hit=1.0, n_kernels=4)
    return total_b / (t_min * 1e9)


def gb10_rmsnorm_gated_roofline_gbs(T: int, H: int, D: int) -> float:
    """Continuous GB10 bandwidth roofline (GB/s) for RMSNormGated fwd+bwd (LPDDR5X + smooth 24 MiB L2)."""
    base = T * H * D * 2.0
    total_b = 8.0 * base
    ws_loop = 5.0 * base
    t_min = gb10_mem_time_s(total_b, ws_loop, max_hit=1.0, n_kernels=3)
    return total_b / (t_min * 1e9)


def gb10_linear_attn_roofline_etf(
    T: int, Hk: int, Hv: int, Dk: int, Dv: int, mode: str, *, n_docs: int = 1,
) -> float:
    """Continuous GB10 roofline (eTF) for chunkwise linear attention fwd+bwd (sustained TC vs smooth L2/DRAM)."""
    state_fl = 6.0 * T * Hv * (2.0 * Dk * Dv)
    intra_fl = 6.0 * T * Hv * (64.0 * (Dk + Dv))
    total_fl = state_fl + intra_fl

    intra_peak_tf = GB10_TC_SUST_TF["mxfp8"] if (mode != "kda" and Dk <= 128) else GB10_TC_SUST_TF["bf16"]
    t_tc = state_fl / (GB10_TC_SUST_TF["bf16"] * 1e12) + intra_fl / (intra_peak_tf * 1e12)

    qk_in_b = 2.0 * T * Hk * Dk
    qk_grad_b = 2.0 * T * Hv * Dk
    v_b = 2.0 * T * Hv * Dv
    g_b = 2.0 * T * Hv * (Dk if mode == "kda" else 1)
    ext_io = 3.0 * qk_in_b + 3.0 * qk_grad_b + 5.0 * v_b + 3.0 * g_b

    n_chunks = (T + 63) // 64
    h_ckpt_b = n_chunks * Hv * Dk * Dv * 1.03125
    v_tiles = max(1, (Dv + 63) // 64)
    # 2-level segment parallel scan runs an extra checkpoint pass when base CTAs <= 48 SMs.
    seg_extra = (2.0 * h_ckpt_b) if (n_docs * Hv * v_tiles <= 48 and n_chunks >= 8) else 0.0

    if mode == "ssd":
        aux_ws = h_ckpt_b
        aux_l2_io = 2.0 * h_ckpt_b + seg_extra
    elif mode == "gdn":
        w_b = T * Hv * Dk * 1.03125
        u_b = T * Hv * Dv * 1.03125
        t_b = n_chunks * Hv * 64.0 * 64.0 * 1.03125
        aux_ws = h_ckpt_b + w_b + 2.0 * u_b + t_b
        aux_l2_io = 2.0 * h_ckpt_b + 3.0 * (w_b + 2.0 * u_b) + 2.0 * t_b + seg_extra
    else:
        w_b = T * Hv * Dk * 1.03125
        u_b = T * Hv * Dv * 1.03125
        t_b = n_chunks * Hv * 64.0 * 64.0 * 1.03125
        aux_ws = h_ckpt_b + 2.0 * w_b + 2.0 * u_b + t_b
        aux_l2_io = 2.0 * h_ckpt_b + 3.0 * (2.0 * w_b + 2.0 * u_b) + 2.0 * t_b + seg_extra

    total_l2 = ext_io + aux_l2_io
    ws_loop = 2.0 * qk_in_b + 2.0 * v_b + g_b + aux_ws
    hit = gb10_l2_hit_frac(ws_loop)
    # Streaming external I/O retains compulsory DRAM floor; transient aux buffers benefit smoothly from L2.
    dram_b = ext_io * (1.0 - 0.25 * hit) + aux_l2_io * (1.0 - 0.70 * hit)
    t_dram = dram_b / (GB10_DRAM_GBS * 1e9)
    t_l2 = total_l2 / (GB10_L2_GBS * 1e9)
    t_min = math.hypot(t_tc, max(t_l2, t_dram)) + 7 * GB10_LAUNCH_S
    return total_fl / (t_min * 1e12)


def make_la_decay(
    mode: str, T: int, Hv: int, Dk: int, decay_mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Generate (g, beta) tensors for normal, medium-decay, weak-decay, or strong-decay regimes."""
    g_sh = (T, Hv, Dk) if mode == "kda" else (T, Hv)
    if decay_mode == "weak":
        g = torch.full(g_sh, -1e-4, device="cuda", dtype=torch.bfloat16)
        beta = torch.full((T, Hv), 1.9, device="cuda", dtype=torch.bfloat16)
    elif decay_mode == "strong":
        g = torch.full(g_sh, -10.0, device="cuda", dtype=torch.bfloat16)
        beta = torch.sigmoid(torch.randn(T, Hv, device="cuda")).to(torch.bfloat16)
    elif decay_mode == "med":
        g = (-0.20 - F.softplus(torch.randn(g_sh, device="cuda")) * 0.15).to(torch.bfloat16)
        beta = torch.sigmoid(torch.randn(T, Hv, device="cuda")).to(torch.bfloat16)
    else:
        g = (-F.softplus(torch.randn(g_sh, device="cuda")) * 0.15).to(torch.bfloat16)
        beta = torch.sigmoid(torch.randn(T, Hv, device="cuda")).to(torch.bfloat16)
    return g, beta
