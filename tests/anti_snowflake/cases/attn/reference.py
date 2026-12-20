"""Shared FP32 references, sampled-row parity, CUDA-Graph multi-replay, and tensor builders for attention."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from modeltape.runtime.cudagraph import CudaGraphRunner
from tests.bench.runner import SingleOpRunner, cosine_sim


def sample_row_indices(T: int, count: int = 16) -> list[int]:
    """Deterministic query indices spanning [0, T//4, T//2, 3*T//4, T-1] to catch int32 offset wraps."""
    if T <= count:
        return list(range(T))
    anchors = [0, 1, 7, 63, 127, 128, T // 8, T // 4, T // 2 - 1, T // 2, (3 * T) // 4, T - 129, T - 65, T - 17, T - 2, T - 1]
    seen: set[int] = set()
    rows: list[int] = []
    for idx in anchors:
        clamped = max(0, min(T - 1, int(idx)))
        if clamped not in seen:
            seen.add(clamped)
            rows.append(clamped)
    return sorted(rows)[:count]


def make_uneven_cu_seqlens(T: int, n_docs: int) -> list[int]:
    """Build genuinely uneven document boundaries summing to T (all docs >= 1 token)."""
    if n_docs <= 1:
        return [0, T]
    pattern = [1.0, 3.2, 0.6, 2.4, 1.5, 4.1, 0.8, 2.0]
    weights = [pattern[i % len(pattern)] for i in range(n_docs)]
    w_sum = sum(weights)
    cu = [0]
    acc = 0.0
    for i in range(n_docs - 1):
        acc += weights[i] * T / w_sum
        lo = cu[-1] + 1
        hi = T - (n_docs - 1 - i)
        cut = max(lo, min(hi, int(round(acc))))
        cu.append(cut)
    cu.append(T)
    return cu


def _doc_bounds_arrays(T: int, cu_list: list[int] | None, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    if cu_list is None:
        return (
            torch.zeros(T, dtype=torch.int32, device=device),
            torch.full((T,), T, dtype=torch.int32, device=device),
        )
    ds = [0] * T
    de = [0] * T
    for d in range(len(cu_list) - 1):
        s, e = int(cu_list[d]), int(cu_list[d + 1])
        s_c, e_c = max(0, min(T, s)), max(0, min(T, e))
        for t in range(s_c, e_c):
            ds[t] = s
            de[t] = e
    return (
        torch.tensor(ds, dtype=torch.int32, device=device),
        torch.tensor(de, dtype=torch.int32, device=device),
    )


def _doc_bounds_single(qi: int, T: int, cu_list: list[int] | None) -> tuple[int, int]:
    if cu_list is None:
        return 0, T
    if qi < cu_list[0] or qi >= cu_list[-1]:
        return 0, 0
    lo, hi = 0, len(cu_list) - 2
    while lo < hi:
        mid = (lo + hi) // 2
        if cu_list[mid + 1] <= qi:
            lo = mid + 1
        else:
            hi = mid
    return int(cu_list[lo]), int(cu_list[lo + 1])


def make_gather_indices(
    T: int,
    H_k: int,
    K_sp: int,
    *,
    causal: bool = True,
    idx_3d: bool = False,
    all_neg1_mode: str = "none",
    device: str = "cuda",
) -> torch.Tensor:
    """Build collision-free gather indices spanning [0, q] (or [0, T-1]) to stress L2 & int64 offsets."""
    if all_neg1_mode == "all":
        shape = (T, H_k, K_sp) if idx_3d else (T, K_sp)
        return torch.full(shape, -1, device=device, dtype=torch.int32)

    q_pos = torch.arange(T, device=device, dtype=torch.int64)[:, None]
    k_ord = torch.arange(K_sp, device=device, dtype=torch.int64)[None, :]
    span = (q_pos + 1) if causal else torch.full((T, 1), T, device=device, dtype=torch.int64)
    strided = (k_ord * span) // K_sp
    dense_fill = torch.where(k_ord < span, k_ord, torch.full_like(k_ord.expand(T, K_sp), -1))
    base_2d = torch.where(span >= K_sp, strided, dense_fill)

    if idx_3d:
        hk_off = (torch.arange(H_k, device=device, dtype=torch.int64)[None, :, None] * 7)
        valid = base_2d[:, None, :] >= 0
        shifted = (base_2d[:, None, :] + hk_off) % span[:, None, :]
        idx = torch.where(valid, shifted, torch.full_like(shifted, -1)).to(torch.int32).contiguous()
    else:
        idx = base_2d.to(torch.int32).contiguous()

    if all_neg1_mode == "partial" and T >= 4:
        s0 = T // 3
        s1 = min(T, s0 + max(2, T // 8))
        idx[0] = -1
        idx[s0:s1] = -1
    return idx


def dense_active_pairs(T: int, causal: bool, window: int, cu_list: list[int] | None) -> int:
    """Exact active (q, k) pair count for FLOP reporting across causal, non-causal, SWA, and ragged docs."""
    docs = [(0, T)] if cu_list is None else [(cu_list[i], cu_list[i + 1]) for i in range(len(cu_list) - 1)]
    total = 0
    for s, e in docs:
        L = max(0, min(T, e) - max(0, s))
        if L == 0:
            continue
        if causal:
            if window > 0:
                we = min(window - 1, L - 1)
                total += (we + 1) * L - (we * (we + 1)) // 2
            else:
                total += (L * (L + 1)) // 2
        else:
            if window > 0:
                we = min(window - 1, L - 1)
                # Non-causal with left window masks k < q - window + 1 (keeps q >= k - ... -> L - max(0, q-win+1))
                total += L * L - ((L - we - 1) * (L - we)) // 2 if L > we + 1 else L * L
            else:
                total += L * L
    return max(1, total)


def gather_active_pairs(T: int, K_sp: int, causal: bool) -> int:
    """Exact active (q, k) pair count for gather-sparse attention FLOP reporting."""
    if not causal:
        return max(1, T * min(T, K_sp))
    if T <= K_sp:
        return max(1, (T * (T + 1)) // 2)
    return max(1, (K_sp * (K_sp - 1)) // 2 + (T - K_sp + 1) * K_sp)


def make_qkv_tensors(
    T: int,
    H_q: int,
    H_k: int,
    D_k: int,
    D_v: int,
    *,
    outlier: bool = False,
    qk_scale: float = 0.4,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Generate (q, k, v, do) BF16 tensors with optional outlier spikes (|Q|,|K| > 25, dO ~ 1e-4)."""
    q = torch.randn(T, H_q, D_k, device=device, dtype=torch.bfloat16) * qk_scale
    k = torch.randn(T, H_k, D_k, device=device, dtype=torch.bfloat16) * qk_scale
    v = torch.randn(T, H_k, D_v, device=device, dtype=torch.bfloat16) * 0.4
    if outlier:
        # Block-aligned outlier scales (|Q|, |K| > 25) + tiny dO (~1e-4) stress FP4/FP8 exponent scaling cleanly.
        b_q = min(T, 32)
        b_k0 = min(T, 32) if T >= 64 else 0
        b_k1 = min(T, b_k0 + 32)
        q[:b_q, :, 0:16] = (q[:b_q, :, 0:16].float() * 18.0).to(torch.bfloat16)
        if D_k >= 32:
            k[b_k0:b_k1, :, 16:32] = (k[b_k0:b_k1, :, 16:32].float() * 18.0).to(torch.bfloat16)
        q[0, 0, 0] = torch.tensor(28.0, device=device, dtype=torch.bfloat16)
        k[b_k0, 0, min(16, D_k - 1)] = torch.tensor(28.0, device=device, dtype=torch.bfloat16)
        do = torch.randn(T, H_q, D_v, device=device, dtype=torch.bfloat16) * 1e-4
    else:
        do = torch.randn(T, H_q, D_v, device=device, dtype=torch.bfloat16)
    return q, k, v, do


def precision_gates(prec: str) -> tuple[float, float, float]:
    """Return (o_cos_min, grad_cos_min, dsink_rel_max) calibrated strictly per precision mode."""
    p = prec.lower().strip()
    if p == "bf16":
        return 0.999, 0.995, 0.015
    if p == "mxfp8":
        return 0.995, 0.985, 0.040
    if p == "nvfp4_sp":
        return 0.945, 0.950, 0.100
    return 0.990, 0.970, 0.080


def _zero_safe_softmax(scores: torch.Tensor, valid_mask: torch.Tensor, sink: torch.Tensor | None) -> torch.Tensor:
    """Differentiable FP32 softmax that never leaks NaN into backward on all-masked rows."""
    if sink is not None:
        s_col = sink.float().view(scores.shape[0], scores.shape[1], 1, 1).expand(
            scores.shape[0], scores.shape[1], scores.shape[2], 1,
        )
        masked = scores.masked_fill(~valid_mask, float("-inf"))
        return F.softmax(torch.cat([masked, s_col], dim=-1), dim=-1)[..., : scores.shape[-1]]
    has_valid = valid_mask.any(dim=-1, keepdim=True)
    masked = scores.masked_fill(~valid_mask, float("-inf"))
    safe_scores = torch.where(has_valid, masked, torch.zeros_like(masked))
    return F.softmax(safe_scores, dim=-1) * has_valid.float()


def ref_dense_full_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    causal: bool = True,
    window: int = 0,
    softcap: float = 0.0,
    sink: torch.Tensor | None = None,
    cu_list: list[int] | None = None,
) -> torch.Tensor:
    """Exact differentiable FP32 dense attention reference (handles cu_seqlens w/ trailing pad & sink)."""
    T, H_q, D_k = q.shape
    H_k = k.shape[1]
    G = H_q // H_k
    scale = 1.0 / math.sqrt(D_k)
    qf = q.float().view(T, H_k, G, D_k)
    kf = k.float()
    vf = v.float()

    scores = torch.einsum("thgd,shd->hgts", qf, kf) * scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)

    ds, de = _doc_bounds_arrays(T, cu_list, q.device)
    q_idx = torch.arange(T, device=q.device)[:, None]
    k_idx = torch.arange(T, device=q.device)[None, :]
    valid = (k_idx >= ds[:, None]) & (k_idx < de[:, None])
    if causal:
        valid = valid & (k_idx <= q_idx)
    if window > 0:
        valid = valid & ((q_idx - k_idx) < window)

    probs = _zero_safe_softmax(scores, valid[None, None, :, :], sink)
    return torch.einsum("hgts,shd->thgd", probs, vf).reshape(T, H_q, v.shape[-1])


def ref_dense_sampled_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    row_ids: list[int],
    *,
    causal: bool = True,
    window: int = 0,
    softcap: float = 0.0,
    sink: torch.Tensor | None = None,
    cu_list: list[int] | None = None,
) -> torch.Tensor:
    """Exact FP32 forward attention on sampled query rows for large T (16K..128K) in O(len(row_ids)*T)."""
    T, H_q, D_k = q.shape
    H_k, D_v = k.shape[1], v.shape[-1]
    G = H_q // H_k
    scale = 1.0 / math.sqrt(D_k)
    outs: list[torch.Tensor] = []
    with torch.no_grad():
        for qi in row_ids:
            ds, de = _doc_bounds_single(qi, T, cu_list)
            ke = min(de, qi + 1) if causal else de
            ks = max(ds, qi - window + 1) if window > 0 else ds
            if ke <= ks:
                outs.append(torch.zeros((H_q, D_v), device=q.device, dtype=torch.float32))
                continue
            q_row = q[qi].float().view(H_k, G, D_k)
            k_sl = k[ks:ke].float()
            v_sl = v[ks:ke].float()
            scores = torch.einsum("hgd,lhd->hgl", q_row, k_sl) * scale
            if softcap > 0.0:
                scores = softcap * torch.tanh(scores / softcap)
            if sink is not None:
                s_col = sink.float().view(H_k, G, 1)
                probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., : (ke - ks)]
            else:
                probs = F.softmax(scores, dim=-1)
            outs.append(torch.einsum("hgl,lhd->hgd", probs, v_sl).reshape(H_q, D_v))
    return torch.stack(outs, dim=0)


def ref_gather_full_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    *,
    causal: bool = True,
    window: int = 0,
    softcap: float = 0.0,
    sink: torch.Tensor | None = None,
    cu_list: list[int] | None = None,
) -> torch.Tensor:
    """Exact differentiable FP32 gather-sparse reference supporting 2D/3D indices, SWA, ragged, and all -1."""
    T, H_q, D_k = q.shape
    H_k, D_v = k.shape[1], v.shape[-1]
    G = H_q // H_k
    K_sp = indices.shape[-1]
    scale = 1.0 / math.sqrt(D_k)

    idx_3d = indices if indices.ndim == 3 else indices[:, None, :].expand(T, H_k, K_sp)
    ds, de = _doc_bounds_arrays(T, cu_list, q.device)
    q_pos = torch.arange(T, device=q.device)[:, None, None]
    valid = (idx_3d >= 0) & (idx_3d < T) & (idx_3d >= ds[:, None, None]) & (idx_3d < de[:, None, None])
    if causal:
        valid = valid & (idx_3d <= q_pos)
    if window > 0:
        valid = valid & (idx_3d >= (q_pos - window + 1))

    safe_idx = idx_3d.clamp(0, T - 1).long()
    hk_grid = torch.arange(H_k, device=q.device)[None, :, None].expand(T, H_k, K_sp)
    ks = k.float()[safe_idx, hk_grid]  # [T, H_k, K_sp, D_k]
    vs = v.float()[safe_idx, hk_grid]  # [T, H_k, K_sp, D_v]
    qf = q.float().view(T, H_k, G, D_k)

    scores = torch.einsum("thgd,thkd->hgtk", qf, ks) * scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    valid_hgtk = valid.permute(1, 0, 2)[:, None, :, :]
    probs = _zero_safe_softmax(scores, valid_hgtk, sink)
    return torch.einsum("hgtk,thkd->thgd", probs, vs).reshape(T, H_q, D_v)


def ref_gather_sampled_fp32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    indices: torch.Tensor,
    row_ids: list[int],
    *,
    causal: bool = True,
    window: int = 0,
    softcap: float = 0.0,
    sink: torch.Tensor | None = None,
    cu_list: list[int] | None = None,
) -> torch.Tensor:
    """Exact FP32 forward gather-sparse attention on sampled query rows for 16K..128K validation."""
    T, H_q, D_k = q.shape
    H_k, D_v = k.shape[1], v.shape[-1]
    G = H_q // H_k
    K_sp = indices.shape[-1]
    scale = 1.0 / math.sqrt(D_k)
    hk_grid = torch.arange(H_k, device=q.device)[:, None].expand(H_k, K_sp)
    outs: list[torch.Tensor] = []
    with torch.no_grad():
        for qi in row_ids:
            ds, de = _doc_bounds_single(qi, T, cu_list)
            idx_row = indices[qi] if indices.ndim == 3 else indices[qi][None, :].expand(H_k, K_sp)
            valid = (idx_row >= 0) & (idx_row < T) & (idx_row >= ds) & (idx_row < de)
            if causal:
                valid = valid & (idx_row <= qi)
            if window > 0:
                valid = valid & (idx_row >= (qi - window + 1))
            safe_idx = idx_row.clamp(0, T - 1).long()
            ks = k[safe_idx, hk_grid].float()
            vs = v[safe_idx, hk_grid].float()
            q_row = q[qi].float().view(H_k, G, D_k)
            scores = torch.einsum("hgd,hkd->hgk", q_row, ks) * scale
            if softcap > 0.0:
                scores = softcap * torch.tanh(scores / softcap)
            scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
            if sink is not None:
                s_col = sink.float().view(H_k, G, 1)
                probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :K_sp]
            else:
                has_v = valid[:, None, :].any(dim=-1, keepdim=True)
                safe_s = torch.where(has_v, scores, torch.zeros_like(scores))
                probs = F.softmax(safe_s, dim=-1) * has_v.float()
            outs.append(torch.einsum("hgk,hkd->hgd", probs, vs).reshape(H_q, D_v))
    return torch.stack(outs, dim=0)


def verify_cudagraph_replays(
    r: SingleOpRunner,
    *,
    replays: int = 3,
    sink_param: str | None = None,
) -> tuple[bool, str]:
    """Capture fwd+bwd graph, replay N times, and check O & d_sink parity (catches stale accumulation)."""
    o_eager = r.get_out(0).clone()
    ds_eager = r.get_param_grad(sink_param).clone() if sink_param is not None else None
    runner = CudaGraphRunner(r.stream)
    nodes = r.fwd_nodes + r.bwd_nodes
    try:
        r._sync_weights()
        r.ex._run_node_list(nodes)
        r.drv.stream_sync(r.stream)
        runner.capture([("gpu", lambda: r.ex._run_node_list(nodes))])
        for _ in range(replays):
            runner.replay()
        r.drv.stream_sync(r.stream)
        o_cg = r.get_out(0)
        o_cos = cosine_sim(o_cg, o_eager)
        if not (math.isfinite(o_cos) and o_cos >= 0.9999):
            return False, f"cg{replays}-o-cos={o_cos:.5f}"
        if sink_param is not None and ds_eager is not None:
            ds_cg = r.get_param_grad(sink_param)
            e_norm = ds_eager.float().norm().item()
            rel = (ds_cg.float() - ds_eager.float()).norm().item() / max(e_norm, 1e-6)
            if not (math.isfinite(rel) and rel <= 0.02):
                return False, f"cg{replays}-dsink-leak(rel={rel:.4f})"
        return True, f"cg{replays}-ok"
    except Exception as exc:
        return False, f"cg-err:{str(exc)[:60]}"
    finally:
        runner.release()
