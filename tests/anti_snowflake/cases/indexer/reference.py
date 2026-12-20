"""FP32 references, causality/duplicate/recall verifiers, and GB10 roofline models for Sparse Indexer & KL."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from tests.anti_snowflake.harness import (
    GB10_L2_GBS,
    GB10_LAUNCH_S,
    GB10_SFU_OPS,
    GB10_TC_SUST_TF,
    gb10_mem_time_s,
)

LOG2E = 1.0 / math.log(2.0)


def eval_idx_act_fp32(x: torch.Tensor, act: str) -> torch.Tensor:
    """Exact FP32 activation matching csrc/indexer/idx_common.cuh eval_idx_act."""
    a = act.lower().strip()
    if a == "relu":
        return F.relu(x)
    if a == "linear":
        return x
    if a == "abs":
        return x.abs()
    if a == "silu":
        return F.silu(x)
    raise ValueError(f"Unknown indexer activation: {act!r}")


def build_kpool_spans_cpu(
    T: int, pool_size: int, cu_list: list[int] | None,
) -> tuple[list[int], list[int], list[int]]:
    """Mirror mt_build_kpool_spans_kernel to produce (kp_beg, kp_end, kp_doc) on CPU."""
    n_docs = (len(cu_list) - 1) if cu_list is not None else 0
    max_pools = (T + pool_size - 1) // pool_size + n_docs
    begs: list[int] = []
    ends: list[int] = []
    docs: list[int] = []
    if cu_list is None:
        for b in range(max_pools):
            beg = b * pool_size
            if beg < T:
                begs.append(beg)
                ends.append(min(T - 1, beg + pool_size - 1))
                docs.append(0)
            else:
                begs.append(-1)
                ends.append(-2)
                docs.append(-1)
        return begs, ends, docs
    for d in range(n_docs):
        ds, de = cu_list[d], cu_list[d + 1]
        pos = ds
        while pos < de and len(begs) < max_pools:
            begs.append(pos)
            ends.append(min(de - 1, pos + pool_size - 1))
            docs.append(d)
            pos += pool_size
    while len(begs) < max_pools:
        begs.append(-1)
        ends.append(-2)
        docs.append(-1)
    return begs, ends, docs


def doc_bounds_for_token(t: int, T: int, cu_list: list[int] | None) -> tuple[int, int, int]:
    """Return (doc_id, doc_start, doc_end) for token t (matching mt_cu_seqlens_to_doc_ids)."""
    if cu_list is None:
        return 0, 0, T
    n_docs = len(cu_list) - 1
    lo, hi = 0, n_docs - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        if cu_list[mid + 1] <= t:
            lo = mid + 1
        else:
            hi = mid
    return lo, cu_list[lo], cu_list[lo + 1]


def verify_sparse_index_rows(
    idx_mt: torch.Tensor,
    q_i: torch.Tensor,
    k_i: torch.Tensor,
    w_i: torch.Tensor | None,
    *,
    top_k: int,
    act: str,
    causal: bool,
    pool_size: int,
    is_hire: bool,
    cu_list: list[int] | None,
    max_sample_rows: int = 32,
) -> tuple[bool, bool, float, str]:
    """Verify strict causality, zero duplicates, and FP32 top-k score_ratio on sampled rows."""
    T = q_i.shape[0]
    use_kpool_out = (pool_size > 1) and (not is_hire)

    if use_kpool_out:
        kp_beg, kp_end, kp_doc = build_kpool_spans_cpu(T, pool_size, cu_list)
        m_key = len(kp_beg)
        k_eff_mat = torch.zeros(m_key, k_i.shape[-1], device=k_i.device, dtype=torch.float32)
        kf = k_i.float()
        for b in range(m_key):
            if kp_beg[b] >= 0 and kp_end[b] >= kp_beg[b]:
                k_eff_mat[b] = kf[kp_beg[b] : kp_end[b] + 1].mean(dim=0)
    else:
        kp_beg, kp_end, kp_doc = [], [], []
        m_key = T
        k_eff_mat = k_i.float()

    active_end = cu_list[-1] if cu_list is not None else T
    if active_end <= 0:
        return True, True, 1.0, "empty"

    if active_end <= max_sample_rows:
        sample_rows = list(range(active_end))
    else:
        lin = torch.linspace(0, active_end - 1, max_sample_rows).long().tolist()
        sample_rows = sorted(set(lin + [0, active_end - 1]))

    causal_ok = True
    dup_ok = True
    recalls: list[float] = []
    fail_reason = ""

    for ri in sample_rows:
        row = idx_mt[ri]
        q_doc, ds, de = doc_bounds_for_token(ri, T, cu_list)
        if ri < ds or ri >= de:
            continue
        row_list = row.tolist()
        valid_ids: list[int] = []
        seen: set[int] = set()
        for idx_val in row_list:
            if idx_val == -1:
                continue
            if idx_val < -1 or idx_val >= m_key:
                causal_ok = False
                fail_reason = f"oob(r={ri},idx={idx_val})"
                break
            if use_kpool_out:
                if kp_beg[idx_val] < 0:
                    causal_ok = False
                    fail_reason = f"inv_pool(r={ri},idx={idx_val})"
                    break
                if cu_list is not None and kp_doc[idx_val] != q_doc:
                    causal_ok = False
                    fail_reason = f"xdoc_pool(r={ri},idx={idx_val})"
                    break
                if causal and kp_beg[idx_val] > ri:
                    causal_ok = False
                    fail_reason = f"future_pool(r={ri},beg={kp_beg[idx_val]})"
                    break
            else:
                if cu_list is not None and (idx_val < ds or idx_val >= de):
                    causal_ok = False
                    fail_reason = f"xdoc(r={ri},idx={idx_val},doc=[{ds},{de}))"
                    break
                if causal and idx_val > ri:
                    causal_ok = False
                    fail_reason = f"future(r={ri},idx={idx_val})"
                    break
            if idx_val in seen:
                dup_ok = False
                fail_reason = f"dup(r={ri},idx={idx_val})"
                break
            seen.add(idx_val)
            valid_ids.append(idx_val)
        if not (causal_ok and dup_ok):
            break

        if use_kpool_out:
            avail = [
                b for b in range(m_key)
                if kp_beg[b] >= 0
                and (cu_list is None or kp_doc[b] == q_doc)
                and ((not causal) or kp_beg[b] <= ri)
            ]
            if not avail:
                continue
            avail_t = torch.tensor(avail, device=q_i.device, dtype=torch.long)
            k_sub = k_eff_mat[avail_t]
            pos_map = {b: j for j, b in enumerate(avail)}
            mt_local = [pos_map[v] for v in valid_ids if v in pos_map]
        else:
            k_lo = ds
            k_hi = min(de, ri + 1) if causal else de
            if k_hi <= k_lo:
                continue
            k_sub = k_eff_mat[k_lo:k_hi]
            mt_local = [v - k_lo for v in valid_ids if k_lo <= v < k_hi]

        n_avail = k_sub.shape[0]
        k_eff = min(top_k, n_avail)
        if k_eff == n_avail:
            recalls.append(1.0 if len(mt_local) == n_avail else float(len(mt_local)) / max(1, n_avail))
            continue

        dots = torch.matmul(q_i[ri].float(), k_sub.t())
        act_d = eval_idx_act_fp32(dots, act)
        if w_i is not None:
            sc = (act_d * w_i[ri].float()[:, None]).sum(dim=0)
        else:
            sc = act_d.sum(dim=0)

        shift = min(0.0, float(sc.min().item()))
        sc_pos = sc - shift
        ref_top = float(torch.topk(sc_pos, k_eff).values.sum().item())
        if mt_local:
            mt_t = torch.tensor(mt_local, device=q_i.device, dtype=torch.long)
            mt_sum = float(sc_pos[mt_t].sum().item())
        else:
            mt_sum = 0.0
        recalls.append(mt_sum / max(ref_top, 1e-6) if ref_top > 1e-6 else 1.0)

    ratio = (sum(recalls) / len(recalls)) if (causal_ok and dup_ok and recalls) else 0.0
    note = fail_reason if fail_reason else f"causal={causal_ok} nodup={dup_ok} rec={ratio:.4f}"
    return causal_ok, dup_ok, ratio, note


def ref_sparse_kl_fp32(
    q_i: torch.Tensor,
    k_i: torch.Tensor,
    w_i: torch.Tensor | None,
    idx: torch.Tensor,
    p_t: torch.Tensor,
    *,
    act: str,
    score_scale: float = 1.0,
) -> torch.Tensor:
    """Exact FP32 sparse_index_kl loss matching csrc/indexer/distill/kl_sparse.cu."""
    T, H_I, D_I = q_i.shape
    N_k = k_i.shape[0]
    valid = (idx >= 0) & (idx < N_k)
    idx_safe = idx.clamp(0, N_k - 1).long()
    k_sel = k_i[idx_safe]  # [T, K, D_I]
    dots = torch.einsum("thd,tkd->thk", q_i, k_sel)
    act_d = eval_idx_act_fp32(dots, act)
    if w_i is not None:
        sc = (act_d * w_i.unsqueeze(-1)).sum(dim=1) * score_scale
    else:
        sc = act_d.sum(dim=1) * score_scale
    sc = sc.masked_fill(~valid, -1e30)
    log_q = F.log_softmax(sc, dim=-1)
    pt_pos = p_t.clamp(min=1e-12)
    mask = valid & (p_t > 1e-12)
    kl_mat = torch.where(mask, p_t * (torch.log(pt_pos) - log_q), torch.zeros_like(sc))
    return kl_mat.sum(dim=-1).mean()


def compute_main_lse_log2_fp32(
    q_main: torch.Tensor,
    k_main: torch.Tensor,
    *,
    causal: bool,
    window: int,
    sm_scale: float,
    softcap: float,
    cu_list: list[int] | None,
) -> torch.Tensor:
    """Compute exact log2-base LSE [T, H_q] matching dense ATTN teacher input to kl_dense.cu."""
    T, H_q, _ = q_main.shape
    H_k = k_main.shape[1]
    rep = H_q // H_k
    qm = q_main.float()
    km = k_main.float().repeat_interleave(rep, dim=1)
    lse = torch.zeros(T, H_q, device=q_main.device, dtype=torch.float32)
    for t in range(T):
        _, ds, de = doc_bounds_for_token(t, T, cu_list)
        s_beg = max(ds, t - window + 1) if window > 0 else ds
        s_end = min(de, t + 1) if causal else de
        if s_beg >= s_end:
            continue
        logits = torch.einsum("hd,shd->hs", qm[t], km[s_beg:s_end]) * sm_scale
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        lse[t] = torch.logsumexp(logits, dim=-1) * LOG2E
    return lse


def ref_dense_kl_fp32(
    q_i: torch.Tensor,
    k_i: torch.Tensor,
    w_i: torch.Tensor | None,
    q_main: torch.Tensor,
    k_main: torch.Tensor,
    lse_main: torch.Tensor,
    *,
    act: str,
    causal: bool,
    window: int,
    sm_scale: float,
    softcap: float,
    score_scale: float,
    cu_list: list[int] | None,
) -> torch.Tensor:
    """Exact FP32 dense-warmup KL loss matching csrc/indexer/distill/kl_dense.cu."""
    T, H_q, _ = q_main.shape
    H_k = k_main.shape[1]
    rep = H_q // H_k
    qm = q_main.float()
    km = k_main.float().repeat_interleave(rep, dim=1)
    total_kl = q_i.new_zeros(())
    for t in range(T):
        _, ds, de = doc_bounds_for_token(t, T, cu_list)
        s_beg = max(ds, t - window + 1) if window > 0 else ds
        s_end = min(de, t + 1) if causal else de
        if s_beg >= s_end:
            continue
        logits = torch.einsum("hd,shd->hs", qm[t], km[s_beg:s_end]) * sm_scale
        if softcap > 0.0:
            logits = softcap * torch.tanh(logits / softcap)
        p_raw = torch.pow(2.0, logits * LOG2E - lse_main[t].unsqueeze(-1)).sum(dim=0)
        z_t = p_raw.sum()
        if z_t.item() <= 1e-20:
            continue
        p_norm = p_raw / z_t
        dots = torch.matmul(q_i[t], k_i[s_beg:s_end].t())
        act_d = eval_idx_act_fp32(dots, act)
        if w_i is not None:
            sc = (act_d * w_i[t].unsqueeze(-1)).sum(dim=0) * score_scale
        else:
            sc = act_d.sum(dim=0) * score_scale
        log_q = F.log_softmax(sc, dim=-1)
        p_pos = p_norm.clamp(min=1e-12)
        kl_t = torch.where(p_raw > 1e-12, p_norm * (torch.log(p_pos) - log_q), torch.zeros_like(sc)).sum()
        total_kl = total_kl + kl_t
    return total_kl / float(max(1, T))


def gb10_indexer_roofline_tf(
    T: int, H_I: int, D_I: int, top_k: int, engine: str, *, pool_size: int = 1,
) -> tuple[float, float]:
    """Return (algorithmic_flops, continuous gb10_roofline_tf) for sparse_index forward across all 4 engines."""
    if engine == "hire_c2f" and D_I <= 128 and H_I <= 64 and T > top_k * 2:
        p = max(pool_size, 16)
        m_blk = (T + p - 1) // p
        top_b = min(m_blk, max((top_k * 2 + p - 1) // p, 16))
        k_tot = min(T, top_b * p)
        fl_c = 2.0 * (0.5 * T * m_blk) * H_I * D_I
        fl_f = 2.0 * (T * k_tot) * H_I * D_I
        total_fl = fl_c + fl_f
        t_tc = fl_c / (GB10_TC_SUST_TF["sp4_nvfp4"] * 1e12) + fl_f / (GB10_TC_SUST_TF["nvfp4"] * 1e12)
        in_out_b = 2.0 * (T * H_I * D_I + T * D_I + T * H_I) + 4.0 * T * top_k
        k_gather_b = T * k_tot * D_I * 0.5625
        sc_l2_b = 4.0 * (0.5 * T * m_blk) + 6.0 * (T * k_tot) + k_gather_b
        t_l2 = (in_out_b + sc_l2_b) / (GB10_L2_GBS * 1e9)
        t_dram = gb10_mem_time_s(in_out_b, in_out_b, max_hit=0.70, n_kernels=0)
        t_topk = (32.0 * (0.5 * T * m_blk + T * k_tot)) / GB10_SFU_OPS
        t_min = t_dram + max(t_tc, t_l2) + t_topk + 6 * GB10_LAUNCH_S
        return total_fl, total_fl / (t_min * 1e12)

    act_e = 0.5 * T * (T + 1)
    total_fl = 2.0 * act_e * H_I * D_I
    bpe_k_map = {"sp4_nvfp4": 0.53125, "nvfp4": 0.5625, "mxfp8": 1.03125, "hire_c2f": 0.53125}
    t_tc = total_fl / (GB10_TC_SUST_TF[engine] * 1e12)

    in_out_b = 2.0 * (T * H_I * D_I + T * D_I + T * H_I) + 4.0 * T * top_k
    sc_l2_b = 4.0 * act_e
    k_ws = T * D_I * bpe_k_map[engine]
    t_l2 = (in_out_b + sc_l2_b + k_ws) / (GB10_L2_GBS * 1e9)
    ws = in_out_b + k_ws
    t_dram = gb10_mem_time_s(in_out_b, ws, max_hit=0.70, n_kernels=0)
    # Sequential pipeline: quantize(DRAM) -> score(TC+L2) + radix_topk(per-pair selection)
    t_topk = (8.0 * act_e) / GB10_SFU_OPS
    t_min = t_dram + max(t_tc, t_l2) + t_topk + 3 * GB10_LAUNCH_S
    return total_fl, total_fl / (t_min * 1e12)


def gb10_kl_sparse_roofline_tf(T: int, H_I: int, D_I: int, K_sp: int) -> tuple[float, float]:
    """Return (fwd+bwd_flops, continuous gb10_roofline_tf) for sparse_index_kl (sparse mode, BF16 HMMA)."""
    fl = 6.0 * T * K_sp * H_I * D_I
    t_tc = (8.0 * T * K_sp * H_I * D_I) / (GB10_TC_SUST_TF["bf16"] * 1e12)
    io_b = 4.0 * T * H_I * D_I + 6.0 * T * D_I + 4.0 * T * H_I + 8.0 * T * K_sp
    # kl_sparse_bwd loops in 16-head tiles: each tile gathers K (2B fwd + 2B bwd) + FP32 atomicAdd dK (8B RMW).
    h_tiles = max(1, (H_I + 15) // 16)
    k_l2_b = (2.0 + 2.0 * h_tiles + 8.0 * h_tiles) * T * K_sp * D_I
    t_l2 = (io_b + k_l2_b) / (GB10_L2_GBS * 1e9)
    t_dram = gb10_mem_time_s(io_b, io_b, max_hit=0.70, n_kernels=0)
    t_min = max(t_tc, t_l2, t_dram) + 3 * GB10_LAUNCH_S
    return fl, fl / (t_min * 1e12)


def gb10_kl_dense_roofline_tf(
    T: int, H_I: int, D_I: int, H_q: int, H_k: int, D_k: int, window: int = 0,
) -> tuple[float, float]:
    """Return (fwd+bwd_flops, continuous gb10_roofline_tf) for sparse_index_kl (dense warmup, BF16 HMMA)."""
    if window > 0 and window < T:
        act_e = 0.5 * window * (window + 1) + (T - window) * window
    else:
        act_e = 0.5 * T * (T + 1)
    fl = act_e * (6.0 * H_I * D_I + 4.0 * H_q * D_k)
    t_tc = fl / (GB10_TC_SUST_TF["bf16"] * 1e12)
    t_sfu = (8.0 * act_e * (H_q + H_I)) / GB10_SFU_OPS
    io_b = 4.0 * T * H_I * D_I + 6.0 * T * D_I + 4.0 * T * H_I + 4.0 * T * (H_q + H_k) * D_k + 8.0 * T * H_q
    t_l2 = (io_b + 4.0 * act_e * (D_I + H_k * D_k) / 16.0) / (GB10_L2_GBS * 1e9)
    t_dram = gb10_mem_time_s(io_b, io_b, max_hit=0.70, n_kernels=0)
    t_min = max(t_tc + t_sfu, t_l2, t_dram) + 3 * GB10_LAUNCH_S
    return fl, fl / (t_min * 1e12)
