"""Sparse Indexer KL Distillation functional & adversarial stress suite (13 sparse + dense warmup cases)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from tests.anti_snowflake.cases.attn.reference import make_gather_indices
from tests.anti_snowflake.cases.indexer.reference import (
    compute_main_lse_log2_fp32,
    ref_dense_kl_fp32,
    ref_sparse_kl_fp32,
)
from tests.anti_snowflake.harness import check_finite, run_case
from tests.bench.runner import SingleOpRunner, cosine_sim, min_cos_dict


@dataclass(frozen=True)
class KlSparseSpec:
    name: str
    T: int
    H_I: int
    D_I: int
    K_sp: int
    act: str = "relu"
    use_w: bool = True
    score_scale: float = 1.0


@dataclass(frozen=True)
class KlDenseSpec:
    name: str
    T: int
    H_I: int
    D_I: int
    H_q: int
    H_k: int
    D_k: int
    act: str = "relu"
    use_w: bool = True
    causal: bool = True
    window: int = 0
    softcap: float = 0.0
    score_scale: float = 1.0
    cu_list: tuple[int, ...] | None = None


def _build_kl_sparse_specs() -> list[KlSparseSpec]:
    return [
        KlSparseSpec("KL-Sp T=17 K4 D48 H8 relu", 17, 8, 48, 4, act="relu"),
        KlSparseSpec("KL-Sp T=63 K17 D64 H16 lin", 63, 16, 64, 17, act="linear", score_scale=0.25),
        KlSparseSpec("KL-Sp T=131 K32 D96 H32 abs", 131, 32, 96, 32, act="abs"),
        KlSparseSpec("KL-Sp T=131 K32 D128 no_w silu", 131, 16, 128, 32, act="silu", use_w=False),
        KlSparseSpec("KL-Sp T=256 K64 D256 H64 relu", 256, 64, 256, 64, act="relu"),
        KlSparseSpec("KL-Sp T=16384 K512 D128 H32", 16384, 32, 128, 512, act="relu"),
        KlSparseSpec("KL-Sp T=32768 K512 D64 H16", 32768, 16, 64, 512, act="relu"),
    ]


def _build_kl_dense_specs() -> list[KlDenseSpec]:
    rag_131 = (0, 1, 1, 18, 19, 73, 131, 131, 131)
    return [
        KlDenseSpec("KL-Dn T=17 D48/64 H8 relu", 17, 8, 48, 8, 2, 64, act="relu"),
        KlDenseSpec("KL-Dn T=63 D64/128 win16+cap", 63, 16, 64, 8, 2, 128, act="silu", window=16, softcap=30.0),
        KlDenseSpec("KL-Dn T=131 D96/128 no_w abs", 131, 16, 96, 8, 2, 128, act="abs", use_w=False),
        KlDenseSpec("KL-Dn T=131 D128 ragged 1tok", 131, 16, 128, 8, 2, 128, act="relu", cu_list=rag_131),
        KlDenseSpec("KL-Dn T=131 D128 noncausal", 131, 16, 128, 8, 4, 128, act="linear", causal=False, score_scale=0.5),
        KlDenseSpec("KL-Dn T=16384 D64/128 win256", 16384, 16, 64, 16, 4, 128, act="relu", window=256),
    ]


def _run_kl_sparse_case(spec: KlSparseSpec) -> tuple:
    q_i = torch.randn(spec.T, spec.H_I, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.25
    k_i = torch.randn(spec.T, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.25
    w_i = (torch.rand(spec.T, spec.H_I, device="cuda", dtype=torch.bfloat16) * 0.6 + 0.2) if spec.use_w else None
    idx = make_gather_indices(spec.T, 1, spec.K_sp, causal=True, idx_3d=False)
    valid = idx >= 0
    raw_pt = torch.rand(spec.T, spec.K_sp, device="cuda", dtype=torch.float32) * valid.float() + 1e-4 * valid.float()
    p_t = raw_pt / raw_pt.sum(dim=-1, keepdim=True).clamp(min=1e-6)

    w_arg = ", w: [T, H]" if spec.use_w else ""
    w_call = "w" if spec.use_w else "none"
    src = (
        f"model SfKLS<T={spec.T}, H={spec.H_I}, D={spec.D_I}, K={spec.K_sp}>:\n"
        f"    def forward(q: [T, H, D], k: [T, D]{w_arg}, idx: i32[T, K], pt: f32[T, K]) -> f32[]:\n"
        f'        return sparse_index_kl(q, k, {w_call}, idx, pt, act="{spec.act}", score_scale={spec.score_scale})\n'
    )
    r = SingleOpRunner(src)
    try:
        r.set_input("q", q_i)
        r.set_input("k", k_i)
        if w_i is not None:
            r.set_input("w", w_i)
        r.set_input("idx", idx)
        r.set_input("pt", p_t)
        r.init_default_bwd_seeds()
        r.run_fwdbwd()
        loss_mt = r.get_out(0).item()
        dq_mt = r.get_input_grad("q")
        dk_mt = r.get_input_grad("k")
        dw_mt = r.get_input_grad("w") if spec.use_w else None
        cg_ok = r.test_cudagraph() if spec.T <= 16384 else True
        sp = r.max_spills()
    finally:
        r.close()

    fin = math.isfinite(loss_mt) and check_finite(dq_mt, dk_mt, dw_mt)
    if spec.T <= 256:
        qr = q_i.float().requires_grad_(True)
        kr = k_i.float().requires_grad_(True)
        wr = w_i.float().requires_grad_(True) if w_i is not None else None
        loss_r = ref_sparse_kl_fp32(qr, kr, wr, idx, p_t, act=spec.act, score_scale=spec.score_scale)
        loss_r.backward()
        l_rel = abs(loss_mt - loss_r.item()) / max(abs(loss_r.item()), 1e-4)
        pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {"dq": (dq_mt, qr.grad), "dk": (dk_mt, kr.grad)}
        if wr is not None and dw_mt is not None and wr.grad is not None and wr.grad.norm().item() > 1e-6:
            pairs["dw"] = (dw_mt, wr.grad)
        c_min, worst = min_cos_dict(pairs)
        num_ok = (l_rel <= 0.03) and (c_min >= 0.990)
        detail = f"l_rel={l_rel:.4f} {worst}"
    else:
        # Sample 16 rows (including final rows) for exact FP32 dQ_I / dW_I parity + finite non-zero dK_I
        rows = torch.linspace(0, spec.T - 1, 16, device="cuda").long()
        qr_s = q_i[rows].float().detach().requires_grad_(True)
        wr_s = w_i[rows].float().detach().requires_grad_(True) if w_i is not None else None
        idx_s = idx[rows]
        pt_s = p_t[rows]
        loss_s = ref_sparse_kl_fp32(qr_s, k_i.float(), wr_s, idx_s, pt_s, act=spec.act, score_scale=spec.score_scale)
        # Scale by (len(rows)/T) to match 1/T normalization in full loss!
        (loss_s * (float(rows.numel()) / float(spec.T))).backward()
        pairs = {"dq_samp": (dq_mt[rows], qr_s.grad)}
        if wr_s is not None and dw_mt is not None and wr_s.grad is not None and wr_s.grad.norm().item() > 1e-6:
            pairs["dw_samp"] = (dw_mt[rows], wr_s.grad)
        c_min, worst = min_cos_dict(pairs)
        nz_dk = dk_mt.float().norm().item() > 0.0
        num_ok = nz_dk and (loss_mt > 0.0) and (c_min >= 0.990)
        detail = f"loss={loss_mt:.3f} dk_nz={nz_dk} {worst}"

    ok = fin and (sp == 0) and bool(cg_ok) and num_ok
    return c_min, sp, cg_ok, ok, f"[sp/{spec.act}] {detail}"


def _run_kl_dense_case(spec: KlDenseSpec) -> tuple:
    cu_list = list(spec.cu_list) if spec.cu_list is not None else None
    q_i = torch.randn(spec.T, spec.H_I, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.25
    k_i = torch.randn(spec.T, spec.D_I, device="cuda", dtype=torch.bfloat16) * 0.25
    w_i = (torch.rand(spec.T, spec.H_I, device="cuda", dtype=torch.bfloat16) * 0.6 + 0.2) if spec.use_w else None
    q_m = torch.randn(spec.T, spec.H_q, spec.D_k, device="cuda", dtype=torch.bfloat16) * 0.4
    k_m = torch.randn(spec.T, spec.H_k, spec.D_k, device="cuda", dtype=torch.bfloat16) * 0.4
    sm_scale = 1.0 / math.sqrt(spec.D_k)
    cu = torch.tensor(cu_list, device="cuda", dtype=torch.int32) if cu_list is not None else None

    if spec.T <= 256:
        lse_m = compute_main_lse_log2_fp32(
            q_m, k_m, causal=spec.causal, window=spec.window, sm_scale=sm_scale, softcap=spec.softcap, cu_list=cu_list,
        )
    else:
        # Fast GPU chunked LSE for large T (windowed causal)
        lse_m = torch.zeros(spec.T, spec.H_q, device="cuda", dtype=torch.float32)
        rep = spec.H_q // spec.H_k
        w_sz = spec.window if spec.window > 0 else spec.T
        for q0 in range(0, spec.T, 256):
            q1 = min(spec.T, q0 + 256)
            k0 = max(0, q0 - w_sz + 1)
            k1 = q1
            qm_c = q_m[q0:q1].float()
            km_c = k_m[k0:k1].float().repeat_interleave(rep, dim=1)
            scores = torch.einsum("qhd,khd->qhk", qm_c, km_c) * sm_scale
            q_pos = torch.arange(q0, q1, device="cuda")[:, None]
            k_pos = torch.arange(k0, k1, device="cuda")[None, :]
            mask = (k_pos > q_pos) | (k_pos < q_pos - w_sz + 1)
            scores = scores.masked_fill(mask[:, None, :], -1e30)
            lse_m[q0:q1] = torch.logsumexp(scores, dim=-1) * (1.0 / math.log(2.0))

    w_arg = ", w: [T, Hi]" if spec.use_w else ""
    w_call = "w" if spec.use_w else "none"
    cu_arg = f", cu: i32[{len(cu_list)}]" if cu_list is not None else ""
    kw = [
        "q_main=qm",
        "k_main=km",
        f'act="{spec.act}"',
        f"causal={'true' if spec.causal else 'false'}",
        f"score_scale={spec.score_scale}",
    ]
    if spec.window > 0:
        kw.append(f"window={spec.window}")
    if spec.softcap > 0.0:
        kw.append(f"softcap={spec.softcap}")
    if cu_list is not None:
        kw.append("cu_seqlens=cu")

    src = (
        f"model SfKLD<T={spec.T}, Hi={spec.H_I}, Di={spec.D_I}, Hq={spec.H_q}, Hk={spec.H_k}, Dk={spec.D_k}>:\n"
        f"    def forward(q: [T, Hi, Di], k: [T, Di]{w_arg}, lse: f32[T, Hq], "
        f"qm: [T, Hq, Dk], km: [T, Hk, Dk]{cu_arg}) -> f32[]:\n"
        f"        return sparse_index_kl(q, k, {w_call}, lse, {', '.join(kw)})\n"
    )
    r = SingleOpRunner(src)
    try:
        r.set_input("q", q_i)
        r.set_input("k", k_i)
        if w_i is not None:
            r.set_input("w", w_i)
        r.set_input("lse", lse_m)
        r.set_input("qm", q_m)
        r.set_input("km", k_m)
        if cu is not None:
            r.set_input("cu", cu)
        r.init_default_bwd_seeds()
        r.run_fwdbwd()
        loss_mt = r.get_out(0).item()
        dq_mt = r.get_input_grad("q")
        dk_mt = r.get_input_grad("k")
        dw_mt = r.get_input_grad("w") if spec.use_w else None
        cg_ok = r.test_cudagraph() if spec.T <= 4096 else True
        sp = r.max_spills()
    finally:
        r.close()

    fin = math.isfinite(loss_mt) and check_finite(dq_mt, dk_mt, dw_mt)
    if spec.T <= 256:
        qr = q_i.float().requires_grad_(True)
        kr = k_i.float().requires_grad_(True)
        wr = w_i.float().requires_grad_(True) if w_i is not None else None
        loss_r = ref_dense_kl_fp32(
            qr, kr, wr, q_m, k_m, lse_m,
            act=spec.act, causal=spec.causal, window=spec.window,
            sm_scale=sm_scale, softcap=spec.softcap, score_scale=spec.score_scale, cu_list=cu_list,
        )
        loss_r.backward()
        l_rel = abs(loss_mt - loss_r.item()) / max(abs(loss_r.item()), 1e-4)
        pairs: dict[str, tuple[torch.Tensor, torch.Tensor]] = {"dq": (dq_mt, qr.grad), "dk": (dk_mt, kr.grad)}
        if wr is not None and dw_mt is not None and wr.grad is not None and wr.grad.norm().item() > 1e-6:
            pairs["dw"] = (dw_mt, wr.grad)
        c_min, worst = min_cos_dict(pairs)
        num_ok = (l_rel <= 0.03) and (c_min >= 0.990)
        detail = f"l_rel={l_rel:.4f} {worst}"
    else:
        # Exact FP32 gradient check on final 16 rows (windowed causal) + non-zero dK_I & loss
        seg_e = spec.T
        seg_s = max(0, seg_e - (spec.window + 16))
        qr_s = q_i[seg_s:seg_e].float().detach().requires_grad_(True)
        kr_s = k_i[seg_s:seg_e].float().detach().requires_grad_(True)
        wr_s = w_i[seg_s:seg_e].float().detach().requires_grad_(True) if w_i is not None else None
        loss_s = ref_dense_kl_fp32(
            qr_s, kr_s, wr_s, q_m[seg_s:seg_e], k_m[seg_s:seg_e], lse_m[seg_s:seg_e],
            act=spec.act, causal=spec.causal, window=spec.window,
            sm_scale=sm_scale, softcap=spec.softcap, score_scale=spec.score_scale, cu_list=None,
        )
        (loss_s * (float(seg_e - seg_s) / float(spec.T))).backward()
        c_dq = cosine_sim(dq_mt[-16:], qr_s.grad[-16:])
        c_dw = cosine_sim(dw_mt[-16:], wr_s.grad[-16:]) if (wr_s is not None and dw_mt is not None) else 1.0
        c_min = min(c_dq, c_dw)
        nz_dk = dk_mt.float().norm().item() > 0.0
        num_ok = nz_dk and (loss_mt > 0.0) and (c_min >= 0.990)
        detail = f"loss={loss_mt:.3f} dk_nz={nz_dk} dq_tail={c_dq:.5f} dw_tail={c_dw:.5f}"

    ok = fin and (sp == 0) and bool(cg_ok) and num_ok
    return c_min, sp, cg_ok, ok, f"[dn/{spec.act}] {detail}"


def stress_sparse_index_kl() -> None:
    sp_specs = _build_kl_sparse_specs()
    dn_specs = _build_kl_dense_specs()
    print(f"\n=== [ANTI-SNOWFLAKE 6B] Sparse Indexer KL Stress ({len(sp_specs)} sparse + {len(dn_specs)} dense warmup) ===")
    torch.manual_seed(602)
    for spec in sp_specs:
        shape = f"T={spec.T},H={spec.H_I},D={spec.D_I},K={spec.K_sp}"
        run_case("indexer", spec.name, shape, lambda s=spec: _run_kl_sparse_case(s))
    for spec in dn_specs:
        shape = f"T={spec.T},Hi={spec.H_I},Di={spec.D_I}/{spec.D_k}"
        run_case("indexer", spec.name, shape, lambda s=spec: _run_kl_dense_case(s))
