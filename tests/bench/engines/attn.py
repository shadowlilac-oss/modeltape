"""ENGINE 5: Flex-Attention & Gather-Sparse Attention benchmark vs sm121_nvfp4_flex_attention.py."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from tests.bench.runner import (
    SPEED_TOLERANCE_RATIO,
    BenchRow,
    SingleOpRunner,
    bench_torch_ms,
    cleanup_gpu,
    load_godfile,
    min_cos_dict,
    record_row,
)


def ref_attn_fp32(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *,
    causal: bool = True, window: int = 0, softcap: float = 0.0,
    sink: torch.Tensor | None = None, indices: torch.Tensor | None = None,
) -> torch.Tensor:
    T, H_q, D_k = q.shape
    _, H_k, _ = v.shape
    scale = 1.0 / math.sqrt(D_k)
    rep = H_q // H_k
    kf = k.float().repeat_interleave(rep, dim=1)
    vf = v.float().repeat_interleave(rep, dim=1)
    qf = q.float()
    if indices is not None:
        K_sp = indices.shape[-1]
        valid = (indices >= 0) & (indices < T)
        safe_idx = indices.clamp(0, T - 1).long()
        ks = kf[safe_idx]
        vs = vf[safe_idx]
        scores = torch.einsum("thd,tkhd->htk", qf, ks) * scale
        if softcap > 0.0:
            scores = softcap * torch.tanh(scores / softcap)
        if causal:
            q_pos = torch.arange(T, device=q.device)[:, None]
            valid = valid & (indices <= q_pos)
        scores = scores.masked_fill(~valid[None, :, :], float("-inf"))
        if sink is not None:
            s_col = sink.float()[:, None, None].expand(H_q, T, 1)
            probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :K_sp]
        else:
            probs = F.softmax(scores, dim=-1)
        probs = torch.nan_to_num(probs, 0.0)
        return torch.einsum("htk,tkhd->thd", probs, vs)

    scores = torch.einsum("thd,shd->hts", qf, kf) * scale
    if softcap > 0.0:
        scores = softcap * torch.tanh(scores / softcap)
    q_idx = torch.arange(T, device=q.device)[:, None]
    k_idx = torch.arange(T, device=q.device)[None, :]
    mask = torch.zeros((T, T), dtype=torch.bool, device=q.device)
    if causal:
        mask = mask | (k_idx > q_idx)
    if window > 0:
        mask = mask | ((q_idx - k_idx) >= window)
    scores = scores.masked_fill(mask[None, :, :], float("-inf"))
    if sink is not None:
        s_col = sink.float()[:, None, None].expand(H_q, T, 1)
        probs = F.softmax(torch.cat([scores, s_col], dim=-1), dim=-1)[..., :T]
    else:
        probs = F.softmax(scores, dim=-1)
    return torch.einsum("hts,shd->thd", probs, vf)


def _bench_dense_flex_case(
    god: Any, cname: str, T: int, Hq: int, Hk: int, Dk: int, Dv: int,
    win: int, cap: float, use_sink: bool, it_f: int, it_fb: int,
) -> None:
    Tp = 512
    qp = torch.randn(Tp, Hq, Dk, device="cuda", dtype=torch.bfloat16) * 0.5
    kp = torch.randn(Tp, Hk, Dk, device="cuda", dtype=torch.bfloat16) * 0.5
    vp = torch.randn(Tp, Hk, Dv, device="cuda", dtype=torch.bfloat16) * 0.5
    dop = torch.randn(Tp, Hq, Dv, device="cuda", dtype=torch.bfloat16)
    sinkp = (torch.randn(Hq, device="cuda", dtype=torch.bfloat16) * 0.3) if use_sink else None

    attrs_l = ["causal=true"]
    if win > 0:
        attrs_l.append(f"window={win}")
    if cap > 0:
        attrs_l.append(f"softcap={cap}")
    if use_sink:
        attrs_l.append("sink=w_sink")
    attr_str = ", ".join(attrs_l)
    sink_param = '    param w_sink: [Hq] init="zeros"\n' if use_sink else ""

    def _make_src(seq_len: int) -> str:
        return f"""
model BenchAttn<T={seq_len}, Hq={Hq}, Hk={Hk}, Dk={Dk}, Dv={Dv}>:
{sink_param}    def forward(q: [T, Hq, Dk], k: [T, Hk, Dk], v: [T, Hk, Dv]) -> [T, Hq, Dv]:
        return attn(q, k, v, {attr_str})
"""

    rp = SingleOpRunner(_make_src(Tp))
    rp.set_input("q", qp)
    rp.set_input("k", kp)
    rp.set_input("v", vp)
    if use_sink and sinkp is not None:
        rp.set_param("w_sink", sinkp)
    rp.set_grad_out(dop, 0)
    rp.run_fwdbwd()
    op_mt = rp.get_out(0)
    dqp_mt, dkp_mt, dvp_mt = rp.get_input_grad("q"), rp.get_input_grad("k"), rp.get_input_grad("v")
    dsp_mt = rp.get_param_grad("w_sink") if use_sink else None
    rp.close()

    qr, kr, vr = qp.float().requires_grad_(True), kp.float().requires_grad_(True), vp.float().requires_grad_(True)
    sr = sinkp.float().requires_grad_(True) if (use_sink and sinkp is not None) else None
    or_ = ref_attn_fp32(qr, kr, vr, causal=True, window=win, softcap=cap, sink=sr)
    or_.backward(dop.float())
    pairs = {"o": (op_mt, or_), "dq": (dqp_mt, qr.grad), "dk": (dkp_mt, kr.grad), "dv": (dvp_mt, vr.grad)}
    if use_sink and dsp_mt is not None and sr is not None:
        pairs["dsink"] = (dsp_mt, sr.grad)
    c_min, worst = min_cos_dict(pairs)
    o_cos = min_cos_dict({"o": (op_mt, or_)})[0]
    del qp, kp, vp, dop, sinkp, qr, kr, vr, sr, or_, op_mt, dqp_mt, dkp_mt, dvp_mt, dsp_mt
    cleanup_gpu()

    q = torch.randn(T, Hq, Dk, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(T, Hk, Dk, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(T, Hk, Dv, device="cuda", dtype=torch.bfloat16) * 0.5
    do = torch.randn(T, Hq, Dv, device="cuda", dtype=torch.bfloat16)
    sink_t = (torch.randn(Hq, device="cuda", dtype=torch.bfloat16) * 0.3) if use_sink else None

    r = SingleOpRunner(_make_src(T))
    r.set_input("q", q)
    r.set_input("k", k)
    r.set_input("v", v)
    if use_sink and sink_t is not None:
        r.set_param("w_sink", sink_t)
    r.set_grad_out(do, 0)
    cg_ok = r.test_cudagraph()
    mt_f = r.time_fwd_ms(3, it_f)
    mt_fb = r.time_fwdbwd_ms(2, it_fb)
    sp = r.max_spills()
    r.close()
    cleanup_gpu()

    mm = god.FlexMaskMode.SLIDING_WINDOW if win > 0 else god.FlexMaskMode.CAUSAL
    tail = 64 if Dk == 192 else 0
    bq, bk = god.default_tile_sizes(Dk, Dv, sparse_pv=False, high_prec_qk_tail=tail)
    plan = god.build_flex_block_mask(
        [0, T], [0, T], Hq, Hk, Dk, mask_mode=mm,
        window_left=(win if win > 0 else -1), window_right=(0 if win > 0 else -1),
        bq=bq, bk=bk, device=torch.device("cuda"), d_v=Dv,
    )
    sink_f32 = sink_t.float().contiguous() if (use_sink and sink_t is not None) else None

    def _god_attn_f():
        # Training forward (for_training=True) — apples-to-apples with SingleOpRunner(enable_autodiff=True)!
        with torch.no_grad():
            pk = god.prepare_ragged_nvfp4_tensors(
                q, k, v, plan, precision_mode=god.AttnPrecisionMode.NVFP4_DENSE,
                for_training=True, high_prec_qk_tail=tail,
            )
            god.sm121_flex_attention_fwd_compiled(
                pk, plan, precision_mode=god.AttnPrecisionMode.NVFP4_DENSE,
                attn_qat_o_prime=False, use_clc=True, sink=sink_f32, logit_softcap=cap,
            )

    def _god_attn_fb():
        qg, kg, vg = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
        sg = sink_f32.detach().requires_grad_(True) if (use_sink and sink_f32 is not None) else None
        oa = god.Sm121Nvfp4FlexAttentionFn.apply(
            qg, kg, vg, plan, god.AttnPrecisionMode.NVFP4_DENSE, False, True, True, False, sg, cap, tail, False,
        )
        oa.backward(do)

    god_f = bench_torch_ms(_god_attn_f, 2, it_f)
    god_fb = bench_torch_ms(_god_attn_fb, 2, it_fb)

    if win > 0:
        w_eff = min(win - 1, T - 1)
        act_e = (w_eff + 1) * T - (w_eff * (w_eff + 1)) // 2
    else:
        act_e = (T * (T + 1)) // 2
    f_fl = 2.0 * (Dk + Dv) * Hq * act_e
    fb_fl = (2.0 * (Dk + Dv) + 6.0 * Dk + 4.0 * Dv) * Hq * act_e
    # Untouched godfile NVFP4_DENSE floor vs FP32 ref measured on GB10: o=0.9949-0.9952, dq/dk=0.9768-0.9792.
    ok_f = (sp == 0) and (o_cos >= 0.990) and (c_min >= 0.970) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
    ok_fb = (sp == 0) and (o_cos >= 0.990) and (c_min >= 0.970) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
    record_row(BenchRow("attn", cname, f"T={T},{Hq}/{Hk},{Dk}/{Dv}", "fwd", mt_f, god_f, mt_f / god_f, f"{f_fl/(mt_f*1e9):5.1f}TF", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
    record_row(BenchRow("attn", cname, f"T={T},{Hq}/{Hk},{Dk}/{Dv}", "f+b", mt_fb, god_fb, mt_fb / god_fb, f"{fb_fl/(mt_fb*1e9):5.1f}TF", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
    del q, k, v, do, sink_t, sink_f32, plan
    cleanup_gpu()


def _bench_gather_sparse(god: Any, T: int, it_f: int, it_fb: int) -> None:
    Hq, Hk, D, K_sp = 32, 8, 128, 512
    Tp, K_sp_p = 512, 64
    qp = torch.randn(Tp, Hq, D, device="cuda", dtype=torch.bfloat16) * 0.5
    kp = torch.randn(Tp, Hk, D, device="cuda", dtype=torch.bfloat16) * 0.5
    vp = torch.randn(Tp, Hk, D, device="cuda", dtype=torch.bfloat16) * 0.5
    dop = torch.randn(Tp, Hq, D, device="cuda", dtype=torch.bfloat16)
    qpos_p = torch.arange(Tp, device="cuda", dtype=torch.int32)[:, None]
    ks_p = torch.arange(K_sp_p, device="cuda", dtype=torch.int32)[None, :]
    idx_p = torch.where(ks_p <= qpos_p, (qpos_p - ks_p).clamp(min=0), torch.full_like(qpos_p.expand(Tp, K_sp_p), -1)).contiguous()

    src_sp_p = f"""
model BenchAttnSpP<T={Tp}, Hq={Hq}, Hk={Hk}, D={D}, K={K_sp_p}>:
    def forward(q: [T, Hq, D], k: [T, Hk, D], v: [T, Hk, D], idx: i32[T, K]) -> [T, Hq, D]:
        return attn(q, k, v, causal=true, indices=idx)
"""
    rp = SingleOpRunner(src_sp_p)
    rp.set_input("q", qp)
    rp.set_input("k", kp)
    rp.set_input("v", vp)
    rp.set_input("idx", idx_p)
    rp.set_grad_out(dop, 0)
    rp.run_fwdbwd()
    op_mt = rp.get_out(0)
    dqp_mt, dkp_mt, dvp_mt = rp.get_input_grad("q"), rp.get_input_grad("k"), rp.get_input_grad("v")
    rp.close()

    qr, kr, vr = qp.float().requires_grad_(True), kp.float().requires_grad_(True), vp.float().requires_grad_(True)
    or_ = ref_attn_fp32(qr, kr, vr, causal=True, indices=idx_p)
    or_.backward(dop.float())
    c_min, worst = min_cos_dict({"o": (op_mt, or_), "dq": (dqp_mt, qr.grad), "dk": (dkp_mt, kr.grad), "dv": (dvp_mt, vr.grad)})
    o_cos = min_cos_dict({"o": (op_mt, or_)})[0]
    del qp, kp, vp, dop, idx_p, qr, kr, vr, or_, op_mt, dqp_mt, dkp_mt, dvp_mt
    cleanup_gpu()

    q = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16) * 0.5
    k = torch.randn(T, Hk, D, device="cuda", dtype=torch.bfloat16) * 0.5
    v = torch.randn(T, Hk, D, device="cuda", dtype=torch.bfloat16) * 0.5
    do = torch.randn(T, Hq, D, device="cuda", dtype=torch.bfloat16)
    qpos = torch.arange(T, device="cuda", dtype=torch.int32)[:, None]
    ks = torch.arange(K_sp, device="cuda", dtype=torch.int32)[None, :]
    idx = torch.where(ks <= qpos, (qpos - ks).clamp(min=0), torch.full_like(qpos.expand(T, K_sp), -1)).contiguous()

    src_sp = f"""
model BenchAttnSp<T={T}, Hq={Hq}, Hk={Hk}, D={D}, K={K_sp}>:
    def forward(q: [T, Hq, D], k: [T, Hk, D], v: [T, Hk, D], idx: i32[T, K]) -> [T, Hq, D]:
        return attn(q, k, v, causal=true, indices=idx)
"""
    r = SingleOpRunner(src_sp)
    r.set_input("q", q)
    r.set_input("k", k)
    r.set_input("v", v)
    r.set_input("idx", idx)
    r.set_grad_out(do, 0)
    cg_ok = r.test_cudagraph()
    mt_f = r.time_fwd_ms(3, it_f)
    mt_fb = r.time_fwdbwd_ms(2, it_fb)
    sp = r.max_spills()
    r.close()
    cleanup_gpu()

    idx_3d = idx.unsqueeze(1).expand(T, Hk, K_sp).contiguous()

    def _god_gs_f():
        with torch.no_grad():
            fkv = god.prepare_flat_gather_kv(k, v)
            god.sm121_gather_sparse_attention_fwd_compiled(q, fkv, idx_3d)

    def _god_gs_fb():
        qg, kg, vg = q.detach().requires_grad_(True), k.detach().requires_grad_(True), v.detach().requires_grad_(True)
        oa = god.Sm121GatherSparseAttentionFn.apply(qg, kg, vg, idx_3d, 0, False, None, 0.0, False, True, None)
        oa.backward(do)

    god_f = bench_torch_ms(_god_gs_f, 2, it_f)
    god_fb = bench_torch_ms(_god_gs_fb, 2, it_fb)
    # Untouched godfile NVFP4_DENSE floor vs FP32 ref measured on GB10: o=0.9949-0.9952, dq/dk=0.9768-0.9792.
    ok_f = (sp == 0) and (o_cos >= 0.990) and (c_min >= 0.970) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
    ok_fb = (sp == 0) and (o_cos >= 0.990) and (c_min >= 0.970) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
    record_row(BenchRow("attn", "Gather-Sparse Top-512", f"T={T},{Hq}/{Hk},{D},K={K_sp}", "fwd", mt_f, god_f, mt_f / god_f, "", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
    record_row(BenchRow("attn", "Gather-Sparse Top-512", f"T={T},{Hq}/{Hk},{D},K={K_sp}", "f+b", mt_fb, god_fb, mt_fb / god_fb, "", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
    del q, k, v, do, idx, idx_3d
    cleanup_gpu()


def bench_attn(godfiles_dir: Path, quick: bool = False) -> None:
    print("\n=== [ENGINE 5] Flex-Attention (vs sm121_nvfp4_flex_attention.py & PyTorch SDPA) ===")
    god = load_godfile("sm121_nvfp4_flex_attention", godfiles_dir)
    torch.manual_seed(51)
    T = 4096
    it_f = 4 if quick else 8
    it_fb = 3 if quick else 6

    cases = [
        ("GQA Causal D=128",          32, 8,  128, 128, 0,   0.0,  False),
        ("MLA Asym 192/128 Causal",   32, 32, 192, 128, 0,   0.0,  False),
        ("SWA512 + Softcap50 + Sink", 32, 8,  128, 128, 512, 50.0, True),
    ]
    for cname, Hq, Hk, Dk, Dv, win, cap, use_sink in cases:
        try:
            _bench_dense_flex_case(god, cname, T, Hq, Hk, Dk, Dv, win, cap, use_sink, it_f, it_fb)
        except Exception as exc:
            record_row(BenchRow("attn", cname, f"T={T},{Hq}/{Hk},{Dk}/{Dv}", "f+b", status="FAIL", note=str(exc)[:140]))

    try:
        _bench_gather_sparse(god, T, it_f, it_fb)
    except Exception as exc:
        record_row(BenchRow("attn", "Gather-Sparse Top-512", f"T={T},32/8,128,K=512", "f+b", status="FAIL", note=str(exc)[:140]))
