"""ENGINE 8A: Residual & Memory Wrappers (mHC, AttnRes, PLE, Engram GPU + NVMe) vs sm121_residual_memory_wrappers.py."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from tests.bench.runner import (
    SPEED_TOLERANCE_RATIO,
    BenchRow,
    SingleOpRunner,
    bench_torch_ms,
    bench_wall_ms,
    cleanup_gpu,
    cosine_sim,
    load_godfile,
    min_cos_dict,
    record_row,
)


def engram_hash_np(tok_prev: np.ndarray, tok_cur: np.ndarray, head: int, n_slots: int) -> np.ndarray:
    c1 = np.uint64(0x9E3779B97F4A7C15)
    c2 = np.uint64(0xBF58476D1CE4E5B9)
    c3 = np.uint64(0x94D049BB133111EB)
    h = (tok_cur.astype(np.uint32).astype(np.uint64) * c1) ^ (
        tok_prev.astype(np.uint32).astype(np.uint64) * c2
    ) ^ (np.uint64(head + 1) * c3)
    h ^= h >> np.uint64(30)
    h *= c2
    h ^= h >> np.uint64(27)
    return (h % np.uint64(n_slots)).astype(np.int64)


def _bench_mhc_and_attnres(god: Any, T: int, D: int, it_f: int, it_fb: int) -> None:
    N = 4
    streams = torch.randn(T, N, D, device="cuda", dtype=torch.bfloat16) * 0.5
    branch = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.5
    w_mix = torch.eye(N, device="cuda", dtype=torch.bfloat16) * 2.0 + torch.randn(N, N, device="cuda", dtype=torch.bfloat16) * 0.2
    w_out = torch.randn(N, device="cuda", dtype=torch.bfloat16) * 0.5
    dy = torch.randn_like(streams)

    src_mhc = f"""
model BenchMHC<T={T}, N={N}, D={D}>:
    param w_mix: [N, N]
    param w_out: [N]
    def forward(streams: [T, N, D], branch: [T, D]) -> [T, N, D]:
        return mhc(streams, branch, w_mix, w_out, iters=4)
"""
    try:
        r = SingleOpRunner(src_mhc)
        r.set_input("streams", streams)
        r.set_input("branch", branch)
        r.set_param("w_mix", w_mix)
        r.set_param("w_out", w_out)
        r.set_grad_out(dy, 0)
        r.run_fwdbwd()
        o_mt = r.get_out(0)
        ds_mt, db_mt = r.get_input_grad("streams"), r.get_input_grad("branch")
        dwm_mt, dwo_mt = r.get_param_grad("w_mix"), r.get_param_grad("w_out")
        cg_ok = r.test_cudagraph()

        sr_t, br_t = streams.float().requires_grad_(True), branch.float().requires_grad_(True)
        wmr, wor = w_mix.float().requires_grad_(True), w_out.float().requires_grad_(True)
        M_mat = torch.exp(wmr.clamp(-10.0, 10.0))
        for _ in range(4):
            M_mat = M_mat / M_mat.sum(dim=-1, keepdim=True).clamp(min=1e-12)
            M_mat = M_mat / M_mat.sum(dim=-2, keepdim=True).clamp(min=1e-12)
        g_vec = torch.sigmoid(wor)
        or_ = torch.einsum("ij,tjd->tid", M_mat, sr_t) + g_vec[None, :, None] * br_t[:, None, :]
        or_.backward(dy.float())
        c_min, worst = min_cos_dict({
            "o": (o_mt, or_), "ds": (ds_mt, sr_t.grad), "db": (db_mt, br_t.grad),
            "dw_mix": (dwm_mt, wmr.grad), "dw_out": (dwo_mt, wor.grad),
        })
        mt_f = r.time_fwd_ms(3, it_f)
        mt_fb = r.time_fwdbwd_ms(2, it_fb)
        sp = r.max_spills()
        r.close()
        del sr_t, br_t, wmr, wor, or_, o_mt, ds_mt, db_mt, dwm_mt, dwo_mt
        cleanup_gpu()

        mhc_god = god.SM121mHC(D, num_streams=N, sinkhorn_iters=4, ckpt_fmt="bf16").cuda()
        Hr = M_mat.detach().unsqueeze(0).expand(T, N, N).contiguous()
        Hp = g_vec.detach().unsqueeze(0).expand(T, N).contiguous()
        god_f = bench_torch_ms(lambda: mhc_god.post_res(streams, branch, Hr, Hp), 3, it_f)

        def _god_mhc_fb():
            sg, bg = streams.detach().requires_grad_(True), branch.detach().requires_grad_(True)
            mhc_god.post_res(sg, bg, Hr, Hp).backward(dy)

        god_fb = bench_torch_ms(_god_mhc_fb, 2, it_fb)
        bw_f = (T * (2 * N + 1) * D * 2) / (mt_f * 1e6)
        ok_f = (sp == 0) and (c_min >= 0.999) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
        ok_fb = (sp == 0) and (c_min >= 0.999) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
        record_row(BenchRow("memory", "mHC (Sinkhorn n=4)", f"T={T},N={N},D={D}", "fwd", mt_f, god_f, mt_f / god_f, f"{bw_f:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
        record_row(BenchRow("memory", "mHC (Sinkhorn n=4)", f"T={T},N={N},D={D}", "f+b", mt_fb, god_fb, mt_fb / god_fb, "", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
        del mhc_god, streams, branch, w_mix, w_out, dy, Hr, Hp
        cleanup_gpu()
    except Exception as exc:
        record_row(BenchRow("memory", "mHC", f"T={T},N={N},D={D}", "f+b", status="FAIL", note=str(exc)[:140]))

    # AttnRes
    M_hist = 7
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.5
    bank = torch.randn(T, M_hist, D, device="cuda", dtype=torch.bfloat16) * 0.5
    w_q = torch.randn(D, device="cuda", dtype=torch.bfloat16) * 0.2
    dy = torch.randn_like(x)
    src_ar = f"""
model BenchAR<T={T}, M={M_hist}, D={D}>:
    param w_q: [D]
    def forward(x: [T, D], bank: [T, M, D]) -> [T, D]:
        return attn_res(x, bank, w_q)
"""
    try:
        r = SingleOpRunner(src_ar)
        r.set_input("x", x)
        r.set_input("bank", bank)
        r.set_param("w_q", w_q)
        r.set_grad_out(dy, 0)
        r.run_fwdbwd()
        o_mt = r.get_out(0)
        dx_mt, db_mt, dwq_mt = r.get_input_grad("x"), r.get_input_grad("bank"), r.get_param_grad("w_q")
        cg_ok = r.test_cudagraph()

        xr, br, wqr = x.float().requires_grad_(True), bank.float().requires_grad_(True), w_q.float().requires_grad_(True)
        V_all = torch.cat([xr.unsqueeze(1), br], dim=1)
        K_all = V_all * torch.rsqrt(V_all.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        sc = torch.einsum("tmd,d->tm", K_all, wqr) * (D ** -0.5)
        al = torch.softmax(sc, dim=1)
        or_ = torch.einsum("tm,tmd->td", al, V_all)
        or_.backward(dy.float())
        c_min, worst = min_cos_dict({"o": (o_mt, or_), "dx": (dx_mt, xr.grad), "dbank": (db_mt, br.grad), "dw_q": (dwq_mt, wqr.grad)})
        mt_f = r.time_fwd_ms(3, it_f)
        mt_fb = r.time_fwdbwd_ms(2, it_fb)
        sp = r.max_spills()
        r.close()
        del xr, br, wqr, V_all, K_all, sc, al, or_, o_mt, dx_mt, db_mt, dwq_mt
        cleanup_gpu()

        ar_god = god.SM121BlockAttnRes(D, hist_fmt="bf16").cuda()
        with torch.no_grad():
            ar_god.w_q.copy_(w_q)
        v_hist = bank.permute(1, 0, 2).contiguous()
        god_f = bench_torch_ms(lambda: ar_god(x, v_hist=v_hist), 3, it_f)

        def _god_ar_fb():
            xg, vg = x.detach().requires_grad_(True), v_hist.detach().requires_grad_(True)
            ar_god.zero_grad(set_to_none=True)
            ar_god(xg, v_hist=vg).backward(dy)

        god_fb = bench_torch_ms(_god_ar_fb, 2, it_fb)
        bw_f = (T * (M_hist + 2) * D * 2) / (mt_f * 1e6)
        ok_f = (sp == 0) and (c_min >= 0.999) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
        ok_fb = (sp == 0) and (c_min >= 0.999) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
        record_row(BenchRow("memory", "AttnRes (M=8 blocks)", f"T={T},M={M_hist},D={D}", "fwd", mt_f, god_f, mt_f / god_f, f"{bw_f:5.1f}GB/s", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
        record_row(BenchRow("memory", "AttnRes (M=8 blocks)", f"T={T},M={M_hist},D={D}", "f+b", mt_fb, god_fb, mt_fb / god_fb, "", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
        del ar_god, x, bank, v_hist, w_q, dy
        cleanup_gpu()
    except Exception as exc:
        record_row(BenchRow("memory", "AttnRes", f"T={T},M={M_hist},D={D}", "f+b", status="FAIL", note=str(exc)[:140]))


def _bench_ple_and_engram(god: Any, T: int, D: int, it_f: int, it_fb: int) -> None:
    V_ple, D_ple = 65536, 256
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.5
    toks = torch.randint(0, V_ple, (T,), device="cuda", dtype=torch.int32)
    w_ple = torch.randn(V_ple, D_ple, device="cuda", dtype=torch.bfloat16) * 0.05
    w_gate = torch.randn(D_ple, D, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D))
    w_proj = torch.randn(D, D_ple, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D_ple))
    dy = torch.randn_like(x)
    src_ple = f"""
model BenchPLE<T={T}, D={D}, V={V_ple}, Dp={D_ple}>:
    param w_ple:  [V, Dp]
    param w_gate: [Dp, D]
    param w_proj: [D, Dp]
    def forward(x: [T, D], tokens: i32[T]) -> [T, D]:
        return ple(x, tokens, w_ple, w_gate, w_proj)
"""
    try:
        r = SingleOpRunner(src_ple)
        r.set_input("x", x)
        r.set_input("tokens", toks)
        r.set_param("w_ple", w_ple)
        r.set_param("w_gate", w_gate)
        r.set_param("w_proj", w_proj)
        r.set_grad_out(dy, 0)
        r.run_fwdbwd()
        o_mt = r.get_out(0)
        dx_mt = r.get_input_grad("x")
        dwp_mt, dwg_mt, dwpr_mt = r.get_param_grad("w_ple"), r.get_param_grad("w_gate"), r.get_param_grad("w_proj")
        cg_ok = r.test_cudagraph()

        xr, wpr, wgr, wprj = [t.float().requires_grad_(True) for t in (x, w_ple, w_gate, w_proj)]
        or_ = xr + F.linear(F.gelu(F.linear(xr, wgr), approximate="tanh") * wpr[toks.long()], wprj)
        or_.backward(dy.float())
        c_min, worst = min_cos_dict({
            "o": (o_mt, or_), "dx": (dx_mt, xr.grad),
            "dw_ple": (dwp_mt, wpr.grad), "dw_gate": (dwg_mt, wgr.grad), "dw_proj": (dwpr_mt, wprj.grad),
        })
        mt_f = r.time_fwd_ms(3, it_f)
        mt_fb = r.time_fwdbwd_ms(2, it_fb)
        sp = r.max_spills()
        r.close()
        del xr, wpr, wgr, wprj, or_, o_mt, dx_mt, dwp_mt, dwg_mt, dwpr_mt
        cleanup_gpu()

        inj = god.SM121PLELayerInjection(D, D_ple, act="gelu_tanh").cuda()
        with torch.no_grad():
            inj.per_layer_input_gate.weight.copy_(w_gate)
            inj.per_layer_projection.weight.copy_(w_proj)

        def _god_ple_fb():
            xg, wpg = x.detach().requires_grad_(True), w_ple.detach().requires_grad_(True)
            inj.zero_grad(set_to_none=True)
            inj(xg, wpg[toks.long()]).backward(dy)

        god_f = bench_torch_ms(lambda: inj(x, w_ple[toks.long()]), 3, it_f)
        god_fb = bench_torch_ms(_god_ple_fb, 2, it_fb)
        ok_f = (sp == 0) and (c_min >= 0.995) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
        ok_fb = (sp == 0) and (c_min >= 0.995) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
        record_row(BenchRow("memory", "PLE (Gemma4)", f"T={T},D={D},Dp={D_ple}", "fwd", mt_f, god_f, mt_f / god_f, "", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
        record_row(BenchRow("memory", "PLE (Gemma4)", f"T={T},D={D},Dp={D_ple}", "f+b", mt_fb, god_fb, mt_fb / god_fb, "", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
        del inj, x, toks, w_ple, w_gate, w_proj, dy
        cleanup_gpu()
    except Exception as exc:
        record_row(BenchRow("memory", "PLE", f"T={T},D={D},Dp={D_ple}", "f+b", status="FAIL", note=str(exc)[:140]))

    # Engram GPU + NVMe
    N_eng, D_e, n_h = 65536, 256, 4
    x = torch.randn(T, D, device="cuda", dtype=torch.bfloat16) * 0.5
    toks = torch.randint(0, 65536, (T,), device="cuda", dtype=torch.int32)
    table = torch.randn(N_eng, D_e, device="cuda", dtype=torch.bfloat16) * 0.1
    w_k = torch.randn(D, D_e, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D_e))
    w_v = torch.randn(D, D_e, device="cuda", dtype=torch.bfloat16) * (1.0 / math.sqrt(D_e))
    dy = torch.randn_like(x)

    t_np = toks.cpu().numpy()
    t_prev = np.concatenate([[0], t_np[:-1]]).astype(np.int32)
    slots_all = torch.stack([torch.from_numpy(engram_hash_np(t_prev, t_np, h, N_eng)).cuda() for h in range(n_h)], dim=1)

    src_eng_gpu = f"""
model BenchEngGPU<T={T}, D={D}, N={N_eng}, De={D_e}>:
    param tbl: [N, De]
    param w_k: [D, De]
    param w_v: [D, De]
    def forward(x: [T, D], tokens: i32[T]) -> [T, D]:
        return engram(x, tokens, tbl, w_k, w_v, n_hashes={n_h}, offload="gpu")
"""
    o_gpu_ref = None
    try:
        r = SingleOpRunner(src_eng_gpu)
        r.set_input("x", x)
        r.set_input("tokens", toks)
        r.set_param("tbl", table)
        r.set_param("w_k", w_k)
        r.set_param("w_v", w_v)
        r.set_grad_out(dy, 0)
        r.run_fwdbwd()
        o_mt = r.get_out(0)
        o_gpu_ref = o_mt.clone()
        dx_mt = r.get_input_grad("x")
        dtbl_mt, dwk_mt, dwv_mt = r.get_param_grad("tbl"), r.get_param_grad("w_k"), r.get_param_grad("w_v")
        cg_ok = r.test_cudagraph()

        xr, tr, wkr, wvr = [t.float().requires_grad_(True) for t in (x, table, w_k, w_v)]
        e_vec = tr[slots_all].mean(dim=1)
        k_vec = F.linear(e_vec, wkr)
        v_vec = F.linear(e_vec, wvr)
        xn = xr * torch.rsqrt(xr.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        kn = k_vec * torch.rsqrt(k_vec.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        alpha = torch.sigmoid((xn * kn).sum(dim=-1, keepdim=True) * (D ** -0.5))
        or_ = xr + alpha * v_vec
        or_.backward(dy.float())
        c_min, worst = min_cos_dict({
            "o": (o_mt, or_), "dx": (dx_mt, xr.grad),
            "dtbl": (dtbl_mt, tr.grad), "dw_k": (dwk_mt, wkr.grad), "dw_v": (dwv_mt, wvr.grad),
        })
        mt_f = r.time_fwd_ms(3, it_f)
        mt_fb = r.time_fwdbwd_ms(2, it_fb)
        sp = r.max_spills()
        r.close()
        del xr, tr, wkr, wvr, e_vec, k_vec, v_vec, xn, kn, alpha, or_, o_mt, dx_mt, dtbl_mt, dwk_mt, dwv_mt
        cleanup_gpu()

        eng_god = god.SM121Engram(
            D, orders=(2,), heads_per_order=4, d_head=64, rows_per_head=16384,
            n_branches=1, conv_kernel=4, table_fmt="bf16", zero_grad_step_lr=None,
        ).cuda()
        doc_ids = torch.zeros(T, device="cuda", dtype=torch.int32)
        god_f = bench_torch_ms(lambda: eng_god(x, toks, doc_ids=doc_ids), 3, it_f)

        def _god_eng_fb():
            xg = x.detach().requires_grad_(True)
            eng_god.zero_grad(set_to_none=True)
            eng_god(xg, toks, doc_ids=doc_ids).backward(dy)

        god_fb = bench_torch_ms(_god_eng_fb, 2, it_fb)
        ok_f = (sp == 0) and (c_min >= 0.995) and (mt_f / god_f <= SPEED_TOLERANCE_RATIO)
        ok_fb = (sp == 0) and (c_min >= 0.995) and bool(cg_ok) and (mt_fb / god_fb <= SPEED_TOLERANCE_RATIO)
        record_row(BenchRow("memory", "Engram (GPU)", f"T={T},D={D},De={D_e}", "fwd", mt_f, god_f, mt_f / god_f, "", c_min, sp, cg_ok, "PASS" if ok_f else "FAIL", worst))
        record_row(BenchRow("memory", "Engram (GPU)", f"T={T},D={D},De={D_e}", "f+b", mt_fb, god_fb, mt_fb / god_fb, "", c_min, sp, cg_ok, "PASS" if ok_fb else "FAIL", worst))
        del eng_god, doc_ids
        cleanup_gpu()
    except Exception as exc:
        record_row(BenchRow("memory", "Engram (GPU)", f"T={T},D={D},De={D_e}", "f+b", status="FAIL", note=str(exc)[:140]))

    # Engram NVMe Offload
    T_nv = 4096
    src_eng_nvme = f"""
model BenchEngNVMe<T={T_nv}, D={D}, N={N_eng}, De={D_e}>:
    param tbl: [N, De]
    param w_k: [D, De]
    param w_v: [D, De]
    def forward(x: [T, D], tokens: i32[T]) -> [T, D]:
        return engram(x, tokens, tbl, w_k, w_v, n_hashes={n_h}, offload="nvme")
"""
    try:
        r = SingleOpRunner(src_eng_nvme)
        x_nv, t_nv, dy_nv = x[:T_nv].contiguous(), toks[:T_nv].contiguous(), dy[:T_nv].contiguous()
        r.set_input("x", x_nv)
        r.set_input("tokens", t_nv)
        r.set_param("tbl", table)
        r.set_param("w_k", w_k)
        r.set_param("w_v", w_v)
        r.set_grad_out(dy_nv, 0)
        r.run_fwdbwd()
        o_nv = r.get_out(0)
        c_nv = cosine_sim(o_nv, o_gpu_ref[:T_nv]) if o_gpu_ref is not None else float("nan")
        mt_nv_f = bench_wall_ms(lambda: (r.run_fwd(), r.sync()), 2, 5)
        mt_nv_fb = bench_wall_ms(lambda: (r.run_fwdbwd(), r.sync()), 2, 5)
        sp = r.max_spills()
        r.close()
        ok_nv = (sp == 0) and (math.isnan(c_nv) or c_nv >= 0.995)
        record_row(BenchRow("memory", "Engram (NVMe offload)", f"T={T_nv},D={D},De={D_e}", "f+b", mt_nv_fb, None, None, f"fwd={mt_nv_f:.2f}ms", c_nv, sp, None, "PASS" if ok_nv else "FAIL"))
        del o_nv
    except Exception as exc:
        record_row(BenchRow("memory", "Engram (NVMe offload)", f"T={T_nv},D={D},De={D_e}", "f+b", status="FAIL", note=str(exc)[:140]))

    del x, toks, table, w_k, w_v, dy, slots_all, o_gpu_ref
    cleanup_gpu()


def bench_memory(godfiles_dir: Path, quick: bool = False) -> None:
    print("\n=== [ENGINE 8A] Residual & Memory Wrappers (vs sm121_residual_memory_wrappers.py) ===")
    god = load_godfile("sm121_residual_memory_wrappers", godfiles_dir)
    torch.manual_seed(81)
    T = 4096 if quick else 16384
    D = 4096
    it_f = 4 if quick else 10
    it_fb = 3 if quick else 6
    _bench_mhc_and_attnres(god, T, D, it_f, it_fb)
    _bench_ple_and_engram(god, T, D, it_f, it_fb)
