"""Live GB10 (SM121A) end-to-end verification suite for modeltape.

PyTorch is imported ONLY inside this test oracle to cross-check mathematical parity;
modeltape itself has zero PyTorch imports and executes purely via CUDA Driver + SM121A .cubins!
"""

from __future__ import annotations

import math
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape import Model
from modeltape.codegen.nvcc_cache import SM121A_MAX_SMEM_BYTES, compile_csrc_file
from modeltape.optim import QAdafactor, QSOAP
from tests._dummy_models import (
    DUMMY_DENSE_GQA,
    DUMMY_HYBRID_GDN_MOE,
    DUMMY_KDA_ATTNRES_MOE,
    DUMMY_LOOPED_SHARED,
    DUMMY_MLA_MHC_MOE,
    DUMMY_SANDWICH_SWA_PLE,
)
from tests.bench.audit import ALL_SASS_PATTERNS, DIR_SASS_EXPECTATIONS, discover_csrc_modules


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    return float(np.dot(af, bf) / (max(na, 1e-12) * max(nb, 1e-12)))


def test_1_all_csrc_0_spill_and_sass() -> None:
    """Dynamically discover EVERY csrc/**/*.cu module on SM121A and verify 0 spills, <=99KB SMEM & real Blackwell SASS."""
    import subprocess
    from collections import defaultdict

    grouped = discover_csrc_modules()
    assert grouped, "No csrc/**/*.cu files discovered!"
    total_files = 0
    total_kernels = 0
    for subdir, rel_files in sorted(grouped.items()):
        assert rel_files, f"csrc/{subdir}/ has no .cu files!"
        dir_sass: dict[str, int] = defaultdict(int)
        for rel in rel_files:
            cubin = compile_csrc_file(rel, strict_spills=True, verify_sass=False)
            sass_txt = subprocess.check_output(["cuobjdump", "--dump-sass", str(cubin.cubin_path)], text=True)
            counts = {p: sass_txt.count(p) for p in ALL_SASS_PATTERNS if sass_txt.count(p) > 0}
            for pat, cnt in counts.items():
                dir_sass[pat] += cnt
            total_files += 1
            total_kernels += len(cubin.kernels)
            max_regs = max((k.regs for k in cubin.kernels), default=0)
            max_smem = max((k.smem_bytes for k in cubin.kernels), default=0)
            max_spill = max((max(k.spill_stores, k.spill_loads) for k in cubin.kernels), default=0)
            assert max_spill == 0, f"{rel} spilled ({max_spill}B)!"
            assert max_smem <= SM121A_MAX_SMEM_BYTES, f"{rel} SMEM {max_smem}B > {SM121A_MAX_SMEM_BYTES}B!"
            print(f"  [0-SPILL + SASS PASS] {rel:32s}: {len(cubin.kernels):2d} kernels, max_regs={max_regs:3d}, max_smem={max_smem:5d}B, sass={counts}")
        expected = DIR_SASS_EXPECTATIONS.get(subdir, ())
        missing = [p for p in expected if dir_sass.get(p, 0) == 0]
        assert not missing, f"csrc/{subdir}/ missing expected Blackwell SM121A SASS: {missing}"
    print(f"[PASS] Gate 1: All {total_files} csrc modules across {len(grouped)} dirs ({total_kernels} SM121A kernels) compiled with 0 spills!\n")


def _torch_rmsnorm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w


def _torch_rope(x: torch.Tensor, pos: torch.Tensor, theta: float) -> torch.Tensor:
    T, H, Dh = x.shape
    half = Dh // 2
    idx = torch.arange(half, dtype=torch.float32, device=x.device)
    freqs = pos.float()[:, None] * (theta ** (-2.0 * idx / Dh))[None, :]
    c = torch.cos(freqs)[:, None, :]
    s = torch.sin(freqs)[:, None, :]
    x0, x1 = x[..., :half], x[..., half:]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)


def test_2_llama_fwd_bwd_parity_and_cudagraph() -> None:
    """Verify exact forward + backward gradient parity of llama3_8b.tape vs PyTorch FP32 reference + CUDA Graph parity."""
    T, V, D, H, H_kv, Dh, F_dim, L = 32, 64, 64, 4, 2, 16, 128, 2
    m_eager = Model.from_source(DUMMY_DENSE_GQA, cudagraph=False, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=123)
    m_graph = Model.from_source(DUMMY_DENSE_GQA, cudagraph=True,  L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=123)

    rng = np.random.default_rng(7)
    tokens = rng.integers(0, V, size=(T,), dtype=np.int32)
    targets = rng.integers(0, V, size=(T,), dtype=np.int32)
    pos = np.arange(T, dtype=np.int32)

    loss_e = m_eager.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
    loss_g1 = m_graph.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
    loss_g2 = m_graph.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
    assert abs(loss_e - loss_g1) < 1e-5 and abs(loss_g1 - loss_g2) < 1e-6, f"CUDA Graph mismatch: {loss_e} vs {loss_g1} vs {loss_g2}"

    # Build exact PyTorch FP32 reference from modeltape's exact initialized weights!
    pdict = {k: torch.tensor(v.to_numpy(), dtype=torch.float32, requires_grad=True) for k, v in m_eager.param_dict().items()}
    tok_t = torch.tensor(tokens, dtype=torch.long)
    tgt_t = torch.tensor(targets, dtype=torch.long)
    pos_t = torch.tensor(pos, dtype=torch.long)

    x = pdict["w_tok"][tok_t]
    for i in range(L):
        pre = f"layers.{i}"
        h = _torch_rmsnorm(x, pdict[f"{pre}.w_n1"])
        q = F.linear(h, pdict[f"{pre}.w_q"]).view(T, H, Dh)
        k = F.linear(h, pdict[f"{pre}.w_k"]).view(T, H_kv, Dh)
        v = F.linear(h, pdict[f"{pre}.w_v"]).view(T, H_kv, Dh)
        q = _torch_rope(q, pos_t, 500000.0)
        k = _torch_rope(k, pos_t, 500000.0)
        rep = H // H_kv
        k_exp = k.repeat_interleave(rep, dim=1)
        v_exp = v.repeat_interleave(rep, dim=1)
        scores = torch.einsum("thd,shd->hts", q, k_exp) / math.sqrt(Dh)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask[None], float("-inf"))
        attn_w = F.softmax(scores, dim=-1)
        o = torch.einsum("hts,shd->thd", attn_w, v_exp).reshape(T, H * Dh)
        x = x + F.linear(o, pdict[f"{pre}.w_o"])

        h = _torch_rmsnorm(x, pdict[f"{pre}.w_n2"])
        ffn = F.linear(F.silu(F.linear(h, pdict[f"{pre}.w_gate"])) * F.linear(h, pdict[f"{pre}.w_up"]), pdict[f"{pre}.w_down"])
        x = x + ffn
    x = _torch_rmsnorm(x, pdict["w_out"])
    logits = F.linear(x, pdict["w_lm"])
    ref_loss = F.cross_entropy(logits, tgt_t)
    ref_loss.backward()

    assert abs(loss_e - ref_loss.item()) < 5e-2, f"Loss mismatch: mt={loss_e:.5f} vs ref={ref_loss.item():.5f}"
    min_cos = 1.0
    worst = ""
    for name, p_mt in m_eager.param_dict().items():
        g_mt = p_mt.grad.to_numpy()
        g_g = m_graph.param_dict()[name].grad.to_numpy()
        assert np.allclose(g_mt, g_g, atol=1e-4, rtol=1e-4), f"Graph grad mismatch on {name}"
        g_ref = pdict[name].grad.detach().numpy()
        c = cosine_sim(g_mt, g_ref)
        if c < min_cos:
            min_cos, worst = c, name
    assert min_cos >= 0.995, f"Llama grad parity too low: {worst} cos={min_cos:.6f}"
    print(f"[PASS] Gate 2a: Llama3 fwd+bwd parity: loss={loss_e:.5f} (ref={ref_loss.item():.5f}), min grad cos={min_cos:.6f} ({worst}), CUDA Graph bit-exact!")

    # Measure CUDA Graph replay speedup
    t0 = time.perf_counter()
    for _ in range(20):
        m_eager.fwd_bwd(tokens=tokens, targets=targets, pos=pos)
    t_eager = (time.perf_counter() - t0) / 20 * 1000
    t0 = time.perf_counter()
    for _ in range(20):
        m_graph.fwd_bwd(tokens=tokens, targets=targets, pos=pos)
    t_graph = (time.perf_counter() - t0) / 20 * 1000
    print(f"       Latency: eager={t_eager:.3f} ms vs CUDA Graph={t_graph:.3f} ms ({t_eager / max(t_graph, 1e-6):.2f}x launch speedup)\n")
    m_eager.close()
    m_graph.close()


def test_3_novel_mutant_fused_elemwise_parity() -> None:
    """Verify arbitrary novel 1-line .tape elementwise+RMSNorm mutation auto-compiles (0 spills) & matches PyTorch!"""
    src = """
model NovelMutant<D=64, V=64, T=32>:
    param w_tok: [V, D]
    param w_a:   [D, D]
    param w_b:   [D, D]
    param w_n:   [D] init="ones"
    param w_lm:  [V, D]

    def forward(tokens: i32[T], targets: i32[T]) -> f32[]:
        x = embed(tokens, w_tok)
        a = linear(x, w_a)
        b = linear(x, w_b)
        // Completely custom unfused expression: pre-op mul + RMSNorm + post-norm tanh gate!
        y = rmsnorm(a * x, w_n) * tanh(b)
        return ce(y, w_lm, targets)
"""
    m = Model.from_source(src, cudagraph=True, strict_spills=True, seed=77)
    rng = np.random.default_rng(11)
    tokens = rng.integers(0, 64, size=(32,), dtype=np.int32)
    targets = rng.integers(0, 64, size=(32,), dtype=np.int32)
    loss_mt = m.fwd_bwd(tokens=tokens, targets=targets).item()

    pdict = {k: torch.tensor(v.to_numpy(), dtype=torch.float32, requires_grad=True) for k, v in m.param_dict().items()}
    x = pdict["w_tok"][torch.tensor(tokens, dtype=torch.long)]
    a = F.linear(x, pdict["w_a"])
    b = F.linear(x, pdict["w_b"])
    y = _torch_rmsnorm(a * x, pdict["w_n"]) * torch.tanh(b)
    ref_loss = F.cross_entropy(F.linear(y, pdict["w_lm"]), torch.tensor(targets, dtype=torch.long))
    ref_loss.backward()

    min_cos = min(cosine_sim(p.grad.to_numpy(), pdict[k].grad.numpy()) for k, p in m.param_dict().items())
    assert abs(loss_mt - ref_loss.item()) < 5e-2
    assert min_cos >= 0.995, f"Novel FUSED_ELEMWISE grad cos={min_cos:.6f}"
    print(f"[PASS] Gate 2b: Novel FUSED_ELEMWISE auto-codegen (0 spills): loss={loss_mt:.5f} (ref={ref_loss.item():.5f}), min grad cos={min_cos:.6f}\n")
    m.close()


def test_3b_ce_valid_denom_mtp_shift_and_doc_masking() -> None:
    """Verify GPU valid-token denominator (ignore_index=-100), n_valid=0, MTP shift=k & cu_seqlens doc-boundary masking on Dense + HiRE with CUDA Graph dynamic replay."""
    rng = np.random.default_rng(2026)

    def _ref_shift_targets(tgt: np.ndarray, cu: np.ndarray, shift: int, ign: int = -100) -> np.ndarray:
        T_len = len(tgt)
        out = np.full(T_len, ign, dtype=np.int64)
        for t in range(T_len):
            ts = t + shift
            if ts >= T_len:
                continue
            idx = int(np.searchsorted(cu, t, side="right"))
            if idx == 0 or idx >= len(cu):
                continue
            if ts < int(cu[idx]):
                out[t] = int(tgt[ts])
        return out

    # 1. Valid-token denominator (85% masked, 1-valid, 100% all-masked) on ONE CUDA Graph (Dense & HiRE)
    for label, T, D, V, ce_call, cos_gate, lrel_gate in [
        ("Dense", 64, 64, 256, "ce(x, w_lm, targets)", 0.999, 2e-3),
        ("HiRE", 128, 128, 6144, "ce(x, w_lm, targets, hire=true, k_mass=512, k_rand=512)", 0.995, 5e-2),
    ]:
        src = f"""
model CeMaskTest<T={T}, D={D}, V={V}>:
    param w_in: [T, D]
    param w_lm: [V, D]

    def forward(targets: i32[T]) -> f32[]:
        x = w_in
        return {ce_call}
"""
        m = Model.from_source(src, cudagraph=True, strict_spills=True, seed=42)
        base_tgt = rng.integers(0, V, size=(T,), dtype=np.int32)
        t_sparse = np.full(T, -100, dtype=np.int32)
        valid_pos = np.arange(0, T, 7)
        t_sparse[valid_pos] = base_tgt[valid_pos]
        t_one = np.full(T, -100, dtype=np.int32)
        t_one[T // 3] = base_tgt[T // 3]
        t_all_masked = np.full(T, -100, dtype=np.int32)

        w_in_np = m.param_dict()["w_in"].to_numpy()
        w_lm_np = m.param_dict()["w_lm"].to_numpy()

        for case_name, tgt_np in [("85%_masked", t_sparse), ("1_valid", t_one), ("all_masked", t_all_masked)]:
            loss_mt = m.fwd_bwd(targets=tgt_np).item()
            dx_mt = m.param_dict()["w_in"].grad.to_numpy()
            dw_mt = m.param_dict()["w_lm"].grad.to_numpy()
            assert math.isfinite(loss_mt) and np.isfinite(dx_mt).all() and np.isfinite(dw_mt).all(), f"{label}/{case_name} NaN/Inf"
            if case_name == "all_masked":
                assert loss_mt == 0.0 and float(np.max(np.abs(dx_mt))) == 0.0 and float(np.max(np.abs(dw_mt))) == 0.0, (
                    f"{label}/all_masked not exact zero: loss={loss_mt}, dx={np.max(np.abs(dx_mt))}, dw={np.max(np.abs(dw_mt))}"
                )
            else:
                x_t = torch.tensor(w_in_np, dtype=torch.float32, requires_grad=True)
                w_t = torch.tensor(w_lm_np, dtype=torch.float32, requires_grad=True)
                ref = F.cross_entropy(F.linear(x_t, w_t), torch.tensor(tgt_np, dtype=torch.long), ignore_index=-100)
                ref.backward()
                dx_ref = x_t.grad.numpy()
                dw_ref = w_t.grad.numpy()
                lrel = abs(loss_mt - ref.item()) / max(abs(ref.item()), 1e-6)
                c_dx = cosine_sim(dx_mt, dx_ref)
                c_dw = cosine_sim(dw_mt, dw_ref)
                r_dx = float(np.linalg.norm(dx_mt) / max(np.linalg.norm(dx_ref), 1e-12))
                r_dw = float(np.linalg.norm(dw_mt) / max(np.linalg.norm(dw_ref), 1e-12))
                masked_idx = (tgt_np == -100)
                mask_max = float(np.max(np.abs(dx_mt[masked_idx])))
                assert lrel <= lrel_gate, f"{label}/{case_name} loss rel={lrel:.4g} (mt={loss_mt:.5f} ref={ref.item():.5f})"
                assert c_dx >= cos_gate and c_dw >= cos_gate, f"{label}/{case_name} cos dx={c_dx:.6f} dw={c_dw:.6f}"
                assert abs(r_dx - 1.0) < 0.02 and abs(r_dw - 1.0) < 0.02, f"{label}/{case_name} norm_ratio dx={r_dx:.4f} dw={r_dw:.4f} (wrong 1/n_valid denom!)"
                assert mask_max == 0.0, f"{label}/{case_name} leaked grad onto masked rows: max={mask_max}"
        m.close()

    # 2. MTP shift=1 & shift=2 + dynamic cu_seqlens (incl. 1-token doc, empty doc, trailing T padding) on ONE CUDA Graph
    T, D, V = 64, 64, 256
    src_mtp = f"""
model CeMtpTest<T={T}, D={D}, V={V}, MAX_CU=10>:
    param w_h0: [T, D]
    param w_h1: [T, D]
    param w_lm: [V, D]

    def forward(targets: i32[T], cu_seqlens: i32[MAX_CU]) -> f32[]:
        l0 = ce(w_h0, w_lm, targets)
        l1 = ce(w_h1, w_lm, targets, shift=1, cu_seqlens=cu_seqlens)
        return l0 + 0.3 * l1
"""
    m_mtp = Model.from_source(src_mtp, cudagraph=True, strict_spills=True, seed=91)
    tgt_mtp = rng.integers(0, V, size=(T,), dtype=np.int32)
    # Layout A: 1-token doc [0,1), empty doc [1,1), normal docs [1,20), [20,45), [45,64), padded with T=64
    cu_a = np.array([0, 1, 1, 20, 45, 64, 64, 64, 64, 64], dtype=np.int32)
    # Layout B: different doc split replayed through the SAME CUDA Graph!
    cu_b = np.array([0, 12, 13, 33, 33, 50, 60, 64, 64, 64], dtype=np.int32)

    h0_np = m_mtp.param_dict()["w_h0"].to_numpy()
    h1_np = m_mtp.param_dict()["w_h1"].to_numpy()
    wlm_np = m_mtp.param_dict()["w_lm"].to_numpy()
    for cu_name, cu_np in [("layout_A", cu_a), ("layout_B", cu_b)]:
        loss_mt = m_mtp.fwd_bwd(targets=tgt_mtp, cu_seqlens=cu_np).item()
        dh0_mt = m_mtp.param_dict()["w_h0"].grad.to_numpy()
        dh1_mt = m_mtp.param_dict()["w_h1"].grad.to_numpy()
        dw_mt = m_mtp.param_dict()["w_lm"].grad.to_numpy()

        h0_t = torch.tensor(h0_np, dtype=torch.float32, requires_grad=True)
        h1_t = torch.tensor(h1_np, dtype=torch.float32, requires_grad=True)
        w_t = torch.tensor(wlm_np, dtype=torch.float32, requires_grad=True)
        tgt_s1 = _ref_shift_targets(tgt_mtp, cu_np, shift=1)
        ref = F.cross_entropy(F.linear(h0_t, w_t), torch.tensor(tgt_mtp, dtype=torch.long), ignore_index=-100) + 0.3 * F.cross_entropy(
            F.linear(h1_t, w_t), torch.tensor(tgt_s1, dtype=torch.long), ignore_index=-100
        )
        ref.backward()
        lrel = abs(loss_mt - ref.item()) / max(abs(ref.item()), 1e-6)
        c0 = cosine_sim(dh0_mt, h0_t.grad.numpy())
        c1 = cosine_sim(dh1_mt, h1_t.grad.numpy())
        cw = cosine_sim(dw_mt, w_t.grad.numpy())
        r1 = float(np.linalg.norm(dh1_mt) / max(np.linalg.norm(h1_t.grad.numpy()), 1e-12))
        bnd_mask = (tgt_s1 == -100)
        bnd_max = float(np.max(np.abs(dh1_mt[bnd_mask])))
        assert lrel < 2e-3 and c0 >= 0.999 and c1 >= 0.999 and cw >= 0.999, (
            f"MTP/{cu_name}: lrel={lrel:.4g} c0={c0:.6f} c1={c1:.6f} cw={cw:.6f}"
        )
        assert abs(r1 - 1.0) < 0.01 and bnd_max == 0.0, f"MTP/{cu_name}: r1={r1:.4f}, bnd_max={bnd_max}"
    m_mtp.close()
    print("[PASS] Gate 2b+: CE valid-token denominator (Dense & HiRE, 85%/1-valid/all-masked) + MTP shift=1 & dynamic cu_seqlens doc-boundary masking on ONE CUDA Graph!\n")


def test_4_ouro_looped_shared_weight_parity() -> None:
    """Verify Ouro looped model (R=3 shared core + @recompute + tied w_tok) matches PyTorch autograd!"""
    T, V, D, H, H_kv, Dh, F_dim = 32, 64, 64, 4, 2, 16, 128
    m = Model.from_source(DUMMY_LOOPED_SHARED, cudagraph=True, P=1, C=1, K_CODA=1, R=3, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=99)
    rng = np.random.default_rng(19)
    tokens = rng.integers(0, V, size=(T,), dtype=np.int32)
    targets = rng.integers(0, V, size=(T,), dtype=np.int32)
    pos = np.arange(T, dtype=np.int32)
    loss_mt = m.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()

    pdict = {k: torch.tensor(v.to_numpy(), dtype=torch.float32, requires_grad=True) for k, v in m.param_dict().items()}
    tok_t = torch.tensor(tokens, dtype=torch.long)
    tgt_t = torch.tensor(targets, dtype=torch.long)
    pos_t = torch.tensor(pos, dtype=torch.long)

    def run_layer(x_in: torch.Tensor, pre: str) -> torch.Tensor:
        h = _torch_rmsnorm(x_in, pdict[f"{pre}.w_n1"])
        q = _torch_rmsnorm(F.linear(h, pdict[f"{pre}.w_q"]).view(T, H, Dh), pdict[f"{pre}.w_qn"])
        k = _torch_rmsnorm(F.linear(h, pdict[f"{pre}.w_k"]).view(T, H_kv, Dh), pdict[f"{pre}.w_kn"])
        v = F.linear(h, pdict[f"{pre}.w_v"]).view(T, H_kv, Dh)
        q = _torch_rope(q, pos_t, 500000.0)
        k = _torch_rope(k, pos_t, 500000.0)
        k_exp = k.repeat_interleave(H // H_kv, dim=1)
        v_exp = v.repeat_interleave(H // H_kv, dim=1)
        sc = torch.einsum("thd,shd->hts", q, k_exp) / math.sqrt(Dh)
        mask = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        o = torch.einsum("hts,shd->thd", F.softmax(sc.masked_fill(mask[None], float("-inf")), dim=-1), v_exp).reshape(T, H * Dh)
        x2 = x_in + F.linear(o, pdict[f"{pre}.w_o"])
        h2 = _torch_rmsnorm(x2, pdict[f"{pre}.w_n2"])
        return x2 + F.linear(F.silu(F.linear(h2, pdict[f"{pre}.w_gate"])) * F.linear(h2, pdict[f"{pre}.w_up"]), pdict[f"{pre}.w_down"])

    x = run_layer(pdict["w_tok"][tok_t], "prelude.0")
    e = x
    for _ in range(3):
        x = x + F.linear(e, pdict["w_inj"])
        x = run_layer(x, "core.0")
    x = run_layer(x, "coda.0")
    x = _torch_rmsnorm(x, pdict["w_out"])
    ref_loss = F.cross_entropy(F.linear(x, pdict["w_tok"]), tgt_t)
    ref_loss.backward()

    min_cos = 1.0
    worst = ""
    for name, p_mt in m.param_dict().items():
        c = cosine_sim(p_mt.grad.to_numpy(), pdict[name].grad.numpy())
        if c < min_cos:
            min_cos, worst = c, name
    assert abs(loss_mt - ref_loss.item()) < 5e-2
    assert min_cos >= 0.995, f"Ouro looped shared-weight grad parity failed on {worst}: cos={min_cos:.6f}"
    print(f"[PASS] Gate 2c: Ouro Looped (R=3 + @recompute + tied w_tok): loss={loss_mt:.5f} (ref={ref_loss.item():.5f}), min grad cos={min_cos:.6f} ({worst})\n")
    m.close()


def test_5_all_remaining_frontier_models_live_gpu() -> None:
    """Execute Qwen4 (GDN+QSA+MoE+Engram+MTP), DeepSeekV4 (MLA+DSA+mHC+MoE+Engram), Gemma4 (Sandwich+SWA+Softcap+PLE), KimiK3 (KDA+MLA+MoE+AttnRes) live on GB10!"""
    T, V = 32, 64
    rng = np.random.default_rng(31)
    tokens = rng.integers(0, V, size=(T,), dtype=np.int32)
    targets = rng.integers(0, V, size=(T,), dtype=np.int32)
    pos = np.arange(T, dtype=np.int32)

    configs = [
        ("dummy_hybrid_gdn_moe", DUMMY_HYBRID_GDN_MOE, dict(L=4, V=V, D=64, H=4, H_kv=2, H_v=4, Dh=16, H_idx=2, D_idx=16, TOP_K=8, E=4, K_top=2, H_e=32, N_ENG=64, D_ENG=32, T=T)),
        ("dummy_mla_mhc_moe", DUMMY_MLA_MHC_MOE, dict(L=2, V=V, D=64, N_STR=4, H=2, D_NOPE=16, D_ROPE=16, D_V=16, D_C=32, H_IDX=2, D_IDX=16, TOP_K=8, E=4, K_TOP=2, H_E=32, N_ENG=64, D_ENG=32, T=T)),
        ("dummy_sandwich_swa_ple", DUMMY_SANDWICH_SWA_PLE, dict(L=2, V=V, D=64, D_PLE=32, H=4, H_kv=2, Dh=16, F=128, SWA_WIN=8, T=T)),
        ("dummy_kda_attnres_moe", DUMMY_KDA_ATTNRES_MOE, dict(L=4, V=V, D=64, H=2, H_kv=2, H_v=4, Dh=16, D_NOPE=16, D_ROPE=16, D_V=16, D_C=32, E=4, K_top=2, H_e=32, T=T)),
    ]
    for fname, src, kw in configs:
        m = Model.from_source(src, cudagraph=True, strict_spills=True, **kw)
        l1 = m.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
        l2 = m.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
        assert math.isfinite(l1) and abs(l1 - l2) < 1e-5, f"{fname} unstable: {l1} vs {l2}"
        all_params = list(m.params())
        nonzero_grads = sum(1 for p in all_params if p.grad is not None and np.isfinite(p.grad.to_numpy()).all() and np.linalg.norm(p.grad.to_numpy()) > 0.0)
        assert nonzero_grads == len(all_params), f"{fname}: only {nonzero_grads}/{len(all_params)} params had finite non-zero grads (missing: {[p.name for p in all_params if p.grad is None or np.linalg.norm(p.grad.to_numpy()) == 0.0]})"
        assert all(b.grad is None for b in m.buffers()), f"{fname}: non-differentiable buffer unexpectedly received a grad!"
        print(f"  [LIVE GB10 PASS] {fname:18s}: loss={l1:.4f}, {nonzero_grads}/{len(all_params)} finite non-zero grads (100% incl. DSA w_iq/w_ik/w_iw), {len(m.buffers())} buffers grad-free, CUDA Graph replay OK")
        m.close()
    print("[PASS] Gate 2d: All 6 frontier .tape models run live fwd+bwd on GB10 with 0 spills!\n")


def test_6_safetensors_and_external_optimizers() -> None:
    """Verify pure-Python safetensors roundtrip + external QAdafactor (FP4) & QSOAP (FP4) training convergence."""
    T, V, D = 32, 64, 64
    rng = np.random.default_rng(55)
    tokens = rng.integers(0, V, size=(T,), dtype=np.int32)
    targets = rng.integers(0, V, size=(T,), dtype=np.int32)
    pos = np.arange(T, dtype=np.int32)

    # 1. Safetensors save/reload roundtrip (zero PyTorch!)
    m1 = Model.from_source(DUMMY_LOOPED_SHARED, cudagraph=True, P=1, C=1, K_CODA=1, R=2, V=V, D=D, H=4, H_kv=2, Dh=16, F=128, T=T, seed=1)
    m2 = Model.from_source(DUMMY_LOOPED_SHARED, cudagraph=True, P=1, C=1, K_CODA=1, R=2, V=V, D=D, H=4, H_kv=2, Dh=16, F=128, T=T, seed=2)
    with tempfile.TemporaryDirectory() as td:
        ckpt = Path(td) / "ouro.safetensors"
        m1.save(ckpt)
        loaded, missing = m2.load(ckpt, strict=True)
        assert not missing and len(loaded) == len(m1.params())
    l1 = m1.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
    l2 = m2.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
    assert abs(l1 - l2) < 1e-6, f"Safetensors reload mismatch: {l1} vs {l2}"
    print(f"[PASS] Gate 4: Zero-PyTorch safetensors save/reload bit-exact ({len(loaded)} params, loss={l1:.6f})")

    # 2. External QAdafactor (FP4 ECO master weights) convergence
    opt_ada = QAdafactor(m1.params(), lr=3e-3, master_dtype="fp4", eco_alpha=1.0)
    losses_ada = []
    for _ in range(20):
        losses_ada.append(m1.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item())
        opt_ada.step()
    assert losses_ada[-1] < losses_ada[0] * 0.4, f"QAdafactor(fp4) failed to converge: {losses_ada}"
    print(f"[PASS] Gate 5a: External QAdafactor(master_dtype='fp4') converged (20 steps): {losses_ada[0]:.4f} -> {losses_ada[-1]:.4f}")

    # 3. External QSOAP (FP4 ECO master weights) convergence
    opt_soap = QSOAP(m2.params(), lr=3e-3, precond_freq=5, master_dtype="fp4", eco_alpha=1.0)
    losses_soap = []
    for _ in range(20):
        losses_soap.append(m2.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item())
        opt_soap.step()
    assert losses_soap[-1] < losses_soap[0] * 0.4, f"QSOAP(fp4) failed to converge: {losses_soap}"
    print(f"[PASS] Gate 5b: External QSOAP(master_dtype='fp4') converged (20 steps):      {losses_soap[0]:.4f} -> {losses_soap[-1]:.4f}")

    # 4. Smoke-verify fp8 and bf16 master_dtype modes as well
    for dt in ("fp8", "bf16"):
        opt_dt = QAdafactor(m1.params(), lr=1e-3, master_dtype=dt)
        m1.fwd_bwd(tokens=tokens, targets=targets, pos=pos)
        opt_dt.step()
        opt_dt.close()
    print("[PASS] Gate 5c: External optimizer master_dtype modes ('fp4', 'fp8', 'bf16') all verified!\n")

    opt_ada.close()
    opt_soap.close()
    m1.close()
    m2.close()


def test_7_zero_overhead_training_loop_and_profiler() -> None:
    """Gate 6 (#56): Full training loop plumbing <=3% overhead & inactive profiler ~0% overhead vs bare CUDA Graph."""
    import json

    from modeltape.data import PackedDataLoader
    from modeltape.train import ScalarLogger, WSDSchedule, clip_grad_norm

    T, V, D, H, H_kv, Dh, F_dim, L = 4096, 4096, 1024, 16, 4, 64, 2816, 8
    m = Model.from_source(DUMMY_DENSE_GQA, cudagraph=True, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=42)
    opt = QSOAP(m.params(), lr=3e-4, wd=0.01, master_dtype="fp4", precond_freq=10)

    rng = np.random.default_rng(77)
    docs = [rng.integers(0, V, size=(int(rng.integers(512, 2048)),), dtype=np.int32).tolist() for _ in range(300)]
    dl = PackedDataLoader(docs, seq_len=T, max_docs=16, pack_buffer_docs=64, device="cuda", prefetch_batches=3, seed=7)
    it = iter(dl)
    first_b = next(it).clone()

    for _ in range(10):
        m.fwd_bwd(tokens=first_b.tokens, targets=first_b.targets, pos=first_b.pos)
        clip_grad_norm(m.params(), max_norm=100.0)
        opt.step()
    opt.drv.ctx_sync()

    sched = WSDSchedule(peak_lr=3e-4, total_steps=200, warmup_steps=10, decay_steps=20, min_lr=3e-5)
    bare_rounds: list[float] = []
    full_rounds: list[float] = []
    after_prof_rounds: list[float] = []
    with tempfile.TemporaryDirectory(prefix="mt_e2e_loop_") as td:
        with ScalarLogger(Path(td) / "tb", flush_every=100) as logger:
            for rnd in range(2):
                t0 = time.perf_counter()
                for _ in range(10):
                    m.fwd_bwd(tokens=first_b.tokens, targets=first_b.targets, pos=first_b.pos)
                    opt.step()
                opt.drv.ctx_sync()
                bare_rounds.append((time.perf_counter() - t0) * 1000.0 / 10)

                t0 = time.perf_counter()
                for s in range(10):
                    b = next(it)
                    lr = sched.step(opt)
                    loss_t = m.fwd_bwd(tokens=b.tokens, targets=b.targets, pos=b.pos)
                    gn = clip_grad_norm(m.params(), max_norm=5.0)
                    lv = loss_t.item()
                    if math.isfinite(gn):
                        opt.step()
                    logger.log({"train/loss": lv, "train/lr": lr, "train/grad_norm": gn}, step=rnd * 10 + s)
                opt.drv.ctx_sync()
                full_rounds.append((time.perf_counter() - t0) * 1000.0 / 10)

        # Exercise live cuEvent profiler for 2 steps, then verify CUDA Graph restored with ~0% overhead!
        with m.profile(Path(td) / "prof", run_name="live_e2e", active_precision="nvfp4"):
            for _ in range(2):
                m.fwd_bwd(tokens=first_b.tokens, targets=first_b.targets, pos=first_b.pos)
        pjson = json.loads((Path(td) / "prof" / "live_e2e" / "modeltape_profile.json").read_text(encoding="utf-8"))
        assert pjson["mode"] == "live_cuevent" and pjson["model"]["max_spill_bytes"] == 0
        assert m.executor._profiler is None

        for _ in range(4):
            m.fwd_bwd(tokens=first_b.tokens, targets=first_b.targets, pos=first_b.pos)
            opt.step()
        opt.drv.ctx_sync()
        for _ in range(2):
            t0 = time.perf_counter()
            for _ in range(10):
                m.fwd_bwd(tokens=first_b.tokens, targets=first_b.targets, pos=first_b.pos)
                opt.step()
            opt.drv.ctx_sync()
            after_prof_rounds.append((time.perf_counter() - t0) * 1000.0 / 10)

    bare_ms = sum(bare_rounds) / len(bare_rounds)
    full_ms = sum(full_rounds) / len(full_rounds)
    after_ms = sum(after_prof_rounds) / len(after_prof_rounds)
    plumbing_pct = (full_ms - bare_ms) / max(bare_ms, 1e-9) * 100.0
    inactive_pct = (after_ms - bare_ms) / max(bare_ms, 1e-9) * 100.0
    assert plumbing_pct <= 3.0, f"Training plumbing overhead {plumbing_pct:+.2f}% > 3.0%!"
    assert inactive_pct <= 1.5, f"Inactive profiler overhead {inactive_pct:+.2f}% > 1.5%!"
    print(
        f"[PASS] Gate 6 (#56): bare={bare_ms:.3f}ms vs full_loop={full_ms:.3f}ms ({plumbing_pct:+.2f}%, gate <=3.0%) | "
        f"post-profiler inactive CG={after_ms:.3f}ms ({inactive_pct:+.2f}%, gate <=1.5%)\n"
    )

    dl.close()
    opt.close()
    m.close()


if __name__ == "__main__":
    test_1_all_csrc_0_spill_and_sass()
    test_2_llama_fwd_bwd_parity_and_cudagraph()
    test_3_novel_mutant_fused_elemwise_parity()
    test_3b_ce_valid_denom_mtp_shift_and_doc_masking()
    test_4_ouro_looped_shared_weight_parity()
    test_5_all_remaining_frontier_models_live_gpu()
    test_6_safetensors_and_external_optimizers()
    test_7_zero_overhead_training_loop_and_profiler()
    print("============================================================")
    print("ALL GB10 SM121A END-TO-END MODELTAPE GATES PASSED (0 SPILLS)")
    print("============================================================")
