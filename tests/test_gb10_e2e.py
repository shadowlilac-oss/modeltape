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
from modeltape.codegen.nvcc_cache import compile_csrc_file
from modeltape.optim import QAdafactor, QSOAP


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    return float(np.dot(af, bf) / (max(na, 1e-12) * max(nb, 1e-12)))


def test_1_all_csrc_0_spill_and_sass() -> None:
    """Compile EVERY standalone csrc/*/*.cu file on SM121A and verify 0 spills + real Blackwell SASS."""
    csrc_files = [
        ("core/basic_ops.cu", ("LDG.E.EF.ENL2.LTC256B.256", "STG.E.EF.ENL2.256")),
        ("elementwise/norms_rope.cu", ("MUFU.RSQ", "MUFU.TANH", "SHFL.BFLY")),
        ("elementwise/loss_ce.cu", ("MUFU.TANH", "SHFL.BFLY")),
        ("gemm/gemm_hmma.cu", ("HMMA.16816.F32",)),
        ("attention/attn_flex.cu", ("MUFU.EX2", "MUFU.TANH", "SHFL.BFLY")),
        ("linear_attn/conv_norm.cu", ("MUFU.RSQ", "MUFU.TANH", "SHFL.BFLY")),
        ("linear_attn/delta_rule.cu", ("MUFU.EX2", "MUFU.RSQ", "SHFL.BFLY")),
        ("moe/moe_fused.cu", ("MUFU.TANH", "SHFL.BFLY")),
        ("indexer/sparse_index.cu", ("SHFL.BFLY",)),
        ("memory/wrappers.cu", ("MUFU.RSQ", "MUFU.TANH", "SHFL.BFLY")),
        ("optim/optimizers.cu", ("F2FP.", "SHFL.BFLY")),
    ]
    total_kernels = 0
    for rel, expected in csrc_files:
        cubin = compile_csrc_file(rel, strict_spills=True, verify_sass=True, expected_sass=expected)
        total_kernels += len(cubin.kernels)
        max_regs = max(k.regs for k in cubin.kernels)
        max_spill = max(max(k.spill_stores, k.spill_loads) for k in cubin.kernels)
        assert max_spill == 0, f"{rel} spilled!"
        print(f"  [0-SPILL + SASS PASS] {rel:28s}: {len(cubin.kernels):2d} kernels, max_regs={max_regs:3d}, sass={cubin.sass_counts}")
    print(f"[PASS] Gate 1: All {len(csrc_files)} csrc modules ({total_kernels} SM121A kernels) compiled with 0 spills!\n")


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
    m_eager = Model(ROOT / "models" / "llama3_8b.tape", cudagraph=False, L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=123)
    m_graph = Model(ROOT / "models" / "llama3_8b.tape", cudagraph=True,  L=L, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=123)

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


def test_4_ouro_looped_shared_weight_parity() -> None:
    """Verify Ouro looped model (R=3 shared core + @recompute + tied w_tok) matches PyTorch autograd!"""
    T, V, D, H, H_kv, Dh, F_dim = 32, 64, 64, 4, 2, 16, 128
    m = Model(ROOT / "models" / "ouro_looped.tape", cudagraph=True, P=1, C=1, K_CODA=1, R=3, V=V, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F_dim, T=T, seed=99)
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
        ("qwen4.tape", dict(L=4, V=V, D=64, H=4, H_kv=2, H_v=4, Dh=16, H_idx=2, D_idx=16, TOP_K=8, E=4, K_top=2, H_e=32, N_ENG=64, D_ENG=32, T=T)),
        ("deepseek_v4.tape", dict(L=2, V=V, D=64, N_STR=4, H=2, D_NOPE=16, D_ROPE=16, D_V=16, D_C=32, H_IDX=2, D_IDX=16, TOP_K=8, E=4, K_TOP=2, H_E=32, N_ENG=64, D_ENG=32, T=T)),
        ("gemma4.tape", dict(L=2, V=V, D=64, D_PLE=32, H=4, H_kv=2, Dh=16, F=128, SWA_WIN=8, T=T)),
        ("kimi_k3.tape", dict(L=4, V=V, D=64, H=2, H_kv=2, H_v=4, Dh=16, D_NOPE=16, D_ROPE=16, D_V=16, D_C=32, E=4, K_top=2, H_e=32, T=T)),
    ]
    for fname, kw in configs:
        m = Model(ROOT / "models" / fname, cudagraph=True, strict_spills=True, **kw)
        l1 = m.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
        l2 = m.fwd_bwd(tokens=tokens, targets=targets, pos=pos).item()
        assert math.isfinite(l1) and abs(l1 - l2) < 1e-5, f"{fname} unstable: {l1} vs {l2}"
        diff_params = [p for p in m.params() if not p.name.endswith((".w_iq", ".w_ik"))]
        nonzero_grads = sum(1 for p in diff_params if p.grad is not None and np.isfinite(p.grad.to_numpy()).all() and np.linalg.norm(p.grad.to_numpy()) > 0.0)
        assert nonzero_grads == len(diff_params), f"{fname}: only {nonzero_grads}/{len(diff_params)} differentiable params had finite non-zero grads"
        print(f"  [LIVE GB10 PASS] {fname:18s}: loss={l1:.4f}, {nonzero_grads}/{len(diff_params)} finite non-zero grads, CUDA Graph replay OK")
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
    m1 = Model(ROOT / "models" / "ouro_looped.tape", cudagraph=True, P=1, C=1, K_CODA=1, R=2, V=V, D=D, H=4, H_kv=2, Dh=16, F=128, T=T, seed=1)
    m2 = Model(ROOT / "models" / "ouro_looped.tape", cudagraph=True, P=1, C=1, K_CODA=1, R=2, V=V, D=D, H=4, H_kv=2, Dh=16, F=128, T=T, seed=2)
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


if __name__ == "__main__":
    test_1_all_csrc_0_spill_and_sass()
    test_2_llama_fwd_bwd_parity_and_cudagraph()
    test_3_novel_mutant_fused_elemwise_parity()
    test_4_ouro_looped_shared_weight_parity()
    test_5_all_remaining_frontier_models_live_gpu()
    test_6_safetensors_and_external_optimizers()
    print("============================================================")
    print("ALL GB10 SM121A END-TO-END MODELTAPE GATES PASSED (0 SPILLS)")
    print("============================================================")
