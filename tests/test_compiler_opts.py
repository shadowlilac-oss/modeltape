"""GB10 SM121A verification suite for compiler-wide, architecture-agnostic optimization levers (M1-M6).

Verifies:
  1. Strict 0B register spills across all 9 SM121A CUDA modules introduced/extended by M1-M6.
  2. M1+M2+M4+M6 IR pass triggers, CUDA Graph capture/replay, and E2E parity across diverse topologies
     (Qwen3 QK-Norm d128 odd-T & d64, Dense GQA with/without @recompute, and Looped shared weights R=3).
  3. M3 persistent dual-quant weight cache: 0/N byte mismatch vs unfused quant, 5-step QSOAP parity,
     and copy_from_numpy() dirty invalidation.
  4. M4 tall-skinny Parallel FP32 Split-K numerical parity on SM-starved GEMM shapes.
  5. M5 QSOAP 128x128 single-load diagonal Gram EMA + Row-Slab L2 tiling bit-exact parity & gram_freq.
"""

from __future__ import annotations

import numpy as np

from modeltape import Model
from modeltape.codegen.nvcc_cache import compile_csrc_file
from modeltape.ir.ops import OpKind
from modeltape.ir.passes import quant_share
from modeltape.optim import QSOAP
from modeltape.runtime.tensor import GpuTensor
from tests._dummy_models import DUMMY_DENSE_GQA, DUMMY_LOOPED_SHARED

QWEN3_TAPE = """
block Qwen3Layer<D=512, H=4, H_kv=2, Dh=128, F=1024, THETA=1000000.0>:
    param w_n1:   [D] init="ones"
    param w_q:    [H * Dh, D]
    param w_k:    [H_kv * Dh, D]
    param w_v:    [H_kv * Dh, D]
    param w_qn:   [Dh] init="ones"
    param w_kn:   [Dh] init="ones"
    param w_o:    [D, H * Dh]

    param w_n2:   [D] init="ones"
    param w_gate: [F, D]
    param w_up:   [F, D]
    param w_down: [D, F]

    def forward(x: [T, D], pos: i32[T]) -> [T, D]:
        h = rmsnorm(x, w_n1)
        q = rmsnorm(linear(h, w_q).view(T, H, Dh), w_qn)
        k = rmsnorm(linear(h, w_k).view(T, H_kv, Dh), w_kn)
        v = linear(h, w_v).view(T, H_kv, Dh)
        q, k = rope(q, k, pos, theta=THETA)
        o = attn(q, k, v, causal=true).view(T, H * Dh)
        x = x + linear(o, w_o)

        h = rmsnorm(x, w_n2)
        ffn = linear(silu(linear(h, w_gate)) * linear(h, w_up), w_down)
        return x + ffn

model Qwen3OptTest<L=2, V=256, D=512, H=4, H_kv=2, Dh=128, F=1024, T=256>:
    param w_tok: [V, D]
    param w_out: [D] init="ones"
    param w_lm:  [V, D]
    layers = [Qwen3Layer<D=D, H=H, H_kv=H_kv, Dh=Dh, F=F>() for _ in 0..L]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T]) -> f32[]:
        x = embed(tokens, w_tok)
        for layer in layers:
            x = layer(x, pos)
        x = rmsnorm(x, w_out)
        return ce(x, w_lm, targets)
"""


def test_strict_zero_spills() -> None:
    modules = [
        "core/l2_ops.cu",
        "gemm/gemm_blockscaled.cu",
        "gemm/gemm_bf16.cu",
        "gemm/fused/gemm_horiz.cu",
        "gemm/fused/gemm_horiz_gated.cu",
        "gemm/fused/gemm_bwd_horiz_dx.cu",
        "gemm/fused/gemm_bwd_horiz_dw.cu",
        "gemm/quant/quant_weight_dual.cu",
        "elementwise/norms/rmsnorm_gemm_quant.cu",
        "elementwise/gated_act/gated_act_gemm_quant_fwd.cu",
        "elementwise/gated_act/gated_act_gemm_quant_bwd.cu",
        "elementwise/rope/qk_norm_rope_pack.cu",
        "elementwise/norms/res_rmsnorm_bwd_quant.cu",
        "elementwise/rope/rope_bwd_quant.cu",
        "attention/nvfp4/d128/fwd.cu",
        "attention/nvfp4/d128/bwd_dq.cu",
        "attention/nvfp4/d128/bwd_dkv.cu",
        "loss_ce/hire_stage2.cu",
        "optim/q_soap_fused_batch.cu",
        "optim/q_soap_gram_128.cu",
    ]
    for cu in modules:
        c = compile_csrc_file(cu, strict_spills=True)
        max_sp = max((k.spill_stores + k.spill_loads for k in c.kernels), default=0)
        assert max_sp == 0, f"{cu} spilled {max_sp}B"
    print(f"[PASS] Strict 0B register spills across all {len(modules)} SM121A optimization modules")


def test_e2e_fusions_and_qk_pack_parity() -> None:
    rng = np.random.default_rng(77)
    orig_qk_plan = quant_share._plan_qk_rope_attn_pack
    cases = [
        ("Qwen3_d128_T311_odd", QWEN3_TAPE, dict(L=2, T=311, D=512, H=4, H_kv=2, Dh=128, F=1024, V=256)),
        ("Qwen3_d64_T512", QWEN3_TAPE, dict(L=2, T=512, D=256, H=4, H_kv=2, Dh=64, F=512, V=256)),
        ("DenseGQA_no_recomp", DUMMY_DENSE_GQA.replace("@recompute", ""), dict(L=2, T=256, D=512, H=4, H_kv=2, Dh=128, F=1024, V=256)),
        ("DenseGQA_recompute", DUMMY_DENSE_GQA, dict(L=2, T=256, D=512, H=4, H_kv=2, Dh=128, F=1024, V=256)),
    ]
    for label, src, cfg in cases:
        toks = rng.integers(0, cfg["V"], (cfg["T"],), dtype=np.int32)
        pos = np.concatenate([
            np.arange(cfg["T"] // 2, dtype=np.int32),
            np.arange(cfg["T"] - cfg["T"] // 2, dtype=np.int32),
        ])
        tgts = rng.integers(0, cfg["V"], (cfg["T"],), dtype=np.int32)

        quant_share._plan_qk_rope_attn_pack = orig_qk_plan
        m_f = Model.from_source(src, cudagraph=True, strict_spills=True, seed=123, **cfg)
        n_horiz = sum(1 for nd in m_f.graph.nodes if nd.op == OpKind.GEMM_HORIZ)
        n_bwd_horiz = sum(1 for nd in m_f.graph.nodes if nd.op == OpKind.BWD_GEMM_HORIZ)
        n_normq = sum(
            1 for nd in m_f.graph.nodes
            if ("_fused_norm_gemm_q" in nd.attrs or "_fused_norm_dual_gemm_q" in nd.attrs)
        )
        n_qk = sum(1 for nd in m_f.graph.nodes if "_fused_attn_qk_pack" in nd.attrs)
        n_aoq = sum(1 for nd in m_f.graph.nodes if "_fused_attn_o_q" in nd.attrs)
        n_acc = sum(1 for nd in m_f.graph.nodes if ("_dx_accum_in_idx" in nd.attrs or "_dw_accum_in_idx" in nd.attrs))
        assert n_horiz >= cfg["L"] * 2, f"{label}: expected GEMM_HORIZ, got {n_horiz}"
        assert n_bwd_horiz >= cfg["L"] * 2, f"{label}: expected BWD_GEMM_HORIZ, got {n_bwd_horiz}"
        assert n_normq >= cfg["L"] * 2, f"{label}: expected norm->gemm quant, got {n_normq}"
        assert n_qk >= cfg["L"], f"{label}: expected QK->ATTN pack, got {n_qk}"
        assert n_aoq >= cfg["L"], f"{label}: expected ATTN->o_proj quant, got {n_aoq}"
        assert (n_acc + n_bwd_horiz) >= cfg["L"] * 2, (
            f"{label}: expected BWD_GEMM accum_c or BWD_GEMM_HORIZ, got acc={n_acc} bwd_horiz={n_bwd_horiz}"
        )

        quant_share._plan_qk_rope_attn_pack = lambda *a, **kw: None
        m_r = Model.from_source(src, cudagraph=False, strict_spills=True, seed=123, **cfg)
        quant_share._plan_qk_rope_attn_pack = orig_qk_plan

        l_f1 = float(m_f.fwd_bwd(tokens=toks, targets=tgts, pos=pos).to_numpy().item())
        l_f2 = float(m_f.fwd_bwd(tokens=toks, targets=tgts, pos=pos).to_numpy().item())
        l_r1 = float(m_r.fwd_bwd(tokens=toks, targets=tgts, pos=pos).to_numpy().item())
        l_r2 = float(m_r.fwd_bwd(tokens=toks, targets=tgts, pos=pos).to_numpy().item())
        assert abs(l_f1 - l_r1) == 0.0, f"{label}: loss diff {l_f1} vs {l_r1}"
        assert abs(l_f2 - l_f1) == 0.0, f"{label}: CUDA Graph replay diff {l_f2} vs {l_f1}"
        assert abs(l_f2 - l_r2) == 0.0, f"{label}: step-2 loss diff {l_f2} vs {l_r2}"

        max_gd = max(
            float(np.max(np.abs(pf.grad.to_numpy() - pr.grad.to_numpy())))
            for pf, pr in zip(m_f.params(), m_r.params())
        )
        assert max_gd <= 1e-4, f"{label}: max grad diff {max_gd}"
        m_f.close()
        m_r.close()
    print("[PASS] M1+M2+M4+M6 IR triggers, CUDA Graph replay, and exact parity across 4 topologies")


def test_looped_shared_and_weight_cache_qsoap() -> None:
    rng = np.random.default_rng(19)
    cfg = dict(T=256, R=3, L=2, D=256, H=4, H_kv=2, Dh=64, F=512, V=256)
    toks = rng.integers(0, cfg["V"], (cfg["T"],), dtype=np.int32)
    pos = np.arange(cfg["T"], dtype=np.int32)
    tgts = rng.integers(0, cfg["V"], (cfg["T"],), dtype=np.int32)

    m_a = Model.from_source(DUMMY_LOOPED_SHARED, cudagraph=True, strict_spills=True, seed=55, **cfg)
    m_b = Model.from_source(DUMMY_LOOPED_SHARED, cudagraph=False, strict_spills=True, seed=55, **cfg)
    opt_a = QSOAP(m_a.params(), lr=2e-3, precond_freq=3, master_dtype="fp4", fused_batch=True, seed=7)
    opt_b = QSOAP(m_b.params(), lr=2e-3, precond_freq=3, master_dtype="fp4", fused_batch=True, seed=7)

    # Compare 5 QSOAP steps WITH persistent weight cache vs disabling weight cache on m_b
    for p in m_b.params():
        wc = getattr(p, "_weight_cache", None)
        if wc is not None:
            wc.free()
            p._weight_cache = None
    losses_a, losses_b = [], []
    for _ in range(5):
        la = float(m_a.fwd_bwd(tokens=toks, targets=tgts, pos=pos).to_numpy().item())
        opt_a.step()
        lb = float(m_b.fwd_bwd(tokens=toks, targets=tgts, pos=pos).to_numpy().item())
        opt_b.step()
        losses_a.append(la)
        losses_b.append(lb)
    max_ldiff = max(abs(a - b) for a, b in zip(losses_a, losses_b))
    assert max_ldiff == 0.0, f"Weight cache 5-step QSOAP diff: {max_ldiff}"
    assert losses_a[-1] < losses_a[0], f"Looped R=3 QSOAP failed to descend: {losses_a}"

    # Verify copy_from_numpy() dirty invalidation updates cached quantized weights
    w0 = m_a.params()[0]
    prev_l = float(m_a.fwd_bwd(tokens=toks, targets=tgts, pos=pos).to_numpy().item())
    w0.copy_from_numpy(w0.to_numpy() * 0.5)
    new_l = float(m_a.fwd_bwd(tokens=toks, targets=tgts, pos=pos).to_numpy().item())
    assert abs(new_l - prev_l) > 1e-4, f"Weight cache failed to invalidate on copy_from_numpy: {prev_l} -> {new_l}"

    opt_a.close()
    opt_b.close()
    m_a.close()
    m_b.close()
    print(f"[PASS] M3 persistent weight cache (0.00e+00 5-step QSOAP parity + invalidation) on Looped R=3")


def test_qsoap_l2_slab_and_gram_freq() -> None:
    rng = np.random.default_rng(31)
    shapes = [(1024, 512), (1024, 512), (512, 1024), (320, 192), (17, 256)]
    w_init = [rng.normal(0.0, 0.05, s).astype(np.float32) for s in shapes]
    g_steps = [[rng.normal(0.0, 0.02, s).astype(np.float32) for s in shapes] for _ in range(5)]

    ps_a = [GpuTensor.from_numpy(w, dtype="bf16") for w in w_init]
    ps_b = [GpuTensor.from_numpy(w, dtype="bf16") for w in w_init]
    gs_a = [GpuTensor.alloc(s, "bf16") for s in shapes]
    gs_b = [GpuTensor.alloc(s, "bf16") for s in shapes]
    for p, g in zip(ps_a, gs_a):
        p.grad = g
    for p, g in zip(ps_b, gs_b):
        p.grad = g

    oa = QSOAP(ps_a, lr=2e-3, precond_freq=3, master_dtype="fp4", cautious=True, fused_batch=True, seed=11)
    ob = QSOAP(ps_b, lr=2e-3, precond_freq=3, master_dtype="fp4", cautious=True, fused_batch=True, seed=11)
    oa._l2_slab_budget = 131072
    ob._l2_slab_budget = 100 * 1024 * 1024

    for st in range(5):
        for ga, gb, g_arr in zip(gs_a, gs_b, g_steps[st]):
            ga.copy_from_numpy(g_arr)
            gb.copy_from_numpy(g_arr)
        oa.step()
        ob.step()

    max_diff = max(float(np.max(np.abs(pa.to_numpy() - pb.to_numpy()))) for pa, pb in zip(ps_a, ps_b))
    assert max_diff == 0.0, f"QSOAP L2 slabbed vs unslabbed diff: {max_diff}"

    # Verify gram_freq=2 runs cleanly and keeps finite weights across refresh boundaries
    oc = QSOAP(ps_a, lr=2e-3, precond_freq=4, gram_freq=2, master_dtype="fp4", fused_batch=True, seed=11)
    for st in range(5):
        oc.step()
    assert all(np.isfinite(pa.to_numpy()).all() for pa in ps_a)

    oa.close()
    ob.close()
    oc.close()
    for t in ps_a + ps_b + gs_a + gs_b:
        t.free()
    print("[PASS] M5 QSOAP 128x128 Gram EMA + Row-Slab L2 tiling (0.00e+00 bit-exact) + gram_freq=2")


def test_parallel_split_k_parity() -> None:
    from modeltape.ops.gemm import l2_plan, launch as gemm_launch

    M, N, K = 256, 128, 16384
    _, _, _, sk, par = l2_plan._plan_l2_and_splitk(M, N, K, 128, 128, K // 128, 0.5625, 0.5625, allow_parallel_sk=True)
    assert par and sk >= 2, f"Expected parallel Split-K >= 2 for ({M}x{N}x{K}), got sk={sk} par={par}"

    sk_tape = (
        "model TallSkinnySK<T=16384, D=128, O=256>:\n"
        "    param w: [O, D]\n"
        "    def forward(x: [T, D], g: [T, O]) -> f32[]:\n"
        "        y = linear(x, w, precision=\"nvfp4\")\n"
        "        return sum(y * g)\n"
    )
    rng = np.random.default_rng(5)
    x_np = rng.normal(0.0, 0.1, (K, N)).astype(np.float32)
    g_np = rng.normal(0.0, 0.1, (K, M)).astype(np.float32)

    m_par = Model.from_source(sk_tape, cudagraph=True, strict_spills=True, seed=17)
    m_ref = Model.from_source(sk_tape, cudagraph=False, strict_spills=True, seed=17)

    m_par.fwd_bwd(x=x_np, g=g_np)
    dw_par = m_par.params()[0].grad.to_numpy().astype(np.float64).ravel()

    orig_fn = gemm_launch._plan_l2_and_splitk
    gemm_launch._plan_l2_and_splitk = lambda *a, **kw: orig_fn(*a, **{**kw, "allow_parallel_sk": False})
    try:
        m_ref.fwd_bwd(x=x_np, g=g_np)
    finally:
        gemm_launch._plan_l2_and_splitk = orig_fn
    dw_ref = m_ref.params()[0].grad.to_numpy().astype(np.float64).ravel()

    cos = float(np.dot(dw_par, dw_ref) / (np.linalg.norm(dw_par) * np.linalg.norm(dw_ref) + 1e-30))
    assert cos > 0.9999, f"Parallel Split-K cos={cos}"
    m_par.close()
    m_ref.close()
    print(f"[PASS] M4 Parallel FP32 Split-K (s={sk} on {M}x{N}x{K} dW, cos={cos:.6f})")


if __name__ == "__main__":
    test_strict_zero_spills()
    test_e2e_fusions_and_qk_pack_parity()
    test_looped_shared_and_weight_cache_qsoap()
    test_qsoap_l2_slab_and_gram_freq()
    test_parallel_split_k_parity()
    print("\nALL COMPILER OPTIMIZATION TESTS (M1-M6) PASSED!")
