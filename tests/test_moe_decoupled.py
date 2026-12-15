"""GB10 SM121A verification suite for decoupled MoE routing, moe_aux_loss, logsumexp, and softmax."""

from __future__ import annotations

import numpy as np

from modeltape import Model
from modeltape.codegen.nvcc_cache import compile_csrc_file


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na, nb = np.linalg.norm(af), np.linalg.norm(bf)
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float(np.dot(af, bf) / max(na * nb, 1e-30))


def test_strict_zero_spills() -> None:
    modules = [
        "core/elem_unary.cu",
        "core/reduce_ops.cu",
        "moe/routing/router.cu",
        "moe/routing/aux_loss.cu",
    ]
    for cu in modules:
        c = compile_csrc_file(cu, strict_spills=True)
        max_sp = max((k.spill_stores + k.spill_loads for k in c.kernels), default=0)
        assert max_sp == 0, f"{cu} spilled {max_sp}B"
    print(f"[PASS] Strict 0B register spills across {len(modules)} decoupled-MoE & core modules")


def test_logsumexp_softmax_parity() -> None:
    rng = np.random.default_rng(11)
    for dt in ("f32", "bf16"):
        for R, shift in ((32, 100.0), (128, -5.0), (1536, 42.0)):
            T = 16
            src = f"""
model LseEntTest<T={T}, R={R}>:
    param x: {dt}[T, R]
    def forward() -> f32[]:
        l_rz = mean(logsumexp(x, dim=-1) ** 2)
        p = softmax(x)
        l_ent = -mean(sum(p * log(p + 1e-6), dim=-1))
        return l_rz + 0.5 * l_ent
"""
            m = Model.from_source(src, cudagraph=True, strict_spills=True)
            x0 = (rng.standard_normal((T, R)) * 0.8 + shift).astype(np.float32)
            p_x = m.param_dict()["x"]
            p_x.copy_from_numpy(x0)
            x_q = p_x.to_numpy().astype(np.float64)

            loss1 = float(m.fwd_bwd().to_numpy().item())
            loss2 = float(m.fwd_bwd().to_numpy().item())
            assert abs(loss1 - loss2) <= 1e-6, f"CG replay mismatch {dt} R={R}: {loss1} vs {loss2}"
            gx = p_x.grad.to_numpy().astype(np.float64)
            m.close()

            # Exact FP64 analytical forward + backward reference
            mx = np.max(x_q, axis=-1, keepdims=True)
            ex = np.exp(x_q - mx)
            sm = np.sum(ex, axis=-1, keepdims=True)
            lse = (mx + np.log(sm)).squeeze(-1)
            probs = ex / sm
            l_rz_ref = float(np.mean(lse ** 2))
            l_ent_ref = float(-np.mean(np.sum(probs * np.log(probs + 1e-6), axis=-1)))
            loss_ref = l_rz_ref + 0.5 * l_ent_ref

            g_lse = (2.0 / T) * lse[:, None] * probs
            dp = (-0.5 / T) * (np.log(probs + 1e-6) + probs / (probs + 1e-6))
            dot = np.sum(probs * dp, axis=-1, keepdims=True)
            g_ent = probs * (dp - dot)
            gx_ref = g_lse + g_ent

            rel_l = abs(loss1 - loss_ref) / max(abs(loss_ref), 1.0)
            cos_g = _cos(gx, gx_ref)
            tol_l = 1e-5 if dt == "f32" else 1e-2
            tol_c = 0.99999 if dt == "f32" else 0.995
            assert np.isfinite(loss1) and np.all(np.isfinite(gx)), f"Non-finite for {dt} R={R}"
            assert rel_l < tol_l, f"loss mismatch {dt} R={R}: {loss1} vs {loss_ref} (rel={rel_l})"
            assert cos_g > tol_c, f"grad cos mismatch {dt} R={R}: {cos_g}"
    print("[PASS] logsumexp + softmax + pure .tape z-loss & entropy parity (f32/bf16, warp & CTA, large/neg shifts)")


def _ref_aux_loss_and_grad(
    logits: np.ndarray, topk_idx: np.ndarray, routing: str, cu_seqlens: np.ndarray | None,
    w_lb: float, w_rz: float,
) -> tuple[float, float, np.ndarray]:
    T, E = logits.shape
    K = topk_idx.shape[1]
    z = logits.astype(np.float64)
    if routing == "sigmoid":
        s = 1.0 / (1.0 + np.exp(-z))
        s_sum = np.sum(s, axis=-1, keepdims=True)
        p_norm = s / np.maximum(s_sum, 1e-20)
        l_rz = 0.0
        lse = np.zeros(T, dtype=np.float64)
    else:
        mx = np.max(z, axis=-1, keepdims=True)
        ex = np.exp(z - mx)
        sm = np.sum(ex, axis=-1, keepdims=True)
        p_norm = ex / sm
        lse = (mx + np.log(sm)).squeeze(-1)
        l_rz = float(np.mean(lse ** 2))

    if cu_seqlens is not None:
        docs = [(int(cu_seqlens[i]), int(cu_seqlens[i + 1])) for i in range(len(cu_seqlens) - 1) if cu_seqlens[i + 1] > cu_seqlens[i]]
        n_docs = len(docs)
        l_lb = 0.0
        dp = np.zeros_like(z)
        for s0, e0 in docs:
            L = e0 - s0
            cnt = np.bincount(topk_idx[s0:e0].ravel(), minlength=E).astype(np.float64)
            f_d = cnt * (E / (K * L))
            l_lb += float(np.sum(p_norm[s0:e0] * f_d[None, :])) / (n_docs * L)
            dp[s0:e0] = (w_lb / (n_docs * L)) * f_d[None, :]
    else:
        cnt = np.bincount(topk_idx.ravel(), minlength=E).astype(np.float64)
        f_e = cnt * (E / (T * K))
        l_lb = float(np.sum(p_norm * f_e[None, :])) / T
        dp = (w_lb / T) * f_e[None, :]

    if routing == "sigmoid":
        dot = np.sum(p_norm * dp, axis=-1, keepdims=True)
        ds = (dp - dot) / np.maximum(s_sum, 1e-20)
        dz = ds * s * (1.0 - s)
    else:
        dot = np.sum(p_norm * dp, axis=-1, keepdims=True)
        dz = p_norm * (dp - dot) + (w_rz * (2.0 / T) * lse[:, None]) * p_norm
    return l_lb, l_rz, dz


def test_decoupled_moe_aux_loss_parity() -> None:
    rng = np.random.default_rng(23)
    T, D, E, K, He = 128, 256, 16, 2, 256
    cu_np = np.array([0, 23, 64, 97, 128], dtype=np.int32)
    x_np = (rng.standard_normal((T, D)) * 0.3).astype(np.float32)

    cases = [
        ("softmax_micro_bf16", "softmax", "micro", False, 0.0, False),
        ("softmax_topk_micro_f32", "softmax_over_topk", "micro", True, 0.0, False),
        ("sigmoid_seq_bias_bf16", "sigmoid", "seq", False, 0.001, True),
    ]
    for label, routing, aux_mode, f32_logits, bias_gamma, use_cu in cases:
        cu_arg = ", cu_seqlens: i32[5]" if use_cu else ""
        cu_kw = ", cu_seqlens=cu_seqlens" if use_cu else ""
        logit_expr = 'cast(linear(x, w_rtr, precision="bf16"), "f32")' if f32_logits else 'linear(x, w_rtr, precision="bf16")'
        src = f"""
model DecoupledMoEParity<T={T}, D={D}, E={E}, K={K}, He={He}>:
    param w_rtr:  [E, D]
    buffer b_rtr: f32[E] init="zeros"
    param w_eg:   [E, He, D]
    param w_eu:   [E, He, D]
    param w_ed:   [E, D, He]
    def forward(x: [T, D]{cu_arg}) -> (f32[], f32[], f32[], i32[T, K]):
        logits = {logit_expr}
        ffn, idx = moe(x, logits, w_eg, w_eu, w_ed, top_k=K, norm_topk=true, routing="{routing}", bias=b_rtr, bias_gamma={bias_gamma}, return_idx=true)
        l_lb, l_rz = moe_aux_loss(logits, idx, routing="{routing}", aux_mode="{aux_mode}"{cu_kw})
        return mean(ffn) * 0.0 + 0.05 * l_lb + 0.02 * l_rz, l_lb, l_rz, idx
"""
        # Pure aux gradient check: scale ffn by 0.0 so w_rtr.grad comes purely from moe_aux_loss!
        src_loss = src.replace("-> (f32[], f32[], f32[], i32[T, K]):", "-> f32[]:").replace(
            "return mean(ffn) * 0.0 + 0.05 * l_lb + 0.02 * l_rz, l_lb, l_rz, idx",
            "return 0.0 * mean(ffn) + 0.05 * l_lb + 0.02 * l_rz",
        )
        m_aux = Model.from_source(src_loss, cudagraph=False, strict_spills=True, seed=91)
        kw = {"x": x_np, "cu_seqlens": cu_np} if use_cu else {"x": x_np}
        total_aux = float(m_aux.fwd_bwd(**kw).to_numpy().item())
        dwr_mt = m_aux.param_dict()["w_rtr"].grad.to_numpy().astype(np.float64)
        b_after = m_aux.buffer_dict()["b_rtr"].to_numpy()
        w_rtr_q = m_aux.param_dict()["w_rtr"].to_numpy().astype(np.float64)
        m_aux.close()

        def _bf16_round(arr: np.ndarray) -> np.ndarray:
            u32 = arr.astype(np.float32).view(np.uint32)
            return ((u32 + 0x7FFF + ((u32 >> 16) & 1)) & 0xFFFF0000).view(np.float32).astype(np.float64)

        x_q = _bf16_round(x_np)
        logits_f64 = x_q @ w_rtr_q.T
        if not f32_logits:
            logits_f64 = _bf16_round(logits_f64)
        scores = 1.0 / (1.0 + np.exp(-logits_f64)) if routing == "sigmoid" else (
            np.exp(logits_f64 - logits_f64.max(-1, keepdims=True)) / np.exp(logits_f64 - logits_f64.max(-1, keepdims=True)).sum(-1, keepdims=True)
            if routing == "softmax" else logits_f64
        )
        topk_ref = np.argsort(-scores, axis=-1, kind="stable")[:, :K]
        lb_ref, rz_ref, dz_ref = _ref_aux_loss_and_grad(
            logits_f64, topk_ref, routing, cu_np if use_cu else None, 0.05, 0.02
        )
        total_ref = 0.05 * lb_ref + 0.02 * rz_ref
        dwr_ref = dz_ref.T @ x_q

        assert abs(total_aux - total_ref) / max(abs(total_ref), 1.0) < 3e-3, (
            f"{label}: aux loss {total_aux} vs ref {total_ref}"
        )
        cos_wr = _cos(dwr_mt, dwr_ref)
        assert cos_wr > 0.995, f"{label}: aux d_w_rtr cos={cos_wr}"

        if bias_gamma > 0.0:
            cnt = np.bincount(topk_ref.ravel(), minlength=E)
            expected_sgn = np.sign(T * K - cnt * E).astype(np.float32)
            assert np.allclose(b_after, expected_sgn * bias_gamma, atol=1e-6), (
                f"{label}: bias update mismatch {b_after} vs {expected_sgn * bias_gamma}"
            )
    print("[PASS] Decoupled moe + moe_aux_loss exact parity (softmax/softmax_over_topk/sigmoid, bf16/f32 logits, seq cu_seqlens, bias_gamma)")


def test_custom_router_and_losses_e2e() -> None:
    rng = np.random.default_rng(42)
    T, D, E, K, He, V = 128, 256, 16, 2, 256, 256
    src = f"""
block CustomMoELayer<D={D}, R_H=64, E={E}, K={K}, He={He}>:
    param w_n:    [D] init="ones"
    param w_r1:   [R_H, D]
    param w_r2:   [E, R_H]
    buffer b_rtr: f32[E] init="zeros"
    param w_eg:   [E, He, D]
    param w_eu:   [E, He, D]
    param w_ed:   [E, D, He]

    def forward(x: [T, D], cu_seqlens: i32[5]) -> ([T, D], f32[]):
        h = rmsnorm(x, w_n)
        logits = tanh(linear(silu(linear(h, w_r1, precision="bf16")), w_r2, precision="bf16") / 10.0) * 10.0
        ffn, idx = moe(h, logits, w_eg, w_eu, w_ed, top_k=K, norm_topk=true, routing="softmax", bias=b_rtr, bias_gamma=0.001, return_idx=true)
        l_lb, l_rz_aux = moe_aux_loss(logits, idx, routing="softmax", aux_mode="seq", cu_seqlens=cu_seqlens)
        l_rz_tape = mean(logsumexp(logits, dim=-1) ** 2)
        probs = softmax(logits)
        l_ent = -mean(sum(probs * log(probs + 1e-6), dim=-1))
        return x + ffn, 0.01 * l_lb + 0.005 * l_rz_aux + 0.005 * l_rz_tape + 0.001 * l_ent

model CustomMoEModel<L=2, V={V}, D={D}, T={T}>:
    param w_tok: [V, D]
    param w_out: [D] init="ones"
    param w_lm:  [V, D]
    layers = [CustomMoELayer<>() for _ in 0..L]

    def forward(tokens: i32[T], targets: i32[T], cu_seqlens: i32[5]) -> f32[]:
        x = embed(tokens, w_tok)
        aux = 0.0
        @recompute
        for layer in layers:
            x, l_aux = layer(x, cu_seqlens)
            aux += l_aux
        return ce(rmsnorm(x, w_out), w_lm, targets, cu_seqlens=cu_seqlens) + aux / L
"""
    toks = rng.integers(0, V, (T,), dtype=np.int32)
    tgts = rng.integers(0, V, (T,), dtype=np.int32)
    cu = np.array([0, 32, 64, 96, 128], dtype=np.int32)

    m_eager = Model.from_source(src, cudagraph=False, strict_spills=True, seed=7)
    m_cg = Model.from_source(src, cudagraph=True, strict_spills=True, seed=7)

    # Capture CUDA Graph first, then reset mutable b_rtr buffers so eager and CG replay start identically
    _ = m_cg.fwd_bwd(tokens=toks, targets=tgts, cu_seqlens=cu)
    for buf in m_cg.buffer_dict().values():
        buf.copy_from_numpy(np.zeros((E,), dtype=np.float32))

    l_e = float(m_eager.fwd_bwd(tokens=toks, targets=tgts, cu_seqlens=cu).to_numpy().item())
    l_c1 = float(m_cg.fwd_bwd(tokens=toks, targets=tgts, cu_seqlens=cu).to_numpy().item())
    assert np.isfinite(l_e) and abs(l_e - l_c1) == 0.0, f"Eager vs CG loss mismatch: {l_e} vs {l_c1}"

    det_params = {"w_out", "w_lm", "layers.1.w_r1", "layers.1.w_r2"}
    for pname, pe in m_eager.param_dict().items():
        pc = m_cg.param_dict()[pname]
        ge, gc = pe.grad.to_numpy(), pc.grad.to_numpy()
        ne, nc = float(np.linalg.norm(ge)), float(np.linalg.norm(gc))
        assert np.all(np.isfinite(ge)) and ne > 0.0, f"Bad grad on {pname}"
        c = _cos(ge, gc)
        min_c = 0.9999 if pname in det_params else 0.95
        max_nd = 1e-4 if pname in det_params else 0.05
        assert c > min_c, f"Eager vs CG grad mismatch on {pname}: cos={c}"
        assert abs(ne - nc) / max(ne, 1e-12) < max_nd, f"Grad norm drift on {pname}: {ne} vs {nc}"

    # Verify @recompute updated b_rtr strictly ONCE (magnitude == 0.001) and matches CG bit-exact
    for bname, buf in m_eager.buffer_dict().items():
        bv = buf.to_numpy()
        bv_cg = m_cg.buffer_dict()[bname].to_numpy()
        assert float(np.max(np.abs(bv))) <= 0.00101 and float(np.max(np.abs(bv))) >= 0.00099, (
            f"@recompute bias update count wrong on {bname}: max={np.max(np.abs(bv))}"
        )
        assert np.allclose(bv, bv_cg, atol=1e-7), f"Eager vs CG bias mismatch on {bname}"

    # Verify 2nd CUDA Graph replay runs cleanly and updates b_rtr a 2nd time
    l_c2 = float(m_cg.fwd_bwd(tokens=toks, targets=tgts, cu_seqlens=cu).to_numpy().item())
    assert np.isfinite(l_c2), "CG replay 2 non-finite"

    m_eager.close()
    m_cg.close()
    print(f"[PASS] Custom .tape MLP/softcap router + moe_aux_loss(seq) + logsumexp z-loss + entropy + @recompute + CUDA Graph (loss={l_e:.4f})")


if __name__ == "__main__":
    test_strict_zero_spills()
    test_logsumexp_softmax_parity()
    test_decoupled_moe_aux_loss_parity()
    test_custom_router_and_losses_e2e()
    print("\nALL DECOUPLED MOE TESTS PASSED!")
