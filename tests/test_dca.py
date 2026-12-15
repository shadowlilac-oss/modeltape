"""GB10 SM121A DeepCrossAttention (DCA / GRN-v3, arXiv:2502.06785) test & parity suite.

Tests:
  1. Strict 0B register spills across all 6 kernels in csrc/memory/dca_mix.cu.
  2. Exact FP64 NumPy forward + backward gradient parity across M=1, M=3 fast paths,
     general M=2, odd D=199, and wide D=5120 (>4096).
  3. End-to-end .tape model parity: fused dca_mix/dca_mix3 vs pure unfused .tape primitives,
     automatic sibling DCA_MIX fusion (3 separate dca_mix -> 1 single-read M=3 kernel),
     sliding-window list slicing hist[-W:], CUDA Graph replay, and QSOAP-H convergence.
"""

from __future__ import annotations

import numpy as np

from modeltape import Model
from modeltape.codegen.nvcc_cache import compile_csrc_file
from modeltape.ir.ops import OpKind
from modeltape.optim import QSOAP
from modeltape.runtime.cuda_driver import CudaDriver


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    x = a.astype(np.float64).ravel()
    y = b.astype(np.float64).ravel()
    return float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30))


def _bf16_round(arr: np.ndarray) -> np.ndarray:
    u32 = np.asarray(arr, dtype=np.float32).view(np.uint32)
    u32 = (u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return u32.view(np.float32)


def _make_single_dca_tape(K: int, M: int, D: int, T: int, b_per_ch: bool = False) -> str:
    h_params = "\n".join(f"    param h{k}: [{T}, {D}]" for k in range(K))
    w_decl = f"param w: [{D}]" if M == 1 else f"param w: [{M}, {D}]"
    if b_per_ch:
        b_decl = f"param b: [{K}, {D}]" if M == 1 else f"param b: [{M}, {K}, {D}]"
    else:
        b_decl = f"param b: [{K}]" if M == 1 else f"param b: [{M}, {K}]"
    g_params = "\n".join(f"    param g{m}: [{T}, {D}]" for m in range(M))
    h_list = ", ".join(f"h{k}" for k in range(K))
    if M == 1:
        body = (
            f"        y0 = dca_mix([{h_list}], w, b)\n"
            f"        return sum(y0 * g0)"
        )
    else:
        ys = ", ".join(f"y{m}" for m in range(M))
        terms = " + ".join(f"sum(y{m} * g{m})" for m in range(M))
        body = (
            f"        {ys} = dca_mix([{h_list}], w, b)\n"
            f"        return {terms}"
        )
    return f"""
model TestDCA:
{h_params}
    {w_decl}
    {b_decl}
{g_params}

    def forward() -> f32[]:
{body}
"""


def test_1_zero_spill_cubin() -> None:
    cubin = compile_csrc_file("memory/dca_mix.cu", strict_spills=True)
    max_spill = max((k.spill_stores + k.spill_loads for k in cubin.kernels), default=0)
    assert max_spill == 0, f"dca_mix.cu spilled {max_spill}B"
    max_regs = max((k.regs for k in cubin.kernels), default=0)
    print(f"[PASS] dca_mix.cu compiled ({len(cubin.kernels)} kernels, max_spill=0B, max_regs={max_regs})")
    for k in cubin.kernels:
        print(f"       {k.name:30s} regs={k.regs:3d} smem={k.smem_bytes:5d}B spill={k.spill_stores + k.spill_loads}B")


def test_2_fp64_exact_fwd_bwd_parity() -> None:
    rng = np.random.default_rng(2502)
    cases = [
        ("m1_fast",      64, 1,  8,  256, False),
        ("m3_fast",      64, 3, 12,  256, False),
        ("m3_qwen4b_d",  32, 3,  6, 2560, False),
        ("m2_general",   48, 2,  5,  256, False),
        ("odd_d_gen",    48, 3,  4,  199, False),
        ("wide_d_gen",   16, 1,  4, 5120, False),
        ("m1_perch",     64, 1,  4,  256, True),
        ("m3_perch_4b",  64, 3,  4, 2560, True),
        ("odd_perch",    48, 3,  4,  199, True),
        ("wide_perch",   16, 1,  4, 5120, True),
    ]
    for label, T, M, K, D, b_per_ch in cases:
        src = _make_single_dca_tape(K, M, D, T, b_per_ch=b_per_ch)
        m = Model.from_source(src, cudagraph=True)
        pdict = m.param_dict()

        hs = [_bf16_round(rng.normal(0.0, 0.3, size=(T, D))) for _ in range(K)]
        w_np = _bf16_round(rng.normal(0.0, 0.2 / np.sqrt(D), size=(D,) if M == 1 else (M, D)))
        if b_per_ch:
            b_shape = (K, D) if M == 1 else (M, K, D)
        else:
            b_shape = (K,) if M == 1 else (M, K)
        b_np = _bf16_round(rng.normal(1.0, 0.2, size=b_shape))
        gs = [_bf16_round(rng.normal(0.0, 0.25, size=(T, D))) for _ in range(M)]

        for k in range(K):
            pdict[f"h{k}"].copy_from_numpy(hs[k])
        pdict["w"].copy_from_numpy(w_np)
        pdict["b"].copy_from_numpy(b_np)
        for mi in range(M):
            pdict[f"g{mi}"].copy_from_numpy(gs[mi])

        loss_gpu = float(m.fwd_bwd().item())
        # Replay once under CUDA Graph to prove replay bit-exactness
        loss_gpu2 = float(m.fwd_bwd().item())
        assert abs(loss_gpu - loss_gpu2) < 1e-5, f"{label}: CUDA graph replay drift {loss_gpu} vs {loss_gpu2}"

        # Exact FP64 NumPy reference
        H64 = [h.astype(np.float64) for h in hs]
        W64 = w_np.astype(np.float64).reshape(M, D)
        G64 = [g.astype(np.float64) for g in gs]

        loss_ref = 0.0
        dH_ref = [np.zeros((T, D), dtype=np.float64) for _ in range(K)]
        dW_ref = np.zeros((M, D), dtype=np.float64)
        if b_per_ch:
            B64 = b_np.astype(np.float64).reshape(M, K, D)
            dB_ref = np.zeros((M, K, D), dtype=np.float64)
        else:
            B64 = b_np.astype(np.float64).reshape(M, K)
            dB_ref = np.zeros((M, K), dtype=np.float64)

        for mi in range(M):
            ym = np.zeros((T, D), dtype=np.float64)
            for k in range(K):
                z = H64[k] @ W64[mi]                          # [T]
                r = np.maximum(0.0, z)                        # [T]
                gm = np.sum(G64[mi] * H64[k], axis=-1)        # [T]
                sm = np.where(z > 0.0, gm, 0.0)               # [T]
                dW_ref[mi] += sm @ H64[k]
                if b_per_ch:
                    a = B64[mi, k][None, :] + r[:, None]      # [T, D]
                    ym += a * H64[k]
                    dB_ref[mi, k] += np.sum(G64[mi] * H64[k], axis=0)
                    dH_ref[k] += a * G64[mi] + sm[:, None] * W64[mi][None, :]
                else:
                    a = B64[mi, k] + r                        # [T]
                    ym += a[:, None] * H64[k]
                    dB_ref[mi, k] += np.sum(gm)
                    dH_ref[k] += a[:, None] * G64[mi] + sm[:, None] * W64[mi][None, :]
            loss_ref += float(np.sum(ym * G64[mi]))

        loss_abs_scale = sum(float(np.sum(np.abs(G64[mi]) * np.sum([np.abs(H64[k]) for k in range(K)], axis=0))) for mi in range(M))
        rel_l = abs(loss_gpu - loss_ref) / max(abs(loss_ref), 0.1 * loss_abs_scale, 1e-6)
        assert rel_l < 1.5e-2, f"{label}: loss mismatch gpu={loss_gpu:.5f} ref={loss_ref:.5f} (rel={rel_l:.5f})"

        min_cos = 1.0
        for k in range(K):
            c = _cos(pdict[f"h{k}"].grad.to_numpy(), dH_ref[k])
            min_cos = min(min_cos, c)
            assert c > 0.999, f"{label}: dH[{k}] cos={c:.6f}"
        cw = _cos(pdict["w"].grad.to_numpy(), dW_ref.reshape(w_np.shape))
        cb = _cos(pdict["b"].grad.to_numpy(), dB_ref.reshape(b_np.shape))
        min_cos = min(min_cos, cw, cb)
        assert cw > 0.998, f"{label}: dW cos={cw:.6f}"
        assert cb > 0.999, f"{label}: dB cos={cb:.6f}"
        print(f"  [OK] {label:12s} (T={T}, M={M}, K={K}, D={D}, per_ch={int(b_per_ch)}) | rel_loss={rel_l:.2e} | min_grad_cos={min_cos:.6f}")
        m.close()

    print("[PASS] FP64 exact forward + backward parity across all fast, general, and per-channel GRN-v3 DCA paths!")


_DCA_PACKED_TAPE = """
block DCABlock<K=1, D=64, H=4, H_kv=2, Dh=16, F=128>:
    param w_dca_qkv: [3, D]
    param b_dca_qkv: [3, K]  init="ones"
    param w_dca_ffn: [D]
    param b_dca_ffn: [K + 1] init="ones"
    param w_n1: [D] init="ones"
    param w_q:  [H * Dh, D]
    param w_k:  [H_kv * Dh, D]
    param w_v:  [H_kv * Dh, D]
    param w_o:  [D, H * Dh]
    param w_n2: [D] init="ones"
    param w_g:  [F, D]
    param w_u:  [F, D]
    param w_d:  [D, F]

    def forward(hist, pos: i32[T]) -> ([T, D], [T, D]):
        q_in, k_in, v_in = dca_mix3(hist, w_dca_qkv, b_dca_qkv)
        q = rope(linear(rmsnorm(q_in, w_n1), w_q).view(T, H, Dh), pos)
        k = rope(linear(rmsnorm(k_in, w_n1), w_k).view(T, H_kv, Dh), pos)
        v = linear(rmsnorm(v_in, w_n1), w_v).view(T, H_kv, Dh)
        a_out = linear(attn(q, k, v, causal=true).view(T, H * Dh), w_o)
        ffn_in = dca_mix(hist + [a_out], w_dca_ffn, b_dca_ffn)
        h = rmsnorm(ffn_in, w_n2)
        f_out = linear(silu(linear(h, w_g)) * linear(h, w_u), w_d)
        return a_out, f_out

model MiniDCAPacked<L=3, V=64, D=64, H=4, H_kv=2, Dh=16, F=128, T=32>:
    param w_tok: [V, D]
    param w_out: [D] init="ones"
    param w_lm:  [V, D]
    param w_dca_fin: [D]
    param b_dca_fin: [2 * L + 1] init="ones"
    layers = [DCABlock<K=2 * i + 1, D=D, H=H, H_kv=H_kv, Dh=Dh, F=F>() for i in 0..L]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T]) -> f32[]:
        hist = [embed(tokens, w_tok)]
        for layer in layers:
            a_out, f_out = layer(hist, pos)
            hist = hist + [a_out, f_out]
        x = rmsnorm(dca_mix(hist, w_dca_fin, b_dca_fin), w_out)
        return ce(x, w_lm, targets)
"""

_DCA_SPLIT_AUTO_TAPE = """
block DCASplitBlock<K=1, D=64, H=4, H_kv=2, Dh=16, F=128>:
    param w_dq: [D] init="zeros"
    param b_dq: [K] init="ones"
    param w_dk: [D] init="zeros"
    param b_dk: [K] init="ones"
    param w_dv: [D] init="zeros"
    param b_dv: [K] init="ones"
    param w_n1: [D] init="ones"
    param w_q:  [H * Dh, D]
    param w_k:  [H_kv * Dh, D]
    param w_v:  [H_kv * Dh, D]
    param w_o:  [D, H * Dh]

    def forward(hist, pos: i32[T]) -> [T, D]:
        // Three separate dca_mix calls on the same hist -> fuse_macro auto-merges into 1 M=3 single-read op!
        q_in = dca_mix(hist, w_dq, b_dq)
        k_in = dca_mix(hist, w_dk, b_dk)
        v_in = dca_mix(hist, w_dv, b_dv)
        q = rope(linear(rmsnorm(q_in, w_n1), w_q, "bf16").view(T, H, Dh), pos)
        k = rope(linear(rmsnorm(k_in, w_n1), w_k, "bf16").view(T, H_kv, Dh), pos)
        v = linear(rmsnorm(v_in, w_n1), w_v, "bf16").view(T, H_kv, Dh)
        return linear(attn(q, k, v, causal=true, precision="bf16").view(T, H * Dh), w_o, "bf16")

model MiniDCASplitWindow<L=4, W=3, V=64, D=64, H=4, H_kv=2, Dh=16, T=32>:
    param w_tok: [V, D]
    param w_out: [D] init="ones"
    param w_lm:  [V, D]
    layers = [
        DCASplitBlock<K=i + 1, D=D, H=H, H_kv=H_kv, Dh=Dh>()
        if (i + 1 <= W)
        else DCASplitBlock<K=W, D=D, H=H, H_kv=H_kv, Dh=Dh>()
        for i in 0..L
    ]

    def forward(tokens: i32[T], targets: i32[T], pos: i32[T]) -> f32[]:
        hist = [embed(tokens, w_tok)]
        for layer in layers:
            a_out = layer(hist, pos)
            hist = (hist + [a_out])[-W:]
        x = rmsnorm(hist[-1], w_out)
        return ce(x, w_lm, targets)
"""


_DCA_UNFUSED_PRIM_TAPE = """
fn dca_unfused(hist, w, b):
    bs = split(b, [1, 1, 1, 1], dim=0)
    h0 = hist[0]
    a0 = bs[0] + relu(sum(h0 * w, dim=-1, keepdim=true))
    out = a0 * h0
    for k in 1..4:
        hk = hist[k]
        ak = bs[k] + relu(sum(hk * w, dim=-1, keepdim=true))
        out = out + ak * hk
    return out

model TestUnfusedPrimDCA:
    param h0: [32, 64]
    param h1: [32, 64]
    param h2: [32, 64]
    param h3: [32, 64]
    param w: [64]
    param b: [4]
    param g0: [32, 64]

    def forward() -> f32[]:
        y = dca_unfused([h0, h1, h2, h3], w, b)
        return sum(y * g0)
"""


def test_3_e2e_auto_fusion_windowing_and_convergence() -> None:
    rng = np.random.default_rng(909)
    batch = {
        "tokens": rng.integers(0, 64, size=(32,), dtype=np.int32),
        "targets": rng.integers(0, 64, size=(32,), dtype=np.int32),
        "pos": np.arange(32, dtype=np.int32),
    }

    # 3a. Verify pure unfused .tape primitives vs fused dca_mix() parity (fwd + all bwd grads)!
    m_prim = Model.from_source(_DCA_UNFUSED_PRIM_TAPE, cudagraph=False, seed=31)
    m_fast = Model.from_source(_make_single_dca_tape(K=4, M=1, D=64, T=32), cudagraph=True, seed=31)
    for pname in m_prim.param_dict():
        arr = _bf16_round(rng.normal(0.0, 0.25, size=m_prim.param_dict()[pname].shape))
        if pname == "b":
            arr = _bf16_round(rng.normal(1.0, 0.2, size=(4,)))
        m_prim.param_dict()[pname].copy_from_numpy(arr)
        m_fast.param_dict()[pname].copy_from_numpy(arr)
    lp = float(m_prim.fwd_bwd().item())
    lf0 = float(m_fast.fwd_bwd().item())
    assert abs(lp - lf0) / (abs(lp) + 1e-6) < 1e-2, f"Unfused primitive vs fused dca_mix loss diff: {lp} vs {lf0}"
    for pname in m_prim.param_dict():
        gp = m_prim.param_dict()[pname].grad.to_numpy()
        gf0 = m_fast.param_dict()[pname].grad.to_numpy()
        c = _cos(gp, gf0)
        assert c > 0.999, f"Unfused primitive vs fused dca_mix grad mismatch on {pname}: cos={c:.6f}"
    m_prim.close()
    m_fast.close()

    # 3b. Verify auto sibling fusion (3 separate dca_mix -> 1 M=3 DCA_MIX) + sliding-window hist[-W:] parity!
    m_fused = Model.from_source(_DCA_SPLIT_AUTO_TAPE, cudagraph=True, enable_fusion=True, seed=55)
    m_unfused = Model.from_source(_DCA_SPLIT_AUTO_TAPE, cudagraph=False, enable_fusion=False, seed=55)
    fused_dca_nodes = [nd for nd in m_fused.graph.nodes if nd.op == OpKind.DCA_MIX]
    unfused_dca_nodes = [nd for nd in m_unfused.graph.nodes if nd.op == OpKind.DCA_MIX]
    assert len(unfused_dca_nodes) == 12, f"Expected 12 unfused DCA_MIX nodes, got {len(unfused_dca_nodes)}"
    assert len(fused_dca_nodes) == 4, f"Expected 4 auto-fused M=3 DCA_MIX nodes, got {len(fused_dca_nodes)}"
    for nd in fused_dca_nodes:
        assert nd.attrs["dca_heads"] == 3 and nd.attrs["dca_head_counts"] == [1, 1, 1]

    # Perturb w_dq/w_dk/w_dv away from zero so ReLU branches are active and tested!
    for pname in m_fused.param_dict():
        if any(s in pname for s in ("w_dq", "w_dk", "w_dv")):
            arr = _bf16_round(rng.normal(0.0, 0.1, size=m_fused.param_dict()[pname].shape))
            m_fused.param_dict()[pname].copy_from_numpy(arr)
            m_unfused.param_dict()[pname].copy_from_numpy(arr)

    lf = float(m_fused.fwd_bwd(**batch).item())
    lu = float(m_unfused.fwd_bwd(**batch).item())
    assert abs(lf - lu) < 2e-3, f"Auto-fused vs unfused DCA loss diff: {lf} vs {lu}"
    checked_active = 0
    for pname in m_fused.param_dict():
        gf = m_fused.param_dict()[pname].grad.to_numpy()
        gu = m_unfused.param_dict()[pname].grad.to_numpy()
        nf, nu = float(np.linalg.norm(gf)), float(np.linalg.norm(gu))
        # Note: layers.0 has K=1 feeding RMSNorm (scale-invariant -> exact grad is O(eps) ~ 1e-6).
        if max(nf, nu) < 1e-3:
            max_diff = float(np.max(np.abs(gf - gu)))
            assert max_diff < 2e-4, f"Near-zero grad mismatch on {pname}: max_diff={max_diff:.3e}"
        else:
            c = _cos(gf, gu)
            ratio = nf / (nu + 1e-30)
            assert c > 0.999 and abs(ratio - 1.0) < 0.01, (
                f"Auto-fused vs unfused DCA grad mismatch on {pname}: cos={c:.6f} ratio={ratio:.5f}"
            )
            checked_active += 1
    assert checked_active >= 24, f"Expected >=24 active gradients checked, got {checked_active}"
    m_fused.close()
    m_unfused.close()

    # 3c. Full-depth packed DCA model: verify fused in-place BWD_DCA_MIX GRAD_ACCUM parity + QSOAP convergence!
    m_dca = Model.from_source(_DCA_PACKED_TAPE, cudagraph=True, enable_fusion=True, seed=77)
    m_dca_ref = Model.from_source(_DCA_PACKED_TAPE, cudagraph=False, enable_fusion=False, seed=77)
    folded_ks = sum(
        len(nd.attrs.get("_dca_accum_ks", ()))
        for nd in m_dca.graph.nodes
        if nd.op == OpKind.BWD_DCA_MIX
    )
    ga_fused = sum(1 for nd in m_dca.graph.nodes if nd.op == OpKind.GRAD_ACCUM)
    ga_unfused = sum(1 for nd in m_dca_ref.graph.nodes if nd.op == OpKind.GRAD_ACCUM)
    assert folded_ks >= 15, f"Expected >=15 BWD_DCA_MIX in-place accum folds, got {folded_ks}"
    assert ga_fused <= ga_unfused - 15, f"Expected GRAD_ACCUM drop >=15, got {ga_unfused} -> {ga_fused}"

    l_df = float(m_dca.fwd_bwd(**batch).item())
    l_du = float(m_dca_ref.fwd_bwd(**batch).item())
    assert abs(l_df - l_du) < 2e-3, f"Full-depth fused vs unfused DCA loss diff: {l_df} vs {l_du}"
    for pname in m_dca.param_dict():
        gf = m_dca.param_dict()[pname].grad.to_numpy()
        gu = m_dca_ref.param_dict()[pname].grad.to_numpy()
        nf, nu = float(np.linalg.norm(gf)), float(np.linalg.norm(gu))
        if max(nf, nu) < 1e-3:
            assert float(np.max(np.abs(gf - gu))) < 5e-4, f"Small grad mismatch on {pname}"
        else:
            c = _cos(gf, gu)
            ratio = nf / (nu + 1e-30)
            assert c > 0.998 and abs(ratio - 1.0) < 0.02, (
                f"Full-depth BWD_DCA_MIX accum parity failed on {pname}: cos={c:.6f} ratio={ratio:.5f}"
            )
    m_dca_ref.close()

    opt = QSOAP(m_dca.params(), lr=0.02, wd=0.01, master_dtype="fp4", hyperball=True, seed=123)
    # Verify w_dca_qkv and b_dca_qkv actually received gradients and updated!
    w_before = m_dca.param_dict()["layers.2.w_dca_qkv"].to_numpy().copy()
    b_before = m_dca.param_dict()["layers.2.b_dca_qkv"].to_numpy().copy()
    loss0 = float(m_dca.fwd_bwd(**batch).item())
    for _ in range(12):
        m_dca.fwd_bwd(**batch)
        opt.step()
    loss1 = float(m_dca.fwd_bwd(**batch).item())
    assert loss1 < loss0 - 0.5, f"MiniDCAPacked + QSOAP-H failed to converge: {loss0:.4f} -> {loss1:.4f}"
    assert np.linalg.norm(m_dca.param_dict()["layers.2.w_dca_qkv"].to_numpy() - w_before) > 1e-4
    assert np.linalg.norm(m_dca.param_dict()["layers.2.b_dca_qkv"].to_numpy() - b_before) > 1e-4
    opt.close()
    m_dca.close()
    print(
        f"[PASS] E2E DCA auto-fusion (12->4 M=3), BWD_DCA_MIX accum fold ({ga_unfused}->{ga_fused} GRAD_ACCUM, "
        f"{folded_ks} folded), sliding-window hist[-W:], and convergence ({loss0:.3f} -> {loss1:.3f})!"
    )


if __name__ == "__main__":
    CudaDriver.get()
    test_1_zero_spill_cubin()
    test_2_fp64_exact_fwd_bwd_parity()
    test_3_e2e_auto_fusion_windowing_and_convergence()
    print("\nALL DCA TESTS PASSED!")
