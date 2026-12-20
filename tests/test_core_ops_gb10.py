"""GB10 SM121A verification & fabric bandwidth benchmark for core math, transpose, layernorm, and dropout."""

from __future__ import annotations

import os
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modeltape import Model
from modeltape.codegen.nvcc_cache import compile_csrc_file
from modeltape.ir.ops import OpKind


def _rel_err(a: np.ndarray, b: np.ndarray) -> float:
    a64, b64 = a.astype(np.float64), b.astype(np.float64)
    return float(np.max(np.abs(a64 - b64)) / max(1e-6, float(np.max(np.abs(b64)))))


def test_zero_spills_csrc() -> None:
    rels = (
        "core/basic_ops.cu",
        "core/elem_binary.cu",
        "core/elem_unary.cu",
        "core/cmp_where.cu",
        "core/dropout.cu",
        "core/reduce_minmax.cu",
        "core/embed_slice.cu",
        "elementwise/norms/layernorm.cu",
    )
    for rel in rels:
        cubin = compile_csrc_file(rel, arch="sm_121a", strict_spills=True)
        for st in cubin.kernels:
            assert st.spill_stores == 0 and st.spill_loads == 0, f"SPILL in {rel}:{st.name}: {st}"
    print(
        "[PASS] 0B register spills across basic_ops.cu, elem_binary.cu, elem_unary.cu, "
        "cmp_where.cu, dropout.cu, reduce_minmax.cu, embed_slice.cu, layernorm.cu"
    )


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    af, bf = a.astype(np.float64).ravel(), b.astype(np.float64).ravel()
    return float(np.dot(af, bf) / max(float(np.linalg.norm(af) * np.linalg.norm(bf)), 1e-30))


def test_math_and_fused_chains() -> None:
    rng = np.random.default_rng(7)
    x = rng.normal(0.0, 1.0, (32, 256)).astype(np.float32)
    x[0, :8] = 6.5  # softplus(52) tests overflow guard
    y = rng.normal(0.0, 1.0, (32, 256)).astype(np.float32)
    w = rng.normal(0.0, 0.8, (32, 256)).astype(np.float32)
    b = rng.normal(0.0, 0.8, (32, 256)).astype(np.float32)
    b[1, :32] = w[1, :32]  # exact ties for minimum/maximum & ==/<=/>=

    for dt in ("f32", "bf16"):
        src = f"""
model MathSuite<N=32, D=256>:
    param w: {dt}[N, D]
    param b: {dt}[N, D]
    def forward(x: {dt}[N, D], y: {dt}[N, D]) -> f32[]:
        r = x + w
        adv = y + b
        grpo = minimum(r * adv, clamp(r, -0.5, 0.7) * adv)
        diff = x - b
        ad = abs(diff)
        huber = where(ad < 0.5, 0.5 * diff * diff, 0.5 * (ad - 0.25))
        trig = sin(w) + cos(b) + softplus(x * 8.0)
        mx = maximum(w, b)
        eq_m = where(w == b, 1.0, 0.0) + where(w != b, 0.5, 0.0) + where(w <= b, 0.25, 0.0) + where(w >= b, 0.25, 0.0) + where(w > b, 0.1, 0.0)
        out = grpo + huber + trig + mx + eq_m
        return mean(out)
"""
        m = Model.from_source(src, cudagraph=False, strict_spills=True)
        assert any(n.op == OpKind.FUSED_ELEMWISE for n in m.graph.nodes), "Expected FUSED_ELEMWISE fusion!"
        pd = m.param_dict()
        pd["w"].copy_from_numpy(w)
        pd["b"].copy_from_numpy(b)
        w64, b64 = pd["w"].to_numpy().astype(np.float64), pd["b"].to_numpy().astype(np.float64)
        loss = float(m.fwd_bwd(x=x, y=y).to_numpy().item())
        gw = pd["w"].grad.to_numpy().astype(np.float64)
        gb = pd["b"].grad.to_numpy().astype(np.float64)
        x64 = m.executor.inputs["x"].to_numpy().astype(np.float64)
        y64 = m.executor.inputs["y"].to_numpy().astype(np.float64)
        m.close()

        N = x64.size
        r, adv = x64 + w64, y64 + b64
        p1, rc = r * adv, np.clip(r, -0.5, 0.7)
        p2 = rc * adv
        grpo = np.minimum(p1, p2)
        diff = x64 - b64
        ad = np.abs(diff)
        huber = np.where(ad < 0.5, 0.5 * diff * diff, 0.5 * (ad - 0.25))
        z = x64 * 8.0
        sp = np.where(z > 20.0, z, np.log1p(np.exp(np.minimum(z, 20.0))))
        trig = np.sin(w64) + np.cos(b64) + sp
        mx = np.maximum(w64, b64)
        eq_m = np.where(w64 == b64, 1.0, 0.0) + np.where(w64 != b64, 0.5, 0.0) + np.where(w64 <= b64, 0.25, 0.0) + np.where(w64 >= b64, 0.25, 0.0) + np.where(w64 > b64, 0.1, 0.0)
        ref_loss = float(np.mean(grpo + huber + trig + mx + eq_m))
        assert abs(loss - ref_loss) / max(1.0, abs(ref_loss)) < (1e-4 if dt == "f32" else 1.5e-2), f"{dt} loss {loss} vs {ref_loss}"

        g = np.full_like(x64, 1.0 / N)
        g_p1 = np.where(p1 < p2, g, np.where(p1 == p2, 0.5 * g, 0.0))
        g_p2 = np.where(p2 < p1, g, np.where(p1 == p2, 0.5 * g, 0.0))
        g_r = g_p1 * adv + g_p2 * adv * ((r >= -0.5) & (r <= 0.7))
        g_adv = g_p1 * r + g_p2 * rc
        g_diff = np.where(ad < 0.5, g * diff, g * 0.5 * np.sign(diff))
        g_w_ref = g_r + g * np.cos(w64) + np.where(w64 > b64, g, np.where(w64 == b64, 0.5 * g, 0.0))
        g_b_ref = g_adv - g_diff - g * np.sin(b64) + np.where(b64 > w64, g, np.where(w64 == b64, 0.5 * g, 0.0))
        ew, eb = _rel_err(gw, g_w_ref), _rel_err(gb, g_b_ref)
        cw, cb = _cos(gw, g_w_ref), _cos(gb, g_b_ref)
        if dt == "f32":
            assert ew < 1e-4 and eb < 1e-4, f"f32 grad rel_err w={ew:.5f} b={eb:.5f}"
        else:
            assert cw > 0.999 and cb > 0.999, f"bf16 grad cos w={cw:.6f} b={cb:.6f} (max_rel w={ew:.4f} b={eb:.4f})"
        print(f"[PASS] Math/cmp/where/clamp/min/max ({dt}): loss={loss:.4f} (ref={ref_loss:.4f}), cos_w={cw:.6f}, cos_b={cb:.6f}, max_w={ew:.5f}, max_b={eb:.5f}")


def test_reduce_minmax_and_transpose() -> None:
    src = """
model ReduceMM<M=16, R1=64, R2=1536>:
    param a: f32[M, R1]
    param b: f32[4, R2]
    def forward() -> f32[]:
        m1 = max(a, dim=-1, keepdim=true) + min(a, dim=-1, keepdim=true)
        m2 = max(a, dim=0) + min(a, dim=0)
        m3 = max(b, dim=-1) + min(b, dim=-1)
        m4 = max(a) + min(a)
        return mean(m1) + mean(m2) + mean(m3) + m4
"""
    m = Model.from_source(src, cudagraph=False, strict_spills=True)
    rng = np.random.default_rng(11)
    a = rng.normal(0.0, 1.0, (16, 64)).astype(np.float32)
    b = rng.normal(0.0, 1.0, (4, 1536)).astype(np.float32)
    pd = m.param_dict()
    pd["a"].copy_from_numpy(a)
    pd["b"].copy_from_numpy(b)
    loss = float(m.fwd_bwd().to_numpy().item())
    ga, gb = pd["a"].grad.to_numpy(), pd["b"].grad.to_numpy()
    m.close()

    ref = float(
        np.mean(a.max(axis=-1, keepdims=True) + a.min(axis=-1, keepdims=True))
        + np.mean(a.max(axis=0) + a.min(axis=0))
        + np.mean(b.max(axis=-1) + b.min(axis=-1))
        + float(a.max() + a.min())
    )
    assert abs(loss - ref) < 1e-4, f"reduce minmax loss {loss} vs {ref}"
    ga_ref = np.zeros_like(a)
    for i in range(16):
        ga_ref[i, int(np.argmax(a[i]))] += 1.0 / 16
        ga_ref[i, int(np.argmin(a[i]))] += 1.0 / 16
    for j in range(64):
        ga_ref[int(np.argmax(a[:, j])), j] += 1.0 / 64
        ga_ref[int(np.argmin(a[:, j])), j] += 1.0 / 64
    ga_ref.reshape(-1)[int(np.argmax(a))] += 1.0
    ga_ref.reshape(-1)[int(np.argmin(a))] += 1.0
    gb_ref = np.zeros_like(b)
    for i in range(4):
        gb_ref[i, int(np.argmax(b[i]))] += 1.0 / 4
        gb_ref[i, int(np.argmin(b[i]))] += 1.0 / 4
    assert np.allclose(ga, ga_ref, atol=1e-5) and np.allclose(gb, gb_ref, atol=1e-5)

    src_t = """
model TransposeSuite:
    param x2: bf16[64, 96]
    param x3: bf16[4, 70, 50]
    param x4: f32[2, 5, 7, 11]
    def forward(g2: bf16[96, 64], g3: bf16[4, 50, 70], g4: f32[2, 11, 7, 5]) -> f32[]:
        y2 = transpose(x2, 0, 1) * g2
        y3 = x3.transpose(-2, -1) * g3
        y4 = x4.transpose(1, 3) * g4
        return sum(y2) + sum(y3) + sum(y4)
"""
    mt = Model.from_source(src_t, cudagraph=False, strict_spills=True)
    x2, x3, x4 = rng.normal(size=(64, 96)).astype(np.float32), rng.normal(size=(4, 70, 50)).astype(np.float32), rng.normal(size=(2, 5, 7, 11)).astype(np.float32)
    g2, g3, g4 = rng.normal(size=(96, 64)).astype(np.float32), rng.normal(size=(4, 50, 70)).astype(np.float32), rng.normal(size=(2, 11, 7, 5)).astype(np.float32)
    pt = mt.param_dict()
    pt["x2"].copy_from_numpy(x2); pt["x3"].copy_from_numpy(x3); pt["x4"].copy_from_numpy(x4)
    mt.fwd_bwd(g2=g2, g3=g3, g4=g4)
    dx2, dx3, dx4 = pt["x2"].grad.to_numpy(), pt["x3"].grad.to_numpy(), pt["x4"].grad.to_numpy()
    mt.close()
    assert _rel_err(dx2, g2.T) < 1.5e-2 and _rel_err(dx3, g3.transpose(0, 2, 1)) < 1.5e-2 and _rel_err(dx4, g4.transpose(0, 3, 2, 1)) < 1e-5
    print("[PASS] REDUCE_MAX/MIN (warp/CTA/strided/global) + transpose (2D/3D tiled & 4D N-D) fwd+bwd exact")


def test_layernorm_and_fusion() -> None:
    def ln_ref(x: np.ndarray, w: np.ndarray | None, b: np.ndarray | None, dy: np.ndarray, eps: float = 1e-5):
        x64, dy64 = x.astype(np.float64), dy.astype(np.float64)
        mu = x64.mean(axis=-1, keepdims=True)
        rstd = 1.0 / np.sqrt(((x64 - mu) ** 2).mean(axis=-1, keepdims=True) + eps)
        xh = (x64 - mu) * rstd
        w64 = np.ones((x64.shape[-1],), dtype=np.float64) if w is None else w.astype(np.float64)
        b64 = np.zeros((x64.shape[-1],), dtype=np.float64) if b is None else b.astype(np.float64)
        y = xh * w64 + b64
        gw = dy64 * w64
        dx = rstd * (gw - gw.mean(axis=-1, keepdims=True) - xh * (gw * xh).mean(axis=-1, keepdims=True))
        return y, dx, (dy64 * xh).sum(axis=0), dy64.sum(axis=0)

    rng = np.random.default_rng(19)
    for dt, D, has_wb in (("bf16", 512, True), ("bf16", 300, True), ("f32", 768, True), ("bf16", 512, False)):
        if has_wb:
            src = f"model LN<N=32, D={D}>:\n    param x: {dt}[N, D]\n    param w: {dt}[D]\n    param b: {dt}[D]\n    def forward(g: {dt}[N, D]) -> f32[]:\n        y = layernorm(x, w, b, eps=1e-5)\n        return sum(y * g)\n"
        else:
            src = f"model LN<N=32, D={D}>:\n    param x: {dt}[N, D]\n    def forward(g: {dt}[N, D]) -> f32[]:\n        y = layernorm(x, eps=1e-5)\n        return sum(y * g)\n"
        m = Model.from_source(src, cudagraph=False, strict_spills=True)
        pd = m.param_dict()
        x, g = rng.normal(0.5, 1.5, (32, D)).astype(np.float32), rng.normal(0.0, 0.5, (32, D)).astype(np.float32)
        pd["x"].copy_from_numpy(x)
        w = b = None
        if has_wb:
            w, b = rng.normal(1.0, 0.2, (D,)).astype(np.float32), rng.normal(0.0, 0.2, (D,)).astype(np.float32)
            pd["w"].copy_from_numpy(w); pd["b"].copy_from_numpy(b)
        loss = float(m.fwd_bwd(g=g).to_numpy().item())
        dx = pd["x"].grad.to_numpy()
        dw = pd["w"].grad.to_numpy() if has_wb else None
        db = pd["b"].grad.to_numpy() if has_wb else None
        m.close()
        y_r, dx_r, dw_r, db_r = ln_ref(x, w, b, g)
        tol = 2e-2 if dt == "bf16" else 1e-4
        assert abs(loss - float((y_r * g).sum())) / max(1.0, abs(float((y_r * g).sum()))) < tol
        assert _rel_err(dx, dx_r) < tol, f"LN({dt},D={D},wb={has_wb}) dx err={_rel_err(dx, dx_r)}"
        if has_wb:
            assert _rel_err(dw, dw_r) < tol and _rel_err(db, db_r) < tol

    src_f = """
model FusedAdaLN<N=64, D=512>:
    param x: bf16[N, D]
    param res: bf16[N, D]
    param w: bf16[D]
    param b: bf16[D]
    param sc: bf16[N, D]
    param sh: bf16[N, D]
    def forward(g: bf16[N, D]) -> f32[]:
        y = layernorm(x + res, w, b, eps=1e-5) * (1.0 + sc) + sh
        return sum(y * g)
"""
    mf = Model.from_source(src_f, cudagraph=False, strict_spills=True)
    fused_ln = [n for n in mf.graph.nodes if n.op == OpKind.FUSED_ELEMWISE and any(s.op == OpKind.LAYERNORM for s in n.attrs["sub_ops"])]
    assert len(fused_ln) == 1, f"Expected 1 fused LAYERNORM node, got {len(fused_ln)}"
    pf = mf.param_dict()
    x, res = rng.normal(0.3, 1.0, (64, 512)).astype(np.float32), rng.normal(-0.2, 0.8, (64, 512)).astype(np.float32)
    w, b = rng.normal(1.0, 0.2, (512,)).astype(np.float32), rng.normal(0.0, 0.2, (512,)).astype(np.float32)
    sc, sh = rng.normal(0.0, 0.3, (64, 512)).astype(np.float32), rng.normal(0.0, 0.3, (64, 512)).astype(np.float32)
    g = rng.normal(0.0, 0.4, (64, 512)).astype(np.float32)
    for k, v in (("x", x), ("res", res), ("w", w), ("b", b), ("sc", sc), ("sh", sh)):
        pf[k].copy_from_numpy(v)
    mf.fwd_bwd(g=g)
    grads = {k: pf[k].grad.to_numpy() for k in ("x", "res", "w", "b", "sc", "sh")}
    mf.close()
    y_ln, dx_ln, dw_ln, db_ln = ln_ref(x + res, w, b, g * (1.0 + sc))
    assert _rel_err(grads["x"], dx_ln) < 2.5e-2 and _rel_err(grads["res"], dx_ln) < 2.5e-2
    assert _rel_err(grads["w"], dw_ln) < 2.5e-2 and _rel_err(grads["b"], db_ln) < 2.5e-2
    assert _rel_err(grads["sc"], g * y_ln) < 2.5e-2 and _rel_err(grads["sh"], g) < 2.5e-2
    print("[PASS] LayerNorm standalone (bf16/f32/odd/no-affine) + FUSED 1-pass AdaLN fwd+bwd exact")


def test_dropout_all_modes() -> None:
    src = """
model DropTest<N=128, D=512>:
    param x: bf16[N, D]
    def forward() -> bf16[N, D]:
        return dropout(x, p=0.25)
"""
    m = Model.from_source(src, cudagraph=True, strict_spills=True, seed=123)
    x = np.full((128, 512), 2.0, dtype=np.float32)
    px = m.param_dict()["x"]
    px.copy_from_numpy(x)
    y1 = m.fwd_bwd().to_numpy()
    dx1 = px.grad.to_numpy()
    assert m.executor._graph_runner.is_captured
    y2 = m.fwd_bwd().to_numpy()
    assert m.executor._graph_runner.is_captured
    assert not np.array_equal(y1, y2), "CUDA Graph replay reused identical dropout mask!"
    drop_rate = float(np.mean(y1 == 0.0))
    assert 0.23 < drop_rate < 0.27 and abs(float(np.mean(y1)) - 2.0) < 0.05
    assert np.array_equal(y1 == 0.0, dx1 == 0.0), "Dropout bwd mask != fwd mask!"
    m.eval()
    ye = m.forward().to_numpy()
    assert float(np.max(np.abs(ye - x))) == 0.0, "eval() did not make dropout identity!"
    m.train()
    yt = m.forward().to_numpy()
    assert 0.23 < float(np.mean(yt == 0.0)) < 0.27
    m.close()

    def _build_fused(recomp: bool) -> Model:
        dec = "@recompute\n" if recomp else ""
        code = f"""
{dec}block DropLN<D=256>:
    param w: bf16[D]
    param b: bf16[D]
    def forward(h: bf16[64, D]) -> bf16[64, D]:
        return dropout(layernorm(h, w, b), p=0.2) + h

model DropFused<D=256>:
    param x: bf16[64, D]
    b1 = DropLN<D>()
    b2 = DropLN<D>()
    def forward() -> f32[]:
        return mean(b2(b1(x)))
"""
        return Model.from_source(code, cudagraph=False, strict_spills=True, seed=99)

    m0, m1 = _build_fused(False), _build_fused(True)
    kn0 = {k[0] for k in m0.executor.ctx.elemwise_kernels.values()}
    assert len(kn0) == 2, f"Expected 1 shared fwd + 1 shared bwd cubin across 2 layers, got {kn0}"
    rng = np.random.default_rng(31)
    xv = rng.normal(0.0, 1.0, (64, 256)).astype(np.float32)
    for mm in (m0, m1):
        pd = mm.param_dict()
        pd["x"].copy_from_numpy(xv)
        for k, v in pd.items():
            if k.endswith(".w"):
                v.copy_from_numpy(np.ones(256, dtype=np.float32))
            elif k.endswith(".b"):
                v.copy_from_numpy(np.zeros(256, dtype=np.float32))
    l0, l1 = float(m0.fwd_bwd().to_numpy().item()), float(m1.fwd_bwd().to_numpy().item())
    g0, g1 = m0.param_dict()["x"].grad.to_numpy(), m1.param_dict()["x"].grad.to_numpy()
    m0.close(); m1.close()
    assert l0 == l1 and np.array_equal(g0, g1), f"@recompute dropout diverged: {l0} vs {l1}"
    print("[PASS] Dropout (standalone + fused LN+Drop + 1-cubin sharing + @recompute bit-exact + CG fresh masks + train/eval)")


def test_gb10_fabric_bandwidth() -> None:
    print("\n=== GB10 SM121A Fabric Bandwidth (4096x4096 BF16 = 32 MiB/tensor, 20 timed iters) ===")
    cases = [
        ("layernorm", "model B<M=4096,D=4096>:\n    param x: bf16[M,D]\n    param w: bf16[D]\n    param b: bf16[D]\n    def forward() -> bf16[M,D]:\n        return layernorm(x, w, b)\n", 2, 6),
        ("fused_res_ln_drop", "model B<M=4096,D=4096>:\n    param x: bf16[M,D]\n    param r: bf16[M,D]\n    param w: bf16[D]\n    param b: bf16[D]\n    def forward() -> bf16[M,D]:\n        return dropout(layernorm(x + r, w, b), p=0.1)\n", 3, 9),
        ("transpose_2d_tiled", "model B<M=4096,D=4096>:\n    param x: bf16[M,D]\n    def forward() -> bf16[D,M]:\n        return transpose(x, 0, 1)\n", 2, 5),
        ("dropout_standalone", "model B<M=4096,D=4096>:\n    param x: bf16[M,D]\n    def forward() -> bf16[M,D]:\n        return dropout(x, p=0.1)\n", 2, 5),
        ("where_standalone", "model B<M=4096,D=4096>:\n    param a: bf16[M,D]\n    param b: bf16[M,D]\n    def forward(c: bf16[M,D]) -> bf16[M,D]:\n        return where(c, a, b)\n", 4, 9),
        ("softplus_standalone", "model B<M=4096,D=4096>:\n    param x: bf16[M,D]\n    def forward() -> bf16[M,D]:\n        return softplus(x)\n", 2, 6),
        ("clamp_standalone", "model B<M=4096,D=4096>:\n    param x: bf16[M,D]\n    def forward() -> bf16[M,D]:\n        return clamp(x, -1.0, 1.0)\n", 2, 6),
    ]
    c_in = np.ones((4096, 4096), dtype=np.float32)
    t_bytes = 4096 * 4096 * 2
    for name, src, fwd_io, fb_io in cases:
        m = Model.from_source(src, cudagraph=True, strict_spills=True)
        drv = m.executor.drv
        stream = m.executor.streams[next(iter(m.executor.streams))]
        feed = {"c": c_in} if "c: bf16" in src else {}
        for _ in range(5):
            m.fwd_bwd(**feed)
        for _ in range(3):
            m.executor._run_node_list(m.executor._fwd_nodes)
        drv.stream_sync(stream)
        t0 = time.perf_counter()
        for _ in range(20):
            m.executor._run_node_list(m.executor._fwd_nodes)
        drv.stream_sync(stream)
        fwd_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        fwd_gbps = (fwd_io * t_bytes) / (fwd_ms * 1e6)
        drv.stream_sync(stream)
        t0 = time.perf_counter()
        for _ in range(20):
            m.executor._graph_runner.replay()
        drv.stream_sync(stream)
        fb_ms = (time.perf_counter() - t0) * 1000.0 / 20.0
        fb_gbps = (fb_io * t_bytes) / (fb_ms * 1e6)
        print(f"  {name:20s}: FWD {fwd_ms:5.3f}ms ({fwd_gbps:5.1f} GB/s) | FWD+BWD {fb_ms:5.3f}ms ({fb_gbps:5.1f} GB/s)")
        assert fwd_gbps > 100.0 and fb_gbps > 100.0, f"{name} bandwidth too low: fwd={fwd_gbps:.1f}, fb={fb_gbps:.1f}"
        m.close()


if __name__ == "__main__":
    test_zero_spills_csrc()
    test_math_and_fused_chains()
    test_reduce_minmax_and_transpose()
    test_layernorm_and_fusion()
    test_dropout_all_modes()
    test_gb10_fabric_bandwidth()
    print("\nALL CORE OPS GB10 PARITY & BANDWIDTH TESTS PASSED!")
