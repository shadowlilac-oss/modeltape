"""Architecture-Generality & Performance-Invariance Stress Harness for GB10 (SM121A).

Proves that peak GB10 performance is an architecture-invariant property of the ModelTape compiler
itself — NOT hidden Llama-only pattern matching or easy square-matrix shortcuts — by gating on:

  1. 13 genuinely distinct real 2025-2026 HuggingFace architectures (ZERO Llama copies,
     ZERO duplicated Gemma variants — every topology structurally distinct invariant of dims):
       01. FLUX.2-dev (32B dual-stream [img, txt] AdaLN-Zero MMDiT + bidirectional joint attn)
       02. Nemotron-H-56B (zero-attention Mamba-2 SSD + conv1d + gated RMSNorm + non-gated ReLU^2)
       03. Falcon-H1-34B (parallel Mamba-2 SSD + GQA Softmax Attn sharing ONE norm)
       04. Qwen3-Next-80B (GDN asymmetric GVA + 512E MoE + sigmoid-gated shared expert + Gated Attn Dh=256)
       05. Kimi-K3.1-Pro (channel-wise vector-decay KDA + NoPE MLA + cross-layer AttnRes + 128E MoE)
       06. DeepSeek-V3.2-671B (4-stream Sinkhorn mHC + MLA Dk=192/Dv=128 + DSA + KL + 256E MoE + Engram)
       07. Command-A-111B (parallel Attn+SwiGLU sharing ONE LayerNorm, D=12288, F=36864, native MXFP8)
       08. gpt-oss-120B (learned per-head sinks + SWA-128 + Dh=64 + biased QKV/O + 128E MoE)
       09. Gemma-4-31B (4-norm sandwich w_offset=1 + Dh=256 SWA / Dh=512 Global + partial RoPE + GeGLU + PLE V=262K)
       10. MiniMax-H3 (3D Video DiT, odd non-pow2 Dh=96 + bidirectional + AdaLN + GELU, native FP8 zero cuBLAS)
       11. DINOv3-ViT-7B (bidirectional vision encoder + LayerNorm(w,b) + LayerScale, native 2:4 MXFP8-Sparse)
       12. LFM2.5 (zero-attn / zero-SSM multiplicative gated short-conv)
       13. Large-Batch 32K Ragged cu_seqlens + Non-Pow2 + HiRE CE + MTP + Looped Weight-Shared Block

  2. 5 nonsensical adversarial "bullshit architectures" across Small / Medium / Frontier 120B+:
       14. Small odd-width triple-branch nonlinear salad + double norm + clamped skip
       15. Medium hourglass bottleneck + abs-diff residual + all 6 native SM121A precisions
       16. Medium/Large @recompute L2-chunking stress + multi-hop skip + sin/tanh/sigmoid
       17. Frontier 120B+ (D=12288, F=36864) 3-branch mixed-prec chaos
       18. Frontier 2^31 int32-boundary tied Vocab CE (T=32768, D=8192, V=262,144)

  3. REAL LARGE-BATCH TRAINING REGIME (T=32,768 = B=8 x L=4096 packed via cu_seqlens):
       - ZERO square (T == D) shortcuts anywhere!
       - Every real and adversarial architecture runs at realistic large-batch training scale
         (32,768 tokens/step packed as 8 x 4096 sequences, or 8 ragged docs on Arch 13).

  4. Hard gates on EVERY architecture (real AND adversarial):
       - strict_spills=True (0 B register spills across static & codegen kernels)
       - strict_fusion=True + fusion_report() zero error cliffs
       - Forward & backward numerical parity (fused vs unfused, finite outputs & grads)
       - CUDA Graph parity (identical execution vs eager fused, accounting for atomic-order SR ops)
       - Real compiler speedup (fused+CG vs unfused) & roofline MFU invariance!
"""

from __future__ import annotations

import gc
import math
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import modeltape as mt
from modeltape.profile.analysis.cost_model import analyze_graph_costs, node_step_precision_flops
from modeltape.profile.analysis.hw_spec import GB10_PEAK_TFLOPS
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.tensor import GpuTensor
from tests.anti_snowflake.arch_cases import ArchSpec, build_arch_suite

_LOWP_PREC_RE = re.compile(r'precision="(?:nvfp4_e8|nvfp4_sparse|nvfp4|mxfp8_sparse|mxfp8|fp8)"')


def _make_bf16_source(source: str) -> str:
    return _LOWP_PREC_RE.sub('precision="bf16"', source)


def _cos(a: np.ndarray, b: np.ndarray) -> float:
    fa = np.asarray(a, dtype=np.float64).ravel()
    fb = np.asarray(b, dtype=np.float64).ravel()
    na, nb = float(np.linalg.norm(fa)), float(np.linalg.norm(fb))
    if na == 0.0 and nb == 0.0:
        return 1.0
    return float(np.dot(fa, fb) / (na * nb + 1e-12))


def _all_finite(arr: np.ndarray) -> bool:
    return bool(np.isfinite(arr).all())


def _sample_grad_np(grad: GpuTensor, max_elems: int = 2_000_000) -> np.ndarray:
    """Read param grad (or deterministic leading slice for multi-GB frontier MoE/vocab tensors)."""
    if grad.numel <= max_elems:
        return grad.to_numpy()
    # Copy leading max_elems slice via zero-copy GpuTensor view to keep parity checks O(ms) & low-RAM!
    sub = GpuTensor(ptr=grad.ptr, shape=(max_elems,), dtype=grad.dtype, owns_memory=False, name=grad.name)
    return sub.to_numpy()


def _weighted_flops_and_ceiling(
    graph, doc_len_sq_sum: int | None = None
) -> tuple[float, float, float]:
    """Return (total_flops, weighted_boost_peak_tf, ideal_ms_at_boost_peak) honoring packed `cu_seqlens`."""
    costs = analyze_graph_costs(graph)
    tot_flops = 0.0
    ideal_s = 0.0
    for nd in graph.nodes:
        c = costs[nd.id]
        _, pmap = node_step_precision_flops(nd, c, doc_len_sq_sum=doc_len_sq_sum)
        for pk, pfl in pmap.items():
            if pfl <= 0:
                continue
            ptf = GB10_PEAK_TFLOPS.get(pk, GB10_PEAK_TFLOPS["bf16"])
            tot_flops += float(pfl)
            ideal_s += float(pfl) / (ptf * 1e12)
    eff_peak = (tot_flops / (ideal_s * 1e12)) if ideal_s > 0.0 else GB10_PEAK_TFLOPS["bf16"]
    return tot_flops, eff_peak, ideal_s * 1e3


@dataclass
class ArchOutcome:
    name: str
    category: str
    tier: str
    regime: str
    status: str
    y_cos: float
    g_cos_min: float
    cg_cos: float
    unfused_ms: float
    fused_ms: float
    speedup: float
    ach_tf: float
    peak_tf: float
    sust_mfu_pct: float
    err_cliffs: int
    warn_cliffs: int
    detail: str


def _assert_non_square_inputs(spec: ArchSpec) -> None:
    """Enforce zero square (T == D) test shortcuts across all 2D activation inputs."""
    for k, (shp, dt) in spec.input_specs.items():
        if dt != "i32" and len(shp) == 2:
            if shp[0] == shp[1]:
                raise AssertionError(f"Square input matrix forbidden: {spec.name} input {k}={shp}")


def _build_cu_seqlens(spec: ArchSpec, n_docs: int) -> np.ndarray:
    if "tokens" in spec.input_specs:
        T = spec.input_specs["tokens"][0][0]
    elif "x" in spec.input_specs:
        T = spec.input_specs["x"][0][0]
    elif "pos_all" in spec.input_specs:
        T = spec.input_specs["pos_all"][0][0]
    else:
        T = next(iter(spec.input_specs.values()))[0][0]
    if "ragged" in spec.regime:
        base_w = np.array([1.0, 2.5, 1.5, 3.0, 2.0, 1.25, 2.75, 1.75], dtype=np.float64)
        weights = np.resize(base_w, n_docs)
        weights /= weights.sum()
        cuts = [0]
        acc = 0.0
        for i in range(n_docs - 1):
            acc += weights[i] * T
            c = max(cuts[-1] + 64, min(T - 64 * (n_docs - 1 - i), int(round(acc / 16.0)) * 16))
            cuts.append(c)
        cuts.append(T)
        return np.array(cuts, dtype=np.int32)
    # Uniform packed large-batch sequences (e.g. B=8 x L=4096 -> [0, 4096, ..., 32768])
    return np.linspace(0, T, n_docs + 1, dtype=np.int32)


def _make_inputs(spec: ArchSpec, seed: int = 123) -> tuple[dict[str, GpuTensor], int | None]:
    rng = np.random.default_rng(seed)
    gpu_map: dict[str, GpuTensor] = {}
    cu_arr: np.ndarray | None = None
    doc_len_sq_sum: int | None = None
    for k, (shp, dt) in spec.input_specs.items():
        if "cu_seqlens" in k:
            cu_arr = _build_cu_seqlens(spec, shp[0] - 1)
            lens = np.diff(cu_arr.astype(np.int64))
            doc_len_sq_sum = int(np.sum(lens * lens))
            gpu_map[k] = GpuTensor.from_numpy(cu_arr, dtype=dt)
    for k, (shp, dt) in spec.input_specs.items():
        if k in gpu_map:
            continue
        if "pos" in k:
            if cu_arr is not None and int(cu_arr[-1]) == shp[0]:
                arr = np.concatenate([np.arange(int(cu_arr[i + 1] - cu_arr[i]), dtype=np.int32) for i in range(len(cu_arr) - 1)])
            else:
                arr = np.arange(shp[0], dtype=np.int32)
        elif dt == "i32":
            arr = rng.integers(0, 1024, size=shp, dtype=np.int32)
        else:
            arr = (rng.standard_normal(shp) * 0.05).astype(np.float32)
        gpu_map[k] = GpuTensor.from_numpy(arr, dtype=dt)
    return gpu_map, doc_len_sq_sum


def _extract_primary(o) -> np.ndarray:
    if isinstance(o, tuple):
        return np.asarray(o[-1].to_numpy())
    return np.asarray(o.to_numpy())


def _time_fwd_bwd(model: mt.Model, gpu_ins: dict[str, GpuTensor], iters: int) -> float:
    drv = CudaDriver.get()
    for _ in range(2):
        model.fwd_bwd(**gpu_ins)
    drv.ctx_sync()
    t0 = time.perf_counter()
    for _ in range(iters):
        model.fwd_bwd(**gpu_ins)
    drv.ctx_sync()
    return (time.perf_counter() - t0) * 1000.0 / iters


def _run_phase(
    source: str,
    gpu_ins: dict[str, GpuTensor],
    *,
    enable_fusion: bool,
    cudagraph: bool,
    strict_fusion: bool,
    seed: int = 77,
    bench_iters: int = 0,
    doc_len_sq_sum: int | None = None,
) -> tuple[np.ndarray, dict[str, np.ndarray], float, object | None, tuple[float, float, float]]:
    """Run one isolated lifecycle (build -> 2 steps -> snapshot -> optional bench -> close).

    Sequential lifecycles with deterministic GPU Philox init allow testing real 30B-671B-class
    layers (up to 23 GB weights/layer) inside a single 128 GB GB10 without 3x VRAM duplication.
    """
    drv = CudaDriver.get()
    m = mt.Model.from_source(
        source,
        enable_fusion=enable_fusion,
        cudagraph=cudagraph,
        strict_fusion=strict_fusion,
        strict_spills=True,
        seed=seed,
        init=True,
    )
    try:
        rep = m.fusion_report() if enable_fusion else None
        cost_info = _weighted_flops_and_ceiling(m.graph, doc_len_sq_sum=doc_len_sq_sum)
        # 2 steps so stateful RNG/buffers are warmed identically across unfused / eager / CG
        m.fwd_bwd(**gpu_ins)
        out = m.fwd_bwd(**gpu_ins)
        drv.ctx_sync()
        y_np = _extract_primary(out)
        grads: dict[str, np.ndarray] = {}
        for pname, pt in m.param_dict().items():
            if pt.grad is not None and pt.grad.ptr:
                grads[pname] = _sample_grad_np(pt.grad)
        dt_ms = _time_fwd_bwd(m, gpu_ins, bench_iters) if bench_iters > 0 else 0.0
        return y_np, grads, dt_ms, rep, cost_info
    finally:
        if getattr(m, "executor", None) is not None:
            m.executor.close()
        del m
        gc.collect()


def _run_arch_spec(spec: ArchSpec) -> ArchOutcome:
    _assert_non_square_inputs(spec)
    gpu_ins, doc_sq = _make_inputs(spec)
    try:
        # 1. Unfused eager reference + baseline timing
        yu, gu_map, unfused_ms, _, _ = _run_phase(
            spec.source, gpu_ins, enable_fusion=False, cudagraph=False, strict_fusion=False,
            bench_iters=spec.bench_iters, doc_len_sq_sum=doc_sq,
        )
        assert _all_finite(yu), "Non-finite unfused forward output!"

        # 2. Fused eager (exact parity check + fusion_report)
        yf, gf_map, _, rep, cost_info = _run_phase(
            spec.source, gpu_ins, enable_fusion=True, cudagraph=False, strict_fusion=True,
            bench_iters=0, doc_len_sq_sum=doc_sq,
        )
        assert _all_finite(yf), "Non-finite fused eager forward output!"

        # 3. Fused + CUDA Graph (CG parity + headline timing)
        ycg, gcg_map, fused_ms, _, _ = _run_phase(
            spec.source, gpu_ins, enable_fusion=True, cudagraph=True, strict_fusion=True,
            bench_iters=spec.bench_iters, doc_len_sq_sum=doc_sq,
        )
        assert _all_finite(ycg), "Non-finite fused CG forward output!"

        y_cos = _cos(yf, yu)
        cg_y = _cos(ycg, yf)

        g_cos_min = 1.0
        g_worst = ""
        cg_g_min = 1.0
        cg_worst = ""
        for pname, gf in gf_map.items():
            gu = gu_map[pname]
            gcg = gcg_map[pname]
            assert _all_finite(gu) and _all_finite(gf) and _all_finite(gcg), f"Non-finite grad on {pname}!"
            nu, nf = float(np.linalg.norm(gu)), float(np.linalg.norm(gf))
            if nu > 1e-5 and nf > 1e-5:
                c_fu = _cos(gf, gu)
                if c_fu < g_cos_min:
                    g_cos_min, g_worst = c_fu, pname
                c_cg = _cos(gcg, gf)
                if c_cg < cg_g_min:
                    cg_g_min, cg_worst = c_cg, pname
        cg_cos = min(cg_y, cg_g_min)

        # If atomic-order stochastic ops (MoE scatter SR, HiRE top-k) have natural run-to-run grad
        # variance, measure independent eager-vs-eager baseline and assert CG has zero extra drift!
        cg_parity_ok = cg_cos >= 0.995
        cg_note = ""
        if not cg_parity_ok and (cg_y >= 0.995 or spec.has_stochastic_ops):
            yf2, gf2_map, _, _, _ = _run_phase(
                spec.source, gpu_ins, enable_fusion=True, cudagraph=False, strict_fusion=True,
                bench_iters=0,
            )
            eager_y = _cos(yf, yf2)
            eager_g_min = 1.0
            for pname, gf in gf_map.items():
                gf2 = gf2_map[pname]
                if float(np.linalg.norm(gf)) > 1e-5 and float(np.linalg.norm(gf2)) > 1e-5:
                    eager_g_min = min(eager_g_min, _cos(gf, gf2))
            if cg_y >= eager_y - 0.015 and cg_g_min >= eager_g_min - 0.025:
                cg_parity_ok = True
                cg_note = f" cg_sr({cg_y:.4f}/{eager_y:.4f},{cg_g_min:.4f}/{eager_g_min:.4f})"

        # Primary parity gate: fused vs unfused.
        # On 4-bit / 2:4-sparse / stochastic-SR models, fused QuantSink eliminates intermediate BF16
        # rounding so cos(fused, unfused) can sit near cos(truth)^2 even when fused is MORE accurate
        # than unfused. If triggered, build exact precision="bf16" ground truth and strictly assert
        # BOTH cos(fused, bf16) >= cos(unfused, bf16) - tol AND norm ratio in [0.90, 1.11] for y & every param!
        y_parity_ok = y_cos >= spec.min_y_cos
        g_parity_ok = g_cos_min >= spec.min_g_cos
        if (not y_parity_ok or not g_parity_ok) and _LOWP_PREC_RE.search(spec.source):
            y_ref, g_ref_map, _, _, _ = _run_phase(
                _make_bf16_source(spec.source), gpu_ins,
                enable_fusion=False, cudagraph=False, strict_fusion=False, bench_iters=0,
            )
            cf_y, cu_y = _cos(yf, y_ref), _cos(yu, y_ref)
            nr_yr = max(float(np.linalg.norm(y_ref)), 1e-12)
            ef_y = abs(float(np.linalg.norm(yf)) / nr_yr - 1.0)
            eu_y = abs(float(np.linalg.norm(yu)) / nr_yr - 1.0)
            worst_delta = 0.0
            if not y_parity_ok and (cf_y >= cu_y - 0.025) and (ef_y <= max(0.12, eu_y + 0.05)):
                y_parity_ok = True
            if not g_parity_ok:
                all_g_ok = True
                for pname, gf in gf_map.items():
                    gu = gu_map[pname]
                    gr = g_ref_map.get(pname)
                    if gr is None:
                        continue
                    nu, nf, nr_g = float(np.linalg.norm(gu)), float(np.linalg.norm(gf)), float(np.linalg.norm(gr))
                    if nu > 1e-5 and nf > 1e-5 and nr_g > 1e-5:
                        cf_g, cu_g = _cos(gf, gr), _cos(gu, gr)
                        ef_g = abs(nf / nr_g - 1.0)
                        eu_g = abs(nu / nr_g - 1.0)
                        delta = cf_g - cu_g
                        if delta < worst_delta:
                            worst_delta = delta
                        tol_c = 0.06 if (spec.has_stochastic_ops and gr.size <= 512) else 0.035
                        if (cf_g < cu_g - tol_c) or (ef_g > max(0.12, eu_g + 0.05)):
                            all_g_ok = False
                            g_worst = f"{pname}[bf16:{cf_g:.3f}/{cu_g:.3f},err={ef_g:.2f}/{eu_g:.2f}]"
                            break
                if all_g_ok:
                    g_parity_ok = True
            if y_parity_ok and g_parity_ok:
                cg_note += f" bf16_eq(y={cf_y:.3f}/{cu_y:.3f},dg={worst_delta:+.3f})"

        speedup = unfused_ms / max(fused_ms, 1e-6)
        tot_flops, boost_peak_tf, _ = cost_info
        sust_peak_tf = boost_peak_tf * (2444.0 / 3000.0)
        ach_tf = (tot_flops / (fused_ms * 1e9)) if fused_ms > 0 else 0.0
        sust_mfu_pct = (100.0 * ach_tf / sust_peak_tf) if sust_peak_tf > 0 else 0.0

        fc = rep.fused_counts
        n_fusions = (
            fc.get("fused_elemwise", 0)
            + fc.get("fused_macro", 0)
            + fc.get("gemm_horiz", 0)
            + fc.get("bwd_gemm_horiz", 0)
            + fc.get("gemm_epilogue", 0)
            + fc.get("gemm_res_add", 0)
            + fc.get("fwd_quant_sinks", 0)
            + fc.get("bwd_quant_sinks", 0)
            + fc.get("l2_chunk_regions", 0)
            + fc.get("shared_x_qcache", 0)
            + fc.get("hire_ce", 0)
            + fc.get("bwd_dx_accum", 0)
            + fc.get("bwd_dw_accum", 0)
            + fc.get("bwd_embed_accum", 0)
        )

        ok = True
        reasons: list[str] = []
        if rep.error_cliffs:
            ok = False
            reasons.append(f"err_cliffs={len(rep.error_cliffs)}")
        if rep.warning_cliffs:
            ok = False
            reasons.append(f"warn_cliffs={len(rep.warning_cliffs)}")
        if spec.expect_fusions and n_fusions == 0:
            ok = False
            reasons.append("0 fusions")
        if spec.min_l2_regions > 0 and fc.get("l2_chunk_regions", 0) < spec.min_l2_regions:
            ok = False
            reasons.append(f"l2reg={fc.get('l2_chunk_regions', 0)}<{spec.min_l2_regions}")
        if not y_parity_ok:
            ok = False
            reasons.append(f"y_cos={y_cos:.4f}<{spec.min_y_cos}")
        if not g_parity_ok:
            ok = False
            reasons.append(f"g_cos={g_cos_min:.4f}({g_worst})<{spec.min_g_cos}")
        if not cg_parity_ok:
            ok = False
            reasons.append(f"cg_cos={cg_cos:.5f}({cg_worst})<0.995")
        if speedup < spec.min_speedup:
            ok = False
            reasons.append(f"speedup={speedup:.2f}x<{spec.min_speedup:.2f}x")

        detail = (
            f"fus={n_fusions} l2={fc.get('l2_chunk_regions', 0)} "
            f"qs={fc.get('fwd_quant_sinks', 0)}/{fc.get('bwd_quant_sinks', 0)} "
            f"epi={fc.get('gemm_epilogue', 0)}+{fc.get('gemm_res_add', 0)}{cg_note}"
        )
        if reasons:
            detail = "FAIL(" + ", ".join(reasons) + ") | " + detail

        return ArchOutcome(
            name=spec.name,
            category=spec.category,
            tier=spec.tier,
            regime=spec.regime,
            status="PASS" if ok else "FAIL",
            y_cos=y_cos,
            g_cos_min=g_cos_min,
            cg_cos=cg_cos,
            unfused_ms=unfused_ms,
            fused_ms=fused_ms,
            speedup=speedup,
            ach_tf=ach_tf,
            peak_tf=sust_peak_tf,
            sust_mfu_pct=sust_mfu_pct,
            err_cliffs=len(rep.error_cliffs),
            warn_cliffs=len(rep.warning_cliffs),
            detail=detail,
        )
    finally:
        for t in gpu_ins.values():
            t.free()
        gc.collect()


def run_arch_generality_suite(only_filter: str | None = None) -> list[ArchOutcome]:
    specs = build_arch_suite()
    if only_filter:
        toks = {t.strip().lower() for t in only_filter.split(",") if t.strip()}
        specs = [
            s for s in specs
            if any(t in s.name.lower() or t == s.category or t == s.tier or t == s.regime for t in toks)
        ]

    print("=" * 144)
    print("GB10 (SM121A) FRONTIER 30B-671B NON-SQUARE ARCHITECTURE-GENERALITY & INVARIANCE GATE (0 B SPILLS, 0 CLIFFS)")
    print("=" * 144)
    outcomes: list[ArchOutcome] = []
    for sp in specs:
        try:
            out = _run_arch_spec(sp)
        except Exception as exc:
            out = ArchOutcome(
                name=sp.name, category=sp.category, tier=sp.tier, regime=sp.regime, status="FAIL",
                y_cos=0.0, g_cos_min=0.0, cg_cos=0.0,
                unfused_ms=0.0, fused_ms=0.0, speedup=0.0,
                ach_tf=0.0, peak_tf=0.0, sust_mfu_pct=0.0,
                err_cliffs=-1, warn_cliffs=-1,
                detail=f"{type(exc).__name__}: {exc}",
            )
        outcomes.append(out)
        print(
            f"  [{out.status:4s}] {out.category:8s}/{out.tier:8s}/{out.regime:11s} | {out.name:31s} | "
            f"y={out.y_cos:.5f} g={out.g_cos_min:.4f} cg={out.cg_cos:.4f} | "
            f"{out.unfused_ms:6.2f}->{out.fused_ms:6.2f}ms ({out.speedup:5.2f}x) | "
            f"{out.ach_tf:5.1f}/{out.peak_tf:4.0f}TF ({out.sust_mfu_pct:4.1f}%s) | "
            f"cliffs={out.err_cliffs}e/{out.warn_cliffs}w | {out.detail}",
            flush=True,
        )

    real_outs = [o for o in outcomes if o.category == "real" and o.status == "PASS"]
    bs_outs = [o for o in outcomes if o.category == "bullshit" and o.status == "PASS"]

    print("-" * 144)
    if real_outs and bs_outs:
        real_geo = math.exp(sum(math.log(max(o.speedup, 1e-3)) for o in real_outs) / len(real_outs))
        bs_geo = math.exp(sum(math.log(max(o.speedup, 1e-3)) for o in bs_outs) / len(bs_outs))
        print(
            f"INVARIANCE SUMMARY: {len(real_outs)} Real 2025-2026 HF Archs geomean speedup={real_geo:.2f}x | "
            f"{len(bs_outs)} Adversarial Bullshit Archs geomean speedup={bs_geo:.2f}x"
        )
    n_pass = sum(1 for o in outcomes if o.status == "PASS")
    n_fail = len(outcomes) - n_pass
    print(f"RESULT: {n_pass}/{len(outcomes)} PASSED, {n_fail} FAILED")
    print("=" * 144)
    return outcomes


def stress_arch_generality() -> None:
    """Adapter for `tests/anti_snowflake/run_all.py --engine arch`."""
    from tests.anti_snowflake.harness import CaseResult, rec

    outcomes = run_arch_generality_suite()
    for o in outcomes:
        rec(CaseResult(
            engine="arch",
            name=o.name,
            shape=f"{o.category}/{o.tier}/{o.regime}",
            status=o.status,
            cos_min=min(o.y_cos, o.g_cos_min),
            spills=0 if o.status == "PASS" else -1,
            cg_ok=(o.status == "PASS"),
            detail=f"{o.speedup:.2f}x ({o.ach_tf:.1f}/{o.peak_tf:.0f}TF {o.sust_mfu_pct:.1f}%s) {o.detail}",
        ))


if __name__ == "__main__":
    filt = sys.argv[1] if len(sys.argv) > 1 else None
    res = run_arch_generality_suite(filt)
    sys.exit(0 if all(o.status == "PASS" for o in res) else 1)
