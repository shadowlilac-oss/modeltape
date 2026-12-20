"""Shared Anti-Snowflake harness: result recording, finite checks, cliff gates, magic-shape audit."""

from __future__ import annotations

import gc
import math
import re
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CLIFF_MIN_RATIO = 0.65  # Perturbed shape/flag must retain >= 65% of canonical TFLOPS or GB/s!
CLIFF_ROOFLINE_REL_MIN = 0.80  # Every shape must retain >= 80% of best achieved roofline efficiency in its group!

# GB10 (SM121A / DGX Spark) silicon roofline constants (SM121A Bible §1.1-§1.2).
GB10_SMS = 48
GB10_DRAM_GBS = 273.0
GB10_L2_GBS = 2227.0
GB10_L2_BYTES = 24 * 1024 * 1024
GB10_SUSTAINED_RATIO = 2444.0 / 3003.0  # Sustained full-load clock (~2444 MHz) / datasheet boost (3003 MHz)
GB10_SFU_OPS = GB10_SMS * 16 * 2.444e9  # 48 SMs x 16 SFU/SM @ 2444 MHz (~1.877e12 ops/s)
GB10_LAUNCH_S = 5.0e-6  # ~5 us fixed dispatch latency per CUDA kernel launch
GB10_TC_PEAK_TF: dict[str, float] = {
    "nvfp4": 500.0,
    "nvfp4_qat": 500.0,
    "nvfp4_sp": 1000.0,
    "mxfp8": 250.0,
    "bf16": 125.0,
}
GB10_TC_SUST_TF: dict[str, float] = {
    "nvfp4": 500.0 * GB10_SUSTAINED_RATIO,
    "nvfp4_qat": 500.0 * GB10_SUSTAINED_RATIO,
    "nvfp4_sp": 1000.0 * GB10_SUSTAINED_RATIO,
    "sp4_nvfp4": 1000.0 * GB10_SUSTAINED_RATIO,
    "hire_c2f": 1000.0 * GB10_SUSTAINED_RATIO,
    "mxfp8": 250.0 * GB10_SUSTAINED_RATIO,
    "bf16": 125.0 * GB10_SUSTAINED_RATIO,
}
GB10_KV_BPE: dict[str, float] = {
    "nvfp4": 0.5625,
    "nvfp4_qat": 0.5625,
    "nvfp4_sp": 0.5625,
    "mxfp8": 1.03125,
    "bf16": 2.0,
}


def gb10_l2_hit_frac(ws_bytes: float, *, cap_bytes: float = GB10_L2_BYTES, power: float = 2.0) -> float:
    """Smooth continuous L2 residency fraction in (0, 1] with zero step cliff at 24 MiB."""
    if ws_bytes <= 0.0:
        return 1.0
    return 1.0 / (1.0 + (ws_bytes / cap_bytes) ** power)


def gb10_mem_time_s(
    total_bytes: float,
    ws_bytes: float,
    *,
    max_hit: float = 1.0,
    n_kernels: int = 0,
    cap_bytes: float = GB10_L2_BYTES,
) -> float:
    """Continuous GB10 memory-hierarchy time (L2 + smooth DRAM miss + fixed kernel launch overhead)."""
    hit = max_hit * gb10_l2_hit_frac(ws_bytes, cap_bytes=cap_bytes)
    dram_b = total_bytes * (1.0 - hit)
    t_l2 = total_bytes / (GB10_L2_GBS * 1e9)
    t_dram = dram_b / (GB10_DRAM_GBS * 1e9)
    return max(t_l2, t_dram) + n_kernels * GB10_LAUNCH_S


@dataclass
class RooflineRow:
    label: str
    shape: str
    val: float
    roofline: float
    unit: str
    ms: float | None = None
    err: str = ""


def gb10_qkr_roofline_gbs(T: int, Hq: int, Hk: int, Dh: int) -> float:
    """Continuous GB10 bandwidth roofline (GB/s) for QK-Norm+RoPE fwd+bwd (LPDDR5X + smooth 24 MB L2)."""
    base = T * (Hq + Hk) * Dh * 2.0
    total_b = 5.0 * base
    ws_loop = 4.0 * base
    t_min = gb10_mem_time_s(total_b, ws_loop, max_hit=1.0, n_kernels=2)
    return total_b / (t_min * 1e9)


def gb10_dense_attn_roofline_tf(
    T: int, Hq: int, Hk: int, Dk: int, Dv: int, prec: str, act_e: int, *, max_span: int = 0,
) -> float:
    """Continuous GB10 roofline TF for dense fwd+bwd attention (sustained TC+SFU vs smooth L2/DRAM)."""
    p = prec.lower().strip()
    flops = (8.0 * Dk + 6.0 * Dv) * Hq * act_e
    if p == "nvfp4_sp":
        t_mma = (
            (4.0 * Dk + 2.0 * Dv) / (GB10_TC_SUST_TF["nvfp4"] * 1e12)
            + (4.0 * Dk + 4.0 * Dv) / (GB10_TC_SUST_TF["nvfp4_sp"] * 1e12)
        ) * Hq * act_e
    else:
        t_mma = flops / (GB10_TC_SUST_TF[p] * 1e12)
    # Physical SFU softmax + mask/scale/quant overhead per active (q, k) score pair across fwd+bwd.
    t_compute = t_mma + (3.0 * Hq * act_e) / GB10_SFU_OPS

    fwd_io = 2.0 * T * (Hq * (Dk + Dv) + Hk * (Dk + Dv))
    total_io = 3.0 * fwd_io
    ws_loop = 2.0 * fwd_io
    hit = gb10_l2_hit_frac(ws_loop)
    dram_bytes = total_io * (1.0 - 0.65 * hit)
    span = min(T, max_span) if max_span > 0 else T
    bpe_kv = GB10_KV_BPE[p]
    kv_hk = span * (Dk + Dv) * bpe_kv
    kv_miss = 1.0 - gb10_l2_hit_frac(kv_hk)
    dram_bytes += 2.0 * (act_e / 128.0) * Hk * (Dk + Dv) * bpe_kv * kv_miss
    t_io = max(total_io / (GB10_L2_GBS * 1e9), dram_bytes / (GB10_DRAM_GBS * 1e9))

    min_time = math.hypot(t_compute, t_io) + 5 * GB10_LAUNCH_S
    return flops / (min_time * 1e12)


def gb10_gather_attn_roofline_tf(
    T: int, Hq: int, Hk: int, Dk: int, Dv: int, K_sp: int, prec: str, act_e: int,
) -> float:
    """Continuous GB10 roofline TF for gather-sparse fwd+bwd (mixed TC+score pipeline vs smooth L2/DRAM)."""
    p = prec.lower().strip()
    flops = (8.0 * Dk + 6.0 * Dv) * Hq * act_e
    if p == "nvfp4":
        # NVFP4 gather executes Q@K^T (fwd+bwd) & dO@V^T on OMMA and P@V, dQ, dK, dV on QMMA.
        t_mma = (
            (4.0 * Dk + 2.0 * Dv) / (GB10_TC_SUST_TF["nvfp4"] * 1e12)
            + (4.0 * Dk + 4.0 * Dv) / (GB10_TC_SUST_TF["mxfp8"] * 1e12)
        ) * Hq * act_e
    else:
        t_mma = flops / (GB10_TC_SUST_TF[p] * 1e12)
    # Per-score gather pipeline: fwd+bwd softmax + SMEM transpose & online quant of P^T / dS^T.
    t_compute = t_mma + (22.0 * Hq * act_e) / GB10_SFU_OPS

    fwd_io = 2.0 * T * (Hq * (Dk + Dv) + Hk * (Dk + Dv))
    idx_b = 4.0 * T * K_sp
    bpe_kv = GB10_KV_BPE[p]
    kv_gather_b = 2.0 * act_e * Hk * (Dk + Dv) * bpe_kv
    dkv_scatter_b = 2.0 * act_e * Hk * (Dk + Dv) * 2.0
    total_l2 = 3.0 * fwd_io + 2.0 * idx_b + kv_gather_b + dkv_scatter_b
    t_l2 = total_l2 / (GB10_L2_GBS * 1e9)

    ws_io = 2.0 * fwd_io + idx_b
    hit = gb10_l2_hit_frac(ws_io)
    dram_io = (3.0 * fwd_io + 2.0 * idx_b) * (1.0 - 0.65 * hit)
    kv_ws = T * Hk * (Dk + Dv) * bpe_kv
    dkv_ws = T * Hk * (Dk + Dv) * 2.0
    kv_spill = kv_ws * (1.0 - gb10_l2_hit_frac(kv_ws)) + dkv_ws * (1.0 - gb10_l2_hit_frac(dkv_ws))
    t_dram = (dram_io + kv_spill) / (GB10_DRAM_GBS * 1e9)

    min_time = math.hypot(t_compute, max(t_l2, t_dram)) + 7 * GB10_LAUNCH_S
    return flops / (min_time * 1e12)


def gb10_fused_attn_roofline_tf(
    T: int, Hq: int, Hk: int, Dk: int, Dv: int, Dout: int, prec: str, act_e: int, *, max_span: int = 0,
) -> float:
    """Continuous GB10 combined roofline TF for fused QKR -> Attn -> O_proj fwd+bwd."""
    p = prec.lower().strip()
    attn_fl = (8.0 * Dk + 6.0 * Dv) * Hq * act_e
    attn_rf = gb10_dense_attn_roofline_tf(T, Hq, Hk, Dk, Dv, p, act_e, max_span=max_span)
    attn_time = attn_fl / (attn_rf * 1e12)

    din = Hq * Dv
    gemm_fl = 6.0 * T * Dout * din
    oproj_tc_time = gemm_fl / (GB10_TC_SUST_TF[p] * 1e12)
    bpe_w = GB10_KV_BPE[p]
    act_b = 4.0 * (T * din + T * Dout)
    w_b = (2.0 * bpe_w + 2.0) * Dout * din
    oproj_total_b = act_b + w_b
    oproj_io_time = gb10_mem_time_s(oproj_total_b, oproj_total_b, max_hit=0.65, n_kernels=5)
    oproj_time = math.hypot(oproj_tc_time, oproj_io_time)

    qkr_b = 5.0 * T * (Hq + Hk) * Dk * 2.0
    qkr_gbs = gb10_qkr_roofline_gbs(T, Hq, Hk, Dk)
    qkr_time = qkr_b / (qkr_gbs * 1e9)
    min_time = attn_time + oproj_time + qkr_time
    return (attn_fl + gemm_fl) / (min_time * 1e12)


def rec_roofline_group(
    engine: str, group: str, rows: list[RooflineRow], *, rel_min: float = CLIFF_ROOFLINE_REL_MIN,
) -> None:
    """Evaluate a precision/op group at eff >= rel_min * best_actual_group_eff (no hidden low overrides)."""
    effs = [r.val / max(r.roofline, 1e-9) for r in rows if not r.err]
    best_eff = max(effs) if effs else 1.0
    for r in rows:
        if r.err:
            rec(CaseResult(engine, f"CLIFF:{group} {r.label}", r.shape, "FAIL", detail=r.err[:140]))
            continue
        eff = r.val / max(r.roofline, 1e-9)
        vs_best = eff / max(best_eff, 1e-9)
        ok = vs_best >= rel_min
        ms_pfx = (f"{r.ms:.3f}ms | " if r.ms < 10.0 else f"{r.ms:.2f}ms | ") if r.ms is not None else ""
        rec(CaseResult(
            engine, f"CLIFF:{group} {r.label}", r.shape, "PASS" if ok else "FAIL",
            None, 0, None,
            f"{ms_pfx}{r.val:.1f}/{r.roofline:.1f} {r.unit} "
            f"(rf={eff * 100:.1f}%, vs_best={vs_best * 100:.1f}%, min={rel_min * 100:.0f}%)",
        ))


@dataclass
class CaseResult:
    engine: str
    name: str
    shape: str
    status: str
    cos_min: float | None = None
    spills: int = 0
    cg_ok: bool | None = None
    detail: str = ""


RESULTS: list[CaseResult] = []


def cleanup() -> None:
    gc.collect()
    torch.cuda.synchronize()
    torch.cuda.empty_cache()


def rec(r: CaseResult) -> None:
    RESULTS.append(r)
    cs = f"cos={r.cos_min:.5f}" if (r.cos_min is not None and not math.isnan(r.cos_min)) else "cos=N/A"
    cg = "CG:OK" if r.cg_ok is True else ("CG:FAIL" if r.cg_ok is False else "CG:-")
    print(f"  [{r.status:4s}] {r.engine:6s} | {r.name:34s} | {r.shape:28s} | {cs:11s} | sp={r.spills} | {cg:7s} | {r.detail}")


def rec_cliff(
    engine: str, group: str, label: str, shape: str,
    val: float, base: float, unit: str, min_ratio: float = CLIFF_MIN_RATIO,
    ms: float | None = None,
) -> None:
    ratio = val / max(base, 1e-9)
    ok = ratio >= min_ratio
    ms_pfx = (f"{ms:.3f}ms | " if ms < 10.0 else f"{ms:.2f}ms | ") if ms is not None else ""
    rec(CaseResult(
        engine, f"CLIFF:{group} {label}", shape, "PASS" if ok else "FAIL",
        None, 0, None,
        f"{ms_pfx}{val:.1f} {unit} vs canon {base:.1f} {unit} ({ratio * 100:.1f}%, min {min_ratio * 100:.0f}%)",
    ))


def check_finite(*tensors: torch.Tensor | None) -> bool:
    for t in tensors:
        if t is None:
            continue
        if not torch.isfinite(t).all().item():
            return False
    return True


def run_case(engine: str, name: str, shape: str, fn: Callable[[], tuple]) -> None:
    try:
        cos_min, spills, cg_ok, ok, detail = fn()
        rec(CaseResult(engine, name, shape, "PASS" if ok else "FAIL", cos_min, spills, cg_ok, detail))
    except Exception as exc:
        tb = traceback.format_exc().strip().splitlines()[-1]
        rec(CaseResult(engine, name, shape, "FAIL", None, -1, None, f"{type(exc).__name__}: {str(exc)[:140]} ({tb[:60]})"))
    finally:
        cleanup()


def audit_no_magic_shape_hardcoding() -> bool:
    """Static audit (#47): reject hardcoded benchmark/model dimensions in csrc/ and modeltape/ops/."""
    pat = re.compile(r"\b(?:==|!=)\s*(?:3840|3072|3584|5120|2688|3328|2777|3000|14336|11008|15360|1408|1152|151936|128256|262144)\b")
    hits: list[str] = []
    for folder in (ROOT / "csrc", ROOT / "modeltape" / "ops", ROOT / "modeltape" / "optim"):
        if not folder.exists():
            continue
        for p in sorted(folder.rglob("*")):
            if p.suffix not in (".cu", ".cuh", ".py"):
                continue
            for lineno, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                code = line.split("//", 1)[0].split("#", 1)[0]
                if pat.search(code):
                    hits.append(f"{p.relative_to(ROOT)}:{lineno}: {code.strip()}")
    if hits:
        for h in hits:
            rec(CaseResult("audit", "MAGIC_SHAPE_HARDCODING", "-", "FAIL", detail=h[:140]))
        return False
    print("[PASS] Static Audit (#47): ZERO hardcoded model/benchmark shape checks across csrc/, ops/, optim/!")
    return True
