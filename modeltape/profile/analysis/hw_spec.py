"""NVIDIA Grace-Blackwell GB10 (SM121A / GB20B) hardware spec, precision metadata & JSON helpers."""

from __future__ import annotations

import math
from typing import Any

SCHEMA_VERSION = 2

# =============================================================================
# NVIDIA Grace-Blackwell GB10 (SM121A / GB20B) Hardware Reference Specification
# =============================================================================
GB10_UNIFIED_RAM_BYTES: int = 128 * (1024 ** 3)  # 128 GiB coherent LPDDR5X
GB10_PEAK_BW_GBPS: float = 273.0                 # 273 GB/s LPDDR5X peak bandwidth
GB10_NUM_SMS: int = 48
GB10_MAX_SM_CLOCK_MHZ: float = 3003.0            # 3.003 GHz peak SM boost clock
GB10_L2_SIZE_BYTES: int = 24 * (1024 ** 2)       # 24 MiB L2 cache
GB10_SMEM_PER_SM_KB: float = 99.0                # 99 KB opt-in SMEM / SM
GB10_GRACE_CORES: int = 20

# True GB10 (SM121A) dense & 2:4 sparse silicon TFLOP/s ceilings at 3.003 GHz boost:
#   - BF16/FP16 dense HMMA.16816.F32: 125 TFLOP/s
#   - MXFP8/FP8 dense QMMA.SF.16832:  250 TFLOP/s (2:4 sparse: 500 TFLOP/s)
#   - NVFP4/FP4 dense OMMA.SF.16864:  500 TFLOP/s (2:4 / 4:8 sparse: 1000 TFLOP/s)
#   - FP32 vector FFMA:               36.9 TFLOP/s (48 SMs * 128 cores * 2 FMA * 3.003 GHz)
GB10_PEAK_TFLOPS: dict[str, float] = {
    "bf16": 125.0,
    "f16": 125.0,
    "mxfp8": 250.0,
    "fp8": 250.0,
    "mxfp8_sparse": 500.0,
    "nvfp4": 500.0,
    "nvfp4_e8": 500.0,               # PTX 9.1 Block-16 UE8M0 FP4 (OMMA.SF.16864.E8.4X)
    "fp4": 500.0,
    "nvfp4_sparse": 1000.0,
    "nvfp4_adaptive": 800.0,         # Adaptive 1.25-pass SP.OMMA.SF.168128
    "nvfp4_adaptive_rr": 800.0,      # Unbiased Russian-Roulette 1.25-pass
    "nvfp4_mixed": 667.0,            # Dense fwd + sparse NVFP4 dX + sparse MXFP8 dW
    "nvfp4_adaptive_mixed": 725.0,   # Adaptive fwd + sparse NVFP4 dX + sparse MXFP8 dW
    "nvfp4_pair_glu": 900.0,         # Pair-routed 4:8 gated FFN w_down
    "nvfp4_pca": 850.0,              # 8x8 Block-PCA + 1.15-pass adaptive
    "nvfp4_lowrank": 825.0,          # Sparse 4:8 base + dense rank-r residual
    "hybrid": 375.0,                 # MXFP8 fwd + NVFP4 bwd CE
    "sparse_2_4": 1000.0,            # Alias for 2:4 Sparse NVFP4
    "f32": 36.9,
    "vector": 36.9,                  # Non-TC vector / norm / RoPE / elemwise (FP32 ALU peak)
}

PRECISION_META: dict[str, dict[str, str]] = {
    "nvfp4": {"label": "NVFP4 Dense", "short": "NVFP4", "sass": "OMMA.SF.16864", "color": "#e37400"},
    "nvfp4_e8": {"label": "NVFP4-E8 (Block-16 UE8M0)", "short": "FP4-E8", "sass": "OMMA.SF.16864.E8.4X", "color": "#f57c00"},
    "fp4": {"label": "NVFP4 Dense", "short": "NVFP4", "sass": "OMMA.SF.16864", "color": "#e37400"},
    "nvfp4_sparse": {"label": "NVFP4 2:4/4:8 Sparse", "short": "NVFP4-SP", "sass": "SP.OMMA.SF.168128", "color": "#9334e6"},
    "sparse_2_4": {"label": "NVFP4 2:4 Sparse", "short": "NVFP4-SP", "sass": "SP.OMMA.SF.168128", "color": "#9334e6"},
    "nvfp4_adaptive": {"label": "NVFP4 Adaptive", "short": "NVFP4-ADP", "sass": "SP.OMMA.SF.168128", "color": "#a142f4"},
    "nvfp4_adaptive_rr": {"label": "NVFP4 Adaptive RR", "short": "NVFP4-RR", "sass": "SP.OMMA.SF.168128", "color": "#a142f4"},
    "nvfp4_mixed": {"label": "NVFP4 Mixed", "short": "NVFP4-MIX", "sass": "OMMA/SP.QMMA", "color": "#c5221f"},
    "nvfp4_adaptive_mixed": {"label": "NVFP4 Adaptive Mixed", "short": "NVFP4-AMX", "sass": "SP.OMMA/SP.QMMA", "color": "#c5221f"},
    "nvfp4_pair_glu": {"label": "NVFP4 Pair-GLU", "short": "NVFP4-GLU", "sass": "SP.OMMA.SF.168128", "color": "#9334e6"},
    "nvfp4_pca": {"label": "NVFP4 Block-PCA", "short": "NVFP4-PCA", "sass": "SP.OMMA.SF.168128", "color": "#9334e6"},
    "nvfp4_lowrank": {"label": "NVFP4 Sparse+LR", "short": "NVFP4-LR", "sass": "SP.OMMA+OMMA", "color": "#9334e6"},
    "mxfp8": {"label": "MXFP8 Dense", "short": "MXFP8", "sass": "QMMA.SF.16832", "color": "#00897b"},
    "fp8": {"label": "FP8 Tensor-Scaled", "short": "FP8", "sass": "QMMA.16832", "color": "#0097a7"},
    "mxfp8_sparse": {"label": "MXFP8 2:4 Sparse", "short": "MXFP8-SP", "sass": "SP.QMMA.SF.16864", "color": "#00acc1"},
    "hybrid": {"label": "MXFP8 / NVFP4 Hybrid", "short": "HYBRID", "sass": "QMMA/OMMA.SF", "color": "#00897b"},
    "bf16": {"label": "BF16 Tensor Core", "short": "BF16", "sass": "HMMA.16816.F32", "color": "#1a73e8"},
    "f16": {"label": "FP16 Tensor Core", "short": "FP16", "sass": "HMMA.16816.F32", "color": "#1a73e8"},
    "f32": {"label": "FP32 Vector", "short": "FP32", "sass": "FFMA.256B", "color": "#5f6368"},
    "vector": {"label": "Vector / Norm / Elem", "short": "VEC", "sass": "LDG/STG/FFMA", "color": "#5f6368"},
}

GB10_ROOFLINE_CEILINGS: list[dict[str, Any]] = [
    {
        "key": "bf16",
        "label": "BF16 HMMA.16816",
        "tflops": 125.0,
        "ridge_ai": round(125.0 * 1e3 / GB10_PEAK_BW_GBPS, 2),
        "color": "#1a73e8",
    },
    {
        "key": "mxfp8",
        "label": "MXFP8 QMMA.SF",
        "tflops": 250.0,
        "ridge_ai": round(250.0 * 1e3 / GB10_PEAK_BW_GBPS, 2),
        "color": "#00897b",
    },
    {
        "key": "nvfp4",
        "label": "NVFP4 OMMA.SF",
        "tflops": 500.0,
        "ridge_ai": round(500.0 * 1e3 / GB10_PEAK_BW_GBPS, 2),
        "color": "#e37400",
    },
    {
        "key": "nvfp4_sparse",
        "label": "2:4 Sparse SP.OMMA",
        "tflops": 1000.0,
        "ridge_ai": round(1000.0 * 1e3 / GB10_PEAK_BW_GBPS, 2),
        "color": "#9334e6",
    },
]

GB10_SM121A_SPEC: dict[str, Any] = {
    "name": "NVIDIA Grace-Blackwell GB10 (SM121A)",
    "short_name": "GB10 SM121A",
    "arch": "sm_121a",
    "num_sms": GB10_NUM_SMS,
    "max_sm_clock_mhz": GB10_MAX_SM_CLOCK_MHZ,
    "l2_size_bytes": GB10_L2_SIZE_BYTES,
    "l2_size_mb": round(GB10_L2_SIZE_BYTES / (1024 ** 2), 1),
    "smem_per_sm_kb": GB10_SMEM_PER_SM_KB,
    "unified_ram_bytes": GB10_UNIFIED_RAM_BYTES,
    "unified_ram_gb": 128.0,
    "peak_bw_gbps": GB10_PEAK_BW_GBPS,
    "grace_cpu_cores": GB10_GRACE_CORES,
    "peak_tflops": dict(GB10_PEAK_TFLOPS),
    "ceilings": GB10_ROOFLINE_CEILINGS,
}

# Canonical 8-segment Goodput breakdown palette (XProf Material 3 harmonious)
BREAKDOWN_META: tuple[tuple[str, str, str], ...] = (
    ("useful_compute", "Useful Compute", "#188038"),
    ("recompute", "@recompute", "#f29900"),
    ("packing_slack", "Packing Slack", "#a142f4"),
    ("dataloader_stall", "DataLoader Stall", "#d93025"),
    ("comm_sync", "COMM Sync", "#1a73e8"),
    ("nvme_io", "NVMe IO", "#00897b"),
    ("optimizer_step", "Optimizer Step", "#e37400"),
    ("launch_overhead", "Launch Overhead", "#80868b"),
)


def precision_meta(prec: str) -> dict[str, str]:
    key = str(prec or "bf16").lower().strip()
    if key in PRECISION_META:
        return PRECISION_META[key]
    return {"label": key.upper(), "short": key.upper(), "sass": "TC", "color": "#5f6368"}


def _safe_float(v: Any, default: float = 0.0) -> float:
    try:
        f = float(v)
        return f if math.isfinite(f) else default
    except Exception:
        return default


def _json_safe(obj: Any) -> Any:
    """Convert tuples, OpKinds, SubOps, etc. into clean JSON-serializable primitives."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else 0.0
    if isinstance(obj, (list, tuple)):
        return [_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items() if not str(k).startswith("_raw")}
    if hasattr(obj, "name") and hasattr(obj, "value"):  # Enum
        return str(obj.name)
    if hasattr(obj, "__dict__"):
        return {str(k): _json_safe(v) for k, v in vars(obj).items()}
    return str(obj)
