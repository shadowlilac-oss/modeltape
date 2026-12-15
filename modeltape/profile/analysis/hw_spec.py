"""NVIDIA Grace-Blackwell GB10 (SM121A) hardware spec, Goodput palette & JSON helpers."""

from __future__ import annotations

import math
from typing import Any

SCHEMA_VERSION = 1

# =============================================================================
# NVIDIA Grace-Blackwell GB10 (SM121A) Hardware Reference Specification
# =============================================================================
GB10_UNIFIED_RAM_BYTES: int = 128 * (1024 ** 3)  # 128 GiB coherent LPDDR5X
GB10_PEAK_BW_GBPS: float = 273.0                 # 273 GB/s LPDDR5X peak bandwidth
GB10_NUM_SMS: int = 48
GB10_SMEM_PER_SM_KB: float = 99.0                # 99 KB opt-in SMEM / SM
GB10_GRACE_CORES: int = 20

GB10_PEAK_TFLOPS: dict[str, float] = {
    "bf16": 250.0,           # HMMA.16816.F32
    "f16": 250.0,            # HMMA.16816.F32
    "mxfp8": 500.0,          # QMMA.SF.16832
    "fp8": 500.0,            # QMMA.SF.16832
    "mxfp8_sparse": 1000.0,  # SP.QMMA.SF.16864
    "nvfp4": 1000.0,         # OMMA.SF.16864
    "fp4": 1000.0,           # OMMA.SF.16864
    "nvfp4_sparse": 2000.0,  # SP.OMMA.SF.168128 (2:4 / 4:8 sparse)
    "nvfp4_adaptive": 1600.0,        # Adaptive 1.25-pass SP.OMMA.SF.168128
    "nvfp4_adaptive_rr": 1600.0,     # Unbiased Russian-Roulette 1.25-pass
    "nvfp4_mixed": 1333.0,           # Dense fwd + sparse NVFP4 dX + sparse MXFP8 dW
    "nvfp4_adaptive_mixed": 1450.0,  # Adaptive fwd + sparse NVFP4 dX + sparse MXFP8 dW
    "nvfp4_pair_glu": 1800.0,        # Pair-routed 4:8 gated FFN w_down
    "nvfp4_pca": 1700.0,             # 8x8 Block-PCA + 1.15-pass adaptive
    "nvfp4_lowrank": 1650.0,         # Sparse 4:8 base + dense rank-r residual
    "hybrid": 750.0,                 # MXFP8 fwd + NVFP4 bwd exact CE
    "sparse_2_4": 2000.0,    # Alias for 2:4 Sparse NVFP4
    "f32": 62.5,
}

GB10_ROOFLINE_CEILINGS: list[dict[str, Any]] = [
    {
        "key": "bf16",
        "label": "BF16 HMMA.16816",
        "tflops": 250.0,
        "ridge_ai": round(250.0 * 1e3 / GB10_PEAK_BW_GBPS, 2),
        "color": "#1a73e8",
    },
    {
        "key": "mxfp8",
        "label": "MXFP8 QMMA.SF",
        "tflops": 500.0,
        "ridge_ai": round(500.0 * 1e3 / GB10_PEAK_BW_GBPS, 2),
        "color": "#00897b",
    },
    {
        "key": "nvfp4",
        "label": "NVFP4 OMMA.SF",
        "tflops": 1000.0,
        "ridge_ai": round(1000.0 * 1e3 / GB10_PEAK_BW_GBPS, 2),
        "color": "#e37400",
    },
    {
        "key": "nvfp4_sparse",
        "label": "2:4 Sparse SP.OMMA",
        "tflops": 2000.0,
        "ridge_ai": round(2000.0 * 1e3 / GB10_PEAK_BW_GBPS, 2),
        "color": "#9334e6",
    },
]

GB10_SM121A_SPEC: dict[str, Any] = {
    "name": "NVIDIA Grace-Blackwell GB10 (SM121A)",
    "short_name": "GB10 SM121A",
    "arch": "sm_121a",
    "num_sms": GB10_NUM_SMS,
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
