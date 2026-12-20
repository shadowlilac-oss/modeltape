"""Pure-NumPy reference encoders/decoders and shared weight-loader test fixtures (zero PyTorch)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # type: ignore

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from modeltape import DistConfig, Model
from modeltape.weights.safetensors.writer import ShardedSafeTensorsWriter

_E2M1_LUT: Any = None
_E4M3_LUT: Any = None
_E4M3_FINITE_VALS: Any = None


def init_luts() -> None:
    global _E2M1_LUT, _E4M3_LUT, _E4M3_FINITE_VALS
    if _E2M1_LUT is not None:
        return
    _E2M1_LUT = np.array(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0],
        dtype=np.float32,
    )
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        s = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0xF
        man = b & 0x7
        if exp == 15 and man == 7:
            lut[b] = np.nan
        elif exp == 0:
            lut[b] = s * (man / 8.0) * (2.0 ** -6)
        else:
            lut[b] = s * (1.0 + man / 8.0) * (2.0 ** (exp - 7))
    _E4M3_LUT = lut
    _E4M3_FINITE_VALS = _E4M3_LUT[:127]


def get_e4m3_lut() -> Any:
    init_luts()
    return _E4M3_LUT


def encode_e4m3_nearest(arr: Any) -> Any:
    init_luts()
    a = np.asarray(arr, dtype=np.float32)
    sign = np.where(a < 0, np.uint8(0x80), np.uint8(0))
    mag = np.clip(np.abs(a), 0.0, 448.0)
    idx = np.abs(mag[..., None] - _E4M3_FINITE_VALS[None, ...]).argmin(axis=-1).astype(np.uint8)
    return (sign | idx).astype(np.uint8)


def encode_ue4m3_nearest(arr: Any) -> Any:
    init_luts()
    mag = np.clip(np.maximum(np.asarray(arr, dtype=np.float32), 0.0), 0.0, 448.0)
    idx = np.abs(mag[..., None] - _E4M3_FINITE_VALS[None, ...]).argmin(axis=-1).astype(np.uint8)
    return idx


def encode_e2m1_nibbles(arr: Any) -> Any:
    init_luts()
    a = np.asarray(arr, dtype=np.float32)
    pos_lut = _E2M1_LUT[:8]
    sign = np.where(a < 0, np.uint8(8), np.uint8(0))
    mag = np.clip(np.abs(a), 0.0, 6.0)
    idx = np.abs(mag[..., None] - pos_lut[None, ...]).argmin(axis=-1).astype(np.uint8)
    nib = sign | idx
    even = nib[..., 0::2]
    odd = nib[..., 1::2]
    return (even | (odd << np.uint8(4))).astype(np.uint8)


def decode_e2m1_packed(packed: Any) -> Any:
    init_luts()
    lo = packed & np.uint8(0x0F)
    hi = (packed >> np.uint8(4)) & np.uint8(0x0F)
    out = np.empty(packed.shape[:-1] + (packed.shape[-1] * 2,), dtype=np.float32)
    out[..., 0::2] = _E2M1_LUT[lo]
    out[..., 1::2] = _E2M1_LUT[hi]
    return out


def decode_ue8m0(codes: Any) -> Any:
    c = np.asarray(codes, dtype=np.uint32)
    f = (c << np.uint32(23)).view(np.float32)
    return np.where(c == 0, 0.0, f).astype(np.float32)


def cosine_sim(a: Any, b: Any) -> float:
    af = a.astype(np.float64).ravel()
    bf = b.astype(np.float64).ravel()
    na = np.linalg.norm(af)
    nb = np.linalg.norm(bf)
    if na < 1e-12 and nb < 1e-12:
        return 1.0
    return float(np.dot(af, bf) / (max(na, 1e-12) * max(nb, 1e-12)))


def write_st_dict(
    out_path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]], max_shard_bytes: int = 1 << 30
) -> None:
    w = ShardedSafeTensorsWriter(out_path, max_shard_bytes=max_shard_bytes)
    for k, (st_dt, shape, raw) in tensors.items():
        w.write_bytes(k, st_dt, shape, raw)
    w.finalize()


def has_cuda_gpu() -> bool:
    try:
        from modeltape.runtime.cuda_driver import CudaDriver

        CudaDriver.get()
        return True
    except Exception:
        return False


def tiny_linear_model(
    M: int = 128, K: int = 128, T: int = 32, *, init: bool = False, dist: DistConfig | None = None
) -> Model:
    src = f"""
model TinyLin<M={M}, K={K}, T={T}>:
    param w: [M, K]
    def forward(x: [T, K]) -> [T, M]:
        return linear(x, w)
"""
    return Model.from_source(src, init=init, dist=dist, enable_autodiff=False, cudagraph=False)
