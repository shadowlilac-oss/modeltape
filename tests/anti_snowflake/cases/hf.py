"""Anti-Snowflake stress cases: WeightLoader / csrc/weights/*.cu (odd/unaligned shapes)."""

from __future__ import annotations

import json
import struct
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import torch

from modeltape import Model
from modeltape.runtime.safetensors_io import SafeTensors
from tests.anti_snowflake.harness import run_case
from tests.bench.runner import cosine_sim


def _write_sf(path: Path, tensors: dict[str, np.ndarray]) -> None:
    hdr: dict[str, Any] = {}
    chunks: list[bytes] = []
    off = 0
    for name, arr in tensors.items():
        a = np.ascontiguousarray(arr, dtype=np.float32)
        raw = a.tobytes()
        hdr[name] = {"dtype": "F32", "shape": list(a.shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hb = json.dumps(hdr).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for c in chunks:
            f.write(c)


def stress_hf() -> None:
    print("\n=== [ANTI-SNOWFLAKE 7] WeightLoader / WeightQuant (Odd/Unaligned Shapes) ===")
    rng = np.random.default_rng(701)
    for cname, shape, qfmt in [
        ("ScaleSweep fp4 odd 73x192",    (73, 192),  "fp4"),
        ("ScaleSweep mxfp4 odd 17x128",  (17, 128),  "mxfp4"),
        ("ScaleSweep fp6 odd 73x192",    (73, 192),  "fp6"),
        ("ScaleSweep fp8 odd 17x73",     (17, 73),   "fp8"),
        ("ScaleSweep mxfp8 odd 131x192", (131, 192), "mxfp8"),
        ("BF16 transpose 73x131",        (73, 131),  "bf16"),
    ]:
        def _do(shape=shape, qfmt=qfmt):
            M, K = shape
            w_np = rng.normal(0.0, 0.05, size=(M, K)).astype(np.float32)
            src = f"model SfHF<M={M}, K={K}>:\n    param w: [M, K]\n    def forward(x: [4, K]) -> [4, M]:\n        return linear(x, w)\n"
            with tempfile.TemporaryDirectory() as td:
                sf_path = Path(td) / "model.safetensors"
                _write_sf(sf_path, {"w": w_np.T if qfmt == "bf16" else w_np})
                m = Model.from_source(src, init=False, cudagraph=False, enable_autodiff=False, strict_spills=True)
                with SafeTensors(sf_path) as hf, m.weight_loader(hf, default_dtype=qfmt, quant=("mse" if qfmt != "bf16" else "auto")) as wl:
                    wl.load("w", hf["w"].T if qfmt == "bf16" else "w")
                m.materialize_compute_weights()
                got = m.param_dict()["w"].to_numpy()
                sp = max((max(k.spill_stores, k.spill_loads) for c in m.cubins.values() for k in c.kernels), default=0)
                m.close()
            c = cosine_sim(torch.from_numpy(got), torch.from_numpy(w_np))
            gate = 0.999 if qfmt in ("bf16", "fp8", "mxfp8") else (0.995 if qfmt == "fp6" else 0.985)
            return c, sp, None, (np.isfinite(got).all() and sp == 0 and c >= gate), f"qfmt={qfmt}"
        run_case("hf", cname, f"{shape[0]}x{shape[1]}", _do)
