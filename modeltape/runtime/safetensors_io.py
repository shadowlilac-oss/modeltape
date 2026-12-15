"""Pure-Python, zero-PyTorch shard-aware safetensors loader & saver (direct mmap -> cuMemcpyHtoD)."""

from __future__ import annotations

import json
import mmap
import struct
from pathlib import Path

from modeltape.dist.spec import ShardKind
from modeltape.ir.graph import DTYPE_BYTES, numel


def dtype_bytes(dt: str) -> int:
    return int(DTYPE_BYTES.get(dt, 2))
from modeltape.runtime.tensor import GpuTensor, bf16_bytes_to_f32_numpy, f32_to_bf16_bytes

_ST_TO_MT_DTYPE = {
    "BF16": "bf16",
    "F32": "f32",
    "I32": "i32",
    "I64": "i64",
    "U8": "u8",
}
_MT_TO_ST_DTYPE = {v: k for k, v in _ST_TO_MT_DTYPE.items()}


def save_safetensors(path: str | Path, tensors: dict[str, GpuTensor], metadata: dict[str, str] | None = None) -> None:
    """Write GPU tensors directly to a standard HuggingFace-compatible .safetensors file (zero PyTorch)."""
    header: dict[str, object] = {}
    if metadata:
        header["__metadata__"] = metadata

    blobs: list[bytes] = []
    offset = 0
    for name in sorted(tensors.keys()):
        t = tensors[name]
        st_dt = _MT_TO_ST_DTYPE.get(t.dtype)
        if st_dt is None:
            raise ValueError(f"Unsupported safetensors save dtype '{t.dtype}' for '{name}'")
        raw = t.to_bytes()
        end = offset + len(raw)
        header[name] = {"dtype": st_dt, "shape": list(t.shape), "data_offsets": [offset, end]}
        blobs.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment per safetensors best practice
    pad = (8 - (len(header_bytes) % 8)) % 8
    header_bytes += b" " * pad

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("wb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for b in blobs:
            f.write(b)


def _convert_raw_bytes(raw: bytes, src_dtype: str, dst_dtype: str, shape: tuple[int, ...]) -> bytes:
    if src_dtype == dst_dtype:
        return raw
    import numpy as np  # type: ignore

    if src_dtype == "f32" and dst_dtype == "bf16":
        return f32_to_bf16_bytes(np.frombuffer(raw, dtype=np.float32))
    if src_dtype == "bf16" and dst_dtype == "f32":
        return bf16_bytes_to_f32_numpy(raw, shape).astype(np.float32).tobytes()
    raise ValueError(f"Unsupported safetensors dtype conversion {src_dtype} -> {dst_dtype}")


def load_safetensors(
    path: str | Path,
    params: dict[str, GpuTensor],
    *,
    aliases: dict[str, str] | None = None,
    strict: bool = False,
) -> tuple[list[str], list[str]]:
    """Load safetensors file(s) directly into GPU Param tensors, slicing automatically for sharded Params.

    Returns (loaded_names, missing_names).
    """
    p = Path(path)
    files = sorted(p.glob("*.safetensors")) if p.is_dir() else [p]
    alias_to_param: dict[str, str] = {}
    for pname in params:
        alias_to_param[pname] = pname
    if aliases:
        for pname, alias in aliases.items():
            if alias:
                alias_to_param[alias] = pname

    loaded: set[str] = set()
    for fp in files:
        with fp.open("rb") as f:
            with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
                hdr_len = struct.unpack("<Q", mm[:8])[0]
                hdr = json.loads(mm[8 : 8 + hdr_len].decode("utf-8"))
                data_base = 8 + hdr_len

                for st_name, info in hdr.items():
                    if st_name == "__metadata__":
                        continue
                    pname = alias_to_param.get(st_name)
                    if pname is None or pname not in params:
                        continue
                    dst = params[pname]
                    src_dt = _ST_TO_MT_DTYPE.get(info["dtype"])
                    if src_dt is None:
                        raise ValueError(f"Unsupported safetensors dtype {info['dtype']} for {st_name}")
                    full_shape = tuple(int(d) for d in info["shape"])
                    lo_off, hi_off = info["data_offsets"]
                    raw = bytes(mm[data_base + lo_off : data_base + hi_off])

                    # Shard-aware slice when Param is FSDP/EP/TP sharded!
                    if dst.shard.kind != ShardKind.REPLICATED and dst.shard.world_size > 1:
                        dim = dst.shard.dim
                        s0, s1 = dst.shard.slice_bounds(full_shape)
                        if dim == 0:
                            row_stride = numel(full_shape[1:]) * dtype_bytes(src_dt)
                            raw = raw[s0 * row_stride : s1 * row_stride]
                            local_shape = (s1 - s0,) + full_shape[1:]
                        else:
                            import numpy as np  # type: ignore

                            elem_sz = dtype_bytes(src_dt)
                            view = np.frombuffer(raw, dtype=np.uint8).reshape(full_shape + (elem_sz,))
                            sl = [slice(None)] * (len(full_shape) + 1)
                            sl[dim] = slice(s0, s1)
                            sliced = np.ascontiguousarray(view[tuple(sl)])
                            raw = sliced.tobytes()
                            local_shape = sliced.shape[:-1]
                    else:
                        local_shape = full_shape

                    if tuple(local_shape) != dst.shape:
                        raise ValueError(
                            f"Checkpoint shape mismatch for '{st_name}' -> '{pname}': "
                            f"file slice {local_shape} vs model param {dst.shape}"
                        )
                    raw_conv = _convert_raw_bytes(raw, src_dt, dst.dtype, local_shape)
                    dst.copy_from_bytes(raw_conv)
                    loaded.add(pname)

    missing = sorted(set(params.keys()) - loaded)
    if strict and missing:
        raise KeyError(f"Missing parameters in safetensors checkpoint: {missing[:10]}")
    return sorted(loaded), missing
