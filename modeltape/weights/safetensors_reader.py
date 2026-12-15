"""Lazy, zero-PyTorch reader for single or sharded HuggingFace `.safetensors` checkpoints."""

from __future__ import annotations

import fnmatch
import hashlib
import json
import struct
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from modeltape.dist.spec import ShardKind
from modeltape.runtime.tensor import GpuTensor
from modeltape.weights.safetensors_slice import SafeTensorSlice, _ShardHandle, _TensorMeta
from modeltape.weights.safetensors_utils import ST_DTYPE_INFO, _convert_raw_bytes


class SafeTensors:
    """Lazy, zero-PyTorch reader for single or sharded HuggingFace .safetensors checkpoints.

    - Parses ONLY tiny JSON headers on init (zero full-file RAM load).
    - Maps shard files lazily via mmap and issues POSIX_FADV_DONTNEED / MADV_DONTNEED after every read.
    - Automatically tracks consumed keys for strict checkpoint completeness validation.
    """

    def __init__(self, path: str | Path) -> None:
        self.root = Path(path)
        if not self.root.exists():
            raise FileNotFoundError(f"SafeTensors path not found: {self.root}")

        self._shards: list[_ShardHandle] = []
        self._meta: dict[str, _TensorMeta] = {}
        self.metadata: dict[str, str] = {}
        self._consumed: set[str] = set()
        self.bytes_read: int = 0
        self.evicted_bytes: int = 0
        self.evict_calls: int = 0

        shard_files = self._discover_shards(self.root)
        if not shard_files:
            raise FileNotFoundError(f"No .safetensors files found at {self.root}")

        for shard_idx, fp in enumerate(shard_files):
            st = fp.stat()
            with fp.open("rb") as f:
                hdr_len_raw = f.read(8)
                if len(hdr_len_raw) != 8:
                    raise ValueError(f"Truncated safetensors header length in {fp}")
                hdr_len = struct.unpack("<Q", hdr_len_raw)[0]
                hdr_raw = f.read(hdr_len)
                if len(hdr_raw) != hdr_len:
                    raise ValueError(f"Truncated safetensors header in {fp}")
            hdr_sha = hashlib.sha256(hdr_raw).hexdigest()
            hdr = json.loads(hdr_raw.decode("utf-8"))
            data_base = 8 + hdr_len

            self._shards.append(
                _ShardHandle(
                    path=fp,
                    file_size=int(st.st_size),
                    mtime_ns=int(st.st_mtime_ns),
                    header_sha256=hdr_sha,
                    data_base=data_base,
                )
            )
            for k, info in hdr.items():
                if k == "__metadata__":
                    if isinstance(info, dict):
                        self.metadata.update({str(mk): str(mv) for mk, mv in info.items()})
                    continue
                raw_dt = str(info["dtype"])
                dt_info = ST_DTYPE_INFO.get(raw_dt)
                if dt_info is None:
                    raise ValueError(f"Unsupported safetensors dtype {raw_dt!r} for key {k!r} in {fp}")
                mt_dt, elem_b = dt_info
                shape = tuple(int(d) for d in info["shape"])
                lo, hi = int(info["data_offsets"][0]), int(info["data_offsets"][1])
                if k in self._meta:
                    raise ValueError(f"Duplicate key {k!r} across safetensors shards")
                self._meta[k] = _TensorMeta(
                    key=k,
                    shard_idx=shard_idx,
                    file_path=fp,
                    raw_dtype=raw_dt,
                    dtype=mt_dt,
                    elem_bytes=elem_b,
                    shape=shape,
                    data_offset=data_base + lo,
                    nbytes=hi - lo,
                )

    @staticmethod
    def _discover_shards(root: Path) -> list[Path]:
        if root.is_file():
            if root.name.endswith(".index.json"):
                idx = json.loads(root.read_text(encoding="utf-8"))
                wmap = idx.get("weight_map", {})
                seen: set[Path] = set()
                out: list[Path] = []
                for rel in wmap.values():
                    p = (root.parent / rel).resolve()
                    if p not in seen:
                        seen.add(p)
                        out.append(p)
                return sorted(out)
            return [root]

        index_candidates = [
            root / "model.safetensors.index.json",
            *sorted(root.glob("*.safetensors.index.json")),
        ]
        for idx_path in index_candidates:
            if idx_path.is_file():
                idx = json.loads(idx_path.read_text(encoding="utf-8"))
                wmap = idx.get("weight_map", {})
                seen = set()
                out = []
                for rel in wmap.values():
                    p = (root / rel).resolve()
                    if p not in seen:
                        seen.add(p)
                        out.append(p)
                if out:
                    return sorted(out)

        return sorted(p for p in root.glob("*.safetensors") if p.is_file())

    @property
    def files(self) -> list[Path]:
        return [s.path for s in self._shards]

    def keys(self) -> list[str]:
        return list(self._meta.keys())

    def __len__(self) -> int:
        return len(self._meta)

    def __contains__(self, key: object) -> bool:
        return key in self._meta

    def __iter__(self) -> Iterator[str]:
        return iter(self._meta)

    def __getitem__(self, key: str) -> SafeTensorSlice:
        m = self._meta.get(key)
        if m is None:
            raise KeyError(f"Tensor {key!r} not found in SafeTensors({self.root})")
        return SafeTensorSlice(
            parent=self,
            key=m.key,
            shard_idx=m.shard_idx,
            file_path=m.file_path,
            dtype=m.dtype,
            raw_dtype=m.raw_dtype,
            elem_bytes=m.elem_bytes,
            shape=m.shape,
            base_shape=m.shape,
            data_offset=m.data_offset,
            nbytes=m.nbytes,
        )

    def mark_consumed(self, key: str) -> None:
        if key in self._meta:
            self._consumed.add(key)

    @property
    def consumed_keys(self) -> set[str]:
        return set(self._consumed)

    def unconsumed_keys(self, ignore: Sequence[str] | str = ()) -> list[str]:
        pats = (ignore,) if isinstance(ignore, str) else tuple(ignore)
        out: list[str] = []
        for k in self._meta:
            if k in self._consumed:
                continue
            if any(fnmatch.fnmatchcase(k, pat) for pat in pats):
                continue
            out.append(k)
        return sorted(out)

    def reset_consumed(self) -> None:
        self._consumed.clear()

    def header_fingerprint(self) -> str:
        """Fast cryptographic fingerprint of shard filenames, sizes, mtimes, and JSON headers (zero body read)."""
        h = hashlib.sha256()
        for s in self._shards:
            h.update(s.path.name.encode("utf-8"))
            h.update(struct.pack("<QQ", s.file_size, s.mtime_ns))
            h.update(s.header_sha256.encode("ascii"))
        return h.hexdigest()

    def evict_all(self) -> None:
        for s in self._shards:
            ev = s.evict()
            if ev > 0:
                self.evicted_bytes += ev
                self.evict_calls += 1

    def close(self) -> None:
        for s in self._shards:
            s.close()

    def __enter__(self) -> SafeTensors:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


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
    alias_to_param: dict[str, str] = {pname: pname for pname in params}
    if aliases:
        for pname, alias in aliases.items():
            if alias:
                alias_to_param[alias] = pname

    loaded: set[str] = set()
    with SafeTensors(path) as hf:
        for st_name in hf.keys():
            pname = alias_to_param.get(st_name)
            if pname is None or pname not in params:
                continue
            dst = params[pname]
            sl = hf[st_name]
            full_shape = sl.shape

            if dst.shard.kind != ShardKind.REPLICATED and dst.shard.world_size > 1:
                dim = dst.shard.dim
                s0, s1 = dst.shard.slice_bounds(full_shape)
                sl = sl.slice_dim(dim, s0, s1)

            local_shape = sl.shape
            if tuple(local_shape) != dst.shape:
                raise ValueError(
                    f"Checkpoint shape mismatch for '{st_name}' -> '{pname}': "
                    f"file slice {local_shape} vs model param {dst.shape}"
                )
            raw = sl.read_bytes()
            raw_conv = _convert_raw_bytes(raw, sl.dtype, dst.dtype, local_shape)
            dst.copy_from_bytes(raw_conv)
            loaded.add(pname)

    missing = sorted(set(params.keys()) - loaded)
    if strict and missing:
        raise KeyError(f"Missing parameters in safetensors checkpoint: {missing[:10]}")
    return sorted(loaded), missing


__all__ = [
    "SafeTensors",
    "SafeTensorSlice",
    "_ShardHandle",
    "_TensorMeta",
    "load_safetensors",
]
