"""On-disk checkpoint format, zero-pickle JSON codec, RNG state capture/restore, and atomic NVMe commit.

Uses `ShardedSafeTensorsWriter` (bounded RAM + `POSIX_FADV_DONTNEED` GB10 page-cache eviction)
and sibling temporary-directory staging + `fsync` + `os.replace`.
"""

from __future__ import annotations

import base64
import copy
import json
import os
import random
import shutil
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from modeltape.runtime.safetensors_io import ShardedSafeTensorsWriter

CKPT_FORMAT_VERSION = 1


# ============================================================================
# Zero-Pickle JSON-Safe Codec
# ============================================================================

def to_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, Path):
        return {"__mt_type__": "path", "v": str(obj)}
    if isinstance(obj, (bytes, bytearray)):
        return {"__mt_type__": "bytes", "v": base64.b64encode(bytes(obj)).decode("ascii")}
    if isinstance(obj, tuple):
        return {"__mt_type__": "tuple", "v": [to_json_safe(x) for x in obj]}
    if isinstance(obj, list):
        return [to_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        return {str(k): to_json_safe(v) for k, v in obj.items()}
    if type(obj).__module__.startswith("numpy") and hasattr(obj, "tolist"):
        if hasattr(obj, "dtype") and hasattr(obj, "ndim") and int(obj.ndim) > 0:
            return {"__mt_type__": "ndarray", "dtype": str(obj.dtype), "v": obj.tolist()}
        return obj.item()
    return obj


def from_json_safe(obj: Any) -> Any:
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj
    if isinstance(obj, list):
        return [from_json_safe(x) for x in obj]
    if isinstance(obj, dict):
        tag = obj.get("__mt_type__")
        if tag == "path":
            return Path(obj["v"])
        if tag == "bytes":
            return base64.b64decode(obj["v"].encode("ascii"))
        if tag == "tuple":
            return tuple(from_json_safe(x) for x in obj["v"])
        if tag == "ndarray":
            import numpy as np  # type: ignore

            return np.asarray(obj["v"], dtype=obj["dtype"])
        return {k: from_json_safe(v) for k, v in obj.items()}
    return obj


# ============================================================================
# Python + NumPy RNG State Capture & Restore
# ============================================================================

def capture_rng_state(rng: Any = None) -> dict[str, Any]:
    py_ver, py_st, py_gauss = random.getstate()
    state: dict[str, Any] = {
        "python": {"version": py_ver, "state": list(py_st), "gauss": py_gauss},
    }
    try:
        import numpy as np  # type: ignore

        bg_name, keys, pos, has_gauss, cached_gauss = np.random.get_state()
        state["numpy_legacy"] = {
            "name": str(bg_name),
            "keys": keys.tolist(),
            "pos": int(pos),
            "has_gauss": int(has_gauss),
            "cached_gauss": float(cached_gauss),
        }
    except ImportError:
        pass
    if rng is not None and hasattr(rng, "bit_generator"):
        state["numpy_generator"] = to_json_safe(copy.deepcopy(rng.bit_generator.state))
    return state


def restore_rng_state(state: dict[str, Any], rng: Any = None) -> None:
    if not state:
        return
    py = state.get("python")
    if py is not None:
        random.setstate((int(py["version"]), tuple(int(x) for x in py["state"]), py["gauss"]))
    np_leg = state.get("numpy_legacy")
    if np_leg is not None:
        try:
            import numpy as np  # type: ignore

            keys = np.asarray(np_leg["keys"], dtype=np.uint32)
            np.random.set_state(
                (
                    str(np_leg["name"]),
                    keys,
                    int(np_leg["pos"]),
                    int(np_leg["has_gauss"]),
                    float(np_leg["cached_gauss"]),
                )
            )
        except ImportError:
            pass
    np_gen = state.get("numpy_generator")
    if np_gen is not None and rng is not None and hasattr(rng, "bit_generator"):
        rng.bit_generator.state = from_json_safe(np_gen)


# ============================================================================
# Immutable Snapshot Payload & Atomic NVMe Directory Writer
# ============================================================================

@dataclass
class TensorBlob:
    key: str
    st_dtype: str
    shape: tuple[int, ...]
    raw: bytes


@dataclass
class CheckpointSnapshot:
    ckpt_dir: Path
    model_blobs: list[TensorBlob]
    optim_blobs: list[TensorBlob]
    train_state: dict[str, Any]
    max_shard_bytes: int


def _fsync_file(path: Path) -> None:
    try:
        with path.open("rb") as f:
            os.fsync(f.fileno())
    except OSError:
        pass


def atomic_commit_dir(tmp_dir: Path, dst_dir: Path) -> None:
    """Atomically swap staged `tmp_dir` into `dst_dir` on both Linux and Windows."""
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    if not dst_dir.exists():
        os.replace(str(tmp_dir), str(dst_dir))
        return

    backup_dir = dst_dir.parent / f".{dst_dir.name}.old.{os.getpid()}.{threading.get_ident()}"
    if backup_dir.exists():
        shutil.rmtree(backup_dir, ignore_errors=True)
    os.replace(str(dst_dir), str(backup_dir))
    try:
        os.replace(str(tmp_dir), str(dst_dir))
    except Exception:
        if not dst_dir.exists() and backup_dir.exists():
            os.replace(str(backup_dir), str(dst_dir))
        raise
    shutil.rmtree(backup_dir, ignore_errors=True)


def write_snapshot_to_disk(snap: CheckpointSnapshot) -> Path:
    """Write an immutable `CheckpointSnapshot` to disk atomically (safe on background thread)."""
    dst_dir = snap.ckpt_dir
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst_dir.parent / f".{dst_dir.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model_writer: ShardedSafeTensorsWriter | None = None
    optim_writer: ShardedSafeTensorsWriter | None = None

    try:
        if snap.model_blobs:
            model_writer = ShardedSafeTensorsWriter(
                tmp_dir / "model",
                max_shard_bytes=snap.max_shard_bytes,
                metadata={"format": "modeltape_checkpoint", "section": "model"},
            )
            for b in snap.model_blobs:
                model_writer.write_bytes(b.key, b.st_dtype, b.shape, b.raw)
            model_writer.finalize()
            model_writer = None

        if snap.optim_blobs:
            optim_writer = ShardedSafeTensorsWriter(
                tmp_dir / "optimizer",
                max_shard_bytes=snap.max_shard_bytes,
                metadata={"format": "modeltape_checkpoint", "section": "optimizer"},
            )
            for b in snap.optim_blobs:
                optim_writer.write_bytes(b.key, b.st_dtype, b.shape, b.raw)
            optim_writer.finalize()
            optim_writer = None

        state_path = tmp_dir / "train_state.json"
        state_path.write_text(json.dumps(snap.train_state, indent=2), encoding="utf-8")
        _fsync_file(state_path)

        atomic_commit_dir(tmp_dir, dst_dir)

        latest_tmp = dst_dir.parent / f".latest_checkpoint.{os.getpid()}.{threading.get_ident()}.tmp"
        latest_dst = dst_dir.parent / "latest_checkpoint.txt"
        latest_tmp.write_text(dst_dir.name + "\n", encoding="utf-8")
        _fsync_file(latest_tmp)
        os.replace(str(latest_tmp), str(latest_dst))
        return dst_dir
    except Exception:
        if model_writer is not None:
            model_writer.abort()
        if optim_writer is not None:
            optim_writer.abort()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def find_latest_checkpoint(root_dir: str | Path) -> Path | None:
    """Locate the latest valid checkpoint directory inside `root_dir` (or `root_dir` itself if it is a checkpoint)."""
    root = Path(root_dir)
    if not root.is_dir():
        return None
    if (root / "train_state.json").is_file():
        return root
    latest_txt = root / "latest_checkpoint.txt"
    if latest_txt.is_file():
        name = latest_txt.read_text(encoding="utf-8").strip()
        cand = root / name
        if (cand / "train_state.json").is_file():
            return cand
    cands = [
        p for p in root.iterdir()
        if p.is_dir() and not p.name.startswith(".") and (p / "train_state.json").is_file()
    ]
    if not cands:
        return None
    cands.sort(key=lambda p: (p / "train_state.json").stat().st_mtime_ns)
    return cands[-1]
