"""Atomic disk cache fingerprinting, manifest validation, reading, and writing for WeightLoader."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path
from typing import TYPE_CHECKING, Any

from modeltape.runtime.tensor import GpuTensor
from modeltape.weights.safetensors.reader import SafeTensors
from modeltape.weights.safetensors.codec import MT_TO_ST_DTYPE, _fsync_and_replace
from modeltape.weights.safetensors.writer import ShardedSafeTensorsWriter
from modeltape.weights.quant.staging import (
    _CACHE_FORMAT_VERSION,
    _QUANT_DTYPES,
    _iter_gpu_chunks,
    _sweep_bounds,
)

if TYPE_CHECKING:
    from modeltape.weights.loader import WeightLoader


def cache_rank_dir(loader: WeightLoader) -> Path | None:
    if loader.cache_dir is None:
        return None
    dist = loader.model.dist
    return (loader.cache_dir / f"rank_{dist.rank}_of_{dist.world_size}") if dist.world_size > 1 else loader.cache_dir


def compute_fingerprints(loader: WeightLoader) -> dict[str, str | None]:
    hf_fp = loader.hf.header_fingerprint() if loader.hf is not None else "none"

    mh = hashlib.sha256()
    mh.update(f"graph={loader.model.graph.name};".encode("utf-8"))
    for pname in sorted(loader.model.graph.params.keys()):
        p = loader.model.graph.params[pname]
        sh = p.shard
        mh.update(
            f"{pname}:{p.shape}:{p.local_shape}:{p.dtype}:"
            f"{sh.kind.name}:{sh.dim}:{sh.rank}:{sh.world_size}:{sh.stage}|".encode("utf-8")
        )
    model_fp = mh.hexdigest()

    q_obj = {
        "schema_ver": _CACHE_FORMAT_VERSION,
        "default_dtype": loader.default_dtype,
        "quant": loader.quant_mode,
        "for_training": loader.for_training,
        "damp": loader.damp,
        "sweep_fp4": _sweep_bounds("fp4", loader.quant_mode),
        "sweep_mxfp4": _sweep_bounds("mxfp4", loader.quant_mode),
        "sweep_fp6": _sweep_bounds("fp6", loader.quant_mode),
        "sweep_fp8": _sweep_bounds("fp8", loader.quant_mode),
    }
    quant_fp = hashlib.sha256(json.dumps(q_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()
    return {
        "model_fp": model_fp,
        "hf_fp": hf_fp,
        "quant_fp": quant_fp,
        "calib_fp": loader._calib_fp,
    }


def try_load_from_cache(loader: WeightLoader) -> bool:
    cdir = cache_rank_dir(loader)
    if cdir is None:
        return False
    manifest_path = cdir / "manifest.json"
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    fps = compute_fingerprints(loader)
    if (
        manifest.get("format_version") != _CACHE_FORMAT_VERSION
        or manifest.get("model_fp") != fps["model_fp"]
        or manifest.get("hf_fp") != fps["hf_fp"]
        or manifest.get("quant_fp") != fps["quant_fp"]
        or manifest.get("calib_fp") != fps["calib_fp"]
    ):
        return False

    p_entries = manifest.get("params")
    if not isinstance(p_entries, dict) or set(p_entries.keys()) != set(loader.model.graph.params.keys()):
        return False

    for pname, p in loader.model.graph.params.items():
        entry = p_entries[pname]
        if tuple(entry.get("shape", ())) != p.local_shape:
            return False
        if entry.get("storage") == "nvme":
            nv_p = Path(entry.get("nvme_path", ""))
            if not nv_p.is_file() or nv_p.stat().st_size != int(entry.get("nvme_size", -1)):
                return False

    has_st_params = any(e.get("storage") != "nvme" for e in p_entries.values())
    cache_st: SafeTensors | None = None
    if has_st_params:
        try:
            cache_st = SafeTensors(cdir)
        except Exception:
            return False

    assert loader.model.executor is not None
    try:
        for pname, p in loader.model.graph.params.items():
            entry = p_entries[pname]
            dst = loader.model.executor.params[pname]
            storage = entry["storage"]
            if storage == "nvme":
                dst.free()
                dst.ptr = 0
                dst.owns_memory = False
                dst.nvme_path = str(entry["nvme_path"])
                dst.master_dtype = str(entry.get("master_dtype", p.dtype))
                loader._bind_engram_nvme_path(pname, dst.nvme_path)
            elif storage in _QUANT_DTYPES:
                assert cache_st is not None
                qd_sl = cache_st[entry["qdata_key"]]
                qs_sl = cache_st[entry["qscale_key"]]
                q_data = GpuTensor.alloc(qd_sl.shape, "u8", name=f"{pname}.q_data")
                q_scale = GpuTensor.alloc(qs_sl.shape, "u8", name=f"{pname}.q_scale")
                qd_sl.stream_base_to_gpu(q_data.ptr, loader.drv)
                qs_sl.stream_base_to_gpu(q_scale.ptr, loader.drv)
                ts_val = float(entry.get("tensor_scale", 1.0))
                if entry.get("tscale_key") and entry["tscale_key"] in cache_st:
                    ts_val = cache_st[entry["tscale_key"]].read_scalar_f32()
                dst.free()
                dst.q_data = q_data
                dst.q_scale = q_scale
                dst.tensor_scale = ts_val
                dst.master_dtype = storage
                dst.dtype = storage
                dst.ptr = q_data.ptr
                dst.owns_memory = False
                dst.nvme_path = None
            elif storage == "raw":
                assert cache_st is not None
                sl = cache_st[entry["key"]]
                dt = str(entry["dtype"])
                loader._alloc_raw_dst(dst, dt)
                sl.stream_base_to_gpu(dst.ptr, loader.drv)
                dst.master_dtype = dt
                dst.nvme_path = None
            else:
                raise ValueError(f"Unknown cache storage kind {storage!r}")

            loader._written_params.add(pname)
            loader.stats["loaded_params"] += 1
    except Exception:
        loader._written_params.clear()
        loader.stats["loaded_params"] = 0
        return False
    finally:
        if cache_st is not None:
            cache_st.close()

    loader.cached = True
    loader.stats["cache_hit"] = 1
    return True


def write_cache_atomic(loader: WeightLoader) -> None:
    cdir = cache_rank_dir(loader)
    if cdir is None:
        return
    assert loader.model.executor is not None
    cdir.mkdir(parents=True, exist_ok=True)
    manifest_path = cdir / "manifest.json"
    manifest_path.unlink(missing_ok=True)

    fps = compute_fingerprints(loader)
    writer = ShardedSafeTensorsWriter(cdir, max_shard_bytes=5 * 1024 * 1024 * 1024)
    p_entries: dict[str, Any] = {}

    try:
        for pname in sorted(loader.model.graph.params.keys()):
            p = loader.model.graph.params[pname]
            t = loader.model.executor.params[pname]
            if t.nvme_path is not None:
                nv_p = Path(t.nvme_path)
                p_entries[pname] = {
                    "shape": list(t.shape),
                    "ir_dtype": p.dtype,
                    "master_dtype": t.master_dtype or p.dtype,
                    "storage": "nvme",
                    "nvme_path": str(nv_p),
                    "nvme_size": int(nv_p.stat().st_size) if nv_p.is_file() else 0,
                }
            elif t.master_dtype in _QUANT_DTYPES and t.q_data is not None and t.q_scale is not None:
                qd_key = f"{pname}.__qdata"
                qs_key = f"{pname}.__qscale"
                writer.write_chunks(
                    qd_key, "U8", t.q_data.shape, t.q_data.nbytes,
                    _iter_gpu_chunks(loader.drv, t.q_data.ptr, t.q_data.nbytes),
                )
                writer.write_chunks(
                    qs_key, "U8", t.q_scale.shape, t.q_scale.nbytes,
                    _iter_gpu_chunks(loader.drv, t.q_scale.ptr, t.q_scale.nbytes),
                )
                entry: dict[str, Any] = {
                    "shape": list(t.shape),
                    "ir_dtype": p.dtype,
                    "master_dtype": t.master_dtype,
                    "storage": t.master_dtype,
                    "qdata_key": qd_key,
                    "qscale_key": qs_key,
                    "tensor_scale": float(t.tensor_scale),
                }
                if t.master_dtype in ("fp4", "fp6"):
                    ts_key = f"{pname}.__tscale"
                    writer.write_bytes(ts_key, "F32", (1,), struct.pack("<f", float(t.tensor_scale)))
                    entry["tscale_key"] = ts_key
                p_entries[pname] = entry
            else:
                st_dt = MT_TO_ST_DTYPE.get(t.dtype)
                if st_dt is None:
                    raise ValueError(f"Cannot cache param {pname!r} with dtype {t.dtype!r}")
                writer.write_chunks(
                    pname, st_dt, t.shape, t.nbytes, _iter_gpu_chunks(loader.drv, t.ptr, t.nbytes)
                )
                p_entries[pname] = {
                    "shape": list(t.shape),
                    "ir_dtype": p.dtype,
                    "master_dtype": t.master_dtype or t.dtype,
                    "storage": "raw",
                    "key": pname,
                    "dtype": t.dtype,
                }

        written_files = set(writer.finalize())
        for old_sf in cdir.glob("model-*.safetensors"):
            if old_sf not in written_files:
                old_sf.unlink(missing_ok=True)

        manifest = {
            "format_version": _CACHE_FORMAT_VERSION,
            **fps,
            "default_dtype": loader.default_dtype,
            "quant": loader.quant_mode,
            "for_training": loader.for_training,
            "params": p_entries,
        }
        tmp_m = cdir / ".manifest.json.tmp"
        tmp_m.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        _fsync_and_replace(tmp_m, manifest_path)
        loader.stats["cache_written"] = 1
    except Exception:
        writer.abort()
        raise
