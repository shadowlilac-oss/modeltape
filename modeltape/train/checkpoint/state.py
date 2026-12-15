"""Live GPU Model & Optimizer state snapshot capture and restoration helpers for checkpointing.

Handles raw BF16/F32 parameters, packed master weights (`__qdata`/`__qscale`/`__tscale`),
non-grad `model.buffers()` (e.g. MoE `b_rtr`), and full `QAdafactor` / `QSOAP` internal GPU states.
"""

from __future__ import annotations

import copy
import os
import shutil
import struct
import threading
import time
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.safetensors_io import MT_TO_ST_DTYPE, SafeTensors, ShardedSafeTensorsWriter
from modeltape.runtime.tensor import GpuTensor
from modeltape.train.checkpoint.format import (
    CKPT_FORMAT_VERSION,
    StagedCheckpoint,
    capture_rng_state,
    from_json_safe,
    to_json_safe,
)

_RAW_DTYPES = ("bf16", "f32", "f16", "i32", "i64", "u8")
_PACKED_MASTER_DTYPES = ("fp4", "mxfp4", "fp6", "fp8", "mxfp8")
_STREAM_CHUNK_BYTES = 16 * 1024 * 1024  # Single 16 MiB reusable D2H staging buffer (zero unified-RAM blowup)
_OPT_TENSOR_FIELDS: tuple[str, ...] = (
    "m_data", "m_scale",
    "v_row", "v_col", "v_row_mean",
    "v_data", "v_scale", "v_full",
    "q_data", "q_scale",
    "L_stat", "R_stat", "Q_L", "Q_R",
)
_OPT_SCALAR_FIELDS: tuple[str, ...] = (
    "idx", "is_2d", "use_soap", "master_mode", "adopted_master",
    "M", "N", "G", "rb", "cb", "bm", "bn", "nb_l", "nb_r",
    "use_left", "use_right", "is_identity", "tensor_scale", "inv_tensor_scale", "hb_radius",
)
_OPT_HPARAM_ATTRS: tuple[str, ...] = (
    "base_seed", "master_dtype", "master_mode", "mom_dtype", "mom_mode",
    "beta1", "beta2", "eps", "eco_alpha", "shampoo_beta", "precond_freq",
    "max_precond_dim", "tiled_groups", "use_sr", "use_hyst", "use_nesterov", "use_cautious", "hyperball",
)


def _iter_gpu_into_scratch(
    drv: CudaDriver, ptr: int, nbytes: int, scratch: bytearray
) -> Iterator[memoryview]:
    """Stream GPU bytes in fixed-size chunks reusing a single host `bytearray` (O(1) host RAM)."""
    if nbytes <= 0:
        return
    cap = len(scratch)
    mv = memoryview(scratch)
    off = 0
    while off < nbytes:
        n = min(cap, nbytes - off)
        drv.memcpy_d2h_into(ptr + off, scratch, n)
        yield mv[:n]
        off += n


def _stream_gpu_tensor(
    writer: ShardedSafeTensorsWriter,
    key: str,
    st_dtype: str,
    shape: tuple[int, ...],
    gt: GpuTensor,
    drv: CudaDriver,
    scratch: bytearray,
) -> None:
    writer.write_chunks(key, st_dtype, shape, gt.nbytes, _iter_gpu_into_scratch(drv, gt.ptr, gt.nbytes, scratch))


def _stream_model_section(
    model: Any,
    drv: CudaDriver,
    writer: ShardedSafeTensorsWriter,
    scratch: bytearray,
) -> tuple[dict[str, Any], dict[int, str]]:
    manifest: dict[str, Any] = {}
    id_to_pname: dict[int, str] = {}

    for pname in sorted(model.graph.params.keys()):
        p_ir = model.graph.params[pname]
        t: GpuTensor = model.executor.params[pname]
        id_to_pname[id(t)] = pname

        master_dt = str(t.master_dtype or t.dtype)
        entry: dict[str, Any] = {
            "shape": list(t.shape),
            "ir_dtype": p_ir.dtype,
            "dtype": t.dtype,
            "master_dtype": master_dt,
            "requires_grad": bool(p_ir.requires_grad),
            "is_buffer": not p_ir.requires_grad,
            "tensor_scale": float(t.tensor_scale),
        }

        if t.nvme_path is not None:
            entry["storage"] = "nvme"
            entry["nvme_path"] = str(t.nvme_path)
            manifest[pname] = entry
            continue

        has_packed = (t.q_data is not None) and (t.q_scale is not None)
        if has_packed:
            assert t.q_data is not None and t.q_scale is not None
            qd_key = f"{pname}.__qdata"
            qs_key = f"{pname}.__qscale"
            ts_key = f"{pname}.__tscale"
            _stream_gpu_tensor(writer, qd_key, "U8", t.q_data.shape, t.q_data, drv, scratch)
            _stream_gpu_tensor(writer, qs_key, "U8", t.q_scale.shape, t.q_scale, drv, scratch)
            writer.write_bytes(ts_key, "F32", (1,), struct.pack("<f", float(t.tensor_scale)))
            entry.update({
                "qdata_key": qd_key,
                "qscale_key": qs_key,
                "tscale_key": ts_key,
                "qdata_shape": list(t.q_data.shape),
                "qscale_shape": list(t.q_scale.shape),
                "has_packed": True,
            })

        # Skip redundant BF16 compute mirror when a packed quantized master already owns the canonical weight
        skip_raw_mirror = has_packed and (t.dtype == "bf16") and (master_dt in _PACKED_MASTER_DTYPES)
        has_raw = (
            (not skip_raw_mirror)
            and bool(t.ptr)
            and (t.dtype in _RAW_DTYPES)
            and (not has_packed or t.ptr != t.q_data.ptr)  # type: ignore[union-attr]
        )
        if has_raw:
            _stream_gpu_tensor(writer, pname, MT_TO_ST_DTYPE[t.dtype], t.shape, t, drv, scratch)
            entry["raw_key"] = pname
            entry["has_raw"] = True
        else:
            entry["has_raw"] = False
        entry["storage"] = "packed" if (has_packed and not has_raw) else ("packed+raw" if has_packed else "raw")
        manifest[pname] = entry

    return manifest, id_to_pname


def _stream_optimizer_section(
    optimizer: Any,
    id_to_pname: dict[int, str],
    drv: CudaDriver,
    writer: ShardedSafeTensorsWriter,
    scratch: bytearray,
) -> dict[str, Any] | None:
    if optimizer is None:
        return None

    opt_state_map = getattr(optimizer, "_state", None)
    if not isinstance(opt_state_map, dict):
        if hasattr(optimizer, "state_dict") and callable(optimizer.state_dict):
            return {"kind": "generic", "state_dict": to_json_safe(optimizer.state_dict())}
        return None

    hparams: dict[str, Any] = {
        "type": type(optimizer).__name__,
        "step_count": int(getattr(optimizer, "step_count", 0)),
        "lr": float(getattr(optimizer, "lr", 0.0)),
        "wd": float(getattr(optimizer, "wd", 0.0)),
    }
    for attr in _OPT_HPARAM_ATTRS:
        if hasattr(optimizer, attr):
            hparams[attr] = to_json_safe(getattr(optimizer, attr))

    param_entries: dict[str, Any] = {}
    for p_idx, p in enumerate(optimizer.params):
        st = opt_state_map.get(id(p))
        if st is None:
            continue
        pname = id_to_pname.get(id(p)) or p.name or f"param_{p_idx}"
        scalars = {sf: to_json_safe(getattr(st, sf)) for sf in _OPT_SCALAR_FIELDS if hasattr(st, sf)}

        tensors_meta: dict[str, Any] = {}
        adopted_shared = bool(getattr(st, "adopted_master", False))
        for tf in _OPT_TENSOR_FIELDS:
            gt = getattr(st, tf, None)
            if gt is None or not isinstance(gt, GpuTensor) or not gt.ptr:
                continue
            if adopted_shared and tf in ("q_data", "q_scale") and gt is getattr(p, tf, None):
                tensors_meta[tf] = {"shared_with_model_master": True}
                continue
            st_dt = MT_TO_ST_DTYPE.get(gt.dtype)
            if st_dt is None:
                raise ValueError(f"Unsupported optimizer tensor dtype {gt.dtype!r} for {pname}.{tf}")
            key = f"{pname}.{tf}"
            _stream_gpu_tensor(writer, key, st_dt, gt.shape, gt, drv, scratch)
            tensors_meta[tf] = {"key": key, "dtype": gt.dtype, "shape": list(gt.shape)}

        param_entries[pname] = {"scalars": scalars, "tensors": tensors_meta}

    return {"kind": "gpu_state", "hparams": hparams, "params": param_entries}


def stage_training_state(
    ckpt_dir: str | Path,
    *,
    model: Any,
    optimizer: Any = None,
    scheduler: Any = None,
    dataloader: Any = None,
    step: int | None = None,
    rng: Any = None,
    extra: Mapping[str, Any] | None = None,
    max_shard_bytes: int = 5 * 1024 * 1024 * 1024,
) -> StagedCheckpoint:
    """Stream all live GPU model & optimizer tensors directly to NVMe `.body` shards (<= 16 MiB host RAM)."""
    if model.executor is None:
        raise RuntimeError("Cannot checkpoint a compile_only Model")

    dst_dir = Path(ckpt_dir)
    dst_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = dst_dir.parent / f".{dst_dir.name}.tmp.{os.getpid()}.{threading.get_ident()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    shard_lim = max(1, int(max_shard_bytes))
    model_writer: ShardedSafeTensorsWriter | None = None
    optim_writer: ShardedSafeTensorsWriter | None = None

    try:
        drv = CudaDriver.get()
        drv.ctx_sync()
        scratch = bytearray(_STREAM_CHUNK_BYTES)

        model_writer = ShardedSafeTensorsWriter(
            tmp_dir / "model",
            max_shard_bytes=shard_lim,
            metadata={"format": "modeltape_checkpoint", "section": "model"},
        )
        model_manifest, id_to_pname = _stream_model_section(model, drv, model_writer, scratch)
        model_writer._close_current_fd()

        optim_writer = ShardedSafeTensorsWriter(
            tmp_dir / "optimizer",
            max_shard_bytes=shard_lim,
            metadata={"format": "modeltape_checkpoint", "section": "optimizer"},
        )
        optim_manifest = _stream_optimizer_section(optimizer, id_to_pname, drv, optim_writer, scratch)
        optim_writer._close_current_fd()
        del scratch

        sched_manifest: Any = None
        if scheduler is not None:
            if isinstance(scheduler, Mapping):
                sched_manifest = {
                    "kind": "dict",
                    "items": {str(k): to_json_safe(v.state_dict()) for k, v in scheduler.items()},
                }
            else:
                sched_manifest = {"kind": "single", "state_dict": to_json_safe(scheduler.state_dict())}

        dl_state: Any = None
        if dataloader is not None and hasattr(dataloader, "state_dict"):
            dl_state = to_json_safe(copy.deepcopy(dataloader.state_dict()))

        eff_step = int(step) if step is not None else int(getattr(optimizer, "step_count", 0))
        train_state: dict[str, Any] = {
            "format_version": CKPT_FORMAT_VERSION,
            "saved_at_wall_time": time.time(),
            "step": eff_step,
            "model_params": model_manifest,
            "optimizer": optim_manifest,
            "scheduler": sched_manifest,
            "dataloader": dl_state,
            "rng": capture_rng_state(rng=rng),
            "extra": to_json_safe(dict(extra)) if extra else {},
        }
        return StagedCheckpoint(
            ckpt_dir=dst_dir,
            tmp_dir=tmp_dir,
            model_writer=model_writer,
            optim_writer=optim_writer,
            train_state=train_state,
        )
    except Exception:
        if model_writer is not None:
            model_writer.abort()
        if optim_writer is not None:
            optim_writer.abort()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _copy_slice_into_gpu(sl: Any, dst: GpuTensor, drv: CudaDriver) -> None:
    if sl.nbytes != dst.nbytes:
        raise ValueError(
            f"Checkpoint tensor byte size mismatch for {dst.name!r}: "
            f"file={sl.nbytes} ({sl.shape}, {sl.dtype}) vs target={dst.nbytes} ({dst.shape}, {dst.dtype})"
        )
    sl.stream_base_to_gpu(dst.ptr, drv)


def restore_model_state(
    cdir: Path,
    model: Any,
    m_entries: Mapping[str, Any],
    drv: CudaDriver,
    *,
    strict: bool,
) -> dict[int, str]:
    """Restore model weights, packed master shards, and non-grad buffers onto GPU."""
    if model.executor is None:
        raise RuntimeError("Cannot load checkpoint into compile_only Model")

    id_to_pname: dict[int, str] = {}
    ptrs_changed = False
    model_dir = cdir / "model"
    st_model = SafeTensors(model_dir) if model_dir.is_dir() else None

    try:
        for pname, p_ir in model.graph.params.items():
            dst: GpuTensor = model.executor.params[pname]
            id_to_pname[id(dst)] = pname
            entry = m_entries.get(pname)
            if entry is None:
                if strict:
                    raise KeyError(f"Parameter/buffer {pname!r} missing in checkpoint {cdir}")
                continue

            if entry.get("storage") == "nvme":
                dst.nvme_path = str(entry["nvme_path"])
                dst.master_dtype = str(entry.get("master_dtype", p_ir.dtype))
                continue

            assert st_model is not None
            has_packed = bool(entry.get("has_packed", False))
            has_raw = bool(entry.get("has_raw", False))

            if has_packed:
                qd_sl = st_model[entry["qdata_key"]]
                qs_sl = st_model[entry["qscale_key"]]
                ts_val = float(entry.get("tensor_scale", 1.0))
                if entry.get("tscale_key") and entry["tscale_key"] in st_model:
                    ts_val = st_model[entry["tscale_key"]].read_scalar_f32()

                if dst.q_data is not None and dst.q_data.ptr and dst.q_data.nbytes == qd_sl.nbytes:
                    _copy_slice_into_gpu(qd_sl, dst.q_data, drv)
                else:
                    if dst.q_data is not None:
                        if dst.ptr == dst.q_data.ptr:
                            dst.ptr = 0
                        dst.q_data.free()
                    dst.q_data = GpuTensor.alloc(qd_sl.shape, "u8", name=f"{pname}.q_data")
                    _copy_slice_into_gpu(qd_sl, dst.q_data, drv)
                    ptrs_changed = True

                if dst.q_scale is not None and dst.q_scale.ptr and dst.q_scale.nbytes == qs_sl.nbytes:
                    _copy_slice_into_gpu(qs_sl, dst.q_scale, drv)
                else:
                    if dst.q_scale is not None:
                        dst.q_scale.free()
                    dst.q_scale = GpuTensor.alloc(qs_sl.shape, "u8", name=f"{pname}.q_scale")
                    _copy_slice_into_gpu(qs_sl, dst.q_scale, drv)
                    ptrs_changed = True

                dst.tensor_scale = ts_val
                dst.master_dtype = str(entry.get("master_dtype", dst.master_dtype or p_ir.dtype))
                if not has_raw:
                    if dst.owns_memory and dst.ptr and dst.ptr != dst.q_data.ptr:
                        drv.free(dst.ptr)
                    dst.ptr = dst.q_data.ptr
                    dst.owns_memory = False
                    dst.dtype = dst.master_dtype
                    if dst.master_dtype in _PACKED_MASTER_DTYPES and p_ir.dtype == "bf16":
                        from modeltape.runtime.weight_loader import dequant_param_to_bf16_gpu

                        stream = model.executor.streams[next(iter(model.executor.streams))]
                        dequant_param_to_bf16_gpu(
                            drv, dst, stream, strict_spills=model.executor.ctx.strict_spills
                        )
                    ptrs_changed = True

            if has_raw:
                raw_sl = st_model[entry["raw_key"]]
                target_dt = str(entry.get("dtype", p_ir.dtype))
                need_alloc = (
                    (not dst.ptr)
                    or (dst.q_data is not None and dst.ptr == dst.q_data.ptr)
                    or (dst.dtype != target_dt)
                    or (dst.nbytes != raw_sl.nbytes)
                )
                if need_alloc:
                    if dst.owns_memory and dst.ptr:
                        drv.free(dst.ptr)
                    dst.dtype = target_dt
                    dst.ptr = drv.alloc(max(16, raw_sl.nbytes))
                    dst.owns_memory = True
                    ptrs_changed = True
                _copy_slice_into_gpu(raw_sl, dst, drv)
                if not has_packed:
                    dst.master_dtype = str(entry.get("master_dtype", target_dt))
                    dst.tensor_scale = float(entry.get("tensor_scale", 1.0))
    finally:
        if st_model is not None:
            st_model.close()

    if ptrs_changed:
        model.executor.refresh_param_views()
        model.executor.invalidate_cudagraph()
    return id_to_pname


def restore_optimizer_state(
    cdir: Path,
    optimizer: Any,
    opt_manifest: Mapping[str, Any],
    id_to_pname: Mapping[int, str],
    drv: CudaDriver,
    *,
    restore_optim_hparams: bool,
    strict: bool,
) -> None:
    """Restore full `QAdafactor` / `QSOAP` (or generic `load_state_dict`) optimizer state."""
    kind = opt_manifest.get("kind")
    if kind == "generic" and hasattr(optimizer, "load_state_dict"):
        optimizer.load_state_dict(from_json_safe(opt_manifest["state_dict"]))
        return
    if kind != "gpu_state":
        return

    hparams = opt_manifest.get("hparams", {})
    saved_type = hparams.get("type")
    if strict and saved_type and saved_type != type(optimizer).__name__:
        raise ValueError(
            f"Optimizer type mismatch: checkpoint has {saved_type!r}, live optimizer is {type(optimizer).__name__!r}"
        )

    optimizer.step_count = int(hparams.get("step_count", 0))
    if "base_seed" in hparams and hasattr(optimizer, "base_seed"):
        optimizer.base_seed = int(hparams["base_seed"])
    if restore_optim_hparams:
        if "lr" in hparams:
            optimizer.lr = float(hparams["lr"])
        if "wd" in hparams:
            optimizer.wd = float(hparams["wd"])

    opt_dir = cdir / "optimizer"
    st_opt = SafeTensors(opt_dir) if opt_dir.is_dir() else None
    p_entries = opt_manifest.get("params", {})
    opt_state_map = optimizer._state

    try:
        for p_idx, p in enumerate(optimizer.params):
            st = opt_state_map.get(id(p))
            if st is None:
                continue
            pname = id_to_pname.get(id(p)) or p.name or f"param_{p_idx}"
            p_saved = p_entries.get(pname)
            if p_saved is None:
                if strict:
                    raise KeyError(f"Optimizer state for {pname!r} missing in checkpoint {cdir}")
                continue

            for sf, sval in p_saved.get("scalars", {}).items():
                if hasattr(st, sf) and sf != "adopted_master":
                    setattr(st, sf, from_json_safe(sval))

            was_adopted = bool(getattr(st, "adopted_master", False))
            adopted_now = was_adopted
            for tf, tmeta in p_saved.get("tensors", {}).items():
                if tmeta.get("shared_with_model_master"):
                    model_t = getattr(p, tf, None)
                    if model_t is not None:
                        cur = getattr(st, tf, None)
                        if cur is not None and cur is not model_t and not was_adopted:
                            cur.free()
                        setattr(st, tf, model_t)
                        adopted_now = True
                    continue

                assert st_opt is not None
                sl = st_opt[tmeta["key"]]
                cur_t: GpuTensor | None = getattr(st, tf, None)
                if cur_t is not None and cur_t.ptr and cur_t.nbytes == sl.nbytes:
                    _copy_slice_into_gpu(sl, cur_t, drv)
                else:
                    if cur_t is not None and not (was_adopted and tf in ("q_data", "q_scale")):
                        cur_t.free()
                    new_t = GpuTensor.alloc(sl.shape, str(tmeta["dtype"]), name=f"{pname}.{tf}")
                    _copy_slice_into_gpu(sl, new_t, drv)
                    setattr(st, tf, new_t)
            if hasattr(st, "adopted_master"):
                st.adopted_master = adopted_now
    finally:
        if st_opt is not None:
            st_opt.close()
    if hasattr(optimizer, "_sync_state_tables"):
        optimizer._sync_state_tables()
