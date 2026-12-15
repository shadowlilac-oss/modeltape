"""Zero-TensorFlow, zero-protobuf pure-Python TensorBoard `.tfevents` binary scalar writer + JSONL logger.

Implements exact Castagnoli CRC32C (`0x82F63B78`) with TensorFlow masked-CRC32C TFRecord framing and
minimal protobuf wire encoding (`Event` / `Summary` / `Summary.Value.simple_value`), so standard
`tensorboard --logdir=...` natively plots scalars alongside ModelTape's XProf plugin.

Designed for < 50 us/step overhead with buffered writes and ZERO extra GPU synchronizations.
"""

from __future__ import annotations

import itertools
import json
import math
import os
import socket
import struct
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

# ============================================================================
# Exact Castagnoli CRC32C (polynomial 0x82F63B78 reflected) & TFRecord Masking
# ============================================================================

_CRC32C_POLY = 0x82F63B78
_MASK_DELTA = 0xA282EAD8


def _build_crc32c_table() -> tuple[int, ...]:
    tbl = []
    for i in range(256):
        c = i
        for _ in range(8):
            if c & 1:
                c = (c >> 1) ^ _CRC32C_POLY
            else:
                c >>= 1
        tbl.append(c & 0xFFFFFFFF)
    return tuple(tbl)


_CRC32C_TABLE: tuple[int, ...] = _build_crc32c_table()


def crc32c(data: bytes | bytearray | memoryview) -> int:
    """Compute IEEE/Castagnoli CRC32C checksum (pure Python, zero C/TF dependencies)."""
    crc = 0xFFFFFFFF
    tbl = _CRC32C_TABLE
    for b in data:
        crc = tbl[(crc ^ b) & 0xFF] ^ (crc >> 8)
    return crc ^ 0xFFFFFFFF


def masked_crc32c(data: bytes | bytearray | memoryview) -> int:
    """Compute TensorFlow TFRecord masked CRC32C: `((crc >> 15) | (crc << 17)) + 0xa282ead8` (mod 2^32)."""
    c = crc32c(data)
    return (((c >> 15) | ((c << 17) & 0xFFFFFFFF)) + _MASK_DELTA) & 0xFFFFFFFF


# ============================================================================
# Minimal Protobuf Wire Encoder for tensorflow.Event / Summary / Summary.Value
# ============================================================================

_PACK_Q = struct.Struct("<Q").pack
_PACK_I = struct.Struct("<I").pack
_PACK_D = struct.Struct("<d").pack
_PACK_F = struct.Struct("<f").pack
_UNPACK_QI = struct.Struct("<QI").unpack_from
_UNPACK_I = struct.Struct("<I").unpack_from
_UNPACK_D = struct.Struct("<d").unpack_from
_UNPACK_F = struct.Struct("<f").unpack_from

# Field tags (field_number << 3 | wire_type):
#   Event.wall_time = 1 (double, wire=1)      -> 0x09
#   Event.step = 2 (int64, wire=0)            -> 0x10
#   Event.file_version = 3 (string, wire=2)   -> 0x1A
#   Event.summary = 5 (message, wire=2)       -> 0x2A
#   Summary.value = 1 (repeated msg, wire=2)  -> 0x0A
#   Summary.Value.tag = 1 (string, wire=2)    -> 0x0A
#   Summary.Value.simple_value = 2 (f32, w=5) -> 0x15


def _encode_varint(n: int) -> bytes:
    if n < 0:
        n &= 0xFFFFFFFFFFFFFFFF
    if n < 0x80:
        return bytes((n,))
    out = bytearray()
    while n >= 0x80:
        out.append((n & 0x7F) | 0x80)
        n >>= 7
    out.append(n)
    return bytes(out)


def _encode_file_version_event(wall_time: float, version: str = "brain.Event:2") -> bytes:
    vb = version.encode("utf-8")
    return b"\x09" + _PACK_D(wall_time) + b"\x1a" + _encode_varint(len(vb)) + vb


def _encode_scalar_event(wall_time: float, step: int, items: list[tuple[str, float]]) -> bytes:
    summary_parts = bytearray()
    for tag, val in items:
        tb = tag.encode("utf-8")
        # Summary.Value: field 1 = tag (bytes), field 2 = simple_value (float32)
        val_msg = b"\x0a" + _encode_varint(len(tb)) + tb + b"\x15" + _PACK_F(val)
        summary_parts.append(0x0A)
        summary_parts.extend(_encode_varint(len(val_msg)))
        summary_parts.extend(val_msg)

    ev = bytearray()
    ev.append(0x09)
    ev.extend(_PACK_D(wall_time))
    if step != 0:
        ev.append(0x10)
        ev.extend(_encode_varint(step))
    ev.append(0x2A)
    ev.extend(_encode_varint(len(summary_parts)))
    ev.extend(summary_parts)
    return bytes(ev)


def _wrap_tfrecord(payload: bytes) -> bytes:
    len_bytes = _PACK_Q(len(payload))
    return len_bytes + _PACK_I(masked_crc32c(len_bytes)) + payload + _PACK_I(masked_crc32c(payload))


# ============================================================================
# Pure-Python TFRecord + Event Scalar Reader (with Exact CRC32C Verification)
# ============================================================================

def _decode_varint(buf: bytes, pos: int) -> tuple[int, int]:
    shift = 0
    val = 0
    while True:
        b = buf[pos]
        pos += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, pos
        shift += 7


def _skip_proto_field(buf: bytes, pos: int, wire_type: int) -> int:
    if wire_type == 0:
        _, pos = _decode_varint(buf, pos)
        return pos
    if wire_type == 1:
        return pos + 8
    if wire_type == 2:
        ln, pos = _decode_varint(buf, pos)
        return pos + ln
    if wire_type == 5:
        return pos + 4
    raise ValueError(f"Unsupported protobuf wire type: {wire_type}")


def _decode_summary_scalars(buf: bytes) -> list[tuple[str, float]]:
    out: list[tuple[str, float]] = []
    pos = 0
    end = len(buf)
    while pos < end:
        tag_key, pos = _decode_varint(buf, pos)
        field_num = tag_key >> 3
        wire_type = tag_key & 7
        if field_num == 1 and wire_type == 2:
            ln, pos = _decode_varint(buf, pos)
            vbuf = buf[pos : pos + ln]
            pos += ln
            vpos = 0
            vend = len(vbuf)
            s_tag: str | None = None
            s_val: float | None = None
            while vpos < vend:
                vk, vpos = _decode_varint(vbuf, vpos)
                vf = vk >> 3
                vw = vk & 7
                if vf == 1 and vw == 2:
                    tlen, vpos = _decode_varint(vbuf, vpos)
                    s_tag = vbuf[vpos : vpos + tlen].decode("utf-8")
                    vpos += tlen
                elif vf == 2 and vw == 5:
                    s_val = float(_UNPACK_F(vbuf, vpos)[0])
                    vpos += 4
                else:
                    vpos = _skip_proto_field(vbuf, vpos, vw)
            if s_tag is not None and s_val is not None:
                out.append((s_tag, s_val))
        else:
            pos = _skip_proto_field(buf, pos, wire_type)
    return out


def read_tfevents_scalars(path: str | Path, *, verify_crc: bool = True) -> dict[str, list[tuple[int, float, float]]]:
    """Read & CRC32C-verify all scalar events from a `.tfevents` file (pure Python, zero TF).

    Returns `{tag: [(step, value, wall_time), ...]}`.
    """
    raw = Path(path).read_bytes()
    pos = 0
    total = len(raw)
    scalars: dict[str, list[tuple[int, float, float]]] = {}

    while pos < total:
        if pos + 12 > total:
            raise ValueError(f"Truncated TFRecord header at byte {pos} in {path}")
        length, len_crc = _UNPACK_QI(raw, pos)
        if verify_crc:
            exp_len_crc = masked_crc32c(raw[pos : pos + 8])
            if len_crc != exp_len_crc:
                raise ValueError(
                    f"TFRecord length CRC32C mismatch at byte {pos}: got {len_crc:#x}, expected {exp_len_crc:#x}"
                )
        pos += 12
        if pos + length + 4 > total:
            raise ValueError(f"Truncated TFRecord payload at byte {pos} in {path}")
        payload = raw[pos : pos + length]
        pos += length
        data_crc = _UNPACK_I(raw, pos)[0]
        pos += 4
        if verify_crc:
            exp_data_crc = masked_crc32c(payload)
            if data_crc != exp_data_crc:
                raise ValueError(
                    f"TFRecord data CRC32C mismatch: got {data_crc:#x}, expected {exp_data_crc:#x}"
                )

        # Decode Event fields
        epos = 0
        eend = len(payload)
        wall_time = 0.0
        step = 0
        summary_bytes: bytes | None = None
        while epos < eend:
            key, epos = _decode_varint(payload, epos)
            fnum = key >> 3
            wtype = key & 7
            if fnum == 1 and wtype == 1:
                wall_time = float(_UNPACK_D(payload, epos)[0])
                epos += 8
            elif fnum == 2 and wtype == 0:
                uval, epos = _decode_varint(payload, epos)
                step = uval - (1 << 64) if uval >= (1 << 63) else uval
            elif fnum == 5 and wtype == 2:
                slen, epos = _decode_varint(payload, epos)
                summary_bytes = payload[epos : epos + slen]
                epos += slen
            else:
                epos = _skip_proto_field(payload, epos, wtype)

        if summary_bytes is not None:
            for tag, val in _decode_summary_scalars(summary_bytes):
                scalars.setdefault(tag, []).append((step, val, wall_time))

    return scalars


# ============================================================================
# ScalarLogger: Dual Native TensorBoard `.tfevents` + JSONL Logger (<50 us/step)
# ============================================================================

_EVENT_FILE_COUNTER = itertools.count(1)


class ScalarLogger:
    """Zero-TF, zero-protobuf TensorBoard `.tfevents` + JSONL training scalar logger.

    Writes directly into `logdir` (or `logdir/run_name`) so `tensorboard --logdir=<logdir>`
    displays native Scalars right next to ModelTape's XProf plugin. Never forces GPU syncs.
    """

    def __init__(
        self,
        logdir: str | Path,
        *,
        run_name: str | None = None,
        enable_tb: bool = True,
        enable_jsonl: bool = True,
        flush_every: int = 50,
        flush_secs: float = 5.0,
        filename_suffix: str = "",
    ) -> None:
        base = Path(logdir)
        self.logdir: Path = (base / run_name) if run_name else base
        self.logdir.mkdir(parents=True, exist_ok=True)
        self.enable_tb = bool(enable_tb)
        self.enable_jsonl = bool(enable_jsonl)
        self.flush_every = max(1, int(flush_every))
        self.flush_secs = float(flush_secs)

        self._tb_file: Any = None
        self._jsonl_file: Any = None
        self.tfevents_path: Path | None = None
        self.jsonl_path: Path | None = None
        self._pending_writes = 0
        self._last_flush = time.monotonic()
        self.num_records = 0
        self._closed = False

        if self.enable_tb:
            now = time.time()
            host = socket.gethostname().replace("/", "_").replace("\\", "_")
            cid = next(_EVENT_FILE_COUNTER)
            fname = f"events.out.tfevents.{int(now)}.{host}.{os.getpid()}.{cid}{filename_suffix}"
            self.tfevents_path = self.logdir / fname
            self._tb_file = self.tfevents_path.open("wb", buffering=65536)
            self._tb_file.write(_wrap_tfrecord(_encode_file_version_event(now)))
            self._tb_file.flush()

        if self.enable_jsonl:
            self.jsonl_path = self.logdir / "metrics.jsonl"
            self._jsonl_file = self.jsonl_path.open("a", encoding="utf-8", buffering=65536)

    def log(
        self,
        metrics: Mapping[str, float | int],
        step: int,
        *,
        stage: str | None = None,
        skip_non_finite: bool = True,
        wall_time: float | None = None,
    ) -> None:
        """Log Python scalar metrics at `step` (< 50 us/step, zero GPU syncs); optional `stage` groups tags under `{stage}/*`."""
        if self._closed or not metrics:
            return
        wt = time.time() if wall_time is None else float(wall_time)
        s = int(step)
        prefix = f"{stage.strip().rstrip('/')}/" if (stage and str(stage).strip()) else ""

        tb_items: list[tuple[str, float]] = []
        json_obj: dict[str, Any] = {"step": s, "wall_time": wt}
        for k, v in metrics.items():
            if isinstance(v, bool):
                fv = 1.0 if v else 0.0
            elif isinstance(v, (int, float)):
                fv = float(v)
            else:
                continue
            if skip_non_finite and not math.isfinite(fv):
                continue
            tag = k if (not prefix or k.startswith(prefix)) else f"{prefix}{k}"
            tb_items.append((tag, fv))
            if tag not in ("step", "wall_time"):
                json_obj[tag] = fv

        if not tb_items:
            return

        if self._tb_file is not None:
            self._tb_file.write(_wrap_tfrecord(_encode_scalar_event(wt, s, tb_items)))

        if self._jsonl_file is not None:
            self._jsonl_file.write(json.dumps(json_obj, separators=(",", ":")) + "\n")

        self.num_records += 1
        self._pending_writes += 1
        if self._pending_writes >= self.flush_every or (time.monotonic() - self._last_flush) >= self.flush_secs:
            self.flush()

    def log_scalar(
        self,
        tag: str,
        value: float | int,
        step: int,
        *,
        stage: str | None = None,
        wall_time: float | None = None,
    ) -> None:
        self.log({tag: value}, step, stage=stage, wall_time=wall_time)

    def flush(self) -> None:
        if self._closed:
            return
        if self._tb_file is not None:
            self._tb_file.flush()
        if self._jsonl_file is not None:
            self._jsonl_file.flush()
        self._pending_writes = 0
        self._last_flush = time.monotonic()

    def close(self) -> None:
        if self._closed:
            return
        self.flush()
        self._closed = True
        if self._tb_file is not None:
            self._tb_file.close()
            self._tb_file = None
        if self._jsonl_file is not None:
            self._jsonl_file.close()
            self._jsonl_file = None

    def __enter__(self) -> ScalarLogger:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
