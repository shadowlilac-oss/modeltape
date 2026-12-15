"""Lightweight zero-PyTorch GpuTensor wrapper with BF16/FP32/I32 host conversions & __cuda_array_interface__."""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Any

from modeltape.dist.spec import ShardSpec
from modeltape.ir.graph import nbytes as calc_nbytes
from modeltape.ir.graph import numel as calc_numel
from modeltape.runtime.cuda_driver import CudaDriver


def f32_to_bf16_bytes(values: Any) -> bytes:
    """Convert a flat iterable or numpy float32 array to packed BF16 raw bytes (RN-to-even)."""
    try:
        import numpy as np  # type: ignore

        arr = np.asarray(values, dtype=np.float32).ravel()
        u32 = arr.view(np.uint32)
        rounding = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
        bf16 = ((u32 + rounding) >> np.uint32(16)).astype(np.uint16)
        return bf16.tobytes()
    except ImportError:
        out = bytearray(len(values) * 2)
        for i, v in enumerate(values):
            u = struct.unpack("<I", struct.pack("<f", float(v)))[0]
            u += 0x7FFF + ((u >> 16) & 1)
            struct.pack_into("<H", out, i * 2, (u >> 16) & 0xFFFF)
        return bytes(out)


def bf16_bytes_to_f32_numpy(raw: bytes, shape: tuple[int, ...]) -> Any:
    import numpy as np  # type: ignore

    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << np.uint32(16)
    return u32.view(np.float32).reshape(shape)


@dataclass
class GpuTensor:
    """Zero-PyTorch GPU tensor view (either owned allocation or slice inside a contiguous Arena)."""

    ptr: int
    shape: tuple[int, ...]
    dtype: str = "bf16"
    owns_memory: bool = False
    name: str = ""
    shard: ShardSpec = field(default_factory=ShardSpec)
    grad: GpuTensor | None = None

    @property
    def numel(self) -> int:
        return calc_numel(self.shape)

    @property
    def nbytes(self) -> int:
        return calc_nbytes(self.shape, self.dtype)

    @classmethod
    def alloc(
        cls,
        shape: tuple[int, ...],
        dtype: str = "bf16",
        *,
        name: str = "",
        shard: ShardSpec | None = None,
        zero: bool = False,
    ) -> GpuTensor:
        drv = CudaDriver.get()
        nb = max(16, calc_nbytes(shape, dtype))
        ptr = drv.alloc(nb)
        if zero:
            drv.memset_async(ptr, 0, nb, None)
            drv.ctx_sync()
        return cls(
            ptr=ptr,
            shape=tuple(shape),
            dtype=dtype,
            owns_memory=True,
            name=name,
            shard=shard or ShardSpec(),
        )

    @classmethod
    def from_numpy(cls, arr: Any, dtype: str | None = None, *, name: str = "") -> GpuTensor:
        import numpy as np  # type: ignore

        a = np.asarray(arr)
        dt = dtype
        if dt is None:
            if a.dtype == np.int32:
                dt = "i32"
            elif a.dtype == np.int64:
                dt = "i64"
            elif a.dtype == np.uint8:
                dt = "u8"
            else:
                dt = "f32"
        t = cls.alloc(tuple(a.shape), dt, name=name)
        t.copy_from_numpy(a)
        return t

    def copy_from_bytes(self, raw: bytes) -> None:
        if len(raw) != self.nbytes:
            raise ValueError(f"copy_from_bytes size mismatch for {self.name}: got {len(raw)}, expected {self.nbytes}")
        CudaDriver.get().memcpy_h2d(self.ptr, raw)

    def copy_from_numpy(self, arr: Any) -> None:
        import numpy as np  # type: ignore

        a = np.ascontiguousarray(arr)
        if tuple(a.shape) != self.shape:
            raise ValueError(f"Shape mismatch for {self.name}: got {a.shape}, expected {self.shape}")
        if self.dtype == "bf16":
            raw = f32_to_bf16_bytes(a.astype(np.float32))
        elif self.dtype == "f32":
            raw = a.astype(np.float32).tobytes()
        elif self.dtype == "i32":
            raw = a.astype(np.int32).tobytes()
        elif self.dtype == "i64":
            raw = a.astype(np.int64).tobytes()
        elif self.dtype in ("u8", "fp8", "fp4"):
            raw = a.astype(np.uint8).tobytes()
        else:
            raise ValueError(f"Unsupported host copy dtype: {self.dtype}")
        CudaDriver.get().memcpy_h2d(self.ptr, raw)

    def to_bytes(self) -> bytes:
        drv = CudaDriver.get()
        drv.ctx_sync()
        return drv.memcpy_d2h(self.ptr, self.nbytes)

    def to_numpy(self) -> Any:
        import numpy as np  # type: ignore

        raw = self.to_bytes()
        if self.dtype == "bf16":
            return bf16_bytes_to_f32_numpy(raw, self.shape)
        if self.dtype == "f32":
            return np.frombuffer(raw, dtype=np.float32).reshape(self.shape).copy()
        if self.dtype == "i32":
            return np.frombuffer(raw, dtype=np.int32).reshape(self.shape).copy()
        if self.dtype == "i64":
            return np.frombuffer(raw, dtype=np.int64).reshape(self.shape).copy()
        if self.dtype in ("u8", "fp8", "fp4"):
            return np.frombuffer(raw, dtype=np.uint8).reshape(self.shape).copy()
        raise ValueError(f"Unsupported dtype {self.dtype}")

    def item(self) -> float:
        raw = self.to_bytes()
        if self.dtype == "f32":
            return float(struct.unpack("<f", raw[:4])[0])
        if self.dtype == "bf16":
            u16 = struct.unpack("<H", raw[:2])[0]
            return float(struct.unpack("<f", struct.pack("<I", u16 << 16))[0])
        if self.dtype == "i32":
            return float(struct.unpack("<i", raw[:4])[0])
        raise ValueError(f"item() unsupported for {self.dtype}")

    def zero_(self, stream: Any = None) -> None:
        CudaDriver.get().memset_async(self.ptr, 0, self.nbytes, stream)

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        typestr_map = {"f32": "<f4", "i32": "<i4", "i64": "<i8", "u8": "|u1", "bf16": "<u2"}
        return {
            "shape": self.shape,
            "typestr": typestr_map.get(self.dtype, "|u1"),
            "data": (self.ptr, False),
            "version": 3,
        }

    def free(self) -> None:
        if self.owns_memory and self.ptr:
            CudaDriver.get().free(self.ptr)
            self.ptr = 0
            self.owns_memory = False

    def __del__(self) -> None:
        try:
            if self.owns_memory and self.ptr:
                CudaDriver.get().free(self.ptr)
                self.ptr = 0
        except Exception:
            pass
