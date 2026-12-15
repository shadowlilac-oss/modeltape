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
    # Optional packed master / NVMe-offload metadata (strictly backwards-compatible additions)
    master_dtype: str | None = None
    q_data: GpuTensor | None = None
    q_scale: GpuTensor | None = None
    tensor_scale: float = 1.0
    nvme_path: str | None = None
    _version: int = field(default=0, repr=False)
    _wcache: dict[int, Any] | None = field(default=None, repr=False)

    def mark_dirty(self) -> None:
        """Bump version counter so any persistent quantized weight cache refreshes on next use."""
        self._version += 1

    @property
    def q_tensor_scale(self) -> float:
        return self.tensor_scale

    @q_tensor_scale.setter
    def q_tensor_scale(self, value: float) -> None:
        self.tensor_scale = float(value)

    @property
    def numel(self) -> int:
        return calc_numel(self.shape)

    @property
    def nbytes(self) -> int:
        if self.dtype in ("fp4", "mxfp4"):
            return (calc_numel(self.shape) + 1) // 2
        if self.dtype in ("fp6", "mxfp6"):
            return ((calc_numel(self.shape) + 15) // 16) * 12
        if self.dtype in ("fp8", "mxfp8"):
            return calc_numel(self.shape)
        return calc_nbytes(self.shape, self.dtype)

    @property
    def is_allocated(self) -> bool:
        return bool(self.ptr or self.q_data is not None or self.nvme_path is not None)

    def allocated_gpu_bytes(self) -> int:
        total = self.nbytes if (self.owns_memory and self.ptr) else 0
        if self.q_data is not None and self.q_data.owns_memory and self.q_data.ptr:
            total += self.q_data.nbytes
        if self.q_scale is not None and self.q_scale.owns_memory and self.q_scale.ptr:
            total += self.q_scale.nbytes
        return total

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
        if not self.ptr:
            raise RuntimeError(f"GpuTensor {self.name!r} has unallocated GPU memory")
        if len(raw) != self.nbytes:
            raise ValueError(f"copy_from_bytes size mismatch for {self.name}: got {len(raw)}, expected {self.nbytes}")
        CudaDriver.get().memcpy_h2d(self.ptr, raw)
        self._version += 1

    def copy_from_numpy(self, arr: Any) -> None:
        import numpy as np  # type: ignore

        a = np.ascontiguousarray(arr)
        if tuple(a.shape) != self.shape:
            raise ValueError(f"Shape mismatch for {self.name}: got {a.shape}, expected {self.shape}")
        if not self.ptr:
            raise RuntimeError(f"GpuTensor {self.name!r} has unallocated GPU memory")
        if self.dtype == "bf16":
            raw = f32_to_bf16_bytes(a.astype(np.float32))
        elif self.dtype == "f16":
            raw = a.astype(np.float16).tobytes()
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
        self._version += 1

    def to_bytes(self) -> bytes:
        if not self.ptr:
            raise RuntimeError(f"GpuTensor {self.name!r} has unallocated GPU memory")
        drv = CudaDriver.get()
        drv.ctx_sync()
        return drv.memcpy_d2h(self.ptr, self.nbytes)

    def to_numpy(self) -> Any:
        import numpy as np  # type: ignore

        raw = self.to_bytes()
        if self.dtype == "bf16":
            return bf16_bytes_to_f32_numpy(raw, self.shape)
        if self.dtype == "f16":
            return np.frombuffer(raw, dtype=np.float16).reshape(self.shape).copy()
        if self.dtype == "f32":
            return np.frombuffer(raw, dtype=np.float32).reshape(self.shape).copy()
        if self.dtype == "i32":
            return np.frombuffer(raw, dtype=np.int32).reshape(self.shape).copy()
        if self.dtype == "i64":
            return np.frombuffer(raw, dtype=np.int64).reshape(self.shape).copy()
        if self.dtype in ("fp4", "mxfp4"):
            packed_arr = np.frombuffer(raw, dtype=np.uint8).copy()
            if self.shape and (self.shape[-1] % 2 == 0) and packed_arr.size == calc_numel(self.shape[:-1]) * (self.shape[-1] // 2):
                return packed_arr.reshape(self.shape[:-1] + (self.shape[-1] // 2,))
            return packed_arr
        if self.dtype in ("fp6", "mxfp6"):
            return np.frombuffer(raw, dtype=np.uint8).copy()
        if self.dtype in ("u8", "fp8", "mxfp8"):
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
        if not self.ptr:
            raise RuntimeError(f"GpuTensor {self.name!r} has unallocated GPU memory")
        CudaDriver.get().memset_async(self.ptr, 0, self.nbytes, stream)
        self._version += 1

    @property
    def __cuda_array_interface__(self) -> dict[str, Any]:
        typestr_map = {"f32": "<f4", "f16": "<f2", "i32": "<i4", "i64": "<i8", "u8": "|u1", "bf16": "<u2"}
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
        if self.q_data is not None:
            if self.ptr == self.q_data.ptr:
                self.ptr = 0
            self.q_data.free()
            self.q_data = None
        if self.q_scale is not None:
            self.q_scale.free()
            self.q_scale = None
        if self._wcache is not None:
            for entry in self._wcache.values():
                entry.free()
            self._wcache = None
        self.master_dtype = None

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass
