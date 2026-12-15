"""Collective transport seam for multi-GPU / ConnectX-7 RDMA / NCCL (zero-overhead 1-GPU default)."""

from __future__ import annotations

from typing import Protocol

from modeltape.dist.spec import DistConfig


class CollectiveTransport(Protocol):
    def all_reduce(self, src_ptr: int, dst_ptr: int, count: int, dtype: str, stream: int, op: str = "avg") -> None: ...
    def all_gather(self, src_ptr: int, dst_ptr: int, local_count: int, dtype: str, stream: int) -> None: ...
    def reduce_scatter(self, src_ptr: int, dst_ptr: int, local_count: int, dtype: str, stream: int) -> None: ...
    def all_to_all(self, src_ptr: int, dst_ptr: int, count: int, dtype: str, stream: int) -> None: ...
    def send(self, src_ptr: int, count: int, dtype: str, peer: int, stream: int) -> None: ...
    def recv(self, dst_ptr: int, count: int, dtype: str, peer: int, stream: int) -> None: ...


class SingleDeviceTransport:
    """Zero-overhead local copy transport for 1-GPU execution and dry-run multi-stream verification."""

    def __init__(self, driver) -> None:
        self._drv = driver

    def _copy(self, src_ptr: int, dst_ptr: int, nbytes: int, stream) -> None:
        if src_ptr != dst_ptr and nbytes > 0:
            self._drv.memcpy_d2d_async(dst_ptr, src_ptr, nbytes, stream)

    def all_reduce(self, src_ptr: int, dst_ptr: int, count: int, dtype: str, stream: int, op: str = "avg") -> None:
        from modeltape.ir.graph import DTYPE_BYTES
        self._copy(src_ptr, dst_ptr, count * DTYPE_BYTES.get(dtype, 2), stream)

    def all_gather(self, src_ptr: int, dst_ptr: int, local_count: int, dtype: str, stream: int) -> None:
        from modeltape.ir.graph import DTYPE_BYTES
        self._copy(src_ptr, dst_ptr, local_count * DTYPE_BYTES.get(dtype, 2), stream)

    def reduce_scatter(self, src_ptr: int, dst_ptr: int, local_count: int, dtype: str, stream: int) -> None:
        from modeltape.ir.graph import DTYPE_BYTES
        self._copy(src_ptr, dst_ptr, local_count * DTYPE_BYTES.get(dtype, 2), stream)

    def all_to_all(self, src_ptr: int, dst_ptr: int, count: int, dtype: str, stream: int) -> None:
        from modeltape.ir.graph import DTYPE_BYTES
        self._copy(src_ptr, dst_ptr, count * DTYPE_BYTES.get(dtype, 2), stream)

    def send(self, src_ptr: int, count: int, dtype: str, peer: int, stream: int) -> None:
        pass

    def recv(self, dst_ptr: int, count: int, dtype: str, peer: int, stream: int) -> None:
        pass


def create_transport(dist: DistConfig, driver) -> CollectiveTransport:
    if dist.world_size <= 1 or dist.strategy == "single" or dist.backend == "stub":
        return SingleDeviceTransport(driver)
    raise NotImplementedError(
        f"Multi-GPU transport backend={dist.backend!r} (world_size={dist.world_size}) hooks in here "
        "(Block 9: NCCL / ConnectX-7 200GbE RDMA)."
    )
