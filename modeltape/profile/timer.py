"""Zero-touch CUDA Driver hardware cuEvent timer (uses existing drv.lib via ctypes)."""

from __future__ import annotations

import ctypes
from typing import Any


class _CudaEventTimer:
    """Manages timing-enabled CUDA Driver cuEvents without modifying cuda_driver.py."""

    def __init__(self, drv: Any) -> None:
        self.drv = drv
        self.lib = drv.lib
        c = ctypes
        self._cuEventCreate = c.CFUNCTYPE(c.c_int, c.POINTER(c.c_void_p), c.c_uint)(
            ("cuEventCreate", self.lib)
        )
        self._cuEventDestroy = c.CFUNCTYPE(c.c_int, c.c_void_p)(("cuEventDestroy_v2", self.lib))
        self._cuEventRecord = c.CFUNCTYPE(c.c_int, c.c_void_p, c.c_void_p)(
            ("cuEventRecord", self.lib)
        )
        self._cuEventSynchronize = c.CFUNCTYPE(c.c_int, c.c_void_p)(
            ("cuEventSynchronize", self.lib)
        )
        self._cuEventElapsedTime = c.CFUNCTYPE(
            c.c_int, c.POINTER(c.c_float), c.c_void_p, c.c_void_p
        )(("cuEventElapsedTime", self.lib))

        self._pool: list[ctypes.c_void_p] = []
        self._cursor: int = 0
        self._origin_event: ctypes.c_void_p | None = None

    def _alloc_event(self) -> ctypes.c_void_p:
        ev = ctypes.c_void_p()
        # Flags = 0 enables hardware GPU timestamping (unlike CU_EVENT_DISABLE_TIMING = 2)
        self.drv._check(self._cuEventCreate(ctypes.byref(ev), 0), "cuEventCreate(timing)")
        return ev

    def ensure_pool(self, count: int) -> None:
        if self._origin_event is None:
            self._origin_event = self._alloc_event()
        while len(self._pool) < count:
            self._pool.append(self._alloc_event())

    def reset_step(self, primary_stream: ctypes.c_void_p) -> ctypes.c_void_p:
        if self._origin_event is None:
            self._origin_event = self._alloc_event()
        self._cursor = 0
        self.drv._check(
            self._cuEventRecord(self._origin_event, primary_stream), "cuEventRecord(origin)"
        )
        return self._origin_event

    def record_next(self, stream: ctypes.c_void_p) -> ctypes.c_void_p:
        if self._cursor >= len(self._pool):
            self._pool.append(self._alloc_event())
        ev = self._pool[self._cursor]
        self._cursor += 1
        self.drv._check(self._cuEventRecord(ev, stream), "cuEventRecord")
        return ev

    def sync_event(self, ev: ctypes.c_void_p) -> None:
        self.drv._check(self._cuEventSynchronize(ev), "cuEventSynchronize")

    def elapsed_ms(self, start_ev: ctypes.c_void_p, end_ev: ctypes.c_void_p) -> float:
        ms = ctypes.c_float(0.0)
        rc = self._cuEventElapsedTime(ctypes.byref(ms), start_ev, end_ev)
        if rc != 0:
            return 0.0
        return max(0.0, float(ms.value))

    @property
    def origin_event(self) -> ctypes.c_void_p | None:
        return self._origin_event

    def close(self) -> None:
        if self._origin_event is not None:
            try:
                self._cuEventDestroy(self._origin_event)
            except Exception:
                pass
            self._origin_event = None
        for ev in self._pool:
            try:
                self._cuEventDestroy(ev)
            except Exception:
                pass
        self._pool.clear()
        self._cursor = 0
