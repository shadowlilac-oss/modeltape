"""Low-level POSIX pread/pwrite, CUDA pinned DEVICEMAP buffers, Engram hashing & NVMe span coalescing."""

from __future__ import annotations

import ctypes
import os
import platform
from typing import Any

from modeltape.runtime.cuda_driver import CudaDriver

_CU_MEMHOSTALLOC_PORTABLE = 0x01
_CU_MEMHOSTALLOC_DEVICEMAP = 0x02

_LIBC: ctypes.CDLL | None = None
_LIBC_INIT = False


def get_libc() -> ctypes.CDLL | None:
    global _LIBC, _LIBC_INIT
    if _LIBC_INIT:
        return _LIBC
    _LIBC_INIT = True
    if platform.system() != "Windows":
        try:
            lib = ctypes.CDLL(None, use_errno=True)
            lib.pread.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
            lib.pread.restype = ctypes.c_ssize_t
            lib.pwrite.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int64]
            lib.pwrite.restype = ctypes.c_ssize_t
            _LIBC = lib
        except Exception:
            _LIBC = None
    return _LIBC


def bind_pinned_driver_fns(drv: CudaDriver) -> tuple[Any, Any, Any]:
    L = drv.lib
    c = ctypes
    if not hasattr(L, "_mt_pinned_bound"):
        L.cuMemHostAlloc.argtypes = [c.POINTER(c.c_void_p), c.c_size_t, c.c_uint]
        L.cuMemHostAlloc.restype = c.c_int
        L.cuMemFreeHost.argtypes = [c.c_void_p]
        L.cuMemFreeHost.restype = c.c_int
        L.cuMemHostGetDevicePointer_v2.argtypes = [c.POINTER(c.c_uint64), c.c_void_p, c.c_uint]
        L.cuMemHostGetDevicePointer_v2.restype = c.c_int
        L.cuMemcpyHtoDAsync_v2.argtypes = [c.c_uint64, c.c_void_p, c.c_size_t, c.c_void_p]
        L.cuMemcpyHtoDAsync_v2.restype = c.c_int
        L.cuMemcpyDtoHAsync_v2.argtypes = [c.c_void_p, c.c_uint64, c.c_size_t, c.c_void_p]
        L.cuMemcpyDtoHAsync_v2.restype = c.c_int
        L._mt_pinned_bound = True  # type: ignore[attr-defined]
    return L.cuMemHostAlloc, L.cuMemFreeHost, L.cuMemHostGetDevicePointer_v2


def _engram_hash_numpy(tokens_i32: Any, n_hashes: int, n_slots: int, pos_i32: Any | None = None) -> Any:
    """Bit-exact CPU/numpy mirror of GPU `engram_hash` in csrc/memory/engram.cu (supports packed pos sealing)."""
    import numpy as np  # type: ignore

    u64 = np.uint64
    tc = np.asarray(tokens_i32, dtype=np.int32).ravel().view(np.uint32).astype(np.uint64)
    tp = np.empty_like(tc)
    if tc.size > 0:
        tp[0] = u64(0)
        if tc.size > 1:
            tp[1:] = tc[:-1]
        if pos_i32 is not None:
            pos_arr = np.asarray(pos_i32, dtype=np.int32).ravel()
            tp[pos_arr <= 0] = u64(0)
    heads = np.arange(1, n_hashes + 1, dtype=np.uint64)[None, :]
    with np.errstate(over="ignore"):
        h = (
            (tc[:, None] * u64(0x9E3779B97F4A7C15))
            ^ (tp[:, None] * u64(0xBF58476D1CE4E5B9))
            ^ (heads * u64(0x94D049BB133111EB))
        )
        h ^= h >> u64(30)
        h *= u64(0xBF58476D1CE4E5B9)
        h ^= h >> u64(27)
    return (h % u64(n_slots)).astype(np.int32)


class PinnedBuffer:
    """CUDA page-locked pinned host buffer with zero-copy GPU device mapping (DEVICEMAP)."""

    def __init__(self, drv: CudaDriver, nbytes: int) -> None:
        self.drv = drv
        self.nbytes = max(64, int(nbytes))
        self.host_ptr = 0
        self.dev_ptr = 0
        self.zero_copy = False
        alloc_fn, _, get_dev_fn = bind_pinned_driver_fns(drv)
        hptr = ctypes.c_void_p(0)
        flags = _CU_MEMHOSTALLOC_PORTABLE | _CU_MEMHOSTALLOC_DEVICEMAP
        rc = alloc_fn(ctypes.byref(hptr), self.nbytes, flags)
        if rc != 0:
            rc = alloc_fn(ctypes.byref(hptr), self.nbytes, _CU_MEMHOSTALLOC_PORTABLE)
            drv._check(rc, f"cuMemHostAlloc({self.nbytes})")
        else:
            dptr = ctypes.c_uint64(0)
            if get_dev_fn(ctypes.byref(dptr), hptr, 0) == 0 and dptr.value != 0:
                self.dev_ptr = int(dptr.value)
                self.zero_copy = True
        self.host_ptr = int(hptr.value or 0)

    def as_bytearray_view(self, size: int | None = None) -> memoryview:
        n = self.nbytes if size is None else min(size, self.nbytes)
        arr = (ctypes.c_uint8 * n).from_address(self.host_ptr)
        return memoryview(arr)

    def free(self) -> None:
        if self.host_ptr:
            try:
                _, free_fn, _ = bind_pinned_driver_fns(self.drv)
                free_fn(ctypes.c_void_p(self.host_ptr))
            except Exception:
                pass
            self.host_ptr = 0
            self.dev_ptr = 0


def pwrite_bytes(fd: int, data: bytes, offset: int) -> None:
    if hasattr(os, "pwrite"):
        mv = memoryview(data)
        written = 0
        while written < len(data):
            n = os.pwrite(fd, mv[written:], offset + written)
            if n <= 0:
                raise OSError("os.pwrite returned <= 0")
            written += n
    else:
        os.lseek(fd, offset, os.SEEK_SET)
        os.write(fd, data)


def pread_into_addr(fd: int, libc: ctypes.CDLL | None, dst_addr: int, count: int, offset: int) -> None:
    if libc is not None:
        got = 0
        while got < count:
            r = libc.pread(fd, ctypes.c_void_p(dst_addr + got), count - got, offset + got)
            if r <= 0:
                raise OSError(f"libc.pread failed at off={offset + got}, count={count - got}")
            got += int(r)
    elif hasattr(os, "preadv"):
        mv = memoryview((ctypes.c_uint8 * count).from_address(dst_addr))
        got = 0
        while got < count:
            r = os.preadv(fd, [mv[got:]], offset + got)
            if r <= 0:
                raise OSError("os.preadv returned <= 0")
            got += r
    elif hasattr(os, "pread"):
        buf = os.pread(fd, count, offset)
        ctypes.memmove(dst_addr, buf, len(buf))
    else:
        os.lseek(fd, offset, os.SEEK_SET)
        buf = os.read(fd, count)
        ctypes.memmove(dst_addr, buf, len(buf))


def coalesce_nvme_misses(
    misses: list[tuple[int, int]],
    row_bytes: int,
    base_host: int,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, list[tuple[int, int]]]]]:
    """Coalesce sorted (slot_id, u_idx) misses into direct contiguous runs and <=64KB gap spans."""
    direct_runs: list[tuple[int, int, int]] = []
    gap_spans: list[tuple[int, int, list[tuple[int, int]]]] = []
    rb = row_bytes
    i = 0
    nm = len(misses)
    while i < nm:
        sid0, u0 = misses[i]
        j = i + 1
        while (
            j < nm
            and misses[j][0] == misses[j - 1][0] + 1
            and misses[j][1] == misses[j - 1][1] + 1
            and ((j - i) * rb) < 65536
        ):
            j += 1
        run_len = j - i
        if run_len >= 2 or (j == nm) or ((misses[j][0] - misses[j - 1][0]) * rb > 4096):
            direct_runs.append((sid0 * rb, base_host + u0 * rb, run_len * rb))
            i = j
        else:
            start_off = sid0 * rb
            end_off = start_off + rb
            items = [(0, base_host + u0 * rb)]
            k = i + 1
            while k < nm:
                nsid, nu = misses[k]
                noff = nsid * rb
                if noff - end_off <= 4096 and (noff + rb - start_off) <= 65536:
                    items.append((noff - start_off, base_host + nu * rb))
                    end_off = noff + rb
                    k += 1
                else:
                    break
            gap_spans.append((start_off, end_off - start_off, items))
            i = k
    return direct_runs, gap_spans
