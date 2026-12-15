"""Real NVMe direct disk-offload store for Engram tables with pinned zero-copy staging & bounded hot cache."""

from __future__ import annotations

import atexit
import ctypes
import os
import tempfile
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from modeltape.ops._ctx import ExecContext
from modeltape.ops.memory.nvme_io import (
    PinnedBuffer,
    _engram_hash_numpy,
    coalesce_nvme_misses,
    get_libc,
    pread_into_addr,
    pwrite_bytes,
)
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.tensor import GpuTensor


class NvmeEngramStore:
    """Real NVMe direct disk-offload table with pinned staging buffer, coalesced pread/preadv, and bounded hot cache."""

    def __init__(
        self,
        drv: CudaDriver,
        n_slots: int,
        d_e: int,
        max_tokens: int,
        n_hashes: int,
        *,
        disk_path: str | None = None,
        cache_mb: int = 32,
        io_threads: int = 16,
    ) -> None:
        self.drv = drv
        self.n_slots = int(n_slots)
        self.d_e = int(d_e)
        self.row_bytes = self.d_e * 2  # BF16
        self.file_bytes = self.n_slots * self.row_bytes
        self.max_tokens = int(max_tokens)
        self.n_hashes = int(n_hashes)
        self._initialized = False
        self._is_temp = disk_path is None

        if disk_path is not None:
            self.path = Path(disk_path)
            self.path.parent.mkdir(parents=True, exist_ok=True)
        else:
            base = Path(os.environ.get("MODELTAPE_NVME_DIR") or tempfile.gettempdir()) / "modeltape_nvme_engram"
            base.mkdir(parents=True, exist_ok=True)
            self.path = base / f"engram_{os.getpid()}_{id(self)}_{self.n_slots}x{self.d_e}.bin"

        flags = os.O_RDWR | os.O_CREAT
        if hasattr(os, "O_BINARY"):
            flags |= os.O_BINARY  # type: ignore[attr-defined]
        self.fd = os.open(str(self.path), flags, 0o644)

        max_u = min(self.n_slots, max(1, self.max_tokens * self.n_hashes))
        self.pinned_rows = PinnedBuffer(drv, max_u * self.row_bytes)
        self.pinned_inv = PinnedBuffer(drv, max(1, self.max_tokens * self.n_hashes) * 4)
        self.pinned_tok = PinnedBuffer(drv, max(1, self.max_tokens) * 4)
        self.pinned_pos = PinnedBuffer(drv, max(1, self.max_tokens) * 4)
        self.gpu_rows_fallback: GpuTensor | None = None
        self.gpu_inv_fallback: GpuTensor | None = None
        if not self.pinned_rows.zero_copy:
            self.gpu_rows_fallback = GpuTensor.alloc((max_u, self.d_e), "bf16", zero=False)
            self.gpu_inv_fallback = GpuTensor.alloc((self.max_tokens, self.n_hashes), "i32", zero=False)

        self.cache_cap = max(0, (int(cache_mb) * 1024 * 1024) // max(1, self.row_bytes))
        self._cache: dict[int, bytes] = {}
        self._pool = ThreadPoolExecutor(max_workers=max(1, min(32, int(io_threads))))
        self._libc = get_libc()

        self.total_hits = 0
        self.total_misses = 0
        self.total_nvme_reads = 0
        self.total_nvme_bytes = 0
        self.total_nvme_writes = 0
        self.last_unique_slots: Any = None
        self.last_u = 0

        self._closed = False
        self._finalizer = weakref.finalize(self, self.close)
        atexit.register(self.close)

    def ensure_initialized_from_gpu(self, table_gpu: GpuTensor) -> None:
        if self._initialized:
            return
        st_size = os.fstat(self.fd).st_size
        if (not self._is_temp) and st_size >= self.file_bytes:
            self._initialized = True
            return
        raw = table_gpu.to_bytes()
        if len(raw) != self.file_bytes:
            raise ValueError(f"NVMe Engram init size mismatch: {len(raw)} vs {self.file_bytes}")
        chunk = 16 * 1024 * 1024
        off = 0
        while off < self.file_bytes:
            end = min(self.file_bytes, off + chunk)
            pwrite_bytes(self.fd, raw[off:end], off)
            off = end
        self.total_nvme_writes += 1
        self._initialized = True

    def _fetch_misses(self, misses: list[tuple[int, int]], base_host: int) -> None:
        rb = self.row_bytes
        direct_runs, gap_spans = coalesce_nvme_misses(misses, rb, base_host)

        def _exec_direct_chunk(chunk_runs: list[tuple[int, int, int]]) -> int:
            tot_b = 0
            for off, addr, nb in chunk_runs:
                pread_into_addr(self.fd, self._libc, addr, nb, off)
                tot_b += nb
            return tot_b

        def _exec_gap_chunk(chunk_spans: list[tuple[int, int, list[tuple[int, int]]]]) -> int:
            tot_b = 0
            scratch = (ctypes.c_uint8 * 65536)()
            s_addr = ctypes.addressof(scratch)
            for start_off, slen, items in chunk_spans:
                pread_into_addr(self.fd, self._libc, s_addr, slen, start_off)
                for rel_off, dst_addr in items:
                    ctypes.memmove(dst_addr, s_addr + rel_off, rb)
                tot_b += slen
            return tot_b

        n_ops = len(direct_runs) + len(gap_spans)
        nbytes_read = 0
        if n_ops >= 32:
            futs = []
            if direct_runs:
                step = max(1, (len(direct_runs) + 15) // 16)
                for p in range(0, len(direct_runs), step):
                    futs.append(self._pool.submit(_exec_direct_chunk, direct_runs[p : p + step]))
            if gap_spans:
                step = max(1, (len(gap_spans) + 15) // 16)
                for p in range(0, len(gap_spans), step):
                    futs.append(self._pool.submit(_exec_gap_chunk, gap_spans[p : p + step]))
            for f in futs:
                nbytes_read += f.result()
        else:
            if direct_runs:
                nbytes_read += _exec_direct_chunk(direct_runs)
            if gap_spans:
                nbytes_read += _exec_gap_chunk(gap_spans)

        self.total_nvme_reads += n_ops
        self.total_nvme_bytes += nbytes_read

        if self.cache_cap > 0:
            cache = self._cache
            for sid, u_idx in misses:
                if len(cache) >= self.cache_cap:
                    cache.pop(next(iter(cache)))
                cache[sid] = ctypes.string_at(base_host + u_idx * rb, rb)

    def stage_for_tokens(
        self,
        tokens_gpu: GpuTensor,
        table_gpu: GpuTensor,
        stream: ctypes.c_void_p,
        pos_gpu: GpuTensor | None = None,
    ) -> tuple[int, int, int]:
        """Hash tokens, coalesce sorted NVMe pread spans into pinned staging buffer, return (inv_dev_ptr, rows_dev_ptr, U)."""
        import numpy as np  # type: ignore

        self.ensure_initialized_from_gpu(table_gpu)
        T = tokens_gpu.shape[0]
        self.drv.lib.cuMemcpyDtoHAsync_v2(
            ctypes.c_void_p(self.pinned_tok.host_ptr), tokens_gpu.ptr, T * 4, stream
        )
        if pos_gpu is not None:
            self.drv.lib.cuMemcpyDtoHAsync_v2(
                ctypes.c_void_p(self.pinned_pos.host_ptr), pos_gpu.ptr, T * 4, stream
            )
        self.drv.stream_sync(stream)

        tok_arr = np.ctypeslib.as_array((ctypes.c_int32 * T).from_address(self.pinned_tok.host_ptr))
        pos_arr = (
            np.ctypeslib.as_array((ctypes.c_int32 * T).from_address(self.pinned_pos.host_ptr))
            if pos_gpu is not None
            else None
        )
        slots = _engram_hash_numpy(tok_arr, self.n_hashes, self.n_slots, pos_arr)
        uniq, inv_flat = np.unique(slots.ravel(), return_inverse=True)
        U = int(uniq.size)
        self.last_unique_slots = uniq
        self.last_u = U

        inv_dst = np.ctypeslib.as_array(
            (ctypes.c_int32 * (T * self.n_hashes)).from_address(self.pinned_inv.host_ptr)
        )
        inv_dst[:] = inv_flat.astype(np.int32, copy=False)

        rb = self.row_bytes
        base_host = self.pinned_rows.host_ptr
        misses: list[tuple[int, int]] = []
        hits = 0
        if self.cache_cap > 0:
            cache = self._cache
            for u_idx, sid_np in enumerate(uniq):
                sid = int(sid_np)
                cached = cache.get(sid)
                if cached is not None:
                    ctypes.memmove(base_host + u_idx * rb, cached, rb)
                    hits += 1
                else:
                    misses.append((sid, u_idx))
        else:
            misses = [(int(sid_np), u_idx) for u_idx, sid_np in enumerate(uniq)]

        if misses:
            self._fetch_misses(misses, base_host)

        self.total_hits += hits
        self.total_misses += len(misses)

        if self.pinned_rows.zero_copy:
            return self.pinned_inv.dev_ptr, self.pinned_rows.dev_ptr, U

        assert self.gpu_rows_fallback is not None and self.gpu_inv_fallback is not None
        self.drv.lib.cuMemcpyHtoDAsync_v2(
            self.gpu_inv_fallback.ptr, ctypes.c_void_p(self.pinned_inv.host_ptr), T * self.n_hashes * 4, stream
        )
        self.drv.lib.cuMemcpyHtoDAsync_v2(
            self.gpu_rows_fallback.ptr, ctypes.c_void_p(self.pinned_rows.host_ptr), U * rb, stream
        )
        return self.gpu_inv_fallback.ptr, self.gpu_rows_fallback.ptr, U

    def stats(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "n_slots": self.n_slots,
            "d_e": self.d_e,
            "file_bytes": self.file_bytes,
            "zero_copy_devmap": self.pinned_rows.zero_copy,
            "pinned_staging_bytes": self.pinned_rows.nbytes + self.pinned_inv.nbytes,
            "cache_cap_rows": self.cache_cap,
            "total_hits": self.total_hits,
            "total_misses": self.total_misses,
            "total_nvme_reads": self.total_nvme_reads,
            "total_nvme_bytes": self.total_nvme_bytes,
            "total_nvme_writes": self.total_nvme_writes,
        }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            self._pool.shutdown(wait=False)
        except Exception:
            pass
        self.pinned_rows.free()
        self.pinned_inv.free()
        self.pinned_tok.free()
        self.pinned_pos.free()
        if self.gpu_rows_fallback is not None:
            self.gpu_rows_fallback.free()
            self.gpu_rows_fallback = None
        if self.gpu_inv_fallback is not None:
            self.gpu_inv_fallback.free()
            self.gpu_inv_fallback = None
        if getattr(self, "fd", -1) >= 0:
            try:
                os.close(self.fd)
            except Exception:
                pass
            self.fd = -1
        if self._is_temp and self.path.exists():
            try:
                self.path.unlink()
            except Exception:
                pass


# Keyed by (id(ctx), node_id) -> NvmeEngramStore
_NVME_STORES: dict[tuple[int, int], NvmeEngramStore] = {}


def get_nvme_engram_store(ctx: ExecContext, node_id: int) -> NvmeEngramStore | None:
    return _NVME_STORES.get((id(ctx), node_id))
