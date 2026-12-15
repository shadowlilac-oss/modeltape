"""Zero-PyTorch CUDA Driver API wrapper using ctypes (libcuda.so.1 / nvcuda.dll)."""

from __future__ import annotations

import ctypes
import platform
from dataclasses import dataclass
from typing import Any

CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_STREAM_NON_BLOCKING = 1
CU_EVENT_DISABLE_TIMING = 2
CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1


class CudaDriverError(RuntimeError):
    pass


class CudaDriver:
    """Thin, zero-dependency singleton binding to the NVIDIA CUDA Driver API."""

    _instance: CudaDriver | None = None

    def __init__(self, device_ordinal: int = 0) -> None:
        lib_name = "nvcuda.dll" if platform.system() == "Windows" else "libcuda.so.1"
        self.lib = ctypes.CDLL(lib_name)
        self._bind_signatures()
        self._check(self.lib.cuInit(0), "cuInit")
        dev = ctypes.c_int(0)
        self._check(self.lib.cuDeviceGet(ctypes.byref(dev), device_ordinal), "cuDeviceGet")
        self.device = dev.value
        ctx = ctypes.c_void_p()
        self._check(self.lib.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), self.device), "cuDevicePrimaryCtxRetain")
        self.ctx = ctx
        self._check(self.lib.cuCtxSetCurrent(self.ctx), "cuCtxSetCurrent")
        self._modules: dict[str, ctypes.c_void_p] = {}
        self._funcs: dict[tuple[str, str], ctypes.c_void_p] = {}

    @classmethod
    def get(cls, device_ordinal: int = 0) -> CudaDriver:
        if cls._instance is None:
            cls._instance = cls(device_ordinal)
        return cls._instance

    def _bind_signatures(self) -> None:
        c = ctypes
        L = self.lib
        L.cuInit.argtypes = [c.c_uint]
        L.cuDeviceGet.argtypes = [c.POINTER(c.c_int), c.c_int]
        L.cuDevicePrimaryCtxRetain.argtypes = [c.POINTER(c.c_void_p), c.c_int]
        L.cuCtxSetCurrent.argtypes = [c.c_void_p]
        L.cuCtxSynchronize.argtypes = []
        L.cuGetErrorString.argtypes = [c.c_int, c.POINTER(c.c_char_p)]

        L.cuMemAlloc_v2.argtypes = [c.POINTER(c.c_uint64), c.c_size_t]
        L.cuMemFree_v2.argtypes = [c.c_uint64]
        L.cuMemcpyHtoD_v2.argtypes = [c.c_uint64, c.c_void_p, c.c_size_t]
        L.cuMemcpyDtoH_v2.argtypes = [c.c_void_p, c.c_uint64, c.c_size_t]
        L.cuMemcpyDtoDAsync_v2.argtypes = [c.c_uint64, c.c_uint64, c.c_size_t, c.c_void_p]
        L.cuMemsetD8Async.argtypes = [c.c_uint64, c.c_uint8, c.c_size_t, c.c_void_p]

        L.cuStreamCreate.argtypes = [c.POINTER(c.c_void_p), c.c_uint]
        L.cuStreamDestroy_v2.argtypes = [c.c_void_p]
        L.cuStreamSynchronize.argtypes = [c.c_void_p]
        L.cuStreamWaitEvent.argtypes = [c.c_void_p, c.c_void_p, c.c_uint]

        L.cuEventCreate.argtypes = [c.POINTER(c.c_void_p), c.c_uint]
        L.cuEventDestroy_v2.argtypes = [c.c_void_p]
        L.cuEventRecord.argtypes = [c.c_void_p, c.c_void_p]

        L.cuModuleLoadData.argtypes = [c.POINTER(c.c_void_p), c.c_void_p]
        L.cuModuleGetFunction.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_char_p]
        L.cuFuncSetAttribute.argtypes = [c.c_void_p, c.c_int, c.c_int]
        L.cuLaunchKernel.argtypes = [
            c.c_void_p,
            c.c_uint, c.c_uint, c.c_uint,
            c.c_uint, c.c_uint, c.c_uint,
            c.c_uint, c.c_void_p,
            c.POINTER(c.c_void_p), c.c_void_p,
        ]

        L.cuStreamBeginCapture_v2.argtypes = [c.c_void_p, c.c_int]
        L.cuStreamEndCapture.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
        L.cuGraphInstantiateWithFlags.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_uint64]
        L.cuGraphLaunch.argtypes = [c.c_void_p, c.c_void_p]
        L.cuGraphExecDestroy.argtypes = [c.c_void_p]
        L.cuGraphDestroy.argtypes = [c.c_void_p]

    def _check(self, err: int, name: str) -> None:
        if err != 0:
            msg = ctypes.c_char_p()
            self.lib.cuGetErrorString(err, ctypes.byref(msg))
            desc = msg.value.decode("utf-8", errors="replace") if msg.value else f"code {err}"
            raise CudaDriverError(f"{name} failed ({err}): {desc}")

    # --- Memory ---
    def alloc(self, nbytes: int) -> int:
        if nbytes <= 0:
            return 0
        ptr = ctypes.c_uint64(0)
        self._check(self.lib.cuMemAlloc_v2(ctypes.byref(ptr), nbytes), f"cuMemAlloc({nbytes})")
        return int(ptr.value)

    def free(self, ptr: int) -> None:
        if ptr:
            self._check(self.lib.cuMemFree_v2(ptr), "cuMemFree")

    def memcpy_h2d(self, dst_ptr: int, src_bytes: bytes | bytearray | memoryview) -> None:
        if not src_bytes:
            return
        buf = (ctypes.c_char * len(src_bytes)).from_buffer_copy(src_bytes)
        self._check(self.lib.cuMemcpyHtoD_v2(dst_ptr, ctypes.byref(buf), len(src_bytes)), "cuMemcpyHtoD")
        # Flush Stream 0 DMA so CU_STREAM_NON_BLOCKING compute streams never race with small staged H2D copies.
        self._check(self.lib.cuStreamSynchronize(ctypes.c_void_p(0)), "cuStreamSynchronize(0)")

    def memcpy_h2d_ptr(self, dst_ptr: int, src_host_ptr: int, nbytes: int) -> None:
        if nbytes <= 0:
            return
        self._check(self.lib.cuMemcpyHtoD_v2(dst_ptr, ctypes.c_void_p(src_host_ptr), nbytes), "cuMemcpyHtoD")
        self._check(self.lib.cuStreamSynchronize(ctypes.c_void_p(0)), "cuStreamSynchronize(0)")

    def memcpy_d2h(self, src_ptr: int, nbytes: int) -> bytes:
        if nbytes <= 0:
            return b""
        buf = ctypes.create_string_buffer(nbytes)
        self._check(self.lib.cuMemcpyDtoH_v2(ctypes.byref(buf), src_ptr, nbytes), "cuMemcpyDtoH")
        return buf.raw

    def memcpy_d2h_into(self, src_ptr: int, dst_buf: bytearray, nbytes: int) -> None:
        if nbytes <= 0:
            return
        c_buf = (ctypes.c_char * nbytes).from_buffer(dst_buf)
        self._check(self.lib.cuMemcpyDtoH_v2(ctypes.byref(c_buf), src_ptr, nbytes), "cuMemcpyDtoH")

    def memcpy_d2d_async(self, dst_ptr: int, src_ptr: int, nbytes: int, stream: ctypes.c_void_p) -> None:
        if nbytes <= 0 or dst_ptr == src_ptr:
            return
        self._check(self.lib.cuMemcpyDtoDAsync_v2(dst_ptr, src_ptr, nbytes, stream), "cuMemcpyDtoDAsync")

    def memset_async(self, ptr: int, value: int, nbytes: int, stream: ctypes.c_void_p) -> None:
        if nbytes <= 0 or ptr == 0:
            return
        self._check(self.lib.cuMemsetD8Async(ptr, value & 0xFF, nbytes, stream), "cuMemsetD8Async")

    # --- Streams & Events ---
    def create_stream(self) -> ctypes.c_void_p:
        s = ctypes.c_void_p()
        self._check(self.lib.cuStreamCreate(ctypes.byref(s), CU_STREAM_NON_BLOCKING), "cuStreamCreate")
        return s

    def destroy_stream(self, stream: ctypes.c_void_p) -> None:
        if stream:
            self._check(self.lib.cuStreamDestroy_v2(stream), "cuStreamDestroy")

    def stream_sync(self, stream: ctypes.c_void_p) -> None:
        self._check(self.lib.cuStreamSynchronize(stream), "cuStreamSynchronize")

    def ctx_sync(self) -> None:
        self._check(self.lib.cuCtxSynchronize(), "cuCtxSynchronize")

    def create_event(self) -> ctypes.c_void_p:
        e = ctypes.c_void_p()
        self._check(self.lib.cuEventCreate(ctypes.byref(e), CU_EVENT_DISABLE_TIMING), "cuEventCreate")
        return e

    def destroy_event(self, event: ctypes.c_void_p) -> None:
        if event:
            self._check(self.lib.cuEventDestroy_v2(event), "cuEventDestroy")

    def event_record(self, event: ctypes.c_void_p, stream: ctypes.c_void_p) -> None:
        self._check(self.lib.cuEventRecord(event, stream), "cuEventRecord")

    def stream_wait_event(self, stream: ctypes.c_void_p, event: ctypes.c_void_p) -> None:
        self._check(self.lib.cuStreamWaitEvent(stream, event, 0), "cuStreamWaitEvent")

    # --- Modules & Kernel Launches ---
    def load_cubin(self, key: str, cubin_bytes: bytes) -> ctypes.c_void_p:
        mod = self._modules.get(key)
        if mod is not None:
            return mod
        mod = ctypes.c_void_p()
        buf = ctypes.create_string_buffer(cubin_bytes)
        self._check(self.lib.cuModuleLoadData(ctypes.byref(mod), ctypes.byref(buf)), f"cuModuleLoadData({key})")
        self._modules[key] = mod
        return mod

    def get_function(self, mod_key: str, cubin_bytes: bytes, func_name: str) -> ctypes.c_void_p:
        k = (mod_key, func_name)
        fn = self._funcs.get(k)
        if fn is not None:
            return fn
        mod = self.load_cubin(mod_key, cubin_bytes)
        fn = ctypes.c_void_p()
        self._check(
            self.lib.cuModuleGetFunction(ctypes.byref(fn), mod, func_name.encode("utf-8")),
            f"cuModuleGetFunction({func_name})",
        )
        self._funcs[k] = fn
        return fn

    def set_max_dynamic_smem(self, fn: ctypes.c_void_p, smem_bytes: int) -> None:
        if smem_bytes > 48 * 1024:
            self._check(
                self.lib.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes),
                f"cuFuncSetAttribute(MAX_DYNAMIC_SMEM={smem_bytes})",
            )

    def launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        stream: ctypes.c_void_p,
        smem_bytes: int = 0,
    ) -> None:
        if grid[0] <= 0 or grid[1] <= 0 or grid[2] <= 0:
            return
        if smem_bytes > 48 * 1024:
            self.set_max_dynamic_smem(fn, smem_bytes)
        arr = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
        self._check(
            self.lib.cuLaunchKernel(
                fn,
                grid[0], grid[1], grid[2],
                block[0], block[1], block[2],
                smem_bytes, stream, arr, None,
            ),
            "cuLaunchKernel",
        )

    # --- CUDA Graphs ---
    def begin_capture(self, stream: ctypes.c_void_p) -> None:
        self._check(
            self.lib.cuStreamBeginCapture_v2(stream, CU_STREAM_CAPTURE_MODE_THREAD_LOCAL),
            "cuStreamBeginCapture",
        )

    def end_capture(self, stream: ctypes.c_void_p) -> ctypes.c_void_p:
        graph = ctypes.c_void_p()
        self._check(self.lib.cuStreamEndCapture(stream, ctypes.byref(graph)), "cuStreamEndCapture")
        return graph

    def instantiate_graph(self, graph: ctypes.c_void_p) -> ctypes.c_void_p:
        gexec = ctypes.c_void_p()
        self._check(self.lib.cuGraphInstantiateWithFlags(ctypes.byref(gexec), graph, 0), "cuGraphInstantiate")
        return gexec

    def launch_graph(self, graph_exec: ctypes.c_void_p, stream: ctypes.c_void_p) -> None:
        self._check(self.lib.cuGraphLaunch(graph_exec, stream), "cuGraphLaunch")

    def destroy_graph(self, graph: ctypes.c_void_p) -> None:
        if graph:
            self._check(self.lib.cuGraphDestroy(graph), "cuGraphDestroy")

    def destroy_graph_exec(self, graph_exec: ctypes.c_void_p) -> None:
        if graph_exec:
            self._check(self.lib.cuGraphExecDestroy(graph_exec), "cuGraphExecDestroy")


# Convenience ctypes scalar constructors for kernel args
def c_ptr(addr: int) -> ctypes.c_uint64:
    return ctypes.c_uint64(addr)


def c_i32(v: int) -> ctypes.c_int32:
    return ctypes.c_int32(int(v))


def c_u32(v: int) -> ctypes.c_uint32:
    return ctypes.c_uint32(int(v) & 0xFFFFFFFF)


def c_i64(v: int) -> ctypes.c_int64:
    return ctypes.c_int64(int(v))


def c_f32(v: float) -> ctypes.c_float:
    return ctypes.c_float(float(v))
