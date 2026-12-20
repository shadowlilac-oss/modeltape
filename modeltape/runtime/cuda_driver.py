"""Zero-PyTorch CUDA Driver API wrapper using ctypes (libcuda.so.1 / nvcuda.dll)."""

from __future__ import annotations

import ctypes
import platform
from typing import Any

from modeltape.runtime.driver.abi import (
    CU_ACCESS_PROPERTY_NORMAL,
    CU_ACCESS_PROPERTY_PERSISTING,
    CU_ACCESS_PROPERTY_STREAMING,
    CU_DEV_RESOURCE_TYPE_SM,
    CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE,
    CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
    CU_EVENT_DISABLE_TIMING,
    CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
    CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,
    CU_GREEN_CTX_DEFAULT_STREAM,
    CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
    CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
    CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
    CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
    CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
    CU_STREAM_NON_BLOCKING,
    CudaDriverError,
    CUaccessPolicyWindow,
    CUclusterDim,
    CUdevResource,
    CUdevSmResource,
    CUlaunchAttribute,
    CUlaunchAttributeValue,
    CUlaunchConfig,
    bind_driver_signatures,
    c_f32,
    c_i32,
    c_i64,
    c_ptr,
    c_u32,
)
from modeltape.runtime.driver.launch import build_launch_config, create_green_ctx_split_raw


class CudaDriver:
    """Thin, zero-dependency singleton binding to the NVIDIA CUDA Driver API."""

    _instance: CudaDriver | None = None

    def __init__(self, device_ordinal: int = 0) -> None:
        lib_name = "nvcuda.dll" if platform.system() == "Windows" else "libcuda.so.1"
        self.lib = ctypes.CDLL(lib_name)
        bind_driver_signatures(self.lib)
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
        self._fn_max_smem: dict[int, int] = {}
        self._fn_static_smem: dict[int, int] = {}
        self._fn_carveout: dict[int, int] = {}
        self._has_launch_ex = hasattr(self.lib, "cuLaunchKernelEx")
        self._has_green_ctx = hasattr(self.lib, "cuGreenCtxCreate")

    @classmethod
    def get(cls, device_ordinal: int = 0) -> CudaDriver:
        if cls._instance is None:
            cls._instance = cls(device_ordinal)
        return cls._instance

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

    def get_func_attribute(self, fn: ctypes.c_void_p, attr: int) -> int:
        val = ctypes.c_int(0)
        rc = self.lib.cuFuncGetAttribute(ctypes.byref(val), int(attr), fn)
        return int(val.value) if rc == 0 else -1

    def get_static_smem(self, fn: ctypes.c_void_p) -> int:
        key = int(fn.value or 0)
        v = self._fn_static_smem.get(key)
        if v is None:
            v = self.get_func_attribute(fn, CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES)
            self._fn_static_smem[key] = v
        return v

    def set_max_dynamic_smem(self, fn: ctypes.c_void_p, smem_bytes: int) -> None:
        if smem_bytes > 32 * 1024:
            key = int(fn.value or 0)
            if self._fn_max_smem.get(key, 0) < smem_bytes:
                self._check(
                    self.lib.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, smem_bytes),
                    f"cuFuncSetAttribute(MAX_DYNAMIC_SMEM={smem_bytes})",
                )
                self._fn_max_smem[key] = smem_bytes

    def set_preferred_smem_carveout(self, fn: ctypes.c_void_p, pct: int) -> None:
        """Hint L1/SMEM split (0 = max L1 128 KB on GB10 for 0-SMEM kernels; 100 = max SMEM)."""
        key = int(fn.value or 0)
        if self._fn_carveout.get(key) == pct:
            return
        rc = self.lib.cuFuncSetAttribute(fn, CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT, int(pct))
        if rc == 0:
            self._fn_carveout[key] = pct

    def set_persisting_l2_cache_size(self, nbytes: int) -> None:
        """Reserve up to 18 MB of GB10's 24 MB L2 cache for CU_ACCESS_PROPERTY_PERSISTING windows."""
        want = max(0, int(nbytes))
        max_p = self.max_persisting_l2_bytes
        if max_p > 0:
            want = min(want, max_p)
        if getattr(self, "_persisting_l2_bytes", -1) == want:
            return
        self._check(
            self.lib.cuCtxSetLimit(CU_LIMIT_PERSISTING_L2_CACHE_SIZE, want),
            f"cuCtxSetLimit(PERSISTING_L2={want})",
        )
        self._persisting_l2_bytes = want

    @property
    def max_persisting_l2_bytes(self) -> int:
        v = getattr(self, "_max_persisting_l2_bytes", None)
        if v is None:
            v = self.get_device_attribute(CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE)
            self._max_persisting_l2_bytes = max(0, int(v))
        return self._max_persisting_l2_bytes

    @property
    def max_access_policy_window_bytes(self) -> int:
        v = getattr(self, "_max_apw_bytes", None)
        if v is None:
            v = self.get_device_attribute(CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE)
            self._max_apw_bytes = max(0, int(v))
        return self._max_apw_bytes

    def get_device_attribute(self, attr: int) -> int:
        val = ctypes.c_int(0)
        rc = self.lib.cuDeviceGetAttribute(ctypes.byref(val), int(attr), self.device)
        return int(val.value) if rc == 0 else 0

    def create_green_ctx_split(
        self, sm_count: int
    ) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]:
        """Partition GB10's SMs into (gctx_a, stream_a, gctx_b, stream_b) with sm_count vs remainder SMs."""
        if not self._has_green_ctx:
            raise CudaDriverError("Green Contexts require CUDA 12.4+ driver")
        return create_green_ctx_split_raw(self.lib, self._check, self.device, sm_count)

    def destroy_green_ctx(self, gctx: ctypes.c_void_p) -> None:
        if gctx and self._has_green_ctx:
            self._check(self.lib.cuGreenCtxDestroy(gctx), "cuGreenCtxDestroy")

    def launch(
        self,
        fn: ctypes.c_void_p,
        grid: tuple[int, int, int],
        block: tuple[int, int, int],
        args: list[Any],
        stream: ctypes.c_void_p,
        smem_bytes: int = 0,
        *,
        pdl: bool = False,
        cluster_dim: tuple[int, int, int] | None = None,
        l2_window: tuple[int, int, float] | None = None,
        carveout: int | None = None,
    ) -> None:
        if grid[0] <= 0 or grid[1] <= 0 or grid[2] <= 0:
            return
        if smem_bytes > 32 * 1024:
            self.set_max_dynamic_smem(fn, smem_bytes)
        launch_carveout: int | None = None
        if carveout is not None:
            launch_carveout = int(carveout)
        elif smem_bytes == 0 and self.get_static_smem(fn) == 0:
            # Give truly 0-SMEM (0 dynamic + 0 static) kernels the full unified 128 KB L1 cache on GB10.
            launch_carveout = 0
        if not self._has_launch_ex:
            if launch_carveout is not None:
                self.set_preferred_smem_carveout(fn, launch_carveout)
            elif self._fn_carveout.get(int(fn.value or 0)) == 0:
                self.set_preferred_smem_carveout(fn, -1)
        arr = (ctypes.c_void_p * len(args))(*(ctypes.addressof(a) for a in args))
        if (not pdl) and (cluster_dim is None) and (l2_window is None) and (launch_carveout is None):
            self._check(
                self.lib.cuLaunchKernel(
                    fn,
                    grid[0], grid[1], grid[2],
                    block[0], block[1], block[2],
                    smem_bytes, stream, arr, None,
                ),
                "cuLaunchKernel",
            )
            return
        if not self._has_launch_ex:
            self._check(
                self.lib.cuLaunchKernel(
                    fn,
                    grid[0], grid[1], grid[2],
                    block[0], block[1], block[2],
                    smem_bytes, stream, arr, None,
                ),
                "cuLaunchKernel",
            )
            return
        cfg, _attrs_keepalive = build_launch_config(
            grid,
            block,
            smem_bytes,
            stream,
            pdl=pdl,
            cluster_dim=cluster_dim,
            l2_window=l2_window,
            max_apw_bytes=self.max_access_policy_window_bytes,
            launch_carveout=launch_carveout,
        )
        self._check(self.lib.cuLaunchKernelEx(ctypes.byref(cfg), fn, arr, None), "cuLaunchKernelEx")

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


__all__ = [
    "CU_ACCESS_PROPERTY_NORMAL",
    "CU_ACCESS_PROPERTY_PERSISTING",
    "CU_ACCESS_PROPERTY_STREAMING",
    "CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE",
    "CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE",
    "CU_DEV_RESOURCE_TYPE_SM",
    "CU_EVENT_DISABLE_TIMING",
    "CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES",
    "CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT",
    "CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES",
    "CU_GREEN_CTX_DEFAULT_STREAM",
    "CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW",
    "CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION",
    "CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT",
    "CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION",
    "CU_LIMIT_PERSISTING_L2_CACHE_SIZE",
    "CU_STREAM_CAPTURE_MODE_THREAD_LOCAL",
    "CU_STREAM_NON_BLOCKING",
    "CUaccessPolicyWindow",
    "CUclusterDim",
    "CUdevResource",
    "CUdevSmResource",
    "CUlaunchAttribute",
    "CUlaunchAttributeValue",
    "CUlaunchConfig",
    "CudaDriver",
    "CudaDriverError",
    "c_f32",
    "c_i32",
    "c_i64",
    "c_ptr",
    "c_u32",
]
