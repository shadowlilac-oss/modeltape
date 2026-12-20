"""CUDA 13.5 cuLaunchKernelEx attribute config builder and Green Context SM partitioning helpers."""

from __future__ import annotations

import ctypes
from typing import Any, Callable

from modeltape.runtime.driver.abi import (
    CU_ACCESS_PROPERTY_NORMAL,
    CU_ACCESS_PROPERTY_PERSISTING,
    CU_DEV_RESOURCE_TYPE_SM,
    CU_GREEN_CTX_DEFAULT_STREAM,
    CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW,
    CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION,
    CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT,
    CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION,
    CU_STREAM_NON_BLOCKING,
    CUdevResource,
    CUlaunchAttribute,
    CUlaunchConfig,
)


def build_launch_config(
    grid: tuple[int, int, int],
    block: tuple[int, int, int],
    smem_bytes: int,
    stream: ctypes.c_void_p,
    *,
    pdl: bool,
    cluster_dim: tuple[int, int, int] | None,
    l2_window: tuple[int, int, float] | None,
    max_apw_bytes: int,
    launch_carveout: int | None,
) -> tuple[CUlaunchConfig, Any]:
    """Build CUlaunchConfig + backing CUlaunchAttribute array for cuLaunchKernelEx.

    Returns (cfg, attrs_arr) so caller retains attrs_arr alive across the driver call.
    """
    attr_list: list[CUlaunchAttribute] = []
    if pdl:
        a = CUlaunchAttribute()
        a.id = CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION
        a.value.programmaticStreamSerializationAllowed = 1
        attr_list.append(a)
    if cluster_dim is not None:
        a = CUlaunchAttribute()
        a.id = CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION
        a.value.clusterDim.x = int(cluster_dim[0])
        a.value.clusterDim.y = int(cluster_dim[1])
        a.value.clusterDim.z = int(cluster_dim[2])
        attr_list.append(a)
    if l2_window is not None:
        base_ptr, num_bytes, hit_ratio = l2_window
        nb = int(num_bytes)
        if max_apw_bytes > 0 and nb > max_apw_bytes:
            nb = max_apw_bytes
        if nb > 0 and int(base_ptr) != 0:
            a = CUlaunchAttribute()
            a.id = CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW
            a.value.accessPolicyWindow.base_ptr = ctypes.c_void_p(int(base_ptr))
            a.value.accessPolicyWindow.num_bytes = nb
            a.value.accessPolicyWindow.hitRatio = max(0.0, min(1.0, float(hit_ratio)))
            a.value.accessPolicyWindow.hitProp = CU_ACCESS_PROPERTY_PERSISTING
            a.value.accessPolicyWindow.missProp = CU_ACCESS_PROPERTY_NORMAL
            attr_list.append(a)
    if launch_carveout is not None:
        a = CUlaunchAttribute()
        a.id = CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT
        a.value.sharedMemCarveout = launch_carveout & 0xFFFFFFFF
        attr_list.append(a)
    attrs_arr = (CUlaunchAttribute * len(attr_list))(*attr_list)
    cfg = CUlaunchConfig()
    cfg.gridDimX, cfg.gridDimY, cfg.gridDimZ = grid[0], grid[1], grid[2]
    cfg.blockDimX, cfg.blockDimY, cfg.blockDimZ = block[0], block[1], block[2]
    cfg.sharedMemBytes = smem_bytes
    cfg.hStream = stream
    cfg.attrs = attrs_arr
    cfg.numAttrs = len(attr_list)
    return cfg, attrs_arr


def create_green_ctx_split_raw(
    lib: ctypes.CDLL,
    check_fn: Callable[[int, str], None],
    device: int,
    sm_count: int,
) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]:
    """Partition SMs into (gctx_a, stream_a, gctx_b, stream_b) with sm_count vs remainder SMs."""
    full = CUdevResource()
    check_fn(
        lib.cuDeviceGetDevResource(device, ctypes.byref(full), CU_DEV_RESOURCE_TYPE_SM),
        "cuDeviceGetDevResource",
    )
    part_a = (CUdevResource * 1)()
    nb = ctypes.c_uint(1)
    rem = CUdevResource()
    check_fn(
        lib.cuDevSmResourceSplitByCount(
            part_a, ctypes.byref(nb), ctypes.byref(full), ctypes.byref(rem), 0, int(sm_count)
        ),
        f"cuDevSmResourceSplitByCount({sm_count})",
    )
    desc_a = ctypes.c_void_p()
    desc_b = ctypes.c_void_p()
    check_fn(lib.cuDevResourceGenerateDesc(ctypes.byref(desc_a), part_a, 1), "cuDevResourceGenerateDesc(A)")
    check_fn(lib.cuDevResourceGenerateDesc(ctypes.byref(desc_b), ctypes.byref(rem), 1), "cuDevResourceGenerateDesc(B)")
    gctx_a = ctypes.c_void_p()
    gctx_b = ctypes.c_void_p()
    check_fn(
        lib.cuGreenCtxCreate(ctypes.byref(gctx_a), desc_a, device, CU_GREEN_CTX_DEFAULT_STREAM),
        "cuGreenCtxCreate(A)",
    )
    check_fn(
        lib.cuGreenCtxCreate(ctypes.byref(gctx_b), desc_b, device, CU_GREEN_CTX_DEFAULT_STREAM),
        "cuGreenCtxCreate(B)",
    )
    sa = ctypes.c_void_p()
    sb = ctypes.c_void_p()
    check_fn(lib.cuGreenCtxStreamCreate(ctypes.byref(sa), gctx_a, CU_STREAM_NON_BLOCKING, 0), "cuGreenCtxStreamCreate(A)")
    check_fn(lib.cuGreenCtxStreamCreate(ctypes.byref(sb), gctx_b, CU_STREAM_NON_BLOCKING, 0), "cuGreenCtxStreamCreate(B)")
    return gctx_a, sa, gctx_b, sb
