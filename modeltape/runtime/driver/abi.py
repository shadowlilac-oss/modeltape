"""CUDA Driver API ctypes constants, C ABI structures, function signature binding, and scalar arg helpers."""

from __future__ import annotations

import ctypes

CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES = 1
CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES = 8
CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 9
CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE = 108
CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE = 109
CU_LIMIT_PERSISTING_L2_CACHE_SIZE = 6
CU_STREAM_NON_BLOCKING = 1
CU_EVENT_DISABLE_TIMING = 2
CU_STREAM_CAPTURE_MODE_THREAD_LOCAL = 1

# CUDA 13.5 cuLaunchKernelEx attribute IDs & access properties (ABI-verified on sm_121a)
CU_LAUNCH_ATTRIBUTE_ACCESS_POLICY_WINDOW = 1
CU_LAUNCH_ATTRIBUTE_CLUSTER_DIMENSION = 4
CU_LAUNCH_ATTRIBUTE_PROGRAMMATIC_STREAM_SERIALIZATION = 6
CU_LAUNCH_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT = 14
CU_ACCESS_PROPERTY_NORMAL = 0
CU_ACCESS_PROPERTY_STREAMING = 1
CU_ACCESS_PROPERTY_PERSISTING = 2

# CUDA 13.5 Green Contexts / Resource API constants
CU_DEV_RESOURCE_TYPE_SM = 1
CU_GREEN_CTX_DEFAULT_STREAM = 1


class CUaccessPolicyWindow(ctypes.Structure):
    _fields_ = [
        ("base_ptr", ctypes.c_void_p),
        ("num_bytes", ctypes.c_size_t),
        ("hitRatio", ctypes.c_float),
        ("hitProp", ctypes.c_int),
        ("missProp", ctypes.c_int),
        ("_pad", ctypes.c_uint32),
    ]


class CUclusterDim(ctypes.Structure):
    _fields_ = [
        ("x", ctypes.c_uint),
        ("y", ctypes.c_uint),
        ("z", ctypes.c_uint),
    ]


class CUlaunchAttributeValue(ctypes.Union):
    _fields_ = [
        ("pad", ctypes.c_char * 64),
        ("accessPolicyWindow", CUaccessPolicyWindow),
        ("clusterDim", CUclusterDim),
        ("programmaticStreamSerializationAllowed", ctypes.c_int),
        ("sharedMemCarveout", ctypes.c_uint),
    ]


class CUlaunchAttribute(ctypes.Structure):
    _fields_ = [
        ("id", ctypes.c_int),
        ("_pad", ctypes.c_uint32),
        ("value", CUlaunchAttributeValue),
    ]


class CUlaunchConfig(ctypes.Structure):
    _fields_ = [
        ("gridDimX", ctypes.c_uint),
        ("gridDimY", ctypes.c_uint),
        ("gridDimZ", ctypes.c_uint),
        ("blockDimX", ctypes.c_uint),
        ("blockDimY", ctypes.c_uint),
        ("blockDimZ", ctypes.c_uint),
        ("sharedMemBytes", ctypes.c_uint),
        ("_pad0", ctypes.c_uint),
        ("hStream", ctypes.c_void_p),
        ("attrs", ctypes.POINTER(CUlaunchAttribute)),
        ("numAttrs", ctypes.c_uint),
        ("_pad1", ctypes.c_uint),
    ]


class CUdevSmResource(ctypes.Structure):
    _fields_ = [
        ("smCount", ctypes.c_uint),
        ("minSmPartitionSize", ctypes.c_uint),
        ("smCoscheduledAlignment", ctypes.c_uint),
        ("flags", ctypes.c_uint),
        ("_reserved", ctypes.c_uint),
    ]


class CUdevResource(ctypes.Structure):
    # CRITICAL CUDA 13.5 C ABI: 92-byte _internal_padding between type and sm union (sizeof == 144).
    _fields_ = [
        ("type", ctypes.c_int),
        ("_internal_padding", ctypes.c_ubyte * 92),
        ("sm", CUdevSmResource),
        ("_tail_pad", ctypes.c_ubyte * 28),
    ]


class CudaDriverError(RuntimeError):
    pass


def bind_driver_signatures(lib: ctypes.CDLL) -> None:
    """Bind ctypes argtypes for all CUDA Driver API symbols used by ModelTape."""
    c = ctypes
    L = lib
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
    L.cuFuncGetAttribute.argtypes = [c.POINTER(c.c_int), c.c_int, c.c_void_p]
    L.cuFuncSetAttribute.argtypes = [c.c_void_p, c.c_int, c.c_int]
    L.cuCtxSetLimit.argtypes = [c.c_int, c.c_size_t]
    L.cuLaunchKernel.argtypes = [
        c.c_void_p,
        c.c_uint, c.c_uint, c.c_uint,
        c.c_uint, c.c_uint, c.c_uint,
        c.c_uint, c.c_void_p,
        c.POINTER(c.c_void_p), c.c_void_p,
    ]
    if hasattr(L, "cuLaunchKernelEx"):
        L.cuLaunchKernelEx.argtypes = [
            c.POINTER(CUlaunchConfig),
            c.c_void_p,
            c.POINTER(c.c_void_p),
            c.c_void_p,
        ]
    if hasattr(L, "cuGreenCtxCreate"):
        L.cuDeviceGetDevResource.argtypes = [c.c_int, c.POINTER(CUdevResource), c.c_int]
        L.cuDevSmResourceSplitByCount.argtypes = [
            c.POINTER(CUdevResource), c.POINTER(c.c_uint),
            c.POINTER(CUdevResource), c.POINTER(CUdevResource),
            c.c_uint, c.c_uint,
        ]
        L.cuDevResourceGenerateDesc.argtypes = [c.POINTER(c.c_void_p), c.POINTER(CUdevResource), c.c_uint]
        L.cuGreenCtxCreate.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_int, c.c_uint]
        L.cuGreenCtxStreamCreate.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_uint, c.c_int]
        L.cuGreenCtxDestroy.argtypes = [c.c_void_p]

    L.cuStreamBeginCapture_v2.argtypes = [c.c_void_p, c.c_int]
    L.cuStreamEndCapture.argtypes = [c.c_void_p, c.POINTER(c.c_void_p)]
    L.cuGraphInstantiateWithFlags.argtypes = [c.POINTER(c.c_void_p), c.c_void_p, c.c_uint64]
    L.cuGraphLaunch.argtypes = [c.c_void_p, c.c_void_p]
    L.cuGraphExecDestroy.argtypes = [c.c_void_p]
    L.cuGraphDestroy.argtypes = [c.c_void_p]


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
