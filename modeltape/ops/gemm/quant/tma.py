"""SM121A (Blackwell GB10) CUDA 13.5 CUtensorMap encoding (zero cuda-python / torch dependency)."""

from __future__ import annotations

import ctypes

from modeltape.runtime.cuda_driver import CudaDriver

# Verified CUDA 13.5 CUtensorMap enums (zero cuda-python / torch dependency)
CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0
CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 = 9
CU_TENSOR_MAP_INTERLEAVE_NONE = 0
CU_TENSOR_MAP_SWIZZLE_NONE = 0
CU_TENSOR_MAP_SWIZZLE_32B = 1
CU_TENSOR_MAP_SWIZZLE_64B = 2
CU_TENSOR_MAP_SWIZZLE_128B = 3
CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2
CU_TENSOR_MAP_L2_PROMOTION_L2_256B = 3
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE = 0

_TMAP_BOUND = False


class CUtensorMap(ctypes.Structure):
    _fields_ = [("opaque", ctypes.c_uint64 * 16)]


def _alloc_aligned_tmap() -> CUtensorMap:
    raw = ctypes.create_string_buffer(192)
    addr = ctypes.addressof(raw)
    off = (64 - (addr & 63)) & 63
    tmap = CUtensorMap.from_buffer(raw, off)
    tmap._backing = raw  # type: ignore[attr-defined]
    return tmap


_DUMMY_TMAP = _alloc_aligned_tmap()


def _ensure_tmap_bound(drv: CudaDriver) -> None:
    global _TMAP_BOUND
    if _TMAP_BOUND:
        return
    c = ctypes
    drv.lib.cuTensorMapEncodeTiled.argtypes = [
        c.c_void_p,                 # CUtensorMap*
        c.c_int,                    # dataType
        c.c_uint32,                 # tensorRank
        c.c_void_p,                 # globalAddress
        c.POINTER(c.c_uint64),      # globalDim
        c.POINTER(c.c_uint64),      # globalStrides
        c.POINTER(c.c_uint32),      # boxDim
        c.POINTER(c.c_uint32),      # elementStrides
        c.c_int,                    # interleave
        c.c_int,                    # swizzle
        c.c_int,                    # l2Promotion
        c.c_int,                    # oobFill
    ]
    drv.lib.cuTensorMapEncodeTiled.restype = c.c_int
    _TMAP_BOUND = True


def _encode_tma_tiled(
    drv: CudaDriver,
    dtype: int,
    rank: int,
    ptr: int,
    gdim: ctypes.Array,
    gstr: ctypes.Array,
    bdim: ctypes.Array,
    estr: ctypes.Array,
    swizzle: int,
    err_ctx: str,
) -> CUtensorMap:
    _ensure_tmap_bound(drv)
    tmap = _alloc_aligned_tmap()
    rc = drv.lib.cuTensorMapEncodeTiled(
        ctypes.addressof(tmap),
        dtype,
        rank,
        ctypes.c_void_p(int(ptr)),
        gdim,
        gstr,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        int(swizzle),
        CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    drv._check(rc, err_ctx)
    return tmap


def encode_tma_2d_u8(
    drv: CudaDriver,
    ptr: int,
    rows: int,
    cols_bytes: int,
    box_cols: int,
    box_rows: int,
    swizzle: int,
) -> CUtensorMap:
    """Encode a 64B-aligned 2D CUtensorMap over row-major uint8 (rows, cols_bytes)."""
    gdim = (ctypes.c_uint64 * 2)(int(cols_bytes), int(rows))
    gstr = (ctypes.c_uint64 * 1)(int(cols_bytes))
    bdim = (ctypes.c_uint32 * 2)(int(box_cols), int(box_rows))
    estr = (ctypes.c_uint32 * 2)(1, 1)
    return _encode_tma_tiled(
        drv, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, ptr, gdim, gstr, bdim, estr, swizzle,
        f"cuTensorMapEncodeTiled(rows={rows}, colsB={cols_bytes}, box=({box_cols},{box_rows}))",
    )


def encode_tma_2d_bf16(
    drv: CudaDriver,
    ptr: int,
    rows: int,
    cols_elems: int,
    box_cols_elems: int,
    box_rows: int,
    swizzle: int,
) -> CUtensorMap:
    """Encode a 64B-aligned 2D BFLOAT16 CUtensorMap (supports UTMAREDG.2D.ADD hardware reduce)."""
    gdim = (ctypes.c_uint64 * 2)(int(cols_elems), int(rows))
    gstr = (ctypes.c_uint64 * 1)(int(cols_elems) * 2)
    bdim = (ctypes.c_uint32 * 2)(int(box_cols_elems), int(box_rows))
    estr = (ctypes.c_uint32 * 2)(1, 1)
    return _encode_tma_tiled(
        drv, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, ptr, gdim, gstr, bdim, estr, swizzle,
        f"cuTensorMapEncodeTiled(bf16, rows={rows}, cols={cols_elems}, box=({box_cols_elems},{box_rows}))",
    )


def encode_tma_3d_bf16(
    drv: CudaDriver,
    ptr: int,
    T: int,
    H: int,
    D: int,
    box_d: int,
    box_t: int,
    swizzle: int,
) -> CUtensorMap:
    """Encode a 64B-aligned 3D BFLOAT16 CUtensorMap over contiguous [T, H, D] (D % 8 == 0)."""
    gdim = (ctypes.c_uint64 * 3)(int(D), int(H), int(T))
    gstr = (ctypes.c_uint64 * 2)(int(D) * 2, int(H) * int(D) * 2)
    bdim = (ctypes.c_uint32 * 3)(int(box_d), 1, int(box_t))
    estr = (ctypes.c_uint32 * 3)(1, 1, 1)
    return _encode_tma_tiled(
        drv, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, gdim, gstr, bdim, estr, swizzle,
        f"cuTensorMapEncodeTiled(3d_bf16, T={T}, H={H}, D={D}, box=({box_d},1,{box_t}))",
    )


def encode_tma_3d_u8(
    drv: CudaDriver,
    ptr: int,
    T: int,
    H: int,
    D_bytes: int,
    box_d_bytes: int,
    box_t: int,
    swizzle: int,
) -> CUtensorMap:
    """Encode a 64B-aligned 3D UINT8 CUtensorMap over contiguous [T, H, D_bytes] (D_bytes % 16 == 0)."""
    gdim = (ctypes.c_uint64 * 3)(int(D_bytes), int(H), int(T))
    gstr = (ctypes.c_uint64 * 2)(int(D_bytes), int(H) * int(D_bytes))
    bdim = (ctypes.c_uint32 * 3)(int(box_d_bytes), 1, int(box_t))
    estr = (ctypes.c_uint32 * 3)(1, 1, 1)
    return _encode_tma_tiled(
        drv, CU_TENSOR_MAP_DATA_TYPE_UINT8, 3, ptr, gdim, gstr, bdim, estr, swizzle,
        f"cuTensorMapEncodeTiled(3d_u8, T={T}, H={H}, D_B={D_bytes}, box=({box_d_bytes},1,{box_t}))",
    )
