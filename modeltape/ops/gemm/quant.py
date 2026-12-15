"""SM121A (Blackwell GB10) TMA descriptor encoding, workspace management & online NVFP4/MXFP8 quantization."""

from __future__ import annotations

import ctypes

from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import CudaDriver, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

# Verified CUDA 13.5 CUtensorMap enums (zero cuda-python / torch dependency)
CU_TENSOR_MAP_DATA_TYPE_UINT8 = 0
CU_TENSOR_MAP_INTERLEAVE_NONE = 0
CU_TENSOR_MAP_SWIZZLE_NONE = 0
CU_TENSOR_MAP_SWIZZLE_32B = 1
CU_TENSOR_MAP_SWIZZLE_64B = 2
CU_TENSOR_MAP_SWIZZLE_128B = 3
CU_TENSOR_MAP_L2_PROMOTION_L2_128B = 2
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
    _ensure_tmap_bound(drv)
    tmap = _alloc_aligned_tmap()
    gdim = (ctypes.c_uint64 * 2)(int(cols_bytes), int(rows))
    gstr = (ctypes.c_uint64 * 1)(int(cols_bytes))
    bdim = (ctypes.c_uint32 * 2)(int(box_cols), int(box_rows))
    estr = (ctypes.c_uint32 * 2)(1, 1)
    rc = drv.lib.cuTensorMapEncodeTiled(
        ctypes.addressof(tmap),
        CU_TENSOR_MAP_DATA_TYPE_UINT8,
        2,
        ctypes.c_void_p(int(ptr)),
        gdim,
        gstr,
        bdim,
        estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE,
        int(swizzle),
        CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE,
    )
    drv._check(rc, f"cuTensorMapEncodeTiled(rows={rows}, colsB={cols_bytes}, box=({box_cols},{box_rows}))")
    return tmap


def _get_workspace(ctx: ExecContext, stream: ctypes.c_void_p | None, tag: str, nbytes: int) -> GpuTensor:
    """Shared stream-scoped grow-once workspace (0 allocs & 0 syncs during CUDA Graph capture/replay)."""
    s_id = (int(stream.value) & 0xFFFF) if (stream is not None and getattr(stream, "value", None)) else 0
    key = (-10000 - s_id, tag)
    need = max(64, ((nbytes + 255) // 256) * 256)
    cur = ctx.scratch.get(key)
    if cur is not None and cur.nbytes >= need:
        return cur
    if cur is not None:
        cur.free()
    t = GpuTensor.alloc((need,), "u8", name=f"gemm_ws_{tag}", zero=False)
    ctx.scratch[key] = t
    return t


def _quantize_nvfp4_operands(
    ctx: ExecContext,
    is_sparse: bool,
    a_ptr: int,
    b_ptr: int,
    a_q_ptr: int,
    b_q_ptr: int,
    sfa_ptr: int,
    sfb_ptr: int,
    e_ptr: int,
    M: int,
    N: int,
    K: int,
    M_pad: int,
    N_pad: int,
    K_pad: int,
    tm: int,
    op_mode: int,
    use_sr_a: bool,
    sr_seed: int,
    stream: ctypes.c_void_p,
) -> tuple[int, int]:
    """Launch on-GPU amax + BF16 -> NVFP4 quantization for A & B; return (sA_pair_ptr, sB_pair_ptr)."""
    drv = ctx.drv
    sc_ws = _get_workspace(ctx, stream, "scales", 32)
    sA_pair_ptr = sc_ws.ptr
    sB_pair_ptr = sc_ws.ptr + 16
    fn_amax = ctx.get_csrc_fn("gemm/amax.cu", "mt_fast_amax_bf16")
    a_numel = (K * M) if (op_mode == 2) else (M * K)
    b_numel = (N * K) if (op_mode == 0) else (K * N)
    drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(a_ptr), c_ptr(sA_pair_ptr), c_i64(a_numel)], stream)
    drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(b_ptr), c_ptr(sB_pair_ptr), c_i64(b_numel)], stream)

    # Quantize A: row-wise for NT/NN, transposed col-wise for TN
    if op_mode == 2:
        fn_qa = ctx.get_csrc_fn("gemm/quant_nvfp4.cu", "mt_quant_nvfp4_col_sp48" if is_sparse else "mt_quant_nvfp4_col_d16")
        args_a = [c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sfa_ptr)]
        if is_sparse:
            args_a.append(c_ptr(e_ptr))
        args_a.extend([
            c_ptr(sA_pair_ptr), c_i32(K), c_i32(M), c_i32(K_pad), c_i32(M_pad),
            c_i32(tm), c_i32(sr_seed), c_i32(1 if use_sr_a else 0),
        ])
        drv.launch(fn_qa, (M_pad // 128, K_pad // 128, 1), (256, 1, 1), args_a, stream)
    else:
        fn_qa = ctx.get_csrc_fn("gemm/quant_nvfp4.cu", "mt_quant_nvfp4_row_sp48" if is_sparse else "mt_quant_nvfp4_row_d16")
        args_a = [c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sfa_ptr)]
        if is_sparse:
            args_a.append(c_ptr(e_ptr))
        args_a.extend([
            c_ptr(sA_pair_ptr), c_i32(M), c_i32(K), c_i32(M_pad), c_i32(K_pad),
            c_i32(tm), c_i32(sr_seed), c_i32(1 if use_sr_a else 0),
        ])
        drv.launch(fn_qa, (cdiv(M_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1), args_a, stream)

    # Quantize B: row-wise for NT, transposed col-wise for NN/TN
    if op_mode == 0:
        fn_qb = ctx.get_csrc_fn("gemm/quant_nvfp4.cu", "mt_quant_nvfp4_row_d32" if is_sparse else "mt_quant_nvfp4_row_d16")
        drv.launch(
            fn_qb, (cdiv(N_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
            [
                c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sfb_ptr), c_ptr(sB_pair_ptr),
                c_i32(N), c_i32(K), c_i32(N_pad), c_i32(K_pad), c_i32(128), c_i32(0), c_i32(0),
            ],
            stream,
        )
    else:
        fn_qb = ctx.get_csrc_fn("gemm/quant_nvfp4.cu", "mt_quant_nvfp4_col_d32" if is_sparse else "mt_quant_nvfp4_col_d16")
        drv.launch(
            fn_qb, (N_pad // 128, K_pad // 128, 1), (256, 1, 1),
            [
                c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sfb_ptr), c_ptr(sB_pair_ptr),
                c_i32(K), c_i32(N), c_i32(K_pad), c_i32(N_pad), c_i32(128), c_i32(0), c_i32(0),
            ],
            stream,
        )
    return sA_pair_ptr, sB_pair_ptr


def _quantize_mxfp8_operands(
    ctx: ExecContext,
    is_sparse: bool,
    a_ptr: int,
    b_ptr: int,
    a_q_ptr: int,
    b_q_ptr: int,
    sfa_ptr: int,
    sfb_ptr: int,
    e_ptr: int,
    M: int,
    N: int,
    K: int,
    M_pad: int,
    N_pad: int,
    K_pad: int,
    tm: int,
    op_mode: int,
    use_sr_a: bool,
    sr_seed: int,
    stream: ctypes.c_void_p,
) -> None:
    """Launch BF16 -> MXFP8 quantization for A & B (dense or 2:4 sparse)."""
    drv = ctx.drv
    if op_mode == 2:
        fn_qa = ctx.get_csrc_fn("gemm/quant_mxfp8.cu", "mt_quant_mxfp8_col_sp24" if is_sparse else "mt_quant_mxfp8_col_d32")
        args_a = [c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sfa_ptr)]
        if is_sparse:
            args_a.append(c_ptr(e_ptr))
        args_a.extend([
            c_i32(K), c_i32(M), c_i32(K_pad), c_i32(M_pad),
            c_i32(tm), c_i32(sr_seed), c_i32(1 if use_sr_a else 0),
        ])
        r_tile_a = 128 if is_sparse else 64
        drv.launch(fn_qa, (M_pad // 128, K_pad // r_tile_a, 1), (256, 1, 1), args_a, stream)
    else:
        fn_qa = ctx.get_csrc_fn("gemm/quant_mxfp8.cu", "mt_quant_mxfp8_row_sp24" if is_sparse else "mt_quant_mxfp8_row_d32")
        args_a = [c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sfa_ptr)]
        if is_sparse:
            args_a.append(c_ptr(e_ptr))
        args_a.extend([
            c_i32(M), c_i32(K), c_i32(M_pad), c_i32(K_pad),
            c_i32(tm), c_i32(sr_seed), c_i32(1 if use_sr_a else 0),
        ])
        drv.launch(fn_qa, (cdiv(M_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1), args_a, stream)

    if op_mode == 0:
        fn_qb = ctx.get_csrc_fn("gemm/quant_mxfp8.cu", "mt_quant_mxfp8_row_d64" if is_sparse else "mt_quant_mxfp8_row_d32")
        drv.launch(
            fn_qb, (cdiv(N_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
            [
                c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sfb_ptr),
                c_i32(N), c_i32(K), c_i32(N_pad), c_i32(K_pad), c_i32(128), c_i32(0), c_i32(0),
            ],
            stream,
        )
    else:
        fn_qb = ctx.get_csrc_fn("gemm/quant_mxfp8.cu", "mt_quant_mxfp8_col_d64" if is_sparse else "mt_quant_mxfp8_col_d32")
        r_tile_b = 128 if is_sparse else 64
        drv.launch(
            fn_qb, (N_pad // 128, K_pad // r_tile_b, 1), (256, 1, 1),
            [
                c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sfb_ptr),
                c_i32(K), c_i32(N), c_i32(K_pad), c_i32(N_pad), c_i32(128), c_i32(0), c_i32(0),
            ],
            stream,
        )


def quantize_online_operands(
    ctx: ExecContext,
    mode: int,
    a_ptr: int,
    b_ptr: int,
    M: int,
    N: int,
    K: int,
    tm: int,
    op_mode: int,
    stream: ctypes.c_void_p,
    *,
    use_sr_a: bool = False,
    sr_seed: int = 12345,
) -> tuple[int, int, int, int, int, int, int, int, int, int]:
    """Allocate grow-once workspaces and quantize BF16 (A, B) into NVFP4/MXFP8 operands."""
    is_sparse = mode in (1, 3)
    is_mxfp8 = mode in (2, 3)
    tile_k = (128 if is_mxfp8 else 256) if is_sparse else (64 if is_mxfp8 else 128)

    M_pad = cdiv(M, tm) * tm
    N_pad = cdiv(N, 128) * 128
    K_pad = cdiv(K, tile_k) * tile_k
    num_mt = M_pad // tm
    num_nt = N_pad // 128
    num_kt = K_pad // tile_k

    k_phys_a = K_pad // (2 if is_mxfp8 else 4) if is_sparse else (K_pad if is_mxfp8 else K_pad // 2)
    k_phys_b = K_pad if is_mxfp8 else (K_pad // 2)
    sf_row_b = 4 if is_mxfp8 else 8

    a_q_ws = _get_workspace(ctx, stream, "aq", M_pad * k_phys_a)
    b_q_ws = _get_workspace(ctx, stream, "bq", N_pad * k_phys_b)
    sfa_ws = _get_workspace(ctx, stream, "sfa", num_mt * num_kt * tm * sf_row_b)
    sfb_ws = _get_workspace(ctx, stream, "sfb", num_nt * num_kt * 128 * sf_row_b)
    e_ws = _get_workspace(ctx, stream, "e", max(64, num_mt * num_kt * tm * 16)) if is_sparse else None
    e_ptr = e_ws.ptr if e_ws is not None else 0

    if not is_mxfp8:
        sA_pair_ptr, sB_pair_ptr = _quantize_nvfp4_operands(
            ctx, is_sparse, a_ptr, b_ptr, a_q_ws.ptr, b_q_ws.ptr, sfa_ws.ptr, sfb_ws.ptr, e_ptr,
            M, N, K, M_pad, N_pad, K_pad, tm, op_mode, use_sr_a, sr_seed, stream,
        )
    else:
        sA_pair_ptr, sB_pair_ptr = 0, 0
        _quantize_mxfp8_operands(
            ctx, is_sparse, a_ptr, b_ptr, a_q_ws.ptr, b_q_ws.ptr, sfa_ws.ptr, sfb_ws.ptr, e_ptr,
            M, N, K, M_pad, N_pad, K_pad, tm, op_mode, use_sr_a, sr_seed, stream,
        )

    return a_q_ws.ptr, b_q_ws.ptr, sfa_ws.ptr, sfb_ws.ptr, e_ptr, sA_pair_ptr, sB_pair_ptr, M_pad, N_pad, K_pad
