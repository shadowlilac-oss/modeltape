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
    *,
    sA_pair_ptr: int = 0,
    sB_pair_ptr: int = 0,
    skip_a: bool = False,
    skip_b: bool = False,
) -> tuple[int, int]:
    """Launch on-GPU amax + BF16 -> NVFP4 quantization for A & B; return (sA_pair_ptr, sB_pair_ptr)."""
    drv = ctx.drv
    sc_ws = _get_workspace(ctx, stream, "scales", 32)
    if not sA_pair_ptr:
        sA_pair_ptr = sc_ws.ptr
    if not sB_pair_ptr:
        sB_pair_ptr = sc_ws.ptr + 16
    fn_amax = ctx.get_csrc_fn("gemm/amax.cu", "mt_fast_amax_bf16")
    a_numel = (K * M) if (op_mode == 2) else (M * K)
    b_numel = (N * K) if (op_mode == 0) else (K * N)
    if not skip_a:
        drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(a_ptr), c_ptr(sA_pair_ptr), c_i64(a_numel)], stream)
    if not skip_b:
        drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(b_ptr), c_ptr(sB_pair_ptr), c_i64(b_numel)], stream)

    # Quantize A: row-wise for NT/NN, transposed col-wise for TN
    if not skip_a:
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
    if not skip_b:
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
    *,
    skip_a: bool = False,
    skip_b: bool = False,
) -> None:
    """Launch BF16 -> MXFP8 quantization for A & B (dense or 2:4 sparse)."""
    drv = ctx.drv
    if not skip_a:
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

    if not skip_b:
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
    a_ws_prefix: str = "",
    b_ws_prefix: str = "",
    skip_a: bool = False,
    skip_b: bool = False,
    b_override: tuple[int, int, int] | None = None,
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

    a_q_ws = _get_workspace(ctx, stream, f"{a_ws_prefix}aq", M_pad * k_phys_a)
    sfa_ws = _get_workspace(ctx, stream, f"{a_ws_prefix}sfa", num_mt * num_kt * tm * sf_row_b)
    if b_override is not None:
        b_q_ptr, sfb_ptr, sB_ov = b_override
        skip_b = True
    else:
        b_q_ptr = _get_workspace(ctx, stream, f"{b_ws_prefix}bq", N_pad * k_phys_b).ptr
        sfb_ptr = _get_workspace(ctx, stream, f"{b_ws_prefix}sfb", num_nt * num_kt * 128 * sf_row_b).ptr
        sB_ov = 0
    e_ws = _get_workspace(ctx, stream, f"{a_ws_prefix}e", max(64, num_mt * num_kt * tm * 16)) if is_sparse else None
    e_ptr = e_ws.ptr if e_ws is not None else 0

    if not is_mxfp8:
        sA_in = _get_workspace(ctx, stream, f"{a_ws_prefix}sa", 16).ptr if a_ws_prefix else 0
        sB_in = sB_ov if b_override is not None else (_get_workspace(ctx, stream, f"{b_ws_prefix}sb", 16).ptr if b_ws_prefix else 0)
        sA_pair_ptr, sB_pair_ptr = _quantize_nvfp4_operands(
            ctx, is_sparse, a_ptr, b_ptr, a_q_ws.ptr, b_q_ptr, sfa_ws.ptr, sfb_ptr, e_ptr,
            M, N, K, M_pad, N_pad, K_pad, tm, op_mode, use_sr_a, sr_seed, stream,
            sA_pair_ptr=sA_in, sB_pair_ptr=sB_in, skip_a=skip_a, skip_b=skip_b,
        )
    else:
        sA_pair_ptr, sB_pair_ptr = 0, 0
        _quantize_mxfp8_operands(
            ctx, is_sparse, a_ptr, b_ptr, a_q_ws.ptr, b_q_ptr, sfa_ws.ptr, sfb_ptr, e_ptr,
            M, N, K, M_pad, N_pad, K_pad, tm, op_mode, use_sr_a, sr_seed, stream,
            skip_a=skip_a, skip_b=skip_b,
        )

    return a_q_ws.ptr, b_q_ptr, sfa_ws.ptr, sfb_ptr, e_ptr, sA_pair_ptr, sB_pair_ptr, M_pad, N_pad, K_pad


_DUAL_DY_FN_MAP: dict[tuple[int, int], str] = {
    (1, 3): "mt_quant_dual_dy_nvfp4sp_mxfp8sp",
    (0, 0): "mt_quant_dual_dy_nvfp4d_nvfp4d",
    (1, 1): "mt_quant_dual_dy_nvfp4sp_nvfp4sp",
    (2, 2): "mt_quant_dual_dy_mxfp8d_mxfp8d",
    (3, 3): "mt_quant_dual_dy_mxfp8sp_mxfp8sp",
}


def alloc_dual_dy_buffers(
    ctx: ExecContext,
    stream: ctypes.c_void_p | None,
    dx_mode: int,
    dw_mode: int,
    M: int,
    N: int,
    tm_dx: int,
    tm_dw: int,
    prefix: str,
) -> tuple[int, int, int, int, int, int, int, int, int, int, int, int]:
    """Allocate (or reuse) workspaces for dual-output dX & dW operand A buffers for `dy [M, N]`."""
    def _alloc_one(mode: int, rows: int, cols: int, tm: int, tag: str) -> tuple[int, int, int, int, int, int]:
        is_sp = mode in (1, 3)
        is_fp8 = mode in (2, 3)
        tk = (128 if is_fp8 else 256) if is_sp else (64 if is_fp8 else 128)
        rp = cdiv(rows, tm) * tm
        kp = cdiv(cols, tk) * tk
        kpa = kp // (2 if is_fp8 else 4) if is_sp else (kp if is_fp8 else kp // 2)
        sfb = 4 if is_fp8 else 8
        q_ws = _get_workspace(ctx, stream, f"{tag}aq", rp * kpa)
        sf_ws = _get_workspace(ctx, stream, f"{tag}sfa", (rp // tm) * (kp // tk) * tm * sfb)
        e_ptr = _get_workspace(ctx, stream, f"{tag}e", max(64, (rp // tm) * (kp // tk) * tm * 16)).ptr if is_sp else 0
        sp_ptr = _get_workspace(ctx, stream, f"{tag}sa", 16).ptr if not is_fp8 else 0
        return q_ws.ptr, sf_ws.ptr, e_ptr, sp_ptr, rp, kp

    dx_q, dx_sf, dx_e, dx_sp, M_pad_dx, K_pad_dx = _alloc_one(dx_mode, M, N, tm_dx, f"{prefix}dx_")
    dw_q, dw_sf, dw_e, dw_sp, M_pad_dw, K_pad_dw = _alloc_one(dw_mode, N, M, tm_dw, f"{prefix}dw_")
    return dx_q, dx_sf, dx_e, dx_sp, M_pad_dx, K_pad_dx, dw_q, dw_sf, dw_e, dw_sp, M_pad_dw, K_pad_dw


def quantize_dual_dy_bwd(
    ctx: ExecContext,
    dx_mode: int,
    dw_mode: int,
    dy_ptr: int,
    M: int,
    N: int,
    tm_dx: int,
    tm_dw: int,
    seed_dx: int,
    seed_dw: int,
    use_sr: bool,
    stream: ctypes.c_void_p,
    *,
    prefix: str = "dual_",
) -> tuple[int, int, int, int, int, int, int, int, int, int, int, int]:
    """Single-read SMEM-tiled BF16 `dy [M, N]` -> BOTH row-wise dX A and col-wise dW A."""
    drv = ctx.drv
    res = alloc_dual_dy_buffers(ctx, stream, dx_mode, dw_mode, M, N, tm_dx, tm_dw, prefix)
    dx_q, dx_sf, dx_e, dx_sp, M_pad_dx, K_pad_dx, dw_q, dw_sf, dw_e, dw_sp, M_pad_dw, K_pad_dw = res

    fn_amax = ctx.get_csrc_fn("gemm/amax.cu", "mt_fast_amax_bf16")
    if dx_sp:
        drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(dy_ptr), c_ptr(dx_sp), c_i64(M * N)], stream)
    if dw_sp:
        if dx_sp:
            drv.memcpy_d2d_async(dw_sp, dx_sp, 16, stream)
        else:
            drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(dy_ptr), c_ptr(dw_sp), c_i64(M * N)], stream)

    gx = cdiv(max(K_pad_dx, M_pad_dw), 128)
    gy = cdiv(max(M_pad_dx, K_pad_dw), 128)
    fn_dual = ctx.get_csrc_fn("gemm/quant_dual_bwd.cu", _DUAL_DY_FN_MAP[(dx_mode, dw_mode)])
    drv.launch(
        fn_dual,
        (gx, gy, 1),
        (256, 1, 1),
        [
            c_ptr(dy_ptr),
            c_ptr(dx_q), c_ptr(dx_sf), c_ptr(dx_e), c_ptr(dx_sp),
            c_ptr(dw_q), c_ptr(dw_sf), c_ptr(dw_e), c_ptr(dw_sp),
            c_i32(M), c_i32(N),
            c_i32(M_pad_dx), c_i32(K_pad_dx), c_i32(tm_dx),
            c_i32(M_pad_dw), c_i32(K_pad_dw), c_i32(tm_dw),
            c_i32(seed_dx), c_i32(seed_dw), c_i32(1 if use_sr else 0),
        ],
        stream,
    )
    return res


def prepare_gemm_qcache_workspaces(
    ctx: ExecContext,
    stream: ctypes.c_void_p | None,
    *,
    fwd_x_qcache: tuple[str, int] | None,
    dw_x_qcache: tuple[str, int] | None,
    dy_dual_slot: int | None,
    is_adaptive_fwd: bool,
    fwd_mode: int,
    dx_mode: int,
    dw_mode: int,
    M: int,
    N: int,
    K: int,
    tm_fwd: int,
    tm_dx: int,
    tm_dw: int,
) -> None:
    """Pre-allocate grow-once shared quant cache & dual-dy workspaces before CUDA Graph capture."""
    if fwd_x_qcache is not None:
        pfx = f"qcf{fwd_x_qcache[1]}_"
        if is_adaptive_fwd:
            mp, kp = cdiv(M, tm_fwd) * tm_fwd, cdiv(K, 256) * 256
            num_mk = (mp // tm_fwd) * (kp // 256)
            _get_workspace(ctx, stream, f"{pfx}aq", mp * (kp // 4))
            _get_workspace(ctx, stream, f"{pfx}aq2", mp * (kp // 4))
            _get_workspace(ctx, stream, f"{pfx}sfa", num_mk * tm_fwd * 8)
            _get_workspace(ctx, stream, f"{pfx}sfa2", num_mk * tm_fwd * 8)
            _get_workspace(ctx, stream, f"{pfx}e", num_mk * tm_fwd * 16)
            _get_workspace(ctx, stream, f"{pfx}p2sc", num_mk * 4)
            _get_workspace(ctx, stream, f"{pfx}sa", 16)
        elif fwd_mode >= 0:
            is_sp, is_fp8 = fwd_mode in (1, 3), fwd_mode in (2, 3)
            tk = (128 if is_fp8 else 256) if is_sp else (64 if is_fp8 else 128)
            mp, kp = cdiv(M, tm_fwd) * tm_fwd, cdiv(K, tk) * tk
            kpa = kp // (2 if is_fp8 else 4) if is_sp else (kp if is_fp8 else kp // 2)
            _get_workspace(ctx, stream, f"{pfx}aq", mp * kpa)
            _get_workspace(ctx, stream, f"{pfx}sfa", (mp // tm_fwd) * (kp // tk) * tm_fwd * (4 if is_fp8 else 8))
            if is_sp:
                _get_workspace(ctx, stream, f"{pfx}e", max(64, (mp // tm_fwd) * (kp // tk) * tm_fwd * 16))
            if not is_fp8:
                _get_workspace(ctx, stream, f"{pfx}sa", 16)

    if dw_x_qcache is not None and dw_mode >= 0:
        pfx = f"qcb{dw_x_qcache[1]}_"
        is_sp, is_fp8 = dw_mode in (1, 3), dw_mode in (2, 3)
        tk = (128 if is_fp8 else 256) if is_sp else (64 if is_fp8 else 128)
        np_, kp = cdiv(K, 128) * 128, cdiv(M, tk) * tk
        kpb = kp if is_fp8 else (kp // 2)
        _get_workspace(ctx, stream, f"{pfx}bq", np_ * kpb)
        _get_workspace(ctx, stream, f"{pfx}sfb", (np_ // 128) * (kp // tk) * 128 * (4 if is_fp8 else 8))
        if not is_fp8:
            _get_workspace(ctx, stream, f"{pfx}sb", 16)

    if dx_mode >= 0 and dw_mode >= 0 and (dx_mode, dw_mode) in _DUAL_DY_FN_MAP:
        pfx = f"dyq{dy_dual_slot}_" if dy_dual_slot is not None else "dual_"
        alloc_dual_dy_buffers(ctx, stream, dx_mode, dw_mode, M, N, tm_dx, tm_dw, pfx)
