"""SM121A (Blackwell GB10) persistent warp-specialized BF16 HMMA.16816.F32 GEMM launcher."""

from __future__ import annotations

import ctypes

from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.gemm.l2_plan import _choose_tile_m, _compute_l2_swizzle, _hmma_smem_bytes
from modeltape.ops.gemm.quant import (
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    _DUMMY_TMAP,
    encode_tma_2d_u8,
)
from modeltape.runtime.cuda_driver import c_i32, c_ptr


def launch_gemm_bf16_hmma(
    ctx: ExecContext,
    a_ptr: int,
    b_ptr: int,
    c_ptr_addr: int,
    M: int,
    N: int,
    K: int,
    op_mode: int,
    stream: ctypes.c_void_p,
    *,
    accum_c: bool = False,
    l2_window: tuple[int, int, float] | None = None,
) -> None:
    """Launch persistent warp-spec SM121A BF16 HMMA.16816.F32 (op_mode: 0=NT, 1=NN, 2=TN)."""
    drv = ctx.drv
    if l2_window is None and op_mode in (0, 1):
        l2_window = ctx.active_l2_window
    a_inner_bytes = (M * 2) if (op_mode == 2) else (K * 2)
    b_inner_bytes = (K * 2) if (op_mode == 0) else (N * 2)
    use_tma = (
        (a_inner_bytes % 16 == 0)
        and (b_inner_bytes % 16 == 0)
        and (a_ptr % 16 == 0)
        and (b_ptr % 16 == 0)
    )
    tile_m = _choose_tile_m(M, N) if use_tma else 128
    num_m_tiles = cdiv(M, tile_m)
    num_n_tiles = cdiv(N, 128)
    total_tiles = num_m_tiles * num_n_tiles
    swz_grp, sweep_m = _compute_l2_swizzle(M, N, K, tile_m, 128, 2.0, 2.0)

    mode_str = ("nt", "nn", "tn")[op_mode]
    if use_tma:
        fn_name = f"mt_gemm_{mode_str}_bf16_{tile_m}_tma"
        if op_mode == 2:
            tmap_a = encode_tma_2d_u8(drv, a_ptr, K, M * 2, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B)
        else:
            tmap_a = encode_tma_2d_u8(drv, a_ptr, M, K * 2, 64, tile_m, CU_TENSOR_MAP_SWIZZLE_64B)
        if op_mode == 0:
            tmap_b = encode_tma_2d_u8(drv, b_ptr, N, K * 2, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B)
        else:
            tmap_b = encode_tma_2d_u8(drv, b_ptr, K, N * 2, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B)
    else:
        fn_name = f"mt_gemm_{mode_str}_bf16_128_gen"
        tmap_a = _DUMMY_TMAP
        tmap_b = _DUMMY_TMAP

    fn = ctx.get_csrc_fn("gemm/gemm_bf16.cu", fn_name)
    drv.launch(
        fn,
        (total_tiles, 1, 1),
        (384, 1, 1),
        [
            tmap_a, tmap_b,
            c_ptr(a_ptr), c_ptr(b_ptr), c_ptr(c_ptr_addr),
            c_i32(M), c_i32(N), c_i32(K),
            c_i32(num_m_tiles), c_i32(num_n_tiles), c_i32(total_tiles),
            c_i32(swz_grp), c_i32(sweep_m), c_i32(1 if accum_c else 0),
        ],
        stream,
        smem_bytes=_hmma_smem_bytes(tile_m),
        pdl=True,
        l2_window=l2_window,
    )
