"""Thin tile-pack & flat-quantization launchers for Flex-Attention (NVFP4 / MXFP8)."""

from __future__ import annotations

import ctypes

from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import CU_ATTN_PACK_D128, CU_ATTN_PACK_MXFP8, CU_ATTN_PACK_WIDE


def launch_pack_nvfp4(
    ctx: ExecContext, name: str, src: GpuTensor,
    row_fp4: GpuTensor | None, sf_row: GpuTensor | None,
    row_fp8: GpuTensor | None, sf_fp8: GpuTensor | None,
    tr_fp4: GpuTensor | None, sf_tr: GpuTensor | None,
    T: int, H: int, D_in: int, tile_r: int, d_pad: int, has_trans: bool, stream: ctypes.c_void_p,
    *,
    o_in: GpuTensor | None = None,
    lse: GpuTensor | None = None,
    sink: GpuTensor | None = None,
    delta: GpuTensor | None = None,
    dsink_f32: GpuTensor | None = None,
    do_scale: GpuTensor | None = None,
) -> None:
    cu = CU_ATTN_PACK_D128 if d_pad <= 128 else CU_ATTN_PACK_WIDE
    fn = ctx.get_csrc_fn(cu, name)
    smem = (tile_r * (d_pad + 8) * 2) if has_trans else 0
    nthr = 192 if d_pad == 192 else 256
    ctx.drv.launch(
        fn, (H, cdiv(T, tile_r), 1), (nthr, 1, 1),
        [
            c_ptr(src.ptr),
            c_ptr(row_fp4.ptr if row_fp4 is not None else 0),
            c_ptr(sf_row.ptr if sf_row is not None else 0),
            c_ptr(row_fp8.ptr if row_fp8 is not None else 0),
            c_ptr(sf_fp8.ptr if sf_fp8 is not None else 0),
            c_ptr(tr_fp4.ptr if tr_fp4 is not None else 0),
            c_ptr(sf_tr.ptr if sf_tr is not None else 0),
            c_ptr(o_in.ptr if o_in is not None else 0),
            c_ptr(lse.ptr if lse is not None else 0),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(delta.ptr if delta is not None else 0),
            c_ptr(dsink_f32.ptr if dsink_f32 is not None else 0),
            c_ptr(do_scale.ptr if do_scale is not None else 0),
            c_i32(T), c_i32(H), c_i32(D_in),
        ],
        stream, smem_bytes=smem,
    )


def launch_pack_mxfp8(
    ctx: ExecContext, name: str, src: GpuTensor,
    row_fp8: GpuTensor | None, sf_row: GpuTensor | None,
    tr_fp8: GpuTensor | None, sf_tr: GpuTensor | None,
    T: int, H: int, D_in: int, stream: ctypes.c_void_p,
) -> None:
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_MXFP8, name)
    ctx.drv.launch(
        fn, (cdiv(T, 64), H, 1), (256, 1, 1),
        [
            c_ptr(src.ptr),
            c_ptr(row_fp8.ptr if row_fp8 is not None else 0),
            c_ptr(sf_row.ptr if sf_row is not None else 0),
            c_ptr(tr_fp8.ptr if tr_fp8 is not None else 0),
            c_ptr(sf_tr.ptr if sf_tr is not None else 0),
            c_i32(T), c_i32(H), c_i32(D_in),
        ],
        stream,
    )


def launch_flat_quant_nvfp4(
    ctx: ExecContext, name: str, src: GpuTensor,
    fp4: GpuTensor, sf4: GpuTensor, fp8: GpuTensor | None, sf8: GpuTensor | None,
    n_rows: int, D_in: int, d_pad: int, stream: ctypes.c_void_p,
) -> None:
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_D128, name)
    tot_blks = n_rows * (d_pad // 16)
    ctx.drv.launch(
        fn, (cdiv(tot_blks, 256), 1, 1), (256, 1, 1),
        [
            c_ptr(src.ptr), c_ptr(fp4.ptr), c_ptr(sf4.ptr),
            c_ptr(fp8.ptr if fp8 is not None else 0),
            c_ptr(sf8.ptr if sf8 is not None else 0),
            c_i32(n_rows), c_i32(D_in),
        ],
        stream,
    )
