"""Thin tile-pack & flat-quantization launchers for Flex-Attention (NVFP4 / MXFP8)."""

from __future__ import annotations

import ctypes

from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    CU_ATTN_META,
    CU_ATTN_PACK_D128,
    CU_ATTN_PACK_D256,
    CU_ATTN_PACK_D512,
    CU_ATTN_PACK_MLA192,
    CU_ATTN_PACK_MXFP8,
)


def launch_do_scale_bf16(
    ctx: ExecContext, dy: GpuTensor, do_scale: GpuTensor, numel: int, stream: ctypes.c_void_p,
) -> None:
    """Exact multi-CTA BF16 per-tensor amax -> {G = 6/amax, 1/G} (CUDA-Graph safe, zero subsampling)."""
    drv = ctx.drv
    drv.memset_async(do_scale.ptr, 0, 4, stream)
    n8 = cdiv(numel, 8)
    grid_x = min(max(1, cdiv(n8, 256)), 96)
    fn_red = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_do_scale_bf16_reduce")
    drv.launch(fn_red, (grid_x, 1, 1), (256, 1, 1), [c_ptr(dy.ptr), c_ptr(do_scale.ptr), c_i64(numel)], stream)
    fn_fin = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_do_scale_bf16_finalize")
    drv.launch(fn_fin, (1, 1, 1), (1, 1, 1), [c_ptr(do_scale.ptr)], stream)


def _mxfp8_stride_d32(d_pad: int) -> int:
    if d_pad <= 64:
        return 2
    if d_pad <= 128:
        return 4
    if d_pad <= 256:
        return 8
    return 16


def launch_pack_kv_mxfp8_2d(
    ctx: ExecContext,
    k_src: GpuTensor | None, k_fp8: GpuTensor | None, k_sf: GpuTensor | None,
    v_src: GpuTensor, v_fp8: GpuTensor, v_sf: GpuTensor,
    T: int, H_k: int, D_k: int, dk_pad: int, sfk_str: int,
    D_v: int, dv_pad: int, sfv_str: int,
    stream: ctypes.c_void_p,
    *,
    v_only: bool = False,
) -> None:
    kname = "mt_attn_pack_v_mxfp8_2d" if v_only else "mt_attn_pack_kv_mxfp8_2d"
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_MXFP8, kname)
    stride_d32 = _mxfp8_stride_d32(dv_pad if v_only else max(dk_pad, dv_pad))
    ctx.drv.launch(
        fn, (cdiv(T, 32), H_k, 1 if v_only else 2), (stride_d32 * 32, 1, 1),
        [
            c_ptr(k_src.ptr if k_src is not None else 0),
            c_ptr(k_fp8.ptr if k_fp8 is not None else 0),
            c_ptr(k_sf.ptr if k_sf is not None else 0),
            c_ptr(v_src.ptr), c_ptr(v_fp8.ptr), c_ptr(v_sf.ptr),
            c_i32(T), c_i32(H_k), c_i32(D_k), c_i32(dk_pad), c_i32(sfk_str),
            c_i32(D_v), c_i32(dv_pad), c_i32(sfv_str),
        ],
        stream, smem_bytes=0, pdl=True, carveout=0,
    )


def launch_pack_do_delta_dsink_mxfp8(
    ctx: ExecContext,
    dy: GpuTensor, o_fwd: GpuTensor, lse: GpuTensor, sink: GpuTensor | None,
    do_fp8: GpuTensor, sfdo: GpuTensor, delta: GpuTensor, ld_ht: GpuTensor,
    dsink_f32: GpuTensor | None,
    T: int, t_pad: int, H_q: int, D_v: int, dv_pad: int, sfv_str: int,
    stream: ctypes.c_void_p,
) -> None:
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_MXFP8, "mt_attn_pack_do_delta_dsink_mxfp8")
    stride_d32 = _mxfp8_stride_d32(dv_pad)
    ctx.drv.launch(
        fn, (H_q, cdiv(T, 32), 1), (stride_d32 * 32, 1, 1),
        [
            c_ptr(dy.ptr), c_ptr(o_fwd.ptr), c_ptr(lse.ptr),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(do_fp8.ptr), c_ptr(sfdo.ptr),
            c_ptr(delta.ptr), c_ptr(ld_ht.ptr),
            c_ptr(dsink_f32.ptr if dsink_f32 is not None else 0),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(D_v), c_i32(dv_pad), c_i32(sfv_str),
        ],
        stream, smem_bytes=0, pdl=True, carveout=0,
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
        stream, pdl=True,
    )


def launch_pack_qkv_nvfp4_fast(
    ctx: ExecContext, name: str,
    q: GpuTensor | None, k: GpuTensor | None, v: GpuTensor,
    q4: GpuTensor | None, sfq: GpuTensor | None, qt4: GpuTensor | None, sfqt: GpuTensor | None,
    k4: GpuTensor | None, sfk: GpuTensor | None, kt4: GpuTensor | None, sfkt: GpuTensor | None,
    v4: GpuTensor | None, sfv: GpuTensor | None, vt4: GpuTensor, sfvt: GpuTensor,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int, d_pad: int, v_only: bool,
    stream: ctypes.c_void_p,
) -> None:
    """Fused high-BW SM121A QKV (or V-only) BF16 -> NVFP4 packer for d64/d96/d128 with PDL."""
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_D128, name)
    n_tiles = cdiv(T, 128)
    grid_y = H_k if v_only else (H_q + 2 * H_k)
    smem = 128 * d_pad * 2
    ctx.drv.launch(
        fn, (grid_y, n_tiles, 1), (256, 1, 1),
        [
            c_ptr(q.ptr if q is not None else 0),
            c_ptr(k.ptr if k is not None else 0),
            c_ptr(v.ptr),
            c_ptr(q4.ptr if q4 is not None else 0),
            c_ptr(sfq.ptr if sfq is not None else 0),
            c_ptr(qt4.ptr if qt4 is not None else 0),
            c_ptr(sfqt.ptr if sfqt is not None else 0),
            c_ptr(k4.ptr if k4 is not None else 0),
            c_ptr(sfk.ptr if sfk is not None else 0),
            c_ptr(kt4.ptr if kt4 is not None else 0),
            c_ptr(sfkt.ptr if sfkt is not None else 0),
            c_ptr(v4.ptr if v4 is not None else 0),
            c_ptr(sfv.ptr if sfv is not None else 0),
            c_ptr(vt4.ptr), c_ptr(sfvt.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
        ],
        stream, smem_bytes=smem, pdl=True, carveout=100,
    )


def launch_pack_do_nvfp4_fast(
    ctx: ExecContext, name: str,
    dy: GpuTensor, o_fwd: GpuTensor, lse: GpuTensor, sink: GpuTensor | None,
    do4: GpuTensor, sfdo: GpuTensor, dot4: GpuTensor, sfdot: GpuTensor,
    ld_ht: GpuTensor, dsink_f32: GpuTensor | None, do_exp_tile: GpuTensor,
    T: int, t_pad: int, H_q: int, D_v: int, d_pad: int,
    stream: ctypes.c_void_p,
    *,
    mla_cu: bool = False,
) -> None:
    """Fused high-BW SM121A dO + per-tile UE8M0 + LD_ht + dSink packer with PDL."""
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_MLA192 if mla_cu else CU_ATTN_PACK_D128, name)
    n_tiles = cdiv(T, 128)
    smem = 128 * d_pad * 2
    ctx.drv.launch(
        fn, (H_q, n_tiles, 1), (256, 1, 1),
        [
            c_ptr(dy.ptr), c_ptr(o_fwd.ptr), c_ptr(lse.ptr),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(do4.ptr), c_ptr(sfdo.ptr), c_ptr(dot4.ptr), c_ptr(sfdot.ptr),
            c_ptr(ld_ht.ptr),
            c_ptr(dsink_f32.ptr if dsink_f32 is not None else 0),
            c_ptr(do_exp_tile.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(D_v),
        ],
        stream, smem_bytes=smem, pdl=True, carveout=100,
    )


def launch_pack_qkv_nvfp4_d256_fast(
    ctx: ExecContext, name: str,
    q: GpuTensor | None, k: GpuTensor | None, v: GpuTensor,
    q4: GpuTensor | None, sfq: GpuTensor | None, qt4: GpuTensor | None, sfqt: GpuTensor | None,
    k4: GpuTensor | None, sfk: GpuTensor | None, kt4: GpuTensor | None, sfkt: GpuTensor | None,
    v4: GpuTensor | None, sfv: GpuTensor | None, vt4: GpuTensor, sfvt: GpuTensor,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    stream: ctypes.c_void_p,
    *,
    v_only: bool = False,
    dv_pad: int = 256,
) -> None:
    """Fused high-BW SM121A D<=256 & Asym 256/128 QKV (or V-only) BF16 -> NVFP4 packer (TILE_R=64) with PDL."""
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_D256, name)
    n_tiles = cdiv(T, 64)
    grid_y = H_k if v_only else (H_q + 2 * H_k)
    smem = 64 * (dv_pad if v_only else 256) * 2
    ctx.drv.launch(
        fn, (grid_y, n_tiles, 1), (256, 1, 1),
        [
            c_ptr(q.ptr if q is not None else 0),
            c_ptr(k.ptr if k is not None else 0),
            c_ptr(v.ptr),
            c_ptr(q4.ptr if q4 is not None else 0),
            c_ptr(sfq.ptr if sfq is not None else 0),
            c_ptr(qt4.ptr if qt4 is not None else 0), c_ptr(sfqt.ptr if sfqt is not None else 0),
            c_ptr(k4.ptr if k4 is not None else 0),
            c_ptr(sfk.ptr if sfk is not None else 0),
            c_ptr(kt4.ptr if kt4 is not None else 0), c_ptr(sfkt.ptr if sfkt is not None else 0),
            c_ptr(v4.ptr if v4 is not None else 0), c_ptr(sfv.ptr if sfv is not None else 0),
            c_ptr(vt4.ptr), c_ptr(sfvt.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
        ],
        stream, smem_bytes=smem, pdl=True, carveout=100,
    )


def launch_pack_do_nvfp4_d256_fast(
    ctx: ExecContext,
    dy: GpuTensor, o_fwd: GpuTensor, lse: GpuTensor, sink: GpuTensor | None,
    do4: GpuTensor, sfdo: GpuTensor, dot4: GpuTensor, sfdot: GpuTensor,
    ld_ht: GpuTensor, dsink_f32: GpuTensor | None, do_exp_tile: GpuTensor,
    T: int, t_pad: int, H_q: int, D_v: int,
    stream: ctypes.c_void_p,
    *,
    dv_pad: int = 256,
) -> None:
    """Fused high-BW SM121A D<=256 & Asym 256/128 dO + UE8M0 + LD_ht + dSink packer (TILE_R=64) with PDL."""
    kname = "mt_attn_pack_do_nvfp4_d256_v128" if dv_pad == 128 else "mt_attn_pack_do_nvfp4_d256"
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_D256, kname)
    n_tiles = cdiv(T, 64)
    smem = 64 * dv_pad * 2
    ctx.drv.launch(
        fn, (H_q, n_tiles, 1), (256, 1, 1),
        [
            c_ptr(dy.ptr), c_ptr(o_fwd.ptr), c_ptr(lse.ptr),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(do4.ptr), c_ptr(sfdo.ptr), c_ptr(dot4.ptr), c_ptr(sfdot.ptr),
            c_ptr(ld_ht.ptr),
            c_ptr(dsink_f32.ptr if dsink_f32 is not None else 0),
            c_ptr(do_exp_tile.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(D_v),
        ],
        stream, smem_bytes=smem, pdl=True, carveout=100,
    )


def launch_pack_qkv_nvfp4_d512_fast(
    ctx: ExecContext, name: str,
    q: GpuTensor | None, k: GpuTensor | None, v: GpuTensor,
    q4: GpuTensor | None, sfq: GpuTensor | None, qt4: GpuTensor | None, sfqt: GpuTensor | None,
    k4: GpuTensor | None, sfk: GpuTensor | None, kt4: GpuTensor | None, sfkt: GpuTensor | None,
    v4: GpuTensor | None, sfv: GpuTensor | None, vt4: GpuTensor, sfvt: GpuTensor,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    stream: ctypes.c_void_p,
    *,
    v_only: bool = False,
    dk_pad: int = 512,
    dv_pad: int = 512,
) -> None:
    """Fused high-BW SM121A decoupled wide/MLA QKV (or V-only) BF16 -> NVFP4 packer (D_CHUNK=256, 3 CTAs/SM)."""
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_D512, name)
    n_tiles = cdiv(T, 64)
    grid_y = H_k if v_only else (H_q + 2 * H_k)
    smem = 64 * 256 * 2
    ctx.drv.launch(
        fn, (grid_y, n_tiles, 1), (256, 1, 1),
        [
            c_ptr(q.ptr if q is not None else 0),
            c_ptr(k.ptr if k is not None else 0),
            c_ptr(v.ptr),
            c_ptr(q4.ptr if q4 is not None else 0),
            c_ptr(sfq.ptr if sfq is not None else 0),
            c_ptr(qt4.ptr if qt4 is not None else 0), c_ptr(sfqt.ptr if sfqt is not None else 0),
            c_ptr(k4.ptr if k4 is not None else 0),
            c_ptr(sfk.ptr if sfk is not None else 0),
            c_ptr(kt4.ptr if kt4 is not None else 0), c_ptr(sfkt.ptr if sfkt is not None else 0),
            c_ptr(v4.ptr if v4 is not None else 0), c_ptr(sfv.ptr if sfv is not None else 0),
            c_ptr(vt4.ptr), c_ptr(sfvt.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(dk_pad), c_i32(dv_pad),
        ],
        stream, smem_bytes=smem, pdl=True, carveout=100,
    )


def launch_pack_do_nvfp4_d512_fast(
    ctx: ExecContext,
    dy: GpuTensor, o_fwd: GpuTensor, lse: GpuTensor, sink: GpuTensor | None,
    do4: GpuTensor, sfdo: GpuTensor, dot4: GpuTensor, sfdot: GpuTensor,
    ld_ht: GpuTensor, dsink_f32: GpuTensor | None, do_exp_tile: GpuTensor,
    T: int, t_pad: int, H_q: int, D_v: int,
    stream: ctypes.c_void_p,
    *,
    dv_pad: int = 512,
) -> None:
    """Fused high-BW SM121A wide/MLA dO + per-tile UE8M0 + LD_ht + dSink packer (single-pass XOR) with PDL."""
    sfx = "" if dv_pad == 512 else f"_v{dv_pad}"
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_D512, f"mt_attn_pack_do_nvfp4_d512{sfx}")
    n_tiles = cdiv(T, 64)
    smem = 64 * dv_pad * 2
    ctx.drv.launch(
        fn, (H_q, n_tiles, 1), (256, 1, 1),
        [
            c_ptr(dy.ptr), c_ptr(o_fwd.ptr), c_ptr(lse.ptr),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(do4.ptr), c_ptr(sfdo.ptr), c_ptr(dot4.ptr), c_ptr(sfdot.ptr),
            c_ptr(ld_ht.ptr),
            c_ptr(dsink_f32.ptr if dsink_f32 is not None else 0),
            c_ptr(do_exp_tile.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(D_v),
        ],
        stream, smem_bytes=smem, pdl=True, carveout=100,
    )


def launch_pack_qkv_nvfp4_mla192_fast(
    ctx: ExecContext, name: str,
    q: GpuTensor | None, k: GpuTensor | None, v: GpuTensor,
    q4: GpuTensor | None, sfq: GpuTensor | None, q8: GpuTensor | None, sfq8: GpuTensor | None,
    qt4: GpuTensor | None, sfqt: GpuTensor | None,
    k4: GpuTensor | None, sfk: GpuTensor | None, k8: GpuTensor | None, sfk8: GpuTensor | None,
    kt4: GpuTensor | None, sfkt: GpuTensor | None,
    v4: GpuTensor | None, sfv: GpuTensor | None, vt4: GpuTensor, sfvt: GpuTensor,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    stream: ctypes.c_void_p,
    *,
    v_only: bool = False,
) -> None:
    """Fused high-BW SM121A MLA 192/128 QKV (or V-only) BF16 -> NVFP4+MXFP8 packer (TILE_R=128) with PDL."""
    fn = ctx.get_csrc_fn(CU_ATTN_PACK_MLA192, name)
    n_tiles = cdiv(T, 128)
    grid_y = H_k if v_only else (H_q + 2 * H_k)
    smem = 64 * (128 if v_only else 192) * 2
    ctx.drv.launch(
        fn, (grid_y, n_tiles, 1), (256, 1, 1),
        [
            c_ptr(q.ptr if q is not None else 0),
            c_ptr(k.ptr if k is not None else 0),
            c_ptr(v.ptr),
            c_ptr(q4.ptr if q4 is not None else 0), c_ptr(sfq.ptr if sfq is not None else 0),
            c_ptr(q8.ptr if q8 is not None else 0), c_ptr(sfq8.ptr if sfq8 is not None else 0),
            c_ptr(qt4.ptr if qt4 is not None else 0), c_ptr(sfqt.ptr if sfqt is not None else 0),
            c_ptr(k4.ptr if k4 is not None else 0), c_ptr(sfk.ptr if sfk is not None else 0),
            c_ptr(k8.ptr if k8 is not None else 0), c_ptr(sfk8.ptr if sfk8 is not None else 0),
            c_ptr(kt4.ptr if kt4 is not None else 0), c_ptr(sfkt.ptr if sfkt is not None else 0),
            c_ptr(v4.ptr if v4 is not None else 0), c_ptr(sfv.ptr if sfv is not None else 0),
            c_ptr(vt4.ptr), c_ptr(sfvt.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
        ],
        stream, smem_bytes=smem, pdl=True, carveout=100,
    )
