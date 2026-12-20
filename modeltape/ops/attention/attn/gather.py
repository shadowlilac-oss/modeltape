"""Gather-Sparse Flex-Attention (NVFP4, MXFP8 & BF16) forward and backward launchers."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    CU_ATTN_GATHER_BF16_BWD,
    CU_ATTN_GATHER_BF16_BWD_WIDE,
    CU_ATTN_GATHER_BF16_FWD,
    CU_ATTN_GATHER_BF16_FWD_WIDE,
    CU_ATTN_GATHER_BF16_WARP,
    CU_ATTN_GATHER_MXFP8_BWD_V2,
    CU_ATTN_GATHER_MXFP8_BWD_WIDE,
    CU_ATTN_GATHER_MXFP8_FWD,
    CU_ATTN_GATHER_MXFP8_FWD_WIDE,
    CU_ATTN_GATHER_MXFP8_QUANT,
    CU_ATTN_GATHER_NVFP4_BWD_D256,
    CU_ATTN_GATHER_NVFP4_BWD_NARROW,
    CU_ATTN_GATHER_NVFP4_BWD_WIDE,
    CU_ATTN_GATHER_NVFP4_FWD_D256,
    CU_ATTN_GATHER_NVFP4_FWD_NARROW,
    CU_ATTN_GATHER_NVFP4_FWD_WIDE,
    CU_ATTN_GATHER_NVFP4_QUANT,
    CU_ATTN_META,
    gather_mla_bucket,
    gather_nvfp4_bucket,
    gather_nvfp4_bwd_buckets,
)
from .prepare_attn import get_attn_workspace


def use_warp_gather(mode: str, H_q: int, H_k: int, D_k: int, D_v: int) -> bool:
    """Warp-per-query BF16 SIMT path for MHA (G==1); G>=2 uses head-shared HM=16+ Tensor Core gather."""
    return mode == "bf16" and (H_q // max(1, H_k)) <= 1 and D_k <= 256 and D_v <= 256


def zero_gather_bwd_accum(
    ctx: ExecContext, mode: str,
    k: GpuTensor, v: GpuTensor, dk_out: GpuTensor, dv_out: GpuTensor,
    H_q: int, H_k: int, D_k: int, D_v: int,
    stream: ctypes.c_void_p,
) -> None:
    """Zero Gather-Sparse dK/dV accumulators BEFORE delta_dsink so backward PDL stays unbroken."""
    if use_warp_gather(mode, H_q, H_k, D_k, D_v):
        dk_f32 = get_attn_workspace(ctx, stream, "dk_f32", k.shape, "f32")
        dv_f32 = get_attn_workspace(ctx, stream, "dv_f32", v.shape, "f32")
        ctx.drv.memset_async(dk_f32.ptr, 0, dk_f32.nbytes, stream)
        ctx.drv.memset_async(dv_f32.ptr, 0, dv_f32.nbytes, stream)
    else:
        ctx.drv.memset_async(dk_out.ptr, 0, dk_out.nbytes, stream)
        ctx.drv.memset_async(dv_out.ptr, 0, dv_out.nbytes, stream)


def _common_scalar_args(
    T: int, H_q: int, H_k: int, D_k: int, D_v: int, k_sparse: int,
    idx_has_head: int, causal: int, window_size: int, scale: float, softcap: float,
) -> list:
    return [
        c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v), c_i32(k_sparse),
        c_i32(idx_has_head), c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
    ]


_GS_NARROW_TAGS = {(64, 64): "64", (128, 64): "128_64", (128, 128): "128", (192, 128): "mla192"}
_GS_ALL_TAGS = {
    **_GS_NARROW_TAGS,
    (256, 128): "256_128",
    (256, 256): "256",
    (320, 256): "320_256",
    (512, 512): "512",
    (576, 512): "576_512",
}
_GS_NVFP4_TAGS = {**_GS_ALL_TAGS, (512, 256): "512_256"}


def _nvfp4_fwd_smem(dk: int, dv: int, hm: int, bk: int, nwd: int, use_clc: bool = True) -> int:
    nwarp = (hm // 16) * nwd
    sred = 0 if nwd == 1 else (nwarp * 1024)
    off_scq_end = bk * (dk // 2) + bk * dv + sred + bk * (dk // 16) + 2 * bk * 12 + hm * 4
    off_clc = (off_scq_end + 15) & ~15
    return off_clc + (64 if use_clc else 0)


def _nvfp4_bwd_smem(dk: int, dv: int, hm: int, bk: int, nthr: int, nwd: int, use_clc: bool = False) -> int:
    nwarp = nthr // 32
    asym = (dk == 320 and nwd == 2) or (dk == 576 and nwd == 4)
    max_dk_w = 160 if asym else (dk // nwd)
    small_tile = nwd == 4 and (max_dk_w // 8) >= 20
    sout_w = 1280 if small_tile else 2304
    sv4_sk8_or_out = max(bk * (dv // 2) + bk * dk, nwarp * sout_w)
    off_sred = hm * dk + hm * dv + bk * (dk // 2) + sv4_sk8_or_out + 2 * bk * hm * 2
    tail_b = bk * (dk // 16) + bk * (dv // 16) + 2 * bk * 12 + hm * 16 + 48
    base_no_sred = ((off_sred + tail_b + 15) & ~15) + (64 if use_clc else 0)
    alias_sred = (
        nwd == 2
        and (
            (base_no_sred + nwarp * 1024 > 50176 and base_no_sred <= 50176)
            or (nthr == 64 and base_no_sred + nwarp * 1024 > 33792 and base_no_sred <= 33792)
        )
        and bk * hm * 2 >= nwarp * 512
        and bk * (dk // 2) >= nwarp * 1024
    )
    sred_b = 0 if (nwd == 1 or alias_sred) else (nwarp * 1024)
    off_clc = (off_sred + sred_b + tail_b + 15) & ~15
    return off_clc + (64 if use_clc else 0)


def _select_nvfp4_fwd(dk_p: int, dv_p: int, G: int) -> tuple[str, int, str, int, int, str, int]:
    tag = _GS_NVFP4_TAGS[(dk_p, dv_p)]
    q_fn = f"mt_attn_flat_quant_kv_nvfp4_{tag}"
    rpc = _mxfp8_quant_rows_per_cta(dk_p)
    if (dk_p, dv_p) in _GS_NARROW_TAGS:
        if G >= 96 and (dk_p, dv_p) in ((128, 128), (192, 128)):
            hm, bk, nthr = 128, 64, 256
        elif G >= 48:
            hm, bk, nthr = 64, 64, 128
        elif G <= 16:
            hm, bk, nthr = 16, 32, 32
        else:
            hm, bk, nthr = 32, 32, 64
        return q_fn, rpc, CU_ATTN_GATHER_NVFP4_FWD_NARROW, hm, nthr, f"mt_attn_gs_nvfp4_fwd_{tag}_hm{hm}", _nvfp4_fwd_smem(dk_p, dv_p, hm, bk, 1)
    if dk_p == 256:
        nwd = 1 if dv_p == 128 else 2
        if G >= 48:
            hm, bk = 64, (64 if nwd == 1 else 32)
        elif G <= 16:
            hm, bk = 16, 32
        else:
            hm, bk = 32, 32
        nthr = (hm // 16) * nwd * 32
        return q_fn, rpc, CU_ATTN_GATHER_NVFP4_FWD_D256, hm, nthr, f"mt_attn_gs_nvfp4_fwd_{tag}_hm{hm}", _nvfp4_fwd_smem(dk_p, dv_p, hm, bk, nwd)
    nwd = 2 if dk_p == 320 else 4
    if dk_p == 320 and G >= 48:
        hm = 64
    elif G <= 16:
        hm = 16
    else:
        hm = 32
    nthr = (hm // 16) * nwd * 32
    return q_fn, rpc, CU_ATTN_GATHER_NVFP4_FWD_WIDE, hm, nthr, f"mt_attn_gs_nvfp4_fwd_{tag}_hm{hm}", _nvfp4_fwd_smem(dk_p, dv_p, hm, 32, nwd)


def _select_nvfp4_bwd(dk_p: int, dv_p: int, G: int) -> tuple[str, int, int, str, int]:
    tag = _GS_NVFP4_TAGS[(dk_p, dv_p)]
    if (dk_p, dv_p) in _GS_NARROW_TAGS:
        if G >= 96 and (dk_p, dv_p) in ((128, 128), (192, 128)):
            hm, bk, nthr = 128, 32, 256
        elif G >= 48:
            hm, bk, nthr = 64, 32, 128
        elif G <= 16:
            hm, bk, nthr = (16, 128, 128) if (dk_p == 64 and dv_p == 64) else (16, 64, 128)
        else:
            hm, bk, nthr = 32, 64, 128
        return CU_ATTN_GATHER_NVFP4_BWD_NARROW, hm, nthr, f"mt_attn_gs_nvfp4_bwd_{tag}_hm{hm}", _nvfp4_bwd_smem(dk_p, dv_p, hm, bk, nthr, 1)
    if dk_p == 256:
        if G >= 48:
            hm, bk, nthr = 64, 32, 256
        elif G <= 16:
            hm, bk, nthr = 16, 64, 128
        else:
            hm, bk, nthr = 32, 32, 128
        return CU_ATTN_GATHER_NVFP4_BWD_D256, hm, nthr, f"mt_attn_gs_nvfp4_bwd_{tag}_hm{hm}", _nvfp4_bwd_smem(dk_p, dv_p, hm, bk, nthr, 1)
    nwd = 2 if dk_p == 320 else 4
    hm = 16 if G <= 16 else 32
    nthr = (hm // 16) * nwd * 32
    return CU_ATTN_GATHER_NVFP4_BWD_WIDE, hm, nthr, f"mt_attn_gs_nvfp4_bwd_{tag}_hm{hm}", _nvfp4_bwd_smem(dk_p, dv_p, hm, 32, nthr, nwd)


def _mxfp8_quant_rows_per_cta(dk_p: int) -> int:
    nk32 = dk_p // 32
    gk = 2 if nk32 <= 2 else (4 if nk32 <= 4 else (8 if nk32 <= 8 else (16 if nk32 <= 16 else 32)))
    return 256 // gk


def _mxfp8_fwd_smem(dk: int, dv: int, hm: int, nwd: int) -> int:
    sred = 0 if nwd == 1 else ((hm // 16) * nwd * 1024)
    return 32 * dk + 32 * dv + sred + 2 * 32 * 12 + hm * 4


def _mxfp8_bwd_smem(dk: int, dv: int, hm: int, bk: int, nthr: int, nwd: int) -> int:
    nwarp = nthr // 32
    tot_k16 = bk // 16
    dkv_dw = 2 if hm == 128 else (nwarp // tot_k16 if nwarp > tot_k16 else 1)
    dk_cw, dv_cw = dk // dkv_dw, dv // dkv_dw
    if hm == 128:
        sout_w = 1792 if (dk_cw % 48 == 0) else 1280
    elif dk_cw % 64 == 0 or dv_cw % 64 == 0:
        sout_w = 2304
    elif dk_cw % 48 == 0 or dv_cw % 48 == 0:
        sout_w = 1792
    else:
        sout_w = 1280
    sv_or_out = max(bk * dv, nwarp * sout_w)
    base_no_sred = hm * dk + hm * dv + bk * dk + sv_or_out + 2 * bk * hm * 2 + 2 * bk * 12 + hm * 16
    sred_batch = (
        1 if (nwd > 1 and base_no_sred + nwarp * 1024 > 50176 and base_no_sred + nwarp * 512 <= 50176) else 2
    )
    sred = 0 if nwd == 1 else (nwarp * sred_batch * 512)
    return base_no_sred + sred


def _select_mxfp8_fwd(dk_p: int, dv_p: int, G: int) -> tuple[str, int, int, str, int]:
    tag = _GS_ALL_TAGS[(dk_p, dv_p)]
    if (dk_p, dv_p) in _GS_NARROW_TAGS:
        hm = 64 if G >= 48 else (16 if G <= 16 else 32)
        nthr = (hm // 16) * 32
        return CU_ATTN_GATHER_MXFP8_FWD, hm, nthr, f"mt_attn_gs_mxfp8_fwd_{tag}_hm{hm}", _mxfp8_fwd_smem(dk_p, dv_p, hm, 1)
    nwd = 2 if dk_p <= 320 else 4
    hm = 16 if G <= 16 else 32
    nthr = (hm // 16) * nwd * 32
    return (
        CU_ATTN_GATHER_MXFP8_FWD_WIDE, hm, nthr,
        f"mt_attn_gs_mxfp8_fwd_{tag}_hm{hm}",
        _mxfp8_fwd_smem(dk_p, dv_p, hm, nwd),
    )


def _select_mxfp8_bwd(dk_p: int, dv_p: int, G: int) -> tuple[str, int, int, str, int]:
    tag = _GS_ALL_TAGS[(dk_p, dv_p)]
    if (dk_p, dv_p) in _GS_NARROW_TAGS:
        if G >= 96 and (dk_p, dv_p) in ((128, 128), (192, 128)):
            hm, bk, nthr = 128, 32, 256
        elif G >= 48:
            hm, bk, nthr = 64, 32, 128
        elif G <= 16:
            hm, bk, nthr = (16, 64, 64) if dk_p == 192 else (16, 128, 128)
        else:
            hm, bk, nthr = 32, 64, 128
        return (
            CU_ATTN_GATHER_MXFP8_BWD_V2, hm, nthr,
            f"mt_attn_gs_mxfp8_bwd_{tag}_hm{hm}",
            _mxfp8_bwd_smem(dk_p, dv_p, hm, bk, nthr, 1),
        )
    if dk_p == 256:
        hm, bk = (16, 64) if G <= 16 else (32, 32)
        return (
            CU_ATTN_GATHER_MXFP8_BWD_WIDE, hm, 128,
            f"mt_attn_gs_mxfp8_bwd_{tag}_hm{hm}",
            _mxfp8_bwd_smem(dk_p, dv_p, hm, bk, 128, 2),
        )
    nwd = 2 if dk_p == 320 else 4
    nthr = nwd * 32
    return (
        CU_ATTN_GATHER_MXFP8_BWD_WIDE, 16, nthr,
        f"mt_attn_gs_mxfp8_bwd_{tag}_hm16",
        _mxfp8_bwd_smem(dk_p, dv_p, 16, 32, nthr, nwd),
    )


def _bf16_fwd_smem(dk: int, dv: int, hm: int, bk: int, nthr: int, nwd: int) -> int:
    sred = 0 if nwd == 1 else ((nthr // 32) * 512)
    return hm * dk * 2 + bk * dk * 2 + bk * dv * 2 + sred + 2 * bk * 4 + (hm // 16) * (bk // 16) * 64


def _bf16_bwd_smem(dk: int, dv: int, hm: int, bk: int, nthr: int, nwd: int) -> int:
    nwarp = nthr // 32
    dkv_dw = nwarp // (bk // 16)
    dk_cw, dv_cw = dk // dkv_dw, dv // dkv_dw
    max_cw = max(dk_cw, dv_cw)
    if max_cw >= 64 and (dk_cw % 64 == 0 or dv_cw % 64 == 0):
        sout_w = 2304
    elif max_cw >= 48:
        sout_w = 1792
    elif max_cw >= 32:
        sout_w = 1280
    else:
        sout_w = 768
    sv_or_out = max(bk * dv * 2, nwarp * sout_w)
    sred = 0 if nwd == 1 else (nwarp * 512)
    return hm * dk * 2 + hm * dv * 2 + bk * dk * 2 + sv_or_out + 2 * bk * hm * 2 + sred + 2 * bk * 4 + 2 * hm * 4


def _select_bf16_fwd(dk_p: int, dv_p: int, G: int) -> tuple[str, int, int, str, int]:
    tags = {(64, 64): "64", (128, 64): "128_64", (128, 128): "128", (192, 128): "mla192"}
    if (dk_p, dv_p) in tags:
        tag = tags[(dk_p, dv_p)]
        if G >= 48:
            hm, bk, nthr = 64, 32, 256
        elif G <= 16:
            hm, bk, nthr = 16, 64, 128
        else:
            hm, bk, nthr = (32, 32, 128) if dv_p == 128 else (32, 64, 256)
        return (
            CU_ATTN_GATHER_BF16_FWD, hm, nthr,
            f"mt_attn_gs_bf16_fwd_{tag}_hm{hm}",
            _bf16_fwd_smem(dk_p, dv_p, hm, bk, nthr, 1),
        )
    if dk_p == 256:
        tag = "256_128" if dv_p == 128 else "256"
        hm, nthr = (16, 128) if G <= 16 else (32, 256)
        return (
            CU_ATTN_GATHER_BF16_FWD_WIDE, hm, nthr,
            f"mt_attn_gs_bf16_fwd_{tag}_hm{hm}",
            _bf16_fwd_smem(dk_p, dv_p, hm, 32, nthr, 2),
        )
    tag = "320_256" if dk_p == 320 else ("512" if dk_p == 512 else "576_512")
    return (
        CU_ATTN_GATHER_BF16_FWD_WIDE, 16, 256,
        f"mt_attn_gs_bf16_fwd_{tag}_hm16",
        _bf16_fwd_smem(dk_p, dv_p, 16, 32, 256, 4),
    )


def _select_bf16_bwd(dk_p: int, dv_p: int, G: int) -> tuple[str, int, int, str, int]:
    tags = {(64, 64): "64", (128, 64): "128_64", (128, 128): "128", (192, 128): "mla192"}
    if (dk_p, dv_p) in tags:
        tag = tags[(dk_p, dv_p)]
        if G >= 48:
            hm, bk, nthr = 64, 32, 256
        elif G <= 16:
            hm, bk, nthr = (16, 32, 64) if dk_p == 192 else (16, 64, 128)
        else:
            hm, bk, nthr = 32, 32, 128
        return (
            CU_ATTN_GATHER_BF16_BWD, hm, nthr,
            f"mt_attn_gs_bf16_bwd_{tag}_hm{hm}",
            _bf16_bwd_smem(dk_p, dv_p, hm, bk, nthr, 1),
        )
    if dk_p == 256:
        tag = "256_128" if dv_p == 128 else "256"
        if G <= 16:
            bk, nwd = (32, 2) if dv_p == 128 else (16, 4)
            return (
                CU_ATTN_GATHER_BF16_BWD_WIDE, 16, 128,
                f"mt_attn_gs_bf16_bwd_{tag}_hm16",
                _bf16_bwd_smem(dk_p, dv_p, 16, bk, 128, nwd),
            )
        return (
            CU_ATTN_GATHER_BF16_BWD_WIDE, 32, 256,
            f"mt_attn_gs_bf16_bwd_{tag}_hm32",
            _bf16_bwd_smem(dk_p, dv_p, 32, 32, 256, 2),
        )
    tag = "320_256" if dk_p == 320 else ("512" if dk_p == 512 else "576_512")
    return (
        CU_ATTN_GATHER_BF16_BWD_WIDE, 16, 128,
        f"mt_attn_gs_bf16_bwd_{tag}_hm16",
        _bf16_bwd_smem(dk_p, dv_p, 16, 16, 128, 4),
    )


def _launch_cast_dkv_discard(
    ctx: ExecContext,
    dk_f32: GpuTensor, dk_out: GpuTensor,
    dv_f32: GpuTensor, dv_out: GpuTensor,
    stream: ctypes.c_void_p,
) -> None:
    nk = dk_out.numel
    nv = dv_out.numel
    fn = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_cast_dkv_f32_to_bf16_discard")
    ctx.drv.launch(
        fn, (cdiv(max(nk, nv), 256 * 16), 2, 1), (256, 1, 1),
        [c_ptr(dk_f32.ptr), c_ptr(dk_out.ptr), c_i64(nk), c_ptr(dv_f32.ptr), c_ptr(dv_out.ptr), c_i64(nv)],
        stream, pdl=True,
    )


def _pt_cache_smem(base_smem: int, want_pt: bool, k_sparse: int, hm: int = 32) -> tuple[int, int]:
    pt_bytes = (2 * hm * k_sparse) if want_pt else 0
    cache_pt = 1 if (want_pt and (base_smem + pt_bytes <= 99328)) else 0
    return base_smem + (pt_bytes if cache_pt else 0), cache_pt


def launch_gather_fwd(
    ctx: ExecContext, node_id: int, mode: str,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, indices: GpuTensor, sink: GpuTensor | None,
    outs: list[GpuTensor], lse: GpuTensor, out_id: int,
    want_pt: bool, p_t_ptr: int, doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    if D_k > 576 or D_v > 512:
        raise ValueError(f"Gather-sparse attention supports D_k <= 576, D_v <= 512, got D_k={D_k}, D_v={D_v}")
    drv = ctx.drv
    k_sparse = indices.shape[-1]
    idx_has_head = 1 if (len(indices.shape) == 3 and indices.shape[1] == H_k) else 0
    sink_ptr = sink.ptr if sink is not None else 0
    tail_args = _common_scalar_args(
        T, H_q, H_k, D_k, D_v, k_sparse, idx_has_head, causal, window_size, scale, softcap
    )
    if want_pt:
        drv.memset_async(p_t_ptr, 0, outs[1].nbytes, stream)

    l2_disc: tuple[GpuTensor, ...] = ()
    l2_dem: tuple[GpuTensor, ...] = ()
    if use_warp_gather(mode, H_q, H_k, D_k, D_v):
        w_fn = "mt_attn_gs_warp_fwd" if (D_k <= 128 and D_v <= 128) else "mt_attn_gs_warp_fwd_256"
        fn = ctx.get_csrc_fn(CU_ATTN_GATHER_BF16_WARP, w_fn)
        smem_pt = (8 * k_sparse * 4) if (want_pt and k_sparse <= 1024) else 0
        drv.launch(
            fn, (cdiv(T, 8), H_q, 1), (256, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr),
                c_ptr(indices.ptr), c_ptr(sink_ptr), c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(outs[0].ptr), c_ptr(lse.ptr), c_ptr(p_t_ptr), *tail_args,
            ],
            stream, smem_bytes=smem_pt, pdl=True,
        )
    else:
        G = H_q // H_k
        nrows = T * H_k

        if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
            dk_p, dv_p = gather_nvfp4_bucket(D_k, D_v)
            has_bwd = (out_id, "gs_k_fp8") in ctx.aux
            k_fp4, sfk4 = ctx.get_aux(out_id, "gs_k_fp4"), ctx.get_aux(out_id, "gs_sfk4")
            sck8 = ctx.get_aux(out_id, "gs_sck8")
            k_fp8_ptr = ctx.get_aux(out_id, "gs_k_fp8").ptr if has_bwd else 0
            v_fp4_ptr = ctx.get_aux(out_id, "gs_v_fp4").ptr if has_bwd else 0
            sfv4_ptr = ctx.get_aux(out_id, "gs_sfv4").ptr if has_bwd else 0
            v_fp8 = get_attn_workspace(ctx, stream, "gs_v_fp8", (nrows, dv_p), "u8")
            scv8 = ctx.get_aux(out_id, "gs_scv8")
            q_fn, rpc, fwd_cu, hm, nthr, fn_name, smem = _select_nvfp4_fwd(dk_p, dv_p, G)
            drv.launch(
                ctx.get_csrc_fn(CU_ATTN_GATHER_NVFP4_QUANT, q_fn),
                (cdiv(nrows, rpc), 2, 1), (256, 1, 1),
                [
                    c_ptr(k.ptr), c_ptr(k_fp4.ptr), c_ptr(sfk4.ptr), c_ptr(k_fp8_ptr), c_ptr(sck8.ptr),
                    c_ptr(v.ptr), c_ptr(v_fp4_ptr), c_ptr(sfv4_ptr), c_ptr(v_fp8.ptr), c_ptr(scv8.ptr),
                    c_i32(nrows), c_i32(D_k), c_i32(D_v),
                ],
                stream, pdl=True,
            )
            grid_gs = (T * H_k * cdiv(G, hm), 1, 1)
            drv.launch(
                ctx.get_csrc_fn(fwd_cu, fn_name), grid_gs, (nthr, 1, 1),
                [
                    c_ptr(q.ptr), c_ptr(k_fp4.ptr), c_ptr(sfk4.ptr), c_ptr(sck8.ptr),
                    c_ptr(v_fp8.ptr), c_ptr(scv8.ptr), c_ptr(indices.ptr), c_ptr(sink_ptr),
                    c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                    c_ptr(outs[0].ptr), c_ptr(lse.ptr), c_ptr(p_t_ptr), *tail_args,
                ],
                stream, smem_bytes=smem, pdl=True,
            )
            l2_disc = (v_fp8,)
        elif mode == "mxfp8":
            dk_p, dv_p = gather_mla_bucket(D_k, D_v)
            k_fp8, k_sc = ctx.get_aux(out_id, "gs_k_fp8"), ctx.get_aux(out_id, "gs_sck_f32")
            v_fp8, v_sc = ctx.get_aux(out_id, "gs_v_fp8"), ctx.get_aux(out_id, "gs_scv_f32")
            q_fn = f"mt_attn_flat_quant_kv_mxfp8_{_GS_ALL_TAGS[(dk_p, dv_p)]}"
            rpc = _mxfp8_quant_rows_per_cta(dk_p)
            drv.launch(
                ctx.get_csrc_fn(CU_ATTN_GATHER_MXFP8_QUANT, q_fn),
                (cdiv(nrows, rpc), 2, 1), (256, 1, 1),
                [
                    c_ptr(k.ptr), c_ptr(k_fp8.ptr), c_ptr(k_sc.ptr),
                    c_ptr(v.ptr), c_ptr(v_fp8.ptr), c_ptr(v_sc.ptr),
                    c_i32(nrows), c_i32(D_k), c_i32(D_v),
                ],
                stream, pdl=True,
            )
            fwd_cu, hm, nthr, fn_name, smem = _select_mxfp8_fwd(dk_p, dv_p, G)
            drv.launch(
                ctx.get_csrc_fn(fwd_cu, fn_name),
                (T * H_k * cdiv(G, hm), 1, 1), (nthr, 1, 1),
                [
                    c_ptr(q.ptr), c_ptr(k_fp8.ptr), c_ptr(k_sc.ptr), c_ptr(v_fp8.ptr), c_ptr(v_sc.ptr),
                    c_ptr(indices.ptr), c_ptr(sink_ptr), c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                    c_ptr(outs[0].ptr), c_ptr(lse.ptr), c_ptr(p_t_ptr), *tail_args,
                ],
                stream, smem_bytes=smem, pdl=True,
            )
            l2_dem = (k_fp8, k_sc, v_fp8, v_sc)
        else:
            dk_p, dv_p = gather_mla_bucket(D_k, D_v)
            fwd_cu, hm, nthr, fn_name, base_smem = _select_bf16_fwd(dk_p, dv_p, G)
            smem, cache_pt = _pt_cache_smem(base_smem, want_pt, k_sparse, hm)
            drv.launch(
                ctx.get_csrc_fn(fwd_cu, fn_name),
                (T * H_k * cdiv(G, hm), 1, 1), (nthr, 1, 1),
                [
                    c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr),
                    c_ptr(indices.ptr), c_ptr(sink_ptr), c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                    c_ptr(outs[0].ptr), c_ptr(lse.ptr), c_ptr(p_t_ptr), *tail_args, c_i32(cache_pt),
                ],
                stream, smem_bytes=smem, pdl=True,
            )

    if want_pt:
        fn_l1 = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_l1_norm_rows_kernel")
        drv.launch(fn_l1, (T, 1, 1), (128, 1, 1), [c_ptr(p_t_ptr), c_i32(T), c_i32(k_sparse)], stream, pdl=True)
    if l2_disc:
        ctx.l2_discard_multi(l2_disc, stream, pdl=True)
    if l2_dem:
        ctx.l2_demote_multi(l2_dem, stream, pdl=True)


def launch_gather_bwd(
    ctx: ExecContext, node: Node, mode: str,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, dy: GpuTensor, indices: GpuTensor,
    o_fwd: GpuTensor, sink: GpuTensor | None,
    lse: GpuTensor, dsink_f32: GpuTensor | None, delta: GpuTensor | None,
    dq_out: GpuTensor, dk_out: GpuTensor, dv_out: GpuTensor, fwd_oid: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    if D_k > 576 or D_v > 512:
        raise ValueError(f"Gather-sparse attention supports D_k <= 576, D_v <= 512, got D_k={D_k}, D_v={D_v}")
    drv = ctx.drv
    k_sparse = indices.shape[-1]
    idx_has_head = 1 if (len(indices.shape) == 3 and indices.shape[1] == H_k) else 0
    tail_args = _common_scalar_args(
        T, H_q, H_k, D_k, D_v, k_sparse, idx_has_head, causal, window_size, scale, softcap
    )

    if use_warp_gather(mode, H_q, H_k, D_k, D_v):
        assert delta is not None
        dk_f32 = get_attn_workspace(ctx, stream, "dk_f32", k.shape, "f32")
        dv_f32 = get_attn_workspace(ctx, stream, "dv_f32", v.shape, "f32")
        w_fn = "mt_attn_gs_warp_bwd_f32" if (D_k <= 128 and D_v <= 128) else "mt_attn_gs_warp_bwd_f32_256"
        fn = ctx.get_csrc_fn(CU_ATTN_GATHER_BF16_WARP, w_fn)
        drv.launch(
            fn, (cdiv(T, 8), H_q, 1), (256, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr), c_ptr(dy.ptr),
                c_ptr(indices.ptr), c_ptr(lse.ptr), c_ptr(delta.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(dq_out.ptr), c_ptr(dk_f32.ptr), c_ptr(dv_f32.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
                c_i32(D_k), c_i32(D_v), c_i32(k_sparse),
                c_i32(idx_has_head), c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, pdl=True,
        )
        _launch_cast_dkv_discard(ctx, dk_f32, dk_out, dv_f32, dv_out, stream)
        ctx.l2_discard_multi((delta,), stream, pdl=True)
        return

    G = H_q // H_k
    sink_ptr = sink.ptr if sink is not None else 0
    dsink_ptr = dsink_f32.ptr if dsink_f32 is not None else 0

    if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
        dk_p, dv_p = gather_nvfp4_bucket(D_k, D_v)
        k_fp4, sfk4 = ctx.get_aux(fwd_oid, "gs_k_fp4"), ctx.get_aux(fwd_oid, "gs_sfk4")
        k_fp8, sck8 = ctx.get_aux(fwd_oid, "gs_k_fp8"), ctx.get_aux(fwd_oid, "gs_sck8")
        v_fp4, sfv4 = ctx.get_aux(fwd_oid, "gs_v_fp4"), ctx.get_aux(fwd_oid, "gs_sfv4")
        scv8 = ctx.get_aux(fwd_oid, "gs_scv8")
        bwd_cu, hm, nthr, fn_name, smem = _select_nvfp4_bwd(dk_p, dv_p, G)
        bwd_fn = ctx.get_csrc_fn(bwd_cu, fn_name)
        base_args = [
            c_ptr(q.ptr), c_ptr(dy.ptr),
            c_ptr(k_fp4.ptr), c_ptr(sfk4.ptr), c_ptr(k_fp8.ptr), c_ptr(sck8.ptr),
            c_ptr(v_fp4.ptr), c_ptr(sfv4.ptr), c_ptr(scv8.ptr),
            c_ptr(indices.ptr), c_ptr(lse.ptr),
            c_ptr(o_fwd.ptr), c_ptr(sink_ptr), c_ptr(dsink_ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(dq_out.ptr), c_ptr(dk_out.ptr), c_ptr(dv_out.ptr), *tail_args,
        ]
        n_buckets = gather_nvfp4_bwd_buckets(T, D_k, D_v, k_sparse)
        num_hm = cdiv(G, hm)
        if n_buckets <= 1:
            drv.launch(
                bwd_fn, (T * H_k * num_hm, 1, 1), (nthr, 1, 1),
                [*base_args, c_i32(0), c_i32(T), c_i32(0), c_i32(T), c_i32(0), c_ptr(0)],
                stream, smem_bytes=smem, pdl=True,
            )
        else:
            drv.memset_async(dq_out.ptr, 0, dq_out.nbytes, stream)
            delta_ws = get_attn_workspace(ctx, stream, "delta", (T, H_q), "f32")
            fn_delta = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_delta_dsink_kernel")
            drv.launch(
                fn_delta, (cdiv(T, 64), H_q, 1), (256, 1, 1),
                [
                    c_ptr(dy.ptr), c_ptr(o_fwd.ptr), c_ptr(lse.ptr), c_ptr(sink_ptr),
                    c_ptr(delta_ws.ptr), c_ptr(dsink_ptr), c_i32(T), c_i32(H_q), c_i32(D_v),
                ],
                stream, pdl=True,
            )
            bkt_span = cdiv(T, n_buckets)
            for b in range(n_buckets):
                tok_lo = b * bkt_span
                tok_hi = min(T, tok_lo + bkt_span)
                if tok_lo >= tok_hi:
                    break
                q_start = tok_lo if causal else 0
                q_end = min(T, tok_hi - 1 + window_size) if window_size > 0 else T
                q_count = q_end - q_start
                if q_count <= 0:
                    continue
                drv.launch(
                    bwd_fn, (q_count * H_k * num_hm, 1, 1), (nthr, 1, 1),
                    [*base_args, c_i32(tok_lo), c_i32(tok_hi), c_i32(q_start), c_i32(q_count), c_i32(b), c_ptr(delta_ws.ptr)],
                    stream, smem_bytes=smem, pdl=True,
                )
            ctx.l2_discard_multi((delta_ws,), stream, pdl=True)
    elif mode == "mxfp8":
        dk_p, dv_p = gather_mla_bucket(D_k, D_v)
        k_fp8, k_sc = ctx.get_aux(fwd_oid, "gs_k_fp8"), ctx.get_aux(fwd_oid, "gs_sck_f32")
        v_fp8, v_sc = ctx.get_aux(fwd_oid, "gs_v_fp8"), ctx.get_aux(fwd_oid, "gs_scv_f32")
        bwd_cu, hm, nthr, fn_name, smem = _select_mxfp8_bwd(dk_p, dv_p, G)
        drv.launch(
            ctx.get_csrc_fn(bwd_cu, fn_name), (T * H_k * cdiv(G, hm), 1, 1), (nthr, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(dy.ptr),
                c_ptr(k_fp8.ptr), c_ptr(k_sc.ptr), c_ptr(v_fp8.ptr), c_ptr(v_sc.ptr),
                c_ptr(indices.ptr), c_ptr(lse.ptr),
                c_ptr(o_fwd.ptr), c_ptr(sink_ptr), c_ptr(dsink_ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(dq_out.ptr), c_ptr(dk_out.ptr), c_ptr(dv_out.ptr), *tail_args,
            ],
            stream, smem_bytes=smem, pdl=True,
        )
    else:
        dk_p, dv_p = gather_mla_bucket(D_k, D_v)
        bwd_cu, hm, nthr, fn_name, smem = _select_bf16_bwd(dk_p, dv_p, G)
        drv.launch(
            ctx.get_csrc_fn(bwd_cu, fn_name),
            (T * H_k * cdiv(G, hm), 1, 1), (nthr, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr), c_ptr(dy.ptr),
                c_ptr(indices.ptr), c_ptr(lse.ptr), c_ptr(o_fwd.ptr), c_ptr(sink_ptr), c_ptr(dsink_ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(dq_out.ptr), c_ptr(dk_out.ptr), c_ptr(dv_out.ptr), *tail_args,
            ],
            stream, smem_bytes=smem, pdl=True,
        )
