"""MXFP8 (QMMA.SF.16832) and BF16 (HMMA.16816.F32) dense Flex-Attention launchers."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    CU_ATTN_BF16_BWD_DKV,
    CU_ATTN_BF16_BWD_DQ,
    CU_ATTN_BF16_FWD,
    CU_ATTN_MXFP8_BWD_DKV,
    CU_ATTN_MXFP8_BWD_DQ,
    CU_ATTN_MXFP8_FWD,
    bf16_bucket,
)
from .pack import launch_pack_mxfp8

_BF16_DKV_CFG = {
    0: (64, 1, 2, 128),
    1: (64, 2, 2, 256),
    2: (64, 2, 2, 256),
    3: (32, 2, 1, 128),
}


def launch_mxfp8_fwd(
    ctx: ExecContext, node: Node,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, sink: GpuTensor | None,
    out: GpuTensor, lse: GpuTensor, out_id: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    q_fp8, sfq = ctx.get_aux(out_id, "q_fp8"), ctx.get_aux(out_id, "sfq")
    k_fp8, sfk = ctx.get_aux(out_id, "k_fp8"), ctx.get_aux(out_id, "sfk")
    vt_fp8, sfvt = ctx.get_scratch(node.id, "vt_fp8"), ctx.get_scratch(node.id, "sfvt")
    launch_pack_mxfp8(ctx, "mt_attn_pack_mxfp8_r_64x128", q, q_fp8, sfq, None, None, T, H_q, D_k, stream)
    launch_pack_mxfp8(ctx, "mt_attn_pack_mxfp8_r_64x128", k, k_fp8, sfk, None, None, T, H_k, D_k, stream)
    launch_pack_mxfp8(ctx, "mt_attn_pack_mxfp8_t_64x128", v, None, None, vt_fp8, sfvt, T, H_k, D_v, stream)
    fn = ctx.get_csrc_fn(CU_ATTN_MXFP8_FWD, "mt_attn_mxfp8_fwd_d128")
    ctx.drv.launch(
        fn, (cdiv(T, 64) * H_q, 1, 1), (128, 1, 1),
        [
            c_ptr(q_fp8.ptr), c_ptr(sfq.ptr), c_ptr(k_fp8.ptr), c_ptr(sfk.ptr),
            c_ptr(vt_fp8.ptr), c_ptr(sfvt.ptr),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(out.ptr), c_ptr(lse.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream,
    )


def launch_mxfp8_bwd(
    ctx: ExecContext, node: Node,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, dy: GpuTensor,
    lse: GpuTensor, delta: GpuTensor,
    dq_out: GpuTensor, dk_out: GpuTensor, dv_out: GpuTensor, fwd_oid: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    q_fp8, sfq = ctx.get_aux(fwd_oid, "q_fp8"), ctx.get_aux(fwd_oid, "sfq")
    k_fp8, sfk = ctx.get_aux(fwd_oid, "k_fp8"), ctx.get_aux(fwd_oid, "sfk")
    do_fp8, sfdo = ctx.get_scratch(node.id, "do_fp8"), ctx.get_scratch(node.id, "sfdo")
    dot_fp8, sfdot = ctx.get_scratch(node.id, "dot_fp8"), ctx.get_scratch(node.id, "sfdot")
    qt_fp8, sfqt = ctx.get_scratch(node.id, "qt_fp8"), ctx.get_scratch(node.id, "sfqt")
    v_fp8, sfv = ctx.get_scratch(node.id, "v_fp8"), ctx.get_scratch(node.id, "sfv")
    kt_fp8, sfkt = ctx.get_scratch(node.id, "kt_fp8"), ctx.get_scratch(node.id, "sfkt")

    launch_pack_mxfp8(ctx, "mt_attn_pack_mxfp8_rt_64x128", dy, do_fp8, sfdo, dot_fp8, sfdot, T, H_q, D_v, stream)
    launch_pack_mxfp8(ctx, "mt_attn_pack_mxfp8_t_64x128", q, None, None, qt_fp8, sfqt, T, H_q, D_k, stream)
    launch_pack_mxfp8(ctx, "mt_attn_pack_mxfp8_r_64x128", v, v_fp8, sfv, None, None, T, H_k, D_v, stream)
    launch_pack_mxfp8(ctx, "mt_attn_pack_mxfp8_t_64x128", k, None, None, kt_fp8, sfkt, T, H_k, D_k, stream)

    fn_dq = ctx.get_csrc_fn(CU_ATTN_MXFP8_BWD_DQ, "mt_attn_mxfp8_bwd_dq_d128")
    drv.launch(
        fn_dq, (cdiv(T, 64) * H_q, 1, 1), (128, 1, 1),
        [
            c_ptr(q_fp8.ptr), c_ptr(sfq.ptr), c_ptr(do_fp8.ptr), c_ptr(sfdo.ptr),
            c_ptr(k_fp8.ptr), c_ptr(sfk.ptr), c_ptr(v_fp8.ptr), c_ptr(sfv.ptr),
            c_ptr(kt_fp8.ptr), c_ptr(sfkt.ptr), c_ptr(lse.ptr), c_ptr(delta.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=50688,
    )
    fn_dkv = ctx.get_csrc_fn(CU_ATTN_MXFP8_BWD_DKV, "mt_attn_mxfp8_bwd_dkv_d128")
    drv.launch(
        fn_dkv, (cdiv(T, 64) * H_k, 1, 1), (128, 1, 1),
        [
            c_ptr(k_fp8.ptr), c_ptr(sfk.ptr), c_ptr(v_fp8.ptr), c_ptr(sfv.ptr),
            c_ptr(q_fp8.ptr), c_ptr(sfq.ptr), c_ptr(do_fp8.ptr), c_ptr(sfdo.ptr),
            c_ptr(qt_fp8.ptr), c_ptr(sfqt.ptr), c_ptr(dot_fp8.ptr), c_ptr(sfdot.ptr),
            c_ptr(lse.ptr), c_ptr(delta.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(dk_out.ptr), c_ptr(dv_out.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=94208,
    )


def launch_bf16_fwd(
    ctx: ExecContext,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, sink: GpuTensor | None,
    out: GpuTensor, lse: GpuTensor,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    dk_p, dv_p, bk_f, _, _ = bf16_bucket(D_k, D_v)
    smem = (64 * dk_p + 2 * bk_f * dk_p + 2 * bk_f * dv_p) * 2
    fn = ctx.get_csrc_fn(CU_ATTN_BF16_FWD, f"mt_attn_bf16_fwd_{dk_p}_{dv_p}")
    ctx.drv.launch(
        fn, (cdiv(T, 64) * H_q, 1, 1), (128, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(out.ptr), c_ptr(lse.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=smem,
    )


def launch_bf16_bwd(
    ctx: ExecContext,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, dy: GpuTensor,
    lse: GpuTensor, delta: GpuTensor,
    dq_out: GpuTensor, dk_out: GpuTensor, dv_out: GpuTensor,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    dk_p, dv_p, _, stg_dq, tag = bf16_bucket(D_k, D_v)
    smem_dq = (64 * dk_p + 64 * dv_p + stg_dq * (32 * dk_p + 32 * dv_p)) * 2
    fn_dq = ctx.get_csrc_fn(CU_ATTN_BF16_BWD_DQ, f"mt_attn_bf16_bwd_dq_{dk_p}_{dv_p}")
    drv.launch(
        fn_dq, (cdiv(T, 64) * H_q, 1, 1), (128, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr), c_ptr(dy.ptr),
            c_ptr(lse.ptr), c_ptr(delta.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=smem_dq,
    )
    bk_kv, wd_kv, stg_kv, nthr_kv = _BF16_DKV_CFG[tag]
    smem_dkv = (
        (bk_kv * dk_p + bk_kv * dv_p + stg_kv * (32 * dk_p + 32 * dv_p)) * 2
        + stg_kv * 32 * 8
        + ((bk_kv // 16) * 2 * 2 * 32 * 16 if wd_kv == 2 else 0)
    )
    fn_dkv = ctx.get_csrc_fn(CU_ATTN_BF16_BWD_DKV, f"mt_attn_bf16_bwd_dkv_{dk_p}_{dv_p}")
    drv.launch(
        fn_dkv, (cdiv(T, bk_kv) * H_k, 1, 1), (nthr_kv, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr), c_ptr(dy.ptr),
            c_ptr(lse.ptr), c_ptr(delta.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(dk_out.ptr), c_ptr(dv_out.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=smem_dkv,
    )
