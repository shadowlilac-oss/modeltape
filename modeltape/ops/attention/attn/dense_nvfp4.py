"""NVFP4 dense, 4:8-sparse, QAT, MLA-192, and D256 Flex-Attention launchers."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    CU_ATTN_META,
    CU_ATTN_NVFP4_BWD_D256_DKV,
    CU_ATTN_NVFP4_BWD_DKV_D128,
    CU_ATTN_NVFP4_BWD_DQ_D128,
    CU_ATTN_NVFP4_BWD_DQ_WIDE,
    CU_ATTN_NVFP4_BWD_MLA_DK,
    CU_ATTN_NVFP4_BWD_MLA_DV,
    CU_ATTN_NVFP4_FWD_D128,
    CU_ATTN_NVFP4_FWD_WIDE,
    CU_ATTN_NVFP4_SP_BWD_DKV_D128,
    CU_ATTN_NVFP4_SP_BWD_DQ_D128,
    CU_ATTN_NVFP4_SP_FWD_D128,
    SM121A_NUM_SMS,
    nvfp4_dense_bucket,
)
from .pack import launch_pack_nvfp4


def launch_nvfp4_fwd(
    ctx: ExecContext, node: Node, mode: str,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, sink: GpuTensor | None,
    out: GpuTensor, lse: GpuTensor, out_id: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    bkt = nvfp4_dense_bucket(D_k, D_v, mode)
    has_bwd = (out_id, "qt_fp4") in ctx.aux

    if bkt in ("d64", "d128"):
        d_pad = 64 if bkt == "d64" else 128
        is_sp = mode == "nvfp4_sp"
        q_fp4, sfq = ctx.get_aux(out_id, "q_fp4"), ctx.get_aux(out_id, "sfq")
        k_fp4, sfk = ctx.get_aux(out_id, "k_fp4"), ctx.get_aux(out_id, "sfk")
        vt_fp4, sfvt = ctx.get_scratch(node.id, "vt_fp4"), ctx.get_scratch(node.id, "sfvt")
        skip_qk = bool(node.attrs.get("_skip_qk_pack", False))
        if has_bwd:
            qt_fp4, sfqt = ctx.get_aux(out_id, "qt_fp4"), ctx.get_aux(out_id, "sfqt")
            kt_fp4, sfkt = ctx.get_aux(out_id, "kt_fp4"), ctx.get_aux(out_id, "sfkt")
            v_fp4, sfv = ctx.get_aux(out_id, "v_fp4"), ctx.get_aux(out_id, "sfv")
            pk_rt = "mt_attn_pack_nvfp4_rt_sp4_128x128" if is_sp else f"mt_attn_pack_nvfp4_rt_128x{d_pad}"
            if not skip_qk:
                launch_pack_nvfp4(ctx, pk_rt, q, q_fp4, sfq, None, None, qt_fp4, sfqt, T, H_q, D_k, 128, d_pad, True, stream)
                launch_pack_nvfp4(ctx, pk_rt, k, k_fp4, sfk, None, None, kt_fp4, sfkt, T, H_k, D_k, 128, d_pad, True, stream)
            launch_pack_nvfp4(ctx, pk_rt, v, v_fp4, sfv, None, None, vt_fp4, sfvt, T, H_k, D_v, 128, d_pad, True, stream)
        else:
            pk_r = f"mt_attn_pack_nvfp4_r_128x{d_pad}"
            if not skip_qk:
                launch_pack_nvfp4(ctx, pk_r, q, q_fp4, sfq, None, None, None, None, T, H_q, D_k, 128, d_pad, False, stream)
                launch_pack_nvfp4(ctx, pk_r, k, k_fp4, sfk, None, None, None, None, T, H_k, D_k, 128, d_pad, False, stream)
            v_pk = "mt_attn_pack_nvfp4_t_sp4_128x128" if is_sp else f"mt_attn_pack_nvfp4_t_128x{d_pad}"
            launch_pack_nvfp4(ctx, v_pk, v, None, None, None, None, vt_fp4, sfvt, T, H_k, D_v, 128, d_pad, True, stream)

        cu = CU_ATTN_NVFP4_SP_FWD_D128 if is_sp else CU_ATTN_NVFP4_FWD_D128
        fn_name = (
            "mt_attn_nvfp4_sp_fwd_d128" if is_sp
            else (f"mt_attn_nvfp4_fwd_{bkt}_qat" if mode == "nvfp4_qat" else f"mt_attn_nvfp4_fwd_{bkt}_fast")
        )
        fn = ctx.get_csrc_fn(cu, fn_name)
        n_work_q = cdiv(T, 128) * H_q
        drv.launch(
            fn, (min(n_work_q, SM121A_NUM_SMS), 1, 1), (384, 1, 1),
            [
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(k_fp4.ptr), c_ptr(sfk.ptr),
                c_ptr(vt_fp4.ptr), c_ptr(sfvt.ptr),
                c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(out.ptr), c_ptr(lse.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, smem_bytes=(32384 if bkt == "d64" else (63104 if is_sp else 64640)),
        )
        return

    if bkt == "mla192":
        q_fp4, sfq = ctx.get_aux(out_id, "q_fp4"), ctx.get_aux(out_id, "sfq")
        q_fp8, sfq8 = ctx.get_aux(out_id, "q_fp8"), ctx.get_aux(out_id, "sfq8")
        k_fp4, sfk = ctx.get_aux(out_id, "k_fp4"), ctx.get_aux(out_id, "sfk")
        k_fp8, sfk8 = ctx.get_aux(out_id, "k_fp8"), ctx.get_aux(out_id, "sfk8")
        vt_fp4, sfvt = ctx.get_scratch(node.id, "vt_fp4"), ctx.get_scratch(node.id, "sfvt")
        if has_bwd:
            qt_fp4, sfqt = ctx.get_aux(out_id, "qt_fp4"), ctx.get_aux(out_id, "sfqt")
            kt128_fp4, sfkt128 = ctx.get_aux(out_id, "kt128_fp4"), ctx.get_aux(out_id, "sfkt128")
            v128_fp4, sfv128 = ctx.get_aux(out_id, "v128_fp4"), ctx.get_aux(out_id, "sfv128")
            launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_rt_64x192_t64", q, q_fp4, sfq, q_fp8, sfq8, qt_fp4, sfqt, T, H_q, D_k, 64, 192, True, stream)
            launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_rt_128x192_t64", k, k_fp4, sfk, k_fp8, sfk8, kt128_fp4, sfkt128, T, H_k, D_k, 128, 192, True, stream)
            launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_rt_128x128", v, v128_fp4, sfv128, None, None, vt_fp4, sfvt, T, H_k, D_v, 128, 128, True, stream)
        else:
            launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_r_64x192_t64", q, q_fp4, sfq, q_fp8, sfq8, None, None, T, H_q, D_k, 64, 192, False, stream)
            launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_r_128x192_t64", k, k_fp4, sfk, k_fp8, sfk8, None, None, T, H_k, D_k, 128, 192, False, stream)
            launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_t_128x128", v, None, None, None, None, vt_fp4, sfvt, T, H_k, D_v, 128, 128, True, stream)
        fn = ctx.get_csrc_fn(CU_ATTN_NVFP4_FWD_WIDE, "mt_attn_nvfp4_fwd_mla192")
        drv.launch(
            fn, (cdiv(T, 64) * H_q, 1, 1), (384, 1, 1),
            [
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(q_fp8.ptr), c_ptr(sfq8.ptr),
                c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(k_fp8.ptr), c_ptr(sfk8.ptr),
                c_ptr(vt_fp4.ptr), c_ptr(sfvt.ptr),
                c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(out.ptr), c_ptr(lse.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, smem_bytes=87168,
        )
        return

    # d256
    q_fp4, sfq = ctx.get_aux(out_id, "q_fp4"), ctx.get_aux(out_id, "sfq")
    k_fp4, sfk = ctx.get_aux(out_id, "k_fp4"), ctx.get_aux(out_id, "sfk")
    vt_fp4, sfvt = ctx.get_scratch(node.id, "vt_fp4"), ctx.get_scratch(node.id, "sfvt")
    if has_bwd:
        qt_fp4, sfqt = ctx.get_aux(out_id, "qt_fp4"), ctx.get_aux(out_id, "sfqt")
        launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_rt_64x256", q, q_fp4, sfq, None, None, qt_fp4, sfqt, T, H_q, D_k, 64, 256, True, stream)
    else:
        launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_r_64x256", q, q_fp4, sfq, None, None, None, None, T, H_q, D_k, 64, 256, False, stream)
    launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_r_128x256", k, k_fp4, sfk, None, None, None, None, T, H_k, D_k, 128, 256, False, stream)
    launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_t_128x256", v, None, None, None, None, vt_fp4, sfvt, T, H_k, D_v, 128, 256, True, stream)
    fn = ctx.get_csrc_fn(CU_ATTN_NVFP4_FWD_WIDE, "mt_attn_nvfp4_fwd_d256")
    drv.launch(
        fn, (cdiv(T, 64) * H_q, 1, 1), (384, 1, 1),
        [
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(0), c_ptr(0),
            c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(0), c_ptr(0),
            c_ptr(vt_fp4.ptr), c_ptr(sfvt.ptr),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(out.ptr), c_ptr(lse.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=90240,
    )


def launch_nvfp4_bwd(
    ctx: ExecContext, node: Node, mode: str,
    k: GpuTensor, v: GpuTensor, dy: GpuTensor, fwd_out: GpuTensor,
    sink: GpuTensor | None, lse: GpuTensor, delta: GpuTensor,
    dsink_f32: GpuTensor | None, dsink_out: GpuTensor | None,
    dq_out: GpuTensor, dk_out: GpuTensor, dv_out: GpuTensor, fwd_oid: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    bkt = nvfp4_dense_bucket(D_k, D_v, mode)
    do_scale = ctx.get_scratch(node.id, "do_scale")
    fn_sc = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_do_scale_bf16")
    drv.launch(fn_sc, (1, 1, 1), (256, 1, 1), [c_ptr(dy.ptr), c_ptr(do_scale.ptr), c_i64(T * H_q * D_v)], stream)

    if bkt in ("d64", "d128"):
        d_pad = 64 if bkt == "d64" else 128
        is_sp = mode == "nvfp4_sp"
        q_fp4, sfq = ctx.get_aux(fwd_oid, "q_fp4"), ctx.get_aux(fwd_oid, "sfq")
        k_fp4, sfk = ctx.get_aux(fwd_oid, "k_fp4"), ctx.get_aux(fwd_oid, "sfk")
        qt_fp4, sfqt = ctx.get_aux(fwd_oid, "qt_fp4"), ctx.get_aux(fwd_oid, "sfqt")
        v_fp4, sfv = ctx.get_aux(fwd_oid, "v_fp4"), ctx.get_aux(fwd_oid, "sfv")
        kt_fp4, sfkt = ctx.get_aux(fwd_oid, "kt_fp4"), ctx.get_aux(fwd_oid, "sfkt")
        do_fp4, sfdo = ctx.get_scratch(node.id, "do_fp4"), ctx.get_scratch(node.id, "sfdo")
        dot_fp4, sfdot = ctx.get_scratch(node.id, "dot_fp4"), ctx.get_scratch(node.id, "sfdot")

        pk_rt = "mt_attn_pack_nvfp4_rt_sp4_128x128" if is_sp else f"mt_attn_pack_nvfp4_rt_128x{d_pad}"
        launch_pack_nvfp4(
            ctx, pk_rt, dy, do_fp4, sfdo, None, None, dot_fp4, sfdot,
            T, H_q, D_v, 128, d_pad, True, stream,
            o_in=fwd_out, lse=lse, sink=sink, delta=delta, dsink_f32=dsink_f32, do_scale=do_scale,
        )
        if dsink_f32 is not None and dsink_out is not None:
            ctx.cast_f32_to_bf16(dsink_f32, dsink_out, stream)

        cu_dq = CU_ATTN_NVFP4_SP_BWD_DQ_D128 if is_sp else CU_ATTN_NVFP4_BWD_DQ_D128
        fn_dq = ctx.get_csrc_fn(cu_dq, "mt_attn_nvfp4_sp_bwd_dq_d128" if is_sp else f"mt_attn_nvfp4_bwd_dq_{bkt}")
        drv.launch(
            fn_dq, (cdiv(T, 128) * H_q, 1, 1), (384, 1, 1),
            [
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
                c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(v_fp4.ptr), c_ptr(sfv.ptr),
                c_ptr(kt_fp4.ptr), c_ptr(sfkt.ptr), c_ptr(lse.ptr), c_ptr(delta.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                c_ptr(do_scale.ptr),
            ],
            stream, smem_bytes=(41600 if bkt == "d64" else (81536 if is_sp else 83072)),
        )
        cu_dkv = CU_ATTN_NVFP4_SP_BWD_DKV_D128 if is_sp else CU_ATTN_NVFP4_BWD_DKV_D128
        fn_dkv = ctx.get_csrc_fn(cu_dkv, "mt_attn_nvfp4_sp_bwd_dkv_d128" if is_sp else f"mt_attn_nvfp4_bwd_dkv_{bkt}")
        drv.launch(
            fn_dkv, (cdiv(T, 128) * H_k, 1, 1), (384, 1, 1),
            [
                c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(v_fp4.ptr), c_ptr(sfv.ptr),
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
                c_ptr(qt_fp4.ptr), c_ptr(sfqt.ptr), c_ptr(dot_fp4.ptr), c_ptr(sfdot.ptr),
                c_ptr(lse.ptr), c_ptr(delta.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(dk_out.ptr), c_ptr(dv_out.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                c_ptr(do_scale.ptr),
            ],
            stream, smem_bytes=(55424 if bkt == "d64" else 100480),
        )
        return

    if bkt == "mla192":
        q_fp4, sfq = ctx.get_aux(fwd_oid, "q_fp4"), ctx.get_aux(fwd_oid, "sfq")
        q_fp8, sfq8 = ctx.get_aux(fwd_oid, "q_fp8"), ctx.get_aux(fwd_oid, "sfq8")
        k128_fp4, sfk128 = ctx.get_aux(fwd_oid, "k_fp4"), ctx.get_aux(fwd_oid, "sfk")
        k128_fp8, sfk128_8 = ctx.get_aux(fwd_oid, "k_fp8"), ctx.get_aux(fwd_oid, "sfk8")
        qt_fp4, sfqt = ctx.get_aux(fwd_oid, "qt_fp4"), ctx.get_aux(fwd_oid, "sfqt")
        v128_fp4, sfv128 = ctx.get_aux(fwd_oid, "v128_fp4"), ctx.get_aux(fwd_oid, "sfv128")
        kt128_fp4, sfkt128 = ctx.get_aux(fwd_oid, "kt128_fp4"), ctx.get_aux(fwd_oid, "sfkt128")
        do_fp4, sfdo = ctx.get_scratch(node.id, "do_fp4"), ctx.get_scratch(node.id, "sfdo")
        dot_fp4, sfdot = ctx.get_scratch(node.id, "dot_fp4"), ctx.get_scratch(node.id, "sfdot")

        launch_pack_nvfp4(
            ctx, "mt_attn_pack_nvfp4_rt_64x128", dy, do_fp4, sfdo, None, None, dot_fp4, sfdot,
            T, H_q, D_v, 64, 128, True, stream,
            o_in=fwd_out, lse=lse, sink=sink, delta=delta, dsink_f32=dsink_f32, do_scale=do_scale,
        )
        if dsink_f32 is not None and dsink_out is not None:
            ctx.cast_f32_to_bf16(dsink_f32, dsink_out, stream)

        fn_dq = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_DQ_WIDE, "mt_attn_nvfp4_bwd_dq_mla192")
        drv.launch(
            fn_dq, (cdiv(T, 64) * H_q, 1, 1), (384, 1, 1),
            [
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(q_fp8.ptr), c_ptr(sfq8.ptr),
                c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
                c_ptr(k128_fp4.ptr), c_ptr(sfk128.ptr), c_ptr(k128_fp8.ptr), c_ptr(sfk128_8.ptr),
                c_ptr(v128_fp4.ptr), c_ptr(sfv128.ptr), c_ptr(kt128_fp4.ptr), c_ptr(sfkt128.ptr),
                c_ptr(lse.ptr), c_ptr(delta.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                c_ptr(do_scale.ptr),
            ],
            stream, smem_bytes=98432,
        )
        fn_dk = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_MLA_DK, "mt_attn_nvfp4_bwd_dk_mla192")
        drv.launch(
            fn_dk, (cdiv(T, 128) * H_k, 1, 1), (384, 1, 1),
            [
                c_ptr(k128_fp4.ptr), c_ptr(sfk128.ptr), c_ptr(k128_fp8.ptr), c_ptr(sfk128_8.ptr),
                c_ptr(v128_fp4.ptr), c_ptr(sfv128.ptr),
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(q_fp8.ptr), c_ptr(sfq8.ptr),
                c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
                c_ptr(qt_fp4.ptr), c_ptr(sfqt.ptr),
                c_ptr(lse.ptr), c_ptr(delta.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dk_out.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                c_ptr(do_scale.ptr),
            ],
            stream, smem_bytes=93824,
        )
        fn_dv = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_MLA_DV, "mt_attn_nvfp4_bwd_dv_mla192")
        drv.launch(
            fn_dv, (cdiv(T, 128) * H_k, 1, 1), (384, 1, 1),
            [
                c_ptr(k128_fp4.ptr), c_ptr(sfk128.ptr), c_ptr(k128_fp8.ptr), c_ptr(sfk128_8.ptr),
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(q_fp8.ptr), c_ptr(sfq8.ptr),
                c_ptr(dot_fp4.ptr), c_ptr(sfdot.ptr),
                c_ptr(lse.ptr), c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dv_out.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                c_ptr(do_scale.ptr),
            ],
            stream, smem_bytes=41600,
        )
        return

    # d256
    q_fp4, sfq = ctx.get_aux(fwd_oid, "q_fp4"), ctx.get_aux(fwd_oid, "sfq")
    qt_fp4, sfqt = ctx.get_aux(fwd_oid, "qt_fp4"), ctx.get_aux(fwd_oid, "sfqt")
    do_fp4, sfdo = ctx.get_scratch(node.id, "do_fp4"), ctx.get_scratch(node.id, "sfdo")
    dot_fp4, sfdot = ctx.get_scratch(node.id, "dot_fp4"), ctx.get_scratch(node.id, "sfdot")
    k64_fp4, sfk64 = ctx.get_scratch(node.id, "k64_fp4"), ctx.get_scratch(node.id, "sfk64")
    kt64_fp4, sfkt64 = ctx.get_scratch(node.id, "kt64_fp4"), ctx.get_scratch(node.id, "sfkt64")
    v64_fp4, sfv64 = ctx.get_scratch(node.id, "v64_fp4"), ctx.get_scratch(node.id, "sfv64")

    launch_pack_nvfp4(
        ctx, "mt_attn_pack_nvfp4_rt_64x256", dy, do_fp4, sfdo, None, None, dot_fp4, sfdot,
        T, H_q, D_v, 64, 256, True, stream,
        o_in=fwd_out, lse=lse, sink=sink, delta=delta, dsink_f32=dsink_f32, do_scale=do_scale,
    )
    if dsink_f32 is not None and dsink_out is not None:
        ctx.cast_f32_to_bf16(dsink_f32, dsink_out, stream)
    launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_rt_64x256", k, k64_fp4, sfk64, None, None, kt64_fp4, sfkt64, T, H_k, D_k, 64, 256, True, stream)
    launch_pack_nvfp4(ctx, "mt_attn_pack_nvfp4_r_64x256", v, v64_fp4, sfv64, None, None, None, None, T, H_k, D_v, 64, 256, False, stream)

    fn_dq = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_DQ_WIDE, "mt_attn_nvfp4_bwd_dq_d256")
    drv.launch(
        fn_dq, (cdiv(T, 64) * H_q, 1, 1), (384, 1, 1),
        [
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(0), c_ptr(0),
            c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
            c_ptr(k64_fp4.ptr), c_ptr(sfk64.ptr), c_ptr(0), c_ptr(0),
            c_ptr(v64_fp4.ptr), c_ptr(sfv64.ptr), c_ptr(kt64_fp4.ptr), c_ptr(sfkt64.ptr),
            c_ptr(lse.ptr), c_ptr(delta.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            c_ptr(do_scale.ptr),
        ],
        stream, smem_bytes=88192,
    )
    fn_dkv = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_D256_DKV, "mt_attn_nvfp4_bwd_dkv_d256")
    drv.launch(
        fn_dkv, (cdiv(T, 64) * H_k, 1, 1), (384, 1, 1),
        [
            c_ptr(k64_fp4.ptr), c_ptr(sfk64.ptr), c_ptr(0), c_ptr(0),
            c_ptr(v64_fp4.ptr), c_ptr(sfv64.ptr),
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(0), c_ptr(0),
            c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
            c_ptr(qt_fp4.ptr), c_ptr(sfqt.ptr), c_ptr(dot_fp4.ptr), c_ptr(sfdot.ptr),
            c_ptr(lse.ptr), c_ptr(delta.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(dk_out.ptr), c_ptr(dv_out.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            c_ptr(do_scale.ptr),
        ],
        stream, smem_bytes=100480,
    )
