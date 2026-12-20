"""NVFP4 dense, 4:8-sparse, QAT, MLA-192, and D256 Flex-Attention launchers."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    CU_ATTN_NVFP4_BWD_DKV_D128,
    CU_ATTN_NVFP4_BWD_DKV_D256,
    CU_ATTN_NVFP4_BWD_DKV_MLA192,
    CU_ATTN_NVFP4_BWD_DQ_D128,
    CU_ATTN_NVFP4_BWD_DQ_D256,
    CU_ATTN_NVFP4_BWD_DQ_MLA192,
    CU_ATTN_NVFP4_FWD_D128,
    CU_ATTN_NVFP4_FWD_D128_ASYM,
    CU_ATTN_NVFP4_FWD_D128_OQUANT,
    CU_ATTN_NVFP4_FWD_D256,
    CU_ATTN_NVFP4_FWD_MLA192,
    CU_ATTN_NVFP4_SP_BWD_DKV_D128,
    CU_ATTN_NVFP4_SP_BWD_DQ_D128,
    CU_ATTN_NVFP4_SP_FWD_D128,
    SM121A_NUM_SMS,
    nvfp4_d256_dv_pad,
    nvfp4_dense_bucket,
    nvfp4_narrow_dims,
    nvfp4_wide_dims,
)
from .dense_nvfp4_wide import launch_nvfp4_bwd_wide, launch_nvfp4_fwd_wide
from .oquant import fused_oq_tail_args, launch_fused_oq_amax, prep_fused_oq_before_pack
from .pack import (
    launch_pack_do_nvfp4_d256_fast,
    launch_pack_do_nvfp4_fast,
    launch_pack_qkv_nvfp4_d256_fast,
    launch_pack_qkv_nvfp4_fast,
    launch_pack_qkv_nvfp4_mla192_fast,
)
from .prepare_attn import get_attn_workspace


def _smem_nvfp4_fwd(dk_pad: int, dv_pad: int, bq: int, n_stg: int) -> int:
    row_bk, sf_bk = dk_pad // 2, (4 if dk_pad == 64 else 8)
    off_sk = (bq * (row_bk + sf_bk) + 127) & ~127
    stg_b = 128 * (row_bk + sf_bk) + dv_pad * 72
    off_mbar = off_sk + n_stg * stg_b
    return ((off_mbar + 16 + n_stg * 16 + 15) & ~15) + 128


def _smem_nvfp4_bwd_dq(dk_pad: int, dv_pad: int, bq: int, n_stg: int) -> int:
    row_bk, sf_bk = dk_pad // 2, (4 if dk_pad == 64 else 8)
    row_bv, sf_bv = dv_pad // 2, (4 if dv_pad == 64 else 8)
    off_sk = (bq * (row_bk + row_bv + sf_bk + sf_bv) + 127) & ~127
    stg_b = 128 * (row_bk + row_bv + sf_bk + sf_bv) + dk_pad * 72
    off_mbar = off_sk + n_stg * stg_b
    sc_b = 8192 if bq == 128 else 0
    return ((off_mbar + 16 + n_stg * 16 + 15) & ~15) + 128 + sc_b


def _smem_nvfp4_bwd_dkv(dk_pad: int, dv_pad: int, bk: int) -> int:
    row_bk, sf_bk = dk_pad // 2, (4 if dk_pad == 64 else 8)
    row_bv, sf_bv = dv_pad // 2, (4 if dv_pad == 64 else 8)
    off_sq = (bk * (row_bk + row_bv + sf_bk + sf_bv) + 127) & ~127
    stg_b = 128 * (row_bk + row_bv + sf_bk + sf_bv + 8) + (dk_pad + dv_pad) * 72
    off_mbar = off_sq + 2 * stg_b
    return ((off_mbar + 80 + 15) & ~15) + 128


def _nvfp4_bwd_ws(
    ctx: ExecContext, stream: ctypes.c_void_p, bkt: str, mode: str, T: int, H_q: int,
    D_k: int = 0, D_v: int = 0,
) -> tuple[GpuTensor, GpuTensor, GpuTensor, GpuTensor, GpuTensor, GpuTensor, int]:
    """Fetch shared per-stream NVFP4 backward scratch workspace views."""
    if bkt in ("d64", "d96", "d128"):
        _, dv_pad, _ = nvfp4_narrow_dims(D_k, D_v, mode)
        row_b, sf_b = dv_pad // 2, (4 if dv_pad == 64 else 8)
        n_qt = cdiv(T, 128)
        t_pad = n_qt * 128
        sft_b = 4 if mode == "nvfp4_sp" else 8
        do_sh, sfdo_sh = (H_q * n_qt * 128, row_b), (H_q * n_qt * 128, sf_b)
        dot_sh, sfdot_sh = (H_q * n_qt * dv_pad, 64), (H_q * n_qt * dv_pad, sft_b)
    elif bkt == "mla192":
        n_qt = cdiv(T, 128)
        t_pad = n_qt * 128
        do_sh, sfdo_sh = (H_q * n_qt * 128, 64), (H_q * n_qt * 128, 8)
        dot_sh, sfdot_sh = (H_q * n_qt * 2 * 128, 32), (H_q * n_qt * 2 * 128, 4)
    elif bkt == "d256":
        n_qt = cdiv(T, 64)
        t_pad = n_qt * 64
        do_sh, sfdo_sh = (H_q * n_qt * 64, 128), (H_q * n_qt * 64, 16)
        dot_sh, sfdot_sh = (H_q * n_qt * 256, 32), (H_q * n_qt * 256, 4)
    else:
        n_qt = cdiv(T, 64)
        t_pad = n_qt * 64
        _, dv_pad, _ = nvfp4_wide_dims(D_k, D_v)
        do_sh, sfdo_sh = (H_q * n_qt * 64, dv_pad // 2), (H_q * n_qt * 64, dv_pad // 16)
        dot_sh, sfdot_sh = (H_q * n_qt * dv_pad, 32), (H_q * n_qt * dv_pad, 4)
    return (
        get_attn_workspace(ctx, stream, "do_fp4", do_sh, "u8"),
        get_attn_workspace(ctx, stream, "sfdo", sfdo_sh, "u8"),
        get_attn_workspace(ctx, stream, "dot_fp4", dot_sh, "u8"),
        get_attn_workspace(ctx, stream, "sfdot", sfdot_sh, "u8"),
        get_attn_workspace(ctx, stream, "ld_ht", (H_q, t_pad, 2), "f32"),
        get_attn_workspace(ctx, stream, "do_exp_tile", (H_q, n_qt), "u8"),
        t_pad,
    )


def _nvfp4_fwd_l2_hygiene(
    ctx: ExecContext,
    stream: ctypes.c_void_p,
    vt_fp4: GpuTensor,
    sfvt: GpuTensor,
) -> None:
    # Discard dead transposed-V scratch (CCTL.E.RML2); skip demoting persistent k_fp4/sfk
    # (GB10 ablation showed CCTL.E.DML2 on compact NVFP4 KV regresses f+b by +26..+79 us).
    ctx.l2_discard_multi((vt_fp4, sfvt), stream, pdl=True)


def _smem_nvfp4_fwd_d256(dv_pad: int, has_oq: bool) -> int:
    return 88064 if dv_pad == 128 else 92672


def _launch_nvfp4_fwd_d256(
    ctx: ExecContext, node: Node, mode: str, has_bwd: bool,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, sink: GpuTensor | None,
    out: GpuTensor, lse: GpuTensor, out_id: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    dv_pad = nvfp4_d256_dv_pad(D_v)
    tag = "d256_v128" if dv_pad == 128 else "d256"
    bq = 128
    n_t64 = cdiv(T, 64)
    q_fp4, sfq = ctx.get_aux(out_id, "q_fp4"), ctx.get_aux(out_id, "sfq")
    k_fp4, sfk = ctx.get_aux(out_id, "k_fp4"), ctx.get_aux(out_id, "sfk")
    vt_fp4 = get_attn_workspace(ctx, stream, "vt_fp4", (H_k * n_t64 * dv_pad, 32), "u8")
    sfvt = get_attn_workspace(ctx, stream, "sfvt", (H_k * n_t64 * dv_pad, 4), "u8")
    skip_qk = bool(node.attrs.get("_skip_qk_pack", False))
    if has_bwd:
        qt_fp4, sfqt = ctx.get_aux(out_id, "qt_fp4"), ctx.get_aux(out_id, "sfqt")
        kt_fp4, sfkt = ctx.get_aux(out_id, "kt_fp4"), ctx.get_aux(out_id, "sfkt")
        v_fp4, sfv = ctx.get_aux(out_id, "v_fp4"), ctx.get_aux(out_id, "sfv")
    else:
        qt_fp4 = sfqt = kt_fp4 = sfkt = v_fp4 = sfv = None

    o_q_ptr, o_sf_ptr, o_sp_ptr, o_inv_d_ptr, K_pad_o, tm_o, q_sfx, qmode, K_o = prep_fused_oq_before_pack(
        ctx, node, T, bq, stream,
    )
    if skip_qk:
        pk_nm = f"mt_attn_pack_v_nvfp4_{tag}" if has_bwd else f"mt_attn_pack_v_fwd_nvfp4_{tag}"
        launch_pack_qkv_nvfp4_d256_fast(
            ctx, pk_nm, None, None, v,
            None, None, None, None,
            None, None, None, None,
            v_fp4, sfv, vt_fp4, sfvt,
            T, H_q, H_k, D_k, D_v, stream, v_only=True, dv_pad=dv_pad,
        )
    else:
        pk_nm = f"mt_attn_pack_qkv_nvfp4_{tag}" if has_bwd else f"mt_attn_pack_qkv_fwd_nvfp4_{tag}"
        launch_pack_qkv_nvfp4_d256_fast(
            ctx, pk_nm, q, k, v,
            q_fp4, sfq, qt_fp4, sfqt,
            k_fp4, sfk, kt_fp4, sfkt,
            v_fp4, sfv, vt_fp4, sfvt,
            T, H_q, H_k, D_k, D_v, stream, dv_pad=dv_pad,
        )
    launch_fused_oq_amax(ctx, v, o_inv_d_ptr, o_sp_ptr, qmode, K_o, stream)
    fn_nm = f"mt_attn_nvfp4_fwd_{tag}_qat" if mode == "nvfp4_qat" else f"mt_attn_nvfp4_fwd_{tag}_fast"
    smem_b = _smem_nvfp4_fwd_d256(dv_pad, bool(q_sfx))
    drv.launch(
        ctx.get_csrc_fn(CU_ATTN_NVFP4_FWD_D256, fn_nm + q_sfx), (cdiv(T, bq) * H_q, 1, 1), (384, 1, 1),
        [
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(k_fp4.ptr), c_ptr(sfk.ptr),
            c_ptr(vt_fp4.ptr), c_ptr(sfvt.ptr),
            c_ptr(sink.ptr if sink is not None else 0),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(out.ptr), c_ptr(lse.ptr),
            c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            *fused_oq_tail_args(o_q_ptr, o_sf_ptr, o_sp_ptr, o_inv_d_ptr, K_pad_o, tm_o),
        ],
        stream, smem_bytes=smem_b, pdl=True,
    )
    _nvfp4_fwd_l2_hygiene(ctx, stream, vt_fp4, sfvt)


def _launch_nvfp4_bwd_d256(
    ctx: ExecContext, dy: GpuTensor, fwd_out: GpuTensor, sink: GpuTensor | None,
    lse: GpuTensor, dsink_f32: GpuTensor | None,
    dq_out: GpuTensor, dk_out: GpuTensor, dv_out: GpuTensor, fwd_oid: int,
    do_fp4: GpuTensor, sfdo: GpuTensor, dot_fp4: GpuTensor, sfdot: GpuTensor,
    ld_ht: GpuTensor, do_exp: GpuTensor, t_pad: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    dv_pad = nvfp4_d256_dv_pad(D_v)
    q_fp4, sfq = ctx.get_aux(fwd_oid, "q_fp4"), ctx.get_aux(fwd_oid, "sfq")
    k_fp4, sfk = ctx.get_aux(fwd_oid, "k_fp4"), ctx.get_aux(fwd_oid, "sfk")
    qt_fp4, sfqt = ctx.get_aux(fwd_oid, "qt_fp4"), ctx.get_aux(fwd_oid, "sfqt")
    kt_fp4, sfkt = ctx.get_aux(fwd_oid, "kt_fp4"), ctx.get_aux(fwd_oid, "sfkt")
    v_fp4, sfv = ctx.get_aux(fwd_oid, "v_fp4"), ctx.get_aux(fwd_oid, "sfv")

    base_ctas = cdiv(T, 64) * H_k
    can_split = (D_k & 7) == 0 and (D_v & 7) == 0 and ((dk_out.ptr | dv_out.ptr) & 15) == 0
    n_splits = 1
    if can_split and base_ctas > 0 and base_ctas < 2 * SM121A_NUM_SMS:
        n_qt_act = cdiv(T, 64) if window_size <= 0 else min(cdiv(T, 64), cdiv(window_size, 64) + 1)
        est_steps = (H_q // H_k) * max(1, (n_qt_act + 1) // 2 if causal else n_qt_act)
        if est_steps >= 16:
            n_splits = min(8, max(1, cdiv(4 * SM121A_NUM_SMS, base_ctas)), max(1, est_steps // 16))
    if n_splits > 1:
        drv.memset_async(dk_out.ptr, 0, dk_out.nbytes, stream)
        drv.memset_async(dv_out.ptr, 0, dv_out.nbytes, stream)

    launch_pack_do_nvfp4_d256_fast(
        ctx, dy, fwd_out, lse, sink,
        do_fp4, sfdo, dot_fp4, sfdot, ld_ht, dsink_f32, do_exp,
        T, t_pad, H_q, D_v, stream, dv_pad=dv_pad,
    )
    dq_nm = "mt_attn_nvfp4_bwd_dq_d256_v128" if dv_pad == 128 else "mt_attn_nvfp4_bwd_dq_d256"
    fn_dq = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_DQ_D256, dq_nm)
    drv.launch(
        fn_dq, (cdiv(T, 128) * H_q, 1, 1), (384, 1, 1),
        [
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
            c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(v_fp4.ptr), c_ptr(sfv.ptr),
            c_ptr(kt_fp4.ptr), c_ptr(sfkt.ptr), c_ptr(ld_ht.ptr), c_ptr(do_exp.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=(84176 if dv_pad == 128 else 100560), pdl=True,
    )
    dkv_nm = "mt_attn_nvfp4_bwd_dkv_d256_v128" if dv_pad == 128 else "mt_attn_nvfp4_bwd_dkv_d256"
    fn_dkv = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_DKV_D256, dkv_nm)
    drv.launch(
        fn_dkv, (base_ctas * n_splits, 1, 1), (384, 1, 1),
        [
            c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(v_fp4.ptr), c_ptr(sfv.ptr),
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
            c_ptr(qt_fp4.ptr), c_ptr(sfqt.ptr), c_ptr(dot_fp4.ptr), c_ptr(sfdot.ptr),
            c_ptr(ld_ht.ptr), c_ptr(do_exp.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(dk_out.ptr), c_ptr(dv_out.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap), c_i32(n_splits),
        ],
        stream, smem_bytes=(95712 if dv_pad == 128 else 98160), pdl=True,
    )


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

    if bkt in ("d64", "d96", "d128"):
        dk_pad, dv_pad, tag = nvfp4_narrow_dims(D_k, D_v, mode)
        is_asym = dk_pad != dv_pad
        bq = 64 if bkt == "d64" else 128
        nt = 256 if bkt == "d64" else 384
        is_sp = mode == "nvfp4_sp"
        n_kt = cdiv(T, 128)
        sfvt_b = 4 if is_sp else 8
        q_fp4, sfq = ctx.get_aux(out_id, "q_fp4"), ctx.get_aux(out_id, "sfq")
        k_fp4, sfk = ctx.get_aux(out_id, "k_fp4"), ctx.get_aux(out_id, "sfk")
        vt_fp4 = get_attn_workspace(ctx, stream, "vt_fp4", (H_k * n_kt * dv_pad, 64), "u8")
        sfvt = get_attn_workspace(ctx, stream, "sfvt", (H_k * n_kt * dv_pad, sfvt_b), "u8")
        skip_qk = bool(node.attrs.get("_skip_qk_pack", False))
        if has_bwd:
            qt_fp4, sfqt = ctx.get_aux(out_id, "qt_fp4"), ctx.get_aux(out_id, "sfqt")
            kt_fp4, sfkt = ctx.get_aux(out_id, "kt_fp4"), ctx.get_aux(out_id, "sfkt")
            v_fp4, sfv = ctx.get_aux(out_id, "v_fp4"), ctx.get_aux(out_id, "sfv")
        else:
            qt_fp4 = sfqt = kt_fp4 = sfkt = v_fp4 = sfv = None

        o_q_ptr, o_sf_ptr, o_sp_ptr, o_inv_d_ptr, K_pad_o, tm_o, q_sfx, qmode, K_o = prep_fused_oq_before_pack(
            ctx, node, T, bq, stream,
        )

        if skip_qk:
            if not is_sp:
                pk_nm = f"mt_attn_pack_v_nvfp4_{dv_pad}" if has_bwd else f"mt_attn_pack_v_fwd_nvfp4_{dv_pad}"
            else:
                pk_nm = f"mt_attn_pack_qkv_nvfp4_sp4_{dv_pad}" if has_bwd else f"mt_attn_pack_qkv_fwd_nvfp4_sp4_{dv_pad}"
            launch_pack_qkv_nvfp4_fast(
                ctx, pk_nm, None, None, v,
                None, None, None, None,
                None, None, None, None,
                v_fp4, sfv, vt_fp4, sfvt,
                T, H_q, H_k, D_k, D_v, dv_pad, True, stream,
            )
        else:
            sp_tag = "_sp4" if is_sp else ""
            d_sfx = f"{dk_pad}_{dv_pad}" if is_asym else f"{dk_pad}"
            pk_nm = f"mt_attn_pack_qkv_nvfp4{sp_tag}_{d_sfx}" if has_bwd else f"mt_attn_pack_qkv_fwd_nvfp4{sp_tag}_{d_sfx}"
            launch_pack_qkv_nvfp4_fast(
                ctx, pk_nm, q, k, v,
                q_fp4, sfq, qt_fp4, sfqt,
                k_fp4, sfk, kt_fp4, sfkt,
                v_fp4, sfv, vt_fp4, sfvt,
                T, H_q, H_k, D_k, D_v, dk_pad, False, stream,
            )

        launch_fused_oq_amax(ctx, v, o_inv_d_ptr, o_sp_ptr, qmode, K_o, stream)
        oq_args = fused_oq_tail_args(o_q_ptr, o_sf_ptr, o_sp_ptr, o_inv_d_ptr, K_pad_o, tm_o)
        n_work_q = cdiv(T, bq) * H_q
        if is_sp:
            fn = ctx.get_csrc_fn(CU_ATTN_NVFP4_SP_FWD_D128, f"mt_attn_nvfp4_sp_fwd_{bkt}{q_sfx}")
            sm_f = 47328 if bkt == "d64" else (75872 if bkt == "d96" else 99040)
            drv.launch(
                fn, (n_work_q, 1, 1), (nt, 1, 1),
                [
                    c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(k_fp4.ptr), c_ptr(sfk.ptr),
                    c_ptr(vt_fp4.ptr), c_ptr(sfvt.ptr),
                    c_ptr(sink.ptr if sink is not None else 0),
                    c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                    c_ptr(out.ptr), c_ptr(lse.ptr),
                    c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_v),
                    c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                    *oq_args,
                ],
                stream, smem_bytes=sm_f, pdl=True,
            )
            _nvfp4_fwd_l2_hygiene(ctx, stream, vt_fp4, sfvt)
            return

        if is_asym:
            cu = CU_ATTN_NVFP4_FWD_D128_ASYM
        else:
            cu = CU_ATTN_NVFP4_FWD_D128_OQUANT if (q_sfx and bkt in ("d96", "d128")) else CU_ATTN_NVFP4_FWD_D128
        base_fn = f"mt_attn_nvfp4_fwd_{tag}_qat" if mode == "nvfp4_qat" else f"mt_attn_nvfp4_fwd_{tag}_fast"
        fn = ctx.get_csrc_fn(cu, base_fn + q_sfx)
        n_stg_f = 3
        sm_f = _smem_nvfp4_fwd(dk_pad, dv_pad, bq, n_stg_f)
        drv.launch(
            fn, (n_work_q, 1, 1), (nt, 1, 1),
            [
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(k_fp4.ptr), c_ptr(sfk.ptr),
                c_ptr(vt_fp4.ptr), c_ptr(sfvt.ptr),
                c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(out.ptr), c_ptr(lse.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                *oq_args,
            ],
            stream, smem_bytes=sm_f, pdl=True,
        )
        _nvfp4_fwd_l2_hygiene(ctx, stream, vt_fp4, sfvt)
        return

    if bkt == "mla192":
        n_kt = cdiv(T, 128)
        q_fp4, sfq = ctx.get_aux(out_id, "q_fp4"), ctx.get_aux(out_id, "sfq")
        q_fp8, sfq8 = ctx.get_aux(out_id, "q_fp8"), ctx.get_aux(out_id, "sfq8")
        k_fp4, sfk = ctx.get_aux(out_id, "k_fp4"), ctx.get_aux(out_id, "sfk")
        k_fp8, sfk8 = ctx.get_aux(out_id, "k_fp8"), ctx.get_aux(out_id, "sfk8")
        vt_fp4 = get_attn_workspace(ctx, stream, "vt_fp4", (H_k * n_kt * 128, 64), "u8")
        sfvt = get_attn_workspace(ctx, stream, "sfvt", (H_k * n_kt * 128, 8), "u8")
        skip_qk = bool(node.attrs.get("_skip_qk_pack", False))
        if has_bwd:
            qt_fp4, sfqt = ctx.get_aux(out_id, "qt_fp4"), ctx.get_aux(out_id, "sfqt")
            kt128_fp4, sfkt128 = ctx.get_aux(out_id, "kt128_fp4"), ctx.get_aux(out_id, "sfkt128")
            v128_fp4, sfv128 = ctx.get_aux(out_id, "v128_fp4"), ctx.get_aux(out_id, "sfv128")
            pk_nm = "mt_attn_pack_v_nvfp4_mla192" if skip_qk else "mt_attn_pack_qkv_nvfp4_mla192"
        else:
            qt_fp4 = sfqt = kt128_fp4 = sfkt128 = v128_fp4 = sfv128 = None
            pk_nm = "mt_attn_pack_v_fwd_nvfp4_mla192" if skip_qk else "mt_attn_pack_qkv_fwd_nvfp4_mla192"
        o_q_ptr, o_sf_ptr, o_sp_ptr, o_inv_d_ptr, K_pad_o, tm_o, q_sfx, qmode, K_o = prep_fused_oq_before_pack(
            ctx, node, T, 128, stream,
        )
        launch_pack_qkv_nvfp4_mla192_fast(
            ctx, pk_nm, None if skip_qk else q, None if skip_qk else k, v,
            None if skip_qk else q_fp4, None if skip_qk else sfq,
            None if skip_qk else q_fp8, None if skip_qk else sfq8,
            None if skip_qk else qt_fp4, None if skip_qk else sfqt,
            None if skip_qk else k_fp4, None if skip_qk else sfk,
            None if skip_qk else k_fp8, None if skip_qk else sfk8,
            None if skip_qk else kt128_fp4, None if skip_qk else sfkt128,
            v128_fp4, sfv128, vt_fp4, sfvt,
            T, H_q, H_k, D_k, D_v, stream, v_only=skip_qk,
        )
        launch_fused_oq_amax(ctx, v, o_inv_d_ptr, o_sp_ptr, qmode, K_o, stream)
        fn_nm = "mt_attn_nvfp4_fwd_mla192_qat" if mode == "nvfp4_qat" else "mt_attn_nvfp4_fwd_mla192_fast"
        fn = ctx.get_csrc_fn(CU_ATTN_NVFP4_FWD_MLA192, fn_nm + q_sfx)
        drv.launch(
            fn, (cdiv(T, 128) * H_q, 1, 1), (384, 1, 1),
            [
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(q_fp8.ptr), c_ptr(sfq8.ptr),
                c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(k_fp8.ptr), c_ptr(sfk8.ptr),
                c_ptr(vt_fp4.ptr), c_ptr(sfvt.ptr),
                c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(out.ptr), c_ptr(lse.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                *fused_oq_tail_args(o_q_ptr, o_sf_ptr, o_sp_ptr, o_inv_d_ptr, K_pad_o, tm_o),
            ],
            stream, smem_bytes=99552, pdl=True,
        )
        _nvfp4_fwd_l2_hygiene(ctx, stream, vt_fp4, sfvt)
        return

    if bkt == "d256":
        _launch_nvfp4_fwd_d256(
            ctx, node, mode, has_bwd, q, k, v, sink, out, lse, out_id,
            doc_start_ptr, doc_end_ptr, T, H_q, H_k, D_k, D_v,
            causal, window_size, scale, softcap, stream,
        )
        return

    launch_nvfp4_fwd_wide(
        ctx, node, mode, has_bwd, q, k, v, sink, out, lse, out_id,
        doc_start_ptr, doc_end_ptr, T, H_q, H_k, D_k, D_v,
        causal, window_size, scale, softcap, stream,
    )


def launch_nvfp4_bwd(
    ctx: ExecContext, node: Node, mode: str,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, dy: GpuTensor, fwd_out: GpuTensor,
    sink: GpuTensor | None, lse: GpuTensor, dsink_f32: GpuTensor | None,
    dq_out: GpuTensor, dk_out: GpuTensor, dv_out: GpuTensor, fwd_oid: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    bkt = nvfp4_dense_bucket(D_k, D_v, mode)
    do_fp4, sfdo, dot_fp4, sfdot, ld_ht, do_exp, t_pad = _nvfp4_bwd_ws(ctx, stream, bkt, mode, T, H_q, D_k, D_v)
    bwd_scratch = (do_fp4, sfdo, dot_fp4, sfdot, ld_ht, do_exp)

    if bkt in ("d64", "d96", "d128"):
        dk_pad, dv_pad, tag = nvfp4_narrow_dims(D_k, D_v, mode)
        bq = 64 if bkt == "d64" else 128
        nt = 256 if bkt == "d64" else 384
        is_sp = mode == "nvfp4_sp"
        q_fp4, sfq = ctx.get_aux(fwd_oid, "q_fp4"), ctx.get_aux(fwd_oid, "sfq")
        k_fp4, sfk = ctx.get_aux(fwd_oid, "k_fp4"), ctx.get_aux(fwd_oid, "sfk")
        qt_fp4, sfqt = ctx.get_aux(fwd_oid, "qt_fp4"), ctx.get_aux(fwd_oid, "sfqt")
        v_fp4, sfv = ctx.get_aux(fwd_oid, "v_fp4"), ctx.get_aux(fwd_oid, "sfv")
        kt_fp4, sfkt = ctx.get_aux(fwd_oid, "kt_fp4"), ctx.get_aux(fwd_oid, "sfkt")

        base_ctas = cdiv(T, bq) * H_k
        sm_slots = SM121A_NUM_SMS * (2 if bkt == "d64" else 1)
        can_split = (
            (D_k & 7) == 0 and (D_v & 7) == 0
            and ((dk_out.ptr | dv_out.ptr) & 15) == 0
        )
        n_splits = 1
        if can_split and base_ctas > 0 and base_ctas < 2 * sm_slots:
            n_qt_act = cdiv(T, 128) if window_size <= 0 else min(cdiv(T, 128), cdiv(window_size, 128) + 1)
            est_steps = (H_q // H_k) * max(1, (n_qt_act + 1) // 2 if causal else n_qt_act)
            if est_steps >= 16:
                n_splits = min(8, max(1, cdiv(4 * sm_slots, base_ctas)), max(1, est_steps // 16))
        if n_splits > 1:
            drv.memset_async(dk_out.ptr, 0, dk_out.nbytes, stream)
            drv.memset_async(dv_out.ptr, 0, dv_out.nbytes, stream)

        pk_do = f"mt_attn_pack_do_nvfp4_sp4_{dv_pad}" if is_sp else f"mt_attn_pack_do_nvfp4_{dv_pad}"
        launch_pack_do_nvfp4_fast(
            ctx, pk_do, dy, fwd_out, lse, sink,
            do_fp4, sfdo, dot_fp4, sfdot, ld_ht, dsink_f32, do_exp,
            T, t_pad, H_q, D_v, dv_pad, stream,
        )

        cu_dq = CU_ATTN_NVFP4_SP_BWD_DQ_D128 if is_sp else CU_ATTN_NVFP4_BWD_DQ_D128
        fn_dq = ctx.get_csrc_fn(cu_dq, f"mt_attn_nvfp4_sp_bwd_dq_{bkt}" if is_sp else f"mt_attn_nvfp4_bwd_dq_{tag}")
        n_stg_dq = 3 if tag in ("d64", "d96", "d96_v64", "d128_v64") else 2
        sm_dq = (
            (45504 if bkt == "d64" else (77120 if bkt == "d96" else 100032))
            if is_sp else
            _smem_nvfp4_bwd_dq(dk_pad, dv_pad, bq, n_stg_dq)
        )
        drv.launch(
            fn_dq, (cdiv(T, bq) * H_q, 1, 1), (nt, 1, 1),
            [
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
                c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(v_fp4.ptr), c_ptr(sfv.ptr),
                c_ptr(kt_fp4.ptr), c_ptr(sfkt.ptr), c_ptr(ld_ht.ptr), c_ptr(do_exp.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
                c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, smem_bytes=sm_dq, pdl=True,
        )
        cu_dkv = CU_ATTN_NVFP4_SP_BWD_DKV_D128 if is_sp else CU_ATTN_NVFP4_BWD_DKV_D128
        fn_dkv = ctx.get_csrc_fn(cu_dkv, f"mt_attn_nvfp4_sp_bwd_dkv_{bkt}" if is_sp else f"mt_attn_nvfp4_bwd_dkv_{tag}")
        sm_dkv = (
            (42704 if bkt == "d64" else (99824 if bkt == "d96" else 92368))
            if is_sp else
            _smem_nvfp4_bwd_dkv(dk_pad, dv_pad, bq)
        )
        dkv_args = [
            c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(v_fp4.ptr), c_ptr(sfv.ptr),
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
            c_ptr(qt_fp4.ptr), c_ptr(sfqt.ptr), c_ptr(dot_fp4.ptr), c_ptr(sfdot.ptr),
            c_ptr(ld_ht.ptr), c_ptr(do_exp.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(dk_out.ptr), c_ptr(dv_out.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            c_i32(n_splits),
        ]
        drv.launch(
            fn_dkv, (base_ctas * n_splits, 1, 1), (nt, 1, 1),
            dkv_args,
            stream, smem_bytes=sm_dkv, pdl=True,
        )
        ctx.l2_discard_multi(bwd_scratch, stream, pdl=True)
        return

    if bkt == "mla192":
        q_fp4, sfq = ctx.get_aux(fwd_oid, "q_fp4"), ctx.get_aux(fwd_oid, "sfq")
        q_fp8, sfq8 = ctx.get_aux(fwd_oid, "q_fp8"), ctx.get_aux(fwd_oid, "sfq8")
        k128_fp4, sfk128 = ctx.get_aux(fwd_oid, "k_fp4"), ctx.get_aux(fwd_oid, "sfk")
        k128_fp8, sfk128_8 = ctx.get_aux(fwd_oid, "k_fp8"), ctx.get_aux(fwd_oid, "sfk8")
        qt_fp4, sfqt = ctx.get_aux(fwd_oid, "qt_fp4"), ctx.get_aux(fwd_oid, "sfqt")
        v128_fp4, sfv128 = ctx.get_aux(fwd_oid, "v128_fp4"), ctx.get_aux(fwd_oid, "sfv128")
        kt128_fp4, sfkt128 = ctx.get_aux(fwd_oid, "kt128_fp4"), ctx.get_aux(fwd_oid, "sfkt128")

        launch_pack_do_nvfp4_fast(
            ctx, "mt_attn_pack_do_nvfp4_128_split64", dy, fwd_out, lse, sink,
            do_fp4, sfdo, dot_fp4, sfdot, ld_ht, dsink_f32, do_exp,
            T, t_pad, H_q, D_v, 128, stream, mla_cu=True,
        )

        fn_dq = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_DQ_MLA192, "mt_attn_nvfp4_bwd_dq_mla192")
        drv.launch(
            fn_dq, (cdiv(T, 128) * H_q, 1, 1), (384, 1, 1),
            [
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(q_fp8.ptr), c_ptr(sfq8.ptr),
                c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
                c_ptr(k128_fp4.ptr), c_ptr(sfk128.ptr), c_ptr(k128_fp8.ptr), c_ptr(sfk128_8.ptr),
                c_ptr(v128_fp4.ptr), c_ptr(sfv128.ptr), c_ptr(kt128_fp4.ptr), c_ptr(sfkt128.ptr),
                c_ptr(ld_ht.ptr), c_ptr(do_exp.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
                c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, smem_bytes=90320, pdl=True,
        )
        fn_dkv = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_DKV_MLA192, "mt_attn_nvfp4_bwd_dkv_mla192")
        drv.launch(
            fn_dkv, (cdiv(T, 128) * H_k, 1, 1), (384, 1, 1),
            [
                c_ptr(k128_fp4.ptr), c_ptr(sfk128.ptr), c_ptr(k128_fp8.ptr), c_ptr(sfk128_8.ptr),
                c_ptr(v128_fp4.ptr), c_ptr(sfv128.ptr),
                c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(q_fp8.ptr), c_ptr(sfq8.ptr),
                c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
                c_ptr(qt_fp4.ptr), c_ptr(sfqt.ptr), c_ptr(dot_fp4.ptr), c_ptr(sfdot.ptr),
                c_ptr(ld_ht.ptr), c_ptr(do_exp.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(dk_out.ptr), c_ptr(dv_out.ptr),
                c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v),
                c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, smem_bytes=94960, pdl=True,
        )
        ctx.l2_discard_multi(bwd_scratch, stream, pdl=True)
        return

    if bkt == "d256":
        _launch_nvfp4_bwd_d256(
            ctx, dy, fwd_out, sink, lse, dsink_f32, dq_out, dk_out, dv_out, fwd_oid,
            do_fp4, sfdo, dot_fp4, sfdot, ld_ht, do_exp, t_pad,
            doc_start_ptr, doc_end_ptr, T, H_q, H_k, D_k, D_v,
            causal, window_size, scale, softcap, stream,
        )
        ctx.l2_discard_multi(bwd_scratch, stream, pdl=True)
        return

    # d512 / wide decoupled (DK_PAD <= 576, DV_PAD <= 512)
    launch_nvfp4_bwd_wide(
        ctx, dy, fwd_out, sink, lse, dsink_f32, dq_out, dk_out, dv_out, fwd_oid,
        do_fp4, sfdo, dot_fp4, sfdot, ld_ht, do_exp, t_pad,
        doc_start_ptr, doc_end_ptr, T, H_q, H_k, D_k, D_v,
        causal, window_size, scale, softcap, stream,
    )
    ctx.l2_discard_multi(bwd_scratch, stream, pdl=True)
