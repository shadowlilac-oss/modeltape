"""Wide & Absorbed-MLA NVFP4 Flex-Attention launchers (decoupled DK_PAD <= 576, DV_PAD <= 512)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    CU_ATTN_NVFP4_BWD_DK_D512,
    CU_ATTN_NVFP4_BWD_DQ_D512,
    CU_ATTN_NVFP4_BWD_DV_D512,
    CU_ATTN_NVFP4_FWD_D512,
    CU_ATTN_NVFP4_FWD_D512_OQUANT,
    CU_ATTN_NVFP4_FWD_D512_QAT,
    SM121A_NUM_SMS,
    nvfp4_wide_dims,
)
from .oquant import fused_oq_tail_args, launch_fused_oq_amax, prep_fused_oq_before_pack
from .pack import launch_pack_do_nvfp4_d512_fast, launch_pack_qkv_nvfp4_d512_fast
from .prepare_attn import get_attn_workspace


def _smem_wide_fwd(dk_pad: int, dv_pad: int, is_qat: bool, has_oquant: bool = False) -> int:
    k_slot = 36 * dk_pad
    v_slot = 36 * dv_pad
    off_sred = 2 * (k_slot + v_slot)
    pexch_b = 6176 if is_qat else 4096
    off_mbar = off_sred + 16384 + pexch_b
    off_prod = off_mbar + 48
    off_clc = (off_prod + 32 + 15) & ~15
    use_sc = has_oquant or (dv_pad == 512 and (is_qat or dk_pad == 576))
    return off_clc + 128 + (256 if use_sc else 0)


def _smem_wide_bwd_dq(dk_pad: int, dv_pad: int) -> int:
    k_slot = 36 * dk_pad
    v_slot = 36 * dv_pad
    qst_b = k_slot if (dk_pad == 576 and dv_pad <= 256) else 0
    sred_passes = 2 if (dk_pad == 576 and dv_pad >= 256) else 1
    off_sred = 2 * k_slot + 2 * v_slot
    off_ds_exch = off_sred + (16384 // sred_passes)
    off_ld = off_ds_exch + 8192
    off_mbar = off_ld + 768 + 32
    off_prod = off_mbar + 64
    off_clc = (off_prod + 32 + 15) & ~15
    off_qst_raw = off_clc + 128 + (256 if dk_pad >= 384 else 0)
    off_qst = ((off_qst_raw + 127) & ~127) if qst_b > 0 else off_qst_raw
    return off_qst + qst_b


def _smem_wide_bwd_dk(dk_pad: int, dv_pad: int) -> int:
    k_slot = 36 * dk_pad
    v_slot = 36 * dv_pad
    k_in_smem = dk_pad == 576
    share_q_qt = dk_pad == 576 and dv_pad == 512
    sred_passes = 2 if (dk_pad == 576 and dv_pad == 256) else 1
    kst_b = k_slot if (k_in_smem and not share_q_qt) else 0
    off_sld = 2 * k_slot + 2 * v_slot
    off_sred = off_sld + 2 * 64 * 8
    off_exch = off_sred + (16384 // sred_passes)
    off_mbar = off_exch + 4096 + 32
    off_prod = off_mbar + 64 + 48
    off_clc = (off_prod + 48 + 15) & ~15
    off_kst_raw = off_clc + 128 + (256 if dk_pad >= 384 else 0)
    off_kst = ((off_kst_raw + 127) & ~127) if kst_b > 0 else off_kst_raw
    return off_kst + kst_b


def _smem_wide_bwd_dv(dk_pad: int, dv_pad: int) -> int:
    k_slot = 36 * dk_pad
    v_slot = 36 * dv_pad
    off_sld = 2 * (k_slot + v_slot)
    off_sred = off_sld + 2 * 64 * 8
    off_mbar = off_sred + 16384 + 4096
    off_prod = off_mbar + 48 + 48
    off_clc = (off_prod + 40 + 15) & ~15
    use_sc = dk_pad >= 512 and dv_pad == 512
    return off_clc + 128 + (256 if use_sc else 0)


def launch_nvfp4_fwd_wide(
    ctx: ExecContext, node: Node, mode: str, has_bwd: bool,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, sink: GpuTensor | None,
    out: GpuTensor, lse: GpuTensor, out_id: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    dk_pad, dv_pad, tag = nvfp4_wide_dims(D_k, D_v)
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
        ctx, node, T, 64, stream,
    )
    if skip_qk:
        pk_nm = "mt_attn_pack_v_nvfp4_d512" if has_bwd else "mt_attn_pack_v_fwd_nvfp4_d512"
        launch_pack_qkv_nvfp4_d512_fast(
            ctx, pk_nm, None, None, v,
            None, None, None, None,
            None, None, None, None,
            v_fp4, sfv, vt_fp4, sfvt,
            T, H_q, H_k, D_k, D_v, stream, v_only=True, dk_pad=dk_pad, dv_pad=dv_pad,
        )
    else:
        pk_nm = "mt_attn_pack_qkv_nvfp4_d512" if has_bwd else "mt_attn_pack_qkv_fwd_nvfp4_d512"
        launch_pack_qkv_nvfp4_d512_fast(
            ctx, pk_nm, q, k, v,
            q_fp4, sfq, qt_fp4, sfqt,
            k_fp4, sfk, kt_fp4, sfkt,
            v_fp4, sfv, vt_fp4, sfvt,
            T, H_q, H_k, D_k, D_v, stream, dk_pad=dk_pad, dv_pad=dv_pad,
        )
    launch_fused_oq_amax(ctx, v, o_inv_d_ptr, o_sp_ptr, qmode, K_o, stream)
    is_qat = mode == "nvfp4_qat"
    fn_nm = f"mt_attn_nvfp4_fwd_{tag}_qat" if is_qat else f"mt_attn_nvfp4_fwd_{tag}_fast"
    if q_sfx:
        cu = CU_ATTN_NVFP4_FWD_D512_OQUANT
    elif is_qat:
        cu = CU_ATTN_NVFP4_FWD_D512_QAT
    else:
        cu = CU_ATTN_NVFP4_FWD_D512
    smem_b = _smem_wide_fwd(dk_pad, dv_pad, is_qat, bool(q_sfx))
    drv.launch(
        ctx.get_csrc_fn(cu, fn_nm + q_sfx), (n_t64 * H_q, 1, 1), (384, 1, 1),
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
    ctx.l2_discard_multi((vt_fp4, sfvt), stream, pdl=True)


def launch_nvfp4_bwd_wide(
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
    dk_pad, dv_pad, tag = nvfp4_wide_dims(D_k, D_v)
    n_t64 = cdiv(T, 64)
    q_fp4, sfq = ctx.get_aux(fwd_oid, "q_fp4"), ctx.get_aux(fwd_oid, "sfq")
    k_fp4, sfk = ctx.get_aux(fwd_oid, "k_fp4"), ctx.get_aux(fwd_oid, "sfk")
    qt_fp4, sfqt = ctx.get_aux(fwd_oid, "qt_fp4"), ctx.get_aux(fwd_oid, "sfqt")
    kt_fp4, sfkt = ctx.get_aux(fwd_oid, "kt_fp4"), ctx.get_aux(fwd_oid, "sfkt")
    v_fp4, sfv = ctx.get_aux(fwd_oid, "v_fp4"), ctx.get_aux(fwd_oid, "sfv")

    base_ctas = n_t64 * H_k
    n_splits_k = 1
    n_splits_v = 1
    if base_ctas > 0 and base_ctas < 2 * SM121A_NUM_SMS:
        g_q = H_q // H_k
        n_qt_act = n_t64 if window_size <= 0 else min(n_t64, cdiv(window_size, 64) + 1)
        est_steps = g_q * max(1, (n_qt_act + 1) // 2 if causal else n_qt_act)
        if est_steps >= 16:
            max_sp = min(8, max(1, est_steps // 16))
            sp_tgt = min(max_sp, max(1, cdiv(4 * SM121A_NUM_SMS, base_ctas)))
            if g_q >= sp_tgt and (g_q % sp_tgt) != 0:
                for cand in range(sp_tgt + 1, min(max_sp, g_q) + 1):
                    if (g_q % cand) == 0:
                        sp_tgt = cand
                        break
            if (D_k & 7) == 0 and (dk_out.ptr & 15) == 0:
                n_splits_k = sp_tgt
            if (D_v & 7) == 0 and (dv_out.ptr & 15) == 0:
                n_splits_v = sp_tgt
    if n_splits_k > 1:
        drv.memset_async(dk_out.ptr, 0, dk_out.nbytes, stream)
    if n_splits_v > 1:
        drv.memset_async(dv_out.ptr, 0, dv_out.nbytes, stream)

    launch_pack_do_nvfp4_d512_fast(
        ctx, dy, fwd_out, lse, sink,
        do_fp4, sfdo, dot_fp4, sfdot, ld_ht, dsink_f32, do_exp,
        T, t_pad, H_q, D_v, stream, dv_pad=dv_pad,
    )

    fn_dq = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_DQ_D512, f"mt_attn_nvfp4_bwd_dq_{tag}")
    drv.launch(
        fn_dq, (n_t64 * H_q, 1, 1), (384, 1, 1),
        [
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
            c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(v_fp4.ptr), c_ptr(sfv.ptr),
            c_ptr(kt_fp4.ptr), c_ptr(sfkt.ptr), c_ptr(ld_ht.ptr), c_ptr(do_exp.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr), c_ptr(dq_out.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
        ],
        stream, smem_bytes=_smem_wide_bwd_dq(dk_pad, dv_pad), pdl=True,
    )
    aux_stream, ev_fork, ev_join = ctx.get_aux_stream()
    drv.event_record(ev_fork, stream)
    drv.stream_wait_event(aux_stream, ev_fork)
    fn_dk = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_DK_D512, f"mt_attn_nvfp4_bwd_dk_{tag}")
    drv.launch(
        fn_dk, (base_ctas * n_splits_k, 1, 1), (384, 1, 1),
        [
            c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(v_fp4.ptr), c_ptr(sfv.ptr),
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(do_fp4.ptr), c_ptr(sfdo.ptr),
            c_ptr(qt_fp4.ptr), c_ptr(sfqt.ptr),
            c_ptr(ld_ht.ptr), c_ptr(do_exp.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(dk_out.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_k),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            c_i32(n_splits_k),
        ],
        stream, smem_bytes=_smem_wide_bwd_dk(dk_pad, dv_pad), pdl=True,
    )
    fn_dv = ctx.get_csrc_fn(CU_ATTN_NVFP4_BWD_DV_D512, f"mt_attn_nvfp4_bwd_dv_{tag}")
    drv.launch(
        fn_dv, (base_ctas * n_splits_v, 1, 1), (384, 1, 1),
        [
            c_ptr(k_fp4.ptr), c_ptr(sfk.ptr),
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr),
            c_ptr(dot_fp4.ptr), c_ptr(sfdot.ptr),
            c_ptr(ld_ht.ptr), c_ptr(do_exp.ptr),
            c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
            c_ptr(dv_out.ptr),
            c_i32(T), c_i32(t_pad), c_i32(H_q), c_i32(H_k), c_i32(D_v),
            c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            c_i32(n_splits_v),
        ],
        aux_stream, smem_bytes=_smem_wide_bwd_dv(dk_pad, dv_pad), pdl=False,
    )
    drv.event_record(ev_join, aux_stream)
    drv.stream_wait_event(stream, ev_join)
