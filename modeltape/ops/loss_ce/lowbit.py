"""Exact L2-Tiled Low-Bit Chunked Cross-Entropy (NVFP4 / MXFP8 / Hybrid SM121A Tensor Cores)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.gemm.launch import _choose_tile_m, launch_gemm_raw_blockscaled
from modeltape.ops.gemm.quant import _get_workspace
from modeltape.ops.loss_ce.exact import (
    CE_EXACT_SRC,
    auto_dense_chunks,
    launch_dense_bwd,
    launch_dense_fwd,
    prepare_dense_bwd,
    prepare_dense_fwd,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

CE_LOWBIT_SRC = "loss_ce/ce_lowbit.cu"
_LOWBIT_PRECS = frozenset({"nvfp4", "mxfp8", "hybrid"})


def ce_lowbit_precision(node: Node) -> str | None:
    """Return 'nvfp4' | 'mxfp8' | 'hybrid' if exact low-bit CE was requested, else None."""
    prec = str(node.attrs.get("precision", "bf16") or "bf16").lower().strip()
    return prec if prec in _LOWBIT_PRECS else None


def _can_use_lowbit_tc(T: int, D: int, V: int) -> bool:
    return (D >= 64) and (T >= 16) and (V >= 16)


def _fmt_mode(fmt: str) -> int:
    return 0 if fmt == "nvfp4" else 2


def _lowbit_chunks(T: int, V: int, D: int, attrs: dict) -> tuple[int, int]:
    """L2-optimal (v_chunk, t_chunk) for low-bit NVFP4/MXFP8 exact CE (2x larger V tile fits in 24MB L2)."""
    v_req = attrs.get("v_chunk")
    t_req = attrs.get("t_chunk")
    if v_req is not None or t_req is not None:
        return auto_dense_chunks(T, V, D, attrs)
    raw_v = max(256, (32 * 1024 * 1024) // max(1, D * 2))
    v_chunk = min(V, max(128, (raw_v // 128) * 128)) if V >= 128 else V
    raw_t = max(128, (32 * 1024 * 1024) // max(1, v_chunk * 2))
    t_chunk = min(T, max(128, (raw_t // 128) * 128)) if T >= 128 else T
    return int(max(1, v_chunk)), int(max(1, t_chunk))


def _quant_matrix_row(
    ctx: ExecContext,
    fmt: str,
    src_ptr: int,
    R: int,
    K: int,
    tm: int,
    tag_prefix: str,
    stream: ctypes.c_void_p,
    *,
    unit_outer: bool = False,
) -> tuple[int, int, int, int, int]:
    """Quantize BF16 [R, K] row-wise for dense NVFP4 (mode 0) or dense MXFP8 (mode 2)."""
    drv = ctx.drv
    is_f4 = fmt == "nvfp4"
    tk = 128 if is_f4 else 64
    R_pad = cdiv(R, tm) * tm
    K_pad = cdiv(K, tk) * tk
    k_phys = (K_pad // 2) if is_f4 else K_pad
    sf_b = 8 if is_f4 else 4

    q_ws = _get_workspace(ctx, stream, f"{tag_prefix}_q", R_pad * k_phys)
    sf_ws = _get_workspace(ctx, stream, f"{tag_prefix}_sf", (R_pad // tm) * (K_pad // tk) * tm * sf_b)

    if is_f4:
        sc_ptr = 0
        if not unit_outer:
            sc_ws = _get_workspace(ctx, stream, f"{tag_prefix}_sc", 16)
            fn_amax = ctx.get_csrc_fn("gemm/quant/amax.cu", "mt_fast_amax_bf16")
            drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(src_ptr), c_ptr(sc_ws.ptr), c_i64(R * K)], stream)
            sc_ptr = sc_ws.ptr
        fn_q = ctx.get_csrc_fn("gemm/quant/quant_nvfp4.cu", "mt_quant_nvfp4_row_d16")
        drv.launch(
            fn_q, (cdiv(R_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
            [
                c_ptr(src_ptr), c_ptr(q_ws.ptr), c_ptr(sf_ws.ptr), c_ptr(sc_ptr),
                c_i32(R), c_i32(K), c_i32(R_pad), c_i32(K_pad), c_i32(tm), c_i32(0), c_i32(0),
                c_ptr(0), c_ptr(0),
            ],
            stream,
        )
        return q_ws.ptr, sf_ws.ptr, sc_ptr, R_pad, K_pad

    fn_q = ctx.get_csrc_fn("gemm/quant/quant_mxfp8.cu", "mt_quant_mxfp8_row_d32")
    drv.launch(
        fn_q, (cdiv(R_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
        [
            c_ptr(src_ptr), c_ptr(q_ws.ptr), c_ptr(sf_ws.ptr),
            c_i32(R), c_i32(K), c_i32(R_pad), c_i32(K_pad), c_i32(tm), c_i32(0), c_i32(0), c_ptr(0),
        ],
        stream,
    )
    return q_ws.ptr, sf_ws.ptr, 0, R_pad, K_pad


def _quant_matrix_col(
    ctx: ExecContext,
    fmt: str,
    src_ptr: int,
    R: int,
    C: int,
    tm: int,
    tag_prefix: str,
    stream: ctypes.c_void_p,
    *,
    unit_outer: bool = False,
) -> tuple[int, int, int, int, int]:
    """Transpose-quantize BF16 [R, C] -> [C_pad, R_pad] col-wise for dense NVFP4 or MXFP8."""
    drv = ctx.drv
    is_f4 = fmt == "nvfp4"
    tk = 128 if is_f4 else 64
    C_pad = cdiv(C, tm) * tm
    R_pad = cdiv(R, tk) * tk
    k_phys = (R_pad // 2) if is_f4 else R_pad
    sf_b = 8 if is_f4 else 4

    q_ws = _get_workspace(ctx, stream, f"{tag_prefix}_q", C_pad * k_phys)
    sf_ws = _get_workspace(ctx, stream, f"{tag_prefix}_sf", (C_pad // tm) * (R_pad // tk) * tm * sf_b)

    if is_f4:
        sc_ptr = 0
        if not unit_outer:
            sc_ws = _get_workspace(ctx, stream, f"{tag_prefix}_sc", 16)
            fn_amax = ctx.get_csrc_fn("gemm/quant/amax.cu", "mt_fast_amax_bf16")
            drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(src_ptr), c_ptr(sc_ws.ptr), c_i64(R * C)], stream)
            sc_ptr = sc_ws.ptr
        fn_q = ctx.get_csrc_fn("gemm/quant/quant_nvfp4.cu", "mt_quant_nvfp4_col_d16")
        drv.launch(
            fn_q, (C_pad // 128, R_pad // 128, 1), (256, 1, 1),
            [
                c_ptr(src_ptr), c_ptr(q_ws.ptr), c_ptr(sf_ws.ptr), c_ptr(sc_ptr),
                c_i32(R), c_i32(C), c_i32(R_pad), c_i32(C_pad), c_i32(tm), c_i32(0), c_i32(0), c_ptr(0),
            ],
            stream,
        )
        return q_ws.ptr, sf_ws.ptr, sc_ptr, C_pad, R_pad

    fn_q = ctx.get_csrc_fn("gemm/quant/quant_mxfp8.cu", "mt_quant_mxfp8_col_d32")
    drv.launch(
        fn_q, (C_pad // 128, R_pad // 64, 1), (256, 1, 1),
        [
            c_ptr(src_ptr), c_ptr(q_ws.ptr), c_ptr(sf_ws.ptr),
            c_i32(R), c_i32(C), c_i32(R_pad), c_i32(C_pad), c_i32(tm), c_i32(0), c_i32(0), c_ptr(0),
        ],
        stream,
    )
    return q_ws.ptr, sf_ws.ptr, 0, C_pad, R_pad


def prepare_lowbit_fwd(ctx: ExecContext, node: Node, T: int, D: int, V: int, out_id: int, ls: float) -> None:
    prepare_dense_fwd(ctx, node, T, D, V, out_id, ls)
    ctx.get_csrc_fn(CE_LOWBIT_SRC, "mt_ce_axpy_scaled_bf16")
    if not _can_use_lowbit_tc(T, D, V):
        return
    v_chunk, t_chunk = _lowbit_chunks(T, V, D, node.attrs)
    ctx.alloc_scratch(-1, f"ce_lb_tile_{t_chunk}_{v_chunk}", (t_chunk, v_chunk), "bf16")
    st = ctx.streams.get(node.stream)
    specs = [
        ("ce_xq", t_chunk, D),
        ("ce_wq", v_chunk, D),
        ("ce_dzr", t_chunk, v_chunk),
        ("ce_dzc", v_chunk, t_chunk),
        ("ce_wt", D, v_chunk),
        ("ce_xt", D, t_chunk),
    ]
    for tag, mr, kr in specs:
        mp, kp = cdiv(mr, 256) * 256, cdiv(kr, 128) * 128
        _get_workspace(ctx, st, f"{tag}_q", mp * kp)
        _get_workspace(ctx, st, f"{tag}_sf", (mp // 128) * (kp // 64) * 128 * 8)
        _get_workspace(ctx, st, f"{tag}_sc", 16)


def prepare_lowbit_bwd(ctx: ExecContext, node: Node, T: int, D: int, V: int) -> None:
    prepare_dense_bwd(ctx, node, T, D, V)
    ctx.get_csrc_fn(CE_LOWBIT_SRC, "mt_ce_tile_bwd_boost_inplace")
    ctx.get_csrc_fn(CE_LOWBIT_SRC, "mt_ce_axpy_scaled_bf16")
    v_chunk, t_chunk = _lowbit_chunks(T, V, D, node.attrs)
    ctx.alloc_scratch(-1, f"ce_lb_tile_{t_chunk}_{v_chunk}", (t_chunk, v_chunk), "bf16")
    ctx.alloc_scratch(-1, f"ce_dx_tmp_{t_chunk}_{D}", (t_chunk, D), "bf16")
    ctx.alloc_scratch(-1, f"ce_dw_tmp_{v_chunk}_{D}", (v_chunk, D), "bf16")


def launch_lowbit_fwd(
    ctx: ExecContext,
    node: Node,
    x: GpuTensor,
    w: GpuTensor,
    targets: GpuTensor,
    loss_out: GpuTensor,
    stream: ctypes.c_void_p,
) -> None:
    T, D = x.shape
    V = w.shape[0]
    if not _can_use_lowbit_tc(T, D, V):
        launch_dense_fwd(ctx, node, x, w, targets, loss_out, stream)
        return

    drv = ctx.drv
    prec = ce_lowbit_precision(node) or "nvfp4"
    fwd_fmt = "nvfp4" if prec == "nvfp4" else "mxfp8"
    fwd_mode = _fmt_mode(fwd_fmt)

    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
    z_loss = float(node.attrs.get("z_loss", 0.0) or 0.0)
    ls = float(node.attrs.get("label_smoothing", 0.0) or 0.0)
    ignore_index = int(node.attrs.get("ignore_index", -100))

    v_chunk, t_chunk = _lowbit_chunks(T, V, D, node.attrs)
    out_id = node.outputs[0].id
    lse = ctx.get_aux(out_id, "lse")
    inv_valid = ctx.get_aux(out_id, "inv_valid")
    tlog = ctx.get_scratch(-1, f"ce_tlog_{T}")
    sumz = ctx.get_scratch(-1, f"ce_sumz_{T}") if ls > 0.0 else None
    tile = ctx.get_scratch(-1, f"ce_lb_tile_{t_chunk}_{v_chunk}")

    drv.memset_async(tlog.ptr, 0, tlog.nbytes, stream)
    fn_lse = ctx.get_csrc_fn(CE_EXACT_SRC, "mt_ce_tile_online_lse_fwd")

    hoist_x = T <= t_chunk
    tm_hoist = _choose_tile_m(T, min(V, v_chunk))
    hx_q = hx_sf = hx_sc = hx_pad = 0
    if hoist_x:
        hx_q, hx_sf, hx_sc, hx_pad, _ = _quant_matrix_row(
            ctx, fwd_fmt, x.ptr, T, D, tm_hoist, "ce_xq", stream
        )

    for v0 in range(0, V, v_chunk):
        vt = min(V, v0 + v_chunk) - v0
        is_first = 1 if v0 == 0 else 0
        wq_p, wsf_p, wsc_p, vt_pad, d_pad = _quant_matrix_row(
            ctx, fwd_fmt, w.ptr + v0 * D * 2, vt, D, 128, "ce_wq", stream
        )
        for t0 in range(0, T, t_chunk):
            tt = min(T, t0 + t_chunk) - t0
            if hoist_x:
                tm, xq_p, xsf_p, xsc_p, tt_pad = tm_hoist, hx_q, hx_sf, hx_sc, hx_pad
            else:
                tm = _choose_tile_m(tt, vt)
                xq_p, xsf_p, xsc_p, tt_pad, _ = _quant_matrix_row(
                    ctx, fwd_fmt, x.ptr + t0 * D * 2, tt, D, tm, "ce_xq", stream
                )
            launch_gemm_raw_blockscaled(
                ctx, fwd_mode, xq_p, wq_p, xsf_p, wsf_p, 0, tile.ptr,
                tt, vt, d_pad, stream,
                outer_scale=1.0, sA_pair_ptr=xsc_p, sB_pair_ptr=wsc_p,
                tile_m=tm, m_rows_phys=tt_pad, n_rows_phys=vt_pad,
            )
            drv.launch(
                fn_lse, (tt, 1, 1), (128, 1, 1),
                [
                    c_ptr(tile.ptr), c_ptr(targets.ptr + t0 * 4),
                    c_ptr(lse.ptr + t0 * 4), c_ptr(tlog.ptr + t0 * 4),
                    c_ptr((sumz.ptr + t0 * 4) if sumz is not None else 0),
                    c_i32(tt), c_i32(vt), c_i32(v0), c_i32(V),
                    c_f32(softcap), c_i32(ignore_index), c_i32(is_first),
                ],
                stream,
            )

    fn_fin = ctx.get_csrc_fn(CE_EXACT_SRC, "mt_ce_finalize_loss")
    drv.launch(
        fn_fin, (1, 1, 1), (256, 1, 1),
        [
            c_ptr(targets.ptr), c_ptr(lse.ptr), c_ptr(tlog.ptr),
            c_ptr(sumz.ptr if sumz is not None else 0),
            c_ptr(loss_out.ptr), c_ptr(inv_valid.ptr),
            c_i32(T), c_i32(V), c_f32(z_loss), c_f32(ls), c_i32(ignore_index),
        ],
        stream,
    )


def launch_lowbit_bwd(
    ctx: ExecContext,
    node: Node,
    d_loss: GpuTensor,
    x: GpuTensor,
    w: GpuTensor,
    targets: GpuTensor,
    dx: GpuTensor | None,
    dw: GpuTensor | None,
    fwd_out_id: int,
    stream: ctypes.c_void_p,
) -> None:
    T, D = x.shape
    V = w.shape[0]
    if not _can_use_lowbit_tc(T, D, V):
        launch_dense_bwd(ctx, node, d_loss, x, w, targets, dx, dw, fwd_out_id, stream)
        return

    drv = ctx.drv
    prec = ce_lowbit_precision(node) or "nvfp4"
    fwd_fmt = "nvfp4" if prec == "nvfp4" else "mxfp8"
    bwd_fmt = "mxfp8" if prec == "mxfp8" else "nvfp4"
    fwd_mode, bwd_mode = _fmt_mode(fwd_fmt), _fmt_mode(bwd_fmt)
    # Unit outer_scale + boost=1024 keeps BOTH sparse -1.0 target gradients (< 448 UE4M3 max)
    # AND tiny 1/V softmax probabilities (> 0.00195 UE4M3 min subnormal) exact without sampling misses!
    boost = 1024.0 if bwd_fmt == "nvfp4" else 1.0
    inv_boost = 1.0 / boost

    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
    z_loss = float(node.attrs.get("z_loss", 0.0) or 0.0)
    ls = float(node.attrs.get("label_smoothing", 0.0) or 0.0)
    ignore_index = int(node.attrs.get("ignore_index", -100))

    v_chunk, t_chunk = _lowbit_chunks(T, V, D, node.attrs)
    lse = ctx.get_aux(fwd_out_id, "lse")
    inv_valid = ctx.get_aux(fwd_out_id, "inv_valid")
    tile = ctx.get_scratch(-1, f"ce_lb_tile_{t_chunk}_{v_chunk}")
    dx_tmp = ctx.get_scratch(-1, f"ce_dx_tmp_{t_chunk}_{D}")
    dw_tmp = ctx.get_scratch(-1, f"ce_dw_tmp_{v_chunk}_{D}")
    fn_bwd = ctx.get_csrc_fn(CE_LOWBIT_SRC, "mt_ce_tile_bwd_boost_inplace")
    fn_axpy = ctx.get_csrc_fn(CE_LOWBIT_SRC, "mt_ce_axpy_scaled_bf16")

    hoist_x = T <= t_chunk
    tm_hoist = _choose_tile_m(T, min(V, v_chunk))
    hx_q = hx_sf = hx_sc = hx_pad = 0
    hxt_q = hxt_sf = hxt_sc = hd_pad_x = 0
    if hoist_x:
        hx_q, hx_sf, hx_sc, hx_pad, _ = _quant_matrix_row(
            ctx, fwd_fmt, x.ptr, T, D, tm_hoist, "ce_xq", stream
        )
        if dw is not None:
            hxt_q, hxt_sf, hxt_sc, hd_pad_x, _ = _quant_matrix_col(
                ctx, bwd_fmt, x.ptr, T, D, 128, "ce_xt", stream
            )

    for v0 in range(0, V, v_chunk):
        vt = min(V, v0 + v_chunk) - v0
        beta_dx = 0.0 if v0 == 0 else 1.0
        wq_p, wsf_p, wsc_p, vt_pad, d_pad = _quant_matrix_row(
            ctx, fwd_fmt, w.ptr + v0 * D * 2, vt, D, 128, "ce_wq", stream
        )
        wtq_p = wtsf_p = wtsc_p = d_pad_t = vt_pad_t = 0
        if dx is not None:
            wtq_p, wtsf_p, wtsc_p, d_pad_t, vt_pad_t = _quant_matrix_col(
                ctx, bwd_fmt, w.ptr + v0 * D * 2, vt, D, 128, "ce_wt", stream
            )

        for t0 in range(0, T, t_chunk):
            tt = min(T, t0 + t_chunk) - t0
            beta_dw = 0.0 if t0 == 0 else 1.0
            if hoist_x:
                tm_f, xq_p, xsf_p, xsc_p, tt_pad_f = tm_hoist, hx_q, hx_sf, hx_sc, hx_pad
            else:
                tm_f = _choose_tile_m(tt, vt)
                xq_p, xsf_p, xsc_p, tt_pad_f, _ = _quant_matrix_row(
                    ctx, fwd_fmt, x.ptr + t0 * D * 2, tt, D, tm_f, "ce_xq", stream
                )
            launch_gemm_raw_blockscaled(
                ctx, fwd_mode, xq_p, wq_p, xsf_p, wsf_p, 0, tile.ptr,
                tt, vt, d_pad, stream,
                outer_scale=1.0, sA_pair_ptr=xsc_p, sB_pair_ptr=wsc_p,
                tile_m=tm_f, m_rows_phys=tt_pad_f, n_rows_phys=vt_pad,
            )
            drv.launch(
                fn_bwd, (tt, 1, 1), (128, 1, 1),
                [
                    c_ptr(tile.ptr), c_ptr(targets.ptr + t0 * 4), c_ptr(lse.ptr + t0 * 4),
                    c_i32(tt), c_i32(vt), c_i32(v0), c_i32(V),
                    c_f32(softcap), c_f32(z_loss), c_f32(ls), c_i32(ignore_index), c_f32(boost),
                ],
                stream,
            )
            if dx is not None:
                tm_dx = _choose_tile_m(tt, D)
                dzr_p, dzrsf_p, dzrsc_p, tt_pad_dx, _ = _quant_matrix_row(
                    ctx, bwd_fmt, tile.ptr, tt, vt, tm_dx, "ce_dzr", stream, unit_outer=True,
                )
                launch_gemm_raw_blockscaled(
                    ctx, bwd_mode, dzr_p, wtq_p, dzrsf_p, wtsf_p, 0, dx_tmp.ptr,
                    tt, D, vt_pad_t, stream,
                    outer_scale=1.0, sA_pair_ptr=dzrsc_p, sB_pair_ptr=wtsc_p,
                    tile_m=tm_dx, m_rows_phys=tt_pad_dx, n_rows_phys=d_pad_t,
                )
                n_dx = tt * D
                drv.launch(
                    fn_axpy, (cdiv((n_dx >> 4) + 1, 256), 1, 1), (256, 1, 1),
                    [
                        c_ptr(dx.ptr + t0 * D * 2), c_ptr(dx_tmp.ptr),
                        c_ptr(d_loss.ptr), c_ptr(inv_valid.ptr),
                        c_i64(n_dx), c_f32(inv_boost), c_f32(beta_dx),
                    ],
                    stream,
                )
            if dw is not None:
                tm_dw = _choose_tile_m(vt, D)
                dzc_p, dzcsf_p, dzcsc_p, vt_pad_dw, tt_pad_dw = _quant_matrix_col(
                    ctx, bwd_fmt, tile.ptr, tt, vt, tm_dw, "ce_dzc", stream, unit_outer=True,
                )
                if hoist_x:
                    xtq_p, xtsf_p, xtsc_p, d_pad_x = hxt_q, hxt_sf, hxt_sc, hd_pad_x
                else:
                    xtq_p, xtsf_p, xtsc_p, d_pad_x, _ = _quant_matrix_col(
                        ctx, bwd_fmt, x.ptr + t0 * D * 2, tt, D, 128, "ce_xt", stream
                    )
                launch_gemm_raw_blockscaled(
                    ctx, bwd_mode, dzc_p, xtq_p, dzcsf_p, xtsf_p, 0, dw_tmp.ptr,
                    vt, D, tt_pad_dw, stream,
                    outer_scale=1.0, sA_pair_ptr=dzcsc_p, sB_pair_ptr=xtsc_p,
                    tile_m=tm_dw, m_rows_phys=vt_pad_dw, n_rows_phys=d_pad_x,
                )
                n_dw = vt * D
                drv.launch(
                    fn_axpy, (cdiv((n_dw >> 4) + 1, 256), 1, 1), (256, 1, 1),
                    [
                        c_ptr(dw.ptr + v0 * D * 2), c_ptr(dw_tmp.ptr),
                        c_ptr(d_loss.ptr), c_ptr(inv_valid.ptr),
                        c_i64(n_dw), c_f32(inv_boost), c_f32(beta_dw),
                    ],
                    stream,
                )
