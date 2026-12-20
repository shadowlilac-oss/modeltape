"""Fused RMSNorm / Res+RMSNorm <-> block-scaled GEMM quantization prep and launchers."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.elementwise.norms.common import (
    _RES_RMSNORM_BWD_Q_SRC,
    _RMSNORM_GEMM_Q_SRC,
    _cast_or_copy_f32_grad,
    _resolve_ruiz_ptrs,
    _use_norm_fwd_dual_2d,
    _use_res_rmsnorm_bwd_2d,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr, c_u32
from modeltape.runtime.tensor import GpuTensor

_RES_RMSNORM_BWD_DUAL_FN: dict[tuple[int, int], str] = {
    (0, 0): "mt_res_rmsnorm_bwd_dual_nvfp4d_nvfp4d",
    (2, 2): "mt_res_rmsnorm_bwd_dual_mxfp8d_mxfp8d",
    (1, 3): "mt_res_rmsnorm_bwd_dual_nvfp4sp_mxfp8sp",
    (1, 1): "mt_res_rmsnorm_bwd_dual_nvfp4sp_nvfp4sp",
    (3, 3): "mt_res_rmsnorm_bwd_dual_mxfp8sp_mxfp8sp",
    (5, 5): "mt_res_rmsnorm_bwd_dual_nvfp4e8_nvfp4e8",
}
_RES_RMSNORM_BWD_DUAL2D_FN: dict[tuple[int, int], str] = {
    (0, 0): "mt_res_rmsnorm_bwd_dual2d_nvfp4d_nvfp4d",
    (2, 2): "mt_res_rmsnorm_bwd_dual2d_mxfp8d_mxfp8d",
    (1, 3): "mt_res_rmsnorm_bwd_dual2d_nvfp4sp_mxfp8sp",
    (1, 1): "mt_res_rmsnorm_bwd_dual2d_nvfp4sp_nvfp4sp",
    (3, 3): "mt_res_rmsnorm_bwd_dual2d_mxfp8sp_mxfp8sp",
    (5, 5): "mt_res_rmsnorm_bwd_dual2d_nvfp4e8_nvfp4e8",
}


def prepare_norm_fwd_gemm_quant(ctx: ExecContext, node: Node, out_id: int) -> None:
    """Pre-allocate workspaces & compile kernels for fused RMSNorm -> GEMM quantization."""
    from modeltape.ops.gemm.quant import _get_workspace

    op = node.op
    st = ctx.streams.get(node.stream)
    has_res = (op == OpKind.RES_RMSNORM) and ("_res_already_added_idx" not in node.attrs)
    if "_fused_norm_dual_gemm_q" in node.attrs:
        slot_id, mode, tm, M, K = node.attrs["_fused_norm_dual_gemm_q"]
        pfx = f"qcf{slot_id}_"
        is_fp8 = (mode == 2)
        tk = 64 if is_fp8 else 128
        mp_f, kp_f = cdiv(M, tm) * tm, cdiv(K, tk) * tk
        kp_b, mp_b = cdiv(K, 128) * 128, cdiv(M, tk) * tk
        _get_workspace(ctx, st, f"{pfx}aq", mp_f * (kp_f if is_fp8 else kp_f // 2))
        _get_workspace(ctx, st, f"{pfx}sfa", (mp_f // tm) * (kp_f // tk) * tm * (4 if is_fp8 else 8))
        ctx.alloc_aux(out_id, "dwx_q", (kp_b * (mp_b if is_fp8 else mp_b // 2),), "u8")
        ctx.alloc_aux(out_id, "dwx_sf", ((kp_b // 128) * (mp_b // tk) * 128 * (4 if is_fp8 else 8),), "u8")
        if mode == 0:
            _get_workspace(ctx, st, f"{pfx}sa", 16)
            ctx.alloc_aux(out_id, "dwx_sp", (4,), "f32")
            ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, "mt_fast_amax_rmsnorm_fwd")
        msfx = "mxfp8_d" if mode == 2 else ("nvfp4_e8" if mode == 5 else "nvfp4_d")
        if _use_norm_fwd_dual_2d(M):
            ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, "mt_res_rmsnorm_fwd_rstd" if has_res else "mt_rmsnorm_fwd_rstd")
            ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, f"mt_rmsnorm_fwd_dual2d_{msfx}")
        else:
            ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, f"mt_{'res_' if has_res else ''}rmsnorm_fwd_dual_{msfx}")
    elif "_fused_norm_gemm_q" in node.attrs:
        slot_id, mode, tm, M, K, _ = node.attrs["_fused_norm_gemm_q"]
        pfx = f"qcf{slot_id}_"
        is_fp8 = (mode == 2)
        tk = 64 if is_fp8 else 128
        mp, kp = cdiv(M, tm) * tm, cdiv(K, tk) * tk
        _get_workspace(ctx, st, f"{pfx}aq", mp * (kp if is_fp8 else kp // 2))
        _get_workspace(ctx, st, f"{pfx}sfa", (mp // tm) * (kp // tk) * tm * (4 if is_fp8 else 8))
        if mode == 0:
            _get_workspace(ctx, st, f"{pfx}sa", 16)
            ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, "mt_fast_amax_rmsnorm_fwd")
        msfx = "mxfp8_d" if mode == 2 else ("nvfp4_e8" if mode == 5 else "nvfp4_d")
        ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, f"mt_{'res_' if has_res else ''}rmsnorm_fwd_q_{msfx}")


def prepare_res_rmsnorm_bwd_quant(ctx: ExecContext, node: Node) -> None:
    """Pre-allocate dual-dy workspaces & compile kernels for fused BWD_RES_RMSNORM -> GEMM quant."""
    from modeltape.ops.gemm.quant import alloc_dual_dy_buffers

    slot_id, _, dx_m, dw_m, tm_dx, tm_dw, _ = node.attrs["_fused_bwd_res_rmsnorm_dy"]
    da_val = node.outputs[0]
    M, D = numel(da_val.shape[:-1]), da_val.shape[-1]
    st = ctx.streams.get(node.stream)
    alloc_dual_dy_buffers(ctx, st, dx_m, dw_m, M, D, tm_dx, tm_dw, f"dyq{slot_id}_")
    ctx.get_rng_state()
    if dx_m in (0, 1) or dw_m in (0, 1):
        ctx.get_csrc_fn(_RES_RMSNORM_BWD_Q_SRC, "mt_fast_amax_res_rmsnorm_bwd")
    if _use_res_rmsnorm_bwd_2d(M, D):
        ctx.alloc_scratch(node.id, "res_bwd_cr", (M,), "f32")
        ctx.alloc_scratch(node.id, "res_bwd_ir", (M,), "f32")
        ctx.get_csrc_fn(_RES_RMSNORM_BWD_Q_SRC, "mt_res_rmsnorm_bwd_stats")
        ctx.get_csrc_fn(_RES_RMSNORM_BWD_Q_SRC, _RES_RMSNORM_BWD_DUAL2D_FN[(dx_m, dw_m)])
    else:
        ctx.get_csrc_fn(_RES_RMSNORM_BWD_Q_SRC, _RES_RMSNORM_BWD_DUAL_FN[(dx_m, dw_m)])


def _launch_norm_gemm_q(
    ctx: ExecContext,
    node: Node,
    a: GpuTensor,
    b: GpuTensor | None,
    w: GpuTensor,
    normed_out: GpuTensor,
    sum_out: GpuTensor | None,
    ir_t: GpuTensor | None,
    eps: float,
    w_off: float,
    stream: ctypes.c_void_p,
) -> None:
    from modeltape.ops.gemm.quant import _get_workspace

    slot_id, mode, tm, _, K, need_bf16 = node.attrs["_fused_norm_gemm_q"]
    M = numel(a.shape[:-1])
    pfx = f"qcf{slot_id}_"
    is_fp8 = (mode == 2)
    tk = 64 if is_fp8 else 128
    mp, kp = cdiv(M, tm) * tm, cdiv(K, tk) * tk
    kpa = kp if is_fp8 else (kp // 2)
    aq_ptr = _get_workspace(ctx, stream, f"{pfx}aq", mp * kpa).ptr
    sfa_ptr = _get_workspace(ctx, stream, f"{pfx}sfa", (mp // tm) * (kp // tk) * tm * (4 if is_fp8 else 8)).ptr
    sa_ptr = _get_workspace(ctx, stream, f"{pfx}sa", 16).ptr if mode == 0 else 0
    out_id = node.outputs[0].id
    inv_d_ptr, xc_ptr = _resolve_ruiz_ptrs(ctx, out_id) if mode == 0 else (0, 0)
    if sa_ptr:
        fn_am = ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, "mt_fast_amax_rmsnorm_fwd")
        g_am = min(32, max(1, M))
        ctx.drv.launch(
            fn_am, (g_am, 1, 1), (256, 1, 1),
            [
                c_ptr(a.ptr), c_ptr(b.ptr if b is not None else 0), c_ptr(w.ptr),
                c_ptr(sa_ptr), c_ptr(0), c_i64(M), c_i32(K), c_f32(eps), c_f32(w_off),
                c_ptr(inv_d_ptr), c_ptr(xc_ptr),
            ],
            stream,
        )
    has_res = b is not None
    msfx = "mxfp8_d" if mode == 2 else ("nvfp4_e8" if mode == 5 else "nvfp4_d")
    fn_name = f"mt_{'res_' if has_res else ''}rmsnorm_fwd_q_{msfx}"
    fn = ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, fn_name)
    ctx.drv.launch(
        fn, (mp, 1, 1), (256, 1, 1),
        [
            c_ptr(a.ptr), c_ptr(b.ptr if b is not None else 0), c_ptr(w.ptr),
            c_ptr(normed_out.ptr if need_bf16 else 0),
            c_ptr(sum_out.ptr if sum_out is not None else 0),
            c_ptr(ir_t.ptr if ir_t is not None else 0),
            c_ptr(aq_ptr), c_ptr(sfa_ptr), c_ptr(sa_ptr),
            c_i32(M), c_i32(K), c_i32(mp), c_i32(kp), c_i32(tm),
            c_f32(eps), c_f32(w_off), c_ptr(inv_d_ptr),
        ],
        stream,
    )


def _launch_norm_dual_gemm_q(
    ctx: ExecContext,
    node: Node,
    a: GpuTensor,
    b: GpuTensor | None,
    w: GpuTensor,
    sum_out: GpuTensor | None,
    ir_t: GpuTensor,
    eps: float,
    w_off: float,
    stream: ctypes.c_void_p,
) -> None:
    from modeltape.ops.gemm.quant import _get_workspace

    slot_id, mode, tm, M, K = node.attrs["_fused_norm_dual_gemm_q"]
    pfx = f"qcf{slot_id}_"
    is_fp8 = (mode == 2)
    tk = 64 if is_fp8 else 128
    mp_f, kp_f = cdiv(M, tm) * tm, cdiv(K, tk) * tk
    kp_b, mp_b = cdiv(K, 128) * 128, cdiv(M, tk) * tk
    out_id = node.outputs[0].id
    aq_ptr = _get_workspace(ctx, stream, f"{pfx}aq", mp_f * (kp_f if is_fp8 else kp_f // 2)).ptr
    sfa_ptr = _get_workspace(ctx, stream, f"{pfx}sfa", (mp_f // tm) * (kp_f // tk) * tm * (4 if is_fp8 else 8)).ptr
    bq_ptr = ctx.get_aux(out_id, "dwx_q").ptr
    sfb_ptr = ctx.get_aux(out_id, "dwx_sf").ptr
    fwd_sp_ptr = bwd_sp_ptr = inv_d_ptr = xc_ptr = 0
    if mode == 0:
        inv_d_ptr, xc_ptr = _resolve_ruiz_ptrs(ctx, out_id)
        fwd_sp_ptr = _get_workspace(ctx, stream, f"{pfx}sa", 16).ptr
        bwd_sp_ptr = ctx.get_aux(out_id, "dwx_sp").ptr
        fn_am = ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, "mt_fast_amax_rmsnorm_fwd")
        ctx.drv.launch(
            fn_am, (min(32, max(1, M)), 1, 1), (256, 1, 1),
            [
                c_ptr(a.ptr), c_ptr(b.ptr if b is not None else 0), c_ptr(w.ptr),
                c_ptr(fwd_sp_ptr), c_ptr(bwd_sp_ptr),
                c_i64(M), c_i32(K), c_f32(eps), c_f32(w_off),
                c_ptr(inv_d_ptr), c_ptr(xc_ptr),
            ],
            stream,
        )

    has_res = b is not None
    msfx = "mxfp8_d" if mode == 2 else ("nvfp4_e8" if mode == 5 else "nvfp4_d")
    if _use_norm_fwd_dual_2d(M):
        fn_rs = ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, "mt_res_rmsnorm_fwd_rstd" if has_res else "mt_rmsnorm_fwd_rstd")
        ctx.drv.launch(
            fn_rs, (cdiv(M, 8), 1, 1), (256, 1, 1),
            [
                c_ptr(a.ptr), c_ptr(b.ptr if has_res else 0),
                c_ptr(sum_out.ptr if (has_res and sum_out is not None) else 0),
                c_ptr(ir_t.ptr), c_i32(M), c_i32(K), c_f32(eps),
            ],
            stream,
            pdl=True,
        )
        src_h_ptr = sum_out.ptr if (has_res and sum_out is not None) else a.ptr
        gx = cdiv(max(kp_f, kp_b), 128)
        gy = cdiv(max(mp_f, mp_b), 128)
        fn_2d = ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, f"mt_rmsnorm_fwd_dual2d_{msfx}")
        ctx.drv.launch(
            fn_2d, (gx, gy, 1), (256, 1, 1),
            [
                c_ptr(src_h_ptr), c_ptr(w.ptr), c_ptr(ir_t.ptr),
                c_ptr(aq_ptr), c_ptr(sfa_ptr), c_ptr(fwd_sp_ptr),
                c_ptr(bq_ptr), c_ptr(sfb_ptr), c_ptr(bwd_sp_ptr), c_ptr(inv_d_ptr),
                c_i32(M), c_i32(K), c_i32(mp_f), c_i32(kp_f), c_i32(tm),
                c_i32(kp_b), c_i32(mp_b), c_f32(w_off),
            ],
            stream,
            pdl=True,
        )
    else:
        fn_name = f"mt_{'res_' if has_res else ''}rmsnorm_fwd_dual_{msfx}"
        fn_1p = ctx.get_csrc_fn(_RMSNORM_GEMM_Q_SRC, fn_name)
        ctx.drv.launch(
            fn_1p, (cdiv(max(mp_f, mp_b), 128), 1, 1), (256, 1, 1),
            [
                c_ptr(a.ptr), c_ptr(b.ptr if has_res else 0), c_ptr(w.ptr),
                c_ptr(sum_out.ptr if (has_res and sum_out is not None) else 0),
                c_ptr(ir_t.ptr),
                c_ptr(aq_ptr), c_ptr(sfa_ptr), c_ptr(fwd_sp_ptr),
                c_ptr(bq_ptr), c_ptr(sfb_ptr), c_ptr(bwd_sp_ptr), c_ptr(inv_d_ptr),
                c_i32(M), c_i32(K), c_i32(mp_f), c_i32(kp_f), c_i32(tm),
                c_i32(kp_b), c_i32(mp_b), c_f32(eps), c_f32(w_off),
            ],
            stream,
        )


def _launch_res_rmsnorm_bwd_quant(
    ctx: ExecContext,
    node: Node,
    d_norm: GpuTensor,
    d_sum: GpuTensor,
    sum_in: GpuTensor,
    w: GpuTensor,
    da: GpuTensor,
    db: GpuTensor,
    dw: GpuTensor,
    dw_f32: GpuTensor,
    ir_ptr: int,
    rows: int,
    D: int,
    eps: float,
    w_off: float,
    stream: ctypes.c_void_p,
) -> None:
    from modeltape.ops.gemm.quant import alloc_dual_dy_buffers

    drv = ctx.drv
    slot_id, q_idx, dx_m, dw_m, tm_dx, tm_dw, seed_id = node.attrs["_fused_bwd_res_rmsnorm_dy"]
    keep_t = db if q_idx == 0 else da
    dx_q, dx_sf, dx_e, dx_sp, mp_dx, kp_dx, dw_q, dw_sf, dw_e, dw_sp, mp_dw, kp_dw = (
        alloc_dual_dy_buffers(ctx, stream, dx_m, dw_m, rows, D, tm_dx, tm_dw, f"dyq{slot_id}_")
    )
    if dx_sp or dw_sp:
        fn_am = ctx.get_csrc_fn(_RES_RMSNORM_BWD_Q_SRC, "mt_fast_amax_res_rmsnorm_bwd")
        g_am = min(32, max(1, rows))
        drv.launch(
            fn_am, (g_am, 1, 1), (256, 1, 1),
            [
                c_ptr(d_norm.ptr), c_ptr(d_sum.ptr), c_ptr(sum_in.ptr), c_ptr(w.ptr), c_ptr(ir_ptr),
                c_ptr(dx_sp), c_ptr(dw_sp),
                c_i64(rows), c_i32(D), c_f32(eps), c_f32(w_off),
            ],
            stream,
        )
    seed_dx = (int(seed_id) * 2654435761 + 9973) & 0x7FFFFFFF
    seed_dw = (int(seed_id) * 2654435761 + 2 * 9973) & 0x7FFFFFFF
    if _use_res_rmsnorm_bwd_2d(rows, D):
        cr_buf = ctx.get_scratch(node.id, "res_bwd_cr")
        ir_buf = ctx.get_scratch(node.id, "res_bwd_ir")
        fn_st = ctx.get_csrc_fn(_RES_RMSNORM_BWD_Q_SRC, "mt_res_rmsnorm_bwd_stats")
        drv.launch(
            fn_st, (cdiv(rows, 8), 1, 1), (256, 1, 1),
            [
                c_ptr(d_norm.ptr), c_ptr(sum_in.ptr), c_ptr(w.ptr),
                c_ptr(ir_ptr), c_ptr(0 if ir_ptr else ir_buf.ptr), c_ptr(cr_buf.ptr),
                c_i32(rows), c_i32(D), c_f32(eps), c_f32(w_off),
            ],
            stream,
            pdl=True,
        )
        gx = cdiv(max(kp_dx, mp_dw), 128)
        gy = cdiv(max(mp_dx, kp_dw), 128)
        fn_fq2d = ctx.get_csrc_fn(_RES_RMSNORM_BWD_Q_SRC, _RES_RMSNORM_BWD_DUAL2D_FN[(dx_m, dw_m)])
        drv.launch(
            fn_fq2d, (gx, gy, 1), (256, 1, 1),
            [
                c_ptr(d_norm.ptr), c_ptr(d_sum.ptr), c_ptr(sum_in.ptr), c_ptr(w.ptr),
                c_ptr(ir_ptr if ir_ptr else ir_buf.ptr), c_ptr(cr_buf.ptr),
                c_ptr(keep_t.ptr), c_ptr(dw_f32.ptr),
                c_ptr(dx_q), c_ptr(dx_sf), c_ptr(dx_e), c_ptr(dx_sp),
                c_ptr(dw_q), c_ptr(dw_sf), c_ptr(dw_e), c_ptr(dw_sp),
                c_i32(rows), c_i32(D),
                c_i32(mp_dx), c_i32(kp_dx), c_i32(tm_dx),
                c_i32(mp_dw), c_i32(kp_dw), c_i32(tm_dw),
                c_f32(w_off), c_u32(seed_dx), c_u32(seed_dw),
                c_ptr(ctx.get_rng_state().ptr),
            ],
            stream,
            pdl=True,
        )
    else:
        grid_x = cdiv(max(mp_dx, kp_dw), 128)
        smem_bytes = 35840 + D * 4
        fn_fq = ctx.get_csrc_fn(_RES_RMSNORM_BWD_Q_SRC, _RES_RMSNORM_BWD_DUAL_FN[(dx_m, dw_m)])
        drv.launch(
            fn_fq, (grid_x, 1, 1), (256, 1, 1),
            [
                c_ptr(d_norm.ptr), c_ptr(d_sum.ptr), c_ptr(sum_in.ptr), c_ptr(w.ptr), c_ptr(ir_ptr),
                c_ptr(keep_t.ptr), c_ptr(dw_f32.ptr),
                c_ptr(dx_q), c_ptr(dx_sf), c_ptr(dx_e), c_ptr(dx_sp),
                c_ptr(dw_q), c_ptr(dw_sf), c_ptr(dw_e), c_ptr(dw_sp),
                c_i32(rows), c_i32(D),
                c_i32(mp_dx), c_i32(kp_dx), c_i32(tm_dx),
                c_i32(mp_dw), c_i32(kp_dw), c_i32(tm_dw),
                c_f32(eps), c_f32(w_off), c_u32(seed_dx), c_u32(seed_dw),
                c_ptr(ctx.get_rng_state().ptr),
            ],
            stream,
            smem_bytes=smem_bytes,
        )
    if ctx.chunk_idx == ctx.chunk_count - 1:
        _cast_or_copy_f32_grad(ctx, dw_f32, dw, stream)
