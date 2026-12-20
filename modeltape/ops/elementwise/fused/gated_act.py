"""SM121A prep and launchers for streaming FUSED_GATED_ACT and fused gated-act <-> GEMM quant."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.ops.elementwise.norms.common import _resolve_ruiz_ptrs
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr, c_u32
from modeltape.runtime.tensor import GpuTensor

_GATED_SRC = "elementwise/gated_act/gated_act.cu"
_GATED_GEMM_Q_FWD_SRC = "elementwise/gated_act/gated_act_gemm_quant_fwd.cu"
_GATED_GEMM_Q_BWD_SRC = "elementwise/gated_act/gated_act_gemm_quant_bwd.cu"
_GLU_ACT_MAP = {"swiglu": 0, "silu": 0, "geglu": 1, "gelu": 1, "gelu_tanh": 1, "relu2": 2}
_GA_FWD_Q_FN = {
    0: "mt_gated_act_fwd_q_nvfp4_d",
    1: "mt_gated_act_fwd_q_nvfp4_sp",
    2: "mt_gated_act_fwd_q_mxfp8_d",
    3: "mt_gated_act_fwd_q_mxfp8_sp",
    4: "mt_gated_act_fwd_q_nvfp4_adap",
    5: "mt_gated_act_fwd_q_nvfp4_e8",
}
_GA_FWD_DUAL_FN = {
    0: "mt_gated_act_fwd_dual_q_nvfp4_d",
    2: "mt_gated_act_fwd_dual_q_mxfp8_d",
    5: "mt_gated_act_fwd_dual_q_nvfp4_e8",
}
_GA_BWD_DUAL_FN = {
    (1, 3): "mt_gated_act_bwd_dual_nvfp4sp_mxfp8sp",
    (0, 0): "mt_gated_act_bwd_dual_nvfp4d_nvfp4d",
    (1, 1): "mt_gated_act_bwd_dual_nvfp4sp_nvfp4sp",
    (2, 2): "mt_gated_act_bwd_dual_mxfp8d_mxfp8d",
    (3, 3): "mt_gated_act_bwd_dual_mxfp8sp_mxfp8sp",
    (5, 5): "mt_gated_act_bwd_dual_nvfp4e8_nvfp4e8",
}
_GA_BWD_DUAL_S2F6_FN = {
    (1, 3): "mt_gated_act_bwd_dual_s2f6_nvfp4sp_mxfp8sp",
    (0, 0): "mt_gated_act_bwd_dual_s2f6_nvfp4d_nvfp4d",
    (1, 1): "mt_gated_act_bwd_dual_s2f6_nvfp4sp_nvfp4sp",
    (2, 2): "mt_gated_act_bwd_dual_s2f6_mxfp8d_mxfp8d",
    (3, 3): "mt_gated_act_bwd_dual_s2f6_mxfp8sp_mxfp8sp",
    (5, 5): "mt_gated_act_bwd_dual_s2f6_nvfp4e8_nvfp4e8",
}


def prepare_fused_gated_gemm_quant(ctx: ExecContext, node: Node) -> None:
    """Pre-allocate quant workspaces & compile fused gated-act <-> GEMM quant kernels before CG capture."""
    from modeltape.ops.gemm.quant import _get_workspace, alloc_dual_dy_buffers

    if node.op == OpKind.FUSED_GATED_ACT and "_elided_by_gemm_horiz_gated" in node.attrs:
        return
    st = ctx.streams.get(node.stream)
    if node.op == OpKind.FUSED_GATED_ACT and "_fused_fwd_dual_gemm_q" in node.attrs:
        slot_id, mode, tm, M, K = node.attrs["_fused_fwd_dual_gemm_q"]
        out_id = node.outputs[0].id
        pfx = f"qcf{slot_id}_"
        is_fp8 = (mode == 2)
        tk = 64 if is_fp8 else 128
        mp_f, kp_f = cdiv(M, tm) * tm, cdiv(K, tk) * tk
        _get_workspace(ctx, st, f"{pfx}aq", mp_f * (kp_f if is_fp8 else kp_f // 2))
        _get_workspace(ctx, st, f"{pfx}sfa", (mp_f // tm) * (kp_f // tk) * tm * (4 if is_fp8 else 8))
        kp_b, mp_b = cdiv(K, 128) * 128, cdiv(M, tk) * tk
        ctx.alloc_aux(out_id, "dwx_q", (kp_b * (mp_b if is_fp8 else mp_b // 2),), "u8")
        ctx.alloc_aux(out_id, "dwx_sf", ((kp_b // 128) * (mp_b // tk) * 128 * (4 if is_fp8 else 8),), "u8")
        if mode == 0:
            _get_workspace(ctx, st, f"{pfx}sa", 16)
            ctx.alloc_aux(out_id, "dwx_sp", (4,), "f32")
            ctx.get_csrc_fn(_GATED_GEMM_Q_FWD_SRC, "mt_fast_amax_gated_fwd")
        ctx.get_csrc_fn(_GATED_GEMM_Q_FWD_SRC, _GA_FWD_DUAL_FN[mode])
    elif node.op == OpKind.FUSED_GATED_ACT and "_fused_fwd_gemm_q" in node.attrs:
        slot_id, mode, tm, _, M, K, _ = node.attrs["_fused_fwd_gemm_q"]
        pfx = f"qcf{slot_id}_"
        is_adap = (mode == 4)
        is_sp = is_adap or (mode in (1, 3))
        is_fp8 = mode in (2, 3)
        tk = 256 if (is_adap or mode == 1) else (128 if mode in (0, 3, 5) else 64)
        mp, kp = cdiv(M, tm) * tm, cdiv(K, tk) * tk
        num_mk = (mp // tm) * (kp // tk)
        kpa = kp // (2 if is_fp8 else 4) if is_sp else (kp if is_fp8 else kp // 2)
        _get_workspace(ctx, st, f"{pfx}aq", mp * kpa)
        _get_workspace(ctx, st, f"{pfx}sfa", num_mk * tm * (4 if is_fp8 else 8))
        if is_sp:
            _get_workspace(ctx, st, f"{pfx}e", max(64, num_mk * tm * 16))
        if mode in (0, 1, 4):
            _get_workspace(ctx, st, f"{pfx}sa", 16)
        if is_adap:
            _get_workspace(ctx, st, f"{pfx}aq2", mp * (kp // 4))
            _get_workspace(ctx, st, f"{pfx}sfa2", num_mk * tm * 8)
            _get_workspace(ctx, st, f"{pfx}p2sc", num_mk * 4)
            _get_workspace(ctx, st, "p2_ebot", num_mk * 4)
            _get_workspace(ctx, st, "p2_etot", num_mk * 4)
            ctx.get_csrc_fn("gemm/advanced/quant_adaptive.cu", "mt_adaptive_build_pass2_scales")
        if mode in (0, 1, 4):
            ctx.get_csrc_fn(_GATED_GEMM_Q_FWD_SRC, "mt_fast_amax_gated_fwd")
        ctx.get_csrc_fn(_GATED_GEMM_Q_FWD_SRC, _GA_FWD_Q_FN[mode])
    elif node.op == OpKind.BWD_FUSED_GATED_ACT and "_fused_bwd_dy_quant" in node.attrs:
        slot_g, slot_u, dx_m, dw_m, tm_dx, tm_dw, _, _ = node.attrs["_fused_bwd_dy_quant"]
        sh = node.inputs[0].shape
        M, N = numel(sh[:-1]), sh[-1]
        alloc_dual_dy_buffers(ctx, st, dx_m, dw_m, M, N, tm_dx, tm_dw, f"dyq{slot_g}_")
        alloc_dual_dy_buffers(ctx, st, dx_m, dw_m, M, N, tm_dx, tm_dw, f"dyq{slot_u}_")
        use_s2f6 = "_s2f6_ckpt_aux_id" in node.attrs
        if dx_m in (0, 1) or dw_m in (0, 1):
            ctx.get_csrc_fn(_GATED_GEMM_Q_BWD_SRC, "mt_fast_amax_gated_bwd_s2f6" if use_s2f6 else "mt_fast_amax_gated_bwd")
        ctx.get_csrc_fn(_GATED_GEMM_Q_BWD_SRC, (_GA_BWD_DUAL_S2F6_FN if use_s2f6 else _GA_BWD_DUAL_FN)[(dx_m, dw_m)])
        ctx.get_rng_state()
    elif node.op == OpKind.BWD_FUSED_GATED_ACT and "_s2f6_ckpt_aux_id" in node.attrs:
        ctx.get_csrc_fn(_GATED_GEMM_Q_BWD_SRC, "mt_gated_act_bwd_s2f6_bf16")


def _launch_gated_act_fwd_gemm_quant(
    ctx: ExecContext,
    node: Node,
    g: GpuTensor,
    u: GpuTensor,
    out: GpuTensor,
    n: int,
    out_id: int,
    act_type: int,
    stream: ctypes.c_void_p,
) -> bool:
    """Launch fused gated-act -> GEMM quantization (dual or single); returns True if handled."""
    from modeltape.ops.gemm.quant import _get_workspace

    fgd = node.attrs.get("_fused_fwd_dual_gemm_q")
    if fgd is not None:
        slot_id, mode, tm, M, K = fgd
        pfx = f"qcf{slot_id}_"
        is_fp8 = (mode == 2)
        tk = 64 if is_fp8 else 128
        mp_f, kp_f = cdiv(M, tm) * tm, cdiv(K, tk) * tk
        kp_b, mp_b = cdiv(K, 128) * 128, cdiv(M, tk) * tk
        aq_ptr = _get_workspace(ctx, stream, f"{pfx}aq", mp_f * (kp_f if is_fp8 else kp_f // 2)).ptr
        sfa_ptr = _get_workspace(ctx, stream, f"{pfx}sfa", (mp_f // tm) * (kp_f // tk) * tm * (4 if is_fp8 else 8)).ptr
        bq_ptr = ctx.get_aux(out_id, "dwx_q").ptr
        sfb_ptr = ctx.get_aux(out_id, "dwx_sf").ptr
        fwd_sp_ptr = bwd_sp_ptr = inv_d_ptr = xc_ptr = 0
        if mode == 0:
            inv_d_ptr, xc_ptr = _resolve_ruiz_ptrs(ctx, out_id)
            sa_ptr = _get_workspace(ctx, stream, f"{pfx}sa", 16).ptr
            sp_aux = ctx.get_aux(out_id, "dwx_sp").ptr
            fn_am = ctx.get_csrc_fn(_GATED_GEMM_Q_FWD_SRC, "mt_fast_amax_gated_fwd")
            g_am = min(32, max(1, M)) if (inv_d_ptr or xc_ptr) else (16 if n > 65536 else 1)
            ctx.drv.launch(
                fn_am, (g_am, 1, 1), (256, 1, 1),
                [
                    c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(sa_ptr), c_ptr(sp_aux),
                    c_ptr(inv_d_ptr), c_ptr(xc_ptr), c_i64(n), c_i32(M), c_i32(K), c_i32(act_type),
                ],
                stream,
            )
            fwd_sp_ptr = sa_ptr
            bwd_sp_ptr = sp_aux
        gx = cdiv(max(kp_f, kp_b), 128)
        gy = cdiv(max(mp_f, mp_b), 128)
        fn_fd = ctx.get_csrc_fn(_GATED_GEMM_Q_FWD_SRC, _GA_FWD_DUAL_FN[mode])
        ctx.drv.launch(
            fn_fd, (gx, gy, 1), (256, 1, 1),
            [
                c_ptr(g.ptr), c_ptr(u.ptr),
                c_ptr(aq_ptr), c_ptr(sfa_ptr), c_ptr(fwd_sp_ptr),
                c_ptr(bq_ptr), c_ptr(sfb_ptr), c_ptr(bwd_sp_ptr), c_ptr(inv_d_ptr),
                c_i32(M), c_i32(K), c_i32(mp_f), c_i32(kp_f), c_i32(tm),
                c_i32(kp_b), c_i32(mp_b), c_i32(act_type),
            ],
            stream,
        )
        return True

    fgq = node.attrs.get("_fused_fwd_gemm_q")
    if fgq is None:
        return False

    slot_id, mode, tm, frac, M, K, need_bf16 = fgq
    pfx = f"qcf{slot_id}_"
    is_adap = (mode == 4)
    is_sp = is_adap or (mode in (1, 3))
    is_fp8 = mode in (2, 3)
    tk = 256 if (is_adap or mode == 1) else (128 if mode in (0, 3, 5) else 64)
    mp, kp = cdiv(M, tm) * tm, cdiv(K, tk) * tk
    num_mk = (mp // tm) * (kp // tk)
    kpa = kp // (2 if is_fp8 else 4) if is_sp else (kp if is_fp8 else kp // 2)
    aq_ptr = _get_workspace(ctx, stream, f"{pfx}aq", mp * kpa).ptr
    sfa_ptr = _get_workspace(ctx, stream, f"{pfx}sfa", num_mk * tm * (4 if is_fp8 else 8)).ptr
    e_ptr = _get_workspace(ctx, stream, f"{pfx}e", max(64, num_mk * tm * 16)).ptr if is_sp else 0
    sa_ptr = _get_workspace(ctx, stream, f"{pfx}sa", 16).ptr if mode in (0, 1, 4) else 0
    inv_d_ptr, xc_ptr = _resolve_ruiz_ptrs(ctx, out_id) if mode == 0 else (0, 0)
    aq2_ptr = sfa2_ptr = eb_ptr = et_ptr = p2sc_ptr = 0
    if is_adap:
        aq2_ptr = _get_workspace(ctx, stream, f"{pfx}aq2", mp * (kp // 4)).ptr
        sfa2_ptr = _get_workspace(ctx, stream, f"{pfx}sfa2", num_mk * tm * 8).ptr
        eb_ptr = _get_workspace(ctx, stream, "p2_ebot", num_mk * 4).ptr
        et_ptr = _get_workspace(ctx, stream, "p2_etot", num_mk * 4).ptr
        p2sc_ptr = _get_workspace(ctx, stream, f"{pfx}p2sc", num_mk * 4).ptr
        ctx.drv.memset_async(eb_ptr, 0, num_mk * 4, stream)
        ctx.drv.memset_async(et_ptr, 0, num_mk * 4, stream)
    if sa_ptr:
        fn_am = ctx.get_csrc_fn(_GATED_GEMM_Q_FWD_SRC, "mt_fast_amax_gated_fwd")
        g_am = min(32, max(1, M)) if (inv_d_ptr or xc_ptr) else (16 if n > 65536 else 1)
        ctx.drv.launch(
            fn_am, (g_am, 1, 1), (256, 1, 1),
            [
                c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(sa_ptr), c_ptr(0),
                c_ptr(inv_d_ptr), c_ptr(xc_ptr), c_i64(n), c_i32(M), c_i32(K), c_i32(act_type),
            ],
            stream,
        )
    fn_fq = ctx.get_csrc_fn(_GATED_GEMM_Q_FWD_SRC, _GA_FWD_Q_FN[mode])
    ctx.drv.launch(
        fn_fq, (cdiv(mp * (kp // 16), 256), 1, 1), (256, 1, 1),
        [
            c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(out.ptr if need_bf16 else 0),
            c_ptr(aq_ptr), c_ptr(sfa_ptr), c_ptr(e_ptr),
            c_ptr(aq2_ptr), c_ptr(sfa2_ptr), c_ptr(eb_ptr), c_ptr(et_ptr), c_ptr(sa_ptr),
            c_i32(M), c_i32(K), c_i32(mp), c_i32(kp), c_i32(tm), c_i32(act_type), c_ptr(inv_d_ptr),
        ],
        stream,
    )
    if is_adap:
        fn_p2 = ctx.get_csrc_fn("gemm/advanced/quant_adaptive.cu", "mt_adaptive_build_pass2_scales")
        ctx.drv.launch(
            fn_p2, (1, 1, 1), (256, 1, 1),
            [
                c_ptr(eb_ptr), c_ptr(et_ptr), c_ptr(p2sc_ptr),
                c_i32(num_mk), c_f32(frac), c_i32(0), c_u32(0),
            ],
            stream,
        )
    return True


def launch_gated_act_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if "_elided_by_gemm_horiz_gated" in node.attrs:
        return
    g, u, out = ins[0], ins[1], outs[0]
    n = out.numel
    act_str = str(node.attrs.get("act", "swiglu")).lower()
    ckpt_dt = str(node.attrs.get("ckpt_dtype", "bf16") or "bf16").lower()
    out_q = str(node.attrs.get("out_quant", "bf16") or "bf16").lower()
    out_id = node.outputs[0].id
    use_quant_path = (n % 16 == 0) and (
        ckpt_dt in ("mxfp6", "mxfp8") or out_q in ("nvfp4", "mxfp8", "mxfp6", "mxfp4")
    )
    if use_quant_path:
        from modeltape.ops.elementwise.quant_fused import launch_dequant_blk16_to_bf16, launch_gated_act_quant_fwd_raw

        has_qout = out_q in ("nvfp4", "mxfp8", "mxfp6", "mxfp4") and (out_id, "q_data") in ctx.aux
        has_ckpt = ckpt_dt in ("mxfp6", "mxfp8") and (out_id, "ckpt_g_data") in ctx.aux
        o_data = ctx.get_aux(out_id, "q_data") if has_qout else out
        o_sf = ctx.get_aux(out_id, "q_sf") if has_qout else None
        launch_gated_act_quant_fwd_raw(
            ctx, g, u, o_data, o_sf,
            ctx.get_aux(out_id, "ckpt_g_data") if has_ckpt else None,
            ctx.get_aux(out_id, "ckpt_g_sf") if has_ckpt else None,
            ctx.get_aux(out_id, "ckpt_u_data") if has_ckpt else None,
            ctx.get_aux(out_id, "ckpt_u_sf") if has_ckpt else None,
            act_str, out_q if has_qout else "bf16", ckpt_dt if has_ckpt else "bf16", stream,
        )
        if has_qout:
            launch_dequant_blk16_to_bf16(ctx, o_data, o_sf, out, n // 16, out_q, stream)
        return

    act_type = _GLU_ACT_MAP.get(act_str, 0)
    if _launch_gated_act_fwd_gemm_quant(ctx, node, g, u, out, n, out_id, act_type, stream):
        return

    fn = ctx.get_csrc_fn(_GATED_SRC, "mt_gated_act_fwd")
    ctx.drv.launch(
        fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1),
        [c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(out.ptr), c_i64(n), c_i32(act_type)],
        stream,
    )


def _launch_gated_act_bwd_dual_dy(
    ctx: ExecContext,
    fbd: tuple,
    dh: GpuTensor,
    g: GpuTensor,
    u: GpuTensor,
    n: int,
    act_type: int,
    s2f6_aid: int | None,
    stream: ctypes.c_void_p,
) -> None:
    from modeltape.ops.gemm.quant import alloc_dual_dy_buffers

    slot_g, slot_u, dx_m, dw_m, tm_dx, tm_dw, bg_id, bu_id = fbd
    M, N = numel(dh.shape[:-1]), dh.shape[-1]
    g_dx_q, g_dx_sf, g_dx_e, g_dx_sp, mp_dx, kp_dx, g_dw_q, g_dw_sf, g_dw_e, g_dw_sp, mp_dw, kp_dw = (
        alloc_dual_dy_buffers(ctx, stream, dx_m, dw_m, M, N, tm_dx, tm_dw, f"dyq{slot_g}_")
    )
    u_dx_q, u_dx_sf, u_dx_e, u_dx_sp, _, _, u_dw_q, u_dw_sf, u_dw_e, u_dw_sp, _, _ = (
        alloc_dual_dy_buffers(ctx, stream, dx_m, dw_m, M, N, tm_dx, tm_dw, f"dyq{slot_u}_")
    )
    g_sp_m = g_dx_sp or g_dw_sp
    u_sp_m = u_dx_sp or u_dw_sp
    use_s2f6 = s2f6_aid is not None
    if use_s2f6:
        aid = int(s2f6_aid)
        g_cq, g_csf = ctx.get_aux(aid, "s2f6_g_q"), ctx.get_aux(aid, "s2f6_g_sf")
        u_cq, u_csf = ctx.get_aux(aid, "s2f6_u_q"), ctx.get_aux(aid, "s2f6_u_sf")
        src_ptrs = [c_ptr(dh.ptr), c_ptr(g_cq.ptr), c_ptr(g_csf.ptr), c_ptr(u_cq.ptr), c_ptr(u_csf.ptr)]
        amax_tail = [c_ptr(g_sp_m), c_ptr(u_sp_m), c_i32(M), c_i32(N), c_i32(act_type)]
    else:
        src_ptrs = [c_ptr(dh.ptr), c_ptr(g.ptr), c_ptr(u.ptr)]
        amax_tail = [c_ptr(g_sp_m), c_ptr(u_sp_m), c_i64(n), c_i32(act_type)]

    if g_sp_m or u_sp_m:
        fn_am = ctx.get_csrc_fn(
            _GATED_GEMM_Q_BWD_SRC,
            "mt_fast_amax_gated_bwd_s2f6" if use_s2f6 else "mt_fast_amax_gated_bwd",
        )
        g_am = 16 if n > 65536 else 1
        ctx.drv.launch(fn_am, (g_am, 1, 1), (256, 1, 1), src_ptrs + amax_tail, stream)
        if g_dx_sp and g_dw_sp:
            ctx.drv.memcpy_d2d_async(g_dw_sp, g_dx_sp, 16, stream)
        if u_dx_sp and u_dw_sp:
            ctx.drv.memcpy_d2d_async(u_dw_sp, u_dx_sp, 16, stream)

    s_dxg = (int(bg_id) * 2654435761 + 9973) & 0x7FFFFFFF
    s_dwg = (int(bg_id) * 2654435761 + 2 * 9973) & 0x7FFFFFFF
    s_dxu = (int(bu_id) * 2654435761 + 9973) & 0x7FFFFFFF
    s_dwu = (int(bu_id) * 2654435761 + 2 * 9973) & 0x7FFFFFFF
    gx = cdiv(max(kp_dx, mp_dw), 128)
    gy = cdiv(max(mp_dx, kp_dw), 128)
    fn_bd = ctx.get_csrc_fn(
        _GATED_GEMM_Q_BWD_SRC,
        (_GA_BWD_DUAL_S2F6_FN if use_s2f6 else _GA_BWD_DUAL_FN)[(dx_m, dw_m)],
    )
    ctx.drv.launch(
        fn_bd, (gx, gy, 1), (256, 1, 1),
        src_ptrs + [
            c_ptr(g_dx_q), c_ptr(g_dx_sf), c_ptr(g_dx_e), c_ptr(g_dx_sp),
            c_ptr(g_dw_q), c_ptr(g_dw_sf), c_ptr(g_dw_e), c_ptr(g_dw_sp),
            c_ptr(u_dx_q), c_ptr(u_dx_sf), c_ptr(u_dx_e), c_ptr(u_dx_sp),
            c_ptr(u_dw_q), c_ptr(u_dw_sf), c_ptr(u_dw_e), c_ptr(u_dw_sp),
            c_i32(M), c_i32(N), c_i32(mp_dx), c_i32(kp_dx), c_i32(tm_dx), c_i32(tm_dx),
            c_i32(mp_dw), c_i32(kp_dw), c_i32(tm_dw), c_i32(tm_dw),
            c_u32(s_dxg), c_u32(s_dwg), c_u32(s_dxu), c_u32(s_dwu), c_i32(act_type),
            c_ptr(ctx.get_rng_state().ptr),
        ],
        stream,
        smem_bytes=2 * 128 * 136 * 2,
    )


def launch_gated_act_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    dg, du = grad_map[0], grad_map[1]
    n = dys[0].numel
    act_str = str(node.attrs.get("act", "swiglu")).lower()
    ckpt_dt = str(node.attrs.get("ckpt_dtype", "bf16") or "bf16").lower()
    fid = int(node.attrs.get("ckpt_fwd_out_id", fwd_out_ids[0] if fwd_out_ids else -1))
    if (n % 16 == 0) and ckpt_dt in ("mxfp6", "mxfp8") and (fid, "ckpt_g_data") in ctx.aux:
        from modeltape.ops.elementwise.quant_fused import launch_gated_act_quant_bwd_raw

        launch_gated_act_quant_bwd_raw(
            ctx, dys[0],
            ctx.get_aux(fid, "ckpt_g_data"), ctx.get_aux(fid, "ckpt_g_sf"),
            ctx.get_aux(fid, "ckpt_u_data"), ctx.get_aux(fid, "ckpt_u_sf"),
            dg, du, act_str, ckpt_dt, stream,
        )
        return

    g, u = fwd_ins[0], fwd_ins[1]
    act_type = _GLU_ACT_MAP.get(act_str, 0)
    s2f6_aid = node.attrs.get("_s2f6_ckpt_aux_id")
    fbd = node.attrs.get("_fused_bwd_dy_quant")
    if fbd is not None:
        _launch_gated_act_bwd_dual_dy(ctx, fbd, dys[0], g, u, n, act_type, s2f6_aid, stream)
        return

    if s2f6_aid is not None:
        aid = int(s2f6_aid)
        dh = dys[0]
        M, N = numel(dh.shape[:-1]), dh.shape[-1]
        g_cq, g_csf = ctx.get_aux(aid, "s2f6_g_q"), ctx.get_aux(aid, "s2f6_g_sf")
        u_cq, u_csf = ctx.get_aux(aid, "s2f6_u_q"), ctx.get_aux(aid, "s2f6_u_sf")
        f_p16 = cdiv(N, 16) * 16
        fn_s2 = ctx.get_csrc_fn(_GATED_GEMM_Q_BWD_SRC, "mt_gated_act_bwd_s2f6_bf16")
        ctx.drv.launch(
            fn_s2, (cdiv(M * (f_p16 // 8), 256), 1, 1), (256, 1, 1),
            [
                c_ptr(dh.ptr), c_ptr(g_cq.ptr), c_ptr(g_csf.ptr), c_ptr(u_cq.ptr), c_ptr(u_csf.ptr),
                c_ptr(dg.ptr), c_ptr(du.ptr), c_i32(M), c_i32(N), c_i32(act_type),
            ],
            stream,
        )
        return

    fn = ctx.get_csrc_fn(_GATED_SRC, "mt_gated_act_bwd")
    ctx.drv.launch(
        fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1),
        [c_ptr(dys[0].ptr), c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(dg.ptr), c_ptr(du.ptr), c_i64(n), c_i32(act_type)],
        stream,
    )
