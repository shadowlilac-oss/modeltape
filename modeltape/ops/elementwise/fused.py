"""SM121A launchers for auto-generated FUSED_ELEMWISE and 256-bit streaming FUSED_GATED_ACT."""

from __future__ import annotations

import ctypes

from modeltape.codegen.elemwise.compile import dropout_base_salt
from modeltape.codegen.elemwise_cuda import generate_fused_elemwise_bwd, generate_fused_elemwise_fwd
from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.ops.elementwise.norms import SM121A_NUM_SMS
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr, c_u32
from modeltape.runtime.tensor import GpuTensor

_GATED_SRC = "elementwise/gated_act.cu"
_GATED_GEMM_Q_SRC = "elementwise/gated_act_gemm_quant.cu"
_GLU_ACT_MAP = {"swiglu": 0, "silu": 0, "geglu": 1, "gelu": 1, "gelu_tanh": 1, "relu2": 2}
_GA_FWD_Q_FN = {
    0: "mt_gated_act_fwd_q_nvfp4_d",
    1: "mt_gated_act_fwd_q_nvfp4_sp",
    2: "mt_gated_act_fwd_q_mxfp8_d",
    3: "mt_gated_act_fwd_q_mxfp8_sp",
    4: "mt_gated_act_fwd_q_nvfp4_adap",
}
_GA_FWD_DUAL_FN = {
    0: "mt_gated_act_fwd_dual_q_nvfp4_d",
    2: "mt_gated_act_fwd_dual_q_mxfp8_d",
}
_GA_BWD_DUAL_FN = {
    (1, 3): "mt_gated_act_bwd_dual_nvfp4sp_mxfp8sp",
    (0, 0): "mt_gated_act_bwd_dual_nvfp4d_nvfp4d",
    (1, 1): "mt_gated_act_bwd_dual_nvfp4sp_nvfp4sp",
    (2, 2): "mt_gated_act_bwd_dual_mxfp8d_mxfp8d",
    (3, 3): "mt_gated_act_bwd_dual_mxfp8sp_mxfp8sp",
}


def prepare_fused_gated_gemm_quant(ctx: ExecContext, node: Node) -> None:
    """Pre-allocate quant workspaces & compile fused gated-act <-> GEMM quant kernels before CG capture."""
    from modeltape.ops.gemm.quant import _get_workspace, alloc_dual_dy_buffers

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
        if not is_fp8:
            _get_workspace(ctx, st, f"{pfx}sa", 16)
            ctx.alloc_aux(out_id, "dwx_sp", (4,), "f32")
            ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, "mt_fast_amax_gated_fwd")
        ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, _GA_FWD_DUAL_FN[mode])
    elif node.op == OpKind.FUSED_GATED_ACT and "_fused_fwd_gemm_q" in node.attrs:
        slot_id, mode, tm, _, M, K, _ = node.attrs["_fused_fwd_gemm_q"]
        pfx = f"qcf{slot_id}_"
        is_adap = (mode == 4)
        is_sp = is_adap or (mode in (1, 3))
        is_fp8 = mode in (2, 3)
        tk = 256 if (is_adap or mode == 1) else (128 if mode in (0, 3) else 64)
        mp, kp = cdiv(M, tm) * tm, cdiv(K, tk) * tk
        num_mk = (mp // tm) * (kp // tk)
        kpa = kp // (2 if is_fp8 else 4) if is_sp else (kp if is_fp8 else kp // 2)
        _get_workspace(ctx, st, f"{pfx}aq", mp * kpa)
        _get_workspace(ctx, st, f"{pfx}sfa", num_mk * tm * (4 if is_fp8 else 8))
        if is_sp:
            _get_workspace(ctx, st, f"{pfx}e", max(64, num_mk * tm * 16))
        if not is_fp8:
            _get_workspace(ctx, st, f"{pfx}sa", 16)
        if is_adap:
            _get_workspace(ctx, st, f"{pfx}aq2", mp * (kp // 4))
            _get_workspace(ctx, st, f"{pfx}sfa2", num_mk * tm * 8)
            _get_workspace(ctx, st, f"{pfx}p2sc", num_mk * 4)
            _get_workspace(ctx, st, "p2_ebot", num_mk * 4)
            _get_workspace(ctx, st, "p2_etot", num_mk * 4)
            ctx.get_csrc_fn("gemm/advanced/quant_adaptive.cu", "mt_adaptive_build_pass2_scales")
        if not is_fp8:
            ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, "mt_fast_amax_gated_fwd")
        ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, _GA_FWD_Q_FN[mode])
    elif node.op == OpKind.BWD_FUSED_GATED_ACT and "_fused_bwd_dy_quant" in node.attrs:
        slot_g, slot_u, dx_m, dw_m, tm_dx, tm_dw, _, _ = node.attrs["_fused_bwd_dy_quant"]
        sh = node.inputs[0].shape
        M, N = numel(sh[:-1]), sh[-1]
        alloc_dual_dy_buffers(ctx, st, dx_m, dw_m, M, N, tm_dx, tm_dw, f"dyq{slot_g}_")
        alloc_dual_dy_buffers(ctx, st, dx_m, dw_m, M, N, tm_dx, tm_dw, f"dyq{slot_u}_")
        if dx_m in (0, 1) or dw_m in (0, 1):
            ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, "mt_fast_amax_gated_bwd")
        ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, _GA_BWD_DUAL_FN[(dx_m, dw_m)])


def prepare_fused(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op == OpKind.FUSED_ELEMWISE:
        gen = generate_fused_elemwise_fwd(node)
        cubin, _ = ctx.compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
        bs = dropout_base_salt(node.attrs["sub_ops"]) if gen.has_dropout else 0
        if gen.has_dropout:
            ctx.get_rng_state()
        ctx.elemwise_kernels[node.id] = (gen.kernel_name, cubin, gen.is_row_reduce, gen.has_dropout, bs)
    elif op == OpKind.FUSED_ELEMWISE_BWD:
        gen = generate_fused_elemwise_bwd(node)
        cubin, _ = ctx.compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
        bs = dropout_base_salt(node.attrs["sub_ops"]) if gen.has_dropout else 0
        if gen.has_dropout:
            ctx.get_rng_state()
        ctx.elemwise_kernels[node.id] = (gen.kernel_name, cubin, gen.is_row_reduce, gen.has_dropout, bs)
        anchor_shape = node.inputs[0].shape
        d_last = anchor_shape[-1] if anchor_shape else 1
        fwd_ins = node.inputs[1:]
        for k in node.attrs["diff_indices"]:
            iv = fwd_ins[k]
            if len(iv.shape) == 1 and iv.shape[0] == d_last and len(anchor_shape) > 1:
                ctx.alloc_scratch(node.id, f"ew_g1d_{k}", iv.shape, "f32")


def launch_fused_elemwise_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    kname, cubin, is_row_reduce, has_dropout, base_salt = ctx.elemwise_kernels[node.id]
    fn = drv.get_function(kname, cubin.cubin_bytes, kname)
    out = outs[0]
    D = out.shape[-1] if out.shape else 1
    args = [c_ptr(t.ptr) for t in ins]
    if has_dropout:
        args.extend([c_ptr(ctx.get_rng_state().ptr), c_u32(base_salt)])
    args.append(c_ptr(out.ptr))
    if is_row_reduce:
        rows = numel(out.shape[:-1])
        args += [c_i64(rows), c_i32(D)]
        drv.launch(fn, (rows, 1, 1), (256, 1, 1), args, stream)
    else:
        n = out.numel
        args += [c_i64(n), c_i32(D)]
        drv.launch(fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1), args, stream)


def launch_fused_elemwise_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    kname, cubin, is_row_reduce, has_dropout, base_salt = ctx.elemwise_kernels[node.id]
    fn = drv.get_function(kname, cubin.cubin_bytes, kname)
    dy = ins[0]
    fwd_ins = ins[1:]
    diff_indices: list[int] = list(node.attrs["diff_indices"])
    anchor_shape = dy.shape
    D = anchor_shape[-1] if anchor_shape else 1

    out_ptrs: list[int] = []
    cast_back: list[tuple[GpuTensor, GpuTensor]] = []
    n_row1d_grads = 0
    for k, out_t in zip(diff_indices, outs):
        iv = fwd_ins[k]
        if len(iv.shape) == 1 and iv.shape[0] == D and len(anchor_shape) > 1:
            scr = ctx.get_scratch(node.id, f"ew_g1d_{k}")
            drv.memset_async(scr.ptr, 0, scr.nbytes, stream)
            out_ptrs.append(scr.ptr)
            cast_back.append((scr, out_t))
            n_row1d_grads += 1
        else:
            out_ptrs.append(out_t.ptr)

    args = [c_ptr(t.ptr) for t in ins]
    if has_dropout:
        args.extend([c_ptr(ctx.get_rng_state().ptr), c_u32(base_salt)])
    args += [c_ptr(p) for p in out_ptrs]
    if is_row_reduce:
        rows = numel(anchor_shape[:-1])
        use_smem = 1 if (n_row1d_grads > 0 and n_row1d_grads * D * 4 <= 81920 and (D % 4 == 0)) else 0
        smem_bytes = (n_row1d_grads * D * 4) if use_smem else 0
        grid_x = min(rows, SM121A_NUM_SMS * 2) if n_row1d_grads > 0 else min(rows, SM121A_NUM_SMS * 4)
        args += [c_i64(rows), c_i32(D), c_i32(use_smem)]
        drv.launch(fn, (grid_x, 1, 1), (256, 1, 1), args, stream, smem_bytes=smem_bytes)
    else:
        n = dy.numel
        args += [c_i64(n), c_i32(D)]
        drv.launch(fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1), args, stream)

    for scr, dst in cast_back:
        if dst.dtype == "bf16":
            ctx.cast_f32_to_bf16(scr, dst, stream)
        else:
            drv.memcpy_d2d_async(dst.ptr, scr.ptr, dst.nbytes, stream)


def launch_gated_act_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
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
    fgd = node.attrs.get("_fused_fwd_dual_gemm_q")
    if fgd is not None:
        from modeltape.ops.gemm.quant import _get_workspace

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
        sp_ptr = 0
        if not is_fp8:
            sa_ptr = _get_workspace(ctx, stream, f"{pfx}sa", 16).ptr
            sp_aux = ctx.get_aux(out_id, "dwx_sp").ptr
            fn_am = ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, "mt_fast_amax_gated_fwd")
            ctx.drv.launch(
                fn_am, (1, 1, 1), (256, 1, 1),
                [c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(sp_aux), c_i64(n), c_i32(act_type)],
                stream,
            )
            ctx.drv.memcpy_d2d_async(sa_ptr, sp_aux, 16, stream)
            sp_ptr = sp_aux
        gx = cdiv(max(kp_f, kp_b), 128)
        gy = cdiv(max(mp_f, mp_b), 128)
        fn_fd = ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, _GA_FWD_DUAL_FN[mode])
        ctx.drv.launch(
            fn_fd, (gx, gy, 1), (256, 1, 1),
            [
                c_ptr(g.ptr), c_ptr(u.ptr),
                c_ptr(aq_ptr), c_ptr(sfa_ptr), c_ptr(sp_ptr),
                c_ptr(bq_ptr), c_ptr(sfb_ptr),
                c_i32(M), c_i32(K), c_i32(mp_f), c_i32(kp_f), c_i32(tm),
                c_i32(kp_b), c_i32(mp_b), c_i32(act_type),
            ],
            stream,
        )
        return

    fgq = node.attrs.get("_fused_fwd_gemm_q")
    if fgq is not None:
        from modeltape.ops.gemm.quant import _get_workspace

        slot_id, mode, tm, frac, M, K, need_bf16 = fgq
        pfx = f"qcf{slot_id}_"
        is_adap = (mode == 4)
        is_sp = is_adap or (mode in (1, 3))
        is_fp8 = mode in (2, 3)
        tk = 256 if (is_adap or mode == 1) else (128 if mode in (0, 3) else 64)
        mp, kp = cdiv(M, tm) * tm, cdiv(K, tk) * tk
        num_mk = (mp // tm) * (kp // tk)
        kpa = kp // (2 if is_fp8 else 4) if is_sp else (kp if is_fp8 else kp // 2)
        aq_ptr = _get_workspace(ctx, stream, f"{pfx}aq", mp * kpa).ptr
        sfa_ptr = _get_workspace(ctx, stream, f"{pfx}sfa", num_mk * tm * (4 if is_fp8 else 8)).ptr
        e_ptr = _get_workspace(ctx, stream, f"{pfx}e", max(64, num_mk * tm * 16)).ptr if is_sp else 0
        sa_ptr = _get_workspace(ctx, stream, f"{pfx}sa", 16).ptr if not is_fp8 else 0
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
            fn_am = ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, "mt_fast_amax_gated_fwd")
            ctx.drv.launch(
                fn_am, (1, 1, 1), (256, 1, 1),
                [c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(sa_ptr), c_i64(n), c_i32(act_type)],
                stream,
            )
        fn_fq = ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, _GA_FWD_Q_FN[mode])
        ctx.drv.launch(
            fn_fq, (cdiv(mp * (kp // 16), 256), 1, 1), (256, 1, 1),
            [
                c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(out.ptr if need_bf16 else 0),
                c_ptr(aq_ptr), c_ptr(sfa_ptr), c_ptr(e_ptr),
                c_ptr(aq2_ptr), c_ptr(sfa2_ptr), c_ptr(eb_ptr), c_ptr(et_ptr), c_ptr(sa_ptr),
                c_i32(M), c_i32(K), c_i32(mp), c_i32(kp), c_i32(tm), c_i32(act_type),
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
        return

    fn = ctx.get_csrc_fn(_GATED_SRC, "mt_gated_act_fwd")
    ctx.drv.launch(
        fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1),
        [c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(out.ptr), c_i64(n), c_i32(act_type)],
        stream,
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
    fbd = node.attrs.get("_fused_bwd_dy_quant")
    if fbd is not None:
        from modeltape.ops.gemm.quant import alloc_dual_dy_buffers

        slot_g, slot_u, dx_m, dw_m, tm_dx, tm_dw, bg_id, bu_id = fbd
        dh = dys[0]
        M, N = numel(dh.shape[:-1]), dh.shape[-1]
        g_dx_q, g_dx_sf, g_dx_e, g_dx_sp, mp_dx, kp_dx, g_dw_q, g_dw_sf, g_dw_e, g_dw_sp, mp_dw, kp_dw = (
            alloc_dual_dy_buffers(ctx, stream, dx_m, dw_m, M, N, tm_dx, tm_dw, f"dyq{slot_g}_")
        )
        u_dx_q, u_dx_sf, u_dx_e, u_dx_sp, _, _, u_dw_q, u_dw_sf, u_dw_e, u_dw_sp, _, _ = (
            alloc_dual_dy_buffers(ctx, stream, dx_m, dw_m, M, N, tm_dx, tm_dw, f"dyq{slot_u}_")
        )
        g_sp_m = g_dx_sp or g_dw_sp
        u_sp_m = u_dx_sp or u_dw_sp
        if g_sp_m or u_sp_m:
            fn_am = ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, "mt_fast_amax_gated_bwd")
            ctx.drv.launch(
                fn_am, (1, 1, 1), (256, 1, 1),
                [c_ptr(dh.ptr), c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(g_sp_m), c_ptr(u_sp_m), c_i64(n), c_i32(act_type)],
                stream,
            )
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
        fn_bd = ctx.get_csrc_fn(_GATED_GEMM_Q_SRC, _GA_BWD_DUAL_FN[(dx_m, dw_m)])
        ctx.drv.launch(
            fn_bd, (gx, gy, 1), (256, 1, 1),
            [
                c_ptr(dh.ptr), c_ptr(g.ptr), c_ptr(u.ptr),
                c_ptr(g_dx_q), c_ptr(g_dx_sf), c_ptr(g_dx_e), c_ptr(g_dx_sp),
                c_ptr(g_dw_q), c_ptr(g_dw_sf), c_ptr(g_dw_e), c_ptr(g_dw_sp),
                c_ptr(u_dx_q), c_ptr(u_dx_sf), c_ptr(u_dx_e), c_ptr(u_dx_sp),
                c_ptr(u_dw_q), c_ptr(u_dw_sf), c_ptr(u_dw_e), c_ptr(u_dw_sp),
                c_i32(M), c_i32(N), c_i32(mp_dx), c_i32(kp_dx), c_i32(tm_dx), c_i32(tm_dx),
                c_i32(mp_dw), c_i32(kp_dw), c_i32(tm_dw), c_i32(tm_dw),
                c_u32(s_dxg), c_u32(s_dwg), c_u32(s_dxu), c_u32(s_dwu), c_i32(act_type),
            ],
            stream,
            smem_bytes=2 * 128 * 136 * 2,
        )
        return

    fn = ctx.get_csrc_fn(_GATED_SRC, "mt_gated_act_bwd")
    ctx.drv.launch(
        fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1),
        [c_ptr(dys[0].ptr), c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(dg.ptr), c_ptr(du.ptr), c_i64(n), c_i32(act_type)],
        stream,
    )
