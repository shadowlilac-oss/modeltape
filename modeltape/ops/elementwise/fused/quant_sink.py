"""Universal QuantSink-fused codegen elementwise/norm prep and launchers (fwd + bwd)."""

from __future__ import annotations

import ctypes

from modeltape.codegen.elemwise.emit_quant_sink import (
    _synth_norm_sub_ops,
    generate_fused_elemwise_bwd_quant,
    generate_fused_elemwise_fwd_quant,
)
from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.elementwise.norms.common import SM121A_NUM_SMS, _cast_or_copy_f32_grad
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr, c_u32
from modeltape.runtime.tensor import GpuTensor


def prepare_ew_quant_sink(ctx: ExecContext, node: Node) -> bool:
    """Compile & allocate buffers for universal QuantSink-fused fwd/bwd elemwise or norm ops."""
    from modeltape.ops.gemm.quant import _get_workspace, alloc_dual_dy_buffers

    st = ctx.streams.get(node.stream)
    if "_fused_ew_fwd_q" in node.attrs:
        slot_id, mode, tm, M, K, _, emit_dwx = node.attrs["_fused_ew_fwd_q"]
        mode = int(mode)
        out_id = node.outputs[0].id
        is_fp8 = (mode == 2)
        tk = 64 if is_fp8 else 128
        sfb = 4 if is_fp8 else 8
        mp_f, kp_f = cdiv(M, tm) * tm, cdiv(K, tk) * tk
        pfx = f"qcf{slot_id}_"
        _get_workspace(ctx, st, f"{pfx}aq", mp_f * (kp_f if is_fp8 else kp_f // 2))
        _get_workspace(ctx, st, f"{pfx}sfa", (mp_f // tm) * (kp_f // tk) * tm * sfb)
        if emit_dwx:
            kp_b, mp_b = cdiv(K, 128) * 128, cdiv(M, tk) * tk
            ctx.alloc_aux(out_id, "dwx_q", (kp_b * (mp_b if is_fp8 else mp_b // 2),), "u8")
            ctx.alloc_aux(out_id, "dwx_sf", ((kp_b // 128) * (mp_b // tk) * 128 * sfb,), "u8")
        gen = generate_fused_elemwise_fwd_quant(node)
        st_cubin = None
        if gen.stats_kname is not None and gen.stats_source is not None:
            st_cubin, _ = ctx.compile_inline_fn(gen.stats_kname, gen.stats_source, gen.stats_kname)
            ctx.alloc_scratch(node.id, "ewfq_rstd", (M,), "f32")
            if gen.is_ln:
                ctx.alloc_scratch(node.id, "ewfq_mu", (M,), "f32")
        t_cubin, _ = ctx.compile_inline_fn(gen.tile_kname, gen.tile_source, gen.tile_kname)
        ctx.ew_quant_kernels[node.id] = (gen.stats_kname, st_cubin, gen.tile_kname, t_cubin, gen.has_rn, gen.is_ln)
        return True

    if "_fused_ew_bwd_dy" in node.attrs:
        sinks = node.attrs["_fused_ew_bwd_dy"]
        dy_val = node.inputs[0]
        eff_mk = node.attrs.get("_fused_ew_bwd_dy_shape")
        if eff_mk is not None:
            K = int(eff_mk[1])
            M = numel(dy_val.shape) // K
        else:
            M, K = numel(dy_val.shape[:-1]), dy_val.shape[-1]
        for oi, k in enumerate([int(x) for x in node.attrs["diff_indices"]]):
            ov = node.outputs[oi]
            if len(ov.shape) == 1 and ov.shape[0] == K and len(dy_val.shape) > 1:
                ctx.alloc_scratch(node.id, f"ew_g1d_{k}", ov.shape, "f32")
        for _, _, slot_id, dx_m, dw_m, tm_dx, tm_dw, _ in sinks:
            alloc_dual_dy_buffers(ctx, st, int(dx_m), int(dw_m), M, K, int(tm_dx), int(tm_dw), f"dyq{slot_id}_")
        ctx.get_rng_state()
        gen = generate_fused_elemwise_bwd_quant(node)
        st_cubin = None
        if gen.stats_kname is not None and gen.stats_source is not None:
            st_cubin, _ = ctx.compile_inline_fn(gen.stats_kname, gen.stats_source, gen.stats_kname)
            ctx.alloc_scratch(node.id, "ewbq_rstd", (M,), "f32")
            ctx.alloc_scratch(node.id, "ewbq_mdot", (M,), "f32")
            if gen.is_ln:
                ctx.alloc_scratch(node.id, "ewbq_mu", (M,), "f32")
                ctx.alloc_scratch(node.id, "ewbq_mgw", (M,), "f32")
        t_cubin, _ = ctx.compile_inline_fn(gen.tile_kname, gen.tile_source, gen.tile_kname)
        ctx.ew_quant_kernels[node.id] = (gen.stats_kname, st_cubin, gen.tile_kname, t_cubin, gen.has_rn, gen.is_ln)
        return True
    return False


def launch_ew_fwd_quant_sink(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    from modeltape.ops.gemm.quant import _get_workspace

    drv = ctx.drv
    slot_id, mode, tm, _, K, need_bf16, emit_dwx = node.attrs["_fused_ew_fwd_q"]
    mode = int(mode)
    M = numel(outs[0].shape[:-1]) if len(outs[0].shape) >= 2 else numel(ins[0].shape[:-1])
    out_id = node.outputs[0].id
    st_kname, st_cubin, t_kname, t_cubin, has_rn, is_ln = ctx.ew_quant_kernels[node.id]

    is_fp8 = (mode == 2)
    tk = 64 if is_fp8 else 128
    sfb = 4 if is_fp8 else 8
    mp_f, kp_f = cdiv(M, tm) * tm, cdiv(K, tk) * tk
    pfx = f"qcf{slot_id}_"
    aq_ptr = _get_workspace(ctx, stream, f"{pfx}aq", mp_f * (kp_f if is_fp8 else kp_f // 2)).ptr
    sfa_ptr = _get_workspace(ctx, stream, f"{pfx}sfa", (mp_f // tm) * (kp_f // tk) * tm * sfb).ptr

    rstd_t = mu_t = None
    if has_rn and st_kname is not None and st_cubin is not None:
        if node.op == OpKind.RMSNORM and (out_id, "inv_rms") in ctx.aux:
            rstd_t = ctx.get_aux_slice(out_id, "inv_rms", M)
        elif node.op == OpKind.LAYERNORM and (out_id, "ln_rstd") in ctx.aux:
            rstd_t = ctx.get_aux_slice(out_id, "ln_rstd", M)
            mu_t = ctx.get_aux_slice(out_id, "ln_mean", M)
        else:
            rstd_t = ctx.get_scratch(node.id, "ewfq_rstd")
            if is_ln:
                mu_t = ctx.get_scratch(node.id, "ewfq_mu")
        st_args = [c_ptr(t.ptr) for t in ins] + [c_ptr(rstd_t.ptr)]
        if is_ln:
            st_args.append(c_ptr(mu_t.ptr))
        st_args += [c_i64(M), c_i32(K)]
        fn_st = drv.get_function(st_kname, st_cubin.cubin_bytes, st_kname)
        drv.launch(fn_st, (M, 1, 1), (256, 1, 1), st_args, stream, pdl=True)

    t_args = [c_ptr(t.ptr) for t in ins]
    if has_rn:
        t_args.append(c_ptr(rstd_t.ptr))
        if is_ln:
            t_args.append(c_ptr(mu_t.ptr))
    if need_bf16:
        t_args.append(c_ptr(outs[0].ptr))
    t_args += [c_ptr(aq_ptr), c_ptr(sfa_ptr)]

    max_k, max_m = kp_f, mp_f
    if emit_dwx:
        kp_b, mp_b = cdiv(K, 128) * 128, cdiv(M, tk) * tk
        max_k, max_m = max(kp_f, kp_b), max(mp_f, mp_b)
        t_args += [
            c_ptr(ctx.get_aux(out_id, "dwx_q").ptr),
            c_ptr(ctx.get_aux(out_id, "dwx_sf").ptr),
            c_i32(kp_b), c_i32(mp_b),
        ]
    t_args += [c_i32(M), c_i32(K), c_i32(mp_f), c_i32(kp_f), c_i32(tm)]
    fn_t = drv.get_function(t_kname, t_cubin.cubin_bytes, t_kname)
    drv.launch(
        fn_t, (cdiv(max_k, 128), cdiv(max_m, 128), 1), (256, 1, 1),
        t_args, stream, smem_bytes=128 * 136 * 2, pdl=True,
    )


def launch_ew_bwd_quant_sink(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    from modeltape.ops.gemm.quant import alloc_dual_dy_buffers

    drv = ctx.drv
    sinks = node.attrs["_fused_ew_bwd_dy"]
    st_kname, st_cubin, t_kname, t_cubin, has_rn, is_ln = ctx.ew_quant_kernels[node.id]
    _, _, fwd_in_vals = _synth_norm_sub_ops(node)
    n_fwd_in = len(fwd_in_vals)
    dy = ins[0]
    fwd_ins = ins[1 : 1 + n_fwd_in]
    in_tensors = [dy] + fwd_ins
    eff_mk = node.attrs.get("_fused_ew_bwd_dy_shape")
    if eff_mk is not None:
        K = int(eff_mk[1])
        M = numel(dy.shape) // K
    else:
        M, K = numel(dy.shape[:-1]), dy.shape[-1]

    diff_indices = [int(k) for k in node.attrs["diff_indices"]]
    out_by_k = dict(zip(diff_indices, outs))
    q_in_set = {int(s[1]) for s in sinks}
    row1d_grads: list[int] = []
    bf16_full_grads: list[int] = []
    cast_back: list[tuple[GpuTensor, GpuTensor]] = []
    for k in diff_indices:
        ov = out_by_k[k]
        if len(ov.shape) == 1 and ov.shape[0] == K and len(dy.shape) > 1:
            row1d_grads.append(k)
            scr = ctx.get_scratch(node.id, f"ew_g1d_{k}")
            if ctx.chunk_idx == 0:
                drv.memset_async(scr.ptr, 0, scr.nbytes, stream)
            cast_back.append((scr, ov))
        elif k not in q_in_set:
            bf16_full_grads.append(k)

    rstd_t = mdot_t = mu_t = mgw_t = None
    if has_rn and st_kname is not None and st_cubin is not None:
        rstd_t = ctx.get_scratch(node.id, "ewbq_rstd")
        mdot_t = ctx.get_scratch(node.id, "ewbq_mdot")
        st_args = [c_ptr(t.ptr) for t in in_tensors]
        for rk in row1d_grads:
            st_args.append(c_ptr(ctx.get_scratch(node.id, f"ew_g1d_{rk}").ptr))
        st_args += [c_ptr(rstd_t.ptr), c_ptr(mdot_t.ptr)]
        if is_ln:
            mu_t = ctx.get_scratch(node.id, "ewbq_mu")
            mgw_t = ctx.get_scratch(node.id, "ewbq_mgw")
            st_args += [c_ptr(mu_t.ptr), c_ptr(mgw_t.ptr)]
        n_1d = len(row1d_grads)
        use_smem = 1 if (n_1d > 0 and n_1d * K * 4 <= 98304 and (K % 4 == 0)) else 0
        smem_b = (n_1d * K * 4) if use_smem else 0
        grid_x = min(M, SM121A_NUM_SMS * 2) if n_1d > 0 else min(M, SM121A_NUM_SMS * 4)
        st_args += [c_i64(M), c_i32(K), c_i32(use_smem)]
        fn_st = drv.get_function(st_kname, st_cubin.cubin_bytes, st_kname)
        drv.launch(fn_st, (grid_x, 1, 1), (256, 1, 1), st_args, stream, smem_bytes=smem_b, pdl=True)

    t_args = [c_ptr(t.ptr) for t in in_tensors]
    if has_rn:
        t_args += [c_ptr(rstd_t.ptr), c_ptr(mdot_t.ptr)]
        if is_ln:
            t_args += [c_ptr(mu_t.ptr), c_ptr(mgw_t.ptr)]
    for bk in bf16_full_grads:
        t_args.append(c_ptr(out_by_k[bk].ptr))
    if not has_rn:
        for rk in row1d_grads:
            t_args.append(c_ptr(ctx.get_scratch(node.id, f"ew_g1d_{rk}").ptr))

    max_gx_dim = K
    max_gy_dim = M
    for _, _, slot_id, dx_m, dw_m, tm_dx, tm_dw, seed_id in sinks:
        dx_q, dx_sf, _, _, mp_dx, kp_dx, dw_q, dw_sf, _, _, mp_dw, kp_dw = alloc_dual_dy_buffers(
            ctx, stream, int(dx_m), int(dw_m), M, K, int(tm_dx), int(tm_dw), f"dyq{slot_id}_"
        )
        s_dx = (int(seed_id) * 2654435761 + 9973) & 0x7FFFFFFF
        s_dw = (int(seed_id) * 2654435761 + 2 * 9973) & 0x7FFFFFFF
        max_gx_dim = max(max_gx_dim, kp_dx, mp_dw)
        max_gy_dim = max(max_gy_dim, mp_dx, kp_dw)
        t_args += [
            c_ptr(dx_q), c_ptr(dx_sf), c_ptr(dw_q), c_ptr(dw_sf),
            c_i32(mp_dx), c_i32(kp_dx), c_i32(int(tm_dx)),
            c_i32(mp_dw), c_i32(kp_dw), c_i32(int(tm_dw)),
            c_u32(s_dx), c_u32(s_dw),
        ]
    t_args += [c_i32(M), c_i32(K), c_ptr(ctx.get_rng_state().ptr)]
    fn_t = drv.get_function(t_kname, t_cubin.cubin_bytes, t_kname)
    smem_b = (2 * 128 * 136 * 2) if len(sinks) == 2 else (128 * 136 * 2)
    drv.launch(
        fn_t, (cdiv(max_gx_dim, 128), cdiv(max_gy_dim, 128), 1), (256, 1, 1),
        t_args, stream, smem_bytes=smem_b, pdl=True,
    )

    if ctx.chunk_idx == ctx.chunk_count - 1:
        for scr, dst in cast_back:
            _cast_or_copy_f32_grad(ctx, scr, dst, stream)
