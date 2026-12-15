"""Thin SM121A launchers for RMSNorm, Res+RMSNorm, RoPE, QK-Norm+RoPE, SwiGLU/GeGLU, and auto-generated FUSED_ELEMWISE."""

from __future__ import annotations

import ctypes

from modeltape.codegen.elemwise_cuda import generate_fused_elemwise_bwd, generate_fused_elemwise_fwd
from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def prepare_elementwise(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op == OpKind.FUSED_ELEMWISE:
        gen = generate_fused_elemwise_fwd(node)
        cubin, _ = ctx.compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
        ctx.elemwise_kernels[node.id] = (gen.kernel_name, cubin, gen.is_row_reduce)
    elif op == OpKind.FUSED_ELEMWISE_BWD:
        gen = generate_fused_elemwise_bwd(node)
        cubin, _ = ctx.compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
        ctx.elemwise_kernels[node.id] = (gen.kernel_name, cubin, gen.is_row_reduce)
        # Allocate f32 scratch for any 1D broadcast weight inputs needing atomicAdd
        anchor_shape = node.inputs[0].shape
        d_last = anchor_shape[-1] if anchor_shape else 1
        fwd_ins = node.inputs[1:]
        for k in node.attrs["diff_indices"]:
            iv = fwd_ins[k]
            if len(iv.shape) == 1 and iv.shape[0] == d_last and len(anchor_shape) > 1:
                ctx.alloc_scratch(node.id, f"ew_g1d_{k}", iv.shape, "f32")
    elif op in (OpKind.BWD_RMSNORM, OpKind.BWD_RES_RMSNORM):
        n_dy = int(node.attrs["n_out_grads"])
        w_idx = 1 if op == OpKind.BWD_RMSNORM else 2
        w_shape = node.inputs[n_dy + w_idx].shape
        ctx.alloc_scratch(node.id, "dw_f32", w_shape, "f32")
    elif op == OpKind.BWD_QK_NORM_ROPE:
        n_dy = int(node.attrs["n_out_grads"])
        wq_shape = node.inputs[n_dy + 2].shape
        wk_shape = node.inputs[n_dy + 3].shape
        ctx.alloc_scratch(node.id, "dwq_f32", wq_shape, "f32")
        ctx.alloc_scratch(node.id, "dwk_f32", wk_shape, "f32")


def launch_elementwise(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    drv = ctx.drv

    # --- Auto-generated FUSED_ELEMWISE (Fwd + Bwd) ---
    if op == OpKind.FUSED_ELEMWISE:
        kname, cubin, is_row_reduce = ctx.elemwise_kernels[node.id]
        fn = drv.get_function(kname, cubin.cubin_bytes, kname)
        out = outs[0]
        D = out.shape[-1] if out.shape else 1
        args = [c_ptr(t.ptr) for t in ins] + [c_ptr(out.ptr)]
        if is_row_reduce:
            rows = numel(out.shape[:-1])
            args += [c_i64(rows), c_i32(D)]
            drv.launch(fn, (rows, 1, 1), (256, 1, 1), args, stream)
        else:
            n = out.numel
            args += [c_i64(n), c_i32(D)]
            drv.launch(fn, (cdiv(n, 1024), 1, 1), (256, 1, 1), args, stream)
        return

    if op == OpKind.FUSED_ELEMWISE_BWD:
        kname, cubin, is_row_reduce = ctx.elemwise_kernels[node.id]
        fn = drv.get_function(kname, cubin.cubin_bytes, kname)
        dy = ins[0]
        fwd_ins = ins[1:]
        diff_indices: list[int] = list(node.attrs["diff_indices"])
        anchor_shape = dy.shape
        D = anchor_shape[-1] if anchor_shape else 1

        out_ptrs: list[int] = []
        cast_back: list[tuple[GpuTensor, GpuTensor]] = []
        for k, out_t in zip(diff_indices, outs):
            iv = fwd_ins[k]
            if len(iv.shape) == 1 and iv.shape[0] == D and len(anchor_shape) > 1:
                scr = ctx.get_scratch(node.id, f"ew_g1d_{k}")
                drv.memset_async(scr.ptr, 0, scr.nbytes, stream)
                out_ptrs.append(scr.ptr)
                cast_back.append((scr, out_t))
            else:
                out_ptrs.append(out_t.ptr)

        args = [c_ptr(t.ptr) for t in ins] + [c_ptr(p) for p in out_ptrs]
        if is_row_reduce:
            rows = numel(anchor_shape[:-1])
            args += [c_i64(rows), c_i32(D)]
            drv.launch(fn, (rows, 1, 1), (256, 1, 1), args, stream)
        else:
            n = dy.numel
            args += [c_i64(n), c_i32(D)]
            drv.launch(fn, (cdiv(n, 1024), 1, 1), (256, 1, 1), args, stream)

        for scr, dst in cast_back:
            if dst.dtype == "bf16":
                ctx.cast_f32_to_bf16(scr, dst, stream)
            else:
                drv.memcpy_d2d_async(dst.ptr, scr.ptr, dst.nbytes, stream)
        return

    # --- Standalone RMSNorm ---
    if op == OpKind.RMSNORM:
        x, w = ins[0], ins[1]
        y = outs[0]
        rows = numel(x.shape[:-1])
        D = x.shape[-1]
        eps = float(node.attrs.get("eps", 1e-6))
        fn = ctx.get_csrc_fn("elementwise/norms_rope.cu", "mt_rmsnorm_fwd")
        drv.launch(
            fn, (rows, 1, 1), (256, 1, 1),
            [c_ptr(x.ptr), c_ptr(w.ptr), c_ptr(y.ptr), c_i64(rows), c_i32(D), c_f32(eps)],
            stream,
        )
        return

    if op == OpKind.BWD_RMSNORM:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        x, w = fwd_ins[0], fwd_ins[1]
        dx = grad_map[0]
        dw = grad_map[1]
        dw_f32 = ctx.get_scratch(node.id, "dw_f32")
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
        rows = numel(x.shape[:-1])
        D = x.shape[-1]
        eps = float(node.attrs.get("eps", 1e-6))
        fn = ctx.get_csrc_fn("elementwise/norms_rope.cu", "mt_rmsnorm_bwd")
        drv.launch(
            fn, (rows, 1, 1), (256, 1, 1),
            [c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(w.ptr), c_ptr(dx.ptr), c_ptr(dw_f32.ptr), c_i64(rows), c_i32(D), c_f32(eps)],
            stream,
        )
        if dw.dtype == "bf16":
            ctx.cast_f32_to_bf16(dw_f32, dw, stream)
        else:
            drv.memcpy_d2d_async(dw.ptr, dw_f32.ptr, dw.nbytes, stream)
        return

    # --- Fused Residual + RMSNorm ---
    if op == OpKind.RES_RMSNORM:
        a, b, w = ins[0], ins[1], ins[2]
        normed_out, sum_out = outs[0], outs[1]
        rows = numel(a.shape[:-1])
        D = a.shape[-1]
        eps = float(node.attrs.get("eps", 1e-6))
        fn = ctx.get_csrc_fn("elementwise/norms_rope.cu", "mt_res_rmsnorm_fwd")
        drv.launch(
            fn, (rows, 1, 1), (256, 1, 1),
            [c_ptr(a.ptr), c_ptr(b.ptr), c_ptr(w.ptr), c_ptr(normed_out.ptr), c_ptr(sum_out.ptr), c_i64(rows), c_i32(D), c_f32(eps)],
            stream,
        )
        return

    if op == OpKind.BWD_RES_RMSNORM:
        dys, fwd_ins, fwd_outs, grad_map, _ = extract_bwd_parts(node, ins, outs)
        d_norm, d_sum = dys[0], dys[1]
        w = fwd_ins[2]
        sum_in = fwd_outs[1]
        da, db, dw = grad_map[0], grad_map[1], grad_map[2]
        dw_f32 = ctx.get_scratch(node.id, "dw_f32")
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
        rows = numel(sum_in.shape[:-1])
        D = sum_in.shape[-1]
        eps = float(node.attrs.get("eps", 1e-6))
        fn = ctx.get_csrc_fn("elementwise/norms_rope.cu", "mt_res_rmsnorm_bwd")
        drv.launch(
            fn, (rows, 1, 1), (256, 1, 1),
            [
                c_ptr(d_norm.ptr), c_ptr(d_sum.ptr), c_ptr(sum_in.ptr), c_ptr(w.ptr),
                c_ptr(da.ptr), c_ptr(db.ptr), c_ptr(dw_f32.ptr), c_i64(rows), c_i32(D), c_f32(eps),
            ],
            stream,
        )
        if dw.dtype == "bf16":
            ctx.cast_f32_to_bf16(dw_f32, dw, stream)
        else:
            drv.memcpy_d2d_async(dw.ptr, dw_f32.ptr, dw.nbytes, stream)
        return

    # --- RoPE (single or dual Q/K) ---
    if op == OpKind.ROPE:
        theta = float(node.attrs.get("theta", 10000.0))
        fn = ctx.get_csrc_fn("elementwise/norms_rope.cu", "mt_rope_single")
        if len(outs) == 2:
            q, k, pos = ins[0], ins[1], ins[2]
            for x_t, y_t in ((q, outs[0]), (k, outs[1])):
                T, H, Dh = x_t.shape
                drv.launch(
                    fn, (T, H, 1), (min(256, max(32, Dh // 2)), 1, 1),
                    [c_ptr(x_t.ptr), c_ptr(pos.ptr), c_ptr(y_t.ptr), c_i32(T), c_i32(H), c_i32(Dh), c_f32(theta), c_i32(0)],
                    stream,
                )
        else:
            x, pos = ins[0], ins[1]
            T, H, Dh = x.shape
            drv.launch(
                fn, (T, H, 1), (min(256, max(32, Dh // 2)), 1, 1),
                [c_ptr(x.ptr), c_ptr(pos.ptr), c_ptr(outs[0].ptr), c_i32(T), c_i32(H), c_i32(Dh), c_f32(theta), c_i32(0)],
                stream,
            )
        return

    if op == OpKind.BWD_ROPE:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        theta = float(node.attrs.get("theta", 10000.0))
        fn = ctx.get_csrc_fn("elementwise/norms_rope.cu", "mt_rope_single")
        if len(dys) == 2:
            pos = fwd_ins[2]
            for idx in (0, 1):
                dy_t, dx_t = dys[idx], grad_map[idx]
                T, H, Dh = dy_t.shape
                drv.launch(
                    fn, (T, H, 1), (min(256, max(32, Dh // 2)), 1, 1),
                    [c_ptr(dy_t.ptr), c_ptr(pos.ptr), c_ptr(dx_t.ptr), c_i32(T), c_i32(H), c_i32(Dh), c_f32(theta), c_i32(1)],
                    stream,
                )
        else:
            pos = fwd_ins[1]
            dy_t, dx_t = dys[0], grad_map[0]
            T, H, Dh = dy_t.shape
            drv.launch(
                fn, (T, H, 1), (min(256, max(32, Dh // 2)), 1, 1),
                [c_ptr(dy_t.ptr), c_ptr(pos.ptr), c_ptr(dx_t.ptr), c_i32(T), c_i32(H), c_i32(Dh), c_f32(theta), c_i32(1)],
                stream,
            )
        return

    # --- Fused QK-RMSNorm + RoPE ---
    if op == OpKind.QK_NORM_ROPE:
        q, k, wq, wk, pos = ins[0], ins[1], ins[2], ins[3], ins[4]
        theta = float(node.attrs.get("theta", 10000.0))
        eps = float(node.attrs.get("eps", 1e-6))
        fn = ctx.get_csrc_fn("elementwise/norms_rope.cu", "mt_qk_norm_rope_fwd")
        for x_t, w_t, y_t in ((q, wq, outs[0]), (k, wk, outs[1])):
            T, H, Dh = x_t.shape
            drv.launch(
                fn, (T, H, 1), (256, 1, 1),
                [c_ptr(x_t.ptr), c_ptr(w_t.ptr), c_ptr(pos.ptr), c_ptr(y_t.ptr), c_i32(T), c_i32(H), c_i32(Dh), c_f32(theta), c_f32(eps)],
                stream,
            )
        return

    if op == OpKind.BWD_QK_NORM_ROPE:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        q, k, wq, wk, pos = fwd_ins[0], fwd_ins[1], fwd_ins[2], fwd_ins[3], fwd_ins[4]
        theta = float(node.attrs.get("theta", 10000.0))
        eps = float(node.attrs.get("eps", 1e-6))
        fn = ctx.get_csrc_fn("elementwise/norms_rope.cu", "mt_qk_norm_rope_bwd")
        for dy_t, x_t, w_t, dx_t, dw_t, scr_tag in (
            (dys[0], q, wq, grad_map[0], grad_map[2], "dwq_f32"),
            (dys[1], k, wk, grad_map[1], grad_map[3], "dwk_f32"),
        ):
            dw_f32 = ctx.get_scratch(node.id, scr_tag)
            drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
            T, H, Dh = x_t.shape
            drv.launch(
                fn, (T, H, 1), (256, 1, 1),
                [
                    c_ptr(dy_t.ptr), c_ptr(x_t.ptr), c_ptr(w_t.ptr), c_ptr(pos.ptr),
                    c_ptr(dx_t.ptr), c_ptr(dw_f32.ptr), c_i32(T), c_i32(H), c_i32(Dh), c_f32(theta), c_f32(eps),
                ],
                stream,
            )
            if dw_t.dtype == "bf16":
                ctx.cast_f32_to_bf16(dw_f32, dw_t, stream)
            else:
                drv.memcpy_d2d_async(dw_t.ptr, dw_f32.ptr, dw_t.nbytes, stream)
        return

    # --- Fused Gated Activation (SwiGLU / GeGLU) ---
    if op == OpKind.FUSED_GATED_ACT:
        g, u = ins[0], ins[1]
        out = outs[0]
        n = out.numel
        is_gelu = 1 if node.attrs.get("act") == "geglu" else 0
        fn = ctx.get_csrc_fn("elementwise/norms_rope.cu", "mt_gated_act_fwd")
        drv.launch(
            fn, (cdiv(n, 1024), 1, 1), (256, 1, 1),
            [c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(out.ptr), c_i64(n), c_i32(is_gelu)],
            stream,
        )
        return

    if op == OpKind.BWD_FUSED_GATED_ACT:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        g, u = fwd_ins[0], fwd_ins[1]
        dg, du = grad_map[0], grad_map[1]
        n = g.numel
        is_gelu = 1 if node.attrs.get("act") == "geglu" else 0
        fn = ctx.get_csrc_fn("elementwise/norms_rope.cu", "mt_gated_act_bwd")
        drv.launch(
            fn, (cdiv(n, 1024), 1, 1), (256, 1, 1),
            [c_ptr(dys[0].ptr), c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(dg.ptr), c_ptr(du.ptr), c_i64(n), c_i32(is_gelu)],
            stream,
        )
        return

    raise NotImplementedError(f"launch_elementwise cannot handle {op}")
