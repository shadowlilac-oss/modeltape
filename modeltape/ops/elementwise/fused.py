"""SM121A launchers for auto-generated FUSED_ELEMWISE and 256-bit streaming FUSED_GATED_ACT."""

from __future__ import annotations

import ctypes

from modeltape.codegen.elemwise_cuda import generate_fused_elemwise_bwd, generate_fused_elemwise_fwd
from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.ops.elementwise.norms import SM121A_NUM_SMS
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

_GATED_SRC = "elementwise/gated_act.cu"
_GLU_ACT_MAP = {"swiglu": 0, "silu": 0, "geglu": 1, "gelu": 1, "gelu_tanh": 1, "relu2": 2}


def prepare_fused(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op == OpKind.FUSED_ELEMWISE:
        gen = generate_fused_elemwise_fwd(node)
        cubin, _ = ctx.compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
        ctx.elemwise_kernels[node.id] = (gen.kernel_name, cubin, gen.is_row_reduce)
    elif op == OpKind.FUSED_ELEMWISE_BWD:
        gen = generate_fused_elemwise_bwd(node)
        cubin, _ = ctx.compile_inline_fn(gen.kernel_name, gen.cuda_source, gen.kernel_name)
        ctx.elemwise_kernels[node.id] = (gen.kernel_name, cubin, gen.is_row_reduce)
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
        drv.launch(fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1), args, stream)


def launch_fused_elemwise_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    kname, cubin, is_row_reduce = ctx.elemwise_kernels[node.id]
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

    args = [c_ptr(t.ptr) for t in ins] + [c_ptr(p) for p in out_ptrs]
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
    fn = ctx.get_csrc_fn(_GATED_SRC, "mt_gated_act_bwd")
    ctx.drv.launch(
        fn, (cdiv((n >> 4) + 1, 256), 1, 1), (256, 1, 1),
        [c_ptr(dys[0].ptr), c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(dg.ptr), c_ptr(du.ptr), c_i64(n), c_i32(act_type)],
        stream,
    )
