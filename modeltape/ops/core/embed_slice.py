"""SM121A launchers for EMBED, BWD_EMBED, SPLIT, CONCAT, SLICE, and BWD_SLICE."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import DTYPE_BYTES, Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

_BASIC_SRC = "core/basic_ops.cu"
_EMBED_SLICE_SRC = "core/embed_slice.cu"


def _elem_scale2(dtype: str) -> int:
    b = DTYPE_BYTES.get(dtype, 2)
    if b % 2 != 0:
        raise NotImplementedError(f"Slice/Split/Concat requires >=2-byte dtype, got {dtype}")
    return b // 2


def prepare_embed(ctx: ExecContext, node: Node) -> None:
    n_dy = int(node.attrs["n_out_grads"])
    tok_v = node.inputs[n_dy]
    w_v = node.inputs[n_dy + 1]
    T = numel(tok_v.shape)
    V, D = w_v.shape
    dw_dtype = node.outputs[0].dtype if node.outputs else "bf16"
    if dw_dtype != "bf16":
        return
    if T < V:
        # Compact unique-token FP32 scratch: min(T, V) rows instead of full V rows!
        ctx.alloc_scratch(node.id, "v2u", (V,), "i32")
        ctx.alloc_scratch(node.id, "u2v", (max(1, T),), "i32")
        ctx.alloc_scratch(node.id, "slot_of_t", (max(1, T),), "i32")
        ctx.alloc_scratch(node.id, "n_uniq", (1,), "i32")
        ctx.alloc_scratch(node.id, "dw_uniq_f32", (max(1, T), D), "f32")
        if bool(node.attrs.get("_sparse_zero_dw", False)) or "_embed_accum_in_idx" in node.attrs:
            ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_zero_prev_rows_bf16")
    else:
        ctx.alloc_scratch(node.id, "dw_f32", (V, D), "f32")


def launch_embed(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    if node.op == OpKind.EMBED:
        tok, w = ins[0], ins[1]
        out = outs[0]
        T = tok.numel
        V, D = w.shape
        fn = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_fwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [c_ptr(tok.ptr), c_ptr(w.ptr), c_ptr(out.ptr), c_i64(T), c_i32(D), c_i32(V)],
            stream,
        )
        return

    dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
    tok, w = fwd_ins[0], fwd_ins[1]
    dw_out = grad_map[1]
    T = tok.numel
    V, D = w.shape
    fn_bwd = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd")

    if dw_out.dtype != "bf16":
        drv.memset_async(dw_out.ptr, 0, dw_out.nbytes, stream)
        drv.launch(
            fn_bwd, (T, 1, 1), (256, 1, 1),
            [c_ptr(tok.ptr), c_ptr(dys[0].ptr), c_ptr(dw_out.ptr), c_i64(T), c_i32(D), c_i32(V)],
            stream,
        )
        return

    if T < V and (node.id, "dw_uniq_f32") in ctx.scratch:
        v2u = ctx.get_scratch(node.id, "v2u")
        u2v = ctx.get_scratch(node.id, "u2v")
        slot_of_t = ctx.get_scratch(node.id, "slot_of_t")
        n_uniq = ctx.get_scratch(node.id, "n_uniq")
        dw_uniq = ctx.get_scratch(node.id, "dw_uniq_f32")

        is_accum = "_embed_accum_in_idx" in node.attrs
        if not is_accum:
            if bool(node.attrs.get("_sparse_zero_dw", False)):
                fn_zprev = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_zero_prev_rows_bf16")
                drv.launch(
                    fn_zprev, (max(1, T), 1, 1), (256, 1, 1),
                    [c_ptr(dw_out.ptr), c_ptr(u2v.ptr), c_ptr(n_uniq.ptr), c_i64(T), c_i32(D), c_i32(V)],
                    stream,
                )
            else:
                drv.memset_async(dw_out.ptr, 0, dw_out.nbytes, stream)
        drv.memset_async(v2u.ptr, 0xFF, v2u.nbytes, stream)
        drv.memset_async(n_uniq.ptr, 0, n_uniq.nbytes, stream)
        if T == 0:
            return

        fn_claim = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_claim_tokens")
        fn_res = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_resolve_and_zero")
        fn_commit = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_embed_bwd_commit_bf16")

        drv.launch(
            fn_claim, (cdiv(T, 256), 1, 1), (256, 1, 1),
            [c_ptr(tok.ptr), c_ptr(v2u.ptr), c_ptr(u2v.ptr), c_ptr(n_uniq.ptr), c_i64(T), c_i32(V)],
            stream,
        )
        drv.launch(
            fn_res, (T, 1, 1), (256, 1, 1),
            [c_ptr(tok.ptr), c_ptr(v2u.ptr), c_ptr(n_uniq.ptr), c_ptr(slot_of_t.ptr), c_ptr(dw_uniq.ptr), c_i64(T), c_i32(D), c_i32(V)],
            stream,
        )
        # Reuse mt_embed_bwd directly on compact [T, D] FP32 buffer via slot_of_t!
        drv.launch(
            fn_bwd, (T, 1, 1), (256, 1, 1),
            [c_ptr(slot_of_t.ptr), c_ptr(dys[0].ptr), c_ptr(dw_uniq.ptr), c_i64(T), c_i32(D), c_i32(T)],
            stream,
        )
        drv.launch(
            fn_commit, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(u2v.ptr), c_ptr(n_uniq.ptr), c_ptr(dw_uniq.ptr), c_ptr(dw_out.ptr),
                c_i64(T), c_i32(D), c_i32(1 if is_accum else 0),
            ],
            stream,
        )
        return

    dw_f32 = ctx.get_scratch(node.id, "dw_f32")
    drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
    drv.launch(
        fn_bwd, (T, 1, 1), (256, 1, 1),
        [c_ptr(tok.ptr), c_ptr(dys[0].ptr), c_ptr(dw_f32.ptr), c_i64(T), c_i32(D), c_i32(V)],
        stream,
    )
    n = dw_out.numel
    fn_c = ctx.get_csrc_fn(_BASIC_SRC, "mt_cast_f32_to_bf16")
    drv.launch(fn_c, (cdiv(n, 2048), 1, 1), (256, 1, 1), [c_ptr(dw_f32.ptr), c_ptr(dw_out.ptr), c_i64(n)], stream)


def launch_split_concat(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    if node.op == OpKind.SPLIT:
        x = ins[0]
        dim = int(node.attrs.get("dim", -1))
        if dim < 0:
            dim += len(x.shape)
        outer = numel(x.shape[:dim])
        if outer == 1:
            byte_off = 0
            for ov in outs:
                drv.memcpy_d2d_async(ov.ptr, x.ptr + byte_off, ov.nbytes, stream)
                byte_off += ov.nbytes
            return
        inner = numel(x.shape[dim + 1 :]) * _elem_scale2(x.dtype)
        src_D = x.shape[dim] * inner
        fn = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_slice_lastdim_fwd")
        off = 0
        for ov in outs:
            dst_D = ov.shape[dim] * inner
            drv.launch(
                fn, (outer, 1, 1), (256, 1, 1),
                [c_ptr(x.ptr), c_ptr(ov.ptr), c_i64(outer), c_i32(src_D), c_i32(dst_D), c_i32(off)],
                stream,
            )
            off += dst_D
        return

    out = outs[0]
    dim = int(node.attrs.get("dim", -1))
    if dim < 0:
        dim += len(out.shape)
    outer = numel(out.shape[:dim])
    if outer == 1:
        byte_off = 0
        for iv in ins:
            drv.memcpy_d2d_async(out.ptr + byte_off, iv.ptr, iv.nbytes, stream)
            byte_off += iv.nbytes
        return
    inner = numel(out.shape[dim + 1 :]) * _elem_scale2(out.dtype)
    dst_D = out.shape[dim] * inner
    fn = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_slice_lastdim_scatter")
    off = 0
    for iv in ins:
        src_D = iv.shape[dim] * inner
        drv.launch(
            fn, (outer, 1, 1), (256, 1, 1),
            [c_ptr(iv.ptr), c_ptr(out.ptr), c_i64(outer), c_i32(src_D), c_i32(dst_D), c_i32(off)],
            stream,
        )
        off += src_D


def launch_slice(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    if node.op == OpKind.SLICE:
        x, out = ins[0], outs[0]
        slices = node.attrs["slices"]
        s2 = _elem_scale2(x.dtype)
        rows = numel(x.shape[:-1])
        src_D = x.shape[-1] * s2
        dst_D = out.shape[-1] * s2
        s0 = slices[-1][0] if len(slices) == len(x.shape) else 0
        col_off = (0 if s0 is None else (s0 if s0 >= 0 else x.shape[-1] + s0)) * s2
        if len(slices) == len(x.shape) and all(
            (sl[0] in (None, 0) and sl[1] in (None, x.shape[i])) for i, sl in enumerate(slices[:-1])
        ):
            fn = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_slice_lastdim_fwd")
            drv.launch(
                fn, (rows, 1, 1), (256, 1, 1),
                [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(rows), c_i32(src_D), c_i32(dst_D), c_i32(col_off)],
                stream,
            )
            return
        if len(x.shape) == 3 and len(slices) >= 2:
            T, N, D = x.shape
            n0 = slices[1][0] or 0
            n1 = slices[1][1] if slices[1][1] is not None else N
            fn = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_slice_lastdim_fwd")
            drv.launch(
                fn, (T, 1, 1), (256, 1, 1),
                [c_ptr(x.ptr), c_ptr(out.ptr), c_i64(T), c_i32(N * D * s2), c_i32((n1 - n0) * D * s2), c_i32(n0 * D * s2)],
                stream,
            )
            return
        raise NotImplementedError(f"Unsupported slice pattern {slices} on {x.shape}")

    dy, dx = ins[0], outs[0]
    slices = node.attrs["slices"]
    orig_shape = tuple(node.attrs["orig_shape"])
    s2 = _elem_scale2(dx.dtype)
    drv.memset_async(dx.ptr, 0, dx.nbytes, stream)
    if len(slices) == len(orig_shape) and all(
        (sl[0] in (None, 0) and sl[1] in (None, orig_shape[i])) for i, sl in enumerate(slices[:-1])
    ):
        rows = numel(orig_shape[:-1])
        dst_D = orig_shape[-1] * s2
        src_D = dy.shape[-1] * s2
        s0 = slices[-1][0]
        col_off = (0 if s0 is None else (s0 if s0 >= 0 else orig_shape[-1] + s0)) * s2
        fn = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_slice_lastdim_scatter")
        drv.launch(
            fn, (rows, 1, 1), (256, 1, 1),
            [c_ptr(dy.ptr), c_ptr(dx.ptr), c_i64(rows), c_i32(src_D), c_i32(dst_D), c_i32(col_off)],
            stream,
        )
        return
    if len(orig_shape) == 3 and len(slices) >= 2:
        T, N, D = orig_shape
        n0 = slices[1][0] or 0
        n1 = slices[1][1] if slices[1][1] is not None else N
        fn = ctx.get_csrc_fn(_EMBED_SLICE_SRC, "mt_slice_lastdim_scatter")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [c_ptr(dy.ptr), c_ptr(dx.ptr), c_i64(T), c_i32((n1 - n0) * D * s2), c_i32(N * D * s2), c_i32(n0 * D * s2)],
            stream,
        )
        return
    raise NotImplementedError(f"Unsupported BWD_SLICE {slices} on {orig_shape}")


def launch_transpose(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    src, dst = ins[0], outs[0]
    sh = src.shape
    ndim = len(sh)
    d0, d1 = int(node.attrs["dim0"]), int(node.attrs["dim1"])
    if d0 < 0:
        d0 += ndim
    if d1 < 0:
        d1 += ndim
    if d0 > d1:
        d0, d1 = d1, d0
    if d0 == d1 or sh[d0] == 1 or sh[d1] == 1:
        if src.ptr != dst.ptr:
            ctx.drv.memcpy_d2d_async(dst.ptr, src.ptr, dst.nbytes, stream)
        return
    suffix = "f32" if src.dtype in ("f32", "i32") else "bf16"
    if d0 == ndim - 2 and d1 == ndim - 1:
        B = max(1, numel(sh[:-2]))
        M, N = sh[-2], sh[-1]
        fn = ctx.get_csrc_fn(_EMBED_SLICE_SRC, f"mt_transpose_tiled_{suffix}")
        ctx.drv.launch(
            fn, (cdiv(N, 32), cdiv(M, 32), B), (32, 8, 1),
            [c_ptr(src.ptr), c_ptr(dst.ptr), c_i64(B), c_i32(M), c_i32(N)],
            stream,
        )
        return
    outer = max(1, numel(sh[:d0]))
    A = sh[d0]
    mid = max(1, numel(sh[d0 + 1 : d1]))
    B_dim = sh[d1]
    inner = max(1, numel(sh[d1 + 1 :]))
    total = src.numel
    fn = ctx.get_csrc_fn(_EMBED_SLICE_SRC, f"mt_transpose_nd_{suffix}")
    ctx.drv.launch(
        fn, (cdiv(total, 256), 1, 1), (256, 1, 1),
        [c_ptr(src.ptr), c_ptr(dst.ptr), c_i64(outer), c_i64(A), c_i64(mid), c_i64(B_dim), c_i64(inner)],
        stream,
    )
