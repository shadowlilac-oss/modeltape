"""SM121A launchers for BF16 HMMA CE GEMMs, MTP target shifting, and L2-tiled exact Cut Cross-Entropy."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

CE_GEMM_SRC = "elementwise/ce_gemm.cu"
CE_EXACT_SRC = "elementwise/ce_exact.cu"


def auto_dense_chunks(T: int, V: int, D: int, attrs: dict) -> tuple[int, int]:
    v_req = attrs.get("v_chunk")
    t_req = attrs.get("t_chunk")
    if v_req is not None:
        v_chunk = min(V, max(1, int(v_req)))
    else:
        raw_v = max(256, (16 * 1024 * 1024) // max(1, D * 2))
        v_chunk = min(V, max(128, (raw_v // 128) * 128)) if V >= 128 else V
    if t_req is not None:
        t_chunk = min(T, max(1, int(t_req)))
    else:
        raw_t = max(128, (16 * 1024 * 1024) // max(1, v_chunk * 2))
        t_chunk = min(T, max(128, (raw_t // 128) * 128)) if T >= 128 else T
    return int(max(1, v_chunk)), int(max(1, t_chunk))


def launch_ce_gemm(
    ctx: ExecContext,
    mode: str,
    A_ptr: int,
    B_ptr: int,
    C_ptr: int,
    alpha_num_ptr: int,
    alpha_inv_den_ptr: int,
    alpha_const: float,
    beta: float,
    M: int,
    N: int,
    K: int,
    lda: int,
    ldb: int,
    ldc: int,
    stream: ctypes.c_void_p,
) -> None:
    fn = ctx.get_csrc_fn(CE_GEMM_SRC, f"mt_ce_gemm_{mode}_bf16")
    grid_x = cdiv(M, 128) * cdiv(N, 128)
    ctx.drv.launch(
        fn,
        (grid_x, 1, 1),
        (256, 1, 1),
        [
            c_ptr(A_ptr), c_ptr(B_ptr), c_ptr(C_ptr),
            c_ptr(alpha_num_ptr), c_ptr(alpha_inv_den_ptr),
            c_f32(alpha_const), c_f32(beta),
            c_i32(M), c_i32(N), c_i32(K),
            c_i32(lda), c_i32(ldb), c_i32(ldc),
        ],
        stream,
    )


def extract_ce_aux_inputs(node: Node, fwd_ins: list[GpuTensor]) -> tuple[GpuTensor | None, GpuTensor | None]:
    """Extract optional cu_seqlens and pos tensors from CE inputs (supports kwargs & positional 4th arg)."""
    kw_names: list[str] = list(node.attrs.get("_kw_tensors", ()))
    cu_seqlens: GpuTensor | None = None
    pos: GpuTensor | None = None
    if kw_names:
        base = len(fwd_ins) - len(kw_names)
        for offset, name in enumerate(kw_names):
            t = fwd_ins[base + offset]
            if name == "cu_seqlens":
                cu_seqlens = t
            elif name == "pos":
                pos = t
    elif len(fwd_ins) >= 4:
        cu_seqlens = fwd_ins[3]
    return cu_seqlens, pos


def maybe_shift_targets(
    ctx: ExecContext,
    node: Node,
    targets: GpuTensor,
    cu_seqlens: GpuTensor | None,
    pos: GpuTensor | None,
    out_id: int,
    T: int,
    ignore_index: int,
    stream: ctypes.c_void_p,
) -> GpuTensor:
    shift = max(0, int(node.attrs.get("shift", 0) or 0))
    if shift <= 0:
        return targets
    shifted = ctx.get_aux(out_id, "shifted_targets")
    fn = ctx.get_csrc_fn(CE_EXACT_SRC, "mt_ce_shift_targets")
    num_cu = cu_seqlens.numel if cu_seqlens is not None else 0
    ctx.drv.launch(
        fn,
        (cdiv(T, 256), 1, 1),
        (256, 1, 1),
        [
            c_ptr(targets.ptr),
            c_ptr(cu_seqlens.ptr if cu_seqlens is not None else 0),
            c_ptr(pos.ptr if pos is not None else 0),
            c_ptr(shifted.ptr),
            c_i32(T),
            c_i32(num_cu),
            c_i32(shift),
            c_i32(ignore_index),
        ],
        stream,
    )
    return shifted


def prepare_dense_fwd(ctx: ExecContext, node: Node, T: int, D: int, V: int, out_id: int, ls: float) -> None:
    ctx.get_csrc_fn(CE_EXACT_SRC, "mt_ce_tile_online_lse_fwd")
    v_chunk, t_chunk = auto_dense_chunks(T, V, D, node.attrs)
    ctx.alloc_aux(out_id, "lse", (T,), "f32")
    ctx.alloc_aux(out_id, "inv_valid", (1,), "f32")
    ctx.alloc_scratch(-1, f"ce_tlog_{T}", (T,), "f32")
    if ls > 0.0:
        ctx.alloc_scratch(-1, f"ce_sumz_{T}", (T,), "f32")
    ctx.alloc_scratch(-1, f"ce_tile_{t_chunk}_{v_chunk}", (t_chunk, v_chunk), "bf16")


def prepare_dense_bwd(ctx: ExecContext, node: Node, T: int, D: int, V: int) -> None:
    ctx.get_csrc_fn(CE_EXACT_SRC, "mt_ce_tile_bwd_inplace")
    v_chunk, t_chunk = auto_dense_chunks(T, V, D, node.attrs)
    ctx.alloc_scratch(-1, f"ce_tile_{t_chunk}_{v_chunk}", (t_chunk, v_chunk), "bf16")


def launch_dense_fwd(
    ctx: ExecContext,
    node: Node,
    x: GpuTensor,
    w: GpuTensor,
    targets: GpuTensor,
    loss_out: GpuTensor,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    T, D = x.shape
    V = w.shape[0]
    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
    z_loss = float(node.attrs.get("z_loss", 0.0) or 0.0)
    ls = float(node.attrs.get("label_smoothing", 0.0) or 0.0)
    ignore_index = int(node.attrs.get("ignore_index", -100))

    v_chunk, t_chunk = auto_dense_chunks(T, V, D, node.attrs)
    out_id = node.outputs[0].id
    lse = ctx.get_aux(out_id, "lse")
    inv_valid = ctx.get_aux(out_id, "inv_valid")
    tlog = ctx.get_scratch(-1, f"ce_tlog_{T}")
    sumz = ctx.get_scratch(-1, f"ce_sumz_{T}") if ls > 0.0 else None
    tile = ctx.get_scratch(-1, f"ce_tile_{t_chunk}_{v_chunk}")

    drv.memset_async(tlog.ptr, 0, tlog.nbytes, stream)
    fn_lse = ctx.get_csrc_fn(CE_EXACT_SRC, "mt_ce_tile_online_lse_fwd")

    for v0 in range(0, V, v_chunk):
        vt = min(V, v0 + v_chunk) - v0
        is_first = 1 if v0 == 0 else 0
        for t0 in range(0, T, t_chunk):
            tt = min(T, t0 + t_chunk) - t0
            launch_ce_gemm(
                ctx, "nt",
                x.ptr + t0 * D * 2, w.ptr + v0 * D * 2, tile.ptr,
                0, 0, 1.0, 0.0,
                tt, vt, D, D, D, vt, stream,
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


def launch_dense_bwd(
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
    drv = ctx.drv
    T, D = x.shape
    V = w.shape[0]
    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
    z_loss = float(node.attrs.get("z_loss", 0.0) or 0.0)
    ls = float(node.attrs.get("label_smoothing", 0.0) or 0.0)
    ignore_index = int(node.attrs.get("ignore_index", -100))

    v_chunk, t_chunk = auto_dense_chunks(T, V, D, node.attrs)
    lse = ctx.get_aux(fwd_out_id, "lse")
    inv_valid = ctx.get_aux(fwd_out_id, "inv_valid")
    tile = ctx.get_scratch(-1, f"ce_tile_{t_chunk}_{v_chunk}")
    fn_bwd_tile = ctx.get_csrc_fn(CE_EXACT_SRC, "mt_ce_tile_bwd_inplace")

    for v0 in range(0, V, v_chunk):
        vt = min(V, v0 + v_chunk) - v0
        beta_dh = 0.0 if v0 == 0 else 1.0
        for t0 in range(0, T, t_chunk):
            tt = min(T, t0 + t_chunk) - t0
            beta_dw = 0.0 if t0 == 0 else 1.0
            launch_ce_gemm(
                ctx, "nt",
                x.ptr + t0 * D * 2, w.ptr + v0 * D * 2, tile.ptr,
                0, 0, 1.0, 0.0,
                tt, vt, D, D, D, vt, stream,
            )
            drv.launch(
                fn_bwd_tile, (tt, 1, 1), (128, 1, 1),
                [
                    c_ptr(tile.ptr), c_ptr(targets.ptr + t0 * 4), c_ptr(lse.ptr + t0 * 4),
                    c_i32(tt), c_i32(vt), c_i32(v0), c_i32(V),
                    c_f32(softcap), c_f32(z_loss), c_f32(ls), c_i32(ignore_index),
                ],
                stream,
            )
            if dx is not None:
                launch_ce_gemm(
                    ctx, "nn",
                    tile.ptr, w.ptr + v0 * D * 2, dx.ptr + t0 * D * 2,
                    d_loss.ptr, inv_valid.ptr, 1.0, beta_dh,
                    tt, D, vt, vt, D, D, stream,
                )
            if dw is not None:
                launch_ce_gemm(
                    ctx, "tn",
                    tile.ptr, x.ptr + t0 * D * 2, dw.ptr + v0 * D * 2,
                    d_loss.ptr, inv_valid.ptr, 1.0, beta_dw,
                    vt, D, tt, vt, D, D, stream,
                )
