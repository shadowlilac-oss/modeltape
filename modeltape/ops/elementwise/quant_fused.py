"""SM121A fused quantized elementwise launchers:
  - Res+RMSNorm -> Direct block-16 NVFP4 / MXFP8 / MXFP6 / MXFP4 output
  - Gated Act (SwiGLU/GeGLU/ReLU^2) -> Direct NVFP4/MXFP8 output + MXFP6/MXFP8 compressed checkpoints
  - Pair-Routed 4:8 Gated FFN (`pair_glu`) with exact 0% downstream 4:8 sparse pruning error
"""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.ops.elementwise.norms import _rmsnorm_tpb
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

_RMS_QUANT_SRC = "elementwise/norms/rmsnorm_quant.cu"
_GATED_QUANT_SRC = "elementwise/gated_act/gated_act_quant.cu"

QFMT_MAP: dict[str, int] = {
    "bf16": 0,
    "mxfp8": 1,
    "mxfp6": 2,
    "nvfp4": 3,
    "mxfp4": 4,
}
_GLU_ACT_MAP: dict[str, int] = {"swiglu": 0, "silu": 0, "geglu": 1, "gelu": 1, "gelu_tanh": 1, "relu2": 2}


def blk16_data_bytes(n_elems: int, fmt: str) -> int:
    """Byte count of packed block-16 data buffer for `n_elems` (must be multiple of 16)."""
    n_blk = n_elems // 16
    bpb = {"bf16": 32, "mxfp8": 16, "mxfp6": 12, "nvfp4": 8, "mxfp4": 8}[fmt.lower()]
    return n_blk * bpb


def launch_res_rmsnorm_quant_fwd(
    ctx: ExecContext,
    x: GpuTensor,
    residual: GpuTensor | None,
    w: GpuTensor,
    res_out: GpuTensor | None,
    y_data: GpuTensor,
    y_scales: GpuTensor | None,
    inv_rms: GpuTensor | None,
    out_fmt: str,
    eps: float,
    w_offset: float,
    stream: ctypes.c_void_p,
) -> None:
    """Direct single-pass Res+RMSNorm -> NVFP4 / MXFP8 / MXFP6 / MXFP4 / BF16 block-16 output."""
    rows = numel(x.shape[:-1])
    D = x.shape[-1]
    fmt_id = QFMT_MAP[out_fmt.lower()]
    tpb = _rmsnorm_tpb(D)
    fn = ctx.get_csrc_fn(_RMS_QUANT_SRC, "mt_res_rmsnorm_quant_fwd")
    ctx.drv.launch(
        fn, (rows, 1, 1), (tpb, 1, 1),
        [
            c_ptr(x.ptr),
            c_ptr(residual.ptr if residual is not None else 0),
            c_ptr(w.ptr),
            c_ptr(res_out.ptr if res_out is not None else 0),
            c_ptr(y_data.ptr),
            c_ptr(y_scales.ptr if y_scales is not None else 0),
            c_ptr(inv_rms.ptr if inv_rms is not None else 0),
            c_i64(rows), c_i32(D), c_i32(fmt_id), c_f32(eps), c_f32(w_offset),
        ],
        stream,
    )


def launch_dequant_blk16_to_bf16(
    ctx: ExecContext,
    data: GpuTensor,
    scales: GpuTensor | None,
    dst_bf16: GpuTensor,
    n_blocks: int,
    fmt: str,
    stream: ctypes.c_void_p,
) -> None:
    """Fast 256-bit block-16 dequantizer (MXFP8/MXFP6/NVFP4/MXFP4 -> BF16)."""
    fmt_id = QFMT_MAP[fmt.lower()]
    fn = ctx.get_csrc_fn(_RMS_QUANT_SRC, "mt_dequant_blk16_to_bf16")
    ctx.drv.launch(
        fn, (cdiv(n_blocks, 256), 1, 1), (256, 1, 1),
        [
            c_ptr(data.ptr),
            c_ptr(scales.ptr if scales is not None else 0),
            c_ptr(dst_bf16.ptr),
            c_i64(n_blocks),
            c_i32(fmt_id),
        ],
        stream,
    )


def launch_gated_act_quant_fwd_raw(
    ctx: ExecContext,
    g: GpuTensor,
    u: GpuTensor,
    out_data: GpuTensor,
    out_scales: GpuTensor | None,
    ckpt_g_data: GpuTensor | None,
    ckpt_g_scales: GpuTensor | None,
    ckpt_u_data: GpuTensor | None,
    ckpt_u_scales: GpuTensor | None,
    act: str,
    out_fmt: str,
    ckpt_fmt: str,
    stream: ctypes.c_void_p,
) -> None:
    """Direct 1-pass SwiGLU/GeGLU/ReLU^2 -> NVFP4/MXFP8/BF16 out + optional MXFP6/MXFP8 checkpoint."""
    n_blocks = g.numel // 16
    act_id = _GLU_ACT_MAP.get(act.lower(), 0)
    out_id = QFMT_MAP[out_fmt.lower()]
    ckpt_id = QFMT_MAP[ckpt_fmt.lower()]
    fn = ctx.get_csrc_fn(_GATED_QUANT_SRC, "mt_gated_act_quant_fwd")
    ctx.drv.launch(
        fn, (cdiv(n_blocks, 256), 1, 1), (256, 1, 1),
        [
            c_ptr(g.ptr), c_ptr(u.ptr),
            c_ptr(out_data.ptr), c_ptr(out_scales.ptr if out_scales is not None else 0),
            c_ptr(ckpt_g_data.ptr if ckpt_g_data is not None else 0),
            c_ptr(ckpt_g_scales.ptr if ckpt_g_scales is not None else 0),
            c_ptr(ckpt_u_data.ptr if ckpt_u_data is not None else 0),
            c_ptr(ckpt_u_scales.ptr if ckpt_u_scales is not None else 0),
            c_i64(n_blocks), c_i32(act_id), c_i32(out_id), c_i32(ckpt_id),
        ],
        stream,
    )


def launch_gated_act_quant_bwd_raw(
    ctx: ExecContext,
    dy: GpuTensor,
    g_data: GpuTensor,
    g_scales: GpuTensor | None,
    u_data: GpuTensor,
    u_scales: GpuTensor | None,
    dg: GpuTensor,
    du: GpuTensor,
    act: str,
    ckpt_fmt: str,
    stream: ctypes.c_void_p,
) -> None:
    """1-pass SwiGLU/GeGLU/ReLU^2 backward decoding MXFP6/MXFP8 checkpoints on-the-fly via F2FP."""
    n_blocks = dy.numel // 16
    act_id = _GLU_ACT_MAP.get(act.lower(), 0)
    ckpt_id = QFMT_MAP[ckpt_fmt.lower()]
    fn = ctx.get_csrc_fn(_GATED_QUANT_SRC, "mt_gated_act_quant_bwd")
    ctx.drv.launch(
        fn, (cdiv(n_blocks, 256), 1, 1), (256, 1, 1),
        [
            c_ptr(dy.ptr),
            c_ptr(g_data.ptr), c_ptr(g_scales.ptr if g_scales is not None else 0),
            c_ptr(u_data.ptr), c_ptr(u_scales.ptr if u_scales is not None else 0),
            c_ptr(dg.ptr), c_ptr(du.ptr),
            c_i64(n_blocks), c_i32(act_id), c_i32(ckpt_id),
        ],
        stream,
    )


def prepare_quant_gated_act(ctx: ExecContext, node: Node) -> None:
    """Allocate compact MXFP6/MXFP8 checkpoints, quantized output buffers, or 4:8 pair masks."""
    if node.op not in (OpKind.FUSED_GATED_ACT, OpKind.PAIR_GLU):
        return
    n = numel(node.inputs[0].shape)
    out_id = node.outputs[0].id
    ckpt_dt = str(node.attrs.get("ckpt_dtype", "bf16")).lower()
    out_q = str(node.attrs.get("out_quant", "bf16")).lower()

    if n % 16 == 0:
        n_blk = n // 16
        if node.op == OpKind.PAIR_GLU:
            ctx.alloc_aux(out_id, "pair_mask", (n_blk,), "u8")
        if ckpt_dt in ("mxfp6", "mxfp8"):
            nb = blk16_data_bytes(n, ckpt_dt)
            ctx.alloc_aux(out_id, "ckpt_g_data", (nb,), "u8")
            ctx.alloc_aux(out_id, "ckpt_g_sf", (n_blk,), "u8")
            ctx.alloc_aux(out_id, "ckpt_u_data", (nb,), "u8")
            ctx.alloc_aux(out_id, "ckpt_u_sf", (n_blk,), "u8")
        if out_q in ("nvfp4", "mxfp8", "mxfp4", "mxfp6") and node.op == OpKind.FUSED_GATED_ACT:
            nb = blk16_data_bytes(n, out_q)
            ctx.alloc_aux(out_id, "q_data", (nb,), "u8")
            ctx.alloc_aux(out_id, "q_sf", (n_blk,), "u8")


def launch_pair_glu_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    g, u, out = ins[0], ins[1], outs[0]
    n = out.numel
    act_id = _GLU_ACT_MAP.get(str(node.attrs.get("act", "swiglu")).lower(), 0)
    ckpt_dt = str(node.attrs.get("ckpt_dtype", "bf16")).lower()
    out_id = node.outputs[0].id

    use_q = (n % 16 == 0)
    n_blk = n // 16
    mask_t = ctx.aux.get((out_id, "pair_mask")) if use_q else None
    has_ckpt = use_q and ckpt_dt in ("mxfp6", "mxfp8")
    cg_d = ctx.aux.get((out_id, "ckpt_g_data")) if has_ckpt else None
    cg_s = ctx.aux.get((out_id, "ckpt_g_sf")) if has_ckpt else None
    cu_d = ctx.aux.get((out_id, "ckpt_u_data")) if has_ckpt else None
    cu_s = ctx.aux.get((out_id, "ckpt_u_sf")) if has_ckpt else None
    ckpt_id = QFMT_MAP[ckpt_dt] if has_ckpt else 0

    fn = ctx.get_csrc_fn(_GATED_QUANT_SRC, "mt_pair_glu_fwd")
    ctx.drv.launch(
        fn, (cdiv(max(1, n_blk), 256), 1, 1), (256, 1, 1),
        [
            c_ptr(g.ptr), c_ptr(u.ptr), c_ptr(out.ptr),
            c_ptr(mask_t.ptr if mask_t is not None else 0),
            c_ptr(cg_d.ptr if cg_d is not None else 0),
            c_ptr(cg_s.ptr if cg_s is not None else 0),
            c_ptr(cu_d.ptr if cu_d is not None else 0),
            c_ptr(cu_s.ptr if cu_s is not None else 0),
            c_i64(n_blk), c_i32(act_id), c_i32(ckpt_id),
        ],
        stream,
    )


def launch_pair_glu_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    dg, du = grad_map[0], grad_map[1]
    n = dys[0].numel
    n_blk = n // 16
    act_id = _GLU_ACT_MAP.get(str(node.attrs.get("act", "swiglu")).lower(), 0)
    ckpt_dt = str(node.attrs.get("ckpt_dtype", "bf16")).lower()
    fid = int(node.attrs.get("ckpt_fwd_out_id", fwd_out_ids[0] if fwd_out_ids else -1))

    mask_t = ctx.aux.get((fid, "pair_mask")) if fid >= 0 else None
    cg_d = ctx.aux.get((fid, "ckpt_g_data")) if (fid >= 0 and ckpt_dt in ("mxfp6", "mxfp8")) else None
    if cg_d is not None:
        g_d, g_s = cg_d, ctx.aux.get((fid, "ckpt_g_sf"))
        u_d, u_s = ctx.aux.get((fid, "ckpt_u_data")), ctx.aux.get((fid, "ckpt_u_sf"))
        ckpt_id = QFMT_MAP[ckpt_dt]
    else:
        g, u = fwd_ins[0], fwd_ins[1]
        g_d, g_s, u_d, u_s, ckpt_id = g, None, u, None, 0

    fn = ctx.get_csrc_fn(_GATED_QUANT_SRC, "mt_pair_glu_bwd")
    ctx.drv.launch(
        fn, (cdiv(max(1, n_blk), 256), 1, 1), (256, 1, 1),
        [
            c_ptr(dys[0].ptr),
            c_ptr(g_d.ptr), c_ptr(g_s.ptr if g_s is not None else 0),
            c_ptr(u_d.ptr), c_ptr(u_s.ptr if u_s is not None else 0),
            c_ptr(mask_t.ptr if mask_t is not None else 0),
            c_ptr(dg.ptr), c_ptr(du.ptr),
            c_i64(n_blk), c_i32(act_id), c_i32(ckpt_id),
        ],
        stream,
    )
