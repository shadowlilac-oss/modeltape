"""SM121A launchers for PTX 9.5 `.2pi` RoPE and fused Dual QK-RMSNorm + RoPE (fwd + bwd)."""

from __future__ import annotations

import ctypes
import math
import struct

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.ops.elementwise.norms import SM121A_NUM_SMS
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

_ROPE_SRC = "elementwise/qk_norm_rope.cu"
_ROPE_PACK_SRC = "elementwise/qk_norm_rope_pack.cu"


def _launch_fused_qk_rope_attn_pack(
    ctx: ExecContext,
    node: Node,
    q: GpuTensor,
    k: GpuTensor,
    qw: GpuTensor | None,
    kw: GpuTensor | None,
    pos: GpuTensor,
    qo: GpuTensor,
    ko: GpuTensor,
    q_ir: GpuTensor | None,
    k_ir: GpuTensor | None,
    eps: float,
    w_off: float,
    stream: ctypes.c_void_p,
) -> None:
    attn_out_id, d_pad, need_q_bf16, need_k_bf16 = node.attrs["_fused_attn_qk_pack"]
    has_bwd = (attn_out_id, "qt_fp4") in ctx.aux
    T, Hq, _ = q.shape
    Hkv = k.shape[1]
    ifreq = ctx.get_scratch(node.id, "inv_freq_2pi")
    q_fp4, sfq = ctx.get_aux(attn_out_id, "q_fp4"), ctx.get_aux(attn_out_id, "sfq")
    k_fp4, sfk = ctx.get_aux(attn_out_id, "k_fp4"), ctx.get_aux(attn_out_id, "sfk")
    qt_ptr = ctx.get_aux(attn_out_id, "qt_fp4").ptr if has_bwd else 0
    sfqt_ptr = ctx.get_aux(attn_out_id, "sfqt").ptr if has_bwd else 0
    kt_ptr = ctx.get_aux(attn_out_id, "kt_fp4").ptr if has_bwd else 0
    sfkt_ptr = ctx.get_aux(attn_out_id, "sfkt").ptr if has_bwd else 0
    kname = f"mt_qk_norm_rope_pack_nvfp4_{'rt' if has_bwd else 'r'}_d{d_pad}"
    fn = ctx.get_csrc_fn(_ROPE_PACK_SRC, kname)
    ctx.drv.launch(
        fn, (Hq + Hkv, cdiv(T, 128), 1), (256, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr),
            c_ptr(qw.ptr if qw is not None else 0),
            c_ptr(kw.ptr if kw is not None else 0),
            c_ptr(pos.ptr), c_ptr(ifreq.ptr),
            c_ptr(qo.ptr if need_q_bf16 else 0),
            c_ptr(ko.ptr if need_k_bf16 else 0),
            c_ptr(q_ir.ptr if q_ir is not None else 0),
            c_ptr(k_ir.ptr if k_ir is not None else 0),
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(qt_ptr), c_ptr(sfqt_ptr),
            c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(kt_ptr), c_ptr(sfkt_ptr),
            c_i32(T), c_i32(Hq), c_i32(Hkv), c_f32(eps), c_f32(w_off),
        ],
        stream,
    )


def _alloc_inv_freq_2pi(ctx: ExecContext, node_id: int, rotary_dim: int, theta: float) -> GpuTensor:
    half = max(1, rotary_dim // 2)
    t = ctx.alloc_scratch(node_id, "inv_freq_2pi", (half,), "i64")
    two_pi = 2.0 * math.pi
    vals = [1.0 / (theta ** (2.0 * i / float(rotary_dim))) / two_pi for i in range(half)]
    t.copy_from_bytes(struct.pack(f"<{half}d", *vals))
    return t


def prepare_rope(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op == OpKind.ROPE:
        Dh = node.inputs[0].shape[-1]
        rdim = int(node.attrs.get("rotary_dim", Dh))
        theta = float(node.attrs.get("theta", 10000.0))
        _alloc_inv_freq_2pi(ctx, node.id, rdim, theta)
    elif op == OpKind.BWD_ROPE:
        Dh = node.inputs[0].shape[-1]
        rdim = int(node.attrs.get("rotary_dim", Dh))
        theta = float(node.attrs.get("theta", 10000.0))
        _alloc_inv_freq_2pi(ctx, node.id, rdim, theta)
    elif op == OpKind.QK_NORM_ROPE:
        q, k = node.inputs[0], node.inputs[1]
        T, Hq, Dh = q.shape
        Hkv = k.shape[1]
        rdim = int(node.attrs.get("rotary_dim", Dh))
        theta = float(node.attrs.get("theta", 10000.0))
        _alloc_inv_freq_2pi(ctx, node.id, rdim, theta)
        ctx.alloc_aux(node.outputs[0].id, "q_ir", (T, Hq), "f32")
        ctx.alloc_aux(node.outputs[1].id, "k_ir", (T, Hkv), "f32")
    elif op == OpKind.BWD_QK_NORM_ROPE:
        n_dy = int(node.attrs["n_out_grads"])
        q = node.inputs[n_dy + 0]
        Dh = q.shape[-1]
        rdim = int(node.attrs.get("rotary_dim", Dh))
        theta = float(node.attrs.get("theta", 10000.0))
        _alloc_inv_freq_2pi(ctx, node.id, rdim, theta)
        wq_shape = node.inputs[n_dy + 2].shape
        wk_shape = node.inputs[n_dy + 3].shape
        ctx.alloc_scratch(node.id, "dwq_f32", wq_shape, "f32")
        ctx.alloc_scratch(node.id, "dwk_f32", wk_shape, "f32")


def launch_rope_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if "_fused_attn_qk_pack" in node.attrs and len(outs) == 2:
        _launch_fused_qk_rope_attn_pack(
            ctx, node, ins[0], ins[1], None, None, ins[2], outs[0], outs[1], None, None, 1e-6, 0.0, stream
        )
        return
    fn = ctx.get_csrc_fn(_ROPE_SRC, "mt_qk_norm_rope_fwd")
    ifreq = ctx.get_scratch(node.id, "inv_freq_2pi")
    interleaved = 1 if node.attrs.get("interleaved", False) else 0
    if len(outs) == 2:
        q, k, pos = ins[0], ins[1], ins[2]
        qo, ko = outs[0], outs[1]
        T, Hq, Dh = q.shape
        Hkv = k.shape[1]
        k_in_ptr, k_out_ptr = k.ptr, ko.ptr
    else:
        q, pos, qo = ins[0], ins[1], outs[0]
        T, Hq, Dh = q.shape
        Hkv = 0
        k_in_ptr, k_out_ptr = 0, 0
    rdim = int(node.attrs.get("rotary_dim", Dh))
    fast_direct = (Dh in (64, 128) and rdim == Dh and not interleaved)
    tpb = 256
    smem_bytes = 0 if fast_direct else ((tpb // 32) * Dh * 4)
    ctx.drv.launch(
        fn, (T, 1, 1), (tpb, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k_in_ptr), c_ptr(0), c_ptr(0),
            c_ptr(pos.ptr), c_ptr(ifreq.ptr),
            c_ptr(qo.ptr), c_ptr(k_out_ptr), c_ptr(0), c_ptr(0),
            c_i32(T), c_i32(Hq), c_i32(Hkv), c_i32(Dh), c_i32(rdim),
            c_i32(interleaved), c_i32(0), c_f32(1e-6), c_f32(0.0),
        ],
        stream,
        smem_bytes=smem_bytes,
    )


def launch_rope_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
    fn = ctx.get_csrc_fn(_ROPE_SRC, "mt_qk_norm_rope_fwd")
    ifreq = ctx.get_scratch(node.id, "inv_freq_2pi")
    interleaved = 1 if node.attrs.get("interleaved", False) else 0
    if len(dys) == 2:
        dq_in, dk_in, pos = dys[0], dys[1], fwd_ins[-1]
        dq_out, dk_out = grad_map[0], grad_map[1]
        T, Hq, Dh = dq_in.shape
        Hkv = dk_in.shape[1]
        k_in_ptr, k_out_ptr = dk_in.ptr, dk_out.ptr
    else:
        dq_in, pos, dq_out = dys[0], fwd_ins[-1], grad_map[0]
        T, Hq, Dh = dq_in.shape
        Hkv = 0
        k_in_ptr, k_out_ptr = 0, 0
    rdim = int(node.attrs.get("rotary_dim", Dh))
    fast_direct = (Dh in (64, 128) and rdim == Dh and not interleaved)
    tpb = 256
    smem_bytes = 0 if fast_direct else ((tpb // 32) * Dh * 4)
    ctx.drv.launch(
        fn, (T, 1, 1), (tpb, 1, 1),
        [
            c_ptr(dq_in.ptr), c_ptr(k_in_ptr), c_ptr(0), c_ptr(0),
            c_ptr(pos.ptr), c_ptr(ifreq.ptr),
            c_ptr(dq_out.ptr), c_ptr(k_out_ptr), c_ptr(0), c_ptr(0),
            c_i32(T), c_i32(Hq), c_i32(Hkv), c_i32(Dh), c_i32(rdim),
            c_i32(interleaved), c_i32(1), c_f32(1e-6), c_f32(0.0),
        ],
        stream,
        smem_bytes=smem_bytes,
    )


def launch_qk_norm_rope_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    q, k, wq, wk, pos = ins[0], ins[1], ins[2], ins[3], ins[4]
    qo, ko = outs[0], outs[1]
    T, Hq, Dh = q.shape
    Hkv = k.shape[1]
    rdim = int(node.attrs.get("rotary_dim", Dh))
    interleaved = 1 if node.attrs.get("interleaved", False) else 0
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    q_ir_t = ctx.aux.get((node.outputs[0].id, "q_ir"))
    k_ir_t = ctx.aux.get((node.outputs[1].id, "k_ir"))
    if "_fused_attn_qk_pack" in node.attrs:
        _launch_fused_qk_rope_attn_pack(
            ctx, node, q, k, wq, wk, pos, qo, ko, q_ir_t, k_ir_t, eps, w_off, stream
        )
        return
    ifreq = ctx.get_scratch(node.id, "inv_freq_2pi")
    fast_direct = (Dh in (64, 128) and rdim == Dh and not interleaved)
    tpb = 256
    smem_bytes = 0 if fast_direct else ((tpb // 32) * Dh * 4)
    fn = ctx.get_csrc_fn(_ROPE_SRC, "mt_qk_norm_rope_fwd")
    ctx.drv.launch(
        fn, (T, 1, 1), (tpb, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(wq.ptr), c_ptr(wk.ptr),
            c_ptr(pos.ptr), c_ptr(ifreq.ptr),
            c_ptr(qo.ptr), c_ptr(ko.ptr),
            c_ptr(q_ir_t.ptr if q_ir_t is not None else 0),
            c_ptr(k_ir_t.ptr if k_ir_t is not None else 0),
            c_i32(T), c_i32(Hq), c_i32(Hkv), c_i32(Dh), c_i32(rdim),
            c_i32(interleaved), c_i32(0), c_f32(eps), c_f32(w_off),
        ],
        stream,
        smem_bytes=smem_bytes,
    )


def launch_qk_norm_rope_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    q, k, wq, wk, pos = fwd_ins[0], fwd_ins[1], fwd_ins[2], fwd_ins[3], fwd_ins[4]
    dq_in, dk_in, dwq, dwk = grad_map[0], grad_map[1], grad_map[2], grad_map[3]
    T, Hq, Dh = q.shape
    Hkv = k.shape[1]
    rdim = int(node.attrs.get("rotary_dim", Dh))
    interleaved = 1 if node.attrs.get("interleaved", False) else 0
    eps = float(node.attrs.get("eps", 1e-6))
    w_off = float(node.attrs.get("w_offset", 0.0))
    ifreq = ctx.get_scratch(node.id, "inv_freq_2pi")
    fwd_out_ids = node.attrs.get("qk_fwd_out_ids") or fwd_out_ids
    q_ir_t = ctx.aux.get((fwd_out_ids[0], "q_ir")) if len(fwd_out_ids) >= 1 else None
    k_ir_t = ctx.aux.get((fwd_out_ids[1], "k_ir")) if len(fwd_out_ids) >= 2 else None
    dwq_f32 = ctx.get_scratch(node.id, "dwq_f32")
    dwk_f32 = ctx.get_scratch(node.id, "dwk_f32")
    drv.memset_async(dwq_f32.ptr, 0, dwq_f32.nbytes, stream)
    drv.memset_async(dwk_f32.ptr, 0, dwk_f32.nbytes, stream)
    if Dh == 128 and rdim == 128 and not interleaved:
        tpb = 256
        grid_x = min(T, SM121A_NUM_SMS * 4)
    else:
        tpb = 128 if Dh >= 256 else 64
        grid_x = min(T, SM121A_NUM_SMS * 8)
    fn = ctx.get_csrc_fn(_ROPE_SRC, "mt_qk_norm_rope_bwd")
    drv.launch(
        fn, (grid_x, 1, 1), (tpb, 1, 1),
        [
            c_ptr(dys[0].ptr), c_ptr(dys[1].ptr),
            c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(wq.ptr), c_ptr(wk.ptr),
            c_ptr(q_ir_t.ptr if q_ir_t is not None else 0),
            c_ptr(k_ir_t.ptr if k_ir_t is not None else 0),
            c_ptr(pos.ptr), c_ptr(ifreq.ptr),
            c_ptr(dq_in.ptr), c_ptr(dk_in.ptr),
            c_ptr(dwq_f32.ptr), c_ptr(dwk_f32.ptr),
            c_i32(T), c_i32(Hq), c_i32(Hkv), c_i32(Dh), c_i32(rdim),
            c_i32(interleaved), c_f32(eps), c_f32(w_off),
        ],
        stream,
    )
    for src_f32, dst in ((dwq_f32, dwq), (dwk_f32, dwk)):
        if dst.dtype == "bf16":
            ctx.cast_f32_to_bf16(src_f32, dst, stream)
        else:
            drv.memcpy_d2d_async(dst.ptr, src_f32.ptr, dst.nbytes, stream)
