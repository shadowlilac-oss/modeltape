"""SM121A launchers for PTX 9.5 `.2pi` RoPE and fused Dual QK-RMSNorm + RoPE (fwd + bwd)."""

from __future__ import annotations

import ctypes
import math
import struct

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.ops.elementwise.norms import SM121A_NUM_SMS
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr, c_u32
from modeltape.runtime.tensor import GpuTensor

_ROPE_FWD_SRC = "elementwise/rope/qk_norm_rope_fwd.cu"
_ROPE_BWD_SRC = "elementwise/rope/qk_norm_rope_bwd.cu"
_ROPE_PACK_SRC = "elementwise/rope/qk_norm_rope_pack.cu"
_ROPE_PACK_WIDE_SRC = "elementwise/rope/qk_norm_rope_pack_wide.cu"
_ROPE_PACK_MXFP8_SRC = "elementwise/rope/qk_norm_rope_pack_mxfp8.cu"
_ROPE_BWD_Q_SRC = "elementwise/rope/rope_bwd_quant.cu"
_ROPE_BWD_DUAL_FN: dict[tuple[int, int, int], str] = {
    (0, 0, 64):  "mt_rope_bwd_dual_nvfp4d_d64",
    (0, 0, 128): "mt_rope_bwd_dual_nvfp4d_d128",
    (2, 2, 64):  "mt_rope_bwd_dual_mxfp8d_d64",
    (2, 2, 128): "mt_rope_bwd_dual_mxfp8d_d128",
    (1, 3, 64):  "mt_rope_bwd_dual_nvfp4sp_mxfp8sp_d64",
    (1, 3, 128): "mt_rope_bwd_dual_nvfp4sp_mxfp8sp_d128",
    (1, 1, 64):  "mt_rope_bwd_dual_nvfp4sp_d64",
    (1, 1, 128): "mt_rope_bwd_dual_nvfp4sp_d128",
    (3, 3, 64):  "mt_rope_bwd_dual_mxfp8sp_d64",
    (3, 3, 128): "mt_rope_bwd_dual_mxfp8sp_d128",
    (5, 5, 64):  "mt_rope_bwd_dual_nvfp4e8_d64",
    (5, 5, 128): "mt_rope_bwd_dual_nvfp4e8_d128",
}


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
    pack_mode = str(node.attrs.get("_fused_attn_qk_pack_mode", "nvfp4"))
    T, Hq, Dh = q.shape
    Hkv = k.shape[1]
    rdim = int(node.attrs.get("rotary_dim", Dh))
    interleaved = 1 if node.attrs.get("interleaved", False) else 0
    ifreq_hl = ctx.get_scratch(node.id, "inv_freq_2pi_hl")

    if pack_mode == "mxfp8":
        # mxfp8_fwd reads Q_bf16 and emits Q_fp8/SFQ overlapped with QMMA for free;
        # fusing K_fp8/SFK packing here elides BF16 K_out and reduces pack_mxfp8 to V_ONLY.
        k_fp8, sfk = ctx.get_aux(attn_out_id, "k_fp8"), ctx.get_aux(attn_out_id, "sfk")
        stride_g = 2 if d_pad == 64 else (4 if d_pad <= 128 else (8 if d_pad == 256 else 16))
        fn = ctx.get_csrc_fn(_ROPE_PACK_MXFP8_SRC, f"mt_qk_norm_rope_pack_mxfp8_d{d_pad}")
        ctx.drv.launch(
            fn, (Hq + Hkv, cdiv(T, 32), 1), (32 * stride_g, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k.ptr),
                c_ptr(qw.ptr if qw is not None else 0),
                c_ptr(kw.ptr if kw is not None else 0),
                c_ptr(pos.ptr), c_ptr(ifreq_hl.ptr),
                c_ptr(qo.ptr if need_q_bf16 else 0),
                c_ptr(ko.ptr if need_k_bf16 else 0),
                c_ptr(q_ir.ptr if q_ir is not None else 0),
                c_ptr(k_ir.ptr if k_ir is not None else 0),
                c_ptr(0), c_ptr(0),
                c_ptr(k_fp8.ptr), c_ptr(sfk.ptr),
                c_i32(T), c_i32(Hq), c_i32(Hkv), c_i32(rdim), c_i32(interleaved),
                c_f32(eps), c_f32(w_off),
            ],
            stream, smem_bytes=0, pdl=True, carveout=0,
        )
        return

    has_bwd = (attn_out_id, "qt_fp4") in ctx.aux
    is_sp = pack_mode == "nvfp4_sp"
    q_fp4, sfq = ctx.get_aux(attn_out_id, "q_fp4"), ctx.get_aux(attn_out_id, "sfq")
    k_fp4, sfk = ctx.get_aux(attn_out_id, "k_fp4"), ctx.get_aux(attn_out_id, "sfk")
    qt_ptr = ctx.get_aux(attn_out_id, "qt_fp4").ptr if has_bwd else 0
    sfqt_ptr = ctx.get_aux(attn_out_id, "sfqt").ptr if has_bwd else 0
    kt_ptr = ctx.get_aux(attn_out_id, "kt_fp4").ptr if has_bwd else 0
    sfkt_ptr = ctx.get_aux(attn_out_id, "sfkt").ptr if has_bwd else 0
    if d_pad in (256, 512):
        src_cu = _ROPE_PACK_WIDE_SRC
        kname = f"mt_qk_norm_rope_pack_nvfp4_{'rt' if has_bwd else 'r'}_d{d_pad}"
        grid = (Hq + Hkv, cdiv(T, 64), 1)
        smem = (64 * 256 * 2) if has_bwd else 0
    else:
        src_cu = _ROPE_PACK_SRC
        sp_tag = "_sp4" if (is_sp and has_bwd) else ""
        kname = f"mt_qk_norm_rope_pack_nvfp4{sp_tag}_{'rt' if has_bwd else 'r'}_d{d_pad}"
        grid = (Hq + Hkv, cdiv(T, 128), 1)
        smem = ((128 if d_pad == 64 else 64) * d_pad * 2) if has_bwd else 0
    fn = ctx.get_csrc_fn(src_cu, kname)
    ctx.drv.launch(
        fn, grid, (256, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr),
            c_ptr(qw.ptr if qw is not None else 0),
            c_ptr(kw.ptr if kw is not None else 0),
            c_ptr(pos.ptr), c_ptr(ifreq_hl.ptr),
            c_ptr(qo.ptr if need_q_bf16 else 0),
            c_ptr(ko.ptr if need_k_bf16 else 0),
            c_ptr(q_ir.ptr if q_ir is not None else 0),
            c_ptr(k_ir.ptr if k_ir is not None else 0),
            c_ptr(q_fp4.ptr), c_ptr(sfq.ptr), c_ptr(qt_ptr), c_ptr(sfqt_ptr),
            c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(kt_ptr), c_ptr(sfkt_ptr),
            c_i32(T), c_i32(Hq), c_i32(Hkv), c_i32(rdim), c_i32(interleaved),
            c_f32(eps), c_f32(w_off),
        ],
        stream, smem_bytes=smem, pdl=True, carveout=(100 if has_bwd else 0),
    )


def _alloc_inv_freq_2pi(ctx: ExecContext, node_id: int, rotary_dim: int, theta: float) -> GpuTensor:
    half = max(1, rotary_dim // 2)
    t = ctx.alloc_scratch(node_id, "inv_freq_2pi", (half,), "i64")
    two_pi = 2.0 * math.pi
    vals = [1.0 / (theta ** (2.0 * i / float(rotary_dim))) / two_pi for i in range(half)]
    t.copy_from_bytes(struct.pack(f"<{half}d", *vals))
    t_hl = ctx.alloc_scratch(node_id, "inv_freq_2pi_hl", (half, 2), "f32")
    hl_vals: list[float] = []
    for d in vals:
        hi = struct.unpack("<f", struct.pack("<f", d))[0]
        lo = struct.unpack("<f", struct.pack("<f", d - hi))[0]
        hl_vals.append(hi)
        hl_vals.append(lo)
    t_hl.copy_from_bytes(struct.pack(f"<{2 * half}f", *hl_vals))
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
        if "_fused_bwd_rope_dy" in node.attrs:
            from modeltape.ops.gemm.quant import alloc_dual_dy_buffers

            q_spec, k_spec, dh_v = node.attrs["_fused_bwd_rope_dy"]
            T, Hq, _ = node.outputs[0].shape
            Hkv = node.outputs[1].shape[1]
            st = ctx.streams.get(node.stream)
            ctx.get_rng_state()
            for (slot_id, dx_m, dw_m, tm_dx, tm_dw, _), H_n in ((q_spec, Hq), (k_spec, Hkv)):
                alloc_dual_dy_buffers(ctx, st, dx_m, dw_m, T, H_n * dh_v, tm_dx, tm_dw, f"dyq{slot_id}_")
                if dx_m in (0, 1) or dw_m in (0, 1):
                    ctx.get_csrc_fn(_ROPE_BWD_Q_SRC, "mt_fast_amax_rope_bwd")
                ctx.get_csrc_fn(_ROPE_BWD_Q_SRC, _ROPE_BWD_DUAL_FN[(dx_m, dw_m, dh_v)])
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
    fn = ctx.get_csrc_fn(_ROPE_FWD_SRC, "mt_qk_norm_rope_fwd")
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
    ifreq = ctx.get_scratch(node.id, "inv_freq_2pi")
    fbr = node.attrs.get("_fused_bwd_rope_dy")
    if fbr is not None and len(dys) == 2:
        from modeltape.ops.gemm.quant import alloc_dual_dy_buffers

        q_spec, k_spec, dh_v = fbr
        dq_in, dk_in, pos = dys[0], dys[1], fwd_ins[-1]
        T, Hq, _ = dq_in.shape
        Hkv = dk_in.shape[1]
        rdim = int(node.attrs.get("rotary_dim", dh_v))
        interleaved = 1 if node.attrs.get("interleaved", False) else 0
        rng_ptr = ctx.get_rng_state().ptr
        for (slot_id, dx_m, dw_m, tm_dx, tm_dw, seed_id), dy_t, H_n in (
            (q_spec, dq_in, Hq),
            (k_spec, dk_in, Hkv),
        ):
            N_col = H_n * dh_v
            dx_q, dx_sf, dx_e, dx_sp, mp_dx, kp_dx, dw_q, dw_sf, dw_e, dw_sp, mp_dw, kp_dw = (
                alloc_dual_dy_buffers(ctx, stream, dx_m, dw_m, T, N_col, tm_dx, tm_dw, f"dyq{slot_id}_")
            )
            if dx_sp or dw_sp:
                fn_am = ctx.get_csrc_fn(_ROPE_BWD_Q_SRC, "mt_fast_amax_rope_bwd")
                g_am = 16 if (T * N_col > 65536) else 1
                ctx.drv.launch(
                    fn_am, (g_am, 1, 1), (256, 1, 1),
                    [
                        c_ptr(dy_t.ptr), c_ptr(pos.ptr), c_ptr(ifreq.ptr),
                        c_ptr(dx_sp), c_ptr(dw_sp),
                        c_i32(T), c_i32(H_n), c_i32(dh_v),
                    ],
                    stream,
                )
            seed_dx = (int(seed_id) * 2654435761 + 9973) & 0x7FFFFFFF
            seed_dw = (int(seed_id) * 2654435761 + 2 * 9973) & 0x7FFFFFFF
            gx = cdiv(max(kp_dx, mp_dw), 128)
            gy = cdiv(max(mp_dx, kp_dw), 128)
            fn_rq = ctx.get_csrc_fn(_ROPE_BWD_Q_SRC, _ROPE_BWD_DUAL_FN[(dx_m, dw_m, dh_v)])
            ctx.drv.launch(
                fn_rq, (gx, gy, 1), (256, 1, 1),
                [
                    c_ptr(dy_t.ptr), c_ptr(pos.ptr), c_ptr(ifreq.ptr),
                    c_ptr(dx_q), c_ptr(dx_sf), c_ptr(dx_e), c_ptr(dx_sp),
                    c_ptr(dw_q), c_ptr(dw_sf), c_ptr(dw_e), c_ptr(dw_sp),
                    c_i32(T), c_i32(H_n), c_i32(rdim), c_i32(interleaved),
                    c_i32(mp_dx), c_i32(kp_dx), c_i32(tm_dx),
                    c_i32(mp_dw), c_i32(kp_dw), c_i32(tm_dw),
                    c_u32(seed_dx), c_u32(seed_dw), c_ptr(rng_ptr),
                ],
                stream,
            )
        return
    fn = ctx.get_csrc_fn(_ROPE_FWD_SRC, "mt_qk_norm_rope_fwd")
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
    fn = ctx.get_csrc_fn(_ROPE_FWD_SRC, "mt_qk_norm_rope_fwd")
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
    if (Dh in (64, 128, 192, 256, 512)) and ((rdim & 3) == 0):
        tpb = 256 if (Hq + Hkv) >= 8 else 128
        grid_x = min(T, SM121A_NUM_SMS * 4)
        fn = ctx.get_csrc_fn(_ROPE_BWD_SRC, "mt_qk_norm_rope_bwd")
        smem_b = 0
    else:
        tpb = 256 if (Hq + Hkv) >= 8 else 128
        grid_x = min(T, SM121A_NUM_SMS * 4)
        fn = ctx.get_csrc_fn(_ROPE_BWD_SRC, "mt_qk_norm_rope_bwd_gen")
        smem_b = (tpb // 32) * Dh * 4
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
        smem_bytes=smem_b,
    )
    for src_f32, dst in ((dwq_f32, dwq), (dwk_f32, dwk)):
        if dst.dtype == "bf16":
            ctx.cast_f32_to_bf16(src_f32, dst, stream)
        else:
            drv.memcpy_d2d_async(dst.ptr, src_f32.ptr, dst.nbytes, stream)
