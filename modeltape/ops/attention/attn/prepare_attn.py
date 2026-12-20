"""Static scratch & aux buffer pre-allocation for Flex-Attention Fwd/Bwd (CUDA Graph safe)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, nbytes as calc_nbytes
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    gather_mla_bucket,
    gather_nvfp4_bucket,
    gather_nvfp4_bwd_buckets,
    meta_kw,
    mxfp8_bucket,
    nvfp4_bucket,
    nvfp4_d256_dv_pad,
    nvfp4_dense_bucket,
    nvfp4_narrow_dims,
    nvfp4_wide_dims,
    resolve_attn_mode,
)


def get_attn_workspace(
    ctx: ExecContext,
    stream: ctypes.c_void_p | None,
    tag: str,
    shape: tuple[int, ...],
    dtype: str,
    *,
    zero: bool = False,
) -> GpuTensor:
    """Shared stream-scoped grow-once attention workspace (0 allocs during CUDA Graph capture/replay)."""
    s_id = (int(stream.value) & 0xFFFF) if (stream is not None and getattr(stream, "value", None)) else 0
    key = (-20000 - s_id, tag)
    req = calc_nbytes(shape, dtype)
    need = max(64, ((req + 255) // 256) * 256)
    cur = ctx.scratch.get(key)
    if cur is None or cur.nbytes < need:
        if cur is not None:
            cur.free()
        cur = GpuTensor.alloc((need,), "u8", name=f"attn_ws_{tag}", zero=zero)
        ctx.scratch[key] = cur
    return GpuTensor(ptr=cur.ptr, shape=tuple(shape), dtype=dtype, owns_memory=False, name=f"attn_ws_{tag}")


def prepare_attn_fwd(ctx: ExecContext, node: Node) -> None:
    from .gather import use_warp_gather

    pos, kws = meta_kw(node, node.inputs)
    q, _, v = pos[0], pos[1], pos[2]
    T, H_q, D_k = q.shape
    _, H_k, D_v = v.shape
    out_id = node.outputs[0].id
    st = ctx.streams.get(node.stream)
    has_indices = "indices" in kws
    mode = resolve_attn_mode(node, T, D_k, D_v, has_indices)

    ctx.alloc_aux(out_id, "lse", (T, H_q), "f32")
    if "cu_seqlens" in kws:
        ctx.alloc_aux(out_id, "doc_start", (T,), "i32")
        ctx.alloc_aux(out_id, "doc_end", (T,), "i32")

    if has_indices:
        if D_k > 576 or D_v > 512:
            raise ValueError(f"Gather-sparse attention supports D_k <= 576, D_v <= 512, got D_k={D_k}, D_v={D_v}")
        if use_warp_gather(mode, H_q, H_k, D_k, D_v):
            return
        if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
            dk_pad, dv_pad = gather_nvfp4_bucket(D_k, D_v)
            nrows = T * H_k
            ctx.alloc_aux(out_id, "gs_k_fp4", (nrows, dk_pad // 2), "u8")
            ctx.alloc_aux(out_id, "gs_sfk4", (nrows, dk_pad // 16), "u8")
            ctx.alloc_aux(out_id, "gs_sck8", (nrows,), "f32")
            get_attn_workspace(ctx, st, "gs_v_fp8", (nrows, dv_pad), "u8")
            ctx.alloc_aux(out_id, "gs_scv8", (nrows,), "f32")
        elif mode == "mxfp8":
            dk_pad, dv_pad = gather_mla_bucket(D_k, D_v)
            nrows = T * H_k
            ctx.alloc_aux(out_id, "gs_k_fp8", (nrows, dk_pad), "u8")
            ctx.alloc_aux(out_id, "gs_sck_f32", (nrows,), "f32")
            ctx.alloc_aux(out_id, "gs_v_fp8", (nrows, dv_pad), "u8")
            ctx.alloc_aux(out_id, "gs_scv_f32", (nrows,), "f32")
        return

    if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
        bkt = nvfp4_dense_bucket(D_k, D_v, mode)
        if bkt in ("d64", "d96", "d128"):
            dk_pad, dv_pad, _ = nvfp4_narrow_dims(D_k, D_v, mode)
            row_bk, sf_bk = dk_pad // 2, (4 if dk_pad == 64 else 8)
            n_qt, n_kt = cdiv(T, 128), cdiv(T, 128)
            sfvt_b = 4 if mode == "nvfp4_sp" else 8
            ctx.alloc_aux(out_id, "q_fp4", (H_q * n_qt * 128, row_bk), "u8")
            ctx.alloc_aux(out_id, "sfq", (H_q * n_qt * 128, sf_bk), "u8")
            ctx.alloc_aux(out_id, "k_fp4", (H_k * n_kt * 128, row_bk), "u8")
            ctx.alloc_aux(out_id, "sfk", (H_k * n_kt * 128, sf_bk), "u8")
            get_attn_workspace(ctx, st, "vt_fp4", (H_k * n_kt * dv_pad, 64), "u8")
            get_attn_workspace(ctx, st, "sfvt", (H_k * n_kt * dv_pad, sfvt_b), "u8")
        elif bkt == "mla192":
            n_qt, n_kt = cdiv(T, 128), cdiv(T, 128)
            ctx.alloc_aux(out_id, "q_fp4", (H_q * n_qt * 128, 64), "u8")
            ctx.alloc_aux(out_id, "sfq", (H_q * n_qt * 128, 8), "u8")
            ctx.alloc_aux(out_id, "q_fp8", (H_q * n_qt * 128, 64), "u8")
            ctx.alloc_aux(out_id, "sfq8", (H_q * n_qt * 128, 4), "u8")
            ctx.alloc_aux(out_id, "k_fp4", (H_k * n_kt * 128, 64), "u8")
            ctx.alloc_aux(out_id, "sfk", (H_k * n_kt * 128, 8), "u8")
            ctx.alloc_aux(out_id, "k_fp8", (H_k * n_kt * 128, 64), "u8")
            ctx.alloc_aux(out_id, "sfk8", (H_k * n_kt * 128, 4), "u8")
            get_attn_workspace(ctx, st, "vt_fp4", (H_k * n_kt * 128, 64), "u8")
            get_attn_workspace(ctx, st, "sfvt", (H_k * n_kt * 128, 8), "u8")
        elif bkt == "d256":
            n_qt = cdiv(T, 64)
            dv_pad = nvfp4_d256_dv_pad(D_v)
            ctx.alloc_aux(out_id, "q_fp4", (H_q * n_qt * 64, 128), "u8")
            ctx.alloc_aux(out_id, "sfq", (H_q * n_qt * 64, 16), "u8")
            ctx.alloc_aux(out_id, "k_fp4", (H_k * n_qt * 64, 128), "u8")
            ctx.alloc_aux(out_id, "sfk", (H_k * n_qt * 64, 16), "u8")
            get_attn_workspace(ctx, st, "vt_fp4", (H_k * n_qt * dv_pad, 32), "u8")
            get_attn_workspace(ctx, st, "sfvt", (H_k * n_qt * dv_pad, 4), "u8")
        else:  # d512 / wide decoupled (DK_PAD <= 576, DV_PAD <= 512)
            n_t64 = cdiv(T, 64)
            dk_pad, dv_pad, _ = nvfp4_wide_dims(D_k, D_v)
            ctx.alloc_aux(out_id, "q_fp4", (H_q * n_t64 * 64, dk_pad // 2), "u8")
            ctx.alloc_aux(out_id, "sfq", (H_q * n_t64 * 64, dk_pad // 16), "u8")
            ctx.alloc_aux(out_id, "k_fp4", (H_k * n_t64 * 64, dk_pad // 2), "u8")
            ctx.alloc_aux(out_id, "sfk", (H_k * n_t64 * 64, dk_pad // 16), "u8")
            get_attn_workspace(ctx, st, "vt_fp4", (H_k * n_t64 * dv_pad, 32), "u8")
            get_attn_workspace(ctx, st, "sfvt", (H_k * n_t64 * dv_pad, 4), "u8")
        if "_fused_attn_o_q" in node.attrs:
            from .oquant import prepare_fused_o_q_ws

            prepare_fused_o_q_ws(ctx, st, node)
    elif mode == "mxfp8":
        dk_p, dv_p = mxfp8_bucket(D_k, D_v)
        n_t32 = cdiv(T, 32)
        sfk_str = cdiv(dk_p // 32, 4) * 4
        sfv_str = cdiv(dv_p // 32, 4) * 4
        ctx.alloc_aux(out_id, "q_fp8", (T, H_q, dk_p), "u8")
        ctx.alloc_aux(out_id, "sfq", (H_q, n_t32, sfk_str), "u8")
        ctx.alloc_aux(out_id, "k_fp8", (T, H_k, dk_p), "u8")
        ctx.alloc_aux(out_id, "sfk", (H_k, n_t32, sfk_str), "u8")
        ctx.alloc_aux(out_id, "v_fp8", (T, H_k, dv_p), "u8")
        ctx.alloc_aux(out_id, "sfv", (H_k, n_t32, sfv_str), "u8")


def prepare_attn_bwd(ctx: ExecContext, node: Node) -> None:
    from .gather import use_warp_gather

    n_dy = int(node.attrs["n_out_grads"])
    n_in = int(node.attrs["n_fwd_ins"])
    fwd_ins = node.inputs[n_dy : n_dy + n_in]
    fwd_oid = node.inputs[n_dy + n_in].id
    pos, kws = meta_kw(node, fwd_ins)
    q_val, k_val, v_val = pos[0], pos[1], pos[2]
    T, H_q, D_k = q_val.shape
    _, H_k, D_v = v_val.shape
    st = ctx.streams.get(node.stream)
    has_indices = "indices" in kws
    mode = resolve_attn_mode(node, T, D_k, D_v, has_indices)
    can_bf16_tma = (
        (not has_indices) and (mode == "bf16")
        and (D_k & 7) == 0 and (D_v & 7) == 0 and D_k > 0 and D_v > 0 and T > 0
    )
    can_bf16_gs_tc = has_indices and (mode == "bf16") and (not use_warp_gather(mode, H_q, H_k, D_k, D_v))
    fuse_delta = (mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp", "mxfp8")) or can_bf16_tma or can_bf16_gs_tc

    if not fuse_delta:
        get_attn_workspace(ctx, st, "delta", (T, H_q), "f32")
    if "sink" in kws:
        get_attn_workspace(ctx, st, "dsink_f32", kws["sink"].shape, "f32", zero=True)
    if can_bf16_tma:
        get_attn_workspace(ctx, st, "ld_ht", (H_q, cdiv(T, 128) * 128, 2), "f32")

    if has_indices:
        if D_k > 576 or D_v > 512:
            raise ValueError(f"Gather-sparse attention supports D_k <= 576, D_v <= 512, got D_k={D_k}, D_v={D_v}")
        if use_warp_gather(mode, H_q, H_k, D_k, D_v):
            get_attn_workspace(ctx, st, "dk_f32", k_val.shape, "f32")
            get_attn_workspace(ctx, st, "dv_f32", v_val.shape, "f32")
        elif mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
            dk_pad, dv_pad = gather_nvfp4_bucket(D_k, D_v)
            nrows = T * H_k
            ctx.alloc_aux(fwd_oid, "gs_k_fp8", (nrows, dk_pad), "u8")
            ctx.alloc_aux(fwd_oid, "gs_v_fp4", (nrows, dv_pad // 2), "u8")
            ctx.alloc_aux(fwd_oid, "gs_sfv4", (nrows, dv_pad // 16), "u8")
            if gather_nvfp4_bwd_buckets(T, D_k, D_v, kws["indices"].shape[-1]) > 1:
                get_attn_workspace(ctx, st, "delta", (T, H_q), "f32")
        return

    if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
        bkt = nvfp4_dense_bucket(D_k, D_v, mode)
        if bkt in ("d64", "d96", "d128"):
            dk_pad, dv_pad, _ = nvfp4_narrow_dims(D_k, D_v, mode)
            row_bv, sf_bv = dv_pad // 2, (4 if dv_pad == 64 else 8)
            n_qt, n_kt = cdiv(T, 128), cdiv(T, 128)
            t_pad = n_qt * 128
            sft_b = 4 if mode == "nvfp4_sp" else 8
            get_attn_workspace(ctx, st, "do_fp4", (H_q * n_qt * 128, row_bv), "u8")
            get_attn_workspace(ctx, st, "sfdo", (H_q * n_qt * 128, sf_bv), "u8")
            get_attn_workspace(ctx, st, "dot_fp4", (H_q * n_qt * dv_pad, 64), "u8")
            get_attn_workspace(ctx, st, "sfdot", (H_q * n_qt * dv_pad, sft_b), "u8")
            get_attn_workspace(ctx, st, "ld_ht", (H_q, t_pad, 2), "f32")
            get_attn_workspace(ctx, st, "do_exp_tile", (H_q, n_qt), "u8")
            ctx.alloc_aux(fwd_oid, "qt_fp4", (H_q * n_qt * dk_pad, 64), "u8")
            ctx.alloc_aux(fwd_oid, "sfqt", (H_q * n_qt * dk_pad, sft_b), "u8")
            ctx.alloc_aux(fwd_oid, "v_fp4", (H_k * n_kt * 128, row_bv), "u8")
            ctx.alloc_aux(fwd_oid, "sfv", (H_k * n_kt * 128, sf_bv), "u8")
            ctx.alloc_aux(fwd_oid, "kt_fp4", (H_k * n_kt * dk_pad, 64), "u8")
            ctx.alloc_aux(fwd_oid, "sfkt", (H_k * n_kt * dk_pad, sft_b), "u8")
        elif bkt == "mla192":
            n_qt, n_kt = cdiv(T, 128), cdiv(T, 128)
            t_pad = n_qt * 128
            get_attn_workspace(ctx, st, "do_fp4", (H_q * n_qt * 128, 64), "u8")
            get_attn_workspace(ctx, st, "sfdo", (H_q * n_qt * 128, 8), "u8")
            get_attn_workspace(ctx, st, "dot_fp4", (H_q * n_qt * 2 * 128, 32), "u8")
            get_attn_workspace(ctx, st, "sfdot", (H_q * n_qt * 2 * 128, 4), "u8")
            get_attn_workspace(ctx, st, "ld_ht", (H_q, t_pad, 2), "f32")
            get_attn_workspace(ctx, st, "do_exp_tile", (H_q, n_qt), "u8")
            ctx.alloc_aux(fwd_oid, "qt_fp4", (H_q * n_qt * 2 * 192, 32), "u8")
            ctx.alloc_aux(fwd_oid, "sfqt", (H_q * n_qt * 2 * 192, 4), "u8")
            ctx.alloc_aux(fwd_oid, "v128_fp4", (H_k * n_kt * 128, 64), "u8")
            ctx.alloc_aux(fwd_oid, "sfv128", (H_k * n_kt * 128, 8), "u8")
            ctx.alloc_aux(fwd_oid, "kt128_fp4", (H_k * n_kt * 192, 64), "u8")
            ctx.alloc_aux(fwd_oid, "sfkt128", (H_k * n_kt * 192, 8), "u8")
        elif bkt == "d256":
            n_qt = cdiv(T, 64)
            t_pad = n_qt * 64
            get_attn_workspace(ctx, st, "do_fp4", (H_q * n_qt * 64, 128), "u8")
            get_attn_workspace(ctx, st, "sfdo", (H_q * n_qt * 64, 16), "u8")
            get_attn_workspace(ctx, st, "dot_fp4", (H_q * n_qt * 256, 32), "u8")
            get_attn_workspace(ctx, st, "sfdot", (H_q * n_qt * 256, 4), "u8")
            get_attn_workspace(ctx, st, "ld_ht", (H_q, t_pad, 2), "f32")
            get_attn_workspace(ctx, st, "do_exp_tile", (H_q, n_qt), "u8")
            ctx.alloc_aux(fwd_oid, "qt_fp4", (H_q * n_qt * 256, 32), "u8")
            ctx.alloc_aux(fwd_oid, "sfqt", (H_q * n_qt * 256, 4), "u8")
            ctx.alloc_aux(fwd_oid, "kt_fp4", (H_k * n_qt * 256, 32), "u8")
            ctx.alloc_aux(fwd_oid, "sfkt", (H_k * n_qt * 256, 4), "u8")
            ctx.alloc_aux(fwd_oid, "v_fp4", (H_k * n_qt * 64, 128), "u8")
            ctx.alloc_aux(fwd_oid, "sfv", (H_k * n_qt * 64, 16), "u8")
        else:  # d512 / wide decoupled (DK_PAD <= 576, DV_PAD <= 512)
            n_t64 = cdiv(T, 64)
            t_pad = n_t64 * 64
            dk_pad, dv_pad, _ = nvfp4_wide_dims(D_k, D_v)
            get_attn_workspace(ctx, st, "do_fp4", (H_q * n_t64 * 64, dv_pad // 2), "u8")
            get_attn_workspace(ctx, st, "sfdo", (H_q * n_t64 * 64, dv_pad // 16), "u8")
            get_attn_workspace(ctx, st, "dot_fp4", (H_q * n_t64 * dv_pad, 32), "u8")
            get_attn_workspace(ctx, st, "sfdot", (H_q * n_t64 * dv_pad, 4), "u8")
            get_attn_workspace(ctx, st, "ld_ht", (H_q, t_pad, 2), "f32")
            get_attn_workspace(ctx, st, "do_exp_tile", (H_q, n_t64), "u8")
            ctx.alloc_aux(fwd_oid, "qt_fp4", (H_q * n_t64 * dk_pad, 32), "u8")
            ctx.alloc_aux(fwd_oid, "sfqt", (H_q * n_t64 * dk_pad, 4), "u8")
            ctx.alloc_aux(fwd_oid, "kt_fp4", (H_k * n_t64 * dk_pad, 32), "u8")
            ctx.alloc_aux(fwd_oid, "sfkt", (H_k * n_t64 * dk_pad, 4), "u8")
            ctx.alloc_aux(fwd_oid, "v_fp4", (H_k * n_t64 * 64, dv_pad // 2), "u8")
            ctx.alloc_aux(fwd_oid, "sfv", (H_k * n_t64 * 64, dv_pad // 16), "u8")
    elif mode == "mxfp8":
        _, dv_p = mxfp8_bucket(D_k, D_v)
        n_t32 = cdiv(T, 32)
        sfv_str = cdiv(dv_p // 32, 4) * 4
        t_pad = cdiv(T, 128) * 128
        get_attn_workspace(ctx, st, "do_fp8", (T, H_q, dv_p), "u8")
        get_attn_workspace(ctx, st, "sfdo", (H_q, n_t32, sfv_str), "u8")
        get_attn_workspace(ctx, st, "ld_ht", (H_q, t_pad, 2), "f32")
