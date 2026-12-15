"""Static scratch & aux buffer pre-allocation for Flex-Attention Fwd/Bwd (CUDA Graph safe)."""

from __future__ import annotations

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv

from ..config import meta_kw, nvfp4_bucket, nvfp4_dense_bucket, resolve_attn_mode


def prepare_attn_fwd(ctx: ExecContext, node: Node) -> None:
    pos, kws = meta_kw(node, node.inputs)
    q, _, v = pos[0], pos[1], pos[2]
    T, H_q, D_k = q.shape
    _, H_k, D_v = v.shape
    out_id = node.outputs[0].id
    has_indices = "indices" in kws
    mode = resolve_attn_mode(node, T, D_k, D_v, has_indices)

    ctx.alloc_aux(out_id, "lse", (T, H_q), "f32")
    if "cu_seqlens" in kws:
        ctx.alloc_aux(out_id, "doc_start", (T,), "i32")
        ctx.alloc_aux(out_id, "doc_end", (T,), "i32")

    if has_indices:
        if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
            bkt = nvfp4_bucket(D_k, D_v)
            d_fp4, tail, dv_pad = (128, 0, 128) if bkt == "d128" else ((128, 64, 128) if bkt == "mla192" else (256, 0, 256))
            nrows = T * H_k
            ctx.alloc_aux(out_id, "gs_k_fp4", (nrows, d_fp4 // 2), "u8")
            ctx.alloc_aux(out_id, "gs_sfk", (nrows, d_fp4 // 16), "u8")
            if tail > 0:
                ctx.alloc_aux(out_id, "gs_k_fp8", (nrows, tail), "u8")
                ctx.alloc_aux(out_id, "gs_sfk8", (nrows, 4), "u8")
            ctx.alloc_aux(out_id, "gs_v_fp4", (nrows, dv_pad // 2), "u8")
            ctx.alloc_aux(out_id, "gs_sfv", (nrows, dv_pad // 16), "u8")
        return

    if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
        bkt = nvfp4_dense_bucket(D_k, D_v, mode)
        if bkt in ("d64", "d128"):
            d_pad = 64 if bkt == "d64" else 128
            row_b, sf_b = d_pad // 2, d_pad // 16
            n_qt, n_kt = cdiv(T, 128), cdiv(T, 128)
            sfvt_b = 4 if mode == "nvfp4_sp" else 8
            ctx.alloc_aux(out_id, "q_fp4", (H_q * n_qt * 128, row_b), "u8")
            ctx.alloc_aux(out_id, "sfq", (H_q * n_qt * 128, sf_b), "u8")
            ctx.alloc_aux(out_id, "k_fp4", (H_k * n_kt * 128, row_b), "u8")
            ctx.alloc_aux(out_id, "sfk", (H_k * n_kt * 128, sf_b), "u8")
            ctx.alloc_scratch(node.id, "vt_fp4", (H_k * n_kt * d_pad, 64), "u8")
            ctx.alloc_scratch(node.id, "sfvt", (H_k * n_kt * d_pad, sfvt_b), "u8")
        elif bkt == "mla192":
            n_qt, n_kt = cdiv(T, 64), cdiv(T, 128)
            ctx.alloc_aux(out_id, "q_fp4", (H_q * n_qt * 64, 64), "u8")
            ctx.alloc_aux(out_id, "sfq", (H_q * n_qt * 64, 8), "u8")
            ctx.alloc_aux(out_id, "q_fp8", (H_q * n_qt * 64, 64), "u8")
            ctx.alloc_aux(out_id, "sfq8", (H_q * n_qt * 64, 4), "u8")
            ctx.alloc_aux(out_id, "k_fp4", (H_k * n_kt * 128, 64), "u8")
            ctx.alloc_aux(out_id, "sfk", (H_k * n_kt * 128, 8), "u8")
            ctx.alloc_aux(out_id, "k_fp8", (H_k * n_kt * 128, 64), "u8")
            ctx.alloc_aux(out_id, "sfk8", (H_k * n_kt * 128, 4), "u8")
            ctx.alloc_scratch(node.id, "vt_fp4", (H_k * n_kt * 128, 64), "u8")
            ctx.alloc_scratch(node.id, "sfvt", (H_k * n_kt * 128, 8), "u8")
        else:  # d256
            n_qt, n_kt = cdiv(T, 64), cdiv(T, 128)
            ctx.alloc_aux(out_id, "q_fp4", (H_q * n_qt * 64, 128), "u8")
            ctx.alloc_aux(out_id, "sfq", (H_q * n_qt * 64, 16), "u8")
            ctx.alloc_aux(out_id, "k_fp4", (H_k * n_kt * 128, 128), "u8")
            ctx.alloc_aux(out_id, "sfk", (H_k * n_kt * 128, 16), "u8")
            ctx.alloc_scratch(node.id, "vt_fp4", (H_k * n_kt * 256, 64), "u8")
            ctx.alloc_scratch(node.id, "sfvt", (H_k * n_kt * 256, 8), "u8")
    elif mode == "mxfp8":
        n_qt, n_kt = cdiv(T, 64), cdiv(T, 64)
        ctx.alloc_aux(out_id, "q_fp8", (H_q * n_qt * 64, 128), "u8")
        ctx.alloc_aux(out_id, "sfq", (H_q * n_qt * 64, 4), "u8")
        ctx.alloc_aux(out_id, "k_fp8", (H_k * n_kt * 64, 128), "u8")
        ctx.alloc_aux(out_id, "sfk", (H_k * n_kt * 64, 4), "u8")
        ctx.alloc_scratch(node.id, "vt_fp8", (H_k * n_kt * 128, 64), "u8")
        ctx.alloc_scratch(node.id, "sfvt", (H_k * n_kt * 128, 2), "u8")


def prepare_attn_bwd(ctx: ExecContext, node: Node) -> None:
    n_dy = int(node.attrs["n_out_grads"])
    n_in = int(node.attrs["n_fwd_ins"])
    fwd_ins = node.inputs[n_dy : n_dy + n_in]
    fwd_oid = node.inputs[n_dy + n_in].id
    pos, kws = meta_kw(node, fwd_ins)
    q_val, k_val, v_val = pos[0], pos[1], pos[2]
    T, H_q, D_k = q_val.shape
    _, H_k, D_v = v_val.shape
    has_indices = "indices" in kws
    mode = resolve_attn_mode(node, T, D_k, D_v, has_indices)

    ctx.alloc_scratch(node.id, "delta", (T, H_q), "f32")
    if "sink" in kws:
        ctx.alloc_scratch(node.id, "dsink_f32", kws["sink"].shape, "f32")

    if has_indices:
        if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
            bkt = nvfp4_bucket(D_k, D_v)
            dqk_pad, dv_pad = (128, 128) if bkt == "d128" else ((192, 128) if bkt == "mla192" else (256, 256))
            ctx.alloc_scratch(node.id, "do_scale", (2,), "f32")
            ctx.alloc_scratch(node.id, "dk_f16", (T * H_k, dqk_pad), "u16")
            ctx.alloc_scratch(node.id, "dv_f16", (T * H_k, dv_pad), "u16")
        else:
            ctx.alloc_scratch(node.id, "dk_f32", k_val.shape, "f32")
            ctx.alloc_scratch(node.id, "dv_f32", v_val.shape, "f32")
        return

    if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
        ctx.alloc_scratch(node.id, "do_scale", (2,), "f32")
        bkt = nvfp4_dense_bucket(D_k, D_v, mode)
        if bkt in ("d64", "d128"):
            d_pad = 64 if bkt == "d64" else 128
            row_b, sf_b = d_pad // 2, d_pad // 16
            n_qt, n_kt = cdiv(T, 128), cdiv(T, 128)
            sft_b = 4 if mode == "nvfp4_sp" else 8
            ctx.alloc_scratch(node.id, "do_fp4", (H_q * n_qt * 128, row_b), "u8")
            ctx.alloc_scratch(node.id, "sfdo", (H_q * n_qt * 128, sf_b), "u8")
            ctx.alloc_scratch(node.id, "dot_fp4", (H_q * n_qt * d_pad, 64), "u8")
            ctx.alloc_scratch(node.id, "sfdot", (H_q * n_qt * d_pad, sft_b), "u8")
            ctx.alloc_aux(fwd_oid, "qt_fp4", (H_q * n_qt * d_pad, 64), "u8")
            ctx.alloc_aux(fwd_oid, "sfqt", (H_q * n_qt * d_pad, sft_b), "u8")
            ctx.alloc_aux(fwd_oid, "v_fp4", (H_k * n_kt * 128, row_b), "u8")
            ctx.alloc_aux(fwd_oid, "sfv", (H_k * n_kt * 128, sf_b), "u8")
            ctx.alloc_aux(fwd_oid, "kt_fp4", (H_k * n_kt * d_pad, 64), "u8")
            ctx.alloc_aux(fwd_oid, "sfkt", (H_k * n_kt * d_pad, sft_b), "u8")
        elif bkt == "mla192":
            n_qt, n_kt128 = cdiv(T, 64), cdiv(T, 128)
            ctx.alloc_scratch(node.id, "do_fp4", (H_q * n_qt * 64, 64), "u8")
            ctx.alloc_scratch(node.id, "sfdo", (H_q * n_qt * 64, 8), "u8")
            ctx.alloc_scratch(node.id, "dot_fp4", (H_q * n_qt * 128, 32), "u8")
            ctx.alloc_scratch(node.id, "sfdot", (H_q * n_qt * 128, 4), "u8")
            ctx.alloc_aux(fwd_oid, "qt_fp4", (H_q * n_qt * 192, 32), "u8")
            ctx.alloc_aux(fwd_oid, "sfqt", (H_q * n_qt * 192, 4), "u8")
            ctx.alloc_aux(fwd_oid, "v128_fp4", (H_k * n_kt128 * 128, 64), "u8")
            ctx.alloc_aux(fwd_oid, "sfv128", (H_k * n_kt128 * 128, 8), "u8")
            ctx.alloc_aux(fwd_oid, "kt128_fp4", (H_k * n_kt128 * 192, 64), "u8")
            ctx.alloc_aux(fwd_oid, "sfkt128", (H_k * n_kt128 * 192, 8), "u8")
        else:  # d256
            n_qt, n_kt = cdiv(T, 64), cdiv(T, 64)
            ctx.alloc_scratch(node.id, "do_fp4", (H_q * n_qt * 64, 128), "u8")
            ctx.alloc_scratch(node.id, "sfdo", (H_q * n_qt * 64, 16), "u8")
            ctx.alloc_scratch(node.id, "dot_fp4", (H_q * n_qt * 256, 32), "u8")
            ctx.alloc_scratch(node.id, "sfdot", (H_q * n_qt * 256, 4), "u8")
            ctx.alloc_aux(fwd_oid, "qt_fp4", (H_q * n_qt * 256, 32), "u8")
            ctx.alloc_aux(fwd_oid, "sfqt", (H_q * n_qt * 256, 4), "u8")
            ctx.alloc_scratch(node.id, "k64_fp4", (H_k * n_kt * 64, 128), "u8")
            ctx.alloc_scratch(node.id, "sfk64", (H_k * n_kt * 64, 16), "u8")
            ctx.alloc_scratch(node.id, "kt64_fp4", (H_k * n_kt * 256, 32), "u8")
            ctx.alloc_scratch(node.id, "sfkt64", (H_k * n_kt * 256, 4), "u8")
            ctx.alloc_scratch(node.id, "v64_fp4", (H_k * n_kt * 64, 128), "u8")
            ctx.alloc_scratch(node.id, "sfv64", (H_k * n_kt * 64, 16), "u8")
    elif mode == "mxfp8":
        n_qt, n_kt = cdiv(T, 64), cdiv(T, 64)
        ctx.alloc_scratch(node.id, "do_fp8", (H_q * n_qt * 64, 128), "u8")
        ctx.alloc_scratch(node.id, "sfdo", (H_q * n_qt * 64, 4), "u8")
        ctx.alloc_scratch(node.id, "dot_fp8", (H_q * n_qt * 128, 64), "u8")
        ctx.alloc_scratch(node.id, "sfdot", (H_q * n_qt * 128, 2), "u8")
        ctx.alloc_scratch(node.id, "qt_fp8", (H_q * n_qt * 128, 64), "u8")
        ctx.alloc_scratch(node.id, "sfqt", (H_q * n_qt * 128, 2), "u8")
        ctx.alloc_scratch(node.id, "v_fp8", (H_k * n_kt * 64, 128), "u8")
        ctx.alloc_scratch(node.id, "sfv", (H_k * n_kt * 64, 4), "u8")
        ctx.alloc_scratch(node.id, "kt_fp8", (H_k * n_kt * 128, 64), "u8")
        ctx.alloc_scratch(node.id, "sfkt", (H_k * n_kt * 128, 2), "u8")
