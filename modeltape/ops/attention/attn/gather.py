"""Gather-Sparse Flex-Attention (NVFP4 & BF16) forward and backward launchers."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    CU_ATTN_GATHER_BF16_BWD,
    CU_ATTN_GATHER_BF16_FWD,
    CU_ATTN_GATHER_NVFP4_BWD,
    CU_ATTN_GATHER_NVFP4_FWD,
    CU_ATTN_META,
    nvfp4_bucket,
)
from .pack import launch_flat_quant_nvfp4


def launch_gather_fwd(
    ctx: ExecContext, mode: str,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, indices: GpuTensor, sink: GpuTensor | None,
    outs: list[GpuTensor], lse: GpuTensor, out_id: int,
    want_pt: bool, p_t_ptr: int, doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    k_sparse = indices.shape[-1]
    idx_has_head = 1 if (len(indices.shape) == 3 and indices.shape[1] == H_k) else 0
    num_hm = cdiv(H_q // H_k, 16)
    grid_gs = (T * H_k * num_hm, 1, 1)
    if want_pt:
        drv.memset_async(p_t_ptr, 0, outs[1].nbytes, stream)

    if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
        bkt = nvfp4_bucket(D_k, D_v)
        nrows = T * H_k
        k_fp4, sfk = ctx.get_aux(out_id, "gs_k_fp4"), ctx.get_aux(out_id, "gs_sfk")
        v_fp4, sfv = ctx.get_aux(out_id, "gs_v_fp4"), ctx.get_aux(out_id, "gs_sfv")
        if bkt == "d128":
            launch_flat_quant_nvfp4(ctx, "mt_attn_flat_quant_nvfp4_128", k, k_fp4, sfk, None, None, nrows, D_k, 128, stream)
            launch_flat_quant_nvfp4(ctx, "mt_attn_flat_quant_nvfp4_128", v, v_fp4, sfv, None, None, nrows, D_v, 128, stream)
            k_fp8_ptr, sfk8_ptr, fn_name, smem = 0, 0, "mt_attn_gs_nvfp4_fwd_128", 24448
        elif bkt == "mla192":
            k_fp8, sfk8 = ctx.get_aux(out_id, "gs_k_fp8"), ctx.get_aux(out_id, "gs_sfk8")
            launch_flat_quant_nvfp4(ctx, "mt_attn_flat_quant_nvfp4_192_t64", k, k_fp4, sfk, k_fp8, sfk8, nrows, D_k, 192, stream)
            launch_flat_quant_nvfp4(ctx, "mt_attn_flat_quant_nvfp4_128", v, v_fp4, sfv, None, None, nrows, D_v, 128, stream)
            k_fp8_ptr, sfk8_ptr, fn_name, smem = k_fp8.ptr, sfk8.ptr, "mt_attn_gs_nvfp4_fwd_mla192", 29888
        else:
            launch_flat_quant_nvfp4(ctx, "mt_attn_flat_quant_nvfp4_256", k, k_fp4, sfk, None, None, nrows, D_k, 256, stream)
            launch_flat_quant_nvfp4(ctx, "mt_attn_flat_quant_nvfp4_256", v, v_fp4, sfv, None, None, nrows, D_v, 256, stream)
            k_fp8_ptr, sfk8_ptr, fn_name, smem = 0, 0, "mt_attn_gs_nvfp4_fwd_256", 39424

        fn = ctx.get_csrc_fn(CU_ATTN_GATHER_NVFP4_FWD, fn_name)
        drv.launch(
            fn, grid_gs, (128, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k_fp4.ptr), c_ptr(sfk.ptr),
                c_ptr(k_fp8_ptr), c_ptr(sfk8_ptr),
                c_ptr(v_fp4.ptr), c_ptr(sfv.ptr),
                c_ptr(indices.ptr), c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(outs[0].ptr), c_ptr(lse.ptr), c_ptr(p_t_ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v), c_i32(k_sparse),
                c_i32(idx_has_head), c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, smem_bytes=smem,
        )
    else:
        dk_pad = max(64, cdiv(D_k, 64) * 64)
        dv_pad = max(64, cdiv(D_v, 64) * 64)
        smem = (16 * dk_pad + 32 * dk_pad + 32 * dv_pad) * 2 + 128 + 8192
        fn = ctx.get_csrc_fn(CU_ATTN_GATHER_BF16_FWD, "mt_attn_gs_bf16_fwd")
        drv.launch(
            fn, grid_gs, (128, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr),
                c_ptr(indices.ptr), c_ptr(sink.ptr if sink is not None else 0),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(outs[0].ptr), c_ptr(lse.ptr), c_ptr(p_t_ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v), c_i32(k_sparse),
                c_i32(idx_has_head), c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, smem_bytes=smem,
        )
    if want_pt:
        fn_l1 = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_l1_norm_rows_kernel")
        drv.launch(fn_l1, (T, 1, 1), (128, 1, 1), [c_ptr(p_t_ptr), c_i32(T), c_i32(k_sparse)], stream)


def _unscale_f16_grad(
    ctx: ExecContext, src_f16: GpuTensor, dst_bf16: GpuTensor,
    nrows: int, d_pad: int, d_real: int, stream: ctypes.c_void_p,
    do_scale: GpuTensor | None = None,
) -> None:
    ds_ptr = do_scale.ptr if do_scale is not None else 0
    if d_real == d_pad:
        fn = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_f16_unscale_to_bf16")
        ctx.drv.launch(
            fn, (cdiv(nrows * d_real, 1024), 1, 1), (256, 1, 1),
            [c_ptr(src_f16.ptr), c_ptr(dst_bf16.ptr), c_i64(nrows * d_real), c_f32(1.0 / 16.0), c_ptr(ds_ptr)],
            stream,
        )
    else:
        fn = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_f16_unscale_to_bf16_2d")
        ctx.drv.launch(
            fn, (cdiv(nrows * d_real, 256), 1, 1), (256, 1, 1),
            [c_ptr(src_f16.ptr), c_ptr(dst_bf16.ptr), c_i32(nrows), c_i32(d_pad), c_i32(d_real), c_f32(1.0 / 16.0), c_ptr(ds_ptr)],
            stream,
        )


def launch_gather_bwd(
    ctx: ExecContext, node: Node, mode: str,
    q: GpuTensor, k: GpuTensor, v: GpuTensor, dy: GpuTensor, indices: GpuTensor,
    lse: GpuTensor, delta: GpuTensor,
    dq_out: GpuTensor, dk_out: GpuTensor, dv_out: GpuTensor, fwd_oid: int,
    doc_start_ptr: int, doc_end_ptr: int,
    T: int, H_q: int, H_k: int, D_k: int, D_v: int,
    causal: int, window_size: int, scale: float, softcap: float,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    k_sparse = indices.shape[-1]
    idx_has_head = 1 if (len(indices.shape) == 3 and indices.shape[1] == H_k) else 0
    num_hm = cdiv(H_q // H_k, 16)
    grid_gs = (T * H_k * num_hm, 1, 1)

    if mode in ("nvfp4", "nvfp4_qat", "nvfp4_sp"):
        bkt = nvfp4_bucket(D_k, D_v)
        k_fp4, sfk = ctx.get_aux(fwd_oid, "gs_k_fp4"), ctx.get_aux(fwd_oid, "gs_sfk")
        v_fp4, sfv = ctx.get_aux(fwd_oid, "gs_v_fp4"), ctx.get_aux(fwd_oid, "gs_sfv")
        do_scale = ctx.get_scratch(node.id, "do_scale")
        fn_sc = ctx.get_csrc_fn(CU_ATTN_META, "mt_attn_do_scale_bf16")
        drv.launch(fn_sc, (1, 1, 1), (256, 1, 1), [c_ptr(dy.ptr), c_ptr(do_scale.ptr), c_i64(T * H_q * D_v)], stream)
        dk_f16 = ctx.get_scratch(node.id, "dk_f16")
        dv_f16 = ctx.get_scratch(node.id, "dv_f16")
        drv.memset_async(dk_f16.ptr, 0, dk_f16.nbytes, stream)
        drv.memset_async(dv_f16.ptr, 0, dv_f16.nbytes, stream)

        if bkt == "d128":
            k_fp8_ptr, sfk8_ptr, fn_name, smem, dqk_p, dv_p = 0, 0, "mt_attn_gs_nvfp4_bwd_128", 34944, 128, 128
        elif bkt == "mla192":
            k_fp8_ptr = ctx.get_aux(fwd_oid, "gs_k_fp8").ptr
            sfk8_ptr = ctx.get_aux(fwd_oid, "gs_sfk8").ptr
            fn_name, smem, dqk_p, dv_p = "mt_attn_gs_nvfp4_bwd_mla192", 44736, 192, 128
        else:
            k_fp8_ptr, sfk8_ptr, fn_name, smem, dqk_p, dv_p = 0, 0, "mt_attn_gs_nvfp4_bwd_256", 53824, 256, 256

        fn = ctx.get_csrc_fn(CU_ATTN_GATHER_NVFP4_BWD, fn_name)
        drv.launch(
            fn, grid_gs, (256, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(dy.ptr),
                c_ptr(k_fp4.ptr), c_ptr(sfk.ptr), c_ptr(k_fp8_ptr), c_ptr(sfk8_ptr),
                c_ptr(v_fp4.ptr), c_ptr(sfv.ptr),
                c_ptr(indices.ptr), c_ptr(lse.ptr), c_ptr(delta.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(dq_out.ptr), c_ptr(dk_f16.ptr), c_ptr(dv_f16.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v), c_i32(k_sparse),
                c_i32(idx_has_head), c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
                c_ptr(do_scale.ptr),
            ],
            stream, smem_bytes=smem,
        )
        nrows = T * H_k
        _unscale_f16_grad(ctx, dk_f16, dk_out, nrows, dqk_p, D_k, stream, do_scale)
        _unscale_f16_grad(ctx, dv_f16, dv_out, nrows, dv_p, D_v, stream, do_scale)
    else:
        dk_f32 = ctx.get_scratch(node.id, "dk_f32")
        dv_f32 = ctx.get_scratch(node.id, "dv_f32")
        drv.memset_async(dk_f32.ptr, 0, dk_f32.nbytes, stream)
        drv.memset_async(dv_f32.ptr, 0, dv_f32.nbytes, stream)
        dk_pad = max(64, cdiv(D_k, 64) * 64)
        dv_pad = max(64, cdiv(D_v, 64) * 64)
        smem = (16 * dk_pad + 16 * dv_pad + 32 * dk_pad + 32 * dv_pad) * 2 + 256 + 4096 + 8192
        fn = ctx.get_csrc_fn(CU_ATTN_GATHER_BF16_BWD, "mt_attn_gs_bf16_bwd")
        drv.launch(
            fn, grid_gs, (128, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr), c_ptr(dy.ptr),
                c_ptr(indices.ptr), c_ptr(lse.ptr), c_ptr(delta.ptr),
                c_ptr(doc_start_ptr), c_ptr(doc_end_ptr),
                c_ptr(dq_out.ptr), c_ptr(dk_f32.ptr), c_ptr(dv_f32.ptr),
                c_i32(T), c_i32(H_q), c_i32(H_k), c_i32(D_k), c_i32(D_v), c_i32(k_sparse),
                c_i32(idx_has_head), c_i32(causal), c_i32(window_size), c_f32(scale), c_f32(softcap),
            ],
            stream, smem_bytes=smem,
        )
        ctx.cast_f32_to_bf16(dk_f32, dk_out, stream)
        ctx.cast_f32_to_bf16(dv_f32, dv_out, stream)
