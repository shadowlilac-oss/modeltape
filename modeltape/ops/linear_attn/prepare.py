"""Static prepare hooks (pre-compile cubins, configure opt-in SMEM, pre-allocate CUDA-Graph buffers)."""

from __future__ import annotations

from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext
from modeltape.ops.linear_attn.config import (
    CU_BWD_GRADS,
    CU_BWD_GVA,
    CU_BWD_PREP,
    CU_BWD_SCAN,
    CU_CONV_BWD,
    CU_CONV_FWD,
    CU_FWD_OUT,
    CU_FWD_SCAN,
    CU_RMSNORM,
    CU_SEG_SCAN,
    CU_WY_PREP,
    la_config,
    meta_kw,
)
from modeltape.ops.linear_attn.smem_alloc import (
    alloc_ckpt_pair,
    alloc_compact_pair,
    alloc_shared,
    alloc_T_pair,
    smem_bwd_dhu_scan,
    smem_bwd_dqkg,
    smem_bwd_prep,
    smem_fwd_o,
    smem_state_scan,
    smem_wy_prep,
    upload_static_meta,
)
from modeltape.runtime.tensor import GpuTensor


def _prepare_conv_norm(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op in (OpKind.CONV1D, OpKind.CAUSAL_CONV1D_SILU):
        pos, _ = meta_kw(node, node.inputs)
        x, w = pos[0], pos[1]
        C = x.shape[-1]
        w_is_kc = 1 if (len(w.shape) == 2 and w.shape[1] == C and w.shape[0] != C) else 0
        K = w.shape[0] if w_is_kc else w.shape[-1]
        ctx.get_csrc_fn(CU_CONV_FWD, "mt_causal_conv1d_fwd_k4" if K == 4 else "mt_causal_conv1d_fwd")
        return

    if op in (OpKind.BWD_CONV1D, OpKind.BWD_CAUSAL_CONV1D_SILU):
        n_dy = int(node.attrs["n_out_grads"])
        n_in = int(node.attrs["n_fwd_ins"])
        fwd_ins = node.inputs[n_dy : n_dy + n_in]
        pos, kws = meta_kw(node, fwd_ins)
        x, w = pos[0], pos[1]
        C = x.shape[-1]
        w_is_kc = 1 if (len(w.shape) == 2 and w.shape[1] == C and w.shape[0] != C) else 0
        K = w.shape[0] if w_is_kc else w.shape[-1]
        ctx.get_csrc_fn(CU_CONV_BWD, "mt_causal_conv1d_bwd_k4" if K == 4 else "mt_causal_conv1d_bwd")
        if w.dtype != "f32":
            ctx.alloc_scratch(node.id, "dw_f32", w.shape, "f32")
        b_val = pos[2] if len(pos) > 2 else kws.get("bias")
        if b_val is not None and b_val.dtype != "f32":
            ctx.alloc_scratch(node.id, "db_f32", b_val.shape, "f32")
        return

    if op == OpKind.RMSNORM_GATED:
        x = node.inputs[0]
        rows = numel(x.shape[:-1])
        ctx.get_csrc_fn(CU_RMSNORM, "mt_rmsnorm_gated_fwd")
        if node.recompute_group is None:
            ctx.alloc_aux(node.outputs[0].id, "inv_rms", (rows,), "f32")
        return

    if op == OpKind.BWD_RMSNORM_GATED:
        n_dy = int(node.attrs["n_out_grads"])
        w_val = node.inputs[n_dy + 2]
        fn = ctx.get_csrc_fn(CU_RMSNORM, "mt_rmsnorm_gated_bwd")
        D = w_val.shape[-1]
        if D <= 24576 and D * 4 > 48 * 1024:
            ctx.drv.set_max_dynamic_smem(fn, D * 4)
        if w_val.dtype != "f32":
            ctx.alloc_scratch(node.id, "dw_f32", w_val.shape, "f32")
        return


def _prepare_recurrence_fwd(ctx: ExecContext, node: Node) -> None:
    pos, kws = meta_kw(node, node.inputs)
    cfg = la_config(node, pos, kws)
    mode_l, mode_id = cfg["mode_l"], cfg["mode_id"]
    dk_max, bv = cfg["dk_max"], cfg["bv"]
    T_total, H_k, H_v, D_k, D_v = cfg["T_total"], cfg["H_k"], cfg["H_v"], cfg["D_k"], cfg["D_v"]
    n_docs, max_chunks = cfg["n_docs"], cfg["max_chunks"]
    compact_io, ckpt_mxfp8, prec = cfg["compact_io"], cfg["ckpt_mxfp8"], cfg["prec"]
    need_bwd = node.recompute_group is None
    out_id = node.outputs[0].id

    if cfg["has_cu"]:
        ctx.get_csrc_fn(CU_SEG_SCAN, "mt_build_chunk_meta_kernel")
    if mode_id != 2:
        fn = ctx.get_csrc_fn(CU_WY_PREP, f"{mode_l}_wy_prep_dk{dk_max}")
        ctx.drv.set_max_dynamic_smem(fn, smem_wy_prep(mode_id, dk_max))
    fn = ctx.get_csrc_fn(CU_FWD_SCAN, f"{mode_l}_scan_dk{dk_max}_bv{bv}")
    ctx.drv.set_max_dynamic_smem(fn, smem_state_scan(mode_id, dk_max, bv))
    fn = ctx.get_csrc_fn(CU_FWD_OUT, f"{mode_l}_fwd_o_dk{dk_max}")
    ctx.drv.set_max_dynamic_smem(fn, smem_fwd_o(mode_id, dk_max, prec))
    if cfg["use_par_scan"]:
        if mode_id == 0:
            fn = ctx.get_csrc_fn(CU_SEG_SCAN, f"gdn_seg_M_dk{dk_max}")
            ctx.drv.set_max_dynamic_smem(fn, smem_state_scan(0, dk_max, 32))
        else:
            ctx.get_csrc_fn(CU_SEG_SCAN, "ssd_seg_gtot_kernel")
        fn = ctx.get_csrc_fn(CU_SEG_SCAN, "linear_seg_combine_kernel")
        ctx.drv.set_max_dynamic_smem(fn, 2 * D_k * 32 * 4)

    def alloc_buf(tag: str, shape: tuple[int, ...], dtype: str) -> GpuTensor:
        if need_bwd:
            return ctx.alloc_aux(out_id, tag, shape, dtype)
        return alloc_shared(ctx, -2, f"laf_{tag}", shape, dtype)

    cu_t = alloc_buf("cu_i64", (n_docs + 1,), "i64")
    dco_t = alloc_buf("doc_chunk_off", (n_docs + 1,), "i32")
    cs_t = alloc_buf("chunk_starts", (max_chunks,), "i64")
    cl_t = alloc_buf("chunk_lens", (max_chunks,), "i32")

    seg_cu_t = seg_co_t = doc_so_t = None
    if cfg["use_par_scan"]:
        max_segs = cfg["max_segs"]
        seg_cu_t = alloc_buf("seg_cu", (max_segs + 1,), "i64")
        seg_co_t = alloc_buf("seg_chunk_off", (max_segs,), "i32")
        doc_so_t = alloc_buf("doc_seg_off", (n_docs + 1,), "i32")
        if mode_id == 0:
            alloc_buf("M_seg", (max_segs, H_v, D_k, D_k), "f32")
        else:
            alloc_buf("seg_g_tot", (max_segs, H_v), "f32")
        alloc_shared(ctx, -2, "la_seg_BD", (max_segs, H_v, D_k, D_v), "f32")
        alloc_shared(ctx, -2, "la_seg_Sin", (max_segs, H_v, D_k, D_v), "f32")

    if not cfg["has_cu"]:
        upload_static_meta(
            cu_t, dco_t, cs_t, cl_t, cfg["B"], cfg["T"],
            seg_cu_t, seg_co_t, doc_so_t, cfg["p_target"], cfg["min_ch_per_seg"],
        )

    if cfg["use_l2"]:
        alloc_buf("k_rstd", (T_total, H_k), "f32")
        alloc_buf("q_rstd", (T_total, H_k), "f32")

    if mode_id != 2:
        alloc_compact_pair(alloc_buf, (T_total, H_v), D_k, compact_io, "w")
        alloc_compact_pair(alloc_buf, (T_total, H_v), D_v, compact_io, "u")
        alloc_compact_pair(alloc_buf, (T_total, H_v), D_v, compact_io, "v_new")
        if need_bwd:
            alloc_T_pair(alloc_buf, max_chunks, H_v, compact_io)
        if mode_id == 1:
            alloc_compact_pair(alloc_buf, (T_total, H_v), D_k, compact_io, "k_dec")
            alloc_buf("g_last", (max_chunks, H_v, D_k), "f32")

    alloc_ckpt_pair(alloc_buf, max_chunks, H_v, D_k, D_v, ckpt_mxfp8, "h_ckpt")


def _prepare_recurrence_bwd(ctx: ExecContext, node: Node) -> None:
    n_dy = int(node.attrs["n_out_grads"])
    n_in = int(node.attrs["n_fwd_ins"])
    fwd_ins = node.inputs[n_dy : n_dy + n_in]
    pos, kws = meta_kw(node, fwd_ins)
    cfg = la_config(node, pos, kws)
    mode_l, mode_id = cfg["mode_l"], cfg["mode_id"]
    dk_max, bv = cfg["dk_max"], cfg["bv"]
    T_total, H_k, H_v, D_k, D_v = cfg["T_total"], cfg["H_k"], cfg["H_v"], cfg["D_k"], cfg["D_v"]
    max_chunks = cfg["max_chunks"]
    compact_io, ckpt_mxfp8, prec = cfg["compact_io"], cfg["ckpt_mxfp8"], cfg["prec"]
    b3_fp8_tc = 1 if (compact_io and ckpt_mxfp8 == 1 and dk_max <= 128) else 0

    fn = ctx.get_csrc_fn(CU_BWD_PREP, f"{mode_l}_bwd_prep_dk{dk_max}")
    ctx.drv.set_max_dynamic_smem(fn, smem_bwd_prep(mode_id, dk_max, prec))
    fn = ctx.get_csrc_fn(CU_BWD_SCAN, f"{mode_l}_bwd_dhu_dk{dk_max}_bv{bv}")
    ctx.drv.set_max_dynamic_smem(fn, smem_bwd_dhu_scan(mode_id, dk_max, bv))
    fn = ctx.get_csrc_fn(CU_BWD_GRADS, f"{mode_l}_bwd_dqkg_dk{dk_max}{'_fp8' if b3_fp8_tc else ''}")
    ctx.drv.set_max_dynamic_smem(fn, smem_bwd_dqkg(mode_id, dk_max, b3_fp8_tc))
    if H_v > H_k:
        ctx.get_csrc_fn(CU_BWD_GVA, "linear_gva_l2norm_bwd_kernel")
    if cfg["use_par_scan"]:
        fn = ctx.get_csrc_fn(CU_SEG_SCAN, "linear_seg_combine_kernel")
        ctx.drv.set_max_dynamic_smem(fn, 2 * D_k * 32 * 4)

    def alloc_bwd(tag: str, shape: tuple[int, ...], dtype: str) -> GpuTensor:
        return alloc_shared(ctx, -1, f"lab_{tag}", shape, dtype)

    alloc_compact_pair(alloc_bwd, (T_total, H_v), D_v, compact_io, "dvi")
    if mode_id == 1:
        alloc_compact_pair(alloc_bwd, (T_total, H_v), D_k, compact_io, "q_g")
    if mode_id != 2:
        alloc_compact_pair(alloc_bwd, (T_total, H_v), D_v, compact_io, "dvn")
    elif cfg["has_beta"]:
        alloc_bwd("dvn_ssd_bf", (T_total, H_v, D_v), "bf16")
    alloc_ckpt_pair(alloc_bwd, max_chunks, H_v, D_k, D_v, ckpt_mxfp8, "dh_ckpt")

    if H_v > H_k:
        alloc_bwd("dq_hv", (T_total, H_v, D_k), "bf16")
        alloc_bwd("dk_hv", (T_total, H_v, D_k), "bf16")

    if cfg["use_par_scan"]:
        max_segs = cfg["max_segs"]
        alloc_bwd("seg_D", (max_segs, H_v, D_k, D_v), "f32")
        alloc_bwd("seg_dSin", (max_segs, H_v, D_k, D_v), "f32")

    if cfg["has_A_log"] and kws["A_log"].dtype != "f32":
        alloc_bwd("dA_f32", kws["A_log"].shape, "f32")
    if cfg["has_dt_bias"] and kws["dt_bias"].dtype != "f32":
        alloc_bwd("ddt_f32", kws["dt_bias"].shape, "f32")


def prepare_linear_attn(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op in (
        OpKind.CONV1D,
        OpKind.CAUSAL_CONV1D_SILU,
        OpKind.BWD_CONV1D,
        OpKind.BWD_CAUSAL_CONV1D_SILU,
        OpKind.RMSNORM_GATED,
        OpKind.BWD_RMSNORM_GATED,
    ):
        _prepare_conv_norm(ctx, node)
    elif op in (OpKind.GDN, OpKind.KDA, OpKind.SSD):
        _prepare_recurrence_fwd(ctx, node)
    elif op in (OpKind.BWD_GDN, OpKind.BWD_KDA, OpKind.BWD_SSD):
        _prepare_recurrence_bwd(ctx, node)
