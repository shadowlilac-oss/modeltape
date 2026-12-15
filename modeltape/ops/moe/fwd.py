"""SM121A (Blackwell GB10) Grouped Persistent NVFP4 & 4:8-Sparse MoE Forward Launcher."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv, extract_kw_tensors
from modeltape.ops.gemm import (
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    encode_tma_2d_u8,
    launch_gemm_bf16_hmma,
)
from modeltape.ops.moe.weights import (
    MoeWeightsFP4,
    _choose_redg_swz_n,
    _moe_dims,
    _normalize_precision,
    _parse_aux_mode,
    _parse_routing_mode,
    _smem_bytes_std,
    c_u32,
    quantize_moe_weights_into,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def _launch_moe_aux_loss(
    ctx: ExecContext,
    oid: int,
    aux_mode: str,
    has_seq: bool,
    cu_seqlens: GpuTensor | None,
    topk_idx: GpuTensor,
    probs: GpuTensor,
    expert_counts: GpuTensor,
    lb_out: GpuTensor,
    T: int,
    E: int,
    K: int,
    TK: int,
    routing_mode: int,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    if has_seq and cu_seqlens is not None:
        max_docs = cu_seqlens.numel - 1
        doc_len = ctx.get_aux(oid, "aux_doc_len")
        tok_doc = ctx.get_aux(oid, "aux_tok_doc")
        doc_f = ctx.get_aux(oid, "aux_doc_f")
        drv.memset_async(doc_f.ptr, 0, doc_f.nbytes, stream)
        fn_si = ctx.get_csrc_fn("moe/routing/aux_loss.cu", "mt_moe_aux_seq_init")
        drv.launch(
            fn_si, (1, 1, 1), (256, 1, 1),
            [c_ptr(cu_seqlens.ptr), c_ptr(doc_len.ptr), c_ptr(tok_doc.ptr), c_i32(T), c_i32(max_docs)],
            stream,
        )
        fn_sa = ctx.get_csrc_fn("moe/routing/aux_loss.cu", "mt_moe_aux_seq_accum")
        drv.launch(
            fn_sa, (cdiv(TK, 256), 1, 1), (256, 1, 1),
            [c_ptr(topk_idx.ptr), c_ptr(tok_doc.ptr), c_ptr(doc_f.ptr), c_i32(TK), c_i32(K), c_i32(E)],
            stream,
        )
        fn_ss = ctx.get_csrc_fn("moe/routing/aux_loss.cu", "mt_moe_aux_seq_scale")
        drv.launch(
            fn_ss, (cdiv(max_docs * E, 256), 1, 1), (256, 1, 1),
            [c_ptr(doc_f.ptr), c_ptr(doc_len.ptr), c_i32(max_docs), c_i32(E), c_i32(K)],
            stream,
        )
        fn_lb = ctx.get_csrc_fn("moe/routing/aux_loss.cu", "mt_moe_aux_lb_reduce")
        drv.launch(
            fn_lb, (cdiv(T, 8), 1, 1), (256, 1, 1),
            [
                c_ptr(probs.ptr), c_ptr(doc_f.ptr), c_ptr(tok_doc.ptr), c_ptr(doc_len.ptr),
                c_ptr(lb_out.ptr), c_i32(T), c_i32(E), c_i32(max_docs), c_i32(routing_mode), c_i32(1),
            ],
            stream,
        )
        return

    aux_f_e = ctx.get_aux(oid, "aux_f_e")
    fn_fe = ctx.get_csrc_fn("moe/routing/aux_loss.cu", "mt_moe_aux_make_f_e")
    drv.launch(
        fn_fe, (cdiv(E, 256), 1, 1), (256, 1, 1),
        [c_ptr(expert_counts.ptr), c_ptr(aux_f_e.ptr), c_i32(E), c_i32(TK)],
        stream,
    )
    if aux_mode == "global":
        ctx.transport.all_reduce(aux_f_e.ptr, aux_f_e.ptr, E, "f32", stream, op="avg")
    fn_lb = ctx.get_csrc_fn("moe/routing/aux_loss.cu", "mt_moe_aux_lb_reduce")
    drv.launch(
        fn_lb, (cdiv(T, 8), 1, 1), (256, 1, 1),
        [
            c_ptr(probs.ptr), c_ptr(aux_f_e.ptr), c_ptr(0), c_ptr(0),
            c_ptr(lb_out.ptr), c_i32(T), c_i32(E), c_i32(0), c_i32(routing_mode), c_i32(0),
        ],
        stream,
    )


def launch_moe_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    pos_ins, kw_ins = extract_kw_tensors(node, ins)
    x, w_router, w_gate, w_up, w_down = pos_ins[0], pos_ins[1], pos_ins[2], pos_ins[3], pos_ins[4]
    bias = kw_ins.get("bias")
    replay_idx = kw_ins.get("replay_idx")
    cu_seqlens = kw_ins.get("cu_seqlens")

    T, D = x.shape
    E = w_router.shape[0]
    H_e = w_gate.shape[1]
    K = int(node.attrs.get("top_k", 2))
    norm_topk = 1 if bool(node.attrs.get("norm_topk", True)) else 0
    is_gelu = 1 if str(node.attrs.get("act", "swiglu")).lower() == "geglu" else 0
    routing_mode = _parse_routing_mode(node.attrs)
    route_scale = float(node.attrs.get("route_scale", 1.0))
    return_aux = bool(node.attrs.get("return_aux", False)) or (len(outs) >= 3)
    aux_mode = _parse_aux_mode(node.attrs)
    has_seq = return_aux and (aux_mode == "seq") and (cu_seqlens is not None) and (cu_seqlens.numel >= 2)
    precision = _normalize_precision(node.attrs.get("precision", "nvfp4_dense"))
    prequant: MoeWeightsFP4 | None = node.attrs.get("prequant_weights", None)

    d = _moe_dims(T, D, H_e, E, K, precision)
    H_pad, I_pad, N1_pad = d["H_pad"], d["I_pad"], d["N1_pad"]
    max_m_tiles, TK = d["max_m_tiles"], d["TK"]
    x_sp, a_sp = bool(d["x_sp"]), bool(d["a_sp"])

    oid = node.outputs[0].id
    need_grad = (oid, "h_fp8") in ctx.aux

    topk_idx = ctx.get_aux(oid, "topk_idx")
    topk_w = ctx.get_aux(oid, "topk_w")
    probs = ctx.get_aux(oid, "probs")
    scales = prequant.scales if prequant is not None else ctx.get_aux(oid, "scales")
    expert_counts = ctx.get_aux(oid, "expert_counts")
    plan_meta = ctx.get_aux(oid, "plan_meta")
    sorted_tok = ctx.get_aux(oid, "sorted_tok")
    sorted_slot = ctx.get_aux(oid, "sorted_slot")
    sorted_scores = ctx.get_aux(oid, "sorted_scores")
    ord_expert = ctx.get_aux(oid, "ord_expert")
    ord_tile_start = ctx.get_aux(oid, "ord_tile_start")
    ord_ntiles = ctx.get_aux(oid, "ord_ntiles")
    ord_k256_start = ctx.get_aux(oid, "ord_k256_start")
    ord_nk256 = ctx.get_aux(oid, "ord_nk256")
    tile_expert = ctx.get_aux(oid, "tile_expert")
    tile_tok_start = ctx.get_aux(oid, "tile_tok_start")
    tile_valid = ctx.get_aux(oid, "tile_valid")
    tile_k256_idx = ctx.get_aux(oid, "tile_k256_idx")
    tile_k256_half = ctx.get_aux(oid, "tile_k256_half")
    tile_is_last_odd = ctx.get_aux(oid, "tile_is_last_odd")
    k256_expert = ctx.get_aux(oid, "k256_expert")
    k256_tok_start = ctx.get_aux(oid, "k256_tok_start")
    k256_valid = ctx.get_aux(oid, "k256_valid")

    router_logits = ctx.get_scratch(node.id, "router_logits")
    expert_cursor = ctx.get_scratch(node.id, "expert_cursor")
    expert_offsets = ctx.get_scratch(node.id, "expert_offsets")
    x_fp4 = ctx.get_scratch(node.id, "x_fp4")
    x_sfa = ctx.get_scratch(node.id, "x_sfa")
    x_e = ctx.get_scratch(node.id, "x_e")
    a_fp4 = ctx.get_scratch(node.id, "a_fp4")
    a_sfa = ctx.get_scratch(node.id, "a_sfa")
    a_e = ctx.get_scratch(node.id, "a_e")

    if prequant is not None:
        w1_row_fp4, w1_row_sfb = prequant.w1_row_fp4, prequant.w1_row_sfb
        w2_row_fp4, w2_row_sfb = prequant.w2_row_fp4, prequant.w2_row_sfb
    else:
        w1_row_fp4 = ctx.get_scratch(node.id, "w1_row_fp4")
        w1_row_sfb = ctx.get_scratch(node.id, "w1_row_sfb")
        w2_row_fp4 = ctx.get_scratch(node.id, "w2_row_fp4")
        w2_row_sfb = ctx.get_scratch(node.id, "w2_row_sfb")
        w1_col_fp4 = ctx.get_aux(oid, "w1_col_fp4") if need_grad else None
        w1_col_sfb = ctx.get_aux(oid, "w1_col_sfb") if need_grad else None
        w2_col_fp4 = ctx.get_aux(oid, "w2_col_fp4") if need_grad else None
        w2_col_sfb = ctx.get_aux(oid, "w2_col_sfb") if need_grad else None
        quantize_moe_weights_into(
            ctx, w_gate, w_up, w_down, scales,
            w1_row_fp4, w1_row_sfb, w2_row_fp4, w2_row_sfb,
            w1_col_fp4, w1_col_sfb, w2_col_fp4, w2_col_sfb,
            E, D, H_e, H_pad, I_pad, N1_pad, precision, need_grad, stream,
        )

    # 1. Router GEMM (BF16 HMMA.16816.F32) + Warp Top-K
    launch_gemm_bf16_hmma(ctx, x.ptr, w_router.ptr, router_logits.ptr, T, E, D, 0, stream)
    lse_ptr = 0
    rz_ptr = 0
    if return_aux:
        drv.memset_async(outs[1].ptr, 0, outs[1].nbytes, stream)
        drv.memset_async(outs[2].ptr, 0, outs[2].nbytes, stream)
        lse_ptr = ctx.get_aux(oid, "router_lse").ptr
        rz_ptr = outs[2].ptr
    fn_rt = ctx.get_csrc_fn("moe/routing/router.cu", "mt_moe_router_topk_fwd")
    drv.launch(
        fn_rt, (cdiv(T, 8), 1, 1), (256, 1, 1),
        [
            c_ptr(router_logits.ptr),
            c_ptr(bias.ptr if bias is not None else 0),
            c_ptr(replay_idx.ptr if replay_idx is not None else 0),
            c_ptr(topk_idx.ptr), c_ptr(topk_w.ptr), c_ptr(probs.ptr),
            c_ptr(lse_ptr), c_ptr(rz_ptr),
            c_i32(T), c_i32(E), c_i32(K), c_i32(norm_topk), c_i32(routing_mode),
            c_f32(route_scale), c_i32(1 if return_aux else 0),
        ],
        stream,
    )

    # 2. Zero-sync GPU routing plan (count -> optional aux lb_loss -> longest-first meta -> scatter)
    drv.memset_async(expert_counts.ptr, 0, expert_counts.nbytes, stream)
    drv.memset_async(expert_cursor.ptr, 0, expert_cursor.nbytes, stream)
    fn_cnt = ctx.get_csrc_fn("moe/routing/plan_scatter.cu", "mt_moe_count_experts")
    drv.launch(fn_cnt, (cdiv(TK, 256), 1, 1), (256, 1, 1), [c_ptr(topk_idx.ptr), c_ptr(expert_counts.ptr), c_i32(TK)], stream)

    if return_aux:
        _launch_moe_aux_loss(
            ctx, oid, aux_mode, has_seq, cu_seqlens, topk_idx, probs, expert_counts,
            outs[1], T, E, K, TK, routing_mode, stream,
        )

    fn_meta = ctx.get_csrc_fn("moe/routing/plan_scatter.cu", "mt_moe_build_plan_meta")
    drv.launch(
        fn_meta, (1, 1, 1), (256, 1, 1),
        [
            c_ptr(expert_counts.ptr), c_ptr(expert_offsets.ptr),
            c_ptr(ord_expert.ptr), c_ptr(ord_tile_start.ptr), c_ptr(ord_ntiles.ptr),
            c_ptr(ord_k256_start.ptr), c_ptr(ord_nk256.ptr),
            c_ptr(tile_expert.ptr), c_ptr(tile_tok_start.ptr), c_ptr(tile_valid.ptr),
            c_ptr(tile_k256_idx.ptr), c_ptr(tile_k256_half.ptr), c_ptr(tile_is_last_odd.ptr),
            c_ptr(k256_expert.ptr), c_ptr(k256_tok_start.ptr), c_ptr(k256_valid.ptr),
            c_ptr(plan_meta.ptr), c_i32(E),
        ],
        stream,
    )

    fn_sc = ctx.get_csrc_fn("moe/routing/plan_scatter.cu", "mt_moe_scatter_sorted")
    drv.launch(
        fn_sc, (cdiv(TK, 256), 1, 1), (256, 1, 1),
        [
            c_ptr(topk_idx.ptr), c_ptr(topk_w.ptr), c_ptr(expert_offsets.ptr), c_ptr(expert_cursor.ptr),
            c_ptr(sorted_tok.ptr), c_ptr(sorted_slot.ptr), c_ptr(sorted_scores.ptr),
            c_i32(TK), c_i32(K),
        ],
        stream,
    )

    # 3. On-GPU X amax/scales + Coalesced Flat Quant X -> L2-resident NVFP4 / 4:8-Sparse
    fn_sx = ctx.get_csrc_fn("moe/quant/quant_flat.cu", "mt_moe_compute_scales_x")
    drv.launch(fn_sx, (1, 1, 1), (256, 1, 1), [c_ptr(x.ptr), c_ptr(scales.ptr), c_i64(T * D)], stream)

    fn_fq = ctx.get_csrc_fn("moe/quant/quant_flat.cu", "mt_moe_flat_quant_sp48" if x_sp else "mt_moe_flat_quant_dense")
    total16 = T * (H_pad // 16)
    drv.launch(
        fn_fq, (cdiv(total16, 256), 1, 1), (256, 1, 1),
        [
            c_ptr(x.ptr), c_ptr(x_fp4.ptr), c_ptr(x_sfa.ptr), c_ptr(x_e.ptr),
            c_ptr(scales.ptr), c_i32(8),  # inv_sX
            c_i32(T), c_i32(D), c_i32(H_pad), c_i32(0), c_u32(0),
        ],
        stream,
    )

    # 4. Up-Proj (OMMA.SF + 4-warp X gather + TMA W1 + CLC + SwiGLU/GeGLU + MXFP8 H + A)
    h_fp8_ptr = ctx.get_aux(oid, "h_fp8").ptr if need_grad else 0
    h_sf_ptr = ctx.get_aux(oid, "h_sf").ptr if need_grad else 0
    tmap_w1 = encode_tma_2d_u8(
        drv, w1_row_fp4.ptr, E * N1_pad, H_pad // 2,
        128 if x_sp else 64, 128,
        CU_TENSOR_MAP_SWIZZLE_128B if x_sp else CU_TENSOR_MAP_SWIZZLE_64B,
    )
    fn_up_name = "mt_moe_up_s_s" if x_sp else ("mt_moe_up_d_s" if a_sp else "mt_moe_up_d_d")
    fn_up = ctx.get_csrc_fn("moe/kernels/up_glu.cu", fn_up_name)
    drv.launch(
        fn_up, (max_m_tiles * (N1_pad // 128), 1, 1), (384, 1, 1),
        [
            c_ptr(x_fp4.ptr), c_ptr(x_sfa.ptr), c_ptr(x_e.ptr),
            tmap_w1, c_ptr(w1_row_sfb.ptr),
            c_ptr(sorted_tok.ptr), c_ptr(tile_expert.ptr), c_ptr(tile_tok_start.ptr), c_ptr(tile_valid.ptr),
            c_ptr(plan_meta.ptr),
            c_ptr(h_fp8_ptr), c_ptr(h_sf_ptr),
            c_ptr(a_fp4.ptr), c_ptr(a_sfa.ptr), c_ptr(a_e.ptr),
            c_ptr(scales.ptr), c_i32(H_pad), c_i32(N1_pad), c_i32(is_gelu), c_i32(1 if need_grad else 0),
        ],
        stream,
        smem_bytes=_smem_bytes_std(x_sp),
    )

    # 5. Down-Proj (OMMA.SF + 2D L2-blocked TMA + CLC + 128-bit REDG.E.ADD.BF16x8 into outs[0])
    drv.memset_async(outs[0].ptr, 0, outs[0].nbytes, stream)
    tmap_a = encode_tma_2d_u8(
        drv, a_fp4.ptr, max_m_tiles * 128, I_pad // (4 if a_sp else 2),
        64, 128, CU_TENSOR_MAP_SWIZZLE_64B,
    )
    tmap_w2 = encode_tma_2d_u8(
        drv, w2_row_fp4.ptr, E * H_pad, I_pad // 2,
        128 if a_sp else 64, 128,
        CU_TENSOR_MAP_SWIZZLE_128B if a_sp else CU_TENSOR_MAP_SWIZZLE_64B,
    )
    fn_down = ctx.get_csrc_fn("moe/kernels/down_dx.cu", "mt_moe_down_dx_s" if a_sp else "mt_moe_down_dx_d")
    swz_n = _choose_redg_swz_n(T, H_pad)
    drv.launch(
        fn_down, (max_m_tiles * (H_pad // 128), 1, 1), (384, 1, 1),
        [
            tmap_a, tmap_w2,
            c_ptr(a_sfa.ptr), c_ptr(w2_row_sfb.ptr), c_ptr(a_e.ptr),
            c_ptr(sorted_tok.ptr), c_ptr(sorted_scores.ptr),
            c_ptr(tile_expert.ptr), c_ptr(tile_tok_start.ptr), c_ptr(tile_valid.ptr),
            c_ptr(plan_meta.ptr),
            c_ptr(outs[0].ptr), c_ptr(scales.ptr), c_i32(12),  # down_outer = sA * sW2
            c_i32(D), c_i32(H_pad), c_i32(I_pad), c_i32(swz_n), c_i32(1),
        ],
        stream,
        smem_bytes=_smem_bytes_std(a_sp),
    )
