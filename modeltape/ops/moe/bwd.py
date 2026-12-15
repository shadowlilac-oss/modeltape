"""SM121A (Blackwell GB10) Grouped Persistent NVFP4 & 4:8-Sparse MoE Backward Launcher."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts, extract_kw_tensors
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
    _smem_bytes_bwd_dh,
    _smem_bytes_std,
    c_u32,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def _launch_moe_wgrads(
    ctx: ExecContext,
    node_id: int,
    oid: int,
    x: GpuTensor,
    dO: GpuTensor,
    grad_wg: GpuTensor,
    grad_wu: GpuTensor,
    grad_wd: GpuTensor,
    fwd_scales: GpuTensor,
    bwd_scales: GpuTensor,
    E: int,
    D: int,
    H_e: int,
    H_pad: int,
    I_pad: int,
    N1_pad: int,
    max_m_tiles: int,
    max_k256: int,
    dh_sp: bool,
    a_col_sp: bool,
    sr_seed: int,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    plan_meta = ctx.get_aux(oid, "plan_meta")
    sorted_tok = ctx.get_aux(oid, "sorted_tok")
    ord_expert = ctx.get_aux(oid, "ord_expert")
    ord_tile_start = ctx.get_aux(oid, "ord_tile_start")
    ord_ntiles = ctx.get_aux(oid, "ord_ntiles")
    ord_k256_start = ctx.get_aux(oid, "ord_k256_start")
    ord_nk256 = ctx.get_aux(oid, "ord_nk256")
    tile_tok_start = ctx.get_aux(oid, "tile_tok_start")
    tile_valid = ctx.get_aux(oid, "tile_valid")
    k256_tok_start = ctx.get_aux(oid, "k256_tok_start")
    k256_valid = ctx.get_aux(oid, "k256_valid")

    dh_col_fp4 = ctx.get_scratch(node_id, "dh_col_fp4")
    dh_col_sfa = ctx.get_scratch(node_id, "dh_col_sfa")
    dh_col_e = ctx.get_scratch(node_id, "dh_col_e")
    ap_col_fp4 = ctx.get_scratch(node_id, "ap_col_fp4")
    ap_col_sfa = ctx.get_scratch(node_id, "ap_col_sfa")
    ap_col_e = ctx.get_scratch(node_id, "ap_col_e")
    x_col_fp4 = ctx.get_scratch(node_id, "x_col_fp4")
    x_col_sfb = ctx.get_scratch(node_id, "x_col_sfb")
    do_col_fp4 = ctx.get_scratch(node_id, "do_col_fp4")
    do_col_sfb = ctx.get_scratch(node_id, "do_col_sfb")

    slabs_w1 = max_k256 if dh_sp else max_m_tiles
    slabs_w2 = max_k256 if a_col_sp else max_m_tiles

    # Gather-Col Quantize X_col (for dW1) & dO_col (for dW2, with SR)
    fn_gx = ctx.get_csrc_fn("moe/quant/quant_dual.cu", "mt_moe_gather_col_256" if dh_sp else "mt_moe_gather_col_128")
    drv.launch(
        fn_gx, (slabs_w1, H_pad // 64, 1), (256, 1, 1),
        [
            c_ptr(x.ptr), c_ptr(sorted_tok.ptr),
            c_ptr((k256_tok_start if dh_sp else tile_tok_start).ptr),
            c_ptr((k256_valid if dh_sp else tile_valid).ptr),
            c_ptr(plan_meta.ptr), c_ptr(x_col_fp4.ptr), c_ptr(x_col_sfb.ptr),
            c_ptr(fwd_scales.ptr), c_i32(8),  # inv_sX
            c_i32(D), c_i32(H_pad), c_i32(0), c_u32(0),
        ],
        stream,
    )

    fn_gdo = ctx.get_csrc_fn("moe/quant/quant_dual.cu", "mt_moe_gather_col_256" if a_col_sp else "mt_moe_gather_col_128")
    drv.launch(
        fn_gdo, (slabs_w2, H_pad // 64, 1), (256, 1, 1),
        [
            c_ptr(dO.ptr), c_ptr(sorted_tok.ptr),
            c_ptr((k256_tok_start if a_col_sp else tile_tok_start).ptr),
            c_ptr((k256_valid if a_col_sp else tile_valid).ptr),
            c_ptr(plan_meta.ptr), c_ptr(do_col_fp4.ptr), c_ptr(do_col_sfb.ptr),
            c_ptr(bwd_scales.ptr), c_i32(1),  # inv_sDO
            c_i32(D), c_i32(H_pad), c_i32(1), c_u32(sr_seed ^ 0x2468ACE0),
        ],
        stream,
    )

    # Wgrad-dW2 (A'_col @ dO_col^T -> transposed dW_down, zero memset)
    tmap_apc = encode_tma_2d_u8(drv, ap_col_fp4.ptr, slabs_w2 * I_pad, 64, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B)
    tmap_doc = encode_tma_2d_u8(
        drv, do_col_fp4.ptr, slabs_w2 * H_pad, 128 if a_col_sp else 64,
        128 if a_col_sp else 64, 128,
        CU_TENSOR_MAP_SWIZZLE_128B if a_col_sp else CU_TENSOR_MAP_SWIZZLE_64B,
    )
    fn_dw2 = ctx.get_csrc_fn("moe/kernels/wgrad.cu", "mt_moe_wgrad_s_w2" if a_col_sp else "mt_moe_wgrad_d_w2")
    drv.launch(
        fn_dw2, (E * (I_pad // 128) * (H_pad // 128), 1, 1), (384, 1, 1),
        [
            tmap_apc, tmap_doc,
            c_ptr(ap_col_sfa.ptr), c_ptr(do_col_sfb.ptr), c_ptr(ap_col_e.ptr),
            c_ptr(ord_expert.ptr),
            c_ptr((ord_k256_start if a_col_sp else ord_tile_start).ptr),
            c_ptr((ord_nk256 if a_col_sp else ord_ntiles).ptr),
            c_ptr(grad_wd.ptr), c_ptr(0),
            c_ptr(bwd_scales.ptr), c_i32(8),  # dw2_outer = sAp * sDO
            c_i32(E), c_i32(I_pad), c_i32(H_pad), c_i32(H_e), c_i32(D),
        ],
        stream,
        smem_bytes=_smem_bytes_std(a_col_sp),
    )

    # Wgrad-dW1 (dH_col @ X_col^T -> fused split-write dW_gate & dW_up, zero memset)
    tmap_dhc = encode_tma_2d_u8(drv, dh_col_fp4.ptr, slabs_w1 * N1_pad, 64, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B)
    tmap_xc = encode_tma_2d_u8(
        drv, x_col_fp4.ptr, slabs_w1 * H_pad, 128 if dh_sp else 64,
        128 if dh_sp else 64, 128,
        CU_TENSOR_MAP_SWIZZLE_128B if dh_sp else CU_TENSOR_MAP_SWIZZLE_64B,
    )
    fn_dw1 = ctx.get_csrc_fn("moe/kernels/wgrad.cu", "mt_moe_wgrad_s_w1" if dh_sp else "mt_moe_wgrad_d_w1")
    drv.launch(
        fn_dw1, (E * (N1_pad // 128) * (H_pad // 128), 1, 1), (384, 1, 1),
        [
            tmap_dhc, tmap_xc,
            c_ptr(dh_col_sfa.ptr), c_ptr(x_col_sfb.ptr), c_ptr(dh_col_e.ptr),
            c_ptr(ord_expert.ptr),
            c_ptr((ord_k256_start if dh_sp else ord_tile_start).ptr),
            c_ptr((ord_nk256 if dh_sp else ord_ntiles).ptr),
            c_ptr(grad_wg.ptr), c_ptr(grad_wu.ptr),
            c_ptr(bwd_scales.ptr), c_i32(9),  # dw1_outer = sDH * sX
            c_i32(E), c_i32(N1_pad), c_i32(H_pad), c_i32(H_e), c_i32(D),
        ],
        stream,
        smem_bytes=_smem_bytes_std(dh_sp),
    )


def _launch_moe_router_bwd(
    ctx: ExecContext,
    node_id: int,
    oid: int,
    x: GpuTensor,
    w_router: GpuTensor,
    bias: GpuTensor | None,
    cu_seqlens: GpuTensor | None,
    d_lb: GpuTensor | None,
    d_rz: GpuTensor | None,
    grad_x: GpuTensor,
    grad_wr: GpuTensor | None,
    has_dx_grad: bool,
    T: int,
    D: int,
    E: int,
    K: int,
    norm_topk: int,
    routing_mode: int,
    route_scale: float,
    bias_gamma: float,
    return_aux: bool,
    aux_mode: str,
    has_seq: bool,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    topk_idx = ctx.get_aux(oid, "topk_idx")
    topk_w = ctx.get_aux(oid, "topk_w")
    probs = ctx.get_aux(oid, "probs")
    dS_f32 = ctx.get_scratch(node_id, "dS_f32")
    d_logits = ctx.get_scratch(node_id, "d_logits")
    dx_router = ctx.get_scratch(node_id, "dx_router")

    lse_ptr = ctx.get_aux(oid, "router_lse").ptr if (return_aux and (oid, "router_lse") in ctx.aux) else 0
    f_table_ptr = 0
    tok_doc_ptr = 0
    doc_len_ptr = 0
    max_docs = 0
    if return_aux:
        if has_seq and cu_seqlens is not None and (oid, "aux_doc_f") in ctx.aux:
            max_docs = cu_seqlens.numel - 1
            f_table_ptr = ctx.get_aux(oid, "aux_doc_f").ptr
            tok_doc_ptr = ctx.get_aux(oid, "aux_tok_doc").ptr
            doc_len_ptr = ctx.get_aux(oid, "aux_doc_len").ptr
        elif (oid, "aux_f_e") in ctx.aux:
            f_table_ptr = ctx.get_aux(oid, "aux_f_e").ptr
    fn_rb = ctx.get_csrc_fn("moe/routing/router.cu", "mt_moe_router_bwd_logits")
    drv.launch(
        fn_rb, (cdiv(T, 8), 1, 1), (256, 1, 1),
        [
            c_ptr(topk_idx.ptr), c_ptr(topk_w.ptr), c_ptr(probs.ptr), c_ptr(dS_f32.ptr),
            c_ptr(lse_ptr), c_ptr(f_table_ptr), c_ptr(tok_doc_ptr), c_ptr(doc_len_ptr),
            c_ptr(d_lb.ptr if d_lb is not None else 0),
            c_ptr(d_rz.ptr if d_rz is not None else 0),
            c_ptr(d_logits.ptr),
            c_i32(T), c_i32(E), c_i32(K), c_i32(max_docs),
            c_i32(norm_topk), c_i32(routing_mode), c_f32(route_scale), c_i32(1 if has_seq else 0),
        ],
        stream,
    )

    if grad_wr is not None:
        launch_gemm_bf16_hmma(ctx, d_logits.ptr, x.ptr, grad_wr.ptr, E, D, T, 2, stream)

    if has_dx_grad:
        launch_gemm_bf16_hmma(ctx, d_logits.ptr, w_router.ptr, dx_router.ptr, T, D, E, 1, stream)
        fn_add = ctx.get_csrc_fn("moe/routing/router.cu", "mt_add_bf16_inplace_256")
        n_el = T * D
        drv.launch(
            fn_add, (cdiv(cdiv(n_el, 16), 256), 1, 1), (256, 1, 1),
            [c_ptr(grad_x.ptr), c_ptr(dx_router.ptr), c_i64(n_el)],
            stream,
        )

    # Aux-Loss-Free Dynamic Bias Update (ONCE at end of BWD_MOE -> 100% @recompute & eval safe)
    if bias is not None and bias_gamma != 0.0:
        expert_counts = ctx.get_aux(oid, "expert_counts")
        use_global_f = 1 if (return_aux and aux_mode == "global" and (oid, "aux_f_e") in ctx.aux) else 0
        f_e_ptr = ctx.get_aux(oid, "aux_f_e").ptr if use_global_f else 0
        fn_ub = ctx.get_csrc_fn("moe/routing/aux_loss.cu", "mt_moe_update_router_bias")
        drv.launch(
            fn_ub, (cdiv(E, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(bias.ptr), c_ptr(expert_counts.ptr), c_ptr(f_e_ptr),
                c_i32(E), c_i32(T * K), c_f32(bias_gamma), c_i32(use_global_f),
            ],
            stream,
        )


def launch_moe_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    pos_ins, kw_ins = extract_kw_tensors(node, fwd_ins)
    dO = dys[0]
    d_lb = dys[1] if len(dys) >= 2 else None
    d_rz = dys[2] if len(dys) >= 3 else None
    x, w_router, w_gate = pos_ins[0], pos_ins[1], pos_ins[2]
    bias = kw_ins.get("bias")
    cu_seqlens = kw_ins.get("cu_seqlens")

    T, D = x.shape
    E = w_router.shape[0]
    H_e = w_gate.shape[1]
    K = int(node.attrs.get("top_k", 2))
    norm_topk = 1 if bool(node.attrs.get("norm_topk", True)) else 0
    is_gelu = 1 if str(node.attrs.get("act", "swiglu")).lower() == "geglu" else 0
    routing_mode = _parse_routing_mode(node.attrs)
    route_scale = float(node.attrs.get("route_scale", 1.0))
    bias_gamma = float(node.attrs.get("bias_gamma", 0.001 if bias is not None else 0.0))
    return_aux = bool(node.attrs.get("return_aux", False)) or (len(dys) >= 3)
    aux_mode = _parse_aux_mode(node.attrs)
    has_seq = return_aux and (aux_mode == "seq") and (cu_seqlens is not None) and (cu_seqlens.numel >= 2)
    precision = _normalize_precision(node.attrs.get("precision", "nvfp4_dense"))
    prequant: MoeWeightsFP4 | None = node.attrs.get("prequant_weights", None)
    sr_seed = int(node.attrs.get("sr_seed", 12345)) & 0xFFFFFFFF

    d = _moe_dims(T, D, H_e, E, K, precision)
    H_pad, I_pad, N1_pad = d["H_pad"], d["I_pad"], d["N1_pad"]
    max_m_tiles, max_k256 = d["max_m_tiles"], d["max_k256_tiles"]
    do_sp, dh_sp, a_col_sp = bool(d["do_sp"]), bool(d["dh_sp"]), bool(d["a_col_sp"])

    oid = fwd_out_ids[0]
    fwd_scales = prequant.scales if prequant is not None else ctx.get_aux(oid, "scales")
    plan_meta = ctx.get_aux(oid, "plan_meta")
    sorted_tok = ctx.get_aux(oid, "sorted_tok")
    sorted_slot = ctx.get_aux(oid, "sorted_slot")
    sorted_scores = ctx.get_aux(oid, "sorted_scores")
    tile_expert = ctx.get_aux(oid, "tile_expert")
    tile_tok_start = ctx.get_aux(oid, "tile_tok_start")
    tile_valid = ctx.get_aux(oid, "tile_valid")
    tile_k256_idx = ctx.get_aux(oid, "tile_k256_idx")
    tile_k256_half = ctx.get_aux(oid, "tile_k256_half")
    tile_is_last_odd = ctx.get_aux(oid, "tile_is_last_odd")
    h_fp8 = ctx.get_aux(oid, "h_fp8")
    h_sf = ctx.get_aux(oid, "h_sf")

    if prequant is not None and prequant.has_col:
        w1_col_fp4, w1_col_sfb = prequant.w1_col_fp4, prequant.w1_col_sfb
        w2_col_fp4, w2_col_sfb = prequant.w2_col_fp4, prequant.w2_col_sfb
    else:
        w1_col_fp4 = ctx.get_aux(oid, "w1_col_fp4")
        w1_col_sfb = ctx.get_aux(oid, "w1_col_sfb")
        w2_col_fp4 = ctx.get_aux(oid, "w2_col_fp4")
        w2_col_sfb = ctx.get_aux(oid, "w2_col_sfb")

    bwd_scales = ctx.get_scratch(node.id, "bwd_scales")
    dS_f32 = ctx.get_scratch(node.id, "dS_f32")
    do_fp4 = ctx.get_scratch(node.id, "do_fp4")
    do_sfa = ctx.get_scratch(node.id, "do_sfa")
    do_e = ctx.get_scratch(node.id, "do_e")
    dh_row_fp4 = ctx.get_scratch(node.id, "dh_row_fp4")
    dh_row_sfa = ctx.get_scratch(node.id, "dh_row_sfa")
    dh_row_e = ctx.get_scratch(node.id, "dh_row_e")
    dh_col_fp4 = ctx.get_scratch(node.id, "dh_col_fp4")
    dh_col_sfa = ctx.get_scratch(node.id, "dh_col_sfa")
    dh_col_e = ctx.get_scratch(node.id, "dh_col_e")
    ap_col_fp4 = ctx.get_scratch(node.id, "ap_col_fp4")
    ap_col_sfa = ctx.get_scratch(node.id, "ap_col_sfa")
    ap_col_e = ctx.get_scratch(node.id, "ap_col_e")

    grad_x = grad_map.get(0) or ctx.get_scratch(node.id, "sink_dx")
    grad_wr = grad_map.get(1)
    grad_wg = grad_map.get(2) or ctx.get_scratch(node.id, "sink_dwg")
    grad_wu = grad_map.get(3) or ctx.get_scratch(node.id, "sink_dwu")
    grad_wd = grad_map.get(4) or ctx.get_scratch(node.id, "sink_dwd")

    # 1. On-GPU backward scales + Coalesced Flat Quant dO (with unbiased E2M1 SR)
    fn_sb = ctx.get_csrc_fn("moe/quant/quant_flat.cu", "mt_moe_compute_scales_bwd")
    drv.launch(
        fn_sb, (1, 1, 1), (256, 1, 1),
        [c_ptr(dO.ptr), c_ptr(fwd_scales.ptr), c_ptr(bwd_scales.ptr), c_i64(T * D), c_i32(K)],
        stream,
    )

    fn_fq_do = ctx.get_csrc_fn("moe/quant/quant_flat.cu", "mt_moe_flat_quant_sp48" if do_sp else "mt_moe_flat_quant_dense")
    total16 = T * (H_pad // 16)
    drv.launch(
        fn_fq_do, (cdiv(total16, 256), 1, 1), (256, 1, 1),
        [
            c_ptr(dO.ptr), c_ptr(do_fp4.ptr), c_ptr(do_sfa.ptr), c_ptr(do_e.ptr),
            c_ptr(bwd_scales.ptr), c_i32(1),  # inv_sDO
            c_i32(T), c_i32(D), c_i32(H_pad), c_i32(1), c_u32(sr_seed),
        ],
        stream,
    )

    # 2. Fused Triple-Output Bwd-dH (dSwiGLU/dGeGLU + dS + dH_row [SR] + dH_col [SR] + A'_col)
    drv.memset_async(dS_f32.ptr, 0, dS_f32.nbytes, stream)
    tmap_w2c = encode_tma_2d_u8(
        drv, w2_col_fp4.ptr, E * I_pad, H_pad // 2,
        128 if do_sp else 64, 128,
        CU_TENSOR_MAP_SWIZZLE_128B if do_sp else CU_TENSOR_MAP_SWIZZLE_64B,
    )
    fn_bdh_name = "mt_moe_bwd_dh_sss" if do_sp else ("mt_moe_bwd_dh_dds" if a_col_sp else "mt_moe_bwd_dh_ddd")
    fn_bdh = ctx.get_csrc_fn("moe/kernels/bwd_dh.cu", fn_bdh_name)
    drv.launch(
        fn_bdh, (max_m_tiles * (I_pad // 128), 1, 1), (384, 1, 1),
        [
            c_ptr(do_fp4.ptr), c_ptr(do_sfa.ptr), c_ptr(do_e.ptr),
            tmap_w2c, c_ptr(w2_col_sfb.ptr),
            c_ptr(h_fp8.ptr), c_ptr(h_sf.ptr),
            c_ptr(sorted_tok.ptr), c_ptr(sorted_slot.ptr), c_ptr(sorted_scores.ptr),
            c_ptr(tile_expert.ptr), c_ptr(tile_tok_start.ptr), c_ptr(tile_valid.ptr),
            c_ptr(tile_k256_idx.ptr), c_ptr(tile_k256_half.ptr), c_ptr(tile_is_last_odd.ptr),
            c_ptr(plan_meta.ptr), c_ptr(dS_f32.ptr),
            c_ptr(dh_row_fp4.ptr), c_ptr(dh_row_sfa.ptr), c_ptr(dh_row_e.ptr),
            c_ptr(dh_col_fp4.ptr), c_ptr(dh_col_sfa.ptr), c_ptr(dh_col_e.ptr),
            c_ptr(ap_col_fp4.ptr), c_ptr(ap_col_sfa.ptr), c_ptr(ap_col_e.ptr),
            c_ptr(bwd_scales.ptr), c_u32(sr_seed ^ 0x13579BDF),
            c_i32(H_pad), c_i32(I_pad), c_i32(is_gelu),
        ],
        stream,
        smem_bytes=_smem_bytes_bwd_dh(do_sp),
    )

    # 3. Bwd-dX (unified 128-bit REDG.E.ADD.BF16x8 directly into grad_x)
    drv.memset_async(grad_x.ptr, 0, grad_x.nbytes, stream)
    tmap_dhr = encode_tma_2d_u8(
        drv, dh_row_fp4.ptr, max_m_tiles * 128, N1_pad // (4 if dh_sp else 2),
        64, 128, CU_TENSOR_MAP_SWIZZLE_64B,
    )
    tmap_w1c = encode_tma_2d_u8(
        drv, w1_col_fp4.ptr, E * H_pad, N1_pad // 2,
        128 if dh_sp else 64, 128,
        CU_TENSOR_MAP_SWIZZLE_128B if dh_sp else CU_TENSOR_MAP_SWIZZLE_64B,
    )
    fn_dx = ctx.get_csrc_fn("moe/kernels/down_dx.cu", "mt_moe_down_dx_s" if dh_sp else "mt_moe_down_dx_d")
    swz_n = _choose_redg_swz_n(T, H_pad)
    drv.launch(
        fn_dx, (max_m_tiles * (H_pad // 128), 1, 1), (384, 1, 1),
        [
            tmap_dhr, tmap_w1c,
            c_ptr(dh_row_sfa.ptr), c_ptr(w1_col_sfb.ptr), c_ptr(dh_row_e.ptr),
            c_ptr(sorted_tok.ptr), c_ptr(sorted_scores.ptr),
            c_ptr(tile_expert.ptr), c_ptr(tile_tok_start.ptr), c_ptr(tile_valid.ptr),
            c_ptr(plan_meta.ptr),
            c_ptr(grad_x.ptr), c_ptr(bwd_scales.ptr), c_i32(7),  # dx_outer = sDH * sW1
            c_i32(D), c_i32(H_pad), c_i32(N1_pad), c_i32(swz_n), c_i32(0),
        ],
        stream,
        smem_bytes=_smem_bytes_std(dh_sp),
    )

    # 4-6. Gather-Col + Grouped Wgrads (dW2 & dW1)
    _launch_moe_wgrads(
        ctx, node.id, oid, x, dO, grad_wg, grad_wu, grad_wd, fwd_scales, bwd_scales,
        E, D, H_e, H_pad, I_pad, N1_pad, max_m_tiles, max_k256, dh_sp, a_col_sp, sr_seed, stream,
    )

    # 7-8. Router Backward + Aux-Loss-Free Dynamic Bias Update
    _launch_moe_router_bwd(
        ctx, node.id, oid, x, w_router, bias, cu_seqlens, d_lb, d_rz, grad_x, grad_wr,
        0 in grad_map, T, D, E, K, norm_topk, routing_mode, route_scale, bias_gamma,
        return_aux, aux_mode, has_seq, stream,
    )
