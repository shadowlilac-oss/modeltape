"""Static CUDA-Graph-safe aux & scratch buffer pre-allocation for MoE forward and backward nodes."""

from __future__ import annotations

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, extract_kw_tensors
from modeltape.ops.moe.weights import _moe_dims, _normalize_precision, _parse_aux_mode


def _prepare_moe_fwd(ctx: ExecContext, node: Node) -> None:
    pos_vals, kw_vals = extract_kw_tensors(node, list(node.inputs))
    x, w_router, w_gate = pos_vals[0], pos_vals[1], pos_vals[2]
    cu_val = kw_vals.get("cu_seqlens")
    T, D = x.shape
    E = w_router.shape[0]
    H_e = w_gate.shape[1]
    K = int(node.attrs.get("top_k", 2))
    precision = _normalize_precision(node.attrs.get("precision", "nvfp4_dense"))
    return_aux = bool(node.attrs.get("return_aux", False)) or (len(node.outputs) >= 3)
    aux_mode = _parse_aux_mode(node.attrs)
    d = _moe_dims(T, D, H_e, E, K, precision)
    H_pad, I_pad, N1_pad = d["H_pad"], d["I_pad"], d["N1_pad"]
    max_m_tiles, max_k256 = d["max_m_tiles"], d["max_k256_tiles"]
    TK = d["TK"]
    x_sp, a_sp = bool(d["x_sp"]), bool(d["a_sp"])

    oid = node.outputs[0].id
    ctx.alloc_aux(oid, "topk_idx", (T, K), "i32")
    ctx.alloc_aux(oid, "topk_w", (T, K), "f32")
    ctx.alloc_aux(oid, "probs", (T, E), "f32")
    ctx.alloc_aux(oid, "scales", (16,), "f32")
    ctx.alloc_aux(oid, "expert_counts", (E,), "i32")

    if return_aux:
        ctx.alloc_aux(oid, "router_lse", (T,), "f32")
        has_seq = (
            aux_mode == "seq"
            and cu_val is not None
            and len(cu_val.shape) >= 1
            and cu_val.shape[0] >= 2
        )
        if has_seq:
            max_docs = cu_val.shape[0] - 1
            ctx.alloc_aux(oid, "aux_doc_len", (max_docs + 1,), "i32")
            ctx.alloc_aux(oid, "aux_tok_doc", (T,), "i32")
            ctx.alloc_aux(oid, "aux_doc_f", (max_docs, E), "f32")
        else:
            ctx.alloc_aux(oid, "aux_f_e", (E,), "f32")

    # Zero-sync GPU routing plan tables (reused in backward)
    ctx.alloc_aux(oid, "plan_meta", (4,), "i32")
    ctx.alloc_aux(oid, "sorted_tok", (TK,), "i32")
    ctx.alloc_aux(oid, "sorted_slot", (TK,), "i32")
    ctx.alloc_aux(oid, "sorted_scores", (TK,), "f32")
    ctx.alloc_aux(oid, "ord_expert", (E,), "i32")
    ctx.alloc_aux(oid, "ord_tile_start", (E,), "i32")
    ctx.alloc_aux(oid, "ord_ntiles", (E,), "i32")
    ctx.alloc_aux(oid, "ord_k256_start", (E,), "i32")
    ctx.alloc_aux(oid, "ord_nk256", (E,), "i32")
    ctx.alloc_aux(oid, "tile_expert", (max_m_tiles,), "i32")
    ctx.alloc_aux(oid, "tile_tok_start", (max_m_tiles,), "i32")
    ctx.alloc_aux(oid, "tile_valid", (max_m_tiles,), "i32")
    ctx.alloc_aux(oid, "tile_k256_idx", (max_m_tiles,), "i32")
    ctx.alloc_aux(oid, "tile_k256_half", (max_m_tiles,), "i32")
    ctx.alloc_aux(oid, "tile_is_last_odd", (max_m_tiles,), "i32")
    ctx.alloc_aux(oid, "k256_expert", (max_k256,), "i32")
    ctx.alloc_aux(oid, "k256_tok_start", (max_k256,), "i32")
    ctx.alloc_aux(oid, "k256_valid", (max_k256,), "i32")

    # Forward-only scratch buffers
    ctx.alloc_scratch(node.id, "router_logits", (T, E), "bf16")
    ctx.alloc_scratch(node.id, "expert_cursor", (E,), "i32")
    ctx.alloc_scratch(node.id, "expert_offsets", (E,), "i32")

    ctx.alloc_scratch(node.id, "w1_row_fp4", (E * N1_pad, H_pad // 2), "u8")
    ctx.alloc_scratch(node.id, "w1_row_sfb", (E * (N1_pad // 128) * (H_pad // (256 if x_sp else 128)), 128, 8), "u8")
    ctx.alloc_scratch(node.id, "w2_row_fp4", (E * H_pad, I_pad // 2), "u8")
    ctx.alloc_scratch(node.id, "w2_row_sfb", (E * (H_pad // 128) * (I_pad // (256 if a_sp else 128)), 128, 8), "u8")

    ctx.alloc_scratch(node.id, "x_fp4", (T, H_pad // (4 if x_sp else 2)), "u8")
    ctx.alloc_scratch(node.id, "x_sfa", (T, H_pad // (32 if x_sp else 16)), "u8")
    ctx.alloc_scratch(node.id, "x_e", (T, H_pad // 64) if x_sp else (4,), "i32")

    num_k_down = I_pad // (256 if a_sp else 128)
    ctx.alloc_scratch(node.id, "a_fp4", (max_m_tiles * 128, I_pad // (4 if a_sp else 2)), "u8")
    ctx.alloc_scratch(node.id, "a_sfa", (max_m_tiles * num_k_down, 128, 8), "u8")
    ctx.alloc_scratch(node.id, "a_e", (max_m_tiles * num_k_down, 128, 16) if a_sp else (16,), "u8")


def _prepare_moe_bwd(ctx: ExecContext, node: Node) -> None:
    n_dy = int(node.attrs["n_out_grads"])
    n_in = int(node.attrs["n_fwd_ins"])
    pos_vals, _ = extract_kw_tensors(node, list(node.inputs[n_dy : n_dy + n_in]))
    x, w_r, w_g = pos_vals[0], pos_vals[1], pos_vals[2]
    oid = node.inputs[n_dy + n_in].id

    T, D = x.shape
    E = w_r.shape[0]
    H_e = w_g.shape[1]
    K = int(node.attrs.get("top_k", 2))
    precision = _normalize_precision(node.attrs.get("precision", "nvfp4_dense"))
    d = _moe_dims(T, D, H_e, E, K, precision)
    H_pad, I_pad, N1_pad = d["H_pad"], d["I_pad"], d["N1_pad"]
    max_m_tiles, max_k256 = d["max_m_tiles"], d["max_k256_tiles"]
    TK = d["TK"]
    do_sp, dh_sp, a_col_sp = bool(d["do_sp"]), bool(d["dh_sp"]), bool(d["a_col_sp"])

    # Training-only saved aux on forward's oid so forward emits col weights + MXFP8 H
    ctx.alloc_aux(oid, "h_fp8", (max_m_tiles * 128, N1_pad), "u8")
    ctx.alloc_aux(oid, "h_sf", (max_m_tiles * 128, N1_pad // 32), "u8")
    ctx.alloc_aux(oid, "w1_col_fp4", (E * H_pad, N1_pad // 2), "u8")
    ctx.alloc_aux(oid, "w1_col_sfb", (E * (H_pad // 128) * (N1_pad // (256 if dh_sp else 128)), 128, 8), "u8")
    ctx.alloc_aux(oid, "w2_col_fp4", (E * I_pad, H_pad // 2), "u8")
    ctx.alloc_aux(oid, "w2_col_sfb", (E * (I_pad // 128) * (H_pad // (256 if do_sp else 128)), 128, 8), "u8")

    # Backward scratch buffers
    ctx.alloc_scratch(node.id, "bwd_scales", (16,), "f32")
    ctx.alloc_scratch(node.id, "dS_f32", (TK,), "f32")
    ctx.alloc_scratch(node.id, "d_logits", (T, E), "bf16")
    ctx.alloc_scratch(node.id, "dx_router", (T, D), "bf16")

    ctx.alloc_scratch(node.id, "do_fp4", (T, H_pad // (4 if do_sp else 2)), "u8")
    ctx.alloc_scratch(node.id, "do_sfa", (T, H_pad // (32 if do_sp else 16)), "u8")
    ctx.alloc_scratch(node.id, "do_e", (T, H_pad // 64) if do_sp else (4,), "i32")

    num_k_dx = N1_pad // (256 if dh_sp else 128)
    ctx.alloc_scratch(node.id, "dh_row_fp4", (max_m_tiles * 128, N1_pad // (4 if dh_sp else 2)), "u8")
    ctx.alloc_scratch(node.id, "dh_row_sfa", (max_m_tiles * num_k_dx, 128, 8), "u8")
    ctx.alloc_scratch(node.id, "dh_row_e", (max_m_tiles * num_k_dx, 128, 16) if dh_sp else (16,), "u8")

    slabs_w1 = max_k256 if dh_sp else max_m_tiles
    slabs_w2 = max_k256 if a_col_sp else max_m_tiles

    ctx.alloc_scratch(node.id, "dh_col_fp4", (slabs_w1 * N1_pad, 64), "u8")
    ctx.alloc_scratch(node.id, "dh_col_sfa", (slabs_w1 * (N1_pad // 128), 128, 8), "u8")
    ctx.alloc_scratch(node.id, "dh_col_e", (slabs_w1 * (N1_pad // 128), 128, 16) if dh_sp else (16,), "u8")

    ctx.alloc_scratch(node.id, "ap_col_fp4", (slabs_w2 * I_pad, 64), "u8")
    ctx.alloc_scratch(node.id, "ap_col_sfa", (slabs_w2 * (I_pad // 128), 128, 8), "u8")
    ctx.alloc_scratch(node.id, "ap_col_e", (slabs_w2 * (I_pad // 128), 128, 16) if a_col_sp else (16,), "u8")

    k_chunk_w1 = 256 if dh_sp else 128
    k_chunk_w2 = 256 if a_col_sp else 128
    ctx.alloc_scratch(node.id, "x_col_fp4", (slabs_w1 * H_pad, k_chunk_w1 // 2), "u8")
    ctx.alloc_scratch(node.id, "x_col_sfb", (slabs_w1 * (H_pad // 128), 128, 8), "u8")
    ctx.alloc_scratch(node.id, "do_col_fp4", (slabs_w2 * H_pad, k_chunk_w2 // 2), "u8")
    ctx.alloc_scratch(node.id, "do_col_sfb", (slabs_w2 * (H_pad // 128), 128, 8), "u8")

    diff_set = {int(k) for k in node.attrs.get("diff_indices", (0, 1, 2, 3, 4))}
    if 0 not in diff_set:
        ctx.alloc_scratch(node.id, "sink_dx", (T, D), "bf16")
    if 2 not in diff_set:
        ctx.alloc_scratch(node.id, "sink_dwg", (E, H_e, D), "bf16")
    if 3 not in diff_set:
        ctx.alloc_scratch(node.id, "sink_dwu", (E, H_e, D), "bf16")
    if 4 not in diff_set:
        ctx.alloc_scratch(node.id, "sink_dwd", (E, D, H_e), "bf16")


def prepare_moe(ctx: ExecContext, node: Node) -> None:
    if node.op == OpKind.MOE:
        _prepare_moe_fwd(ctx, node)
    elif node.op == OpKind.BWD_MOE:
        _prepare_moe_bwd(ctx, node)
