"""Static scratch & aux buffer pre-allocation for Sparse Indexer & DSA KL (CUDA Graph safe)."""

from __future__ import annotations

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv

from ..config import idx_chunk_sizes, meta_kw, parse_kl_inputs, resolve_idx_mode


def prepare_sparse_index(ctx: ExecContext, node: Node) -> None:
    pos, kws = meta_kw(node, node.inputs)
    q_val, k_val = pos[0], pos[1]
    T = q_val.shape[0]
    H_q = q_val.shape[1] if len(q_val.shape) == 3 else 1
    D_idx = q_val.shape[-1]
    H_k = k_val.shape[1] if len(k_val.shape) == 3 else 1
    H_per_k = H_q // H_k
    H_pad = cdiv(H_per_k, 16) * 16
    top_k = int(node.attrs.get("top_k", node.outputs[0].shape[-1]))
    engine, d_pad, pool_size, is_hire = resolve_idx_mode(node, D_idx)
    has_cu = "cu_seqlens" in kws
    n_docs = (kws["cu_seqlens"].shape[0] - 1) if has_cu else 0

    if has_cu:
        ctx.alloc_scratch(node.id, "doc_ids", (T,), "i32")

    if is_hire and H_k == 1 and D_idx <= 128 and H_pad <= 64 and T > top_k * 2:
        M_blk = cdiv(T, pool_size) + n_docs
        top_b = min(M_blk, max(cdiv(top_k * 2, pool_size), 16))
        bq_c, bk_c = idx_chunk_sizes(T, M_blk)
        K_tot = top_b * pool_size
        bq_rr = max(1, min(T, max(64, ((4 * 1024 * 1024) // max(1, K_tot)) // 64 * 64)))
        ctx.alloc_scratch(node.id, "kp_k", (M_blk, D_idx), "bf16")
        ctx.alloc_scratch(node.id, "kp_beg", (M_blk,), "i32")
        ctx.alloc_scratch(node.id, "kp_end", (M_blk,), "i32")
        ctx.alloc_scratch(node.id, "kp_doc", (M_blk,), "i32")
        ctx.alloc_scratch(node.id, "q_sp4", (T * H_pad, d_pad // 4), "u8")
        ctx.alloc_scratch(node.id, "q_sp4_sf", (T * H_pad, d_pad // 32), "u8")
        ctx.alloc_scratch(node.id, "q_sp4_meta", (T * H_pad, d_pad // 64), "i32")
        ctx.alloc_scratch(node.id, "kc_fp4", (M_blk, d_pad // 2), "u8")
        ctx.alloc_scratch(node.id, "kc_sf", (M_blk, d_pad // 32), "u8")
        ctx.alloc_scratch(node.id, "q_fp4", (T * H_pad, d_pad // 2), "u8")
        ctx.alloc_scratch(node.id, "q_sf", (T * H_pad, d_pad // 16), "u8")
        ctx.alloc_scratch(node.id, "k_fp4", (T, d_pad // 2), "u8")
        ctx.alloc_scratch(node.id, "k_sf", (T, d_pad // 16), "u8")
        ctx.alloc_scratch(node.id, "c_scores", (bq_c, bk_c), "u16")
        ctx.alloc_scratch(node.id, "c_vals_a", (bq_c, top_b), "u16")
        ctx.alloc_scratch(node.id, "c_idx_a", (bq_c, top_b), "i32")
        if bk_c < M_blk:
            ctx.alloc_scratch(node.id, "c_vals_b", (bq_c, top_b), "u16")
            ctx.alloc_scratch(node.id, "c_idx_b", (bq_c, top_b), "i32")
        ctx.alloc_scratch(node.id, "c_topb", (T, top_b), "i32")
        ctx.alloc_scratch(node.id, "f_scores", (bq_rr, K_tot), "u16")
        ctx.alloc_scratch(node.id, "f_cands", (bq_rr, K_tot), "i32")
        ctx.alloc_scratch(node.id, "f_vals", (bq_rr, top_k), "u16")
        ctx.alloc_scratch(node.id, "f_loc", (bq_rr, top_k), "i32")
        return

    if is_hire:
        engine = "sp4_nvfp4" if D_idx >= 128 else "nvfp4"
        d_pad = 64 if (engine == "nvfp4" and D_idx <= 64) else (128 if D_idx <= 128 else 256)
        pool_size = 1

    if pool_size > 1:
        M_key = cdiv(T, pool_size) + n_docs
        ctx.alloc_scratch(node.id, "kp_k", (M_key * H_k, D_idx), "bf16")
        ctx.alloc_scratch(node.id, "kp_beg", (M_key,), "i32")
        ctx.alloc_scratch(node.id, "kp_end", (M_key,), "i32")
        ctx.alloc_scratch(node.id, "kp_doc", (M_key,), "i32")
    else:
        M_key = T

    bq, bk = idx_chunk_sizes(T, M_key)

    if engine == "sp4_nvfp4":
        ctx.alloc_scratch(node.id, "q_fp4", (T * H_pad, d_pad // 4), "u8")
        ctx.alloc_scratch(node.id, "q_sf", (T * H_pad, d_pad // 32), "u8")
        ctx.alloc_scratch(node.id, "q_meta", (T * H_pad, d_pad // 64), "i32")
        ctx.alloc_scratch(node.id, "k_fp4", (M_key, d_pad // 2), "u8")
        ctx.alloc_scratch(node.id, "k_sf", (M_key, d_pad // 32), "u8")
    elif engine == "nvfp4":
        ctx.alloc_scratch(node.id, "q_fp4", (T * H_pad, d_pad // 2), "u8")
        ctx.alloc_scratch(node.id, "q_sf", (T * H_pad, d_pad // 16), "u8")
        ctx.alloc_scratch(node.id, "k_fp4", (M_key, d_pad // 2), "u8")
        ctx.alloc_scratch(node.id, "k_sf", (M_key, d_pad // 16), "u8")
    else:
        ctx.alloc_scratch(node.id, "q_fp8", (T * H_pad, d_pad), "u8")
        ctx.alloc_scratch(node.id, "q_sf", (T * H_pad, d_pad // 32), "u8")
        ctx.alloc_scratch(node.id, "k_fp8", (M_key, d_pad), "u8")
        ctx.alloc_scratch(node.id, "k_sf", (M_key, d_pad // 32), "u8")

    ctx.alloc_scratch(node.id, "scores_f16", (bq, bk), "u16")
    if H_k > 1:
        ctx.alloc_scratch(node.id, "scores_f32", (bq, bk), "f32")
    ctx.alloc_scratch(node.id, "vals_a", (bq, top_k), "u16")
    ctx.alloc_scratch(node.id, "idx_a", (bq, top_k), "i32")
    if bk < M_key:
        ctx.alloc_scratch(node.id, "vals_b", (bq, top_k), "u16")
        ctx.alloc_scratch(node.id, "idx_b", (bq, top_k), "i32")


def prepare_sparse_index_kl(ctx: ExecContext, node: Node) -> None:
    has_indices, q_i, _, _, idx, _, kws = parse_kl_inputs(node, node.inputs)
    T = q_i.shape[0]
    out_id = node.outputs[0].id
    if has_indices:
        ctx.alloc_aux(out_id, "g_I", (T, idx.shape[-1]), "f32")
    else:
        ctx.alloc_aux(out_id, "aux_z", (T,), "f32")
        ctx.alloc_aux(out_id, "aux_lse_I", (T,), "f32")
        if "cu_seqlens" in kws:
            ctx.alloc_aux(out_id, "doc_start", (T,), "i32")
            ctx.alloc_aux(out_id, "doc_end", (T,), "i32")


def prepare_bwd_sparse_index_kl(ctx: ExecContext, node: Node) -> None:
    n_dy = int(node.attrs["n_out_grads"])
    n_in = int(node.attrs["n_fwd_ins"])
    fwd_ins = node.inputs[n_dy : n_dy + n_in]
    has_indices, q_i, k_i, w_i, _, _, _ = parse_kl_inputs(node, fwd_ins)
    ctx.alloc_scratch(node.id, "dk_f32", k_i.shape, "f32")
    if not has_indices:
        ctx.alloc_scratch(node.id, "dq_f32", q_i.shape, "f32")
        if w_i is not None:
            ctx.alloc_scratch(node.id, "dw_f32", w_i.shape, "f32")
