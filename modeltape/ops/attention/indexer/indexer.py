"""Tensor Core Sparse Indexer launchers (HiRE coarse-to-fine, SP4, NVFP4, MXFP8, KPool)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv, extract_kw_tensors
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

from ..config import (
    CU_IDX_HIRE_RERANK,
    CU_IDX_KPOOL,
    CU_IDX_META_QUANT,
    CU_IDX_RADIX_TOPK,
    CU_IDX_SCORE_SP4,
    SM121A_NUM_SMS,
    idx_chunk_sizes,
    idx_score_cu,
    idx_wpt_tpc,
    resolve_idx_act,
    resolve_idx_mode,
)


def _quant_direct_head(
    ctx: ExecContext, node_id: int, engine: str,
    q: GpuTensor, k_hk_ptr: int,
    T: int, H_q: int, H_per_k: int, H_pad: int, M_key: int,
    D_idx: int, d_pad: int, q_h_off: int, k_h_stride: int, k_h_idx: int,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    if engine == "sp4_nvfp4":
        q_fp4, q_sf, q_meta = ctx.get_scratch(node_id, "q_fp4"), ctx.get_scratch(node_id, "q_sf"), ctx.get_scratch(node_id, "q_meta")
        k_fp4, k_sf = ctx.get_scratch(node_id, "k_fp4"), ctx.get_scratch(node_id, "k_sf")
        drv.launch(
            ctx.get_csrc_fn(CU_IDX_META_QUANT, "quant_prune_48_flat_kernel"),
            (cdiv(T * H_pad * (d_pad // 64), 256), 1, 1), (256, 1, 1),
            [c_ptr(q.ptr), c_ptr(q_fp4.ptr), c_ptr(q_sf.ptr), c_ptr(q_meta.ptr), c_i32(T), c_i32(H_per_k), c_i32(H_pad), c_i32(H_q), c_i32(q_h_off), c_i32(D_idx), c_i32(d_pad)],
            stream,
        )
        drv.launch(
            ctx.get_csrc_fn(CU_IDX_META_QUANT, "quant_dense_blk32_flat_kernel"),
            (cdiv(M_key * (d_pad // 32), 256), 1, 1), (256, 1, 1),
            [c_ptr(k_hk_ptr), c_ptr(k_fp4.ptr), c_ptr(k_sf.ptr), c_i32(M_key), c_i32(k_h_stride), c_i32(k_h_idx), c_i32(D_idx), c_i32(d_pad)],
            stream,
        )
        return

    is_fp4 = 1 if engine == "nvfp4" else 0
    q_buf = ctx.get_scratch(node_id, "q_fp4" if is_fp4 else "q_fp8")
    k_buf = ctx.get_scratch(node_id, "k_fp4" if is_fp4 else "k_fp8")
    q_sf, k_sf = ctx.get_scratch(node_id, "q_sf"), ctx.get_scratch(node_id, "k_sf")
    fn_q = ctx.get_csrc_fn(CU_IDX_META_QUANT, "quant_bf16_flat_kernel")
    drv.launch(
        fn_q, (cdiv(T * H_pad * (d_pad // 32), 256), 1, 1), (256, 1, 1),
        [c_ptr(q.ptr), c_ptr(q_buf.ptr), c_ptr(q_sf.ptr), c_i32(T), c_i32(H_per_k), c_i32(H_pad), c_i32(H_q), c_i32(q_h_off), c_i32(D_idx), c_i32(d_pad), c_i32(is_fp4)],
        stream,
    )
    drv.launch(
        fn_q, (cdiv(M_key * (d_pad // 32), 256), 1, 1), (256, 1, 1),
        [c_ptr(k_hk_ptr), c_ptr(k_buf.ptr), c_ptr(k_sf.ptr), c_i32(M_key), c_i32(1), c_i32(1), c_i32(k_h_stride), c_i32(k_h_idx), c_i32(D_idx), c_i32(d_pad), c_i32(is_fp4)],
        stream,
    )


def launch_sparse_index_hire(
    ctx: ExecContext, node: Node,
    q: GpuTensor, k: GpuTensor, cu: GpuTensor | None, out: GpuTensor,
    T: int, H_q: int, H_pad: int, D_idx: int, d_pad: int,
    top_k: int, pool_size: int, n_docs: int,
    causal: int, act_mode: int, act_suf: str,
    w_ptr: int, doc_ids_ptr: int, fn_tk, stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    M_blk = cdiv(T, pool_size) + n_docs
    top_b = min(M_blk, max(cdiv(top_k * 2, pool_size), 16))
    bq_c, bk_c = idx_chunk_sizes(T, M_blk)
    K_tot = top_b * pool_size
    bq_rr = max(1, min(T, max(64, ((4 * 1024 * 1024) // max(1, K_tot)) // 64 * 64)))

    kp_k = ctx.get_scratch(node.id, "kp_k")
    kp_beg = ctx.get_scratch(node.id, "kp_beg")
    kp_end = ctx.get_scratch(node.id, "kp_end")
    kp_doc = ctx.get_scratch(node.id, "kp_doc")
    drv.launch(
        ctx.get_csrc_fn(CU_IDX_META_QUANT, "mt_build_kpool_spans_kernel"),
        (cdiv(M_blk, 256), 1, 1), (256, 1, 1),
        [c_ptr(cu.ptr if cu is not None else 0), c_ptr(kp_beg.ptr), c_ptr(kp_end.ptr), c_ptr(kp_doc.ptr), c_i32(T), c_i32(pool_size), c_i32(n_docs), c_i32(M_blk)],
        stream,
    )
    drv.launch(
        ctx.get_csrc_fn(CU_IDX_KPOOL, "kpool_compress_fwd_kernel"),
        (M_blk, 1, 1), (256, 1, 1),
        [c_ptr(k.ptr), c_ptr(0), c_ptr(kp_beg.ptr), c_ptr(kp_end.ptr), c_ptr(kp_k.ptr), c_ptr(0), c_i32(M_blk), c_i32(D_idx), c_i32(2), c_i32(1), c_i32(0)],
        stream,
    )

    q_sp4, q_sp4_sf, q_sp4_meta = ctx.get_scratch(node.id, "q_sp4"), ctx.get_scratch(node.id, "q_sp4_sf"), ctx.get_scratch(node.id, "q_sp4_meta")
    kc_fp4, kc_sf = ctx.get_scratch(node.id, "kc_fp4"), ctx.get_scratch(node.id, "kc_sf")
    drv.launch(
        ctx.get_csrc_fn(CU_IDX_META_QUANT, "quant_prune_48_flat_kernel"),
        (cdiv(T * H_pad * (d_pad // 64), 256), 1, 1), (256, 1, 1),
        [c_ptr(q.ptr), c_ptr(q_sp4.ptr), c_ptr(q_sp4_sf.ptr), c_ptr(q_sp4_meta.ptr), c_i32(T), c_i32(H_q), c_i32(H_pad), c_i32(H_q), c_i32(0), c_i32(D_idx), c_i32(d_pad)],
        stream,
    )
    drv.launch(
        ctx.get_csrc_fn(CU_IDX_META_QUANT, "quant_dense_blk32_flat_kernel"),
        (cdiv(M_blk * (d_pad // 32), 256), 1, 1), (256, 1, 1),
        [c_ptr(kp_k.ptr), c_ptr(kc_fp4.ptr), c_ptr(kc_sf.ptr), c_i32(M_blk), c_i32(1), c_i32(0), c_i32(D_idx), c_i32(d_pad)],
        stream,
    )

    c_scores = ctx.get_scratch(node.id, "c_scores")
    c_vals_a, c_idx_a = ctx.get_scratch(node.id, "c_vals_a"), ctx.get_scratch(node.id, "c_idx_a")
    need_c_merge = bk_c < M_blk
    c_vals_b = ctx.get_scratch(node.id, "c_vals_b") if need_c_merge else None
    c_idx_b = ctx.get_scratch(node.id, "c_idx_b") if need_c_merge else None
    c_topb = ctx.get_scratch(node.id, "c_topb")
    fn_sc_c = ctx.get_csrc_fn(CU_IDX_SCORE_SP4, f"flash_dsa_scores_sp4_nvfp4_d{d_pad}{act_suf}")
    _, tpc_c = idx_wpt_tpc("sp4_nvfp4", d_pad, H_pad)

    for q0 in range(0, T, bq_c):
        nq = min(bq_c, T - q0)
        has_prev = 0
        cur_v_ptr, cur_i_ptr = c_vals_a.ptr, c_idx_a.ptr
        nxt_v_ptr = c_vals_b.ptr if c_vals_b is not None else 0
        nxt_i_ptr = c_idx_b.ptr if c_idx_b is not None else 0
        for k0 in range(0, M_blk, bk_c):
            nk = min(bk_c, M_blk - k0)
            gx = cdiv(nq, tpc_c)
            gy = min(nk // 128, max(1, cdiv(SM121A_NUM_SMS * 4, max(1, gx)))) if (gx < SM121A_NUM_SMS * 4 and nk >= 256) else 1
            drv.launch(
                fn_sc_c, (gx, gy, 1), (256, 1, 1),
                [
                    c_ptr(q_sp4.ptr), c_ptr(q_sp4_sf.ptr), c_ptr(q_sp4_meta.ptr),
                    c_ptr(kc_fp4.ptr), c_ptr(kc_sf.ptr), c_ptr(w_ptr),
                    c_ptr(doc_ids_ptr), c_ptr(kp_doc.ptr if doc_ids_ptr else 0),
                    c_ptr(kp_end.ptr), c_ptr(kp_beg.ptr), c_ptr(0), c_ptr(c_scores.ptr),
                    c_i32(T), c_i32(H_pad), c_i32(H_q), c_i32(H_q), c_i32(0),
                    c_i32(M_blk), c_i32(q0), c_i32(nq), c_i32(k0), c_i32(nk),
                    c_i32(causal), c_i32(act_mode),
                ],
                stream,
            )
            is_last = (k0 + nk >= M_blk)
            dst_v_ptr = nxt_v_ptr if (has_prev and nxt_v_ptr) else cur_v_ptr
            dst_i_ptr = (c_topb.ptr + q0 * top_b * 4) if is_last else (nxt_i_ptr if (has_prev and nxt_i_ptr) else cur_i_ptr)
            drv.launch(
                fn_tk, (nq, 1, 1), (256, 1, 1),
                [
                    c_ptr(c_scores.ptr),
                    c_ptr(cur_v_ptr if has_prev else 0), c_ptr(cur_i_ptr if has_prev else 0),
                    c_ptr(dst_v_ptr), c_ptr(dst_i_ptr),
                    c_i32(nq), c_i32(nk), c_i32(top_b), c_i32(k0), c_i32(has_prev),
                ],
                stream,
            )
            if not is_last:
                if has_prev and nxt_v_ptr:
                    cur_v_ptr, nxt_v_ptr = nxt_v_ptr, cur_v_ptr
                    cur_i_ptr, nxt_i_ptr = nxt_i_ptr, cur_i_ptr
                has_prev = 1

    # Stage 2: Coalesced contiguous-block exact NVFP4 token-level rerank
    q_fp4, q_sf = ctx.get_scratch(node.id, "q_fp4"), ctx.get_scratch(node.id, "q_sf")
    k_fp4, k_sf = ctx.get_scratch(node.id, "k_fp4"), ctx.get_scratch(node.id, "k_sf")
    fn_qf = ctx.get_csrc_fn(CU_IDX_META_QUANT, "quant_bf16_flat_kernel")
    drv.launch(
        fn_qf, (cdiv(T * H_pad * (d_pad // 32), 256), 1, 1), (256, 1, 1),
        [c_ptr(q.ptr), c_ptr(q_fp4.ptr), c_ptr(q_sf.ptr), c_i32(T), c_i32(H_q), c_i32(H_pad), c_i32(H_q), c_i32(0), c_i32(D_idx), c_i32(d_pad), c_i32(1)],
        stream,
    )
    drv.launch(
        fn_qf, (cdiv(T * (d_pad // 32), 256), 1, 1), (256, 1, 1),
        [c_ptr(k.ptr), c_ptr(k_fp4.ptr), c_ptr(k_sf.ptr), c_i32(T), c_i32(1), c_i32(1), c_i32(1), c_i32(0), c_i32(D_idx), c_i32(d_pad), c_i32(1)],
        stream,
    )
    f_scores = ctx.get_scratch(node.id, "f_scores")
    f_cands = ctx.get_scratch(node.id, "f_cands")
    f_vals = ctx.get_scratch(node.id, "f_vals")
    f_loc = ctx.get_scratch(node.id, "f_loc")
    fn_rr = ctx.get_csrc_fn(CU_IDX_HIRE_RERANK, "hire_block_rerank_nvfp4_d128_kernel")
    fn_gt = ctx.get_csrc_fn(CU_IDX_HIRE_RERANK, "gather_topk_from_cands_kernel")

    for q0 in range(0, T, bq_rr):
        nq = min(bq_rr, T - q0)
        drv.launch(
            fn_rr, (nq, 1, 1), (256, 1, 1),
            [
                c_ptr(q_fp4.ptr), c_ptr(q_sf.ptr), c_ptr(k_fp4.ptr), c_ptr(k_sf.ptr),
                c_ptr(w_ptr), c_ptr(c_topb.ptr), c_ptr(kp_beg.ptr), c_ptr(kp_end.ptr),
                c_ptr(doc_ids_ptr), c_ptr(doc_ids_ptr), c_ptr(0),
                c_ptr(f_scores.ptr), c_ptr(f_cands.ptr),
                c_i32(T), c_i32(H_pad), c_i32(H_q), c_i32(T), c_i32(M_blk),
                c_i32(top_b), c_i32(pool_size), c_i32(q0), c_i32(causal), c_i32(act_mode),
            ],
            stream,
        )
        drv.launch(
            fn_tk, (nq, 1, 1), (256, 1, 1),
            [c_ptr(f_scores.ptr), c_ptr(0), c_ptr(0), c_ptr(f_vals.ptr), c_ptr(f_loc.ptr), c_i32(nq), c_i32(K_tot), c_i32(top_k), c_i32(0), c_i32(0)],
            stream,
        )
        drv.launch(
            fn_gt, (cdiv(nq * top_k, 256), 1, 1), (256, 1, 1),
            [c_ptr(f_cands.ptr), c_ptr(f_loc.ptr), c_ptr(out.ptr + q0 * top_k * 4), c_i32(nq), c_i32(K_tot), c_i32(top_k), c_i32(0)],
            stream,
        )


def launch_sparse_index_direct(
    ctx: ExecContext, node: Node, engine: str,
    q: GpuTensor, k: GpuTensor, cu: GpuTensor | None, out: GpuTensor,
    T: int, H_q: int, H_k: int, H_per_k: int, H_pad: int,
    D_idx: int, d_pad: int, top_k: int, pool_size: int, n_docs: int,
    causal: int, act_mode: int, act_suf: str,
    w_ptr: int, doc_ids_ptr: int, fn_tk, stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    kp_beg_ptr, kp_end_ptr, kp_doc_ptr = 0, 0, 0
    k_src_ptr = k.ptr
    M_key = T
    if pool_size > 1:
        M_key = cdiv(T, pool_size) + n_docs
        kp_k = ctx.get_scratch(node.id, "kp_k")
        kp_beg = ctx.get_scratch(node.id, "kp_beg")
        kp_end = ctx.get_scratch(node.id, "kp_end")
        kp_doc = ctx.get_scratch(node.id, "kp_doc")
        drv.launch(
            ctx.get_csrc_fn(CU_IDX_META_QUANT, "mt_build_kpool_spans_kernel"),
            (cdiv(M_key, 256), 1, 1), (256, 1, 1),
            [c_ptr(cu.ptr if cu is not None else 0), c_ptr(kp_beg.ptr), c_ptr(kp_end.ptr), c_ptr(kp_doc.ptr), c_i32(T), c_i32(pool_size), c_i32(n_docs), c_i32(M_key)],
            stream,
        )
        fn_kp = ctx.get_csrc_fn(CU_IDX_KPOOL, "kpool_compress_fwd_kernel")
        for hk in range(H_k):
            drv.launch(
                fn_kp, (M_key, 1, 1), (256, 1, 1),
                [c_ptr(k.ptr), c_ptr(0), c_ptr(kp_beg.ptr), c_ptr(kp_end.ptr), c_ptr(kp_k.ptr + hk * M_key * D_idx * 2), c_ptr(0), c_i32(M_key), c_i32(D_idx), c_i32(0), c_i32(H_k), c_i32(hk)],
                stream,
            )
        k_src_ptr = kp_k.ptr
        kp_beg_ptr, kp_end_ptr, kp_doc_ptr = kp_beg.ptr, kp_end.ptr, kp_doc.ptr

    bq, bk = idx_chunk_sizes(T, M_key)
    scores_f16 = ctx.get_scratch(node.id, "scores_f16")
    scores_f32 = ctx.get_scratch(node.id, "scores_f32") if H_k > 1 else None
    vals_a, idx_a = ctx.get_scratch(node.id, "vals_a"), ctx.get_scratch(node.id, "idx_a")
    need_merge = bk < M_key
    vals_b = ctx.get_scratch(node.id, "vals_b") if need_merge else None
    idx_b = ctx.get_scratch(node.id, "idx_b") if need_merge else None
    k_doc_ptr = (kp_doc_ptr if pool_size > 1 else doc_ids_ptr) if doc_ids_ptr else 0
    _, tpc = idx_wpt_tpc(engine, d_pad, H_pad)

    if H_k == 1:
        _quant_direct_head(ctx, node.id, engine, q, k_src_ptr, T, H_q, H_per_k, H_pad, M_key, D_idx, d_pad, 0, 1, 0, stream)

    fn_sc = ctx.get_csrc_fn(idx_score_cu(engine), f"flash_dsa_scores_{engine}_d{d_pad}{act_suf}")
    q_key = "q_fp8" if engine == "mxfp8" else "q_fp4"
    k_key = "k_fp8" if engine == "mxfp8" else "k_fp4"

    for q0 in range(0, T, bq):
        q1 = min(T, q0 + bq)
        nq = q1 - q0
        k_limit = min(M_key, q1) if (causal and kp_beg_ptr == 0) else M_key
        has_prev = 0
        cur_v_ptr, cur_i_ptr = vals_a.ptr, idx_a.ptr
        nxt_v_ptr = vals_b.ptr if vals_b is not None else 0
        nxt_i_ptr = idx_b.ptr if idx_b is not None else 0

        for k0 in range(0, k_limit, bk):
            nk = min(bk, k_limit - k0)
            gx = cdiv(nq, tpc)
            gy = min(nk // 128, max(1, cdiv(SM121A_NUM_SMS * 4, max(1, gx)))) if (gx < SM121A_NUM_SMS * 4 and nk >= 256) else 1

            for hk in range(H_k):
                if H_k > 1:
                    k_hk_ptr = (k_src_ptr + hk * M_key * D_idx * 2) if (pool_size > 1) else k.ptr
                    k_hk_stride = 1 if (pool_size > 1) else H_k
                    k_hk_idx = 0 if (pool_size > 1) else hk
                    _quant_direct_head(
                        ctx, node.id, engine, q, k_hk_ptr,
                        T, H_q, H_per_k, H_pad, M_key, D_idx, d_pad,
                        hk * H_per_k, k_hk_stride, k_hk_idx, stream,
                    )

                q_buf, q_sf = ctx.get_scratch(node.id, q_key), ctx.get_scratch(node.id, "q_sf")
                k_buf, k_sf = ctx.get_scratch(node.id, k_key), ctx.get_scratch(node.id, "k_sf")
                sc_head = [c_ptr(q_buf.ptr), c_ptr(q_sf.ptr)]
                if engine == "sp4_nvfp4":
                    sc_head.append(c_ptr(ctx.get_scratch(node.id, "q_meta").ptr))
                sc_args = sc_head + [
                    c_ptr(k_buf.ptr), c_ptr(k_sf.ptr), c_ptr(w_ptr),
                    c_ptr(doc_ids_ptr), c_ptr(k_doc_ptr),
                    c_ptr(kp_end_ptr), c_ptr(kp_beg_ptr), c_ptr(0), c_ptr(scores_f16.ptr),
                    c_i32(T), c_i32(H_pad), c_i32(H_per_k), c_i32(H_q), c_i32(hk * H_per_k),
                    c_i32(M_key), c_i32(q0), c_i32(nq), c_i32(k0), c_i32(nk),
                    c_i32(causal), c_i32(act_mode),
                ]
                drv.launch(fn_sc, (gx, gy, 1), (256, 1, 1), sc_args, stream)

                if H_k > 1:
                    fn_acc = ctx.get_csrc_fn(CU_IDX_META_QUANT, "mt_gqa_accum_fp16_to_f32_kernel")
                    drv.launch(
                        fn_acc, (cdiv(nq * nk, 256), 1, 1), (256, 1, 1),
                        [c_ptr(scores_f16.ptr), c_ptr(scores_f32.ptr), c_i64(nq * nk), c_i32(1 if hk == 0 else 0)],
                        stream,
                    )

            if H_k > 1:
                fn_cl = ctx.get_csrc_fn(CU_IDX_META_QUANT, "mt_f32_clamp_to_fp16_kernel")
                drv.launch(
                    fn_cl, (cdiv(nq * nk, 256), 1, 1), (256, 1, 1),
                    [c_ptr(scores_f32.ptr), c_ptr(scores_f16.ptr), c_i64(nq * nk)],
                    stream,
                )

            is_last = (k0 + nk >= k_limit)
            dst_v_ptr = nxt_v_ptr if (has_prev and nxt_v_ptr) else cur_v_ptr
            dst_i_ptr = (out.ptr + q0 * top_k * 4) if is_last else (nxt_i_ptr if (has_prev and nxt_i_ptr) else cur_i_ptr)
            drv.launch(
                fn_tk, (nq, 1, 1), (256, 1, 1),
                [
                    c_ptr(scores_f16.ptr),
                    c_ptr(cur_v_ptr if has_prev else 0), c_ptr(cur_i_ptr if has_prev else 0),
                    c_ptr(dst_v_ptr), c_ptr(dst_i_ptr),
                    c_i32(nq), c_i32(nk), c_i32(top_k), c_i32(k0), c_i32(has_prev),
                ],
                stream,
            )
            if not is_last:
                if has_prev and nxt_v_ptr:
                    cur_v_ptr, nxt_v_ptr = nxt_v_ptr, cur_v_ptr
                    cur_i_ptr, nxt_i_ptr = nxt_i_ptr, cur_i_ptr
                has_prev = 1


def launch_sparse_index(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    pos, kws = extract_kw_tensors(node, ins)
    q, k = pos[0], pos[1]
    w_head = pos[2] if len(pos) > 2 else kws.get("w_head")
    cu = kws.get("cu_seqlens")

    T = q.shape[0]
    H_q = q.shape[1] if len(q.shape) == 3 else 1
    D_idx = q.shape[-1]
    H_k = k.shape[1] if len(k.shape) == 3 else 1
    H_per_k = H_q // H_k
    H_pad = cdiv(H_per_k, 16) * 16
    top_k = int(node.attrs.get("top_k", outs[0].shape[-1]))
    act_mode = resolve_idx_act(node)
    causal = 1 if bool(node.attrs.get("causal", True)) else 0
    engine, d_pad, pool_size, is_hire = resolve_idx_mode(node, D_idx)
    n_docs = (cu.shape[0] - 1) if cu is not None else 0

    doc_ids_ptr = 0
    if cu is not None:
        doc_ids = ctx.get_scratch(node.id, "doc_ids")
        ctx.drv.launch(
            ctx.get_csrc_fn(CU_IDX_META_QUANT, "mt_cu_seqlens_to_doc_ids"),
            (cdiv(T, 256), 1, 1), (256, 1, 1),
            [c_ptr(cu.ptr), c_ptr(doc_ids.ptr), c_i32(T), c_i32(n_docs)],
            stream,
        )
        doc_ids_ptr = doc_ids.ptr

    w_ptr = w_head.ptr if w_head is not None else 0
    act_suf = "_relu" if (act_mode == 0) else ""
    fn_tk = ctx.get_csrc_fn(CU_IDX_RADIX_TOPK, "radix_topk_merge_fp16_kernel")

    if is_hire and H_k == 1 and D_idx <= 128 and H_pad <= 64 and T > top_k * 2:
        launch_sparse_index_hire(
            ctx, node, q, k, cu, outs[0],
            T, H_q, H_pad, D_idx, d_pad, top_k, pool_size, n_docs,
            causal, act_mode, act_suf, w_ptr, doc_ids_ptr, fn_tk, stream,
        )
        return

    if is_hire:
        engine = "sp4_nvfp4" if D_idx >= 128 else "nvfp4"
        d_pad = 64 if (engine == "nvfp4" and D_idx <= 64) else (128 if D_idx <= 128 else 256)
        pool_size = 1

    launch_sparse_index_direct(
        ctx, node, engine, q, k, cu, outs[0],
        T, H_q, H_k, H_per_k, H_pad, D_idx, d_pad, top_k, pool_size, n_docs,
        causal, act_mode, act_suf, w_ptr, doc_ids_ptr, fn_tk, stream,
    )
