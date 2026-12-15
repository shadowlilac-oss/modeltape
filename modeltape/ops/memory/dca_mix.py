"""Prepare & launch handlers for DeepCrossAttention (DCA / GRN-v3, arXiv:2502.06785).

Supports both scalar static weights `b: [K]` / `[M, K]` (GRN-v1 + ReLU input gate) and
exact per-channel weights `b: [K, D]` / `[M, K, D]` (GRN-v2/v3, Table 7 of arXiv:2502.06785).
"""

from __future__ import annotations

import ctypes
import struct

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

DCA_MIX_CU = "memory/dca_mix.cu"
_DCA_FWD_CTAS = 192
_DCA_PER_CH_CTAS = 96
_DCA_SMEM_DB_LIMIT = 48 * 1024


def _dca_meta(node: Node, n_fwd_ins: int) -> tuple[int, list[int], int, bool]:
    K = int(node.attrs.get("dca_k", max(1, n_fwd_ins - 2)))
    counts = [int(c) for c in node.attrs.get("dca_head_counts", [int(node.attrs.get("dca_heads", 1))])]
    b_per_ch = bool(node.attrs.get("dca_b_per_channel", False))
    return K, counts, sum(counts), b_per_ch


def _expand_wb_ptrs(
    fwd_ins: list[GpuTensor], K: int, counts: list[int], D: int, b_per_ch: bool
) -> tuple[list[int], list[int]]:
    G = len(counts)
    b_head_bytes = (K * D * 2) if b_per_ch else (K * 2)
    w_ptrs: list[int] = []
    b_ptrs: list[int] = []
    for g_idx, cnt in enumerate(counts):
        wg = fwd_ins[K + g_idx]
        bg = fwd_ins[K + G + g_idx]
        for r in range(cnt):
            w_ptrs.append(wg.ptr + r * D * 2)
            b_ptrs.append(bg.ptr + r * b_head_bytes)
    return w_ptrs, b_ptrs


def _sync_ptr_table(
    ctx: ExecContext, node_id: int, tag: str, ptrs: list[int], stream: ctypes.c_void_p
) -> GpuTensor:
    t = ctx.get_scratch(node_id, tag)
    key = tuple(ptrs)
    prev = getattr(t, "_cached_ptrs", None)
    if prev != key:
        if prev is not None:
            ctx.drv.stream_sync(stream)
        ctx.drv.memcpy_h2d(t.ptr, struct.pack(f"<{len(ptrs)}Q", *ptrs))
        t._cached_ptrs = key  # type: ignore[attr-defined]
    return t


def _ensure_shared_db_part(ctx: ExecContext, need_elems: int) -> GpuTensor:
    key = (-1, "dca_db_part")
    cur = ctx.scratch.get(key)
    if cur is None or cur.numel < need_elems:
        if cur is not None:
            cur.free()
        ctx.scratch[key] = GpuTensor.alloc((need_elems,), "f32", name="scr_dca_db_part", zero=False)
    return ctx.scratch[key]


def _cast_f32_slice_to_bf16(
    ctx: ExecContext, src_ptr: int, dst: GpuTensor, stream: ctypes.c_void_p
) -> None:
    n = dst.numel
    fn = ctx.get_csrc_fn("core/basic_ops.cu", "mt_cast_f32_to_bf16")
    ctx.drv.launch(
        fn, (cdiv(n, 256), 1, 1), (256, 1, 1),
        [c_ptr(src_ptr), c_ptr(dst.ptr), c_i64(n)],
        stream,
    )


def prepare_dca_mix(ctx: ExecContext, node: Node) -> None:
    if node.op == OpKind.DCA_MIX:
        K, _, M, _ = _dca_meta(node, len(node.inputs))
        T, D = node.inputs[0].shape
        ctx.alloc_aux(node.outputs[0].id, "dca_z", (T, M, K), "f32")
        ctx.alloc_scratch(node.id, "h_ptrs", (K * 8,), "u8")
        ctx.alloc_scratch(node.id, "w_ptrs", (M * 8,), "u8")
        ctx.alloc_scratch(node.id, "b_ptrs", (M * 8,), "u8")
        ctx.alloc_scratch(node.id, "y_ptrs", (M * 8,), "u8")
        if M == 1 and (D % 16 == 0) and D <= 4096:
            ctx.get_csrc_fn(DCA_MIX_CU, "mt_dca_mix_fwd_m1")
        elif M == 3 and (D % 16 == 0) and D <= 4096:
            ctx.get_csrc_fn(DCA_MIX_CU, "mt_dca_mix_fwd_m3")
        else:
            ctx.get_csrc_fn(DCA_MIX_CU, "mt_dca_mix_fwd_general")
        return

    n_dy = int(node.attrs["n_out_grads"])
    n_in = int(node.attrs["n_fwd_ins"])
    K, _, M, b_per_ch = _dca_meta(node, n_in)
    T, D = node.inputs[n_dy].shape
    ctx.alloc_scratch(node.id, "dy_ptrs", (M * 8,), "u8")
    ctx.alloc_scratch(node.id, "h_ptrs", (K * 8,), "u8")
    ctx.alloc_scratch(node.id, "w_ptrs", (M * 8,), "u8")
    ctx.alloc_scratch(node.id, "b_ptrs", (M * 8,), "u8")
    ctx.alloc_scratch(node.id, "dh_ptrs", (K * 8,), "u8")
    ctx.alloc_scratch(node.id, "dw_f32", (M * D,), "f32")
    ctx.alloc_scratch(node.id, "db_f32", (M * K * D,) if b_per_ch else (M * K,), "f32")
    use_smem_db = b_per_ch and (M * (D + K * D) * 4 <= _DCA_SMEM_DB_LIMIT)
    smem_fast = (M * (D + K * D) * 4) if use_smem_db else ((M * D * 4) if b_per_ch else (M * (D + K) * 4))
    use_fast = (M in (1, 3)) and (D % 16 == 0) and (D <= 4096) and (smem_fast <= 65536)
    if use_fast:
        if b_per_ch and not use_smem_db:
            _ensure_shared_db_part(ctx, min(T, _DCA_PER_CH_CTAS) * M * K * D)
        ctx.get_csrc_fn(DCA_MIX_CU, "mt_dca_mix_bwd_m1" if M == 1 else "mt_dca_mix_bwd_m3")
    else:
        ctx.get_csrc_fn(DCA_MIX_CU, "mt_dca_mix_bwd_general")
    ctx.get_csrc_fn("core/basic_ops.cu", "mt_cast_f32_to_bf16")


def launch_dca_mix(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    if node.op == OpKind.DCA_MIX:
        K, counts, M, b_per_ch = _dca_meta(node, len(ins))
        T, D = ins[0].shape
        h_ptrs = _sync_ptr_table(ctx, node.id, "h_ptrs", [ins[k].ptr for k in range(K)], stream)
        w_list, b_list = _expand_wb_ptrs(ins, K, counts, D, b_per_ch)
        w_ptrs = _sync_ptr_table(ctx, node.id, "w_ptrs", w_list, stream)
        b_ptrs = _sync_ptr_table(ctx, node.id, "b_ptrs", b_list, stream)
        y_ptrs = _sync_ptr_table(ctx, node.id, "y_ptrs", [outs[m].ptr for m in range(M)], stream)
        z_t = ctx.aux.get((node.outputs[0].id, "dca_z"))
        z_ptr = z_t.ptr if z_t is not None else 0

        if M in (1, 3) and (D % 16 == 0) and D <= 4096:
            fn = ctx.get_csrc_fn(DCA_MIX_CU, "mt_dca_mix_fwd_m1" if M == 1 else "mt_dca_mix_fwd_m3")
            drv.launch(
                fn, (min(T, _DCA_FWD_CTAS), 1, 1), (256, 1, 1),
                [
                    c_ptr(h_ptrs.ptr), c_ptr(w_ptrs.ptr), c_ptr(b_ptrs.ptr), c_ptr(y_ptrs.ptr),
                    c_ptr(z_ptr), c_i32(T), c_i32(K), c_i32(D), c_i32(1 if b_per_ch else 0),
                ],
                stream,
            )
        else:
            fn = ctx.get_csrc_fn(DCA_MIX_CU, "mt_dca_mix_fwd_general")
            drv.launch(
                fn, (T, M, 1), (256, 1, 1),
                [
                    c_ptr(h_ptrs.ptr), c_ptr(w_ptrs.ptr), c_ptr(b_ptrs.ptr), c_ptr(y_ptrs.ptr),
                    c_ptr(z_ptr), c_i32(T), c_i32(M), c_i32(K), c_i32(D), c_i32(1 if b_per_ch else 0),
                ],
                stream,
                smem_bytes=max(16, K * 4),
            )
        return

    dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
    K, counts, M, b_per_ch = _dca_meta(node, len(fwd_ins))
    G = len(counts)
    T, D = fwd_ins[0].shape

    dy_ptrs = _sync_ptr_table(ctx, node.id, "dy_ptrs", [dys[m].ptr for m in range(M)], stream)
    h_ptrs = _sync_ptr_table(ctx, node.id, "h_ptrs", [fwd_ins[k].ptr for k in range(K)], stream)
    w_list, b_list = _expand_wb_ptrs(fwd_ins, K, counts, D, b_per_ch)
    w_ptrs = _sync_ptr_table(ctx, node.id, "w_ptrs", w_list, stream)
    b_ptrs = _sync_ptr_table(ctx, node.id, "b_ptrs", b_list, stream)
    accum_ks = {int(k) for k in node.attrs.get("_dca_accum_ks", ())}
    dh_ptrs = _sync_ptr_table(
        ctx,
        node.id,
        "dh_ptrs",
        [((grad_map[k].ptr | 1) if k in accum_ks else grad_map[k].ptr) if k in grad_map else 0 for k in range(K)],
        stream,
    )

    dw_f32 = ctx.get_scratch(node.id, "dw_f32")
    db_f32 = ctx.get_scratch(node.id, "db_f32")
    need_dw = any((K + g) in grad_map for g in range(G))
    need_db = any((K + G + g) in grad_map for g in range(G))
    if need_dw:
        drv.memset_async(dw_f32.ptr, 0, dw_f32.nbytes, stream)
    if need_db:
        drv.memset_async(db_f32.ptr, 0, db_f32.nbytes, stream)

    fwd_out_id = int(node.attrs["dca_fwd_out_id"])
    z_t = ctx.aux.get((fwd_out_id, "dca_z"))
    assert z_t is not None, f"Missing saved dca_z aux buffer for BWD_DCA_MIX node {node.id}"

    use_smem_db = b_per_ch and (M * (D + K * D) * 4 <= _DCA_SMEM_DB_LIMIT)
    smem_fast = (M * (D + K * D) * 4) if use_smem_db else ((M * D * 4) if b_per_ch else (M * (D + K) * 4))
    use_fast = (M in (1, 3)) and (D % 16 == 0) and (D <= 4096) and (smem_fast <= 65536)
    if use_fast:
        fn = ctx.get_csrc_fn(DCA_MIX_CU, "mt_dca_mix_bwd_m1" if M == 1 else "mt_dca_mix_bwd_m3")
        ctas = min(T, _DCA_PER_CH_CTAS) if (b_per_ch and not use_smem_db) else min(T, 128)
        db_part_ptr = ctx.scratch[(-1, "dca_db_part")].ptr if (b_per_ch and need_db and not use_smem_db) else 0
        drv.launch(
            fn, (ctas, 1, 1), (256, 1, 1),
            [
                c_ptr(dy_ptrs.ptr), c_ptr(h_ptrs.ptr), c_ptr(w_ptrs.ptr), c_ptr(b_ptrs.ptr),
                c_ptr(z_t.ptr), c_ptr(dh_ptrs.ptr),
                c_ptr(dw_f32.ptr if need_dw else 0), c_ptr(db_f32.ptr if need_db else 0),
                c_ptr(db_part_ptr),
                c_i32(T), c_i32(K), c_i32(D), c_i32(1 if b_per_ch else 0),
            ],
            stream,
            smem_bytes=smem_fast,
        )
    else:
        fn = ctx.get_csrc_fn(DCA_MIX_CU, "mt_dca_mix_bwd_general")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(dy_ptrs.ptr), c_ptr(h_ptrs.ptr), c_ptr(w_ptrs.ptr), c_ptr(b_ptrs.ptr),
                c_ptr(z_t.ptr), c_ptr(dh_ptrs.ptr),
                c_ptr(dw_f32.ptr if need_dw else 0), c_ptr(db_f32.ptr if need_db else 0),
                c_i32(T), c_i32(M), c_i32(K), c_i32(D), c_i32(1 if b_per_ch else 0),
            ],
            stream,
            smem_bytes=max(16, 2 * M * 4),
        )

    db_head_f32_bytes = (K * D * 4) if b_per_ch else (K * 4)
    head_off = 0
    for g_idx, cnt in enumerate(counts):
        dw_dst = grad_map.get(K + g_idx)
        if dw_dst is not None:
            _cast_f32_slice_to_bf16(ctx, dw_f32.ptr + head_off * D * 4, dw_dst, stream)
        db_dst = grad_map.get(K + G + g_idx)
        if db_dst is not None:
            _cast_f32_slice_to_bf16(ctx, db_f32.ptr + head_off * db_head_f32_bytes, db_dst, stream)
        head_off += cnt
