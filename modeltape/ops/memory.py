"""Thin SM121A launchers for residual/memory wrappers: mHC, AttnRes, PLE, and Engram."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, extract_bwd_parts
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor


def prepare_memory(ctx: ExecContext, node: Node) -> None:
    op = node.op
    if op == OpKind.BWD_MHC:
        n_dy = int(node.attrs["n_out_grads"])
        w_mix, w_out = node.inputs[n_dy + 2], node.inputs[n_dy + 3]
        ctx.alloc_scratch(node.id, "dM_f32", w_mix.shape, "f32")
        ctx.alloc_scratch(node.id, "dw_out_f32", w_out.shape, "f32")
    elif op == OpKind.BWD_ATTN_RES:
        n_dy = int(node.attrs["n_out_grads"])
        w_q = node.inputs[n_dy + 2]
        ctx.alloc_scratch(node.id, "dwq_f32", w_q.shape, "f32")
    elif op == OpKind.BWD_PLE:
        n_dy = int(node.attrs["n_out_grads"])
        _, _, w_ple, w_gate, w_proj = node.inputs[n_dy : n_dy + 5]
        ctx.alloc_scratch(node.id, "dw_ple_f32", w_ple.shape, "f32")
        ctx.alloc_scratch(node.id, "dw_gate_f32", w_gate.shape, "f32")
        ctx.alloc_scratch(node.id, "dw_proj_f32", w_proj.shape, "f32")
    elif op == OpKind.BWD_ENGRAM:
        n_dy = int(node.attrs["n_out_grads"])
        _, _, table, w_k, w_v = node.inputs[n_dy : n_dy + 5]
        ctx.alloc_scratch(node.id, "dtable_f32", table.shape, "f32")
        ctx.alloc_scratch(node.id, "dw_k_f32", w_k.shape, "f32")
        ctx.alloc_scratch(node.id, "dw_v_f32", w_v.shape, "f32")


def launch_memory(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    op = node.op
    drv = ctx.drv

    # --- mHC (DeepSeek-V4 Sinkhorn Hyper-Connections) ---
    if op == OpKind.MHC:
        streams, branch, w_mix, w_out = ins[0], ins[1], ins[2], ins[3]
        T, N, D = streams.shape
        iters = int(node.attrs.get("iters", 4))
        fn = ctx.get_csrc_fn("memory/wrappers.cu", "mt_mhc_fwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(streams.ptr), c_ptr(branch.ptr), c_ptr(w_mix.ptr), c_ptr(w_out.ptr),
                c_ptr(outs[0].ptr), c_i32(T), c_i32(N), c_i32(D), c_i32(iters),
            ],
            stream,
        )
        return

    if op == OpKind.BWD_MHC:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        streams, branch, w_mix, w_out = fwd_ins[0], fwd_ins[1], fwd_ins[2], fwd_ins[3]
        T, N, D = streams.shape
        iters = int(node.attrs.get("iters", 4))
        dM_f32 = ctx.get_scratch(node.id, "dM_f32")
        dw_out_f32 = ctx.get_scratch(node.id, "dw_out_f32")
        drv.memset_async(dM_f32.ptr, 0, dM_f32.nbytes, stream)
        drv.memset_async(dw_out_f32.ptr, 0, dw_out_f32.nbytes, stream)

        fn1 = ctx.get_csrc_fn("memory/wrappers.cu", "mt_mhc_bwd_data")
        drv.launch(
            fn1, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(streams.ptr), c_ptr(branch.ptr), c_ptr(w_mix.ptr), c_ptr(w_out.ptr),
                c_ptr(grad_map[0].ptr), c_ptr(grad_map[1].ptr), c_ptr(dM_f32.ptr), c_ptr(dw_out_f32.ptr),
                c_i32(T), c_i32(N), c_i32(D), c_i32(iters),
            ],
            stream,
        )
        fn2 = ctx.get_csrc_fn("memory/wrappers.cu", "mt_mhc_bwd_sinkhorn")
        drv.launch(
            fn2, (1, 1, 1), (1, 1, 1),
            [c_ptr(w_mix.ptr), c_ptr(dM_f32.ptr), c_ptr(grad_map[2].ptr), c_i32(N), c_i32(iters)],
            stream,
        )
        ctx.cast_f32_to_bf16(dw_out_f32, grad_map[3], stream)
        return

    # --- AttnRes (Kimi K3 Block Attention Residuals) ---
    if op == OpKind.ATTN_RES:
        x, bank, w_q = ins[0], ins[1], ins[2]
        T, D = x.shape
        M = bank.shape[1] if len(bank.shape) == 3 else 1
        eps = float(node.attrs.get("eps", 1e-6))
        fn = ctx.get_csrc_fn("memory/wrappers.cu", "mt_attn_res_fwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [c_ptr(x.ptr), c_ptr(bank.ptr), c_ptr(w_q.ptr), c_ptr(outs[0].ptr), c_i32(T), c_i32(M), c_i32(D), c_f32(eps)],
            stream,
        )
        return

    if op == OpKind.BWD_ATTN_RES:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        x, bank, w_q = fwd_ins[0], fwd_ins[1], fwd_ins[2]
        T, D = x.shape
        M = bank.shape[1] if len(bank.shape) == 3 else 1
        eps = float(node.attrs.get("eps", 1e-6))
        dwq_f32 = ctx.get_scratch(node.id, "dwq_f32")
        drv.memset_async(dwq_f32.ptr, 0, dwq_f32.nbytes, stream)
        fn = ctx.get_csrc_fn("memory/wrappers.cu", "mt_attn_res_bwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(bank.ptr), c_ptr(w_q.ptr),
                c_ptr(grad_map[0].ptr), c_ptr(grad_map[1].ptr), c_ptr(dwq_f32.ptr),
                c_i32(T), c_i32(M), c_i32(D), c_f32(eps),
            ],
            stream,
        )
        ctx.cast_f32_to_bf16(dwq_f32, grad_map[2], stream)
        return

    # --- PLE (Gemma 4 Per-Layer Embeddings) ---
    if op == OpKind.PLE:
        x, tokens, w_ple, w_gate, w_proj = ins[0], ins[1], ins[2], ins[3], ins[4]
        T, D = x.shape
        V, D_ple = w_ple.shape
        fn = ctx.get_csrc_fn("memory/wrappers.cu", "mt_ple_fwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(tokens.ptr), c_ptr(w_ple.ptr), c_ptr(w_gate.ptr), c_ptr(w_proj.ptr),
                c_ptr(outs[0].ptr), c_i32(T), c_i32(D), c_i32(V), c_i32(D_ple),
            ],
            stream,
            smem_bytes=(D + D_ple) * 4,
        )
        return

    if op == OpKind.BWD_PLE:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        x, tokens, w_ple, w_gate, w_proj = fwd_ins[0], fwd_ins[1], fwd_ins[2], fwd_ins[3], fwd_ins[4]
        T, D = x.shape
        V, D_ple = w_ple.shape
        dw_ple_f32 = ctx.get_scratch(node.id, "dw_ple_f32")
        dw_gate_f32 = ctx.get_scratch(node.id, "dw_gate_f32")
        dw_proj_f32 = ctx.get_scratch(node.id, "dw_proj_f32")
        for b in (dw_ple_f32, dw_gate_f32, dw_proj_f32):
            drv.memset_async(b.ptr, 0, b.nbytes, stream)
        fn = ctx.get_csrc_fn("memory/wrappers.cu", "mt_ple_bwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(tokens.ptr),
                c_ptr(w_ple.ptr), c_ptr(w_gate.ptr), c_ptr(w_proj.ptr),
                c_ptr(grad_map[0].ptr), c_ptr(dw_ple_f32.ptr), c_ptr(dw_gate_f32.ptr), c_ptr(dw_proj_f32.ptr),
                c_i32(T), c_i32(D), c_i32(V), c_i32(D_ple),
            ],
            stream,
            smem_bytes=(3 * D + 3 * D_ple) * 4,
        )
        ctx.cast_f32_to_bf16(dw_ple_f32, grad_map[2], stream)
        ctx.cast_f32_to_bf16(dw_gate_f32, grad_map[3], stream)
        ctx.cast_f32_to_bf16(dw_proj_f32, grad_map[4], stream)
        return

    # --- Engram (DeepSeek-V4 / Qwen 4 Conditional Hash N-Gram Memory) ---
    if op == OpKind.ENGRAM:
        x, tokens, table, w_k, w_v = ins[0], ins[1], ins[2], ins[3], ins[4]
        T, D = x.shape
        N_slots, D_e = table.shape
        n_hashes = int(node.attrs.get("n_hashes", 4))
        eps = float(node.attrs.get("eps", 1e-6))
        fn = ctx.get_csrc_fn("memory/wrappers.cu", "mt_engram_fwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(x.ptr), c_ptr(tokens.ptr), c_ptr(table.ptr), c_ptr(w_k.ptr), c_ptr(w_v.ptr),
                c_ptr(outs[0].ptr), c_i32(T), c_i32(D), c_i32(N_slots), c_i32(D_e), c_i32(n_hashes), c_f32(eps),
            ],
            stream,
            smem_bytes=(3 * D + D_e) * 4,
        )
        return

    if op == OpKind.BWD_ENGRAM:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        x, tokens, table, w_k, w_v = fwd_ins[0], fwd_ins[1], fwd_ins[2], fwd_ins[3], fwd_ins[4]
        T, D = x.shape
        N_slots, D_e = table.shape
        n_hashes = int(node.attrs.get("n_hashes", 4))
        eps = float(node.attrs.get("eps", 1e-6))
        dtable_f32 = ctx.get_scratch(node.id, "dtable_f32")
        dw_k_f32 = ctx.get_scratch(node.id, "dw_k_f32")
        dw_v_f32 = ctx.get_scratch(node.id, "dw_v_f32")
        for b in (dtable_f32, dw_k_f32, dw_v_f32):
            drv.memset_async(b.ptr, 0, b.nbytes, stream)
        fn = ctx.get_csrc_fn("memory/wrappers.cu", "mt_engram_bwd")
        drv.launch(
            fn, (T, 1, 1), (256, 1, 1),
            [
                c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(tokens.ptr),
                c_ptr(table.ptr), c_ptr(w_k.ptr), c_ptr(w_v.ptr),
                c_ptr(grad_map[0].ptr), c_ptr(dtable_f32.ptr), c_ptr(dw_k_f32.ptr), c_ptr(dw_v_f32.ptr),
                c_i32(T), c_i32(D), c_i32(N_slots), c_i32(D_e), c_i32(n_hashes), c_f32(eps),
            ],
            stream,
            smem_bytes=(4 * D + 2 * D_e) * 4,
        )
        ctx.cast_f32_to_bf16(dtable_f32, grad_map[2], stream)
        ctx.cast_f32_to_bf16(dw_k_f32, grad_map[3], stream)
        ctx.cast_f32_to_bf16(dw_v_f32, grad_map[4], stream)
        return

    raise NotImplementedError(f"launch_memory cannot handle {op}")
