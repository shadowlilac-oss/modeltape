"""Prepare & launch handlers for Engram (GPU CUDA-Graph & NVMe Direct Disk-Offload + Packed pos Sealing)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts, extract_kw_tensors
from modeltape.ops.memory._common import MEM_HMMA_CU, cast_f32_to_bf16_vec
from modeltape.ops.memory.nvme_store import _NVME_STORES, NvmeEngramStore
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

ENGRAM_CU = "memory/engram.cu"


def prepare_engram(ctx: ExecContext, node: Node) -> None:
    if node.op == OpKind.ENGRAM:
        x, _, table = node.inputs[0], node.inputs[1], node.inputs[2]
        T, D = x.shape
        N_slots, D_e = table.shape
        ctx.alloc_aux(node.outputs[0].id, "eng_e", (T, D_e), "bf16")
        ctx.alloc_aux(node.outputs[0].id, "eng_k", (T, D), "bf16")
        ctx.alloc_aux(node.outputs[0].id, "eng_v", (T, D), "bf16")
        ctx.alloc_aux(node.outputs[0].id, "eng_stats", (T, 4), "f32")
        ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_hash_gather_fwd")
        ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_gather_staged_fwd")
        ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_gate_res_fwd")
        ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_nt_res")
        if str(node.attrs.get("offload", "gpu")).lower() == "nvme":
            n_hashes = int(node.attrs.get("n_hashes", 4))
            disk_path = node.attrs.get("disk_path")
            cache_mb = int(node.attrs.get("disk_cache_mb", 32))
            io_threads = int(node.attrs.get("disk_io_threads", 16))
            key = (id(ctx), node.id)
            if key not in _NVME_STORES:
                _NVME_STORES[key] = NvmeEngramStore(
                    ctx.drv,
                    N_slots,
                    D_e,
                    T,
                    n_hashes,
                    disk_path=str(disk_path) if disk_path else None,
                    cache_mb=cache_mb,
                    io_threads=io_threads,
                )
        return

    n_dy = int(node.attrs["n_out_grads"])
    x, _, table, _, _ = node.inputs[n_dy : n_dy + 5]
    T, D = x.shape
    N_slots, D_e = table.shape
    ctx.alloc_scratch(node.id, "dk", (T, D), "bf16")
    ctx.alloc_scratch(node.id, "dv", (T, D), "bf16")
    ctx.alloc_scratch(node.id, "de", (T, D_e), "bf16")
    ctx.alloc_scratch(node.id, "dtable_f32", (N_slots, D_e), "f32")
    ctx.alloc_scratch(node.id, "e_fb", (T, D_e), "bf16")
    ctx.alloc_scratch(node.id, "k_fb", (T, D), "bf16")
    ctx.alloc_scratch(node.id, "v_fb", (T, D), "bf16")
    ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_hash_gather_fwd")
    ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_gate_res_bwd")
    ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_hash_scatter_bwd")
    ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_nt_res")
    ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_nn_dual")
    ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_tn")
    ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_cast_f32_to_bf16_vec")


def _launch_engram_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    pos_ins, kw_ins = extract_kw_tensors(node, ins)
    x, tokens, table, w_k, w_v = pos_ins[0], pos_ins[1], pos_ins[2], pos_ins[3], pos_ins[4]
    pos_t = kw_ins.get("pos") or (pos_ins[5] if len(pos_ins) > 5 else None)
    pos_ptr = pos_t.ptr if pos_t is not None else 0
    T, D = x.shape
    N_slots, D_e = table.shape
    n_hashes = int(node.attrs.get("n_hashes", 4))
    eps = float(node.attrs.get("eps", 1e-6))
    offload = str(node.attrs.get("offload", "gpu")).lower()

    e_t = ctx.get_aux(node.outputs[0].id, "eng_e")
    k_t = ctx.get_aux(node.outputs[0].id, "eng_k")
    v_t = ctx.get_aux(node.outputs[0].id, "eng_v")
    st_t = ctx.get_aux(node.outputs[0].id, "eng_stats")

    if offload == "nvme":
        store = _NVME_STORES.get((id(ctx), node.id))
        if store is None:
            store = NvmeEngramStore(
                drv,
                N_slots,
                D_e,
                T,
                n_hashes,
                disk_path=node.attrs.get("disk_path"),
                cache_mb=int(node.attrs.get("disk_cache_mb", 32)),
                io_threads=int(node.attrs.get("disk_io_threads", 16)),
            )
            _NVME_STORES[(id(ctx), node.id)] = store
        inv_ptr, staged_ptr, _ = store.stage_for_tokens(tokens, table, stream, pos_gpu=pos_t)
        fn_g = ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_gather_staged_fwd")
        drv.launch(
            fn_g,
            (T, 1, 1),
            (32, 1, 1),
            [c_ptr(inv_ptr), c_ptr(staged_ptr), c_ptr(e_t.ptr), c_i32(T), c_i32(D_e), c_i32(n_hashes)],
            stream,
        )
    else:
        fn_g = ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_hash_gather_fwd")
        drv.launch(
            fn_g,
            (T, 1, 1),
            (32, 1, 1),
            [
                c_ptr(tokens.ptr), c_ptr(pos_ptr), c_ptr(table.ptr), c_ptr(e_t.ptr),
                c_i32(T), c_i32(N_slots), c_i32(D_e), c_i32(n_hashes),
            ],
            stream,
        )

    fn_nt = ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_nt_res")
    drv.launch(
        fn_nt,
        (cdiv(D, 64), cdiv(T, 128), 1),
        (256, 1, 1),
        [c_ptr(e_t.ptr), c_ptr(w_k.ptr), c_ptr(0), c_ptr(k_t.ptr), c_i32(T), c_i32(D), c_i32(D_e)],
        stream,
    )
    drv.launch(
        fn_nt,
        (cdiv(D, 64), cdiv(T, 128), 1),
        (256, 1, 1),
        [c_ptr(e_t.ptr), c_ptr(w_v.ptr), c_ptr(0), c_ptr(v_t.ptr), c_i32(T), c_i32(D), c_i32(D_e)],
        stream,
    )
    fn_gate = ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_gate_res_fwd")
    drv.launch(
        fn_gate,
        (T, 1, 1),
        (256, 1, 1),
        [
            c_ptr(x.ptr), c_ptr(k_t.ptr), c_ptr(v_t.ptr), c_ptr(outs[0].ptr),
            c_ptr(st_t.ptr), c_i32(T), c_i32(D), c_f32(eps),
        ],
        stream,
    )


def _launch_engram_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    kw_names = node.attrs.get("_kw_tensors", ())
    n_kw = len(kw_names)
    if n_kw > 0:
        pos_fwd_ins = fwd_ins[: len(fwd_ins) - n_kw]
        kw_fwd_ins = dict(zip(kw_names, fwd_ins[len(fwd_ins) - n_kw :]))
    else:
        pos_fwd_ins = fwd_ins
        kw_fwd_ins = {}
    x, tokens, table, w_k, w_v = pos_fwd_ins[0], pos_fwd_ins[1], pos_fwd_ins[2], pos_fwd_ins[3], pos_fwd_ins[4]
    pos_t = kw_fwd_ins.get("pos") or (pos_fwd_ins[5] if len(pos_fwd_ins) > 5 else None)
    pos_ptr = pos_t.ptr if pos_t is not None else 0
    T, D = x.shape
    N_slots, D_e = table.shape
    n_hashes = int(node.attrs.get("n_hashes", 4))
    eps = float(node.attrs.get("eps", 1e-6))

    e_t = ctx.aux.get((fwd_out_ids[0], "eng_e")) if fwd_out_ids else None
    k_t = ctx.aux.get((fwd_out_ids[0], "eng_k")) if fwd_out_ids else None
    v_t = ctx.aux.get((fwd_out_ids[0], "eng_v")) if fwd_out_ids else None
    st_t = ctx.aux.get((fwd_out_ids[0], "eng_stats")) if fwd_out_ids else None
    if e_t is None or k_t is None or v_t is None:
        e_t = ctx.get_scratch(node.id, "e_fb")
        k_t = ctx.get_scratch(node.id, "k_fb")
        v_t = ctx.get_scratch(node.id, "v_fb")
        fn_g = ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_hash_gather_fwd")
        drv.launch(
            fn_g,
            (T, 1, 1),
            (32, 1, 1),
            [
                c_ptr(tokens.ptr), c_ptr(pos_ptr), c_ptr(table.ptr), c_ptr(e_t.ptr),
                c_i32(T), c_i32(N_slots), c_i32(D_e), c_i32(n_hashes),
            ],
            stream,
        )
        fn_nt = ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_nt_res")
        drv.launch(
            fn_nt,
            (cdiv(D, 64), cdiv(T, 128), 1),
            (256, 1, 1),
            [c_ptr(e_t.ptr), c_ptr(w_k.ptr), c_ptr(0), c_ptr(k_t.ptr), c_i32(T), c_i32(D), c_i32(D_e)],
            stream,
        )
        drv.launch(
            fn_nt,
            (cdiv(D, 64), cdiv(T, 128), 1),
            (256, 1, 1),
            [c_ptr(e_t.ptr), c_ptr(w_v.ptr), c_ptr(0), c_ptr(v_t.ptr), c_i32(T), c_i32(D), c_i32(D_e)],
            stream,
        )
        st_ptr = 0
    else:
        st_ptr = st_t.ptr if st_t is not None else 0

    dk = ctx.get_scratch(node.id, "dk")
    dv = ctx.get_scratch(node.id, "dv")
    de = ctx.get_scratch(node.id, "de")
    dtable_f32 = ctx.get_scratch(node.id, "dtable_f32")
    drv.memset_async(dtable_f32.ptr, 0, dtable_f32.nbytes, stream)

    fn_gb = ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_gate_res_bwd")
    drv.launch(
        fn_gb,
        (T, 1, 1),
        (256, 1, 1),
        [
            c_ptr(dys[0].ptr), c_ptr(x.ptr), c_ptr(k_t.ptr), c_ptr(v_t.ptr), c_ptr(st_ptr),
            c_ptr(grad_map[0].ptr), c_ptr(dk.ptr), c_ptr(dv.ptr),
            c_i32(T), c_i32(D), c_f32(eps),
        ],
        stream,
    )
    fn_dual = ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_nn_dual")
    drv.launch(
        fn_dual,
        (cdiv(D_e, 64), cdiv(T, 128), 1),
        (256, 1, 1),
        [
            c_ptr(dk.ptr), c_ptr(w_k.ptr), c_ptr(dv.ptr), c_ptr(w_v.ptr),
            c_ptr(de.ptr), c_i32(T), c_i32(D_e), c_i32(D),
        ],
        stream,
    )
    fn_tn = ctx.get_csrc_fn(MEM_HMMA_CU, "mt_mem_hmma_tn")
    drv.launch(
        fn_tn,
        (cdiv(D_e, 64), cdiv(D, 128), 1),
        (256, 1, 1),
        [c_ptr(dk.ptr), c_ptr(e_t.ptr), c_ptr(grad_map[3].ptr), c_i32(D), c_i32(D_e), c_i32(T)],
        stream,
    )
    drv.launch(
        fn_tn,
        (cdiv(D_e, 64), cdiv(D, 128), 1),
        (256, 1, 1),
        [c_ptr(dv.ptr), c_ptr(e_t.ptr), c_ptr(grad_map[4].ptr), c_i32(D), c_i32(D_e), c_i32(T)],
        stream,
    )
    fn_sc = ctx.get_csrc_fn(ENGRAM_CU, "mt_engram_hash_scatter_bwd")
    drv.launch(
        fn_sc,
        (T, 1, 1),
        (32, 1, 1),
        [
            c_ptr(de.ptr), c_ptr(tokens.ptr), c_ptr(pos_ptr), c_ptr(0), c_ptr(dtable_f32.ptr),
            c_i32(T), c_i32(N_slots), c_i32(D_e), c_i32(n_hashes),
        ],
        stream,
    )
    cast_f32_to_bf16_vec(ctx, dtable_f32, grad_map[2], stream)


def launch_engram(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if node.op == OpKind.ENGRAM:
        _launch_engram_fwd(ctx, node, ins, outs, stream)
    else:
        _launch_engram_bwd(ctx, node, ins, outs, stream)
