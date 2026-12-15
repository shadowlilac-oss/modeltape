"""Zero-allocation SM121A forward launchers for GDN / KDA / SSD chunkwise linear attention."""

from __future__ import annotations

import ctypes
from typing import Any

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv, extract_kw_tensors
from modeltape.ops.linear_attn.config import (
    CU_FWD_OUT,
    CU_FWD_SCAN,
    CU_SEG_SCAN,
    CU_WY_PREP,
    IO_B_BF16,
    IO_G_BF16,
    la_config,
)
from modeltape.ops.linear_attn.smem_alloc import (
    get_shared,
    smem_fwd_o,
    smem_state_scan,
    smem_wy_prep,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor


def _launch_fwd_meta(
    ctx: ExecContext,
    cfg: dict[str, Any],
    cu: GpuTensor,
    cu_t: GpuTensor,
    dco_t: GpuTensor,
    cs_t: GpuTensor,
    cl_t: GpuTensor,
    seg_cu_t: GpuTensor | None,
    seg_co_t: GpuTensor | None,
    doc_so_t: GpuTensor | None,
    stream: ctypes.c_void_p,
) -> None:
    fn_meta = ctx.get_csrc_fn(CU_SEG_SCAN, "mt_build_chunk_meta_kernel")
    ctx.drv.launch(
        fn_meta, (1, 1, 1), (128, 1, 1),
        [
            c_ptr(cu.ptr), c_ptr(cu_t.ptr), c_ptr(dco_t.ptr), c_ptr(cs_t.ptr), c_ptr(cl_t.ptr),
            c_ptr(seg_cu_t.ptr if seg_cu_t is not None else 0),
            c_ptr(seg_co_t.ptr if seg_co_t is not None else 0),
            c_ptr(doc_so_t.ptr if doc_so_t is not None else 0),
            c_i32(cfg["n_docs"]), c_i32(cfg["max_chunks"]), c_i32(1 if cu.dtype == "i64" else 0),
            c_i32(cfg["max_segs"] if cfg["use_par_scan"] else 0),
            c_i32(cfg["p_target"]), c_i32(cfg["min_ch_per_seg"]),
        ],
        stream,
    )


def _launch_fwd_scan_parallel(
    ctx: ExecContext,
    cfg: dict[str, Any],
    fn_f2: ctypes.c_void_p,
    smem_f2: int,
    k: GpuTensor,
    v: GpuTensor,
    g: GpuTensor | None,
    b_ssd_ptr: int,
    A_log: GpuTensor | None,
    dt_bias: GpuTensor | None,
    init_state: GpuTensor | None,
    final_state: GpuTensor | None,
    k_rstd: GpuTensor | None,
    w_d: GpuTensor | None,
    w_s: GpuTensor | None,
    u_d: GpuTensor | None,
    u_s: GpuTensor | None,
    v_new_d: GpuTensor | None,
    v_new_s: GpuTensor | None,
    h_ckpt_d: GpuTensor,
    h_ckpt_s: GpuTensor | None,
    seg_cu_t: GpuTensor,
    seg_co_t: GpuTensor,
    doc_so_t: GpuTensor,
    M_seg_t: GpuTensor | None,
    seg_g_tot_t: GpuTensor | None,
    io_flags: int,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    mode_id, dk_max = cfg["mode_id"], cfg["dk_max"]
    H_k, H_v, D_k, D_v = cfg["H_k"], cfg["H_v"], cfg["D_k"], cfg["D_v"]
    v_tiles, n_docs, max_segs = cfg["v_tiles"], cfg["n_docs"], cfg["max_segs"]

    # Level 1a: Exact segment transitions
    if mode_id == 0:
        fn_m = ctx.get_csrc_fn(CU_SEG_SCAN, f"gdn_seg_M_dk{dk_max}")
        k_tiles_m = cdiv(D_k, 32)
        drv.launch(
            fn_m, (k_tiles_m * H_v, max_segs, 1), (128, 1, 1),
            [
                c_ptr(k.ptr), c_ptr(w_d.ptr), c_ptr(w_s.ptr if w_s is not None else 0),
                c_ptr(g.ptr if g is not None else 0),
                c_ptr(A_log.ptr if A_log is not None else 0),
                c_ptr(dt_bias.ptr if dt_bias is not None else 0),
                c_ptr(k_rstd.ptr if k_rstd is not None else 0),
                c_ptr(seg_cu_t.ptr), c_ptr(seg_cu_t.ptr + 8),
                c_ptr(M_seg_t.ptr),
                c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(cfg["use_gate_in_kernel"]), c_i32(io_flags),
            ],
            stream,
            smem_bytes=smem_state_scan(0, dk_max, 32),
        )
    else:
        fn_gt = ctx.get_csrc_fn(CU_SEG_SCAN, "ssd_seg_gtot_kernel")
        drv.launch(
            fn_gt, (max_segs, H_v, 1), (128, 1, 1),
            [
                c_ptr(g.ptr if g is not None else 0),
                c_ptr(A_log.ptr if A_log is not None else 0),
                c_ptr(dt_bias.ptr if dt_bias is not None else 0),
                c_ptr(seg_cu_t.ptr), c_ptr(seg_cu_t.ptr + 8),
                c_ptr(seg_g_tot_t.ptr),
                c_i32(H_v), c_i32(cfg["use_gate_in_kernel"]), c_i32(io_flags),
            ],
            stream,
        )

    # Level 1b: Parallel local segment summary B_seg
    seg_B = get_shared(ctx, -2, "la_seg_BD", (max_segs, H_v, D_k, D_v), "f32")
    drv.launch(
        fn_f2, (v_tiles * H_v, max_segs, 1), (128, 1, 1),
        [
            c_ptr(k.ptr), c_ptr(0),
            c_ptr(w_d.ptr if w_d is not None else 0), c_ptr(w_s.ptr if w_s is not None else 0),
            c_ptr(u_d.ptr if mode_id != 2 else v.ptr),
            c_ptr(u_s.ptr if (mode_id != 2 and u_s is not None) else 0),
            c_ptr(g.ptr if g is not None else 0), c_ptr(b_ssd_ptr),
            c_ptr(A_log.ptr if A_log is not None else 0),
            c_ptr(dt_bias.ptr if dt_bias is not None else 0),
            c_ptr(0),
            c_ptr(k_rstd.ptr if (mode_id == 0 and k_rstd is not None) else 0),
            c_ptr(k_rstd.ptr if (mode_id == 2 and k_rstd is not None) else 0),
            c_ptr(seg_cu_t.ptr), c_ptr(seg_co_t.ptr),
            c_ptr(0), c_ptr(0), c_ptr(seg_B.ptr), c_ptr(0), c_ptr(0),
            c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
            c_i32(cfg["use_l2"]), c_i32(cfg["use_gate_in_kernel"]),
            c_i32(cfg["ckpt_mxfp8"]), c_i32(io_flags),
        ],
        stream,
        smem_bytes=smem_f2,
    )

    # Level 2: Exact FP32 segment combine -> seg_S_in + final_state
    seg_S_in = get_shared(ctx, -2, "la_seg_Sin", (max_segs, H_v, D_k, D_v), "f32")
    fn_comb = ctx.get_csrc_fn(CU_SEG_SCAN, "linear_seg_combine_kernel")
    drv.launch(
        fn_comb, (cdiv(D_v, 32) * H_v, n_docs, 1), (128, 1, 1),
        [
            c_ptr(M_seg_t.ptr if M_seg_t is not None else 0),
            c_ptr(seg_g_tot_t.ptr if seg_g_tot_t is not None else 0),
            c_ptr(seg_B.ptr),
            c_ptr(init_state.ptr if init_state is not None else 0),
            c_ptr(doc_so_t.ptr), c_ptr(seg_S_in.ptr),
            c_ptr(final_state.ptr if final_state is not None else 0),
            c_i32(H_v), c_i32(D_k), c_i32(D_v), c_i32(0),
        ],
        stream,
        smem_bytes=2 * D_k * 32 * 4,
    )

    # Level 3: Parallel chunk scan from exact seg_S_in -> h_ckpt & v_new
    drv.launch(
        fn_f2, (v_tiles * H_v, max_segs, 1), (128, 1, 1),
        [
            c_ptr(k.ptr), c_ptr(0),
            c_ptr(w_d.ptr if w_d is not None else 0), c_ptr(w_s.ptr if w_s is not None else 0),
            c_ptr(u_d.ptr if mode_id != 2 else v.ptr),
            c_ptr(u_s.ptr if (mode_id != 2 and u_s is not None) else 0),
            c_ptr(g.ptr if g is not None else 0), c_ptr(b_ssd_ptr),
            c_ptr(A_log.ptr if A_log is not None else 0),
            c_ptr(dt_bias.ptr if dt_bias is not None else 0),
            c_ptr(seg_S_in.ptr),
            c_ptr(k_rstd.ptr if (mode_id == 0 and k_rstd is not None) else 0),
            c_ptr(0),
            c_ptr(seg_cu_t.ptr), c_ptr(seg_co_t.ptr),
            c_ptr(v_new_d.ptr if v_new_d is not None else 0),
            c_ptr(v_new_s.ptr if v_new_s is not None else 0),
            c_ptr(0), c_ptr(h_ckpt_d.ptr),
            c_ptr(h_ckpt_s.ptr if h_ckpt_s is not None else 0),
            c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
            c_i32(cfg["use_l2"]), c_i32(cfg["use_gate_in_kernel"]),
            c_i32(cfg["ckpt_mxfp8"]), c_i32(io_flags),
        ],
        stream,
        smem_bytes=smem_f2,
    )


def launch_recurrence_fwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    pos, kws = extract_kw_tensors(node, ins)
    cfg = la_config(node, pos, kws)
    mode_l, mode_id = cfg["mode_l"], cfg["mode_id"]
    dk_max, bv, v_tiles = cfg["dk_max"], cfg["bv"], cfg["v_tiles"]
    T_total, H_k, H_v, D_k, D_v = cfg["T_total"], cfg["H_k"], cfg["H_v"], cfg["D_k"], cfg["D_v"]
    n_docs, max_chunks = cfg["n_docs"], cfg["max_chunks"]
    compact_io, ckpt_mxfp8, prec = cfg["compact_io"], cfg["ckpt_mxfp8"], cfg["prec"]
    need_bwd = node.recompute_group is None
    out_id = node.outputs[0].id

    q, k, v = pos[0], pos[1], pos[2]
    g = pos[3] if len(pos) > 3 else kws.get("g")
    beta = pos[4] if len(pos) > 4 else kws.get("beta")
    cu = kws.get("cu_seqlens")
    A_log = kws.get("A_log")
    dt_bias = kws.get("dt_bias")
    init_state = kws.get("initial_state")
    o_out = outs[0]
    final_state = outs[1] if len(outs) > 1 else None

    io_flags = (IO_G_BF16 if (g is not None and g.dtype == "bf16") else 0) | (
        IO_B_BF16 if (beta is not None and beta.dtype == "bf16") else 0
    )

    def get_buf(tag: str, shape: tuple[int, ...], dtype: str) -> GpuTensor:
        if need_bwd:
            return ctx.get_aux(out_id, tag)
        return get_shared(ctx, -2, f"laf_{tag}", shape, dtype)

    def get_compact(name: str, prefix: tuple[int, ...], D: int) -> tuple[GpuTensor, GpuTensor | None]:
        if not compact_io:
            return get_buf(name, (*prefix, D), "bf16"), None
        d_pad32 = (D + 31) & ~31
        return get_buf(f"{name}_d", (*prefix, d_pad32), "u8"), get_buf(f"{name}_s", (*prefix, d_pad32 >> 5), "u8")

    cu_t = get_buf("cu_i64", (n_docs + 1,), "i64")
    dco_t = get_buf("doc_chunk_off", (n_docs + 1,), "i32")
    cs_t = get_buf("chunk_starts", (max_chunks,), "i64")
    cl_t = get_buf("chunk_lens", (max_chunks,), "i32")

    seg_cu_t = seg_co_t = doc_so_t = M_seg_t = seg_g_tot_t = None
    if cfg["use_par_scan"]:
        max_segs = cfg["max_segs"]
        seg_cu_t = get_buf("seg_cu", (max_segs + 1,), "i64")
        seg_co_t = get_buf("seg_chunk_off", (max_segs,), "i32")
        doc_so_t = get_buf("doc_seg_off", (n_docs + 1,), "i32")
        if mode_id == 0:
            M_seg_t = get_buf("M_seg", (max_segs, H_v, D_k, D_k), "f32")
        else:
            seg_g_tot_t = get_buf("seg_g_tot", (max_segs, H_v), "f32")

    if cu is not None:
        _launch_fwd_meta(ctx, cfg, cu, cu_t, dco_t, cs_t, cl_t, seg_cu_t, seg_co_t, doc_so_t, stream)

    k_rstd = get_buf("k_rstd", (T_total, H_k), "f32") if cfg["use_l2"] else None
    q_rstd = get_buf("q_rstd", (T_total, H_k), "f32") if cfg["use_l2"] else None

    # Stage F1: Parallel 16K-CTA WY Prep (GDN & KDA)
    w_d = w_s = u_d = u_s = T_d = T_s = k_dec_d = k_dec_s = g_last = v_new_d = v_new_s = None
    if mode_id != 2:
        w_d, w_s = get_compact("w", (T_total, H_v), D_k)
        u_d, u_s = get_compact("u", (T_total, H_v), D_v)
        v_new_d, v_new_s = get_compact("v_new", (T_total, H_v), D_v)
        if need_bwd:
            if not compact_io:
                T_d = get_buf("T_d", (max_chunks, H_v, 64, 64), "bf16")
            else:
                T_d = get_buf("T_d", (max_chunks, H_v, 64, 64), "u8")
                T_s = get_buf("T_s", (max_chunks, H_v, 64, 2), "u8")
        if mode_id == 1:
            k_dec_d, k_dec_s = get_compact("k_dec", (T_total, H_v), D_k)
            g_last = get_buf("g_last", (max_chunks, H_v, D_k), "f32")

        fn_f1 = ctx.get_csrc_fn(CU_WY_PREP, f"{mode_l}_wy_prep_dk{dk_max}")
        drv.launch(
            fn_f1, (max_chunks, H_v, 1), (256, 1, 1),
            [
                c_ptr(k.ptr), c_ptr(v.ptr),
                c_ptr(g.ptr if g is not None else 0),
                c_ptr(beta.ptr if beta is not None else 0),
                c_ptr(A_log.ptr if A_log is not None else 0),
                c_ptr(dt_bias.ptr if dt_bias is not None else 0),
                c_ptr(cs_t.ptr), c_ptr(cl_t.ptr),
                c_ptr(w_d.ptr), c_ptr(w_s.ptr if w_s is not None else 0),
                c_ptr(u_d.ptr), c_ptr(u_s.ptr if u_s is not None else 0),
                c_ptr(T_d.ptr if T_d is not None else 0), c_ptr(T_s.ptr if T_s is not None else 0),
                c_ptr(k_dec_d.ptr if k_dec_d is not None else 0), c_ptr(k_dec_s.ptr if k_dec_s is not None else 0),
                c_ptr(g_last.ptr if g_last is not None else 0),
                c_ptr(k_rstd.ptr if k_rstd is not None else 0),
                c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
                c_i32(cfg["use_l2"]), c_i32(cfg["use_gate_in_kernel"]),
                c_i32(cfg["use_beta_sigmoid"]), c_f32(cfg["beta_scale"]),
                c_i32(prec), c_i32(io_flags),
            ],
            stream,
            smem_bytes=smem_wy_prep(mode_id, dk_max),
        )

    # Stage F2: Forward State Scan (Serial OR 2-Level Exact Parallel Segment Prefix Scan)
    d_v_pad32 = (D_v + 31) & ~31
    if ckpt_mxfp8:
        h_ckpt_d = get_buf("h_ckpt_d", (max_chunks, H_v, D_k, d_v_pad32), "u8")
        h_ckpt_s = get_buf("h_ckpt_s", (max_chunks, H_v, D_k, d_v_pad32 >> 5), "u8")
    else:
        h_ckpt_d = get_buf("h_ckpt_d", (max_chunks, H_v, D_k, D_v), "bf16")
        h_ckpt_s = None

    fn_f2 = ctx.get_csrc_fn(CU_FWD_SCAN, f"{mode_l}_scan_dk{dk_max}_bv{bv}")
    smem_f2 = smem_state_scan(mode_id, dk_max, bv)
    b_ssd_ptr = beta.ptr if (mode_id == 2 and beta is not None) else 0

    if not cfg["use_par_scan"]:
        drv.launch(
            fn_f2, (v_tiles * H_v, n_docs, 1), (128, 1, 1),
            [
                c_ptr(k_dec_d.ptr if mode_id == 1 else k.ptr),
                c_ptr(k_dec_s.ptr if (mode_id == 1 and k_dec_s is not None) else 0),
                c_ptr(w_d.ptr if w_d is not None else 0),
                c_ptr(w_s.ptr if w_s is not None else 0),
                c_ptr(u_d.ptr if mode_id != 2 else v.ptr),
                c_ptr(u_s.ptr if (mode_id != 2 and u_s is not None) else 0),
                c_ptr(g_last.ptr if mode_id == 1 else (g.ptr if g is not None else 0)),
                c_ptr(b_ssd_ptr),
                c_ptr(A_log.ptr if A_log is not None else 0),
                c_ptr(dt_bias.ptr if dt_bias is not None else 0),
                c_ptr(init_state.ptr if init_state is not None else 0),
                c_ptr(k_rstd.ptr if (mode_id == 0 and k_rstd is not None) else 0),
                c_ptr(k_rstd.ptr if (mode_id == 2 and k_rstd is not None) else 0),
                c_ptr(cu_t.ptr), c_ptr(dco_t.ptr),
                c_ptr(v_new_d.ptr if v_new_d is not None else 0),
                c_ptr(v_new_s.ptr if v_new_s is not None else 0),
                c_ptr(final_state.ptr if final_state is not None else 0),
                c_ptr(h_ckpt_d.ptr),
                c_ptr(h_ckpt_s.ptr if h_ckpt_s is not None else 0),
                c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
                c_i32(cfg["use_l2"]), c_i32(cfg["use_gate_in_kernel"]),
                c_i32(ckpt_mxfp8), c_i32(io_flags),
            ],
            stream,
            smem_bytes=smem_f2,
        )
    else:
        assert seg_cu_t is not None and seg_co_t is not None and doc_so_t is not None
        _launch_fwd_scan_parallel(
            ctx, cfg, fn_f2, smem_f2, k, v, g, b_ssd_ptr, A_log, dt_bias,
            init_state, final_state, k_rstd, w_d, w_s, u_d, u_s, v_new_d, v_new_s,
            h_ckpt_d, h_ckpt_s, seg_cu_t, seg_co_t, doc_so_t, M_seg_t, seg_g_tot_t, io_flags, stream,
        )

    # Stage F3: Parallel 16K-CTA Forward Output (HMMA / QMMA.SF / OMMA.SF)
    fn_f3 = ctx.get_csrc_fn(CU_FWD_OUT, f"{mode_l}_fwd_o_dk{dk_max}")
    drv.launch(
        fn_f3, (max_chunks, H_v, 1), (256, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr),
            c_ptr(v_new_d.ptr if mode_id != 2 else v.ptr),
            c_ptr(v_new_s.ptr if (mode_id != 2 and v_new_s is not None) else 0),
            c_ptr(g.ptr if g is not None else 0),
            c_ptr(b_ssd_ptr),
            c_ptr(A_log.ptr if A_log is not None else 0),
            c_ptr(dt_bias.ptr if dt_bias is not None else 0),
            c_ptr(k_rstd.ptr if k_rstd is not None else 0),
            c_ptr(q_rstd.ptr if q_rstd is not None else 0),
            c_ptr(h_ckpt_d.ptr), c_ptr(h_ckpt_s.ptr if h_ckpt_s is not None else 0),
            c_ptr(cs_t.ptr), c_ptr(cl_t.ptr), c_ptr(o_out.ptr),
            c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
            c_f32(cfg["scale"]), c_i32(cfg["use_l2"]), c_i32(cfg["use_gate_in_kernel"]),
            c_i32(ckpt_mxfp8), c_i32(prec), c_i32(io_flags),
        ],
        stream,
        smem_bytes=smem_fwd_o(mode_id, dk_max, prec),
    )
