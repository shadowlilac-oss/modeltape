"""Zero-allocation SM121A backward launchers for GDN / KDA / SSD chunkwise linear attention."""

from __future__ import annotations

import ctypes
from typing import Any

from modeltape.ir.graph import Node
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts, extract_kw_tensors
from modeltape.ops.linear_attn.config import (
    CU_BWD_GRADS,
    CU_BWD_GVA,
    CU_BWD_PREP,
    CU_BWD_SCAN,
    CU_SEG_SCAN,
    IO_B_BF16,
    IO_DB_BF16,
    IO_DG_BF16,
    IO_G_BF16,
    la_config,
)
from modeltape.ops.linear_attn.smem_alloc import (
    get_shared,
    smem_bwd_dhu_scan,
    smem_bwd_dqkg,
    smem_bwd_prep,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor


def _launch_bwd_scan_parallel(
    ctx: ExecContext,
    cfg: dict[str, Any],
    fwd_id: int,
    fn_b2: ctypes.c_void_p,
    smem_b2: int,
    q: GpuTensor,
    k: GpuTensor,
    dO: GpuTensor,
    g: GpuTensor | None,
    A_log: GpuTensor | None,
    dt_bias: GpuTensor | None,
    q_rstd: GpuTensor | None,
    k_rstd: GpuTensor | None,
    w_d: GpuTensor | None,
    w_s: GpuTensor | None,
    dvi_d: GpuTensor,
    dvi_s: GpuTensor | None,
    dvn_d: GpuTensor | None,
    dvn_s: GpuTensor | None,
    dh_ckpt_d: GpuTensor,
    dh_ckpt_s: GpuTensor | None,
    dht: GpuTensor | None,
    dh0_out: GpuTensor | None,
    io_flags: int,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    H_k, H_v, D_k, D_v = cfg["H_k"], cfg["H_v"], cfg["D_k"], cfg["D_v"]
    v_tiles, n_docs, max_segs = cfg["v_tiles"], cfg["n_docs"], cfg["max_segs"]

    seg_cu_t = ctx.get_aux(fwd_id, "seg_cu")
    seg_co_t = ctx.get_aux(fwd_id, "seg_chunk_off")
    doc_so_t = ctx.get_aux(fwd_id, "doc_seg_off")
    M_seg_t = ctx.aux.get((fwd_id, "M_seg"))
    seg_g_tot_t = ctx.aux.get((fwd_id, "seg_g_tot"))
    seg_D = get_shared(ctx, -1, "lab_seg_D", (max_segs, H_v, D_k, D_v), "f32")
    seg_dS_in = get_shared(ctx, -1, "lab_seg_dSin", (max_segs, H_v, D_k, D_v), "f32")

    # Level 1: Parallel local backward summary D_seg
    drv.launch(
        fn_b2, (v_tiles * H_v, max_segs, 1), (128, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(0), c_ptr(k.ptr), c_ptr(0),
            c_ptr(w_d.ptr if w_d is not None else 0), c_ptr(w_s.ptr if w_s is not None else 0),
            c_ptr(dO.ptr),
            c_ptr(dvi_d.ptr), c_ptr(dvi_s.ptr if dvi_s is not None else 0),
            c_ptr(g.ptr if g is not None else 0),
            c_ptr(A_log.ptr if A_log is not None else 0),
            c_ptr(dt_bias.ptr if dt_bias is not None else 0),
            c_ptr(q_rstd.ptr if q_rstd is not None else 0),
            c_ptr(k_rstd.ptr if k_rstd is not None else 0),
            c_ptr(0), c_ptr(seg_cu_t.ptr), c_ptr(seg_co_t.ptr),
            c_ptr(0), c_ptr(0), c_ptr(0), c_ptr(0), c_ptr(seg_D.ptr),
            c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
            c_f32(cfg["scale"]), c_i32(cfg["use_gate_in_kernel"]),
            c_i32(cfg["ckpt_mxfp8"]), c_i32(io_flags),
        ],
        stream,
        smem_bytes=smem_b2,
    )
    # Level 2: Exact FP32 reverse combine (reuses saved M_seg^T or seg_g_tot)
    fn_comb = ctx.get_csrc_fn(CU_SEG_SCAN, "linear_seg_combine_kernel")
    drv.launch(
        fn_comb, (cdiv(D_v, 32) * H_v, n_docs, 1), (128, 1, 1),
        [
            c_ptr(M_seg_t.ptr if M_seg_t is not None else 0),
            c_ptr(seg_g_tot_t.ptr if seg_g_tot_t is not None else 0),
            c_ptr(seg_D.ptr),
            c_ptr(dht.ptr if dht is not None else 0),
            c_ptr(doc_so_t.ptr), c_ptr(seg_dS_in.ptr),
            c_ptr(dh0_out.ptr if dh0_out is not None else 0),
            c_i32(H_v), c_i32(D_k), c_i32(D_v), c_i32(1),
        ],
        stream,
        smem_bytes=2 * D_k * 32 * 4,
    )
    # Level 3: Parallel backward chunk scan from exact seg_dS_in -> dh_ckpt & dvn
    drv.launch(
        fn_b2, (v_tiles * H_v, max_segs, 1), (128, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(0), c_ptr(k.ptr), c_ptr(0),
            c_ptr(w_d.ptr if w_d is not None else 0), c_ptr(w_s.ptr if w_s is not None else 0),
            c_ptr(dO.ptr),
            c_ptr(dvi_d.ptr), c_ptr(dvi_s.ptr if dvi_s is not None else 0),
            c_ptr(g.ptr if g is not None else 0),
            c_ptr(A_log.ptr if A_log is not None else 0),
            c_ptr(dt_bias.ptr if dt_bias is not None else 0),
            c_ptr(q_rstd.ptr if q_rstd is not None else 0),
            c_ptr(k_rstd.ptr if k_rstd is not None else 0),
            c_ptr(seg_dS_in.ptr), c_ptr(seg_cu_t.ptr), c_ptr(seg_co_t.ptr),
            c_ptr(dvn_d.ptr if dvn_d is not None else 0),
            c_ptr(dvn_s.ptr if dvn_s is not None else 0),
            c_ptr(dh_ckpt_d.ptr), c_ptr(dh_ckpt_s.ptr if dh_ckpt_s is not None else 0),
            c_ptr(0),
            c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
            c_f32(cfg["scale"]), c_i32(cfg["use_gate_in_kernel"]),
            c_i32(cfg["ckpt_mxfp8"]), c_i32(io_flags),
        ],
        stream,
        smem_bytes=smem_b2,
    )


def _launch_bwd_grads_and_gva(
    ctx: ExecContext,
    cfg: dict[str, Any],
    q: GpuTensor,
    k: GpuTensor,
    v: GpuTensor,
    dO: GpuTensor,
    g: GpuTensor | None,
    beta: GpuTensor | None,
    A_log: GpuTensor | None,
    dt_bias: GpuTensor | None,
    q_rstd: GpuTensor | None,
    k_rstd: GpuTensor | None,
    w_d: GpuTensor | None,
    w_s: GpuTensor | None,
    T_d: GpuTensor | None,
    T_s: GpuTensor | None,
    u_d: GpuTensor | None,
    u_s: GpuTensor | None,
    v_new_d: GpuTensor | None,
    v_new_s: GpuTensor | None,
    dvn_d: GpuTensor | None,
    dvn_s: GpuTensor | None,
    g_last: GpuTensor | None,
    h_ckpt_d: GpuTensor,
    h_ckpt_s: GpuTensor | None,
    dh_ckpt_d: GpuTensor,
    dh_ckpt_s: GpuTensor | None,
    cs_t: GpuTensor,
    cl_t: GpuTensor,
    grads: dict[str, GpuTensor | None],
    io_flags: int,
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    mode_l, mode_id = cfg["mode_l"], cfg["mode_id"]
    dk_max, max_chunks = cfg["dk_max"], cfg["max_chunks"]
    T_total, H_k, H_v, D_k, D_v = cfg["T_total"], cfg["H_k"], cfg["H_v"], cfg["D_k"], cfg["D_v"]
    compact_io, ckpt_mxfp8 = cfg["compact_io"], cfg["ckpt_mxfp8"]
    b3_fp8_tc = 1 if (compact_io and ckpt_mxfp8 == 1 and dk_max <= 128) else 0
    b3_name = f"{mode_l}_bwd_dqkg_dk{dk_max}{'_fp8' if b3_fp8_tc else ''}"

    dq_out, dk_out, dv_out = grads["dq"], grads["dk"], grads["dv"]
    dg_out, dbeta_out = grads["dg"], grads["dbeta"]
    dA_out, ddt_out = grads["dA"], grads["ddt"]

    if H_v == H_k:
        dq_hv, dk_hv = dq_out, dk_out
    else:
        dq_hv = get_shared(ctx, -1, "lab_dq_hv", (T_total, H_v, D_k), "bf16")
        dk_hv = get_shared(ctx, -1, "lab_dk_hv", (T_total, H_v, D_k), "bf16")

    dA_f32 = None
    if dA_out is not None:
        dA_f32 = dA_out if dA_out.dtype == "f32" else get_shared(ctx, -1, "lab_dA_f32", dA_out.shape, "f32")
        drv.memset_async(dA_f32.ptr, 0, dA_f32.nbytes, stream)
    ddt_f32 = None
    if ddt_out is not None:
        ddt_f32 = ddt_out if ddt_out.dtype == "f32" else get_shared(ctx, -1, "lab_ddt_f32", ddt_out.shape, "f32")
        drv.memset_async(ddt_f32.ptr, 0, ddt_f32.nbytes, stream)

    dv_b3_ptr = (dv_out.ptr if dv_out is not None else 0) if (mode_id != 2 or beta is not None) else 0

    fn_b3 = ctx.get_csrc_fn(CU_BWD_GRADS, b3_name)
    drv.launch(
        fn_b3, (max_chunks, H_v, 1), (256, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(v.ptr), c_ptr(dO.ptr),
            c_ptr(w_d.ptr if w_d is not None else 0), c_ptr(w_s.ptr if w_s is not None else 0),
            c_ptr(T_d.ptr if T_d is not None else 0), c_ptr(T_s.ptr if T_s is not None else 0),
            c_ptr(u_d.ptr if u_d is not None else 0), c_ptr(u_s.ptr if u_s is not None else 0),
            c_ptr(v_new_d.ptr if v_new_d is not None else 0), c_ptr(v_new_s.ptr if v_new_s is not None else 0),
            c_ptr(dvn_d.ptr if dvn_d is not None else 0), c_ptr(dvn_s.ptr if dvn_s is not None else 0),
            c_ptr(g.ptr if g is not None else 0),
            c_ptr(g_last.ptr if g_last is not None else 0),
            c_ptr(beta.ptr if beta is not None else 0),
            c_ptr(A_log.ptr if A_log is not None else 0),
            c_ptr(dt_bias.ptr if dt_bias is not None else 0),
            c_ptr(q_rstd.ptr if q_rstd is not None else 0),
            c_ptr(k_rstd.ptr if k_rstd is not None else 0),
            c_ptr(h_ckpt_d.ptr), c_ptr(h_ckpt_s.ptr if h_ckpt_s is not None else 0),
            c_ptr(dh_ckpt_d.ptr), c_ptr(dh_ckpt_s.ptr if dh_ckpt_s is not None else 0),
            c_ptr(cs_t.ptr), c_ptr(cl_t.ptr),
            c_ptr(dq_hv.ptr if dq_hv is not None else 0),
            c_ptr(dk_hv.ptr if dk_hv is not None else 0),
            c_ptr(dv_b3_ptr),
            c_ptr(dbeta_out.ptr if dbeta_out is not None else 0),
            c_ptr(dg_out.ptr if dg_out is not None else 0),
            c_ptr(dA_f32.ptr if dA_f32 is not None else 0),
            c_ptr(ddt_f32.ptr if ddt_f32 is not None else 0),
            c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
            c_f32(cfg["scale"]), c_i32(cfg["use_l2"]), c_i32(cfg["use_gate_in_kernel"]),
            c_i32(cfg["use_beta_sigmoid"]), c_f32(cfg["beta_scale"]),
            c_i32(ckpt_mxfp8), c_i32(io_flags),
        ],
        stream,
        smem_bytes=smem_bwd_dqkg(mode_id, dk_max, b3_fp8_tc),
    )

    if H_v > H_k:
        assert dq_hv is not None and dk_hv is not None
        fn_b4 = ctx.get_csrc_fn(CU_BWD_GVA, "linear_gva_l2norm_bwd_kernel")
        drv.launch(
            fn_b4, (T_total, H_k, 1), (32, 1, 1),
            [
                c_ptr(q.ptr), c_ptr(k.ptr),
                c_ptr(q_rstd.ptr if q_rstd is not None else 0),
                c_ptr(k_rstd.ptr if k_rstd is not None else 0),
                c_ptr(dq_hv.ptr), c_ptr(dk_hv.ptr),
                c_ptr(dq_out.ptr if dq_out is not None else 0),
                c_ptr(dk_out.ptr if dk_out is not None else 0),
                c_i32(T_total), c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(cfg["use_l2"]),
            ],
            stream,
        )

    if dA_f32 is not None and dA_out is not None and dA_out.dtype != "f32":
        ctx.cast_f32_to_bf16(dA_f32, dA_out, stream)
    if ddt_f32 is not None and ddt_out is not None and ddt_out.dtype != "f32":
        ctx.cast_f32_to_bf16(ddt_f32, ddt_out, stream)


def launch_recurrence_bwd(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    dys, fwd_ins, _, grad_map, fwd_out_ids = extract_bwd_parts(node, ins, outs)
    pos, kws = extract_kw_tensors(node, fwd_ins)
    cfg = la_config(node, pos, kws)
    mode_l, mode_id = cfg["mode_l"], cfg["mode_id"]
    dk_max, bv, v_tiles = cfg["dk_max"], cfg["bv"], cfg["v_tiles"]
    T_total, H_k, H_v, D_k, D_v = cfg["T_total"], cfg["H_k"], cfg["H_v"], cfg["D_k"], cfg["D_v"]
    n_docs, max_chunks = cfg["n_docs"], cfg["max_chunks"]
    compact_io, ckpt_mxfp8, prec = cfg["compact_io"], cfg["ckpt_mxfp8"], cfg["prec"]
    fwd_id = fwd_out_ids[0]

    q, k, v = pos[0], pos[1], pos[2]
    g = pos[3] if len(pos) > 3 else kws.get("g")
    beta = pos[4] if len(pos) > 4 else kws.get("beta")
    A_log = kws.get("A_log")
    dt_bias = kws.get("dt_bias")
    dO = dys[0]
    dht = dys[1] if len(dys) > 1 else None

    kw_names = list(node.attrs.get("_kw_tensors", ()))
    n_pos = len(pos)

    def grad_for(pos_idx: int | None, kw_name: str | None) -> GpuTensor | None:
        if pos_idx is not None and pos_idx < n_pos:
            return grad_map.get(pos_idx)
        if kw_name is not None and kw_name in kw_names:
            return grad_map.get(n_pos + kw_names.index(kw_name))
        return None

    grads: dict[str, GpuTensor | None] = {
        "dq": grad_for(0, None),
        "dk": grad_for(1, None),
        "dv": grad_for(2, None),
        "dg": grad_for(3 if len(pos) > 3 else None, "g"),
        "dbeta": grad_for(4 if len(pos) > 4 else None, "beta"),
        "dA": grad_for(None, "A_log"),
        "ddt": grad_for(None, "dt_bias"),
        "dh0": grad_for(None, "initial_state"),
    }

    io_flags = (
        (IO_G_BF16 if (g is not None and g.dtype == "bf16") else 0)
        | (IO_B_BF16 if (beta is not None and beta.dtype == "bf16") else 0)
        | (IO_DG_BF16 if (grads["dg"] is not None and grads["dg"].dtype == "bf16") else 0)
        | (IO_DB_BF16 if (grads["dbeta"] is not None and grads["dbeta"].dtype == "bf16") else 0)
    )

    cu_t = ctx.get_aux(fwd_id, "cu_i64")
    dco_t = ctx.get_aux(fwd_id, "doc_chunk_off")
    cs_t = ctx.get_aux(fwd_id, "chunk_starts")
    cl_t = ctx.get_aux(fwd_id, "chunk_lens")
    q_rstd = ctx.aux.get((fwd_id, "q_rstd"))
    k_rstd = ctx.aux.get((fwd_id, "k_rstd"))
    h_ckpt_d = ctx.get_aux(fwd_id, "h_ckpt_d")
    h_ckpt_s = ctx.aux.get((fwd_id, "h_ckpt_s"))
    w_d = ctx.aux.get((fwd_id, "w_d" if compact_io else "w"))
    w_s = ctx.aux.get((fwd_id, "w_s"))
    u_d = ctx.aux.get((fwd_id, "u_d" if compact_io else "u"))
    u_s = ctx.aux.get((fwd_id, "u_s"))
    T_d = ctx.aux.get((fwd_id, "T_d"))
    T_s = ctx.aux.get((fwd_id, "T_s"))
    v_new_d = ctx.aux.get((fwd_id, "v_new_d" if compact_io else "v_new"))
    v_new_s = ctx.aux.get((fwd_id, "v_new_s"))
    k_dec_d = ctx.aux.get((fwd_id, "k_dec_d" if compact_io else "k_dec"))
    k_dec_s = ctx.aux.get((fwd_id, "k_dec_s"))
    g_last = ctx.aux.get((fwd_id, "g_last"))

    def get_bwd_compact(name: str, prefix: tuple[int, ...], D: int) -> tuple[GpuTensor, GpuTensor | None]:
        if not compact_io:
            return get_shared(ctx, -1, f"lab_{name}", (*prefix, D), "bf16"), None
        d_pad32 = (D + 31) & ~31
        return (
            get_shared(ctx, -1, f"lab_{name}_d", (*prefix, d_pad32), "u8"),
            get_shared(ctx, -1, f"lab_{name}_s", (*prefix, d_pad32 >> 5), "u8"),
        )

    # Stage B1: Parallel 16K-CTA Bwd Prep (dV_intra + KDA Q_g)
    dvi_d, dvi_s = get_bwd_compact("dvi", (T_total, H_v), D_v)
    q_g_d, q_g_s = get_bwd_compact("q_g", (T_total, H_v), D_k) if mode_id == 1 else (None, None)
    fn_b1 = ctx.get_csrc_fn(CU_BWD_PREP, f"{mode_l}_bwd_prep_dk{dk_max}")
    drv.launch(
        fn_b1, (max_chunks, H_v, 1), (256, 1, 1),
        [
            c_ptr(q.ptr), c_ptr(k.ptr), c_ptr(dO.ptr),
            c_ptr(g.ptr if g is not None else 0),
            c_ptr(A_log.ptr if A_log is not None else 0),
            c_ptr(dt_bias.ptr if dt_bias is not None else 0),
            c_ptr(q_rstd.ptr if q_rstd is not None else 0),
            c_ptr(k_rstd.ptr if k_rstd is not None else 0),
            c_ptr(cs_t.ptr), c_ptr(cl_t.ptr),
            c_ptr(dvi_d.ptr), c_ptr(dvi_s.ptr if dvi_s is not None else 0),
            c_ptr(q_g_d.ptr if q_g_d is not None else 0),
            c_ptr(q_g_s.ptr if q_g_s is not None else 0),
            c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
            c_f32(cfg["scale"]), c_i32(cfg["use_gate_in_kernel"]), c_i32(prec), c_i32(io_flags),
        ],
        stream,
        smem_bytes=smem_bwd_prep(mode_id, dk_max, prec),
    )

    # Stage B2: Backward State Scan (Serial OR 2-Level Parallel Segment Scan)
    if mode_id != 2:
        dvn_d, dvn_s = get_bwd_compact("dvn", (T_total, H_v), D_v)
    elif beta is not None:
        dvn_d, dvn_s = get_shared(ctx, -1, "lab_dvn_ssd_bf", (T_total, H_v, D_v), "bf16"), None
    else:
        dvn_d, dvn_s = grads["dv"], None

    d_v_pad32 = (D_v + 31) & ~31
    if ckpt_mxfp8:
        dh_ckpt_d = get_shared(ctx, -1, "lab_dh_ckpt_d", (max_chunks, H_v, D_k, d_v_pad32), "u8")
        dh_ckpt_s = get_shared(ctx, -1, "lab_dh_ckpt_s", (max_chunks, H_v, D_k, d_v_pad32 >> 5), "u8")
    else:
        dh_ckpt_d = get_shared(ctx, -1, "lab_dh_ckpt_d", (max_chunks, H_v, D_k, D_v), "bf16")
        dh_ckpt_s = None

    fn_b2 = ctx.get_csrc_fn(CU_BWD_SCAN, f"{mode_l}_bwd_dhu_dk{dk_max}_bv{bv}")
    smem_b2 = smem_bwd_dhu_scan(mode_id, dk_max, bv)
    dh0_out = grads["dh0"]

    if not cfg["use_par_scan"]:
        drv.launch(
            fn_b2, (v_tiles * H_v, n_docs, 1), (128, 1, 1),
            [
                c_ptr(q_g_d.ptr if mode_id == 1 else q.ptr),
                c_ptr(q_g_s.ptr if (mode_id == 1 and q_g_s is not None) else 0),
                c_ptr(k_dec_d.ptr if mode_id == 1 else k.ptr),
                c_ptr(k_dec_s.ptr if (mode_id == 1 and k_dec_s is not None) else 0),
                c_ptr(w_d.ptr if w_d is not None else 0), c_ptr(w_s.ptr if w_s is not None else 0),
                c_ptr(dO.ptr),
                c_ptr(dvi_d.ptr), c_ptr(dvi_s.ptr if dvi_s is not None else 0),
                c_ptr(g_last.ptr if mode_id == 1 else (g.ptr if g is not None else 0)),
                c_ptr(A_log.ptr if A_log is not None else 0),
                c_ptr(dt_bias.ptr if dt_bias is not None else 0),
                c_ptr(q_rstd.ptr if q_rstd is not None else 0),
                c_ptr(k_rstd.ptr if k_rstd is not None else 0),
                c_ptr(dht.ptr if dht is not None else 0),
                c_ptr(cu_t.ptr), c_ptr(dco_t.ptr),
                c_ptr(dvn_d.ptr if dvn_d is not None else 0),
                c_ptr(dvn_s.ptr if dvn_s is not None else 0),
                c_ptr(dh_ckpt_d.ptr), c_ptr(dh_ckpt_s.ptr if dh_ckpt_s is not None else 0),
                c_ptr(dh0_out.ptr if dh0_out is not None else 0),
                c_i32(H_k), c_i32(H_v), c_i32(D_k), c_i32(D_v),
                c_f32(cfg["scale"]), c_i32(cfg["use_gate_in_kernel"]),
                c_i32(ckpt_mxfp8), c_i32(io_flags),
            ],
            stream,
            smem_bytes=smem_b2,
        )
    else:
        _launch_bwd_scan_parallel(
            ctx, cfg, fwd_id, fn_b2, smem_b2, q, k, dO, g, A_log, dt_bias,
            q_rstd, k_rstd, w_d, w_s, dvi_d, dvi_s, dvn_d, dvn_s,
            dh_ckpt_d, dh_ckpt_s, dht, dh0_out, io_flags, stream,
        )

    # Stages B3 + B4: Gradients + GVA/L2Norm-Bwd
    _launch_bwd_grads_and_gva(
        ctx, cfg, q, k, v, dO, g, beta, A_log, dt_bias, q_rstd, k_rstd,
        w_d, w_s, T_d, T_s, u_d, u_s, v_new_d, v_new_s, dvn_d, dvn_s, g_last,
        h_ckpt_d, h_ckpt_s, dh_ckpt_d, dh_ckpt_s, cs_t, cl_t, grads, io_flags, stream,
    )
