"""SM121A launchers for GPU-only HiRE 4:8-Sparse OMMA.SF.SP GlobalMass Cross-Entropy (fwd + bwd)."""

from __future__ import annotations

import ctypes
import math

from modeltape.ir.graph import Node
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.loss_ce.exact import launch_ce_gemm
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

_HIRE_SCREEN_SRC = "elementwise/hire_screen.cu"
_HIRE_STAGE2_SRC = "elementwise/hire_stage2.cu"
_SM121A_NUM_SMS = 48


def _c_u32(v: int) -> ctypes.c_uint32:
    return ctypes.c_uint32(int(v) & 0xFFFFFFFF)


def _feistel_params(V: int) -> tuple[int, int]:
    bits = max(2, (V - 1).bit_length())
    if bits & 1:
        bits += 1
    half_bits = bits >> 1
    return half_bits, (1 << half_bits) - 1


def hire_plan(T: int, D: int, V: int, op: OpKind, attrs: dict) -> dict | None:
    """Return static HiRE plan dict if HiRE path applies, else None (exact tiled TC CE)."""
    is_hire_op = op in (OpKind.HIRE_CE, OpKind.BWD_HIRE_CE) or bool(attrs.get("hire", False))
    if not is_hire_op:
        return None
    k_mass = int(attrs.get("k_mass", 2048))
    k_rand = int(attrs.get("k_rand", 2048))
    if V <= max(4096, k_mass + k_rand):
        return None
    t_sup = min(T, 4096)
    n_sup = cdiv(T, t_sup)
    s_max = min(V, t_sup + k_mass)
    u_fixed = min(V, cdiv(s_max + k_rand, 32) * 32)
    if u_fixed >= V:
        return None
    d_pad = cdiv(D, 128) * 128
    save_dz = (n_sup == 1) and (T * u_fixed * 2 <= 64 * 1024 * 1024)
    raw_ts = max(128, ((16 * 1024 * 1024) // max(1, u_fixed * 2)) // 128 * 128)
    t_sub = min(t_sup, raw_ts) if t_sup >= 128 else t_sup
    n_pilot = min(512, V)
    half_bits, half_mask = _feistel_params(V)
    return {
        "k_mass": k_mass, "k_rand": k_rand, "t_sup": t_sup, "n_sup": n_sup,
        "s_max": s_max, "u_fixed": u_fixed, "d_pad": d_pad, "save_dz": save_dz,
        "t_sub": t_sub, "n_pilot": n_pilot, "half_bits": half_bits, "half_mask": half_mask,
    }


def prepare_hire_fwd(ctx: ExecContext, plan: dict, T: int, D: int, V: int, out_id: int) -> None:
    ctx.get_csrc_fn(_HIRE_SCREEN_SRC, "mt_hire_sp4_screen_colmass")
    ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_stage2_ce_fwdbwd_tile")
    n_sup, u_fixed, d_pad = plan["n_sup"], plan["u_fixed"], plan["d_pad"]
    n_pilot, t_sub = plan["n_pilot"], plan["t_sub"]

    ctx.alloc_aux(out_id, "inv_valid", (1,), "f32")
    ctx.alloc_aux(out_id, "u_idx_all", (n_sup, u_fixed), "i32")
    ctx.alloc_aux(out_id, "y_loc_all", (T,), "i32")
    ctx.alloc_aux(out_id, "meta_n_S", (n_sup,), "i32")
    ctx.alloc_aux(out_id, "meta_tail", (n_sup, 2), "f32")
    ctx.alloc_aux(out_id, "step_rng", (1,), "i32")
    if plan["save_dz"]:
        ctx.alloc_aux(out_id, "w_sub", (u_fixed, D), "bf16")
        ctx.alloc_aux(out_id, "dz_sub", (T, u_fixed), "bf16")
    else:
        ctx.alloc_scratch(-1, f"hire_wsub_{u_fixed}_{D}", (u_fixed, D), "bf16")
        ctx.alloc_scratch(-1, f"hire_tile_{t_sub}_{u_fixed}", (t_sub, u_fixed), "bf16")

    ctx.alloc_scratch(-1, f"hire_asp_{V}_{d_pad}", (V, d_pad // 4), "u8")
    ctx.alloc_scratch(-1, f"hire_sfa_{V}_{d_pad}", (V, d_pad // 32), "u8")
    ctx.alloc_scratch(-1, f"hire_emeta_{V}_{d_pad}", (V, d_pad // 64), "i32")
    ctx.alloc_scratch(-1, f"hire_bq_{T}_{d_pad}", (T, d_pad // 2), "u8")
    ctx.alloc_scratch(-1, f"hire_sfb_{T}_{d_pad}", (T, d_pad // 32), "u8")
    ctx.alloc_scratch(-1, f"hire_pidx_{n_pilot}", (n_pilot,), "i32")
    ctx.alloc_scratch(-1, f"hire_wp_{n_pilot}_{D}", (n_pilot, D), "bf16")
    ctx.alloc_scratch(-1, f"hire_plog_{min(T, 4096)}_{n_pilot}", (min(T, 4096), n_pilot), "bf16")
    ctx.alloc_scratch(-1, f"hire_lse_est_{T}", (T,), "f32")
    ctx.alloc_scratch(-1, f"hire_colmass_{V}", (V,), "f32")
    ctx.alloc_scratch(-1, "hire_ghist_2048", (2048,), "i32")
    ctx.alloc_scratch(-1, "hire_thresh_3", (3,), "i32")
    ctx.alloc_scratch(-1, f"hire_v2s_{V}", (V,), "i32")
    ctx.alloc_scratch(-1, "hire_cnt_4", (4,), "i32")
    ctx.alloc_scratch(-1, f"hire_lossbuf_{T}", (T,), "f32")


def prepare_hire_bwd(ctx: ExecContext, plan: dict, D: int) -> None:
    ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_scatter_add_rows_bf16")
    u_fixed, t_sub = plan["u_fixed"], plan["t_sub"]
    ctx.alloc_scratch(-1, f"hire_dwsub_{u_fixed}_{D}", (u_fixed, D), "bf16")
    if not plan["save_dz"]:
        ctx.alloc_scratch(-1, f"hire_wsub_{u_fixed}_{D}", (u_fixed, D), "bf16")
        ctx.alloc_scratch(-1, f"hire_tile_{t_sub}_{u_fixed}", (t_sub, u_fixed), "bf16")


def _launch_hire_stage1_screen(
    ctx: ExecContext, plan: dict, x: GpuTensor, w: GpuTensor,
    step_rng: GpuTensor, softcap: float, stream: ctypes.c_void_p,
) -> tuple[GpuTensor, GpuTensor]:
    drv = ctx.drv
    T, D = x.shape
    V = w.shape[0]
    k_mass, d_pad, n_pilot = plan["k_mass"], plan["d_pad"], plan["n_pilot"]
    half_bits, half_mask = plan["half_bits"], plan["half_mask"]

    a_sp = ctx.get_scratch(-1, f"hire_asp_{V}_{d_pad}")
    sfa = ctx.get_scratch(-1, f"hire_sfa_{V}_{d_pad}")
    e_meta = ctx.get_scratch(-1, f"hire_emeta_{V}_{d_pad}")
    b_q = ctx.get_scratch(-1, f"hire_bq_{T}_{d_pad}")
    sfb = ctx.get_scratch(-1, f"hire_sfb_{T}_{d_pad}")
    pilot_idx = ctx.get_scratch(-1, f"hire_pidx_{n_pilot}")
    w_pilot = ctx.get_scratch(-1, f"hire_wp_{n_pilot}_{D}")
    pilot_logits = ctx.get_scratch(-1, f"hire_plog_{min(T, 4096)}_{n_pilot}")
    lse_est = ctx.get_scratch(-1, f"hire_lse_est_{T}")
    col_mass = ctx.get_scratch(-1, f"hire_colmass_{V}")
    g_hist = ctx.get_scratch(-1, "hire_ghist_2048")
    thresh = ctx.get_scratch(-1, "hire_thresh_3")

    fn_pidx = ctx.get_csrc_fn(_HIRE_SCREEN_SRC, "mt_hire_gen_pilot_idx")
    drv.launch(
        fn_pidx, (cdiv(n_pilot, 256), 1, 1), (256, 1, 1),
        [c_ptr(pilot_idx.ptr), c_ptr(step_rng.ptr), c_i32(n_pilot), c_i32(V), _c_u32(half_bits), _c_u32(half_mask)],
        stream,
    )
    fn_gather = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_gather_rows_bf16")
    g_units_p = n_pilot * (D // 16) if (D % 16 == 0) else n_pilot * D
    drv.launch(
        fn_gather, (cdiv(g_units_p, 256), 1, 1), (256, 1, 1),
        [c_ptr(w.ptr), c_ptr(pilot_idx.ptr), c_ptr(w_pilot.ptr), c_i32(n_pilot), c_i32(D)],
        stream,
    )
    fn_plse = ctx.get_csrc_fn(_HIRE_SCREEN_SRC, "mt_hire_pilot_lse_kernel")
    log_pilot_scale = math.log(float(V) / float(n_pilot))
    for t0 in range(0, T, 4096):
        tt = min(T, t0 + 4096) - t0
        launch_ce_gemm(
            ctx, "nt", x.ptr + t0 * D * 2, w_pilot.ptr, pilot_logits.ptr,
            0, 0, 1.0, 0.0, tt, n_pilot, D, D, D, n_pilot, stream,
        )
        drv.launch(
            fn_plse, (tt, 1, 1), (128, 1, 1),
            [c_ptr(pilot_logits.ptr), c_ptr(lse_est.ptr + t0 * 4), c_i32(tt), c_i32(n_pilot), c_f32(softcap), c_f32(log_pilot_scale)],
            stream,
        )

    fn_q48 = ctx.get_csrc_fn(_HIRE_SCREEN_SRC, "mt_hire_quant_prune_48_nvfp4")
    drv.launch(
        fn_q48, (cdiv(V * (d_pad // 64), 256), 1, 1), (256, 1, 1),
        [c_ptr(w.ptr), c_ptr(a_sp.ptr), c_ptr(sfa.ptr), c_ptr(e_meta.ptr), c_i32(V), c_i32(D), c_i32(d_pad)],
        stream,
    )
    fn_qd32 = ctx.get_csrc_fn(_HIRE_SCREEN_SRC, "mt_hire_quant_dense_nvfp4_blk32")
    drv.launch(
        fn_qd32, (cdiv(T * (d_pad // 32), 256), 1, 1), (256, 1, 1),
        [c_ptr(x.ptr), c_ptr(b_q.ptr), c_ptr(sfb.ptr), c_i32(T), c_i32(D), c_i32(d_pad)],
        stream,
    )

    drv.memset_async(col_mass.ptr, 0, col_mass.nbytes, stream)
    fn_sp4 = ctx.get_csrc_fn(_HIRE_SCREEN_SRC, "mt_hire_sp4_screen_colmass")
    drv.launch(
        fn_sp4, (cdiv(V, 256) * cdiv(T, 128), 1, 1), (256, 1, 1),
        [
            c_ptr(a_sp.ptr), c_ptr(sfa.ptr), c_ptr(e_meta.ptr),
            c_ptr(b_q.ptr), c_ptr(sfb.ptr), c_ptr(lse_est.ptr), c_ptr(col_mass.ptr),
            c_i32(V), c_i32(T), c_i32(d_pad), c_f32(softcap),
        ],
        stream, smem_bytes=80384,
    )

    drv.memset_async(g_hist.ptr, 0, g_hist.nbytes, stream)
    fn_hist = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_topk_hist")
    drv.launch(
        fn_hist, (min(cdiv(V, 256), _SM121A_NUM_SMS * 4), 1, 1), (256, 1, 1),
        [c_ptr(col_mass.ptr), c_ptr(g_hist.ptr), c_i32(V)], stream,
    )
    fn_thr = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_topk_thresh")
    drv.launch(fn_thr, (1, 1, 1), (1, 1, 1), [c_ptr(g_hist.ptr), c_ptr(thresh.ptr), c_ptr(step_rng.ptr), c_i32(k_mass)], stream)
    return col_mass, thresh


def _launch_hire_stage2_supertiles(
    ctx: ExecContext, node: Node, plan: dict, x: GpuTensor, w: GpuTensor, targets: GpuTensor,
    col_mass: GpuTensor, thresh: GpuTensor, step_rng: GpuTensor, loss_out: GpuTensor, stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    T, D = x.shape
    V = w.shape[0]
    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
    z_loss = float(node.attrs.get("z_loss", 0.0) or 0.0)
    ls = float(node.attrs.get("label_smoothing", 0.0) or 0.0)
    ignore_index = int(node.attrs.get("ignore_index", -100))

    t_sup, n_sup, s_max = plan["t_sup"], plan["n_sup"], plan["s_max"]
    u_fixed, save_dz, t_sub = plan["u_fixed"], plan["save_dz"], plan["t_sub"]
    half_bits, half_mask = plan["half_bits"], plan["half_mask"]

    out_id = node.outputs[0].id
    inv_valid = ctx.get_aux(out_id, "inv_valid")
    u_idx_all = ctx.get_aux(out_id, "u_idx_all")
    y_loc_all = ctx.get_aux(out_id, "y_loc_all")
    meta_n_S = ctx.get_aux(out_id, "meta_n_S")
    meta_tail = ctx.get_aux(out_id, "meta_tail")
    v2s = ctx.get_scratch(-1, f"hire_v2s_{V}")
    counters = ctx.get_scratch(-1, "hire_cnt_4")
    loss_buf = ctx.get_scratch(-1, f"hire_lossbuf_{T}")

    fn_p1 = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_insert_targets_p1")
    fn_p2 = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_insert_targets_p2")
    fn_km = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_insert_topkmass")
    fn_tl = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_fill_random_tail")
    fn_gather = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_gather_rows_bf16")
    fn_s2 = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_stage2_ce_fwdbwd_tile")

    w_sub = ctx.get_aux(out_id, "w_sub") if save_dz else ctx.get_scratch(-1, f"hire_wsub_{u_fixed}_{D}")
    dz_sub = ctx.get_aux(out_id, "dz_sub") if save_dz else None
    tile_s2 = None if save_dz else ctx.get_scratch(-1, f"hire_tile_{t_sub}_{u_fixed}")

    g_units_u = u_fixed * (D // 16) if (D % 16 == 0) else u_fixed * D
    tpb_s2 = 256 if u_fixed >= 2048 else 128

    for sup in range(n_sup):
        s0 = sup * t_sup
        s1 = min(T, s0 + t_sup)
        cur_t = s1 - s0
        u_idx_ptr = u_idx_all.ptr + sup * u_fixed * 4
        y_loc_ptr = y_loc_all.ptr + s0 * 4
        meta_ns_ptr = meta_n_S.ptr + sup * 4
        meta_tl_ptr = meta_tail.ptr + sup * 8

        drv.memset_async(v2s.ptr, 0xFF, v2s.nbytes, stream)
        drv.memset_async(counters.ptr, 0, counters.nbytes, stream)
        drv.launch(
            fn_p1, (cdiv(cur_t, 256), 1, 1), (256, 1, 1),
            [c_ptr(targets.ptr), c_ptr(v2s.ptr), c_ptr(u_idx_ptr), c_ptr(counters.ptr), c_ptr(thresh.ptr),
             c_i32(s0), c_i32(cur_t), c_i32(V), c_i32(s_max), c_i32(ignore_index)],
            stream,
        )
        drv.launch(
            fn_p2, (cdiv(cur_t, 256), 1, 1), (256, 1, 1),
            [c_ptr(targets.ptr), c_ptr(v2s.ptr), c_ptr(y_loc_ptr), c_i32(s0), c_i32(cur_t), c_i32(V), c_i32(ignore_index)],
            stream,
        )
        drv.launch(
            fn_km, (min(cdiv(V, 256), _SM121A_NUM_SMS * 4), 1, 1), (256, 1, 1),
            [c_ptr(col_mass.ptr), c_ptr(thresh.ptr), c_ptr(v2s.ptr), c_ptr(u_idx_ptr), c_ptr(counters.ptr), c_i32(V), c_i32(s_max)],
            stream,
        )
        drv.launch(
            fn_tl, (cdiv(u_fixed, 256), 1, 1), (256, 1, 1),
            [c_ptr(v2s.ptr), c_ptr(u_idx_ptr), c_ptr(counters.ptr), c_ptr(step_rng.ptr),
             c_ptr(meta_ns_ptr), c_ptr(meta_tl_ptr), c_i32(V), c_i32(s_max), c_i32(u_fixed),
             _c_u32(half_bits), _c_u32(half_mask), _c_u32(sup + 1)],
            stream,
        )
        drv.launch(
            fn_gather, (cdiv(g_units_u, 256), 1, 1), (256, 1, 1),
            [c_ptr(w.ptr), c_ptr(u_idx_ptr), c_ptr(w_sub.ptr), c_i32(u_fixed), c_i32(D)], stream,
        )

        if save_dz and dz_sub is not None:
            launch_ce_gemm(ctx, "nt", x.ptr, w_sub.ptr, dz_sub.ptr, 0, 0, 1.0, 0.0, T, u_fixed, D, D, D, u_fixed, stream)
            drv.launch(
                fn_s2, (T, 1, 1), (tpb_s2, 1, 1),
                [c_ptr(dz_sub.ptr), c_ptr(y_loc_ptr), c_ptr(meta_ns_ptr), c_ptr(meta_tl_ptr),
                 c_ptr(loss_buf.ptr), c_i32(T), c_i32(u_fixed), c_i32(V), c_f32(softcap), c_f32(z_loss), c_f32(ls), c_i32(1)],
                stream,
            )
        else:
            assert tile_s2 is not None
            for t0 in range(s0, s1, t_sub):
                tt = min(s1, t0 + t_sub) - t0
                launch_ce_gemm(
                    ctx, "nt", x.ptr + t0 * D * 2, w_sub.ptr, tile_s2.ptr,
                    0, 0, 1.0, 0.0, tt, u_fixed, D, D, D, u_fixed, stream,
                )
                drv.launch(
                    fn_s2, (tt, 1, 1), (tpb_s2, 1, 1),
                    [c_ptr(tile_s2.ptr), c_ptr(y_loc_all.ptr + t0 * 4), c_ptr(meta_ns_ptr), c_ptr(meta_tl_ptr),
                     c_ptr(loss_buf.ptr + t0 * 4), c_i32(tt), c_i32(u_fixed), c_i32(V),
                     c_f32(softcap), c_f32(z_loss), c_f32(ls), c_i32(0)],
                    stream,
                )

    fn_red = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_reduce_loss")
    drv.launch(
        fn_red, (1, 1, 1), (256, 1, 1),
        [c_ptr(loss_buf.ptr), c_ptr(targets.ptr), c_ptr(loss_out.ptr), c_ptr(inv_valid.ptr),
         c_i32(T), c_i32(V), c_i32(ignore_index)],
        stream,
    )


def launch_hire_fwd(
    ctx: ExecContext, node: Node, plan: dict, x: GpuTensor, w: GpuTensor,
    targets: GpuTensor, loss_out: GpuTensor, stream: ctypes.c_void_p,
) -> None:
    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
    step_rng = ctx.get_aux(node.outputs[0].id, "step_rng")
    col_mass, thresh = _launch_hire_stage1_screen(ctx, plan, x, w, step_rng, softcap, stream)
    _launch_hire_stage2_supertiles(ctx, node, plan, x, w, targets, col_mass, thresh, step_rng, loss_out, stream)


def launch_hire_bwd(
    ctx: ExecContext, node: Node, plan: dict, d_loss: GpuTensor, x: GpuTensor, w: GpuTensor,
    dx: GpuTensor | None, dw: GpuTensor | None, fwd_out_id: int, stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    T, D = x.shape
    V = w.shape[0]
    softcap = float(node.attrs.get("softcap", 0.0) or 0.0)
    z_loss = float(node.attrs.get("z_loss", 0.0) or 0.0)
    ls = float(node.attrs.get("label_smoothing", 0.0) or 0.0)

    t_sup, n_sup, u_fixed = plan["t_sup"], plan["n_sup"], plan["u_fixed"]
    save_dz, t_sub = plan["save_dz"], plan["t_sub"]

    inv_valid = ctx.get_aux(fwd_out_id, "inv_valid")
    u_idx_all = ctx.get_aux(fwd_out_id, "u_idx_all")
    y_loc_all = ctx.get_aux(fwd_out_id, "y_loc_all")
    meta_n_S = ctx.get_aux(fwd_out_id, "meta_n_S")
    meta_tail = ctx.get_aux(fwd_out_id, "meta_tail")
    dw_sub = ctx.get_scratch(-1, f"hire_dwsub_{u_fixed}_{D}")

    fn_scatter = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_scatter_add_rows_bf16")
    g_units_u = u_fixed * (D // 16) if (D % 16 == 0) else u_fixed * D

    if dw is not None:
        drv.memset_async(dw.ptr, 0, dw.nbytes, stream)

    if save_dz:
        w_sub = ctx.get_aux(fwd_out_id, "w_sub")
        dz_sub = ctx.get_aux(fwd_out_id, "dz_sub")
        if dx is not None:
            launch_ce_gemm(
                ctx, "nn", dz_sub.ptr, w_sub.ptr, dx.ptr,
                d_loss.ptr, inv_valid.ptr, 1.0, 0.0, T, D, u_fixed, u_fixed, D, D, stream,
            )
        if dw is not None:
            launch_ce_gemm(
                ctx, "tn", dz_sub.ptr, x.ptr, dw_sub.ptr,
                d_loss.ptr, inv_valid.ptr, 1.0, 0.0, u_fixed, D, T, u_fixed, D, D, stream,
            )
            drv.launch(
                fn_scatter, (cdiv(g_units_u, 256), 1, 1), (256, 1, 1),
                [c_ptr(dw_sub.ptr), c_ptr(u_idx_all.ptr), c_ptr(dw.ptr), c_i32(u_fixed), c_i32(D), c_i32(0)], stream,
            )
        return

    w_sub = ctx.get_scratch(-1, f"hire_wsub_{u_fixed}_{D}")
    tile_s2 = ctx.get_scratch(-1, f"hire_tile_{t_sub}_{u_fixed}")
    fn_gather = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_gather_rows_bf16")
    fn_s2 = ctx.get_csrc_fn(_HIRE_STAGE2_SRC, "mt_hire_stage2_ce_fwdbwd_tile")
    tpb_s2 = 256 if u_fixed >= 2048 else 128

    for sup in range(n_sup):
        s0, s1 = sup * t_sup, min(T, (sup + 1) * t_sup)
        u_idx_ptr = u_idx_all.ptr + sup * u_fixed * 4
        meta_ns_ptr = meta_n_S.ptr + sup * 4
        meta_tl_ptr = meta_tail.ptr + sup * 8
        drv.launch(
            fn_gather, (cdiv(g_units_u, 256), 1, 1), (256, 1, 1),
            [c_ptr(w.ptr), c_ptr(u_idx_ptr), c_ptr(w_sub.ptr), c_i32(u_fixed), c_i32(D)], stream,
        )
        for t0 in range(s0, s1, t_sub):
            tt = min(s1, t0 + t_sub) - t0
            beta_dw = 0.0 if t0 == s0 else 1.0
            launch_ce_gemm(
                ctx, "nt", x.ptr + t0 * D * 2, w_sub.ptr, tile_s2.ptr,
                0, 0, 1.0, 0.0, tt, u_fixed, D, D, D, u_fixed, stream,
            )
            drv.launch(
                fn_s2, (tt, 1, 1), (tpb_s2, 1, 1),
                [c_ptr(tile_s2.ptr), c_ptr(y_loc_all.ptr + t0 * 4), c_ptr(meta_ns_ptr), c_ptr(meta_tl_ptr),
                 c_ptr(0), c_i32(tt), c_i32(u_fixed), c_i32(V), c_f32(softcap), c_f32(z_loss), c_f32(ls), c_i32(1)],
                stream,
            )
            if dx is not None:
                launch_ce_gemm(
                    ctx, "nn", tile_s2.ptr, w_sub.ptr, dx.ptr + t0 * D * 2,
                    d_loss.ptr, inv_valid.ptr, 1.0, 0.0, tt, D, u_fixed, u_fixed, D, D, stream,
                )
            if dw is not None:
                launch_ce_gemm(
                    ctx, "tn", tile_s2.ptr, x.ptr + t0 * D * 2, dw_sub.ptr,
                    d_loss.ptr, inv_valid.ptr, 1.0, beta_dw, u_fixed, D, tt, u_fixed, D, D, stream,
                )
        if dw is not None:
            drv.launch(
                fn_scatter, (cdiv(g_units_u, 256), 1, 1), (256, 1, 1),
                [c_ptr(dw_sub.ptr), c_ptr(u_idx_ptr), c_ptr(dw.ptr), c_i32(u_fixed), c_i32(D), c_i32(1 if sup > 0 else 0)],
                stream,
            )
