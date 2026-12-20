"""SM121A launchers & workspace preparation for OpKind.GEMM_HORIZ (fwd + gated) and parallel Split-K."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.gemm.horiz.common import (
    BS_SK_FN_MAP,
    _HG_ACT_MAP,
    _HG_FN_MAP,
    _HORIZ_FWD_FN_MAP,
    _HORIZ_GATED_SRC,
    _HORIZ_SRC,
    _RUIZ_SRC,
    _horiz_gated_smem_bytes,
    _horiz_smem_bytes,
    _l2_chunk_m_cands,
)
from modeltape.ops.gemm.l2_plan import _choose_tile_m, _plan_l2_single_pass
from modeltape.ops.gemm.quant import (
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    _DUMMY_TMAP,
    _get_workspace,
    encode_tma_2d_u8,
    prepare_gemm_qcache_workspaces,
    quantize_online_operands,
)
from modeltape.ops.gemm.weight_cache import get_weight_cache_override
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def prepare_gemm_horiz(ctx: ExecContext, node: Node) -> None:
    mode = int(node.attrs.get("_horiz_mode", 0))
    x = node.inputs[0]
    ws = node.inputs[1:]
    M, K = numel(x.shape[:-1]), x.shape[-1]
    m_cands = _l2_chunk_m_cands(node, M, x.shape)
    n_tot = sum(w.shape[0] for w in ws)
    is_fp8 = (mode == 2)
    tk = 64 if is_fp8 else 128
    k_pad = cdiv(K, tk) * tk
    kpb = k_pad if is_fp8 else (k_pad // 2)
    sfb = 4 if is_fp8 else 8
    st = ctx.streams.get(node.stream)

    ftm = node.attrs.get("_force_tm")
    for mc in m_cands:
        tm_c = int(ftm) if ftm is not None else _choose_tile_m(mc, n_tot)
        prepare_gemm_qcache_workspaces(
            ctx, st,
            fwd_x_qcache=node.attrs.get("_fwd_x_qcache"),
            dw_x_qcache=None, dy_dual_slot=None,
            is_adaptive_fwd=False, fwd_mode=mode, dx_mode=-1, dw_mode=-1,
            M=mc, N=n_tot, K=K, tm_fwd=tm_c, tm_dx=128, tm_dw=128,
        )
    for g, w in enumerate(ws):
        np_ = cdiv(w.shape[0], 128) * 128
        _get_workspace(ctx, st, f"hz{g}_bq", np_ * kpb)
        _get_workspace(ctx, st, f"hz{g}_sfb", (np_ // 128) * (k_pad // tk) * 128 * sfb)
        if mode == 0:
            _get_workspace(ctx, st, f"hz{g}_sb", 16)

    if "_fused_horiz_gated" in node.attrs:
        ga_out_id, _, slot_id, out_mode, tm_f, M_d, F_d, _, need_ckpt, need_dwx = node.attrs["_fused_horiz_gated"]
        is_out_fp8 = (out_mode == 2)
        tk_o = 64 if is_out_fp8 else 128
        mp_f, kp_f = cdiv(M_d, tm_f) * tm_f, cdiv(F_d, tk_o) * tk_o
        pfx = f"qcf{slot_id}_"
        _get_workspace(ctx, st, f"{pfx}aq", mp_f * (kp_f if is_out_fp8 else kp_f // 2))
        _get_workspace(ctx, st, f"{pfx}sfa", (mp_f // tm_f) * (kp_f // tk_o) * tm_f * (4 if is_out_fp8 else 8))
        if out_mode == 0:
            _get_workspace(ctx, st, f"{pfx}sa", 16)
            amax_st = ctx.alloc_aux(ga_out_id, "hg_amax_state", (2,), "i32")
            ctx.drv.memset_async(amax_st.ptr, 0, amax_st.nbytes, st)
            ctx.get_csrc_fn(_HORIZ_GATED_SRC, "mt_prep_gated_scale")
        if need_dwx:
            fp_b, mp_b = cdiv(F_d, 128) * 128, cdiv(M_d, tk_o) * tk_o
            ctx.alloc_aux(ga_out_id, "dwx_q", (fp_b * (mp_b if is_out_fp8 else mp_b // 2),), "u8")
            ctx.alloc_aux(ga_out_id, "dwx_sf", ((fp_b // 128) * (mp_b // tk_o) * 128 * (4 if is_out_fp8 else 8),), "u8")
            if out_mode == 0:
                ctx.alloc_aux(ga_out_id, "dwx_sp", (4,), "f32")
        if need_ckpt:
            f_p16 = cdiv(F_d, 16) * 16
            ctx.alloc_aux(ga_out_id, "s2f6_g_q", (M_d * f_p16,), "u8")
            ctx.alloc_aux(ga_out_id, "s2f6_g_sf", (M_d * (f_p16 // 16),), "u8")
            ctx.alloc_aux(ga_out_id, "s2f6_u_q", (M_d * f_p16,), "u8")
            ctx.alloc_aux(ga_out_id, "s2f6_u_sf", (M_d * (f_p16 // 16),), "u8")
        if mode == 0:
            ctx.get_csrc_fn(_RUIZ_SRC, "mt_fast_amax_bf16_colscaled")
        ctx.get_csrc_fn(_HORIZ_GATED_SRC, _HG_FN_MAP[(mode, out_mode)])
        return

    mpfx = "mxfp8_d" if mode == 2 else ("nvfp4_e8" if mode == 5 else "nvfp4_d")
    if mode == 0:
        ctx.get_csrc_fn(_RUIZ_SRC, "mt_fast_amax_bf16_colscaled")
    for mc in m_cands:
        tm_c = int(ftm) if ftm is not None else _choose_tile_m(mc, n_tot)
        use_tma_epi = (tm_c == 256) and all((w.shape[0] % 8 == 0) for w in ws)
        kname = f"mt_gemm_horiz_{mpfx}_{'256_tma' if use_tma_epi else ('256_stg' if tm_c == 256 else '128_stg')}"
        ctx.get_csrc_fn(_HORIZ_SRC, kname)


def _launch_gemm_horiz_gated(
    ctx: ExecContext,
    fhg: tuple,
    mode: int,
    is_fp8: bool,
    tk: int,
    M: int,
    K: int,
    tm: int,
    M_pad: int,
    K_pad: int,
    k_phys: int,
    a_q_ptr: int,
    sfa_ptr: int,
    sa_ptr: int,
    b_q_ptrs: list[int],
    sfb_ptrs: list[int],
    sb_ptrs: list[int],
    n_pads: list[int],
    stream: ctypes.c_void_p,
) -> None:
    drv = ctx.drv
    ga_out_id, act_str, slot_id, out_mode, tm_f, _, F_d, swap, need_ckpt, need_dwx = fhg
    g_idx, u_idx = (1, 0) if swap else (0, 1)
    is_out_fp8 = (out_mode == 2)
    tk_o = 64 if is_out_fp8 else 128
    mp_f, kp_f = cdiv(M, tm_f) * tm_f, cdiv(F_d, tk_o) * tk_o
    fp_b, mp_b = cdiv(F_d, 128) * 128, cdiv(M, tk_o) * tk_o
    pfx = f"qcf{slot_id}_"
    fwd_q_ptr = _get_workspace(ctx, stream, f"{pfx}aq", mp_f * (kp_f if is_out_fp8 else kp_f // 2)).ptr
    fwd_sf_ptr = _get_workspace(ctx, stream, f"{pfx}sfa", (mp_f // tm_f) * (kp_f // tk_o) * tm_f * (4 if is_out_fp8 else 8)).ptr
    bwd_q_ptr = ctx.get_aux(ga_out_id, "dwx_q").ptr if need_dwx else 0
    bwd_sf_ptr = ctx.get_aux(ga_out_id, "dwx_sf").ptr if need_dwx else 0
    fwd_sp_ptr = bwd_sp_ptr = state_amax_ptr = inv_d_o_ptr = xc_o_ptr = 0
    if out_mode == 0:
        fwd_sp_ptr = _get_workspace(ctx, stream, f"{pfx}sa", 16).ptr
        bwd_sp_ptr = ctx.get_aux(ga_out_id, "dwx_sp").ptr if need_dwx else 0
        state_amax_ptr = ctx.get_aux(ga_out_id, "hg_amax_state").ptr
        inv_d_t = ctx.aux.get((ga_out_id, "ruiz_inv_d"))
        xc_t = ctx.aux.get((ga_out_id, "ruiz_x_cmax"))
        if inv_d_t is not None and inv_d_t.ptr:
            inv_d_o_ptr = inv_d_t.ptr
            xc_o_ptr = xc_t.ptr if (xc_t is not None and xc_t.ptr) else 0
        fn_prep = ctx.get_csrc_fn(_HORIZ_GATED_SRC, "mt_prep_gated_scale")
        drv.launch(
            fn_prep, (1, 1, 1), (32, 1, 1),
            [
                c_ptr(sa_ptr), c_ptr(sb_ptrs[g_idx]), c_ptr(sb_ptrs[u_idx]),
                c_ptr(fwd_sp_ptr), c_ptr(bwd_sp_ptr), c_ptr(state_amax_ptr), c_i32(K),
            ],
            stream,
            pdl=True,
        )
    g_cq_ptr = ctx.get_aux(ga_out_id, "s2f6_g_q").ptr if need_ckpt else 0
    g_csf_ptr = ctx.get_aux(ga_out_id, "s2f6_g_sf").ptr if need_ckpt else 0
    u_cq_ptr = ctx.get_aux(ga_out_id, "s2f6_u_q").ptr if need_ckpt else 0
    u_csf_ptr = ctx.get_aux(ga_out_id, "s2f6_u_sf").ptr if need_ckpt else 0

    tmap_a = encode_tma_2d_u8(drv, a_q_ptr, M_pad, k_phys, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B)
    tmap_bg = encode_tma_2d_u8(drv, b_q_ptrs[g_idx], n_pads[g_idx], k_phys, 64, 64, CU_TENSOR_MAP_SWIZZLE_64B)
    tmap_bu = encode_tma_2d_u8(drv, b_q_ptrs[u_idx], n_pads[u_idx], k_phys, 64, 64, CU_TENSOR_MAP_SWIZZLE_64B)
    num_m128 = cdiv(max(mp_f, mp_b) if need_dwx else mp_f, 128)
    num_n64 = cdiv(max(kp_f, fp_b) if need_dwx else kp_f, 64)
    num_kt = K_pad // tk
    bpe = 1.03125 if is_fp8 else 0.5625
    swz_grp, sweep_m, pol_flags, _ = _plan_l2_single_pass(
        num_m128, num_n64, M * K_pad * bpe, 2 * F_d * K_pad * bpe, 128 * K_pad * bpe, 128 * K_pad * bpe
    )
    fn_hg = ctx.get_csrc_fn(_HORIZ_GATED_SRC, _HG_FN_MAP[(mode, out_mode)])
    drv.launch(
        fn_hg,
        (num_m128 * num_n64, 1, 1),
        (384, 1, 1),
        [
            tmap_a, tmap_bg, tmap_bu,
            c_ptr(sfa_ptr), c_ptr(sfb_ptrs[g_idx]), c_ptr(sfb_ptrs[u_idx]),
            c_ptr(sa_ptr), c_ptr(sb_ptrs[g_idx]), c_ptr(sb_ptrs[u_idx]),
            c_ptr(fwd_q_ptr), c_ptr(fwd_sf_ptr), c_ptr(fwd_sp_ptr),
            c_ptr(bwd_q_ptr), c_ptr(bwd_sf_ptr), c_ptr(bwd_sp_ptr),
            c_ptr(g_cq_ptr), c_ptr(g_csf_ptr), c_ptr(u_cq_ptr), c_ptr(u_csf_ptr),
            c_ptr(inv_d_o_ptr), c_ptr(xc_o_ptr), c_ptr(state_amax_ptr),
            c_i32(M), c_i32(F_d), c_i32(num_kt), c_i32(tm),
            c_i32(mp_f), c_i32(kp_f), c_i32(tm_f),
            c_i32(fp_b), c_i32(mp_b),
            c_i32(num_m128), c_i32(num_n64),
            c_i32(swz_grp), c_i32(sweep_m), c_i32(pol_flags), c_i32(_HG_ACT_MAP.get(act_str, 0)),
        ],
        stream,
        smem_bytes=_horiz_gated_smem_bytes(mode),
        pdl=True,
    )


def launch_gemm_horiz(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    drv = ctx.drv
    mode = int(node.attrs.get("_horiz_mode", 0))
    is_fp8 = (mode == 2)
    tk = 64 if is_fp8 else 128
    x = ins[0]
    ws = ins[1:]
    ys = outs
    G = len(ws)
    M, K = numel(x.shape[:-1]), x.shape[-1]
    n_list = [w.shape[0] for w in ws]
    n_tot = sum(n_list)
    ftm = node.attrs.get("_force_tm")
    tm = int(ftm) if ftm is not None else _choose_tile_m(M, n_tot)
    M_pad = cdiv(M, tm) * tm
    K_pad = cdiv(K, tk) * tk
    k_phys = K_pad if is_fp8 else (K_pad // 2)

    # 1. Resolve shared quantized A (almost always skip_a=True from _fused_norm_gemm_q!)
    fwd_xc = node.attrs.get("_fwd_x_qcache")
    a_pfx = f"qcf{fwd_xc[1]}_" if fwd_xc is not None else ""
    skip_a = (fwd_xc is not None and fwd_xc[0] == "get")
    ruiz_inv_d_ptr = 0
    ruiz_xc_ptr = 0
    if mode == 0 and (not skip_a):
        x_id = node.inputs[0].id
        inv_d_t = ctx.aux.get((x_id, "ruiz_inv_d"))
        xc_t = ctx.aux.get((x_id, "ruiz_x_cmax"))
        if inv_d_t is not None and inv_d_t.ptr:
            ruiz_inv_d_ptr = inv_d_t.ptr
            ruiz_xc_ptr = xc_t.ptr if (xc_t is not None and xc_t.ptr) else 0

    b_q_ptrs: list[int] = [0, 0, 0]
    sfb_ptrs: list[int] = [0, 0, 0]
    sb_ptrs: list[int] = [0, 0, 0]
    n_pads: list[int] = [0, 0, 0]
    a_q_ptr = sfa_ptr = sa_ptr = 0

    for g in range(G):
        b_ov = get_weight_cache_override(ws[g], mode, is_col=False)
        aq, bq, sfa, sfb, _, sa, sb, _, np_g, _ = quantize_online_operands(
            ctx, mode, x.ptr, ws[g].ptr, M, n_list[g], K, tm, 0, stream,
            use_sr_a=False, sr_seed=0,
            a_ws_prefix=a_pfx, b_ws_prefix=f"hz{g}_",
            skip_a=(skip_a or g > 0), skip_b=False, b_override=b_ov,
            col_scale_a_ptr=ruiz_inv_d_ptr if g == 0 else 0,
            x_cmax_a_ptr=ruiz_xc_ptr if g == 0 else 0,
        )
        if g == 0:
            a_q_ptr, sfa_ptr, sa_ptr = aq, sfa, sa
        b_q_ptrs[g], sfb_ptrs[g], sb_ptrs[g], n_pads[g] = bq, sfb, sb, np_g

    fhg = node.attrs.get("_fused_horiz_gated")
    if fhg is not None:
        _launch_gemm_horiz_gated(
            ctx, fhg, mode, is_fp8, tk, M, K, tm, M_pad, K_pad, k_phys,
            a_q_ptr, sfa_ptr, sa_ptr, b_q_ptrs, sfb_ptrs, sb_ptrs, n_pads, stream,
        )
        return

    use_tma_epi = (tm == 256) and all((n_list[g] % 8 == 0) and (ys[g].ptr % 16 == 0) for g in range(G))
    tmap_a = encode_tma_2d_u8(drv, a_q_ptr, M_pad, k_phys, 64, tm, CU_TENSOR_MAP_SWIZZLE_64B)
    tmap_b = [
        encode_tma_2d_u8(drv, b_q_ptrs[g], n_pads[g], k_phys, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B)
        if g < G else _DUMMY_TMAP
        for g in range(3)
    ]
    tmap_c = [
        encode_tma_2d_u8(drv, ys[g].ptr, M, n_list[g] * 2, 128, 8, CU_TENSOR_MAP_SWIZZLE_128B)
        if (use_tma_epi and g < G) else _DUMMY_TMAP
        for g in range(3)
    ]

    num_mt = cdiv(M, tm)
    nt = [cdiv(n_list[g], 128) if g < G else 0 for g in range(3)]
    n_tot_t = nt[0] + nt[1] + nt[2]
    num_kt = K_pad // tk
    bpe = 1.03125 if is_fp8 else 0.5625
    swz_grp, sweep_m, pol_flags, _ = _plan_l2_single_pass(
        num_mt, n_tot_t, M * K_pad * bpe, n_tot * K_pad * bpe, tm * K_pad * bpe, 128 * K_pad * bpe
    )

    fn = ctx.get_csrc_fn(_HORIZ_SRC, _HORIZ_FWD_FN_MAP[(mode, tm, use_tma_epi)])
    smem = _horiz_smem_bytes(mode, tm, use_tma_epi)
    drv.launch(
        fn,
        (num_mt * n_tot_t, 1, 1),
        (384, 1, 1),
        [
            tmap_a, tmap_b[0], tmap_b[1], tmap_b[2],
            tmap_c[0], tmap_c[1], tmap_c[2],
            c_ptr(sfa_ptr), c_ptr(sfb_ptrs[0]), c_ptr(sfb_ptrs[1]), c_ptr(sfb_ptrs[2]),
            c_ptr(ys[0].ptr), c_ptr(ys[1].ptr if G > 1 else 0), c_ptr(ys[2].ptr if G > 2 else 0),
            c_ptr(sa_ptr), c_ptr(sb_ptrs[0]), c_ptr(sb_ptrs[1]), c_ptr(sb_ptrs[2]),
            c_i32(M), c_i32(num_kt), c_i32(num_mt),
            c_i32(nt[0]), c_i32(nt[1]), c_i32(n_tot_t),
            c_i32(n_list[0]), c_i32(n_list[1] if G > 1 else 0), c_i32(n_list[2] if G > 2 else 0),
            c_i32(swz_grp), c_i32(sweep_m), c_i32(pol_flags),
        ],
        stream,
        smem_bytes=smem,
        pdl=True,
        l2_window=ctx.active_l2_window,
    )


def launch_parallel_splitk_bs(
    ctx: ExecContext,
    mode: int,
    tm: int,
    tmap_a,
    tmap_b,
    sfa_ptr: int,
    sfb_ptr: int,
    e_ptr: int,
    c_ptr_addr: int,
    sA_pair_ptr: int,
    sB_pair_ptr: int,
    outer_scale: float,
    M: int,
    N: int,
    num_k_tiles: int,
    split_k: int,
    num_m_tiles: int,
    num_n_tiles: int,
    total_tiles: int,
    swz_grp: int,
    sweep_m: int,
    pol_flags: int,
    accum_c: bool,
    smem_bytes: int,
    stream: ctypes.c_void_p,
    *,
    res_ptr: int = 0,
    l2_window: tuple[int, int, float] | None = None,
) -> None:
    """Launch 1-grid Parallel FP32 Split-K block-scaled GEMM + vectorized FP32->BF16 reduction."""
    part_ws = _get_workspace(ctx, stream, "sk_part", split_k * M * N * 4)
    fn_sk = ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", BS_SK_FN_MAP[(mode, tm)])
    ctx.drv.launch(
        fn_sk,
        (total_tiles * split_k, 1, 1),
        (384, 1, 1),
        [
            tmap_a, tmap_b, _DUMMY_TMAP,
            c_ptr(sfa_ptr), c_ptr(sfb_ptr), c_ptr(e_ptr), c_ptr(part_ws.ptr),
            c_ptr(sA_pair_ptr), c_ptr(sB_pair_ptr), c_f32(outer_scale),
            c_i32(M), c_i32(N), c_i32(num_k_tiles),
            c_i32(split_k), c_i32(0),
            c_i32(num_m_tiles), c_i32(num_n_tiles), c_i32(total_tiles),
            c_i32(swz_grp), c_i32(sweep_m), c_i32(pol_flags), c_i32(0),
        ],
        stream,
        smem_bytes=smem_bytes,
        pdl=True,
        l2_window=l2_window,
    )
    mn = M * N
    fn_red = ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", "mt_splitk_reduce_f32_to_bf16")
    ctx.drv.launch(
        fn_red,
        (cdiv(cdiv(mn, 4), 256), 1, 1),
        (256, 1, 1),
        [c_ptr(part_ws.ptr), c_ptr(c_ptr_addr), c_i64(mn), c_i32(split_k), c_i32(1 if accum_c else 0), c_ptr(res_ptr)],
        stream,
    )
