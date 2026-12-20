"""SM121A GEMM precision resolution, eager workspace preparation, and op-level dispatch."""

from __future__ import annotations

import ctypes

from modeltape.codegen.gemm_epilogue import GemmEpilogueSpec
from modeltape.ir.graph import Node, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import ExecContext, cdiv, extract_bwd_parts
from modeltape.ops.gemm.advanced import (
    EPI_MODE_MAP,
    dequant_gemm_epi_to_bf16,
    launch_gemm_fused_epilogue,
    launch_gemm_nvfp4_adaptive,
    launch_gemm_nvfp4_lowrank,
    launch_gemm_nvfp4_pca,
)
from modeltape.ops.gemm.horiz import (
    BS_SK_FN_MAP,
    _l2_chunk_m_cands,
    launch_bwd_gemm_horiz,
    launch_gemm_horiz,
    prepare_bwd_gemm_horiz,
    prepare_gemm_horiz,
)
from modeltape.ops.gemm.l2_plan import _choose_tile_m
from modeltape.ops.gemm.launch.bf16 import launch_gemm_bf16_hmma
from modeltape.ops.gemm.launch.blockscaled import (
    _get_epi_gemm_fn,
    _get_epi_splitk_fn,
    _launch_online_blockscaled,
)
from modeltape.ops.gemm.quant import (
    _DUAL_DY_FN_MAP,
    _get_workspace,
    alloc_dual_dy_buffers,
    prepare_gemm_qcache_workspaces,
    quantize_dual_dy_bwd,
)
from modeltape.ops.gemm.weight_cache import get_weight_cache_override
from modeltape.runtime.tensor import GpuTensor

_BASE_MODE_MAP: dict[str, int] = {
    "nvfp4": 0,
    "nvfp4_sparse": 1,
    "mxfp8": 2,
    "mxfp8_sparse": 3,
    "nvfp4_e8": 5,
    "fp8": 6,
}
_ADVANCED_PRECS = frozenset({
    "nvfp4_adaptive",
    "nvfp4_adaptive_rr",
    "nvfp4_mixed",
    "nvfp4_adaptive_mixed",
    "nvfp4_pair_glu",
    "nvfp4_pca",
    "nvfp4_lowrank",
})


def _resolve_precision(node: Node, M: int, N: int, K: int) -> str:
    prec = str(node.attrs.get("precision", "auto")).lower()
    sparse = bool(node.attrs.get("sparse", False))
    if prec == "auto":
        if min(M, N, K) < 128:
            return "bf16"
        return "nvfp4_sparse" if sparse else "nvfp4"
    if prec == "nvfp4" and sparse:
        return "nvfp4_sparse"
    if prec == "mxfp8" and sparse:
        return "mxfp8_sparse"
    return prec


def _resolve_bwd_dual_modes(node: Node, M: int, K: int, N: int) -> tuple[int, int] | None:
    """Return (dx_mode, dw_mode) if BWD_GEMM qualifies for fused single-read dual `dy` quantization."""
    if min(M, N, K) < 128:
        return None
    p_dx = _resolve_precision(node, M, K, N)
    p_dw = _resolve_precision(node, N, K, M)
    if p_dx != p_dw or p_dx == "bf16":
        return None
    if p_dx == "nvfp4_adaptive" and bool(node.attrs.get("adaptive_bwd", False)):
        return None
    if p_dx in _BASE_MODE_MAP:
        m = _BASE_MODE_MAP[p_dx]
        return (m, m) if (m, m) in _DUAL_DY_FN_MAP else None
    if p_dx in _ADVANCED_PRECS:
        return (1, 3)
    return None


def prepare_gemm(ctx: ExecContext, node: Node) -> None:
    """Eager workspace pre-allocation for GEMM nodes (auto-warmed before CUDA Graph capture)."""
    import modeltape.ops.gemm.launch as _launch_pkg

    if node.op == OpKind.GEMM_HORIZ:
        prepare_gemm_horiz(ctx, node)
        return
    if node.op == OpKind.BWD_GEMM_HORIZ:
        prepare_bwd_gemm_horiz(ctx, node)
        return
    if node.op == OpKind.GEMM:
        x, w = node.inputs[0], node.inputs[1]
        M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
        m_cands = _l2_chunk_m_cands(node, M, x.shape)
        dims = [(mc, N, K) for mc in m_cands]
        ctx.get_csrc_fn("gemm/quant/ruiz_equil.cu", "mt_fast_amax_bf16_colscaled")
    elif node.op == OpKind.BWD_GEMM:
        n_dy = int(node.attrs["n_out_grads"])
        x, w = node.inputs[n_dy], node.inputs[n_dy + 1]
        M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
        m_cands = _l2_chunk_m_cands(node, M, x.shape)
        dims = []
        for mc in m_cands:
            dims.append((mc, K, N))
            dims.append((N, K, mc))
        ctx.get_rng_state()
    else:
        return
    epi = str(node.attrs.get("epilogue", "") or "").lower().strip()
    st = ctx.streams.get(node.stream)
    fwd_prec = _resolve_precision(node, M, N, K) if node.op == OpKind.GEMM else "bf16"
    bwd_modes = _resolve_bwd_dual_modes(node, M, K, N) if node.op == OpKind.BWD_GEMM else None
    fwd_mode = (0 if fwd_prec == "nvfp4_mixed" else (1 if fwd_prec == "nvfp4_pair_glu" else _BASE_MODE_MAP.get(fwd_prec, -1)))
    ftm = node.attrs.get("_force_tm") if node.op == OpKind.GEMM else None
    for mc in m_cands:
        prepare_gemm_qcache_workspaces(
            ctx, st,
            fwd_x_qcache=node.attrs.get("_fwd_x_qcache"),
            dw_x_qcache=node.attrs.get("_dw_x_qcache"),
            dy_dual_slot=node.attrs.get("_dy_dual_qcache"),
            is_adaptive_fwd=(fwd_prec in ("nvfp4_adaptive", "nvfp4_adaptive_rr", "nvfp4_adaptive_mixed")),
            fwd_mode=fwd_mode,
            dx_mode=bwd_modes[0] if bwd_modes else -1,
            dw_mode=bwd_modes[1] if bwd_modes else -1,
            M=mc, N=N, K=K,
            tm_fwd=int(ftm) if ftm is not None else _choose_tile_m(mc, N),
            tm_dx=_choose_tile_m(mc, K),
            tm_dw=_choose_tile_m(N, K),
        )
    for mm, nn, kk in dims:
        prec = _resolve_precision(node, mm, nn, kk)
        if prec == "bf16":
            continue
        is_adv = prec in _ADVANCED_PRECS
        is_sparse = is_adv or (prec in ("nvfp4_sparse", "mxfp8_sparse"))
        is_e4m3 = prec in ("mxfp8", "mxfp8_sparse", "fp8")
        has_sf = (prec != "fp8")
        tm = int(ftm) if ftm is not None else _choose_tile_m(mm, nn)
        tk = 256 if (is_sparse and not is_e4m3) else (128 if is_sparse else (64 if is_e4m3 else 128))
        mp, np_, kp = cdiv(mm, tm) * tm, cdiv(nn, 128) * 128, cdiv(kk, tk) * tk
        kpa = kp // (2 if is_e4m3 else 4) if is_sparse else (kp if is_e4m3 else kp // 2)
        kpb = kp if is_e4m3 else (kp // 2)
        sfb = 4 if is_e4m3 else 8
        _get_workspace(ctx, st, "aq", mp * kpa)
        _get_workspace(ctx, st, "bq", np_ * kpb)
        if has_sf:
            _get_workspace(ctx, st, "sfa", (mp // tm) * (kp // tk) * tm * sfb)
            _get_workspace(ctx, st, "sfb", (np_ // 128) * (kp // tk) * 128 * sfb)
        if is_sparse:
            _get_workspace(ctx, st, "e", (mp // tm) * (kp // tk) * tm * 16)
        if (not is_e4m3 and prec != "nvfp4_e8") or prec == "fp8":
            _get_workspace(ctx, st, "scales", 32)
        if not is_sparse:
            bpe = 1.0 if prec == "fp8" else (1.03125 if is_e4m3 else 0.5625)
            _, _, _, sk, par_sk = _launch_pkg._plan_l2_and_splitk(
                mm, nn, kp, tm, 128, kp // tk, bpe, bpe, allow_parallel_sk=True,
            )
            if par_sk and sk > 1:
                _get_workspace(ctx, st, "sk_part", sk * mm * nn * 4)
        epi_spec = node.attrs.get("_fused_gemm_epilogue") if node.op == OpKind.GEMM else None
        if epi_spec is not None and fwd_mode >= 0:
            par_sk_hit = False
            if fwd_mode in (0, 2, 5, 6):
                bpe = 1.0 if prec == "fp8" else (1.03125 if is_e4m3 else 0.5625)
                _, _, _, sk_e, par_e = _launch_pkg._plan_l2_and_splitk(
                    mm, nn, kp, tm, 128, kp // tk, bpe, bpe, allow_parallel_sk=True,
                )
                par_sk_hit = bool(par_e and sk_e > 1)
            if par_sk_hit:
                ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", BS_SK_FN_MAP[(fwd_mode, tm)])
                _get_epi_splitk_fn(ctx, epi_spec)
            else:
                use_tma_e = (not epi_spec.needs_stg_coalesced) and (tm == 256) and (nn % 8 == 0)
                _get_epi_gemm_fn(ctx, epi_spec, fwd_mode, tm, use_tma_e)
        if prec in ("nvfp4_adaptive", "nvfp4_adaptive_rr", "nvfp4_adaptive_mixed", "nvfp4_pca"):
            num_mk = (mp // tm) * (kp // 256)
            _get_workspace(ctx, st, "aq2", mp * (kp // 4))
            _get_workspace(ctx, st, "sfa2", num_mk * tm * 8)
            _get_workspace(ctx, st, "p2_ebot", num_mk * 4)
            _get_workspace(ctx, st, "p2_etot", num_mk * 4)
            _get_workspace(ctx, st, "p2_scale", num_mk * 4)
        if prec == "nvfp4_pca" and kk >= 8:
            _get_workspace(ctx, st, "pca_q", (kk // 8) * 64 * 4)
            _get_workspace(ctx, st, "pca_xr", mm * kk * 2)
            _get_workspace(ctx, st, "pca_wr", nn * kk * 2)
        if prec == "nvfp4_lowrank" and node.op == OpKind.GEMM:
            r = max(1, min(32, int(node.attrs.get("rank", 8))))
            _get_workspace(ctx, st, "lr_res", nn * kk * 2)
            _get_workspace(ctx, st, "lr_u", nn * r * 4)
            _get_workspace(ctx, st, "lr_v", r * kk * 4)
            _get_workspace(ctx, st, "lr_xv", mm * r * 4)
            _get_workspace(ctx, st, "lr_yt", nn * mm * 2)
        if epi in EPI_MODE_MAP and node.op == OpKind.GEMM:
            out_id = node.outputs[0].id
            d_bytes = (mm * (nn // 2)) if epi == "nvfp4" else (mm * nn)
            sf_bytes = (mm * max(1, nn // 16)) if epi == "nvfp4" else (mm * max(1, nn // 32))
            ctx.alloc_aux(out_id, "q_data", (max(64, d_bytes),), "u8")
            ctx.alloc_aux(out_id, "q_sf", (max(64, sf_bytes),), "u8")


def _dispatch_one_gemm(
    ctx: ExecContext,
    node: Node,
    a_ptr: int,
    b_ptr: int,
    c_ptr_addr: int,
    M: int,
    N: int,
    K: int,
    op_mode: int,
    stream: ctypes.c_void_p,
    *,
    is_bwd: bool,
    accum_c: bool = False,
    b_tensor: GpuTensor | None = None,
    res_ptr: int = 0,
    l2_keep_c: bool = False,
    epi_spec: GemmEpilogueSpec | None = None,
    epi_extra_ptrs: tuple[int, ...] = (),
) -> None:
    prec = _resolve_precision(node, M, N, K)
    if prec == "bf16":
        launch_gemm_bf16_hmma(ctx, a_ptr, b_ptr, c_ptr_addr, M, N, K, op_mode, stream, accum_c=accum_c)
        return

    seed = (int(node.id) * 2654435761 + op_mode * 9973) & 0x7FFFFFFF
    epi = str(node.attrs.get("epilogue", "") or "").lower().strip()
    if (not is_bwd) and op_mode == 0 and epi in EPI_MODE_MAP and (N % 32 == 0) and min(M, N, K) >= 64:
        base_m = _BASE_MODE_MAP.get(prec, 0)
        if base_m == 3:
            base_m = 2
        out_id = node.outputs[0].id
        q_data = ctx.aux.get((out_id, "q_data")) or _get_workspace(ctx, stream, "epi_q", M * N)
        q_sf = ctx.aux.get((out_id, "q_sf")) or _get_workspace(ctx, stream, "epi_sf", M * max(1, N // 16))
        use_rht = bool(node.attrs.get("rht", False))
        rht_mask = int(node.attrs.get("rht_mask", 0xA55A3CC3)) & 0xFFFFFFFF
        launch_gemm_fused_epilogue(
            ctx, base_m, epi, a_ptr, b_ptr, q_data.ptr, q_sf.ptr, M, N, K, op_mode, stream,
            use_rht=use_rht, rht_mask=rht_mask, use_sr_a=False, sr_seed=seed,
        )
        dequant_gemm_epi_to_bf16(
            ctx, q_data.ptr, q_sf.ptr, c_ptr_addr, M, N, epi, stream,
            inv_rht=use_rht, rht_mask=rht_mask,
        )
        return

    fwd_xc = node.attrs.get("_fwd_x_qcache") if (not is_bwd and op_mode == 0) else None
    a_pfx = f"qcf{fwd_xc[1]}_" if fwd_xc is not None else ""
    skip_a = (fwd_xc is not None and fwd_xc[0] == "get")
    dw_xc = node.attrs.get("_dw_x_qcache") if (is_bwd and op_mode == 2) else None
    b_pfx = f"qcb{dw_xc[1]}_" if dw_xc is not None else ""
    skip_b = (dw_xc is not None and dw_xc[0] == "get")

    if prec in _ADVANCED_PRECS:
        # 3-phase training precision dispatch for advanced modes
        if op_mode == 0:
            if prec in ("nvfp4_adaptive", "nvfp4_adaptive_mixed"):
                frac = float(node.attrs.get("pass2_frac", 0.25))
                launch_gemm_nvfp4_adaptive(
                    ctx, a_ptr, b_ptr, c_ptr_addr, M, N, K, 0, stream,
                    pass2_frac=frac, is_rr=False, use_sr_a=False, sr_seed=seed, x_qcache=fwd_xc,
                )
            elif prec == "nvfp4_adaptive_rr":
                frac = float(node.attrs.get("pass2_frac", 0.25))
                launch_gemm_nvfp4_adaptive(
                    ctx, a_ptr, b_ptr, c_ptr_addr, M, N, K, 0, stream,
                    pass2_frac=frac, is_rr=True, use_sr_a=False, sr_seed=seed,
                )
            elif prec == "nvfp4_mixed":
                _launch_online_blockscaled(
                    ctx, 0, a_ptr, b_ptr, c_ptr_addr, M, N, K, 0, stream,
                    use_sr_a=False, sr_seed=seed, a_ws_prefix=a_pfx, skip_a=skip_a,
                    res_ptr=res_ptr, l2_keep_c=l2_keep_c,
                    epi_spec=epi_spec, epi_extra_ptrs=epi_extra_ptrs,
                )
            elif prec == "nvfp4_pair_glu":
                _launch_online_blockscaled(
                    ctx, 1, a_ptr, b_ptr, c_ptr_addr, M, N, K, 0, stream,
                    use_sr_a=False, sr_seed=seed, a_ws_prefix=a_pfx, skip_a=skip_a,
                    res_ptr=res_ptr, l2_keep_c=l2_keep_c,
                    epi_spec=epi_spec, epi_extra_ptrs=epi_extra_ptrs,
                )
            elif prec == "nvfp4_pca":
                frac = float(node.attrs.get("pass2_frac", 0.15))
                launch_gemm_nvfp4_pca(ctx, a_ptr, b_ptr, c_ptr_addr, M, N, K, stream, pass2_frac=frac, sr_seed=seed)
            elif prec == "nvfp4_lowrank":
                rank = int(node.attrs.get("rank", 8))
                iters = int(node.attrs.get("power_iters", 2))
                launch_gemm_nvfp4_lowrank(ctx, a_ptr, b_ptr, c_ptr_addr, M, N, K, stream, rank=rank, power_iters=iters, seed=seed)
            return
        if op_mode == 1:
            if prec == "nvfp4_adaptive" and bool(node.attrs.get("adaptive_bwd", False)):
                frac = float(node.attrs.get("pass2_frac", 0.25))
                launch_gemm_nvfp4_adaptive(
                    ctx, a_ptr, b_ptr, c_ptr_addr, M, N, K, 1, stream,
                    pass2_frac=frac, is_rr=False, use_sr_a=True, sr_seed=seed,
                )
            else:
                _launch_online_blockscaled(
                    ctx, 1, a_ptr, b_ptr, c_ptr_addr, M, N, K, 1, stream,
                    use_sr_a=True, sr_seed=seed, accum_c=accum_c,
                )
            return
        _launch_online_blockscaled(
            ctx, 3, a_ptr, b_ptr, c_ptr_addr, M, N, K, 2, stream,
            use_sr_a=True, sr_seed=seed, b_ws_prefix=b_pfx, skip_b=skip_b, accum_c=accum_c,
        )
        return

    if prec not in _BASE_MODE_MAP:
        allowed = "|".join(sorted(set(_BASE_MODE_MAP) | _ADVANCED_PRECS | {"bf16", "auto"}))
        raise ValueError(f"Unsupported GEMM precision={prec!r} (expected {allowed})")
    mode = _BASE_MODE_MAP[prec]
    b_ov = get_weight_cache_override(b_tensor, mode, is_col=(op_mode == 1)) if (b_tensor is not None and op_mode in (0, 1)) else None
    if b_ov is None and is_bwd and op_mode == 2 and "_dw_x_aux_id" in node.attrs:
        aid = int(node.attrs["_dw_x_aux_id"])
        sp_t = ctx.aux.get((aid, "dwx_sp"))
        b_ov = (
            ctx.get_aux(aid, "dwx_q").ptr,
            ctx.get_aux(aid, "dwx_sf").ptr,
            sp_t.ptr if sp_t is not None else 0,
        )
    ruiz_inv_d_ptr = 0
    ruiz_xc_ptr = 0
    if (not is_bwd) and op_mode == 0 and mode == 0 and (not skip_a):
        x_id = node.inputs[0].id
        inv_d_t = ctx.aux.get((x_id, "ruiz_inv_d"))
        xc_t = ctx.aux.get((x_id, "ruiz_x_cmax"))
        if inv_d_t is not None and inv_d_t.ptr:
            ruiz_inv_d_ptr = inv_d_t.ptr
            ruiz_xc_ptr = xc_t.ptr if (xc_t is not None and xc_t.ptr) else 0
    ftm = node.attrs.get("_force_tm") if (not is_bwd and op_mode == 0) else None
    _launch_online_blockscaled(
        ctx, mode, a_ptr, b_ptr, c_ptr_addr, M, N, K, op_mode, stream,
        use_sr_a=is_bwd, sr_seed=seed, a_ws_prefix=a_pfx, b_ws_prefix=b_pfx,
        skip_a=skip_a, skip_b=skip_b, accum_c=accum_c, b_override=b_ov,
        col_scale_a_ptr=ruiz_inv_d_ptr, x_cmax_a_ptr=ruiz_xc_ptr,
        res_ptr=res_ptr, l2_keep_c=l2_keep_c,
        epi_spec=epi_spec, epi_extra_ptrs=epi_extra_ptrs,
        force_tm=int(ftm) if ftm is not None else None,
    )


def launch_gemm(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if node.op == OpKind.GEMM_HORIZ:
        launch_gemm_horiz(ctx, node, ins, outs, stream)
        return
    if node.op == OpKind.BWD_GEMM_HORIZ:
        launch_bwd_gemm_horiz(ctx, node, ins, outs, stream)
        return
    if node.op == OpKind.GEMM:
        x, w, y = ins[0], ins[1], outs[0]
        res_idx = node.attrs.get("_fused_res_add_in_idx")
        res_ptr = ins[int(res_idx)].ptr if res_idx is not None else 0
        epi_spec = node.attrs.get("_fused_gemm_epilogue")
        epi_extra_ptrs = tuple(t.ptr for t in ins[2:]) if epi_spec is not None else ()
        l2_keep_c = bool(node.attrs.get("_l2_keep_c", False))
        _dispatch_one_gemm(
            ctx, node, x.ptr, w.ptr, y.ptr, numel(x.shape[:-1]), w.shape[0], x.shape[-1], 0, stream,
            is_bwd=False, b_tensor=w, res_ptr=res_ptr, l2_keep_c=l2_keep_c,
            epi_spec=epi_spec, epi_extra_ptrs=epi_extra_ptrs,
        )
        return

    if node.op == OpKind.BWD_GEMM:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        dy, x, w = dys[0], fwd_ins[0], fwd_ins[1]
        M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
        dx_acc = "_dx_accum_in_idx" in node.attrs
        dw_acc = ("_dw_accum_in_idx" in node.attrs) or (ctx.chunk_idx > 0)
        dual_modes = _resolve_bwd_dual_modes(node, M, K, N) if (0 in grad_map and 1 in grad_map) else None
        if dual_modes is not None:
            dx_mode, dw_mode = dual_modes
            tm_dx, tm_dw = _choose_tile_m(M, K), _choose_tile_m(N, K)
            seed_dx = (int(node.id) * 2654435761 + 9973) & 0x7FFFFFFF
            seed_dw = (int(node.id) * 2654435761 + 2 * 9973) & 0x7FFFFFFF
            dy_slot = node.attrs.get("_dy_dual_qcache")
            pfx = f"dyq{dy_slot}_" if dy_slot is not None else "dual_"
            if dy_slot is None:
                quantize_dual_dy_bwd(
                    ctx, dx_mode, dw_mode, dy.ptr, M, N, tm_dx, tm_dw, seed_dx, seed_dw, True, stream, prefix=pfx
                )
            else:
                alloc_dual_dy_buffers(ctx, stream, dx_mode, dw_mode, M, N, tm_dx, tm_dw, pfx)
            w_col_ov = get_weight_cache_override(w, dx_mode, is_col=True)
            _launch_online_blockscaled(
                ctx, dx_mode, dy.ptr, w.ptr, grad_map[0].ptr, M, K, N, 1, stream,
                use_sr_a=True, sr_seed=seed_dx, a_ws_prefix=f"{pfx}dx_", skip_a=True,
                accum_c=dx_acc, b_override=w_col_ov,
            )
            dw_xc = node.attrs.get("_dw_x_qcache")
            b_pfx = f"qcb{dw_xc[1]}_" if dw_xc is not None else ""
            dwx_aux_id = node.attrs.get("_dw_x_aux_id")
            b_ov = None
            if dwx_aux_id is not None:
                aid = int(dwx_aux_id)
                sp_t = ctx.aux.get((aid, "dwx_sp"))
                b_ov = (
                    ctx.get_aux(aid, "dwx_q").ptr,
                    ctx.get_aux(aid, "dwx_sf").ptr,
                    sp_t.ptr if sp_t is not None else 0,
                )
            _launch_online_blockscaled(
                ctx, dw_mode, dy.ptr, x.ptr, grad_map[1].ptr, N, K, M, 2, stream,
                use_sr_a=True, sr_seed=seed_dw, a_ws_prefix=f"{pfx}dw_", skip_a=True,
                b_ws_prefix=b_pfx, skip_b=(dw_xc is not None and dw_xc[0] == "get"),
                accum_c=dw_acc, b_override=b_ov,
            )
            return

        if 0 in grad_map:
            _dispatch_one_gemm(ctx, node, dy.ptr, w.ptr, grad_map[0].ptr, M, K, N, 1, stream, is_bwd=True, accum_c=dx_acc, b_tensor=w)
        if 1 in grad_map:
            _dispatch_one_gemm(ctx, node, dy.ptr, x.ptr, grad_map[1].ptr, N, K, M, 2, stream, is_bwd=True, accum_c=dw_acc)
        return

    raise NotImplementedError(f"launch_gemm cannot handle {node.op}")
