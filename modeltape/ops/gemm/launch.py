"""SM121A (Blackwell GB10) Tensor Core GEMM launchers (BF16 HMMA, NVFP4 OMMA.SF, MXFP8 QMMA.SF)."""

from __future__ import annotations

import ctypes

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
from modeltape.ops.gemm.quant import (
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    _DUMMY_TMAP,
    _DUAL_DY_FN_MAP,
    _get_workspace,
    alloc_dual_dy_buffers,
    encode_tma_2d_u8,
    prepare_gemm_qcache_workspaces,
    quantize_dual_dy_bwd,
    quantize_online_operands,
)
from modeltape.ops.gemm.l2_plan import (
    SM121_NUM_SMS,
    _bs_smem_bytes,
    _choose_tile_m,
    _compute_l2_swizzle,
    _hmma_smem_bytes,
    _plan_l2_and_splitk,
    _plan_l2_single_pass,
)
from modeltape.ops.gemm.horiz import launch_gemm_horiz, launch_parallel_splitk_bs, prepare_gemm_horiz
from modeltape.ops.gemm.weight_cache import get_weight_cache_override
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor


def launch_gemm_bf16_hmma(
    ctx: ExecContext,
    a_ptr: int,
    b_ptr: int,
    c_ptr_addr: int,
    M: int,
    N: int,
    K: int,
    op_mode: int,
    stream: ctypes.c_void_p,
    *,
    accum_c: bool = False,
) -> None:
    """Launch persistent warp-spec SM121A BF16 HMMA.16816.F32 (op_mode: 0=NT, 1=NN, 2=TN)."""
    drv = ctx.drv
    a_inner_bytes = (M * 2) if (op_mode == 2) else (K * 2)
    b_inner_bytes = (K * 2) if (op_mode == 0) else (N * 2)
    use_tma = (
        (a_inner_bytes % 16 == 0)
        and (b_inner_bytes % 16 == 0)
        and (a_ptr % 16 == 0)
        and (b_ptr % 16 == 0)
    )
    tile_m = _choose_tile_m(M, N) if use_tma else 128
    num_m_tiles = cdiv(M, tile_m)
    num_n_tiles = cdiv(N, 128)
    total_tiles = num_m_tiles * num_n_tiles
    swz_grp, sweep_m = _compute_l2_swizzle(M, N, K, tile_m, 128, 2.0, 2.0)

    mode_str = ("nt", "nn", "tn")[op_mode]
    if use_tma:
        fn_name = f"mt_gemm_{mode_str}_bf16_{tile_m}_tma"
        if op_mode == 2:
            tmap_a = encode_tma_2d_u8(drv, a_ptr, K, M * 2, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B)
        else:
            tmap_a = encode_tma_2d_u8(drv, a_ptr, M, K * 2, 64, tile_m, CU_TENSOR_MAP_SWIZZLE_64B)
        if op_mode == 0:
            tmap_b = encode_tma_2d_u8(drv, b_ptr, N, K * 2, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B)
        else:
            tmap_b = encode_tma_2d_u8(drv, b_ptr, K, N * 2, 128, 32, CU_TENSOR_MAP_SWIZZLE_128B)
    else:
        fn_name = f"mt_gemm_{mode_str}_bf16_128_gen"
        tmap_a = _DUMMY_TMAP
        tmap_b = _DUMMY_TMAP

    fn = ctx.get_csrc_fn("gemm/gemm_bf16.cu", fn_name)
    drv.launch(
        fn,
        (total_tiles, 1, 1),
        (384, 1, 1),
        [
            tmap_a, tmap_b,
            c_ptr(a_ptr), c_ptr(b_ptr), c_ptr(c_ptr_addr),
            c_i32(M), c_i32(N), c_i32(K),
            c_i32(num_m_tiles), c_i32(num_n_tiles), c_i32(total_tiles),
            c_i32(swz_grp), c_i32(sweep_m), c_i32(1 if accum_c else 0),
        ],
        stream,
        smem_bytes=_hmma_smem_bytes(tile_m),
    )


def launch_gemm_raw_blockscaled(
    ctx: ExecContext,
    mode: int,
    a_ptr: int,
    b_ptr: int,
    sfa_ptr: int,
    sfb_ptr: int,
    e_ptr: int,
    c_ptr_addr: int,
    M: int,
    N: int,
    K_pad: int,
    stream: ctypes.c_void_p,
    *,
    outer_scale: float = 1.0,
    sA_pair_ptr: int = 0,
    sB_pair_ptr: int = 0,
    tile_m: int | None = None,
    m_rows_phys: int | None = None,
    n_rows_phys: int | None = None,
    accum_c: bool = False,
) -> None:
    """Direct persistent SM121A block-scaled GEMM launcher (modes: 0=NVFP4_D, 1=NVFP4_SP48, 2=MXFP8_D, 3=MXFP8_SP24)."""
    drv = ctx.drv
    tm = _choose_tile_m(M, N) if tile_m is None else int(tile_m)
    is_sparse = mode in (1, 3)
    is_mxfp8 = mode in (2, 3)

    tile_k = (128 if is_mxfp8 else 256) if is_sparse else (64 if is_mxfp8 else 128)
    a_kb = 64
    b_kb = 128 if is_sparse else 64
    k_phys_a = K_pad // (2 if is_mxfp8 else 4) if is_sparse else (K_pad if is_mxfp8 else K_pad // 2)
    k_phys_b = K_pad if is_mxfp8 else (K_pad // 2)

    num_m_tiles = cdiv(M, tm)
    num_n_tiles = cdiv(N, 128)
    num_k_tiles = K_pad // tile_k
    total_tiles = num_m_tiles * num_n_tiles

    a_bpe = (0.640625 if is_mxfp8 else 0.34375) if is_sparse else (1.03125 if is_mxfp8 else 0.5625)
    b_bpe = (1.015625 if is_mxfp8 else 0.53125) if is_sparse else (1.03125 if is_mxfp8 else 0.5625)
    swz_grp, sweep_m, pol_flags, split_k, use_par_sk = _plan_l2_and_splitk(
        M, N, K_pad, tm, 128, num_k_tiles, a_bpe, b_bpe, allow_parallel_sk=(mode in (0, 2)),
    )

    use_tma_epi = (
        (not accum_c)
        and (not use_par_sk)
        and tm == 256
        and mode in (0, 1, 2, 3)
        and (N % 8 == 0)
        and (c_ptr_addr % 16 == 0)
    )
    a_rows = M if m_rows_phys is None else m_rows_phys
    b_rows = N if n_rows_phys is None else n_rows_phys
    tmap_a = encode_tma_2d_u8(drv, a_ptr, a_rows, k_phys_a, a_kb, tm, CU_TENSOR_MAP_SWIZZLE_64B)
    tmap_b = encode_tma_2d_u8(
        drv, b_ptr, b_rows, k_phys_b, b_kb, 128,
        CU_TENSOR_MAP_SWIZZLE_128B if is_sparse else CU_TENSOR_MAP_SWIZZLE_64B,
    )
    if use_par_sk and split_k > 1:
        launch_parallel_splitk_bs(
            ctx, mode, tm, tmap_a, tmap_b, sfa_ptr, sfb_ptr, e_ptr, c_ptr_addr,
            sA_pair_ptr, sB_pair_ptr, outer_scale, M, N, num_k_tiles, split_k,
            num_m_tiles, num_n_tiles, total_tiles, swz_grp, sweep_m, pol_flags,
            accum_c, _bs_smem_bytes(mode, tm, False), stream,
        )
        return
    tmap_c = (
        encode_tma_2d_u8(drv, c_ptr_addr, M, N * 2, 128, 8, CU_TENSOR_MAP_SWIZZLE_128B)
        if use_tma_epi
        else _DUMMY_TMAP
    )

    fn_map = {
        (0, 256, True):  "mt_gemm_nvfp4_d_256_tma",
        (0, 256, False): "mt_gemm_nvfp4_d_256_stg",
        (0, 128, False): "mt_gemm_nvfp4_d_128_stg",
        (1, 256, True):  "mt_gemm_nvfp4_sp_256_tma",
        (1, 256, False): "mt_gemm_nvfp4_sp_256_stg",
        (1, 128, False): "mt_gemm_nvfp4_sp_128_stg",
        (2, 256, True):  "mt_gemm_mxfp8_d_256_tma",
        (2, 256, False): "mt_gemm_mxfp8_d_256_stg",
        (2, 128, False): "mt_gemm_mxfp8_d_128_stg",
        (3, 256, True):  "mt_gemm_mxfp8_sp_256_tma",
        (3, 256, False): "mt_gemm_mxfp8_sp_256_stg",
        (3, 128, False): "mt_gemm_mxfp8_sp_128_stg",
    }
    fn_first = ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", fn_map[(mode, tm, use_tma_epi)])
    smem_first = _bs_smem_bytes(mode, tm, use_tma_epi)
    need_stg = accum_c or (split_k > 1)
    fn_accum = ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", fn_map[(mode, tm, False)]) if need_stg else fn_first
    smem_accum = _bs_smem_bytes(mode, tm, False) if need_stg else smem_first

    for s in range(split_k):
        k0 = (s * num_k_tiles) // split_k
        k1 = ((s + 1) * num_k_tiles) // split_k
        if k1 <= k0:
            continue
        is_acc = 1 if (accum_c or s > 0) else 0
        drv.launch(
            fn_accum if is_acc else fn_first,
            (total_tiles, 1, 1),
            (384, 1, 1),
            [
                tmap_a, tmap_b, _DUMMY_TMAP if is_acc else tmap_c,
                c_ptr(sfa_ptr), c_ptr(sfb_ptr), c_ptr(e_ptr), c_ptr(c_ptr_addr),
                c_ptr(sA_pair_ptr), c_ptr(sB_pair_ptr), c_f32(outer_scale),
                c_i32(M), c_i32(N), c_i32(num_k_tiles),
                c_i32(k0), c_i32(k1),
                c_i32(num_m_tiles), c_i32(num_n_tiles), c_i32(total_tiles),
                c_i32(swz_grp), c_i32(sweep_m), c_i32(pol_flags), c_i32(is_acc),
            ],
            stream,
            smem_bytes=smem_accum if is_acc else smem_first,
        )


def _launch_online_blockscaled(
    ctx: ExecContext,
    mode: int,
    a_ptr: int,
    b_ptr: int,
    c_ptr_addr: int,
    M: int,
    N: int,
    K: int,
    op_mode: int,
    stream: ctypes.c_void_p,
    *,
    use_sr_a: bool = False,
    sr_seed: int = 12345,
    a_ws_prefix: str = "",
    b_ws_prefix: str = "",
    skip_a: bool = False,
    skip_b: bool = False,
    accum_c: bool = False,
    b_override: tuple[int, int, int] | None = None,
) -> None:
    """Online BF16 -> NVFP4/MXFP8 quant (with optional SR & shared-cache bypass) + persistent GEMM."""
    tm = _choose_tile_m(M, N)
    a_q_ptr, b_q_ptr, sfa_ptr, sfb_ptr, e_ptr, sA_pair_ptr, sB_pair_ptr, M_pad, N_pad, K_pad = (
        quantize_online_operands(
            ctx, mode, a_ptr, b_ptr, M, N, K, tm, op_mode, stream,
            use_sr_a=use_sr_a, sr_seed=sr_seed,
            a_ws_prefix=a_ws_prefix, b_ws_prefix=b_ws_prefix, skip_a=skip_a, skip_b=skip_b,
            b_override=b_override,
        )
    )
    launch_gemm_raw_blockscaled(
        ctx, mode,
        a_q_ptr, b_q_ptr, sfa_ptr, sfb_ptr, e_ptr, c_ptr_addr,
        M, N, K_pad, stream,
        outer_scale=1.0,
        sA_pair_ptr=sA_pair_ptr,
        sB_pair_ptr=sB_pair_ptr,
        tile_m=tm,
        m_rows_phys=M_pad,
        n_rows_phys=N_pad,
        accum_c=accum_c,
    )


_BASE_MODE_MAP: dict[str, int] = {"nvfp4": 0, "nvfp4_sparse": 1, "mxfp8": 2, "mxfp8_sparse": 3}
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
    if node.op == OpKind.GEMM_HORIZ:
        prepare_gemm_horiz(ctx, node)
        return
    if node.op == OpKind.GEMM:
        x, w = node.inputs[0], node.inputs[1]
        M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
        dims = [(M, N, K)]
    elif node.op == OpKind.BWD_GEMM:
        n_dy = int(node.attrs["n_out_grads"])
        x, w = node.inputs[n_dy], node.inputs[n_dy + 1]
        M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
        dims = [(M, K, N), (N, K, M)]
    else:
        return
    epi = str(node.attrs.get("epilogue", "") or "").lower().strip()
    st = ctx.streams.get(node.stream)
    fwd_prec = _resolve_precision(node, M, N, K) if node.op == OpKind.GEMM else "bf16"
    bwd_modes = _resolve_bwd_dual_modes(node, M, K, N) if node.op == OpKind.BWD_GEMM else None
    fwd_mode = (0 if fwd_prec == "nvfp4_mixed" else (1 if fwd_prec == "nvfp4_pair_glu" else _BASE_MODE_MAP.get(fwd_prec, -1)))
    prepare_gemm_qcache_workspaces(
        ctx, st,
        fwd_x_qcache=node.attrs.get("_fwd_x_qcache"),
        dw_x_qcache=node.attrs.get("_dw_x_qcache"),
        dy_dual_slot=node.attrs.get("_dy_dual_qcache"),
        is_adaptive_fwd=(fwd_prec in ("nvfp4_adaptive", "nvfp4_adaptive_rr", "nvfp4_adaptive_mixed")),
        fwd_mode=fwd_mode,
        dx_mode=bwd_modes[0] if bwd_modes else -1,
        dw_mode=bwd_modes[1] if bwd_modes else -1,
        M=M, N=N, K=K,
        tm_fwd=_choose_tile_m(M, N),
        tm_dx=_choose_tile_m(M, K),
        tm_dw=_choose_tile_m(N, K),
    )
    for mm, nn, kk in dims:
        prec = _resolve_precision(node, mm, nn, kk)
        if prec == "bf16":
            continue
        is_adv = prec in _ADVANCED_PRECS
        is_sparse = is_adv or (prec in ("nvfp4_sparse", "mxfp8_sparse"))
        is_mxfp8 = prec in ("mxfp8", "mxfp8_sparse")
        tm = _choose_tile_m(mm, nn)
        tk = 256 if (is_sparse and not is_mxfp8) else (128 if is_sparse else (64 if is_mxfp8 else 128))
        mp, np_, kp = cdiv(mm, tm) * tm, cdiv(nn, 128) * 128, cdiv(kk, tk) * tk
        kpa = kp // (2 if is_mxfp8 else 4) if is_sparse else (kp if is_mxfp8 else kp // 2)
        kpb = kp if is_mxfp8 else (kp // 2)
        sfb = 4 if is_mxfp8 else 8
        _get_workspace(ctx, st, "aq", mp * kpa)
        _get_workspace(ctx, st, "bq", np_ * kpb)
        _get_workspace(ctx, st, "sfa", (mp // tm) * (kp // tk) * tm * sfb)
        _get_workspace(ctx, st, "sfb", (np_ // 128) * (kp // tk) * 128 * sfb)
        if is_sparse:
            _get_workspace(ctx, st, "e", (mp // tm) * (kp // tk) * tm * 16)
        if not is_mxfp8:
            _get_workspace(ctx, st, "scales", 32)
        if not is_sparse:
            bpe = 1.03125 if is_mxfp8 else 0.5625
            _, _, _, sk, par_sk = _plan_l2_and_splitk(
                mm, nn, kp, tm, 128, kp // tk, bpe, bpe, allow_parallel_sk=True,
            )
            if par_sk and sk > 1:
                _get_workspace(ctx, st, "sk_part", sk * mm * nn * 4)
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
                )
            elif prec == "nvfp4_pair_glu":
                _launch_online_blockscaled(
                    ctx, 1, a_ptr, b_ptr, c_ptr_addr, M, N, K, 0, stream,
                    use_sr_a=False, sr_seed=seed, a_ws_prefix=a_pfx, skip_a=skip_a,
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
    _launch_online_blockscaled(
        ctx, mode, a_ptr, b_ptr, c_ptr_addr, M, N, K, op_mode, stream,
        use_sr_a=is_bwd, sr_seed=seed, a_ws_prefix=a_pfx, b_ws_prefix=b_pfx,
        skip_a=skip_a, skip_b=skip_b, accum_c=accum_c, b_override=b_ov,
    )


def launch_gemm(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    if node.op == OpKind.GEMM_HORIZ:
        launch_gemm_horiz(ctx, node, ins, outs, stream)
        return
    if node.op == OpKind.GEMM:
        x, w, y = ins[0], ins[1], outs[0]
        _dispatch_one_gemm(ctx, node, x.ptr, w.ptr, y.ptr, numel(x.shape[:-1]), w.shape[0], x.shape[-1], 0, stream, is_bwd=False, b_tensor=w)
        return

    if node.op == OpKind.BWD_GEMM:
        dys, fwd_ins, _, grad_map, _ = extract_bwd_parts(node, ins, outs)
        dy, x, w = dys[0], fwd_ins[0], fwd_ins[1]
        M, K, N = numel(x.shape[:-1]), x.shape[-1], w.shape[0]
        dx_acc = "_dx_accum_in_idx" in node.attrs
        dw_acc = "_dw_accum_in_idx" in node.attrs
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
