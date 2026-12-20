"""Advanced SM121A GEMM engines: Adaptive 1.25-Pass (det & RR), Fused Quant Epilogues (+RHT), Block-PCA & Low-Rank."""

from __future__ import annotations

import ctypes

from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.gemm.quant import (
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    _get_workspace,
    encode_tma_2d_u8,
    quantize_online_operands,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr, c_u32

_ADAPTIVE_QUANT_SRC = "gemm/advanced/quant_adaptive.cu"
_ADAPTIVE_GEMM_SRC = "gemm/advanced/gemm_adaptive.cu"
_FUSED_EPI_SRC = "gemm/advanced/gemm_fused_epi.cu"
_PCA_SRC = "gemm/advanced/block_pca.cu"
_LOWRANK_SRC = "gemm/advanced/lowrank_residual.cu"

EPI_MODE_MAP: dict[str, int] = {"nvfp4": 1, "mxfp8": 2, "s2f6": 3}


def _adaptive_smem_bytes(tile_m: int) -> int:
    ab_stages = 2
    a_stg = tile_m * 64
    b_stg = 128 * 128
    sfa_stg = tile_m * 8
    sfb_stg = 128 * 8
    e_stg = tile_m * 16
    alias_sc = tile_m == 256
    sc_extra = 0 if alias_sc else 8192
    raw = (
        ab_stages * (a_stg + b_stg + sfa_stg + sfb_stg + e_stg)
        + a_stg
        + sfa_stg
        + sc_extra
        + 512
    )
    return ((raw + 127) // 128) * 128


def _fused_epi_smem_bytes(mode: int) -> int:
    is_sp = mode in (1, 3)
    is_fp8 = mode in (2, 3)
    stages = 3 if is_sp else 4
    b_kb = 128 if is_sp else 64
    sf_b = 4 if is_fp8 else 8
    e_b = 16 if is_sp else 0
    raw = stages * (128 * 64 + 128 * b_kb + 128 * sf_b + 128 * sf_b + 128 * e_b) + 8192 + 512
    return ((raw + 127) // 128) * 128


def _choose_adaptive_tm(M: int, N: int) -> int:
    return 256 if (cdiv(M, 256) * cdiv(N, 128) >= 96) else 128


def launch_gemm_nvfp4_adaptive(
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
    pass2_frac: float = 0.25,
    is_rr: bool = False,
    use_sr_a: bool = False,
    sr_seed: int = 12345,
    x_qcache: tuple[str, int] | None = None,
) -> None:
    """Adaptive 1.25-Pass NVFP4 GEMM (Pass 1 Top-2 + SWAR-complement conditional/RR Pass 2)."""
    from modeltape.ops.gemm.launch import _compute_l2_swizzle, launch_gemm_bf16_hmma

    if min(M, N, K) < 64 or op_mode == 2:
        launch_gemm_bf16_hmma(ctx, a_ptr, b_ptr, c_ptr_addr, M, N, K, op_mode, stream)
        return

    drv = ctx.drv
    tm = _choose_adaptive_tm(M, N)
    tk = 256
    M_pad = cdiv(M, tm) * tm
    N_pad = cdiv(N, 128) * 128
    K_pad = cdiv(K, tk) * tk
    num_mt = M_pad // tm
    num_nt = N_pad // 128
    num_kt = K_pad // tk
    total_tiles = num_mt * num_nt
    num_mk = num_mt * num_kt

    a_pfx = f"qcf{x_qcache[1]}_" if x_qcache is not None else ""
    skip_a = (x_qcache is not None and x_qcache[0] == "get")

    a_top = _get_workspace(ctx, stream, f"{a_pfx}aq", M_pad * (K_pad // 4))
    a_bot = _get_workspace(ctx, stream, f"{a_pfx}aq2", M_pad * (K_pad // 4))
    b_q = _get_workspace(ctx, stream, "bq", N_pad * (K_pad // 2))
    sfa_top = _get_workspace(ctx, stream, f"{a_pfx}sfa", num_mk * tm * 8)
    sfa_bot = _get_workspace(ctx, stream, f"{a_pfx}sfa2", num_mk * tm * 8)
    sfb = _get_workspace(ctx, stream, "sfb", num_nt * num_kt * 128 * 8)
    e_top = _get_workspace(ctx, stream, f"{a_pfx}e", num_mk * tm * 16)
    e_bot_ws = _get_workspace(ctx, stream, "p2_ebot", num_mk * 4)
    e_tot_ws = _get_workspace(ctx, stream, "p2_etot", num_mk * 4)
    p2_sc_ws = _get_workspace(ctx, stream, f"{a_pfx}p2sc" if a_pfx else "p2_scale", num_mk * 4)
    sc_ws = _get_workspace(ctx, stream, "scales", 32)
    sA_ptr = _get_workspace(ctx, stream, f"{a_pfx}sa", 16).ptr if a_pfx else sc_ws.ptr
    sB_ptr = sc_ws.ptr + 16

    fn_amax = ctx.get_csrc_fn("gemm/quant/amax.cu", "mt_fast_amax_bf16")
    if not skip_a:
        drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(a_ptr), c_ptr(sA_ptr), c_i64(M * K)], stream)
    drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(b_ptr), c_ptr(sB_ptr), c_i64(N * K)], stream)

    if not skip_a:
        drv.memset_async(e_bot_ws.ptr, 0, num_mk * 4, stream)
        drv.memset_async(e_tot_ws.ptr, 0, num_mk * 4, stream)

        fn_qa = ctx.get_csrc_fn(_ADAPTIVE_QUANT_SRC, "mt_quant_nvfp4_adaptive_row")
        rng_ptr = ctx.get_rng_state().ptr if use_sr_a else 0
        drv.launch(
            fn_qa,
            (cdiv(M_pad * (K_pad // 16), 256), 1, 1),
            (256, 1, 1),
            [
                c_ptr(a_ptr), c_ptr(a_top.ptr), c_ptr(sfa_top.ptr), c_ptr(e_top.ptr),
                c_ptr(a_bot.ptr), c_ptr(sfa_bot.ptr), c_ptr(e_bot_ws.ptr), c_ptr(e_tot_ws.ptr),
                c_ptr(sA_ptr), c_i32(M), c_i32(K), c_i32(M_pad), c_i32(K_pad),
                c_i32(tm), c_u32(sr_seed), c_i32(1 if use_sr_a else 0), c_ptr(rng_ptr),
            ],
            stream,
        )

        fn_p2 = ctx.get_csrc_fn(_ADAPTIVE_QUANT_SRC, "mt_adaptive_build_pass2_scales")
        drv.launch(
            fn_p2, (1, 1, 1), (256, 1, 1),
            [
                c_ptr(e_bot_ws.ptr), c_ptr(e_tot_ws.ptr), c_ptr(p2_sc_ws.ptr),
                c_i32(num_mk), c_f32(pass2_frac), c_i32(1 if is_rr else 0), c_u32(sr_seed),
            ],
            stream,
        )

    if op_mode == 0:
        fn_qb = ctx.get_csrc_fn("gemm/quant/quant_nvfp4.cu", "mt_quant_nvfp4_row_d32")
        drv.launch(
            fn_qb, (cdiv(N_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
            [
                c_ptr(b_ptr), c_ptr(b_q.ptr), c_ptr(sfb.ptr), c_ptr(sB_ptr),
                c_i32(N), c_i32(K), c_i32(N_pad), c_i32(K_pad), c_i32(128), c_i32(0), c_i32(0),
                c_ptr(0), c_ptr(0),
            ],
            stream,
        )
    else:
        fn_qb = ctx.get_csrc_fn("gemm/quant/quant_nvfp4.cu", "mt_quant_nvfp4_col_d32")
        drv.launch(
            fn_qb, (N_pad // 128, K_pad // 128, 1), (256, 1, 1),
            [
                c_ptr(b_ptr), c_ptr(b_q.ptr), c_ptr(sfb.ptr), c_ptr(sB_ptr),
                c_i32(K), c_i32(N), c_i32(K_pad), c_i32(N_pad), c_i32(128), c_i32(0), c_i32(0),
                c_ptr(0),
            ],
            stream,
        )

    swz_grp, sweep_m = _compute_l2_swizzle(M, N, K_pad, tm, 128, 0.42, 0.53125)
    tmap_a = encode_tma_2d_u8(drv, a_top.ptr, M_pad, K_pad // 4, 64, tm, CU_TENSOR_MAP_SWIZZLE_64B)
    tmap_a2 = encode_tma_2d_u8(drv, a_bot.ptr, M_pad, K_pad // 4, 64, tm, CU_TENSOR_MAP_SWIZZLE_64B)
    tmap_b = encode_tma_2d_u8(drv, b_q.ptr, N_pad, K_pad // 2, 128, 128, CU_TENSOR_MAP_SWIZZLE_128B)
    fn_gemm = ctx.get_csrc_fn(_ADAPTIVE_GEMM_SRC, f"mt_gemm_nvfp4_adaptive_{tm}")
    drv.launch(
        fn_gemm,
        (total_tiles, 1, 1),
        (384, 1, 1),
        [
            tmap_a, tmap_a2, tmap_b,
            c_ptr(sfa_top.ptr), c_ptr(sfa_bot.ptr), c_ptr(sfb.ptr), c_ptr(e_top.ptr),
            c_ptr(p2_sc_ws.ptr), c_ptr(c_ptr_addr), c_ptr(sA_ptr), c_ptr(sB_ptr),
            c_f32(1.0), c_i32(M), c_i32(N), c_i32(num_kt),
            c_i32(num_mt), c_i32(num_nt), c_i32(total_tiles), c_i32(swz_grp), c_i32(sweep_m),
        ],
        stream,
        smem_bytes=_adaptive_smem_bytes(tm),
    )


def launch_gemm_fused_epilogue(
    ctx: ExecContext,
    mode: int,
    epilogue: str,
    a_ptr: int,
    b_ptr: int,
    out_data_ptr: int,
    out_sf_ptr: int,
    M: int,
    N: int,
    K: int,
    op_mode: int,
    stream: ctypes.c_void_p,
    *,
    use_rht: bool = False,
    rht_mask: int = 0xA55A3CC3,
    use_sr_a: bool = False,
    sr_seed: int = 12345,
) -> None:
    """Launch block-scaled GEMM writing quantized NVFP4 / MXFP8 / S2F6 (+ optional RHT-32) directly."""
    from modeltape.ops.gemm.launch import _compute_l2_swizzle

    epi = epilogue.lower()
    if epi not in EPI_MODE_MAP:
        raise ValueError(f"Unsupported fused GEMM epilogue={epilogue!r} (expected nvfp4|mxfp8|s2f6)")
    if mode not in (0, 1, 2):
        mode = 0

    drv = ctx.drv
    tm = 128
    is_sp = mode == 1
    is_fp8 = mode == 2
    tk = 256 if is_sp else (64 if is_fp8 else 128)
    a_q, b_q, sfa, sfb, e_ptr, sA_p, sB_p, M_pad, N_pad, K_pad = quantize_online_operands(
        ctx, mode, a_ptr, b_ptr, M, N, K, tm, op_mode, stream, use_sr_a=use_sr_a, sr_seed=sr_seed,
    )
    kpa = K_pad // 4 if is_sp else (K_pad if is_fp8 else K_pad // 2)
    kpb = K_pad if is_fp8 else K_pad // 2
    num_mt, num_nt, num_kt = cdiv(M, tm), cdiv(N, 128), K_pad // tk
    total_tiles = num_mt * num_nt
    swz_grp, sweep_m = _compute_l2_swizzle(M, N, K_pad, tm, 128, 0.56, 0.56)

    tmap_a = encode_tma_2d_u8(drv, a_q, M_pad, kpa, 64, tm, CU_TENSOR_MAP_SWIZZLE_64B)
    tmap_b = encode_tma_2d_u8(
        drv, b_q, N_pad, kpb, 128 if is_sp else 64, 128,
        CU_TENSOR_MAP_SWIZZLE_128B if is_sp else CU_TENSOR_MAP_SWIZZLE_64B,
    )
    mode_tag = {0: "nvfp4_d", 1: "nvfp4_sp", 2: "mxfp8_d"}[mode]
    rht_ok = use_rht and mode == 0 and epi in ("nvfp4", "s2f6")
    fn_name = f"mt_gemm_{mode_tag}_epi_{epi}{'_rht' if rht_ok else ''}"
    fn = ctx.get_csrc_fn(_FUSED_EPI_SRC, fn_name)
    drv.launch(
        fn, (total_tiles, 1, 1), (384, 1, 1),
        [
            tmap_a, tmap_b, c_ptr(sfa), c_ptr(sfb), c_ptr(e_ptr),
            c_ptr(out_data_ptr), c_ptr(out_sf_ptr), c_ptr(sA_p), c_ptr(sB_p),
            c_f32(1.0), c_u32(rht_mask), c_i32(M), c_i32(N), c_i32(num_kt),
            c_i32(num_mt), c_i32(num_nt), c_i32(total_tiles), c_i32(swz_grp), c_i32(sweep_m),
        ],
        stream,
        smem_bytes=_fused_epi_smem_bytes(mode),
    )


def dequant_gemm_epi_to_bf16(
    ctx: ExecContext,
    q_data_ptr: int,
    q_sf_ptr: int,
    dst_bf16_ptr: int,
    M: int,
    N: int,
    epilogue: str,
    stream: ctypes.c_void_p,
    *,
    inv_rht: bool = False,
    rht_mask: int = 0xA55A3CC3,
) -> None:
    """Dequantize fused GEMM epilogue (NVFP4/MXFP8/S2F6 + optional inverse RHT-32) to BF16."""
    epi_id = EPI_MODE_MAP[epilogue.lower()]
    n_blk32 = M * (N // 32)
    fn = ctx.get_csrc_fn(_FUSED_EPI_SRC, "mt_dequant_gemm_epi_to_bf16")
    ctx.drv.launch(
        fn, (cdiv(n_blk32, 256), 1, 1), (256, 1, 1),
        [
            c_ptr(q_data_ptr), c_ptr(q_sf_ptr), c_ptr(dst_bf16_ptr),
            c_i32(M), c_i32(N), c_i32(epi_id), c_i32(1 if inv_rht else 0), c_u32(rht_mask),
        ],
        stream,
    )


def launch_gemm_nvfp4_pca(
    ctx: ExecContext,
    a_ptr: int,
    b_ptr: int,
    c_ptr_addr: int,
    M: int,
    N: int,
    K: int,
    stream: ctypes.c_void_p,
    *,
    pass2_frac: float = 0.15,
    sr_seed: int = 12345,
) -> None:
    """On-GPU 8x8 Block-PCA rotation X'=XQ, W'=WQ followed by Adaptive 1.15-Pass NVFP4 GEMM."""
    from modeltape.ops.gemm.launch import launch_gemm_bf16_hmma

    if min(M, N, K) < 64 or K < 8:
        launch_gemm_bf16_hmma(ctx, a_ptr, b_ptr, c_ptr_addr, M, N, K, 0, stream)
        return

    drv = ctx.drv
    n_blks = K // 8
    q_ws = _get_workspace(ctx, stream, "pca_q", n_blks * 64 * 4)
    xr_ws = _get_workspace(ctx, stream, "pca_xr", M * K * 2)
    wr_ws = _get_workspace(ctx, stream, "pca_wr", N * K * 2)

    fn_fit = ctx.get_csrc_fn(_PCA_SRC, "mt_block_pca_fit_8x8")
    drv.launch(fn_fit, (n_blks, 1, 1), (256, 1, 1), [c_ptr(a_ptr), c_ptr(q_ws.ptr), c_i32(M), c_i32(K)], stream)

    fn_rot = ctx.get_csrc_fn(_PCA_SRC, "mt_block_pca_rotate_bf16")
    k_blks = cdiv(K, 8)
    drv.launch(fn_rot, (cdiv(M * k_blks, 256), 1, 1), (256, 1, 1), [c_ptr(a_ptr), c_ptr(q_ws.ptr), c_ptr(xr_ws.ptr), c_i32(M), c_i32(K)], stream)
    drv.launch(fn_rot, (cdiv(N * k_blks, 256), 1, 1), (256, 1, 1), [c_ptr(b_ptr), c_ptr(q_ws.ptr), c_ptr(wr_ws.ptr), c_i32(N), c_i32(K)], stream)

    launch_gemm_nvfp4_adaptive(
        ctx, xr_ws.ptr, wr_ws.ptr, c_ptr_addr, M, N, K, 0, stream,
        pass2_frac=pass2_frac, is_rr=False, use_sr_a=False, sr_seed=sr_seed,
    )


def launch_gemm_nvfp4_lowrank(
    ctx: ExecContext,
    a_ptr: int,
    b_ptr: int,
    c_ptr_addr: int,
    M: int,
    N: int,
    K: int,
    stream: ctypes.c_void_p,
    *,
    rank: int = 8,
    power_iters: int = 2,
    seed: int = 12345,
) -> None:
    """Sparse 4:8 Base Weight W_4:8 + Compact Dense Rank-r Residual U V^T (`nvfp4_lowrank`)."""
    from modeltape.ops.gemm.launch import _choose_tile_m, launch_gemm_bf16_hmma, launch_gemm_raw_blockscaled

    r = max(1, min(32, int(rank)))
    if min(M, N, K) < 64:
        launch_gemm_bf16_hmma(ctx, a_ptr, b_ptr, c_ptr_addr, M, N, K, 0, stream)
        return

    drv = ctx.drv
    # Compute Y_T [N, M] = W_4:8 [N, K] @ X_d32^T [M, K] (W on sparse operand A, X on dense operand B!)
    tm = _choose_tile_m(N, M)
    tk = 256
    N_pad = cdiv(N, tm) * tm
    M_pad = cdiv(M, 128) * 128
    K_pad = cdiv(K, tk) * tk
    num_nt, num_mt, num_kt = N_pad // tm, M_pad // 128, K_pad // tk

    w_sp = _get_workspace(ctx, stream, "aq", N_pad * (K_pad // 4))
    x_q = _get_workspace(ctx, stream, "bq", M_pad * (K_pad // 2))
    sfw = _get_workspace(ctx, stream, "sfa", num_nt * num_kt * tm * 8)
    sfx = _get_workspace(ctx, stream, "sfb", num_mt * num_kt * 128 * 8)
    ew = _get_workspace(ctx, stream, "e", num_nt * num_kt * tm * 16)
    sc_ws = _get_workspace(ctx, stream, "scales", 32)
    sW_ptr, sX_ptr = sc_ws.ptr, sc_ws.ptr + 16

    u_ws = _get_workspace(ctx, stream, "lr_u", N * r * 4)
    v_ws = _get_workspace(ctx, stream, "lr_v", r * K * 4)
    xv_ws = _get_workspace(ctx, stream, "lr_xv", M * r * 4)
    yt_ws = _get_workspace(ctx, stream, "lr_yt", N * M * 2)

    fn_amax = ctx.get_csrc_fn("gemm/quant/amax.cu", "mt_fast_amax_bf16")
    drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(b_ptr), c_ptr(sW_ptr), c_i64(N * K)], stream)
    drv.launch(fn_amax, (1, 1, 1), (256, 1, 1), [c_ptr(a_ptr), c_ptr(sX_ptr), c_i64(M * K)], stream)

    # 1. LoSparse subspace order: extract top-r U V^T directly from W (zero 4:8 masking distortion!)
    fn_init = ctx.get_csrc_fn(_LOWRANK_SRC, "mt_lowrank_init_v")
    fn_abt = ctx.get_csrc_fn(_LOWRANK_SRC, "mt_lowrank_a_bt_f32")
    fn_orth = ctx.get_csrc_fn(_LOWRANK_SRC, "mt_lowrank_orthonormalize_u")
    fn_utr = ctx.get_csrc_fn(_LOWRANK_SRC, "mt_lowrank_ut_r_f32")
    drv.launch(fn_init, (cdiv(r * K, 256), 1, 1), (256, 1, 1), [c_ptr(v_ws.ptr), c_i32(r), c_i32(K), c_u32(seed)], stream)
    n_splits = 8 if N >= 512 else 1
    for _ in range(max(1, int(power_iters))):
        drv.launch(fn_abt, (N, 1, 1), (256, 1, 1), [c_ptr(b_ptr), c_ptr(v_ws.ptr), c_ptr(u_ws.ptr), c_i32(N), c_i32(K), c_i32(r)], stream)
        drv.launch(fn_orth, (1, 1, 1), (256, 1, 1), [c_ptr(u_ws.ptr), c_i32(N), c_i32(r)], stream)
        if n_splits > 1:
            drv.memset_async(v_ws.ptr, 0, r * K * 4, stream)
        drv.launch(fn_utr, (cdiv(K, 256), r, n_splits), (256, 1, 1), [c_ptr(u_ws.ptr), c_ptr(b_ptr), c_ptr(v_ws.ptr), c_i32(N), c_i32(K), c_i32(r)], stream)

    # 2. Fused register-resident residual prune: W_4:8 = quant_sp48(W - U @ V) (zero DRAM residual buffer!)
    fn_sub_q = ctx.get_csrc_fn(_LOWRANK_SRC, "mt_lowrank_sub_uv_and_quant_w_sp48")
    drv.launch(
        fn_sub_q, (cdiv(N_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
        [
            c_ptr(b_ptr), c_ptr(u_ws.ptr), c_ptr(v_ws.ptr),
            c_ptr(w_sp.ptr), c_ptr(sfw.ptr), c_ptr(ew.ptr), c_ptr(sW_ptr),
            c_i32(N), c_i32(K), c_i32(r), c_i32(N_pad), c_i32(K_pad), c_i32(tm),
        ],
        stream,
    )

    fn_qx = ctx.get_csrc_fn("gemm/quant/quant_nvfp4.cu", "mt_quant_nvfp4_row_d32")
    drv.launch(
        fn_qx, (cdiv(M_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
        [
            c_ptr(a_ptr), c_ptr(x_q.ptr), c_ptr(sfx.ptr), c_ptr(sX_ptr),
            c_i32(M), c_i32(K), c_i32(M_pad), c_i32(K_pad), c_i32(128), c_i32(0), c_i32(0),
            c_ptr(0), c_ptr(0),
        ],
        stream,
    )

    # Sparse 4:8 base GEMM: Y_T [N, M] = W_4:8 @ X^T
    launch_gemm_raw_blockscaled(
        ctx, 1, w_sp.ptr, x_q.ptr, sfw.ptr, sfx.ptr, ew.ptr, yt_ws.ptr,
        N, M, K_pad, stream,
        outer_scale=1.0, sA_pair_ptr=sW_ptr, sB_pair_ptr=sX_ptr,
        tile_m=tm, m_rows_phys=N_pad, n_rows_phys=M_pad,
    )

    # Compact rank-r projection XV = X @ V^T + fused transpose-add Y = Y_T^T + XV @ U^T
    drv.launch(fn_abt, (M, 1, 1), (256, 1, 1), [c_ptr(a_ptr), c_ptr(v_ws.ptr), c_ptr(xv_ws.ptr), c_i32(M), c_i32(K), c_i32(r)], stream)
    fn_add = ctx.get_csrc_fn(_LOWRANK_SRC, "mt_lowrank_transpose_add_uv")
    drv.launch(
        fn_add, (cdiv(N, 32), cdiv(M, 32), 1), (32, 8, 1),
        [c_ptr(yt_ws.ptr), c_ptr(xv_ws.ptr), c_ptr(u_ws.ptr), c_ptr(c_ptr_addr), c_i32(M), c_i32(N), c_i32(r)],
        stream,
    )
