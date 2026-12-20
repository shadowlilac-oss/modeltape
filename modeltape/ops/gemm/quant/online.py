"""Online BF16 -> NVFP4 / NVFP4-E8 / MXFP8 / FP8 and dual-dy backward quantizer launchers."""

from __future__ import annotations

import ctypes

from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.gemm.quant.workspace import (
    _DUAL_DY_FN_MAP,
    _get_workspace,
    alloc_dual_dy_buffers,
    gemm_mode_geometry,
)
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr

_AMAX_SRC = "gemm/quant/amax.cu"
_RUIZ_SRC = "gemm/quant/ruiz_equil.cu"
_QNVFP4_SRC = "gemm/quant/quant_nvfp4.cu"
_QMXFP8_SRC = "gemm/quant/quant_mxfp8.cu"
_QDUAL_BWD_SRC = "gemm/quant/quant_dual_bwd.cu"


def _quantize_nvfp4_operands(
    ctx: ExecContext,
    is_sparse: bool,
    a_ptr: int,
    b_ptr: int,
    a_q_ptr: int,
    b_q_ptr: int,
    sfa_ptr: int,
    sfb_ptr: int,
    e_ptr: int,
    M: int,
    N: int,
    K: int,
    M_pad: int,
    N_pad: int,
    K_pad: int,
    tm: int,
    op_mode: int,
    use_sr_a: bool,
    sr_seed: int,
    stream: ctypes.c_void_p,
    *,
    sA_pair_ptr: int = 0,
    sB_pair_ptr: int = 0,
    skip_a: bool = False,
    skip_b: bool = False,
    rng_state_ptr: int = 0,
    col_scale_a_ptr: int = 0,
    x_cmax_a_ptr: int = 0,
) -> tuple[int, int]:
    """Launch on-GPU amax + BF16 -> NVFP4 quantization for A & B; return (sA_pair_ptr, sB_pair_ptr)."""
    drv = ctx.drv
    sc_ws = _get_workspace(ctx, stream, "scales", 32)
    if not sA_pair_ptr:
        sA_pair_ptr = sc_ws.ptr
    if not sB_pair_ptr:
        sB_pair_ptr = sc_ws.ptr + 16
    fn_amax = ctx.get_csrc_fn(_AMAX_SRC, "mt_fast_amax_bf16")
    a_numel = (K * M) if (op_mode == 2) else (M * K)
    b_numel = (N * K) if (op_mode == 0) else (K * N)
    if not skip_a:
        if op_mode != 2 and (col_scale_a_ptr or x_cmax_a_ptr):
            fn_am_sc = ctx.get_csrc_fn(_RUIZ_SRC, "mt_fast_amax_bf16_colscaled")
            drv.launch(
                fn_am_sc, (1, 1, 1), (256, 1, 1),
                [
                    c_ptr(a_ptr), c_ptr(col_scale_a_ptr),
                    c_ptr(sA_pair_ptr), c_ptr(0), c_ptr(x_cmax_a_ptr),
                    c_i32(M), c_i32(K), c_i32(32),
                ],
                stream,
            )
        else:
            ga = 16 if a_numel > 65536 else 1
            drv.launch(fn_amax, (ga, 1, 1), (256, 1, 1), [c_ptr(a_ptr), c_ptr(sA_pair_ptr), c_i64(a_numel)], stream)
    if not skip_b:
        gb = 16 if b_numel > 65536 else 1
        drv.launch(fn_amax, (gb, 1, 1), (256, 1, 1), [c_ptr(b_ptr), c_ptr(sB_pair_ptr), c_i64(b_numel)], stream)

    # Quantize A: row-wise for NT/NN, transposed col-wise for TN
    if not skip_a:
        if op_mode == 2:
            fn_qa = ctx.get_csrc_fn(_QNVFP4_SRC, "mt_quant_nvfp4_col_sp48" if is_sparse else "mt_quant_nvfp4_col_d16")
            args_a = [c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sfa_ptr)]
            if is_sparse:
                args_a.append(c_ptr(e_ptr))
            args_a.extend([
                c_ptr(sA_pair_ptr), c_i32(K), c_i32(M), c_i32(K_pad), c_i32(M_pad),
                c_i32(tm), c_i32(sr_seed), c_i32(1 if use_sr_a else 0), c_ptr(rng_state_ptr),
            ])
            drv.launch(fn_qa, (M_pad // 128, K_pad // 128, 1), (256, 1, 1), args_a, stream)
        else:
            fn_qa = ctx.get_csrc_fn(_QNVFP4_SRC, "mt_quant_nvfp4_row_sp48" if is_sparse else "mt_quant_nvfp4_row_d16")
            args_a = [c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sfa_ptr)]
            if is_sparse:
                args_a.append(c_ptr(e_ptr))
            args_a.extend([
                c_ptr(sA_pair_ptr), c_i32(M), c_i32(K), c_i32(M_pad), c_i32(K_pad),
                c_i32(tm), c_i32(sr_seed), c_i32(1 if use_sr_a else 0),
                c_ptr(rng_state_ptr), c_ptr(col_scale_a_ptr),
            ])
            drv.launch(fn_qa, (cdiv(M_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1), args_a, stream)

    # Quantize B: row-wise for NT, transposed col-wise for NN/TN
    if not skip_b:
        if op_mode == 0:
            fn_qb = ctx.get_csrc_fn(_QNVFP4_SRC, "mt_quant_nvfp4_row_d32" if is_sparse else "mt_quant_nvfp4_row_d16")
            drv.launch(
                fn_qb, (cdiv(N_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sfb_ptr), c_ptr(sB_pair_ptr),
                    c_i32(N), c_i32(K), c_i32(N_pad), c_i32(K_pad), c_i32(128), c_i32(0), c_i32(0),
                    c_ptr(0), c_ptr(0),
                ],
                stream,
            )
        else:
            fn_qb = ctx.get_csrc_fn(_QNVFP4_SRC, "mt_quant_nvfp4_col_d32" if is_sparse else "mt_quant_nvfp4_col_d16")
            drv.launch(
                fn_qb, (N_pad // 128, K_pad // 128, 1), (256, 1, 1),
                [
                    c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sfb_ptr), c_ptr(sB_pair_ptr),
                    c_i32(K), c_i32(N), c_i32(K_pad), c_i32(N_pad), c_i32(128), c_i32(0), c_i32(0),
                    c_ptr(0),
                ],
                stream,
            )
    return sA_pair_ptr, sB_pair_ptr


def _quantize_nvfp4_e8_operands(
    ctx: ExecContext,
    a_ptr: int,
    b_ptr: int,
    a_q_ptr: int,
    b_q_ptr: int,
    sfa_ptr: int,
    sfb_ptr: int,
    M: int,
    N: int,
    K: int,
    M_pad: int,
    N_pad: int,
    K_pad: int,
    tm: int,
    op_mode: int,
    use_sr_a: bool,
    sr_seed: int,
    stream: ctypes.c_void_p,
    *,
    skip_a: bool = False,
    skip_b: bool = False,
    rng_state_ptr: int = 0,
) -> None:
    """Launch single-pass BF16 -> PTX 9.1 Block-16 UE8M0 FP4 quantizers (ZERO global amax pass!)."""
    drv = ctx.drv
    if not skip_a:
        if op_mode == 2:
            fn_qa = ctx.get_csrc_fn(_QNVFP4_SRC, "mt_quant_nvfp4_e8_col_d16")
            drv.launch(
                fn_qa, (M_pad // 128, K_pad // 128, 1), (256, 1, 1),
                [
                    c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sfa_ptr),
                    c_i32(K), c_i32(M), c_i32(K_pad), c_i32(M_pad),
                    c_i32(tm), c_i32(sr_seed), c_i32(1 if use_sr_a else 0), c_ptr(rng_state_ptr),
                ],
                stream,
            )
        else:
            fn_qa = ctx.get_csrc_fn(_QNVFP4_SRC, "mt_quant_nvfp4_e8_row_d16")
            drv.launch(
                fn_qa, (cdiv(M_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sfa_ptr),
                    c_i32(M), c_i32(K), c_i32(M_pad), c_i32(K_pad),
                    c_i32(tm), c_i32(sr_seed), c_i32(1 if use_sr_a else 0), c_ptr(rng_state_ptr),
                ],
                stream,
            )
    if not skip_b:
        if op_mode == 0:
            fn_qb = ctx.get_csrc_fn(_QNVFP4_SRC, "mt_quant_nvfp4_e8_row_d16")
            drv.launch(
                fn_qb, (cdiv(N_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sfb_ptr),
                    c_i32(N), c_i32(K), c_i32(N_pad), c_i32(K_pad),
                    c_i32(128), c_i32(0), c_i32(0), c_ptr(0),
                ],
                stream,
            )
        else:
            fn_qb = ctx.get_csrc_fn(_QNVFP4_SRC, "mt_quant_nvfp4_e8_col_d16")
            drv.launch(
                fn_qb, (N_pad // 128, K_pad // 128, 1), (256, 1, 1),
                [
                    c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sfb_ptr),
                    c_i32(K), c_i32(N), c_i32(K_pad), c_i32(N_pad),
                    c_i32(128), c_i32(0), c_i32(0), c_ptr(0),
                ],
                stream,
            )


def _quantize_mxfp8_operands(
    ctx: ExecContext,
    is_sparse: bool,
    a_ptr: int,
    b_ptr: int,
    a_q_ptr: int,
    b_q_ptr: int,
    sfa_ptr: int,
    sfb_ptr: int,
    e_ptr: int,
    M: int,
    N: int,
    K: int,
    M_pad: int,
    N_pad: int,
    K_pad: int,
    tm: int,
    op_mode: int,
    use_sr_a: bool,
    sr_seed: int,
    stream: ctypes.c_void_p,
    *,
    skip_a: bool = False,
    skip_b: bool = False,
    rng_state_ptr: int = 0,
) -> None:
    """Launch BF16 -> MXFP8 quantization for A & B (dense or 2:4 sparse)."""
    drv = ctx.drv
    if not skip_a:
        if op_mode == 2:
            fn_qa = ctx.get_csrc_fn(_QMXFP8_SRC, "mt_quant_mxfp8_col_sp24" if is_sparse else "mt_quant_mxfp8_col_d32")
            args_a = [c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sfa_ptr)]
            if is_sparse:
                args_a.append(c_ptr(e_ptr))
            args_a.extend([
                c_i32(K), c_i32(M), c_i32(K_pad), c_i32(M_pad),
                c_i32(tm), c_i32(sr_seed), c_i32(1 if use_sr_a else 0), c_ptr(rng_state_ptr),
            ])
            r_tile_a = 128 if is_sparse else 64
            drv.launch(fn_qa, (M_pad // 128, K_pad // r_tile_a, 1), (256, 1, 1), args_a, stream)
        else:
            fn_qa = ctx.get_csrc_fn(_QMXFP8_SRC, "mt_quant_mxfp8_row_sp24" if is_sparse else "mt_quant_mxfp8_row_d32")
            args_a = [c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sfa_ptr)]
            if is_sparse:
                args_a.append(c_ptr(e_ptr))
            args_a.extend([
                c_i32(M), c_i32(K), c_i32(M_pad), c_i32(K_pad),
                c_i32(tm), c_i32(sr_seed), c_i32(1 if use_sr_a else 0), c_ptr(rng_state_ptr),
            ])
            drv.launch(fn_qa, (cdiv(M_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1), args_a, stream)

    if not skip_b:
        if op_mode == 0:
            fn_qb = ctx.get_csrc_fn(_QMXFP8_SRC, "mt_quant_mxfp8_row_d64" if is_sparse else "mt_quant_mxfp8_row_d32")
            drv.launch(
                fn_qb, (cdiv(N_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sfb_ptr),
                    c_i32(N), c_i32(K), c_i32(N_pad), c_i32(K_pad), c_i32(128), c_i32(0), c_i32(0), c_ptr(0),
                ],
                stream,
            )
        else:
            fn_qb = ctx.get_csrc_fn(_QMXFP8_SRC, "mt_quant_mxfp8_col_d64" if is_sparse else "mt_quant_mxfp8_col_d32")
            r_tile_b = 128 if is_sparse else 64
            drv.launch(
                fn_qb, (N_pad // 128, K_pad // r_tile_b, 1), (256, 1, 1),
                [
                    c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sfb_ptr),
                    c_i32(K), c_i32(N), c_i32(K_pad), c_i32(N_pad), c_i32(128), c_i32(0), c_i32(0), c_ptr(0),
                ],
                stream,
            )


def _quantize_fp8_operands(
    ctx: ExecContext,
    a_ptr: int,
    b_ptr: int,
    a_q_ptr: int,
    b_q_ptr: int,
    M: int,
    N: int,
    K: int,
    M_pad: int,
    N_pad: int,
    K_pad: int,
    op_mode: int,
    use_sr_a: bool,
    sr_seed: int,
    stream: ctypes.c_void_p,
    *,
    sA_pair_ptr: int = 0,
    sB_pair_ptr: int = 0,
    skip_a: bool = False,
    skip_b: bool = False,
    rng_state_ptr: int = 0,
) -> tuple[int, int]:
    """Launch on-GPU amax + BF16 -> Per-Tensor FP8 E4M3 quantizers (ZERO SF, native QMMA.16832)."""
    drv = ctx.drv
    sc_ws = _get_workspace(ctx, stream, "scales", 32)
    if not sA_pair_ptr:
        sA_pair_ptr = sc_ws.ptr
    if not sB_pair_ptr:
        sB_pair_ptr = sc_ws.ptr + 16
    fn_amax = ctx.get_csrc_fn(_AMAX_SRC, "mt_fast_amax_bf16_fp8")
    a_numel = (K * M) if (op_mode == 2) else (M * K)
    b_numel = (N * K) if (op_mode == 0) else (K * N)
    if not skip_a:
        ga = 16 if a_numel > 65536 else 1
        drv.launch(fn_amax, (ga, 1, 1), (256, 1, 1), [c_ptr(a_ptr), c_ptr(sA_pair_ptr), c_i64(a_numel)], stream)
    if not skip_b:
        gb = 16 if b_numel > 65536 else 1
        drv.launch(fn_amax, (gb, 1, 1), (256, 1, 1), [c_ptr(b_ptr), c_ptr(sB_pair_ptr), c_i64(b_numel)], stream)

    if not skip_a:
        if op_mode == 2:
            fn_qa = ctx.get_csrc_fn(_QMXFP8_SRC, "mt_quant_fp8_col")
            drv.launch(
                fn_qa, (M_pad // 128, K_pad // 64, 1), (256, 1, 1),
                [
                    c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sA_pair_ptr),
                    c_i32(K), c_i32(M), c_i32(K_pad), c_i32(M_pad),
                    c_i32(sr_seed), c_i32(1 if use_sr_a else 0), c_ptr(rng_state_ptr),
                ],
                stream,
            )
        else:
            fn_qa = ctx.get_csrc_fn(_QMXFP8_SRC, "mt_quant_fp8_row")
            drv.launch(
                fn_qa, (cdiv(M_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(a_ptr), c_ptr(a_q_ptr), c_ptr(sA_pair_ptr),
                    c_i32(M), c_i32(K), c_i32(M_pad), c_i32(K_pad),
                    c_i32(sr_seed), c_i32(1 if use_sr_a else 0), c_ptr(rng_state_ptr),
                ],
                stream,
            )

    if not skip_b:
        if op_mode == 0:
            fn_qb = ctx.get_csrc_fn(_QMXFP8_SRC, "mt_quant_fp8_row")
            drv.launch(
                fn_qb, (cdiv(N_pad * (K_pad // 16), 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sB_pair_ptr),
                    c_i32(N), c_i32(K), c_i32(N_pad), c_i32(K_pad),
                    c_i32(0), c_i32(0), c_ptr(0),
                ],
                stream,
            )
        else:
            fn_qb = ctx.get_csrc_fn(_QMXFP8_SRC, "mt_quant_fp8_col")
            drv.launch(
                fn_qb, (N_pad // 128, K_pad // 64, 1), (256, 1, 1),
                [
                    c_ptr(b_ptr), c_ptr(b_q_ptr), c_ptr(sB_pair_ptr),
                    c_i32(K), c_i32(N), c_i32(K_pad), c_i32(N_pad),
                    c_i32(0), c_i32(0), c_ptr(0),
                ],
                stream,
            )
    return sA_pair_ptr, sB_pair_ptr


def quantize_online_operands(
    ctx: ExecContext,
    mode: int,
    a_ptr: int,
    b_ptr: int,
    M: int,
    N: int,
    K: int,
    tm: int,
    op_mode: int,
    stream: ctypes.c_void_p,
    *,
    use_sr_a: bool = False,
    sr_seed: int = 12345,
    a_ws_prefix: str = "",
    b_ws_prefix: str = "",
    skip_a: bool = False,
    skip_b: bool = False,
    b_override: tuple[int, int, int] | None = None,
    col_scale_a_ptr: int = 0,
    x_cmax_a_ptr: int = 0,
) -> tuple[int, int, int, int, int, int, int, int, int, int]:
    """Allocate grow-once workspaces and quantize BF16 (A, B) into NVFP4/MXFP8/FP8 operands."""
    is_sparse, is_e4m3, has_sf, tile_k, sf_row_b = gemm_mode_geometry(mode)

    M_pad = cdiv(M, tm) * tm
    N_pad = cdiv(N, 128) * 128
    K_pad = cdiv(K, tile_k) * tile_k
    num_mt = M_pad // tm
    num_nt = N_pad // 128
    num_kt = K_pad // tile_k

    k_phys_a = K_pad // (2 if is_e4m3 else 4) if is_sparse else (K_pad if is_e4m3 else K_pad // 2)
    k_phys_b = K_pad if is_e4m3 else (K_pad // 2)

    a_q_ws = _get_workspace(ctx, stream, f"{a_ws_prefix}aq", M_pad * k_phys_a)
    sfa_ptr = _get_workspace(ctx, stream, f"{a_ws_prefix}sfa", num_mt * num_kt * tm * sf_row_b).ptr if has_sf else 0
    if b_override is not None:
        b_q_ptr, sfb_ptr, sB_ov = b_override
        skip_b = True
    else:
        b_q_ptr = _get_workspace(ctx, stream, f"{b_ws_prefix}bq", N_pad * k_phys_b).ptr
        sfb_ptr = _get_workspace(ctx, stream, f"{b_ws_prefix}sfb", num_nt * num_kt * 128 * sf_row_b).ptr if has_sf else 0
        sB_ov = 0
    e_ws = _get_workspace(ctx, stream, f"{a_ws_prefix}e", max(64, num_mt * num_kt * tm * 16)) if is_sparse else None
    e_ptr = e_ws.ptr if e_ws is not None else 0
    rng_ptr = ctx.get_rng_state().ptr if (use_sr_a and not skip_a) else 0

    if mode == 5:
        sA_pair_ptr, sB_pair_ptr = 0, 0
        _quantize_nvfp4_e8_operands(
            ctx, a_ptr, b_ptr, a_q_ws.ptr, b_q_ptr, sfa_ptr, sfb_ptr,
            M, N, K, M_pad, N_pad, K_pad, tm, op_mode, use_sr_a, sr_seed, stream,
            skip_a=skip_a, skip_b=skip_b, rng_state_ptr=rng_ptr,
        )
    elif mode == 6:
        sA_in = _get_workspace(ctx, stream, f"{a_ws_prefix}sa", 16).ptr if a_ws_prefix else 0
        sB_in = sB_ov if b_override is not None else (_get_workspace(ctx, stream, f"{b_ws_prefix}sb", 16).ptr if b_ws_prefix else 0)
        sA_pair_ptr, sB_pair_ptr = _quantize_fp8_operands(
            ctx, a_ptr, b_ptr, a_q_ws.ptr, b_q_ptr,
            M, N, K, M_pad, N_pad, K_pad, op_mode, use_sr_a, sr_seed, stream,
            sA_pair_ptr=sA_in, sB_pair_ptr=sB_in, skip_a=skip_a, skip_b=skip_b, rng_state_ptr=rng_ptr,
        )
    elif not is_e4m3:
        sA_in = _get_workspace(ctx, stream, f"{a_ws_prefix}sa", 16).ptr if a_ws_prefix else 0
        sB_in = sB_ov if b_override is not None else (_get_workspace(ctx, stream, f"{b_ws_prefix}sb", 16).ptr if b_ws_prefix else 0)
        sA_pair_ptr, sB_pair_ptr = _quantize_nvfp4_operands(
            ctx, is_sparse, a_ptr, b_ptr, a_q_ws.ptr, b_q_ptr, sfa_ptr, sfb_ptr, e_ptr,
            M, N, K, M_pad, N_pad, K_pad, tm, op_mode, use_sr_a, sr_seed, stream,
            sA_pair_ptr=sA_in, sB_pair_ptr=sB_in, skip_a=skip_a, skip_b=skip_b,
            rng_state_ptr=rng_ptr, col_scale_a_ptr=col_scale_a_ptr, x_cmax_a_ptr=x_cmax_a_ptr,
        )
    else:
        sA_pair_ptr, sB_pair_ptr = 0, 0
        _quantize_mxfp8_operands(
            ctx, is_sparse, a_ptr, b_ptr, a_q_ws.ptr, b_q_ptr, sfa_ptr, sfb_ptr, e_ptr,
            M, N, K, M_pad, N_pad, K_pad, tm, op_mode, use_sr_a, sr_seed, stream,
            skip_a=skip_a, skip_b=skip_b, rng_state_ptr=rng_ptr,
        )

    return a_q_ws.ptr, b_q_ptr, sfa_ptr, sfb_ptr, e_ptr, sA_pair_ptr, sB_pair_ptr, M_pad, N_pad, K_pad


def quantize_dual_dy_bwd(
    ctx: ExecContext,
    dx_mode: int,
    dw_mode: int,
    dy_ptr: int,
    M: int,
    N: int,
    tm_dx: int,
    tm_dw: int,
    seed_dx: int,
    seed_dw: int,
    use_sr: bool,
    stream: ctypes.c_void_p,
    *,
    prefix: str = "dual_",
) -> tuple[int, int, int, int, int, int, int, int, int, int, int, int]:
    """Single-read SMEM-tiled BF16 `dy [M, N]` -> BOTH row-wise dX A and col-wise dW A."""
    drv = ctx.drv
    res = alloc_dual_dy_buffers(ctx, stream, dx_mode, dw_mode, M, N, tm_dx, tm_dw, prefix)
    dx_q, dx_sf, dx_e, dx_sp, M_pad_dx, K_pad_dx, dw_q, dw_sf, dw_e, dw_sp, M_pad_dw, K_pad_dw = res

    g_am = 16 if (M * N) > 65536 else 1
    if dx_sp:
        fn_amax_dx = ctx.get_csrc_fn(_AMAX_SRC, "mt_fast_amax_bf16_fp8" if dx_mode == 6 else "mt_fast_amax_bf16")
        drv.launch(fn_amax_dx, (g_am, 1, 1), (256, 1, 1), [c_ptr(dy_ptr), c_ptr(dx_sp), c_i64(M * N)], stream)
    if dw_sp:
        if dx_sp and (dx_mode == 6) == (dw_mode == 6):
            drv.memcpy_d2d_async(dw_sp, dx_sp, 16, stream)
        else:
            fn_amax_dw = ctx.get_csrc_fn(_AMAX_SRC, "mt_fast_amax_bf16_fp8" if dw_mode == 6 else "mt_fast_amax_bf16")
            drv.launch(fn_amax_dw, (g_am, 1, 1), (256, 1, 1), [c_ptr(dy_ptr), c_ptr(dw_sp), c_i64(M * N)], stream)

    gx = cdiv(max(K_pad_dx, M_pad_dw), 128)
    gy = cdiv(max(M_pad_dx, K_pad_dw), 128)
    fn_dual = ctx.get_csrc_fn(_QDUAL_BWD_SRC, _DUAL_DY_FN_MAP[(dx_mode, dw_mode)])
    rng_ptr = ctx.get_rng_state().ptr if use_sr else 0
    drv.launch(
        fn_dual,
        (gx, gy, 1),
        (256, 1, 1),
        [
            c_ptr(dy_ptr),
            c_ptr(dx_q), c_ptr(dx_sf), c_ptr(dx_e), c_ptr(dx_sp),
            c_ptr(dw_q), c_ptr(dw_sf), c_ptr(dw_e), c_ptr(dw_sp),
            c_i32(M), c_i32(N),
            c_i32(M_pad_dx), c_i32(K_pad_dx), c_i32(tm_dx),
            c_i32(M_pad_dw), c_i32(K_pad_dw), c_i32(tm_dw),
            c_i32(seed_dx), c_i32(seed_dw), c_i32(1 if use_sr else 0), c_ptr(rng_ptr),
        ],
        stream,
    )
    return res
