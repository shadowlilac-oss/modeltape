"""SM121A block-scaled (NVFP4 / MXFP8 / FP8) raw & online GEMM launchers + fused epilogue helpers."""

from __future__ import annotations

import ctypes

from modeltape.codegen.gemm_epilogue import (
    GemmEpilogueSpec,
    generate_gemm_epilogue_kernel,
    generate_splitk_epilogue_reducer,
)
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.gemm.horiz import BS_SK_FN_MAP, launch_parallel_splitk_bs
from modeltape.ops.gemm.l2_plan import _bs_smem_bytes, _choose_tile_m
from modeltape.ops.gemm.quant import (
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    _DUMMY_TMAP,
    _get_workspace,
    encode_tma_2d_bf16,
    encode_tma_2d_u8,
    gemm_mode_geometry,
    quantize_online_operands,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr

_BS_FN_MAP = {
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
    (5, 256, True):  "mt_gemm_nvfp4_e8_256_tma",
    (5, 256, False): "mt_gemm_nvfp4_e8_256_stg",
    (5, 128, False): "mt_gemm_nvfp4_e8_128_stg",
    (6, 256, True):  "mt_gemm_fp8_d_256_tma",
    (6, 256, False): "mt_gemm_fp8_d_256_stg",
    (6, 128, False): "mt_gemm_fp8_d_128_stg",
}


def _get_epi_gemm_fn(
    ctx: ExecContext,
    epi_spec: GemmEpilogueSpec,
    mode: int,
    tm: int,
    use_tma_epi: bool,
) -> ctypes.c_void_p:
    actual_tma = bool(use_tma_epi and (not epi_spec.needs_stg_coalesced))
    key = ("gemm", epi_spec.sig_hash(), mode, tm, actual_tma)
    cached = ctx.gemm_epi_kernels.get(key)
    if cached is None:
        gen = generate_gemm_epilogue_kernel(epi_spec, mode, tm, actual_tma)
        cubin, fn = ctx.compile_inline_fn(gen.kname, gen.cuda_source, gen.kname)
        ctx.gemm_epi_kernels[key] = (gen.kname, cubin)
        return fn
    kname, cubin = cached
    return ctx.drv.get_function(kname, cubin.cubin_bytes, kname)


def _get_epi_splitk_fn(ctx: ExecContext, epi_spec: GemmEpilogueSpec) -> ctypes.c_void_p:
    key = ("sk_red", epi_spec.sig_hash())
    cached = ctx.gemm_epi_kernels.get(key)
    if cached is None:
        kname, src = generate_splitk_epilogue_reducer(epi_spec)
        cubin, fn = ctx.compile_inline_fn(kname, src, kname)
        ctx.gemm_epi_kernels[key] = (kname, cubin)
        return fn
    kname, cubin = cached
    return ctx.drv.get_function(kname, cubin.cubin_bytes, kname)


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
    res_ptr: int = 0,
    l2_keep_c: bool = False,
    l2_window: tuple[int, int, float] | None = None,
    epi_spec: GemmEpilogueSpec | None = None,
    epi_extra_ptrs: tuple[int, ...] = (),
) -> None:
    """Direct persistent SM121A block-scaled/FP8 GEMM launcher (modes: 0=NVFP4_D, 1=NVFP4_SP48, 2=MXFP8_D, 3=MXFP8_SP24, 5=NVFP4_E8, 6=FP8_D)."""
    import modeltape.ops.gemm.launch as _launch_pkg

    drv = ctx.drv
    tm = _choose_tile_m(M, N) if tile_m is None else int(tile_m)
    is_sparse, is_e4m3, _, tile_k, _ = gemm_mode_geometry(mode)

    a_kb = 64
    b_kb = 128 if is_sparse else 64
    k_phys_a = K_pad // (2 if is_e4m3 else 4) if is_sparse else (K_pad if is_e4m3 else K_pad // 2)
    k_phys_b = K_pad if is_e4m3 else (K_pad // 2)

    num_m_tiles = cdiv(M, tm)
    num_n_tiles = cdiv(N, 128)
    num_k_tiles = K_pad // tile_k
    total_tiles = num_m_tiles * num_n_tiles

    a_bpe = (0.640625 if is_e4m3 else 0.34375) if is_sparse else (1.0 if mode == 6 else (1.03125 if is_e4m3 else 0.5625))
    b_bpe = (1.015625 if is_e4m3 else 0.53125) if is_sparse else (1.0 if mode == 6 else (1.03125 if is_e4m3 else 0.5625))
    swz_grp, sweep_m, pol_flags, split_k, use_par_sk = _launch_pkg._plan_l2_and_splitk(
        M, N, K_pad, tm, 128, num_k_tiles, a_bpe, b_bpe, allow_parallel_sk=(mode in (0, 2, 5, 6)),
    )
    if epi_spec is not None and (not use_par_sk):
        # Serial split-k cannot apply a nonlinear epilogue per split; run single-pass K loop.
        split_k = 1
    if l2_keep_c and (M * N * 2 <= 18 * 1024 * 1024):
        pol_flags |= 4

    use_tma_epi = (
        (not use_par_sk)
        and (res_ptr == 0)
        and (epi_spec is None or (not epi_spec.needs_stg_coalesced))
        and tm == 256
        and mode in (0, 1, 2, 3, 5, 6)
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
        if epi_spec is not None:
            part_ws = _get_workspace(ctx, stream, "sk_part", split_k * M * N * 4)
            fn_sk = ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", BS_SK_FN_MAP[(mode, tm)])
            drv.launch(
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
                smem_bytes=_bs_smem_bytes(mode, tm, False),
                pdl=True,
                l2_window=l2_window,
            )
            fn_red = _get_epi_splitk_fn(ctx, epi_spec)
            red_args = [
                c_ptr(part_ws.ptr), c_ptr(c_ptr_addr),
                c_i32(M), c_i32(N), c_i32(split_k),
            ] + [c_ptr(p) for p in epi_extra_ptrs]
            drv.launch(
                fn_red,
                (M, cdiv(cdiv(N, 4), 256), 1),
                (256, 1, 1),
                red_args,
                stream,
                pdl=True,
            )
            return
        launch_parallel_splitk_bs(
            ctx, mode, tm, tmap_a, tmap_b, sfa_ptr, sfb_ptr, e_ptr, c_ptr_addr,
            sA_pair_ptr, sB_pair_ptr, outer_scale, M, N, num_k_tiles, split_k,
            num_m_tiles, num_n_tiles, total_tiles, swz_grp, sweep_m, pol_flags,
            accum_c, _bs_smem_bytes(mode, tm, False), stream,
            res_ptr=res_ptr, l2_window=l2_window,
        )
        return
    tmap_c_store = (
        encode_tma_2d_u8(drv, c_ptr_addr, M, N * 2, 128, 8, CU_TENSOR_MAP_SWIZZLE_128B)
        if (use_tma_epi and (not accum_c))
        else _DUMMY_TMAP
    )
    tmap_c_red = (
        encode_tma_2d_bf16(drv, c_ptr_addr, M, N, 64, 8, CU_TENSOR_MAP_SWIZZLE_128B)
        if (use_tma_epi and (accum_c or split_k > 1))
        else _DUMMY_TMAP
    )

    smem = _bs_smem_bytes(mode, tm, use_tma_epi)
    if epi_spec is not None:
        fn = _get_epi_gemm_fn(ctx, epi_spec, mode, tm, use_tma_epi)
        drv.launch(
            fn,
            (total_tiles, 1, 1),
            (384, 1, 1),
            [
                tmap_a, tmap_b, tmap_c_store,
                c_ptr(sfa_ptr), c_ptr(sfb_ptr), c_ptr(e_ptr), c_ptr(c_ptr_addr),
                c_ptr(sA_pair_ptr), c_ptr(sB_pair_ptr), c_f32(outer_scale),
                c_i32(M), c_i32(N), c_i32(num_k_tiles),
                c_i32(0), c_i32(num_k_tiles),
                c_i32(num_m_tiles), c_i32(num_n_tiles), c_i32(total_tiles),
                c_i32(swz_grp), c_i32(sweep_m), c_i32(pol_flags), c_i32(0),
            ] + [c_ptr(p) for p in epi_extra_ptrs],
            stream,
            smem_bytes=smem,
            pdl=True,
            l2_window=l2_window,
        )
        return

    fn = ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", _BS_FN_MAP[(mode, tm, use_tma_epi)])
    for s in range(split_k):
        k0 = (s * num_k_tiles) // split_k
        k1 = ((s + 1) * num_k_tiles) // split_k
        if k1 <= k0:
            continue
        is_acc = 1 if (accum_c or s > 0) else 0
        s_res_ptr = res_ptr if (s == 0) else 0
        drv.launch(
            fn,
            (total_tiles, 1, 1),
            (384, 1, 1),
            [
                tmap_a, tmap_b, tmap_c_red if is_acc else tmap_c_store,
                c_ptr(sfa_ptr), c_ptr(sfb_ptr), c_ptr(e_ptr), c_ptr(c_ptr_addr),
                c_ptr(sA_pair_ptr), c_ptr(sB_pair_ptr), c_f32(outer_scale),
                c_i32(M), c_i32(N), c_i32(num_k_tiles),
                c_i32(k0), c_i32(k1),
                c_i32(num_m_tiles), c_i32(num_n_tiles), c_i32(total_tiles),
                c_i32(swz_grp), c_i32(sweep_m), c_i32(pol_flags), c_i32(is_acc),
                c_ptr(s_res_ptr),
            ],
            stream,
            smem_bytes=smem,
            pdl=True,
            l2_window=l2_window,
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
    col_scale_a_ptr: int = 0,
    x_cmax_a_ptr: int = 0,
    res_ptr: int = 0,
    l2_keep_c: bool = False,
    epi_spec: GemmEpilogueSpec | None = None,
    epi_extra_ptrs: tuple[int, ...] = (),
    force_tm: int | None = None,
) -> None:
    """Online BF16 -> NVFP4/MXFP8 quant (with optional SR & shared-cache bypass) + persistent GEMM."""
    tm = int(force_tm) if force_tm is not None else _choose_tile_m(M, N)
    a_q_ptr, b_q_ptr, sfa_ptr, sfb_ptr, e_ptr, sA_pair_ptr, sB_pair_ptr, M_pad, N_pad, K_pad = (
        quantize_online_operands(
            ctx, mode, a_ptr, b_ptr, M, N, K, tm, op_mode, stream,
            use_sr_a=use_sr_a, sr_seed=sr_seed,
            a_ws_prefix=a_ws_prefix, b_ws_prefix=b_ws_prefix, skip_a=skip_a, skip_b=skip_b,
            b_override=b_override, col_scale_a_ptr=col_scale_a_ptr, x_cmax_a_ptr=x_cmax_a_ptr,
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
        res_ptr=res_ptr,
        l2_keep_c=l2_keep_c,
        l2_window=ctx.active_l2_window if op_mode in (0, 1) else None,
        epi_spec=epi_spec,
        epi_extra_ptrs=epi_extra_ptrs,
    )
