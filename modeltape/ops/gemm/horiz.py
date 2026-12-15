"""SM121A launcher & workspace preparation for OpKind.GEMM_HORIZ (2-3 sibling GEMMs sharing X)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ops._ctx import ExecContext, cdiv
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
from modeltape.runtime.cuda_driver import c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor

_HORIZ_SRC = "gemm/fused/gemm_horiz.cu"


def _horiz_smem_bytes(mode: int, tm: int, use_tma_epi: bool) -> int:
    is_fp8 = (mode == 2)
    stages = 3 if tm == 256 else 4
    sf_b = 4 if is_fp8 else 8
    sc_b = 16384 if use_tma_epi else 8192
    raw = stages * (tm * 64 + 128 * 64) + sc_b + stages * (tm * sf_b + 128 * sf_b)
    return ((raw + 127) // 128) * 128 + stages * 16 + 128


def prepare_gemm_horiz(ctx: ExecContext, node: Node) -> None:
    mode = int(node.attrs.get("_horiz_mode", 0))
    x = node.inputs[0]
    ws = node.inputs[1:]
    M, K = numel(x.shape[:-1]), x.shape[-1]
    n_tot = sum(w.shape[0] for w in ws)
    tm = _choose_tile_m(M, n_tot)
    is_fp8 = (mode == 2)
    tk = 64 if is_fp8 else 128
    k_pad = cdiv(K, tk) * tk
    kpb = k_pad if is_fp8 else (k_pad // 2)
    sfb = 4 if is_fp8 else 8
    st = ctx.streams.get(node.stream)

    prepare_gemm_qcache_workspaces(
        ctx, st,
        fwd_x_qcache=node.attrs.get("_fwd_x_qcache"),
        dw_x_qcache=None, dy_dual_slot=None,
        is_adaptive_fwd=False, fwd_mode=mode, dx_mode=-1, dw_mode=-1,
        M=M, N=n_tot, K=K, tm_fwd=tm, tm_dx=128, tm_dw=128,
    )
    # Pre-allocate fallback uncached B workspaces for siblings (tiny/noop when WeightQuantCache hits)
    for g, w in enumerate(ws):
        np_ = cdiv(w.shape[0], 128) * 128
        _get_workspace(ctx, st, f"hz{g}_bq", np_ * kpb)
        _get_workspace(ctx, st, f"hz{g}_sfb", (np_ // 128) * (k_pad // tk) * 128 * sfb)
        if not is_fp8:
            _get_workspace(ctx, st, f"hz{g}_sb", 16)

    kname = (
        ("mt_gemm_horiz_mxfp8_d_256_tma" if tm == 256 else "mt_gemm_horiz_mxfp8_d_128_stg")
        if is_fp8
        else ("mt_gemm_horiz_nvfp4_d_256_tma" if tm == 256 else "mt_gemm_horiz_nvfp4_d_128_stg")
    )
    ctx.get_csrc_fn(_HORIZ_SRC, kname)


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
    tm = _choose_tile_m(M, n_tot)
    M_pad = cdiv(M, tm) * tm
    K_pad = cdiv(K, tk) * tk
    k_phys = K_pad if is_fp8 else (K_pad // 2)

    # 1. Resolve shared quantized A (almost always skip_a=True from _fused_norm_gemm_q!)
    fwd_xc = node.attrs.get("_fwd_x_qcache")
    a_pfx = f"qcf{fwd_xc[1]}_" if fwd_xc is not None else ""
    skip_a = (fwd_xc is not None and fwd_xc[0] == "get")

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
        )
        if g == 0:
            a_q_ptr, sfa_ptr, sa_ptr = aq, sfa, sa
        b_q_ptrs[g], sfb_ptrs[g], sb_ptrs[g], n_pads[g] = bq, sfb, sb, np_g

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

    fn_map = {
        (0, 256, True):  "mt_gemm_horiz_nvfp4_d_256_tma",
        (0, 256, False): "mt_gemm_horiz_nvfp4_d_256_stg",
        (0, 128, False): "mt_gemm_horiz_nvfp4_d_128_stg",
        (2, 256, True):  "mt_gemm_horiz_mxfp8_d_256_tma",
        (2, 256, False): "mt_gemm_horiz_mxfp8_d_256_stg",
        (2, 128, False): "mt_gemm_horiz_mxfp8_d_128_stg",
    }
    fn = ctx.get_csrc_fn(_HORIZ_SRC, fn_map[(mode, tm, use_tma_epi)])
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
) -> None:
    """Launch 1-grid Parallel FP32 Split-K block-scaled GEMM + vectorized FP32->BF16 reduction."""
    from modeltape.runtime.cuda_driver import c_f32, c_i64

    sk_map = {
        (0, 256): "mt_gemm_nvfp4_d_256_sk",
        (0, 128): "mt_gemm_nvfp4_d_128_sk",
        (2, 256): "mt_gemm_mxfp8_d_256_sk",
        (2, 128): "mt_gemm_mxfp8_d_128_sk",
    }
    part_ws = _get_workspace(ctx, stream, "sk_part", split_k * M * N * 4)
    fn_sk = ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", sk_map[(mode, tm)])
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
    )
    mn = M * N
    fn_red = ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", "mt_splitk_reduce_f32_to_bf16")
    ctx.drv.launch(
        fn_red,
        (cdiv(cdiv(mn, 4), 256), 1, 1),
        (256, 1, 1),
        [c_ptr(part_ws.ptr), c_ptr(c_ptr_addr), c_i64(mn), c_i32(split_k), c_i32(1 if accum_c else 0)],
        stream,
    )
