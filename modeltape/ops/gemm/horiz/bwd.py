"""SM121A launchers & workspace preparation for OpKind.BWD_GEMM_HORIZ (K-concat dX + V-concat dW)."""

from __future__ import annotations

import ctypes

from modeltape.ir.graph import Node, numel
from modeltape.ops._ctx import ExecContext, cdiv
from modeltape.ops.gemm.horiz.common import (
    _BWD_HORIZ_DW_SRC,
    _BWD_HORIZ_DX_SRC,
    _KCAT_FN_MAP,
    _VCAT_FN_MAP,
    _VCAT_SK_FN_MAP,
    _horiz_smem_bytes,
    _l2_chunk_m_cands,
)
from modeltape.ops.gemm.l2_plan import _choose_tile_m, _plan_l2_and_splitk, _plan_l2_single_pass
from modeltape.ops.gemm.quant import (
    CU_TENSOR_MAP_SWIZZLE_64B,
    CU_TENSOR_MAP_SWIZZLE_128B,
    _DUMMY_TMAP,
    _get_workspace,
    alloc_dual_dy_buffers,
    encode_tma_2d_bf16,
    encode_tma_2d_u8,
    quantize_dual_dy_bwd,
    quantize_online_operands,
)
from modeltape.ops.gemm.weight_cache import get_weight_cache_override
from modeltape.runtime.cuda_driver import c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def prepare_bwd_gemm_horiz(ctx: ExecContext, node: Node) -> None:
    """Eager workspace pre-allocation & cubin compile for OpKind.BWD_GEMM_HORIZ."""
    G = int(node.attrs["_horiz_g"])
    dx_mode = int(node.attrs["_horiz_dx_mode"])
    dw_mode = int(node.attrs["_horiz_dw_mode"])
    x = node.inputs[0]
    ws = node.inputs[1 + G : 1 + 2 * G]
    M, K = numel(x.shape[:-1]), x.shape[-1]
    m_cands = _l2_chunk_m_cands(node, M, x.shape)
    n_list = [int(w.shape[0]) for w in ws]
    n_tot = sum(n_list)
    tm_dw = _choose_tile_m(n_tot, K)
    st = ctx.streams.get(node.stream)
    ctx.get_rng_state()

    is_fp8_dx = (dx_mode == 2)
    is_fp8_dw = (dw_mode == 2)
    tk_dx = 64 if is_fp8_dx else 128
    tk_dw = 64 if is_fp8_dw else 128
    sfb_dx = 4 if is_fp8_dx else 8
    sfb_dw = 4 if is_fp8_dw else 8

    dy_slots = node.attrs.get("_dy_dual_qcache_slots") or {}
    kp_dx_k = cdiv(K, 128) * 128
    for g, ng in enumerate(n_list):
        pfx = f"dyq{dy_slots[g]}_" if g in dy_slots else f"bhz{g}_"
        for mc in m_cands:
            alloc_dual_dy_buffers(ctx, st, dx_mode, dw_mode, mc, ng, _choose_tile_m(mc, K), tm_dw, pfx)
        # Fallback uncached col-wise weight workspace (noop when WeightQuantCache hits)
        np_dx = cdiv(ng, tk_dx) * tk_dx
        kpb_dx = np_dx if is_fp8_dx else (np_dx // 2)
        _get_workspace(ctx, st, f"bhz{g}_w_bq", kp_dx_k * kpb_dx)
        _get_workspace(ctx, st, f"bhz{g}_w_sfb", (kp_dx_k // 128) * (np_dx // tk_dx) * 128 * sfb_dx)
        if dx_mode == 0:
            _get_workspace(ctx, st, f"bhz{g}_w_sb", 16)

    # Shared X^T workspace for V-concat dW (skip if pre-quantized via _dw_x_aux_id)
    dw_xc = node.attrs.get("_dw_x_qcache")
    b_pfx = f"qcb{dw_xc[1]}_" if dw_xc is not None else ""
    mp_dw = cdiv(M, tk_dw) * tk_dw
    if "_dw_x_aux_id" not in node.attrs:
        kpb_dw = mp_dw if is_fp8_dw else (mp_dw // 2)
        _get_workspace(ctx, st, f"{b_pfx}bq", kp_dx_k * kpb_dw)
        _get_workspace(ctx, st, f"{b_pfx}sfb", (kp_dx_k // 128) * (mp_dw // tk_dw) * 128 * sfb_dw)
        if dw_mode == 0:
            _get_workspace(ctx, st, f"{b_pfx}sb", 16)
    if dw_mode == 0:
        _get_workspace(ctx, st, "scales", 32)

    bpe_dw = 1.03125 if is_fp8_dw else 0.5625
    for mc in m_cands:
        tm_dx_c = _choose_tile_m(mc, K)
        use_tma_dx = (tm_dx_c == 256) and (K % 8 == 0)
        ctx.get_csrc_fn(_BWD_HORIZ_DX_SRC, _KCAT_FN_MAP[(dx_mode, tm_dx_c, use_tma_dx)])
        mp_dw_c = cdiv(mc, tk_dw) * tk_dw
        _, _, _, sk, par_sk = _plan_l2_and_splitk(
            n_tot, K, mp_dw_c, tm_dw, 128, mp_dw_c // tk_dw, bpe_dw, bpe_dw, allow_parallel_sk=True,
        )
        if par_sk and sk > 1:
            tot_sk_bytes = sum(((sk * ng * K * 4 + 255) & ~255) for ng in n_list)
            _get_workspace(ctx, st, "sk_part", tot_sk_bytes)
            ctx.get_csrc_fn(_BWD_HORIZ_DW_SRC, _VCAT_SK_FN_MAP[(dw_mode, tm_dw)])
            ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", "mt_splitk_reduce_f32_to_bf16")
        else:
            use_tma_dw = (tm_dw == 256) and (K % 8 == 0)
            ctx.get_csrc_fn(_BWD_HORIZ_DW_SRC, _VCAT_FN_MAP[(dw_mode, tm_dw, use_tma_dw)])


def _launch_bwd_horiz_kcat_dx(
    ctx: ExecContext,
    G: int,
    dx_mode: int,
    is_fp8_dx: bool,
    tk_dx: int,
    M: int,
    K: int,
    tm_dx: int,
    mp_dx: int,
    kp_w: int,
    kp_dx_list: list[int],
    dx_q_ptrs: list[int],
    dx_sf_ptrs: list[int],
    dx_sp_ptrs: list[int],
    w_q_ptrs: list[int],
    w_sf_ptrs: list[int],
    w_sp_ptrs: list[int],
    dx_out: GpuTensor,
    dx_acc: bool,
    stream: ctypes.c_void_p,
) -> None:
    """Launch ONE persistent K-concat CLC GEMM for dX = sum_g dY_g @ W_g."""
    drv = ctx.drv
    tmap_a_dx = []
    tmap_b_dx = []
    num_kt_dx = [0, 0, 0]
    for g in range(3):
        if g < G:
            kp_g = kp_dx_list[g]
            k_phys_g = kp_g if is_fp8_dx else (kp_g // 2)
            num_kt_dx[g] = kp_g // tk_dx
            tmap_a_dx.append(encode_tma_2d_u8(drv, dx_q_ptrs[g], mp_dx, k_phys_g, 64, tm_dx, CU_TENSOR_MAP_SWIZZLE_64B))
            tmap_b_dx.append(encode_tma_2d_u8(drv, w_q_ptrs[g], kp_w, k_phys_g, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B))
        else:
            tmap_a_dx.append(_DUMMY_TMAP)
            tmap_b_dx.append(_DUMMY_TMAP)

    use_tma_dx = (tm_dx == 256) and (K % 8 == 0) and (dx_out.ptr % 16 == 0)
    if use_tma_dx:
        tmap_c_dx = (
            encode_tma_2d_bf16(drv, dx_out.ptr, M, K, 64, 8, CU_TENSOR_MAP_SWIZZLE_128B)
            if dx_acc
            else encode_tma_2d_u8(drv, dx_out.ptr, M, K * 2, 128, 8, CU_TENSOR_MAP_SWIZZLE_128B)
        )
    else:
        tmap_c_dx = _DUMMY_TMAP

    num_mt_dx = cdiv(M, tm_dx)
    num_nt_dx = cdiv(K, 128)
    k_tot_pad = sum(kp_dx_list[:G])
    bpe_dx = 1.03125 if is_fp8_dx else 0.5625
    swz_dx, sweep_dx, pol_dx, _ = _plan_l2_single_pass(
        num_mt_dx, num_nt_dx, M * k_tot_pad * bpe_dx, K * k_tot_pad * bpe_dx, tm_dx * k_tot_pad * bpe_dx, 128 * k_tot_pad * bpe_dx
    )
    fn_kcat = ctx.get_csrc_fn(_BWD_HORIZ_DX_SRC, _KCAT_FN_MAP[(dx_mode, tm_dx, use_tma_dx)])
    drv.launch(
        fn_kcat,
        (num_mt_dx * num_nt_dx, 1, 1),
        (384, 1, 1),
        [
            tmap_a_dx[0], tmap_a_dx[1], tmap_a_dx[2],
            tmap_b_dx[0], tmap_b_dx[1], tmap_b_dx[2],
            tmap_c_dx,
            c_ptr(dx_sf_ptrs[0]), c_ptr(dx_sf_ptrs[1]), c_ptr(dx_sf_ptrs[2]),
            c_ptr(w_sf_ptrs[0]), c_ptr(w_sf_ptrs[1]), c_ptr(w_sf_ptrs[2]),
            c_ptr(dx_out.ptr),
            c_ptr(dx_sp_ptrs[0]), c_ptr(dx_sp_ptrs[1]), c_ptr(dx_sp_ptrs[2]),
            c_ptr(w_sp_ptrs[0]), c_ptr(w_sp_ptrs[1]), c_ptr(w_sp_ptrs[2]),
            c_i32(M), c_i32(K),
            c_i32(num_kt_dx[0]), c_i32(num_kt_dx[1]), c_i32(num_kt_dx[2]),
            c_i32(num_mt_dx), c_i32(num_nt_dx),
            c_i32(swz_dx), c_i32(sweep_dx), c_i32(pol_dx), c_i32(1 if dx_acc else 0),
        ],
        stream,
        smem_bytes=_horiz_smem_bytes(dx_mode, tm_dx, use_tma_dx),
        pdl=True,
        l2_window=ctx.active_l2_window,
    )


def _launch_bwd_horiz_vcat_dw(
    ctx: ExecContext,
    node: Node,
    G: int,
    dw_mode: int,
    is_fp8_dw: bool,
    tk_dw: int,
    M: int,
    K: int,
    n_list: list[int],
    n_tot: int,
    tm_dw: int,
    x: GpuTensor,
    dys: list[GpuTensor],
    dws: list[GpuTensor],
    dy_pfxs: list[str],
    dw_q_ptrs: list[int],
    dw_sf_ptrs: list[int],
    dw_sp_ptrs: list[int],
    mp_dw_list: list[int],
    dw_acc_map: dict[int, int],
    stream: ctypes.c_void_p,
) -> None:
    """Quantize shared X^T ONCE (or reuse _dw_x_aux_id / _dw_x_qcache) and launch V-concat dW GEMM."""
    drv = ctx.drv
    dw_xc = node.attrs.get("_dw_x_qcache")
    b_pfx = f"qcb{dw_xc[1]}_" if dw_xc is not None else ""
    skip_b = (dw_xc is not None and dw_xc[0] == "get")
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
    _, xb_q, _, sfb_x, _, _, sb_x, _, K_pad_b, M_pad_b = quantize_online_operands(
        ctx, dw_mode, dys[0].ptr, x.ptr, n_list[0], K, M, tm_dw, 2, stream,
        use_sr_a=False, sr_seed=0,
        a_ws_prefix=f"{dy_pfxs[0]}dw_", b_ws_prefix=b_pfx,
        skip_a=True, skip_b=skip_b, b_override=b_ov,
    )
    num_kt_dw = M_pad_b // tk_dw
    k_phys_dw = M_pad_b if is_fp8_dw else (M_pad_b // 2)
    tmap_a_dw = [
        encode_tma_2d_u8(drv, dw_q_ptrs[g], mp_dw_list[g], k_phys_dw, 64, tm_dw, CU_TENSOR_MAP_SWIZZLE_64B)
        if g < G else _DUMMY_TMAP
        for g in range(3)
    ]
    tmap_b_dw = encode_tma_2d_u8(drv, xb_q, K_pad_b, k_phys_dw, 64, 128, CU_TENSOR_MAP_SWIZZLE_64B)

    mt_dw = [cdiv(n_list[g], tm_dw) if g < G else 0 for g in range(3)]
    mt_dw_tot = mt_dw[0] + mt_dw[1] + mt_dw[2]
    num_nt_dw = cdiv(K, 128)
    total_tiles_dw = mt_dw_tot * num_nt_dw
    bpe_dw = 1.03125 if is_fp8_dw else 0.5625
    swz_dw, sweep_dw, pol_dw, split_k, par_sk = _plan_l2_and_splitk(
        n_tot, K, M_pad_b, tm_dw, 128, num_kt_dw, bpe_dw, bpe_dw, allow_parallel_sk=True,
    )
    use_par_sk = bool(par_sk and split_k > 1)
    chunk_accum = ctx.chunk_idx > 0
    accum_mask = ((1 << G) - 1) if chunk_accum else sum((1 << g) for g in dw_acc_map)

    if use_par_sk:
        # Allocate 256B-aligned per-sibling FP32 Split-K partial slices in shared `sk_part`
        slice_sizes = [((split_k * n_list[g] * K * 4 + 255) & ~255) for g in range(G)]
        part_ws = _get_workspace(ctx, stream, "sk_part", sum(slice_sizes))
        gc_ptrs = [0, 0, 0]
        off = 0
        for g in range(G):
            gc_ptrs[g] = part_ws.ptr + off
            off += slice_sizes[g]
        fn_vcat = ctx.get_csrc_fn(_BWD_HORIZ_DW_SRC, _VCAT_SK_FN_MAP[(dw_mode, tm_dw)])
        drv.launch(
            fn_vcat,
            (total_tiles_dw * split_k, 1, 1),
            (384, 1, 1),
            [
                tmap_a_dw[0], tmap_a_dw[1], tmap_a_dw[2], tmap_b_dw,
                _DUMMY_TMAP, _DUMMY_TMAP, _DUMMY_TMAP,
                c_ptr(dw_sf_ptrs[0]), c_ptr(dw_sf_ptrs[1]), c_ptr(dw_sf_ptrs[2]), c_ptr(sfb_x),
                c_ptr(gc_ptrs[0]), c_ptr(gc_ptrs[1]), c_ptr(gc_ptrs[2]),
                c_ptr(dw_sp_ptrs[0]), c_ptr(dw_sp_ptrs[1]), c_ptr(dw_sp_ptrs[2]), c_ptr(sb_x),
                c_i32(K), c_i32(num_kt_dw), c_i32(split_k),
                c_i32(mt_dw[0]), c_i32(mt_dw[1]), c_i32(mt_dw_tot),
                c_i32(n_list[0]), c_i32(n_list[1] if G > 1 else 0), c_i32(n_list[2] if G > 2 else 0),
                c_i32(num_nt_dw), c_i32(total_tiles_dw),
                c_i32(swz_dw), c_i32(sweep_dw), c_i32(pol_dw), c_i32(accum_mask),
            ],
            stream,
            smem_bytes=_horiz_smem_bytes(dw_mode, tm_dw, False),
            pdl=True,
        )
        fn_red = ctx.get_csrc_fn("gemm/gemm_blockscaled.cu", "mt_splitk_reduce_f32_to_bf16")
        for g in range(G):
            mn = n_list[g] * K
            drv.launch(
                fn_red,
                (cdiv(cdiv(mn, 4), 256), 1, 1),
                (256, 1, 1),
                [c_ptr(gc_ptrs[g]), c_ptr(dws[g].ptr), c_i64(mn), c_i32(split_k), c_i32(1 if (chunk_accum or g in dw_acc_map) else 0), c_ptr(0)],
                stream,
            )
    else:
        use_tma_dw = (tm_dw == 256) and (K % 8 == 0) and all((dws[g].ptr % 16 == 0) for g in range(G))
        tmap_c_dw = []
        for g in range(3):
            if use_tma_dw and g < G:
                if chunk_accum or (g in dw_acc_map):
                    tmap_c_dw.append(encode_tma_2d_bf16(drv, dws[g].ptr, n_list[g], K, 64, 8, CU_TENSOR_MAP_SWIZZLE_128B))
                else:
                    tmap_c_dw.append(encode_tma_2d_u8(drv, dws[g].ptr, n_list[g], K * 2, 128, 8, CU_TENSOR_MAP_SWIZZLE_128B))
            else:
                tmap_c_dw.append(_DUMMY_TMAP)
        fn_vcat = ctx.get_csrc_fn(_BWD_HORIZ_DW_SRC, _VCAT_FN_MAP[(dw_mode, tm_dw, use_tma_dw)])
        drv.launch(
            fn_vcat,
            (total_tiles_dw, 1, 1),
            (384, 1, 1),
            [
                tmap_a_dw[0], tmap_a_dw[1], tmap_a_dw[2], tmap_b_dw,
                tmap_c_dw[0], tmap_c_dw[1], tmap_c_dw[2],
                c_ptr(dw_sf_ptrs[0]), c_ptr(dw_sf_ptrs[1]), c_ptr(dw_sf_ptrs[2]), c_ptr(sfb_x),
                c_ptr(dws[0].ptr), c_ptr(dws[1].ptr if G > 1 else 0), c_ptr(dws[2].ptr if G > 2 else 0),
                c_ptr(dw_sp_ptrs[0]), c_ptr(dw_sp_ptrs[1]), c_ptr(dw_sp_ptrs[2]), c_ptr(sb_x),
                c_i32(K), c_i32(num_kt_dw), c_i32(1),
                c_i32(mt_dw[0]), c_i32(mt_dw[1]), c_i32(mt_dw_tot),
                c_i32(n_list[0]), c_i32(n_list[1] if G > 1 else 0), c_i32(n_list[2] if G > 2 else 0),
                c_i32(num_nt_dw), c_i32(total_tiles_dw),
                c_i32(swz_dw), c_i32(sweep_dw), c_i32(pol_dw), c_i32(accum_mask),
            ],
            stream,
            smem_bytes=_horiz_smem_bytes(dw_mode, tm_dw, use_tma_dw),
            pdl=True,
        )


def launch_bwd_gemm_horiz(
    ctx: ExecContext, node: Node, ins: list[GpuTensor], outs: list[GpuTensor], stream: ctypes.c_void_p
) -> None:
    """Launch fused backward horizontal GEMM: 1 K-concat dX + 1 V-concat (optional Split-K) dW."""
    G = int(node.attrs["_horiz_g"])
    dx_mode = int(node.attrs["_horiz_dx_mode"])
    dw_mode = int(node.attrs["_horiz_dw_mode"])
    is_fp8_dx = (dx_mode == 2)
    is_fp8_dw = (dw_mode == 2)
    tk_dx = 64 if is_fp8_dx else 128
    tk_dw = 64 if is_fp8_dw else 128

    x = ins[0]
    dys = ins[1 : 1 + G]
    ws = ins[1 + G : 1 + 2 * G]
    dx_out = outs[0]
    dws = outs[1 : 1 + G]

    M, K = numel(x.shape[:-1]), x.shape[-1]
    n_list = [int(w.shape[0]) for w in ws]
    n_tot = sum(n_list)
    tm_dx = _choose_tile_m(M, K)
    tm_dw = _choose_tile_m(n_tot, K)
    dx_acc = "_dx_accum_in_idx" in node.attrs
    dw_acc_map: dict[int, int] = node.attrs.get("_dw_accum_in_map") or {}
    dy_slots: dict[int, int] = node.attrs.get("_dy_dual_qcache_slots") or {}
    orig_ids = node.attrs.get("_orig_node_ids")

    # 1. Quantize (or reuse fused BWD_FUSED_GATED_ACT dual-dy cache for) each dY_g
    dx_q_ptrs = [0, 0, 0]
    dx_sf_ptrs = [0, 0, 0]
    dx_sp_ptrs = [0, 0, 0]
    dw_q_ptrs = [0, 0, 0]
    dw_sf_ptrs = [0, 0, 0]
    dw_sp_ptrs = [0, 0, 0]
    w_q_ptrs = [0, 0, 0]
    w_sf_ptrs = [0, 0, 0]
    w_sp_ptrs = [0, 0, 0]
    mp_dx = cdiv(M, tm_dx) * tm_dx
    kp_dx_list = [0, 0, 0]
    mp_dw_list = [0, 0, 0]
    kp_w = cdiv(K, 128) * 128
    dy_pfxs: list[str] = []

    for g in range(G):
        oid = int(orig_ids[g]) if (orig_ids and g < len(orig_ids)) else (int(node.id) * 4 + g)
        seed_dx = (oid * 2654435761 + 9973) & 0x7FFFFFFF
        seed_dw = (oid * 2654435761 + 2 * 9973) & 0x7FFFFFFF
        if g in dy_slots:
            pfx = f"dyq{dy_slots[g]}_"
            res = alloc_dual_dy_buffers(ctx, stream, dx_mode, dw_mode, M, n_list[g], tm_dx, tm_dw, pfx)
        else:
            pfx = f"bhz{g}_"
            res = quantize_dual_dy_bwd(
                ctx, dx_mode, dw_mode, dys[g].ptr, M, n_list[g], tm_dx, tm_dw, seed_dx, seed_dw, True, stream, prefix=pfx
            )
        dy_pfxs.append(pfx)
        dx_q_ptrs[g], dx_sf_ptrs[g], _, dx_sp_ptrs[g], mp_dx, kp_dx_list[g], dw_q_ptrs[g], dw_sf_ptrs[g], _, dw_sp_ptrs[g], mp_dw_list[g], _ = res

        # Resolve persistent col-wise W_g cache (zero quant work when cached; fallback quant if uncached)
        w_ov = get_weight_cache_override(ws[g], dx_mode, is_col=True)
        _, wb_q, _, sfb_w, _, _, sb_w, _, kp_w, _ = quantize_online_operands(
            ctx, dx_mode, dys[g].ptr, ws[g].ptr, M, K, n_list[g], tm_dx, 1, stream,
            use_sr_a=False, sr_seed=0,
            a_ws_prefix=f"{pfx}dx_", b_ws_prefix=f"bhz{g}_w_",
            skip_a=True, skip_b=False, b_override=w_ov,
        )
        w_q_ptrs[g], w_sf_ptrs[g], w_sp_ptrs[g] = wb_q, sfb_w, sb_w

    _launch_bwd_horiz_kcat_dx(
        ctx, G, dx_mode, is_fp8_dx, tk_dx, M, K, tm_dx, mp_dx, kp_w, kp_dx_list,
        dx_q_ptrs, dx_sf_ptrs, dx_sp_ptrs, w_q_ptrs, w_sf_ptrs, w_sp_ptrs,
        dx_out, dx_acc, stream,
    )
    _launch_bwd_horiz_vcat_dw(
        ctx, node, G, dw_mode, is_fp8_dw, tk_dw, M, K, n_list, n_tot, tm_dw,
        x, dys, dws, dy_pfxs, dw_q_ptrs, dw_sf_ptrs, dw_sp_ptrs, mp_dw_list, dw_acc_map, stream,
    )
