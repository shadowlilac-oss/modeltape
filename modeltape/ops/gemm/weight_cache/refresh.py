"""Allocation and single-read refresh kernels for persistent GEMM / HiRE parameter weight caches."""

from __future__ import annotations

import ctypes

from modeltape.codegen.nvcc_cache import compile_csrc_file
from modeltape.ops._ctx import cdiv
from modeltape.ops.gemm.weight_cache.types import (
    HIRE_SP4_MODE,
    _AMAX_SRC,
    _HIRE_SCREEN_SRC,
    _MAX_CACHE_BYTES,
    _QMXFP8_SRC,
    _QNVFP4_SRC,
    _RUIZ_SRC,
    _WDUAL_SRC,
    HireWeightCache,
    RuizGroup,
    WeightQuantCache,
    estimate_cache_bytes,
)
from modeltape.runtime.cuda_driver import CudaDriver, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def ensure_param_weight_caches(
    specs: dict[tuple[str, int], list[bool]],
    params: dict[str, GpuTensor],
    drv: CudaDriver,
    stream: ctypes.c_void_p,
    *,
    strict_spills: bool = True,
    max_bytes: int = _MAX_CACHE_BYTES,
    ruiz_specs: dict[int, tuple[int, list[str]]] | None = None,
    ctx: object | None = None,
) -> bool:
    """Allocate static weight caches (+ optional Ruiz equilibration groups) and refresh any dirty entries.

    Returns True if any new cache allocation occurred (caller should invalidate CUDA Graph).
    """
    if not specs:
        return False

    allocated_new = False
    cur_bytes = 0
    for (pname, mode), (need_row, need_col) in specs.items():
        t = params.get(pname)
        if t is None or not t.ptr or t.dtype != "bf16" or t.nvme_path is not None or len(t.shape) != 2:
            continue
        wc = t._wcache
        entry = wc.get(mode) if wc is not None else None
        if entry is None:
            est = estimate_cache_bytes(mode, t.shape[0], t.shape[1], need_row, need_col)
            if cur_bytes + est > max_bytes:
                continue
            if mode == HIRE_SP4_MODE:
                entry = HireWeightCache.alloc(t.shape[0], t.shape[1])
            else:
                entry = WeightQuantCache.alloc(mode, t.shape[0], t.shape[1], need_row=need_row, need_col=need_col)
            if t._wcache is None:
                t._wcache = {}
            t._wcache[mode] = entry
            allocated_new = True
        cur_bytes += entry.nbytes

    if ruiz_specs and ctx is not None:
        fn_ones = None
        for x_id, (K, pnames) in ruiz_specs.items():
            if (x_id, "ruiz_inv_d") in ctx.aux:  # type: ignore[attr-defined]
                continue
            grp_params: list[GpuTensor] = []
            ready = True
            for pn in pnames:
                t = params.get(pn)
                if t is None or not t.ptr or t.dtype != "bf16" or t._wcache is None:
                    ready = False
                    break
                ent = t._wcache.get(0)
                if ent is None or not ent.need_row or ent.row_sp is None:
                    ready = False
                    break
                grp_params.append(t)
            if not ready or not grp_params:
                continue
            K_pad = cdiv(K, 128) * 128
            d_t = ctx.alloc_aux(x_id, "ruiz_d", (K_pad,), "f32")  # type: ignore[attr-defined]
            inv_d_t = ctx.alloc_aux(x_id, "ruiz_inv_d", (K_pad,), "f32")  # type: ignore[attr-defined]
            xc_t = ctx.alloc_aux(x_id, "ruiz_x_cmax", (K_pad,), "f32")  # type: ignore[attr-defined]
            if fn_ones is None:
                cub_r = compile_csrc_file(_RUIZ_SRC, strict_spills=strict_spills)
                fn_ones = drv.get_function(_RUIZ_SRC, cub_r.cubin_bytes, "mt_ruiz_fill_ones")
            drv.launch(fn_ones, (cdiv(K_pad, 256), 1, 1), (256, 1, 1), [c_ptr(d_t.ptr), c_i32(K_pad)], stream)
            drv.launch(fn_ones, (cdiv(K_pad, 256), 1, 1), (256, 1, 1), [c_ptr(inv_d_t.ptr), c_i32(K_pad)], stream)
            drv.memset_async(xc_t.ptr, 0, xc_t.nbytes, stream)
            grp = RuizGroup(x_val_id=x_id, K=K, K_pad=K_pad, params=grp_params, d=d_t, inv_d=inv_d_t, x_cmax=xc_t)
            for t in grp_params:
                t._wcache[0].ruiz_group = grp  # type: ignore[index]
                t._wcache[0].version = -1  # type: ignore[index]
            allocated_new = True

    refresh_param_weight_caches(
        [params[p] for p in {k[0] for k in specs} if p in params],
        drv, stream, strict_spills=strict_spills, mark_dirty=False,
    )
    return allocated_new


def _refresh_sparse_b_entry(
    t: GpuTensor,
    mode: int,
    entry: WeightQuantCache,
    drv: CudaDriver,
    stream: ctypes.c_void_p,
    strict_spills: bool,
    fn_amax: ctypes.c_void_p | None,
) -> ctypes.c_void_p | None:
    """Refresh dense d32/d64 B weight cache consumed by sparse-A GEMMs (mode 1 or 3)."""
    if mode == 1 and entry.sp is not None:
        if fn_amax is None:
            cub_a = compile_csrc_file(_AMAX_SRC, strict_spills=strict_spills)
            fn_amax = drv.get_function(_AMAX_SRC, cub_a.cubin_bytes, "mt_fast_amax_bf16")
        g_am = 16 if (entry.R * entry.C) > 65536 else 1
        drv.launch(
            fn_amax, (g_am, 1, 1), (256, 1, 1),
            [c_ptr(t.ptr), c_ptr(entry.sp.ptr), c_i64(entry.R * entry.C)],
            stream,
        )
        cub_q = compile_csrc_file(_QNVFP4_SRC, strict_spills=strict_spills)
        if entry.row_q is not None and entry.row_sf is not None:
            fn_qr = drv.get_function(_QNVFP4_SRC, cub_q.cubin_bytes, "mt_quant_nvfp4_row_d32")
            drv.launch(
                fn_qr, (cdiv(entry.R_pad_fwd * (entry.C_pad_fwd // 16), 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(t.ptr), c_ptr(entry.row_q.ptr), c_ptr(entry.row_sf.ptr), c_ptr(entry.sp.ptr),
                    c_i32(entry.R), c_i32(entry.C), c_i32(entry.R_pad_fwd), c_i32(entry.C_pad_fwd),
                    c_i32(128), c_i32(0), c_i32(0), c_ptr(0), c_ptr(0),
                ],
                stream,
            )
        if entry.col_q is not None and entry.col_sf is not None:
            fn_qc = drv.get_function(_QNVFP4_SRC, cub_q.cubin_bytes, "mt_quant_nvfp4_col_d32")
            drv.launch(
                fn_qc, (entry.C_pad_bwd // 128, entry.R_pad_bwd // 128, 1), (256, 1, 1),
                [
                    c_ptr(t.ptr), c_ptr(entry.col_q.ptr), c_ptr(entry.col_sf.ptr), c_ptr(entry.sp.ptr),
                    c_i32(entry.R), c_i32(entry.C), c_i32(entry.R_pad_bwd), c_i32(entry.C_pad_bwd),
                    c_i32(128), c_i32(0), c_i32(0), c_ptr(0),
                ],
                stream,
            )
    elif mode == 3:
        cub_q = compile_csrc_file(_QMXFP8_SRC, strict_spills=strict_spills)
        if entry.row_q is not None and entry.row_sf is not None:
            fn_qr = drv.get_function(_QMXFP8_SRC, cub_q.cubin_bytes, "mt_quant_mxfp8_row_d64")
            drv.launch(
                fn_qr, (cdiv(entry.R_pad_fwd * (entry.C_pad_fwd // 16), 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(t.ptr), c_ptr(entry.row_q.ptr), c_ptr(entry.row_sf.ptr),
                    c_i32(entry.R), c_i32(entry.C), c_i32(entry.R_pad_fwd), c_i32(entry.C_pad_fwd),
                    c_i32(128), c_i32(0), c_i32(0), c_ptr(0),
                ],
                stream,
            )
        if entry.col_q is not None and entry.col_sf is not None:
            fn_qc = drv.get_function(_QMXFP8_SRC, cub_q.cubin_bytes, "mt_quant_mxfp8_col_d64")
            drv.launch(
                fn_qc, (entry.C_pad_bwd // 128, entry.R_pad_bwd // 128, 1), (256, 1, 1),
                [
                    c_ptr(t.ptr), c_ptr(entry.col_q.ptr), c_ptr(entry.col_sf.ptr),
                    c_i32(entry.R), c_i32(entry.C), c_i32(entry.R_pad_bwd), c_i32(entry.C_pad_bwd),
                    c_i32(128), c_i32(0), c_i32(0), c_ptr(0),
                ],
                stream,
            )
    return fn_amax


def refresh_param_weight_caches(
    params: list[GpuTensor],
    drv: CudaDriver,
    stream: ctypes.c_void_p,
    *,
    strict_spills: bool = True,
    mark_dirty: bool = False,
) -> int:
    """Refresh all dirty attached WeightQuantCache entries on `stream` in 1 read per weight."""
    fn_amax = None
    fn_amax_fp8 = None
    fn_amax_sc = None
    fn_hire_q48 = None
    fn_dual: dict[int, ctypes.c_void_p] = {}
    refreshed = 0

    for t in params:
        if mark_dirty:
            t.mark_dirty()
        wc = t._wcache
        if not wc or not t.ptr or t.dtype != "bf16":
            continue
        for mode, entry in wc.items():
            if entry.version == t._version:
                continue
            if mode == HIRE_SP4_MODE:
                if fn_hire_q48 is None:
                    cub_h = compile_csrc_file(_HIRE_SCREEN_SRC, strict_spills=strict_spills)
                    fn_hire_q48 = drv.get_function(_HIRE_SCREEN_SRC, cub_h.cubin_bytes, "mt_hire_quant_prune_48_nvfp4")
                drv.launch(
                    fn_hire_q48, (cdiv(entry.V * (entry.d_pad // 64), 256), 1, 1), (256, 1, 1),
                    [
                        c_ptr(t.ptr), c_ptr(entry.a_sp.ptr), c_ptr(entry.sfa.ptr), c_ptr(entry.e_meta.ptr),
                        c_i32(entry.V), c_i32(entry.D), c_i32(entry.d_pad),
                    ],
                    stream,
                )
                entry.version = t._version
                refreshed += 1
                continue
            row_sp_ptr = entry.sp.ptr if entry.sp is not None else 0
            col_sp_ptr = row_sp_ptr
            col_scale_ptr = 0
            if mode == 6 and entry.sp is not None:
                if fn_amax_fp8 is None:
                    cub_a = compile_csrc_file(_AMAX_SRC, strict_spills=strict_spills)
                    fn_amax_fp8 = drv.get_function(_AMAX_SRC, cub_a.cubin_bytes, "mt_fast_amax_bf16_fp8")
                g_am = 16 if (entry.R * entry.C) > 65536 else 1
                drv.launch(
                    fn_amax_fp8, (g_am, 1, 1), (256, 1, 1),
                    [c_ptr(t.ptr), c_ptr(entry.sp.ptr), c_i64(entry.R * entry.C)],
                    stream,
                )
            elif mode == 0 and entry.sp is not None:
                if entry.ruiz_group is not None and entry.row_sp is not None and entry.ruiz_group.d.ptr:
                    if fn_amax_sc is None:
                        cub_r = compile_csrc_file(_RUIZ_SRC, strict_spills=strict_spills)
                        fn_amax_sc = drv.get_function(_RUIZ_SRC, cub_r.cubin_bytes, "mt_fast_amax_bf16_colscaled")
                    col_scale_ptr = entry.ruiz_group.d.ptr
                    row_sp_ptr = entry.row_sp.ptr
                    col_sp_ptr = entry.sp.ptr
                    n_samp = max(16, min(64, 32768 // max(1, entry.C)))
                    drv.launch(
                        fn_amax_sc, (1, 1, 1), (256, 1, 1),
                        [
                            c_ptr(t.ptr), c_ptr(col_scale_ptr),
                            c_ptr(row_sp_ptr), c_ptr(col_sp_ptr if entry.need_col else 0),
                            c_ptr(0), c_i32(entry.R), c_i32(entry.C), c_i32(n_samp),
                        ],
                        stream,
                    )
                else:
                    if fn_amax is None:
                        cub_a = compile_csrc_file(_AMAX_SRC, strict_spills=strict_spills)
                        fn_amax = drv.get_function(_AMAX_SRC, cub_a.cubin_bytes, "mt_fast_amax_bf16")
                    g_am = 16 if (entry.R * entry.C) > 65536 else 1
                    drv.launch(
                        fn_amax, (g_am, 1, 1), (256, 1, 1),
                        [c_ptr(t.ptr), c_ptr(entry.sp.ptr), c_i64(entry.R * entry.C)],
                        stream,
                    )
            if mode in (1, 3):
                fn_amax = _refresh_sparse_b_entry(t, mode, entry, drv, stream, strict_spills, fn_amax)
                entry.version = t._version
                refreshed += 1
                continue
            fn = fn_dual.get(mode)
            if fn is None:
                cub_d = compile_csrc_file(_WDUAL_SRC, strict_spills=strict_spills)
                kname = {
                    0: "mt_quant_weight_dual_nvfp4_d",
                    2: "mt_quant_weight_dual_mxfp8_d",
                    5: "mt_quant_weight_dual_nvfp4_e8",
                    6: "mt_quant_weight_dual_fp8_d",
                }[mode]
                fn = drv.get_function(_WDUAL_SRC, cub_d.cubin_bytes, kname)
                fn_dual[mode] = fn
            gx = cdiv(max(entry.C_pad_fwd, entry.C_pad_bwd), 128)
            gy = cdiv(max(entry.R_pad_fwd, entry.R_pad_bwd), 128)
            drv.launch(
                fn, (gx, gy, 1), (256, 1, 1),
                [
                    c_ptr(t.ptr),
                    c_ptr(entry.row_q.ptr if entry.row_q is not None else 0),
                    c_ptr(entry.row_sf.ptr if entry.row_sf is not None else 0),
                    c_ptr(entry.col_q.ptr if entry.col_q is not None else 0),
                    c_ptr(entry.col_sf.ptr if entry.col_sf is not None else 0),
                    c_ptr(row_sp_ptr), c_ptr(col_sp_ptr), c_ptr(col_scale_ptr),
                    c_i32(entry.R), c_i32(entry.C),
                    c_i32(entry.R_pad_fwd), c_i32(entry.C_pad_fwd),
                    c_i32(entry.C_pad_bwd), c_i32(entry.R_pad_bwd),
                ],
                stream,
            )
            entry.version = t._version
            refreshed += 1
    return refreshed
