"""On-GPU Knight-Ruiz-Ucar l_inf equilibration updater for dense NVFP4 weight cache groups."""

from __future__ import annotations

import ctypes

from modeltape.codegen.nvcc_cache import compile_csrc_file
from modeltape.ops._ctx import cdiv
from modeltape.ops.gemm.weight_cache.types import _RUIZ_SRC, RuizGroup
from modeltape.runtime.cuda_driver import CudaDriver, c_i32, c_ptr
from modeltape.runtime.tensor import GpuTensor


def update_param_ruiz_groups(
    params: list[GpuTensor],
    drv: CudaDriver,
    stream: ctypes.c_void_p,
    *,
    strict_spills: bool = True,
    n_iters: int = 3,
    scratch: dict[str, GpuTensor] | None = None,
) -> int:
    """Run on-GPU Knight-Ruiz-Ucar l_inf equilibration across all unique RuizGroups attached to `params`."""
    groups: dict[int, RuizGroup] = {}
    for t in params:
        wc = t._wcache
        if not wc:
            continue
        ent = wc.get(0)
        if ent is not None and ent.ruiz_group is not None:
            groups[id(ent.ruiz_group)] = ent.ruiz_group
    if not groups:
        return 0

    cub_r = compile_csrc_file(_RUIZ_SRC, strict_spills=strict_spills)
    fn_ones = drv.get_function(_RUIZ_SRC, cub_r.cubin_bytes, "mt_ruiz_fill_ones")
    fn_row = drv.get_function(_RUIZ_SRC, cub_r.cubin_bytes, "mt_ruiz_row_step")
    fn_col = drv.get_function(_RUIZ_SRC, cub_r.cubin_bytes, "mt_ruiz_col_step")
    fn_cup = drv.get_function(_RUIZ_SRC, cub_r.cubin_bytes, "mt_ruiz_col_update")
    fn_fin = drv.get_function(_RUIZ_SRC, cub_r.cubin_bytes, "mt_ruiz_finalize_d")

    max_n = 0
    max_k = 0
    valid_groups: list[RuizGroup] = []
    for grp in groups.values():
        if not all(w.ptr and w.dtype == "bf16" and len(w.shape) == 2 and w.shape[1] == grp.K for w in grp.params):
            continue
        if not (grp.d.ptr and grp.inv_d.ptr and grp.x_cmax.ptr):
            continue
        max_n = max(max_n, sum(w.shape[0] for w in grp.params))
        max_k = max(max_k, grp.K_pad)
        valid_groups.append(grp)
    if not valid_groups:
        return 0

    owned_tmp: list[GpuTensor] = []

    def _get_tmp(name: str, count: int, dtype: str) -> GpuTensor:
        need = max(64, count)
        if scratch is not None:
            cur = scratch.get(name)
            if cur is not None and cur.numel >= need:
                return cur
            if cur is not None:
                cur.free()
            t = GpuTensor.alloc((need,), dtype, name=f"ruiz_{name}", zero=False)
            scratch[name] = t
            return t
        t = GpuTensor.alloc((need,), dtype, name=f"ruiz_{name}", zero=False)
        owned_tmp.append(t)
        return t

    r_sc = _get_tmp("r_sc", max_n, "f32")
    inv_r = _get_tmp("inv_r", max_n, "f32")
    c_sc = _get_tmp("c_sc", max_k, "f32")
    inv_c = _get_tmp("inv_c", max_k, "f32")
    c_bits = _get_tmp("c_bits", max_k, "i32")

    iters = max(1, int(n_iters))
    for grp in valid_groups:
        K, K_pad = grp.K, grp.K_pad
        n_tot = sum(w.shape[0] for w in grp.params)
        drv.launch(fn_ones, (cdiv(n_tot, 256), 1, 1), (256, 1, 1), [c_ptr(r_sc.ptr), c_i32(n_tot)], stream)
        drv.launch(fn_ones, (cdiv(n_tot, 256), 1, 1), (256, 1, 1), [c_ptr(inv_r.ptr), c_i32(n_tot)], stream)
        drv.launch(fn_ones, (cdiv(K_pad, 256), 1, 1), (256, 1, 1), [c_ptr(c_sc.ptr), c_i32(K_pad)], stream)
        drv.launch(fn_ones, (cdiv(K_pad, 256), 1, 1), (256, 1, 1), [c_ptr(inv_c.ptr), c_i32(K_pad)], stream)

        for _ in range(iters):
            r_off = 0
            for w in grp.params:
                ng = w.shape[0]
                drv.launch(
                    fn_row, (min(ng, 4096), 1, 1), (256, 1, 1),
                    [c_ptr(w.ptr), c_ptr(r_sc.ptr), c_ptr(inv_r.ptr), c_ptr(inv_c.ptr), c_i32(ng), c_i32(K), c_i32(r_off)],
                    stream,
                )
                r_off += ng
            drv.memset_async(c_bits.ptr, 0, K * 4, stream)
            r_off = 0
            for w in grp.params:
                ng = w.shape[0]
                gy = min(max(1, cdiv(ng, 64)), 32)
                drv.launch(
                    fn_col, (cdiv(K, 256), gy, 1), (256, 1, 1),
                    [c_ptr(w.ptr), c_ptr(inv_r.ptr), c_ptr(c_bits.ptr), c_i32(ng), c_i32(K), c_i32(r_off)],
                    stream,
                )
                r_off += ng
            drv.launch(
                fn_cup, (cdiv(K, 256), 1, 1), (256, 1, 1),
                [c_ptr(c_sc.ptr), c_ptr(inv_c.ptr), c_ptr(c_bits.ptr), c_i32(K)],
                stream,
            )

        drv.launch(
            fn_fin, (1, 1, 1), (256, 1, 1),
            [c_ptr(c_sc.ptr), c_ptr(grp.x_cmax.ptr), c_ptr(grp.d.ptr), c_ptr(grp.inv_d.ptr), c_i32(K), c_i32(K_pad)],
            stream,
        )
        for w in grp.params:
            w.mark_dirty()

    if owned_tmp:
        drv.stream_sync(stream)
        for t in owned_tmp:
            t.free()
    return len(valid_groups)
