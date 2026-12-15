"""Persistent single-read dual (row + col) NVFP4/MXFP8 weight cache for zero-requant GEMMs."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass

from modeltape.codegen.nvcc_cache import compile_csrc_file
from modeltape.ir.graph import IRGraph, numel
from modeltape.ir.ops import OpKind
from modeltape.ops._ctx import cdiv
from modeltape.runtime.cuda_driver import CudaDriver, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

_WDUAL_SRC = "gemm/quant_weight_dual.cu"
_AMAX_SRC = "gemm/amax.cu"
_MAX_CACHE_BYTES = 16 * 1024 * 1024 * 1024  # 16 GB safety cap


@dataclass
class WeightQuantCache:
    """Static GPU cache holding row-wise (fwd B) and/or col-wise (bwd dX B) quantized weight."""

    mode: int  # 0 = NVFP4 dense, 2 = MXFP8 dense
    R: int
    C: int
    need_row: bool
    need_col: bool
    R_pad_fwd: int
    C_pad_fwd: int
    C_pad_bwd: int
    R_pad_bwd: int
    row_q: GpuTensor | None = None
    row_sf: GpuTensor | None = None
    col_q: GpuTensor | None = None
    col_sf: GpuTensor | None = None
    sp: GpuTensor | None = None
    version: int = -1

    @classmethod
    def alloc(cls, mode: int, R: int, C: int, *, need_row: bool, need_col: bool) -> WeightQuantCache:
        is_fp8 = (mode == 2)
        tk = 64 if is_fp8 else 128
        sf_b = 4 if is_fp8 else 8
        r_pf = cdiv(R, 128) * 128
        c_pf = cdiv(C, tk) * tk
        c_pb = cdiv(C, 128) * 128
        r_pb = cdiv(R, tk) * tk

        row_q = row_sf = col_q = col_sf = None
        if need_row:
            kpb = c_pf if is_fp8 else (c_pf // 2)
            row_q = GpuTensor.alloc((r_pf * kpb,), "u8", name="wc_rq", zero=False)
            row_sf = GpuTensor.alloc(((r_pf // 128) * (c_pf // tk) * 128 * sf_b,), "u8", name="wc_rsf", zero=False)
        if need_col:
            kpb = r_pb if is_fp8 else (r_pb // 2)
            col_q = GpuTensor.alloc((c_pb * kpb,), "u8", name="wc_cq", zero=False)
            col_sf = GpuTensor.alloc(((c_pb // 128) * (r_pb // tk) * 128 * sf_b,), "u8", name="wc_csf", zero=False)
        sp = GpuTensor.alloc((4,), "f32", name="wc_sp", zero=False) if not is_fp8 else None
        return cls(
            mode=mode, R=R, C=C, need_row=need_row, need_col=need_col,
            R_pad_fwd=r_pf, C_pad_fwd=c_pf, C_pad_bwd=c_pb, R_pad_bwd=r_pb,
            row_q=row_q, row_sf=row_sf, col_q=col_q, col_sf=col_sf, sp=sp, version=-1,
        )

    @property
    def nbytes(self) -> int:
        tot = 0
        for t in (self.row_q, self.row_sf, self.col_q, self.col_sf, self.sp):
            if t is not None and t.ptr:
                tot += t.nbytes
        return tot

    def row_override(self) -> tuple[int, int, int] | None:
        if self.row_q is None or self.row_sf is None or not self.row_q.ptr:
            return None
        return (self.row_q.ptr, self.row_sf.ptr, self.sp.ptr if self.sp is not None else 0)

    def col_override(self) -> tuple[int, int, int] | None:
        if self.col_q is None or self.col_sf is None or not self.col_q.ptr:
            return None
        return (self.col_q.ptr, self.col_sf.ptr, self.sp.ptr if self.sp is not None else 0)

    def free(self) -> None:
        for attr in ("row_q", "row_sf", "col_q", "col_sf", "sp"):
            t = getattr(self, attr)
            if t is not None:
                t.free()
                setattr(self, attr, None)
        self.version = -1


def estimate_cache_bytes(mode: int, R: int, C: int, need_row: bool, need_col: bool) -> int:
    is_fp8 = (mode == 2)
    tk = 64 if is_fp8 else 128
    sf_b = 4 if is_fp8 else 8
    tot = 16 if not is_fp8 else 0
    if need_row:
        r_pf, c_pf = cdiv(R, 128) * 128, cdiv(C, tk) * tk
        tot += r_pf * (c_pf if is_fp8 else c_pf // 2) + (r_pf // 128) * (c_pf // tk) * 128 * sf_b
    if need_col:
        c_pb, r_pb = cdiv(C, 128) * 128, cdiv(R, tk) * tk
        tot += c_pb * (r_pb if is_fp8 else r_pb // 2) + (c_pb // 128) * (r_pb // tk) * 128 * sf_b
    return tot


def collect_weight_cache_specs(graph: IRGraph) -> dict[tuple[str, int], list[bool]]:
    """Scan IRGraph for persistent 2D BF16 param weights consumed by dense NVFP4/MXFP8 GEMM / BWD_GEMM."""
    from modeltape.ops.gemm.advanced import EPI_MODE_MAP
    from modeltape.ops.gemm.launch import _BASE_MODE_MAP, _resolve_bwd_dual_modes, _resolve_precision

    val_to_param = {v.id: pname for pname, v in graph.param_values.items()}
    specs: dict[tuple[str, int], list[bool]] = {}  # (pname, mode) -> [need_row, need_col]

    for nd in graph.nodes:
        if nd.op == OpKind.GEMM and not nd.is_backward:
            epi = str(nd.attrs.get("epilogue", "") or "").lower().strip()
            if epi in EPI_MODE_MAP:
                continue
            w_val = nd.inputs[1]
            pname = val_to_param.get(w_val.id)
            if pname is None or len(w_val.shape) != 2 or w_val.dtype != "bf16":
                continue
            M = numel(nd.inputs[0].shape[:-1])
            N, K = w_val.shape[0], w_val.shape[1]
            if min(M, N, K) < 128:
                continue
            prec = _resolve_precision(nd, M, N, K)
            mode = _BASE_MODE_MAP.get(prec, -1)
            if mode not in (0, 2):
                continue
            entry = specs.setdefault((pname, mode), [False, False])
            entry[0] = True
        elif nd.op == OpKind.GEMM_HORIZ and not nd.is_backward:
            mode = int(nd.attrs.get("_horiz_mode", 0))
            if mode not in (0, 2):
                continue
            M = numel(nd.inputs[0].shape[:-1])
            for w_val in nd.inputs[1:]:
                pname = val_to_param.get(w_val.id)
                if pname is None or len(w_val.shape) != 2 or w_val.dtype != "bf16":
                    continue
                if min(M, w_val.shape[0], w_val.shape[1]) < 128:
                    continue
                entry = specs.setdefault((pname, mode), [False, False])
                entry[0] = True
        elif nd.op == OpKind.BWD_GEMM:
            diff_indices = [int(k) for k in nd.attrs.get("diff_indices", ())]
            if 0 not in diff_indices:
                continue
            n_dy = int(nd.attrs.get("n_out_grads", 1))
            if len(nd.inputs) <= n_dy + 1:
                continue
            x_val, w_val = nd.inputs[n_dy], nd.inputs[n_dy + 1]
            pname = val_to_param.get(w_val.id)
            if pname is None or len(w_val.shape) != 2 or w_val.dtype != "bf16":
                continue
            M, K, N = numel(x_val.shape[:-1]), x_val.shape[-1], w_val.shape[0]
            if min(M, N, K) < 128:
                continue
            dual = _resolve_bwd_dual_modes(nd, M, K, N) if (1 in diff_indices) else None
            if dual is not None:
                dx_mode = dual[0]
            else:
                prec = _resolve_precision(nd, M, K, N)
                dx_mode = _BASE_MODE_MAP.get(prec, -1)
            if dx_mode not in (0, 2):
                continue
            entry = specs.setdefault((pname, dx_mode), [False, False])
            entry[1] = True

    return specs


def ensure_param_weight_caches(
    specs: dict[tuple[str, int], list[bool]],
    params: dict[str, GpuTensor],
    drv: CudaDriver,
    stream: ctypes.c_void_p,
    *,
    strict_spills: bool = True,
    max_bytes: int = _MAX_CACHE_BYTES,
) -> bool:
    """Allocate static weight caches for ready BF16 params and refresh any dirty entries.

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
            entry = WeightQuantCache.alloc(mode, t.shape[0], t.shape[1], need_row=need_row, need_col=need_col)
            if t._wcache is None:
                t._wcache = {}
            t._wcache[mode] = entry
            allocated_new = True
        cur_bytes += entry.nbytes

    refresh_param_weight_caches(
        [params[p] for p in {k[0] for k in specs} if p in params],
        drv, stream, strict_spills=strict_spills, mark_dirty=False,
    )
    return allocated_new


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
            if mode == 0 and entry.sp is not None:
                if fn_amax is None:
                    cub_a = compile_csrc_file(_AMAX_SRC, strict_spills=strict_spills)
                    fn_amax = drv.get_function(_AMAX_SRC, cub_a.cubin_bytes, "mt_fast_amax_bf16")
                drv.launch(
                    fn_amax, (1, 1, 1), (256, 1, 1),
                    [c_ptr(t.ptr), c_ptr(entry.sp.ptr), c_i64(entry.R * entry.C)],
                    stream,
                )
            fn = fn_dual.get(mode)
            if fn is None:
                cub_d = compile_csrc_file(_WDUAL_SRC, strict_spills=strict_spills)
                kname = "mt_quant_weight_dual_mxfp8_d" if mode == 2 else "mt_quant_weight_dual_nvfp4_d"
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
                    c_ptr(entry.sp.ptr if entry.sp is not None else 0),
                    c_i32(entry.R), c_i32(entry.C),
                    c_i32(entry.R_pad_fwd), c_i32(entry.C_pad_fwd),
                    c_i32(entry.C_pad_bwd), c_i32(entry.R_pad_bwd),
                ],
                stream,
            )
            entry.version = t._version
            refreshed += 1
    return refreshed


def get_weight_cache_override(w: GpuTensor, mode: int, *, is_col: bool) -> tuple[int, int, int] | None:
    """Return static (q_ptr, sf_ptr, sp_ptr) if `w` has a matching persistent weight cache."""
    wc = w._wcache
    if not wc:
        return None
    entry = wc.get(mode)
    if entry is None:
        return None
    return entry.col_override() if is_col else entry.row_override()
