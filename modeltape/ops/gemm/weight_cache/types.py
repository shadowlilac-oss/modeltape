"""Data types, allocation, and override lookups for persistent GEMM/HiRE weight caches."""

from __future__ import annotations

from dataclasses import dataclass

from modeltape.ops._ctx import cdiv
from modeltape.ops.gemm.quant.workspace import gemm_mode_geometry
from modeltape.runtime.tensor import GpuTensor

_WDUAL_SRC = "gemm/quant/quant_weight_dual.cu"
_QNVFP4_SRC = "gemm/quant/quant_nvfp4.cu"
_QMXFP8_SRC = "gemm/quant/quant_mxfp8.cu"
_AMAX_SRC = "gemm/quant/amax.cu"
_RUIZ_SRC = "gemm/quant/ruiz_equil.cu"
_HIRE_SCREEN_SRC = "loss_ce/hire_screen.cu"
HIRE_SP4_MODE = -48
_MAX_CACHE_BYTES = 16 * 1024 * 1024 * 1024  # 16 GB safety cap


@dataclass
class HireWeightCache:
    """Static GPU cache holding 4:8-pruned NVFP4 HiRE Stage-1 screening weight [V, d_pad]."""

    V: int
    D: int
    d_pad: int
    a_sp: GpuTensor | None = None
    sfa: GpuTensor | None = None
    e_meta: GpuTensor | None = None
    version: int = -1

    @classmethod
    def alloc(cls, V: int, D: int) -> HireWeightCache:
        d_pad = cdiv(D, 128) * 128
        a_sp = GpuTensor.alloc((V, d_pad // 4), "u8", name="hc_asp", zero=False)
        sfa = GpuTensor.alloc((V, d_pad // 32), "u8", name="hc_sfa", zero=False)
        e_meta = GpuTensor.alloc((V, d_pad // 64), "i32", name="hc_emeta", zero=False)
        return cls(V=V, D=D, d_pad=d_pad, a_sp=a_sp, sfa=sfa, e_meta=e_meta, version=-1)

    @property
    def nbytes(self) -> int:
        tot = 0
        for t in (self.a_sp, self.sfa, self.e_meta):
            if t is not None and t.ptr:
                tot += t.nbytes
        return tot

    def free(self) -> None:
        for attr in ("a_sp", "sfa", "e_meta"):
            t = getattr(self, attr)
            if t is not None:
                t.free()
                setattr(self, attr, None)
        self.version = -1


@dataclass
class RuizGroup:
    """Amortized l_inf Ruiz equilibration group sharing one input X [M, K] -> Y_g = (X D^{-1})(W_g D)^T."""

    x_val_id: int
    K: int
    K_pad: int
    params: list[GpuTensor]
    d: GpuTensor
    inv_d: GpuTensor
    x_cmax: GpuTensor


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
    row_sp: GpuTensor | None = None
    ruiz_group: RuizGroup | None = None
    version: int = -1

    @classmethod
    def alloc(cls, mode: int, R: int, C: int, *, need_row: bool, need_col: bool) -> WeightQuantCache:
        _, is_e4m3, has_sf, tk, sf_b = gemm_mode_geometry(mode)
        r_pf = cdiv(R, 128) * 128
        c_pf = cdiv(C, tk) * tk
        c_pb = cdiv(C, 128) * 128
        r_pb = cdiv(R, tk) * tk

        row_q = row_sf = col_q = col_sf = None
        if need_row:
            kpb = c_pf if is_e4m3 else (c_pf // 2)
            row_q = GpuTensor.alloc((r_pf * kpb,), "u8", name="wc_rq", zero=False)
            if has_sf:
                row_sf = GpuTensor.alloc(((r_pf // 128) * (c_pf // tk) * 128 * sf_b,), "u8", name="wc_rsf", zero=False)
        if need_col:
            kpb = r_pb if is_e4m3 else (r_pb // 2)
            col_q = GpuTensor.alloc((c_pb * kpb,), "u8", name="wc_cq", zero=False)
            if has_sf:
                col_sf = GpuTensor.alloc(((c_pb // 128) * (r_pb // tk) * 128 * sf_b,), "u8", name="wc_csf", zero=False)
        sp = GpuTensor.alloc((4,), "f32", name="wc_sp", zero=True) if mode in (0, 1, 6) else None
        row_sp = GpuTensor.alloc((4,), "f32", name="wc_rsp", zero=True) if (mode == 0 and need_row) else None
        return cls(
            mode=mode, R=R, C=C, need_row=need_row, need_col=need_col,
            R_pad_fwd=r_pf, C_pad_fwd=c_pf, C_pad_bwd=c_pb, R_pad_bwd=r_pb,
            row_q=row_q, row_sf=row_sf, col_q=col_q, col_sf=col_sf, sp=sp, row_sp=row_sp, version=-1,
        )

    @property
    def nbytes(self) -> int:
        tot = 0
        for t in (self.row_q, self.row_sf, self.col_q, self.col_sf, self.sp, self.row_sp):
            if t is not None and t.ptr:
                tot += t.nbytes
        return tot

    def row_override(self) -> tuple[int, int, int] | None:
        if self.row_q is None or not self.row_q.ptr:
            return None
        if self.mode != 6 and (self.row_sf is None or not self.row_sf.ptr):
            return None
        if self.ruiz_group is not None and self.row_sp is not None and self.row_sp.ptr:
            sp_ptr = self.row_sp.ptr
        else:
            sp_ptr = self.sp.ptr if self.sp is not None else 0
        return (self.row_q.ptr, self.row_sf.ptr if self.row_sf is not None else 0, sp_ptr)

    def col_override(self) -> tuple[int, int, int] | None:
        if self.col_q is None or not self.col_q.ptr:
            return None
        if self.mode != 6 and (self.col_sf is None or not self.col_sf.ptr):
            return None
        return (self.col_q.ptr, self.col_sf.ptr if self.col_sf is not None else 0, self.sp.ptr if self.sp is not None else 0)

    def free(self) -> None:
        for attr in ("row_q", "row_sf", "col_q", "col_sf", "sp", "row_sp"):
            t = getattr(self, attr)
            if t is not None:
                t.free()
                setattr(self, attr, None)
        self.ruiz_group = None
        self.version = -1


def estimate_cache_bytes(mode: int, R: int, C: int, need_row: bool, need_col: bool) -> int:
    if mode == HIRE_SP4_MODE:
        d_pad = cdiv(C, 128) * 128
        return R * (d_pad // 4 + d_pad // 32 + (d_pad // 64) * 4)
    _, is_e4m3, has_sf, tk, sf_b = gemm_mode_geometry(mode)
    tot = 16 if mode in (0, 1, 6) else 0
    if need_row:
        r_pf, c_pf = cdiv(R, 128) * 128, cdiv(C, tk) * tk
        tot += r_pf * (c_pf if is_e4m3 else c_pf // 2)
        if has_sf:
            tot += (r_pf // 128) * (c_pf // tk) * 128 * sf_b
    if need_col:
        c_pb, r_pb = cdiv(C, 128) * 128, cdiv(R, tk) * tk
        tot += c_pb * (r_pb if is_e4m3 else r_pb // 2)
        if has_sf:
            tot += (c_pb // 128) * (r_pb // tk) * 128 * sf_b
    return tot


def get_weight_cache_override(w: GpuTensor, mode: int, *, is_col: bool) -> tuple[int, int, int] | None:
    """Return static (q_ptr, sf_ptr, sp_ptr) if `w` has a matching persistent weight cache."""
    wc = w._wcache
    if not wc:
        return None
    entry = wc.get(mode)
    if entry is None:
        return None
    return entry.col_override() if is_col else entry.row_override()


def get_hire_weight_cache(w: GpuTensor, d_pad: int) -> tuple[GpuTensor, GpuTensor, GpuTensor] | None:
    """Return static (a_sp, sfa, e_meta) if `w` has a valid HiRE 4:8-sparse screening cache."""
    wc = w._wcache
    if not wc:
        return None
    entry = wc.get(HIRE_SP4_MODE)
    if entry is None or entry.d_pad != d_pad or entry.a_sp is None or not entry.a_sp.ptr:
        return None
    return (entry.a_sp, entry.sfa, entry.e_meta)
