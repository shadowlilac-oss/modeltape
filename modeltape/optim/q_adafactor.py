"""External SM121A Q-Adafactor-ECO & ZeroMem optimizer (256-bit + 8-bit MXFP8/6/4 momentum + FP4/FP6/FP8/BF16 ECO)."""

from __future__ import annotations

import ctypes
import math
import struct
from dataclasses import dataclass

from modeltape.ops._ctx import cdiv
from modeltape.optim.base import Optimizer
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

ADAMW_CU = "optim/adamw_eco.cu"
ADAFACTOR_CU = "optim/q_adafactor.cu"
HYPERBALL_CU = "optim/hyperball_eco.cu"

_MOM_MODE_MAP = {
    "none": 0,
    "mxfp8": 1,
    "fp8": 1,
    "mxfp6": 2,
    "fp6": 2,
    "mxfp4": 3,
    "fp4": 3,
    "bf16": 4,
}
_MASTER_SUFFIX = {0: "bf16", 1: "fp8", 2: "fp4", 3: "fp6"}
_MASTER_MAX_VAL = {0: 3.389531e38, 1: 448.0, 2: 6.0, 3: 7.5}
_MASTER_DTYPE_TO_MODE = {
    "bf16": 0,
    "fp8": 1,
    "mxfp8": 1,
    "fp4": 2,
    "nvfp4": 2,
    "mxfp4": 2,
    "fp6": 3,
    "mxfp6": 3,
}


def _resolve_or_init_master(
    p: GpuTensor,
    default_mode: int,
    drv,
    stream,
    fn_amax,
    fn_qinit,
    amax_buf: GpuTensor,
) -> tuple[int, GpuTensor | None, GpuTensor | None, float, float, bool]:
    """Adopt pre-quantized weight_loader master state (q_data/q_scale/tensor_scale/master_dtype) or initialize on GPU."""
    p_qd = getattr(p, "q_data", None)
    p_qs = getattr(p, "q_scale", None)
    p_ts = getattr(p, "tensor_scale", None)
    p_md = getattr(p, "master_dtype", None)

    if p_qd is not None and p_qs is not None:
        mode = _MASTER_DTYPE_TO_MODE.get(str(p_md).lower(), default_mode) if p_md is not None else default_mode
        if p_ts is None:
            ts = 1.0
        elif isinstance(p_ts, GpuTensor):
            drv.stream_sync(stream)
            ts = float(struct.unpack("<f", drv.memcpy_d2h(p_ts.ptr, 4))[0])
        else:
            ts = float(p_ts)
        ts = max(ts, 1e-12)
        return mode, p_qd, p_qs, ts, 1.0 / ts, True

    if p_md is not None:
        mode = _MASTER_DTYPE_TO_MODE.get(str(p_md).lower(), default_mode)
    else:
        mode = default_mode

    if mode == 0:
        return 0, None, None, 1.0, 1.0, False

    q_data, q_scale = _alloc_master_buffers(p.numel, mode)
    tensor_scale = 1.0
    inv_tensor_scale = 1.0
    if mode in (2, 3):  # FP4 / FP6 -> 2-level UE4M3 scaling (amax / (fmt_max * 128) for full ScaleSweep + >2x headroom)
        amax_buf.zero_(stream)
        n_blks = cdiv(p.numel, 16)
        drv.launch(
            fn_amax, (min(cdiv(n_blks, 256), 256), 1, 1), (256, 1, 1),
            [c_ptr(p.ptr), c_ptr(amax_buf.ptr), c_i64(p.numel)],
            stream,
        )
        drv.stream_sync(stream)
        raw_b = drv.memcpy_d2h(amax_buf.ptr, 4)
        g_amax = float(struct.unpack("<f", raw_b)[0])
        fmt_max = _MASTER_MAX_VAL[mode]
        tensor_scale = max(g_amax / (fmt_max * 128.0), 1e-12)
        inv_tensor_scale = 1.0 / tensor_scale

    if q_data is not None and q_scale is not None:
        n_blks = cdiv(p.numel, 16)
        drv.launch(
            fn_qinit, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(p.ptr), c_ptr(q_data.ptr), c_ptr(q_scale.ptr),
                c_i64(p.numel), c_f32(tensor_scale), c_f32(inv_tensor_scale),
                c_i32(mode),
            ],
            stream,
        )
        p.mark_dirty()
    return mode, q_data, q_scale, tensor_scale, inv_tensor_scale, False


def _c_u32(v: int) -> ctypes.c_uint32:
    return ctypes.c_uint32(int(v) & 0xFFFFFFFF)


def _should_use_hyperball(
    p: GpuTensor, enabled: bool, *, is_2d: bool, is_lookup: bool
) -> bool:
    """Apply Hyperball to 2D trunk weight matrices (excluding 1D/embeddings unless overridden on `p.hyperball`)."""
    ov = getattr(p, "hyperball", None)
    if ov is not None:
        return bool(ov) and p.numel >= 16
    return bool(enabled) and is_2d and (not is_lookup)


def _measure_hyperball_radius(
    p: GpuTensor, drv, stream, fn_frob_sq, sq_buf: GpuTensor
) -> float:
    """Measure initial Frobenius norm R = ||W_0||_F on GPU (returns 0.0 for zero-init tensors)."""
    sq_buf.zero_(stream)
    n_blks = cdiv(p.numel, 16)
    drv.launch(
        fn_frob_sq, (min(max(1, cdiv(n_blks, 256)), 256), 1, 1), (256, 1, 1),
        [c_ptr(p.ptr), c_ptr(sq_buf.ptr), c_i64(p.numel)],
        stream,
    )
    drv.stream_sync(stream)
    sq = float(struct.unpack("<f", drv.memcpy_d2h(sq_buf.ptr, 4))[0])
    r = math.sqrt(max(sq, 0.0))
    return r if r > 1e-6 else 0.0


def _alloc_mom_buffers(numel: int, mom_mode: int) -> tuple[GpuTensor | None, GpuTensor | None]:
    if mom_mode == 0:
        return None, None
    n_blks = cdiv(numel, 16)
    padded = n_blks * 16
    if mom_mode == 1:  # MXFP8: 1.0625 B/p
        return GpuTensor.alloc((padded,), "u8", zero=True), GpuTensor.alloc((n_blks,), "u8", zero=True)
    if mom_mode == 2:  # MXFP6: 0.8125 B/p (12B per 16 elems)
        return GpuTensor.alloc((n_blks * 12,), "u8", zero=True), GpuTensor.alloc((n_blks,), "u8", zero=True)
    if mom_mode == 3:  # MXFP4: 0.5625 B/p (8B per 16 elems)
        return GpuTensor.alloc((n_blks * 8,), "u8", zero=True), GpuTensor.alloc((n_blks,), "u8", zero=True)
    # BF16: 2.0 B/p
    return GpuTensor.alloc((padded,), "bf16", zero=True), None


def _alloc_master_buffers(numel: int, master_mode: int) -> tuple[GpuTensor | None, GpuTensor | None]:
    if master_mode == 0:  # BF16 (in-place in param tensor)
        return None, None
    n_blks = cdiv(numel, 16)
    padded = n_blks * 16
    if master_mode == 1:  # FP8 MXFP8: 1.0625 B/p
        return GpuTensor.alloc((padded,), "u8", zero=True), GpuTensor.alloc((n_blks,), "u8", zero=True)
    if master_mode == 3:  # FP6 E2M3 24-bit packed: 0.8125 B/p
        return GpuTensor.alloc((n_blks * 12,), "u8", zero=True), GpuTensor.alloc((n_blks,), "u8", zero=True)
    # FP4 NVFP4 E2M1: 0.5625 B/p
    return GpuTensor.alloc((n_blks * 8,), "u8", zero=True), GpuTensor.alloc((n_blks,), "u8", zero=True)


def _choose_tiled_groups(M: int, N: int, max_groups: int) -> tuple[int, int, int]:
    """Choose power-of-2 tiled Adafactor groups G <= max_groups aligned to 64x256 reduction tiles."""
    g = 1
    cand = min(8, max(1, int(max_groups)))
    while cand > 1:
        if M % (64 * cand) == 0 and N % (256 * cand) == 0:
            g = cand
            break
        cand //= 2
    return g, M // g, N // g


@dataclass
class _ParamState:
    idx: int
    is_2d: bool
    master_mode: int = 0
    adopted_master: bool = False
    M: int = 1
    N: int = 1
    G: int = 1
    rb: int = 1
    cb: int = 1
    tensor_scale: float = 1.0
    inv_tensor_scale: float = 1.0
    hb_radius: float = 0.0
    m_data: GpuTensor | None = None
    m_scale: GpuTensor | None = None
    v_row: GpuTensor | None = None
    v_col: GpuTensor | None = None
    v_row_mean: GpuTensor | None = None
    v_full: GpuTensor | None = None
    q_data: GpuTensor | None = None
    q_scale: GpuTensor | None = None


class QAdafactor(Optimizer):
    """Low-VRAM SM121A LaProp Q-Adafactor-ECO (8-bit MXFP8/6/4 momentum + FP4/FP6/FP8/BF16 master, 100% GPU)."""

    def __init__(
        self,
        params: list[GpuTensor],
        *,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.99,
        eps: float = 1e-8,
        wd: float = 0.01,
        master_dtype: str = "fp4",
        mom_dtype: str = "mxfp8",
        eco_alpha: float = 1.0,
        tiled_groups: int = 8,
        stochastic_rounding: bool = True,
        scale_hysteresis: bool = True,
        nesterov: bool = True,
        cautious: bool = True,
        hyperball: bool = False,
        seed: int = 1337,
        strict_spills: bool = True,
    ) -> None:
        dt_lo = master_dtype.lower()
        if dt_lo == "fp6":
            super().__init__(params, lr=lr, wd=wd, master_dtype="bf16", strict_spills=strict_spills)
            self.master_dtype = "fp6"
            self.master_mode = 3
        else:
            super().__init__(params, lr=lr, wd=wd, master_dtype=dt_lo, strict_spills=strict_spills)

        mom_lo = "none" if float(beta1) == 0.0 else mom_dtype.lower()
        if mom_lo not in _MOM_MODE_MAP:
            raise ValueError(f"mom_dtype must be one of {list(_MOM_MODE_MAP)}, got {mom_dtype!r}")

        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.eco_alpha = float(eco_alpha)
        self.mom_dtype = mom_lo
        self.mom_mode = _MOM_MODE_MAP[mom_lo]
        self.tiled_groups = max(1, int(tiled_groups))
        self.use_sr = bool(stochastic_rounding)
        self.use_hyst = bool(scale_hysteresis)
        self.use_nesterov = bool(nesterov and self.mom_mode != 0)
        self.use_cautious = bool(cautious and self.mom_mode != 0)
        self.hyperball = bool(hyperball)
        self.base_seed = int(seed)
        self._state: dict[int, _ParamState] = {}

        # Reusable GPU scratch for single-pass v_row/v_col reduction (shared across all params -> ~0 B/p!)
        max_g2_row = 16
        max_g2_col = 16
        max_hb_numel = 0
        amax_buf = GpuTensor.alloc((1,), "i32", zero=True)
        self._get_cubin(ADAMW_CU)
        self._get_cubin(ADAFACTOR_CU)
        fn_amax = self._fn(ADAMW_CU, "mt_opt_amax_bf16")
        fn_qinit = self._fn(ADAMW_CU, "mt_opt_quant_master_init")
        need_hb_cubin = self.hyperball or any(bool(getattr(p, "hyperball", False)) for p in self.params)
        fn_frob_sq = self._fn(HYPERBALL_CU, "mt_opt_frob_sq_bf16") if need_hb_cubin else None

        for idx, p in enumerate(self.params):
            if len(p.shape) >= 2 and p.numel >= 256:
                N = int(p.shape[-1])
                M = int(p.numel // N)
                hi_d, lo_d = (M, N) if M >= N else (N, M)
                is_lookup = (hi_d >= 16384) and (hi_d >= 6.0 * lo_d)
                G, rb, cb = _choose_tiled_groups(M, N, self.tiled_groups)
                N_pad = (N + 3) & ~3
                max_g2_row = max(max_g2_row, M * G)
                max_g2_col = max(max_g2_col, G * N_pad)

                hb_radius = 0.0
                if fn_frob_sq is not None and _should_use_hyperball(p, self.hyperball, is_2d=True, is_lookup=is_lookup):
                    hb_radius = _measure_hyperball_radius(p, self.drv, self.stream, fn_frob_sq, amax_buf)
                    if hb_radius > 0.0:
                        max_hb_numel = max(max_hb_numel, p.numel)

                m_data, m_scale = _alloc_mom_buffers(p.numel, self.mom_mode)
                p_mode, q_data, q_scale, tensor_scale, inv_tensor_scale, adopted = _resolve_or_init_master(
                    p, self.master_mode, self.drv, self.stream, fn_amax, fn_qinit, amax_buf
                )

                self._state[id(p)] = _ParamState(
                    idx=idx,
                    is_2d=True,
                    master_mode=p_mode,
                    adopted_master=adopted,
                    M=M,
                    N=N,
                    G=G,
                    rb=rb,
                    cb=cb,
                    tensor_scale=tensor_scale,
                    inv_tensor_scale=inv_tensor_scale,
                    hb_radius=hb_radius,
                    m_data=m_data,
                    m_scale=m_scale,
                    v_row=GpuTensor.alloc((M * G,), "f32", zero=True),
                    v_col=GpuTensor.alloc((G * N_pad,), "f32", zero=True),
                    v_row_mean=GpuTensor.alloc((G * G,), "f32", zero=True),
                    q_data=q_data,
                    q_scale=q_scale,
                )
            else:
                m_mode_1d = self.mom_mode if self.mom_mode != 0 else 1
                m_data, m_scale = _alloc_mom_buffers(p.numel, m_mode_1d)
                self._state[id(p)] = _ParamState(
                    idx=idx,
                    is_2d=False,
                    m_data=m_data,
                    m_scale=m_scale,
                    v_full=GpuTensor.alloc((p.numel,), "f32", zero=True),
                )

        self.drv.stream_sync(self.stream)
        amax_buf.free()
        self._g2_row_scratch = GpuTensor.alloc((max_g2_row,), "f32", zero=True)
        self._g2_col_scratch = GpuTensor.alloc((max_g2_col,), "f32", zero=True)
        self._hb_u_ws: GpuTensor | None = GpuTensor.alloc((max_hb_numel,), "bf16", zero=False) if max_hb_numel > 0 else None
        self._hb_stats: GpuTensor | None = GpuTensor.alloc((3,), "f32", zero=True) if max_hb_numel > 0 else None

    def step(self, *, sync: bool = True) -> None:
        self.step_count += 1
        t = self.step_count
        bc1 = 1.0 - (self.beta1 ** t) if self.beta1 > 0.0 else 1.0
        bc2 = 1.0 - (self.beta2 ** t)

        fn_1d = self._fn(ADAMW_CU, "mt_laprop_adamw_step")
        fn_rc = self._fn(ADAFACTOR_CU, "mt_adafactor_v_rowcol_singlepass")
        fn_fin = self._fn(ADAFACTOR_CU, "mt_adafactor_v_ema_finalize")
        fns_2d: dict[int, ctypes.c_void_p] = {}
        fn_hb_prep = self._fn(HYPERBALL_CU, "mt_q_adafactor_hb_prep") if self._hb_u_ws is not None else None
        fns_hb_apply: dict[int, ctypes.c_void_p] = {}

        for p in self.params:
            g = p.grad
            if g is None:
                continue
            st = self._state[id(p)]
            coord_seed = (self.base_seed ^ (st.idx * 0x85EBCA6B)) & 0xFFFFFFFF

            if not st.is_2d:
                assert st.v_full is not None
                n_blks = cdiv(p.numel, 16)
                m_mode_1d = self.mom_mode if self.mom_mode != 0 else 1
                self.drv.launch(
                    fn_1d, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                    [
                        c_ptr(p.ptr), c_ptr(g.ptr),
                        c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                        c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                        c_ptr(st.v_full.ptr),
                        c_i64(p.numel), c_f32(self.lr), c_f32(self.beta1), c_f32(self.beta2),
                        c_f32(self.eps), c_f32(self.wd), c_f32(bc1), c_f32(bc2),
                        c_f32(self.eco_alpha), c_i32(m_mode_1d), _c_u32(coord_seed), _c_u32(t),
                    ],
                    self.stream,
                )
            else:
                assert st.v_row is not None and st.v_col is not None and st.v_row_mean is not None
                M, N, G, rb, cb = st.M, st.N, st.G, st.rb, st.cb
                N_pad = (N + 3) & ~3
                fn_2d = fns_2d.get(st.master_mode)
                if fn_2d is None:
                    fn_2d = self._fn(ADAFACTOR_CU, f"mt_q_adafactor_eco_step_{_MASTER_SUFFIX[st.master_mode]}")
                    fns_2d[st.master_mode] = fn_2d

                # Precision-adaptive ECO damping when SR is active (prevents coarse FP4 grid resonance)
                eff_eco = self.eco_alpha
                if self.use_sr and st.master_mode == 2:
                    eff_eco = self.eco_alpha * 0.25
                elif self.use_sr and st.master_mode in (1, 3):
                    eff_eco = self.eco_alpha * 0.50

                # 1. Single-pass 256-bit v_row/v_col reduction + TMA UBLKRED (ZERO CPU sync!)
                self.drv.memset_async(self._g2_row_scratch.ptr, 0, M * G * 4, self.stream)
                self.drv.memset_async(self._g2_col_scratch.ptr, 0, G * N_pad * 4, self.stream)
                self.drv.launch(
                    fn_rc, (cdiv(N, 256), cdiv(M, 64), 1), (256, 1, 1),
                    [
                        c_ptr(g.ptr), c_ptr(self._g2_row_scratch.ptr), c_ptr(self._g2_col_scratch.ptr),
                        c_i32(M), c_i32(N), c_i32(G), c_i32(rb), c_i32(cb),
                    ],
                    self.stream,
                )
                # 2. On-GPU EMA finalize + v_row_mean (ZERO D2H!)
                self.drv.launch(
                    fn_fin, (2, 1, 1), (256, 1, 1),
                    [
                        c_ptr(self._g2_row_scratch.ptr), c_ptr(self._g2_col_scratch.ptr),
                        c_ptr(st.v_row.ptr), c_ptr(st.v_col.ptr), c_ptr(st.v_row_mean.ptr),
                        c_i32(M), c_i32(N), c_i32(G), c_i32(rb), c_i32(cb), c_f32(self.beta2),
                    ],
                    self.stream,
                )
                # 3. Single-pass 256-bit Q-Adafactor-ECO (or 2-pass zero-sync Hyperball + ECO) step!
                n_blks = cdiv(p.numel, 16)
                if st.hb_radius > 0.0 and self._hb_u_ws is not None and self._hb_stats is not None and fn_hb_prep is not None:
                    fn_hb_app = fns_hb_apply.get(st.master_mode)
                    if fn_hb_app is None:
                        fn_hb_app = self._fn(HYPERBALL_CU, f"mt_hb_eco_apply_{_MASTER_SUFFIX[st.master_mode]}")
                        fns_hb_apply[st.master_mode] = fn_hb_app
                    self.drv.memset_async(self._hb_stats.ptr, 0, 12, self.stream)
                    self.drv.launch(
                        fn_hb_prep, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                        [
                            c_ptr(p.ptr), c_ptr(g.ptr),
                            c_ptr(st.v_row.ptr), c_ptr(st.v_col.ptr), c_ptr(st.v_row_mean.ptr),
                            c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                            c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                            c_ptr(self._hb_u_ws.ptr), c_ptr(self._hb_stats.ptr),
                            c_i32(M), c_i32(N), c_i32(G), c_i32(rb), c_i32(cb),
                            c_f32(self.beta1), c_f32(self.eps), c_f32(bc1), c_f32(bc2),
                            c_i32(self.mom_mode), c_i32(1 if self.use_nesterov else 0),
                            c_i32(1 if self.use_cautious else 0), _c_u32(coord_seed), _c_u32(t),
                        ],
                        self.stream,
                    )
                    self.drv.launch(
                        fn_hb_app, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                        [
                            c_ptr(p.ptr), c_ptr(self._hb_u_ws.ptr), c_ptr(self._hb_stats.ptr),
                            c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                            c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                            c_ptr(st.q_data.ptr if st.q_data is not None else 0),
                            c_ptr(st.q_scale.ptr if st.q_scale is not None else 0),
                            c_i64(p.numel), c_f32(st.hb_radius), c_f32(self.lr),
                            c_f32(self.beta1), c_f32(bc1), c_f32(eff_eco),
                            c_f32(st.tensor_scale), c_f32(st.inv_tensor_scale),
                            c_i32(self.mom_mode), c_i32(1 if self.use_sr else 0),
                            c_i32(1 if self.use_hyst else 0),
                            _c_u32(coord_seed), _c_u32(coord_seed ^ 0x55AA55AA), _c_u32(t),
                        ],
                        self.stream,
                    )
                else:
                    self.drv.launch(
                        fn_2d, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                        [
                            c_ptr(p.ptr), c_ptr(g.ptr),
                            c_ptr(st.v_row.ptr), c_ptr(st.v_col.ptr), c_ptr(st.v_row_mean.ptr),
                            c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                            c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                            c_ptr(st.q_data.ptr if st.q_data is not None else 0),
                            c_ptr(st.q_scale.ptr if st.q_scale is not None else 0),
                            c_i32(M), c_i32(N), c_i32(G), c_i32(rb), c_i32(cb),
                            c_f32(self.lr), c_f32(self.beta1), c_f32(self.eps), c_f32(self.wd),
                            c_f32(bc1), c_f32(bc2), c_f32(eff_eco),
                            c_f32(st.tensor_scale), c_f32(st.inv_tensor_scale),
                            c_i32(self.mom_mode), c_i32(1 if self.use_sr else 0),
                            c_i32(1 if self.use_hyst else 0), c_i32(1 if self.use_nesterov else 0),
                            c_i32(1 if self.use_cautious else 0), _c_u32(coord_seed), _c_u32(t),
                        ],
                        self.stream,
                    )

        from modeltape.ops.gemm.weight_cache import refresh_param_weight_caches

        refresh_param_weight_caches(
            [p for p in self.params if p.grad is not None],
            self.drv, self.stream, strict_spills=self._strict_spills, mark_dirty=True,
        )
        if sync:
            self.drv.stream_sync(self.stream)

    def state_bytes(self) -> int:
        tot = 0
        for st in self._state.values():
            for t in (st.m_data, st.m_scale, st.v_row, st.v_col, st.v_row_mean, st.v_full, st.q_data, st.q_scale):
                if t is not None:
                    tot += t.nbytes
        return tot

    def close(self) -> None:
        for st in self._state.values():
            owned = (st.m_data, st.m_scale, st.v_row, st.v_col, st.v_row_mean, st.v_full)
            if not st.adopted_master:
                owned = owned + (st.q_data, st.q_scale)
            for t in owned:
                if t is not None:
                    t.free()
        self._state.clear()
        for t in (
            getattr(self, "_g2_row_scratch", None),
            getattr(self, "_g2_col_scratch", None),
            getattr(self, "_hb_u_ws", None),
            getattr(self, "_hb_stats", None),
        ):
            if t is not None:
                t.free()
        self._hb_u_ws = self._hb_stats = None
        super().close()
