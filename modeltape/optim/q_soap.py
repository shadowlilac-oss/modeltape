"""External 100% ON-GPU SM121A LaProp-Q-SOAP-ECO optimizer (Batched Tensor Core HMMA + Power-QR + BL4-SR + MXFP8/6/4 ECO)."""

from __future__ import annotations

import ctypes
import struct
from dataclasses import dataclass

from modeltape.ops._ctx import cdiv
from modeltape.optim._soap_batch import (
    SOAP_FUSED_BATCH_CU,
    SoapShapeBatch,
    build_soap_shape_batches,
    launch_batch_fused_step,
    step_unfused_param,
)
from modeltape.optim._soap_fast import (
    SOAP_GRAM_128_CU,
    launch_batch_gram_ema_fast,
    launch_batch_l2_slab_step,
)
from modeltape.optim.base import Optimizer
from modeltape.optim.q_adafactor import (
    HYPERBALL_CU,
    _MASTER_SUFFIX,
    _MOM_MODE_MAP,
    _alloc_mom_buffers,
    _c_u32,
    _measure_hyperball_radius,
    _resolve_or_init_master,
    _should_use_hyperball,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

ADAMW_CU = "optim/adamw_eco.cu"
SOAP_GRAM_QR_CU = "optim/q_soap_gram_qr.cu"
SOAP_ROT_STEP_CU = "optim/q_soap_rot_step.cu"


def _choose_soap_block_size(dim: int, other_dim: int, max_precond_dim: int) -> int:
    """Choose largest multiple-of-16 block size b dividing dim bounded by min(max_precond_dim, max(64, other_dim // 4))."""
    cap = min(512, int(max_precond_dim), max(64, int(other_dim) // 4))
    if dim <= cap and dim >= 16 and (dim % 16 == 0):
        return dim
    for b in range((cap // 16) * 16, 15, -16):
        if dim % b == 0:
            return b
    return 0


@dataclass
class _SoapState:
    idx: int
    use_soap: bool
    master_mode: int = 0
    adopted_master: bool = False
    M: int = 1
    N: int = 1
    bm: int = 0
    bn: int = 0
    nb_l: int = 0
    nb_r: int = 0
    use_left: bool = False
    use_right: bool = False
    is_identity: bool = True
    tensor_scale: float = 1.0
    inv_tensor_scale: float = 1.0
    hb_radius: float = 0.0
    m_data: GpuTensor | None = None
    m_scale: GpuTensor | None = None
    # BL4-SR (0.5625 B/p) variance for 2D params, or FP32 v_full for 1D params
    v_data: GpuTensor | None = None
    v_scale: GpuTensor | None = None
    v_full: GpuTensor | None = None
    q_data: GpuTensor | None = None
    q_scale: GpuTensor | None = None
    # Contiguous pool views (owns_memory=False) into QSOAP._stat_pools[B] & _q_pools[B]
    L_stat: GpuTensor | None = None
    R_stat: GpuTensor | None = None
    Q_L: GpuTensor | None = None
    Q_R: GpuTensor | None = None


def _qr_chunk_blocks(B: int) -> int:
    """Choose pooled QR chunk size balancing full-SM occupancy (>=48 CTAs) and L2 residency (~20 MB Z_col)."""
    z_per_blk = B * B * 4
    fit_l2 = max(48, (20 * 1024 * 1024) // max(1, z_per_blk))
    return min(512, max(48, ((fit_l2 + 47) // 48) * 48))


def _plan_soap_params(
    params: list[GpuTensor],
    max_precond_dim: int,
    max_soap_aspect: float,
    min_embed_dim: int,
) -> tuple[
    list[tuple[int, GpuTensor, bool, bool, int, int, int, int, int, int, bool, bool]],
    dict[int, int],
    int,
]:
    """Classify parameters into 1D AdamW, 2D diagonal BL4-ECO (lookup/embed), or 2D Kronecker SOAP."""
    plan: list[tuple[int, GpuTensor, bool, bool, int, int, int, int, int, int, bool, bool]] = []
    pool_counts: dict[int, int] = {}
    max_rot_numel = 0
    for idx, p in enumerate(params):
        is_nd_cand = len(p.shape) >= 2 and p.numel >= 256
        bm = bn = nb_l = nb_r = 0
        use_left = use_right = False
        use_2d_bl4 = False
        is_lookup = False
        if is_nd_cand:
            N = int(p.shape[-1])
            M = int(p.numel // N)
            hi_d, lo_d = (M, N) if M >= N else (N, M)
            is_lookup = (hi_d >= min_embed_dim) and (hi_d >= max_soap_aspect * lo_d)
            use_2d_bl4 = True
            if (not is_lookup) and lo_d >= 16:
                bm = _choose_soap_block_size(M, N, max_precond_dim)
                bn = _choose_soap_block_size(N, M, max_precond_dim)
                use_left = (bm >= 16) and ((M // bm) <= 4096)
                use_right = (bn >= 16) and ((N // bn) <= 4096)
                nb_l = (M // bm) if use_left else 0
                nb_r = (N // bn) if use_right else 0
                if use_left:
                    pool_counts[bm] = pool_counts.get(bm, 0) + nb_l
                if use_right:
                    pool_counts[bn] = pool_counts.get(bn, 0) + nb_r
                if use_left or use_right:
                    max_rot_numel = max(max_rot_numel, p.numel)
        else:
            M, N = 1, p.numel
        plan.append((idx, p, use_2d_bl4, is_lookup, M, N, bm, bn, nb_l, nb_r, use_left, use_right))
    return plan, pool_counts, max_rot_numel


def _effective_eco_alpha(eco_alpha: float, use_sr: bool, master_mode: int) -> float:
    if use_sr and master_mode == 2:
        return eco_alpha * 0.25
    if use_sr and master_mode in (1, 3):
        return eco_alpha * 0.50
    return eco_alpha


class QSOAP(Optimizer):
    """100% On-GPU SM121A LaProp-Q-SOAP-ECO (Batched HMMA Kronecker + Pooled Blocked-SMEM Power-QR + BL4-SR + ECO)."""

    def __init__(
        self,
        params: list[GpuTensor],
        *,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.95,
        shampoo_beta: float = 0.95,
        precond_freq: int = 10,
        gram_freq: int = 1,
        max_precond_dim: int = 256,
        max_soap_aspect: float = 6.0,
        min_embed_dim: int = 16384,
        eps: float = 1e-8,
        wd: float = 0.01,
        master_dtype: str = "fp4",
        mom_dtype: str = "mxfp8",
        eco_alpha: float = 1.0,
        stochastic_rounding: bool = True,
        scale_hysteresis: bool = True,
        nesterov: bool = True,
        cautious: bool = True,
        hyperball: bool = False,
        seed: int = 4242,
        fused_batch: bool = True,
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
        self.shampoo_beta = float(shampoo_beta)
        self.precond_freq = max(1, int(precond_freq))
        self.gram_freq = max(1, int(gram_freq))
        self._last_gram_step = 0
        self.max_precond_dim = min(512, max(16, int(max_precond_dim)))
        self.max_soap_aspect = float(max_soap_aspect)
        self.min_embed_dim = int(min_embed_dim)
        self.eps = float(eps)
        self.eco_alpha = float(eco_alpha)
        self.mom_dtype = mom_lo
        self.mom_mode = _MOM_MODE_MAP[mom_lo]
        self.use_sr = bool(stochastic_rounding)
        self.use_hyst = bool(scale_hysteresis)
        self.use_nesterov = bool(nesterov and self.mom_mode != 0)
        self.use_cautious = bool(cautious and self.mom_mode != 0)
        self.hyperball = bool(hyperball)
        self.base_seed = int(seed)
        self._fused_batch = bool(fused_batch)
        self._state: dict[int, _SoapState] = {}
        self._stat_pools: dict[int, GpuTensor] = {}
        self._q_pools: dict[int, GpuTensor] = {}
        self._pool_param_ids: dict[int, set[int]] = {}
        self._shape_batches: list[SoapShapeBatch] = []
        self._batched_param_ids: set[int] = set()

        self._get_cubin(ADAMW_CU)
        self._get_cubin(SOAP_GRAM_QR_CU)
        self._get_cubin(SOAP_ROT_STEP_CU)
        if self._fused_batch:
            self._get_cubin(SOAP_FUSED_BATCH_CU)
            self._get_cubin(SOAP_GRAM_128_CU)
        fn_eye = self._fn(SOAP_GRAM_QR_CU, "mt_soap_init_eye_bf16")
        fn_amax = self._fn(ADAMW_CU, "mt_opt_amax_bf16")
        fn_qinit = self._fn(ADAMW_CU, "mt_opt_quant_master_init")
        need_hb_cubin = self.hyperball or any(bool(getattr(p, "hyperball", False)) for p in self.params)
        fn_frob_sq = self._fn(HYPERBALL_CU, "mt_opt_frob_sq_bf16") if need_hb_cubin else None
        amax_buf = GpuTensor.alloc((1,), "i32", zero=True)

        # Pass 1: classify each parameter & count total Kronecker blocks per block size B for contiguous pooling.
        plan, pool_counts, max_rot_numel = _plan_soap_params(
            self.params, self.max_precond_dim, self.max_soap_aspect, self.min_embed_dim
        )

        # Allocate one contiguous (stat, Q) pool per distinct block size B so QR refresh saturates all SMs!
        pool_cursors: dict[int, int] = {}
        max_qr_elems = 0
        for B, total_nb in sorted(pool_counts.items()):
            stat_pool = GpuTensor.alloc((total_nb, B, B), "bf16", zero=True)
            q_pool = GpuTensor.alloc((total_nb, B, B), "bf16", zero=False)
            tot_elems = total_nb * B * B
            self.drv.launch(
                fn_eye, (cdiv(tot_elems, 256), 1, 1), (256, 1, 1),
                [c_ptr(q_pool.ptr), c_i32(total_nb), c_i32(B)],
                self.stream,
            )
            self._stat_pools[B] = stat_pool
            self._q_pools[B] = q_pool
            self._pool_param_ids[B] = set()
            pool_cursors[B] = 0
            chunk = min(total_nb, _qr_chunk_blocks(B))
            max_qr_elems = max(max_qr_elems, chunk * B * B)

        # Pass 2: create per-param states with zero-copy views into the contiguous pools.
        has_any_hb = False
        for idx, p, use_2d_bl4, is_lookup, M, N, bm, bn, nb_l, nb_r, use_left, use_right in plan:
            m_mode_p = self.mom_mode if (use_2d_bl4 or self.mom_mode != 0) else 1
            m_data, m_scale = _alloc_mom_buffers(p.numel, m_mode_p)

            if use_2d_bl4:
                hb_radius = 0.0
                if fn_frob_sq is not None and _should_use_hyperball(p, self.hyperball, is_2d=True, is_lookup=is_lookup):
                    hb_radius = _measure_hyperball_radius(p, self.drv, self.stream, fn_frob_sq, amax_buf)
                    if hb_radius > 0.0:
                        has_any_hb = True
                        max_rot_numel = max(max_rot_numel, p.numel)
                p_mode, q_data, q_scale, tensor_scale, inv_tensor_scale, adopted = _resolve_or_init_master(
                    p, self.master_mode, self.drv, self.stream, fn_amax, fn_qinit, amax_buf
                )
                n_blks = cdiv(p.numel, 16)
                v_data = GpuTensor.alloc((n_blks * 8,), "u8", zero=True)
                v_scale = GpuTensor.alloc((n_blks,), "u8", zero=True)

                L_stat = Q_L = R_stat = Q_R = None
                if use_left:
                    cur = pool_cursors[bm]
                    byte_off = cur * bm * bm * 2
                    L_stat = GpuTensor(ptr=self._stat_pools[bm].ptr + byte_off, shape=(nb_l, bm, bm), dtype="bf16", owns_memory=False)
                    Q_L = GpuTensor(ptr=self._q_pools[bm].ptr + byte_off, shape=(nb_l, bm, bm), dtype="bf16", owns_memory=False)
                    pool_cursors[bm] = cur + nb_l
                    self._pool_param_ids[bm].add(id(p))
                if use_right:
                    cur = pool_cursors[bn]
                    byte_off = cur * bn * bn * 2
                    R_stat = GpuTensor(ptr=self._stat_pools[bn].ptr + byte_off, shape=(nb_r, bn, bn), dtype="bf16", owns_memory=False)
                    Q_R = GpuTensor(ptr=self._q_pools[bn].ptr + byte_off, shape=(nb_r, bn, bn), dtype="bf16", owns_memory=False)
                    pool_cursors[bn] = cur + nb_r
                    self._pool_param_ids[bn].add(id(p))

                self._state[id(p)] = _SoapState(
                    idx=idx, use_soap=True, master_mode=p_mode, adopted_master=adopted,
                    M=M, N=N, bm=bm, bn=bn, nb_l=nb_l, nb_r=nb_r, use_left=use_left, use_right=use_right,
                    is_identity=True, tensor_scale=tensor_scale, inv_tensor_scale=inv_tensor_scale,
                    hb_radius=hb_radius, m_data=m_data, m_scale=m_scale, v_data=v_data, v_scale=v_scale,
                    q_data=q_data, q_scale=q_scale, L_stat=L_stat, R_stat=R_stat, Q_L=Q_L, Q_R=Q_R,
                )
            else:
                self._state[id(p)] = _SoapState(
                    idx=idx, use_soap=False, M=M, N=N, m_data=m_data, m_scale=m_scale,
                    v_full=GpuTensor.alloc((p.numel,), "f32", zero=True),
                )

        self.drv.stream_sync(self.stream)
        amax_buf.free()

        batch_ws_elems = 0
        if self._fused_batch:
            self._shape_batches, self._batched_param_ids, batch_ws_elems = build_soap_shape_batches(
                self.params, self._state, self.drv
            )

        # Shared workspace sized to max(largest rotated/hyperball tensor, L2-resident batch chunk), never vocab tables!
        ws_rot_elems = max(max_rot_numel, batch_ws_elems)
        self._ws_a: GpuTensor | None = GpuTensor.alloc((ws_rot_elems,), "bf16", zero=False) if ws_rot_elems > 0 else None
        self._ws_b: GpuTensor | None = GpuTensor.alloc((ws_rot_elems,), "bf16", zero=False) if ws_rot_elems > 0 else None
        self._ws_z: GpuTensor | None = GpuTensor.alloc((max_qr_elems,), "f32", zero=False) if max_qr_elems > 0 else None
        self._ws_q: GpuTensor | None = GpuTensor.alloc((max_qr_elems,), "bf16", zero=False) if max_qr_elems > 0 else None
        self._hb_stats: GpuTensor | None = GpuTensor.alloc((3,), "f32", zero=True) if has_any_hb else None

    def _sync_state_tables(self) -> None:
        for b in self._shape_batches:
            b.sync_state_tables(self.drv)

    def _refresh_eigenbasis_gpu(
        self, stat_ptr: int, q_ptr: int, nb: int, B: int, n_iters: int
    ) -> None:
        """100% On-GPU Pooled Batched Tensor Core Power-QR + Bitonic Rayleigh Sort + Coalesced Transpose (0 sync!)."""
        assert self._ws_z is not None and self._ws_q is not None
        fn_lq = self._fn(SOAP_GRAM_QR_CU, "mt_soap_bmm_lq_hmma")
        fn_qr = self._fn(SOAP_GRAM_QR_CU, "mt_soap_batched_qr_rayleigh")
        chunk_max = _qr_chunk_blocks(B)
        blk_bytes = B * B * 2
        grid_x = cdiv(B, 64)

        for off in range(0, nb, chunk_max):
            cur_nb = min(chunk_max, nb - off)
            s_p = stat_ptr + off * blk_bytes
            q_p = q_ptr + off * blk_bytes
            q_nbytes = cur_nb * blk_bytes
            grid_hmma = (grid_x, grid_x, cur_nb)
            for _ in range(n_iters):
                self.drv.launch(
                    fn_lq, grid_hmma, (128, 1, 1),
                    [c_ptr(s_p), c_ptr(q_p), c_ptr(self._ws_z.ptr), c_i32(B), c_f32(1e-5)],
                    self.stream,
                )
                self.drv.launch(
                    fn_qr, (cur_nb, 1, 1), (256, 1, 1),
                    [c_ptr(self._ws_z.ptr), c_ptr(q_p), c_ptr(self._ws_q.ptr), c_i32(B)],
                    self.stream,
                )
                self.drv.memcpy_d2d_async(q_p, self._ws_q.ptr, q_nbytes, self.stream)

    def _launch_gram_ema(
        self, st: _SoapState, g_ptr: int, fn_gl: ctypes.c_void_p, fn_gr: ctypes.c_void_p, gram_beta: float
    ) -> None:
        if st.use_left:
            assert st.L_stat is not None
            self.drv.launch(
                fn_gl, (cdiv(st.bm, 64), cdiv(st.bm, 64), st.nb_l), (128, 1, 1),
                [c_ptr(g_ptr), c_ptr(st.L_stat.ptr), c_i32(st.M), c_i32(st.N), c_i32(st.bm), c_f32(gram_beta)],
                self.stream,
            )
        if st.use_right:
            assert st.R_stat is not None
            self.drv.launch(
                fn_gr, (cdiv(st.bn, 64), cdiv(st.bn, 64), st.nb_r), (128, 1, 1),
                [c_ptr(g_ptr), c_ptr(st.R_stat.ptr), c_i32(st.M), c_i32(st.N), c_i32(st.bn), c_f32(gram_beta)],
                self.stream,
            )

    def step(self, *, sync: bool = True) -> None:
        self.step_count += 1
        t = self.step_count
        bc1 = 1.0 - (self.beta1 ** t) if self.beta1 > 0.0 else 1.0
        bc2 = 1.0 - (self.beta2 ** t)
        refresh_q = (t == 1) or (t % self.precond_freq == 0)
        run_gram = refresh_q or ((t - self._last_gram_step) >= self.gram_freq)
        gram_dt = max(1, t - self._last_gram_step) if self._last_gram_step > 0 else 1
        gram_beta = self.shampoo_beta ** gram_dt
        if run_gram:
            self._last_gram_step = t

        fns: dict[str, object] = {
            "1d": self._fn(ADAMW_CU, "mt_laprop_adamw_step"),
            "gl": self._fn(SOAP_GRAM_QR_CU, "mt_soap_gram_left_ema_hmma"),
            "gr": self._fn(SOAP_GRAM_QR_CU, "mt_soap_gram_right_ema_hmma"),
            "rl_t": self._fn(SOAP_ROT_STEP_CU, "mt_soap_rot_left_t_hmma"),
            "rl_n": self._fn(SOAP_ROT_STEP_CU, "mt_soap_rot_left_n_hmma"),
            "rr_n": self._fn(SOAP_ROT_STEP_CU, "mt_soap_rot_right_n_hmma"),
            "rr_t": self._fn(SOAP_ROT_STEP_CU, "mt_soap_rot_right_t_hmma"),
            "bl4": self._fn(SOAP_ROT_STEP_CU, "mt_q_soap_bl4_laprop_step"),
            "rot_cu": SOAP_ROT_STEP_CU,
            "eco": {},
            "diag": {},
            "hb_apply": {},
        }

        active_ids = {id(p) for p in self.params}
        batch_plan: list[tuple[SoapShapeBatch, list[GpuTensor], bool]] = []
        for b in self._shape_batches:
            active_ps = [p for p in b.params if id(p) in active_ids]
            ready = (len(active_ps) == len(b.params)) and b.sync_grad_ptrs(self.drv)
            batch_plan.append((b, active_ps, ready))

        has_ready_batch = any(ready for _, _, ready in batch_plan)
        if has_ready_batch:
            fn_gl_b = self._fn(SOAP_FUSED_BATCH_CU, "mt_soap_gram_left_ema_batched_hmma")
            fn_gr_b = self._fn(SOAP_FUSED_BATCH_CU, "mt_soap_gram_right_ema_batched_hmma")
            fn_rl_tb = self._fn(SOAP_FUSED_BATCH_CU, "mt_soap_rot_left_batched_t_hmma")
            fn_rl_nb = self._fn(SOAP_FUSED_BATCH_CU, "mt_soap_rot_left_batched_n_hmma")
            fn_rr_bl4 = self._fn(SOAP_FUSED_BATCH_CU, "mt_soap_rot_right_n_bl4_batched_hmma")
            fns_rr_eco: dict[int, ctypes.c_void_p] = {}
            fn_rr_hb_prep = (
                self._fn(HYPERBALL_CU, "mt_soap_rot_right_t_hb_prep_batched_hmma")
                if any(b.use_hyperball and r for b, _, r in batch_plan)
                else None
            )
            fns_hb_batch_apply: dict[int, ctypes.c_void_p] = {}

        # On refresh steps, run Gram EMAs and QR refresh strictly for pools/params active in `self.params`.
        if refresh_q and self._stat_pools:
            for batch, active_ps, ready in batch_plan:
                if not active_ps:
                    continue
                if ready:
                    launch_batch_gram_ema_fast(self, batch, 0, len(batch.params), gram_beta, fn_gl_b, fn_gr_b)
                else:
                    for p in active_ps:
                        if p.grad is not None:
                            self._launch_gram_ema(self._state[id(p)], p.grad.ptr, fns["gl"], fns["gr"], gram_beta)
            for p in self.params:
                if id(p) in self._batched_param_ids or p.grad is None:
                    continue
                st = self._state[id(p)]
                if st.use_soap and (st.use_left or st.use_right):
                    self._launch_gram_ema(st, p.grad.ptr, fns["gl"], fns["gr"], gram_beta)
            refreshed_states: list[_SoapState] = []
            for B, stat_pool in self._stat_pools.items():
                pool_pids = self._pool_param_ids[B]
                if active_ids.isdisjoint(pool_pids):
                    continue
                q_pool = self._q_pools[B]
                if pool_pids.issubset(active_ids):
                    n_qr = 2 if any(self._state[pid].is_identity for pid in pool_pids) else 1
                    self._refresh_eigenbasis_gpu(stat_pool.ptr, q_pool.ptr, stat_pool.shape[0], B, n_qr)
                    for pid in pool_pids:
                        refreshed_states.append(self._state[pid])
                else:
                    for p in self.params:
                        if p.grad is None:
                            continue
                        st = self._state[id(p)]
                        if not st.use_soap:
                            continue
                        n_qr = 2 if st.is_identity else 1
                        if st.use_left and st.bm == B and st.L_stat is not None and st.Q_L is not None:
                            self._refresh_eigenbasis_gpu(st.L_stat.ptr, st.Q_L.ptr, st.nb_l, B, n_qr)
                            refreshed_states.append(st)
                        if st.use_right and st.bn == B and st.R_stat is not None and st.Q_R is not None:
                            self._refresh_eigenbasis_gpu(st.R_stat.ptr, st.Q_R.ptr, st.nb_r, B, n_qr)
                            refreshed_states.append(st)
            for st in refreshed_states:
                st.is_identity = False

        # Execute fused same-shape batches (full-batch 128x128 Gram EMA + Row-Slab L2-Tiled rotations).
        need_step_gram = run_gram and (not refresh_q)
        for batch, active_ps, ready in batch_plan:
            if not active_ps:
                continue
            eff_eco = _effective_eco_alpha(self.eco_alpha, self.use_sr, batch.master_mode)
            if ready:
                if need_step_gram:
                    launch_batch_gram_ema_fast(self, batch, 0, len(batch.params), gram_beta, fn_gl_b, fn_gr_b)
                if batch.use_hyperball:
                    fn_hb_app = fns_hb_batch_apply.get(batch.master_mode)
                    if fn_hb_app is None:
                        fn_hb_app = self._fn(
                            HYPERBALL_CU,
                            f"mt_hb_eco_apply_batched_{_MASTER_SUFFIX[batch.master_mode]}",
                        )
                        fns_hb_batch_apply[batch.master_mode] = fn_hb_app
                    launch_batch_fused_step(
                        self, batch, t, bc1, bc2, eff_eco, False, gram_beta,
                        fn_gl_b, fn_gr_b, fn_rl_tb, fn_rl_nb, fn_rr_bl4, None,
                        fn_rr_hb_prep, fn_hb_app,
                    )
                else:
                    fn_rr_eco = fns_rr_eco.get(batch.master_mode)
                    if fn_rr_eco is None:
                        fn_rr_eco = self._fn(
                            SOAP_FUSED_BATCH_CU,
                            f"mt_soap_rot_right_t_eco_batched_hmma_{_MASTER_SUFFIX[batch.master_mode]}",
                        )
                        fns_rr_eco[batch.master_mode] = fn_rr_eco
                    launch_batch_l2_slab_step(
                        self, batch, t, bc1, bc2, eff_eco,
                        fn_rl_tb, fn_rl_nb, fn_rr_bl4, fn_rr_eco,
                    )
            else:
                for p in active_ps:
                    step_unfused_param(self, p, self._state[id(p)], t, bc1, bc2, eff_eco, need_step_gram, gram_beta, fns)

        # Remaining params: 1D AdamW, 2D diagonal BL4-ECO (embeddings), and rare left-only SOAP tensors.
        for p in self.params:
            if id(p) in self._batched_param_ids or p.grad is None:
                continue
            st = self._state[id(p)]
            eff_eco = _effective_eco_alpha(self.eco_alpha, self.use_sr, st.master_mode)
            step_unfused_param(self, p, st, t, bc1, bc2, eff_eco, need_step_gram, gram_beta, fns)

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
            for t in (
                st.m_data, st.m_scale, st.v_data, st.v_scale, st.v_full,
                st.q_data, st.q_scale,
            ):
                if t is not None:
                    tot += t.nbytes
        for t in self._stat_pools.values():
            tot += t.nbytes
        for t in self._q_pools.values():
            tot += t.nbytes
        return tot

    def close(self) -> None:
        for b in self._shape_batches:
            b.free()
        self._shape_batches.clear()
        self._batched_param_ids.clear()
        for st in self._state.values():
            owned = (st.m_data, st.m_scale, st.v_data, st.v_scale, st.v_full)
            if not st.adopted_master:
                owned = owned + (st.q_data, st.q_scale)
            for t in owned:
                if t is not None:
                    t.free()
        self._state.clear()
        for t in self._stat_pools.values():
            t.free()
        for t in self._q_pools.values():
            t.free()
        self._stat_pools.clear()
        self._q_pools.clear()
        self._pool_param_ids.clear()
        for w in (self._ws_a, self._ws_b, self._ws_z, self._ws_q, self._hb_stats):
            if w is not None:
                w.free()
        self._ws_a = self._ws_b = self._ws_z = self._ws_q = self._hb_stats = None
        super().close()
