"""External 100% ON-GPU SM121A LaProp-Q-SOAP-ECO optimizer (Batched Tensor Core HMMA + Power-QR + BL4-SR + MXFP8/6/4 ECO)."""

from __future__ import annotations

import ctypes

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
from modeltape.optim._soap_precond import (
    ADAMW_CU,
    SOAP_GRAM_QR_CU,
    SOAP_ROT_STEP_CU,
    _choose_soap_block_size,
    _effective_eco_alpha,
    _plan_soap_params,
    _qr_chunk_blocks,
    _SoapState,
    init_soap_pools_and_states,
    launch_gram_ema,
    refresh_active_preconditioners,
    refresh_eigenbasis_gpu,
)
from modeltape.optim.base import Optimizer
from modeltape.optim.q_adafactor import HYPERBALL_CU, _MASTER_SUFFIX, _MOM_MODE_MAP
from modeltape.runtime.tensor import GpuTensor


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
        ruiz_equil: bool = True,
        ruiz_freq: int = 20,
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
        self.ruiz_equil = bool(ruiz_equil)
        self.ruiz_freq = max(1, int(ruiz_freq))
        self.base_seed = int(seed)
        self._fused_batch = bool(fused_batch)
        self._state: dict[int, _SoapState] = {}
        self._stat_pools: dict[int, GpuTensor] = {}
        self._q_pools: dict[int, GpuTensor] = {}
        self._pool_param_ids: dict[int, set[int]] = {}
        self._shape_batches: list[SoapShapeBatch] = []
        self._batched_param_ids: set[int] = set()
        self._ruiz_scratch: dict[str, GpuTensor] = {}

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

        # Pass 1: classify each parameter & count total Kronecker blocks per block size B for contiguous pooling.
        plan, pool_counts, max_rot_numel = _plan_soap_params(
            self.params, self.max_precond_dim, self.max_soap_aspect, self.min_embed_dim
        )
        max_rot_numel, max_qr_elems, has_any_hb = init_soap_pools_and_states(
            self, plan, pool_counts, max_rot_numel, fn_eye, fn_amax, fn_qinit, fn_frob_sq
        )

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
        refresh_eigenbasis_gpu(self, stat_ptr, q_ptr, nb, B, n_iters)

    def _launch_gram_ema(
        self, st: _SoapState, g_ptr: int, fn_gl: ctypes.c_void_p, fn_gr: ctypes.c_void_p, gram_beta: float
    ) -> None:
        launch_gram_ema(self, st, g_ptr, fn_gl, fn_gr, gram_beta)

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
        fn_gl_b = fn_gr_b = fn_rl_tb = fn_rl_nb = fn_rr_bl4 = fn_rr_hb_prep = None
        fns_rr_eco: dict[int, ctypes.c_void_p] = {}
        fns_hb_batch_apply: dict[int, ctypes.c_void_p] = {}
        if has_ready_batch:
            fn_gl_b = self._fn(SOAP_FUSED_BATCH_CU, "mt_soap_gram_left_ema_batched_hmma")
            fn_gr_b = self._fn(SOAP_FUSED_BATCH_CU, "mt_soap_gram_right_ema_batched_hmma")
            fn_rl_tb = self._fn(SOAP_FUSED_BATCH_CU, "mt_soap_rot_left_batched_t_hmma")
            fn_rl_nb = self._fn(SOAP_FUSED_BATCH_CU, "mt_soap_rot_left_batched_n_hmma")
            fn_rr_bl4 = self._fn(SOAP_FUSED_BATCH_CU, "mt_soap_rot_right_n_bl4_batched_hmma")
            fn_rr_hb_prep = (
                self._fn(HYPERBALL_CU, "mt_soap_rot_right_t_hb_prep_batched_hmma")
                if any(b.use_hyperball and r for b, _, r in batch_plan)
                else None
            )

        # On refresh steps, run Gram EMAs and QR refresh strictly for pools/params active in `self.params`.
        if refresh_q and self._stat_pools:
            refresh_active_preconditioners(self, active_ids, batch_plan, gram_beta, fns, fn_gl_b, fn_gr_b)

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

        from modeltape.ops.gemm.weight_cache import refresh_param_weight_caches, update_param_ruiz_groups

        active_params = [p for p in self.params if p.grad is not None]
        if self.ruiz_equil and (t == 1 or t % self.ruiz_freq == 0):
            update_param_ruiz_groups(
                active_params,
                self.drv, self.stream, strict_spills=self._strict_spills,
                n_iters=(5 if t == 1 else 3), scratch=self._ruiz_scratch,
            )
        refresh_param_weight_caches(
            active_params,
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
        for t in self._ruiz_scratch.values():
            t.free()
        self._ruiz_scratch.clear()
        super().close()


__all__ = [
    "ADAMW_CU",
    "QSOAP",
    "SOAP_GRAM_QR_CU",
    "SOAP_ROT_STEP_CU",
    "_SoapState",
    "_choose_soap_block_size",
    "_effective_eco_alpha",
    "_plan_soap_params",
    "_qr_chunk_blocks",
]
