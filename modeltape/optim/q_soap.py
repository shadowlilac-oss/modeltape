"""External 100% ON-GPU SM121A LaProp-Q-SOAP-ECO optimizer (Batched Tensor Core HMMA + Power-QR + BL4-SR + MXFP8/6/4 ECO)."""

from __future__ import annotations

import ctypes
import struct
from dataclasses import dataclass

from modeltape.ops._ctx import cdiv
from modeltape.optim.base import Optimizer
from modeltape.optim.q_adafactor import (
    _MASTER_SUFFIX,
    _MOM_MODE_MAP,
    _alloc_mom_buffers,
    _c_u32,
    _resolve_or_init_master,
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
    list[tuple[int, GpuTensor, bool, int, int, int, int, int, int, bool, bool]],
    dict[int, int],
    int,
]:
    """Classify parameters into 1D AdamW, 2D diagonal BL4-ECO (lookup/embed), or 2D Kronecker SOAP."""
    plan: list[tuple[int, GpuTensor, bool, int, int, int, int, int, int, bool, bool]] = []
    pool_counts: dict[int, int] = {}
    max_rot_numel = 0
    for idx, p in enumerate(params):
        is_nd_cand = len(p.shape) >= 2 and p.numel >= 256
        bm = bn = nb_l = nb_r = 0
        use_left = use_right = False
        use_2d_bl4 = False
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
        plan.append((idx, p, use_2d_bl4, M, N, bm, bn, nb_l, nb_r, use_left, use_right))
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
        seed: int = 4242,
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
        self.base_seed = int(seed)
        self._state: dict[int, _SoapState] = {}
        self._stat_pools: dict[int, GpuTensor] = {}
        self._q_pools: dict[int, GpuTensor] = {}
        self._pool_is_identity: dict[int, bool] = {}

        self._get_cubin(ADAMW_CU)
        self._get_cubin(SOAP_GRAM_QR_CU)
        self._get_cubin(SOAP_ROT_STEP_CU)
        fn_eye = self._fn(SOAP_GRAM_QR_CU, "mt_soap_init_eye_bf16")
        fn_amax = self._fn(ADAMW_CU, "mt_opt_amax_bf16")
        fn_qinit = self._fn(ADAMW_CU, "mt_opt_quant_master_init")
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
            self._pool_is_identity[B] = True
            pool_cursors[B] = 0
            chunk = min(total_nb, _qr_chunk_blocks(B))
            max_qr_elems = max(max_qr_elems, chunk * B * B)

        # Pass 2: create per-param states with zero-copy views into the contiguous pools.
        for idx, p, use_2d_bl4, M, N, bm, bn, nb_l, nb_r, use_left, use_right in plan:
            m_mode_p = self.mom_mode if (use_2d_bl4 or self.mom_mode != 0) else 1
            m_data, m_scale = _alloc_mom_buffers(p.numel, m_mode_p)

            if use_2d_bl4:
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
                if use_right:
                    cur = pool_cursors[bn]
                    byte_off = cur * bn * bn * 2
                    R_stat = GpuTensor(ptr=self._stat_pools[bn].ptr + byte_off, shape=(nb_r, bn, bn), dtype="bf16", owns_memory=False)
                    Q_R = GpuTensor(ptr=self._q_pools[bn].ptr + byte_off, shape=(nb_r, bn, bn), dtype="bf16", owns_memory=False)
                    pool_cursors[bn] = cur + nb_r

                self._state[id(p)] = _SoapState(
                    idx=idx, use_soap=True, master_mode=p_mode, adopted_master=adopted,
                    M=M, N=N, bm=bm, bn=bn, nb_l=nb_l, nb_r=nb_r, use_left=use_left, use_right=use_right,
                    is_identity=True, tensor_scale=tensor_scale, inv_tensor_scale=inv_tensor_scale,
                    m_data=m_data, m_scale=m_scale, v_data=v_data, v_scale=v_scale,
                    q_data=q_data, q_scale=q_scale, L_stat=L_stat, R_stat=R_stat, Q_L=Q_L, Q_R=Q_R,
                )
            else:
                self._state[id(p)] = _SoapState(
                    idx=idx, use_soap=False, M=M, N=N, m_data=m_data, m_scale=m_scale,
                    v_full=GpuTensor.alloc((p.numel,), "f32", zero=True),
                )

        self.drv.stream_sync(self.stream)
        amax_buf.free()

        # Shared single workspace sized ONLY to largest rotated SOAP tensor (never vocab embedding tables!).
        self._ws_a: GpuTensor | None = GpuTensor.alloc((max_rot_numel,), "bf16", zero=False) if max_rot_numel > 0 else None
        self._ws_b: GpuTensor | None = GpuTensor.alloc((max_rot_numel,), "bf16", zero=False) if max_rot_numel > 0 else None
        self._ws_z: GpuTensor | None = GpuTensor.alloc((max_qr_elems,), "f32", zero=False) if max_qr_elems > 0 else None
        self._ws_q: GpuTensor | None = GpuTensor.alloc((max_qr_elems,), "bf16", zero=False) if max_qr_elems > 0 else None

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
        self, st: _SoapState, g_ptr: int, fn_gl: ctypes.c_void_p, fn_gr: ctypes.c_void_p
    ) -> None:
        sb = self.shampoo_beta
        if st.use_left:
            assert st.L_stat is not None
            self.drv.launch(
                fn_gl, (cdiv(st.bm, 64), cdiv(st.bm, 64), st.nb_l), (128, 1, 1),
                [c_ptr(g_ptr), c_ptr(st.L_stat.ptr), c_i32(st.M), c_i32(st.N), c_i32(st.bm), c_f32(sb)],
                self.stream,
            )
        if st.use_right:
            assert st.R_stat is not None
            self.drv.launch(
                fn_gr, (cdiv(st.bn, 64), cdiv(st.bn, 64), st.nb_r), (128, 1, 1),
                [c_ptr(g_ptr), c_ptr(st.R_stat.ptr), c_i32(st.M), c_i32(st.N), c_i32(st.bn), c_f32(sb)],
                self.stream,
            )

    def step(self, *, sync: bool = True) -> None:
        self.step_count += 1
        t = self.step_count
        bc1 = 1.0 - (self.beta1 ** t) if self.beta1 > 0.0 else 1.0
        bc2 = 1.0 - (self.beta2 ** t)
        refresh_q = (t == 1) or (t % self.precond_freq == 0)

        fn_1d = self._fn(ADAMW_CU, "mt_laprop_adamw_step")
        fn_gl = self._fn(SOAP_GRAM_QR_CU, "mt_soap_gram_left_ema_hmma")
        fn_gr = self._fn(SOAP_GRAM_QR_CU, "mt_soap_gram_right_ema_hmma")
        fn_rl_t = self._fn(SOAP_ROT_STEP_CU, "mt_soap_rot_left_t_hmma")
        fn_rl_n = self._fn(SOAP_ROT_STEP_CU, "mt_soap_rot_left_n_hmma")
        fn_rr_n = self._fn(SOAP_ROT_STEP_CU, "mt_soap_rot_right_n_hmma")
        fn_rr_t = self._fn(SOAP_ROT_STEP_CU, "mt_soap_rot_right_t_hmma")
        fn_bl4 = self._fn(SOAP_ROT_STEP_CU, "mt_q_soap_bl4_laprop_step")
        fns_eco: dict[int, ctypes.c_void_p] = {}
        fns_diag: dict[int, ctypes.c_void_p] = {}

        # On refresh steps, run all Gram EMAs first, then refresh every contiguous pool in bulk (100% SM saturation!).
        if refresh_q and self._stat_pools:
            for p in self.params:
                g = p.grad
                if g is None:
                    continue
                st = self._state[id(p)]
                if st.use_soap and (st.use_left or st.use_right):
                    self._launch_gram_ema(st, g.ptr, fn_gl, fn_gr)
            for B, stat_pool in self._stat_pools.items():
                q_pool = self._q_pools[B]
                n_qr = 2 if self._pool_is_identity[B] else 1
                self._refresh_eigenbasis_gpu(stat_pool.ptr, q_pool.ptr, stat_pool.shape[0], B, n_qr)
                self._pool_is_identity[B] = False

        for p in self.params:
            g = p.grad
            if g is None:
                continue
            st = self._state[id(p)]
            rng_seed = (self.base_seed ^ (t * 0x9E3779B1) ^ (st.idx * 0x85EBCA6B)) & 0xFFFFFFFF

            if not st.use_soap:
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
                        c_f32(self.eco_alpha), c_i32(m_mode_1d), _c_u32(rng_seed),
                    ],
                    self.stream,
                )
                continue

            assert st.v_data is not None and st.v_scale is not None
            n_blks = cdiv(p.numel, 16)
            eff_eco = _effective_eco_alpha(self.eco_alpha, self.use_sr, st.master_mode)

            # Fused single-pass diagonal BL4-ECO for lookup/embedding tables (0 workspace, 0 rotations!)
            if not (st.use_left or st.use_right):
                fn_diag = fns_diag.get(st.master_mode)
                if fn_diag is None:
                    fn_diag = self._fn(SOAP_ROT_STEP_CU, f"mt_q_soap_diag_bl4_eco_step_{_MASTER_SUFFIX[st.master_mode]}")
                    fns_diag[st.master_mode] = fn_diag
                self.drv.launch(
                    fn_diag, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                    [
                        c_ptr(p.ptr), c_ptr(g.ptr),
                        c_ptr(st.v_data.ptr), c_ptr(st.v_scale.ptr),
                        c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                        c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                        c_ptr(st.q_data.ptr if st.q_data is not None else 0),
                        c_ptr(st.q_scale.ptr if st.q_scale is not None else 0),
                        c_i64(p.numel), c_f32(self.lr), c_f32(self.beta1), c_f32(self.beta2),
                        c_f32(self.eps), c_f32(self.wd), c_f32(bc1), c_f32(bc2), c_f32(eff_eco),
                        c_f32(st.tensor_scale), c_f32(st.inv_tensor_scale),
                        c_i32(self.mom_mode), c_i32(1 if self.use_sr else 0),
                        c_i32(1 if self.use_hyst else 0), c_i32(1 if self.use_nesterov else 0),
                        c_i32(1 if self.use_cautious else 0), _c_u32(rng_seed),
                    ],
                    self.stream,
                )
                continue

            assert self._ws_a is not None and self._ws_b is not None
            M, N, bm, bn = st.M, st.N, st.bm, st.bn

            # 1. On normal steps, run Gram EMA immediately before Rotation #1 to keep G warm in L2!
            if not refresh_q:
                self._launch_gram_ema(st, g.ptr, fn_gl, fn_gr)

            # 3. Rotation #1 into Kronecker Eigenbasis on 2-Stage Coalesced Tensor Cores: G_rot = Q_L^T @ G @ Q_R
            cur_ptr = g.ptr
            if st.use_left:
                assert st.Q_L is not None
                self.drv.launch(
                    fn_rl_t, (cdiv(N, 128), cdiv(bm, 64), st.nb_l), (256, 1, 1),
                    [c_ptr(st.Q_L.ptr), c_ptr(cur_ptr), c_ptr(self._ws_a.ptr), c_i32(bm), c_i32(N)],
                    self.stream,
                )
                cur_ptr = self._ws_a.ptr
            if st.use_right:
                assert st.Q_R is not None
                dst_ptr = self._ws_b.ptr if cur_ptr == self._ws_a.ptr else self._ws_a.ptr
                self.drv.launch(
                    fn_rr_n, (cdiv(bn, 64), cdiv(M, 128), st.nb_r), (256, 1, 1),
                    [c_ptr(cur_ptr), c_ptr(st.Q_R.ptr), c_ptr(dst_ptr), c_i32(M), c_i32(N), c_i32(bn)],
                    self.stream,
                )
                cur_ptr = dst_ptr

            # 4. Single-Pass 256-bit Eigenbasis BL4-SR Variance Update + LaProp Normalization (0.5625 B/p V'!)
            norm_ptr = self._ws_a.ptr if cur_ptr == self._ws_b.ptr else self._ws_b.ptr
            self.drv.launch(
                fn_bl4, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(cur_ptr), c_ptr(st.v_data.ptr), c_ptr(st.v_scale.ptr), c_ptr(norm_ptr),
                    c_i64(p.numel), c_f32(self.beta2), c_f32(self.eps), c_f32(bc2),
                    _c_u32(rng_seed ^ 0x55555555),
                ],
                self.stream,
            )
            cur_ptr = norm_ptr

            # 5. Rotation #2 back to Weight Space on 2-Stage Coalesced Tensor Cores: G_precond = Q_L @ G_norm @ Q_R^T
            if st.use_left:
                assert st.Q_L is not None
                dst_ptr = self._ws_a.ptr if cur_ptr == self._ws_b.ptr else self._ws_b.ptr
                self.drv.launch(
                    fn_rl_n, (cdiv(N, 128), cdiv(bm, 64), st.nb_l), (256, 1, 1),
                    [c_ptr(st.Q_L.ptr), c_ptr(cur_ptr), c_ptr(dst_ptr), c_i32(bm), c_i32(N)],
                    self.stream,
                )
                cur_ptr = dst_ptr
            if st.use_right:
                assert st.Q_R is not None
                dst_ptr = self._ws_a.ptr if cur_ptr == self._ws_b.ptr else self._ws_b.ptr
                self.drv.launch(
                    fn_rr_t, (cdiv(bn, 64), cdiv(M, 128), st.nb_r), (256, 1, 1),
                    [c_ptr(cur_ptr), c_ptr(st.Q_R.ptr), c_ptr(dst_ptr), c_i32(M), c_i32(N), c_i32(bn)],
                    self.stream,
                )
                cur_ptr = dst_ptr

            # 6. Single-Pass 256-bit Weight-Space LaProp Momentum (MXFP8/6/4) + ECO Quantized Master Step!
            fn_eco = fns_eco.get(st.master_mode)
            if fn_eco is None:
                fn_eco = self._fn(SOAP_ROT_STEP_CU, f"mt_laprop_soap_eco_step_{_MASTER_SUFFIX[st.master_mode]}")
                fns_eco[st.master_mode] = fn_eco
            self.drv.launch(
                fn_eco, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(p.ptr), c_ptr(cur_ptr),
                    c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                    c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                    c_ptr(st.q_data.ptr if st.q_data is not None else 0),
                    c_ptr(st.q_scale.ptr if st.q_scale is not None else 0),
                    c_i64(p.numel), c_f32(self.lr), c_f32(self.beta1), c_f32(self.wd),
                    c_f32(bc1), c_f32(eff_eco),
                    c_f32(st.tensor_scale), c_f32(st.inv_tensor_scale),
                    c_i32(self.mom_mode), c_i32(1 if self.use_sr else 0),
                    c_i32(1 if self.use_hyst else 0), c_i32(1 if self.use_nesterov else 0),
                    c_i32(1 if self.use_cautious else 0), _c_u32(rng_seed),
                ],
                self.stream,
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
        self._pool_is_identity.clear()
        for w in (self._ws_a, self._ws_b, self._ws_z, self._ws_q):
            if w is not None:
                w.free()
        self._ws_a = self._ws_b = self._ws_z = self._ws_q = None
        super().close()
