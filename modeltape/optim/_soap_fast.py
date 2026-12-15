"""128x128 symmetric Gram EMA & Row-Slab L2-Tiled Kronecker rotation launchers for QSOAP."""

from __future__ import annotations

import ctypes
import math
from typing import Any

from modeltape.ops._ctx import cdiv
from modeltape.optim._soap_batch import SoapShapeBatch
from modeltape.optim.q_adafactor import _c_u32
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr

SOAP_GRAM_128_CU = "optim/q_soap_gram_128.cu"
# Keep ws_a + ws_b <= 16 MB inside GB10's 24 MB L2 (leaving 8 MB for Q_L, Q_R, G, W, v, m, q).
_L2_SLAB_WS_BUDGET_ELEMS = 4 * 1024 * 1024  # 8 MB BF16 per workspace buffer (16 MB total for ws_a + ws_b)


def launch_batch_gram_ema_fast(
    opt: Any,
    batch: SoapShapeBatch,
    p_off: int,
    count: int,
    gram_beta: float,
    fn_gl_64: ctypes.c_void_p,
    fn_gr_64: ctypes.c_void_p,
) -> None:
    """Launch 128x128 symmetric upper-triangle Gram EMA when B % 128 == 0, else 64x64 fallback."""
    drv = opt.drv
    stream = opt.stream
    if batch.use_left and batch.d_l_ptrs is not None:
        if batch.bm >= 128 and (batch.bm % 128) == 0:
            fn_gl = opt._fn(SOAP_GRAM_128_CU, "mt_soap_gram_left_ema_128_hmma")
            nt_l = batch.bm // 128
            n_tri_l = (nt_l * (nt_l + 1)) // 2
            blk_l = (256, 1, 1)
        else:
            fn_gl = fn_gl_64
            nt_l = cdiv(batch.bm, 64)
            n_tri_l = (nt_l * (nt_l + 1)) // 2
            blk_l = (128, 1, 1)
        step_p = max(1, 65535 // max(1, batch.nb_l))
        for s in range(0, count, step_p):
            c = min(step_p, count - s)
            off_b = (p_off + s) * 8
            drv.launch(
                fn_gl, (n_tri_l, 1, c * batch.nb_l), blk_l,
                [
                    c_ptr(batch.d_g_ptrs.ptr + off_b), c_ptr(batch.d_l_ptrs.ptr + off_b),
                    c_i32(batch.M), c_i32(batch.N), c_i32(batch.bm), c_i32(batch.nb_l),
                    c_f32(gram_beta),
                ],
                stream,
            )

    if batch.use_right and batch.d_r_ptrs is not None:
        if batch.bn >= 128 and (batch.bn % 128) == 0:
            fn_gr = opt._fn(SOAP_GRAM_128_CU, "mt_soap_gram_right_ema_128_hmma")
            nt_r = batch.bn // 128
            n_tri_r = (nt_r * (nt_r + 1)) // 2
            blk_r = (256, 1, 1)
        else:
            fn_gr = fn_gr_64
            nt_r = cdiv(batch.bn, 64)
            n_tri_r = (nt_r * (nt_r + 1)) // 2
            blk_r = (128, 1, 1)
        step_p = max(1, 65535 // max(1, batch.nb_r))
        for s in range(0, count, step_p):
            c = min(step_p, count - s)
            off_b = (p_off + s) * 8
            drv.launch(
                fn_gr, (n_tri_r, 1, c * batch.nb_r), blk_r,
                [
                    c_ptr(batch.d_g_ptrs.ptr + off_b), c_ptr(batch.d_r_ptrs.ptr + off_b),
                    c_i32(batch.M), c_i32(batch.N), c_i32(batch.bn), c_i32(batch.nb_r),
                    c_f32(gram_beta),
                ],
                stream,
            )


def _launch_slab_kernels(
    opt: Any,
    batch: SoapShapeBatch,
    t: int,
    bc1: float,
    bc2: float,
    eff_eco: float,
    o8: int,
    o4: int,
    c: int,
    m_cur: int,
    nb_cur: int,
    b_off: int,
    row_off: int,
    fn_rl_t: ctypes.c_void_p,
    fn_rl_n: ctypes.c_void_p,
    fn_rr_bl4: ctypes.c_void_p,
    fn_rr_eco: ctypes.c_void_p,
) -> None:
    """Run RotL1 -> RotR1+BL4 -> RotL2 -> RotR2+ECO on one L2-resident row slab."""
    drv = opt.drv
    st_s = opt.stream
    ws_a_ptr = opt._ws_a.ptr
    ws_b_ptr = opt._ws_b.ptr
    N, bm, bn, nb_r = batch.N, batch.bm, batch.bn, batch.nb_r
    n_rt = cdiv(m_cur, 128)

    if batch.use_left:
        assert batch.d_ql_ptrs is not None and batch.d_qr_ptrs is not None
        drv.launch(
            fn_rl_t, (cdiv(N, 128), cdiv(bm, 64), c * nb_cur), (256, 1, 1),
            [
                c_ptr(batch.d_ql_ptrs.ptr + o8), c_ptr(batch.d_g_ptrs.ptr + o8),
                c_ptr(ws_a_ptr), c_i32(m_cur), c_i32(N), c_i32(bm), c_i32(nb_cur), c_i32(b_off),
            ],
            st_s,
        )
        drv.launch(
            fn_rr_bl4, (cdiv(bn, 64), nb_r, c * n_rt), (256, 1, 1),
            [
                c_ptr(0), c_ptr(ws_a_ptr), c_ptr(batch.d_qr_ptrs.ptr + o8),
                c_ptr(batch.d_vd_ptrs.ptr + o8), c_ptr(batch.d_vs_ptrs.ptr + o8),
                c_ptr(batch.d_idx.ptr + o4), c_ptr(ws_b_ptr),
                c_i32(m_cur), c_i32(N), c_i32(bn), c_i32(nb_r),
                c_f32(opt.beta2), c_f32(opt.eps), c_f32(bc2),
                _c_u32(opt.base_seed), _c_u32(t), c_i32(row_off),
            ],
            st_s,
        )
        drv.launch(
            fn_rl_n, (cdiv(N, 128), cdiv(bm, 64), c * nb_cur), (256, 1, 1),
            [
                c_ptr(batch.d_ql_ptrs.ptr + o8), c_ptr(ws_b_ptr),
                c_ptr(ws_a_ptr), c_i32(m_cur), c_i32(N), c_i32(bm), c_i32(nb_cur), c_i32(b_off),
            ],
            st_s,
        )
    else:
        assert batch.d_qr_ptrs is not None
        drv.launch(
            fn_rr_bl4, (cdiv(bn, 64), nb_r, c * n_rt), (256, 1, 1),
            [
                c_ptr(batch.d_g_ptrs.ptr + o8), c_ptr(0), c_ptr(batch.d_qr_ptrs.ptr + o8),
                c_ptr(batch.d_vd_ptrs.ptr + o8), c_ptr(batch.d_vs_ptrs.ptr + o8),
                c_ptr(batch.d_idx.ptr + o4), c_ptr(ws_a_ptr),
                c_i32(m_cur), c_i32(N), c_i32(bn), c_i32(nb_r),
                c_f32(opt.beta2), c_f32(opt.eps), c_f32(bc2),
                _c_u32(opt.base_seed), _c_u32(t), c_i32(row_off),
            ],
            st_s,
        )

    drv.launch(
        fn_rr_eco, (cdiv(bn, 64), nb_r, c * n_rt), (256, 1, 1),
        [
            c_ptr(ws_a_ptr), c_ptr(batch.d_qr_ptrs.ptr + o8),
            c_ptr(batch.d_w_ptrs.ptr + o8),
            c_ptr(batch.d_md_ptrs.ptr + o8), c_ptr(batch.d_ms_ptrs.ptr + o8),
            c_ptr(batch.d_qd_ptrs.ptr + o8), c_ptr(batch.d_qs_ptrs.ptr + o8),
            c_ptr(batch.d_ts.ptr + o4), c_ptr(batch.d_inv_ts.ptr + o4),
            c_ptr(batch.d_idx.ptr + o4),
            c_i32(m_cur), c_i32(N), c_i32(bn), c_i32(nb_r),
            c_f32(opt.lr), c_f32(opt.beta1), c_f32(opt.wd), c_f32(bc1), c_f32(eff_eco),
            c_i32(opt.mom_mode), c_i32(1 if opt.use_sr else 0),
            c_i32(1 if opt.use_hyst else 0), c_i32(1 if opt.use_nesterov else 0),
            c_i32(1 if opt.use_cautious else 0), _c_u32(opt.base_seed), _c_u32(t), c_i32(row_off),
        ],
        st_s,
    )


def launch_batch_l2_slab_step(
    opt: Any,
    batch: SoapShapeBatch,
    t: int,
    bc1: float,
    bc2: float,
    eff_eco: float,
    fn_rl_t: ctypes.c_void_p,
    fn_rl_n: ctypes.c_void_p,
    fn_rr_bl4: ctypes.c_void_p,
    fn_rr_eco: ctypes.c_void_p,
) -> None:
    """Execute Row-Slab L2-Tiled Kronecker rotations + BL4 + ECO keeping ws_a + ws_b resident in L2."""
    M, N, bm, nb_l = batch.M, batch.N, batch.bm, batch.nb_l
    P = len(batch.params)
    numel = M * N
    base_budget = int(getattr(opt, "_l2_slab_budget", _L2_SLAB_WS_BUDGET_ELEMS))
    # Right-only uses only ws_a (no ws_b), so it gets 2x the single-buffer element budget.
    budget = base_budget if batch.use_left else (base_budget * 2)

    if numel <= budget:
        max_z = max(1, nb_l, batch.nb_r, cdiv(M, 128))
        ck = max(1, min(P, batch.chunk_k, budget // max(1, numel), 65535 // max_z))
        for p_off in range(0, P, ck):
            c = min(ck, P - p_off)
            _launch_slab_kernels(
                opt, batch, t, bc1, bc2, eff_eco,
                p_off * 8, p_off * 4, c, M, nb_l, 0, 0,
                fn_rl_t, fn_rl_n, fn_rr_bl4, fn_rr_eco,
            )
        return

    # Matrix exceeds L2 slab budget: process 1 param at a time in row slabs with m_slab % 128 == 0
    # so cautious warp reductions & BL4/ECO RNG hashes are 100% bit-for-bit identical to full-matrix mode.
    if batch.use_left:
        step_nb = 128 // math.gcd(128, bm)
        raw_nb = max(step_nb, budget // max(1, bm * N))
        nb_slab = min(nb_l, max(step_nb, (raw_nb // step_nb) * step_nb))
        for p_off in range(P):
            o8, o4 = p_off * 8, p_off * 4
            for b0 in range(0, nb_l, nb_slab):
                nb_cur = min(nb_slab, nb_l - b0)
                _launch_slab_kernels(
                    opt, batch, t, bc1, bc2, eff_eco,
                    o8, o4, 1, nb_cur * bm, nb_cur, b0, b0 * bm,
                    fn_rl_t, fn_rl_n, fn_rr_bl4, fn_rr_eco,
                )
    else:
        raw_m = max(128, budget // max(1, N))
        m_slab = min(M, max(128, (raw_m // 128) * 128))
        for p_off in range(P):
            o8, o4 = p_off * 8, p_off * 4
            for r0 in range(0, M, m_slab):
                m_cur = min(m_slab, M - r0)
                _launch_slab_kernels(
                    opt, batch, t, bc1, bc2, eff_eco,
                    o8, o4, 1, m_cur, 0, 0, r0,
                    fn_rl_t, fn_rl_n, fn_rr_bl4, fn_rr_eco,
                )
