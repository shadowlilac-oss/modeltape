"""QSOAP preconditioner planning, pooled state allocation, Gram EMA, and Power-QR eigenbasis refresh."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from typing import Any

from modeltape.ops._ctx import cdiv
from modeltape.optim._soap_fast import launch_batch_gram_ema_fast
from modeltape.optim.q_adafactor import (
    _alloc_mom_buffers,
    _measure_hyperball_radius,
    _resolve_or_init_master,
    _should_use_hyperball,
)
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_ptr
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


def init_soap_pools_and_states(
    opt: Any,
    plan: list[tuple[int, GpuTensor, bool, bool, int, int, int, int, int, int, bool, bool]],
    pool_counts: dict[int, int],
    max_rot_numel: int,
    fn_eye: ctypes.c_void_p,
    fn_amax: ctypes.c_void_p,
    fn_qinit: ctypes.c_void_p,
    fn_frob_sq: ctypes.c_void_p | None,
) -> tuple[int, int, bool]:
    """Allocate contiguous Kronecker (stat, Q) pools and per-parameter _SoapState views."""
    amax_buf = GpuTensor.alloc((1,), "i32", zero=True)

    # Allocate one contiguous (stat, Q) pool per distinct block size B so QR refresh saturates all SMs!
    pool_cursors: dict[int, int] = {}
    max_qr_elems = 0
    for B, total_nb in sorted(pool_counts.items()):
        stat_pool = GpuTensor.alloc((total_nb, B, B), "bf16", zero=True)
        q_pool = GpuTensor.alloc((total_nb, B, B), "bf16", zero=False)
        tot_elems = total_nb * B * B
        opt.drv.launch(
            fn_eye,
            (cdiv(tot_elems, 256), 1, 1),
            (256, 1, 1),
            [c_ptr(q_pool.ptr), c_i32(total_nb), c_i32(B)],
            opt.stream,
        )
        opt._stat_pools[B] = stat_pool
        opt._q_pools[B] = q_pool
        opt._pool_param_ids[B] = set()
        pool_cursors[B] = 0
        chunk = min(total_nb, _qr_chunk_blocks(B))
        max_qr_elems = max(max_qr_elems, chunk * B * B)

    # Pass 2: create per-param states with zero-copy views into the contiguous pools.
    has_any_hb = False
    for idx, p, use_2d_bl4, is_lookup, M, N, bm, bn, nb_l, nb_r, use_left, use_right in plan:
        m_mode_p = opt.mom_mode if (use_2d_bl4 or opt.mom_mode != 0) else 1
        m_data, m_scale = _alloc_mom_buffers(p.numel, m_mode_p)

        if use_2d_bl4:
            hb_radius = 0.0
            if fn_frob_sq is not None and _should_use_hyperball(p, opt.hyperball, is_2d=True, is_lookup=is_lookup):
                hb_radius = _measure_hyperball_radius(p, opt.drv, opt.stream, fn_frob_sq, amax_buf)
                if hb_radius > 0.0:
                    has_any_hb = True
                    max_rot_numel = max(max_rot_numel, p.numel)
            p_mode, q_data, q_scale, tensor_scale, inv_tensor_scale, adopted = _resolve_or_init_master(
                p, opt.master_mode, opt.drv, opt.stream, fn_amax, fn_qinit, amax_buf
            )
            n_blks = cdiv(p.numel, 16)
            v_data = GpuTensor.alloc((n_blks * 8,), "u8", zero=True)
            v_scale = GpuTensor.alloc((n_blks,), "u8", zero=True)

            L_stat = Q_L = R_stat = Q_R = None
            if use_left:
                cur = pool_cursors[bm]
                byte_off = cur * bm * bm * 2
                L_stat = GpuTensor(
                    ptr=opt._stat_pools[bm].ptr + byte_off, shape=(nb_l, bm, bm), dtype="bf16", owns_memory=False
                )
                Q_L = GpuTensor(
                    ptr=opt._q_pools[bm].ptr + byte_off, shape=(nb_l, bm, bm), dtype="bf16", owns_memory=False
                )
                pool_cursors[bm] = cur + nb_l
                opt._pool_param_ids[bm].add(id(p))
            if use_right:
                cur = pool_cursors[bn]
                byte_off = cur * bn * bn * 2
                R_stat = GpuTensor(
                    ptr=opt._stat_pools[bn].ptr + byte_off, shape=(nb_r, bn, bn), dtype="bf16", owns_memory=False
                )
                Q_R = GpuTensor(
                    ptr=opt._q_pools[bn].ptr + byte_off, shape=(nb_r, bn, bn), dtype="bf16", owns_memory=False
                )
                pool_cursors[bn] = cur + nb_r
                opt._pool_param_ids[bn].add(id(p))

            opt._state[id(p)] = _SoapState(
                idx=idx,
                use_soap=True,
                master_mode=p_mode,
                adopted_master=adopted,
                M=M,
                N=N,
                bm=bm,
                bn=bn,
                nb_l=nb_l,
                nb_r=nb_r,
                use_left=use_left,
                use_right=use_right,
                is_identity=True,
                tensor_scale=tensor_scale,
                inv_tensor_scale=inv_tensor_scale,
                hb_radius=hb_radius,
                m_data=m_data,
                m_scale=m_scale,
                v_data=v_data,
                v_scale=v_scale,
                q_data=q_data,
                q_scale=q_scale,
                L_stat=L_stat,
                R_stat=R_stat,
                Q_L=Q_L,
                Q_R=Q_R,
            )
        else:
            opt._state[id(p)] = _SoapState(
                idx=idx,
                use_soap=False,
                M=M,
                N=N,
                m_data=m_data,
                m_scale=m_scale,
                v_full=GpuTensor.alloc((p.numel,), "f32", zero=True),
            )

    opt.drv.stream_sync(opt.stream)
    amax_buf.free()
    return max_rot_numel, max_qr_elems, has_any_hb


def refresh_eigenbasis_gpu(
    opt: Any, stat_ptr: int, q_ptr: int, nb: int, B: int, n_iters: int
) -> None:
    """100% On-GPU Pooled Batched Tensor Core Power-QR + Bitonic Rayleigh Sort + Coalesced Transpose (0 sync!)."""
    assert opt._ws_z is not None and opt._ws_q is not None
    fn_lq = opt._fn(SOAP_GRAM_QR_CU, "mt_soap_bmm_lq_hmma")
    fn_qr = opt._fn(SOAP_GRAM_QR_CU, "mt_soap_batched_qr_rayleigh")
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
            opt.drv.launch(
                fn_lq,
                grid_hmma,
                (128, 1, 1),
                [c_ptr(s_p), c_ptr(q_p), c_ptr(opt._ws_z.ptr), c_i32(B), c_f32(1e-5)],
                opt.stream,
            )
            opt.drv.launch(
                fn_qr,
                (cur_nb, 1, 1),
                (256, 1, 1),
                [c_ptr(opt._ws_z.ptr), c_ptr(q_p), c_ptr(opt._ws_q.ptr), c_i32(B)],
                opt.stream,
            )
            opt.drv.memcpy_d2d_async(q_p, opt._ws_q.ptr, q_nbytes, opt.stream)


def launch_gram_ema(
    opt: Any,
    st: _SoapState,
    g_ptr: int,
    fn_gl: ctypes.c_void_p,
    fn_gr: ctypes.c_void_p,
    gram_beta: float,
) -> None:
    if st.use_left:
        assert st.L_stat is not None
        opt.drv.launch(
            fn_gl,
            (cdiv(st.bm, 64), cdiv(st.bm, 64), st.nb_l),
            (128, 1, 1),
            [c_ptr(g_ptr), c_ptr(st.L_stat.ptr), c_i32(st.M), c_i32(st.N), c_i32(st.bm), c_f32(gram_beta)],
            opt.stream,
        )
    if st.use_right:
        assert st.R_stat is not None
        opt.drv.launch(
            fn_gr,
            (cdiv(st.bn, 64), cdiv(st.bn, 64), st.nb_r),
            (128, 1, 1),
            [c_ptr(g_ptr), c_ptr(st.R_stat.ptr), c_i32(st.M), c_i32(st.N), c_i32(st.bn), c_f32(gram_beta)],
            opt.stream,
        )


def refresh_active_preconditioners(
    opt: Any,
    active_ids: set[int],
    batch_plan: list[tuple[Any, list[GpuTensor], bool]],
    gram_beta: float,
    fns: dict[str, object],
    fn_gl_b: Any,
    fn_gr_b: Any,
) -> None:
    """Run Gram EMAs and pooled Power-QR eigenbasis refresh strictly for active pools/params."""
    for batch, active_ps, ready in batch_plan:
        if not active_ps:
            continue
        if ready:
            launch_batch_gram_ema_fast(opt, batch, 0, len(batch.params), gram_beta, fn_gl_b, fn_gr_b)
        else:
            for p in active_ps:
                if p.grad is not None:
                    opt._launch_gram_ema(opt._state[id(p)], p.grad.ptr, fns["gl"], fns["gr"], gram_beta)
    for p in opt.params:
        if id(p) in opt._batched_param_ids or p.grad is None:
            continue
        st = opt._state[id(p)]
        if st.use_soap and (st.use_left or st.use_right):
            opt._launch_gram_ema(st, p.grad.ptr, fns["gl"], fns["gr"], gram_beta)
    refreshed_states: list[_SoapState] = []
    for B, stat_pool in opt._stat_pools.items():
        pool_pids = opt._pool_param_ids[B]
        if active_ids.isdisjoint(pool_pids):
            continue
        q_pool = opt._q_pools[B]
        if pool_pids.issubset(active_ids):
            n_qr = 2 if any(opt._state[pid].is_identity for pid in pool_pids) else 1
            opt._refresh_eigenbasis_gpu(stat_pool.ptr, q_pool.ptr, stat_pool.shape[0], B, n_qr)
            for pid in pool_pids:
                refreshed_states.append(opt._state[pid])
        else:
            for p in opt.params:
                if p.grad is None:
                    continue
                st = opt._state[id(p)]
                if not st.use_soap:
                    continue
                n_qr = 2 if st.is_identity else 1
                if st.use_left and st.bm == B and st.L_stat is not None and st.Q_L is not None:
                    opt._refresh_eigenbasis_gpu(st.L_stat.ptr, st.Q_L.ptr, st.nb_l, B, n_qr)
                    refreshed_states.append(st)
                if st.use_right and st.bn == B and st.R_stat is not None and st.Q_R is not None:
                    opt._refresh_eigenbasis_gpu(st.R_stat.ptr, st.Q_R.ptr, st.nb_r, B, n_qr)
                    refreshed_states.append(st)
    for st in refreshed_states:
        st.is_identity = False
