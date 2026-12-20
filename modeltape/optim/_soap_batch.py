"""Same-shape parameter batching & fused Kronecker/Gram launchers for QSOAP."""

from __future__ import annotations

import ctypes
import struct
from dataclasses import dataclass, field
from typing import Any

from modeltape.ops._ctx import cdiv
from modeltape.optim.q_adafactor import HYPERBALL_CU, _MASTER_SUFFIX, _c_u32
from modeltape.runtime.cuda_driver import CudaDriver, c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor

SOAP_FUSED_BATCH_CU = "optim/q_soap_fused_batch.cu"
_L2_CHUNK_ELEMS = 8 * 1024 * 1024  # 16 MB BF16 keeps rotation intermediates hot inside GB10's 24 MB L2


def _alloc_upload_bytes(drv: CudaDriver, raw: bytes, dtype: str = "u8") -> GpuTensor:
    elem_b = 4 if dtype in ("f32", "i32") else 1
    t = GpuTensor.alloc((max(1, len(raw) // elem_b),), dtype, zero=False)
    drv.memcpy_h2d(t.ptr, raw)
    return t


@dataclass
class SoapShapeBatch:
    """Contiguous GPU pointer tables for a group of rotated SOAP params with identical geometry & master mode."""

    M: int
    N: int
    bm: int
    bn: int
    nb_l: int
    nb_r: int
    use_left: bool
    use_right: bool
    master_mode: int
    use_hyperball: bool
    params: list[GpuTensor]
    states: list[Any]
    chunk_k: int
    d_w_ptrs: GpuTensor
    d_g_ptrs: GpuTensor
    d_l_ptrs: GpuTensor | None
    d_r_ptrs: GpuTensor | None
    d_ql_ptrs: GpuTensor | None
    d_qr_ptrs: GpuTensor | None
    d_vd_ptrs: GpuTensor
    d_vs_ptrs: GpuTensor
    d_md_ptrs: GpuTensor
    d_ms_ptrs: GpuTensor
    d_qd_ptrs: GpuTensor
    d_qs_ptrs: GpuTensor
    d_ts: GpuTensor
    d_inv_ts: GpuTensor
    d_idx: GpuTensor
    d_hb_radius: GpuTensor | None = None
    d_hb_stats: GpuTensor | None = None
    last_g_ptrs: tuple[int, ...] = field(default_factory=tuple)

    def sync_grad_ptrs(self, drv: CudaDriver) -> bool:
        """Lazily update GPU grad pointer table (0 H2D copies when arena pointers are static)."""
        g_ptrs: list[int] = []
        for p in self.params:
            g = p.grad
            if g is None:
                return False
            g_ptrs.append(g.ptr)
        tup = tuple(g_ptrs)
        if tup != self.last_g_ptrs:
            drv.memcpy_h2d(self.d_g_ptrs.ptr, struct.pack(f"<{len(g_ptrs)}Q", *g_ptrs))
            self.last_g_ptrs = tup
        return True

    def sync_state_tables(self, drv: CudaDriver) -> None:
        """Re-upload GPU pointer and scalar tables after checkpoint restore."""
        P = len(self.params)
        sts = self.states
        drv.memcpy_h2d(self.d_w_ptrs.ptr, struct.pack(f"<{P}Q", *(p.ptr for p in self.params)))
        drv.memcpy_h2d(self.d_vd_ptrs.ptr, struct.pack(f"<{P}Q", *(s.v_data.ptr for s in sts)))
        drv.memcpy_h2d(self.d_vs_ptrs.ptr, struct.pack(f"<{P}Q", *(s.v_scale.ptr for s in sts)))
        drv.memcpy_h2d(self.d_md_ptrs.ptr, struct.pack(f"<{P}Q", *(s.m_data.ptr if s.m_data is not None else 0 for s in sts)))
        drv.memcpy_h2d(self.d_ms_ptrs.ptr, struct.pack(f"<{P}Q", *(s.m_scale.ptr if s.m_scale is not None else 0 for s in sts)))
        drv.memcpy_h2d(self.d_qd_ptrs.ptr, struct.pack(f"<{P}Q", *(s.q_data.ptr if s.q_data is not None else 0 for s in sts)))
        drv.memcpy_h2d(self.d_qs_ptrs.ptr, struct.pack(f"<{P}Q", *(s.q_scale.ptr if s.q_scale is not None else 0 for s in sts)))
        drv.memcpy_h2d(self.d_ts.ptr, struct.pack(f"<{P}f", *(s.tensor_scale for s in sts)))
        drv.memcpy_h2d(self.d_inv_ts.ptr, struct.pack(f"<{P}f", *(s.inv_tensor_scale for s in sts)))
        if self.d_hb_radius is not None:
            drv.memcpy_h2d(self.d_hb_radius.ptr, struct.pack(f"<{P}f", *(s.hb_radius for s in sts)))

    def free(self) -> None:
        for t in (
            self.d_w_ptrs, self.d_g_ptrs, self.d_l_ptrs, self.d_r_ptrs,
            self.d_ql_ptrs, self.d_qr_ptrs, self.d_vd_ptrs, self.d_vs_ptrs,
            self.d_md_ptrs, self.d_ms_ptrs, self.d_qd_ptrs, self.d_qs_ptrs,
            self.d_ts, self.d_inv_ts, self.d_idx, self.d_hb_radius, self.d_hb_stats,
        ):
            if t is not None:
                t.free()


def build_soap_shape_batches(
    params: list[GpuTensor],
    states: dict[int, Any],
    drv: CudaDriver,
) -> tuple[list[SoapShapeBatch], set[int], int]:
    """Group all right-rotated (two-sided or right-only) SOAP params by exact shape/master/hyperball signature."""
    groups: dict[tuple[int, int, int, int, bool, bool, int, bool], list[tuple[GpuTensor, Any]]] = {}
    for p in params:
        st = states[id(p)]
        if st.use_soap and st.use_right and (st.N % 16 == 0) and (st.bn % 16 == 0):
            key = (st.M, st.N, st.bm, st.bn, st.use_left, st.use_right, st.master_mode, st.hb_radius > 0.0)
            groups.setdefault(key, []).append((p, st))

    batches: list[SoapShapeBatch] = []
    batched_ids: set[int] = set()
    needed_ws_elems = 0

    for (M, N, bm, bn, use_left, use_right, master_mode, use_hb), items in groups.items():
        ps = [it[0] for it in items]
        sts = [it[1] for it in items]
        P = len(ps)
        numel = M * N
        nb_l = sts[0].nb_l
        nb_r = sts[0].nb_r
        max_z = max(1, nb_l, nb_r, cdiv(M, 128))
        ck = max(1, min(P, _L2_CHUNK_ELEMS // max(1, numel), 65535 // max_z))
        needed_ws_elems = max(needed_ws_elems, ck * numel)

        pack_u64 = lambda arr: _alloc_upload_bytes(drv, struct.pack(f"<{P}Q", *arr), "u8")
        d_w = pack_u64([p.ptr for p in ps])
        d_g = GpuTensor.alloc((P * 8,), "u8", zero=True)
        d_l = pack_u64([s.L_stat.ptr for s in sts]) if use_left else None
        d_r = pack_u64([s.R_stat.ptr for s in sts]) if use_right else None
        d_ql = pack_u64([s.Q_L.ptr for s in sts]) if use_left else None
        d_qr = pack_u64([s.Q_R.ptr for s in sts]) if use_right else None
        d_vd = pack_u64([s.v_data.ptr for s in sts])
        d_vs = pack_u64([s.v_scale.ptr for s in sts])
        d_md = pack_u64([s.m_data.ptr if s.m_data is not None else 0 for s in sts])
        d_ms = pack_u64([s.m_scale.ptr if s.m_scale is not None else 0 for s in sts])
        d_qd = pack_u64([s.q_data.ptr if s.q_data is not None else 0 for s in sts])
        d_qs = pack_u64([s.q_scale.ptr if s.q_scale is not None else 0 for s in sts])
        d_ts = _alloc_upload_bytes(drv, struct.pack(f"<{P}f", *(s.tensor_scale for s in sts)), "f32")
        d_inv_ts = _alloc_upload_bytes(drv, struct.pack(f"<{P}f", *(s.inv_tensor_scale for s in sts)), "f32")
        d_idx = _alloc_upload_bytes(drv, struct.pack(f"<{P}i", *(s.idx for s in sts)), "i32")
        d_hb_r = _alloc_upload_bytes(drv, struct.pack(f"<{P}f", *(s.hb_radius for s in sts)), "f32") if use_hb else None
        d_hb_s = GpuTensor.alloc((ck * 3,), "f32", zero=True) if use_hb else None

        batches.append(SoapShapeBatch(
            M=M, N=N, bm=bm, bn=bn, nb_l=nb_l, nb_r=nb_r,
            use_left=use_left, use_right=use_right, master_mode=master_mode, use_hyperball=use_hb,
            params=ps, states=sts, chunk_k=ck,
            d_w_ptrs=d_w, d_g_ptrs=d_g, d_l_ptrs=d_l, d_r_ptrs=d_r,
            d_ql_ptrs=d_ql, d_qr_ptrs=d_qr, d_vd_ptrs=d_vd, d_vs_ptrs=d_vs,
            d_md_ptrs=d_md, d_ms_ptrs=d_ms, d_qd_ptrs=d_qd, d_qs_ptrs=d_qs,
            d_ts=d_ts, d_inv_ts=d_inv_ts, d_idx=d_idx,
            d_hb_radius=d_hb_r, d_hb_stats=d_hb_s,
        ))
        for p in ps:
            batched_ids.add(id(p))

    return batches, batched_ids, needed_ws_elems


def launch_batch_gram_ema(
    drv: CudaDriver,
    stream: ctypes.c_void_p,
    batch: SoapShapeBatch,
    p_off: int,
    count: int,
    shampoo_beta: float,
    fn_gl_b: ctypes.c_void_p,
    fn_gr_b: ctypes.c_void_p,
) -> None:
    """Launch batched symmetric upper-triangle Gram EMA for slice [p_off : p_off + count]."""
    if batch.use_left and batch.d_l_ptrs is not None:
        nt_l = cdiv(batch.bm, 64)
        n_tri_l = (nt_l * (nt_l + 1)) // 2
        step_p = max(1, 65535 // max(1, batch.nb_l))
        for s in range(0, count, step_p):
            c = min(step_p, count - s)
            off_b = (p_off + s) * 8
            drv.launch(
                fn_gl_b, (n_tri_l, 1, c * batch.nb_l), (128, 1, 1),
                [
                    c_ptr(batch.d_g_ptrs.ptr + off_b), c_ptr(batch.d_l_ptrs.ptr + off_b),
                    c_i32(batch.M), c_i32(batch.N), c_i32(batch.bm), c_i32(batch.nb_l),
                    c_f32(shampoo_beta),
                ],
                stream,
            )
    if batch.use_right and batch.d_r_ptrs is not None:
        nt_r = cdiv(batch.bn, 64)
        n_tri_r = (nt_r * (nt_r + 1)) // 2
        step_p = max(1, 65535 // max(1, batch.nb_r))
        for s in range(0, count, step_p):
            c = min(step_p, count - s)
            off_b = (p_off + s) * 8
            drv.launch(
                fn_gr_b, (n_tri_r, 1, c * batch.nb_r), (128, 1, 1),
                [
                    c_ptr(batch.d_g_ptrs.ptr + off_b), c_ptr(batch.d_r_ptrs.ptr + off_b),
                    c_i32(batch.M), c_i32(batch.N), c_i32(batch.bn), c_i32(batch.nb_r),
                    c_f32(shampoo_beta),
                ],
                stream,
            )


def launch_batch_fused_step(
    opt: Any,
    batch: SoapShapeBatch,
    t: int,
    bc1: float,
    bc2: float,
    eff_eco: float,
    run_gram: bool,
    gram_beta: float,
    fn_gl_b: ctypes.c_void_p,
    fn_gr_b: ctypes.c_void_p,
    fn_rl_t: ctypes.c_void_p,
    fn_rl_n: ctypes.c_void_p,
    fn_rr_bl4: ctypes.c_void_p,
    fn_rr_eco: ctypes.c_void_p | None,
    fn_rr_hb_prep: ctypes.c_void_p | None = None,
    fn_hb_apply: ctypes.c_void_p | None = None,
) -> None:
    """Execute chunk-batched L2-resident fused Kronecker rotations + BL4 + ECO for an entire shape batch."""
    drv = opt.drv
    st_s = opt.stream
    ws_a_ptr = opt._ws_a.ptr
    ws_b_ptr = opt._ws_b.ptr
    M, N, bm, bn, nb_l, nb_r = batch.M, batch.N, batch.bm, batch.bn, batch.nb_l, batch.nb_r
    P = len(batch.params)
    ck = batch.chunk_k

    for p_off in range(0, P, ck):
        c = min(ck, P - p_off)
        o8 = p_off * 8
        o4 = p_off * 4

        if run_gram:
            launch_batch_gram_ema(drv, st_s, batch, p_off, c, gram_beta, fn_gl_b, fn_gr_b)

        if batch.use_left:
            assert batch.d_ql_ptrs is not None and batch.d_qr_ptrs is not None
            # 1. Rot Left #1: G -> ws_a
            drv.launch(
                fn_rl_t, (cdiv(N, 128), cdiv(bm, 64), c * nb_l), (256, 1, 1),
                [
                    c_ptr(batch.d_ql_ptrs.ptr + o8), c_ptr(batch.d_g_ptrs.ptr + o8),
                    c_ptr(ws_a_ptr), c_i32(M), c_i32(N), c_i32(bm), c_i32(nb_l), c_i32(0),
                ],
                st_s,
            )
            # 2. Fused Rot Right #1 + BL4-SR LaProp: ws_a -> ws_b (row-major CTA order)
            drv.launch(
                fn_rr_bl4, (cdiv(bn, 64), nb_r, c * cdiv(M, 128)), (256, 1, 1),
                [
                    c_ptr(0), c_ptr(ws_a_ptr), c_ptr(batch.d_qr_ptrs.ptr + o8),
                    c_ptr(batch.d_vd_ptrs.ptr + o8), c_ptr(batch.d_vs_ptrs.ptr + o8),
                    c_ptr(batch.d_idx.ptr + o4), c_ptr(ws_b_ptr),
                    c_i32(M), c_i32(N), c_i32(bn), c_i32(nb_r),
                    c_f32(opt.beta2), c_f32(opt.eps), c_f32(bc2),
                    _c_u32(opt.base_seed), _c_u32(t), c_i32(0),
                ],
                st_s,
            )
            # 3. Rot Left #2: ws_b -> ws_a
            drv.launch(
                fn_rl_n, (cdiv(N, 128), cdiv(bm, 64), c * nb_l), (256, 1, 1),
                [
                    c_ptr(batch.d_ql_ptrs.ptr + o8), c_ptr(ws_b_ptr),
                    c_ptr(ws_a_ptr), c_i32(M), c_i32(N), c_i32(bm), c_i32(nb_l), c_i32(0),
                ],
                st_s,
            )
            rot2_in_ptr = ws_a_ptr
        else:
            assert batch.d_qr_ptrs is not None
            # Right-only: Fused Rot Right #1 + BL4-SR directly from G_ptrs -> ws_a
            drv.launch(
                fn_rr_bl4, (cdiv(bn, 64), nb_r, c * cdiv(M, 128)), (256, 1, 1),
                [
                    c_ptr(batch.d_g_ptrs.ptr + o8), c_ptr(0), c_ptr(batch.d_qr_ptrs.ptr + o8),
                    c_ptr(batch.d_vd_ptrs.ptr + o8), c_ptr(batch.d_vs_ptrs.ptr + o8),
                    c_ptr(batch.d_idx.ptr + o4), c_ptr(ws_a_ptr),
                    c_i32(M), c_i32(N), c_i32(bn), c_i32(nb_r),
                    c_f32(opt.beta2), c_f32(opt.eps), c_f32(bc2),
                    _c_u32(opt.base_seed), _c_u32(t), c_i32(0),
                ],
                st_s,
            )
            rot2_in_ptr = ws_a_ptr

        # 4. Fused Rot Right #2 + LaProp-SOAP-ECO (or zero-sync Hyperball prep + coalesced ECO apply).
        if batch.use_hyperball:
            assert batch.d_hb_radius is not None and batch.d_hb_stats is not None
            assert fn_rr_hb_prep is not None and fn_hb_apply is not None
            drv.memset_async(batch.d_hb_stats.ptr, 0, c * 12, st_s)
            drv.launch(
                fn_rr_hb_prep, (cdiv(bn, 64), nb_r, c * cdiv(M, 128)), (256, 1, 1),
                [
                    c_ptr(rot2_in_ptr), c_ptr(batch.d_qr_ptrs.ptr + o8),
                    c_ptr(batch.d_w_ptrs.ptr + o8),
                    c_ptr(batch.d_md_ptrs.ptr + o8), c_ptr(batch.d_ms_ptrs.ptr + o8),
                    c_ptr(batch.d_idx.ptr + o4),
                    c_ptr(ws_b_ptr), c_ptr(batch.d_hb_stats.ptr),
                    c_i32(M), c_i32(N), c_i32(bn), c_i32(nb_r),
                    c_f32(opt.beta1), c_f32(bc1), c_i32(opt.mom_mode),
                    c_i32(1 if opt.use_nesterov else 0), c_i32(1 if opt.use_cautious else 0),
                    _c_u32(opt.base_seed), _c_u32(t),
                ],
                st_s,
            )
            n_blks = cdiv(M * N, 16)
            drv.launch(
                fn_hb_apply, (cdiv(n_blks, 256), c, 1), (256, 1, 1),
                [
                    c_ptr(ws_b_ptr), c_ptr(batch.d_hb_stats.ptr),
                    c_ptr(batch.d_w_ptrs.ptr + o8),
                    c_ptr(batch.d_md_ptrs.ptr + o8), c_ptr(batch.d_ms_ptrs.ptr + o8),
                    c_ptr(batch.d_qd_ptrs.ptr + o8), c_ptr(batch.d_qs_ptrs.ptr + o8),
                    c_ptr(batch.d_ts.ptr + o4), c_ptr(batch.d_inv_ts.ptr + o4),
                    c_ptr(batch.d_hb_radius.ptr + o4), c_ptr(batch.d_idx.ptr + o4),
                    c_i64(M * N), c_f32(opt.lr), c_f32(opt.beta1), c_f32(bc1), c_f32(eff_eco),
                    c_i32(opt.mom_mode), c_i32(1 if opt.use_sr else 0),
                    c_i32(1 if opt.use_hyst else 0), _c_u32(opt.base_seed), _c_u32(t),
                ],
                st_s,
            )
        else:
            assert fn_rr_eco is not None
            drv.launch(
                fn_rr_eco, (cdiv(bn, 64), nb_r, c * cdiv(M, 128)), (256, 1, 1),
                [
                    c_ptr(rot2_in_ptr), c_ptr(batch.d_qr_ptrs.ptr + o8),
                    c_ptr(batch.d_w_ptrs.ptr + o8),
                    c_ptr(batch.d_md_ptrs.ptr + o8), c_ptr(batch.d_ms_ptrs.ptr + o8),
                    c_ptr(batch.d_qd_ptrs.ptr + o8), c_ptr(batch.d_qs_ptrs.ptr + o8),
                    c_ptr(batch.d_ts.ptr + o4), c_ptr(batch.d_inv_ts.ptr + o4),
                    c_ptr(batch.d_idx.ptr + o4),
                    c_i32(M), c_i32(N), c_i32(bn), c_i32(nb_r),
                    c_f32(opt.lr), c_f32(opt.beta1), c_f32(opt.wd), c_f32(bc1), c_f32(eff_eco),
                    c_i32(opt.mom_mode), c_i32(1 if opt.use_sr else 0),
                    c_i32(1 if opt.use_hyst else 0), c_i32(1 if opt.use_nesterov else 0),
                    c_i32(1 if opt.use_cautious else 0), _c_u32(opt.base_seed), _c_u32(t), c_i32(0),
                ],
                st_s,
            )


def step_unfused_param(
    opt: Any,
    p: GpuTensor,
    st: Any,
    t: int,
    bc1: float,
    bc2: float,
    eff_eco: float,
    run_gram: bool,
    gram_beta: float,
    fns: dict[str, Any],
) -> None:
    """Fallback per-param step for 1D AdamW, 2D diagonal BL4-ECO, left-only SOAP, or partial-grad batches."""
    g = p.grad
    if g is None:
        return
    coord_seed = (opt.base_seed ^ (st.idx * 0x85EBCA6B)) & 0xFFFFFFFF
    drv, st_s = opt.drv, opt.stream

    if not st.use_soap:
        assert st.v_full is not None
        n_blks = cdiv(p.numel, 16)
        m_mode_1d = opt.mom_mode if opt.mom_mode != 0 else 1
        drv.launch(
            fns["1d"], (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(p.ptr), c_ptr(g.ptr),
                c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                c_ptr(st.v_full.ptr),
                c_i64(p.numel), c_f32(opt.lr), c_f32(opt.beta1), c_f32(opt.beta2),
                c_f32(opt.eps), c_f32(opt.wd), c_f32(bc1), c_f32(bc2),
                c_f32(opt.eco_alpha), c_i32(m_mode_1d), _c_u32(coord_seed), _c_u32(t),
            ],
            st_s,
        )
        return

    assert st.v_data is not None and st.v_scale is not None
    n_blks = cdiv(p.numel, 16)

    if not (st.use_left or st.use_right):
        if st.hb_radius > 0.0 and opt._ws_a is not None and opt._hb_stats is not None:
            fn_dp = fns.get("hb_diag_prep")
            if fn_dp is None:
                fn_dp = opt._fn(HYPERBALL_CU, "mt_q_soap_diag_bl4_hb_prep")
                fns["hb_diag_prep"] = fn_dp
            fn_ha = fns["hb_apply"].get(st.master_mode)
            if fn_ha is None:
                fn_ha = opt._fn(HYPERBALL_CU, f"mt_hb_eco_apply_{_MASTER_SUFFIX[st.master_mode]}")
                fns["hb_apply"][st.master_mode] = fn_ha
            drv.memset_async(opt._hb_stats.ptr, 0, 12, st_s)
            drv.launch(
                fn_dp, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(p.ptr), c_ptr(g.ptr),
                    c_ptr(st.v_data.ptr), c_ptr(st.v_scale.ptr),
                    c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                    c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                    c_ptr(opt._ws_a.ptr), c_ptr(opt._hb_stats.ptr),
                    c_i64(p.numel), c_f32(opt.beta1), c_f32(opt.beta2), c_f32(opt.eps),
                    c_f32(bc1), c_f32(bc2), c_i32(opt.mom_mode),
                    c_i32(1 if opt.use_nesterov else 0), c_i32(1 if opt.use_cautious else 0),
                    _c_u32(coord_seed), _c_u32(t),
                ],
                st_s,
            )
            drv.launch(
                fn_ha, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(p.ptr), c_ptr(opt._ws_a.ptr), c_ptr(opt._hb_stats.ptr),
                    c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                    c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                    c_ptr(st.q_data.ptr if st.q_data is not None else 0),
                    c_ptr(st.q_scale.ptr if st.q_scale is not None else 0),
                    c_i64(p.numel), c_f32(st.hb_radius), c_f32(opt.lr),
                    c_f32(opt.beta1), c_f32(bc1), c_f32(eff_eco),
                    c_f32(st.tensor_scale), c_f32(st.inv_tensor_scale),
                    c_i32(opt.mom_mode), c_i32(1 if opt.use_sr else 0),
                    c_i32(1 if opt.use_hyst else 0),
                    _c_u32(coord_seed), _c_u32(coord_seed ^ 0xAA55AA55), _c_u32(t),
                ],
                st_s,
            )
            return
        fn_diag = fns["diag"].get(st.master_mode)
        if fn_diag is None:
            fn_diag = opt._fn(fns["rot_cu"], f"mt_q_soap_diag_bl4_eco_step_{_MASTER_SUFFIX[st.master_mode]}")
            fns["diag"][st.master_mode] = fn_diag
        drv.launch(
            fn_diag, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(p.ptr), c_ptr(g.ptr),
                c_ptr(st.v_data.ptr), c_ptr(st.v_scale.ptr),
                c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                c_ptr(st.q_data.ptr if st.q_data is not None else 0),
                c_ptr(st.q_scale.ptr if st.q_scale is not None else 0),
                c_i64(p.numel), c_f32(opt.lr), c_f32(opt.beta1), c_f32(opt.beta2),
                c_f32(opt.eps), c_f32(opt.wd), c_f32(bc1), c_f32(bc2), c_f32(eff_eco),
                c_f32(st.tensor_scale), c_f32(st.inv_tensor_scale),
                c_i32(opt.mom_mode), c_i32(1 if opt.use_sr else 0),
                c_i32(1 if opt.use_hyst else 0), c_i32(1 if opt.use_nesterov else 0),
                c_i32(1 if opt.use_cautious else 0), _c_u32(coord_seed), _c_u32(t),
            ],
            st_s,
        )
        return

    assert opt._ws_a is not None and opt._ws_b is not None
    M, N, bm, bn = st.M, st.N, st.bm, st.bn
    if run_gram:
        opt._launch_gram_ema(st, g.ptr, fns["gl"], fns["gr"], gram_beta)

    cur_ptr = g.ptr
    if st.use_left:
        assert st.Q_L is not None
        drv.launch(
            fns["rl_t"], (cdiv(N, 128), cdiv(bm, 64), st.nb_l), (256, 1, 1),
            [c_ptr(st.Q_L.ptr), c_ptr(cur_ptr), c_ptr(opt._ws_a.ptr), c_i32(bm), c_i32(N)],
            st_s,
        )
        cur_ptr = opt._ws_a.ptr
    if st.use_right:
        assert st.Q_R is not None
        dst_ptr = opt._ws_b.ptr if cur_ptr == opt._ws_a.ptr else opt._ws_a.ptr
        drv.launch(
            fns["rr_n"], (cdiv(bn, 64), cdiv(M, 128), st.nb_r), (256, 1, 1),
            [c_ptr(cur_ptr), c_ptr(st.Q_R.ptr), c_ptr(dst_ptr), c_i32(M), c_i32(N), c_i32(bn)],
            st_s,
        )
        cur_ptr = dst_ptr

    norm_ptr = opt._ws_a.ptr if cur_ptr == opt._ws_b.ptr else opt._ws_b.ptr
    drv.launch(
        fns["bl4"], (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
        [
            c_ptr(cur_ptr), c_ptr(st.v_data.ptr), c_ptr(st.v_scale.ptr), c_ptr(norm_ptr),
            c_i64(p.numel), c_f32(opt.beta2), c_f32(opt.eps), c_f32(bc2),
            _c_u32(coord_seed ^ 0x55555555), _c_u32(t),
        ],
        st_s,
    )
    cur_ptr = norm_ptr

    if st.use_left:
        assert st.Q_L is not None
        dst_ptr = opt._ws_a.ptr if cur_ptr == opt._ws_b.ptr else opt._ws_b.ptr
        drv.launch(
            fns["rl_n"], (cdiv(N, 128), cdiv(bm, 64), st.nb_l), (256, 1, 1),
            [c_ptr(st.Q_L.ptr), c_ptr(cur_ptr), c_ptr(dst_ptr), c_i32(bm), c_i32(N)],
            st_s,
        )
        cur_ptr = dst_ptr
    if st.use_right:
        assert st.Q_R is not None
        dst_ptr = opt._ws_a.ptr if cur_ptr == opt._ws_b.ptr else opt._ws_b.ptr
        drv.launch(
            fns["rr_t"], (cdiv(bn, 64), cdiv(M, 128), st.nb_r), (256, 1, 1),
            [c_ptr(cur_ptr), c_ptr(st.Q_R.ptr), c_ptr(dst_ptr), c_i32(M), c_i32(N), c_i32(bn)],
            st_s,
        )
        cur_ptr = dst_ptr

    if st.hb_radius > 0.0 and opt._hb_stats is not None:
        u_ptr = opt._ws_a.ptr if cur_ptr == opt._ws_b.ptr else opt._ws_b.ptr
        fn_sp = fns.get("hb_soap_prep")
        if fn_sp is None:
            fn_sp = opt._fn(HYPERBALL_CU, "mt_soap_hb_prep")
            fns["hb_soap_prep"] = fn_sp
        fn_ha = fns["hb_apply"].get(st.master_mode)
        if fn_ha is None:
            fn_ha = opt._fn(HYPERBALL_CU, f"mt_hb_eco_apply_{_MASTER_SUFFIX[st.master_mode]}")
            fns["hb_apply"][st.master_mode] = fn_ha
        drv.memset_async(opt._hb_stats.ptr, 0, 12, st_s)
        drv.launch(
            fn_sp, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(p.ptr), c_ptr(cur_ptr),
                c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                c_ptr(u_ptr), c_ptr(opt._hb_stats.ptr),
                c_i64(p.numel), c_f32(opt.beta1), c_f32(bc1),
                c_i32(opt.mom_mode), c_i32(1 if opt.use_nesterov else 0),
                c_i32(1 if opt.use_cautious else 0), _c_u32(coord_seed), _c_u32(t),
            ],
            st_s,
        )
        drv.launch(
            fn_ha, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
            [
                c_ptr(p.ptr), c_ptr(u_ptr), c_ptr(opt._hb_stats.ptr),
                c_ptr(st.m_data.ptr if st.m_data is not None else 0),
                c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
                c_ptr(st.q_data.ptr if st.q_data is not None else 0),
                c_ptr(st.q_scale.ptr if st.q_scale is not None else 0),
                c_i64(p.numel), c_f32(st.hb_radius), c_f32(opt.lr),
                c_f32(opt.beta1), c_f32(bc1), c_f32(eff_eco),
                c_f32(st.tensor_scale), c_f32(st.inv_tensor_scale),
                c_i32(opt.mom_mode), c_i32(1 if opt.use_sr else 0),
                c_i32(1 if opt.use_hyst else 0),
                _c_u32(coord_seed), _c_u32(coord_seed ^ 0xAA55AA55), _c_u32(t),
            ],
            st_s,
        )
        return

    fn_eco = fns["eco"].get(st.master_mode)
    if fn_eco is None:
        fn_eco = opt._fn(fns["rot_cu"], f"mt_laprop_soap_eco_step_{_MASTER_SUFFIX[st.master_mode]}")
        fns["eco"][st.master_mode] = fn_eco
    drv.launch(
        fn_eco, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
        [
            c_ptr(p.ptr), c_ptr(cur_ptr),
            c_ptr(st.m_data.ptr if st.m_data is not None else 0),
            c_ptr(st.m_scale.ptr if st.m_scale is not None else 0),
            c_ptr(st.q_data.ptr if st.q_data is not None else 0),
            c_ptr(st.q_scale.ptr if st.q_scale is not None else 0),
            c_i64(p.numel), c_f32(opt.lr), c_f32(opt.beta1), c_f32(opt.wd),
            c_f32(bc1), c_f32(eff_eco),
            c_f32(st.tensor_scale), c_f32(st.inv_tensor_scale),
            c_i32(opt.mom_mode), c_i32(1 if opt.use_sr else 0),
            c_i32(1 if opt.use_hyst else 0), c_i32(1 if opt.use_nesterov else 0),
            c_i32(1 if opt.use_cautious else 0), _c_u32(coord_seed), _c_u32(t),
        ],
        st_s,
    )
