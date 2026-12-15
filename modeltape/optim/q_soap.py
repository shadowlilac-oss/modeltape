"""External SM121A Q-SOAP optimizer (Kronecker Shampoo eigenbasis + LaProp + BF16/FP8/FP4 ECO master weights)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from modeltape.ops._ctx import cdiv
from modeltape.optim.base import Optimizer
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


@dataclass
class _SoapState:
    use_soap: bool
    m: GpuTensor
    v: GpuTensor
    q_data: GpuTensor | None = None
    q_scale: GpuTensor | None = None
    # Kronecker preconditioner stats & eigenbases (for 2D weight matrices up to max_precond_dim)
    L_stat: Any = None
    R_stat: Any = None
    Q_L: Any = None
    Q_R: Any = None
    tmp_g: GpuTensor | None = None
    tmp_u: GpuTensor | None = None


class QSOAP(Optimizer):
    """Shampoo-in-Eigenbasis LaProp optimizer with hardware SM121A ECO quantized master weights (bf16/fp8/fp4)."""

    def __init__(
        self,
        params: list[GpuTensor],
        *,
        lr: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.95,
        shampoo_beta: float = 0.95,
        precond_freq: int = 10,
        max_precond_dim: int = 1024,
        eps: float = 1e-8,
        wd: float = 0.01,
        master_dtype: str = "fp4",
        eco_alpha: float = 1.0,
        strict_spills: bool = True,
    ) -> None:
        super().__init__(params, lr=lr, wd=wd, master_dtype=master_dtype, strict_spills=strict_spills)
        import numpy as np  # type: ignore

        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.shampoo_beta = float(shampoo_beta)
        self.precond_freq = max(1, int(precond_freq))
        self.max_precond_dim = int(max_precond_dim)
        self.eps = float(eps)
        self.eco_alpha = float(eco_alpha)
        self._state: dict[int, _SoapState] = {}

        for p in self.params:
            use_soap = len(p.shape) == 2 and p.shape[0] <= self.max_precond_dim and p.shape[1] <= self.max_precond_dim and p.numel >= 64
            q_data = q_scale = None
            n_blks = cdiv(p.numel, 16)
            if use_soap and self.master_mode == 1:
                q_data = GpuTensor.alloc((p.numel,), "u8", zero=True)
                q_scale = GpuTensor.alloc((n_blks,), "u8", zero=True)
            elif use_soap and self.master_mode == 2:
                q_data = GpuTensor.alloc((cdiv(p.numel, 2),), "u8", zero=True)
                q_scale = GpuTensor.alloc((n_blks,), "u8", zero=True)

            if use_soap:
                M, N = p.shape
                self._state[id(p)] = _SoapState(
                    use_soap=True,
                    m=GpuTensor.alloc((p.numel,), "f32", zero=True),
                    v=GpuTensor.alloc((p.numel,), "f32", zero=True),
                    q_data=q_data,
                    q_scale=q_scale,
                    L_stat=np.zeros((M, M), dtype=np.float32),
                    R_stat=np.zeros((N, N), dtype=np.float32),
                    Q_L=np.eye(M, dtype=np.float32),
                    Q_R=np.eye(N, dtype=np.float32),
                    tmp_g=GpuTensor.alloc((p.numel,), "f32", zero=True),
                    tmp_u=GpuTensor.alloc((p.numel,), "f32", zero=True),
                )
            else:
                self._state[id(p)] = _SoapState(
                    use_soap=False,
                    m=GpuTensor.alloc((p.numel,), "f32", zero=True),
                    v=GpuTensor.alloc((p.numel,), "f32", zero=True),
                )

    def step(self) -> None:
        import numpy as np  # type: ignore

        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count)
        bc2 = 1.0 - (self.beta2 ** self.step_count)
        refresh_q = (self.step_count == 1) or (self.step_count % self.precond_freq == 0)

        fn_1d = self._fn("mt_laprop_adamw_step")
        fn_inner = self._fn("mt_q_soap_inner_step")
        fn_apply = self._fn("mt_apply_update_eco")

        for p in self.params:
            g = p.grad
            if g is None:
                continue
            st = self._state[id(p)]
            if not st.use_soap:
                self.drv.launch(
                    fn_1d, (cdiv(p.numel, 1024), 1, 1), (256, 1, 1),
                    [
                        c_ptr(p.ptr), c_ptr(g.ptr), c_ptr(st.m.ptr), c_ptr(st.v.ptr), c_ptr(0),
                        c_i64(p.numel), c_f32(self.lr), c_f32(self.beta1), c_f32(self.beta2),
                        c_f32(self.eps), c_f32(self.wd), c_f32(bc1), c_f32(bc2), c_f32(self.eco_alpha),
                    ],
                    self.stream,
                )
                continue

            assert st.tmp_g is not None and st.tmp_u is not None
            G = g.to_numpy().astype(np.float32)
            # Update Kronecker second-moment statistics L = E[G G^T], R = E[G^T G]
            sb = self.shampoo_beta
            st.L_stat = sb * st.L_stat + (1.0 - sb) * (G @ G.T)
            st.R_stat = sb * st.R_stat + (1.0 - sb) * (G.T @ G)
            if refresh_q:
                _, eig_l = np.linalg.eigh(st.L_stat + 1e-6 * np.eye(G.shape[0], dtype=np.float32))
                _, eig_r = np.linalg.eigh(st.R_stat + 1e-6 * np.eye(G.shape[1], dtype=np.float32))
                st.Q_L = eig_l.astype(np.float32)
                st.Q_R = eig_r.astype(np.float32)

            # 1) Rotate gradient into Kronecker eigenbasis -> GPU eigenbasis variance normalization (LaProp!)
            G_rot = (st.Q_L.T @ G @ st.Q_R).astype(np.float32)
            st.tmp_g.copy_from_numpy(G_rot.ravel())
            self.drv.launch(
                fn_inner, (cdiv(p.numel, 1024), 1, 1), (256, 1, 1),
                [
                    c_ptr(st.tmp_g.ptr), c_ptr(st.v.ptr), c_ptr(st.tmp_u.ptr),
                    c_i64(p.numel), c_f32(self.beta2), c_f32(self.eps), c_f32(bc2),
                ],
                self.stream,
            )
            self.drv.stream_sync(self.stream)

            # 2) Rotate normalized gradient back to weight basis -> invariant weight-space LaProp momentum + ECO!
            G_norm_rot = st.tmp_u.to_numpy().reshape(p.shape)
            G_precond = (st.Q_L @ G_norm_rot @ st.Q_R.T).astype(np.float32)
            # Match Adam/LaProp unit-RMS update scale so QSOAP works drop-in at standard AdamW learning rates
            rms = float(np.sqrt(np.mean(G_precond * G_precond)))
            if rms > 1e-8:
                G_precond *= (1.0 / rms)
            st.tmp_g.copy_from_numpy(G_precond.ravel())

            n_blks = cdiv(p.numel, 16)
            self.drv.launch(
                fn_apply, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                [
                    c_ptr(p.ptr), c_ptr(st.tmp_g.ptr), c_ptr(st.m.ptr),
                    c_ptr(st.q_data.ptr if st.q_data is not None else 0),
                    c_ptr(st.q_scale.ptr if st.q_scale is not None else 0),
                    c_i64(p.numel), c_f32(self.lr), c_f32(self.beta1), c_f32(self.wd),
                    c_f32(bc1), c_f32(self.eco_alpha), c_i32(self.master_mode),
                ],
                self.stream,
            )
        self.drv.stream_sync(self.stream)

    def state_bytes(self) -> int:
        tot = 0
        for st in self._state.values():
            for t in (st.m, st.v, st.q_data, st.q_scale):
                if t is not None:
                    tot += t.nbytes
        return tot
