"""External SM121A Q-Adafactor-ECO optimizer (LaProp + Factored-V + BF16/FP8/FP4 ECO master weights)."""

from __future__ import annotations

from dataclasses import dataclass

from modeltape.ops._ctx import cdiv
from modeltape.optim.base import Optimizer
from modeltape.runtime.cuda_driver import c_f32, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


@dataclass
class _ParamState:
    is_2d: bool
    m: GpuTensor
    v_row: GpuTensor | None = None
    v_col: GpuTensor | None = None
    v_full: GpuTensor | None = None
    q_data: GpuTensor | None = None
    q_scale: GpuTensor | None = None


class QAdafactor(Optimizer):
    """Low-VRAM LaProp Q-Adafactor with hardware SM121A ECO quantized master weights (bf16/fp8/fp4)."""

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
        eco_alpha: float = 1.0,
        strict_spills: bool = True,
    ) -> None:
        super().__init__(params, lr=lr, wd=wd, master_dtype=master_dtype, strict_spills=strict_spills)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.eco_alpha = float(eco_alpha)
        self._state: dict[int, _ParamState] = {}

        for p in self.params:
            if len(p.shape) >= 2 and p.numel >= 256:
                M = p.shape[0]
                N = p.numel // M
                q_data = None
                q_scale = None
                n_blks = cdiv(p.numel, 16)
                if self.master_mode == 1:
                    q_data = GpuTensor.alloc((p.numel,), "u8", zero=True)
                    q_scale = GpuTensor.alloc((n_blks,), "u8", zero=True)
                elif self.master_mode == 2:
                    q_data = GpuTensor.alloc((cdiv(p.numel, 2),), "u8", zero=True)
                    q_scale = GpuTensor.alloc((n_blks,), "u8", zero=True)
                self._state[id(p)] = _ParamState(
                    is_2d=True,
                    m=GpuTensor.alloc((p.numel,), "f32", zero=True),
                    v_row=GpuTensor.alloc((M,), "f32", zero=True),
                    v_col=GpuTensor.alloc((N,), "f32", zero=True),
                    q_data=q_data,
                    q_scale=q_scale,
                )
            else:
                self._state[id(p)] = _ParamState(
                    is_2d=False,
                    m=GpuTensor.alloc((p.numel,), "f32", zero=True),
                    v_full=GpuTensor.alloc((p.numel,), "f32", zero=True),
                )

    def step(self) -> None:
        self.step_count += 1
        bc1 = 1.0 - (self.beta1 ** self.step_count)
        bc2 = 1.0 - (self.beta2 ** self.step_count)

        fn_1d = self._fn("mt_laprop_adamw_step")
        fn_vr = self._fn("mt_adafactor_v_row")
        fn_vc = self._fn("mt_adafactor_v_col")
        fn_2d = self._fn("mt_q_adafactor_eco_step")

        for p in self.params:
            g = p.grad
            if g is None:
                continue
            st = self._state[id(p)]
            if not st.is_2d:
                assert st.v_full is not None
                self.drv.launch(
                    fn_1d, (cdiv(p.numel, 1024), 1, 1), (256, 1, 1),
                    [
                        c_ptr(p.ptr), c_ptr(g.ptr), c_ptr(st.m.ptr), c_ptr(st.v_full.ptr), c_ptr(0),
                        c_i64(p.numel), c_f32(self.lr), c_f32(self.beta1), c_f32(self.beta2),
                        c_f32(self.eps), c_f32(self.wd), c_f32(bc1), c_f32(bc2), c_f32(self.eco_alpha),
                    ],
                    self.stream,
                )
            else:
                assert st.v_row is not None and st.v_col is not None
                M = p.shape[0]
                N = p.numel // M
                self.drv.launch(
                    fn_vr, (M, 1, 1), (256, 1, 1),
                    [c_ptr(g.ptr), c_ptr(st.v_row.ptr), c_i32(M), c_i32(N), c_f32(self.beta2)],
                    self.stream,
                )
                self.drv.launch(
                    fn_vc, (cdiv(N, 256), 1, 1), (256, 1, 1),
                    [c_ptr(g.ptr), c_ptr(st.v_col.ptr), c_i32(M), c_i32(N), c_f32(self.beta2)],
                    self.stream,
                )
                self.drv.stream_sync(self.stream)
                vr_np = st.v_row.to_numpy()
                v_row_mean = float(vr_np.mean()) if vr_np.size else 1.0

                n_blks = cdiv(p.numel, 16)
                self.drv.launch(
                    fn_2d, (cdiv(n_blks, 256), 1, 1), (256, 1, 1),
                    [
                        c_ptr(p.ptr), c_ptr(g.ptr), c_ptr(st.v_row.ptr), c_ptr(st.v_col.ptr),
                        c_ptr(st.m.ptr),
                        c_ptr(st.q_data.ptr if st.q_data is not None else 0),
                        c_ptr(st.q_scale.ptr if st.q_scale is not None else 0),
                        c_i32(M), c_i32(N), c_f32(v_row_mean),
                        c_f32(self.lr), c_f32(self.beta1), c_f32(self.eps), c_f32(self.wd),
                        c_f32(bc1), c_f32(bc2), c_f32(self.eco_alpha), c_i32(self.master_mode),
                    ],
                    self.stream,
                )
        self.drv.stream_sync(self.stream)

    def state_bytes(self) -> int:
        tot = 0
        for st in self._state.values():
            for t in (st.m, st.v_row, st.v_col, st.v_full, st.q_data, st.q_scale):
                if t is not None:
                    tot += t.nbytes
        return tot
