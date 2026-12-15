"""Base protocol for external, decoupled modeltape optimizers (strictly separate from .tape models)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from modeltape.codegen.nvcc_cache import CompiledCubin, compile_csrc_file
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.tensor import GpuTensor

MASTER_MODE_MAP = {"bf16": 0, "fp8": 1, "fp4": 2}

_KERNEL_TO_CSRC: dict[str, str] = {
    "mt_opt_amax_bf16": "optim/adamw_eco.cu",
    "mt_opt_quant_master_init": "optim/adamw_eco.cu",
    "mt_laprop_adamw_step": "optim/adamw_eco.cu",
    "mt_adafactor_v_rowcol_singlepass": "optim/q_adafactor.cu",
    "mt_adafactor_v_ema_finalize": "optim/q_adafactor.cu",
    "mt_q_adafactor_eco_step_bf16": "optim/q_adafactor.cu",
    "mt_q_adafactor_eco_step_fp8": "optim/q_adafactor.cu",
    "mt_q_adafactor_eco_step_fp4": "optim/q_adafactor.cu",
    "mt_q_adafactor_eco_step_fp6": "optim/q_adafactor.cu",
    "mt_soap_init_eye_bf16": "optim/q_soap_gram_qr.cu",
    "mt_soap_gram_left_ema_hmma": "optim/q_soap_gram_qr.cu",
    "mt_soap_gram_right_ema_hmma": "optim/q_soap_gram_qr.cu",
    "mt_soap_bmm_lq_hmma": "optim/q_soap_gram_qr.cu",
    "mt_soap_batched_qr_rayleigh": "optim/q_soap_gram_qr.cu",
    "mt_soap_rot_left_t_hmma": "optim/q_soap_rot_step.cu",
    "mt_soap_rot_left_n_hmma": "optim/q_soap_rot_step.cu",
    "mt_soap_rot_right_n_hmma": "optim/q_soap_rot_step.cu",
    "mt_soap_rot_right_t_hmma": "optim/q_soap_rot_step.cu",
    "mt_q_soap_bl4_laprop_step": "optim/q_soap_rot_step.cu",
    "mt_laprop_soap_eco_step_bf16": "optim/q_soap_rot_step.cu",
    "mt_laprop_soap_eco_step_fp8": "optim/q_soap_rot_step.cu",
    "mt_laprop_soap_eco_step_fp4": "optim/q_soap_rot_step.cu",
    "mt_laprop_soap_eco_step_fp6": "optim/q_soap_rot_step.cu",
}


class Optimizer(ABC):
    """External optimizer operating strictly on GpuTensor parameters & their .grad buffers."""

    def __init__(
        self,
        params: list[GpuTensor],
        *,
        lr: float = 1e-3,
        wd: float = 0.01,
        master_dtype: str = "bf16",
        strict_spills: bool = True,
    ) -> None:
        if master_dtype not in MASTER_MODE_MAP:
            raise ValueError(f"master_dtype must be one of {list(MASTER_MODE_MAP)}, got {master_dtype!r}")
        self.params = list(params)
        self.lr = float(lr)
        self.wd = float(wd)
        self.master_dtype = master_dtype
        self.master_mode = MASTER_MODE_MAP[master_dtype]
        self.step_count = 0
        self._strict_spills = bool(strict_spills)
        self.drv = CudaDriver.get()
        self.stream = self.drv.create_stream()
        self.cubins: dict[str, CompiledCubin] = {}

    def _get_cubin(self, rel_path: str) -> CompiledCubin:
        cubin = self.cubins.get(rel_path)
        if cubin is None:
            cubin = compile_csrc_file(rel_path, strict_spills=self._strict_spills)
            self.cubins[rel_path] = cubin
        return cubin

    def _fn(self, rel_path: str, name: str | None = None):
        if name is None:
            name = rel_path
            rel_path = _KERNEL_TO_CSRC[name]
        cubin = self._get_cubin(rel_path)
        return self.drv.get_function(rel_path, cubin.cubin_bytes, name)

    @abstractmethod
    def step(self) -> None:
        ...

    def zero_grad(self) -> None:
        for p in self.params:
            if p.grad is not None:
                p.grad.zero_(self.stream)
        self.drv.stream_sync(self.stream)

    @abstractmethod
    def state_bytes(self) -> int:
        ...

    def close(self) -> None:
        if self.stream:
            try:
                self.drv.destroy_stream(self.stream)
            except Exception:
                pass
            self.stream = None
