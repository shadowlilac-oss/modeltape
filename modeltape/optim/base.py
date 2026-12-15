"""Base protocol for external, decoupled modeltape optimizers (strictly separate from .tape models)."""

from __future__ import annotations

from abc import ABC, abstractmethod

from modeltape.codegen.nvcc_cache import CompiledCubin, compile_csrc_file
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.tensor import GpuTensor

MASTER_MODE_MAP = {"bf16": 0, "fp8": 1, "fp4": 2}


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
        self.drv = CudaDriver.get()
        self.stream = self.drv.create_stream()
        self._cubin: CompiledCubin = compile_csrc_file(
            "optim/optimizers.cu", strict_spills=strict_spills
        )

    def _fn(self, name: str):
        return self.drv.get_function("optim/optimizers.cu", self._cubin.cubin_bytes, name)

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
