"""User-facing Model('./path/to/model.tape') entry point — zero PyTorch, end-to-end compile & run."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from modeltape.codegen.mem_plan import MemoryPlan, plan_memory
from modeltape.dist.spec import DistConfig
from modeltape.dsl.parser import parse_tape
from modeltape.ir.autodiff import build_backward
from modeltape.ir.distribute import apply_distributed_pass
from modeltape.ir.fuse_elemwise import fuse_elementwise_chains
from modeltape.ir.fuse_macro import fuse_macro_patterns
from modeltape.ir.graph import IRGraph
from modeltape.ir.lower import lower_program
from modeltape.ir.shape_infer import infer_shapes
from modeltape.runtime.safetensors_io import load_safetensors, save_safetensors
from modeltape.runtime.tensor import GpuTensor


class Model:
    """Compiles a .tape file into a flat SM121A SSA graph, static GPU arena, and CUDA-graphed runtime.

    Usage:
        model = Model("./models/llama3_8b.tape", T=4096)
        opt = QSOAP(model.params(), lr=3e-4, master_dtype="fp4")
        loss = model.fwd_bwd(tokens=toks, targets=tgts, pos=pos)
        opt.step()
    """

    def __init__(
        self,
        path: str | Path,
        *,
        model_name: str | None = None,
        dist: DistConfig | None = None,
        cudagraph: bool = True,
        enable_autodiff: bool = True,
        enable_fusion: bool = True,
        strict_spills: bool = True,
        verify_sass: bool = False,
        compile_only: bool = False,
        seed: int = 42,
        **overrides: Any,
    ) -> None:
        p = Path(path)
        source = p.read_text(encoding="utf-8")
        self._init_from_source(
            source,
            filename=str(p),
            model_name=model_name,
            dist=dist,
            cudagraph=cudagraph,
            enable_autodiff=enable_autodiff,
            enable_fusion=enable_fusion,
            strict_spills=strict_spills,
            verify_sass=verify_sass,
            compile_only=compile_only,
            seed=seed,
            overrides=overrides,
        )

    @classmethod
    def from_source(
        cls,
        source: str,
        *,
        filename: str = "<inline.tape>",
        model_name: str | None = None,
        dist: DistConfig | None = None,
        cudagraph: bool = True,
        enable_autodiff: bool = True,
        enable_fusion: bool = True,
        strict_spills: bool = True,
        verify_sass: bool = False,
        compile_only: bool = False,
        seed: int = 42,
        **overrides: Any,
    ) -> Model:
        inst = cls.__new__(cls)
        inst._init_from_source(
            source,
            filename=filename,
            model_name=model_name,
            dist=dist,
            cudagraph=cudagraph,
            enable_autodiff=enable_autodiff,
            enable_fusion=enable_fusion,
            strict_spills=strict_spills,
            verify_sass=verify_sass,
            compile_only=compile_only,
            seed=seed,
            overrides=overrides,
        )
        return inst

    def _init_from_source(
        self,
        source: str,
        *,
        filename: str,
        model_name: str | None,
        dist: DistConfig | None,
        cudagraph: bool,
        enable_autodiff: bool,
        enable_fusion: bool,
        strict_spills: bool,
        verify_sass: bool,
        compile_only: bool,
        seed: int,
        overrides: dict[str, Any],
    ) -> None:
        t0 = time.perf_counter()
        self.dist = dist or DistConfig()
        prog = parse_tape(source, filename=filename)
        graph: IRGraph = lower_program(prog, model_name=model_name, overrides=overrides)
        infer_shapes(graph)
        if enable_fusion:
            fuse_macro_patterns(graph)
            fuse_elementwise_chains(graph)
        if enable_autodiff:
            build_backward(graph)
        apply_distributed_pass(graph, self.dist)

        self.graph = graph
        self.mem_plan: MemoryPlan = plan_memory(graph)
        self.frontend_compile_ms = (time.perf_counter() - t0) * 1000.0
        self.executor = None

        if not compile_only:
            from modeltape.runtime.executor import Executor

            self.executor = Executor(
                graph,
                self.mem_plan,
                dist=self.dist,
                cudagraph=cudagraph,
                strict_spills=strict_spills,
                verify_sass=verify_sass,
                seed=seed,
            )

    def forward(self, **inputs: Any) -> GpuTensor | tuple[GpuTensor, ...]:
        if self.executor is None:
            raise RuntimeError("Model was created with compile_only=True")
        outs = self.executor.forward(**inputs)
        return outs[0] if len(outs) == 1 else tuple(outs)

    def fwd_bwd(self, **inputs: Any) -> GpuTensor | tuple[GpuTensor, ...]:
        if self.executor is None:
            raise RuntimeError("Model was created with compile_only=True")
        outs = self.executor.fwd_bwd(**inputs)
        return outs[0] if len(outs) == 1 else tuple(outs)

    def params(self) -> list[GpuTensor]:
        if self.executor is None:
            return []
        return list(self.executor.params.values())

    def param_dict(self) -> dict[str, GpuTensor]:
        if self.executor is None:
            return {}
        return dict(self.executor.params)

    def load(self, path: str | Path, *, strict: bool = False) -> tuple[list[str], list[str]]:
        if self.executor is None:
            raise RuntimeError("Cannot load weights into compile_only Model")
        aliases = {pname: p.alias for pname, p in self.graph.params.items() if p.alias}
        return load_safetensors(path, self.executor.params, aliases=aliases, strict=strict)

    def save(self, path: str | Path, *, metadata: dict[str, str] | None = None) -> None:
        if self.executor is None:
            raise RuntimeError("Cannot save weights from compile_only Model")
        save_safetensors(path, self.executor.params, metadata=metadata)

    @property
    def cubins(self):
        return self.executor.ctx.cubins if self.executor is not None else {}

    def summary(self) -> str:
        lines = [
            f"{self.graph.summary()} | frontend={self.frontend_compile_ms:.1f} ms",
            self.mem_plan.summary(),
        ]
        if self.executor is not None:
            n_k = sum(len(c.kernels) for c in self.executor.ctx.cubins.values())
            max_spill = max(
                (max(k.spill_stores, k.spill_loads) for c in self.executor.ctx.cubins.values() for k in c.kernels),
                default=0,
            )
            lines.append(
                f"Runtime: {len(self.executor.ctx.cubins)} .cubins ({n_k} kernels, max_spill={max_spill}B) | "
                f"cudagraph={'ON' if self.executor.use_cudagraph else 'OFF'}"
            )
        return "\n".join(lines)

    def close(self) -> None:
        if self.executor is not None:
            self.executor.close()
            self.executor = None
