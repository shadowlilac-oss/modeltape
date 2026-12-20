"""User-facing Model('./path/to/model.tape') entry point - zero PyTorch, end-to-end compile & run."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from modeltape.codegen.mem_plan import MemoryPlan, plan_memory
from modeltape.dist.spec import DistConfig
from modeltape.dsl.parser import parse_tape
from modeltape.ir.autodiff import build_backward
from modeltape.ir.passes.distribute import apply_distributed_pass
from modeltape.ir.passes.fuse_bwd_accum import fuse_bwd_gemm_accum
from modeltape.ir.passes.fuse_elemwise import fuse_elementwise_chains
from modeltape.ir.passes.fuse_gemm_epilogue import fuse_gemm_epilogue
from modeltape.ir.passes.fuse_horiz_gemm import fuse_horiz_gemms
from modeltape.ir.passes.fuse_macro import fuse_macro_patterns
from modeltape.ir.passes.l2_token_chunk import plan_l2_token_chunking
from modeltape.ir.passes.quant_share import plan_quant_sharing
from modeltape.ir.fusion_report import FusionReport, analyze_fusion
from modeltape.ir.graph import IRGraph
from modeltape.ir.lower import lower_program
from modeltape.ir.passes.shape_infer import infer_shapes
from modeltape.runtime.safetensors_io import SafeTensors, load_safetensors, save_safetensors
from modeltape.runtime.tensor import GpuTensor


class Model:
    """Compiles a .tape file into a flat SM121A SSA graph, static GPU arena, and CUDA-graphed runtime.

    Usage:
        model = Model("./my_model.tape", T=4096)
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
        strict_fusion: bool = False,
        strict_spills: bool = True,
        verify_sass: bool = False,
        compile_only: bool = False,
        init: bool = True,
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
            strict_fusion=strict_fusion,
            strict_spills=strict_spills,
            verify_sass=verify_sass,
            compile_only=compile_only,
            init=init,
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
        strict_fusion: bool = False,
        strict_spills: bool = True,
        verify_sass: bool = False,
        compile_only: bool = False,
        init: bool = True,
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
            strict_fusion=strict_fusion,
            strict_spills=strict_spills,
            verify_sass=verify_sass,
            compile_only=compile_only,
            init=init,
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
        strict_fusion: bool,
        strict_spills: bool,
        verify_sass: bool,
        compile_only: bool,
        init: bool,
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
        if enable_fusion:
            fuse_bwd_gemm_accum(graph)
            fuse_horiz_gemms(graph)
            plan_quant_sharing(graph)
            fuse_gemm_epilogue(graph)
            plan_l2_token_chunking(graph)
        apply_distributed_pass(graph, self.dist)

        self.graph = graph
        self._fusion_report: FusionReport | None = None
        if strict_fusion and enable_fusion:
            rep = self.fusion_report()
            if rep.error_cliffs:
                raise RuntimeError(f"strict_fusion detected {len(rep.error_cliffs)} error cliff(s):\n{rep.summary()}")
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
                init=init,
                enable_weight_cache=enable_fusion,
            )

    def fusion_report(self) -> FusionReport:
        """Return compiler fusion, precision, L2-residency, and cliff diagnostics for this model."""
        if self._fusion_report is None:
            self._fusion_report = analyze_fusion(self.graph)
        return self._fusion_report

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
        return [
            self.executor.params[k]
            for k, p in self.graph.params.items()
            if p.requires_grad and k in self.executor.params
        ]

    def param_dict(self) -> dict[str, GpuTensor]:
        if self.executor is None:
            return {}
        return {
            k: self.executor.params[k]
            for k, p in self.graph.params.items()
            if p.requires_grad and k in self.executor.params
        }

    def buffers(self) -> list[GpuTensor]:
        if self.executor is None:
            return []
        return [
            self.executor.params[k]
            for k, p in self.graph.params.items()
            if (not p.requires_grad) and k in self.executor.params
        ]

    def buffer_dict(self) -> dict[str, GpuTensor]:
        if self.executor is None:
            return {}
        return {
            k: self.executor.params[k]
            for k, p in self.graph.params.items()
            if (not p.requires_grad) and k in self.executor.params
        }

    def state_dict(self) -> dict[str, GpuTensor]:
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

    def weight_loader(
        self,
        hf: SafeTensors | str | Path | None = None,
        *,
        default_dtype: str = "bf16",
        quant: str = "auto",
        calib: Any = None,
        for_training: bool = True,
        damp: float = 0.01,
        ignore: tuple[str, ...] | list[str] | str = (),
        strict: bool = True,
        check_unused_hf: bool = True,
        cache: str | Path | None = None,
        staging_bytes: int = 64 * 1024 * 1024,
    ) -> WeightLoader:
        """Open a streaming zero-PyTorch HuggingFace weight loader with SM121A GPU dequant/ScaleSweep & disk cache."""
        from modeltape.runtime.weight_loader import WeightLoader

        return WeightLoader(
            self,
            hf,
            default_dtype=default_dtype,
            quant=quant,
            calib=calib,
            for_training=for_training,
            damp=damp,
            ignore=ignore,
            strict=strict,
            check_unused_hf=check_unused_hf,
            cache=cache,
            staging_bytes=staging_bytes,
        )

    def weight_exporter(
        self,
        out_dir: str | Path,
        *,
        max_shard_bytes: int = 5 * 1024 * 1024 * 1024,
        metadata: dict[str, str] | None = None,
        default_dtype: str | None = None,
        staging_bytes: int = 64 * 1024 * 1024,
    ) -> WeightExporter:
        """Open a symmetric streaming sharded `.safetensors` + `model.safetensors.index.json` exporter."""
        from modeltape.runtime.weight_loader import WeightExporter

        return WeightExporter(
            self,
            out_dir,
            max_shard_bytes=max_shard_bytes,
            metadata=metadata,
            default_dtype=default_dtype,
            staging_bytes=staging_bytes,
        )

    def materialize_compute_weights(self) -> None:
        """Lazily materialize BF16 compute buffers from packed fp4/fp6/fp8 master weights on GPU."""
        if self.executor is None:
            raise RuntimeError("Cannot materialize compute weights on compile_only Model")
        self.executor.ensure_compute_weights()

    def profile(
        self,
        logdir: str | Path,
        *,
        steps: list[int] | tuple[int, ...] | set[int] | None = None,
        dataloader: Any = None,
        optimizer: Any = None,
        run_name: str | None = None,
        active_precision: str | None = None,
        auto_save: bool = True,
        enable_cupti: bool = True,
    ) -> Any:
        """Open a zero-overhead SM121A hardware cuEvent + CUPTI PM profiler & XProf TensorBoard exporter."""
        from modeltape.profile.collector import ProfileSession

        return ProfileSession(
            self,
            logdir,
            steps=steps,
            dataloader=dataloader,
            optimizer=optimizer,
            run_name=run_name,
            active_precision=active_precision,
            auto_save=auto_save,
            enable_cupti=enable_cupti,
        )

    def export_graph_profile(
        self,
        logdir: str | Path,
        *,
        run_name: str | None = None,
        active_precision: str | None = None,
        num_steps: int = 1,
        packing_util: float = 0.985,
        dataloader_wait_ms: float = 0.0,
        optimizer_ms: float = 0.0,
        optimizer_bytes: int = 0,
        optimizer_name: str = "QSOAP",
    ) -> Path:
        """Export a zero-GPU static Graph + MemoryPlan + Roofline profile directly to `logdir`."""
        from modeltape.profile.collector import export_graph_profile as _export_graph_profile

        return _export_graph_profile(
            self,
            logdir,
            run_name=run_name,
            active_precision=active_precision,
            num_steps=num_steps,
            packing_util=packing_util,
            dataloader_wait_ms=dataloader_wait_ms,
            optimizer_ms=optimizer_ms,
            optimizer_bytes=optimizer_bytes,
            optimizer_name=optimizer_name,
        )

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

    def train(self, mode: bool = True) -> Model:
        """Enable or disable training-only ops (e.g. dropout)."""
        if self.executor is not None:
            self.executor.training = bool(mode)
        return self

    def eval(self) -> Model:
        """Switch model to evaluation mode (dropout becomes exact identity)."""
        return self.train(False)

    def close(self) -> None:
        if self.executor is not None:
            self.executor.close()
            self.executor = None
