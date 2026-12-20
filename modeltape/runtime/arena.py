"""Static contiguous GPU memory arena bound to a compiled MemoryPlan (zero dynamic mallocs during training)."""

from __future__ import annotations

from modeltape.codegen.mem_plan import MemoryPlan
from modeltape.ir.graph import IRGraph
from modeltape.runtime.cuda_driver import CudaDriver
from modeltape.runtime.tensor import GpuTensor


class StaticArena:
    """Single contiguous cuMemAlloc holding all intermediate activation & gradient slots."""

    def __init__(self, plan: MemoryPlan, graph: IRGraph) -> None:
        self.plan = plan
        self.size_bytes = max(256, plan.arena_bytes)
        self.base_ptr = CudaDriver.get().alloc(self.size_bytes)
        CudaDriver.get().memset_async(self.base_ptr, 0, self.size_bytes, None)
        CudaDriver.get().ctx_sync()

        # Bind Value IDs -> non-owning GpuTensor slices into base_ptr
        vals = {}
        for nd in graph.nodes:
            for ov in nd.outputs:
                vals[ov.id] = ov
        chunk_shapes = getattr(plan, "chunk_shapes", {}) or {}
        self.tensors: dict[int, GpuTensor] = {}
        for vid, slot in plan.slots.items():
            v = vals.get(vid)
            if v is not None:
                self.tensors[vid] = GpuTensor(
                    ptr=self.base_ptr + slot.offset,
                    shape=chunk_shapes.get(vid, v.shape),
                    dtype=v.dtype,
                    owns_memory=False,
                    name=v.name,
                )
        # Provide 0-byte shape-only shells for compiler-eliminated dead BF16 outputs (consumed via quant aux/cache)
        for vid, v in vals.items():
            if vid not in self.tensors:
                self.tensors[vid] = GpuTensor(
                    ptr=0,
                    shape=v.shape,
                    dtype=v.dtype,
                    owns_memory=False,
                    name=v.name,
                )

    def get(self, val_id: int) -> GpuTensor:
        return self.tensors[val_id]

    def free(self) -> None:
        if self.base_ptr:
            CudaDriver.get().free(self.base_ptr)
            self.base_ptr = 0
            self.tensors.clear()

    def __del__(self) -> None:
        try:
            self.free()
        except Exception:
            pass
