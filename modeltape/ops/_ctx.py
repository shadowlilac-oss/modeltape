"""Shared execution context & helper utilities for thin SM121A op launchers."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass, field
from typing import Any

from modeltape.codegen.nvcc_cache import CompiledCubin, compile_csrc_file, compile_cuda
from modeltape.dist.collectives import CollectiveTransport
from modeltape.ir.graph import Node
from modeltape.runtime.cuda_driver import CudaDriver, c_i32, c_i64, c_ptr
from modeltape.runtime.tensor import GpuTensor


def cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def extract_kw_tensors(node: Node, ins: list[GpuTensor]) -> tuple[list[GpuTensor], dict[str, GpuTensor]]:
    kw_names = node.attrs.get("_kw_tensors", ())
    n_kw = len(kw_names)
    if n_kw == 0:
        return ins, {}
    pos = ins[: len(ins) - n_kw]
    kws = dict(zip(kw_names, ins[len(ins) - n_kw :]))
    return pos, kws


def extract_bwd_parts(
    node: Node, ins: list[GpuTensor], outs: list[GpuTensor]
) -> tuple[list[GpuTensor], list[GpuTensor], list[GpuTensor], dict[int, GpuTensor], list[int]]:
    n_dy = int(node.attrs["n_out_grads"])
    n_in = int(node.attrs["n_fwd_ins"])
    dys = ins[:n_dy]
    fwd_ins = ins[n_dy : n_dy + n_in]
    fwd_outs = ins[n_dy + n_in :]
    diff_indices = [int(k) for k in node.attrs["diff_indices"]]
    grad_map = dict(zip(diff_indices, outs))
    fwd_out_ids = [node.inputs[n_dy + n_in + k].id for k in range(len(fwd_outs))]
    return dys, fwd_ins, fwd_outs, grad_map, fwd_out_ids


@dataclass
class ExecContext:
    """Holds CUDA driver, streams, compiled SM121A .cubins, and static pre-allocated scratch/aux buffers."""

    drv: CudaDriver
    streams: dict[Any, ctypes.c_void_p]
    transport: CollectiveTransport
    strict_spills: bool = True
    verify_sass: bool = False
    arch: str = "sm_121a"

    cubins: dict[str, CompiledCubin] = field(default_factory=dict)
    aux: dict[tuple[int, str], GpuTensor] = field(default_factory=dict)
    scratch: dict[tuple[int, str], GpuTensor] = field(default_factory=dict)
    elemwise_kernels: dict[int, tuple[str, CompiledCubin, bool, bool, int]] = field(default_factory=dict)
    ew_quant_kernels: dict[int, tuple[str | None, CompiledCubin | None, str, CompiledCubin, bool, bool]] = field(
        default_factory=dict
    )
    gemm_epi_kernels: dict[tuple[Any, ...], tuple[str, CompiledCubin]] = field(default_factory=dict)
    rng_state: GpuTensor | None = None
    chunk_row_offset: int = 0
    chunk_idx: int = 0
    chunk_count: int = 1
    chunk_total_tokens: int = 0
    active_l2_window: tuple[int, int, float] | None = None
    _aux_stream: ctypes.c_void_p | None = None
    _aux_ev_fork: ctypes.c_void_p | None = None
    _aux_ev_join: ctypes.c_void_p | None = None

    def get_aux_stream(self) -> tuple[ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]:
        """Return reusable CUDA-Graph-safe secondary stream and (fork, join) events."""
        if self._aux_stream is None:
            self._aux_stream = self.drv.create_stream()
            self._aux_ev_fork = self.drv.create_event()
            self._aux_ev_join = self.drv.create_event()
        assert self._aux_ev_fork is not None and self._aux_ev_join is not None
        return self._aux_stream, self._aux_ev_fork, self._aux_ev_join

    def get_aux_slice(self, val_id: int, tag: str, cur_rows: int) -> GpuTensor | None:
        """Return aux tensor or its zero-copy token-chunk slice when inside an L2ChunkRegion."""
        t = self.aux.get((val_id, tag))
        if t is None or self.chunk_count <= 1:
            return t
        if not t.shape or int(t.shape[0]) == cur_rows:
            return t
        tot_tok = self.chunk_total_tokens if self.chunk_total_tokens > 0 else int(t.shape[0])
        rows_per_tok = max(1, t.numel // max(1, tot_tok))
        elem_b = max(1, t.nbytes // max(1, t.numel))
        return GpuTensor(
            ptr=t.ptr + self.chunk_row_offset * rows_per_tok * elem_b,
            shape=(cur_rows, *t.shape[1:]),
            dtype=t.dtype,
            owns_memory=False,
            name=t.name,
        )

    def get_rng_state(self) -> GpuTensor:
        if self.rng_state is None:
            self.rng_state = GpuTensor.alloc((2,), "i32", name="_rng_state", zero=True)
        return self.rng_state

    def get_csrc_fn(self, rel_path: str, func_name: str) -> ctypes.c_void_p:
        cubin = self.cubins.get(rel_path)
        if cubin is None:
            cubin = compile_csrc_file(
                rel_path,
                arch=self.arch,
                strict_spills=self.strict_spills,
                verify_sass=self.verify_sass,
            )
            self.cubins[rel_path] = cubin
        return self.drv.get_function(rel_path, cubin.cubin_bytes, func_name)

    def compile_inline_fn(self, key: str, source: str, func_name: str) -> tuple[CompiledCubin, ctypes.c_void_p]:
        cubin = self.cubins.get(key)
        if cubin is None:
            cubin = compile_cuda(
                source,
                key,
                arch=self.arch,
                strict_spills=self.strict_spills,
                verify_sass=self.verify_sass,
            )
            self.cubins[key] = cubin
        fn = self.drv.get_function(key, cubin.cubin_bytes, func_name)
        return cubin, fn

    def alloc_aux(self, val_id: int, tag: str, shape: tuple[int, ...], dtype: str) -> GpuTensor:
        k = (val_id, tag)
        t = self.aux.get(k)
        if t is None:
            t = GpuTensor.alloc(shape, dtype, name=f"aux_{val_id}_{tag}", zero=True)
            self.aux[k] = t
        return t

    def get_aux(self, val_id: int, tag: str) -> GpuTensor:
        return self.aux[(val_id, tag)]

    def alloc_scratch(self, node_id: int, tag: str, shape: tuple[int, ...], dtype: str) -> GpuTensor:
        k = (node_id, tag)
        t = self.scratch.get(k)
        if t is None:
            t = GpuTensor.alloc(shape, dtype, name=f"scr_{node_id}_{tag}", zero=True)
            self.scratch[k] = t
        return t

    def get_scratch(self, node_id: int, tag: str) -> GpuTensor:
        return self.scratch[(node_id, tag)]

    def cast_f32_to_bf16(self, src_f32: GpuTensor, dst_bf16: GpuTensor, stream: ctypes.c_void_p) -> None:
        n = dst_bf16.numel
        fn = self.get_csrc_fn("core/basic_ops.cu", "mt_cast_f32_to_bf16")
        self.drv.launch(
            fn, (cdiv(n, 256), 1, 1), (256, 1, 1),
            [c_ptr(src_f32.ptr), c_ptr(dst_bf16.ptr), c_i64(n)],
            stream,
        )

    def cast_bf16_to_f32(self, src_bf16: GpuTensor, dst_f32: GpuTensor, stream: ctypes.c_void_p) -> None:
        n = dst_f32.numel
        fn = self.get_csrc_fn("core/basic_ops.cu", "mt_cast_bf16_to_f32")
        self.drv.launch(
            fn, (cdiv(n, 256), 1, 1), (256, 1, 1),
            [c_ptr(src_bf16.ptr), c_ptr(dst_f32.ptr), c_i64(n)],
            stream,
        )

    def l2_discard(self, ptr: int, nbytes: int, stream: ctypes.c_void_p) -> None:
        """Issue SM121A `discard.global.L2` (CCTL.E.RML2) over 128B lines strictly inside [ptr, ptr+nbytes)."""
        if not ptr or nbytes < 128:
            return
        n_lines = nbytes >> 7
        fn = self.get_csrc_fn("core/l2_ops.cu", "mt_l2_discard_range")
        self.drv.launch(
            fn, (min(cdiv(n_lines, 256), 192), 1, 1), (256, 1, 1),
            [c_ptr(ptr), c_i64(nbytes)],
            stream,
        )

    def l2_demote(self, ptr: int, nbytes: int, stream: ctypes.c_void_p) -> None:
        """Issue SM121A `applypriority.global.L2::evict_normal` (CCTL.E.DML2) over [ptr, ptr+nbytes)."""
        if not ptr or nbytes < 128:
            return
        n_lines = nbytes >> 7
        fn = self.get_csrc_fn("core/l2_ops.cu", "mt_l2_demote_range")
        self.drv.launch(
            fn, (min(cdiv(n_lines, 256), 192), 1, 1), (256, 1, 1),
            [c_ptr(ptr), c_i64(nbytes)],
            stream,
        )

    def _launch_l2_multi(
        self,
        func_name: str,
        ranges: list[Any] | tuple[Any, ...],
        stream: ctypes.c_void_p,
        pdl: bool = True,
    ) -> None:
        valid: list[tuple[int, int]] = []
        for item in ranges:
            if item is None:
                continue
            if isinstance(item, GpuTensor):
                ptr, nb = item.ptr, item.nbytes
            else:
                ptr, nb = int(item[0]), int(item[1])
            if ptr and nb >= 128:
                valid.append((ptr, nb))
        if not valid:
            return
        fn = self.get_csrc_fn("core/l2_ops.cu", func_name)
        for off in range(0, len(valid), 6):
            chunk = valid[off : off + 6]
            tot_lines = sum(nb >> 7 for _, nb in chunk)
            if tot_lines <= 0:
                continue
            args: list[Any] = []
            for idx in range(6):
                if idx < len(chunk):
                    args.append(c_ptr(chunk[idx][0]))
                    args.append(c_i64(chunk[idx][1]))
                else:
                    args.append(c_ptr(0))
                    args.append(c_i64(0))
            args.append(c_i32(len(chunk)))
            self.drv.launch(
                fn, (min(cdiv(tot_lines, 256), 192), 1, 1), (256, 1, 1),
                args, stream, pdl=pdl,
            )

    def l2_discard_multi(
        self,
        ranges: list[Any] | tuple[Any, ...],
        stream: ctypes.c_void_p,
        pdl: bool = True,
    ) -> None:
        """Batched PDL-aware SM121A `discard.global.L2` (CCTL.E.RML2) over 128B lines."""
        self._launch_l2_multi("mt_l2_discard_multi", ranges, stream, pdl=pdl)

    def l2_demote_multi(
        self,
        ranges: list[Any] | tuple[Any, ...],
        stream: ctypes.c_void_p,
        pdl: bool = True,
    ) -> None:
        """Batched PDL-aware SM121A `applypriority.global.L2::evict_normal` (CCTL.E.DML2)."""
        self._launch_l2_multi("mt_l2_demote_multi", ranges, stream, pdl=pdl)

    def l2_prefetch_persist(self, ptr: int, nbytes: int, stream: ctypes.c_void_p) -> None:
        """Prefetch [ptr, ptr+nbytes) into GB10 L2 with `L2::evict_last` persistence hint."""
        if not ptr or nbytes < 128:
            return
        n_lines = nbytes >> 7
        fn = self.get_csrc_fn("core/l2_ops.cu", "mt_l2_prefetch_persist_range")
        self.drv.launch(
            fn, (min(cdiv(n_lines, 256), 192), 1, 1), (256, 1, 1),
            [c_ptr(ptr), c_i64(nbytes)],
            stream,
        )

    def free_all(self) -> None:
        for t in self.aux.values():
            t.free()
        for t in self.scratch.values():
            t.free()
        if self.rng_state is not None:
            self.rng_state.free()
            self.rng_state = None
        if self._aux_ev_fork is not None:
            self.drv.destroy_event(self._aux_ev_fork)
            self._aux_ev_fork = None
        if self._aux_ev_join is not None:
            self.drv.destroy_event(self._aux_ev_join)
            self._aux_ev_join = None
        if self._aux_stream is not None:
            self.drv.destroy_stream(self._aux_stream)
            self._aux_stream = None
        self.aux.clear()
        self.scratch.clear()
